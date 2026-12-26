"""Multiplayer networking (section 81): no pygame, standard library only.

One player *hosts* a game (:class:`HostSession`); the others find it on
the local network or connect to its address (:class:`ClientSession`).
Everything is polled from the game loop with :meth:`pump` - no threads.

**Connection.**  TCP with length-prefixed frames.  The first frame of each
side is a plain hello carrying a fresh X25519 public key; every later frame
is sealed with ChaCha20-Poly1305 (:mod:`netcrypto`), so the lobby chat, the
in-game chat and the commands are encrypted and tamper-proof.  An optional
game password is mixed into the keys.

**Finding games.**  A client broadcasts a small UDP query
(:class:`LanBrowser`); every host on the network answers with its game's
name, players and map (:meth:`HostSession._answer_queries`).

**Lobby.**  The host owns the lobby state (``slots`` and map ``options``)
and sends it to everybody whenever it changes.

**In game: lockstep.**  Every computer runs the same simulation; only the
players' commands travel.  The game is cut into *turns* of
:data:`TURN_TICKS` simulation ticks.  A command reaches the host, which
puts it into a turn :data:`INPUT_DELAY` turns ahead and sends that turn to
everybody; a computer simulates a turn only once it holds its command list.
Every :data:`HASH_EVERY` turns all computers send a checksum of their
world; if one differs the host sends its whole world and everybody
continues from that copy (:meth:`HostSession.send_sync`).
"""
from __future__ import annotations

import collections
import json
import random
import socket
import struct
import time
import zlib
from typing import Dict, List, Optional, Tuple

from . import custommap, netcrypto
from .data import STATS_ID
from .settings import (DIFFICULTIES, MAP_SIZES, MAP_TYPES, RESOURCE_LEVELS, WATER_LEVELS,
                       WEATHERS, max_players)

#: version of the protocol *and* of what every computer computes for itself: the map
#: travels as its options only (each side generates it), so a new map generator needs a new
#: number here (2: map generator 8, section 109; 3: hand-made maps, section 120, which the
#: host sends whole).  Another version cannot join and is not
#: listed in the game browser.
PROTO = 3
GAME_PORT = 47623
DISCOVERY_PORT = 47624
#: simulation ticks per lockstep turn (30 Hz: 3 ticks = 0.1 s)
TURN_TICKS = 3
#: a command is executed this many turns after the host received it
INPUT_DELAY = 2
#: a world checksum is compared every this many turns (2 s)
HASH_EVERY = 20
#: the host waits when a client is this many turns behind (3 s)
MAX_LAG_TURNS = 30
#: a silent connection is dropped after this many seconds
TIMEOUT = 45.0
#: an idle connection says "still here" this often (seconds)
KEEPALIVE = 3.0
MAX_FRAME = 8 * 1024 * 1024
MAX_CHAT = 200
MAX_NAME = 16
FACTION_CHOICES = ("random", "coalition", "raiders")
PING_KINDS = ("attention", "help")


def clean_name(s, default: str = "Player") -> str:
    s = "".join(ch for ch in str(s or "") if ch.isprintable()).strip()[:MAX_NAME]
    return s or default


def clean_chat(s) -> str:
    return "".join(ch for ch in str(s or "") if ch.isprintable()).strip()[:MAX_CHAT]


def default_options() -> dict:
    return {"map_size": "medium", "map_type": "mixed", "water": "normal", "resources": "mid",
            "weather": "clear", "fog_of_war": True, "seed": random.randrange(1, 10 ** 6)}


_OPTION_VALUES = {"map_size": tuple(MAP_SIZES), "map_type": tuple(MAP_TYPES),
                  "water": tuple(WATER_LEVELS), "resources": tuple(RESOURCE_LEVELS),
                  "weather": tuple(WEATHERS)}


# ---------------------------------------------------------------------------
# framed, optionally encrypted connection
# ---------------------------------------------------------------------------

class Conn:
    """A non-blocking TCP connection that carries JSON messages."""

    def __init__(self, sock: socket.socket):
        sock.setblocking(False)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.sock = sock
        self.rx = bytearray()
        self.tx = bytearray()
        self.closed = False
        self.send_cipher: Optional[netcrypto.Cipher] = None
        self.recv_cipher: Optional[netcrypto.Cipher] = None
        self.last_rx = time.monotonic()
        self.last_tx = time.monotonic()
        self.error = ""

    def secure(self, send_key: bytes, recv_key: bytes) -> None:
        self.send_cipher = netcrypto.Cipher(send_key)
        self.recv_cipher = netcrypto.Cipher(recv_key)

    @property
    def encrypted(self) -> bool:
        return self.send_cipher is not None

    def send(self, msg: dict) -> None:
        if self.closed:
            return
        raw = json.dumps(msg, separators=(",", ":")).encode("utf-8")
        body = (b"\x01" + zlib.compress(raw, 6)) if len(raw) > 400 else (b"\x00" + raw)
        if self.send_cipher is not None:
            body = self.send_cipher.seal(body)
        self.tx += struct.pack(">I", len(body)) + body
        self.last_tx = time.monotonic()
        self.flush()

    def flush(self) -> None:
        while self.tx and not self.closed:
            try:
                n = self.sock.send(self.tx[:65536])
            except (BlockingIOError, InterruptedError):
                return
            except OSError as exc:
                self.close(str(exc))
                return
            if n <= 0:
                return
            del self.tx[:n]

    def poll(self) -> List[dict]:
        """Received messages (possibly none).  A broken or tampered stream
        closes the connection."""
        out: List[dict] = []
        if self.closed:
            return out
        if self.encrypted and time.monotonic() - self.last_tx > KEEPALIVE:
            self.send({"t": "ka"})
        self.flush()
        while not self.closed:
            try:
                chunk = self.sock.recv(65536)
            except (BlockingIOError, InterruptedError):
                break
            except OSError as exc:
                self.close(str(exc))
                break
            if not chunk:
                self.close("connection closed")
                break
            self.rx += chunk
            self.last_rx = time.monotonic()
        while len(self.rx) >= 4:
            (n,) = struct.unpack(">I", self.rx[:4])
            if n > MAX_FRAME:
                self.close("oversized message")
                break
            if len(self.rx) < 4 + n:
                break
            body = bytes(self.rx[4:4 + n])
            del self.rx[:4 + n]
            try:
                if self.recv_cipher is not None:
                    body = self.recv_cipher.open(body)
                raw = zlib.decompress(body[1:]) if body[:1] == b"\x01" else body[1:]
                msg = json.loads(raw.decode("utf-8"))
            except (netcrypto.CryptoError, ValueError, zlib.error) as exc:
                self.close("bad message (wrong password?)" if isinstance(
                    exc, netcrypto.CryptoError) else "bad message")
                break
            if isinstance(msg, dict):
                out.append(msg)
        if not self.closed and time.monotonic() - self.last_rx > TIMEOUT:
            self.close("timed out")
        return out

    def close(self, why: str = "") -> None:
        if self.closed:
            return
        self.closed = True
        self.error = self.error or why
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# finding games on the local network
# ---------------------------------------------------------------------------

def _udp_socket() -> Optional[socket.socket]:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.setblocking(False)
        return s
    except OSError:
        return None


class LanBrowser:
    """Asks the local network for open games once a second (:meth:`pump`);
    :attr:`games` lists the answers of the last few seconds, newest data."""

    def __init__(self, discovery_port: int = DISCOVERY_PORT, extra_hosts=("127.0.0.1",)):
        self.port = discovery_port
        self.sock = _udp_socket()
        self.targets = ["255.255.255.255"] + list(extra_hosts)
        self._next = 0.0
        self._found: Dict[str, dict] = {}

    @property
    def games(self) -> List[dict]:
        now = time.monotonic()
        return sorted((g for g in self._found.values() if now - g["seen"] < 4.0),
                      key=lambda g: (g["name"].lower(), g["host"], g["port"]))

    def pump(self) -> None:
        if self.sock is None:
            return
        now = time.monotonic()
        if now >= self._next:
            self._next = now + 1.0
            q = json.dumps({"wasteland_query": PROTO}).encode("utf-8")
            for host in self.targets:
                try:
                    self.sock.sendto(q, (host, self.port))
                except OSError:
                    pass
        for _ in range(64):
            try:
                data, addr = self.sock.recvfrom(2048)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            try:
                g = json.loads(data.decode("utf-8"))
            except ValueError:
                continue
            if not isinstance(g, dict) or g.get("wasteland_game") != PROTO:
                continue
            try:
                port = int(g.get("port"))
            except (TypeError, ValueError):
                continue
            gid = str(g.get("id") or f"{addr[0]}:{port}")[:32]
            old = self._found.get(gid)
            if old is not None and addr[0].startswith("127.") and not old["host"].startswith("127.") \
                    and now - old["seen"] < 3.0:
                old["seen"] = now            # the same game, also seen via its LAN address
                continue
            self._found[gid] = {
                "host": addr[0], "port": port, "name": clean_name(g.get("name"), "Game"),
                "by": clean_name(g.get("by")), "players": int(g.get("players") or 0),
                "max": int(g.get("max") or 0), "map": str(g.get("map") or "")[:16],
                "password": bool(g.get("password")), "running": bool(g.get("running")),
                "seen": now}

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


# ---------------------------------------------------------------------------
# shared session logic
# ---------------------------------------------------------------------------

class Session:
    """What host and client have in common: the lobby copy, the event queue
    for the user interface and the lockstep turn buffer."""

    is_host = False

    def __init__(self, player_name: str):
        self.player_name = clean_name(player_name)
        self.lobby: dict = {"name": "", "options": default_options(), "slots": []}
        self.my_slot = 0
        #: the hand-made map the lobby is set to (section 120): a checked custommap dict
        self.custom_map: Optional[dict] = None
        #: things for the UI: ("chat", name, text) / ("info", text) /
        #: ("error", text) / ("start", info) / ("gchat", pid, scope, text) /
        #: ("ping", pid, x, y, kind) / ("left", pid) / ("sync", turn, doc)
        self.events: collections.deque = collections.deque()
        self.closed = False
        self.error = ""
        self.safety = ""
        # ---- in game
        self.start_info: Optional[dict] = None
        self.pid = 0
        self.turns: Dict[int, list] = {}
        self.ready_turn = -1
        self.epoch = 0
        self.waiting_for: List[str] = []
        self.desyncs = 0

    # -- lobby helpers ---------------------------------------------------
    def slot_of_me(self) -> Optional[dict]:
        slots = self.lobby.get("slots") or []
        return slots[self.my_slot] if 0 <= self.my_slot < len(slots) else None

    def player_names(self) -> List[str]:
        info = self.start_info or {}
        return [p.get("name", f"Player {i + 1}") for i, p in enumerate(info.get("players", []))]

    def team_of(self, pid: int) -> int:
        players = (self.start_info or {}).get("players", [])
        return players[pid].get("team", pid) if 0 <= pid < len(players) else pid

    def allies(self, pid: int) -> List[int]:
        players = (self.start_info or {}).get("players", [])
        t = self.team_of(pid)
        return [i for i, p in enumerate(players) if p.get("team", i) == t]

    # -- lockstep --------------------------------------------------------
    def commands_for(self, turn: int) -> list:
        return self.turns.get(turn, [])

    def forget_before(self, turn: int) -> None:
        for k in [k for k in self.turns if k < turn]:
            del self.turns[k]

    def can_run(self, turn: int) -> bool:
        """May the simulation enter ``turn`` now?"""
        return turn <= self.ready_turn

    # -- interface implemented by host / client --------------------------
    def pump(self) -> None:
        raise NotImplementedError

    def chat(self, text: str) -> None:
        raise NotImplementedError

    def set_my(self, faction: Optional[str] = None, team: Optional[int] = None) -> None:
        raise NotImplementedError

    def send_cmd(self, name: str, args, kwargs) -> None:
        raise NotImplementedError

    def game_chat(self, text: str, scope: str = "team") -> None:
        raise NotImplementedError

    def ping(self, x: float, y: float, kind: str = "attention") -> None:
        raise NotImplementedError

    def report_hash(self, turn: int, value: int) -> None:
        raise NotImplementedError

    def turn_done(self, turn: int) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _plain(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return list(o)                      # any other sequence; else TypeError


def _json_safe(v):
    """``v`` as it arrives on the other computers (tuples and sets become
    lists).  Raises TypeError for something that cannot travel."""
    return json.loads(json.dumps(v, default=_plain))


# ---------------------------------------------------------------------------
# host
# ---------------------------------------------------------------------------

class _Peer:
    def __init__(self, cid: int, conn: Conn, addr):
        self.cid = cid
        self.conn = conn
        self.addr = addr
        self.name = ""
        self.joined = False
        self.slot = -1
        self.pid = -1
        self.safety = ""
        self.acked = -1
        self.ready = False


class HostSession(Session):
    """The player who created the game: owns the lobby and orders the turns."""

    is_host = True

    def __init__(self, game_name: str, player_name: str, password: str = "",
                 port: int = GAME_PORT, discovery_port: int = DISCOVERY_PORT,
                 options: Optional[dict] = None):
        super().__init__(player_name)
        self.password = password or ""
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.listener.bind(("", port))
        except OSError:
            self.listener.bind(("", 0))         # the usual port is taken: any free one
        self.listener.listen(8)
        self.listener.setblocking(False)
        self.port = self.listener.getsockname()[1]
        self.udp = _udp_socket()
        if self.udp is not None:
            try:
                self.udp.bind(("", discovery_port))
            except OSError:
                self.udp.close()
                self.udp = None
        self.peers: Dict[int, _Peer] = {}
        self.gid = "%016x" % random.getrandbits(64)
        self._next_cid = 1
        opts = default_options()
        opts.update(options or {})
        self.lobby = {"name": clean_name(game_name, "Wasteland game"), "options": opts,
                      "slots": []}
        self._resize_slots()
        self.lobby["slots"][0] = self._human_slot(self.player_name, 0, 0)
        # ---- in game
        self.in_game = False
        self._pending: list = []
        self._issued = -1
        self._hashes: Dict[int, int] = {}
        self._peer_hashes: Dict[int, Dict[int, int]] = {}
        self.need_sync = False

    # -- lobby -----------------------------------------------------------
    @staticmethod
    def _human_slot(name: str, cid: int, team: int) -> dict:
        return {"kind": "human", "name": name, "cid": cid, "faction": "random", "team": team,
                "difficulty": None}

    def _resize_slots(self) -> None:
        own = self.lobby["options"].get("custom_map")
        n = own["players"] if own else max_players(self.lobby["options"]["map_size"])
        slots = self.lobby["slots"]
        while len(slots) < n:
            slots.append({"kind": "open", "name": "", "cid": None, "faction": "random",
                          "team": len(slots), "difficulty": None})
        for i in range(len(slots) - 1, n - 1, -1):
            if slots[i]["kind"] == "human":
                continue                     # never drop a seated player
            del slots[i]
        for i, s in enumerate(slots):
            if s["team"] >= len(slots):
                s["team"] = i

    def _lobby_changed(self) -> None:
        for p in self.peers.values():
            if p.joined:
                p.conn.send({"t": "lobby", "lobby": self.lobby, "slot": p.slot})

    def _system(self, text: str) -> None:
        self.events.append(("info", text))
        for p in self.peers.values():
            if p.joined:
                p.conn.send({"t": "info", "text": text})

    def set_custom_map(self, d: Optional[dict]) -> bool:
        """Host: play on a hand-made map (a checked ``custommap`` dict; None: on a generated
        one again).  False if more people are seated than it has starts."""
        if self.in_game:
            return False
        o = self.lobby["options"]
        if d is None:
            if o.pop("custom_map", None) is None:
                return True
            self.custom_map = None
        else:
            if sum(1 for s in self.lobby["slots"] if s["kind"] == "human") > len(d["starts"]):
                return False
            self.custom_map = d
            o["map_size"], o["map_type"] = custommap.size_name(d["size"]), d["map_type"]
            o["custom_map"] = {"id": custommap.digest(d), "name": d["name"], "size": d["size"],
                               "players": len(d["starts"])}
            for p in self.peers.values():
                if p.joined:
                    p.conn.send({"t": "map", "map": d})
        # (a player on a slot that goes moves up)
        slots = self.lobby["slots"]
        n = len(d["starts"]) if d else len(slots)
        for i in range(n, len(slots)):
            if slots[i]["kind"] == "human":
                j = next(j for j in range(n) if slots[j]["kind"] != "human")
                slots[j], slots[i] = slots[i], slots[j]
                for p in self.peers.values():
                    if p.slot == i:
                        p.slot = j
        self._resize_slots()
        self._last_size = o["map_size"]
        self._lobby_changed()
        return True

    def set_option(self, key: str, value) -> None:
        if self.in_game:
            return
        o = self.lobby["options"]
        if key in ("map_size", "map_type", "water") and "custom_map" in o:
            self.set_custom_map(None)
        if key in _OPTION_VALUES and value in _OPTION_VALUES[key]:
            o[key] = value
        elif key == "fog_of_war":
            o[key] = bool(value)
        elif key == "seed":
            try:
                o[key] = max(0, min(int(value), 10 ** 9))
            except (TypeError, ValueError):
                return
        else:
            return
        if key == "map_size":
            seated = sum(1 for s in self.lobby["slots"] if s["kind"] == "human")
            if seated > max_players(value):
                o[key] = self._last_size if hasattr(self, "_last_size") else "large"
            self._resize_slots()
        self._last_size = o["map_size"]
        self._lobby_changed()

    def set_slot(self, index: int, kind: str, difficulty: str = "normal") -> None:
        """Host only: make a free slot "open", "closed" or an "ai"; on a
        client's slot "open" / "closed" removes that player."""
        slots = self.lobby["slots"]
        if self.in_game or not 0 < index < len(slots) or kind not in ("open", "closed", "ai"):
            return
        s = slots[index]
        if s["kind"] == "human":
            peer = next((p for p in self.peers.values() if p.slot == index), None)
            if peer is not None:
                peer.conn.send({"t": "kick"})
                self._drop(peer, "was removed")
        s.update(kind=kind, cid=None,
                 name=f"AI ({difficulty.capitalize()})" if kind == "ai" else "",
                 difficulty=(difficulty if difficulty in DIFFICULTIES else "normal")
                 if kind == "ai" else None)
        self._lobby_changed()

    def set_slot_attr(self, index: int, faction: Optional[str] = None,
                      team: Optional[int] = None) -> None:
        slots = self.lobby["slots"]
        if self.in_game or not 0 <= index < len(slots):
            return
        if faction in FACTION_CHOICES:
            slots[index]["faction"] = faction
        if isinstance(team, int) and not isinstance(team, bool) and 0 <= team < len(slots):
            slots[index]["team"] = team
        self._lobby_changed()

    def set_my(self, faction: Optional[str] = None, team: Optional[int] = None) -> None:
        self.set_slot_attr(0, faction, team)

    def chat(self, text: str) -> None:
        text = clean_chat(text)
        if text:
            self._chat_from(self.player_name, text)

    def _chat_from(self, name: str, text: str) -> None:
        self.events.append(("chat", name, text))
        for p in self.peers.values():
            if p.joined:
                p.conn.send({"t": "chat", "from": name, "text": text})

    def can_start(self) -> Tuple[bool, str]:
        used = [s for s in self.lobby["slots"] if s["kind"] in ("human", "ai")]
        if len(used) < 2:
            return False, "At least two players are needed"
        if len({s["team"] for s in used}) < 2:
            return False, "All players are on the same team"
        return True, ""

    def start(self) -> bool:
        ok, _why = self.can_start()
        if not ok or self.in_game:
            return False
        players = []
        for i, s in enumerate(self.lobby["slots"]):
            if s["kind"] not in ("human", "ai"):
                continue
            players.append({"name": s["name"], "faction": s["faction"], "team": s["team"],
                            "ai": s["kind"] == "ai", "difficulty": s["difficulty"],
                            "cid": s["cid"]})
            if "custom_map" in self.lobby["options"]:
                players[-1]["start"] = i        # (closed slots leave their start empty)
        # teams are renumbered 0.. in the order they first appear
        order: List[int] = []
        for p in players:
            if p["team"] not in order:
                order.append(p["team"])
        for p in players:
            p["team"] = order.index(p["team"])
        info = {"options": dict(self.lobby["options"]), "name": self.lobby["name"],
                "players": [{k: v for k, v in p.items() if k != "cid"} for p in players]}
        self.in_game = True
        self.pid = 0
        self.start_info = dict(info, pid=0)
        for pid, p in enumerate(players):
            peer = next((q for q in self.peers.values() if q.cid == p["cid"]), None) \
                if p["cid"] else None
            if peer is not None:
                peer.pid = pid
                peer.conn.send(dict(info, t="start", pid=pid))
        for k in range(INPUT_DELAY):
            self._issue(k, [])
        self.events.append(("start", self.start_info))
        return True

    # -- connection handling ---------------------------------------------
    def _answer_queries(self) -> None:
        if self.udp is None:
            return
        for _ in range(32):
            try:
                data, addr = self.udp.recvfrom(512)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            try:
                q = json.loads(data.decode("utf-8"))
            except ValueError:
                continue
            if not isinstance(q, dict) or q.get("wasteland_query") != PROTO:
                continue
            slots = self.lobby["slots"]
            reply = {"wasteland_game": PROTO, "id": self.gid, "name": self.lobby["name"],
                     "by": self.player_name, "port": self.port,
                     "players": sum(1 for s in slots if s["kind"] in ("human", "ai")),
                     "max": sum(1 for s in slots if s["kind"] != "closed"),
                     "map": self.lobby["options"]["map_size"],
                     "password": bool(self.password), "running": self.in_game}
            try:
                self.udp.sendto(json.dumps(reply).encode("utf-8"), addr)
            except OSError:
                pass

    def _accept(self) -> None:
        for _ in range(8):
            try:
                sock, addr = self.listener.accept()
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            cid = self._next_cid
            self._next_cid += 1
            self.peers[cid] = _Peer(cid, Conn(sock), addr)

    def _drop(self, peer: _Peer, why: str = "left") -> None:
        peer.conn.close()
        self.peers.pop(peer.cid, None)
        if not peer.joined:
            return
        if self.in_game:
            if peer.pid >= 0:
                self._pending.append([peer.pid, "_left", [], {}])
            self._peer_hashes.pop(peer.cid, None)
        else:
            slots = self.lobby["slots"]
            if 0 <= peer.slot < len(slots) and slots[peer.slot].get("cid") == peer.cid:
                slots[peer.slot].update(kind="open", name="", cid=None)
            self._system(f"{peer.name} {why}")
            self._lobby_changed()

    def _handle(self, peer: _Peer, m: dict) -> None:
        t = m.get("t")
        conn = peer.conn
        if not conn.encrypted:
            # the hello: key exchange
            if m.get("hello") != "wasteland" or m.get("v") != PROTO:
                conn.send({"error": "version"})
                conn.close("version mismatch")
                return
            if m.get("stats") != STATS_ID:      # (edited stats files: section 116)
                conn.send({"error": "stats"})
                conn.close("different unit stats")
                return
            try:
                their = bytes.fromhex(str(m.get("pub")))
                priv, pub = netcrypto.keypair()
                h2c, c2h, code = netcrypto.session_keys(netcrypto.x25519(priv, their), pub,
                                                        their, self.password)
            except (ValueError, netcrypto.CryptoError):
                conn.close("bad hello")
                return
            conn.send({"hello": "wasteland", "v": PROTO, "pub": pub.hex()})
            conn.secure(h2c, c2h)
            peer.safety = code
            return
        if not peer.joined:
            if t != "join":
                return
            if self.in_game:
                conn.send({"t": "refused", "why": "The game has already started"})
                return
            slots = self.lobby["slots"]
            free = next((i for i, s in enumerate(slots) if s["kind"] == "open"), None)
            if free is None:
                conn.send({"t": "refused", "why": "The game is full"})
                return
            taken = {s["name"].lower() for s in slots if s["kind"] == "human"}
            name = base = clean_name(m.get("name"))
            n = 2
            while name.lower() in taken:
                name = f"{base[:MAX_NAME - 2]} {n}"
                n += 1
            peer.name, peer.slot, peer.joined = name, free, True
            slots[free] = self._human_slot(name, peer.cid, slots[free]["team"])
            conn.send({"t": "welcome", "slot": free, "name": name})
            if self.custom_map is not None:
                conn.send({"t": "map", "map": self.custom_map})
            self._system(f"{name} joined")
            self._lobby_changed()
            return
        if t == "chat":
            text = clean_chat(m.get("text"))
            if text:
                self._chat_from(peer.name, text)
        elif t == "slot" and not self.in_game:
            self.set_slot_attr(peer.slot, m.get("faction"), m.get("team"))
        elif t == "leave":
            self._drop(peer)
        elif not self.in_game or peer.pid < 0:
            return
        elif t == "ready":
            peer.ready = True
        elif t == "c":
            for c in (m.get("cmds") or [])[:64]:
                if isinstance(c, list) and len(c) == 3 and isinstance(c[0], str) \
                        and c[0].startswith("cmd_") and isinstance(c[1], list) \
                        and isinstance(c[2], dict):
                    self._pending.append([peer.pid, c[0], c[1], c[2]])
        elif t == "a":
            try:
                peer.acked = max(peer.acked, int(m.get("k")))
            except (TypeError, ValueError):
                pass
        elif t == "h":
            try:
                if int(m.get("e")) == self.epoch:
                    self._check_hash(peer, int(m.get("k")), int(m.get("v")))
            except (TypeError, ValueError):
                pass
        elif t == "gc":
            self._relay_chat(peer.pid, clean_chat(m.get("text")), m.get("scope"))
        elif t == "pg":
            self._relay_ping(peer.pid, m.get("x"), m.get("y"), m.get("kind"))

    def pump(self) -> None:
        if self.closed:
            return
        self._answer_queries()
        self._accept()
        for peer in list(self.peers.values()):
            for m in peer.conn.poll():
                if peer.cid not in self.peers:
                    break
                self._handle(peer, m)
            if peer.conn.closed and peer.cid in self.peers:
                self._drop(peer, "lost the connection")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for p in list(self.peers.values()):
            p.conn.send({"t": "bye"})
            p.conn.close()
        self.peers.clear()
        for s in (self.listener, self.udp):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    # -- in game -----------------------------------------------------------
    def _game_peers(self) -> List[_Peer]:
        return [p for p in self.peers.values() if p.pid >= 0]

    def _issue(self, turn: int, cmds: list) -> None:
        self.turns[turn] = cmds
        self._issued = turn
        self.ready_turn = turn
        for p in self._game_peers():
            p.conn.send({"t": "t", "k": turn, "c": cmds})

    def can_run(self, turn: int) -> bool:
        """The host enters ``turn`` unless a client is far behind; entering
        it fixes the command list of turn ``turn + INPUT_DELAY``."""
        slow = [p.name for p in self._game_peers()
                if not p.ready or p.acked < turn - MAX_LAG_TURNS]
        self.waiting_for = slow
        if slow:
            return False
        while self._issued < turn + INPUT_DELAY:
            cmds, self._pending = self._pending, []
            self._issue(self._issued + 1, cmds)
        return True

    def send_cmd(self, name: str, args, kwargs) -> None:
        self._pending.append([0, name, _json_safe(list(args)), _json_safe(dict(kwargs))])

    def _relay_chat(self, pid: int, text: str, scope) -> None:
        if not text:
            return
        scope = "all" if scope == "all" else "team"
        to = None if scope == "all" else set(self.allies(pid))
        if to is None or 0 in to:
            self.events.append(("gchat", pid, scope, text))
        for p in self._game_peers():
            if to is None or p.pid in to:
                p.conn.send({"t": "gc", "pid": pid, "scope": scope, "text": text})

    def game_chat(self, text: str, scope: str = "team") -> None:
        self._relay_chat(0, clean_chat(text), scope)

    def _relay_ping(self, pid: int, x, y, kind) -> None:
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            return
        if not (x == x and y == y) or abs(x) > 1e7 or abs(y) > 1e7:
            return
        kind = kind if kind in PING_KINDS else "attention"
        to = set(self.allies(pid))
        if 0 in to:
            self.events.append(("ping", pid, x, y, kind))
        for p in self._game_peers():
            if p.pid in to:
                p.conn.send({"t": "pg", "pid": pid, "x": x, "y": y, "kind": kind})

    def ping(self, x: float, y: float, kind: str = "attention") -> None:
        self._relay_ping(0, x, y, kind)

    def _check_hash(self, peer: _Peer, turn: int, value: int) -> None:
        mine = self._hashes.get(turn)
        if mine is None:
            self._peer_hashes.setdefault(peer.cid, {})[turn] = value
        elif mine != value:
            self.need_sync = True

    def report_hash(self, turn: int, value: int) -> None:
        self._hashes[turn] = value
        for k in [k for k in self._hashes if k < turn - 10 * HASH_EVERY]:
            del self._hashes[k]
        for cid, table in self._peer_hashes.items():
            v = table.pop(turn, None)
            if v is not None and v != value:
                self.need_sync = True

    def send_sync(self, turn: int, doc: dict) -> None:
        """Everybody continues from the host's world at the start of ``turn``."""
        self.epoch += 1
        self.desyncs += 1
        self.need_sync = False
        self._hashes.clear()
        self._peer_hashes.clear()
        for p in self._game_peers():
            p.conn.send({"t": "sync", "k": turn, "e": self.epoch, "doc": doc})


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------

class ClientSession(Session):
    """A player who joined somebody else's game."""

    def __init__(self, host: str, port: int = GAME_PORT, player_name: str = "Player",
                 password: str = ""):
        super().__init__(player_name)
        self.password = password or ""
        self.host, self.port = host, port
        self.state = "connecting"            # -> "hello" -> "joining" -> "lobby" -> "game"
        self._priv, self._pub = netcrypto.keypair()
        self._t0 = time.monotonic()
        self._out: list = []
        self._acked = -1
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            sock.connect_ex((host, port))
        except OSError as exc:
            self._fail(f"Cannot connect ({exc})")
        self.conn = Conn(sock)
        self.conn.send({"hello": "wasteland", "v": PROTO, "stats": STATS_ID, "pub": self._pub.hex()})
        self.state = "hello"

    def _fail(self, text: str) -> None:
        if not self.error:
            self.error = text
            self.events.append(("error", text))
        self.closed = True

    def pump(self) -> None:
        if self.closed:
            return
        for m in self.conn.poll():
            self._handle(m)
            if self.closed:
                return
        if self._out and self.state == "game":
            self.conn.send({"t": "c", "cmds": self._out})
            self._out = []
        if self.conn.closed:
            if self.state in ("hello", "joining"):
                self._fail("Could not join the game" + (
                    " (wrong password?)" if self.state == "joining" else
                    " - no answer from that address"))
            else:
                self._fail("The connection to the host was lost")
        elif self.state == "hello" and time.monotonic() - self._t0 > 8.0:
            self.conn.close()
            self._fail("Could not join the game - no answer from that address")

    def _handle(self, m: dict) -> None:
        t = m.get("t")
        if self.state == "hello":
            if m.get("error") == "stats":
                self._fail("The host plays with different unit stats")
                return
            if m.get("error") == "version" or m.get("hello") != "wasteland":
                self._fail("The host runs a different version of the game")
                return
            try:
                their = bytes.fromhex(str(m.get("pub")))
                h2c, c2h, code = netcrypto.session_keys(
                    netcrypto.x25519(self._priv, their), their, self._pub, self.password)
            except (ValueError, netcrypto.CryptoError):
                self._fail("The host sent a bad key")
                return
            self.conn.secure(c2h, h2c)
            self.safety = code
            self.conn.send({"t": "join", "name": self.player_name})
            self.state = "joining"
        elif t == "welcome":
            self.my_slot = int(m.get("slot") or 0)
            self.player_name = clean_name(m.get("name"), self.player_name)
            self.state = "lobby"
        elif t == "refused":
            self._fail(str(m.get("why") or "The host refused the connection")[:80])
        elif t == "map" and self.state == "lobby":
            try:
                self.custom_map = custommap.checked(m.get("map"))
            except custommap.MapError:
                self.conn.close()
                self._fail("The host's map cannot be used")
        elif t == "lobby" and isinstance(m.get("lobby"), dict):
            self.lobby = m["lobby"]
            self.my_slot = int(m.get("slot") or 0)
        elif t == "chat":
            self.events.append(("chat", clean_name(m.get("from")), clean_chat(m.get("text"))))
        elif t == "info":
            self.events.append(("info", clean_chat(m.get("text"))))
        elif t == "kick":
            self._fail("The host removed you from the game")
        elif t == "bye":
            self._fail("The host closed the game")
        elif t == "start":
            self.start_info = {"options": m.get("options") or {}, "name": m.get("name"),
                               "players": m.get("players") or [], "pid": int(m.get("pid") or 0)}
            self.pid = self.start_info["pid"]
            self.state = "game"
            self.events.append(("start", self.start_info))
        elif t == "t":
            k = int(m.get("k"))
            self.turns[k] = m.get("c") or []
            while self.ready_turn + 1 in self.turns:
                self.ready_turn += 1
        elif t == "gc":
            self.events.append(("gchat", int(m.get("pid") or 0),
                                "all" if m.get("scope") == "all" else "team",
                                clean_chat(m.get("text"))))
        elif t == "pg":
            self.events.append(("ping", int(m.get("pid") or 0), float(m.get("x") or 0.0),
                                float(m.get("y") or 0.0),
                                m.get("kind") if m.get("kind") in PING_KINDS else "attention"))
        elif t == "sync" and isinstance(m.get("doc"), dict):
            self.epoch = int(m.get("e") or 0)
            self.desyncs += 1
            self.events.append(("sync", int(m.get("k") or 0), m["doc"]))

    # -- lobby -------------------------------------------------------------
    def chat(self, text: str) -> None:
        text = clean_chat(text)
        if text:
            self.conn.send({"t": "chat", "text": text})

    def set_my(self, faction: Optional[str] = None, team: Optional[int] = None) -> None:
        self.conn.send({"t": "slot", "faction": faction, "team": team})

    # -- in game -----------------------------------------------------------
    def send_cmd(self, name: str, args, kwargs) -> None:
        self._out.append([name, _json_safe(list(args)), _json_safe(dict(kwargs))])

    def game_chat(self, text: str, scope: str = "team") -> None:
        text = clean_chat(text)
        if text:
            self.conn.send({"t": "gc", "text": text, "scope": scope})

    def ping(self, x: float, y: float, kind: str = "attention") -> None:
        self.conn.send({"t": "pg", "x": float(x), "y": float(y), "kind": kind})

    def report_hash(self, turn: int, value: int) -> None:
        self.conn.send({"t": "h", "k": turn, "v": value, "e": self.epoch})

    def turn_done(self, turn: int) -> None:
        if turn > self._acked:
            self._acked = turn
            self.conn.send({"t": "a", "k": turn})

    def close(self) -> None:
        if not self.closed:
            self.conn.send({"t": "leave"})
        self.closed = True
        self.conn.close()
