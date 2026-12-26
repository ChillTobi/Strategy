"""Multiplayer screens and the networked game scene (section 81).

* :class:`MultiplayerScene` - the game browser behind the main menu's
  MULTIPLAYER button: host a game, or pick one found on the local network /
  type an address, and join it.
* :class:`LobbyScene` - the room before the battle: player slots (faction,
  team, computer players), the map options (host only) and the encrypted
  lobby chat.
* :class:`NetGameScene` - a :class:`app.GameScene` whose commands travel
  through the :mod:`net` session and are executed on every computer in the
  same simulation tick (lockstep).  It adds the in-game chat (Enter), the
  map markers (Alt + click) and the automatic repair of a simulation that
  drifted apart.

The pieces without a window - :func:`world_hash`, :class:`WorldProxy`,
:func:`apply_command`, :func:`snapshot` / :func:`restore` - are plain
functions so the tests can drive them directly.
"""
from __future__ import annotations

import math
import random
import socket
import struct
import traceback
import zlib
from typing import List, Optional, Tuple

import pygame

from . import data, net
from .app import GameScene, make_ai
from .custommap import summary
from .menus import (FACTION_CHOICES, GENERATING_NOTE, WATER_TIP, WEATHER_TIP, ConfirmScene,
                    MessageScene, OverlayMenu, SettingsScene, draw_set_by_map, map_type_dropdown, own_maps,
                    slot_colors)
from .settings import (DIFFICULTIES, MAP_SIZES, MAP_TYPES, MAX_PLAYERS,
                       RESOURCE_LEVELS, SIM_DT, WATER_LEVELS, WATER_NAMES, WEATHER_NAMES,
                       WEATHERS)
from .ui_widgets import (Button, Dropdown, Segmented, TextInput, Theme, Toggle, WidgetGroup,
                         blit_text, dim_overlay, draw_window, fit_text, inset_panel, text,
                         wrap_text)

#: seconds a chat line stays on the battlefield / a map marker pulses
CHAT_LIFETIME = 14.0
PING_LIFETIME = 9.0
CHAT_LINES = 8
PING_COLORS = {"attention": (250, 214, 70), "help": (240, 70, 50)}
PING_TEXT = {"attention": "marked the map", "help": "needs help!"}
FACTION_LABELS = (("random", "Random"), ("coalition", "Iron Coalition"),
                  ("raiders", "Rust Raiders"))
HINT = "Enter: chat (Tab: team / all)   Alt+click: mark the map   Alt+right-click: call for help"


# ---------------------------------------------------------------------------
# simulation helpers (no window needed)
# ---------------------------------------------------------------------------

def world_hash(world) -> int:
    """Checksum of the simulation every computer must agree on.  Positions
    and health are rounded to 1/16, so rounding noise in the last bits of a
    float is not reported - a real difference is."""
    c = zlib.crc32(struct.pack("<qi", int(world.tick), len(world.entities)))
    for eid in sorted(world.entities):
        e = world.entities[eid]
        c = zlib.crc32(struct.pack("<qiqqq", eid, int(e.owner if e.owner is not None else -1),
                                   int(e.x * 16), int(e.y * 16), int(e.hp * 16)), c)
    for p in world.players:
        c = zlib.crc32(struct.pack("<q?", int(p.oil), bool(p.defeated)), c)
    return c


class WorldProxy:
    """Stands in for the world towards the HUD and the mouse / keyboard
    code: everything is read from the real world, but a ``cmd_*`` call is
    *sent* instead of executed.  It comes back with the turn it was put in
    and then runs on every computer (:func:`apply_command`)."""

    def __init__(self, world, send):
        object.__setattr__(self, "_w", world)
        object.__setattr__(self, "_send", send)

    def __getattr__(self, name):
        value = getattr(self._w, name)
        if name.startswith("cmd_"):
            def call(*args, **kwargs):
                self._send(name, args, kwargs)
                return self._predict(name, args)
            return call
        return value

    def __setattr__(self, name, value):
        setattr(self._w, name, value)

    def _predict(self, name: str, args):
        """What the caller expects back right away (the real result comes a
        moment later): the action of an attack click, else "it worked"."""
        if name == "cmd_attack_at" and len(args) >= 3:
            try:
                return self._w.attack_action(*args[:3])
            except Exception:
                return ""
        if args and isinstance(args[0], (list, tuple)):
            return len(args[0])
        return True


def command_names(world) -> frozenset:
    return frozenset(n for n in dir(world) if n.startswith("cmd_"))


def _own_ids(world, pid: int, first):
    """``first`` (an id or a list of ids) reduced to the entities ``pid``
    owns; None when nothing is left."""
    def owned(i) -> bool:
        if isinstance(i, bool) or not isinstance(i, int):
            return False
        e = world.get(i)
        return e is not None and e.owner == pid
    if isinstance(first, list):
        ids = [i for i in first if owned(i)]
        return ids or None
    return first if owned(first) else None


def apply_command(world, cmd, allowed: frozenset) -> bool:
    """Run one network command ``[pid, name, args, kwargs]``.  A player can
    only command their own units and buildings, and only through the
    world's ``cmd_*`` methods; anything else is ignored.  Every computer
    takes the same decision, so the simulations stay equal."""
    try:
        pid, name, args, kwargs = cmd
    except (TypeError, ValueError):
        return False
    if name not in allowed or not isinstance(args, list) or not args \
            or not isinstance(kwargs, dict) or isinstance(pid, bool) or not isinstance(pid, int) \
            or not 0 <= pid < len(world.players) or world.players[pid].defeated:
        return False
    first = _own_ids(world, pid, args[0])
    if first is None:
        return False
    try:
        getattr(world, name)(first, *args[1:], **kwargs)
    except Exception:                  # a malformed command: the same on every computer
        return False
    return True


def snapshot(world, ais) -> dict:
    """The whole simulation as a JSON document (for a resync)."""
    return {"world": world.to_dict(),
            "ai": [{"pid": a.pid, "state": a.to_dict()} for a in ais],
            "nicks": [getattr(p, "nick", None) for p in world.players]}


def restore(doc: dict):
    """``(world, ais)`` rebuilt from :func:`snapshot`."""
    from .ai import AIController
    from .world import World
    world = World.from_dict(doc["world"])
    for p, nick in zip(world.players, doc.get("nicks") or ()):
        if nick:
            p.nick = str(nick)
    ais = []
    for item in doc.get("ai") or ():
        try:
            ais.append(AIController.from_dict(world, item["state"]))
        except Exception:
            traceback.print_exc()
            ais.append(make_ai(world, int(item.get("pid", 1)), "normal"))
    return world, [a for a in ais if a is not None]


def game_options(info: dict, custom_map: Optional[dict] = None) -> dict:
    """The host's start message as :class:`app.LoadingScene` options (``custom_map``: the
    hand-made map the session holds, section 120)."""
    o = dict(net.default_options())
    src = info.get("options") or {}
    for key, allowed in (("map_size", MAP_SIZES), ("map_type", MAP_TYPES),
                         ("water", WATER_LEVELS), ("resources", RESOURCE_LEVELS),
                         ("weather", WEATHERS)):
        if src.get(key) in allowed:
            o[key] = src[key]
    o["fog_of_war"] = bool(src.get("fog_of_war", True))
    try:
        o["seed"] = int(src.get("seed"))
    except (TypeError, ValueError):
        o["seed"] = 1
    players = []
    for i, p in enumerate(info.get("players") or []):
        ai = bool(p.get("ai")) and i > 0
        dif = p.get("difficulty")
        team = p.get("team")
        players.append({"faction": p.get("faction") if p.get("faction") in data.FACTIONS
                        else "random", "ai": ai,
                        "difficulty": (dif if dif in DIFFICULTIES else "normal") if ai else None,
                        "team": team if isinstance(team, int) and not isinstance(team, bool)
                        else i})
    if src.get("custom_map") and custom_map:
        n = len(custom_map["starts"])
        o["custom_map"], o["map_players"] = custom_map, n
        seats = [p.get("start") for p in info.get("players") or []]
        if len(set(map(str, seats))) == len(seats) and all(
                isinstance(s, int) and not isinstance(s, bool) and 0 <= s < n for s in seats):
            for p, s in zip(players, seats):
                p["start"] = s
    o["players"] = players
    o["faction"] = "coalition"
    o["difficulty"] = "normal"
    return o


def lan_address() -> str:
    """This computer's address on the local network ("" if unknown)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# game browser
# ---------------------------------------------------------------------------

class MultiplayerScene(OverlayMenu):
    """Host a game or find one: the games on the local network are listed,
    any other host is reached by its address."""

    title = "Multiplayer"
    window_size = (760, 560)
    ROW_H = 30

    def __init__(self, app, browser: Optional[net.LanBrowser] = None):
        self.browser = browser if browser is not None else net.LanBrowser()
        self.selected: Optional[str] = None
        self._last_click = (None, -10.0)
        self._games: List[dict] = []
        self.name_input: Optional[TextInput] = None
        self.addr_input: Optional[TextInput] = None
        self.pw_input: Optional[TextInput] = None
        super().__init__(app)

    # -- layout ------------------------------------------------------------
    def build(self) -> None:
        keep = {k: getattr(self, k).value for k in ("name_input", "addr_input", "pw_input")
                if getattr(self, k, None) is not None}
        self.ui.clear()
        c = self.content_rect()
        s = self.app.settings
        self.name_input = TextInput((c.x + 130, c.y, 220, 32),
                                    keep.get("name_input", getattr(s, "player_name", "Commander")),
                                    max_len=net.MAX_NAME, placeholder="Your name")
        self.ui.add(self.name_input)
        self.list_rect = pygame.Rect(c.x, c.y + 74, c.w, max(90, c.h - 74 - 118))
        y = self.list_rect.bottom + 12
        self.addr_input = TextInput((c.x + 130, y, 250, 32),
                                    keep.get("addr_input", getattr(s, "last_host", "")), max_len=40,
                                    placeholder="e.g. 192.168.1.20")
        self.pw_input = TextInput((c.right - 200, y, 200, 32), keep.get("pw_input", ""),
                                  max_len=24, placeholder="none")
        self.ui.add(self.addr_input)
        self.ui.add(self.pw_input)
        by = c.bottom - 46
        bw = (c.w - 24) // 3
        self.ui.add(Button((c.x, by, bw, 44), "HOST A GAME", self.host, style="primary", size=18,
                           tooltip="Create a game others can join"))
        self.join_button = Button((c.x + bw + 12, by, bw, 44), "JOIN", self.join, size=18)
        self.ui.add(self.join_button)
        self.ui.add(Button((c.x + 2 * (bw + 12), by, bw, 44), "BACK", self.back, size=18))

    def player_name(self) -> str:
        return net.clean_name(self.name_input.value, "Commander")

    def _remember(self) -> None:
        s = self.app.settings
        s.player_name = self.player_name()
        s.last_host = self.addr_input.value.strip()[:40]
        try:
            s.save()
        except OSError:
            pass

    # -- actions -----------------------------------------------------------
    def host(self) -> None:
        self._remember()
        name = self.player_name()
        try:
            session = net.HostSession(f"{name}'s game"[:net.MAX_NAME + 7], name,
                                      password=self.pw_input.value)
        except OSError as exc:
            self.app.push(MessageScene(self.app, "Cannot host a game",
                                       f"The network port could not be opened ({exc})."))
            return
        o = session.lobby["options"]
        for key in ("map_size", "map_type", "water", "resources", "weather", "fog_of_war"):
            session.set_option(key, getattr(self.app.settings, key, o[key]))
        self.browser.close()
        self.app.pop()
        self.app.push(LobbyScene(self.app, session))

    def target(self) -> Optional[Tuple[str, int]]:
        addr = self.addr_input.value.strip()
        if addr:
            host, _, port = addr.partition(":")
            try:
                return host.strip(), int(port) if port else net.GAME_PORT
            except ValueError:
                return None
        g = next((g for g in self._games if g["id"] == self.selected), None)
        return (g["host"], g["port"]) if g is not None else None

    def join(self) -> None:
        t = self.target()
        if t is None:
            self.app.push(MessageScene(self.app, "No game chosen",
                                       "Pick a game from the list or type the host's address."))
            return
        self._remember()
        try:
            session = net.ClientSession(t[0], t[1], self.player_name(), self.pw_input.value)
        except OSError as exc:
            self.app.push(MessageScene(self.app, "Cannot join", f"Connection failed ({exc})."))
            return
        self.browser.close()
        self.app.pop()
        self.app.push(LobbyScene(self.app, session))

    def back(self) -> None:
        self._remember()
        self.browser.close()
        self.app.pop()

    # -- events / update -----------------------------------------------------
    def handle_event(self, ev) -> None:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 \
                and self.list_rect.collidepoint(ev.pos):
            i = (ev.pos[1] - self.list_rect.y - 4) // self.ROW_H
            if 0 <= i < len(self._games):
                gid = self._games[i]["id"]
                double = self._last_click[0] == gid and self.app.time - self._last_click[1] < 0.4
                self._last_click = (gid, self.app.time)
                self.selected = gid
                self.addr_input.value = ""
                if double:
                    self.join()
            return
        super().handle_event(ev)

    def update(self, dt: float) -> None:
        super().update(dt)
        self.app.backdrop.update(dt, self.size)
        self.browser.pump()
        self._games = [dict(g, id=f"{g['host']}:{g['port']}") for g in self.browser.games]
        if self.selected is not None and all(g["id"] != self.selected for g in self._games):
            self.selected = None
        self.join_button.enabled = self.target() is not None

    def draw_content(self, surf, c) -> None:
        blit_text(surf, "Your name", (c.x, c.y + 16), 17, Theme.TEXT, anchor="midleft")
        blit_text(surf, "GAMES ON YOUR NETWORK", (c.x, c.y + 58), 14, Theme.AMBER, bold=True,
                  anchor="midleft")
        r = self.list_rect
        surf.blit(inset_panel(r.w, r.h), r)
        if not self._games:
            dots = "." * (1 + int(self.app.time * 2) % 3)
            blit_text(surf, f"Searching{dots}", r.center, 16, Theme.TEXT_DIM, anchor="center")
        for i, g in enumerate(self._games[:max(1, (r.h - 8) // self.ROW_H)]):
            row = pygame.Rect(r.x + 4, r.y + 4 + i * self.ROW_H, r.w - 8, self.ROW_H - 2)
            if g["id"] == self.selected:
                pygame.draw.rect(surf, Theme.RUST_DARK, row)
                pygame.draw.rect(surf, Theme.AMBER, row, 1)
            col = Theme.TEXT_DIM if g["running"] else Theme.TEXT
            blit_text(surf, fit_text(g["name"], int(r.w * 0.36), 16, True), (row.x + 8, row.centery),
                      16, col, bold=True, anchor="midleft")
            blit_text(surf, fit_text(f"by {g['by']}", int(r.w * 0.22), 15),
                      (row.x + int(r.w * 0.4), row.centery), 15, Theme.TEXT_DIM, anchor="midleft")
            blit_text(surf, f"{g['players']}/{g['max']}  {g['map']}",
                      (row.x + int(r.w * 0.66), row.centery), 15, col, anchor="midleft")
            tag = "in battle" if g["running"] else ("password" if g["password"] else "open")
            blit_text(surf, tag, (row.right - 8, row.centery), 14,
                      Theme.TEXT_DIM if g["running"] else (Theme.WARN if g["password"]
                                                           else Theme.GOOD), anchor="midright")
        y = self.addr_input.rect.centery
        blit_text(surf, "Host address", (c.x, y), 17, Theme.TEXT, anchor="midleft")
        blit_text(surf, "Password", (self.pw_input.rect.x - 10, y), 17, Theme.TEXT,
                  anchor="midright")
        blit_text(surf, "Games on the same network appear by themselves. Over the internet the "
                        "host must forward TCP port %d." % net.GAME_PORT,
                  (c.x, self.addr_input.rect.bottom + 16), 13, Theme.TEXT_DIM, anchor="midleft")


# ---------------------------------------------------------------------------
# lobby
# ---------------------------------------------------------------------------

_SLOT_KINDS = (("open", "Open"), ("closed", "Closed"), ("ai:easy", "AI - Easy"),
               ("ai:normal", "AI - Normal"), ("ai:hard", "AI - Hard"))


class LobbyScene(OverlayMenu):
    """The room before the battle: the New Game screen for several people
    (player table, map options, seed, live map preview) with the encrypted
    chat next to it.  The host sets the map and the slots, everybody picks
    their own faction and team; the guests see the same screen read-only."""

    title = "Multiplayer Game"
    window_size = (1240, 680)
    #: seconds after the last change before a new preview map is requested
    DEBOUNCE = 0.25

    def __init__(self, app, session: net.Session):
        from .preview import PreviewCache
        self.session = session
        self.log: List[Tuple[str, tuple]] = []
        self.chat_input: Optional[TextInput] = None
        self.seed_input: Optional[TextInput] = None
        self.start_button: Optional[Button] = None
        #: the guests' copies of the map option widgets: drawn, never clicked
        self.readonly: list = []
        self._sig = None
        self.handed_over = False
        self.started = False
        self.address = lan_address() if session.is_host else ""
        self.t = 0.0
        cache = getattr(app, "preview_cache", None)
        if cache is None:
            cache = PreviewCache()
            try:
                app.preview_cache = cache        # shared with the New Game screen
            except AttributeError:
                pass
        self.cache = cache
        #: the host's hand-made maps (section 120)
        self.own_maps = own_maps() if session.is_host else []
        self._own_key: tuple = (None, None, None)
        self._want = None
        self._key = None
        self._debounce = 0.0
        self._shown: Optional[pygame.Surface] = None
        self.L: dict = {}
        super().__init__(app)
        if session.is_host:
            self._say("Game created. Others on your network find it under MULTIPLAYER.",
                      Theme.TEXT_DIM)

    # -- helpers -------------------------------------------------------------
    def _say(self, line: str, color=Theme.TEXT) -> None:
        self.log.append((line, tuple(color)))
        del self.log[:-200]

    def _signature(self):
        s = self.session
        return (repr(s.lobby), s.my_slot, getattr(s, "state", "lobby"), self.size)

    def options(self) -> dict:
        return self.session.lobby.get("options") or {}

    def slots(self) -> list:
        return self.session.lobby.get("slots") or []

    def custom(self) -> Optional[dict]:
        """The hand-made map the lobby is set to (a custommap dict)."""
        own = self.options().get("custom_map")
        return self.session.custom_map if own else None

    def used(self) -> list:
        """The slots that become players (in player order)."""
        return [sl for sl in self.slots() if sl["kind"] in ("human", "ai")]

    def num_players(self) -> int:
        return max(2, len(self.used()))

    def seed(self) -> Optional[int]:
        try:
            return int(self.options().get("seed"))
        except (TypeError, ValueError):
            return None

    def colors(self) -> list:
        """The in-game colour of every player (rows and preview markers)."""
        if self.options().get("custom_map"):        # (one per start: closed slots stay empty)
            return slot_colors([sl["faction"] if sl["kind"] in ("human", "ai") else None
                                for sl in self.slots()], self.seed())
        facs = [sl["faction"] for sl in self.used()]
        facs += ["random"] * (2 - len(facs))
        return slot_colors(facs, self.seed())

    def map_key(self):
        """Preview cache key of the lobby's map (None before the lobby arrived)."""
        from .preview import custom_key, make_key
        o = self.options()
        if o.get("custom_map"):
            d, res = self.custom(), o.get("resources", "mid")
            if d is None:
                return None
            if self._own_key[0] is not d or self._own_key[1] != res:
                self._own_key = (d, res, custom_key(d, res))
            return self._own_key[2]
        seed = self.seed()
        if seed is None or o.get("map_size") not in MAP_SIZES:
            return None
        return make_key(seed, o["map_size"], self.num_players(), o.get("resources", "mid"),
                        o.get("map_type", "mixed"), o.get("water", "normal"))

    def preview_state(self):
        """("none" | "pending" | "error" | "ready", map or error text)."""
        if self._want is None:
            return "none", None
        if self._debounce > 0 or self._key != self._want:
            return "pending", None
        m = self.cache.get(self._key)
        if m is not None:
            return "ready", m
        err = self.cache.error(self._key)
        return ("error", err) if err else ("pending", None)

    # -- layout ----------------------------------------------------------------
    def build(self) -> None:
        self.ui.clear()
        self.readonly = []
        s = self.session
        host = s.is_host
        o = self.options()
        c = self.content_rect()
        L = self.L = {}
        self._sig = self._signature()
        btn_h = 40
        bottom = c.bottom - btn_h - 12
        H = bottom - c.y
        # right column: map preview, two caption lines, the chat
        R = int(c.w * 0.34)
        P = max(150, min(R, H - 250))
        rx = c.right - R
        L["preview"] = pygame.Rect(rx + (R - P) // 2, c.y, P, P)
        L["caption"] = pygame.Rect(rx, c.y + P + 2, R, 18)
        L["water_cap"] = pygame.Rect(rx, c.y + P + 21, R, 18)
        chat_top = c.y + P + 44 + 22
        L["chat_hdr"] = pygame.Rect(rx, chat_top - 22, R, 22)
        L["chat"] = pygame.Rect(rx, chat_top, R, max(40, bottom - chat_top - 36))
        old = self.chat_input
        self.chat_input = TextInput((rx, L["chat"].bottom + 4, R, 32),
                                    old.value if old else "", max_len=net.MAX_CHAT,
                                    placeholder="Press Enter to write a message")
        self.chat_input.focused = old.focused if old else False
        # left column: the player table, then the map options (as in New Game)
        x = c.x
        lw = rx - 24 - x
        base = 30 + 18 + 6 * 30 + 12 + 4 * 38
        extra = max(0, H - base)
        row_h = 30 + min(10, extra // 12)
        extra -= 6 * (row_h - 30)
        opt_h = 38 + min(10, extra // 6)
        extra -= 4 * (opt_h - 38)
        gap = 12 + extra
        y = c.y
        L["players_hdr"] = pygame.Rect(x, y, lw, 30)
        y += 30
        kind_w, team_w = 132, 104
        kind_x = x + lw - kind_w
        team_x = kind_x - 10 - team_w
        fac_x = x + 34 + 170
        fac_w = team_x - 10 - fac_x
        L["col_hdr"] = pygame.Rect(x, y, lw, 18)
        L["fac_col"] = pygame.Rect(fac_x, y, fac_w, 18)
        L["team_col"] = pygame.Rect(team_x, y, team_w, 18)
        L["kind_col"] = pygame.Rect(kind_x, y, kind_w, 18)
        y += 18
        slots = self.slots()
        teams = [(i, f"Team {i + 1}") for i in range(max(2, len(slots)))]
        rows = []
        for i in range(MAX_PLAYERS):
            ry = y + i * row_h
            rows.append(pygame.Rect(x, ry, lw, row_h))
            if i >= len(slots):
                continue
            sl = slots[i]
            if sl["kind"] in ("human", "ai") and (i == s.my_slot or (host and sl["kind"] == "ai")):
                self.ui.add(Dropdown((fac_x, ry + 1, fac_w, row_h - 2), "", FACTION_CHOICES,
                                     sl["faction"], lambda v, i=i: self._set_attr(i, faction=v),
                                     label_w=0))
                self.ui.add(Dropdown((team_x, ry + 1, team_w, row_h - 2), "", teams, sl["team"],
                                     lambda v, i=i: self._set_attr(i, team=v), label_w=0))
            if host and i > 0:
                if sl["kind"] == "human":
                    self.ui.add(Button((kind_x, ry + 1, kind_w, row_h - 2), "REMOVE",
                                       lambda i=i: s.set_slot(i, "open"), size=14,
                                       tooltip="Remove this player from the game"))
                else:
                    cur = "ai:" + (sl["difficulty"] or "normal") if sl["kind"] == "ai" \
                        else sl["kind"]
                    self.ui.add(Dropdown((kind_x, ry + 1, kind_w, row_h - 2), "", _SLOT_KINDS, cur,
                                         lambda v, i=i: self._set_kind(i, v), label_w=0))
        L["rows"] = rows
        y += MAX_PLAYERS * row_h
        L["sep"] = pygame.Rect(x, y + gap // 2, lw, 1)
        y += gap

        def add(w, tip=""):
            if tip:
                w.tooltip = tip
            if host:
                self.ui.add(w)
            else:
                self.readonly.append(w)
            return w

        def opt(key):
            return lambda v: s.set_option(key, v)
        wh = opt_h - 6
        own = o.get("custom_map")
        L["size_row"] = pygame.Rect(x, y, lw, wh)
        if not own:
            add(Segmented((x, y, lw, wh), "Map size",
                          [(k, f"{k.title()} {v}") for k, v in MAP_SIZES.items()],
                          o.get("map_size"), opt("map_size"), label_w=100))
        y += opt_h
        half = (lw - 20) // 2
        x2 = x + half + 20
        maps = self.own_maps
        if own and not any(d["name"] == own["name"] for d in maps):
            maps = maps + ([self.custom()] if self.custom() else [])
        add(map_type_dropdown((x, y, half, wh), ("own", own["name"]) if own else o.get("map_type"),
                              self._set_map_type, maps))
        L["water_row"] = pygame.Rect(x2, y, x + lw - x2, wh)
        if not own:
            add(Dropdown((x2, y, x + lw - x2, wh), "Water",
                         [(k, WATER_NAMES.get(k, k.title())) for k in WATER_LEVELS],
                         o.get("water"), opt("water"), tooltip=WATER_TIP, label_w=80))
        y += opt_h
        add(Segmented((x, y, half, wh), "Resources", [(k, k.title()) for k in RESOURCE_LEVELS],
                      o.get("resources"), opt("resources"), label_w=100))
        add(Segmented((x2, y, x + lw - x2, wh), "Weather",
                      [(k, WEATHER_NAMES.get(k, k.title())) for k in WEATHERS], o.get("weather"),
                      opt("weather"), label_w=80), WEATHER_TIP)
        y += opt_h
        add(Toggle((x, y, half, wh), "Fog of war", bool(o.get("fog_of_war", True)),
                   opt("fog_of_war"),
                   tooltip="Off: the whole map is visible from the start."))
        L["seed_label"] = pygame.Rect(x2, y, 80, wh)
        in_w = max(80, x + lw - x2 - 80 - 8 - 118)
        L["seed_value"] = pygame.Rect(x2 + 80, y, in_w, wh)
        old = self.seed_input
        self.seed_input = None
        if host:
            typing = old is not None and old.focused
            self.seed_input = self.ui.add(TextInput(
                L["seed_value"], old.value if typing else str(o.get("seed", "")), 9,
                numeric=True, on_change=opt("seed"), placeholder="seed"))
            self.seed_input.focused = typing
            bx = x2 + 80 + in_w + 8
            self.ui.add(Button((bx, y, x + lw - bx, wh), "RANDOMISE", self._randomise, size=14,
                               tooltip="Roll a new map seed"))
        by = c.bottom - btn_h
        self.ui.add(Button((c.x, by, 150, btn_h), "LEAVE", self.back, size=18))
        self.start_button = None
        sw = 0
        if host:
            sw = 250
            self.start_button = self.ui.add(Button((c.right - sw, by, sw, btn_h),
                                                   "START THE BATTLE", self._start,
                                                   style="primary", size=20))
        L["status"] = pygame.Rect(c.x + 166, by, c.w - 166 - (sw + 16 if sw else 0), btn_h)

    def _set_attr(self, i: int, faction=None, team=None) -> None:
        s = self.session
        if s.is_host:
            s.set_slot_attr(i, faction, team)
        else:
            s.set_my(faction, team)

    def _set_kind(self, i: int, v: str) -> None:
        kind, _, dif = str(v).partition(":")
        self.session.set_slot(i, kind, dif or "normal")

    def _set_map_type(self, v) -> None:
        own = next((d for d in self.own_maps if v == ("own", d["name"])), None)
        if own is None:
            self.session.set_option("map_type", v)
        elif not self.session.set_custom_map(own):
            self._say(f"{own['name']} has only {len(own['starts'])} starts.", Theme.WARN)
            self._sig = None                    # (the list shows the old choice again)

    def _randomise(self) -> None:
        if self.seed_input is not None:
            self.seed_input.focused = False
        self.session.set_option("seed", random.randrange(1, 999999))

    def _start(self) -> None:
        ok, why = self.session.can_start()
        if not ok:
            self._say(why, Theme.WARN)
            return
        self.session.start()

    def back(self) -> None:
        self.session.close()
        self.app.pop()

    def on_exit(self) -> None:
        if not self.handed_over:
            self.session.close()
        if not self.started:                # (the loading screen takes over the map)
            self.cache.release(self._key)

    # -- events ------------------------------------------------------------------
    def _send_chat(self) -> None:
        msg = net.clean_chat(self.chat_input.value)
        self.chat_input.value = ""
        if msg:
            self.session.chat(msg)

    def handle_event(self, ev) -> None:
        ci = self.chat_input
        seed = self.seed_input
        if ev.type == pygame.KEYDOWN and self.ui.popup() is not None:
            self.ui.handle_event(ev)         # an open list takes every key
            return
        if ev.type == pygame.KEYDOWN and seed is not None and seed.focused:
            seed.handle_event(ev)            # typing the seed (Enter / Esc leave it)
            return
        if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if ci.focused:
                self._send_chat()
            ci.focused = True
            return
        if ev.type == pygame.KEYDOWN and ci.focused and ev.key != pygame.K_ESCAPE:
            ci.handle_event(ev)
            return
        if ev.type == pygame.MOUSEBUTTONDOWN:
            ci.handle_event(ev)
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            if ci.focused:
                ci.focused = False
                return
            self.app.push(ConfirmScene(self.app, "Leave the lobby?",
                                       "The game closes for everybody." if self.session.is_host
                                       else "You leave this game.", self._leave))
            return
        self.ui.handle_event(ev)

    def _leave(self) -> None:
        # (the confirm dialog popped itself: this scene is on top again)
        self.back()

    # -- update --------------------------------------------------------------------
    def update(self, dt: float) -> None:
        super().update(dt)
        self.t += dt
        self.chat_input.update(dt)
        if not self.quiet:                  # (stands still: much cheaper to draw)
            self.app.backdrop.update(dt, self.size)
        s = self.session
        s.pump()
        while s.events:
            ev = s.events.popleft()
            if ev[0] == "chat":
                self._say(f"{ev[1]}: {ev[2]}")
                if self.app.sound and ev[1] != s.player_name:
                    self.app.sound.play("click", 0.6)
            elif ev[0] == "info":
                self._say(ev[1], Theme.TEXT_DIM)
            elif ev[0] == "error":
                self.handed_over = True
                s.close()
                self.app.pop()
                self.app.push(MessageScene(self.app, "Multiplayer", ev[1]))
                return
            elif ev[0] == "start":
                self.handed_over = self.started = True
                self.app.start_network_game(s)
                return
        if self._signature() != self._sig and self.ui.popup() is None:
            self.build()
        if self.start_button is not None:
            ok, why = s.can_start()
            self.start_button.enabled = ok
            self.start_button.tooltip = why
        # the map preview follows the lobby
        want = self.map_key()
        if want != self._want:
            self._want = want
            self._debounce = self.DEBOUNCE
        if self._debounce > 0:
            self._debounce -= dt
            if self._debounce <= 0:
                self._request()
        elif self._key is not None and not self.cache.pending(self._key) \
                and self.cache.get(self._key) is None and not self.cache.error(self._key):
            self._request()                  # dropped from the cache meanwhile

    def _request(self) -> None:
        self._debounce = 0.0
        want = self._want
        if want is None:
            self.cache.release(self._key)
        self._key = None if want is None else self.cache.request(*want)

    @property
    def quiet(self) -> bool:
        """The map is still being generated: draw less often, so that it gets the time."""
        return self.preview_state()[0] == "pending"

    # -- drawing ---------------------------------------------------------------------
    def draw(self, surf) -> None:
        self.app.backdrop.draw(surf)
        surf.blit(dim_overlay(surf.get_size(), 150), (0, 0))
        self.content = draw_window(surf, self.window_rect(), self.title)
        self.draw_content(surf, self.content)
        self.chat_input.draw(surf)
        self.ui.draw(surf)              # pop-ups above the chat field
        self.ui.draw_tooltip(surf, self.app.mouse_pos)

    def draw_content(self, surf, c) -> None:
        from .preview import draw_start_marker
        s = self.session
        state = getattr(s, "state", "lobby")
        if not s.is_host and state != "lobby":
            blit_text(surf, "Connecting" + "." * (1 + int(self.app.time * 2) % 3), c.center, 20,
                      Theme.TEXT_DIM, anchor="center")
            return
        L = self.L
        host = s.is_host
        o = self.options()
        slots = self.slots()
        cols = self.colors()
        # header: the game's name, the size limit, the host's address
        hdr = L["players_hdr"]
        tr = blit_text(surf, fit_text(s.lobby.get("name") or "", hdr.w // 2, 17, True),
                       (hdr.x, hdr.y + 13), 17, Theme.AMBER, bold=True, anchor="midleft")
        hint = f"{len(slots)} players max on a {o.get('map_size', '')} map"
        if o.get("custom_map"):
            hint = f"a map with {len(slots)} starts"
            draw_set_by_map(surf, L["size_row"], "Map size",
                            f"{str(o.get('map_size')).title()} {o['custom_map']['size']}", 100)
            draw_set_by_map(surf, L["water_row"], "Water", "", 80)
        right = hdr.right
        if self.address:
            port = "" if s.port == net.GAME_PORT else f":{s.port}"
            ar = blit_text(surf, f"Your address: {self.address}{port}", (hdr.right, hdr.y + 13),
                           14, Theme.TEXT_DIM, anchor="midright")
            right = ar.x - 12
        blit_text(surf, fit_text(hint, max(10, right - tr.right - 14), 14),
                  (tr.right + 14, hdr.y + 13), 14, Theme.TEXT_DIM, anchor="midleft")
        hy = L["col_hdr"].centery
        for text, px in (("PLAYER", L["col_hdr"].x + 34), ("FACTION", L["fac_col"].x + 2),
                         ("TEAM", L["team_col"].x + 2), ("SLOT", L["kind_col"].x + 2)):
            blit_text(surf, text, (px, hy), 12, Theme.AMBER_DIM, bold=True, anchor="midleft")
        fac_names = dict(FACTION_CHOICES)
        kinds = dict(_SLOT_KINDS)
        name_w = L["fac_col"].x - 12 - (hdr.x + 34)
        k = 0
        for i, row in enumerate(L["rows"]):
            cy = row.centery
            sl = slots[i] if i < len(slots) else None
            if sl is None or sl["kind"] not in ("human", "ai"):
                pygame.draw.circle(surf, (70, 64, 56), (row.x + 13, cy), 10, 1)
                blit_text(surf, str(i + 1), (row.x + 13, cy), 12, (96, 90, 80), anchor="center")
                if sl is None:
                    msg = "" if i != len(slots) else "this map has no more starts" \
                        if o.get("custom_map") else \
                        "more players need a larger map (Medium 4, Large+ 6)"
                elif sl["kind"] == "open":
                    msg = "open - waiting for a player"
                else:
                    msg = "closed"
                blit_text(surf, msg, (row.x + 34, cy), 14, (110, 102, 90), anchor="midleft")
                if sl is not None and not host:
                    blit_text(surf, kinds.get(sl["kind"], ""), (L["kind_col"].x + 8, cy), 14,
                              (110, 102, 90), anchor="midleft")
                continue
            if k % 2 == 0:
                surf.blit(dim_overlay((row.w, row.h), 60), row)
            j = i if o.get("custom_map") else k     # (a hand-made map: slot = start)
            draw_start_marker(surf, (row.x + 13, cy), 10, cols[j] if j < len(cols) and cols[j] else
                              Theme.TEXT_DIM, j + 1)
            k += 1
            mine = i == s.my_slot
            if sl["kind"] == "human":
                label, col = sl["name"] + ("  (you)" if mine else ""), \
                    (Theme.AMBER if mine else Theme.TEXT)
            else:
                label, col = "Computer", Theme.INFO
            blit_text(surf, fit_text(label, name_w, 17, mine), (row.x + 34, cy), 17, col,
                      bold=mine, anchor="midleft")
            if not (mine or (host and sl["kind"] == "ai")):
                blit_text(surf, fac_names.get(sl["faction"], "Random"),
                          (L["fac_col"].x + 8, cy), 15, Theme.TEXT_DIM, anchor="midleft")
                blit_text(surf, f"Team {sl['team'] + 1}", (L["team_col"].x + 8, cy), 15,
                          Theme.TEXT_DIM, anchor="midleft")
            if i == 0:
                kind = "Host"
            elif sl["kind"] == "ai":
                kind = "" if host else kinds.get("ai:" + (sl["difficulty"] or "normal"), "AI")
            else:
                kind = "" if host else "Player"
            if kind:
                blit_text(surf, kind, (L["kind_col"].x + 8, cy), 14, Theme.TEXT_DIM,
                          anchor="midleft")
        sep = L["sep"]
        pygame.draw.line(surf, Theme.AMBER_DIM, sep.topleft, sep.topright)
        for w in self.readonly:
            w.draw(surf)
        sl_ = L["seed_label"]
        blit_text(surf, "Seed", (sl_.x, sl_.centery), 17, Theme.TEXT, anchor="midleft")
        if not host:
            sv = L["seed_value"]
            surf.blit(inset_panel(sv.w, sv.h), sv)
            blit_text(surf, str(o.get("seed", "")), (sv.x + 10, sv.centery), 17, Theme.TEXT_DIM,
                      anchor="midleft")
        self._draw_preview(surf)
        self._draw_chat(surf)
        # status line between the buttons
        st = L["status"]
        if host:
            ok, why = s.can_start()
            text = self._summary() if ok else why
        else:
            text = self._summary() + " - waiting for the host to start"
        blit_text(surf, fit_text(text, st.w, 15), st.center, 15, Theme.TEXT_DIM, anchor="center")

    def _summary(self) -> str:
        used = self.used()
        humans = sum(1 for sl in used if sl["kind"] == "human")
        ais = len(used) - humans
        teams = len({sl["team"] for sl in used})
        parts = [f"{humans} player{'s' if humans != 1 else ''}"]
        if ais:
            parts.append(f"{ais} AI{'s' if ais != 1 else ''}")
        text = " + ".join(parts) + (f" in {teams} teams" if teams < len(used) else
                                    " - everybody against everybody")
        o = self.options()
        if o.get("weather") == "sandstorm":
            text += " - sandstorms"
        if not o.get("fog_of_war", True):
            text += " - no fog of war"
        return text

    def _draw_chat(self, surf) -> None:
        s = self.session
        cr = self.L["chat"]
        hd = self.L["chat_hdr"]
        blit_text(surf, "ENCRYPTED CHAT", (hd.x, hd.centery), 14, Theme.GOOD, bold=True,
                  anchor="midleft")
        codes = [s.safety] if not s.is_host else sorted(
            {p.safety for p in s.peers.values() if p.joined and p.safety})
        if codes and codes[0]:
            blit_text(surf, fit_text("code: " + " / ".join(codes[:2]), hd.w - 150, 12),
                      (hd.right, hd.centery), 12, Theme.TEXT_DIM, anchor="midright")
        surf.blit(inset_panel(cr.w, cr.h), cr)
        lines: List[Tuple[str, tuple]] = []
        for line, col in self.log[-40:]:
            for part in wrap_text(line, cr.w - 18, 14):
                lines.append((part, col))
        rows = max(1, (cr.h - 8) // 18)
        for j, (part, col) in enumerate(lines[-rows:]):
            blit_text(surf, part, (cr.x + 9, cr.y + 5 + j * 18), 14, col)

    def _draw_preview(self, surf) -> None:
        from .preview import WATER_CAPTION, caption, water_caption
        o = self.options()
        fr = self.L["preview"]
        surf.blit(inset_panel(fr.w, fr.h), fr)
        inner = fr.inflate(-8, -8)
        state, val = self.preview_state()
        n = self.num_players()
        if o.get("custom_map"):
            n = len(self.slots())
        img = None
        if state == "ready":
            img = self.cache.surface(self._key, inner.w, self.colors(), n)
        if img is not None:
            surf.blit(img, inner)
            self._shown = img
        else:
            old = self._shown
            if old is not None and old.get_size() == inner.size:
                surf.blit(old, inner)
                surf.blit(dim_overlay(inner.size, 170), inner)
            cx, cy = inner.center
            if state == "error":
                blit_text(surf, "Map generation failed", (cx, cy), 16, Theme.BAD, bold=True,
                          anchor="center")
            elif state != "none":
                for j in range(8):
                    br = 0.25 + 0.75 * (((j - self.t * 8.0) % 8) / 8.0)
                    col = tuple(int(v * br) for v in Theme.AMBER)
                    pygame.draw.circle(surf, col, (int(cx + 16 * math.cos(j * math.pi / 4)),
                                                   int(cy - 14 + 16 * math.sin(j * math.pi / 4))),
                                       3)
                blit_text(surf, "Generating" + "." * (1 + int(self.t * 3) % 3),
                          (cx - 46, cy + 18), 16, Theme.AMBER, bold=True, anchor="midleft")
                blit_text(surf, GENERATING_NOTE, (cx, cy + 38), 13, Theme.TEXT_DIM,
                          anchor="center")
        cap = self.L["caption"]
        text1 = caption(o.get("map_size", "medium"), o.get("map_type", "mixed"), n)
        own = self.custom()
        if own is not None:
            text1 = f"{own['name']} - {summary(own)}"
        blit_text(surf, fit_text(text1, cap.w, 14), cap.center, 14, Theme.TEXT, anchor="center")
        wc = self.L["water_cap"]
        if state == "ready":
            text2, col = water_caption(getattr(val, "water", o.get("water", "normal")),
                                       getattr(val, "water_layout", "")), WATER_CAPTION
        else:
            text2, col = water_caption(o.get("water", "normal"), ""), Theme.TEXT_DIM
        if text2 and own is None:
            blit_text(surf, fit_text(text2, wc.w, 14), wc.center, 14, col, anchor="center")


# ---------------------------------------------------------------------------
# in-game menu
# ---------------------------------------------------------------------------

class NetPauseScene(OverlayMenu):
    """Esc in a network game: the battle goes on behind this menu."""

    title = "Menu"
    window_size = (380, 340)

    def build(self) -> None:
        self.ui.clear()
        c = self.content_rect()
        items = [("RESUME", self.back, "primary"),
                 ("SETTINGS", lambda: self.app.push(SettingsScene(self.app)), "normal"),
                 ("LEAVE THE GAME", self._leave, "danger")]
        y = c.y + 6
        for label, cb, style in items:
            self.ui.add(Button((c.x + 10, y, c.w - 20, 46), label, cb, style=style, size=17))
            y += 56

    def _leave(self) -> None:
        self.app.push(ConfirmScene(self.app, "Leave the game?",
                                   "The battle goes on without you; a computer player takes "
                                   "over your base.", self.app.go_main_menu))

    def draw_content(self, surf, c) -> None:
        r = self.window_rect()
        blit_text(surf, "The game is not paused", (r.centerx, r.bottom - 22), 14, Theme.TEXT_DIM,
                  anchor="center")


# ---------------------------------------------------------------------------
# the networked battle
# ---------------------------------------------------------------------------

class NetGameScene(GameScene):
    """A battle played over the network (see the module docstring)."""

    runs_in_background = True

    def __init__(self, app, world, ais, terrain, meta, session: net.Session):
        super().__init__(app, world, ais, terrain, meta)
        self.session = session
        self.sim = world
        self.world = WorldProxy(world, self._send)
        self._allowed = command_names(world)
        self.chat_open = False
        self.chat_text = ""
        self.chat_scope = "team"
        #: [age, text, colour]
        self.chat_log: List[list] = []
        #: {"x", "y", "kind", "pid", "age"}
        self.pings: List[dict] = []
        self._ended = False
        self._blink = 0.0
        if hasattr(session, "conn"):
            session.conn.send({"t": "ready"})
        self.notify(HINT, "info")

    # -- commands ------------------------------------------------------------
    def _send(self, name: str, args, kwargs) -> None:
        if not self.sim.players[self.pid].defeated and not self.session.closed:
            try:
                self.session.send_cmd(name, args, kwargs)
            except (TypeError, ValueError):
                traceback.print_exc()         # an order that cannot travel is dropped

    def player_name(self, pid: int) -> str:
        players = self.sim.players
        return players[pid].label if 0 <= pid < len(players) else "?"

    def has_human_ally(self) -> bool:
        info = self.session.start_info or {}
        players = info.get("players") or []
        return any(i != self.pid and not players[i].get("ai")
                   for i in self.session.allies(self.pid) if i < len(players))

    def _run_command(self, cmd) -> None:
        if len(cmd) == 4 and cmd[1] == "_left":
            self._player_left(cmd[0])
            return
        snd = self.sound
        own = snd is not None and cmd and cmd[0] == self.pid
        before = snd.order_snapshot(self.sim, self.input.selection, self.pid) if own else None
        apply_command(self.sim, cmd, self._allowed)
        if own:
            snd.acknowledge(self.sim, before, self.input.selection, self.pid)

    def _player_left(self, pid) -> None:
        """A player's connection is gone: a computer player takes over (the
        same on every computer, in the same tick)."""
        players = self.sim.players
        if isinstance(pid, bool) or not isinstance(pid, int) or not 0 <= pid < len(players):
            return
        p = players[pid]
        if p.is_ai:
            return
        name = p.label
        p.is_ai = True
        p.difficulty = "normal"
        if not p.defeated:
            ai = make_ai(self.sim, pid, "normal")
            if ai is not None:
                self.ais.append(ai)
        self.say(f"{name} left the game - a computer player takes over", Theme.WARN)

    def _player_defeated(self, pid) -> None:
        if pid == self.pid and not self.sim.game_over:
            # the battle is not decided yet: stay and watch (and chat)
            self.notify("Your base has been destroyed - you can watch the battle go on", "bad")
            return
        super()._player_defeated(pid)

    # -- simulation ------------------------------------------------------------
    def sim_tick(self):
        w, s = self.sim, self.session
        turn = None
        if w.tick % net.TURN_TICKS == 0:
            turn = w.tick // net.TURN_TICKS
            if s.is_host and s.need_sync:
                self._host_sync(turn)
                w = self.sim
            if not s.can_run(turn):
                return False
            if turn % net.HASH_EVERY == 0:
                s.report_hash(turn, world_hash(w))
            for cmd in s.commands_for(turn):
                self._run_command(cmd)
            s.forget_before(turn - 60)
        super().sim_tick()
        if self.sim.tick % net.TURN_TICKS == 0:
            s.turn_done(self.sim.tick // net.TURN_TICKS - 1)
        return True

    def _host_sync(self, turn: int) -> None:
        doc = net._json_safe(snapshot(self.sim, self.ais))
        self.session.send_sync(turn, doc)
        self._load(doc)

    def _load(self, doc: dict) -> None:
        """Continue from a copy of the host's world (a resync)."""
        world, ais = restore(doc)
        self.sim = world
        self.world = WorldProxy(world, self._send)
        self.ais = ais
        self._ai_failed = set()
        self.renderer.set_world(world)
        self.terrain.map = world.map
        self.camera.set_map(world.map)
        self.input.selection = {i for i in self.input.selection if world.get(i) is not None}

    def _pump(self) -> bool:
        """Network traffic and its events; False once the game is over for us."""
        s = self.session
        s.pump()
        while s.events:
            ev = s.events.popleft()
            kind = ev[0]
            if kind == "gchat":
                _k, pid, scope, msg = ev
                col = self.sim.players[pid].color if 0 <= pid < len(self.sim.players) \
                    else Theme.TEXT
                tag = "[ALL]" if scope == "all" else "[TEAM]"
                self.say(f"{tag} {self.player_name(pid)}: {msg}", col)
            elif kind == "ping":
                _k, pid, x, y, pk = ev
                self.pings.append({"x": x, "y": y, "kind": pk, "pid": pid, "age": 0.0})
                del self.pings[:-12]
                self.say(f"{self.player_name(pid)} {PING_TEXT[pk]}", PING_COLORS[pk])
                if self.sound is not None:
                    self.sound.play("missile_incoming" if pk == "help" else "build_complete", 0.5)
            elif kind == "sync":
                self._load(ev[2])
                self.notify("Connection resynchronised", "info")
            elif kind == "error" and not self._ended:
                self._ended = True
                self.app.go_main_menu()
                self.app.push(MessageScene(self.app, "Multiplayer", ev[1]))
                return False
        if s.is_host and s.desyncs and getattr(self, "_seen_desyncs", 0) != s.desyncs:
            self._seen_desyncs = s.desyncs
            self.notify("Connection resynchronised", "info")
        return True

    def _catch_up(self) -> None:
        """Behind the host (a slow frame, a long load)?  Simulate faster."""
        lag = self.session.ready_turn * net.TURN_TICKS - self.sim.tick
        if lag > 2 * net.TURN_TICKS:
            self.acc += min(lag - net.TURN_TICKS, 4) * SIM_DT

    def update(self, dt: float) -> None:
        if not self._pump():
            return
        self._catch_up()
        self._age(dt)
        super().update(dt)

    def update_background(self, dt: float) -> None:
        """A menu is open on top: the battle must go on all the same."""
        if not self._pump():
            return
        self._catch_up()
        self._age(dt)
        self.acc += max(0.0, min(dt, 0.25))
        steps = 0
        while self.acc >= SIM_DT - 1e-9 and steps < 5:
            if self.sim_tick() is False:
                self.acc = min(self.acc, SIM_DT)
                break
            self.acc -= SIM_DT
            steps += 1
        self.process_world_events()
        self.effects.update(dt)
        self.hud.update(dt)

    def _age(self, dt: float) -> None:
        self._blink = (self._blink + dt) % 1.0
        for line in self.chat_log:
            line[0] += dt
        for p in self.pings:
            p["age"] += dt
        self.pings = [p for p in self.pings if p["age"] < PING_LIFETIME]
        del self.chat_log[:-40]

    def on_exit(self) -> None:
        super().on_exit()
        self.session.close()

    # -- chat and markers ----------------------------------------------------------
    def say(self, line: str, color=Theme.TEXT) -> None:
        self.chat_log.append([0.0, line, tuple(color)])

    def open_chat(self, scope: Optional[str] = None) -> None:
        self.chat_open = True
        self.chat_text = ""
        self.chat_scope = scope or ("team" if self.has_human_ally() else "all")
        self.app.keys_down.clear()

    def send_chat(self) -> None:
        msg = net.clean_chat(self.chat_text)
        self.chat_open = False
        self.chat_text = ""
        if msg:
            self.session.game_chat(msg, self.chat_scope)

    def ping_at(self, wx: float, wy: float, kind: str = "attention") -> None:
        self.session.ping(wx, wy, kind)

    def _chat_key(self, ev) -> None:
        if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.send_chat()
        elif ev.key == pygame.K_ESCAPE:
            self.chat_open = False
        elif ev.key == pygame.K_TAB:
            self.chat_scope = "all" if self.chat_scope == "team" else "team"
        elif ev.key == pygame.K_BACKSPACE:
            self.chat_text = self.chat_text[:-1]
        else:
            ch = getattr(ev, "unicode", "") or ""
            if ch and ch.isprintable() and len(self.chat_text) < net.MAX_CHAT:
                self.chat_text += ch

    def _handle_event(self, ev) -> None:
        if self.chat_open:
            if ev.type == pygame.KEYDOWN:
                self._chat_key(ev)
                self.app.keys_down.clear()        # typing must not scroll the map
                return
            if ev.type == pygame.KEYUP:
                return
        elif ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER) \
                    and self.input.target_mode not in ("patrol", "launch"):
                self.open_chat("all" if getattr(ev, "mod", 0) & pygame.KMOD_SHIFT else None)
                return
            if ev.key in (pygame.K_F5, pygame.K_F9):
                self.notify("Network games cannot be saved or loaded", "warn")
                return
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3) and self.app.alt_held():
            kind = "attention" if ev.button == 1 else "help"
            if self.hud.minimap_rect.collidepoint(ev.pos):
                self.ping_at(*self.hud._minimap_world(ev.pos), kind=kind)
                return
            if self.camera.view_rect.collidepoint(ev.pos):
                self.ping_at(*self.camera.screen_to_ground(*ev.pos), kind=kind)
                return
        super()._handle_event(ev)

    def open_pause_menu(self) -> None:
        if self.app.top is self:
            self.input.cancel_placement()
            self.input.cancel_target_mode()
            self.app.push(NetPauseScene(self.app))

    def quick_save(self) -> None:
        self.notify("Network games cannot be saved or loaded", "warn")

    quick_load = quick_save

    # -- drawing -----------------------------------------------------------------------
    def draw(self, surf: pygame.Surface) -> None:
        super().draw(surf)
        self._draw_pings(surf)
        self._draw_chat(surf)
        if self.session.waiting_for:
            vr = self.camera.view_rect
            who = ", ".join(self.session.waiting_for[:3])
            blit_text(surf, f"Waiting for {who}...", (vr.centerx, vr.y + 60), 20, Theme.WARN,
                      bold=True, anchor="center")

    def _draw_pings(self, surf) -> None:
        if not self.pings:
            return
        vr = self.camera.view_rect
        hud = self.hud
        clip = surf.get_clip()
        for p in self.pings:
            col = PING_COLORS[p["kind"]]
            phase = (p["age"] * 1.4) % 1.0
            fade = 1.0 if p["age"] < PING_LIFETIME - 2 else max(0.0, (PING_LIFETIME - p["age"]) / 2)
            # on the battlefield: two expanding rings and a beacon
            sx, sy = self.camera.ground_to_screen(p["x"], p["y"])
            surf.set_clip(vr)
            for k in (0.0, 0.5):
                ph = (phase + k) % 1.0
                rad = int(10 + 46 * ph)
                a = int(230 * (1.0 - ph) * fade)
                ring = pygame.Surface((rad * 2 + 6, rad + 6), pygame.SRCALPHA)
                pygame.draw.ellipse(ring, col + (a,), ring.get_rect().inflate(-4, -4), 3)
                surf.blit(ring, ring.get_rect(center=(sx, sy)))
            if fade > 0.3:
                bob = int(3 * math.sin(p["age"] * 6))
                pygame.draw.polygon(surf, col, [(sx, sy - 6 + bob), (sx - 9, sy - 26 + bob),
                                                (sx + 9, sy - 26 + bob)])
                pygame.draw.polygon(surf, (20, 16, 12), [(sx, sy - 6 + bob), (sx - 9, sy - 26 + bob),
                                                         (sx + 9, sy - 26 + bob)], 2)
                if p["kind"] == "help":
                    blit_text(surf, "!", (sx, sy - 19 + bob), 14, (20, 16, 12), bold=True,
                              anchor="center")
            # on the minimap
            surf.set_clip(hud.minimap_rect)
            mx = hud.minimap_rect.x + hud.mm_off[0] + p["x"] * hud.mm_scale
            my = hud.minimap_rect.y + hud.mm_off[1] + p["y"] * hud.mm_scale
            pygame.draw.circle(surf, col, (int(mx), int(my)), int(3 + 9 * phase), 2)
            pygame.draw.circle(surf, col, (int(mx), int(my)), 2)
        surf.set_clip(clip)

    def _draw_chat(self, surf) -> None:
        vr = self.camera.view_rect
        x, bottom = vr.x + 12, vr.bottom - 44
        if self.chat_open:
            box = pygame.Rect(x, bottom - 30, min(560, vr.w - 24), 30)
            bg = pygame.Surface(box.size, pygame.SRCALPHA)
            bg.fill((12, 10, 8, 210))
            surf.blit(bg, box)
            team = self.chat_scope == "team"
            col = Theme.GOOD if team else Theme.AMBER
            pygame.draw.rect(surf, col, box, 1)
            tag = text("TO TEAM:" if team else "TO ALL:", 15, col, bold=True)
            surf.blit(tag, (box.x + 8, box.centery - tag.get_height() // 2))
            tx = box.x + 16 + tag.get_width()
            shown = self.chat_text
            while shown and text(shown, 16, Theme.TEXT).get_width() > box.right - tx - 12:
                shown = shown[1:]
            img = text(shown, 16, Theme.TEXT) if shown else None
            if img is not None:
                surf.blit(img, (tx, box.centery - img.get_height() // 2))
            if self._blink < 0.55:
                cx = tx + (img.get_width() if img is not None else 0) + 2
                pygame.draw.line(surf, Theme.AMBER, (cx, box.y + 6), (cx, box.bottom - 7), 2)
            blit_text(surf, "Enter: send   Tab: team / all   Esc: cancel",
                      (box.x + 2, box.bottom + 10), 12, Theme.TEXT_DIM, anchor="midleft")
            bottom = box.y - 6
        lines = [ln for ln in self.chat_log if self.chat_open or ln[0] < CHAT_LIFETIME]
        for i, (age, line, col) in enumerate(reversed(lines[-CHAT_LINES:])):
            alpha = 255 if self.chat_open else int(255 * min(1.0, (CHAT_LIFETIME - age) / 2.0))
            img = text(fit_text(line, vr.w - 40, 15, True), 15, col, bold=True, shadow=True)
            plate = pygame.Surface((img.get_width() + 12, img.get_height() + 4), pygame.SRCALPHA)
            plate.fill((12, 10, 8, 130))
            plate.blit(img, (6, 2))
            plate.set_alpha(alpha)
            surf.blit(plate, (x, bottom - (i + 1) * (img.get_height() + 6)))

    def _scroll_keys(self):
        return [] if self.chat_open else super()._scroll_keys()
