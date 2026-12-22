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
import socket
import struct
import traceback
import zlib
from typing import List, Optional, Tuple

import pygame

from . import data, net
from .app import GameScene, make_ai
from .menus import ConfirmScene, MessageScene, OverlayMenu, SettingsScene
from .settings import (DIFFICULTIES, MAP_SIZES, MAP_TYPES, RESOURCE_LEVELS, SIM_DT, WATER_LEVELS,
                       WEATHERS)
from .ui_widgets import (Button, Dropdown, TextInput, Theme, Toggle, WidgetGroup, blit_text,
                         fit_text, inset_panel, text, wrap_text)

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


def game_options(info: dict) -> dict:
    """The host's start message as :class:`app.LoadingScene` options."""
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
_OPTION_ROWS = (("map_size", "Map size", [(k, k.capitalize()) for k in MAP_SIZES]),
                ("map_type", "Landscape", [(k, k.capitalize()) for k in MAP_TYPES]),
                ("water", "Water", [(k, k.capitalize()) for k in WATER_LEVELS]),
                ("resources", "Resources", [(k, k.capitalize()) for k in RESOURCE_LEVELS]),
                ("weather", "Weather", [(k, k.capitalize()) for k in WEATHERS]))


class LobbyScene(OverlayMenu):
    """The room before the battle, for the host and for the guests."""

    title = "Game Lobby"
    window_size = (980, 660)
    SLOT_H = 36

    def __init__(self, app, session: net.Session):
        self.session = session
        self.log: List[Tuple[str, tuple]] = []
        self.chat_input: Optional[TextInput] = None
        self._sig = None
        self.handed_over = False
        self.address = lan_address() if session.is_host else ""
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

    # -- layout ----------------------------------------------------------------
    def build(self) -> None:
        self.ui.clear()
        s = self.session
        c = self.content_rect()
        self._sig = self._signature()
        left_w = int(c.w * 0.58)
        self.slots_rect = pygame.Rect(c.x, c.y + 22, left_w, 6 * self.SLOT_H + 6)
        self.opts_rect = pygame.Rect(c.x + left_w + 16, c.y + 22, c.w - left_w - 16,
                                     self.slots_rect.h)
        chat_top = self.slots_rect.bottom + 30
        self.chat_rect = pygame.Rect(c.x, chat_top, c.w, max(60, c.bottom - 56 - 40 - chat_top))
        old = self.chat_input
        self.chat_input = TextInput((c.x, self.chat_rect.bottom + 6, c.w, 32),
                                    old.value if old else "", max_len=net.MAX_CHAT,
                                    placeholder="Press Enter to write a message")
        self.chat_input.focused = old.focused if old else False
        slots = s.lobby.get("slots") or []
        n = len(slots)
        teams = [(i, f"Team {i + 1}") for i in range(n)]
        x0 = self.slots_rect.x + 6
        w_fac, w_team, w_kind = 150, 100, 118
        x_kind = self.slots_rect.right - 6 - w_kind
        x_team = (x_kind - 8 if s.is_host else self.slots_rect.right - 6) - w_team
        x_fac = x_team - 8 - w_fac
        self.name_w = x_fac - x0 - 40
        self._slot_cols = (x0, x_fac, x_team, x_kind)
        for i, sl in enumerate(slots):
            y = self.slots_rect.y + 4 + i * self.SLOT_H
            mine = i == s.my_slot
            used = sl["kind"] in ("human", "ai")
            if used and (mine or (s.is_host and sl["kind"] == "ai")):
                self.ui.add(Dropdown((x_fac, y, w_fac, 30), "", FACTION_LABELS, sl["faction"],
                                     lambda v, i=i: self._set_attr(i, faction=v), label_w=0))
                self.ui.add(Dropdown((x_team, y, w_team, 30), "", teams, sl["team"],
                                     lambda v, i=i: self._set_attr(i, team=v), label_w=0))
            if s.is_host and i > 0:
                if sl["kind"] == "human":
                    self.ui.add(Button((x_kind, y, w_kind, 30), "REMOVE",
                                       lambda i=i: s.set_slot(i, "open"), size=14))
                else:
                    cur = "ai:" + (sl["difficulty"] or "normal") if sl["kind"] == "ai" \
                        else sl["kind"]
                    self.ui.add(Dropdown((x_kind, y, w_kind, 30), "", _SLOT_KINDS, cur,
                                         lambda v, i=i: self._set_kind(i, v), label_w=0))
        if s.is_host:
            o = s.lobby["options"]
            r = self.opts_rect
            for j, (key, label, choices) in enumerate(_OPTION_ROWS):
                self.ui.add(Dropdown((r.x + 6, r.y + 4 + j * 34, r.w - 12, 30), label, choices,
                                     o.get(key), lambda v, key=key: s.set_option(key, v),
                                     label_w=110))
            self.ui.add(Toggle((r.x + 6, r.y + 4 + 5 * 34, r.w - 12, 30), "Fog of war",
                               bool(o.get("fog_of_war", True)),
                               lambda v: s.set_option("fog_of_war", v)))
        by = c.bottom - 46
        self.ui.add(Button((c.x, by, 200, 44), "LEAVE", self.back, size=18))
        self.start_button = None
        if s.is_host:
            self.start_button = Button((c.right - 260, by, 260, 44), "START THE BATTLE",
                                       self._start, style="primary", size=18)
            self.ui.add(self.start_button)

    def _set_attr(self, i: int, faction=None, team=None) -> None:
        s = self.session
        if s.is_host:
            s.set_slot_attr(i, faction, team)
        else:
            s.set_my(faction, team)

    def _set_kind(self, i: int, v: str) -> None:
        kind, _, dif = str(v).partition(":")
        self.session.set_slot(i, kind, dif or "normal")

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

    # -- events ------------------------------------------------------------------
    def _send_chat(self) -> None:
        msg = net.clean_chat(self.chat_input.value)
        self.chat_input.value = ""
        if msg:
            self.session.chat(msg)

    def handle_event(self, ev) -> None:
        ci = self.chat_input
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
        self.chat_input.update(dt)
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
                self.handed_over = True
                self.app.start_network_game(s)
                return
        if self._signature() != self._sig and not any(w.popup_open for w in self.ui.widgets):
            self.build()
        if self.start_button is not None:
            ok, why = s.can_start()
            self.start_button.enabled = ok
            self.start_button.tooltip = why

    # -- drawing ---------------------------------------------------------------------
    def draw(self, surf) -> None:
        self.app.backdrop.draw(surf)
        super().draw(surf)
        self.chat_input.draw(surf)
        self.ui.draw(surf)              # pop-ups above the chat field

    def draw_content(self, surf, c) -> None:
        s = self.session
        lobby = s.lobby
        state = getattr(s, "state", "lobby")
        if not s.is_host and state != "lobby":
            blit_text(surf, "Connecting" + "." * (1 + int(self.app.time * 2) % 3), c.center, 20,
                      Theme.TEXT_DIM, anchor="center")
            return
        blit_text(surf, fit_text(lobby.get("name") or "", self.slots_rect.w, 15, True),
                  (c.x, c.y + 8), 15, Theme.AMBER, bold=True, anchor="midleft")
        blit_text(surf, "MAP", (self.opts_rect.x, c.y + 8), 15, Theme.AMBER, bold=True,
                  anchor="midleft")
        for r in (self.slots_rect, self.opts_rect, self.chat_rect):
            surf.blit(inset_panel(r.w, r.h), r)
        x0, x_fac, x_team, x_kind = self._slot_cols
        fac_names = dict(FACTION_LABELS)
        for i, sl in enumerate(lobby.get("slots") or []):
            cy = self.slots_rect.y + 4 + i * self.SLOT_H + 15
            mine = i == s.my_slot
            blit_text(surf, str(i + 1), (x0 + 8, cy), 15, Theme.TEXT_DIM, anchor="center")
            if sl["kind"] == "human":
                label, col = sl["name"] + ("  (you)" if mine else ""), Theme.TEXT
            elif sl["kind"] == "ai":
                label, col = f"AI ({(sl['difficulty'] or 'normal').capitalize()})", Theme.INFO
            else:
                label, col = ("Open" if sl["kind"] == "open" else "Closed"), Theme.TEXT_DISABLED
            blit_text(surf, fit_text(label, self.name_w, 16, mine), (x0 + 26, cy), 16, col,
                      bold=mine, anchor="midleft")
            if sl["kind"] in ("human", "ai") and not (mine or (s.is_host and sl["kind"] == "ai")):
                blit_text(surf, fac_names.get(sl["faction"], "Random"), (x_fac + 8, cy), 15,
                          Theme.TEXT_DIM, anchor="midleft")
                blit_text(surf, f"Team {sl['team'] + 1}", (x_team + 8, cy), 15, Theme.TEXT_DIM,
                          anchor="midleft")
        o = lobby.get("options") or {}
        r = self.opts_rect
        if not s.is_host:
            rows = [(label, str(o.get(key, "")).capitalize()) for key, label, _c in _OPTION_ROWS]
            rows.append(("Fog of war", "On" if o.get("fog_of_war", True) else "Off"))
            for j, (label, value) in enumerate(rows):
                cy = r.y + 19 + j * 34
                blit_text(surf, label, (r.x + 12, cy), 16, Theme.TEXT_DIM, anchor="midleft")
                blit_text(surf, value, (r.x + 122, cy), 16, Theme.TEXT, anchor="midleft")
        elif self.address:
            port = "" if s.port == net.GAME_PORT else f":{s.port}"
            blit_text(surf, f"Your address: {self.address}{port}", (r.right, c.y + 8), 14,
                      Theme.TEXT_DIM, anchor="midright")
        # chat
        cr = self.chat_rect
        lock = "ENCRYPTED CHAT"
        codes = [s.safety] if not s.is_host else sorted(
            {p.safety for p in s.peers.values() if p.joined and p.safety})
        blit_text(surf, lock, (cr.x, cr.y - 12), 15, Theme.GOOD, bold=True, anchor="midleft")
        if codes and codes[0]:
            blit_text(surf, "safety code: " + " / ".join(codes[:3]), (cr.right, cr.y - 12), 13,
                      Theme.TEXT_DIM, anchor="midright")
        lines: List[Tuple[str, tuple]] = []
        for line, col in self.log[-40:]:
            for part in wrap_text(line, cr.w - 20, 15):
                lines.append((part, col))
        rows = max(1, (cr.h - 10) // 19)
        for j, (part, col) in enumerate(lines[-rows:]):
            blit_text(surf, part, (cr.x + 10, cr.y + 6 + j * 19), 15, col)
        if not s.is_host:
            blit_text(surf, "Waiting for the host to start", (c.right, c.bottom - 24), 15,
                      Theme.TEXT_DIM, anchor="midright")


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
