"""Application: window, scene stack, main loop, loading and the game scene.

``python main.py [--windowed|--fullscreen] [--seed N] [--quickstart FACTION]
[--difficulty D] [--map-size S] [--players N] [--map-type T] [--weather W]
[--water normal|high|lakes|islands] [--no-sound]``

Structure
---------
:class:`App` owns the window, the :class:`~wasteland.sound.SoundManager`,
the shared :class:`~wasteland.sprites.SpriteBank` and a stack of
:class:`~wasteland.ui_widgets.Scene` objects. Only the top scene receives
events and updates; overlay scenes (pause, settings, ...) are drawn over the
scenes below them, which therefore stay visible but frozen - pausing stops
the simulation.

:meth:`App.step` runs exactly one frame (events -> update -> draw -> flip)
and is what the blocking :meth:`App.run` loop calls; tests drive the app by
posting synthetic pygame events and calling ``step(dt)`` themselves.

:class:`GameScene` runs the fixed-step simulation (accumulator, ``SIM_DT``,
at most ``MAX_SIM_STEPS`` per frame), updates the AI controllers every tick,
drains world events each frame into effects / sound / HUD messages, and draws
the battlefield, the sidebar and the context cursor.

:class:`LoadingScene` builds a game step by step across frames (map, terrain
prerender, sprite warm-up) and redraws its progress bar from the progress
callbacks so the window stays responsive.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
import traceback
from typing import Iterable, List, Optional, Tuple

import pygame

from . import data, saveload
from .camera import Camera
from .hud import Sidebar, sidebar_metrics
from .input import (MINIMAP_TARGET_MODES, SCROLL_CURSORS, TARGET_CURSORS, InputController,
                    draw_cursor)
from .menus import (TIPS, Backdrop, GameOverScene, MainMenuScene, MessageScene, NewGameScene,
                    PauseScene, draw_loading)
from .settings import (DIFFICULTIES, FPS, GAME_TITLE, MAP_SIZES, MAP_TYPES, MAX_PLAYERS,
                       RESOURCE_LEVELS, SIM_DT, TILE, WATER_LEVELS, WEATHERS, UserSettings,
                       max_players, screenshots_dir)
from .music import CombatMeter, MusicPlayer
from .sound import SoundManager
from .ui_widgets import Scene, Theme, Widget, blit_text

#: maximum simulation ticks per rendered frame (avoids the spiral of death)
MAX_SIM_STEPS = 5
#: frames per second of a screen that waits for a map (``Scene.quiet``): every frame takes the
#: interpreter from the generator thread.  Mouse moves are followed at the second rate, any
#: other input is shown at once
QUIET_FPS = 20
QUIET_MOUSE_FPS = 30
#: delay between the game_over event and the victory / defeat screen
GAME_OVER_DELAY = 2.5
#: seconds between two looks for visible fires (crackling ambience)
FIRE_SOUND_EVERY = 0.5
#: input events after which the sound acknowledges new selections / orders
_ACK_EVENTS = (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)


def _finite(v) -> Optional[float]:
    """``float(v)`` if ``v`` is a finite real number (not a bool), else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def sanitize_meta(meta, world) -> dict:
    """Validated copy of a save's / new game's ``meta`` block.

    ``human_pid`` becomes an int index into ``world.players`` (else 0),
    ``camera`` a pair of finite floats (else None) and ``game_time`` a float.
    Hand-edited saves therefore cannot crash the game scene.
    """
    m = dict(meta) if isinstance(meta, dict) else {}
    n = len(getattr(world, "players", []) or [])
    pid = m.get("human_pid", 0)
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 <= pid < max(1, n):
        pid = 0
    m["human_pid"] = pid
    cam = m.get("camera")
    pt = None
    if isinstance(cam, (list, tuple)) and len(cam) == 2:
        x, y = _finite(cam[0]), _finite(cam[1])
        if x is not None and y is not None:
            pt = (x, y)
    m["camera"] = pt
    gt = _finite(m.get("game_time"))
    m["game_time"] = gt if gt is not None else float(getattr(world, "time", 0.0) or 0.0)
    return m


def extra_colors(world) -> List[Tuple[str, Tuple[int, int, int]]]:
    """(faction, colour) pairs of the players whose colour is not their
    faction's (their sprites are rendered separately, section 26)."""
    out = []
    for p in getattr(world, "players", ()):
        col = tuple(getattr(p, "color", ()) or ())
        if p.faction in data.FACTIONS and col and col != tuple(data.FACTIONS[p.faction].color):
            if (p.faction, col) not in out:
                out.append((p.faction, col))
    return out


def sanitize_players(raw, map_size: str, faction: str = "coalition",
                     difficulty: str = "normal", seed: int = 0) -> List[dict]:
    """Validated player slots of a new game (section 26).

    ``raw`` is the New Game screen's list (``{"faction", "ai", "difficulty"}``
    per slot) or None for the classic duel (``faction`` against one AI of the
    other faction at ``difficulty``).  The result has 2..max_players(map_size)
    slots, slot 0 is the human, every faction is concrete and every AI has a
    valid difficulty.  "random" and unknown factions are resolved with
    :func:`world.resolve_faction` from ``seed`` and the slot index - the same
    draw the New Game screen uses for its slot colours.

    A slot ``{"none": True}`` (section 115) stays empty: it is left out and the others
    get their ``"start"``.  One computer player always remains.
    """
    from .world import resolve_faction
    if not isinstance(raw, (list, tuple)) or not raw:
        raw = [{"faction": faction, "ai": False},
               {"faction": data.other_faction(faction) if faction in data.FACTIONS
                else "random", "ai": True, "difficulty": difficulty}]
    cap = max(2, min(MAX_PLAYERS, max_players(map_size)))
    slots = [s if isinstance(s, dict) else {} for s in list(raw)[:cap]]
    while len(slots) < 2:
        slots.append({"faction": "random", "ai": True, "difficulty": difficulty})
    used = [k for k, s in enumerate(slots) if k == 0 or not s.get("none")]
    if len(used) < 2:
        used = [0, 1]
    if len(used) < len(slots):
        out = sanitize_players([dict(slots[k], none=False, faction=resolve_faction(
            slots[k].get("faction"), seed, k)) for k in used], map_size, faction, difficulty, seed)
        for s, k in zip(out, used):
            s["start"] = k
        return out
    out = []
    for i, s in enumerate(slots):
        fac = resolve_faction(s.get("faction"), seed, i)
        # team (section 80): kept when valid, else a team of its own (free-for-all)
        team = s.get("team")
        if isinstance(team, bool) or not isinstance(team, int) or not 0 <= team < len(slots):
            team = i
        if i == 0:
            out.append({"faction": fac, "ai": False, "difficulty": None, "team": team})
            continue
        dif = s.get("difficulty")
        out.append({"faction": fac, "ai": True,
                    "difficulty": dif if dif in DIFFICULTIES else (
                        difficulty if difficulty in DIFFICULTIES else "normal"),
                    "team": team})
    return out


def make_ai(world, pid: int, difficulty: str):
    """Create the AI controller for ``pid`` (None if the AI module is missing)."""
    try:
        from .ai import AIController
    except ImportError as exc:
        print(f"[app] AI unavailable: {exc}", file=sys.stderr)
        return None
    return AIController(world, pid, difficulty)


# ---------------------------------------------------------------------------
# game scene
# ---------------------------------------------------------------------------

class GameScene(Scene):
    """The battlefield: simulation, AI, renderer, sidebar and input."""

    def __init__(self, app, world, ais, terrain, meta: Optional[dict] = None):
        super().__init__(app)
        from .effects import Effects
        from .view import WorldRenderer
        meta = sanitize_meta(meta, world)
        self.world = world
        self.ais = [a for a in (ais or []) if a is not None]
        self.terrain = terrain
        self.pid = meta["human_pid"]
        self.meta = meta
        self.sprites = app.sprites
        self.sound = app.sound
        if self.sound is not None:
            self.sound.human_pid = self.pid
        self.effects = Effects(seed=world.seed)
        self.renderer = WorldRenderer(world, self.sprites, terrain, self.effects)
        W, H = app.screen.get_size()
        sw = sidebar_metrics(H)[0]
        m = world.map
        self.camera = Camera(0, 0, pygame.Rect(0, 0, W - sw, H), m.width * TILE,
                             m.height * TILE)
        self.camera.set_map(m)              # plateaus: ground picking (section 45)
        self.input = InputController(self)
        self.hud = Sidebar(self, pygame.Rect(W - sw, 0, sw, H))
        cam = meta.get("camera")
        if cam is not None:
            self.camera.center_on(cam[0], cam[1])
        else:
            self.input.go_home()
        self.acc = 0.0
        self.frame_dt = 0.0
        self.game_over_t: Optional[float] = None
        self.game_over_shown = False
        self.edge_dir = (0, 0)
        self._fire_sound_t = 0.0
        self._ai_failed: set = set()
        #: calm / combat decision for the background music (see App.update_music)
        self.music_meter = CombatMeter()
        if world.winner is not None or getattr(world, "game_over", False) or \
                world.players[self.pid].defeated:
            # a save of a finished battle (or of a lost free-for-all): show the
            # victory / defeat screen right away instead of resuming it
            self.game_over_t = 0.0

    # ------------------------------------------------------------------
    # helpers used by the HUD / input
    # ------------------------------------------------------------------
    def notify(self, msg: str, kind: str = "info") -> None:
        self.hud.notify(msg, kind)

    def visible_fires(self) -> List[Tuple[float, float]]:
        """Centres of the burning fields the human player can see (sound)."""
        world = self.world
        m = world.map
        out = []
        for f in getattr(world, "fires", ()):
            tx, ty = int(f["x"] // TILE), int(f["y"] // TILE)
            if m.in_bounds(tx, ty) and world.tile_visible(self.pid, tx, ty):
                out.append((f["x"], f["y"]))
        return out

    def open_pause_menu(self) -> None:
        if self.app.top is self:
            self.input.cancel_placement()
            self.input.cancel_target_mode()
            self.app.push(PauseScene(self.app))      # -> on_cover() resets the pointer

    def reset_pointer_state(self) -> None:
        """Drop half-finished mouse interactions (box drag, middle-drag pan,
        minimap drag, pressed sidebar buttons).

        Called whenever the scene loses the mouse: another scene is pushed on
        top (pause menu, game over, message box), the scene is removed, or
        the window loses focus. The matching button release would otherwise
        never arrive and the camera would keep panning / the next click
        would be swallowed.
        """
        self.input.reset_pointer()
        self.hud.reset_pointer()
        self.edge_dir = (0, 0)

    def on_cover(self) -> None:
        self.reset_pointer_state()
        if self.sound is not None:
            self.sound.silence_loops()      # sound hook: no engines under a menu

    def on_exit(self) -> None:
        self.reset_pointer_state()

    def save_meta(self) -> dict:
        """HUD-independent state stored in a save game."""
        cx, cy = self.camera.center
        w = self.world
        return {"human_pid": self.pid, "human_faction": w.players[self.pid].faction,
                "difficulty": str(w.difficulty),
                "map_size": getattr(w, "map_size", "medium"),
                "players": len(w.players), "map_type": getattr(w, "map_type", "mixed"),
                "weather": getattr(w, "weather", "clear"),
                "water": getattr(w, "water", "normal"),
                "seed": w.seed, "camera": [cx, cy], "game_time": w.time}

    def on_resize(self) -> None:
        W, H = self.app.screen.get_size()
        sw = sidebar_metrics(H)[0]
        self.camera.set_view_rect(pygame.Rect(0, 0, W - sw, H))
        self.hud.layout(pygame.Rect(W - sw, 0, sw, H))

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def handle_event(self, ev) -> None:
        snd = self.sound
        if snd is None or ev.type not in _ACK_EVENTS:
            self._handle_event(ev)
            return
        # sound hook: a radio voice / engine rev answers orders and selections
        before = snd.order_snapshot(self.world, self.input.selection, self.pid)
        self._handle_event(ev)
        snd.acknowledge(self.world, before, self.input.selection, self.pid)

    def _handle_event(self, ev) -> None:
        if ev.type == getattr(pygame, "WINDOWFOCUSLOST", -1):
            self.reset_pointer_state()
            return
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                if self.input.cancelable():
                    # Esc first cancels a box drag / building placement / targeting
                    self.input.cancel_all()
                else:
                    self.open_pause_menu()
                return
            if ev.key == pygame.K_F5:
                self.quick_save()
                return
            if ev.key == pygame.K_F9:
                self.quick_load()
                return
            if ev.key in (pygame.K_p, pygame.K_PAUSE, pygame.K_F10):
                self.open_pause_menu()
                return
            if self.hud.handle_event(ev):
                return
            self.input.handle_event(ev)
            return
        if ev.type == pygame.MOUSEMOTION:
            self.hud.handle_event(ev)
            self.input.handle_event(ev)
            return
        if ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            if not self.input.pointer_busy() and self.hud.wants_event(ev):
                self.hud.handle_event(ev)
            else:
                self.input.handle_event(ev)

    def quick_save(self) -> None:
        ok, msg = self.app.save_current_game(saveload.QUICKSAVE, "Quicksave")
        self.notify("Quicksave done" if ok else msg, "good" if ok else "bad")

    def quick_load(self) -> None:
        if saveload.QUICKSAVE not in saveload.saves_by_slot():
            self.notify("No quicksave yet (F5)", "warn")
            return
        self.app.load_saved_game(saveload.QUICKSAVE)

    # ------------------------------------------------------------------
    # simulation
    # ------------------------------------------------------------------
    def _scroll_keys(self):
        """The held keys that scroll the camera: W (STOP FIRING) and D (the
        sniper's DESIGNATE) do not scroll while a unit with that command is
        selected (section 14), just as S (stop) and A (attack) do not."""
        keys = self.app.keys_down
        if pygame.K_w not in keys and pygame.K_d not in keys:
            return keys
        units = self.input.own_units()
        drop = set()
        if any(getattr(u.defn, "can_hold_fire", False) for u in units):
            drop.add(pygame.K_w)
        if any(self.world.designator(u) for u in units):
            drop.add(pygame.K_d)
        return [k for k in keys if k not in drop] if drop else keys

    def sim_tick(self) -> None:
        """Advance the world and the AIs by one fixed step."""
        self.world.update(SIM_DT)
        for ai in self.ais:
            if id(ai) in self._ai_failed:
                continue
            try:
                ai.update(SIM_DT)
            except Exception:          # a broken AI must not take the game down
                self._ai_failed.add(id(ai))
                traceback.print_exc()

    def process_world_events(self) -> List[dict]:
        events = self.world.drain_events()
        self.hud.scan_events(events)
        self.music_meter.observe(events, self.world, self.pid, self.camera.world_rect())
        for ev in events:
            self.effects.handle(ev)
            if self.sound is not None:
                self.sound.handle(ev)
            self.hud.handle_world_event(ev)
            t = ev.get("type")
            if t == "field_depleted":
                try:
                    self.terrain.oil_field_changed(int(ev.get("field_id")))
                except (TypeError, ValueError):
                    pass
            elif t == "player_defeated":
                self._player_defeated(ev.get("pid"))
            elif t == "game_over" and self.game_over_t is None:
                self.game_over_t = GAME_OVER_DELAY
                won = self.world.has_won(self.pid)
                self.notify("Victory!" if won else "Your base has been destroyed", "good" if won else "bad")
        return events

    def _player_defeated(self, pid) -> None:
        """Section 26: an eliminated AI is announced; the human's own defeat
        ends the game for them even while two or more AIs fight on."""
        players = self.world.players
        if not isinstance(pid, int) or not 0 <= pid < len(players):
            return
        if pid == self.pid:
            if self.game_over_t is None:
                self.game_over_t = GAME_OVER_DELAY
                self.notify("Your base has been destroyed", "bad")
        elif not self.world.game_over:
            # (the last opponent falling is announced as the victory)
            self.notify(f"{players[pid].label} has been eliminated", "good")

    def update(self, dt: float) -> None:
        dt = max(0.0, min(dt, 0.25))
        self.frame_dt = dt
        self.acc += dt
        steps = 0
        while self.acc >= SIM_DT - 1e-9 and steps < MAX_SIM_STEPS:
            if self.sim_tick() is False:
                # network game (section 81): the next turn has not arrived yet
                self.acc = min(self.acc, SIM_DT)
                break
            self.acc -= SIM_DT
            steps += 1
        if steps >= MAX_SIM_STEPS:
            self.acc = 0.0          # drop the backlog instead of spiralling
        self.process_world_events()
        self.music_meter.update(dt)
        self.effects.update(dt)
        app = self.app
        self.edge_dir = self.camera.update(dt, app.settings, app.mouse_pos, app.screen.get_size(),
                                           app.mouse_focused(), self._scroll_keys(),
                                           s_scrolls=not self.input.own_units(),
                                           a_scrolls=not self.input.target_actors("attack"))
        if self.sound is not None:
            self.sound.listener = self.camera.world_rect()
            self._fire_sound_t -= dt
            if self._fire_sound_t <= 0.0:
                self._fire_sound_t = FIRE_SOUND_EVERY
                self.sound.fire_ambience(self.visible_fires())
            self.sound.update_world(self.world, self.pid, dt)    # engine / rotor loops
            self.sound.update()
        self.input.update(dt)
        self.hud.update(dt)
        if self.game_over_t is not None and not self.game_over_shown:
            self.game_over_t -= dt
            if self.game_over_t <= 0:
                self.game_over_shown = True
                won = self.world.has_won(self.pid)
                self.app.push(GameOverScene(self.app, won))

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------
    def draw(self, surf: pygame.Surface) -> None:
        inp = self.input
        mp = self.app.mouse_pos
        self.renderer.mouse_world = (self.camera.screen_to_ground(*mp)
                                     if self.camera.view_rect.collidepoint(mp) else None)
        self.renderer.group_labels = inp.group_labels()
        self.renderer.draw(surf, self.camera, self.pid, inp.selection, inp.hover_id,
                           inp.placement_info(), inp.drag_rect)
        inp.draw_overlay(surf)
        vr = self.camera.view_rect
        self.hud.draw_notifications(surf, vr)
        if self.app.top is self and not self.world.players[self.pid].defeated and \
                self.world.players[self.pid].low_power and int(self.hud.time * 2) % 2 == 0:
            # bottom centre: the message ticker owns the top-left corner
            blit_text(surf, "LOW POWER", (vr.centerx, vr.bottom - 14), 18, Theme.BAD, bold=True,
                      anchor="midbottom")
        self.hud.draw(surf)
        if self.app.top is self:
            self.hud.draw_tooltip(surf)
        if self.app.settings.show_fps:
            fps = self.app.clock.get_fps()
            blit_text(surf, f"{fps:5.1f} FPS", (vr.right - 10, vr.y + 8), 14, Theme.TEXT,
                      anchor="topright")

    def cursor_kind(self, pos) -> str:
        if self.camera.dragging:
            return "pan"
        if self.edge_dir != (0, 0):
            return SCROLL_CURSORS.get(tuple(self.edge_dir), "arrow")
        if self.hud.rect.collidepoint(pos):
            if self.hud.minimap_rect.collidepoint(pos) and self.hud.radar_online():
                mode = self.input.target_mode
                if mode == "launch":
                    ok = self.input.missile_target_ok(*self.hud._minimap_world(pos))
                    return "missile" if ok else "missile_off"
                if mode in MINIMAP_TARGET_MODES:
                    return TARGET_CURSORS[mode]
                if self.input.own_units():
                    return "move"
            return "arrow"
        return self.input.cursor_kind(pos)


# ---------------------------------------------------------------------------
# loading scene
# ---------------------------------------------------------------------------

#: loading a new game: the stage shown while the map is still being generated (several candidate
#: maps are compared, section 109) and how far the progress bar is once it is there
FAIR_MAP_STAGE = "Looking for a fair map"
MAP_SHARE = 0.3


class LoadingScene(Scene):
    """Builds a :class:`GameScene` across several frames with a progress bar.

    ``new_game`` is the dict from the New Game screen (faction, difficulty,
    map_size, seed, fog_of_war, resources and, section 26, players, map_type,
    weather - see :meth:`App.start_new_game`); ``loaded`` is
    ``(world, ais, meta)`` from :func:`saveload.load_game`.
    """

    def __init__(self, app, new_game: Optional[dict] = None, loaded=None, net=None):
        super().__init__(app)
        self.new_game = new_game
        self.loaded = loaded
        #: the multiplayer session of a network game (section 81), else None
        self.net = net
        self.stage = "Preparing"
        self.progress = 0.0
        self.tip = random.choice(TIPS)
        self._job = self._work()
        self._last_refresh = 0.0
        self.done = False

    def _set(self, stage: str, progress: float) -> None:
        self.stage = stage
        self.progress = progress

    def _cb(self, lo: float, hi: float):
        def cb(frac: float) -> None:
            self.progress = lo + (hi - lo) * max(0.0, min(1.0, frac))
            now = time.perf_counter()
            if now - self._last_refresh > 1.0 / 30:
                self._last_refresh = now
                if self.net is not None:
                    self.net.pump()          # keep the connection alive while loading
                self.app.refresh()
        return cb

    def _new_map(self, o: dict):
        """The map of a new game, from the preview's background thread: the New Game
        screen or the lobby usually had it drawn already, and while the thread is still
        comparing maps (section 109) the window and the network connection stay alive.
        None if that failed (the world then generates it itself)."""
        from .preview import PreviewCache
        app = self.app
        if o.get("custom_map"):
            from .custommap import MapSource
            return MapSource.from_dict(o["custom_map"]).build(o.get("resources", "mid"))
        cache = getattr(app, "preview_cache", None) or PreviewCache()
        key = cache.request(int(o["seed"]), o.get("map_size", "medium"),
                            o.get("map_players") or len(o.get("players") or ()) or 2,
                            o.get("resources", "mid"),
                            o.get("map_type", "mixed"), o.get("water", "normal"))
        t0 = time.perf_counter()
        while app.running:
            m = cache.take(key, 0.05)
            if m is not None or not cache.pending(key):
                return m
            # (how long it takes is unknown: ever slower towards the end of this step's share)
            k = 1.0 - math.exp((t0 - time.perf_counter()) / 3.0)
            self._set(FAIR_MAP_STAGE, 0.02 + (MAP_SHARE - 0.02) * k)
            if self.net is not None:
                self.net.pump()
            app.refresh()
        return None

    def _work(self):
        from .terrain import TerrainRenderer
        from .world import World
        app = self.app
        if self.new_game is not None:
            o = self.new_game
            self._set("Generating the wasteland", 0.02)
            yield
            game_map = self._new_map(o)
            if not app.running:
                return                      # the window was closed meanwhile
            world = World(int(o["seed"]), o.get("map_size", "medium"),
                          o.get("faction", "coalition"), o.get("difficulty", "normal"),
                          bool(o.get("fog_of_war", True)), _map=game_map,
                          resources=o.get("resources", "mid"),
                          players=o.get("players"), map_type=o.get("map_type", "mixed"),
                          weather=o.get("weather", "clear"), water=o.get("water", "normal"),
                          map_players=o.get("map_players"))
            ais = [make_ai(world, p.id, p.difficulty or world.difficulty)
                   for p in world.players if p.is_ai]
            meta = {"human_pid": 0}
            if self.net is not None:
                meta["human_pid"] = self.net.pid
                for p, nick in zip(world.players, self.net.player_names()):
                    if not p.is_ai:
                        p.nick = nick
        else:
            world, ais, meta = self.loaded
        lo = MAP_SHARE if self.new_game is not None else 0.08
        self._set("Surveying the terrain", lo)
        yield
        terrain = TerrainRenderer(world.map)
        self._set("Rendering terrain", lo + 0.05)
        yield
        terrain.prerender_all(self._cb(lo + 0.05, 0.6))
        terrain.minimap_base(sidebar_metrics(app.screen.get_height())[1])
        if getattr(world.map, "bridges", None) and hasattr(app.sprites, "warm_bridges"):
            # section 32: the standing and fallen looks of the map's bridges
            app.sprites.warm_bridges(world.map.bridges)
        if not app.sprites_ready:
            self._set("Building 3D models", 0.6)
            yield
            app.sprites.warmup(progress_cb=self._cb(0.6, 0.92))
            app.sprites_ready = True
            app.sprites._app_warm = True
        extra = extra_colors(world)
        if extra and hasattr(app.sprites, "warm_colors"):
            # free-for-all: the trims of the players beyond the two faction colours
            self._set("Painting the war machines", 0.92)
            yield
            app.sprites.warm_colors(extra, progress_cb=self._cb(0.92, 0.94))
        self._set("Deploying forces", 0.94)
        yield
        if self.net is not None:
            from .multiplayer import NetGameScene
            game = NetGameScene(app, world, ais, terrain, meta, self.net)
        else:
            game = GameScene(app, world, ais, terrain, meta)
        game.hud.warm_icons()
        self._set("Ready", 1.0)
        yield
        self.done = True
        app.set_root(game)
        if self.loaded is not None:
            game.notify("Game loaded", "good")
        else:
            game.notify("Construct a power plant, a refinery and an oil rig", "info")
            from .menus import WATER_HINTS
            hint = WATER_HINTS.get(getattr(world, "water", "normal"))
            if hint:
                game.notify(hint, "info")

    def update(self, dt: float) -> None:
        self.app.backdrop.update(dt, self.app.screen.get_size())
        if self.done:
            return
        if self.net is not None:
            self.net.pump()
            if self.net.closed:
                self.done = True
                self.app.go_main_menu()
                self.app.push(MessageScene(self.app, "Multiplayer", self.net.error
                                           or "The connection was lost."))
                return
        try:
            next(self._job)
        except StopIteration:
            self.done = True
        except Exception as exc:       # damaged save / failed generation: back to the menu
            traceback.print_exc()
            self.done = True
            what = "load the saved game" if self.loaded is not None else "start the game"
            self.app.go_main_menu()
            self.app.push(MessageScene(self.app, "Cannot load game" if self.loaded is not None
                                       else "Cannot start game",
                                       f"Could not {what} ({exc.__class__.__name__})."))

    def draw(self, surf) -> None:
        draw_loading(surf, self.app.backdrop, self.stage, self.progress, self.tip)


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------

ICON_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon", "icon.png")


def _window_icon() -> pygame.Surface:
    """The window / taskbar icon (the artwork is drawn by ``tools/make_icon.py``)."""
    return pygame.transform.smoothscale(pygame.image.load(ICON_FILE), (64, 64))


def _own_taskbar_entry():
    """Windows groups a script under python.exe and shows Python's icon on the
    taskbar unless the program names itself."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("WastelandCommand.Game")
    except (AttributeError, OSError):
        pass


class App:
    """Window + scene stack + main loop (see module docstring)."""

    def __init__(self, argv: Optional[Iterable[str]] = None, settings: Optional[UserSettings] = None,
                 sprites=None, enable_sound: bool = True):
        self.args = parse_args(list(argv) if argv is not None else [])
        pygame.init()
        self.settings = settings if settings is not None else UserSettings.load()
        if self.args.windowed:
            self.settings.fullscreen = False
        elif self.args.fullscreen:
            self.settings.fullscreen = True
        # both before the window opens: some systems keep the first icon they see
        _own_taskbar_entry()
        try:
            pygame.display.set_icon(_window_icon())
        except (pygame.error, OSError):
            pass                    # a missing icon must not stop the game
        self.screen = self._create_window()
        pygame.display.set_caption(GAME_TITLE)
        pygame.mouse.set_visible(False)
        self.clock = pygame.time.Clock()
        self.sound: Optional[SoundManager] = None
        if enable_sound and not self.args.no_sound:
            # the effects load from the cache / synthesise in a background thread
            self.sound = SoundManager(self.settings.sfx_volume, background=True)
            if not self.sound.enabled:
                self.sound = None
        Widget.click_hook = (lambda: self.sound.play("click", 0.7)) if self.sound else None
        # background music: needs the mixer the effects opened (see music.py)
        self.music: Optional[MusicPlayer] = None
        if self.sound is not None:
            self.music = MusicPlayer(self.settings.music_volume)
        self.backdrop = Backdrop()
        self.scenes: List[Scene] = []
        self.running = True
        self.time = 0.0
        self.keys_down: set = set()
        self.mods = 0
        self.mouse_pos = (self.screen.get_width() // 2, self.screen.get_height() // 2)
        self.force_mouse_focus: Optional[bool] = None
        self._sprites = sprites
        self.sprites_ready = bool(getattr(sprites, "_app_warm", False))
        self.last_faction = "coalition"
        self.show_cursor = True
        self._shot_pending = False      # F12 pressed: save the next drawn frame
        self._shot_note = ("", 0.0)     # text, shown until (app time)
        self._drawn_at = 0.0            # (perf_counter) when the last frame was drawn
        self._rate = QUIET_FPS          # how soon a quiet screen is due (raised by input)
        if self.args.quickstart:
            fac = self.args.quickstart if self.args.quickstart in data.FACTIONS else "coalition"
            self.last_faction = fac
            dif = self.args.difficulty or self.settings.difficulty
            size = self.args.map_size or self.settings.map_size
            opts = {"faction": fac, "difficulty": dif, "map_size": size,
                    "resources": self.args.resources or self.settings.resources,
                    "map_type": self.args.map_type or self.settings.map_type,
                    "weather": self.args.weather or self.settings.weather,
                    "water": self.args.water or getattr(self.settings, "water", "normal"),
                    "seed": self.args.seed if self.args.seed is not None
                    else random.randrange(1, 999999),
                    "fog_of_war": self.settings.fog_of_war}
            if self.args.map:
                from .custommap import MapError, MapSource, size_name
                try:
                    opts["custom_map"] = MapSource.load(self.args.map).to_dict()
                    opts["map_size"] = size = size_name(opts["custom_map"]["size"])
                except MapError as exc:
                    raise SystemExit(f"{self.args.map}: {exc}")
            if self.args.players:
                # free-for-all quickstart: the human plus N-1 AIs of random factions
                n = max(2, min(int(self.args.players), max_players(size)))
                opts["players"] = [{"faction": fac, "ai": False}] + [
                    {"faction": "random", "ai": True, "difficulty": dif} for _ in range(n - 1)]
            self.start_new_game(opts)
        else:
            self.push(MainMenuScene(self))

    # ------------------------------------------------------------------
    # window
    # ------------------------------------------------------------------
    def _create_window(self) -> pygame.Surface:
        w, h = (int(v) for v in self.settings.resolution)
        w, h = max(1024, w), max(600, h)
        flags = pygame.FULLSCREEN if self.settings.fullscreen else 0
        try:
            return pygame.display.set_mode((w, h), flags)
        except pygame.error:
            self.settings.fullscreen = False
            return pygame.display.set_mode((w, h))

    def apply_display_settings(self) -> None:
        """Re-create the window from the settings and re-layout every scene."""
        self.screen = self._create_window()
        pygame.mouse.set_visible(False)
        for s in self.scenes:
            s.on_resize()

    @property
    def sprites(self):
        """The shared SpriteBank (created lazily; needs the display)."""
        if self._sprites is None:
            from .sprites import SpriteBank
            self._sprites = SpriteBank()
        return self._sprites

    @sprites.setter
    def sprites(self, bank) -> None:
        self._sprites = bank

    # ------------------------------------------------------------------
    # input state
    # ------------------------------------------------------------------
    def shift_held(self) -> bool:
        return bool(self.keys_down & {pygame.K_LSHIFT, pygame.K_RSHIFT}) or \
            bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)

    def ctrl_held(self) -> bool:
        return bool(self.keys_down & {pygame.K_LCTRL, pygame.K_RCTRL}) or \
            bool(pygame.key.get_mods() & pygame.KMOD_CTRL)

    def alt_held(self) -> bool:
        return bool(self.keys_down & {pygame.K_LALT, pygame.K_RALT}) or \
            bool(pygame.key.get_mods() & pygame.KMOD_ALT)

    def mouse_focused(self) -> bool:
        """Does the window have mouse focus (edge scrolling)?"""
        if self.force_mouse_focus is not None:
            return self.force_mouse_focus
        return bool(pygame.mouse.get_focused())

    # ------------------------------------------------------------------
    # scene stack
    # ------------------------------------------------------------------
    @property
    def top(self) -> Optional[Scene]:
        return self.scenes[-1] if self.scenes else None

    @property
    def game(self) -> Optional[GameScene]:
        """The current game scene, if one is on the stack."""
        for s in reversed(self.scenes):
            if isinstance(s, GameScene):
                return s
        return None

    def push(self, scene: Scene) -> None:
        if self.top is not None:
            self.top.on_cover()
        self.scenes.append(scene)
        scene.on_enter()

    def pop(self) -> None:
        if self.scenes:
            s = self.scenes.pop()
            s.on_exit()
        if self.top is not None:
            self.top.on_enter()

    def set_root(self, scene: Scene) -> None:
        """Replace the whole stack with ``scene``."""
        while self.scenes:
            self.scenes.pop().on_exit()
        self.push(scene)

    # ------------------------------------------------------------------
    # actions used by the menus
    # ------------------------------------------------------------------
    def quit(self) -> None:
        self.running = False

    def go_main_menu(self) -> None:
        if self.sound:
            self.sound.stop_all()
        self.set_root(MainMenuScene(self))

    def open_new_game(self) -> None:
        self.push(NewGameScene(self))

    def open_multiplayer(self) -> None:
        """The game browser: host or join a network game (section 81)."""
        from .multiplayer import MultiplayerScene
        self.push(MultiplayerScene(self))

    def start_network_game(self, session) -> None:
        """Load the battle the lobby's host just started."""
        from .multiplayer import game_options
        self.set_root(LoadingScene(self, new_game=game_options(session.start_info or {}, session.custom_map),
                                   net=session))

    def open_new_game_from_game(self) -> None:
        self.go_main_menu()
        self.open_new_game()

    def start_new_game(self, options: dict) -> None:
        """Start loading a new game with the New Game screen options."""
        self.set_root(LoadingScene(self, new_game=self.new_game_options(options)))

    @staticmethod
    def new_game_options(options: dict) -> dict:
        """Validated copy of the New Game options (also legacy dicts with only
        faction / difficulty): seed, sizes, map type, weather, water and the
        ``players`` slot list (see :func:`sanitize_players`; "random"
        factions are resolved from the seed, so the result is deterministic
        and matches the New Game screen's slot colours).  ``faction`` becomes
        slot 0's faction and ``difficulty`` the hardest AI's (save meta)."""
        from .world import resolve_faction
        o = dict(options)
        try:
            o["seed"] = int(o["seed"])
        except (KeyError, TypeError, ValueError):
            o["seed"] = random.randrange(1, 999999)
        if o.get("difficulty") not in DIFFICULTIES:
            o["difficulty"] = "normal"
        own = o.pop("custom_map", None)
        if own is not None:                 # a hand-made map (section 120)
            from .custommap import MapError, checked, size_name
            try:
                own = o["custom_map"] = checked(own)
                o["map_size"], o["map_type"], o["water"] = \
                    size_name(own["size"]), own["map_type"], "normal"
            except MapError as exc:
                print(f"[app] map not used: {exc}", file=sys.stderr)
                own = None
        if o.get("map_size") not in MAP_SIZES:
            o["map_size"] = "medium"
        if o.get("resources") not in RESOURCE_LEVELS:
            o["resources"] = "mid"
        if o.get("map_type") not in MAP_TYPES:
            o["map_type"] = "mixed"
        if o.get("weather") not in WEATHERS:
            o["weather"] = "clear"
        if o.get("water") not in WATER_LEVELS:
            o["water"] = "normal"
        if o.get("faction") not in data.FACTIONS:
            o["faction"] = resolve_faction("random", o["seed"], 0) \
                if o.get("faction") == "random" else "coalition"
        raw = o.get("players")
        if own and isinstance(raw, (list, tuple)):
            raw = list(raw)[:len(own["starts"])]
        players = sanitize_players(raw, o["map_size"], o["faction"], o["difficulty"], o["seed"])
        #: starts of the map: empty slots (section 115) keep theirs
        o["map_players"] = max(len(players), min(max_players(o["map_size"]), len(raw))
                               if isinstance(raw, (list, tuple)) else 0,
                               len(own["starts"]) if own else 0)
        o["players"] = players
        o["faction"] = players[0]["faction"]
        o["difficulty"] = max((p["difficulty"] for p in players[1:]),
                              key=DIFFICULTIES.index, default=o["difficulty"])
        return o

    def load_saved_game(self, slot) -> bool:
        """Load a save; on failure show a message and stay where we are."""
        try:
            loaded = saveload.load_game(slot)
        except saveload.SaveError as exc:
            self.push(MessageScene(self, "Cannot load game", str(exc)))
            return False
        if self.sound:
            self.sound.stop_all()
        self.set_root(LoadingScene(self, loaded=loaded))
        return True

    def save_current_game(self, slot, name: str = ""):
        """Save the running game; returns ``(ok, message)``."""
        game = self.game
        if game is None:
            return False, "No game in progress"
        if game.world.winner is not None or getattr(game.world, "game_over", False):
            return False, "The battle is over - nothing to save"
        if game.world.players[game.pid].defeated:
            return False, "You have been defeated - nothing to save"
        meta = game.save_meta()
        if name:
            meta["name"] = name
        try:
            saveload.save_game(slot, game.world, game.ais, meta)
        except saveload.SaveError as exc:
            return False, str(exc)
        return True, "Game saved"

    # ------------------------------------------------------------------
    # loop
    # ------------------------------------------------------------------
    def dispatch(self, ev) -> None:
        """Track input state and hand the event to the top scene."""
        if ev.type == pygame.QUIT:
            self.running = False
            return
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_F12:          # everywhere: game, menus, chat box
                if ev.key not in self.keys_down:
                    self._shot_pending = True
                self.keys_down.add(ev.key)
                return
            self.keys_down.add(ev.key)
        elif ev.type == pygame.KEYUP:
            self.keys_down.discard(ev.key)
        elif ev.type == getattr(pygame, "WINDOWFOCUSLOST", -1):
            self.keys_down.clear()
        if hasattr(ev, "pos") and ev.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN,
                                              pygame.MOUSEBUTTONUP):
            self.mouse_pos = (int(ev.pos[0]), int(ev.pos[1]))
        top = self.top
        if top is not None:
            top.handle_event(ev)

    def draw(self) -> None:
        surf = self.screen
        if not self.scenes:
            surf.fill((0, 0, 0))
            return
        i = len(self.scenes) - 1
        while i > 0 and self.scenes[i].overlay:
            i -= 1
        for s in self.scenes[i:]:
            s.draw(surf)
        if self.show_cursor:
            kind = self.top.cursor_kind(self.mouse_pos) if self.top else "arrow"
            draw_cursor(surf, kind, self.mouse_pos, self.time)

    def step(self, dt: Optional[float] = None) -> bool:
        """Run one frame; ``dt`` defaults to the real frame time. Returns ``running``.
        In real time a :attr:`Scene.quiet` screen leaves most pictures out."""
        real = dt is None
        if dt is None:
            dt = self.clock.tick(FPS) / 1000.0
        else:
            self.clock.tick()
        self.time += dt
        for ev in pygame.event.get():
            self._rate = max(self._rate, QUIET_MOUSE_FPS if ev.type == pygame.MOUSEMOTION else FPS)
            self.dispatch(ev)
            if not self.running:
                return False
        if self.force_mouse_focus is None and pygame.mouse.get_focused():
            # the OS cursor position is the freshest (events can lag a frame)
            self.mouse_pos = pygame.mouse.get_pos()
        top = self.top
        if top is None:
            self.running = False
            return False
        top.update(dt)
        for s in self.scenes[:-1]:
            if getattr(s, "runs_in_background", False):
                s.update_background(dt)     # a network game goes on under a menu
        self.update_music(dt)
        now = time.perf_counter()
        if real and self._rate < FPS and self.top is not None and self.top.quiet \
                and now - self._drawn_at < 1.0 / self._rate - 0.002:
            return self.running
        self._drawn_at, self._rate = now, QUIET_FPS
        self.draw()
        if self._shot_pending:
            self._shot_pending = False
            self.save_screenshot()
        self._draw_shot_note()
        pygame.display.flip()
        return self.running

    def save_screenshot(self) -> Optional[str]:
        """Write the frame just drawn as a PNG (F12); returns its path or None."""
        path = None
        try:
            stem = os.path.join(screenshots_dir(), time.strftime("wasteland_%Y-%m-%d_%H-%M-%S"))
            path, n = stem + ".png", 1
            while os.path.exists(path):         # several within one second
                n += 1
                path = f"{stem}_{n}.png"
            pygame.image.save(self.screen, path)
            msg = f"Screenshot saved: {path}"
        except (OSError, pygame.error) as exc:
            path, msg = None, f"Screenshot failed: {exc}"
        self._shot_note = (msg, self.time + 3.0)
        return path

    def _draw_shot_note(self) -> None:
        """The confirmation, drawn after the capture so it is never in a picture."""
        msg, until = self._shot_note
        if msg and self.time < until:
            blit_text(self.screen, msg, (12, self.screen.get_height() - 12), 14,
                      Theme.BAD if "failed" in msg else Theme.GOOD, anchor="bottomleft")

    def refresh(self) -> None:
        """Redraw now (used from long loading callbacks); handles QUIT."""
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.MOUSEMOTION:
                self.mouse_pos = (int(ev.pos[0]), int(ev.pos[1]))
        self.draw()
        pygame.display.flip()

    def run(self) -> None:
        """Blocking main loop."""
        while self.running:
            self.step()
        self.settings.save()
        if self.music is not None:
            self.music.shutdown()

    # ------------------------------------------------------------------
    # background music
    # ------------------------------------------------------------------
    def update_music(self, dt: float) -> None:
        """Pick the music for the current scene: the title theme in the
        menus, calm / combat (from the game's CombatMeter) in a game - the
        loading screen already leads into it - and quieter while a menu or
        result screen covers the battlefield."""
        m = self.music
        if m is None:
            return
        game = self.game
        if game is None:
            m.set_mood("calm" if isinstance(self.top, LoadingScene) else "menu")
            m.set_duck(1.0)
        else:
            m.set_mood(game.music_meter.mood)
            m.set_duck(1.0 if self.top is game else 0.55)
        m.update(dt)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def parse_args(argv: List[str]) -> argparse.Namespace:
    """Command-line options (see ``python main.py --help``)."""
    p = argparse.ArgumentParser(
        prog="main.py", description=f"{GAME_TITLE} - a post-apocalyptic real-time strategy game.",
        epilog="Without options the game opens the main menu. Settings and save games are "
               "stored in ~/.wasteland_command (override with the WASTELAND_HOME variable).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--windowed", action="store_true", help="start in a window")
    g.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    p.add_argument("--quickstart", metavar="FACTION", default=None, choices=data.FACTION_IDS,
                   help="skip the menus and start a game as 'coalition' or 'raiders'")
    p.add_argument("--seed", type=int, default=None, help="map seed for --quickstart (default: random)")
    p.add_argument("--difficulty", choices=DIFFICULTIES, default=None,
                   help="AI difficulty for --quickstart (default: from settings)")
    p.add_argument("--resources", choices=RESOURCE_LEVELS, default=None,
                   help="oil on the map for --quickstart (default: from settings)")
    p.add_argument("--map-size", dest="map_size", choices=tuple(MAP_SIZES), default=None,
                   help="map size for --quickstart (default: from settings)")
    p.add_argument("--players", type=int, default=None, metavar="N",
                   help=f"players for --quickstart, you included (2..{MAX_PLAYERS}, limited by "
                        "the map size; default: a duel)")
    p.add_argument("--map-type", dest="map_type", choices=MAP_TYPES, default=None,
                   help="map type for --quickstart (default: from settings)")
    p.add_argument("--map", metavar="FILE", default=None,
                   help="map file made with the editor for --quickstart")
    p.add_argument("--weather", choices=WEATHERS, default=None,
                   help="weather for --quickstart (default: from settings)")
    p.add_argument("--water", choices=WATER_LEVELS, default=None,
                   help="water level for --quickstart: high: rivers and bridges; lakes: "
                        "great lakes and rivers; islands: one island per player, airlift "
                        "only (default: from settings)")
    p.add_argument("--no-sound", dest="no_sound", action="store_true", help="disable audio")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Start the game (``python main.py``)."""
    app = App(sys.argv[1:] if argv is None else argv)
    try:
        app.run()
    finally:
        pygame.quit()
