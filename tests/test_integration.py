"""End-to-end integration tests: the real App driven by synthetic input events.

These tests play a short game exactly like a player would - through posted
pygame mouse / keyboard events and ``App.step`` - and check that every module
(menus, HUD, input, world, AI, renderer, save/load) works together.
"""
import math
import os
import subprocess
import sys

import pygame
import pytest

from wasteland import data, saveload
from wasteland.app import App, GameScene
from wasteland.settings import SIM_DT, TILE, UserSettings
from wasteland.ui_widgets import Dropdown
from wasteland.view import WorldRenderer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Player:
    """Drives an :class:`App` with real pygame events (headless)."""

    def __init__(self, argv=("--windowed", "--no-sound"), sprites=None):
        self.app = App(list(argv), settings=UserSettings(), sprites=sprites)
        self.app.force_mouse_focus = False
        self.pos = (500, 300)

    # -- raw input -----------------------------------------------------------
    def step(self, n=1, dt=1 / 60):
        for _ in range(n):
            self.app.step(dt)

    def move(self, pos):
        self.pos = (int(pos[0]), int(pos[1]))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=self.pos, rel=(0, 0),
                                             buttons=(0, 0, 0)))
        self.step()

    def click(self, pos, button=1):
        self.move(pos)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=self.pos, button=button))
        self.step()
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=self.pos, button=button))
        self.step(2)

    def drag(self, a, b, button=1):
        self.move(a)
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=self.pos, button=button))
        self.step()
        for i in range(1, 6):
            self.move((a[0] + (b[0] - a[0]) * i / 5, a[1] + (b[1] - a[1]) * i / 5))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=self.pos, button=button))
        self.step(2)

    def key(self, k, mod=0):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod, unicode="", scancode=0))
        self.step()
        pygame.event.post(pygame.event.Event(pygame.KEYUP, key=k, mod=mod, unicode="", scancode=0))
        self.step(2)

    def press(self, label):
        for w in self.app.top.ui.widgets:
            if getattr(w, "label", None) == label:
                assert w.enabled, label
                self.click(w.rect.center)
                return
        raise AssertionError(f"no button {label} in {type(self.app.top).__name__}")

    # -- game helpers -----------------------------------------------------------
    @property
    def game(self):
        return self.app.game

    @property
    def world(self):
        return self.app.game.world

    def wait_game(self):
        for _ in range(400):
            if isinstance(self.app.top, GameScene):
                self.step(2)
                return self.app.top
            self.step()
        raise AssertionError("game did not load")

    def fast_forward(self, seconds):
        g = self.game
        for i in range(int(seconds / SIM_DT)):
            g.sim_tick()
            if i % 15 == 14:
                g.process_world_events()
                g.hud.update(0.5)
                g.input.update(0.5)
                g.effects.update(0.5)
                self.step(1, dt=0.0)
        g.process_world_events()

    def screen_of(self, e):
        return self.game.camera.world_to_screen(e.x, e.y, getattr(e, "z", 0.0))

    def select(self, e):
        self.game.camera.center_on(e.x, e.y)
        self.step()
        self.click(self.screen_of(e))
        assert self.game.input.selection == {e.id}

    def hud_button(self, role):
        hud = self.game.hud
        hud._refresh_buttons()
        return next(b for b in hud.buttons if b.role == role)

    def spot(self, role, near):
        w = self.world
        fw, fh = data.building_def(w.players[0].faction, role).footprint
        cx, cy = near
        for r in range(0, 18):
            for ty in range(cy - r, cy + r + 1):
                for tx in range(cx - r, cx + r + 1):
                    if max(abs(tx - cx), abs(ty - cy)) != r or not w.can_place(0, role, tx, ty):
                        continue
                    if role != "oil_rig" and not all(
                            w.ground_passable(x, y) for x in range(tx - 1, tx + fw + 1)
                            for y in range(ty - 1, ty + fh + 1) if w.map.in_bounds(x, y)):
                        continue
                    return tx, ty
        raise AssertionError(f"no spot for {role}")

    def build(self, dozer, role, near):
        """Build ``role`` through the sidebar + a placement click; wait for completion."""
        w = self.world
        tx, ty = self.spot(role, near)
        if self.game.input.selection != {dozer.id}:
            self.select(dozer)
        fw, fh = data.building_def(w.players[0].faction, role).footprint
        wx, wy = (tx + fw / 2) * TILE, (ty + fh / 2) * TILE
        self.game.camera.center_on(wx, wy)
        self.click(self.hud_button(role).rect.center)
        assert self.game.input.placement_role == role
        self.click(self.game.camera.world_to_screen(wx, wy))
        site = next(b for b in w.buildings_of(0) if b.role == role and (b.tx, b.ty) == (tx, ty))
        for _ in range(60):
            if site.complete:
                break
            self.fast_forward(1.0)
        assert site.complete, role
        return site


@pytest.fixture(scope="module")
def sprites():
    pygame.display.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    bank = SpriteBank()
    bank.warmup()
    bank._app_warm = True
    return bank


def test_full_session_through_real_input(sprites):
    for f in saveload.list_saves():
        saveload.delete_save(f["slot"])
    p = Player(sprites=sprites)
    p.step(2)
    # main menu -> new game -> raiders -> start
    p.press("NEW GAME")
    ng = p.app.top
    ng.seed_input.value = ng.seed_text = "4242"
    p.click(ng.faction_dds[0].box.center)
    lr = ng.faction_dds[0]._list_rect()
    p.click((lr.x + 10, lr.y + 2 + Dropdown.ROW_H + 5))       # Rust Raiders
    assert ng.faction == "raiders"
    p.press("START")
    g = p.wait_game()
    w = p.world
    me = w.players[0]
    assert me.faction == "raiders" and len(w.buildings_of(0)) == 1
    assert sorted(u.role for u in w.units_of(0)) == sorted(data.start_units("raiders"))

    hq = w.buildings_of(0)[0]
    dozer = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert dozer.role == "bulldozer"
    p.select(dozer)
    # the construction menu: factory + heliport are locked until barracks exist
    assert [b.role for b in g.hud.buttons] == list(data.construction_menu(me.faction))
    for role in ("vehicle_factory", "airfield"):
        assert not p.hud_button(role).enabled
    for role in ("power_plant", "refinery", "oil_rig", "barracks", "light_tower"):
        assert p.hud_button(role).enabled

    hx, hy = hq.tx + 1, hq.ty + 1
    field = min(w.map.oil_fields, key=lambda f: (f.cx - hx) ** 2 + (f.cy - hy) ** 2)
    p.build(dozer, "power_plant", (hx + 4, hy))
    rig = p.build(dozer, "oil_rig", (field.cx, field.cy))
    assert all(w.map.field_at(x, y) is not None for x, y in rig.tiles())
    p.build(dozer, "refinery", ((hx + field.cx) // 2, (hy + field.cy) // 2))
    barracks = p.build(dozer, "barracks", (hx, hy + 4))
    assert p.hud_button("vehicle_factory").enabled
    assert not p.hud_button("airfield").enabled          # (needs a com station too)

    # the free harvester delivers oil and the HUD counter follows it up
    oil_before = me.oil
    p.fast_forward(40)
    assert me.stats["oil_harvested"] > 0
    assert me.oil > oil_before
    p.step(90)
    assert abs(g.hud.oil_shown - me.oil) < 1.0

    # train infantry with sidebar clicks
    p.select(barracks)
    for role in ("soldier", "soldier", "rocket_soldier", "flamethrower"):
        p.click(p.hud_button(role).rect.center)
    assert [q["role"] for q in barracks.queue] == ["soldier", "soldier", "rocket_soldier", "flamethrower"]
    p.fast_forward(30)
    inf = [u for u in w.units_of(0) if u.defn.is_infantry]
    assert sorted(u.role for u in inf) == ["flamethrower", "rocket_soldier", "soldier", "soldier"]

    # box select them and right-click move
    cx = sum(u.x for u in inf) / len(inf)
    cy = sum(u.y for u in inf) / len(inf)
    g.camera.center_on(cx, cy)
    p.step()
    pts = [p.screen_of(u) for u in inf]
    p.drag((min(x for x, _ in pts) - 25, min(y for _, y in pts) - 25),
           (max(x for x, _ in pts) + 25, max(y for _, y in pts) + 25))
    assert g.input.selection == {u.id for u in inf}
    dest = (cx + 4 * TILE, cy + 2 * TILE)
    p.click(g.camera.world_to_screen(*dest), button=3)
    assert {u.order for u in inf} == {"move"}
    p.fast_forward(10)
    assert all(math.hypot(u.x - dest[0], u.y - dest[1]) < 3 * TILE for u in inf)

    # right-click an enemy to attack it
    enemy = w.spawn_unit(1, "buggy", dest[0] + 2 * TILE, dest[1], math.pi)
    enemy.hp = enemy.max_hp / 3         # (else the AI pulls the damaged buggy back in time)
    p.fast_forward(0.5)
    g.camera.center_on(enemy.x, enemy.y)
    p.step()
    p.click(p.screen_of(enemy), button=3)
    assert any(u.order == "attack" and u.target_id == enemy.id for u in inf)
    p.fast_forward(15)
    assert not enemy.alive

    # camera: middle-mouse drag pans
    c0 = (g.camera.x, g.camera.y)
    p.drag((300, 330), (420, 410), button=2)          # map follows the mouse
    assert (g.camera.x, g.camera.y) != c0
    # camera: edge scrolling
    g.camera.center_on(w.map.width * TILE / 2, w.map.height * TILE / 2)
    p.app.force_mouse_focus = True
    c0 = g.camera.x
    p.move((2, 300))
    p.step(10)
    p.app.force_mouse_focus = False
    assert g.camera.x < c0

    # Esc -> pause -> save -> load
    p.key(pygame.K_ESCAPE)
    assert type(p.app.top).__name__ == "PauseScene"
    p.press("SAVE GAME")
    p.press("SAVE")
    assert p.app.top.status == "Game saved"
    saved_time = w.time
    p.press("BACK")
    p.press("LOAD GAME")
    lt = p.app.top
    lt.select(1)
    p.press("LOAD")
    g2 = p.wait_game()
    assert g2 is not g and abs(g2.world.time - saved_time) < 0.1
    assert len(g2.world.units_of(0)) == len(w.units_of(0))

    # settings change applies and persists in the settings object
    p.key(pygame.K_ESCAPE)
    p.press("SETTINGS")
    fps_toggle = next(x for x in p.app.top.ui.widgets if getattr(x, "label", "") == "Show FPS")
    before = p.app.settings.show_fps
    p.click((fps_toggle.rect.right - 20, fps_toggle.rect.centery))
    assert p.app.settings.show_fps != before
    p.press("BACK")
    # exit (with confirmation)
    p.press("EXIT TO DESKTOP")
    labels = [getattr(x, "label", "") for x in p.app.top.ui.widgets]
    p.press(next(lbl for lbl in labels if lbl not in ("CANCEL", "NO", "")))
    assert not p.app.running


def test_ai_attacks_a_passive_player(sprites):
    p = Player(argv=("--windowed", "--no-sound", "--quickstart", "coalition", "--seed", "5",
                     "--map-size", "small", "--difficulty", "hard"), sprites=sprites)
    g = p.wait_game()
    w = p.world
    hq = w.buildings_of(0)[0]
    attacked = False
    for _ in range(9 * 60 // 5):
        p.fast_forward(5)
        if hq.hp < hq.max_hp or w.players[0].stats["buildings_lost"] or \
                w.players[0].stats["units_lost"]:
            attacked = True
            break
    assert attacked, "the hard AI never attacked within 9 minutes"
    assert not g._ai_failed


def test_remembered_enemy_buildings(sprites):
    p = Player(argv=("--windowed", "--no-sound", "--quickstart", "coalition", "--seed", "8",
                     "--map-size", "small"), sprites=sprites)
    g = p.wait_game()
    w = p.world
    ai_hq = w.buildings_of(1)[0]
    p.step()
    assert g.renderer.remembered_buildings(0) == []
    scout = w.spawn_unit(0, "light_heli", ai_hq.x - 5 * TILE, ai_hq.y, 0.0)
    p.fast_forward(1)
    g.camera.center_on(ai_hq.x, ai_hq.y)
    p.step(2)
    assert not g.renderer.remembered_buildings(0)          # visible: drawn for real
    w.kill(scout, 1, None)
    p.fast_forward(1)
    p.step(20)
    ghosts = g.renderer.remembered_buildings(0)
    assert ai_hq.id in {gh.id for gh in ghosts}
    # destroyed while unseen: still remembered ...
    w.kill(ai_hq, 0, None)
    p.fast_forward(0.5)
    p.step(20)
    assert ai_hq.id in {gh.id for gh in g.renderer.remembered_buildings(0)}
    # ... until the spot is seen again
    w.spawn_unit(0, "light_heli", ai_hq.x - 3 * TILE, ai_hq.y, 0.0)
    p.fast_forward(1)
    p.step(20)
    assert ai_hq.id not in {gh.id for gh in g.renderer.remembered_buildings(0)}


def test_renderer_memory_ignores_world_without_fog(sprites):
    p = Player(argv=("--windowed", "--no-sound", "--quickstart", "raiders", "--seed", "3",
                     "--map-size", "small"), sprites=sprites)
    g = p.wait_game()
    g.world.fog_of_war = False
    p.step(30)
    assert isinstance(g.renderer, WorldRenderer)
    assert g.renderer.remembered_buildings(0) == []


def test_main_help_and_bad_faction():
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    out = subprocess.run([sys.executable, "main.py", "--help"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0
    assert "--quickstart" in out.stdout and "--difficulty" in out.stdout
    assert "pygame-ce" not in out.stdout          # no banner noise
    bad = subprocess.run([sys.executable, "main.py", "--quickstart", "martians"], cwd=ROOT,
                         env=env, capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "invalid choice" in bad.stderr
