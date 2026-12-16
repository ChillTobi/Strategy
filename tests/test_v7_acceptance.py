"""Regression tests for the issues the final acceptance pass found (driving
the real App like a player):

* a building blown up by an engineer's charge was announced twice
  ("Enemy Power Plant destroyed" and "Sabotage: enemy Power Plant destroyed");
* a long unit name in the compact build header (Raiders "Scrap Dozer" next to
  its ATTACK / REPAIR commands) was cut to "Scrap ..." instead of being shown
  in a smaller font.
"""
import pygame
import pytest

from test_content_ui import bank, own, place  # noqa: F401
from wasteland import hud as hud_mod
from wasteland.app import App, GameScene
from wasteland.settings import SIM_DT, TILE, UserSettings


@pytest.fixture()
def make_app(bank, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))

    def make(faction="coalition", size=(1280, 720)):
        pygame.event.clear()
        st = UserSettings()
        st.resolution = list(size)
        a = App(["--quickstart", faction, "--seed", "11", "--map-size", "small", "--no-sound",
                 "--windowed"], settings=st, sprites=bank)
        a.force_mouse_focus = False
        for _ in range(400):
            if isinstance(a.top, GameScene):
                break
            a.step(1 / 30)
        assert isinstance(a.top, GameScene)
        for ai in a.top.ais:
            ai.update = lambda *args, **kw: None
        return a
    yield make
    pygame.event.clear()
    pygame.display.set_mode((1280, 720))


def _sabotage(app, own_side: bool):
    g = app.top
    w = g.world
    victim, attacker = (0, 1) if own_side else (1, 0)
    hq = own(w, "main_building", victim)[0]
    pp = place(w, "power_plant", (int(hq.x // TILE) + 5, int(hq.y // TILE) + 5), pid=victim)
    eng = w.spawn_unit(attacker, "engineer", pp.x + 2 * TILE, pp.y)
    w.drain_events()
    w.detonate(eng, pp)
    assert not pp.alive
    g.process_world_events()
    return g.hud.notifications.texts(), g.hud._bname(victim, "power_plant")


@pytest.mark.parametrize("own_side", [False, True])
def test_sabotaged_building_is_announced_once(make_app, own_side):
    app = make_app("raiders")
    texts, name = _sabotage(app, own_side)
    hits = [t for t in texts if name in t]
    assert len(hits) == 1, texts
    assert ("sabotaged" in hits[0]) if own_side else hits[0].startswith("Sabotage:")


def test_other_destroyed_buildings_still_get_their_message(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    hq = own(w, "main_building", 1)[0]
    pp = place(w, "power_plant", (int(hq.x // TILE) + 5, int(hq.y // TILE) + 5), pid=1)
    w.drain_events()
    w.kill(pp, 0)
    g.process_world_events()
    name = g.hud._bname(1, "power_plant")
    assert f"Enemy {name} destroyed" in g.hud.notifications.texts()


def test_compact_build_header_shows_the_whole_dozer_name(make_app, monkeypatch):
    app = make_app("raiders", size=(1600, 900))
    g = app.top
    dozer = own(g.world, "bulldozer")[0]
    g.input.select_ids([dozer.id])
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    assert g.hud._compact_build()
    cut = []
    real = hud_mod.fit_text

    def spy(s, *args, **kw):
        out = real(s, *args, **kw)
        if s == dozer.defn.name and out != s:
            cut.append(out)
        return out
    monkeypatch.setattr(hud_mod, "fit_text", spy)
    app.step(SIM_DT)
    app.draw()
    assert not cut, cut


def _brightest(surf, pos, r=8):
    x0, y0 = int(pos[0]), int(pos[1])
    best = 0
    for y in range(y0 - r, y0 + r + 1):
        for x in range(x0 - r, x0 + r + 1):
            if 0 <= x < surf.get_width() and 0 <= y < surf.get_height():
                c = surf.get_at((x, y))
                best = max(best, c.r + c.g + c.b)
    return best


def test_own_cruise_missile_is_drawn_above_the_fog(make_app):
    """The strike the player ordered stays visible over unexplored ground."""
    app = make_app("coalition")
    g = app.top
    w = g.world
    hq = own(w, "main_building", 0)[0]
    ml = place(w, "missile_launcher", (int(hq.x // TILE) - 6, int(hq.y // TILE) - 4))
    ml.missile_state, ml.missile_progress = "ready", 1.0
    enemy = own(w, "main_building", 1)[0]
    w.reveals.append({"pid": 0, "x": enemy.x, "y": enemy.y, "radius": 4 * TILE,
                      "until": w.time + 60, "kind": "recon"})
    for _ in range(40):
        w.update(SIM_DT)
    assert w.cmd_launch_missile(ml.id, enemy.x, enemy.y)
    m = w.missiles_in_flight(0)[0]
    for _ in range(200):          # until it flies over unexplored (black) ground
        w.update(SIM_DT)
        tx, ty = int(m.x // TILE), int(m.y // TILE)
        if not m.alive or not w.players[0].explored[ty * w.map.width + tx]:
            break
    assert m.alive and not w.players[0].explored[ty * w.map.width + tx]
    g.camera.center_on(m.x, m.y)
    app.draw()
    pos = g.camera.world_to_screen(m.x, m.y, m.z)
    assert _brightest(app.screen, pos) > 300      # body + exhaust glow, not fog black


def test_flame_stream_is_a_readable_gout(bank):  # noqa: F811
    """The Torcher's stream is a dense gout of sizeable flame blobs that
    thicken towards the target, not a few pixel dots (acceptance gallery)."""
    from wasteland.effects import Effects
    fx = Effects(seed=4, sprites=bank)
    fx.flame_stream(100.0, 100.0, 6.0, 180.0, 100.0)
    flames = [p for p in fx.particles if p.kind == "flame"]
    assert len(flames) >= 10
    assert min(p.size for p in flames) >= 3.0
    assert max(p.size for p in flames) >= 6.0
