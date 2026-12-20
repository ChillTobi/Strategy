"""Integration tests for the faction update (docs/ARCHITECTURE.md section 11)
played through the real App with synthetic input: the Raiders' flamethrower
setting an enemy rig on fire (and the fire surviving a quicksave / quickload),
fire avoidance of a human move order, the Coalition's cruise missile refused
on fog and fired at a visible target, a pre-update Raiders save with snipers,
plus the sidebar details that ran out of room (ellipsis) and the PLACING
label of short build buttons.
"""
import gzip
import json
import math

import pygame
import pytest

from test_content_ui import (bank, click, fast_forward, hq_tile, key, look_at,  # noqa: F401
                             motion, own, place, run_until, screen_of)
from wasteland import data, hud as hud_mod, saveload
from wasteland.app import App, GameScene
from wasteland.settings import TILE, UserSettings
from wasteland.world import SIM_DT


@pytest.fixture()
def make_app(bank, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))

    def make(faction="coalition"):
        pygame.event.clear()
        a = App(["--quickstart", faction, "--seed", "11", "--map-size", "small", "--no-sound",
                 "--windowed"], settings=UserSettings(), sprites=bank)
        a.force_mouse_focus = False
        for _ in range(400):
            if isinstance(a.top, GameScene):
                break
            a.step(1 / 30)
        assert isinstance(a.top, GameScene)
        a.top.ais = []                  # a controlled scenario: the enemy only obeys us
        return a
    yield make
    pygame.event.clear()


def select(app, ents):
    g = app.top
    g.input.select_ids([e.id for e in ents])
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    app.step(1 / 60)


def abil(g, role):
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    return next((b for b in g.hud.ability_buttons if b.role == role), None)


def quicksave_load(app):
    g = app.top
    key(app, pygame.K_F5)
    key(app, pygame.K_F9)
    for _ in range(400):
        if isinstance(app.top, GameScene) and app.top is not g:
            break
        app.step(1 / 30)
    assert app.top is not g
    app.top.ais = []
    return app.top


def toward_centre(w, n_x, n_y):
    """A tile ``n_x`` / ``n_y`` tiles from the own main building toward the map
    centre (so the camera can centre on it)."""
    c = hq_tile(w)
    sx = 1 if c[0] < w.map.width / 2 else -1
    sy = 1 if c[1] < w.map.height / 2 else -1
    return c[0] + sx * n_x, c[1] + sy * n_y


def reveal(w, pid, x, y, tiles=5):
    w.reveals.append({"pid": pid, "x": x, "y": y, "radius": tiles * TILE,
                      "until": w.time + 120, "kind": "recon"})


# ---------------------------------------------------------------------------
# Raiders: fire
# ---------------------------------------------------------------------------

def test_torcher_sets_an_enemy_rig_on_fire_and_it_survives_a_quickload(make_app):
    app = make_app("raiders")
    g = app.top
    w = g.world
    c = hq_tile(w)
    rig = None
    for f in sorted(w.map.oil_fields, key=lambda f: (f.cx - c[0]) ** 2 + (f.cy - c[1]) ** 2):
        rig = next((w.spawn_building(1, "oil_rig", tx, ty) for tx, ty in f.rig_spots
                    if w.can_place(1, "oil_rig", tx, ty) and math.hypot(tx - c[0], ty - c[1]) > 14),
                   None)
        if rig is not None:
            break
    assert rig is not None
    fl = w.spawn_unit(0, "flamethrower", rig.x - 5 * TILE, rig.y)
    fl.max_hp = fl.hp = 2000
    fast_forward(app, 0.3)
    select(app, [fl])
    look_at(app, rig)
    pos = screen_of(g, rig)
    motion(app, pos)
    assert g.cursor_kind(pos) == "ignite"
    click(app, pos, button=3)
    assert run_until(app, lambda: rig.burning, 10, step=0.1)
    assert any("on fire" in t.lower() for t in g.hud.notifications.texts())
    w.cmd_stop([fl.id])
    fl.x, fl.y = rig.x - 7 * TILE, rig.y
    fast_forward(app, 1.0)
    left = rig.burn_t
    assert 5.0 < left < 8.0
    g = quicksave_load(app)
    w = g.world
    rig = w.entities[rig.id]
    assert rig.burning and abs(rig.burn_t - left) < 0.2
    assert any(f["kind"] == "rig" and f.get("source") == rig.id for f in w.fires)
    hp0 = rig.hp
    assert run_until(app, lambda: not rig.burning, 10)
    assert rig.alive and rig.hp < hp0 - 150        # burnt, but only "a few seconds"


def test_a_human_move_order_paths_around_a_burning_field(make_app):
    app = make_app("raiders")
    g = app.top
    w = g.world
    tx, ty = toward_centre(w, 6, 10)
    bug = own(w, "buggy")[0]
    bug.x, bug.y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
    w.cmd_stop([bug.id])
    fast_forward(app, 0.2)
    gx, gy = bug.x + 10 * TILE, bug.y
    if not w.passable_px(gx, gy):
        pytest.skip("no open ground east of the start")
    fire = w.add_fire(1, bug.x + 5 * TILE, bug.y, data.BARREL_FIRE)
    fire["until"] = w.time + 60
    select(app, [bug])
    look_at(app, bug)
    click(app, g.camera.world_to_screen(gx, gy, 0), button=3)
    assert run_until(app, lambda: not bug.path_pending and bug.path, 2, step=SIM_DT)
    pts = [(bug.x, bug.y)] + list(bug.path)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(bx - ax, by - ay) / 4))
        for i in range(n + 1):
            x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
            assert not w.pf.burning(int(x // TILE), int(y // TILE)), (x, y)
    assert run_until(app, lambda: bug.order == "idle", 12)
    assert math.hypot(bug.x - gx, bug.y - gy) < 2 * TILE


# ---------------------------------------------------------------------------
# Coalition: cruise missile
# ---------------------------------------------------------------------------

def test_missile_is_refused_on_fog_and_destroys_a_visible_power_plant(make_app):
    app = make_app("coalition")
    g = app.top
    w = g.world
    c = hq_tile(w)
    ml = place(w, "missile_launcher", (c[0] + 7, c[1] + 5))
    ml.missile_state, ml.missile_progress = "ready", 1.0
    eh = own(w, "main_building", 1)[0]
    events = []
    select(app, [ml])
    key(app, pygame.K_n)
    assert g.input.target_mode == "launch"
    g.camera.center_on(eh.x, eh.y)
    app.step(1 / 60)
    pos = screen_of(g, eh)
    motion(app, pos)
    assert g.cursor_kind(pos) == "missile_off"
    click(app, pos)
    assert ml.missile_state == "ready" and not w.missiles_in_flight(0)
    pp = place(w, "power_plant", (int(eh.x // TILE) + 6, int(eh.y // TILE) + 2), pid=1)
    reveal(w, 0, pp.x, pp.y)
    fast_forward(app, 0.2)
    if g.input.target_mode != "launch":
        select(app, [ml])
        key(app, pygame.K_n)
    g.camera.center_on(pp.x, pp.y)
    app.step(1 / 60)
    pos = screen_of(g, pp)
    motion(app, pos)
    assert g.cursor_kind(pos) == "missile"
    click(app, pos)                               # lock
    assert g.input.missile_lock is not None and not w.missiles_in_flight(0)
    real_emit = w.emit

    def emit(etype, **kw):
        events.append(dict(kw, type=etype))
        real_emit(etype, **kw)
    w.emit = emit
    key(app, pygame.K_RETURN)                     # confirm
    assert len(w.missiles_in_flight(0)) == 1
    assert any(e["type"] == "missile_warning" and e["pid"] == 1 for e in events)
    assert run_until(app, lambda: not w.missiles_in_flight(0), 10, step=0.05)
    assert pp.id not in w.entities
    assert eh.alive


# ---------------------------------------------------------------------------
# old saves
# ---------------------------------------------------------------------------

def test_a_pre_update_raiders_save_with_snipers_loads_and_the_snipers_work(make_app):
    app = make_app("raiders")
    g = app.top
    w = g.world
    tx, ty = toward_centre(w, 4, 6)
    sn = w.spawn_unit(0, "sniper", (tx + 0.5) * TILE, (ty + 0.5) * TILE)
    fast_forward(app, 0.5)
    key(app, pygame.K_F5)
    path = saveload.slot_path(saveload.QUICKSAVE)
    with open(path, "rb") as fh:
        doc = json.loads(gzip.decompress(fh.read()))
    wd = doc["world"]
    wd.pop("fires", None)
    wd.pop("next_fire_id", None)
    for e in wd["entities"]:
        for k in ("fire_t", "burn_t", "burn_by", "missile_state", "missile_progress",
                  "missile_paid"):
            e.pop(k, None)
    for ai in doc.get("ais", []):
        for k in ("burn", "burn_t", "missile_wait_t"):
            ai.pop(k, None)
    with open(path, "wb") as fh:
        fh.write(gzip.compress(json.dumps(doc).encode("utf-8")))
    key(app, pygame.K_F9)
    for _ in range(400):
        if isinstance(app.top, GameScene) and app.top is not g:
            break
        app.step(1 / 30)
    g2 = app.top
    assert g2 is not g
    w2 = g2.world
    s2 = w2.entities[sn.id]
    assert s2.role == "sniper" and w2.fires == []
    select(app, [s2])
    assert abil(g2, "mark") is not None
    fast_forward(app, 2.0)
    assert s2.hidden


# ---------------------------------------------------------------------------
# sidebar details
# ---------------------------------------------------------------------------

def _drawn_texts(monkeypatch):
    drawn = []
    real = hud_mod.blit_text

    def spy(surf, s, pos, *a, **k):
        drawn.append((s, pos))
        return real(surf, s, pos, *a, **k)
    monkeypatch.setattr(hud_mod, "blit_text", spy)
    return drawn


def test_details_that_run_out_of_room_drop_whole_description_sentences(make_app,
                                                                       monkeypatch):
    app = make_app("raiders")
    g = app.top
    w = g.world
    h = own(w, "main_building")[0]
    fl = w.spawn_unit(0, "flamethrower", h.x, h.y + 4 * TILE)
    fast_forward(app, 0.2)
    select(app, [fl])
    drawn = _drawn_texts(monkeypatch)
    app.draw()
    r = g.hud.ctx_rect
    bottom = g.hud._ability_top - 4 if g.hud.ability_buttons else r.bottom - 4
    details = [(s_, p) for s_, p in drawn if isinstance(s_, str) and p[0] == r.x + 10]
    assert details and all(p[1] + 16 <= bottom for _, p in details)
    # the role description gives way to the state lines: only whole sentences
    # of it are shown (review round 5 - no line is cut with "..." any more)
    assert not any(s_.endswith("...") for s_, _ in details)
    desc = data.unit_def("raiders", "flamethrower").description
    shown = " ".join(s_ for s_, _ in details)
    first = desc.split(". ")[0]
    if first.split()[0] in shown:
        assert details[-1][0].rstrip().endswith((".", "!", "?"))


def test_placing_label_does_not_cover_the_hotkey_badge(make_app, monkeypatch):
    app = make_app("coalition")
    g = app.top
    w = g.world
    w.players[0].oil = 50000
    dozer = own(w, "bulldozer")[0]
    select(app, [dozer])
    b = next(b for b in g.hud.buttons if b.role == data.WALL_ROLE)
    click(app, b.rect.center)
    assert b.active or g.input.wall_mode()
    drawn = _drawn_texts(monkeypatch)
    app.draw()
    placing = [p for s, p in drawn if s == "PLACING"]
    r = b.rect
    if r.h < 32:                          # 17 entries at 720p: the pulsing frame says it
        return
    assert placing
    if r.h < 44:                          # the compact menu: label between the badges
        x, _ = placing[0]
        img_w = hud_mod.text("PLACING", 11, (0, 0, 0), True).get_width()
        assert x - img_w / 2 >= r.x + 18          # right of the hotkey badge
