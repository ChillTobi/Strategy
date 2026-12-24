"""Plateaus (high ground), graphics and picking (ARCHITECTURE.md section 45).

Terrain chunks bake the plateaus (raised tops, walls, ramps, cast shadows),
the minimap / preview shade them, the fog reaches over a raised rim, the view
draws everything standing on a plateau lifted (units, buildings, shadows,
projectiles, particles, decals, markers), and picking maps the screen back to
the ground: ``Camera.screen_to_ground`` / ``GameMap.unproject`` for clicks and
commands, ``World.entity_at`` / ``units_in_rect`` hit-test the drawn
(lifted) positions.  Flat maps (generators 1 / 2) draw exactly as before.
"""
import hashlib
import time

import pygame
import pytest

from wasteland import data
from wasteland.camera import Camera
from wasteland.effects import Effects, Particle, point_lift, projectile_lift
from wasteland.mapgen import (CLIFF, LEVEL_LIFT, MAX_LIFT, RAMP, RAMP_E, RAMP_N, RAMP_S,
                              RAMP_W, TILE_NAMES, GameMap)
from wasteland.settings import HEIGHT_SCALE, TILE, UserSettings
from wasteland.terrain import CHUNK, MINIMAP_COLORS, PLATEAU_LIFT, TerrainRenderer
from wasteland.world import World

K = HEIGHT_SCALE


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture(scope="module")
def world():
    """A generator 7 medium map with a level-2 tier (seed 2), no fog."""
    w = World(2, "medium", fog_of_war=False, generator=7)
    assert w.map.has_levels
    assert any(v == 2 for v in w.map.levels)
    return w


@pytest.fixture(scope="module")
def terrain(world):
    return TerrainRenderer(world.map)


def _interior(m, level, margin=2):
    """Tiles of ``level`` whose (2*margin+1)^2 square is all that level and
    no rim / ramp (a unit there stands on the flat raised top)."""
    n = m.width
    out = []
    for ty in range(margin, m.height - margin):
        for tx in range(margin, n - margin):
            ok = True
            for dy in range(-margin, margin + 1):
                for dx in range(-margin, margin + 1):
                    i = (ty + dy) * n + tx + dx
                    if m.levels[i] != level or m.tiles[i] in (CLIFF, RAMP):
                        ok = False
                        break
                if not ok:
                    break
            if ok and m.ground_passable(tx, ty):
                out.append((tx, ty))
    return out


def _centre(t):
    return t[0] * TILE + TILE / 2.0, t[1] * TILE + TILE / 2.0


def _drop(w, e):
    """Take a test entity out of the shared world without kill() side effects."""
    if e.kind == "building":
        w._unregister_building(e)
    e.alive = False
    w.entities.pop(e.id, None)
    w._buckets_dirty = True


# ---------------------------------------------------------------------------
# terrain
# ---------------------------------------------------------------------------

def test_minimap_colours_cover_every_tile():
    assert set(TILE_NAMES) <= set(MINIMAP_COLORS)
    assert PLATEAU_LIFT == (0, int(round(LEVEL_LIFT)), int(round(2 * LEVEL_LIFT)))
    assert PLATEAU_LIFT[-1] <= TILE


def test_flat_maps_bake_no_plateaus(bank):
    m = GameMap.generate(5, "small", 2, generator=2)
    assert not m.has_levels
    tr = TerrainRenderer(m)
    assert not any(tr._chunk_raised(cx * CHUNK // TILE, cy * CHUNK // TILE, CHUNK // TILE,
                                    CHUNK // TILE)
                   for cy in range(tr.rows) for cx in range(tr.cols))
    a = pygame.image.tobytes(tr._build_chunk(0, 0), "RGB")
    assert a == pygame.image.tobytes(TerrainRenderer(m)._build_chunk(0, 0), "RGB")


def _plateau_chunk(m):
    """A chunk with a raised top (level 1) inside it."""
    for (tx, ty) in _interior(m, 1, 1):
        cx, cy = tx * TILE // CHUNK, ty * TILE // CHUNK
        if (tx * TILE) % CHUNK > 64 and (ty * TILE) % CHUNK > 64:
            return cx, cy, tx, ty
    raise AssertionError("no plateau chunk")


def test_plateau_chunks_build_raised(world, terrain):
    m = world.map
    cx, cy, tx, ty = _plateau_chunk(m)
    assert terrain._chunk_raised(cx * CHUNK // TILE, cy * CHUNK // TILE, CHUNK // TILE,
                                 CHUNK // TILE)
    t0 = time.perf_counter()
    raised = terrain._build_chunk(cx, cy)
    dt = time.perf_counter() - t0
    assert raised.get_size() == (min(CHUNK, terrain.px_w - cx * CHUNK),
                                 min(CHUNK, terrain.px_h - cy * CHUNK))
    assert dt < 2.0
    # the same map painted flat (levels dropped) composes different pixels
    flat = GameMap.from_dict(m.to_dict())
    flat.levels = bytearray(len(flat.levels))
    flat.ramps = bytearray(len(flat.ramps))
    flat.has_levels = False
    tf = TerrainRenderer(flat)
    tf._decals = terrain._decals
    base = tf._build_chunk(cx, cy)
    a = pygame.image.tobytes(raised, "RGB")
    b = pygame.image.tobytes(base, "RGB")
    assert a != b
    # deterministic
    again = TerrainRenderer(m)._build_chunk(cx, cy)
    assert hashlib.md5(pygame.image.tobytes(again, "RGB")).digest() == hashlib.md5(a).digest()
    # the flat ground a full lift below the top shows up raised: the top's
    # pixel row at (y - lift) matches the composed ground at y (interior)
    ground = terrain._compose_ground(cx * CHUNK, cy * CHUNK, raised.get_width(),
                                     raised.get_height() + TILE)
    px, py = tx * TILE + 16 - cx * CHUNK, ty * TILE + 16 - cy * CHUNK
    lift = PLATEAU_LIFT[1]
    top = raised.get_at((px, py - lift))[:3]
    g = ground.get_at((px, py))[:3]
    add = (14, 12, 7)
    assert all(abs(top[k] - min(255, g[k] + add[k])) <= 2 for k in range(3))


def test_every_ramp_direction_draws(world, terrain):
    m = world.map
    n = m.width
    seen = set()
    for i in range(n * n):
        d = m.ramps[i]
        if d and d not in seen:
            seen.add(d)
            tx, ty = i % n, i // n
            terrain._build_chunk(tx * TILE // CHUNK, ty * TILE // CHUNK)
    assert seen == {RAMP_N, RAMP_E, RAMP_S, RAMP_W}
    surf = pygame.Surface((64, 64))
    for d in seen:
        g = terrain._ramp_gradient(d)
        assert g.get_size() == (TILE, TILE)
        surf.blit(g, (0, 0))


def test_decals_keep_off_rims_and_ramps(world, terrain):
    m = world.map
    edge = terrain._level_edges()
    n = m.width
    for _kind, _var, x, y in terrain._decals:
        i = int(y // TILE) * n + int(x // TILE)
        assert m.tiles[i] not in (CLIFF, RAMP)
        assert not edge[i]


def test_minimap_and_preview_shade_plateaus(world, terrain):
    m = world.map
    mm = terrain._build_minimap(m.width)            # one pixel per tile
    assert mm.get_size() == (m.width, m.height)
    n = m.width
    # a south-facing cliff (the visible wall) is darker than the top behind it
    found = False
    for i in range(n, n * (n - 1)):
        if m.tiles[i] == CLIFF and m.levels[i + n] < m.levels[i] and \
                m.levels[i - n] == m.levels[i] and m.tiles[i - n] != CLIFF:
            x, y = i % n, i // n
            wall = sum(mm.get_at((x, y))[:3])
            topc = sum(mm.get_at((x, y - 1))[:3])
            assert wall < topc
            found = True
            break
    assert found
    from wasteland.preview import _shaded_tiles
    pv = _shaded_tiles(m)
    assert pv.get_size() == (m.width, m.height)


def test_fog_reaches_over_a_raised_rim(world, terrain):
    m = world.map
    n = m.width
    lips = [(i % n, i // n) for i in range(n, n * (n - 1)) if m.levels[i + n] > m.levels[i]]
    assert lips
    x, y = lips[len(lips) // 2]
    wx, wy, ew, eh = x - 3, y - 3, 8, 8
    codes = bytearray(ew * eh)          # nothing explored ...
    c = (y + 1 - wy) * ew + (x - wx)
    codes[c] = 3                        # ... but the raised tile south of the lip
    out = terrain._fog_lips(bytes(codes), wx, wy, ew, eh)
    assert out[c - ew] == 3             # the lip cell takes its lesser fog
    assert out[c] == 3 and sum(out) == 6
    # nothing changes away from lips
    assert terrain._fog_lips(bytes(ew * eh), wx, wy, ew, eh) == bytes(ew * eh)


# ---------------------------------------------------------------------------
# projection and picking
# ---------------------------------------------------------------------------

def test_camera_ground_conversions(world):
    m = world.map
    cam = Camera(0, 0, pygame.Rect(0, 0, 800, 600), m.width * TILE, m.height * TILE)
    t = _interior(m, 2, 0)[0]
    x, y = _centre(t)
    cam.center_on(x, y)
    # flat camera: identity
    assert cam.screen_to_ground(*cam.world_to_screen(x, y)) == (x, y)
    cam.set_map(m)
    sp = cam.ground_to_screen(x, y)
    assert sp[1] == cam.world_to_screen(x, y)[1] - PLATEAU_LIFT[2]
    gx, gy = cam.screen_to_ground(*sp)
    assert abs(gx - int(x)) <= 1 and abs(gy - y) <= 1.01
    # a flat map keeps the identity
    cam.set_map(GameMap.generate(5, "small", 2, generator=2))
    assert cam.unproject is None and cam.screen_to_ground(10, 20) == cam.screen_to_world(10, 20)


def test_project_unproject_round_trip(world):
    m = world.map
    n = m.width
    k = 0
    for (tx, ty) in _interior(m, 1, 1)[::7] + _interior(m, 2, 0)[::3]:
        x, y = tx * TILE + 7.25, ty * TILE + 19.5
        vx, vy = m.project(x, y)
        assert vy < y
        ux, uy = m.unproject(vx, vy)
        assert abs(ux - x) < 1e-6 and abs(uy - y) < 1e-6
        k += 1
    assert k > 5
    # ramps interpolate between their levels
    for i in range(n * n):
        if m.ramps[i] == RAMP_N:
            tx, ty = i % n, i // n
            lv = m.levels[i]
            hi = m.lift_px(tx * TILE + 16, ty * TILE + 0.5)
            lo = m.lift_px(tx * TILE + 16, ty * TILE + 31.5)
            assert hi > lo
            assert abs(hi - lv * LEVEL_LIFT) <= 1 and abs(lo - (lv - 1) * LEVEL_LIFT) <= 1
            break


def test_entity_at_hits_a_raised_unit_where_it_is_drawn(world):
    w = world
    m = w.map
    tops = _interior(m, 2, 0)
    t = tops[len(tops) // 2]
    x, y = _centre(t)
    u = w.spawn_unit(0, "heavy", x, y)
    try:
        lift = m.lift_px(x, y)
        assert lift == PLATEAU_LIFT[2] == 30
        # the click on the drawn sprite resolves to the unit's ground point ...
        gx, gy = m.unproject(x, y - lift)
        assert abs(gy - y) < 1e-6
        assert w.entity_at(gx, gy) is u
        # ... and the unit's ground point itself picks it (AI / tests)
        assert w.entity_at(x, y) is u
        # the flat (unlifted) position 30 px below the sprite does not
        fx, fy = m.unproject(x, y)
        assert w.entity_at(fx, fy) is not u
        # drag boxes work in flat view coordinates: around the drawn sprite
        assert u in w.units_in_rect((x - 10, y - lift - 10, 20, 20), 0)
        assert u not in w.units_in_rect((x - 10, y - 8, 20, 18), 0)
    finally:
        _drop(w, u)


def test_entity_at_hits_a_raised_building(world):
    w = world
    m = w.map
    for (tx, ty) in _interior(m, 1, 2):
        if w.can_place(0, "cannon_tower", tx, ty):
            break
    else:
        pytest.skip("no room for a tower on the plateau")
    b = w.spawn_building(0, "cannon_tower", tx, ty)
    try:
        lb = m.lift_px(b.x, b.y)
        assert lb == PLATEAU_LIFT[1]
        # the drawn footprint's south row (lifted) picks it ...
        vx, vy = b.x, (b.ty + b.h) * TILE - lb - 2
        assert w.entity_at(*m.unproject(vx, vy)) is b
        # ... the flat strip below the drawn footprint does not
        vy2 = (b.ty + b.h) * TILE - 2
        assert w.entity_at(*m.unproject(vx, vy2)) is not b
    finally:
        _drop(w, b)


def test_aircraft_are_drawn_and_picked_with_a_fading_lift(world, bank):
    from wasteland.view import WorldRenderer
    w = world
    m = w.map
    x, y = _centre(_interior(m, 2, 0)[0])
    h = w.spawn_unit(0, "light_heli", x, y)
    try:
        ren = WorldRenderer(w, bank, TerrainRenderer.__new__(TerrainRenderer), None)
        h.z = 0.0
        assert ren._ulift(h) == m.lift_px(x, y)
        h.z = float(data.HELI_ALTITUDE)
        assert ren._ulift(h) == 0
        assert w.drawn_z(h) == pytest.approx(h.z)
        h.z = 10.0
        dz = w.drawn_z(h)
        assert h.z < dz < h.z + m.ground_z(x, y)
        assert abs(ren._ulift(h) - (dz - h.z) * K) <= 1
        hit = w.entity_at(*m.unproject(x, y - dz * K))
        assert hit is h
    finally:
        _drop(w, h)


# ---------------------------------------------------------------------------
# view and effects
# ---------------------------------------------------------------------------

def test_units_and_buildings_are_drawn_lifted(world, bank):
    from wasteland.view import WorldRenderer
    w = world
    m = w.map
    x, y = _centre(_interior(m, 2, 0)[0])
    u = w.spawn_unit(0, "buggy", x, y)
    try:
        tr = TerrainRenderer(m)
        ren = WorldRenderer(w, bank, tr, Effects(seed=1))
        assert ren._lmap is m
        surf = pygame.Surface((400, 300))
        r = ren._draw_unit(surf, u, 0.0, 0.0)
        ren._lmap = None
        r0 = ren._draw_unit(surf, u, 0.0, 0.0)
        assert r.y == r0.y - PLATEAU_LIFT[2] and r.x == r0.x
    finally:
        _drop(w, u)
    # a flat world never lifts anything
    flat = World(5, "small", fog_of_war=False, generator=2)
    assert WorldRenderer(flat, bank, TerrainRenderer(flat.map), None)._lmap is None


def test_effects_lift_particles_decals_and_projectiles(world):
    m = world.map
    x, y = _centre(_interior(m, 1, 1)[0])
    fx = Effects(seed=3)
    fx.world = world
    fx.explosion(x, y, "small")
    assert fx.particles and all(p.lift == PLATEAU_LIFT[1] for p in fx.particles
                                if abs(p.x - x) < 8 and abs(p.y - y) < 8 and p.z < 20)
    fx.add_scorch(x, y, 24)
    d = fx.decals[-1]
    assert d[4] == -24 // 2 - PLATEAU_LIFT[1]
    # airborne points fade out
    assert point_lift(m, x, y, 0.0) == PLATEAU_LIFT[1]
    assert point_lift(m, x, y, float(data.HELI_ALTITUDE)) == 0
    # tracer from the plateau down to the plain: start lift -> end lift
    lo = next(t for t in _interior(m, 0, 2))
    tx, ty = _centre(lo)
    fx.tracer(x, y, 6.0, tx, ty, 4.0)
    p = fx.particles[-1]
    assert p.kind == "tracer" and p.lift == PLATEAU_LIFT[1] and p.elift == 0

    class P:
        pass
    pr = P()
    pr.x, pr.y, pr.sx, pr.sy, pr.sz, pr.tx, pr.ty = x, y, x, y, 8.0, tx, ty
    pr.air, pr.travelled = False, 0.0
    assert projectile_lift(m, pr) == PLATEAU_LIFT[1]
    pr.x, pr.y, pr.travelled = tx, ty, 100.0
    assert projectile_lift(m, pr) == 0
    pr.x, pr.y, pr.travelled = (x + tx) / 2, (y + ty) / 2, 50.0
    assert 0 < projectile_lift(m, pr) < PLATEAU_LIFT[1]
    # a flat map: nothing lifted
    flat = World(5, "small", fog_of_war=False, generator=2)
    fx2 = Effects(seed=3)
    fx2.world = flat
    fx2.explosion(x, y, "small")
    assert all(p.lift == 0 for p in fx2.particles)
    assert isinstance(fx2.particles[0], Particle)


def test_building_effects_keep_the_full_plateau_lift(world, bank):
    """Muzzle flashes / tracers of a tower and chimney smoke rise high above
    a building on a plateau, but they are not airborne: they keep the full
    lift the building is drawn with (only aircraft fade)."""
    import types
    from wasteland.effects import shooter_air
    from wasteland.view import WorldRenderer
    m = world.map
    x, y = _centre(_interior(m, 1, 2)[0])
    full = PLATEAU_LIFT[1]
    fx = Effects(seed=4)
    fx.world = world
    for wid in ("tower_mg", "tower_flak", "tower_cannon", "hq_machine_cannon", "mg"):
        fx.particles.clear()
        fx.handle({"type": "shot", "x": x, "y": y, "tx": x + 60, "ty": y + 40,
                   "weapon": wid, "z": 0.0})
        assert fx.particles and {p.lift for p in fx.particles} == {full}, wid
    # an aircraft's shot still fades
    fx.particles.clear()
    fx.handle({"type": "shot", "x": x, "y": y, "tx": x + 60, "ty": y + 40,
               "weapon": "heli_mg", "z": float(data.HELI_ALTITUDE)})
    assert fx.particles and max(p.lift for p in fx.particles) < full
    # a shell from a tower's high muzzle starts at the tower's lift
    pr = types.SimpleNamespace(x=x, y=y, sx=x, sy=y, sz=39.0, tx=x + 90, ty=y, air=False,
                               travelled=0.0, shooter_id=7)
    tower = types.SimpleNamespace(air_layer=False)
    heli = types.SimpleNamespace(air_layer=True)
    assert shooter_air(types.SimpleNamespace(entities={7: tower}), pr) is False
    assert shooter_air(types.SimpleNamespace(entities={7: heli}), pr) is True
    assert shooter_air(types.SimpleNamespace(entities={}), pr) is None
    assert projectile_lift(m, pr, False) == full
    assert projectile_lift(m, pr, True) < full
    # chimney smoke / steam of power plants on the plateau (view ambient pass)
    tr = TerrainRenderer(m)
    fx2 = Effects(seed=5)
    ren = WorldRenderer(world, bank, tr, fx2)
    for k, faction in enumerate(("coalition", "raiders")):
        ex, ey = bank.building_emitters(faction, "power_plant")[0][:2]
        b = types.SimpleNamespace(id=-50 - k, complete=True, enabled=True, powered=True,
                                  hp=100, max_hp=100, tx=(x - ex) / TILE, ty=(y - ey) / TILE,
                                  w=3, h=3, faction=faction, role="power_plant")
        fx2.particles.clear()
        ren._amb_acc[b.id] = 1.0
        ren._ambient([b], [], [], 0.3)
        assert fx2.particles and {p.lift for p in fx2.particles} == {full}, faction
    assert fx2._src_air is None


def test_draw_plateau_view_is_fast(world, bank):
    from wasteland.view import WorldRenderer
    w = world
    m = w.map
    tops = _interior(m, 1, 1)
    tx, ty = tops[len(tops) // 2]
    spawned = []
    for k, (ax, ay) in enumerate(tops[::max(1, len(tops) // 20)][:20]):
        spawned.append(w.spawn_unit(k % 2, ("heavy", "soldier", "buggy")[k % 3],
                                    *_centre((ax, ay))))
    try:
        tr = TerrainRenderer(m)
        ren = WorldRenderer(w, bank, tr, Effects(seed=2))
        cam = Camera(0, 0, pygame.Rect(0, 0, 1024, 640), m.width * TILE, m.height * TILE)
        cam.set_map(m)
        cam.center_on(tx * TILE, ty * TILE)
        surf = pygame.Surface((1024, 640))
        ren.draw(surf, cam, 0, selection={u.id for u in spawned})     # bakes the chunks
        ren.draw(surf, cam, 0, selection={u.id for u in spawned})
        t0 = time.perf_counter()
        for _ in range(5):
            ren.draw(surf, cam, 0, selection={u.id for u in spawned})
        dt = (time.perf_counter() - t0) / 5
        assert dt < 0.25
    finally:
        for u in spawned:
            _drop(w, u)


# ---------------------------------------------------------------------------
# the real game: a click on a raised unit selects it
# ---------------------------------------------------------------------------

def _post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def test_clicking_a_raised_unit_in_the_game_selects_it(bank, tmp_path, monkeypatch):
    from wasteland.app import App, GameScene
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    app = App(["--quickstart", "coalition", "--seed", "11", "--map-size", "small",
               "--no-sound", "--windowed"], settings=UserSettings(), sprites=bank)
    app.force_mouse_focus = False
    for _ in range(400):
        if isinstance(app.top, GameScene):
            break
        app.step(1 / 30)
    g = app.top
    assert isinstance(g, GameScene)
    w = g.world
    m = w.map
    assert m.has_levels and g.camera.unproject is not None
    x, y = _centre(_interior(m, 1, 1)[0])
    u = w.spawn_unit(g.pid, "heavy", x, y)
    g.camera.center_on(x, y)
    pos = g.camera.ground_to_screen(x, y)
    assert pos[1] == g.camera.world_to_screen(x, y)[1] - PLATEAU_LIFT[1]
    _post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    _post(pygame.MOUSEBUTTONDOWN, pos=pos, button=1)
    _post(pygame.MOUSEBUTTONUP, pos=pos, button=1)
    app.step(1 / 60)
    assert g.input.selection == {u.id}
    assert g.input.hover_id == u.id
    # the renderer's mouse point is the ground under the cursor
    app.draw()
    mw = g.renderer.mouse_world
    assert mw is not None and abs(mw[1] - y) < 1.5
    pygame.event.clear()
