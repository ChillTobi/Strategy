"""Old-world landmarks, railways, radiation and uranium: graphics and UI
(ARCHITECTURE.md section 46).

Models (core buildings and the baked compound scenery), the terrain (baked
scenery, pads and markings, railways, radiation tint), the preview and the
minimap, the view (site labels, plant drums, loot crates, uranium crates,
radiation rings, emitters, carried loads), effects, sounds (event voicing
and the Geiger loop), input (cursors, ``_dozers_fix`` precedence, hover
plate) and the HUD (DELIVER URANIUM, energy tooltip, notifications,
minimap).  Generators 1 and 2 render exactly as before.
"""
import types

import pygame
import pytest

from wasteland import data, models, sound
from wasteland.mapgen import GENERATOR_VERSION, GameMap
from wasteland.settings import TILE, UserSettings
from wasteland.world import BUILDING_RISE, World

KINDS = ("military", "station", "airport", "hospital", "nuclear")


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    if pygame.display.get_surface() is None:
        pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture(scope="module")
def map3():
    """A generator-3 map with every landmark kind (seed 3, large)."""
    m = GameMap.generate(3, "large", 2, generator=4)
    assert {lm.kind for lm in m.landmarks} == set(KINDS)
    return m


@pytest.fixture(scope="module")
def world3():
    w = World(3, "medium", fog_of_war=False, generator=4,
              players=[{"faction": "coalition"}, {"faction": "raiders"}])
    assert w.map.generator == 4 and w.map.landmarks
    return w


def _lm(m, kind):
    return next(lm for lm in m.landmarks if lm.kind == kind)


# ---------------------------------------------------------------------------
# models and sprites
# ---------------------------------------------------------------------------

def test_core_models_are_distinct_pre_war_buildings(bank):
    seen = set()
    for kind in KINDS:
        role = "garrison_" + kind
        assert models._BUILDING_BUILDERS[role] is getattr(models, "_lm_" + kind)
        for f in data.FACTION_IDS:
            for state, k in (("complete", 0), ("construct", 1)):
                surf, (ax, ay) = bank.building(f, role, state)
                r = surf.get_bounding_rect(min_alpha=41)
                assert r.w > 30 and r.h > 20, (f, role, state)
                assert abs(BUILDING_RISE[(f, role)][k] + (ay + r.top)) <= 8, (f, role, state)
        n = bank.neutral_building("coalition", role)[0]
        assert n.get_bounding_rect(min_alpha=41).w > 40
        key = pygame.image.tobytes(n, "RGBA")
        assert key not in seen, role
        seen.add(key)
    # the shared pre-war palette
    assert models.OLD_WORLD.concrete


def test_nuclear_dome_and_cooling_tower_stay_cheap():
    """The round parts use at most 12 sides (sprite warmup budget)."""
    import inspect
    src = inspect.getsource(models._lm_nuclear) + inspect.getsource(models._ow_cooling_tower)
    import re
    for n in re.findall(r"\bn=(\d+)", src):
        assert int(n) <= 12


def test_scenery_models_for_every_layout(map3):
    from wasteland.render3d import render
    for lm in map3.landmarks:
        mdl = models.landmark_scenery(lm.kind, lm.w, lm.h, _local_blocks(lm), lm.orient)
        if not lm.blocks:
            assert not mdl.parts                 # (a hospital: no scenery)
            continue
        surf, _anchor = render(mdl, 0.0, None)
        assert surf.get_bounding_rect(min_alpha=41).w > 10, lm.kind
    # all orientations the generator uses
    from wasteland.mapgen import landmark_layout, _LM_ORIENTS
    for kind in KINDS:
        for q in _LM_ORIENTS[kind]:
            lay = landmark_layout(kind, 128, q)
            mdl = models.landmark_scenery(kind, lay["W"], lay["H"], lay["block"], q)
            assert mdl is not None
    nuc = _lm(map3, "nuclear")
    em = models.landmark_emitters("nuclear", nuc.w, nuc.h, _local_blocks(nuc), _local_site(nuc))
    assert any(k == "steam_big" for *_xyz, k in em)
    assert any(k == "steam" for *_xyz, k in em)
    assert models.landmark_emitters("hospital", 6, 5, [], (0, 0, 4, 3)) == []


def _local_blocks(lm):
    return [(x - lm.tx, y - lm.ty, w, h) for (x, y, w, h) in lm.blocks]


def _local_site(lm):
    x, y, w, h = lm.site
    return (x - lm.tx, y - lm.ty, w, h)


# ---------------------------------------------------------------------------
# terrain, preview, minimap
# ---------------------------------------------------------------------------

def _bare(m):
    """``m`` without its landmarks and railways (same tiles)."""
    b = GameMap.from_dict(m.to_dict())
    b.landmarks = []
    b.rails = []
    if getattr(b, "rail", None) is not None:
        b.rail = bytearray(len(b.rail))
    return b


def test_terrain_bakes_scenery_markings_rails_and_radiation(bank, map3):
    from wasteland.terrain import CHUNK, TerrainRenderer
    tr = TerrainRenderer(map3)
    assert tr._lms and tr._rail is not None and tr._rail_lines
    # no decals on a compound or its ring, nor on a railway
    W = map3.width
    for _kind, _var, x, y in tr._decals:
        tx, ty = int(x // TILE), int(y // TILE)
        if 0 <= tx < W and 0 <= ty < map3.height:
            assert not tr._lm_keep[ty * W + tx]
    plain = TerrainRenderer(_bare(map3))
    for kind in KINDS:
        lm = _lm(map3, kind)
        cx, cy = lm.centre_px()
        ch = (int(cx // CHUNK), int(cy // CHUNK))
        a = pygame.image.tobytes(tr._build_chunk(*ch), "RGB")
        b = pygame.image.tobytes(plain._build_chunk(*ch), "RGB")
        assert a != b, kind
    # the radiation tint and the landmark sprites are cached
    assert tr._rad_tints and tr._lm_sprites
    # a railway tile differs from the bare map
    run = map3.rails[0]
    x, y = run[len(run) // 2]
    ch = (x * TILE // CHUNK, y * TILE // CHUNK)
    s1, s2 = tr._build_chunk(*ch), plain._build_chunk(*ch)
    px = ((x + 0.5) * TILE - ch[0] * CHUNK, (y + 0.5) * TILE - ch[1] * CHUNK)
    win = pygame.Rect(int(px[0]) - 12, int(px[1]) - 12, 24, 24).clip(s1.get_rect())
    assert pygame.image.tobytes(s1.subsurface(win), "RGB") != \
        pygame.image.tobytes(s2.subsurface(win), "RGB")


@pytest.mark.parametrize("gen", [1, 2])
def test_older_generators_have_no_landmark_graphics(bank, gen):
    from wasteland.preview import draw_landmarks
    from wasteland.terrain import TerrainRenderer
    m = GameMap.generate(5, "small", 2, generator=gen)
    tr = TerrainRenderer(m)
    assert tr._lms == [] and tr._rail is None and tr._rail_lines == []
    s = pygame.Surface((128, 128))
    s.fill((1, 2, 3))
    before = pygame.image.tobytes(s, "RGB")
    draw_landmarks(s, m, 128 / m.width)
    assert pygame.image.tobytes(s, "RGB") == before


def test_preview_and_minimap_show_landmarks_rails_and_radiation(bank, map3, monkeypatch):
    from wasteland import preview
    from wasteland.terrain import TerrainRenderer
    size = 256
    with_lm = preview.render_preview(map3, size)
    monkeypatch.setattr(preview, "draw_landmarks", lambda *a, **k: None)
    without = preview.render_preview(map3, size)
    monkeypatch.undo()
    assert pygame.image.tobytes(with_lm, "RGB") != pygame.image.tobytes(without, "RGB")
    sc = size / map3.width
    nuc = _lm(map3, "nuclear")
    sx, sy, _sw, _sh = nuc.site
    c = with_lm.get_at((int((sx + 1.5) * sc), int((sy + 1.5) * sc)))
    assert c.r > 180 and c.g > 150 and c.b < 120              # the yellow nuclear core
    hos = _lm(map3, "hospital")
    hx, hy, hw, hh = hos.site
    assert any(with_lm.get_at((int((hx + i / 4 * hw) * sc), int((hy + j / 4 * hh) * sc))).r > 170
               and with_lm.get_at((int((hx + i / 4 * hw) * sc),
                                   int((hy + j / 4 * hh) * sc))).g < 90
               for i in range(1, 4) for j in range(1, 4))      # its red cross
    mm = TerrainRenderer(map3).minimap_base(size)
    assert mm.get_size() == (size, size)
    c2 = mm.get_at((int((sx + 1.5) * sc), int((sy + 1.5) * sc)))
    assert c2.r > 180 and c2.b < 120


# ---------------------------------------------------------------------------
# view and effects
# ---------------------------------------------------------------------------

def _renderer(w, bank):
    from wasteland.camera import Camera
    from wasteland.effects import Effects
    from wasteland.terrain import TerrainRenderer
    from wasteland.view import WorldRenderer
    tr = TerrainRenderer(w.map)
    fx = Effects(seed=w.seed)
    ren = WorldRenderer(w, bank, tr, fx)
    cam = Camera(0, 0, pygame.Rect(0, 0, 800, 600), w.map.width * TILE, w.map.height * TILE)
    if hasattr(cam, "set_map"):
        cam.set_map(w.map)
    return ren, cam, fx


def test_view_draws_crates_rings_labels_and_loads(bank, world3, monkeypatch):
    w = world3
    for p in w.players:
        p.explored[:] = b"\x01" * len(p.explored)
    ren, cam, fx = _renderer(w, bank)
    nuc = _lm(w.map, "nuclear")
    cx, cy = nuc.centre_px()
    cam.center_on(cx, cy)
    calls = {}
    for name in ("_draw_radiation", "_draw_landmark_items", "_draw_uranium_load"):
        orig = getattr(ren, name)

        def spy(*a, _n=name, _o=orig, **k):
            calls[_n] = calls.get(_n, 0) + 1
            return _o(*a, **k)
        monkeypatch.setattr(ren, name, spy)
    surf = pygame.Surface((800, 600))
    ren.draw(surf, cam, 0, selection=set())
    base = pygame.image.tobytes(surf, "RGB")
    # a uranium crate and a carrier
    d = w.spawn_unit(0, "bulldozer", cx - 3 * TILE, cy + 5 * TILE)
    d.uranium = 1
    w.uranium_drops.append({"id": 777, "x": cx + 4 * TILE, "y": cy + 4 * TILE})
    try:
        ren.draw(surf, cam, 0, selection=set())
        assert pygame.image.tobytes(surf, "RGB") != base
        assert calls.get("_draw_radiation") and calls.get("_draw_landmark_items")
        assert calls.get("_draw_uranium_load")
        # the site label carries the uranium count (last seen)
        st = next(s for s in w.sites if s.get("landmark") is not None and s["kind"] == "nuclear")
        assert ren._lm_value(0, st, "uranium") == int(st["uranium"])
        # steam from the cooling tower and the reactor
        em = ren._landmark_emitters()
        assert any(e[3] == "steam_big" for e in em)
        n0 = len(fx.particles)
        for _ in range(20):
            ren._landmark_ambient([e for e in w.entities.values() if e.kind == "unit"], 1 / 30)
        assert len(fx.particles) > n0
    finally:
        w.uranium_drops[:] = [c for c in w.uranium_drops if c["id"] != 777]
        d.alive = False
        w.entities.pop(d.id, None)


def test_effects_voice_the_landmark_events():
    from wasteland.effects import Effects
    fx = Effects(seed=1)
    fx.world = types.SimpleNamespace(entities={})
    evs = [{"type": "loot_cache", "pid": 0, "x": 100.0, "y": 100.0, "oil": 1500},
           {"type": "uranium_loaded", "pid": 0, "x": 100.0, "y": 100.0, "left": 2},
           {"type": "uranium_delivered", "pid": 0, "x": 100.0, "y": 100.0},
           {"type": "uranium_dropped", "pid": 0, "x": 100.0, "y": 100.0},
           {"type": "uranium_lost", "pid": 0, "x": 100.0, "y": 100.0}]
    for ev in evs:
        n = len(fx.particles)
        fx.handle(ev)
        assert len(fx.particles) > n, ev["type"]
    n = len(fx.particles)
    fx.emit_steam(10.0, 10.0, 30.0)
    fx.rad_motes(10.0, 10.0, 3)
    assert len(fx.particles) >= n + 4


# ---------------------------------------------------------------------------
# sound
# ---------------------------------------------------------------------------

def test_sounds_of_the_landmark_events_and_the_geiger_loop():
    assert sound.SYNTH_VERSION >= 10
    assert sound.GEIGER_LOOP in sound.LOOP_NAMES
    assert sound.GEIGER_LOOP not in sound.BURST_LOOPS
    names = set(sound.sound_names())
    assert {"geiger", "geiger_burst", "uranium_charge"} <= names
    pcm = sound.synthesize_variants(names=["geiger", "geiger_burst", "uranium_charge"])
    for name, vs in pcm.items():
        v = vs[0]
        assert max(abs(x) for x in v) > 0.5, name
    g = pcm["geiger"][0]
    assert abs(g[0] - g[-1]) < 0.05                    # seamless


def test_geiger_level_follows_the_nearest_explored_zone(world3):
    w = world3
    sm = sound.SoundManager.__new__(sound.SoundManager)
    nuc = _lm(w.map, "nuclear")
    cx, cy = nuc.centre_px()
    zones = w.radiation_zones()
    assert zones
    p = w.players[0]
    saved = bytes(p.explored)
    try:
        p.explored[:] = b"\x01" * len(p.explored)
        sm.listener = pygame.Rect(0, 0, 800, 600)
        sm.listener.center = (int(cx), int(cy))
        lvl, _pan = sm._geiger_scan(w, 0)
        assert lvl == pytest.approx(1.0)
        sm.listener.center = (int(cx + 1500), int(cy))
        far, _ = sm._geiger_scan(w, 0)
        sm.listener.center = (int(cx + zones[0]["radius"] + 200), int(cy))
        mid, pan = sm._geiger_scan(w, 0)
        assert far < mid < 1.0 and pan < 0.0            # the zone is to the left
        p.explored[:] = bytes(len(p.explored))
        sm.listener.center = (int(cx), int(cy))
        assert sm._geiger_scan(w, 0)[0] == 0.0          # unexplored: silent
    finally:
        p.explored[:] = saved


# ---------------------------------------------------------------------------
# the game: input and HUD
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def game(bank, tmp_path_factory):
    import os
    from wasteland.app import App, GameScene
    old = os.environ.get("WASTELAND_HOME")
    os.environ["WASTELAND_HOME"] = str(tmp_path_factory.mktemp("home"))
    pygame.event.clear()
    s = UserSettings()
    s.resolution = [1280, 720]
    a = App(["--quickstart", "coalition", "--seed", "3", "--map-size", "medium",
             "--no-sound", "--windowed"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    assert isinstance(a.top, GameScene)
    assert a.top.world.map.generator == GENERATOR_VERSION
    yield a
    pygame.event.clear()
    if old is None:
        os.environ.pop("WASTELAND_HOME", None)
    else:
        os.environ["WASTELAND_HOME"] = old


def _explore(w, pid=0):
    w.players[pid].explored[:] = b"\x01" * len(w.players[pid].explored)


def _show(w, x, y, pid=0):
    """Make the tile under the px point visible to ``pid`` (crates are only
    known while seen)."""
    W = w.map.width
    w.players[pid].visible[int(y // TILE) * W + int(x // TILE)] = 1


def _spawn(w, role, x, y, **kw):
    u = w.spawn_unit(0, role, x, y)
    u._test = True
    u.__dict__.update(kw)
    return u


def _clear(w):
    for e in list(w.entities.values()):
        if getattr(e, "_test", False):
            e.alive = False
            w.entities.pop(e.id, None)
    w.uranium_drops[:] = [c for c in w.uranium_drops if c["id"] < 900]


def test_cursors_for_taking_and_delivering_uranium(game):
    from wasteland.input import CURSORS
    a = game
    g = a.top
    w = g.world
    inp = g.input
    assert {"take_uranium", "deliver_uranium"} <= set(CURSORS)
    _explore(w)
    nuc = _lm(w.map, "nuclear")
    cx, cy = nuc.centre_px()
    g.camera.center_on(cx, cy)
    d = _spawn(w, "bulldozer", cx - 2 * TILE, cy + 6 * TILE)
    for _ in range(3):
        a.step(1 / 30)
    try:
        inp.selection = {d.id}
        # the plant itself (its fuel store): take
        st = next(s for s in w.sites if s.get("landmark") is not None and s["kind"] == "nuclear")
        sx, sy = (st["tx"] + st["w"] / 2) * TILE, (st["ty"] + st["h"] / 2) * TILE
        assert inp._command_kind(None, sx, sy) == "take_uranium"
        # a crate: take, even though a bulldozer would otherwise "fix" things
        w.uranium_drops.append({"id": 901, "x": cx + 4 * TILE, "y": cy + 5 * TILE})
        _show(w, cx + 4 * TILE, cy + 5 * TILE)
        assert inp._command_kind(None, cx + 4 * TILE, cy + 5 * TILE) == "take_uranium"
        # loaded: the main building delivers
        d.uranium = 1
        hq = next(b for b in w.buildings_of(0) if b.role == "main_building")
        assert inp._command_kind(hq, hq.x, hq.y) == "deliver_uranium"
        hq.hp = hq.max_hp * 0.5
        assert not inp._dozers_fix(hq)
        hq.hp = hq.max_hp
        # the right-click orders it, with a marker
        inp.markers.clear()
        assert inp.command_at(hq.x, hq.y)
        assert d.order == "deliver_uranium"
        assert inp.markers and inp.markers[-1][2] == "deliver_uranium"
        from wasteland.input import _make_cursor
        for name in ("take_uranium", "deliver_uranium"):
            surf, hot = _make_cursor(name)
            assert surf.get_bounding_rect().w > 10
    finally:
        _clear(w)


def test_hover_plate_of_a_free_landmark_and_a_crate(game):
    a = game
    g = a.top
    w = g.world
    inp = g.input
    _explore(w)
    inp.selection = set()
    texts = []
    orig = inp._plate
    inp._plate = lambda s, pos, lines, below=18: texts.extend(t for t, *_ in lines)
    try:
        # (generator 5: a medium map has one group besides the plant, military)
        kinds = [k for k in ("military", "nuclear", "hospital")
                 if any(s.get("landmark") is not None and s["kind"] == k for s in w.sites)]
        assert {"military", "nuclear"} <= set(kinds)
        for kind in kinds:
            st = next(s for s in w.sites if s.get("landmark") is not None and s["kind"] == kind
                      and s["bid"] is None)
            x, y = (st["tx"] + st["w"] / 2) * TILE, (st["ty"] + st["h"] / 2) * TILE
            g.camera.center_on(x, y)
            a.mouse_pos = tuple(int(v) for v in g.camera.ground_to_screen(x, y))
            texts.clear()
            assert inp._draw_landmark_label(a.screen)
            info = w.landmark_info(st["id"])
            assert texts[0] == info["name"]
            assert any("holds" in t for t in texts)
            if kind == "nuclear":
                assert any("Uranium" in t for t in texts)
                assert any("RADIATION" in t for t in texts)
            if kind == "military":
                assert any("oil" in t.lower() for t in texts)
        w.uranium_drops.append({"id": 902, "x": x + 3 * TILE, "y": y})
        _show(w, x + 3 * TILE, y)
        a.mouse_pos = tuple(int(v) for v in g.camera.ground_to_screen(x + 3 * TILE, y))
        texts.clear()
        assert inp._draw_landmark_label(a.screen)
        assert texts[0] == "Uranium crate"
    finally:
        inp._plate = orig
        _clear(w)
    # in the real overlay, after the mouse rests
    for _ in range(20):
        a.step(1 / 30)
    a.draw()


def test_deliver_button_energy_tooltip_notifications_and_minimap(game):
    a = game
    g = a.top
    w = g.world
    hud = g.hud
    pid = g.pid
    _explore(w)
    p = w.players[pid]
    hq = next(b for b in w.buildings_of(pid) if b.role == "main_building")
    d = _spawn(w, "bulldozer", hq.x + 3 * TILE, hq.y + 3 * TILE, uranium=1)
    try:
        g.input.selection = {d.id}
        for _ in range(3):
            a.step(1 / 30)
        a.draw()
        from wasteland.hud import ABILITY_KEYS, ABILITY_KEY_NAMES, ABILITY_ORDER
        assert "deliver_uranium" in ABILITY_ORDER
        assert ABILITY_KEYS["deliver_uranium"] == pygame.K_h
        assert ABILITY_KEY_NAMES["deliver_uranium"] == "H"
        btn = next(b for b in hud.ability_buttons if b.role == "deliver_uranium")
        assert btn.name == "DELIVER URANIUM" and btn.enabled and btn.key == "H"
        hud._click_ability(btn, 1)
        assert d.order == "deliver_uranium"
        # energy tooltip with the uranium bonus
        import wasteland.hud as hudmod
        p.energy_bonus, p.uranium_loads = 400, 2
        tips = []
        real = hudmod.draw_tooltip
        hudmod.draw_tooltip = lambda surf, pos, lines, *a_, **k: tips.append(list(lines))
        try:
            a.mouse_pos = hud.energy_rect.center
            for _ in range(3):
                a.step(1 / 30)
            hud.hover_area = "energy"
            a.draw()
        finally:
            hudmod.draw_tooltip = real
        assert any(t == "Uranium: +400 (2 loads)" for ls in tips for t, _c in ls)
        # notifications
        msgs = []
        orig = hud.notify
        hud.notify = lambda m, kind="info": msgs.append((m, kind))
        try:
            nuc = _lm(w.map, "nuclear")
            for ev in ({"type": "garrison_taken", "pid": pid, "landmark": "station",
                        "x": 10.0, "y": 10.0, "id": 1, "role": "garrison_station"},
                       {"type": "loot_cache", "pid": pid, "oil": 1500, "x": 0.0, "y": 0.0},
                       {"type": "radiation", "pid": pid, "x": 0.0, "y": 0.0, "ids": []},
                       {"type": "uranium_loaded", "pid": pid, "left": 2, "x": 0.0, "y": 0.0},
                       {"type": "uranium_loaded", "pid": pid, "left": None, "x": 0.0, "y": 0.0},
                       {"type": "uranium_delivered", "pid": pid, "energy": 200, "total": 400,
                        "x": 0.0, "y": 0.0},
                       {"type": "uranium_dropped", "pid": pid, "x": 0.0, "y": 0.0},
                       {"type": "uranium_lost", "pid": pid, "x": 0.0, "y": 0.0},
                       {"type": "uranium_lost", "pid": None, "x": 0.0, "y": 0.0},
                       {"type": "garrison_taken", "pid": 1, "landmark": "military",
                        "x": hq.x, "y": hq.y, "id": 2,
                        "role": "garrison_military"}):
                hud.handle_world_event(ev)
        finally:
            hud.notify = orig
        text = " | ".join(m for m, _k in msgs)
        assert "Train Station taken" in text
        assert "+1500 oil" in text and "radiation" in text
        assert "2 left" in text and "crate picked up" in text
        assert "+200 energy (total +400)" in text
        assert "dropped" in text and "lost" in text
        assert text.count("lost") == 1                     # only our own load
        assert "enemy took" in text                        # seen (fog off / explored)
        # minimap: a seen crate blinks on it
        w.uranium_drops.append({"id": 903, "x": hq.x + 6 * TILE, "y": hq.y})
        s = pygame.Surface((200, 200))
        s.fill((0, 0, 0))
        k = 200 / (w.map.width * TILE)
        hud._draw_minimap_uranium(s, 0, 0, k)
        cpx = s.get_at((int((hq.x + 6 * TILE) * k), int(hq.y * k)))
        assert cpx.r > 150 and cpx.g > 150
    finally:
        p.energy_bonus, p.uranium_loads = 0, 0
        hud.hover_area = None
        _clear(w)


# ---------------------------------------------------------------------------
# the fog of war: what a player knows of the landmarks and crates
# ---------------------------------------------------------------------------

def _fog_world():
    w = World(3, "medium", fog_of_war=True, generator=7,       # (the landmarks of this map)
              players=[{"faction": "coalition"}, {"faction": "raiders"}])
    w.update(1 / 30)
    return w


def _see(w, st, pid=0, on=True):
    """Make the core of site ``st`` (not) visible to ``pid`` and run the
    memory pass the fog update ends with."""
    W = w.map.width
    cx, cy = st["tx"] + st["w"] // 2, st["ty"] + st["h"] // 2
    w.players[pid].explored[cy * W + cx] = 1
    w.players[pid].visible[cy * W + cx] = 1 if on else 0
    w._remember_sites()
    assert w.tile_visible(pid, cx, cy) == on


def _lsite(w, kind):
    return next(s for s in w.sites if s.get("landmark") is not None and s["kind"] == kind)


def test_a_crate_under_the_fog_stays_hidden():
    """A crate dropped where the player cannot see now (an enemy carrier died
    there) is neither hovered, cursored nor ordered to - like the renderer."""
    from wasteland.mapgen import DIRT, SAND
    w = _fog_world()
    W = w.map.width
    tx, ty = next((x, y) for y in range(5, w.map.height - 5) for x in range(5, W - 5)
                  if not w.tile_visible(0, x, y) and w.map.tiles[y * W + x] in (SAND, DIRT))
    w.players[0].explored[ty * W + tx] = 1
    x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
    w.uranium_drops.append({"id": 77, "x": x, "y": y})
    d = w.spawn_unit(0, "bulldozer", 20 * TILE, 20 * TILE)
    assert w.uranium_at(x, y, 0) is None
    assert w.smart_action([d.id], x, y) == "move"
    w.players[0].visible[ty * W + tx] = 1
    assert w.uranium_at(x, y, 0)["id"] == 77
    assert w.smart_action([d.id], x, y) == "collect"


def test_a_capture_or_a_drained_plant_under_the_fog_does_not_show(bank):
    w = _fog_world()
    st = _lsite(w, "nuclear")
    x, y = (st["tx"] + st["w"] / 2) * TILE, (st["ty"] + st["h"] / 2) * TILE
    _see(w, st)
    _see(w, st, on=False)
    d = w.spawn_unit(0, "bulldozer", (st["tx"] - 30) * TILE, st["ty"] * TILE)
    assert w.smart_action([d.id], x, y) == "collect"
    # the enemy empties it in the fog: the cursor still offers it
    st["uranium"] = 0
    assert w.smart_action([d.id], x, y) == "collect"
    assert w.can_take_uranium(d, st["id"], known=True)[0]
    assert not w.can_take_uranium(d, st["id"])[0]
    st["uranium"] = 3
    # ... and takes it: still free as far as player 0 knows
    sol = w.spawn_unit(1, "soldier", x, y + 3 * TILE)
    assert w.enter_site(sol, st) and st["bid"] is not None
    assert not w.is_visible_to(w.entities[st["bid"]], 0)
    assert w.site_at(x, y) is None                    # (the live sim state)
    assert w.site_at(x, y, 0) is st
    assert w.site_known(st, 0)["holder"] is None
    assert w.smart_action([d.id], x, y) == "collect"
    # the renderer keeps drawing the neutral plant and its capacity label
    ren, cam, fx = _renderer(w, bank)
    drawn = []

    class Spy:
        def __getattr__(self, name):
            return getattr(bank, name)

        def neutral_building(self, faction, role):
            drawn.append(role)
            return bank.neutral_building(faction, role)
    ren.sprites = Spy()
    cam.center_on(x, y)
    vr = pygame.Rect(0, 0, 800, 600)
    ox, oy = -cam.x, -cam.y
    ren._draw_site_models(pygame.Surface((800, 600)), 0, ox, oy, vr)
    assert "garrison_nuclear" in drawn
    # a right-click sends the dozer there (no refusal that would give it away)
    w.drain_events()
    w.cmd_smart([d.id], x, y)
    assert d.order == "move"
    assert not [e for e in w.drain_events() if e["type"] in ("cannot_build", "cannot_move")]
    # once seen, the capture is known: the model goes, the cursor too
    _see(w, st)
    assert w.site_at(x, y, 0) is None and w.site_known(st, 0)["holder"] == 1
    drawn.clear()
    ren._draw_site_models(pygame.Surface((800, 600)), 0, ox, oy, vr)
    assert "garrison_nuclear" not in drawn
    assert w.smart_action([d.id], x, y) != "collect"
    # it stays known as held after the fog closes again
    _see(w, st, on=False)
    assert w.site_known(st, 0)["holder"] == 1


def test_landmark_info_by_site_id_when_ids_clash():
    """Site ids and early entity ids overlap: the hover plate asks by site id."""
    w = World(3, "medium", fog_of_war=False, generator=7,      # (the landmarks of this map)
              players=[{"faction": "coalition"}, {"faction": "raiders"}])
    nuc = _lsite(w, "nuclear")
    sol = w.spawn_unit(1, "soldier", nuc["tx"] * TILE, (nuc["ty"] - 1) * TILE)
    other = next(s for s in w.sites if s.get("landmark") is not None and s["bid"] is None
                 and s["kind"] != "nuclear" and s["id"] >= w.next_id)
    while w.next_id < other["id"]:
        w.spawn_unit(0, "soldier", 10 * TILE, 10 * TILE)
    assert w.enter_site(sol, nuc) and nuc["bid"] == other["id"]
    assert w.landmark_info(nuc["bid"])["kind"] == "nuclear"      # (a building id)
    info = w.landmark_info(sid=other["id"])
    assert info["kind"] == other["kind"] and info["site"] == other["id"]
    assert info["holder"] is None


def test_last_seen_landmark_stock_is_kept_by_the_world_and_saved(bank):
    """What a player last saw of a plant's uranium / a base's loot is kept
    world-side (also for sites watched off-screen) and saved."""
    w = _fog_world()
    nuc, mil = _lsite(w, "nuclear"), next(s for s in w.sites if s["kind"] == "military")
    # watched by units while the camera is elsewhere: no renderer involved
    nuc["uranium"], mil["loot"] = 1, 0
    for st in (nuc, mil):
        _see(w, st)
        _see(w, st, on=False)
    nuc["uranium"], mil["loot"] = 2, data.MILITARY_LOOT    # (changes in the fog)
    assert w.site_known(nuc, 0)["uranium"] == 1 and w.site_known(mil, 0)["loot"] == 0
    # never seen by player 1: the initial stock
    assert w.site_known(nuc, 1)["uranium"] == data.URANIUM_PER_SITE
    d = w.to_dict()
    assert d["site_memory"][0]
    w2 = World.from_dict(d)
    assert w2.to_dict()["site_memory"] == d["site_memory"]
    n2 = next(s for s in w2.sites if s["id"] == nuc["id"])
    m2 = next(s for s in w2.sites if s["id"] == mil["id"])
    ren, _cam, _fx = _renderer(w2, bank)
    assert ren._lm_value(0, n2, "uranium") == 1
    assert ren._lm_value(0, m2, "loot") == 0
    # an old save without the key: nothing remembered
    d.pop("site_memory")
    w3 = World.from_dict(d)
    n3 = next(s for s in w3.sites if s["id"] == nuc["id"])
    assert w3.site_known(n3, 0)["uranium"] == data.URANIUM_PER_SITE
