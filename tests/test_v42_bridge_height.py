"""Section 48: high and low bridges (map part).

"Some bridge are high enough that ships can swim underneath them others
block".  ``Bridge.high`` is derived at generation (kind, span, symmetry
group; generator 4 varies the middle spans from its own stream), never
random for generator 1-3 maps and never saved.  ``GameMap.ship_blocked`` is
the navigation query for the naval units that come later.

This file holds the map part; the simulation / render parts live further
down (see their own section headers).
"""
import functools

import pytest

from wasteland.mapgen import (BRIDGE, HIGH_BRIDGE_SPAN, WATER, Bridge,
                              GameMap, bridge_default_high)


@functools.lru_cache(maxsize=None)
def _gen(seed, size, np_=2, map_type="mixed", water="high", generator=4):
    # (generator 4 pinned: generator 5 drops bridges that save no detour)
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water,
                            generator=generator)


CASES = [(5, "medium", 2, "mixed", "high"), (3, "large", 4, "mixed", "high"),
         (2063, "medium", 3, "mixed", "lakes"), (2147, "large", 5, "mixed", "lakes"),
         (2049, "medium", 2, "open", "lakes"), (12, "huge", 6, "mixed", "high")]


def _groups(m):
    out = {}
    for b in m.bridges:
        if b.group >= 0:
            out.setdefault(b.group, []).append(b)
    return out


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

def test_default_height_rule():
    assert HIGH_BRIDGE_SPAN == 4
    assert bridge_default_high("highway", 1) and bridge_default_high("highway", 8)
    assert not bridge_default_high("link", 8) and not bridge_default_high("link", 2)
    assert bridge_default_high("river", 4) and bridge_default_high("river", 7)
    assert not bridge_default_high("river", 3) and not bridge_default_high("river", 1)


def test_bridge_derives_its_height_and_round_trips():
    tiles = [(10, 5), (11, 5), (12, 5), (13, 5)]
    b = Bridge(0, tiles, True, 1, ((9, 5), (14, 5)), "river")
    assert b.span == 4 and b.high and b.group == -1
    assert not Bridge(1, tiles[:3], True, 1, ((9, 5), (13, 5)), "river").high
    assert not Bridge(2, tiles, True, 1, ((9, 5), (14, 5)), "link").high
    assert Bridge(3, tiles[:1], True, 1, ((9, 5), (11, 5)), "highway").high
    low = Bridge(4, tiles, True, 1, ((9, 5), (14, 5)), "river", high=False, group=7)
    d = low.to_dict()
    assert d["high"] is False and d["group"] == 7
    r = Bridge.from_dict(d)
    assert (r.tiles, r.horizontal, r.width, r.ends, r.kind, r.high, r.group) == \
        (low.tiles, low.horizontal, low.width, low.ends, low.kind, False, 7)
    del d["high"]                                  # missing: derived from kind and span
    assert Bridge.from_dict(d).high is True
    assert "low" in repr(low) and "high" in repr(b)


# ---------------------------------------------------------------------------
# generated maps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES)
def test_generated_heights_follow_the_rules(case):
    m = _gen(*case)
    assert m.bridges
    for b in m.bridges:
        assert isinstance(b.high, bool)
        if b.kind == "highway":
            assert b.high
        elif b.kind == "link":
            assert not b.high
    for g, bs in _groups(m).items():
        assert len({b.high for b in bs}) == 1, g          # a symmetry group: one height
        span = min(b.span for b in bs)
        if span >= HIGH_BRIDGE_SPAN:
            assert bs[0].high
        elif span < HIGH_BRIDGE_SPAN - 1:
            assert not bs[0].high


def test_generator_4_has_high_and_low_river_crossings():
    highs = lows = 0
    for case in CASES:
        for b in _gen(*case).bridges:
            if b.kind == "river":
                highs += b.high
                lows += not b.high
    assert highs >= 3 and lows >= 3


@pytest.mark.parametrize("generator", [2, 3])
def test_older_generators_get_the_plain_rule(generator):
    """Never random for generator 1-3 maps: kind and the group's shortest span."""
    for seed, size, np_ in ((5, "medium", 2), (3, "large", 4), (9, "medium", 3)):
        m = _gen(seed, size, np_, "mixed", "high", generator)
        groups = _groups(m)
        for b in m.bridges:
            span = min(c.span for c in groups[b.group]) if b.group >= 0 else b.span
            assert b.high == bridge_default_high(b.kind, span), b


def test_heights_are_deterministic_and_regenerate_from_the_seed():
    for case in CASES[:4]:
        m = _gen(*case)
        a = GameMap.generate(*case[:3], map_type=case[3], water=case[4], generator=4)
        assert [(b.tiles, b.high) for b in a.bridges] == [(b.tiles, b.high) for b in m.bridges]
        r = GameMap.from_dict(m.to_dict())
        assert [(b.tiles, b.high) for b in r.bridges] == [(b.tiles, b.high) for b in m.bridges]
        assert not any("bridge" in k for k in m.to_dict())   # derived, never saved


# ---------------------------------------------------------------------------
# GameMap.ship_blocked (navigation for later naval units)
# ---------------------------------------------------------------------------

def test_ship_blocked():
    m = GameMap.generate(5, "medium", 2, water="high", generator=4)
    n = m.width
    hi = next(b for b in m.bridges if b.high)
    lo = next(b for b in m.bridges if not b.high)
    # land, off the map: blocked; open water: free
    land = next((x, y) for y in range(n) for x in range(n)
                if m.tiles[y * n + x] not in (WATER, BRIDGE))
    water = next((x, y) for y in range(n) for x in range(n) if m.tiles[y * n + x] == WATER)
    assert m.ship_blocked(*land) and not m.ship_blocked(*water)
    assert m.ship_blocked(-1, 0) and m.ship_blocked(0, n)
    # a standing high deck lets ships pass, a standing low one blocks them
    assert all(not m.ship_blocked(x, y) for x, y in hi.tiles)
    assert all(m.ship_blocked(x, y) for x, y in lo.tiles)
    # destroying a low bridge opens the waterway, rebuilding closes it again
    m.set_bridge_intact(lo.id, False)
    assert all(not m.ship_blocked(x, y) for x, y in lo.tiles)
    m.set_bridge_intact(lo.id, True)
    assert all(m.ship_blocked(x, y) for x, y in lo.tiles)
    m.set_bridge_intact(hi.id, False)
    assert all(not m.ship_blocked(x, y) for x, y in hi.tiles)


def test_preview_draws_high_bridges_brighter():
    from wasteland.preview import BRIDGE_DECK, BRIDGE_DECK_HIGH, render_preview
    m = _gen(5, "medium", 2, "mixed", "high")
    s = render_preview(m, m.width * 6)
    seen = set()
    for b in m.bridges:
        tx, ty, w, h = b.rect_tiles()
        seen.add(tuple(s.get_at((int((tx + w / 2.0) * 6), int((ty + h / 2.0) * 6))))[:3])
    assert BRIDGE_DECK_HIGH in seen and BRIDGE_DECK in seen


# ---------------------------------------------------------------------------
# simulation: the live game (bridges.py) and save / load
# ---------------------------------------------------------------------------

def _world(case=(5, "medium", 2, "mixed", "high")):
    from wasteland.world import World
    seed, size, np_, mtype, water = case
    m = GameMap.from_dict(_gen(*case).to_dict())          # a fresh copy
    return World(seed, size, fog_of_war=False, _empty=True, _map=m, map_type=mtype,
                 water=water)


def _run(w, seconds):
    from wasteland.settings import SIM_DT
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def _reload(w):
    import json
    from wasteland.world import World
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def _blocked(w, b):
    return [w.ship_blocked(x, y) for x, y in b.tiles]


def test_world_bridge_height_notes():
    from wasteland.bridges import HIGH_BRIDGE_NOTE, LOW_BRIDGE_NOTE
    assert HIGH_BRIDGE_NOTE == "High bridge - ships pass under"
    assert LOW_BRIDGE_NOTE == "Low bridge - blocks ships"
    w = _world()
    for b in w.map.bridges:
        assert w.bridge_high(b.id) is b.high
        assert w.bridge_height_note(b.id) == (HIGH_BRIDGE_NOTE if b.high else LOW_BRIDGE_NOTE)


def test_ship_blocked_follows_collapse_rebuild_and_save_load():
    from wasteland import data
    w = _world()
    lo = next(b for b in w.map.bridges if not b.high)
    hi = next(b for b in w.map.bridges if b.high)
    assert all(_blocked(w, lo)) and not any(_blocked(w, hi))
    # the low deck is hit: it still blocks while it crumbles, opens once it falls
    st = w.bridges[lo.id]
    st["hp"] = 1.0
    x, y = w.bridge_centre(lo.id)
    w.damage_bridges(x, y, 8.0, 100.0, "bomb", 1, direct=True)
    assert st["state"] == "collapsing"
    assert all(_blocked(w, lo))
    _run(w, data.BRIDGE_COLLAPSE_DELAY + 0.3)
    assert st["state"] == "destroyed" and not w.map.bridge_intact(lo.id)
    assert not any(_blocked(w, lo))
    # a saved game keeps the waterway open (and every height)
    w2 = _reload(w)
    assert [(b.tiles, b.high, b.group) for b in w2.map.bridges] == \
        [(b.tiles, b.high, b.group) for b in w.map.bridges]
    assert w2.bridges[lo.id]["state"] == "destroyed"
    assert not any(_blocked(w2, lo)) and not any(_blocked(w2, hi))
    # rebuilt: closed again, also after the next save / load
    w2._restore_bridge(w2.bridges[lo.id], by=0)
    assert all(_blocked(w2, lo))
    w3 = _reload(w2)
    assert w3.bridges[lo.id]["state"] == "intact" and all(_blocked(w3, lo))
    # a fallen high bridge leaves open water too
    w3._set_deck(hi.id, False)
    assert not any(_blocked(w3, hi))


def test_heights_on_a_lakes_world_survive_save_and_load():
    w = _world((2063, "medium", 3, "mixed", "lakes"))
    assert any(b.kind == "river" for b in w.map.bridges)
    w2 = _reload(w)
    assert [(b.id, b.kind, b.high) for b in w2.map.bridges] == \
        [(b.id, b.kind, b.high) for b in w.map.bridges]
    n = w.map.width
    assert [w2.ship_blocked(i % n, i // n) for i in range(n * n)] == \
        [w.ship_blocked(i % n, i // n) for i in range(n * n)]


# ---------------------------------------------------------------------------
# render and UI: a high deck stands tall, a low one sits on the water
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bank():
    import pygame
    pygame.init()
    if pygame.display.get_surface() is None:
        pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


def _zs(mdl):
    return [v[2] for p in mdl.parts for v in p.verts]


@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("width", [1, 2])
def test_high_and_low_bridge_models(horizontal, width):
    from wasteland import models
    from wasteland.settings import TILE
    assert models.BRIDGE_WATER_Z_HIGH < models.BRIDGE_WATER_Z - 15
    for n in (1, 3, 5):
        lo = models.bridge_model(n, width, "intact", 2, horizontal)
        hi = models.bridge_model(n, width, "intact", 2, horizontal, high=True)
        assert lo is models.bridge_model(n, width, "intact", 2, horizontal, high=False)
        assert hi is models.bridge_model(n, width, "intact", 2, horizontal, True)  # cached
        assert hi is not lo
        # low: flat, just above the water; high: tall pillars down to the
        # far water line and a steel arch over the deck
        assert max(_zs(lo)) <= 5.0 and min(_zs(lo)) >= models.BRIDGE_WATER_Z - 4.0
        assert min(_zs(hi)) <= models.BRIDGE_WATER_Z_HIGH
        assert min(_zs(hi)) >= models.BRIDGE_WATER_Z_HIGH - 4.0
        assert max(_zs(hi)) >= 12.0
        xs = [v[0] for p in hi.parts for v in p.verts]
        ys = [v[1] for p in hi.parts for v in p.verts]
        long_, across = (n + 2) * TILE, width * TILE
        bw, bh = (long_, across) if horizontal else (across, long_)
        assert -12 <= min(xs) and max(xs) <= bw + 12
        assert -12 <= min(ys) and max(ys) <= bh + 12
        dmg = models.bridge_model(n, width, "damaged", 2, horizontal, high=True)
        assert min(_zs(dmg)) <= models.BRIDGE_WATER_Z_HIGH
    # the fallen look and the rebuild stages do not change with the height
    for st in ("destroyed", "rebuild1", "rebuild2", "rebuild3"):
        assert models.bridge_model(4, width, st, 1, horizontal, high=True) is \
            models.bridge_model(4, width, st, 1, horizontal)
        assert not models.bridge_high_look(True, st)
        assert models.bridge_water_z(True, st) == models.BRIDGE_WATER_Z
    assert models.bridge_water_z(True, "intact") == models.BRIDGE_WATER_Z_HIGH
    assert models.bridge_water_z(False, "damaged") == models.BRIDGE_WATER_Z


def test_high_bridge_sprites_are_taller_and_cast_a_longer_shadow(bank):
    lo = bank.bridge(4, 1, "intact", 0, True)
    hi = bank.bridge(4, 1, "intact", 0, True, True)
    assert hi is not lo and bank.bridge(4, 1, "intact", 4, True, high=True) is hi
    # the tall pillars reach well down the screen below the deck
    assert hi[1][1] + hi[0].get_height() >= lo[1][1] + lo[0].get_height() + 14
    # the arch rises over the deck
    assert hi[1][1] <= lo[1][1] - 6
    shl = bank.bridge_shadow(4, 1, "intact", 0, True)
    shh = bank.bridge_shadow(4, 1, "intact", 0, True, True)
    # the deck's shadow falls on the far water: offset further to the south-east
    assert shh[1][0] + shh[0].get_width() > shl[1][0] + shl[0].get_width() + 8
    assert shh[1][1] + shh[0].get_height() > shl[1][1] + shl[0].get_height() + 10
    # fallen: one look for both heights
    assert bank.bridge(4, 1, "destroyed", 1, True, True) is bank.bridge(4, 1, "destroyed", 1, True)
    assert bank.bridge_shadow(4, 1, "destroyed", 1, True, True) is \
        bank.bridge_shadow(4, 1, "destroyed", 1, True)


def test_warm_bridges_renders_both_heights(bank):
    m = _gen(1, "small", 2, "mixed", "lakes")
    assert {b.high for b in m.bridges} == {True, False}
    bank.warm_bridges(m.bridges)
    for b in m.bridges:
        key = ("br",) + bank._bridge_key(b.span, b.width, "intact", b.id, b.horizontal, b.high)
        assert key in bank._wall_sprites and key[-1] is b.high


def _view_world():
    from wasteland.world import World
    return World(1, "small", fog_of_war=False, water="lakes", generator=4)


def test_view_draws_high_and_low_bridges_differently(bank):
    import pygame
    from wasteland.effects import Effects
    from wasteland.settings import TILE
    from wasteland.terrain import TerrainRenderer
    from wasteland.view import WorldRenderer
    w = _view_world()
    ren = WorldRenderer(w, bank, TerrainRenderer(w.map), Effects(1, bank))
    bd = next(b for b in w.map.bridges if b.high and b.horizontal)

    class Cam:
        view_rect = pygame.Rect(0, 0, 480, 320)
    cx, cy = bd.centre_px()
    cam = Cam()
    cam.x, cam.y = cx - 240, cy - 160
    shots = {}
    try:
        for hi in (False, True):
            bd.high = hi
            surf = pygame.Surface((480, 320))
            ren.draw(surf, cam, 0)
            shots[hi] = surf
    finally:
        bd.high = True
    # under the deck (the pillars and arches over the water) and above it
    # (the arch over the deck) the pictures differ
    below = pygame.Rect(240 - bd.span * TILE // 2, 160 + 18, bd.span * TILE, 22)
    above = pygame.Rect(240 - bd.span * TILE // 2, 160 - 30, bd.span * TILE, 12)
    for r in (below, above):
        diff = sum(shots[False].get_at((x, y)) != shots[True].get_at((x, y))
                   for x in range(r.left, r.right, 2) for y in range(r.top, r.bottom, 2))
        assert diff > (r.w * r.h // 4) * 0.25, r


def test_minimap_draws_high_bridges_brighter():
    import types
    import pygame
    from wasteland.hud import Sidebar as HUD
    from wasteland.preview import BRIDGE_DECK_HIGH
    w = _view_world()
    assert HUD.MM_BRIDGE_HIGH == BRIDGE_DECK_HIGH and HUD.MM_BRIDGE_HIGH != HUD.MM_BRIDGE
    fake = types.SimpleNamespace(game=types.SimpleNamespace(world=w, renderer=None, pid=0),
                                 MM_BRIDGE=HUD.MM_BRIDGE, MM_BRIDGE_HIGH=HUD.MM_BRIDGE_HIGH,
                                 MM_BRIDGE_EDGE=HUD.MM_BRIDGE_EDGE,
                                 MM_BRIDGE_DOWN=HUD.MM_BRIDGE_DOWN)
    surf = pygame.Surface((w.map.width * 4, w.map.height * 4))
    k = 4.0 / 32
    HUD._draw_minimap_bridges(fake, surf, 0, 0, k)
    seen = {}
    for b in w.map.bridges:
        cx, cy = b.centre_px()
        seen[b.high] = tuple(surf.get_at((int(cx * k), int(cy * k))))[:3]
    assert seen[True] == HUD.MM_BRIDGE_HIGH and seen[False] == HUD.MM_BRIDGE


def test_hover_plate_tells_the_bridge_height(monkeypatch):
    from wasteland import input as inp_mod
    assert inp_mod.BRIDGE_HIGH_TEXT == "High bridge - ships pass under"
    assert inp_mod.BRIDGE_LOW_TEXT == "Low bridge - blocks ships"
    try:
        from wasteland.bridges import HIGH_BRIDGE_NOTE, LOW_BRIDGE_NOTE
    except ImportError:          # pragma: no cover - the simulation stage names them
        pass
    else:
        assert (HIGH_BRIDGE_NOTE, LOW_BRIDGE_NOTE) == (inp_mod.BRIDGE_HIGH_TEXT,
                                                       inp_mod.BRIDGE_LOW_TEXT)
    w = _view_world()

    class Fake:
        world = w
    hi = next(b for b in w.map.bridges if b.high)
    lo = next(b for b in w.map.bridges if not b.high)
    f = inp_mod.InputController._bridge_height_text
    assert f(Fake, {"id": hi.id}, "intact") == inp_mod.BRIDGE_HIGH_TEXT
    assert f(Fake, {"id": hi.id}, "destroyed") == inp_mod.BRIDGE_HIGH_TEXT
    assert f(Fake, {"id": lo.id}, "intact") == inp_mod.BRIDGE_LOW_TEXT
    assert f(Fake, {"id": lo.id}, "collapsing") == inp_mod.BRIDGE_LOW_TEXT
    assert f(Fake, {"id": lo.id}, "destroyed") == inp_mod.BRIDGE_LOW_DOWN_TEXT
    assert f(Fake, {"id": 999}, "intact") == inp_mod.BRIDGE_LOW_TEXT


def test_hover_plates_in_a_lakes_game(bank, tmp_path, monkeypatch):
    """The real hover plates of a Lakes game: a high and a low bridge, then
    an offshore oil field (section 48)."""
    import pygame
    from wasteland import input as inp_mod
    from wasteland.app import App, GameScene
    from wasteland.settings import TILE, UserSettings
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    s = UserSettings()
    s.resolution = [1280, 720]
    s.fog_of_war = False
    a = App(["--quickstart", "coalition", "--seed", "1", "--map-size", "small", "--water",
             "lakes", "--no-sound", "--windowed"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    g = a.top
    assert isinstance(g, GameScene)
    w = g.world
    inp = g.input
    texts = []
    monkeypatch.setattr(inp, "_plate",
                        lambda s, pos, lines, below=18: texts.extend(t for t, *_ in lines))

    def hover(wx, wy):
        g.camera.center_on(wx, wy)
        a.mouse_pos = tuple(int(v) for v in g.camera.world_to_screen(wx, wy))
        texts.clear()

    p = w.players[0]
    for i in range(len(p.explored)):
        p.explored[i] = 1
    w._remember_bridges()
    for b in w.map.bridges:
        hover(*b.centre_px())
        assert inp._draw_bridge_label(a.screen)
        assert (inp_mod.BRIDGE_HIGH_TEXT if b.high else inp_mod.BRIDGE_LOW_TEXT) in texts
    offs = [f for f in w.map.oil_fields if f.offshore]
    assert offs
    f = offs[0]
    hover((f.tiles[0][0] + 0.5) * TILE, (f.tiles[0][1] + 0.5) * TILE)
    assert not inp._draw_bridge_label(a.screen)
    inp._draw_field_label(a.screen)
    assert texts[0] == inp_mod.OFFSHORE_FIELD_TEXT == \
        "Offshore oil field - needs a Sea Oil Rig (Main Dock + Support Ship)"   # (section 69)
    assert any(t.startswith("Reserve") for t in texts)
    # a land field keeps its own plate
    land = w.map.land_fields()[0]
    hover((land.tiles[0][0] + 0.5) * TILE, (land.tiles[0][1] + 0.5) * TILE)
    inp._draw_field_label(a.screen)
    assert texts and texts[0] in ("Deep field", "Shallow field")
    # and the frame draws with the plates on
    monkeypatch.undo()
    inp._hover_still = 1.0
    a.step(1 / 30)
    a.draw()
    pygame.event.clear()


class _Blits:
    """A stand-in target surface that records what is blitted where."""

    def __init__(self):
        self.blits = []

    def blit(self, s, at):
        self.blits.append((s, tuple(at)))


def test_high_bridge_shadows_are_not_culled_at_the_view_edge(bank):
    """Review finding: the bridges were culled with a 52 px margin round the
    deck box, but a high deck's shadow (cast on the water far below) reaches
    ~70 px past it, so it popped in and out at the top of the view."""
    import pygame
    from wasteland.effects import Effects
    from wasteland.settings import TILE
    from wasteland.terrain import TerrainRenderer
    from wasteland.view import BRIDGE_CULL_PAD, WorldRenderer
    w = _view_world()
    ren = WorldRenderer(w, bank, TerrainRenderer(w.map), Effects(1, bank))
    bd = next(b for b in w.map.bridges if b.high and b.horizontal)
    look = ren.bridge_looks(0)[bd.id]
    ren.bridge_looks = lambda pid: {bd.id: look}
    x0, y0 = ren.bridge_anchor(bd)
    sh, (sx, sy) = bank.bridge_shadow(bd.span, bd.width, look[0], bd.id, True, True)
    box_h = bd.width * TILE
    past = sy + sh.get_height() - box_h          # the shadow's reach below the box
    assert TILE + 20 < past - 8 and past < BRIDGE_CULL_PAD
    vr = pygame.Rect(0, 0, 480, 320)
    ox = 100 - x0
    # the box ends past - 8 px above the view: 8 px of shadow show at the top
    rec = _Blits()
    ren._draw_bridges(rec, 0, ox, -(y0 + box_h) - (past - 8), vr)
    # (the shadow clipped to the water, section 55: same size and place)
    assert [b[0].get_size() for b in rec.blits][:1] == [sh.get_size()]
    assert rec.blits[0][1][1] + sh.get_height() == vr.top + 8
    # a pixel further up nothing of it shows: nothing is blitted at all
    rec = _Blits()
    ren._draw_bridges(rec, 0, ox, -(y0 + box_h) - past, vr)
    assert rec.blits == []


def test_a_falling_high_ns_deck_leaves_the_south_bank_standing(bank):
    """Review finding: the sinking piece of a fallen N-S high bridge ran 16
    px further down than a low one's, so the top of the south abutment and
    its shore wall sank with the deck.  Both heights end the same: the
    sprites only differ over the water."""
    from wasteland.effects import BRIDGE_SINK_DROP, Effects
    from wasteland.settings import TILE
    from wasteland.sprites import bridge_origin
    w = _view_world()
    bd = w.map.bridges[0]
    old = (bd.horizontal, bd.high)
    fx = Effects(1, bank)
    fx.world = w
    got = {}
    try:
        bd.horizontal = False
        for hi in (False, True):
            bd.high = hi
            fx.sinkers.clear()
            fx.bridge_collapse(0.0, 0.0, 10.0, 10.0, bid=bd.id)
            surf, (ax, ay) = bank.bridge(bd.span, bd.width, "damaged", bd.id, False, hi)
            s, _x, y = fx.sinkers[-1][:3]
            # (box y of the piece's bottom row)
            got[hi] = y - bridge_origin(bd)[1] + s.get_height()
            assert got[hi] == min(ay + surf.get_height(),
                                  (bd.span + 1) * TILE + BRIDGE_SINK_DROP), hi
    finally:
        bd.horizontal, bd.high = old
    assert got[True] == got[False]


def test_bridge_model_doc_names_the_high_water_line():
    """Review finding: the docstring said -26 under a high deck."""
    from wasteland import models
    doc = " ".join(models.bridge_model.__doc__.split())
    assert "-26" not in doc
    assert "BRIDGE_WATER_Z_HIGH" in doc and str(int(models.BRIDGE_WATER_Z_HIGH)) in doc


def test_section_42_is_documented():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "ARCHITECTURE.md"), encoding="utf-8") as f:
        doc = f.read()
    head = "## 48. Rivers on Lakes, offshore oil, high and low bridges"
    assert head in doc and doc.index("## 47.") < doc.index(head)
    sec = " ".join(doc[doc.index(head):].split())          # (lines wrap anywhere)
    for word in ("ship_blocked", "offshore_at", "bridge_default_high", "HIGH_BRIDGE_SPAN",
                 "BRIDGE_WATER_Z_HIGH", "Offshore oil field - needs a Sea Oil Rig (Main Dock + Oil Tanker)",
                 "High bridge - ships pass under", "Low bridge - blocks ships"):
        assert word in sec, word
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "without bridges" not in readme and "Offshore oil" in readme
    from wasteland.menus import WATER_HINTS, WATER_TIP
    assert "without bridges" not in WATER_TIP and "rivers" in WATER_TIP
    assert "river bridges" in WATER_HINTS["lakes"]
