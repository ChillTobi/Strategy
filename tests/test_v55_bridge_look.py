"""Bridge look: rusty, worn, broken bridges with sand-covered approach roads
(ARCHITECTURE.md section 55).

Render only: the models (rust, wear the same in every state, holes, bank
embankments), the sprites (four worn looks per size, the land ends dissolving,
no shadow of the bank parts), the approach road decals (both ends, only on
ground, stopping at water / landmarks / rails, deterministic) and the view
(drawn under the decks for explored bridges, cached, never changing the
simulation).
"""
import json

import pygame
import pytest

from wasteland import models
from wasteland.mapgen import BRIDGE, CLIFF, RUIN, SAND, WATER, Bridge, GameMap
from wasteland.settings import TILE
from wasteland.world import World


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


def _river_map(horizontal=True, width=1, span=3, W=30, H=24):
    """A sand map with one straight river and one bridge over it."""
    m = GameMap(W, H, seed=77)
    for i in range(W * H):
        m.tiles[i] = SAND
    tiles = []
    if horizontal:
        x0, y0 = 12, 10
        for y in range(H):
            for x in range(x0, x0 + span):
                m.tiles[y * W + x] = WATER
        for x in range(x0, x0 + span):
            for j in range(width):
                tiles.append((x, y0 + j))
        ends = ((x0 - 1, y0), (x0 + span, y0))
    else:
        x0, y0 = 10, 9
        for y in range(y0, y0 + span):
            for x in range(W):
                m.tiles[y * W + x] = WATER
        for y in range(y0, y0 + span):
            for j in range(width):
                tiles.append((x0 + j, y))
        ends = ((x0, y0 - 1), (x0, y0 + span))
    for x, y in tiles:
        m.tiles[y * W + x] = BRIDGE
    m.bridges = [Bridge(0, tiles, horizontal, width, ends, "river")]
    m.index_bridges()
    return m


# ---------------------------------------------------------------------------
# approach roads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("width", [1, 2])
def test_approach_roads_at_both_ends_on_land(bank, horizontal, width):
    from wasteland.sprites import (BRIDGE_APPROACH_TILES, bridge_approach_decals,
                                   bridge_approach_tiles, bridge_ends)
    m = _river_map(horizontal, width)
    bd = m.bridges[0]
    ends = bridge_ends(bd)
    roads = bridge_approach_tiles(m, bd)
    assert len(roads) == 2
    for (dx, dy, ex, ey), tiles in zip(ends, roads):
        assert (ex, ey) in tiles                              # starts on the bank tile
        assert m.tile(ex - dx, ey - dy) == BRIDGE              # next to the deck
        n = len(tiles) // width
        assert 1 + BRIDGE_APPROACH_TILES[0] <= n <= 1 + BRIDGE_APPROACH_TILES[1]
        assert all(m.tile(x, y) == SAND for x, y in tiles)
        # in line with the bridge, going outwards
        for x, y in tiles:
            if dx:
                assert ey <= y < ey + width and (x - ex) * dx >= 0
            else:
                assert ex <= x < ex + width and (y - ey) * dy >= 0
    decals = bridge_approach_decals(m, bd)
    assert len(decals) == 2
    for (surf, (wx, wy)), (dx, dy, ex, ey) in zip(decals, ends):
        assert surf.get_flags() & pygame.SRCALPHA
        # opaque road on the bank tile, in the middle of the lane(s)
        cx = ex * TILE + (TILE // 2 if dx else width * TILE // 2)
        cy = ey * TILE + (width * TILE // 2 if dx else TILE // 2)
        assert surf.get_at((cx - wx, cy - wy)).a > 200
        # nothing over the water beside the road end... the far end dissolves
        w, h = surf.get_size()
        far = (wx + w - 2, cy) if dx > 0 else (wx + 1, cy) if dx < 0 else \
            (cx, wy + h - 2) if dy > 0 else (cx, wy + 1)
        assert surf.get_at((far[0] - wx, far[1] - wy)).a == 0


def test_approach_roads_stop_at_water_ruins_landmarks_rails_and_cliffs():
    from wasteland.sprites import bridge_approach_decals, bridge_approach_tiles, bridge_ends
    m = _river_map(True, 1)
    bd = m.bridges[0]
    (_, _, wx, wy), (_, _, ex, ey) = bridge_ends(bd)
    full = bridge_approach_tiles(m, bd)
    assert len(full[0]) >= 3 and len(full[1]) >= 3
    W = m.width
    # west: a ruin two tiles out; east: a railway two tiles out
    m.tiles[wy * W + wx - 2] = RUIN
    m.rail[ey * W + ex + 2] = 1
    w_tiles, e_tiles = bridge_approach_tiles(m, bd)
    assert w_tiles == [(wx, wy), (wx - 1, wy)]
    assert e_tiles == [(ex, ey), (ex + 1, ey)]
    # a landmark compound right on the east bank tile: no road there at all
    m.rail[ey * W + ex + 2] = 0

    class _LM:
        pass
    m.landmarks = [_LM()]
    m._landmark_of[ey * W + ex] = 0
    assert bridge_approach_tiles(m, bd)[1] == []
    assert len(bridge_approach_decals(m, bd)) == 1
    m._landmark_of[ey * W + ex] = -1
    # water / cliffs one tile out: only the bank tile
    m.tiles[ey * W + ex + 1] = WATER
    m.tiles[wy * W + wx - 1] = CLIFF
    assert bridge_approach_tiles(m, bd) == [[(wx, wy)], [(ex, ey)]]
    # and the shoulders never paint the water beside a road
    m2 = _river_map(True, 1)
    for x in range(W):
        m2.tiles[(wy - 1) * W + x] = WATER
    surf, (sx, sy) = bridge_approach_decals(m2, m2.bridges[0])[1]
    for x in range(surf.get_width()):       # (a 5 px soft edge at the bank)
        for y in range((wy - 1) * TILE - sy, wy * TILE - sy - 5):
            if 0 <= y < surf.get_height():
                assert surf.get_at((x, y)).a == 0


def test_approach_roads_on_generated_maps_are_on_ground_only():
    from wasteland.sprites import _APPROACH_GROUND, bridge_approach_tiles
    seen = 0
    for seed, water in ((5, "lakes"), (2, "high")):
        m = GameMap.generate(seed, "small", 2, water=water, generator=4)
        for bd in m.bridges:
            for tiles in bridge_approach_tiles(m, bd):
                seen += len(tiles)
                for x, y in tiles:
                    assert m.tile(x, y) in _APPROACH_GROUND
                    assert not m.rail[y * m.width + x]
                    assert m.landmark_at(x, y) is None
    assert seen > 0


def test_approach_decals_are_deterministic_per_bridge(bank):
    from wasteland.sprites import bridge_approach_decals
    a = bridge_approach_decals(_river_map(True, 2), _river_map(True, 2).bridges[0])
    m = _river_map(True, 2)
    b = bridge_approach_decals(m, m.bridges[0])
    assert [at for _, at in a] == [at for _, at in b]
    for (sa, _), (sb, _) in zip(a, b):
        assert pygame.image.tobytes(sa, "RGBA") == pygame.image.tobytes(sb, "RGBA")
    # another map seed: another road
    m.seed = 78
    c = bridge_approach_decals(m, m.bridges[0])
    assert any(pygame.image.tobytes(sa, "RGBA") != pygame.image.tobytes(sc, "RGBA")
               or sa.get_size() != sc.get_size() for (sa, _), (sc, _) in zip(a, c))


# ---------------------------------------------------------------------------
# models and sprites
# ---------------------------------------------------------------------------

def _sig(mdl):
    return [(p.color, tuple(p.verts)) for p in mdl.parts]


def test_bridge_models_are_rusty_worn_and_deterministic():
    m0 = models.bridge_model(4, 1, "intact", 1, True)
    sig = _sig(m0)
    models._bridge_cache.clear()
    m1 = models.bridge_model(4, 1, "intact", 1, True)
    assert m1 is not m0 and _sig(m1) == sig                 # deterministic
    assert _sig(models.bridge_model(4, 1, "intact", 2, True)) != sig   # per bridge
    cols = [p.color for p in m1.parts]
    # rust: reddish-brown steel (red well above blue)
    assert sum(1 for c in cols if c[0] > c[2] + 45 and c[0] > 90) >= 10
    # cosmetic holes (dark water) in the deck top, and bank embankments
    hole = [p for p in m1.parts if p.color == models._BR_HOLE]
    assert hole and all(max(v[2] for v in p.verts) <= 0.5 for p in hole)
    assert any(p.tag == models.BRIDGE_BANK_TAG for p in m1.parts)
    assert any(p.tag == models.BRIDGE_LAND_TAG for p in m1.parts)
    # the holes stay where they were when the deck is damaged
    dmg = models.bridge_model(4, 1, "damaged", 1, True)
    holes0 = {tuple(p.verts) for p in hole}
    holes1 = {tuple(p.verts) for p in dmg.parts if p.color == models._BR_HOLE}
    assert holes0 & holes1


def test_destroyed_bridge_has_bent_girders_and_debris():
    down = models.bridge_model(4, 1, "destroyed", 0, True)
    L = 6 * TILE
    rust = [p for p in down.parts
            if p.color[0] > p.color[2] + 40 and min(v[2] for v in p.verts) < -4.0]
    # girders bent down from both stubs towards the water
    assert any(max(v[0] for v in p.verts) < L / 2 for p in rust)
    assert any(min(v[0] for v in p.verts) > L / 2 for p in rust)
    in_water = [p for p in down.parts
                if TILE + 10 < sum(v[0] for v in p.verts) / len(p.verts) < L - TILE - 10
                and max(v[2] for v in p.verts) < -2.0]
    assert len(in_water) >= 6


@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("high", [False, True])
def test_every_state_renders(bank, horizontal, high):
    for st in models.BRIDGE_STATES:
        for width in (1, 2):
            s, (ax, ay) = bank.bridge(3, width, st, 5, horizontal, high)
            sh, _ = bank.bridge_shadow(3, width, st, 5, horizontal, high)
            assert s.get_width() > TILE and s.get_height() > 10 and sh.get_width() > 0


def test_land_ends_dissolve_and_cast_no_shadow(bank):
    s, (ax, ay) = bank.bridge(3, 1, "intact", 0, True)
    L = 5 * TILE
    mid_y = TILE // 2 - ay
    W = s.get_width()

    def alpha_sum(x0, x1):          # (box x)
        return sum(s.get_at((x - ax, y)).a for x in range(x0, x1) if 0 <= x - ax < W
                   for y in range(max(0, mid_y - 6), mid_y + 6))
    solid = alpha_sum(L // 2 - 2, L // 2 + 2)
    assert solid > 0
    # the outer px of the box ends are (nearly) clear, the deck is solid
    assert alpha_sum(0, 4) < solid * 0.35
    assert alpha_sum(L - 4, L) < solid * 0.35
    # the high deck's shadow: no dark block on the land beside the deck
    mdl = models.bridge_model(3, 1, "intact", 0, True, high=True)
    assert any(p.tag == models.BRIDGE_BANK_TAG for p in mdl.parts)
    from wasteland.render3d import render_shadow
    sh, _ = bank.bridge_shadow(3, 1, "intact", 0, True, True)
    full, _ = render_shadow(mdl.move(0, 0, -models.BRIDGE_WATER_Z_HIGH), 0.0, alpha=110)
    assert pygame.mask.from_surface(sh, 1).count() < pygame.mask.from_surface(full, 1).count()


# ---------------------------------------------------------------------------
# view
# ---------------------------------------------------------------------------

class _Cam:
    def __init__(self, x, y, w=640, h=400):
        self.x, self.y = x, y
        self.view_rect = pygame.Rect(0, 0, w, h)


def _renderer(bank, w):
    from wasteland.effects import Effects
    from wasteland.terrain import TerrainRenderer
    from wasteland.view import WorldRenderer
    return WorldRenderer(w, bank, TerrainRenderer(w.map), Effects(1, bank))


def _set_state(w, b, st):
    if st == "destroyed":
        if b["state"] != "destroyed":
            b["hp"] = 0.0
            b["state"] = "collapsing"
            w._collapse_bridge(b)
        b["progress"] = 0.0
    elif st == "rebuilding":
        _set_state(w, b, "destroyed")
        b["progress"] = 0.6
    elif st == "damaged":
        if b["state"] == "destroyed":
            w._restore_bridge(b)
        b["hp"] = b["max_hp"] * 0.3
    else:
        if b["state"] == "destroyed":
            w._restore_bridge(b)
        b["hp"] = b["max_hp"]
    w.drain_events()


def _hash(w):
    return json.dumps(w.to_dict(), sort_keys=True, default=str)


def test_view_draws_roads_and_every_state_without_touching_the_world(bank):
    w = World(1, "small", fog_of_war=False, water="lakes", generator=4)
    ren = _renderer(bank, w)
    surf = pygame.Surface((640, 400))
    bd = w.map.bridges[0]
    b = w.bridges[bd.id]
    old = (bd.horizontal, bd.high)
    cx, cy = bd.centre_px()
    cam = _Cam(cx - 320, cy - 200)
    try:
        for st in ("intact", "damaged", "destroyed", "rebuilding"):
            _set_state(w, b, st)
            before = _hash(w)
            for hz in (True, False):
                for hi in (False, True):
                    bd.horizontal, bd.high = hz, hi
                    for _ in range(3):
                        ren.draw(surf, cam, 0)
            assert _hash(w) == before, st
    finally:
        bd.horizontal, bd.high = old
        _set_state(w, b, "intact")
    roads = ren.bridge_roads(bd)
    assert ren.bridge_roads(bd) is roads                   # cached
    ren.set_world(w)
    assert ren._bridge_roads == {}


def test_view_draws_the_roads_under_the_deck(bank):
    from wasteland.sprites import bridge_approach_decals

    class _Rec:
        def __init__(self):
            self.blits = []

        def blit(self, s, at):
            self.blits.append((s, tuple(at)))
    w = World(1, "small", fog_of_war=False, water="lakes", generator=4)
    ren = _renderer(bank, w)
    bd = next(b for b in w.map.bridges if bridge_approach_decals(w.map, b))
    look = ren.bridge_looks(0)[bd.id]
    ren.bridge_looks = lambda pid: {bd.id: look}
    x0, y0 = ren.bridge_anchor(bd)
    vr = pygame.Rect(0, 0, 1280, 720)
    rec = _Rec()
    ren._draw_bridges(rec, 0, 400 - x0, 300 - y0, vr)
    roads = [s for s, _ in ren.bridge_roads(bd)]
    deck = bank.bridge(bd.span, bd.width, look[0], bd.id, bd.horizontal, bd.high)[0]
    blitted = [s for s, _ in rec.blits]
    assert roads and all(r in blitted for r in roads)
    assert max(blitted.index(r) for r in roads) < blitted.index(deck)
    # a bridge the viewer has not explored: no road either
    ren.bridge_looks = lambda pid: {}
    rec = _Rec()
    ren._draw_bridges(rec, 0, 400 - x0, 300 - y0, vr)
    assert rec.blits == []


def test_fog_keeps_the_road_hidden_until_the_bridge_is_explored(bank):
    w = World(5, "small", fog_of_war=True, water="high", generator=4)
    ren = _renderer(bank, w)
    bd = w.map.bridges[1]
    p = w.players[0]
    for x, y in bd.tiles:
        p.explored[y * w.map.width + x] = 0
        p.visible[y * w.map.width + x] = 0
    assert bd.id not in ren.bridge_looks(0)
    surf = pygame.Surface((640, 400))
    cx, cy = bd.centre_px()
    ren.draw(surf, _Cam(cx - 320, cy - 200), 0)
    assert bd.id not in ren._bridge_roads          # never built for an unknown bridge


def test_section_55_is_documented_in_the_model_docstring():
    doc = models.bridge_model.__doc__
    assert "Section 55" in doc and "rusty" in doc and "approach road" in doc


def test_high_deck_shadows_fall_on_the_water_only(bank):
    from wasteland.sprites import clip_to_water
    m = _river_map(True, 1)                     # water: columns 12..14
    s = pygame.Surface((7 * TILE, 2 * TILE), pygame.SRCALPHA)
    s.fill((0, 0, 0, 110))
    wx, wy = 10 * TILE, 9 * TILE
    c = clip_to_water(m, s, wx, wy)
    assert c is not s and s.get_at((0, 0)).a == 110        # a copy
    y = TILE
    assert c.get_at((13 * TILE - wx, y)).a == 110           # open water: unchanged
    assert c.get_at((12 * TILE - wx, y)).a == 110           # the water's edge too
    assert c.get_at((10 * TILE - wx + 2, y)).a == 0         # the banks: nothing
    assert c.get_at((16 * TILE - wx + 20, y)).a == 0
    assert 0 < c.get_at((12 * TILE - wx - 2, y)).a < 110    # a soft fringe
