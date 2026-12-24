"""Scenery of generator 8 (section 109): dunes, dead forests and wreck fields."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from wasteland import mapscenery, terrain
from wasteland.mapgen import (BRIDGE, CLIFF, DIRT, MOUNTAIN, OIL, PASSABLE_TILES, RAMP, ROCK, RUIN, SAND,
                              SCENERY_DUNE, SCENERY_FOREST, SCENERY_SPEED, SCENERY_WRECKS, SPEED_MULT,
                              WATER, GameMap, variant_seed)
from wasteland.settings import TILE

CASES = [(11, "medium", 2, "mixed", "normal"), (12, "large", 2, "open", "normal"),
         (13, "large", 3, "mountain", "high"), (14, "huge", 4, "city", "normal"),
         (15, "large", 6, "mixed", "lakes"), (16, "large", 4, "riverbed", "islands"),
         (17, "small", 2, "canyon", "normal"), (18, "giant", 5, "crater", "normal")]


@pytest.fixture(scope="module")
def maps():
    return [GameMap.generate(s, size, np_, map_type=mt, water=wa, generator=8)
            for s, size, np_, mt, wa in CASES]


@pytest.fixture(scope="module", autouse=True)
def display():
    pygame.display.init()
    pygame.display.set_mode((64, 64))


def _tiles(m, kind=None):
    n = m.width
    return [(i % n, i // n, v) for i, v in enumerate(m.scenery) if v and kind in (None, v)]


def _cover(m):
    land = sum(1 for t in m.tiles if t in PASSABLE_TILES and t not in (BRIDGE, RAMP))
    return len(_tiles(m)) / land


def test_it_is_deterministic_and_changes_only_the_overlay(maps, monkeypatch):
    for m in maps[:4]:
        # (scenery is placed while the map still has the seed of its variant, see GameMap._build)
        monkeypatch.setattr(m, "seed", variant_seed(m.seed, m.variant))
        monkeypatch.setattr(m, "variant", 0)
        before = (bytes(m.tiles), bytes(m.levels), list(m.heights), bytes(m.rail), list(m.barrels))
        old = bytes(m.scenery)
        m.scenery = bytearray(len(old))
        # (a candidate map is built with a seed of its own, see GameMap._build)
        given = m.seed, m.variant
        m.seed, m.variant = variant_seed(*given), 0
        mapscenery.place_scenery(m)
        m.seed, m.variant = given
        assert bytes(m.scenery) == old and any(old)
        assert before == (bytes(m.tiles), bytes(m.levels), list(m.heights), bytes(m.rail),
                          list(m.barrels))
    a, b = (GameMap.generate(s, "medium", 2, generator=8).scenery for s in (21, 22))
    assert a != b


def test_older_generators_have_none():
    for g in (1, 4, 7):
        assert not any(GameMap.generate(11, "medium", 2, generator=g).scenery)


def test_it_keeps_off_everything_built_and_the_starts(maps):
    for m in maps:
        n = m.width
        fields = {t for f in m.oil_fields for t in f.tiles}
        for x, y, v in _tiles(m):
            i = y * n + x
            assert m.tiles[i] in ((SAND,) if v == SCENERY_DUNE else (SAND, DIRT) if v == SCENERY_FOREST
                                  else (SAND, DIRT, ROCK))
            assert m.ground_passable(x, y) and m.buildable(x, y)
            assert not m.rail[i] and not m.shallow[i] and m.landmark_at(x, y) is None
            if m.island_of is not None:
                assert m.island_of[i] >= 0
            assert all((x - sx - 1) ** 2 + (y - sy - 1) ** 2 >= 121 for sx, sy in m.start_positions)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    assert (x + dx, y + dy) not in fields and m.tile(x + dx, y + dy) not in (
                        OIL, RAMP, BRIDGE)
                    if abs(dx) < 2 and abs(dy) < 2:
                        assert m.tile(x + dx, y + dy) not in (WATER, MOUNTAIN, RUIN, CLIFF)


def test_narrow_passages_stay_free(maps):
    for m in maps:
        for x, y, _v in _tiles(m):
            for dx, dy in ((1, 0), (0, 1)):         # at least 5 open tiles across, both ways
                run = 1
                for s in (1, -1):
                    k = 1
                    while run < 5 and m.ground_passable(x + s * k * dx, y + s * k * dy):
                        run += 1
                        k += 1
                assert run >= 5


def test_two_players_get_exact_mirror_images(maps):
    for m, case in zip(maps, CASES):
        if case[2] == 2:
            assert bytes(m.scenery) == bytes(m.scenery)[::-1]


def test_more_players_get_about_the_same_each(maps):
    for m, case in zip(maps, CASES):
        k = case[2]
        if k == 2:
            continue
        near = [0] * k
        for x, y, _v in _tiles(m):
            d = [(x - sx - 1) ** 2 + (y - sy - 1) ** 2 for sx, sy in m.start_positions[:k]]
            near[d.index(min(d))] += 1
        assert max(near) <= 1.35 * min(near), (case, near)


def test_cover_and_flavour(maps):
    for m, case in zip(maps, CASES):
        assert 0.015 <= _cover(m) <= 0.115, (case, _cover(m))
    share = {}
    covers = []
    for mt in ("open", "city", "riverbed"):
        n = [0, 0, 0, 0]
        for seed in (31, 32, 33):
            m = GameMap.generate(seed, "large", 2, map_type=mt, generator=8)
            covers.append(_cover(m))
            for v in range(1, 4):
                n[v] += m.scenery.count(v)
        share[mt] = [c / sum(n) for c in n]
    assert 0.055 <= sum(covers) / len(covers) <= 0.10
    assert share["open"][SCENERY_DUNE] > max(share["city"][SCENERY_DUNE], 0.4)
    assert share["city"][SCENERY_WRECKS] > 2 * share["open"][SCENERY_WRECKS]
    assert share["riverbed"][SCENERY_FOREST] > share["city"][SCENERY_FOREST]


def test_ground_units_are_slower_there():
    from wasteland.world import World
    w = World(12, "medium", map_type="open", generator=8)
    m = w.map
    seen = set()
    for x, y, v in _tiles(m):
        got = w.speed_mult_at((x + 0.5) * TILE, (y + 0.5) * TILE)
        assert got == pytest.approx(SPEED_MULT.get(m.tile(x, y), 1.0) * SCENERY_SPEED[v]) and got < 0.85
        seen.add(v)
    assert seen == {SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS}


# -- the picture --------------------------------------------------------------

def _plain(m):
    p = GameMap.generate(12, "large", 2, map_type="open", generator=8)
    p.scenery = bytearray(len(m.scenery))
    return p


def _view(tr, x, y, size=3 * TILE):
    s = pygame.Surface((size, size))
    tr.draw(s, x * TILE - (size - TILE) // 2, y * TILE - (size - TILE) // 2, s.get_rect())
    return pygame.image.tobytes(s, "RGB")


def test_every_kind_is_drawn_and_the_rest_stays_as_it_was(maps):
    m = maps[1]
    n = m.width
    tr, plain = terrain.TerrainRenderer(m), terrain.TerrainRenderer(_plain(m))
    for kind in (SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS):
        # the tile with the most of its kind around it
        x, y, _v = max(_tiles(m, kind), key=lambda t: sum(
            m.scenery[(t[1] + j) * n + t[0] - 1:(t[1] + j) * n + t[0] + 2].count(kind)
            for j in (-1, 0, 1)))
        a, b = _view(tr, x, y), _view(plain, x, y)
        diff = sum(abs(p - q) for p, q in zip(a, b)) / len(a)
        assert diff > 6, kind
        if kind == SCENERY_DUNE:                # a lit and a shaded side
            d = [sum(a[i:i + 3]) - sum(b[i:i + 3]) for i in range(0, len(a), 3)]
            assert sum(v > 25 for v in d) > len(d) * 0.05 and sum(v < -25 for v in d) > len(d) * 0.05
    # far from any scenery not a pixel changes
    far = next((x, y) for y in range(6, n - 6) for x in range(6, n - 6)
               if not any(any(m.scenery[(y + j) * n + x - 5:(y + j) * n + x + 6]) for j in range(-5, 6)))
    assert _view(tr, *far) == _view(plain, *far)


def test_no_decal_of_the_old_scatter_stands_on_scenery(maps):
    m = maps[1]
    tr = terrain.TerrainRenderer(m)
    on_dunes = [d for d in tr._decals if m.scenery[int(d[3]) // TILE * m.width + int(d[2]) // TILE]
                == SCENERY_DUNE]
    assert not on_dunes
    for sprites in (tr.decal_sprites[k] for k in ("deadwood", "log", "hulk", "debris")):
        for s, (ax, ay) in sprites:
            r = s.get_bounding_rect().move(ax, ay)
            assert max(-r.left, -r.top, r.right, r.bottom) <= tr._decal_reach


def test_preview_and_minimap_show_it(maps):
    """As a few broad, soft tints: only on and next to scenery, not on the smallest patches."""
    from wasteland.preview import _shaded_tiles
    m = maps[1]
    n = m.width
    p = _plain(m)
    pics = [[_shaded_tiles(q) for q in (m, p)],
            [terrain.TerrainRenderer(q).minimap_base(n) for q in (m, p)]]
    for a, b in pics:
        on = off = 0
        for y in range(n):
            for x in range(n):
                ca, cb = a.get_at((x, y)), b.get_at((x, y))
                assert max(abs(ca[k] - cb[k]) for k in range(3)) < 48       # (calm)
                if ca == cb:
                    continue
                near = any(any(m.scenery[yy * n + max(0, x - 2):yy * n + x + 3])
                           for yy in range(max(0, y - 2), min(n, y + 3)))
                if m.scenery[y * n + x]:
                    on += 1
                else:
                    off += 1
                    # (the minimap's oil markers are drawn on both)
                    assert near and m.tiles[y * n + x] in terrain.OPEN_GROUND
        assert on > 0.5 * len(_tiles(m)) and off < 1.2 * on


def test_every_kind_has_its_own_tint(maps):
    for kind in (SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS):
        m = GameMap(24, 24, 1)
        m.tiles[:] = bytes([SAND]) * (24 * 24)
        plain = terrain.ground_colors(m)
        assert set(plain) == {terrain.MINIMAP_COLORS[SAND]}
        for y in range(8, 16):
            m.scenery[y * 24 + 8:y * 24 + 16] = bytes([kind]) * 8
        got = terrain.ground_colors(m)
        lum = sum(got[12 * 24 + 12]) - sum(plain[0])
        assert lum > 20 if kind == SCENERY_DUNE else lum < -60
        assert got[0] == plain[0]


def test_dry_bed_is_clay_in_every_picture():
    from wasteland.preview import _shaded_tiles
    m = GameMap.generate(3, "medium", 2, map_type="riverbed", generator=8)
    n = m.width
    dry = GameMap.generate(3, "medium", 2, map_type="riverbed", generator=8)
    dry.dry_bed = None
    a, b = _shaded_tiles(m), _shaded_tiles(dry)
    for y in range(n):
        for x in range(n):
            i = y * n + x
            clay = m.dry_bed[i] and m.tiles[i] in terrain.OPEN_GROUND
            assert (a.get_at((x, y)) != b.get_at((x, y))) == bool(clay)
    ta, tb = terrain.TerrainRenderer(m), terrain.TerrainRenderer(dry)
    assert "clay" in ta.tex and "clay" not in tb.tex
    # deep in the bed the ground is paler and greyer; far from it not a pixel changes
    x, y = next((x, y) for y in range(8, n - 8) for x in range(8, n - 8)
                if all(m.dry_bed[(y + j) * n + x + k] and m.tiles[(y + j) * n + x + k] == DIRT
                       for j in (-2, 0, 2) for k in (-2, 0, 2)))
    va, vb = _view(ta, x, y), _view(tb, x, y)
    assert sum(va) > 1.2 * sum(vb)
    assert sum(va[0::3]) / sum(va[2::3]) < sum(vb[0::3]) / sum(vb[2::3])
    x, y = next((x, y) for y in range(6, n - 6) for x in range(6, n - 6)
                if not any(any(m.dry_bed[(y + j) * n + x - 6:(y + j) * n + x + 7])
                           for j in range(-6, 7)))
    assert _view(ta, x, y) == _view(tb, x, y)


def test_clay_runs_on_across_a_chunk_border():
    m = GameMap.generate(3, "medium", 2, map_type="riverbed", generator=8)
    tr = terrain.TerrainRenderer(m)
    n = m.width
    ct = terrain.CT
    # a border column in the middle of the bed: the step over it is no bigger than beside it
    x, y = next((x, y) for x in range(ct, n - ct, ct) for y in range(8, n - 8)
                if all(m.dry_bed[(y + j) * n + x + k] and m.tiles[(y + j) * n + x + k] == DIRT
                       for j in (-1, 0, 1) for k in (-2, -1, 0, 1, 2)))
    s = pygame.Surface((64, 32))
    tr.draw(s, x * TILE - 32, y * TILE, s.get_rect())
    step = [sum(abs(sum(s.get_at((c, r))[:3]) - sum(s.get_at((c + 1, r))[:3])) for r in range(32))
            for c in range(63)]
    assert step[31] <= max(step[:28] + step[36:])
