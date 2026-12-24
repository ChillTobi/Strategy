"""Scenery of generator 8 (section 102): dunes, dead forests and wreck fields."""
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
        mapscenery.place_scenery(m)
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
    from wasteland.preview import _shaded_tiles
    m = maps[1]
    p = _plain(m)
    a, b = _shaded_tiles(m), _shaded_tiles(p)
    for x in range(m.width):
        for y in range(m.height):
            assert (a.get_at((x, y)) != b.get_at((x, y))) == bool(m.scenery[y * m.width + x])
    size = m.width
    mm, mp = (terrain.TerrainRenderer(q).minimap_base(size) for q in (m, p))
    x, y, _v = _tiles(m, SCENERY_DUNE)[0]
    assert mm.get_at((x, y)) != mp.get_at((x, y))
