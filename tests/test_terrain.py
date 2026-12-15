"""Tests for wasteland.terrain.TerrainRenderer (headless)."""
import time

import pygame
import pytest

from wasteland import terrain
from wasteland.mapgen import GameMap
from wasteland.settings import TILE
from wasteland.terrain import CHUNK, TerrainRenderer


@pytest.fixture(scope="module", autouse=True)
def display():
    pygame.display.init()
    pygame.display.set_mode((64, 64))
    yield


@pytest.fixture(scope="module")
def small():
    m = GameMap.generate(21, 64)
    return m, TerrainRenderer(m)


class FakePlayer:
    def __init__(self, n, explored=0, visible=0):
        self.explored = bytearray([explored]) * n
        self.visible = bytearray([visible]) * n


def _bytes(surf):
    fn = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
    return fn(surf, "RGB")


def test_prerender_progress_and_chunks(small):
    m, tr = small
    seen = []
    tr.prerender_all(seen.append)
    assert seen and seen[-1] == pytest.approx(1.0)
    assert seen == sorted(seen)
    assert len(tr._chunks) == (m.width * TILE // CHUNK) ** 2


def test_draw_cheap_and_clipped(small):
    m, tr = small
    tr.prerender_all()
    surf = pygame.Surface((1280, 720))
    surf.fill((255, 0, 255))
    view = pygame.Rect(0, 0, 1020, 720)
    t = time.perf_counter()
    for i in range(20):
        tr.draw(surf, 100 + i * 7, 200 + i * 3, view)
    assert (time.perf_counter() - t) / 20 < 0.01
    # the sidebar area is untouched, the view is filled
    assert surf.get_at((1100, 100))[:3] == (255, 0, 255)
    assert surf.get_at((500, 300))[:3] != (255, 0, 255)
    assert surf.get_clip() == surf.get_rect()


def test_draw_outside_map_edges(small):
    m, tr = small
    surf = pygame.Surface((800, 600))
    view = surf.get_rect()
    tr.draw(surf, -300, -200, view)
    assert surf.get_at((5, 5))[:3] == (8, 7, 6)          # void outside the map
    tr.draw(surf, m.width * TILE - 100, m.height * TILE - 100, view)
    assert surf.get_at((790, 590))[:3] == (8, 7, 6)
    tr.draw_ruins(surf, 0, 0, view)                     # baked: no-op but callable


def test_ground_is_textured_not_flat(small):
    m, tr = small
    chunk = tr._chunk(0, 0)
    colours = {chunk.get_at((x, y))[:3] for x in range(0, CHUNK, 7) for y in range(0, CHUNK, 7)}
    assert len(colours) > 500


def test_deterministic_rendering():
    m = GameMap.generate(8, 64)
    a = TerrainRenderer(m)._build_chunk(1, 1)
    b = TerrainRenderer(m)._build_chunk(1, 1)
    assert _bytes(a) == _bytes(b)


def test_fog_states(small):
    m, tr = small
    n = m.width * m.height
    view = pygame.Rect(0, 0, 640, 480)
    base = pygame.Surface(view.size)
    tr.draw(base, 300, 300, view)

    surf = base.copy()
    tr.draw_fog(surf, 300, 300, view, FakePlayer(n, 1, 1))
    assert _bytes(surf) == _bytes(base)                  # all visible: untouched

    surf = base.copy()
    tr.draw_fog(surf, 300, 300, view, FakePlayer(n, 0, 0))
    assert surf.get_at((320, 240))[:3] == (0, 0, 0)       # unexplored: black

    surf = base.copy()
    tr.draw_fog(surf, 300, 300, view, FakePlayer(n, 1, 0))
    c0 = sum(base.get_at((320, 240))[:3])
    c1 = sum(surf.get_at((320, 240))[:3])
    assert 0.3 * c0 < c1 < 0.6 * c0                       # explored: ~55 % darker


def test_fog_soft_edges_and_updates(small):
    m, tr = small
    n = m.width * m.height
    p = FakePlayer(n, 0, 0)
    for y in range(10, 20):
        for x in range(10, 20):
            p.explored[y * m.width + x] = 1
            p.visible[y * m.width + x] = 1
    view = pygame.Rect(0, 0, 800, 640)
    base = pygame.Surface(view.size)
    base.fill((200, 200, 200))
    surf = base.copy()
    tr.draw_fog(surf, 0, 0, view, p)
    row = [surf.get_at((x, 15 * TILE + 16))[0] for x in range(5 * TILE, 15 * TILE)]
    assert row[0] == 0 and row[-1] == 200
    assert len(set(row)) > 10                              # a gradient, not a hard edge
    # in-place mutation of the arrays is picked up
    p.visible[15 * m.width + 15] = 0
    surf = base.copy()
    tr.draw_fog(surf, 0, 0, view, p)
    assert surf.get_at((15 * TILE + 16, 15 * TILE + 16))[0] < 200


def test_fog_cheap_when_cached(small):
    m, tr = small
    p = FakePlayer(m.width * m.height, 1, 0)
    surf = pygame.Surface((1020, 720))
    view = surf.get_rect()
    tr.draw_fog(surf, 64, 64, view, p)
    t = time.perf_counter()
    for _ in range(20):
        tr.draw_fog(surf, 64, 64, view, p)
    assert (time.perf_counter() - t) / 20 < 0.006


def test_minimap(small):
    m, tr = small
    mm = tr.minimap_base(236)
    assert mm.get_size() == (236, 236)
    assert tr.minimap_base(236) is mm
    f = m.oil_fields[0]
    sc = 236 / m.width
    x = (sum(p[0] for p in f.tiles) / len(f.tiles) + 0.5) * sc
    y = (sum(p[1] for p in f.tiles) / len(f.tiles) + 0.5) * sc
    assert sum(mm.get_at((int(x), int(y)))[:3]) < 60       # oil fields are black dots
    assert tr.minimap_base(100).get_size() == (100, 100)


def test_oil_field_changed_rerenders():
    m = GameMap.generate(31, 64)
    tr = TerrainRenderer(m)
    tr.prerender_all()
    f = m.oil_fields[0]
    key = (f.tiles[0][0] * TILE // CHUNK, f.tiles[0][1] * TILE // CHUNK)
    before = _bytes(tr._chunk(*key))
    mm_before = tr.minimap_base(64)
    f.reserve = 0
    tr.oil_field_changed(f.id)
    assert key in tr._stale                                 # rebuilt lazily, 1 per frame
    surf = pygame.Surface((320, 200))
    for _ in range(len(tr._stale)):
        tr.draw(surf, 0, 0, surf.get_rect())
    assert not tr._stale
    assert _bytes(tr._chunk(*key)) != before                # dried-up look
    assert tr.minimap_base(64) is not mm_before
    tr.oil_field_changed(999)                                # unknown id: ignored


def test_large_map_prerender_budget():
    m = GameMap.generate(5, 128)
    t = time.perf_counter()
    tr = TerrainRenderer(m)
    tr.prerender_all()
    assert time.perf_counter() - t < 5.0


def test_no_simulation_imports():
    src = open(terrain.__file__, encoding="utf-8").read()
    assert "world" not in [l.split()[-1] for l in src.splitlines() if l.startswith(("import", "from"))]
    assert "from .world" not in src and "from .entities" not in src
    assert "import wasteland.world" not in src and "from wasteland.world" not in src
