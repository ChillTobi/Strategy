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


def _blur121_reference(vals, w, h):
    rows = []
    for j in range(h):
        r = vals[j * w:(j + 1) * w]
        rows.append([(r[max(0, i - 1)] + 2 * r[i] + r[min(w - 1, i + 1)] + 2) >> 2 for i in range(w)])
    out = bytearray(w * h)
    for j in range(h):
        a, b, c = rows[max(0, j - 1)], rows[j], rows[min(h - 1, j + 1)]
        out[j * w:(j + 1) * w] = bytes((x + 2 * y + z + 2) >> 2 for x, y, z in zip(a, b, c))
    return bytes(out)


def test_blur121_matches_reference():
    import random
    rng = random.Random(5)
    for w, h in ((1, 1), (1, 5), (7, 1), (2, 3), (17, 11), (64, 40)):
        vals = bytes(rng.choice((0, 140, 255, rng.randrange(256))) for _ in range(w * h))
        assert terrain._blur121(vals, w, h) == _blur121_reference(vals, w, h)


def test_changed_boxes():
    import random
    rng = random.Random(9)
    w, h = 20, 15
    old = bytes(rng.randrange(256) for _ in range(w * h))
    assert terrain._changed_boxes(old, old, w, h, 0, 0) == []
    new = bytearray(old)
    new[3 * w + 4] ^= 1
    new[4 * w + 9] ^= 1
    new[12 * w + 17] ^= 1
    # rows 3-4 form one band, row 12 another
    assert terrain._changed_boxes(old, bytes(new), w, h, 0, 0) == [(4, 3, 9, 4), (17, 12, 17, 12)]
    # window moved 4 cells right / 4 down with unchanged content: only the
    # strips that scrolled in
    shifted = bytearray(w * h)
    for j in range(h):
        for i in range(w):
            if i + 4 < w and j + 4 < h:
                shifted[j * w + i] = old[(j + 4) * w + i + 4]
    boxes = terrain._changed_boxes(old, bytes(shifted), w, h, 4, 4)
    assert boxes == [(16, 0, 19, 14), (0, 11, 19, 14)]


def _fog_pixels(tr):
    return pygame.image.tobytes(tr._fog_surf, "RGBA")


def test_fog_incremental_update_is_exact_and_local(small, monkeypatch):
    """ROB-5: a visibility change re-renders only the affected area, scrolling
    re-renders only the new strip, and the result is bit-identical to a full
    rebuild."""
    import random
    m, _ = small
    inc, ref = TerrainRenderer(m), TerrainRenderer(m)
    rng = random.Random(4)
    n = m.width * m.height
    p = FakePlayer(n, 1, 0)
    view = pygame.Rect(0, 0, 800, 600)
    surf = pygame.Surface(view.size)

    areas = []
    real = pygame.transform.smoothscale

    def spy(src, size, *a):
        areas.append(size[0] * size[1])
        return real(src, size, *a)

    def blob():
        x, y = rng.randrange(m.width), rng.randrange(m.height)
        for yy in range(max(0, y - 3), min(m.height, y + 3)):
            for xx in range(max(0, x - 3), min(m.width, x + 3)):
                p.visible[yy * m.width + xx] = rng.randrange(2)
                p.explored[yy * m.width + xx] |= rng.randrange(2)

    inc.draw_fog(surf, 300, 300, view, p)
    full_area = (inc._fog_surf.get_width() // 2) * (inc._fog_surf.get_height() // 2)
    monkeypatch.setattr(terrain.pygame.transform, "smoothscale", spy)
    # one unit's sight moves in the middle of the view: a small local update
    for i in range(16, 20):
        p.visible[18 * m.width + i] = 1
    inc.draw_fog(surf, 300, 300, view, p)
    assert 0 < sum(areas) < full_area / 8
    # scrolling by the 4-tile snap renders only the strip that came in
    areas.clear()
    inc.draw_fog(surf, 300 + 4 * TILE, 300, view, p)
    assert 0 < sum(areas) < full_area / 3
    monkeypatch.undo()

    cams = [(0, 0), (128, 0), (128, 128), (64, 300), (600, 900), (1400, 1400), (1400, 1300)]
    for step in range(30):
        for _ in range(rng.randrange(4)):
            blob()
        cam = cams[step % len(cams)] if step % 3 else (rng.randrange(1500), rng.randrange(1500))
        inc.draw_fog(surf, *cam, view, p)
        ref._fog_prev = ref._fog_key = ref._fog_surf = None
        ref.draw_fog(surf, *cam, view, p)
        assert _fog_pixels(inc) == _fog_pixels(ref), (step, cam)


def test_fog_rebuild_is_cheap(small):
    """ROB-5: a forced full fog rebuild at 1920x1080 stays well inside a frame."""
    m, tr = small
    n = m.width * m.height
    p = FakePlayer(n, 1, 0)
    for i in range(0, n, 7):
        p.visible[i] = 1
    surf = pygame.Surface((1920, 1080))
    view = pygame.Rect(0, 0, 1700, 1080)
    times = []
    for k in range(8):
        tr._fog_prev = tr._fog_key = None
        t = time.perf_counter()
        tr.draw_fog(surf, 64, 64, view, p)
        times.append(time.perf_counter() - t)
    times.sort()
    assert times[len(times) // 2] < 0.012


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
