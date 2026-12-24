"""section 90: no straight texture cuts at the border of two ground chunks."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from wasteland import terrain as T
from wasteland.settings import TILE
from wasteland.world import World


@pytest.fixture(scope="module")
def ground():
    pygame.display.init()
    pygame.display.set_mode((64, 64))
    # (generator 7: a plateau reaches the last chunk row)
    m = World(9, "medium", map_type="mountain", generator=7).map
    return m, T.TerrainRenderer(m)


def _inner_top(m, y0, y1):
    """Level-1 tiles with only level-1 neighbours (no rim, no ramp, no second level)."""
    W = m.width
    return [(x, y) for y in range(max(y0, 2), min(y1, m.height - 2)) for x in range(2, W - 2)
            if all(m.levels[yy * W + xx] == 1 and not m.ramps[yy * W + xx]
                   for yy in range(y - 2, y + 3) for xx in range(x - 2, x + 3))]


def test_a_plateau_on_the_bottom_row_shows_its_ground_not_the_cliff_wall(ground):
    m, r = ground
    n = T.CHUNK // TILE
    cy = m.height // n - 1
    tops = _inner_top(m, cy * n, m.height)
    assert len(tops) >= 5
    for x, y in tops:
        cx = x // n
        X0, Y0 = cx * T.CHUNK, cy * T.CHUNK
        src = r._compose_ground(X0, Y0, T.CHUNK, T.CHUNK)
        rect = pygame.Rect(x * TILE - X0, y * TILE - Y0, TILE, TILE)
        want = pygame.transform.average_color(src, rect)[:3]
        got = pygame.transform.average_color(r._chunk(cx, cy),
                                             rect.move(0, -T.PLATEAU_LIFT[1]))[:3]
        want = [a + b for a, b in zip(want, T.PLATEAU_TOP_ADD[1])]
        assert max(abs(a - b) for a, b in zip(got, want)) <= 12, (x, y, got, want)


def test_the_relief_of_rocky_ground_runs_on_across_a_chunk_border(ground):
    m, r = ground
    size = 512
    a = r._compose_ground(size, size, size, size)
    b = r._compose_ground(size + 256, size, size, size)       # the same world, another window
    diff = total = 0
    for y in range(0, size, 7):
        for x in range(256, size, 7):
            p, q = a.get_at((x, y)), b.get_at((x - 256, y))
            total += 1
            diff += max(abs(p[k] - q[k]) for k in range(3)) > 24
    assert diff <= total * 0.01
