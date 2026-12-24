"""Section 107: scenery, ground, roads and water (drawing only)."""
import random

import pygame
import pytest

from wasteland import groundcover, mapgen
from wasteland.mapgen import CLIFF, MOUNTAIN, RAMP, RUIN, GameMap
from wasteland.settings import TILE
from wasteland.terrain import CHUNK, TerrainRenderer


@pytest.fixture(scope="module")
def tr():
    pygame.init()
    pygame.display.set_mode((64, 64))
    return TerrainRenderer(GameMap.generate(11, 96, 2, water="lakes",
                                            generator=mapgen.GENERATOR_VERSION))


def test_scenery_is_varied_and_the_same_every_time(tr):
    kinds = {d[0] for d in tr._decals}
    assert {"tuft", "scrub", "boulders", "reeds", "drift", "tree", "crater"} <= kinds
    assert TerrainRenderer(tr.map)._decals == tr._decals


def test_scenery_keeps_off_starts_walls_and_compounds(tr):
    m = tr.map
    for kind, _v, x, y in tr._decals:
        i = int(y) // TILE * m.width + int(x) // TILE
        assert m.tiles[i] not in (MOUNTAIN, RUIN, CLIFF, RAMP), kind
        assert not (tr._lm_keep is not None and tr._lm_keep[i])
        assert all((x / TILE - sx - 1.5) ** 2 + (y / TILE - sy - 1.5) ** 2 > 4.5 ** 2
                   for sx, sy in m.start_positions)


def test_no_sprite_is_cut_at_a_chunk_border():
    """A decal is drawn by every chunk within 64 px: no sprite may reach further."""
    for kind, lst in groundcover.make_sprites(random.Random(1)).items():
        for s, (ax, ay) in lst:
            assert -64 <= ax and -64 <= ay and ax + s.get_width() <= 64 \
                and ay + s.get_height() <= 64, kind


def test_ground_textures_repeat_without_a_seam(tr):
    from wasteland.mapgen import DIRT, SAND
    for k in (SAND, DIRT):
        t = tr.tex[k]
        n = t.get_width()

        def step(a, b):
            return sum(abs(t.get_at((a, y))[0] - t.get_at((b, y))[0]) for y in range(0, n, 2))
        assert step(n - 1, 0) < 2.0 * max(step(x, x + 1) for x in (100, 200, 300, 400))


def test_glints_move_on_water_only(tr):
    m = tr.map
    i = max(range(len(tr._water_depth)), key=lambda k: tr._water_depth[k])
    cam = (max(0, i % m.width * TILE - 200), max(0, i // m.width * TILE - 150))

    def shot(t):
        s = pygame.Surface((400, 300))
        tr.draw_glints(s, *cam, s.get_rect(), t)
        return pygame.image.tobytes(s, "RGB")
    assert shot(1.0) != shot(2.0)
    for cy in range(tr.rows):
        for cx in range(tr.cols):
            for x, y, _p in tr._glint_spots(cx, cy):
                assert tr._water_depth[y // TILE * m.width + x // TILE] >= 2
                assert x // CHUNK == cx and y // CHUNK == cy
