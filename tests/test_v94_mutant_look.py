"""Sand Mutant graphics (section 94): own figure, lying pose in a sand scrape, dig stages."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import types

import pygame
import pytest

from wasteland import data, models, sprites, terrain, view
from tests.test_v3_air import T, arena, enemy_alive, run


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((64, 64))
    return sprites.SpriteBank()


def test_dug_in_it_lies_flat_and_sinks_in_stages():
    um = models.unit_model("raiders", "sand_mutant")
    tall = {k: m.bounds()[5] for k, m in um.variants.items()}
    stand = um.body.bounds()[5]
    assert stand > tall["dig1"] > tall["dig2"] > 0
    assert tall["dug"] < stand * 0.5
    for m in um.variants.values():
        assert m.bounds()[2] >= -0.01           # nothing pokes out below the ground
    # it lies stretched out: longer than it is wide
    b = um.variants["dug"].bounds()
    assert b[3] - b[0] > 1.5 * (b[4] - b[1])


def test_scrape_has_lit_rim_shaded_side_and_soft_edge(bank):
    for stage in sprites.SCRAPE_STAGES:
        s, _ = bank.scrape(0.4, stage)
        w, h = s.get_size()
        px = [s.get_at((x, y)) for x in range(w) for y in range(h)]
        solid = [sum(c[:3]) for c in px if c.a > 150]
        assert max(solid) > 1.6 * min(solid)
        assert any(0 < c.a < 80 for c in px)
        assert all(s.get_at((x, 0)).a < 60 and s.get_at((x, h - 1)).a < 60 for x in range(w))
        assert bank.scrape(0.4, stage)[0] is s  # cached


def test_the_view_follows_the_digging():
    w = arena()
    enemy_alive(w)
    m = w.spawn_unit(1, "sand_mutant", T(20), T(20))
    stage = view.WorldRenderer._dig_stage
    seen = [stage(m)]
    assert w.cmd_dig([m.id], True) == 1
    for _ in range(60):
        run(w, 1 / 30)
        if stage(m) != seen[-1]:
            seen.append(stage(m))
    assert seen == ["", "dig1", "dig2", "dug"]


def test_every_dig_state_is_drawn(bank):
    w = arena()
    m = w.spawn_unit(1, "sand_mutant", T(20), T(20))
    cam = types.SimpleNamespace(view_rect=pygame.Rect(0, 0, 96, 96), x=T(20) - 48, y=T(20) - 48,
                                zoom=1)
    w.players[1].visible[:] = bytearray([2]) * len(w.players[1].visible)
    vr = view.WorldRenderer(w, bank, terrain.TerrainRenderer(w.map), None)
    looks = set()
    dt = data.unit_def("raiders", "sand_mutant").dig.dig_time
    for ds, t in (("", 0.0), ("digging", dt * 0.9), ("digging", dt * 0.4), ("dug", 0.0),
                  ("undigging", dt * 0.9)):
        m.dig_state, m.dig_t = ds, t
        s = pygame.Surface((96, 96))
        vr.draw(s, cam, 1, ())
        looks.add(pygame.image.tobytes(s, "RGB"))
    assert len(looks) >= 4
