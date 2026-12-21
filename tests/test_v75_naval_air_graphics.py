"""Section 75: propellers, the airfield's lights and radar, the ships' models."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from wasteland import models
from wasteland.sprites import SpriteBank


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((64, 64))
    return SpriteBank()


def test_the_gunship_has_four_propellers_and_no_rotor():
    um = models.unit_model("raiders", "gunship")
    assert len(um.props) == 4 and um.rotor is None
    ys = sorted(p[1] for p in um.props)
    assert ys == [-y for y in reversed(ys)]


def test_runway_lights_lie_in_the_footprint():
    for x, y in models.AIRFIELD_LIGHTS:
        assert 0 < x < 5 * 32 and 0 < y < 4 * 32


def test_propeller_sprites_are_cached(bank):
    assert bank.prop(6, 0, 0) is bank.prop(6, 0, 0)
