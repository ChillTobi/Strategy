"""Section 78: cannon, artillery and rocket shots with a full spectrum; routing and mixing."""
import os
import random

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data, sound

GUNS = ("cannon", "tank_cannon", "tower_cannon", "naval_cannon", "artillery")
ROCKETS = ("rocket", "guided_rocket", "heavy_rocket", "rocket_pods", "salvo_rocket")
HITS = ("impact", "shell_burst", "rocket_hit", "explosion_small", "explosion_large")


def render(name):
    return sound._recipes()[name][0](random.Random(7))


def _share(x, lo, hi):
    np = pytest.importorskip("numpy")
    X = np.abs(np.fft.rfft(np.array(x))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sound.RATE)
    return float(X[(f >= lo) & (f < hi)].sum() / X.sum())


@pytest.mark.parametrize("name", GUNS + ROCKETS + HITS)
def test_no_shot_or_blast_is_one_hump_of_hum_or_hiss(name):
    x = render(name)
    assert _share(x, 300.0, 3000.0) > 0.3
    assert _share(x, 100.0, 300.0) < 0.55 and _share(x, 3000.0, 22050.0) < 0.3
    assert abs(x[-1]) < 0.02 and max(map(abs, x)) <= sound.PEAK + 1e-6


def test_every_heavy_weapon_is_mixed_as_a_weapon():
    """The artillery used to fall into the UI category at the default loudness."""
    for w in data.WEAPONS.values():
        if w.projectile in ("shell", "rocket", "torpedo"):
            n = sound._WEAPON_SOUND.get(w.id) or sound._WARHEAD_SOUND[w.warhead]
            assert sound.sound_category(n) in ("cannon", "rocket"), w.id
            assert n in sound._GAIN, w.id
    for n, _v in sound._WEAPON_IMPACT.values():
        assert sound.sound_category(n) in ("cannon", "boom") and n in sound._GAIN


def test_ships_no_longer_sound_like_an_autocannon_or_a_rocket():
    assert sound._WEAPON_SOUND["corvette_cannon"] == "naval_cannon"
    assert sound._WEAPON_SOUND["torpedo"] == "torpedo"
    assert set(sound._WEAPON_IMPACT) <= set(data.WEAPONS)
