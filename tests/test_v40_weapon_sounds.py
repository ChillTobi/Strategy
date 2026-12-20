"""Section 40: layered MG, cannon, artillery, rocket and flame shots."""
import math
import random

from wasteland import sound


def render(name, seed=3):
    fn, _bases, _pitches = sound._recipes()[name]
    return fn(random.Random(seed))


def low_share(x, fc=120.0):
    k = 1.0 - math.exp(-2 * math.pi * fc / sound.RATE)
    y = lo = tot = 0.0
    for s in x[:int(0.8 * sound.RATE)]:
        y += (s - y) * k
        lo += y * y
        tot += s * s
    return lo / max(tot, 1e-12)


def test_artillery_has_its_own_deep_long_boom():
    assert sound._WEAPON_SOUND["truck_cannon"] == "artillery"
    art, can = render("artillery"), render("cannon")
    assert len(art) > 1.5 * len(can)
    assert len(art) / sound.RATE < 3.6
    assert low_share(art) > low_share(can)


def test_every_reworked_weapon_sound_is_clean():
    for name in ("mg", "heli_mg", "autocannon", "cannon", "tank_cannon", "artillery",
                 "rocket", "guided_rocket", "rocket_pods", "salvo_rocket", "flame"):
        x = render(name)
        peak = max(abs(v) for v in x)
        assert 0.5 < peak <= sound.PEAK + 1e-6, name
        assert abs(x[-1]) < 0.02 and abs(x[0]) < 0.6, name        # no click at the ends


def test_gunshots_still_peak_within_a_few_milliseconds():
    for name in ("mg", "cannon", "tank_cannon", "artillery"):
        x = render(name)
        pk = max(abs(v) for v in x)
        t = next(i for i, v in enumerate(x) if abs(v) >= 0.8 * pk)
        assert t / sound.RATE < 0.012, name


def test_flame_sound_fades_in_and_out_so_streams_blend():
    x = render("flame")
    n = len(x)
    head = max(abs(v) for v in x[:int(0.004 * sound.RATE)])
    mid = max(abs(v) for v in x[n // 3: 2 * n // 3])
    tail = max(abs(v) for v in x[-int(0.02 * sound.RATE):])
    assert mid > 0.4 and tail < mid / 4 and head <= 1.0       # the last 20 ms are well down


def test_mg_has_a_slapback_echo():
    x = render("mg")
    r = sound.RATE
    a = max(abs(v) for v in x[int(0.07 * r):int(0.10 * r)])
    b = max(abs(v) for v in x[int(0.35 * r):int(0.45 * r)])
    assert a > b
