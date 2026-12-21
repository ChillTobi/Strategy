"""Section 63: punchier hit and explosion sounds (kick, body, crunch, shrapnel, fire)."""
import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import sound


def _low(x, hz=90.0):
    return sum(abs(v) for v in sound._lp(list(x), hz))


def _energy_after(x, t):
    """Energy after ``t`` seconds (sounds are trimmed, so compare by time, not share)."""
    return sum(v * v for v in x[int(t * sound.RATE):])


def test_kick_and_body_add_low_end_punch():
    base = dict(dur=0.7, crack=0.8, blast_tau=0.035, sub=0.0, roll=0.0, tail=0.0)
    plain = sound._blast(random.Random(1), **base)
    punchy = sound._blast(random.Random(1), kick=1.0, body=0.8, **base)
    assert _low(punchy) > _low(plain) * 1.3


def test_fire_keeps_the_explosion_burning():
    base = dict(dur=1.2, crack=0.7, blast_tau=0.05, roll=0.0, tail=0.0)
    dry = sound._blast(random.Random(2), **base)
    burning = sound._blast(random.Random(2), fire=0.7, **base)
    assert _energy_after(burning, 0.5) > _energy_after(dry, 0.5) * 3.0 + 1.0


def test_hits_and_explosions_are_built_like_recordings():
    import inspect
    src = inspect.getsource(sound)
    for name in ("impact", "rocket_hit", "explosion_small", "explosion_medium",
                 "explosion_large", "bomb", "missile_blast"):
        i = src.index(f'add("{name}"')
        assert "_boom(" in src[i:i + 200], name
    assert sound.SYNTH_VERSION >= 16


def _band(x, lo, hi):
    import numpy as np
    X = np.abs(np.fft.rfft(np.array(x))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sound.RATE)
    return float(X[(f >= lo) & (f < hi)].sum() / X.sum())


def test_booms_keep_their_dynamics_and_mids():
    import numpy as np
    for size in (0.0, 0.5, 1.0):
        x = np.array(sound._boom(random.Random(3), size, crunch=0.5, fire=0.5))
        rms = float(np.sqrt(np.mean(x[:int(0.3 * sound.RATE)] ** 2)))
        assert float(np.max(np.abs(x))) / rms > 2.5          # a snap above the body
        assert _band(list(x), 250.0, 4000.0) > 0.25          # mids small speakers play
    small = sound._boom(random.Random(4), 0.0)
    big = sound._boom(random.Random(4), 1.0)
    assert len(big) > len(small) * 2                          # bigger blasts ring longer
