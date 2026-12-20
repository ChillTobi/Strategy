"""Tests for the reworked sound effects (wasteland/sound.py, third follow-up F1):
the synthesised catalogue (variants, quality, character), the versioned PCM
cache and background loading, event coverage, the mixing rules (variants,
panning, attenuation, voice limits / priorities, ducking, the bus limiter -
checked by rendering a simulated battle offline), the engine / rotor loops,
order acknowledgements and the GameScene hooks.

The mixer runs with the dummy audio driver (tests/conftest.py); the mixing
tests replace ``pygame.mixer.find_channel`` with a fake mixer driven by a fake
clock so they are deterministic.
"""
import math
import os
import random
import re
import types

import pygame
import pytest

from test_content_ui import bank, click, own, screen_of  # noqa: F401
from wasteland import data, sound
from wasteland.settings import UserSettings

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "wasteland")


# ---------------------------------------------------------------------------
# fixtures and fakes
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sbank():
    """The process-wide bank (synthesised once, then from the tests' cache)."""
    return sound.get_bank()


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeChannel:
    """A mixer channel that plays for the sound's length on the fake clock."""

    def __init__(self, clock, i):
        self.clock, self.i = clock, i
        self.snd = None
        self.t0 = 0.0
        self.loops = 0
        self.vol = (1.0, 1.0)

    def play(self, snd, loops=0):
        self.snd, self.t0, self.loops = snd, self.clock(), loops

    def set_volume(self, l, r=None):
        self.vol = (l, l if r is None else r)

    def get_busy(self):
        if self.snd is None:
            return False
        if self.loops != -1 and self.clock() - self.t0 >= self.snd.get_length():
            self.snd = None
        return self.snd is not None

    def get_sound(self):
        return self.snd if self.get_busy() else None

    def stop(self):
        self.snd = None

    def fadeout(self, ms):
        self.snd = None


@pytest.fixture()
def mixer(sbank, monkeypatch):
    """(manager, clock, channels): a SoundManager on a fake 40-channel mixer."""
    clock = Clock()
    chans = [FakeChannel(clock, i) for i in range(40)]

    def find(force=False):
        for c in chans:
            if not c.get_busy():
                return c
        return chans[0] if force else None
    monkeypatch.setattr(sound.pygame.mixer, "find_channel", find)
    sm = sound.SoundManager(1.0, clock=clock)
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    sm.listener = pygame.Rect(0, 0, 1600, 900)
    sm.trace = []
    return sm, clock, chans


def starts(sm):
    return [r for r in sm.trace if r[0] == "start"]


def unit(eid, role, x, y, owner=0, faction="coalition", **kw):
    """A stand-in unit with the attributes the sound manager reads."""
    d = data.unit_def(faction, role)
    u = types.SimpleNamespace(id=eid, kind="unit", alive=True, owner=owner, faction=faction,
                              role=role, defn=d, x=float(x), y=float(y), z=0.0, moving=False,
                              landed=False, healing=False, fix_state="", order="idle",
                              build_id=None, goal=None, carried_by=None, target_id=None,
                              auto_target=False, attack_pos=None)
    for f in sound._ORDER_FIELDS:
        if not hasattr(u, f):
            setattr(u, f, None)
    u.__dict__.update(kw)
    return u


class FakeWorld:
    def __init__(self, *units, hidden=()):
        self.entities = {u.id: u for u in units}
        self.hidden = set(hidden)

    def is_visible_to(self, e, pid):
        return e.owner == pid or e.id not in self.hidden


# ---------------------------------------------------------------------------
# the catalogue
# ---------------------------------------------------------------------------

def _played_names():
    """Every sound name the manager can play (events, weapons, loops, acks)."""
    names = set(sound._WEAPON_SOUND.values()) | set(sound._WARHEAD_SOUND.values())
    names |= {v[0] for v in sound._IMPACT_SOUND.values()}
    names |= set(sound.LOOP_NAMES) | set(sound._REV_OF_LOOP.values())
    names |= {f"voice_{f}_{k}" for f in data.FACTION_IDS for k in sound.ACK_KINDS}
    with open(os.path.join(SRC, "sound.py"), encoding="utf-8") as fh:
        src = fh.read()
    names |= set(re.findall(r'(?:self\.play|self\.schedule\([^,]+,)\(?\s*"([a-z0-9_]+)"', src))
    names |= set(re.findall(r'self\.play\(\s*"([a-z0-9_]+)"', src))
    names |= set(re.findall(r'work\.setdefault\("([a-z_]+)"', src))
    names |= {f"explosion_{s}" for s in ("small", "medium", "large")}
    return names


def test_catalogue_covers_everything_that_is_played(sbank):
    have = set(sound.sound_names())
    assert set(sbank.pcm) == have
    missing = _played_names() - have
    assert not missing, missing
    # every weapon of the game has a distinct firing sound (bombs / the cruise
    # missile are voiced by their own events)
    for w in data.WEAPONS.values():
        if w.projectile in ("bomb", "missile"):
            continue
        name = sound._WEAPON_SOUND.get(w.id) or sound._WARHEAD_SOUND.get(w.warhead)
        assert name in have, w.id
    distinct = {sound._WEAPON_SOUND[w] for w in ("rifle", "sidearm", "buggy_mg", "heli_mg",
                                                  "tower_mg", "sniper_rifle", "truck_cannon",
                                                  "heavy_cannon", "tower_cannon",
                                                  "rocket_launcher", "guided_rocket")}
    assert len(distinct) == 11
    # the existing sounds keep their names
    assert {"mg", "cannon", "rocket", "explosion_large", "click", "unit_ready", "complete",
            "salvo", "bomb_whistle", "bomb", "crackle", "missile_launch"} <= have


def test_repeated_sounds_have_distinct_variants(sbank):
    for name in ("rifle", "mg", "heli_mg", "autocannon", "flak", "pistol", "sniper", "cannon",
                 "tank_cannon", "tower_cannon", "rocket", "guided_rocket", "salvo_rocket",
                 "impact", "rocket_hit", "explosion_small", "explosion_medium",
                 "explosion_large", "bomb", "bomb_whistle", "flame", "death",
                 "voice_coalition_move", "voice_raiders_attack", "rev_truck"):
        vs = sbank.pcm[name]
        assert 2 <= len(vs) <= 4, name
        heads = {bytes(v[:2000]) for v in vs}
        assert len(heads) == len(vs), f"{name}: identical variants"


def test_synthesised_pcm_is_clean(sbank):
    full = 32767
    for name, vs in sbank.pcm.items():
        for v in vs:
            peak = max(max(v), -min(v))
            assert 0.2 * full < peak <= int(sound.PEAK * full) + 2, name       # headroom
            assert len(v) / sound.RATE < 3.6, name                              # no endless tails
            if name in sound.LOOP_NAMES:
                continue
            assert abs(v[-1]) < 0.02 * full and abs(v[0]) < 0.6 * full, name   # no click
    # loops are seamless: the wrap-around step is an ordinary sample step
    for name in sound.LOOP_NAMES:
        v = sbank.pcm[name][0]
        steps = [abs(v[i + 1] - v[i]) for i in range(0, len(v) - 1, 5)]
        typical = sum(steps) / len(steps)
        assert abs(v[0] - v[-1]) < 3.0 * typical + 50, name
        assert len(sbank.pcm[name]) == 1
    # the peak envelope (limiter data) matches the PCM
    assert set(sbank.envs) == set(sbank.pcm)
    for name in ("cannon", "explosion_large", "click"):
        env = sbank.envs[name]
        assert abs(len(env) * sound.ENV_BLOCK - max(len(v) for v in sbank.pcm[name])
                   / sound.RATE) < 2 * sound.ENV_BLOCK
        assert max(env) <= sound.PEAK + 1e-3 and env[0] > 0.05


def _brightness(v):
    """Zero-crossing rate (Hz): a cheap spectral-centroid proxy."""
    v = v[:int(0.25 * sound.RATE)]
    zc = sum(1 for a, b in zip(v, v[1:]) if (a < 0) != (b < 0))
    return zc / (len(v) / sound.RATE)


def _low_share(v, fc=120.0):
    """Share of the energy below ``fc`` Hz (one-pole split)."""
    k = 1.0 - math.exp(-2 * math.pi * fc / sound.RATE)
    y = lo = tot = 0.0
    for s in v[:int(0.6 * sound.RATE)]:
        s /= 32767.0
        y += (s - y) * k
        lo += y * y
        tot += s * s
    return lo / tot


def test_sounds_have_the_intended_character(sbank):
    first = {n: sbank.pcm[n][0] for n in sbank.pcm}
    # small arms are bright, cannons and blasts dark
    assert _brightness(first["rifle"]) > _brightness(first["cannon"]) * 1.5
    assert _brightness(first["pistol"]) > _brightness(first["autocannon"])
    assert _brightness(first["heli_mg"]) > _brightness(first["tank_cannon"]) * 1.5
    # heavy weapons and bombs carry real sub-bass, rifles do not
    assert _low_share(first["bomb"]) > 2.0 * _low_share(first["rifle"])
    assert _low_share(first["tank_cannon"]) > _low_share(first["rifle"])
    # sharp transients: guns and cannons reach their peak within a few ms
    for name in ("rifle", "mg", "sniper", "cannon", "tank_cannon", "impact"):
        v = first[name]
        pk = max(max(v), -min(v))
        t = next(i for i, s in enumerate(v) if abs(s) >= 0.8 * pk)
        assert t / sound.RATE < 0.012, name
    # whistles fall: more zero crossings at the start than at the end
    for name in ("bomb_whistle", "shell_whistle"):
        v = first[name]
        q = len(v) // 4
        zc = [sum(1 for a, b in zip(s, s[1:]) if (a < 0) != (b < 0))
              for s in (v[q // 2:q], v[-q:-q // 2])]
        assert zc[0] > zc[1] * 1.3, name
    # a big blast is longer than a gunshot; the sniper echoes
    assert len(first["explosion_large"]) > 2 * len(first["rifle"])
    assert len(first["sniper"]) > len(first["rifle"])


def test_faction_voices_differ(sbank):
    c = sbank.pcm["voice_coalition_move"][0]
    r = sbank.pcm["voice_raiders_move"][0]
    assert c != r
    # the Raiders' radio is rougher: more of the signal is driven into saturation
    def hot(v):
        pk = max(max(v), -min(v))
        return sum(1 for s in v if abs(s) > 0.7 * pk) / len(v)
    assert hot(r) > hot(c)


# ---------------------------------------------------------------------------
# cache and background loading
# ---------------------------------------------------------------------------

def test_cache_round_trip_and_corruption(sbank, tmp_path):
    path = str(tmp_path / "cache" / f"sfx_v{sound.SYNTH_VERSION}_{sound.RATE}.bin")
    os.makedirs(os.path.dirname(path))
    stale = tmp_path / "cache" / "sfx_v1_44100.bin"
    stale.write_bytes(b"old")
    assert sound.save_cache(sbank, path)
    assert not stale.exists()                         # older versions are cleaned up
    back = sound.load_cache(path)
    assert back is not None and back.source == "cache"
    assert set(back.pcm) == set(sbank.pcm)
    for name in ("rifle", "loop_heavy", "click"):
        assert [list(v) for v in back.pcm[name]] == [list(v) for v in sbank.pcm[name]]
        assert back.envs[name] == pytest.approx(sbank.envs[name], abs=1e-4)
    raw = bytearray(open(path, "rb").read())
    # flipped bit, truncation, garbage, wrong version: all refused (no exception)
    bad = bytearray(raw)
    bad[-100] ^= 0x55
    for blob in (bytes(bad), bytes(raw[:len(raw) // 2]), b"garbage" * 10, b""):
        with open(path, "wb") as fh:
            fh.write(blob)
        assert sound.load_cache(path) is None
    assert sound.load_cache(str(tmp_path / "missing.bin")) is None
    with open(path, "wb") as fh:
        fh.write(raw)
    old_key = sound._cache_key

    try:
        sound._cache_key = lambda: "0:0:0"
        assert sound.load_cache(path) is None
    finally:
        sound._cache_key = old_key
    assert sound.load_cache(path) is not None


def test_build_bank_rebuilds_a_bad_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sound, "synthesize_variants",
                        lambda *a, **k: calls.append(1) or {"x": [[0.0, 0.5, -0.5]]})
    monkeypatch.setattr(sound, "sound_names", lambda: ["x"])
    path = str(tmp_path / "c.bin")
    with open(path, "wb") as fh:
        fh.write(b"WLSFX1 corrupt")
    b = sound.build_bank(path=path)
    assert b.source == "synth" and calls == [1]
    b2 = sound.build_bank(path=path)                  # now cached
    assert b2.source == "cache" and calls == [1]
    assert list(b2.pcm["x"][0]) == [0, 16383, -16383]
    # an unwritable cache directory is not fatal
    monkeypatch.setattr(sound, "save_cache", lambda *a: False)
    assert sound.build_bank(path=str(tmp_path / "no" / "such" / "dir" / "c.bin")).pcm


def test_background_loading(sbank, monkeypatch):
    import threading
    gate = threading.Event()

    def slow_build(*a, **k):
        gate.wait(5.0)
        return sbank
    monkeypatch.setattr(sound, "_BANK", None)
    monkeypatch.setattr(sound, "_BANK_THREAD", None)
    monkeypatch.setattr(sound, "build_bank", slow_build)
    sm = sound.SoundManager(0.5, background=True)
    if not sm.enabled:
        pytest.skip("mixer unavailable")
    assert not sm.ready and sm.sounds == {}
    assert sm.play("mg") is False                    # silently skipped while loading
    sm.handle({"type": "shot", "weapon": "rifle", "x": 0, "y": 0})
    sm.update()
    sm.update_world(FakeWorld(), 0, 0.1)
    gate.set()
    sound._BANK_THREAD.join(5.0)
    assert sm.ready and "mg" in sm.sounds and len(sm.variants["mg"]) >= 2
    assert sm.play("mg")
    # a second manager gets the shared bank at once
    assert sound.SoundManager(0.5, background=True).ready


# ---------------------------------------------------------------------------
# mixing: variants, panning, attenuation, voice limits, ducking, limiter
# ---------------------------------------------------------------------------

def test_variants_rotate_and_levels_vary(mixer):
    sm, clock, _ = mixer
    for i in range(12):
        clock.t += 1.0
        assert sm.play("rifle", 1.0, 800, 450)
    rec = starts(sm)
    vars_ = [r[4] for r in rec]
    assert len(set(vars_)) >= 2
    assert all(a != b for a, b in zip(vars_, vars_[1:]))        # never the same twice
    assert len({round(r[5], 4) for r in rec}) > 3                # small level variation


def test_stereo_panning_and_distance(mixer):
    sm, clock, _ = mixer
    sm.play("cannon", 1.0, 800, 450)                 # centre: both sides equal
    clock.t += 1.0
    sm.play("cannon", 1.0, 0, 450)                   # left edge of the view
    clock.t += 1.0
    sm.play("cannon", 1.0, 1600, 450)                # right edge
    (_, _, _, _, _, l0, r0), (_, _, _, _, _, l1, r1), (_, _, _, _, _, l2, r2) = starts(sm)
    assert l0 == pytest.approx(r0)
    assert l1 > 2 * r1 and r2 > 2 * l2
    assert l1 == pytest.approx(r2, rel=0.2)          # level kept, only moved
    clock.t += 1.0
    assert not sm.play("cannon", 1.0, 900, 4000)     # far away: silent
    clock.t += 1.0
    near = sm._attenuation(800, 900 + 450)           # just outside the view: quieter
    assert 0.0 < near < 1.0
    assert sound.pan_gains(0.0) == (1.0, 1.0)
    l, r = sound.pan_gains(-1.0)
    assert l == 1.0 and r == pytest.approx(0.0, abs=1e-9)


def test_category_limits_steal_the_oldest(mixer):
    sm, clock, _ = mixer
    names = ["mg", "rifle", "heli_mg", "autocannon", "flak", "pistol", "hq_cannon", "mg",
             "rifle", "heli_mg"]
    for n in names:
        clock.t += 0.02
        sm.play(n, 1.0, 800, 450)
    guns = [v for v in sm._voices if v.cat == "gun"]
    assert len(guns) == sound._CAT_VOICES["gun"]
    # the newest ones survived
    assert guns[-1].name == "heli_mg"
    # per-sound limit: a fifth simultaneous rifle burst is refused
    sm.stop_all()
    for i in range(6):
        clock.t += 0.07
        sm.play("rifle", 1.0, 800, 450)
    assert sum(1 for v in sm._voices if v.name == "rifle") <= sound._MAX_VOICES["rifle"]


def test_priorities_when_the_mixer_is_full(mixer, monkeypatch):
    sm, clock, chans = mixer
    busy = chans[:6]

    def find(force=False):
        for c in busy:
            if not c.get_busy():
                return c
        return None
    monkeypatch.setattr(sound.pygame.mixer, "find_channel", find)
    for n in ("mg", "rifle", "flak", "autocannon", "heli_mg", "pistol"):
        clock.t += 0.01
        assert sm.play(n, 1.0, 800, 450)
    clock.t += 0.01
    # an explosion takes a channel from the small arms ...
    assert sm.play("explosion_large", 1.0, 800, 450)
    assert any(v.name == "explosion_large" for v in sm._voices)
    for n in ("cannon", "bomb", "tank_cannon", "explosion_medium", "missile_blast"):
        clock.t += 0.01
        sm.play(n, 1.0, 800, 450)
    # ... but small arms never take one from an explosion or a cannon
    clock.t += 0.01
    big = sorted(v.name for v in sm._voices if v.prio >= sound._CAT_PRIO["cannon"])
    sm.play("ricochet", 1.0, 800, 450)
    sm.play("mg", 1.0, 800, 450)
    assert sorted(v.name for v in sm._voices if v.prio >= sound._CAT_PRIO["cannon"]) == big


def test_explosions_duck_small_arms(mixer):
    sm, clock, chans = mixer
    sm.play("mg", 1.0, 800, 450)
    mg = sm._voices[-1]
    before = max(mg.ch.vol)
    clock.t += 0.01
    sm.play("explosion_large", 1.0, 800, 450)
    assert max(mg.ch.vol) < before * 0.8               # ducked at once
    clock.t += sound._DUCK_TIME + 0.05
    for _ in range(30):
        clock.t += 1 / 60
        sm.update()
    assert sm._voice_gain(mg, clock.t) == pytest.approx(sm._bus)


def _battle(sm, clock, seconds, intensity, seed):
    """A busy fight on screen, from ``clock.t`` on."""
    rng = random.Random(seed)
    rates = {"rifle": 12, "buggy_mg": 8, "heli_mg": 5, "tower_mg": 3, "aa_cannon": 2,
             "truck_cannon": 2, "heavy_cannon": 1.5, "tower_cannon": 0.5,
             "rocket_launcher": 2, "guided_rocket": 1, "sniper_rifle": 0.3,
             "flamethrower": 1.5}
    booms = {"small": 1.5, "medium": 0.6, "large": 0.3}
    dt = 1 / 60
    t0 = clock.t
    t = 0.0
    while t < seconds:
        clock.t = t0 + t
        for w, r in rates.items():
            if rng.random() < r * intensity * dt:
                x, y = rng.uniform(0, 1600), rng.uniform(0, 900)
                sm.handle({"type": "shot", "weapon": w, "x": x, "y": y, "tx": x + 90, "ty": y})
        for s, r in booms.items():
            if rng.random() < r * intensity * dt:
                sm.handle({"type": "explosion", "size": s, "x": rng.uniform(0, 1600),
                           "y": rng.uniform(0, 900), "air": False})
        if rng.random() < 0.3 * intensity * dt:
            sm.handle({"type": "bomb_explode", "pid": 1, "x": 800, "y": 450})
        sm.update()
        t += dt
    clock.t = t0 + t + 5.0
    sm.update()


def _render(sm, sbank, seconds, t_start=0.0):
    """Mix the trace offline (left channel) like the mixer would."""
    rate = sound.RATE
    out = [0.0] * int((seconds + 4) * rate)
    voices = {}
    for rec in sm.trace:
        if rec[0] == "start":
            voices[rec[2]] = [rec[3], rec[4], rec[1], [(rec[1], rec[5])], None]
        elif rec[0] == "vol" and rec[2] in voices:
            voices[rec[2]][3].append((rec[1], rec[3]))
        elif rec[0] == "end" and rec[2] in voices and voices[rec[2]][4] is None:
            voices[rec[2]][4] = rec[1]
    for name, var, t0, segs, end in voices.values():
        segs = [(ta - t_start, g) for ta, g in segs]
        end = None if end is None else end - t_start
        t0 -= t_start
        pcm = sbank.pcm[name][var]
        stop = len(pcm) if end is None else min(len(pcm), int((end - t0) * rate))
        segs = segs + [(1e9, 0.0)]
        for (ta, g), (tb, _) in zip(segs, segs[1:]):
            a = max(0, int((ta - t0) * rate))
            b = min(stop, int((tb - t0) * rate))
            if b <= a:
                continue
            o = int(t0 * rate) + a
            e = min(len(out), o + b - a)
            k = g / 32767.0
            out[o:e] = [p + q * k for p, q in zip(out[o:e], pcm[a:b])]
    return out


def test_limiter_keeps_a_big_battle_below_clipping(mixer, sbank):
    sm, clock, _ = mixer
    for seed in (1, 2):
        if seed > 1:
            sm = sound.SoundManager(1.0, clock=clock)
            sm.listener = pygame.Rect(0, 0, 1600, 900)
            sm.trace = []
        t_start = clock.t
        _battle(sm, clock, 3.0, 2.0, seed)
        mix = _render(sm, sbank, 3.0, t_start)
        peak = max(max(mix), -min(mix))
        rms = math.sqrt(sum(v * v for v in mix) / len(mix))
        assert peak <= 1.0, (seed, peak)
        assert rms > 0.05                              # still a loud battle
        assert len(starts(sm)) > 60
    # the same battle without the limiter would clip
    sm2 = sound.SoundManager(1.0, clock=clock)
    sm2.listener = sm.listener
    sm2.trace = []
    sm2._limit = lambda now, dt: None
    t_start = clock.t
    _battle(sm2, clock, 3.0, 2.0, 1)
    raw = _render(sm2, sbank, 3.0, t_start)
    assert max(max(raw), -min(raw)) > 1.0
    # the limiter recovers when the fight is over
    clock.t += 2.0
    sm.update()
    clock.t += 1.0
    sm.update()
    assert sm._bus == pytest.approx(1.0)


def test_scheduled_artillery_whistle(mixer):
    sm, clock, _ = mixer
    played = []
    sm.schedule = lambda delay, name, *a, **k: played.append((name, round(delay, 2)))
    w = data.WEAPONS["truck_cannon"]
    # an ordinary shot: no whistle
    sm.handle({"type": "shot", "weapon": "truck_cannon", "x": 0.0, "y": 0.0,
               "tx": w.range_px * 0.8, "ty": 0.0})
    assert played == []
    # a fortified long-range strike: the shell whistles in before it lands
    d = w.range_px * 2.5
    sm.handle({"type": "shot", "weapon": "truck_cannon", "x": 0.0, "y": 0.0, "tx": d, "ty": 0.0})
    eta = d / w.projectile_speed
    assert played == [("shell_whistle", round(max(0.0, eta - sound._WHISTLE_LEAD), 2))]


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------

def _spy(sm):
    played = []
    sm.play = lambda name, *a, **k: played.append(name) or True
    return played


def test_new_event_sounds(mixer):
    sm, clock, _ = mixer
    played = _spy(sm)
    sm.human_pid = 0
    cases = [
        ({"type": "shot", "weapon": "sniper_rifle", "x": 0, "y": 0}, ["sniper"]),
        ({"type": "shot", "weapon": "heavy_cannon", "x": 0, "y": 0}, ["tank_cannon"]),
        ({"type": "shot", "weapon": "tower_cannon", "x": 0, "y": 0}, ["tower_cannon"]),
        ({"type": "shot", "weapon": "tower_mg", "x": 0, "y": 0}, ["autocannon"]),
        ({"type": "shot", "weapon": "hq_machine_cannon", "x": 0, "y": 0}, ["hq_cannon"]),
        ({"type": "shot", "weapon": "sidearm", "x": 0, "y": 0}, ["pistol"]),
        ({"type": "shot", "weapon": "heli_mg", "x": 0, "y": 0}, ["heli_mg"]),
        ({"type": "shot", "weapon": "buggy_mg", "x": 0, "y": 0}, ["mg"]),
        ({"type": "shot", "weapon": "rocket_pods", "x": 0, "y": 0}, ["rocket_pods"]),
        ({"type": "shot", "weapon": "guided_rocket", "x": 0, "y": 0}, ["guided_rocket"]),
        ({"type": "shot", "weapon": "salvo_rocket", "x": 0, "y": 0}, ["salvo_rocket"]),
        ({"type": "shot", "weapon": "aa_cannon", "x": 0, "y": 0}, ["flak"]),
        ({"type": "impact", "warhead": "rocket", "x": 0, "y": 0}, ["rocket_hit"]),
        ({"type": "impact", "warhead": "cannon", "x": 0, "y": 0}, ["impact"]),
        ({"type": "impact", "warhead": "flak", "x": 0, "y": 0, "z": 40.0}, ["flak_burst"]),
        ({"type": "impact", "warhead": "flak", "x": 0, "y": 0, "z": 0.0}, []),
        ({"type": "landed", "pid": 1, "x": 0, "y": 0}, ["heli_land"]),
        ({"type": "rig_extinguished", "pid": 1, "x": 0, "y": 0}, ["fizzle"]),
        ({"type": "sabotage", "pid": 1, "owner": 0, "x": 0, "y": 0, "destroyed": False},
         ["explosion_large"]),
        ({"type": "sabotage", "pid": 1, "owner": 0, "x": 0, "y": 0, "destroyed": True}, []),
        ({"type": "destroyed", "pid": 1, "kind": "unit", "role": "soldier", "x": 5, "y": 5},
         ["death"]),
        ({"type": "destroyed", "pid": 1, "kind": "unit", "role": "buggy", "x": 5, "y": 5}, []),
        ({"type": "destroyed", "pid": 1, "kind": "building", "role": data.WALL_ROLE, "x": 5,
          "y": 5}, ["crumble"]),
        ({"type": "build_queued", "pid": 0}, ["placed"]),
        ({"type": "expired", "pid": 0, "x": 0, "y": 0}, ["switch_off"]),
    ]
    for ev, names in cases:
        played.clear()
        sm.handle(ev)
        assert played == names, ev
    # bullets sometimes ricochet
    sm._rng.seed(1)
    played.clear()
    for _ in range(200):
        sm.handle({"type": "impact", "warhead": "mg", "x": 0, "y": 0})
    assert 5 < played.count("ricochet") < 60


def test_a_dying_soldier_cries_instead_of_exploding(mixer):
    sm, clock, _ = mixer
    played = _spy(sm)
    sm.handle({"type": "explosion", "size": "small", "x": 10.0, "y": 20.0, "air": False})
    sm.handle({"type": "destroyed", "pid": 1, "kind": "unit", "role": "rocket_soldier",
               "x": 10.0, "y": 20.0})
    sm.handle({"type": "explosion", "size": "small", "x": 50.0, "y": 20.0, "air": False})
    sm.handle({"type": "destroyed", "pid": 1, "kind": "unit", "role": "buggy", "x": 50.0,
               "y": 20.0})
    sm.update()
    assert played == ["death", "explosion_small"]      # the buggy still explodes
    # a building collapses a moment after its explosion
    played.clear()
    sm.handle({"type": "explosion", "size": "large", "x": 0, "y": 0, "air": False})
    sm.handle({"type": "destroyed", "pid": 1, "kind": "building", "role": "power_plant",
               "x": 0, "y": 0})
    sm.update()
    assert played == ["explosion_large"]
    clock.t += 0.25
    sm.update()
    assert played == ["explosion_large", "collapse"]


def _emitted_types():
    types_ = set()
    for fn in ("world.py", "entities.py"):
        with open(os.path.join(SRC, fn), encoding="utf-8") as fh:
            types_ |= set(re.findall(r'emit\(\s*"([a-z_]+)"', fh.read()))
    return types_


#: world events that deliberately make no sound of their own
_SILENT = {"field_depleted", "production_refund", "oil_delivered", "game_over",
           # a mine's blast is voiced by the explosion event emitted with it; a U-Boat's
           # dive state change is silent (section 52)
           "mine_blast", "sub_state"}


def test_every_world_event_is_voiced(mixer):
    sm, clock, _ = mixer
    emitted = _emitted_types()
    assert len(emitted) > 50
    with open(os.path.join(SRC, "sound.py"), encoding="utf-8") as fh:
        src = fh.read()
    for t in sorted(emitted - _SILENT):
        assert f'"{t}"' in src, f"event {t!r} has no sound"
    # and handling any of them with sparse / odd fields never raises
    for t in sorted(emitted):
        for ev in ({"type": t}, {"type": t, "pid": 0, "x": 1.0, "y": 2.0, "owner": 1},
                   {"type": t, "pid": 0, "x": None, "y": "?", "weapon": "nope", "eta": "x",
                    "size": "huge", "warhead": None, "role": None, "kind": "unit"}):
            clock.t += 1.0
            sm.handle(ev)
            sm.update()


# ---------------------------------------------------------------------------
# engine / rotor loops and work sounds
# ---------------------------------------------------------------------------

def test_engine_bursts_on_new_destinations(mixer):
    """Vehicles are heard only briefly (~ROTOR_BURST s) after they are sent to
    a new position - no engine bed while they keep driving."""
    sm, clock, chans = mixer
    buggy = unit(1, "buggy", 700, 400)
    tank = unit(2, "heavy", 900, 500)
    enemy = unit(3, "cannon_truck", 1000, 500, owner=1, faction="raiders", moving=True)
    far = unit(4, "harvester", 9000, 9000, moving=True)
    w = FakeWorld(buggy, tank, enemy, far, hidden=(3,))

    def run(n, world=w):
        for _ in range(n):
            clock.t += 1 / 30
            sm.update_world(world, 0, 1 / 30)

    run(30)
    assert all(sm.loop_volume(n) == 0.0 for n in sound.LOOP_NAMES)   # nothing ordered yet
    assert not any(c.loops == -1 and c.get_busy() for c in chans)
    buggy.moving = tank.moving = True
    buggy.goal, tank.goal = (2000.0, 400.0), (2000.0, 500.0)
    enemy.goal = (5.0, 5.0)                            # hidden: not heard
    far.goal = (9500.0, 9500.0)                        # far away: not heard
    run(30)
    assert sm.loop_volume("loop_light") > 0.0
    assert sm.loop_volume("loop_heavy") > 0.0
    assert sm.loop_volume("loop_truck") == 0.0
    assert sm.loop_volume("loop_harvester") == 0.0
    looping = [c for c in chans if c.loops == -1 and c.get_busy()]
    assert len(looping) == 2                            # one channel per engine class
    lc = sm._loops["loop_light"].ch
    assert lc.vol[0] > lc.vol[1]                        # the buggy pans left
    # still driving, but the burst is over: silence
    run(int(30 * (sound.ROTOR_BURST + 1.5)))
    assert buggy.moving and sm.loop_volume("loop_light") == 0.0
    assert not any(c.loops == -1 and c.get_busy() for c in chans)
    # a group order: one channel for many trucks, level capped
    trucks = [unit(10 + i, "rocket_truck", 800 + i * 10, 450, moving=True) for i in range(12)]
    w2 = FakeWorld(*trucks)
    run(2, w2)
    for t in trucks:
        t.goal = (3000.0, 450.0)
    run(20, w2)
    assert sum(1 for c in chans if c.loops == -1 and c.get_busy()) == 1
    assert 0.0 < sm.loop_volume("loop_truck") <= sound._LOOP_GAIN["loop_truck"] + 1e-6
    sm.set_volume(0.0)
    run(60, w2)
    assert sm.loop_volume("loop_truck") == 0.0


def test_rotors_takeoff_and_work_sounds(mixer):
    sm, clock, _ = mixer
    heli = unit(1, "light_heli", 800, 450, landed=True, z=14.0)
    medic = unit(2, "medic", 820, 470, healing=True)
    eng = unit(3, "engineer", 840, 470, fix_state="repairing")
    dozer = unit(4, "bulldozer", 860, 470, order="build", build_id=99)
    w = FakeWorld(heli, medic, eng, dozer)
    for _ in range(10):
        clock.t += 1 / 30
        sm.update_world(w, 0, 1 / 30)
    names = [r[3] for r in starts(sm)]
    assert {"medic", "wrench", "construct"} <= set(names)
    assert "heli_takeoff" not in names and sm.loop_volume("rotor_light") == 0.0
    heli.landed, heli.z = False, 48.0
    for _ in range(30):
        clock.t += 1 / 30
        sm.update_world(w, 0, 1 / 30)
    names = [r[3] for r in starts(sm)]
    assert names.count("heli_takeoff") == 1
    assert sm.loop_volume("rotor_light") > 0.15
    # the work sounds repeat only now and then
    assert names.count("medic") <= 1 + int(clock.t / sound._MIN_GAP["medic"])


# ---------------------------------------------------------------------------
# order acknowledgements
# ---------------------------------------------------------------------------

def test_acknowledgements(mixer):
    sm, clock, _ = mixer
    sol = unit(1, "soldier", 800, 450)
    buggy = unit(2, "buggy", 820, 450)
    tank = unit(3, "heavy", 840, 450)
    foe = unit(4, "soldier", 900, 450, owner=1, faction="raiders")
    w = FakeWorld(sol, buggy, tank, foe)
    sel = set()

    def act(fn, wait=1.0):
        clock.t += wait
        before = sm.order_snapshot(w, sel, 0)
        fn()
        return sm.acknowledge(w, before, sel, 0)
    assert act(lambda: sel.update({1})) == "select"
    assert starts(sm)[-1][3] == "voice_coalition_select"
    assert act(lambda: setattr(sol, "goal", (5.0, 5.0))) == "move"
    assert starts(sm)[-1][3] == "voice_coalition_move"
    assert act(lambda: (setattr(sol, "order", "attack"), setattr(sol, "target_id", 4))) \
        == "attack"
    assert starts(sm)[-1][3] == "voice_coalition_attack"
    assert act(lambda: None) is None                     # nothing changed: silent
    # vehicles rev their engine (the heaviest one) when they set off
    sel.clear()
    sel.update({2, 3})
    sm.order_snapshot(w, sel, 0)
    before = sm.order_snapshot(w, sel, 0)
    clock.t += 1.0
    buggy.goal = tank.goal = (1.0, 1.0)
    assert sm.acknowledge(w, before, sel, 0) == "move"
    assert starts(sm)[-1][3] == "rev_heavy"
    # an enemy selection is not answered, and quick repeats are throttled
    n = len(starts(sm))
    sel.clear()
    assert act(lambda: sel.update({4})) is None
    sel.clear()
    assert act(lambda: sel.update({1})) == "select"
    assert act(lambda: setattr(sol, "goal", (9.0, 9.0)), wait=0.05) is None
    assert len(starts(sm)) == n + 1
    # a Raiders unit answers with the Raiders' radio
    rad = unit(5, "soldier", 800, 450, faction="raiders")
    w.entities[5] = rad
    sel.clear()
    assert act(lambda: sel.update({5})) == "select"
    assert starts(sm)[-1][3] == "voice_raiders_select"


def test_disabled_manager_is_inert(monkeypatch):
    monkeypatch.setattr(sound.pygame.mixer, "get_init", lambda: None)

    def boom(*a, **k):
        raise pygame.error("no audio device")
    monkeypatch.setattr(sound.pygame.mixer, "init", boom)
    sm = sound.SoundManager(0.7, background=True)
    assert not sm.enabled and not sm.ready
    w = FakeWorld(unit(1, "buggy", 0, 0, moving=True))
    assert sm.order_snapshot(w, {1}, 0) is None
    assert sm.acknowledge(w, None, {1}, 0) is None
    sm.update_world(w, 0, 0.1)
    sm.update()
    sm.stop_all()


def test_stop_all_leaves_other_channels_alone(mixer, sbank):
    sm, clock, chans = mixer
    foreign = chans[39]
    music = sm.sounds["click"]
    foreign.play(music, loops=-1)                      # e.g. the music's combat layer
    sm.play("cannon", 1.0, 800, 450)
    bug = unit(1, "buggy", 800, 450, moving=True)
    w = FakeWorld(bug)
    sm.update_world(w, 0, 1 / 30)
    bug.goal = (2000.0, 450.0)                         # sent somewhere: engine burst
    for _ in range(10):
        clock.t += 1 / 30
        sm.update_world(w, 0, 1 / 30)
    assert any(c.loops == -1 and c is not foreign and c.get_busy() for c in chans)
    sm.stop_all()
    assert foreign.get_busy() and foreign.snd is music
    assert sum(1 for c in chans if c.get_busy()) == 1
    assert sm.loop_volume("loop_light") == 0.0


# ---------------------------------------------------------------------------
# the game hooks
# ---------------------------------------------------------------------------

def test_game_scene_hooks(bank, sbank, tmp_path, monkeypatch):  # noqa: F811
    from wasteland.app import App, GameScene
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    a = App(["--quickstart", "coalition", "--seed", "11", "--map-size", "small", "--windowed"],
            settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    g = a.top
    assert isinstance(g, GameScene)
    sm = g.sound
    if sm is None:
        pytest.skip("mixer unavailable")
    assert sm.ready                                   # the shared bank: loaded at once
    sm.stop_all()
    clock = Clock()
    clock.t = 100.0
    sm._clock = clock                                 # game time for the throttles
    sm.trace = []
    buggy = own(g.world, "patrol_jeep")[0]
    g.input.select_ids([buggy.id])
    g.camera.center_on(buggy.x, buggy.y)
    a.step(1 / 60)
    p = screen_of(g, buggy)
    click(a, (p[0] + 160, p[1] + 90), button=3)       # move order
    names = [r[3] for r in sm.trace if r[0] == "start"]
    assert "rev_light" in names
    for _ in range(40):
        clock.t += 1 / 30
        a.step(1 / 30)
    assert sm.loop_volume("loop_light") > 0.0         # its engine runs while it drives
    # the pause menu silences the engines; they fade back in afterwards
    g.open_pause_menu()
    assert a.top is not g
    assert sm.loop_volume("loop_light") == 0.0
    a.pop()
    assert a.top is g
    for _ in range(10):
        clock.t += 1 / 30
        a.step(1 / 30)
    assert sm.loop_volume("loop_light") > 0.0
    # selecting the bulldozer by clicking it answers on the radio
    dozer = own(g.world, "bulldozer")[0]
    g.camera.center_on(dozer.x, dozer.y)
    a.step(1 / 60)
    click(a, screen_of(g, dozer))
    assert dozer.id in g.input.selection
    names = [r[3] for r in sm.trace if r[0] == "start"]
    assert "voice_coalition_select" in names
    a.go_main_menu()
    assert sm.loop_volume("loop_light") == 0.0
    pygame.event.clear()
