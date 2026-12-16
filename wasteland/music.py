"""Procedurally composed background music (dark ambient / industrial).

No audio file is shipped or downloaded: every piece is *composed* in this
module and synthesised at run time in pure Python (stdlib only - ``array``,
``wave``, ``itertools``, ``cmath``; no numpy) and played with the pygame-ce
mixer. The music is therefore original work of this project and shares its
licence (AGPL-3.0), like the synthesised sound effects of ``sound.py``.

Pieces
------
All pieces are seamless loops in D Phrygian (D Eb F G A Bb C) on a common
80 BPM grid (3 s bars), so they can be layered and crossfaded at any moment.

``menu`` (96 s, 32 bars)
    Title theme: a hollow drone, a tolling low bell, a slow chorale (Dm - Bb -
    Gm - Eb ... over a D pedal), a lonely detuned horn melody in two phrases
    and a low codetta, wind, distant metal and radio static.
``calm`` (144 s, 48 bars)
    Base building: a breathing drone bed, an eight-chord pad progression that
    rises and thins again (sections A - B - C), a sparse glass-bell motif with
    ping-pong echoes (call and answer, then a low reply), a distant machine
    heartbeat in the middle section, metal resonances and radio static.
``combat`` (72 s, 24 bars)
    A *layer* played on top of the (ducked) calm bed: industrial kick / metal
    clank / hi-hat pulse, an eighth-note bass ostinato (D - Eb - F - C), tremolo
    string clusters, brass "braam" swells with noise risers into them;
    grooves A, B and C with a fill every fourth bar.

Every voice is rendered into circular buffers (a tail running past the end
wraps to the start; filters, the echo and the reverb are primed with the end
of the loop), so the loop seams are sample-continuous. Sustained tones are
synthesised once as an exactly periodic chunk (``PERIOD_S``) and tiled.

Playback (:class:`MusicPlayer`)
-------------------------------
``menu`` and ``calm`` stream from their cached WAV files through
``pygame.mixer.music`` (no memory, no effect channel used). The ``combat``
layer is a looping ``Sound`` on ONE extra mixer channel that the player adds
above the effects' channels; calm <-> combat is a crossfade purely by volume
(the calm bed ducks to ``CALM_UNDER_COMBAT`` under the combat layer), so
nothing restarts and the change is never jarring. Menu <-> game changes fade
the stream out, switch it and fade the new one in. :class:`CombatMeter` turns
world events near the player into the calm / combat decision (hysteresis).

Generation and cache
--------------------
A daemon thread generates the pieces (the one needed now first) and paces
itself to a share of one CPU (:class:`Pacer`) so the frame rate holds. The
results are stored as 16-bit stereo WAV files plus a JSON manifest (version,
frames, CRC-32) in ``<user dir>/music_cache``; a missing, truncated, corrupt
or outdated file is simply generated again and files of older versions are
deleted. Without a mixer (``--no-sound``, no audio device) nothing is
generated and every method is a no-op.
"""
from __future__ import annotations

import bisect
import cmath
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
import wave
import zlib
from array import array
from itertools import accumulate, repeat
from operator import mul
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

#: bump when the composition or the synthesis changes (invalidates the cache)
MUSIC_VERSION = 1
#: synthesis / file sample rate (the mixer converts to its own rate)
RATE = 22050
BPM = 80
BEAT = 60.0 / BPM            # 0.75 s
BAR = 4 * BEAT               # 3 s
#: piece name -> loop length in seconds (whole bars)
PIECES: Dict[str, float] = {"menu": 32 * BAR, "calm": 48 * BAR, "combat": 24 * BAR}
#: pieces streamed through pygame.mixer.music; the others are layers
STREAMS = ("menu", "calm")
#: RMS level of each rendered piece (dBFS)
TARGET_RMS_DB = {"menu": -19.0, "calm": -19.5, "combat": -18.5}
#: peak ceiling of the soft limiter
CEILING = 0.94
#: length of the periodic chunks sustained tones are tiled from (divides every piece)
PERIOD_S = 8.0

Pace = Callable[[], None]


class GenerationCancelled(Exception):
    """Raised inside the generator when the player shuts down."""


class Pacer:
    """Checkpoint called by the generator between small units of work.

    Keeps the generator thread to about ``duty`` of one CPU (it sleeps after
    every ``slice_s`` seconds of work) so the main thread, which needs the
    GIL, keeps its frame rate; raises :class:`GenerationCancelled` once
    ``cancel`` is set. ``duty`` may be changed from another thread any time.
    """

    def __init__(self, duty: float = 1.0, cancel: Optional[threading.Event] = None,
                 slice_s: float = 0.010):
        self.duty = duty
        self.cancel = cancel
        self.slice_s = slice_s
        self.work = 0.0              # seconds of work measured between checkpoints
        self._t0 = time.perf_counter()

    def __call__(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise GenerationCancelled()
        worked = time.perf_counter() - self._t0
        if worked < self.slice_s:
            return
        self.work += worked
        duty = self.duty
        if duty < 1.0:
            time.sleep(worked * (1.0 / duty - 1.0) if duty > 0.0 else 0.05)
        self._t0 = time.perf_counter()


def _no_pace() -> None:
    pass


# ---------------------------------------------------------------------------
# DSP building blocks
#
# Short signals (notes, hits) are lists of floats; long buffers are
# array('f'). Every loop over a long buffer works in blocks of ``_CHUNK``
# samples and calls ``pace()`` between them.
# ---------------------------------------------------------------------------

Signal = List[float]
TABLE_BITS = 11
TABLE = 1 << TABLE_BITS
_MASK = TABLE - 1
_CHUNK = 16384
#: block length of control-rate envelopes in :func:`mix_tiled` (samples)
_ENV_BLOCK = 128


def zeros(n: int) -> array:
    return array("f", bytes(4 * n))


def midi_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def _table(amps: Sequence[float]) -> Signal:
    """One cycle (``TABLE`` samples) of the harmonics ``amps[h-1]``, peak 1."""
    out = [0.0] * TABLE
    for h, a in enumerate(amps, 1):
        if a:
            w = 2.0 * math.pi * h / TABLE
            out = [v + a * math.sin(w * i) for i, v in enumerate(out)]
    m = max(abs(v) for v in out) or 1.0
    return [v / m for v in out]


def _shape_amps(shape: str, n: int) -> List[float]:
    """Harmonic amplitudes of the stock timbres."""
    if shape == "saw":            # bright, all harmonics
        return [1.0 / h for h in range(1, n + 1)]
    if shape == "warm":           # darker saw
        return [1.0 / h ** 1.5 for h in range(1, n + 1)]
    if shape == "hollow":         # odd harmonics (clarinet / square-ish)
        return [(1.0 / h ** 1.3 if h % 2 else 0.08 / h) for h in range(1, n + 1)]
    if shape == "brass":          # strong 2nd - 5th harmonics
        base = [1.0, 0.85, 0.7, 0.55, 0.42, 0.3, 0.2, 0.13, 0.08, 0.05]
        return [base[h - 1] if h <= len(base) else 0.04 / h for h in range(1, n + 1)]
    return [1.0]                  # sine


_TABLES: Dict[Tuple[str, int], Signal] = {}
_PERIODIC: Dict[tuple, array] = {}


def table_for(shape: str, freq: float, rate: int) -> Signal:
    """Band-limited wavetable of ``shape`` for notes around ``freq`` Hz (only
    harmonics below ~0.45 * rate are kept, so nothing aliases)."""
    n = 1 if shape == "sine" else max(1, min(40, int(rate * 0.45 / max(20.0, freq))))
    key = (shape, n)
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = _table(_shape_amps(shape, n))
    return t


def periodic(shape: str, freq: float, rate: int, period_s: float = PERIOD_S) -> array:
    """A tone exactly periodic in ``period_s`` seconds (its frequency is
    rounded to a whole number of cycles, i.e. to 1/period_s Hz), so the chunk
    tiles seamlessly. Cached for the duration of a generation run."""
    period = int(round(period_s * rate))
    cycles = max(1, int(round(freq * period_s)))
    key = (shape, cycles, period, rate)
    c = _PERIODIC.get(key)
    if c is None:
        tbl = table_for(shape, cycles / period_s, rate)
        step = cycles * TABLE
        c = _PERIODIC[key] = array("f", [tbl[((i * step) // period) & _MASK]
                                         for i in range(period)])
    return c


def clear_caches() -> None:
    """Free the tone caches (after a generation run)."""
    _PERIODIC.clear()


def phasor_osc(table: Signal, incs: Sequence[float], phase: float = 0.0) -> Signal:
    """Oscillator with a per-sample phase increment (in table steps)."""
    ph = accumulate(incs, initial=phase)
    next(ph)
    return [table[int(p) & _MASK] for p in ph]


def damped_sine(freq: float, tau: float, n: int, rate: int, phase: float = 0.0) -> Signal:
    """sin(2 pi f t + phase) * exp(-t / tau) (no decay for tau <= 0), as a
    complex geometric series (runs at C speed)."""
    r = math.exp(-1.0 / (tau * rate)) if tau > 0 else 1.0
    w = r * cmath.exp(2j * math.pi * freq / rate)
    out: Signal = []
    z = cmath.exp(1j * phase)
    for a in range(0, n, _CHUNK):
        k = min(_CHUNK, n - a)
        seq = list(accumulate(repeat(w, k - 1), mul, initial=z))
        z = seq[-1] * w
        out.extend([c.imag for c in seq])
    return out


def decay(n: int, tau: float, rate: int) -> Signal:
    """exp(-t / tau) of ``n`` samples."""
    if n <= 0:
        return []
    r = math.exp(-1.0 / (max(1e-4, tau) * rate))
    return list(accumulate(repeat(r, n - 1), mul, initial=1.0))


def envelope(points: Sequence[Tuple[float, float]], n: int, rate: int) -> Signal:
    """Per-sample piecewise-linear envelope through ``(seconds, value)``
    points (constant before the first and after the last point)."""
    out: Signal = []
    pts = sorted(points)
    prev_i, prev_v = 0, pts[0][1]
    for t, v in pts:
        i = min(n, max(0, int(round(t * rate))))
        m = i - prev_i
        if m > 0:
            s = (v - prev_v) / m
            out.extend([prev_v + s * j for j in range(m)])
        prev_i, prev_v = i, v
        if i >= n:
            break
    if len(out) < n:
        out.extend([prev_v] * (n - len(out)))
    return out[:n]


class Curve:
    """Piecewise-linear control curve, evaluated at control rate."""

    def __init__(self, points: Sequence[Tuple[float, float]]):
        pts = sorted(points)
        self.t = [p[0] for p in pts]
        self.v = [p[1] for p in pts]

    def __call__(self, t: float) -> float:
        i = bisect.bisect_right(self.t, t)
        if i <= 0:
            return self.v[0]
        if i >= len(self.t):
            return self.v[-1]
        t0, t1 = self.t[i - 1], self.t[i]
        f = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return self.v[i - 1] + (self.v[i] - self.v[i - 1]) * f


def times(a: Sequence[float], b: Sequence[float]) -> Signal:
    return [x * y for x, y in zip(a, b)]


def lp_k(fc: float, rate: int) -> float:
    """One-pole low-pass coefficient for the cutoff ``fc`` Hz."""
    return 1.0 - math.exp(-2.0 * math.pi * min(fc, rate * 0.49) / rate)


def lowpass(x: Sequence[float], k: float, state: float = 0.0, pace: Pace = _no_pace) -> Signal:
    """One-pole low-pass, ``k`` from :func:`lp_k`."""
    out: Signal = []
    y = state
    for a in range(0, len(x), _CHUNK):
        blk = []
        ap = blk.append
        for v in x[a:a + _CHUNK]:
            y += (v - y) * k
            ap(y)
        out.extend(blk)
        pace()
    return out


def lowpass_circ(x: Sequence[float], k: float, pace: Pace = _no_pace) -> Signal:
    """Low-pass of a LOOPING signal: the filter starts in the state it has at
    the end of the loop (no click at the seam)."""
    warm = x[-min(len(x), int(12 / max(k, 1e-4))):]
    y = 0.0
    for v in warm:
        y += (v - y) * k
    return lowpass(x, k, y, pace)


def lowpass_sweep(x: Sequence[float], cutoff: Callable[[int], float], rate: int,
                  state: float = 0.0, block: int = 64, pace: Pace = _no_pace) -> Signal:
    """One-pole low-pass whose cutoff ``cutoff(sample_index)`` (Hz) is read
    every ``block`` samples."""
    out: Signal = []
    y = state
    for a in range(0, len(x), block):
        k = lp_k(cutoff(a), rate)
        blk = []
        ap = blk.append
        for v in x[a:a + block]:
            y += (v - y) * k
            ap(y)
        out.extend(blk)
        if a % _CHUNK < block:
            pace()
    return out


def highpass(x: Sequence[float], k: float, pace: Pace = _no_pace) -> Signal:
    lo = lowpass(x, k, x[0] if len(x) else 0.0, pace)
    return [a - b for a, b in zip(x, lo)]


def noise(rng: random.Random, n: int) -> Signal:
    r = rng.random
    return [r() * 2.0 - 1.0 for _ in range(n)]


def soft_sat(x: Sequence[float], drive: float) -> Signal:
    """tanh saturation, unity gain for small signals."""
    th = math.tanh
    g = 1.0 / drive
    return [th(v * drive) * g for v in x]


def fade_edges(x: Signal, rate: int, attack: float = 0.004, release: float = 0.03) -> Signal:
    """Short linear fades at both ends (no clicks)."""
    n = len(x)
    a = min(n, int(attack * rate))
    for i in range(a):
        x[i] *= i / a
    r = min(n, int(release * rate))
    for i in range(r):
        x[n - 1 - i] *= i / r
    return x


def mix_into(dst: array, src: Sequence[float], start: int, g: float,
             pace: Pace = _no_pace) -> None:
    """``dst[start + i] += g * src[i]`` on the LOOPING buffer ``dst``
    (whatever runs past the end wraps to the beginning)."""
    n, m = len(dst), len(src)
    if g == 0.0 or m == 0 or n == 0:
        return
    start %= n
    pos = 0
    while pos < m:
        a = (start + pos) % n
        k = min(m - pos, n - a, _CHUNK)
        dst[a:a + k] = array("f", [x + g * y for x, y in zip(dst[a:a + k], src[pos:pos + k])])
        pos += k
        pace()


def mix_tiled(dst: array, chunk: Sequence[float], start: int, length: int, curve: Curve,
              rate: int, gain: float = 1.0, offset: int = 0, pace: Pace = _no_pace) -> None:
    """Add ``length`` samples of the periodic ``chunk`` (tiled, starting
    ``offset`` samples into it) times the slow envelope ``curve`` (seconds
    relative to ``start``, read every ``_ENV_BLOCK`` samples) into the looping
    buffer ``dst`` from ``start`` on. For envelopes slower than ~0.3 s."""
    n, m = len(dst), len(chunk)
    i = 0
    while i < length:
        k = min(_ENV_BLOCK, length - i)
        g = gain * curve((i + k * 0.5) / rate)
        s0 = (offset + i) % m
        src = chunk[s0:s0 + k]
        if len(src) < k:
            src = src + chunk[:k - len(src)]
        if g != 0.0:
            a = (start + i) % n
            if a + k <= n:
                dst[a:a + k] = array("f", [x + g * y for x, y in zip(dst[a:a + k], src)])
            else:
                j = n - a
                dst[a:] = array("f", [x + g * y for x, y in zip(dst[a:], src[:j])])
                dst[:k - j] = array("f", [x + g * y for x, y in zip(dst[:k - j], src[j:])])
        i += k
        if i % _CHUNK < k:
            pace()


def comb_into(x: array, d: int, g: float, pace: Pace = _no_pace) -> array:
    """Feedback comb ``y[n] = x[n] + g * y[n - d]``, a block of ``d`` at a time."""
    n = len(x)
    y = array("f", x[:d])
    a = d
    while a < n:
        y.extend([u + g * v for u, v in zip(x[a:a + d], y[a - d:a])])
        a += d
        if a % _CHUNK < d:
            pace()
    return y


def allpass(x: array, d: int, g: float, pace: Pace = _no_pace) -> array:
    """Schroeder all-pass ``y[n] = -g x[n] + x[n-d] + g y[n-d]`` (block-wise)."""
    n = len(x)
    y = array("f", [-g * v for v in x[:d]])
    a = d
    while a < n:
        y.extend([xd + g * (yd - u) for u, xd, yd in zip(x[a:a + d], x[a - d:a], y[a - d:a])])
        a += d
        if a % _CHUNK < d:
            pace()
    return y


def reverb(send: array, rate: int, rt60: float, damp_hz: float,
           pace: Pace = _no_pace) -> Tuple[array, array]:
    """Stereo Schroeder reverb (wet only) of the LOOPING mono ``send``.

    Runs at half the sample rate (the tail is dark anyway): five parallel
    combs with mutually prime delays, then two all-passes per side with
    different delays for a wide, decorrelated image. The input is primed with
    the end of the loop so the tail of the last bars rings into the first.
    """
    n = len(send)
    half = array("f", [(a + b) * 0.5 for a, b in zip(send[0::2], send[1::2])])
    if n % 2:
        half.append(send[-1])
    r2 = rate / 2.0
    warm = min(len(half), int(rt60 * 1.2 * r2))
    x = array("f", lowpass(half[-warm:] + half, lp_k(damp_hz, int(r2)), 0.0, pace))
    del half
    acc = None
    for ms in (50.3, 56.9, 61.7, 68.3, 77.9):
        d = max(1, int(ms * 0.001 * r2))
        g = 10.0 ** (-3.0 * (d / r2) / rt60)
        c = comb_into(x, d, g, pace)
        if acc is None:
            acc = c
        else:
            for a in range(0, len(acc), _CHUNK):
                acc[a:a + _CHUNK] = array("f", [u + v for u, v in
                                                zip(acc[a:a + _CHUNK], c[a:a + _CHUNK])])
                pace()
    del x
    sides = []
    for d1, d2 in ((5.3, 1.7), (6.1, 2.3)):
        s = allpass(acc, max(1, int(d1 * 0.001 * r2)), 0.6, pace)
        s = allpass(s, max(1, int(d2 * 0.001 * r2)), 0.55, pace)[warm:]
        # back to the full rate: even samples copy, odd samples interpolate (circular)
        up = zeros(2 * len(s))
        up[0::2] = s
        nxt = s[1:] + s[:1]
        up[1::2] = array("f", [(a + b) * 0.5 for a, b in zip(s, nxt)])
        sides.append(up[:n] if len(up) >= n else up + zeros(n - len(up)))
        pace()
    return sides[0], sides[1]


def pan_gains(pan: float) -> Tuple[float, float]:
    """Constant-power pan (-1 left .. 1 right), unity on each side at centre."""
    a = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
    return math.cos(a) * math.sqrt(2.0), math.sin(a) * math.sqrt(2.0)


# ---------------------------------------------------------------------------
# composer: looping stereo buffers + instruments
# ---------------------------------------------------------------------------

class Composer:
    """Render buffers of one looping piece plus its instruments.

    ``L`` / ``R`` hold the dry mix, ``send`` (mono) feeds the reverb and
    ``echo`` (mono) the ping-pong delay. Every addition wraps around the end.
    """

    def __init__(self, seconds: float, rate: int = RATE, seed: int = 1, pace: Pace = _no_pace):
        self.rate = rate
        self.seconds = seconds
        self.n = int(round(seconds * rate))
        self.L, self.R = zeros(self.n), zeros(self.n)
        self.send, self.echo = zeros(self.n), zeros(self.n)
        self.rng = random.Random(seed)
        self.pace = pace
        self._cache: Dict[tuple, Signal] = {}

    def s(self, sec: float) -> int:
        return int(round(sec * self.rate))

    # -- placement ------------------------------------------------------
    def add(self, sig: Sequence[float], at: float, gain: float = 1.0, pan: float = 0.0,
            send: float = 0.0, echo: float = 0.0) -> None:
        """Mix the mono ``sig`` in from ``at`` seconds on."""
        start = self.s(at)
        gl, gr = pan_gains(pan)
        mix_into(self.L, sig, start, gain * gl, self.pace)
        mix_into(self.R, sig, start, gain * gr, self.pace)
        mix_into(self.send, sig, start, gain * send, self.pace)
        mix_into(self.echo, sig, start, gain * echo, self.pace)

    def add2(self, left: Sequence[float], right: Sequence[float], at: float,
             gain: float = 1.0, send: float = 0.0) -> None:
        """Mix a stereo pair in from ``at`` seconds on."""
        start = self.s(at)
        mix_into(self.L, left, start, gain, self.pace)
        mix_into(self.R, right, start, gain, self.pace)
        mix_into(self.send, left, start, gain * send * 0.5, self.pace)
        mix_into(self.send, right, start, gain * send * 0.5, self.pace)

    def add_tiled(self, left: Sequence[float], right: Sequence[float], at: float, dur: float,
                  curve: Curve, gain: float = 1.0, send: float = 0.0) -> None:
        """Mix ``dur`` seconds of a periodic stereo chunk with a slow envelope."""
        start, length = self.s(at), self.s(dur)
        off = start % len(left)
        for buf, sig, g in ((self.L, left, gain), (self.R, right, gain),
                            (self.send, left, gain * send * 0.5),
                            (self.send, right, gain * send * 0.5)):
            if g:
                mix_tiled(buf, sig, start, length, curve, self.rate, g, off, self.pace)

    # -- sustained material (periodic chunks) -----------------------------
    def chord_chunk(self, notes: Sequence[Tuple[float, float, float]], shape: str,
                    cutoff: float) -> Tuple[array, array]:
        """A stereo ``PERIOD_S`` chunk of detuned sustained voices
        ``(freq, amp, pan)``, low-passed (circularly) at ``cutoff`` Hz."""
        p = int(round(PERIOD_S * self.rate))
        left, right = [0.0] * p, [0.0] * p
        for freq, amp, pan in notes:
            gl, gr = pan_gains(pan)
            v = periodic(shape, freq, self.rate)
            # a random phase per voice (rotate the chunk)
            o = self.rng.randrange(p)
            v = v[o:] + v[:o]
            al, ar = amp * gl, amp * gr
            left = [a + al * b for a, b in zip(left, v)]
            right = [a + ar * b for a, b in zip(right, v)]
            self.pace()
        k = lp_k(cutoff, self.rate)
        return (array("f", lowpass_circ(left, k, self.pace)),
                array("f", lowpass_circ(right, k, self.pace)))

    # -- instruments (short signals, cached) --------------------------------
    def bell(self, freq: float, dur: float, partials: Sequence[Tuple[float, float, float]],
             strike: float = 0.0) -> Signal:
        """Additive bell / metal: ``partials`` = (ratio, amp, decay seconds)."""
        key = ("bell", round(freq, 3), dur, tuple(partials), strike)
        sig = self._cache.get(key)
        if sig is not None:
            return sig
        rate = self.rate
        n = self.s(dur)
        out = [0.0] * n
        for ratio, amp, tau in partials:
            f = freq * ratio
            if f < rate * 0.45:
                p = damped_sine(f, tau, n, rate, self.rng.random() * 6.283)
                out = [a + amp * b for a, b in zip(out, p)]
                self.pace()
        if strike > 0.0:
            m = min(n, self.s(0.012))
            click = times(lowpass(noise(self.rng, m), 0.5), decay(m, 0.003, rate))
            for i in range(m):
                out[i] += click[i] * strike
        sig = self._cache[key] = fade_edges(out, rate, 0.003, 0.08)
        return sig

    def glass(self, freq: float) -> Signal:
        """Glassy struck tone for the calm motif."""
        return self.bell(freq, 4.5, ((1.0, 1.0, 1.7), (2.0, 0.3, 0.9), (3.01, 0.14, 0.5),
                                     (4.2, 0.07, 0.3), (0.5, 0.12, 2.2)), strike=0.05)

    def toll(self, freq: float) -> Signal:
        """Low church-like bell (hum, prime, minor tierce, quint, nominal ...)."""
        return self.bell(freq, 7.0, ((0.5, 0.5, 4.5), (0.503, 0.3, 4.0), (1.0, 0.8, 2.6),
                                     (1.19, 0.5, 2.0), (1.5, 0.3, 1.5), (2.0, 0.45, 1.2),
                                     (2.52, 0.22, 0.8), (3.0, 0.15, 0.6), (4.07, 0.08, 0.35)),
                         strike=0.25)

    def metal(self, base: float) -> Signal:
        """Distant struck metal (pipe / sheet) with inharmonic partials."""
        u = self.rng.uniform
        parts = tuple((r * u(0.98, 1.02), a, t) for r, a, t in
                      ((1.0, 1.0, 1.4), (1.47, 0.7, 1.1), (2.09, 0.55, 0.8), (2.56, 0.4, 0.7),
                       (3.17, 0.3, 0.5), (4.33, 0.2, 0.35), (5.9, 0.12, 0.25)))
        return self.bell(base, 3.5, parts, strike=0.6)

    def kick(self, drive: float = 2.2) -> Signal:
        """Industrial kick: sine falling 110 -> 42 Hz, a click, saturated."""
        key = ("kick", drive)
        if key not in self._cache:
            rate = self.rate
            n = self.s(0.5)
            out = []
            ph = 0.0
            for i in range(n):
                t = i / rate
                ph += 2.0 * math.pi * (42.0 + 68.0 * math.exp(-t / 0.035)) / rate
                out.append(math.sin(ph) * math.exp(-t / 0.18))
            click = highpass(noise(random.Random(7), self.s(0.006)), lp_k(1500, rate))
            for i, v in enumerate(click):
                out[i] += v * 0.6 * (1 - i / len(click))
            self._cache[key] = fade_edges(soft_sat(out, drive), rate, 0.0005, 0.05)
        return self._cache[key]

    def clank(self, variant: int) -> Signal:
        """Industrial backbeat: noise crack + ringing metal + low thud."""
        key = ("clank", variant)
        if key not in self._cache:
            rng = random.Random(4000 + variant)
            rate = self.rate
            n = self.s(0.6)
            crack = highpass(lowpass(noise(rng, n), lp_k(5200, rate)), lp_k(800, rate))
            crack = times(crack, decay(n, 0.06, rate))
            base = rng.uniform(330, 470)
            ring = [0.0] * n
            for ratio, amp, tau in ((1.0, 0.5, 0.22), (1.58, 0.4, 0.17), (2.31, 0.3, 0.13),
                                    (3.05, 0.22, 0.09), (4.4, 0.15, 0.06)):
                p = damped_sine(base * ratio * rng.uniform(0.98, 1.02), tau, n, rate,
                                rng.random() * 6.0)
                ring = [a + amp * b for a, b in zip(ring, p)]
            thud = damped_sine(rng.uniform(120, 150), 0.07, n, rate)
            out = [a + 0.5 * b + 0.6 * c for a, b, c in zip(crack, ring, thud)]
            self._cache[key] = fade_edges(soft_sat(out, 1.8), rate, 0.0005, 0.05)
        return self._cache[key]

    def hat(self, open_: bool, variant: int) -> Signal:
        key = ("hat", open_, variant)
        if key not in self._cache:
            rng = random.Random(5000 + variant * 2 + open_)
            n = self.s(0.3 if open_ else 0.08)
            out = highpass(noise(rng, n), lp_k(6000, self.rate))
            out = times(out, decay(n, 0.08 if open_ else 0.016, self.rate))
            self._cache[key] = fade_edges(out, self.rate, 0.0005, 0.01)
        return self._cache[key]

    def bass(self, midi: int, dur: float, accent: float) -> Signal:
        """Plucked, filtered saw bass with a sub octave."""
        key = ("bass", midi, round(dur, 3), round(accent, 2))
        if key not in self._cache:
            rate = self.rate
            f = midi_hz(midi)
            n = self.s(dur)
            saw = phasor_osc(table_for("saw", f, rate), repeat(f * TABLE / rate, n))
            env_cut = decay(n, 0.09, rate)
            top = 900.0 + 1700.0 * accent
            sig = lowpass_sweep(saw, lambda i: 200.0 + top * env_cut[i], rate)
            sub = damped_sine(f * 0.5, 0.0, n, rate)
            env = envelope([(0.0, 0.0), (0.004, 1.0), (dur * 0.5, 0.75), (dur - 0.03, 0.6),
                            (dur, 0.0)], n, rate)
            out = [(a + 0.5 * b) * e for a, b, e in zip(sig, sub, env)]
            self._cache[key] = soft_sat(out, 1.6)
        return self._cache[key]

    def horn(self, midi: int, dur: float) -> Tuple[Signal, Signal]:
        """Lonely, slightly detuned horn (two voices, L / R), swelling, with a
        delayed vibrato."""
        rate = self.rate
        f = midi_hz(midi)
        rel = 0.9
        n = self.s(dur + rel)
        tbl = table_for("brass", f, rate)
        lfo = damped_sine(4.6, 0.0, n, rate)
        vib = envelope([(0.0, 0.0), (0.6, 0.0), (1.6, 0.006)], n, rate)
        env = envelope([(0.0, 0.0), (0.35, 0.8), (0.8, 1.0), (dur, 0.9), (dur + rel, 0.0)], n,
                       rate)
        outs = []
        for det in (-0.12, 0.12):
            base = (f + det) * TABLE / rate
            incs = [base * (1.0 + l * v) for l, v in zip(lfo, vib)]
            sig = phasor_osc(tbl, incs, self.rng.random() * TABLE)
            # darker at the start, opening as the note swells
            sig = lowpass_sweep(sig, lambda i: 600.0 + 1700.0 * env[i], rate, 0.0, 64, self.pace)
            outs.append(times(sig, env))
        return outs[0], outs[1]

    def static(self, dur: float, seed: int) -> Signal:
        """Radio static: band-passed hiss fading in and out like a far
        station, crackles and a faint drifting carrier whistle."""
        rate = self.rate
        rng = random.Random(seed)
        n = self.s(dur)
        hiss = highpass(lowpass(noise(rng, n), lp_k(3800, rate)), lp_k(900, rate))
        pts = [(0.0, 0.0)]
        t = 0.0
        while t < dur:
            t += rng.uniform(0.05, 0.35)
            pts.append((min(dur, t), rng.uniform(0.15, 1.0)))
        pts.append((dur, 0.0))
        flutter = envelope(pts, n, rate)
        out = times(hiss, flutter)
        for _ in range(int(dur * 14)):
            i = rng.randrange(n)
            amp = rng.uniform(0.4, 1.4) * rng.choice((-1, 1))
            for j in range(min(40, n - i)):
                out[i + j] += amp * math.exp(-j / 6.0) * (1 if j % 2 == 0 else -0.6)
        f0, f1 = rng.uniform(900, 1300), rng.uniform(1300, 1900)
        incs = [(f0 + (f1 - f0) * i / n) * TABLE / rate for i in range(n)]
        whistle = phasor_osc(table_for("sine", f0, rate), incs)
        fade = envelope([(0.0, 0.0), (0.15, 1.0), (dur - 0.3, 1.0), (dur, 0.0)], n, rate)
        return [(a + 0.05 * b * c) * e for a, b, c, e in zip(out, whistle, flutter, fade)]

    def riser(self, dur: float, seed: int) -> Signal:
        """Noise swell with a rising filter, cut off on the downbeat."""
        rate = self.rate
        n = self.s(dur)
        x = noise(random.Random(seed), n)
        y = lowpass_sweep(x, lambda i: 200.0 + 4800.0 * (i / n) ** 2.2, rate, 0.0, 64, self.pace)
        out = [v * (i / n) ** 2.4 for i, v in enumerate(y)]
        return fade_edges(out, rate, 0.01, 0.02)

    # -- beds -----------------------------------------------------------
    def drone(self, shape: str, curve: Curve, gain: float, fifth: float = 0.5) -> None:
        """Whole-piece drone: sub D1, detuned D2, A2 and D3, breathing with
        ``curve``."""
        f = midi_hz
        voices = [(f(D1), 0.55, 0.0),
                  (f(D2) - 0.125, 0.4, -0.7), (f(D2) + 0.125, 0.4, 0.7),
                  (f(D2 + 7) - 0.25, 0.22 * fifth, 0.5), (f(D2 + 7) + 0.25, 0.22 * fifth, -0.5),
                  (f(D3) - 0.375, 0.16, -0.3), (f(D3) + 0.25, 0.16, 0.3)]
        left, right = self.chord_chunk(voices, shape, 520.0)
        self.add_tiled(left, right, 0.0, self.seconds, curve, gain)

    def rumble(self, gain: float, seed: int) -> None:
        """Very low filtered noise: the ground humming (tiled ``PERIOD_S`` chunk)."""
        rng = random.Random(seed)
        p = int(round(PERIOD_S * self.rate))
        x = lowpass_circ(noise(rng, p), lp_k(80, self.rate), self.pace)
        x = lowpass_circ(x, lp_k(110, self.rate), self.pace)
        m = max(abs(v) for v in x) or 1.0
        x = array("f", [v / m for v in x])
        self.add_tiled(x, x, 0.0, self.seconds, Curve([(0, 1.0)]), gain)

    def wind(self, level: Curve, seed: int) -> None:
        """Stereo wind: a dark and a brighter noise band whose balance follows
        random gusts (independent noise per side)."""
        rate, sec = self.rate, self.seconds
        rng = random.Random(seed)
        p = int(round(PERIOD_S * rate))
        bands = []
        for fc in (180.0, 650.0):
            pair = []
            for _side in range(2):
                x = lowpass_circ(noise(rng, p), lp_k(fc, rate), self.pace)
                x = lowpass_circ(x, lp_k(fc * 1.4, rate), self.pace)
                rms = math.sqrt(sum(v * v for v in x) / p) or 1.0
                pair.append(array("f", [v / rms for v in x]))
            bands.append(pair)
        # gusts: random walk of the bright share, back to its start at the loop end
        pts = [(0.0, 0.3)]
        t = 0.0
        while t < sec - 6.0:
            t += rng.uniform(2.5, 6.0)
            pts.append((t, rng.uniform(0.05, 0.9)))
        pts.append((sec, 0.3))
        gust = Curve(pts)
        dark = Curve([(t, level(t) * (1.0 - 0.6 * gust(t))) for t in _grid(sec, 0.5)])
        bright = Curve([(t, level(t) * gust(t) * 0.8) for t in _grid(sec, 0.5)])
        self.add_tiled(bands[0][0], bands[0][1], 0.0, sec, dark, 1.0)
        self.add_tiled(bands[1][0], bands[1][1], 0.0, sec, bright, 1.0)

    def pads(self, chords: Sequence[Sequence[int]], chord_len: float, gains: Sequence[float],
             cutoffs: Sequence[float], shape: str, attack: float, release: float,
             gain: float, send: float) -> None:
        """A chord progression of detuned pads; chord ``i`` starts at
        ``i * chord_len`` and fades into the next one (``release`` overlap)."""
        for i, chord in enumerate(chords):
            notes = []
            for j, m in enumerate(chord):
                amp = 1.0 if j == 0 else 0.8 if j < len(chord) - 1 else 0.6
                d = 0.125 * (1 + (i + j) % 2)
                spread = -0.75 + 1.5 * j / max(1, len(chord) - 1)
                notes.append((midi_hz(m) - d, amp, spread))
                notes.append((midi_hz(m) + d, amp, -spread * 0.6))
            left, right = self.chord_chunk(notes, shape, cutoffs[i])
            hold = chord_len - attack * 0.5
            curve = Curve([(0.0, 0.0), (attack, 1.0), (hold + attack * 0.5, 1.0),
                           (hold + attack * 0.5 + release, 0.0)])
            self.add_tiled(left, right, i * chord_len - attack * 0.5,
                           chord_len + release, curve, gain * gains[i] / len(chord), send)

    # -- master ---------------------------------------------------------
    def apply_echo(self, delay_s: float, feedback: float, gain: float,
                   damp_hz: float = 2400.0) -> None:
        """Ping-pong echo of the ``echo`` bus into the mix and the reverb send
        (odd repeats right, even repeats left)."""
        n = self.n
        d = self.s(delay_s)
        fb2 = feedback * feedback
        repeats = math.log(0.002) / math.log(max(1e-3, fb2)) + 1
        warm = min(n, int(2 * d * repeats))
        x = self.echo[-warm:] + self.echo if warm else self.echo
        c = comb_into(x, 2 * d, fb2, self.pace)[warm:]
        c = lowpass_circ(c, lp_k(damp_hz, self.rate), self.pace)
        c = array("f", c)
        for buf, shift, g in ((self.R, d, feedback * gain), (self.L, 2 * d, fb2 * gain),
                              (self.send, d, feedback * gain * 0.5),
                              (self.send, 2 * d, fb2 * gain * 0.5)):
            mix_into(buf, c, shift, g, self.pace)
        self.echo = zeros(0)

    def apply_reverb(self, rt60: float, wet: float, damp_hz: float) -> None:
        wl, wr = reverb(self.send, self.rate, rt60, damp_hz, self.pace)
        self.send = zeros(0)
        mix_into(self.L, wl, 0, wet, self.pace)
        mix_into(self.R, wr, 0, wet, self.pace)

    def master(self, rms_db: float) -> Tuple[array, dict]:
        """Remove DC, normalise to ``rms_db`` and soft-limit the peaks to
        ``CEILING``. Returns interleaved 16-bit stereo PCM and statistics."""
        n = self.n
        bufs = (self.L, self.R)
        ss = 0.0
        means = []
        for buf in bufs:
            mean = sum(buf) / max(1, n)
            means.append(mean)
            ss += sum(v * v for v in buf) - n * mean * mean
            self.pace()
        rms = math.sqrt(max(0.0, ss) / max(1, 2 * n))
        g = (10.0 ** (rms_db / 20.0)) / rms if rms > 1e-9 else 1.0
        knee = CEILING * 0.8
        span = CEILING - knee
        th = math.tanh
        full = 32767.0
        limited = 0
        peak = 0.0
        pcm = array("h", bytes(4 * n))
        for ch, (buf, mean) in enumerate(zip(bufs, means)):
            out = array("h")
            for a in range(0, n, _CHUNK):
                blk = [(v - mean) * g for v in buf[a:a + _CHUNK]]
                hi, lo = max(blk), min(blk)
                if hi > knee or lo < -knee:
                    for i, v in enumerate(blk):
                        av = abs(v)
                        if av > knee:
                            limited += 1
                            y = knee + span * th((av - knee) / span)
                            blk[i] = y if v > 0 else -y
                    hi, lo = max(blk), min(blk)
                peak = max(peak, hi, -lo)
                out.extend([int(v * full) for v in blk])
                self.pace()
            pcm[ch::2] = out
        stats = {"gain": g, "limited": limited / max(1, 2 * n), "peak": peak, "rms_db": rms_db}
        return pcm, stats


def _grid(sec: float, step: float) -> List[float]:
    return [i * step for i in range(int(sec / step) + 1)]


# ---------------------------------------------------------------------------
# the pieces
# ---------------------------------------------------------------------------

D1, D2, D3 = 26, 38, 50          # MIDI note numbers of the pedal


def compose_menu(rate: int = RATE, pace: Pace = _no_pace) -> Tuple[array, dict]:
    """Title theme (96 s): drone, bell toll, chorale, horn melody, wind, static."""
    sec = PIECES["menu"]
    c = Composer(sec, rate, seed=1101, pace=pace)
    # 0-24 intro (drone, tolls, wind) | 24-72 the theme | 72-96 codetta, tolls
    c.drone("hollow", Curve([(0, 0.75), (12, 0.9), (24, 1.0), (48, 0.85), (72, 1.0), (90, 0.8),
                             (sec, 0.75)]), 0.3)
    c.rumble(0.05, 11)
    chords = [(50, 53, 57), (50, 53, 58), (50, 55, 58), (51, 55, 58),
              (50, 53, 57), (48, 51, 55), (50, 53, 58), (50, 55, 57)]
    c.pads([[m + 12 * (j > 0) for j, m in enumerate(ch)] for ch in chords], 12.0,
           [0.45, 0.55, 0.85, 0.95, 1.0, 0.95, 0.7, 0.5],
           [900, 1000, 1500, 1700, 1800, 1600, 1200, 900], "warm", 4.0, 6.0, 0.55, 0.5)
    for k, t in enumerate((0.0, 6.0, 12.0, 18.0, 78.0, 84.0, 90.0)):
        c.add(c.toll(midi_hz(D3)), t, 0.32 if k in (0, 4) else 0.24, -0.25, send=0.8)
    p1 = [(62, 0.0, 2.25), (65, 2.25, 0.75), (67, 3.0, 1.5), (69, 4.5, 4.5), (70, 9.0, 1.5),
          (69, 10.5, 1.5), (67, 12.0, 1.5), (65, 13.5, 1.5), (63, 15.0, 3.0), (62, 18.0, 4.5)]
    p2 = [(69, 0.0, 2.25), (70, 2.25, 0.75), (69, 3.0, 1.5), (67, 4.5, 3.0), (65, 7.5, 1.5),
          (67, 9.0, 0.75), (65, 9.75, 0.75), (63, 10.5, 3.0), (62, 13.5, 1.5), (60, 15.0, 1.5),
          (62, 16.5, 5.5)]
    coda = [(57, 0.0, 3.0), (58, 3.0, 1.5), (57, 4.5, 5.0)]
    for phrase, t0, g in ((p1, 24.0, 0.2), (p2, 48.0, 0.22), (coda, 72.0, 0.16)):
        for i, (m, t, d) in enumerate(phrase):
            left, right = c.horn(m, d * 0.97)
            vel = g * c.rng.uniform(0.9, 1.1) * (1.1 if i == 0 else 1.0)
            c.add2(left, right, t0 + t, vel, send=0.6)
    for t in (3.0, 40.0, 69.0, 87.0):
        c.add(c.metal(c.rng.uniform(170, 260)), t, 0.035, c.rng.uniform(-0.8, 0.8), send=1.6)
    c.wind(Curve([(0, 0.07), (20, 0.06), (30, 0.03), (66, 0.035), (78, 0.07), (sec, 0.07)]), 12)
    for t, d, p in ((5.0, 2.6, -0.6), (19.0, 1.8, 0.7), (75.0, 3.0, 0.5), (91.0, 1.6, -0.4)):
        c.add(c.static(d, int(t * 10)), t, 0.03, p, send=0.4)
    c.apply_reverb(rt60=5.5, wet=0.6, damp_hz=2400)
    return c.master(TARGET_RMS_DB["menu"])


def compose_calm(rate: int = RATE, pace: Pace = _no_pace) -> Tuple[array, dict]:
    """Base-building mood (144 s): drone bed, pad progression, glass motif,
    distant machine heartbeat, metal and static."""
    sec = PIECES["calm"]
    c = Composer(sec, rate, seed=2202, pace=pace)
    # A 0-48 sparse | B 48-96 fuller, heartbeat | C 96-144 thinning, metal, static
    c.drone("warm", Curve([(0, 0.8), (24, 0.95), (48, 1.0), (72, 0.9), (96, 1.0), (120, 0.85),
                           (sec, 0.8)]), 0.3)
    c.rumble(0.05, 21)
    chords = [(50, 53, 57, 62), (50, 53, 58, 62), (50, 55, 58, 62), (51, 55, 58, 63),
              (50, 53, 57, 60), (48, 51, 55, 62), (50, 53, 58, 65), (50, 55, 57, 62)]
    c.pads(chords, 18.0, [0.55, 0.6, 0.85, 0.95, 1.0, 0.9, 0.7, 0.55],
           [800, 1000, 1500, 1800, 1900, 1500, 1100, 850], "warm", 6.0, 7.0, 0.6, 0.45)
    phrases = {
        "a": [(69, 0), (70, 2), (69, 3), (65, 4), (62, 8)],
        "a2": [(69, 0), (70, 2), (72, 3), (70, 4), (69, 6)],
        "b": [(62, 0), (65, 1.5), (67, 3), (69, 4), (67, 6), (65, 7)],
        "c": [(74, 0), (72, 1), (70, 2), (69, 4), (65, 6)],
        "d": [(57, 0), (58, 1), (57, 2), (53, 4), (50, 6)],
        "e": [(69, 0), (65, 2), (62, 4)],
    }
    plan = [(9.0, "a", 0.9), (30.0, "a2", 0.8), (51.0, "b", 1.0), (63.0, "c", 0.9),
            (75.0, "b", 0.85), (87.0, "a2", 0.9), (105.0, "d", 0.85), (123.0, "e", 0.7)]
    for t0, key, g in plan:
        for i, (m, beat) in enumerate(phrases[key]):
            vel = g * c.rng.uniform(0.75, 1.0) * (1.1 if i == 0 else 1.0)
            c.add(c.glass(midi_hz(m)), t0 + beat * BEAT + c.rng.uniform(-0.02, 0.02), 0.13 * vel,
                  c.rng.uniform(-0.35, 0.35), send=0.5, echo=0.55)
    # a distant machine heartbeat in section B: "thump-thump" every half bar
    beat = lowpass(c.kick(1.4), lp_k(240, rate))
    for k in range(int(45.0 / (BAR / 2))):
        t = 51.0 + k * BAR / 2
        swell = math.sin(math.pi * (t - 51.0) / 45.0) ** 1.5
        c.add(beat, t, 0.2 * swell, 0.0, send=0.6)
        c.add(beat, t + BEAT / 2, 0.09 * swell, 0.0, send=0.6)
    for t in (16.5, 44.0, 101.0, 114.5, 133.0):
        c.add(c.metal(c.rng.uniform(150, 320)), t, 0.04, c.rng.uniform(-0.9, 0.9), send=1.6)
    c.wind(Curve([(0, 0.06), (40, 0.045), (60, 0.025), (96, 0.035), (120, 0.065), (sec, 0.06)]),
           22)
    for t, d, p in ((22.0, 2.2, -0.7), (99.0, 3.2, 0.6), (128.0, 1.7, -0.3)):
        c.add(c.static(d, int(t * 10)), t, 0.028, p, send=0.4)
    c.apply_echo(BEAT * 0.75, 0.5, 0.75)
    c.apply_reverb(rt60=6.0, wet=0.55, damp_hz=2600)
    return c.master(TARGET_RMS_DB["calm"])


def compose_combat(rate: int = RATE, pace: Pace = _no_pace) -> Tuple[array, dict]:
    """Combat layer (72 s): drums, bass ostinato, string clusters, braams, risers."""
    sec = PIECES["combat"]
    c = Composer(sec, rate, seed=3303, pace=pace)
    s16 = BEAT / 4
    bars = int(round(sec / BAR))
    kick = c.kick(2.4)
    u = c.rng.uniform
    for bar in range(bars):
        t0 = bar * BAR
        groove = "A" if bar < 8 else "B" if bar < 16 else "C"
        fill = bar % 4 == 3
        kicks = [0, 6, 8, 11] if groove != "C" else [0, 3, 6, 8, 11, 14]
        if groove == "B" and bar % 2:
            kicks = kicks + [14]
        if fill:
            kicks = [0, 6, 8, 10, 12, 13, 14, 15]
        for p in kicks:
            g = 0.95 if p in (0, 8) else 0.7
            if fill and p >= 12:
                g = 0.45 + 0.1 * (p - 12)
            c.add(kick, t0 + p * s16, g * u(0.92, 1.0), 0.0, send=0.06)
        for p in (4, 12):
            c.add(c.clank(c.rng.randrange(3)), t0 + p * s16 + u(0, 0.008), 0.42,
                  u(-0.15, 0.15), send=0.35)
        if groove != "A" and not fill:
            c.add(c.clank(3), t0 + 15 * s16, 0.15, 0.3, send=0.3)       # ghost note
        if groove != "A" or bar >= 4:
            for p in range(12 if fill else 16):
                acc = 1.0 if p % 4 == 2 else 0.55 if p % 2 == 0 else 0.35
                open_ = p == 14 and bar % 2 == 1
                c.add(c.hat(open_, p % 3), t0 + p * s16 + u(-0.004, 0.004),
                      0.14 * acc * u(0.8, 1.0), 0.35 if p % 2 else -0.25)
    # bass ostinato in eighths: D - Eb - F - C phrase, a busier line in groove C
    phrase = [[38, 38, 50, 38, 38, 38, 51, 38],
              [39, 39, 51, 39, 38, 38, 50, 38],
              [41, 41, 53, 41, 39, 39, 51, 39],
              [36, 36, 48, 36, 38, 38, 50, 41]]
    for bar in range(bars):
        notes = phrase[bar % 4]
        if bar >= 16 and bar % 4 == 1:
            notes = [38, 50, 38, 51, 38, 53, 51, 50]
        for i, m in enumerate(notes):
            accent = 1.0 if i in (0, 2, 6) else 0.45
            c.add(c.bass(m, BEAT / 2 * 0.92, accent), bar * BAR + i * BEAT / 2,
                  0.3 * (0.8 + 0.2 * accent), 0.0, send=0.05)
    # tremolo string clusters (12 s each, crossfading); the tremolo runs in
    # sixteenths, which divide the chunk period, so it tiles with the chunk
    clusters = [(69, 70, 74), (67, 68, 72), (65, 66, 70), (69, 70, 75), (67, 68, 74), (70, 71, 74)]
    p = int(round(PERIOD_S * rate))
    n16 = PERIOD_S / s16
    trem = [0.55 + 0.45 * math.sin(math.pi * n16 * i / p) ** 2 for i in range(p)]
    for k, cl in enumerate(clusters):
        notes = []
        for j, m in enumerate(cl):
            amp = 1.0 if j < 2 else 0.7
            notes += [(midi_hz(m) - 0.25, amp, -0.6 + 0.6 * j), (midi_hz(m) + 0.25, amp, 0.6 - 0.6 * j)]
        left, right = c.chord_chunk(notes, "saw", 2400.0)
        left, right = array("f", times(left, trem)), array("f", times(right, trem))
        curve = Curve([(0.0, 0.0), (3.0, 1.0), (12.0, 1.0), (15.0, 0.0)])
        c.add_tiled(left, right, k * 12.0 - 1.5, 15.0, curve, 0.045, send=0.6)
    # brass "braams" on bars 1, 9 and 17, a noise riser leading into each
    n = c.s(6.0)
    cut = envelope([(0, 150), (0.25, 1900), (1.2, 900), (6.0, 160)], n, rate)
    env = envelope([(0, 0), (0.08, 1.0), (2.0, 0.7), (6.0, 0.0)], n, rate)
    braam = [0.0] * n
    for m, g in ((D2, 0.5), (D2 + 7, 0.35), (D3, 0.3), (D3 + 3, 0.18)):
        v = periodic("brass", midi_hz(m), rate)
        braam = [a + g * b for a, b in zip(braam, v[:n])]
        c.pace()
    braam = soft_sat(lowpass_sweep(braam, lambda i: cut[i], rate, 0.0, 64, c.pace), 2.0)
    braam = times(braam, env)
    for t in (0.0, 24.0, 48.0):
        c.add(braam, t, 0.2, 0.0, send=0.5)
        c.add(c.riser(4.5, int(t) + 7), t - 4.5, 0.06, 0.0, send=0.4)
    c.apply_reverb(rt60=2.6, wet=0.45, damp_hz=3200)
    return c.master(TARGET_RMS_DB["combat"])


COMPOSERS: Dict[str, Callable[..., Tuple[array, dict]]] = {
    "menu": compose_menu, "calm": compose_calm, "combat": compose_combat}


def render_piece(name: str, rate: int = RATE, pace: Pace = _no_pace) -> Tuple[array, dict]:
    """Compose piece ``name``: interleaved 16-bit stereo PCM + statistics."""
    try:
        return COMPOSERS[name](rate, pace)
    finally:
        clear_caches()
