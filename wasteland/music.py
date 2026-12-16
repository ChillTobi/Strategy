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
above the effects' channels and keeps busy all the time (a silent loop when
the layer is not needed), so no effect ever lands on it; calm <-> combat is a
crossfade purely by volume
(the calm bed ducks to ``CALM_UNDER_COMBAT`` under the combat layer), so
nothing restarts and the change is never jarring. Menu <-> game changes fade
the stream out, switch it and fade the new one in. :class:`CombatMeter` turns
world events near the player into the calm / combat decision (hysteresis).

Generation and cache
--------------------
A daemon thread provides the pieces (the one needed now first). Each piece
is synthesised in a short-lived, low-priority child *process*
(:func:`compose_main`, run as ``python -c`` or as the frozen game with
``--compose-music``): pure-Python synthesis
in a thread of the game process would compete with the game loop for the
GIL and cost frame time in battles for minutes on the first start. Only
when no process can be started (or with an injected ``render``, as in the
tests) does the thread synthesise itself, paced to a share of one CPU
(:class:`Pacer`). The results are stored as 16-bit stereo WAV files plus a JSON manifest (version,
frames, CRC-32) in ``<user dir>/music_cache``; a missing, truncated, corrupt
or outdated file is simply generated again and files of older versions are
deleted. Without a mixer (``--no-sound``, no audio device) nothing is
generated and every method is a no-op.
"""
from __future__ import annotations

import atexit
import bisect
import cmath
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import wave
import weakref
import zlib
from array import array
from itertools import accumulate, repeat
from operator import mul
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

from .settings import TILE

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
        self.work = 0.0              # seconds spent between checkpoints (work + GIL waits)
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
_CHUNK = 8192
#: block length of control-rate envelopes in :func:`mix_layers` (samples)
_ENV_BLOCK = 256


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


def _fused_add(dst: array, a: int, k: int, srcs: List[Sequence[float]],
               gains: List[float]) -> None:
    """dst[a:a+k] += sum(g * src): one fused pass for up to four sources."""
    d = dst[a:a + k]
    m = len(srcs)
    if m == 1:
        g0, = gains
        out = [x + g0 * u for x, u in zip(d, srcs[0])]
    elif m == 2:
        g0, g1 = gains
        out = [x + g0 * u + g1 * v for x, u, v in zip(d, *srcs)]
    elif m == 3:
        g0, g1, g2 = gains
        out = [x + g0 * u + g1 * v + g2 * w for x, u, v, w in zip(d, *srcs)]
    elif m == 4:
        g0, g1, g2, g3 = gains
        out = [x + g0 * u + g1 * v + g2 * w + g3 * z for x, u, v, w, z in zip(d, *srcs)]
    else:
        out = list(d)
        for src, g in zip(srcs, gains):
            out = [x + g * u for x, u in zip(out, src)]
    dst[a:a + k] = array("f", out)


#: one layer of :func:`mix_layers`: (periodic chunk, envelope, gain, chunk offset)
Layer = Tuple[Sequence[float], "Curve", float, int]


def mix_layers(dst: array, layers: Sequence[Layer], start: int, length: int, rate: int,
               pace: Pace = _no_pace) -> None:
    """Add ``length`` samples of periodic chunks - each tiled from its offset
    and scaled by its own slow envelope (seconds relative to ``start``, read
    every ``_ENV_BLOCK`` samples) - into the looping buffer ``dst`` from
    ``start`` on, in one fused pass. Meant for envelopes slower than ~0.3 s."""
    n = len(dst)
    i = 0
    while i < length:
        k = min(_ENV_BLOCK, length - i)
        tm = (i + k * 0.5) / rate
        srcs: List[Sequence[float]] = []
        gains: List[float] = []
        for chunk, curve, gain, offset in layers:
            g = gain * curve(tm)
            if g:
                m = len(chunk)
                s0 = (offset + i) % m
                src = chunk[s0:s0 + k]
                while len(src) < k:
                    src = src + chunk[:k - len(src)]
                srcs.append(src)
                gains.append(g)
        if srcs:
            a = (start + i) % n
            if a + k <= n:
                _fused_add(dst, a, k, srcs, gains)
            else:
                j = n - a
                _fused_add(dst, a, j, [src[:j] for src in srcs], gains)
                _fused_add(dst, 0, k - j, [src[j:] for src in srcs], gains)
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


def decimate4(x: array, h: float = 0.25) -> array:
    """Every block of 4 samples averaged (times ``4 * h``): quarter rate."""
    q = len(x) // 4
    return array("f", [(a + b + c + d) * h for a, b, c, d in
                       zip(x[0:4 * q:4], x[1:4 * q:4], x[2:4 * q:4], x[3:4 * q:4])])


def upsample4(q: array, n: int) -> array:
    """Back to the full rate (``n`` samples) by linear interpolation; ``q``
    is a looping signal, so the last block interpolates towards the first."""
    m = len(q)
    nxt = q[1:] + q[:1]
    up = zeros(n)
    up[0:4 * m:4] = q
    up[1:4 * m:4] = array("f", [a * 0.75 + b * 0.25 for a, b in zip(q, nxt)])
    up[2:4 * m:4] = array("f", [(a + b) * 0.5 for a, b in zip(q, nxt)])
    up[3:4 * m:4] = array("f", [a * 0.25 + b * 0.75 for a, b in zip(q, nxt)])
    return up


def reverb(x: array, rate: float, rt60: float, damp_hz: float,
           pace: Pace = _no_pace) -> Tuple[array, array]:
    """Stereo Schroeder reverb (wet only) of the LOOPING mono signal ``x``.

    Five parallel combs with mutually prime delays, then two all-passes per
    side with different delays for a wide, decorrelated image. The input is
    primed with the end of the loop, so the tail of the last bars rings into
    the first. Meant to run at a reduced ``rate`` (the tail is dark anyway).
    """
    q = len(x)
    warm = min(q, int(rt60 * 1.2 * rate))
    x = array("f", lowpass(x[q - warm:] + x, lp_k(damp_hz, int(rate)), 0.0, pace))
    acc: Optional[array] = None
    for ms in (50.3, 56.9, 61.7, 68.3, 77.9):
        d = max(1, int(ms * 0.001 * rate))
        g = 10.0 ** (-3.0 * (d / rate) / rt60)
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
        s = allpass(acc, max(1, int(d1 * 0.001 * rate)), 0.6, pace)
        s = allpass(s, max(1, int(d2 * 0.001 * rate)), 0.55, pace)[warm:]
        sides.append(array("f", [v * 0.2 for v in s]))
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
        self._cache: Dict[tuple, array] = {}   # rendered notes / hits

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

    def add_layers(self, layers: Sequence[Tuple[Sequence[float], Sequence[float], Curve, float]],
                   at: float, dur: float) -> None:
        """Mix ``dur`` seconds of periodic stereo chunks ``(left, right,
        envelope, gain)`` from ``at`` on (one fused pass per side)."""
        start, length = self.s(at), self.s(dur)
        for side in (0, 1):
            lay = [(ly[side], ly[2], ly[3], start % len(ly[side])) for ly in layers]
            mix_layers(self.L if side == 0 else self.R, lay, start, length, self.rate, self.pace)

    # -- sustained material (periodic chunks) -----------------------------
    def chord_chunk(self, notes: Sequence[Tuple[float, float, float]], shape: str,
                    cutoff: float, period_s: float = PERIOD_S,
                    bleed: float = 0.35) -> Tuple[array, array]:
        """A stereo chunk (``period_s`` long) of sustained voices ``(freq, amp,
        side)`` - side < 0 left, > 0 right (the other side gets ``bleed``),
        0 both - low-passed circularly at ``cutoff`` Hz."""
        p = int(round(period_s * self.rate))
        groups = {-1: [0.0] * p, 0: [0.0] * p, 1: [0.0] * p}
        for freq, amp, side in notes:
            v = periodic(shape, freq, self.rate, period_s)
            o = self.rng.randrange(p)            # a random phase per voice
            v = v[o:] + v[:o]
            key = (side > 0) - (side < 0)
            groups[key] = array("f", [a + amp * b for a, b in zip(groups[key], v)])
            self.pace()
        lg, mid, rg = groups[-1], groups[0], groups[1]
        left = [a + m + bleed * b for a, m, b in zip(lg, mid, rg)]
        right = [b + m + bleed * a for a, m, b in zip(lg, mid, rg)]
        k = lp_k(cutoff, self.rate)
        return (array("f", lowpass_circ(left, k, self.pace)),
                array("f", lowpass_circ(right, k, self.pace)))

    # -- instruments (short signals, cached) --------------------------------
    def bell(self, freq: float, dur: float, partials: Sequence[Tuple[float, float, float]],
             strike: float = 0.0) -> array:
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
        sig = self._cache[key] = array("f", fade_edges(out, rate, 0.003, 0.08))
        return sig

    def glass(self, freq: float) -> array:
        """Glassy struck tone for the calm motif."""
        return self.bell(freq, 4.5, ((1.0, 1.0, 1.7), (2.0, 0.3, 0.9), (3.01, 0.14, 0.5),
                                     (4.2, 0.07, 0.3), (0.5, 0.12, 2.2)), strike=0.05)

    def toll(self, freq: float) -> array:
        """Low church-like bell (hum, prime, minor tierce, quint, nominal ...)."""
        return self.bell(freq, 7.0, ((0.5, 0.5, 4.5), (0.503, 0.3, 4.0), (1.0, 0.8, 2.6),
                                     (1.19, 0.5, 2.0), (1.5, 0.3, 1.5), (2.0, 0.45, 1.2),
                                     (2.52, 0.22, 0.8), (3.0, 0.15, 0.6), (4.07, 0.08, 0.35)),
                         strike=0.25)

    def metal(self, base: float) -> array:
        """Distant struck metal (pipe / sheet) with inharmonic partials."""
        u = self.rng.uniform
        parts = tuple((r * u(0.98, 1.02), a, t) for r, a, t in
                      ((1.0, 1.0, 1.4), (1.47, 0.7, 1.1), (2.09, 0.55, 0.8), (2.56, 0.4, 0.7),
                       (3.17, 0.3, 0.5), (4.33, 0.2, 0.35), (5.9, 0.12, 0.25)))
        return self.bell(base, 3.5, parts, strike=0.6)

    def kick(self, drive: float = 2.2) -> array:
        """Industrial kick: sine falling 120 -> 48 Hz, a click, saturated."""
        key = ("kick", drive)
        if key not in self._cache:
            rate = self.rate
            n = self.s(0.5)
            out = []
            ph = 0.0
            for i in range(n):
                t = i / rate
                ph += 2.0 * math.pi * (48.0 + 72.0 * math.exp(-t / 0.03)) / rate
                out.append(math.sin(ph) * math.exp(-t / 0.12))
            click = highpass(noise(random.Random(7), self.s(0.006)), lp_k(1500, rate))
            for i, v in enumerate(click):
                out[i] += v * 0.6 * (1 - i / len(click))
            self._cache[key] = array("f", fade_edges(soft_sat(out, drive), rate, 0.0005, 0.05))
        return self._cache[key]

    def clank(self, variant: int) -> array:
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
            self._cache[key] = array("f", fade_edges(soft_sat(out, 1.8), rate, 0.0005, 0.05))
        return self._cache[key]

    def hat(self, open_: bool, variant: int) -> array:
        key = ("hat", open_, variant)
        if key not in self._cache:
            rng = random.Random(5000 + variant * 2 + open_)
            n = self.s(0.3 if open_ else 0.08)
            out = highpass(noise(rng, n), lp_k(6000, self.rate))
            out = times(out, decay(n, 0.08 if open_ else 0.016, self.rate))
            self._cache[key] = array("f", fade_edges(out, self.rate, 0.0005, 0.01))
        return self._cache[key]

    def bass(self, midi: int, dur: float, accent: float) -> array:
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
            out = [(a + 0.3 * b) * e for a, b, e in zip(sig, sub, env)]
            self._cache[key] = array("f", soft_sat(out, 1.6))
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

    # -- beds (periodic layers for add_layers) -----------------------------
    def drone(self, shape: str, curve: Curve, gain: float, fifth: float = 1.0):
        """Whole-piece drone layer: sub D1, detuned D2, A2 and D3."""
        f = midi_hz
        # unequal pairs: the slow beating breathes instead of throbbing
        voices = [(f(D1), 0.2, 0), (f(D2) - 0.125, 0.42, -1), (f(D2) + 0.125, 0.26, 1),
                  (f(D2 + 7) - 0.25, 0.2 * fifth, 1), (f(D2 + 7) + 0.25, 0.2 * fifth, -1),
                  (f(D3) - 0.375, 0.14, -1), (f(D3) + 0.25, 0.14, 1)]
        left, right = self.chord_chunk(voices, shape, 750.0)
        return left, right, curve, gain

    def rumble(self, gain: float, seed: int):
        """Very low filtered noise layer: the ground humming."""
        p = int(round(PERIOD_S * self.rate))
        x = lowpass_circ(noise(random.Random(seed), p), lp_k(80, self.rate), self.pace)
        x = lowpass_circ(x, lp_k(110, self.rate), self.pace)
        m = max(abs(v) for v in x) or 1.0
        x = array("f", [v / m for v in x])
        return x, x, Curve([(0.0, 1.0)]), gain

    def wind(self, level: Curve, seed: int):
        """Two wind layers: a dark and a brighter noise band (independent per
        side) whose balance follows random gusts."""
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
        # gusts: a random walk of the bright share, back to its start at the loop end
        pts = [(0.0, 0.3)]
        t = 0.0
        while t < sec - 6.0:
            t += rng.uniform(2.5, 6.0)
            pts.append((t, rng.uniform(0.05, 0.9)))
        pts.append((sec, 0.3))
        gust = Curve(pts)
        grid = _grid(sec, 0.5)
        dark = Curve([(t, level(t) * (1.0 - 0.6 * gust(t))) for t in grid])
        bright = Curve([(t, level(t) * gust(t) * 0.8) for t in grid])
        return [(bands[0][0], bands[0][1], dark, 1.0), (bands[1][0], bands[1][1], bright, 1.0)]

    def pads(self, chords: Sequence[Sequence[int]], chord_len: float, gains: Sequence[float],
             cutoffs: Sequence[float], shape: str, attack: float, release: float,
             gain: float, period_s: float = 4.0) -> None:
        """A chord progression of detuned pads: chord ``i`` swells in around
        ``i * chord_len`` and fades out under the next one (``release``)."""
        for i, chord in enumerate(chords):
            notes = []
            for j, m in enumerate(chord):
                amp = 1.0 if j == 0 else 0.8 if j < len(chord) - 1 else 0.6
                d = (1 + (i + j) % 2) / period_s       # 1-2 steps: slow beating
                side = -1 if j % 2 else 1
                notes += [(midi_hz(m) - d, amp, side), (midi_hz(m) + d, amp, -side)]
            left, right = self.chord_chunk(notes, shape, cutoffs[i], period_s)
            hold = chord_len
            curve = Curve([(0.0, 0.0), (attack, 1.0), (hold, 1.0), (hold + release, 0.0)])
            self.add_layers([(left, right, curve, gain * gains[i] / len(chord))],
                            i * chord_len - attack * 0.5, hold + release)

    # -- master ---------------------------------------------------------
    def echo_settings(self, delay_s: float, feedback: float, gain: float,
                      damp_hz: float = 2000.0) -> None:
        """Ping-pong echo of the ``echo`` bus (odd repeats right, even repeats
        left), applied by :meth:`finish` at a quarter of the sample rate."""
        self._echo = (delay_s, feedback, gain, damp_hz)

    def _echo_quarter(self, r4: float) -> Optional[Tuple[array, int, float, float]]:
        """The echo repeats at quarter rate: (signal, delay, gain R, gain L)."""
        cfg = getattr(self, "_echo", None)
        if cfg is None:
            return None
        delay_s, feedback, gain, damp_hz = cfg
        x = decimate4(self.echo)
        self.echo = zeros(0)
        q = len(x)
        d = max(1, int(round(delay_s * r4)))
        fb2 = feedback * feedback
        repeats = math.log(0.002) / math.log(max(1e-3, fb2)) + 1
        warm = min(q, int(2 * d * repeats))
        c = comb_into(x[q - warm:] + x if warm else x, 2 * d, fb2, self.pace)[warm:]
        c = array("f", lowpass_circ(c, lp_k(damp_hz, int(r4)), self.pace))
        return c, d, feedback * gain, fb2 * gain

    def finish(self, rt60: float, wet: float, damp_hz: float, room: float,
               rms_db: float) -> Tuple[array, dict]:
        """Echo and reverb (``send`` bus + ``room`` x dry mix, ``wet`` level,
        both at a quarter of the sample rate), then normalise to ``rms_db``
        and soft-limit the peaks to ``CEILING``. Returns interleaved 16-bit
        stereo PCM and statistics."""
        n = self.n
        r4 = self.rate / 4.0
        rin = array("f", [s + room * 0.5 * (a + b) for s, a, b in
                          zip(decimate4(self.send), decimate4(self.L), decimate4(self.R))])
        self.send = zeros(0)
        echo = self._echo_quarter(r4)
        if echo is not None:
            e, d, gr, gl = echo
            mix_into(rin, e, d, gr * 0.5, self.pace)          # the repeats reverberate too
            mix_into(rin, e, 2 * d, gl * 0.5, self.pace)
        wl, wr = reverb(rin, r4, rt60, damp_hz, self.pace)
        del rin
        # the echo joins the wet signal (relative to ``wet``) before upsampling
        if echo is not None and wet > 0:
            mix_into(wr, e, d, gr / wet, self.pace)
            mix_into(wl, e, 2 * d, gl / wet, self.pace)
        wl, wr = upsample4(wl, n), upsample4(wr, n)
        self.pace()
        # the loudness from every 5th sample is exact enough and 5x cheaper
        ss = 0.0
        cnt = 0
        for dry, w in ((self.L, wl), (self.R, wr)):
            ss += sum((a + wet * b) ** 2 for a, b in zip(dry[::5], w[::5]))
            cnt += len(dry[::5])
            self.pace()
        rms = math.sqrt(ss / max(1, cnt))
        full = 32767.0
        g = (10.0 ** (rms_db / 20.0)) / rms if rms > 1e-9 else 1.0
        gs, gw = g * full, g * wet * full
        knee = CEILING * 0.8
        span = CEILING - knee
        iknee = int(knee * full)
        th = math.tanh
        limited = 0
        peak = 0
        pcm = array("h", bytes(4 * n))
        for ch, (dry, w) in enumerate(((self.L, wl), (self.R, wr))):
            out = array("h")
            for a in range(0, n, _CHUNK):
                blk = [int(x * gs + y * gw) for x, y in zip(dry[a:a + _CHUNK], w[a:a + _CHUNK])]
                hi, lo = max(blk), min(blk)
                if hi > iknee or lo < -iknee:      # rare: soft-limit this block
                    for i, v in enumerate(blk):
                        av = abs(v) / full
                        if av > knee:
                            limited += 1
                            y = int((knee + span * th((av - knee) / span)) * full)
                            blk[i] = y if v > 0 else -y
                    hi, lo = max(blk), min(blk)
                peak = max(peak, hi, -lo)
                out.extend(blk)
                self.pace()
            pcm[ch::2] = out
        stats = {"gain": g, "limited": limited / max(1, 2 * n), "peak": peak / full,
                 "rms_db": rms_db}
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
    breath = Curve([(0, 0.75), (12, 0.9), (24, 1.0), (48, 0.85), (72, 1.0), (90, 0.8),
                    (sec, 0.75)])
    wind = Curve([(0, 0.07), (20, 0.06), (30, 0.03), (66, 0.035), (78, 0.07), (sec, 0.07)])
    c.add_layers([c.drone("hollow", breath, 0.3), c.rumble(0.012, 11)] + c.wind(wind, 12),
                 0.0, sec)
    chords = [(50, 53, 57), (50, 53, 58), (50, 55, 58), (51, 55, 58),
              (50, 53, 57), (48, 51, 55), (50, 53, 58), (50, 55, 57)]
    c.pads([[m + 12 * (j > 0) for j, m in enumerate(ch)] for ch in chords], 12.0,
           [0.45, 0.55, 0.85, 0.95, 1.0, 0.95, 0.7, 0.5],
           [1200, 1400, 2000, 2300, 2500, 2200, 1700, 1200], "saw", 4.0, 6.0, 0.75)
    for k, t in enumerate((0.0, 6.0, 12.0, 18.0, 78.0, 84.0, 90.0)):
        c.add(c.toll(midi_hz(D3)), t, 0.32 if k in (0, 4) else 0.24, -0.25, send=0.8)
    p1 = [(62, 0.0, 2.25), (65, 2.25, 0.75), (67, 3.0, 1.5), (69, 4.5, 4.5), (70, 9.0, 1.5),
          (69, 10.5, 1.5), (67, 12.0, 1.5), (65, 13.5, 1.5), (63, 15.0, 3.0), (62, 18.0, 4.5)]
    p2 = [(69, 0.0, 2.25), (70, 2.25, 0.75), (69, 3.0, 1.5), (67, 4.5, 3.0), (65, 7.5, 1.5),
          (67, 9.0, 0.75), (65, 9.75, 0.75), (63, 10.5, 3.0), (62, 13.5, 1.5), (60, 15.0, 1.5),
          (62, 16.5, 5.5)]
    coda = [(57, 0.0, 3.0), (58, 3.0, 1.5), (57, 4.5, 5.0)]
    for phrase, t0, g in ((p1, 24.0, 0.32), (p2, 48.0, 0.35), (coda, 72.0, 0.25)):
        for i, (m, t, d) in enumerate(phrase):
            left, right = c.horn(m, d * 0.97)
            vel = g * c.rng.uniform(0.9, 1.1) * (1.1 if i == 0 else 1.0)
            c.add2(left, right, t0 + t, vel, send=0.6)
    for t in (3.0, 40.0, 69.0, 87.0):
        c.add(c.metal(c.rng.uniform(170, 260)), t, 0.035, c.rng.uniform(-0.8, 0.8), send=1.6)
    for t, d, p in ((5.0, 2.6, -0.6), (19.0, 1.8, 0.7), (75.0, 3.0, 0.5), (91.0, 1.6, -0.4)):
        c.add(c.static(d, int(t * 10)), t, 0.03, p, send=0.4)
    return c.finish(rt60=5.5, wet=0.6, damp_hz=2200, room=0.25, rms_db=TARGET_RMS_DB["menu"])


def compose_calm(rate: int = RATE, pace: Pace = _no_pace) -> Tuple[array, dict]:
    """Base-building mood (144 s): drone bed, pad progression, glass motif,
    distant machine heartbeat, metal and static."""
    sec = PIECES["calm"]
    c = Composer(sec, rate, seed=2202, pace=pace)
    # A 0-48 sparse | B 48-96 fuller, heartbeat | C 96-144 thinning, metal, static
    breath = Curve([(0, 0.8), (24, 0.95), (48, 1.0), (72, 0.9), (96, 1.0), (120, 0.85),
                    (sec, 0.8)])
    wind = Curve([(0, 0.06), (40, 0.045), (60, 0.025), (96, 0.035), (120, 0.065), (sec, 0.06)])
    c.add_layers([c.drone("warm", breath, 0.3), c.rumble(0.012, 21)] + c.wind(wind, 22),
                 0.0, sec)
    chords = [(50, 53, 57, 62), (50, 53, 58, 62), (50, 55, 58, 62), (51, 55, 58, 63),
              (50, 53, 57, 60), (48, 51, 55, 62), (50, 53, 58, 65), (50, 55, 57, 62)]
    c.pads(chords, 18.0, [0.55, 0.6, 0.85, 0.95, 1.0, 0.9, 0.7, 0.55],
           [1100, 1400, 2000, 2400, 2500, 2000, 1500, 1150], "saw", 6.0, 7.0, 0.75)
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
            c.add(c.glass(midi_hz(m)), t0 + beat * BEAT + c.rng.uniform(-0.02, 0.02), 0.2 * vel,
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
    for t, d, p in ((22.0, 2.2, -0.7), (99.0, 3.2, 0.6), (128.0, 1.7, -0.3)):
        c.add(c.static(d, int(t * 10)), t, 0.028, p, send=0.4)
    c.echo_settings(BEAT * 0.75, 0.5, 0.75)
    return c.finish(rt60=6.0, wet=0.6, damp_hz=2400, room=0.25, rms_db=TARGET_RMS_DB["calm"])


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
            c.add(kick, t0 + p * s16, 0.75 * g * u(0.92, 1.0), 0.0)
        for p in (4, 12):
            c.add(c.clank(c.rng.randrange(3)), t0 + p * s16 + u(0, 0.008), 0.6,
                  u(-0.15, 0.15), send=0.35)
        if groove != "A" and not fill:
            c.add(c.clank(3), t0 + 15 * s16, 0.15, 0.3, send=0.3)       # ghost note
        if groove != "A" or bar >= 4:
            for p in range(12 if fill else 16):
                acc = 1.0 if p % 4 == 2 else 0.55 if p % 2 == 0 else 0.35
                open_ = p == 14 and bar % 2 == 1
                c.add(c.hat(open_, p % 3), t0 + p * s16 + u(-0.004, 0.004),
                      0.2 * acc * u(0.8, 1.0), 0.35 if p % 2 else -0.25)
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
                  0.3 * (0.8 + 0.2 * accent), 0.0)
    # tremolo string clusters (12 s each, crossfading); 6 s chunks hold a whole
    # number of sixteenths, so the tremolo tiles with them
    clusters = [(69, 70, 74), (67, 68, 72), (65, 66, 70), (69, 70, 75), (67, 68, 74), (70, 71, 74)]
    period = 2 * BAR
    p = int(round(period * rate))
    n16 = period / s16
    trem = [0.55 + 0.45 * math.sin(math.pi * n16 * i / p) ** 2 for i in range(p)]
    for k, cl in enumerate(clusters):
        notes = []
        for j, m in enumerate(cl):
            amp = 1.0 if j < 2 else 0.7
            side = 1 if j % 2 else -1
            notes += [(midi_hz(m) - 1 / period, amp, side), (midi_hz(m) + 1 / period, amp, -side)]
        left, right = c.chord_chunk(notes, "saw", 2400.0, period)
        left, right = array("f", times(left, trem)), array("f", times(right, trem))
        curve = Curve([(0.0, 0.0), (3.0, 1.0), (12.0, 1.0), (15.0, 0.0)])
        c.add_layers([(left, right, curve, 0.075)], k * 12.0 - 1.5, 15.0)
    # brass "braams" on bars 1, 9 and 17, a noise riser leading into each
    n = c.s(6.0)
    cut = envelope([(0, 150), (0.25, 1900), (1.2, 900), (6.0, 160)], n, rate)
    env = envelope([(0, 0), (0.08, 1.0), (2.0, 0.7), (6.0, 0.0)], n, rate)
    braam = [0.0] * n
    for m, g in ((D2, 0.5), (D2 + 7, 0.35), (D3, 0.3), (D3 + 3, 0.18)):
        v = periodic("brass", midi_hz(m), rate, 6.0)
        braam = [a + g * b for a, b in zip(braam, v)]
        c.pace()
    braam = soft_sat(lowpass_sweep(braam, lambda i: cut[i], rate, 0.0, 64, c.pace), 2.0)
    braam = times(braam, env)
    for t in (0.0, 24.0, 48.0):
        c.add(braam, t, 0.2, 0.0, send=0.5)
        c.add(c.riser(4.5, int(t) + 7), t - 4.5, 0.06, 0.0, send=0.4)
    return c.finish(rt60=2.6, wet=0.5, damp_hz=3000, room=0.08, rms_db=TARGET_RMS_DB["combat"])


COMPOSERS: Dict[str, Callable[..., Tuple[array, dict]]] = {
    "menu": compose_menu, "calm": compose_calm, "combat": compose_combat}


def render_piece(name: str, rate: int = RATE, pace: Pace = _no_pace) -> Tuple[array, dict]:
    """Compose piece ``name``: interleaved 16-bit stereo PCM + statistics."""
    try:
        return COMPOSERS[name](rate, pace)
    finally:
        clear_caches()


def _lower_priority() -> None:
    """Make the calling process yield the CPU to the game (best effort)."""
    try:
        if hasattr(os, "nice"):
            os.nice(10)
        elif os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL
    except Exception:
        pass


#: generator processes still running (killed when the game exits)
_CHILDREN: "weakref.WeakSet[subprocess.Popen]" = weakref.WeakSet()


@atexit.register
def _kill_children() -> None:
    for proc in list(_CHILDREN):
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass


def compose_main(argv: Sequence[str]) -> int:
    """Entry point of a generator process (``python -c ...`` or the frozen
    game with ``--compose-music``): ``argv`` = piece name, cache directory,
    fallback WAV path. Synthesises the piece at low priority and stores it in
    the cache, or - when the cache is not writable - as a plain WAV at the
    fallback path. Returns the exit code."""
    name, cache_dir, fallback = argv[0], argv[1], argv[2]
    _lower_priority()
    pcm, _stats = render_piece(name, RATE)
    try:
        MusicCache(cache_dir).store(name, pcm)
    except OSError:
        _write_wav(fallback, pcm)
    return 0


# ---------------------------------------------------------------------------
# cache (versioned WAV files + manifest in the user dir)
# ---------------------------------------------------------------------------

def default_cache_dir() -> str:
    from .settings import user_dir
    return os.path.join(user_dir(), "music_cache")


class MusicCache:
    """Generated pieces as 16-bit stereo WAV files plus ``manifest.json``
    (version, rate, frames and CRC-32 of the sample data per piece).

    Anything that does not match the manifest exactly - deleted, truncated,
    corrupted, another version - counts as missing and is generated again.
    Files are written to a temporary name and renamed into place, so a crash
    never leaves a half-written piece behind under the real name.
    """

    MANIFEST = "manifest.json"

    def __init__(self, directory: str, rate: int = RATE):
        self.dir = directory
        self.rate = rate
        self._lock = threading.Lock()

    def filename(self, name: str) -> str:
        return f"{name}_v{MUSIC_VERSION}_{self.rate}.wav"

    def path(self, name: str) -> str:
        return os.path.join(self.dir, self.filename(name))

    def _read_manifest(self) -> dict:
        try:
            with open(os.path.join(self.dir, self.MANIFEST), "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("version") != MUSIC_VERSION:
            return {}
        pieces = data.get("pieces")
        return pieces if isinstance(pieces, dict) else {}

    def valid(self, name: str) -> bool:
        """Is the cached file of ``name`` complete and unchanged?"""
        entry = self._read_manifest().get(name)
        if not isinstance(entry, dict):
            return False
        path = self.path(name)
        try:
            with wave.open(path, "rb") as w:
                if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (2, 2, self.rate):
                    return False
                frames = w.getnframes()
                if frames != entry.get("frames") or entry.get("file") != self.filename(name):
                    return False
                crc = 0
                left = frames
                while left > 0:
                    k = min(left, 1 << 16)
                    blk = w.readframes(k)
                    if len(blk) != 4 * k:
                        return False          # truncated
                    crc = zlib.crc32(blk, crc)
                    left -= k
        except (OSError, EOFError, wave.Error, ValueError):
            return False
        return crc == entry.get("crc")

    def store(self, name: str, pcm: array) -> str:
        """Write ``pcm`` (interleaved stereo int16) and register it; returns
        the path. Raises OSError when the directory is not writable."""
        os.makedirs(self.dir, exist_ok=True)
        data = pcm.tobytes() if sys.byteorder == "little" else _swapped(pcm)
        path = self.path(name)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with wave.open(tmp, "wb") as w:
                w.setnchannels(2)
                w.setsampwidth(2)
                w.setframerate(self.rate)
                w.writeframes(data)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        with self._lock:
            pieces = self._read_manifest()
            pieces[name] = {"file": self.filename(name), "frames": len(pcm) // 2,
                            "crc": zlib.crc32(data)}
            mpath = os.path.join(self.dir, self.MANIFEST)
            mtmp = f"{mpath}.{os.getpid()}.tmp"
            with open(mtmp, "w", encoding="utf-8") as fh:
                json.dump({"version": MUSIC_VERSION, "pieces": pieces}, fh, indent=1)
            os.replace(mtmp, mpath)
        return path

    def cleanup(self) -> None:
        """Delete files of other versions / rates and stale temporary files."""
        try:
            names = os.listdir(self.dir)
        except OSError:
            return
        keep = {self.MANIFEST} | {self.filename(n) for n in PIECES}
        now = time.time()
        for fn in names:
            path = os.path.join(self.dir, fn)
            stale_tmp = fn.endswith(".tmp")
            if fn in keep or not (fn.endswith(".wav") or stale_tmp):
                continue
            try:
                if stale_tmp and now - os.path.getmtime(path) < 600:
                    continue              # maybe another instance is writing it
                os.remove(path)
            except OSError:
                pass


def _write_wav(path: str, pcm: array) -> None:
    """Interleaved stereo int16 ``pcm`` as a plain WAV file."""
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes() if sys.byteorder == "little" else _swapped(pcm))


def _swapped(pcm: array) -> bytes:
    a = array("h", pcm)
    a.byteswap()
    return a.tobytes()


# ---------------------------------------------------------------------------
# combat detection
# ---------------------------------------------------------------------------

class CombatMeter:
    """Decides calm vs combat from world events, with hysteresis.

    Fighting that the player can see (fog of war) or that happens on screen
    adds "heat" (shots a little, explosions more), and so does any attack on
    or loss of the player's own units and buildings, wherever it happens. Heat
    decays with a half-life of ``HALF_LIFE`` seconds. Combat starts at
    ``ENTER`` heat and ends only after the heat stayed below ``EXIT`` for
    ``QUIET_HOLD`` seconds and combat lasted at least ``MIN_COMBAT`` seconds,
    so the music does not flip back and forth in a skirmish.
    """

    ENTER = 4.0
    EXIT = 1.0
    HALF_LIFE = 8.0
    QUIET_HOLD = 12.0
    MIN_COMBAT = 20.0
    CAP = 16.0
    #: heat per event type for fighting near the player
    NEAR = {"shot": 0.3, "impact": 0.1, "explosion": 1.0, "bomb_explode": 1.5, "crush": 0.6,
            "barrel_impact": 1.0, "missile_impact": 4.0, "intercept": 0.4, "salvo": 1.0}
    #: heat per event type that concerns the player wherever it happens
    OWN = {"under_attack": 3.0, "destroyed": 2.0, "missile_warning": 4.0,
           "sabotage_started": 3.0}

    def __init__(self):
        self.heat = 0.0
        self.in_combat = False
        self._quiet = 0.0
        self._combat_t = 0.0

    @property
    def mood(self) -> str:
        return "combat" if self.in_combat else "calm"

    def observe(self, events, world, pid: int, view: Optional[pygame.Rect] = None) -> None:
        """Add the heat of a batch of world events for player ``pid``;
        ``view`` is the camera's world rect (fights on screen always count)."""
        tile = TILE
        fog = bool(getattr(world, "fog_of_war", False))
        for ev in events:
            t = ev.get("type")
            w = self.OWN.get(t)
            if w is not None:
                owner = ev.get("owner") if t == "sabotage_started" else ev.get("pid")
                if owner == pid:
                    self.heat += w
                continue
            w = self.NEAR.get(t)
            if w is None:
                continue
            x, y = ev.get("x"), ev.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                continue
            near = view is not None and view.collidepoint(x, y)
            if not near and fog:
                try:
                    near = world.tile_visible(pid, int(x // tile), int(y // tile))
                except (AttributeError, IndexError, TypeError, ValueError):
                    near = False
            if near:
                self.heat += w
        self.heat = min(self.heat, self.CAP)

    def update(self, dt: float) -> str:
        """Decay the heat and update the state; returns :attr:`mood`."""
        if dt > 0:
            self.heat *= 0.5 ** (dt / self.HALF_LIFE)
        if not self.in_combat:
            if self.heat >= self.ENTER:
                self.in_combat = True
                self._combat_t = 0.0
                self._quiet = 0.0
        else:
            self._combat_t += dt
            self._quiet = self._quiet + dt if self.heat < self.EXIT else 0.0
            if self._quiet >= self.QUIET_HOLD and self._combat_t >= self.MIN_COMBAT:
                self.in_combat = False
        return self.mood


# ---------------------------------------------------------------------------
# player
# ---------------------------------------------------------------------------

def _clamp01(v, default: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, v)) if math.isfinite(v) else default


def _smooth(g: float) -> float:
    """Smoothstep: fades that start and end gently."""
    g = max(0.0, min(1.0, g))
    return g * g * (3.0 - 2.0 * g)


class MusicPlayer:
    """Background music: generation thread, cache, streaming and crossfades.

    Call :meth:`set_mood` (``"menu"``, ``"calm"``, ``"combat"`` or None) and
    :meth:`update` once per frame; :meth:`set_volume` with the music volume
    (0 = off: nothing is generated or played), :meth:`set_duck` to play
    quieter under the pause menu and :meth:`shutdown` on exit.

    ``render`` (tests) replaces :func:`render_piece`; ``threaded=False`` runs
    the generation inside :meth:`update` (tests, tools). ``processes``
    (default: when the stock renderer runs threaded) synthesises each piece
    in a child process, see the module docstring.
    """

    #: seconds to fade a stream out / in when the piece changes
    FADE_OUT = 2.5
    FADE_IN = 4.0
    #: seconds to bring the combat layer in / take it out again
    COMBAT_IN = 3.0
    COMBAT_OUT = 9.0
    #: level of the calm bed while the combat layer plays over it
    CALM_UNDER_COMBAT = 0.45
    #: per-piece playback level (the combat layer sits on the calm bed)
    LEVEL = {"menu": 1.0, "calm": 0.9, "combat": 0.8}
    #: CPU share of a generator thread that synthesises itself (no child
    #: process available) in the menu / in a game
    DUTY_MENU = 0.75
    DUTY_GAME = 0.2

    def __init__(self, volume: float = 0.4, cache_dir: Optional[str] = None,
                 render: Optional[Callable[[str, Pace], Tuple[array, dict]]] = None,
                 threaded: bool = True, processes: Optional[bool] = None):
        self.volume = _clamp01(volume, 0.4)
        self.mood: Optional[str] = None
        self.duck = 1.0
        self.cache = MusicCache(cache_dir or default_cache_dir())
        self._render = render or (lambda name, pace: render_piece(name, RATE, pace))
        self._threaded = threaded
        #: synthesise in a child process (no GIL contention with the game loop)
        self._use_process = (render is None and threaded) if processes is None \
            else bool(processes)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._cancel = threading.Event()
        self.pacer = Pacer(self.DUTY_MENU, self._cancel)
        self._worker: Optional[threading.Thread] = None
        #: finished pieces: name -> WAV path; the combat layer also as a Sound
        self.ready: Dict[str, str] = {}
        self._layer: Optional["pygame.mixer.Sound"] = None
        self.failed: Dict[str, str] = {}
        self.stats: Dict[str, dict] = {}
        self._temp_files: List[str] = []
        # playback state (main thread only)
        self.stream: Optional[str] = None       # piece loaded in pygame.mixer.music
        self._stream_gain = 0.0
        self._combat_gain = 0.0
        self._duck_level = 1.0
        self._channel_index: Optional[int] = None
        self._on_channel: Optional[str] = None     # "layer" / "silence" / None
        self._silent: Optional["pygame.mixer.Sound"] = None
        self._closed = False
        self._last_error = ""

    # -- public API -------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """Can music play at all (mixer initialised, not shut down)?"""
        try:
            return not self._closed and bool(pygame.mixer.get_init())
        except pygame.error:
            return False

    def set_volume(self, v: float) -> None:
        self.volume = _clamp01(v, self.volume)

    def set_mood(self, mood: Optional[str]) -> None:
        self.mood = mood if mood in ("menu", "calm", "combat") else None

    def set_duck(self, f: float) -> None:
        """Extra attenuation 0..1 (1 = none), e.g. 0.5 under the pause menu."""
        self.duck = _clamp01(f, 1.0)

    def wanted(self) -> List[str]:
        """Pieces still to generate, most urgent first."""
        if self.volume <= 0.0 or self.mood is None:
            return []
        order = ["menu", "calm", "combat"] if self.mood == "menu" else ["calm", "combat", "menu"]
        with self._lock:
            return [n for n in order if n not in self.ready and n not in self.failed]

    def update(self, dt: float) -> None:
        """Advance fades and crossfades, start / stop playback (once per frame)."""
        if not self.enabled:
            return
        dt = max(0.0, min(float(dt), 0.25))
        if not self._threaded:
            self.pacer.duty = 1.0           # generating inline: no point in sleeping
        else:
            self.pacer.duty = self.DUTY_MENU if self.mood in (None, "menu") else self.DUTY_GAME
        if self.wanted():
            if self._threaded:
                self._ensure_worker()
            else:
                self._generate_next()
        target = None
        if self.volume > 0.0 and self.mood is not None:
            target = "menu" if self.mood == "menu" else "calm"
        with self._lock:
            have = target is not None and target in self.ready
        try:
            self._update_stream(dt, target if have else None)
            self._update_layer(dt)
            self._apply_volumes(dt)
        except pygame.error as exc:      # the mixer went away under us
            if str(exc) != self._last_error:
                self._last_error = str(exc)
                print(f"[music] playback error: {exc}", file=sys.stderr)

    def shutdown(self) -> None:
        """Stop the playback and the generator (call before pygame.quit)."""
        self._cancel.set()
        self._wake.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        if not self._closed:
            self._closed = True
            try:
                if pygame.mixer.get_init():
                    pygame.mixer.music.set_volume(0.0)
                    pygame.mixer.music.stop()
                    pygame.mixer.music.unload()
                    if self._channel_index is not None and \
                            self._channel_index < pygame.mixer.get_num_channels():
                        pygame.mixer.Channel(self._channel_index).stop()
            except pygame.error:
                pass
        if self._worker is not None and self._worker.is_alive() and \
                self._worker is not threading.current_thread():
            self._worker.join(timeout=1.0)
        self._layer = self._silent = None
        self._on_channel = None
        for path in self._temp_files:
            try:
                os.remove(path)
            except OSError:
                pass
        self._temp_files.clear()

    # -- generation -----------------------------------------------------------
    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_main, name="music-generator",
                                            daemon=True)
            self._worker.start()
        self._wake.set()

    def _worker_main(self) -> None:
        self.cache.cleanup()
        while not self._cancel.is_set():
            if not self._generate_next():
                # nothing to do: sleep until the mood / volume changes
                self._wake.wait(1.0)
                self._wake.clear()

    def _generate_next(self) -> bool:
        """Provide the most urgent missing piece (cache or synthesis). Returns
        False when there was nothing to do."""
        todo = self.wanted()
        if not todo:
            return False
        name = todo[0]
        try:
            path = self.cache.path(name)
            if not self.cache.valid(name):
                t0 = time.perf_counter()
                done = self._render_in_process(name) if self._use_process else None
                if done is not None:
                    path, stats = done
                else:
                    self.pacer.work = 0.0
                    pcm, stats = self._render(name, self.pacer)
                    stats = dict(stats, busy=round(self.pacer.work, 2))
                    try:
                        path = self.cache.store(name, pcm)
                    except OSError:
                        path = self._store_temp(name, pcm)
                    del pcm
                self.stats[name] = dict(stats, wall=round(time.perf_counter() - t0, 2))
            layer = None
            if name not in STREAMS:
                layer = pygame.mixer.Sound(file=path)
            with self._lock:
                self.ready[name] = path
                if layer is not None:
                    self._layer = layer
        except GenerationCancelled:
            return False
        except Exception as exc:          # never take the game down for music
            with self._lock:
                self.failed[name] = f"{exc.__class__.__name__}: {exc}"
            print(f"[music] cannot provide '{name}': {exc}", file=sys.stderr)
        return True

    def _child_command(self, name: str, fallback: str) -> List[str]:
        """Command line of a generator process for piece ``name``."""
        args = [name, self.cache.dir, fallback]
        if getattr(sys, "frozen", False):          # the packaged game (see main.py)
            return [sys.executable, "--compose-music"] + args
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "from wasteland.music import compose_main; "
                "sys.exit(compose_main(sys.argv[2:]))")
        return [sys.executable, "-c", code, root] + args

    def _render_in_process(self, name: str) -> Optional[Tuple[str, dict]]:
        """Synthesise ``name`` in a child process and wait for it (waiting
        holds no GIL). Returns (WAV path, stats), or None - and from then on
        the thread synthesises itself - when no child process works here.
        Raises :class:`GenerationCancelled` on shutdown."""
        fallback = os.path.join(tempfile.gettempdir(),
                                f"wasteland_music_{name}_{os.getpid()}_{id(self):x}.wav")
        env = dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT="1")
        try:
            proc = subprocess.Popen(
                self._child_command(name, fallback), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env,
                creationflags=0x08000000 if os.name == "nt" else 0)   # CREATE_NO_WINDOW
        except (OSError, ValueError) as exc:
            return self._no_process(f"cannot start it ({exc})")
        self._proc = proc
        _CHILDREN.add(proc)
        t0 = time.perf_counter()
        err = b""
        try:
            while True:
                if self._cancel.is_set():
                    raise GenerationCancelled()
                try:
                    err = proc.communicate(timeout=0.1)[1] or b""
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.communicate(timeout=1.0)
                except (subprocess.TimeoutExpired, OSError, ValueError):
                    pass
            self._proc = None
        stats = {"busy": round(time.perf_counter() - t0, 2), "process": True}
        if proc.returncode == 0:
            if self.cache.valid(name):
                return self.cache.path(name), stats
            if os.path.exists(fallback):              # the cache is not writable
                self._temp_files.append(fallback)
                return fallback, stats
        tail = err.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        return self._no_process(f"exit code {proc.returncode} {tail[0]}".strip())

    def _no_process(self, why: str) -> None:
        """Give up on generator processes: the thread synthesises from now on."""
        self._use_process = False
        print(f"[music] generator process failed: {why}; composing in a thread",
              file=sys.stderr)
        return None

    def _store_temp(self, name: str, pcm: array) -> str:
        """Fallback when the cache is not writable: a temporary file that is
        deleted on shutdown."""
        fd, path = tempfile.mkstemp(prefix=f"wasteland_music_{name}_", suffix=".wav")
        os.close(fd)
        self._temp_files.append(path)
        _write_wav(path, pcm)
        return path

    # -- playback (main thread) -------------------------------------------------
    def _update_stream(self, dt: float, target: Optional[str]) -> None:
        music = pygame.mixer.music
        if self.stream is not None and self.stream != target:
            # fade the current piece out before switching / stopping
            self._stream_gain -= dt / self.FADE_OUT
            if self._stream_gain <= 0.0:
                self._stream_gain = 0.0
                music.stop()
                music.unload()
                self.stream = None
            return
        if self.stream is None:
            if target is None:
                return
            try:
                music.load(self.ready[target])
                music.set_volume(0.0)
                music.play(loops=-1)
            except pygame.error as exc:     # unreadable file: give up on this piece
                with self._lock:
                    self.ready.pop(target, None)
                    self.failed[target] = str(exc)
                print(f"[music] cannot play '{target}': {exc}", file=sys.stderr)
                return
            self.stream = target
            self._stream_gain = 0.0
            return
        self._stream_gain = min(1.0, self._stream_gain + dt / self.FADE_IN)
        if not music.get_busy():
            # somebody stopped the music: start again, fading in
            music.play(loops=-1)
            self._stream_gain = 0.0

    def _channel(self) -> "pygame.mixer.Channel":
        """Our own channel above the effects' channels, claimed on first use
        (and again if the channel count was lowered since)."""
        total = pygame.mixer.get_num_channels()
        if self._channel_index is None or self._channel_index >= total:
            pygame.mixer.set_num_channels(total + 1)
            self._channel_index = total
            self._on_channel = None
        return pygame.mixer.Channel(self._channel_index)

    def _silence(self) -> "pygame.mixer.Sound":
        """A short silent loop that keeps our channel busy, so no effect
        (``Sound.play`` / ``find_channel``) ever lands on it."""
        if self._silent is None:
            freq, _size, chans = pygame.mixer.get_init()
            self._silent = pygame.mixer.Sound(buffer=bytes(2 * chans * max(1, freq // 10)))
        return self._silent

    def _layer_wanted(self) -> bool:
        return self._layer is not None and self.stream == "calm" and \
            self.mood in ("calm", "combat") and self.volume > 0.0

    def _update_layer(self, dt: float) -> None:
        want = self._layer_wanted()
        target = 1.0 if want and self.mood == "combat" else 0.0
        if self.stream != "calm":
            self._combat_gain = 0.0          # it faded out together with the calm bed
        elif self._combat_gain < target:
            self._combat_gain = min(target, self._combat_gain + dt / self.COMBAT_IN)
        elif self._combat_gain > target:
            self._combat_gain = max(target, self._combat_gain - dt / self.COMBAT_OUT)
        if self._channel_index is None and not want:
            return                       # never needed a channel yet
        ch = self._channel()
        # the layer loops all game long (silent while calm) so it stays in
        # time; otherwise a silent loop keeps the channel reserved for us
        play = "layer" if want or self._combat_gain > 0.0 else "silence"
        if play != self._on_channel or not ch.get_busy():
            ch.set_volume(0.0)
            ch.play(self._layer if play == "layer" else self._silence(), loops=-1)
            ch.set_volume(0.0)
            self._on_channel = play

    def _apply_volumes(self, dt: float) -> None:
        d = self.duck
        k = min(1.0, dt / 0.4) if dt > 0 else 1.0
        self._duck_level += (d - self._duck_level) * k
        base = self.volume * self._duck_level
        cg = _smooth(self._combat_gain)
        sg = _smooth(self._stream_gain)
        if self.stream is not None:
            level = self.LEVEL.get(self.stream, 1.0)
            under = 1.0 - (1.0 - self.CALM_UNDER_COMBAT) * cg if self.stream == "calm" else 1.0
            pygame.mixer.music.set_volume(min(1.0, base * level * sg * under))
        if self._on_channel == "layer":
            self._channel().set_volume(min(1.0, base * self.LEVEL["combat"] * cg * sg))

    # -- introspection (HUD / tests) ------------------------------------------
    def levels(self) -> Dict[str, float]:
        """Current fade levels 0..1 of the stream and the combat layer."""
        return {"stream": self._stream_gain, "combat": self._combat_gain,
                "duck": self._duck_level}
