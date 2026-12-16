"""Synthesised sound effects (no audio files).

Every sound is generated once at start-up in pure Python (``array`` of signed
16-bit samples -> ``pygame.mixer.Sound(buffer=...)``). :class:`SoundManager`
maps world events to sounds, throttles rapid repeats, attenuates sounds far
from the camera and silently does nothing when the mixer is unavailable.
"""
from __future__ import annotations

import math
import random
import sys
import time
from array import array
from typing import Callable, Dict, List, Optional, Tuple

import pygame

from . import data

RATE = 22050

#: minimum seconds between two plays of the same sound
_MIN_GAP = {"mg": 0.05, "rifle": 0.06, "autocannon": 0.07, "flak": 0.08, "cannon": 0.12,
            "rocket": 0.1, "explosion_small": 0.06, "explosion_medium": 0.1,
            "explosion_large": 0.15, "click": 0.03, "unit_ready": 0.4, "complete": 0.5,
            "placed": 0.2, "alert": 2.0, "error": 0.6, "power_down": 2.0, "heal": 0.5,
            "impact": 0.05, "salvo": 0.5, "bomb_whistle": 0.25, "bomb": 0.12, "winch": 0.6,
            "clunk": 0.3, "repair": 0.8, "repaired": 0.6, "reloaded": 0.6, "radar_on": 1.0,
            "radar_off": 1.0, "cash": 0.3, "switch_on": 0.2, "switch_off": 0.2,
            "research": 1.0, "sonar": 1.0, "beacon": 0.5, "mark": 0.4, "hydraulic": 0.5,
            "alarm": 3.0, "tick": 1.0, "crush": 0.12, "zap": 0.1, "dry_fire": 1.0}
#: maximum simultaneous instances of one sound
_MAX_VOICES = {"mg": 4, "rifle": 4, "autocannon": 3, "flak": 3, "cannon": 3, "rocket": 3,
               "explosion_small": 3, "explosion_medium": 3, "explosion_large": 3, "impact": 3,
               "bomb": 4, "bomb_whistle": 3, "crush": 3, "zap": 3}
_DEFAULT_GAP = 0.08
_DEFAULT_VOICES = 2
#: per-sound base loudness
_GAIN = {"mg": 0.45, "rifle": 0.4, "autocannon": 0.55, "flak": 0.55, "cannon": 0.8,
         "rocket": 0.6, "explosion_small": 0.6, "explosion_medium": 0.8,
         "explosion_large": 1.0, "click": 0.5, "unit_ready": 0.55, "complete": 0.6,
         "placed": 0.6, "alert": 0.6, "error": 0.5, "power_down": 0.6, "impact": 0.4,
         "salvo": 0.8, "bomb_whistle": 0.35, "bomb": 1.0, "winch": 0.5, "clunk": 0.6,
         "repair": 0.45, "repaired": 0.55, "reloaded": 0.5, "radar_on": 0.5, "radar_off": 0.5,
         "cash": 0.55, "switch_on": 0.45, "switch_off": 0.45, "research": 0.6, "sonar": 0.5,
         "beacon": 0.45, "mark": 0.45, "hydraulic": 0.55, "alarm": 0.55, "tick": 0.4,
         "crush": 0.7, "zap": 0.5, "dry_fire": 0.5}

_WARHEAD_SOUND = {"mg": "mg", "autocannon": "autocannon", "cannon": "cannon",
                  "rocket": "rocket", "flak": "flak", "he": "rocket"}
#: impact sounds by warhead (bombs have their own "bomb_explode" event)
_IMPACT_SOUND = {"cannon": ("impact", 0.7), "rocket": ("impact", 0.7),
                 "he": ("explosion_small", 0.8)}


# ---------------------------------------------------------------------------
# synthesis helpers (pure Python, run once)
# ---------------------------------------------------------------------------

def _env(n: int, attack: float, decay_pow: float = 2.0) -> List[float]:
    """Attack/decay envelope of n samples."""
    a = max(1, int(attack * RATE))
    out = []
    for i in range(n):
        if i < a:
            out.append(i / a)
        else:
            t = (i - a) / max(1, n - a)
            out.append((1.0 - t) ** decay_pow)
    return out


def _noise(rng: random.Random, n: int) -> List[float]:
    r = rng.random
    return [r() * 2.0 - 1.0 for _ in range(n)]


def _lowpass(x: List[float], k: float) -> List[float]:
    """One-pole low-pass; k in (0, 1], smaller = darker."""
    out = []
    y = 0.0
    for v in x:
        y += (v - y) * k
        out.append(y)
    return out


def _sweep_lowpass(x: List[float], k0: float, k1: float) -> List[float]:
    out = []
    y = 0.0
    n = max(1, len(x) - 1)
    for i, v in enumerate(x):
        k = k0 + (k1 - k0) * i / n
        y += (v - y) * k
        out.append(y)
    return out


def _normalize(x: List[float], peak: float = 0.9) -> List[float]:
    m = max((abs(v) for v in x), default=0.0)
    if m <= 1e-9:
        return x
    g = peak / m
    return [v * g for v in x]


def _tone(freq: float, n: int, shape: str = "sine", phase: float = 0.0) -> List[float]:
    out = []
    w = 2 * math.pi * freq / RATE
    for i in range(n):
        p = phase + w * i
        if shape == "square":
            out.append(1.0 if math.sin(p) >= 0 else -1.0)
        elif shape == "tri":
            out.append(2.0 / math.pi * math.asin(math.sin(p)))
        else:
            out.append(math.sin(p))
    return out


def _mul(a: List[float], b: List[float]) -> List[float]:
    return [x * y for x, y in zip(a, b)]


def _add(a: List[float], b: List[float], gb: float = 1.0) -> List[float]:
    n = max(len(a), len(b))
    out = [0.0] * n
    for i, v in enumerate(a):
        out[i] += v
    for i, v in enumerate(b):
        out[i] += v * gb
    return out


def _concat(*parts: List[float]) -> List[float]:
    out: List[float] = []
    for p in parts:
        out.extend(p)
    return out


def _silence(sec: float) -> List[float]:
    return [0.0] * int(sec * RATE)


def _gunshot(rng, dur: float, k: float, body_hz: float, body: float) -> List[float]:
    n = int(dur * RATE)
    x = _mul(_lowpass(_noise(rng, n), k), _env(n, 0.001, 4.0))
    thump = _mul(_tone(body_hz, n), _env(n, 0.001, 6.0))
    return _normalize(_add(x, thump, body))


def _boom(rng, dur: float, k: float, hz: float, crack: float) -> List[float]:
    n = int(dur * RATE)
    rumble = _mul(_sweep_lowpass(_noise(rng, n), k, k * 0.25), _env(n, 0.004, 2.2))
    low = []
    for i in range(n):
        f = hz * (1.0 - 0.5 * i / n)
        low.append(math.sin(2 * math.pi * f * i / RATE))
    low = _mul(low, _env(n, 0.002, 3.0))
    sharp = _mul(_noise(rng, n), _env(n, 0.0005, 40.0))
    return _normalize(_add(_add(_normalize(rumble), low, 0.8), sharp, crack))


def _chime(notes: List[Tuple[float, float]], shape: str = "sine") -> List[float]:
    out: List[float] = []
    for hz, dur in notes:
        n = int(dur * RATE)
        t = _add(_tone(hz, n, shape), _tone(hz * 2.0, n), 0.25)
        out.extend(_mul(t, _env(n, 0.005, 1.6)))
    return _normalize(out, 0.7)


def synthesize_all(seed: int = 99) -> Dict[str, List[float]]:
    """All game sounds as float sample lists in [-1, 1] (mono, ``RATE`` Hz)."""
    rng = random.Random(seed)
    s: Dict[str, List[float]] = {}
    s["mg"] = _gunshot(rng, 0.09, 0.55, 140, 0.4)
    s["rifle"] = _gunshot(rng, 0.11, 0.45, 180, 0.3)
    s["autocannon"] = _gunshot(rng, 0.16, 0.3, 90, 0.8)
    s["flak"] = _concat(_gunshot(rng, 0.12, 0.35, 110, 0.6),
                        _mul(_lowpass(_noise(rng, int(0.12 * RATE)), 0.5),
                             _env(int(0.12 * RATE), 0.01, 3.0)))
    s["cannon"] = _boom(rng, 0.55, 0.22, 70, 0.5)
    # rocket: filtered noise whoosh with a swelling envelope
    n = int(0.6 * RATE)
    whoosh = _sweep_lowpass(_noise(rng, n), 0.05, 0.35)
    env = [math.sin(math.pi * min(1.0, i / n * 1.2)) ** 1.5 for i in range(n)]
    s["rocket"] = _normalize(_add(_mul(whoosh, env),
                                  _mul(_noise(rng, n), _env(n, 0.001, 30.0)), 0.3))
    s["explosion_small"] = _boom(rng, 0.5, 0.25, 90, 0.3)
    s["explosion_medium"] = _boom(rng, 0.9, 0.18, 60, 0.35)
    s["explosion_large"] = _boom(rng, 1.5, 0.12, 45, 0.4)
    s["impact"] = _gunshot(rng, 0.07, 0.25, 70, 0.5)
    n = int(0.03 * RATE)
    s["click"] = _normalize(_mul(_add(_tone(1800, n, "tri"), _tone(900, n), 0.5),
                                 _env(n, 0.001, 3.0)), 0.6)
    s["unit_ready"] = _chime([(659.3, 0.12), (987.8, 0.24)])
    s["complete"] = _chime([(523.3, 0.1), (659.3, 0.1), (784.0, 0.1), (1046.5, 0.3)])
    s["placed"] = _normalize(_concat(_boom(rng, 0.18, 0.3, 110, 0.2)), 0.7)
    s["alert"] = _normalize(_concat(_mul(_tone(880, int(0.16 * RATE), "square"),
                                         _env(int(0.16 * RATE), 0.005, 0.6)),
                                    _silence(0.04),
                                    _mul(_tone(660, int(0.22 * RATE), "square"),
                                         _env(int(0.22 * RATE), 0.005, 0.8))), 0.35)
    n = int(0.25 * RATE)
    s["error"] = _normalize(_mul(_add(_tone(140, n, "square"), _tone(147, n, "square")),
                                 _env(n, 0.005, 0.7)), 0.3)
    n = int(0.7 * RATE)
    down = []
    ph = 0.0
    for i in range(n):
        ph += 2 * math.pi * (420 - 300 * i / n) / RATE
        down.append(math.sin(ph))
    s["power_down"] = _normalize(_mul(down, _env(n, 0.01, 1.2)), 0.45)
    s["heal"] = _chime([(880.0, 0.08), (1174.7, 0.12)], "tri")
    # -- content update ----------------------------------------------------
    # salvo: eight rocket launches in quick succession
    one = s["rocket"][:int(0.35 * RATE)]
    salvo: List[float] = []
    for i in range(8):
        salvo = _add(salvo, _silence(0.07 * i) + one, 0.8)
    s["salvo"] = _normalize(salvo)
    # falling bomb: a descending whistle
    n = int(0.65 * RATE)
    ph = 0.0
    whistle = []
    for i in range(n):
        ph += 2 * math.pi * (1500 - 900 * i / n) / RATE
        whistle.append(math.sin(ph))
    env = [min(1.0, i / (0.15 * RATE)) * (1.0 - 0.4 * i / n) for i in range(n)]
    s["bomb_whistle"] = _normalize(_add(_mul(whistle, env),
                                        _mul(_lowpass(_noise(rng, n), 0.3), env), 0.15), 0.5)
    # heavy bomb: a deep, long boom with a sharp crack
    s["bomb"] = _boom(rng, 1.6, 0.1, 38, 0.55)
    # winch: ratchet clicks over a motor hum
    n = int(0.55 * RATE)
    hum = _mul(_tone(95, n, "square"), [0.25] * n)
    clicks = [0.0] * n
    step = int(RATE / 28)
    for k in range(0, n - 200, step):
        burst = _mul(_noise(rng, 180), _env(180, 0.0005, 6.0))
        for j, v in enumerate(burst):
            clicks[k + j] += v
    s["winch"] = _normalize(_mul(_add(_lowpass(hum, 0.2), clicks, 0.7), _env(n, 0.02, 0.6)), 0.6)
    # clunk: a vehicle set down on the ground
    s["clunk"] = _normalize(_add(_boom(rng, 0.3, 0.3, 80, 0.2),
                                 _mul(_add(_tone(620, int(0.3 * RATE)), _tone(910, int(0.3 * RATE))),
                                      _env(int(0.3 * RATE), 0.001, 5.0)), 0.25), 0.7)
    # repair: three metallic wrench clanks
    ting = _mul(_add(_tone(2100, int(0.12 * RATE)), _tone(3150, int(0.12 * RATE)), 0.5),
                _env(int(0.12 * RATE), 0.001, 4.0))
    knock = _mul(_lowpass(_noise(rng, int(0.04 * RATE)), 0.4), _env(int(0.04 * RATE), 0.001, 3.0))
    s["repair"] = _normalize(_concat(_add(ting, knock, 0.8), _silence(0.06), ting, _silence(0.08),
                                     _add(ting, knock, 0.6)), 0.6)
    s["repaired"] = _chime([(659.3, 0.08), (880.0, 0.08), (1318.5, 0.18)], "tri")
    s["reloaded"] = _normalize(_concat(knock, _silence(0.05), knock,
                                       _chime([(987.8, 0.07), (1318.5, 0.12)])), 0.6)
    s["radar_on"] = _chime([(523.3, 0.07), (784.0, 0.07), (1046.5, 0.07), (1568.0, 0.2)], "tri")
    n1, n2 = int(0.14 * RATE), int(0.3 * RATE)
    s["radar_off"] = _normalize(_concat(_mul(_tone(660, n1, "square"), _env(n1, 0.005, 0.8)),
                                        _silence(0.03),
                                        _mul(_tone(330, n2, "square"), _env(n2, 0.005, 1.4))), 0.3)
    # -- feature update 3 --------------------------------------------------
    # cash register: a drawer knock and two bright bell tones
    bell = _chime([(1568.0, 0.06), (2093.0, 0.2)], "tri")
    s["cash"] = _normalize(_add(bell, knock, 0.6), 0.6)
    # power switch: a relay click and a short rising / falling blip
    n = int(0.18 * RATE)
    for name, f0, f1 in (("switch_on", 300, 700), ("switch_off", 650, 220)):
        ph, blip = 0.0, []
        for i in range(n):
            ph += 2 * math.pi * (f0 + (f1 - f0) * i / n) / RATE
            blip.append(math.sin(ph))
        s[name] = _normalize(_concat(knock, _mul(blip, _env(n, 0.01, 1.5))), 0.5)
    s["research"] = _chime([(392.0, 0.09), (523.3, 0.09), (659.3, 0.09), (784.0, 0.09),
                            (1046.5, 0.35)], "tri")
    # sonar ping with an echo (recon)
    n = int(0.9 * RATE)
    ping = _mul(_tone(1250, n), _env(n, 0.002, 4.0))
    s["sonar"] = _normalize(_add(ping, _silence(0.28) + ping[:n - int(0.28 * RATE)], 0.35), 0.5)
    # scanner beacon: two short beeps
    n = int(0.07 * RATE)
    beep = _mul(_tone(1760, n, "tri"), _env(n, 0.003, 1.0))
    s["beacon"] = _normalize(_concat(knock, _silence(0.05), beep, _silence(0.06), beep), 0.5)
    # artillery mark: a quick rising double chirp
    s["mark"] = _chime([(1318.5, 0.05), (1760.0, 0.05), (1318.5, 0.05), (1760.0, 0.1)], "tri")
    # hydraulics (fortify): a hissing noise sweep over a low motor
    n = int(0.6 * RATE)
    hiss = _sweep_lowpass(_noise(rng, n), 0.4, 0.08)
    motor = _mul(_tone(70, n, "square"), [0.3] * n)
    s["hydraulic"] = _normalize(_mul(_add(hiss, _lowpass(motor, 0.15), 0.8),
                                     _env(n, 0.05, 0.9)), 0.55)
    # sabotage alarm: a two-tone siren
    part = []
    for f in (950, 700, 950, 700):
        m = int(0.14 * RATE)
        part = _concat(part, _mul(_tone(f, m, "square"), _env(m, 0.005, 0.4)))
    s["alarm"] = _normalize(part, 0.35)
    # charge timer: soft ticks
    m = int(0.02 * RATE)
    tk = _mul(_tone(2400, m), _env(m, 0.001, 2.0))
    s["tick"] = _normalize(_concat(tk, _silence(0.2), tk, _silence(0.2), tk), 0.4)
    # crush: a dull crunch
    n = int(0.25 * RATE)
    crunch = _mul(_lowpass(_noise(rng, n), 0.25), _env(n, 0.002, 2.5))
    s["crush"] = _normalize(_add(crunch, _boom(rng, 0.25, 0.3, 60, 0.1), 0.6), 0.7)
    # trophy intercept: an electric zap and a small pop
    n = int(0.12 * RATE)
    zap = _mul(_mul(_tone(3200, n, "square"), _noise(rng, n)), _env(n, 0.001, 2.0))
    s["zap"] = _normalize(_concat(zap, _boom(rng, 0.18, 0.35, 120, 0.3)), 0.5)
    # out of ammo: two dry trigger clicks
    m = int(0.025 * RATE)
    dry = _mul(_lowpass(_noise(rng, m), 0.6), _env(m, 0.001, 3.0))
    s["dry_fire"] = _normalize(_concat(dry, _silence(0.12), dry), 0.5)
    return s


def to_pcm16(samples: List[float], channels: int = 1, gain: float = 1.0) -> bytes:
    """Float samples -> interleaved signed 16-bit native-endian PCM bytes."""
    g = 32767.0 * gain
    mono = array("h", (int(max(-1.0, min(1.0, v)) * g) for v in samples))
    if channels == 1:
        return mono.tobytes()
    out = array("h", [0]) * (len(mono) * channels)
    for c in range(channels):
        out[c::channels] = mono
    return out.tobytes()


def _resample(samples: List[float], src: int, dst: int) -> List[float]:
    if src == dst or not samples:
        return samples
    n = max(1, int(len(samples) * dst / src))
    k = src / dst
    last = len(samples) - 1
    return [samples[min(last, int(i * k))] for i in range(n)]


# ---------------------------------------------------------------------------
# manager
# ---------------------------------------------------------------------------

def _volume(v, default: float) -> float:
    """``v`` clamped to 0..1; ``default`` for anything that is not a finite number."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, v)) if math.isfinite(v) else default


class SoundManager:
    """Plays synthesised effects for world events.

    ``SoundManager(volume)`` initialises the mixer if needed; when that fails
    every method silently does nothing (``enabled`` is False).

    Set ``listener`` to the camera's world rect (``pygame.Rect``) to get
    distance attenuation; ``human_pid`` selects whose notifications
    (unit ready, construction complete, ...) are voiced.
    """

    def __init__(self, volume: float = 0.6, enabled: bool = True,
                 clock: Callable[[], float] = time.perf_counter):
        self.volume = _volume(volume, 0.6)
        self.enabled = False
        self.sounds: Dict[str, "pygame.mixer.Sound"] = {}
        self.human_pid = 0
        self.listener: Optional[pygame.Rect] = None
        self._clock = clock
        self._last: Dict[str, float] = {}
        self._active: Dict[str, List[Tuple[float, float]]] = {}
        self._lengths: Dict[str, float] = {}
        if enabled:
            self._init()

    def _init(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.pre_init(RATE, -16, 2, 512)
                pygame.mixer.init()
            spec = pygame.mixer.get_init()
            if not spec:
                return
            freq, size, channels = spec
            if size != -16:
                return
            pygame.mixer.set_num_channels(32)
            raw = synthesize_all()
            for name, samples in raw.items():
                pcm = to_pcm16(_resample(samples, RATE, freq), channels, _GAIN.get(name, 0.6))
                self.sounds[name] = pygame.mixer.Sound(buffer=pcm)
                self._lengths[name] = len(samples) / RATE
            self.enabled = True
        except Exception as exc:       # no audio device, broken driver, ...
            self.sounds.clear()
            self.enabled = False
            print(f"[sound] disabled: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------
    def set_volume(self, v: float) -> None:
        """Master effects volume 0..1."""
        self.volume = _volume(v, self.volume)

    def _attenuation(self, x: Optional[float], y: Optional[float]) -> float:
        lr = self.listener
        if lr is None or x is None or y is None:
            return 1.0
        cx, cy = lr.center
        half = max(lr.w, lr.h) * 0.5
        d = math.hypot(x - cx, y - cy)
        if d <= half:
            return 1.0
        if d >= half * 3.0:
            return 0.0
        return 1.0 - (d - half) / (half * 2.0)

    def play(self, name: str, volume: float = 1.0, x: Optional[float] = None,
             y: Optional[float] = None) -> bool:
        """Play a sound by name (throttled). Returns True if it was started."""
        if not self.enabled or self.volume <= 0.0:
            return False
        snd = self.sounds.get(name)
        if snd is None:
            return False
        vol = volume * self.volume * self._attenuation(x, y)
        if vol <= 0.02:
            return False
        now = self._clock()
        if now - self._last.get(name, -1e9) < _MIN_GAP.get(name, _DEFAULT_GAP):
            return False
        active = [(t, ln) for (t, ln) in self._active.get(name, []) if now - t < ln]
        if len(active) >= _MAX_VOICES.get(name, _DEFAULT_VOICES):
            self._active[name] = active
            return False
        try:
            ch = snd.play()
        except Exception:
            return False
        if ch is None:
            return False
        try:
            ch.set_volume(min(1.0, vol))
        except Exception:
            pass
        self._last[name] = now
        active.append((now, self._lengths.get(name, 0.3)))
        self._active[name] = active
        return True

    def handle(self, event: dict) -> None:
        """Voice one world event (unknown types are ignored)."""
        if not self.enabled:
            return
        t = event.get("type")
        try:
            if t == "shot":
                w = data.WEAPONS.get(event.get("weapon"))
                if w is None:
                    return
                name = _WARHEAD_SOUND.get(w.warhead, "mg")
                if w.id == "rifle":
                    name = "rifle"
                self.play(name, 1.0, event.get("x"), event.get("y"))
            elif t == "explosion":
                size = event.get("size", "medium")
                self.play(f"explosion_{size}", 1.0, event.get("x"), event.get("y"))
            elif t == "impact":
                snd = _IMPACT_SOUND.get(event.get("warhead"))
                if snd is not None:
                    self.play(snd[0], snd[1], event.get("x"), event.get("y"))
            elif t == "salvo":
                self.play("salvo", 1.0, event.get("x"), event.get("y"))
            elif t == "bomb_drop":
                self.play("bomb_whistle", 1.0, event.get("x"), event.get("y"))
            elif t == "bomb_explode":
                self.play("bomb", 1.0, event.get("x"), event.get("y"))
            elif t == "pickup":
                self.play("winch", 1.0, event.get("x"), event.get("y"))
            elif t == "unload":
                self.play("clunk", 1.0, event.get("x"), event.get("y"))
            elif t == "crush":
                self.play("crush", 1.0, event.get("x"), event.get("y"))
            elif t == "intercept":
                self.play("zap", 1.0, event.get("x"), event.get("y"))
            elif t == "sabotage_started":
                if event.get("owner") == self.human_pid:
                    self.play("alarm")                  # an enemy plants a charge
                elif event.get("pid") == self.human_pid:
                    self.play("tick", 1.0, event.get("x"), event.get("y"))
            elif event.get("pid") != self.human_pid:
                return
            elif t == "repair_started":
                self.play("repair", 1.0, event.get("x"), event.get("y"))
            elif t == "repair_finished":
                self.play("repaired")
            elif t == "reloaded":
                self.play("reloaded")
            elif t == "radar":
                self.play("radar_on" if event.get("online") else "radar_off")
            elif t == "unit_ready":
                self.play("unit_ready")
            elif t == "building_complete":
                if event.get("role") != data.WALL_ROLE:     # wall segments stay quiet
                    self.play("complete")
            elif t == "building_placed":
                self.play("placed")
            elif t == "under_attack":
                self.play("alert")
            elif t in ("insufficient_oil", "cannot_build", "unload_failed", "no_rearm_pad",
                       "repair_aborted"):
                self.play("error")
            elif t == "low_power":
                self.play("power_down")
            elif t == "sold":
                self.play("cash")
            elif t == "building_toggled":
                self.play("switch_on" if event.get("enabled") else "switch_off")
            elif t == "research_complete":
                self.play("research")
            elif t in ("research_started", "research_cancelled"):
                self.play("click")
            elif t == "recon":
                self.play("sonar")
            elif t == "scanner_drop":
                self.play("beacon", 1.0, event.get("x"), event.get("y"))
            elif t == "mark":
                self.play("mark")
            elif t == "fortify":
                if event.get("state") in ("deploying", "undeploying"):
                    self.play("hydraulic", 1.0, event.get("x"), event.get("y"))
            elif t == "ammo_empty":
                self.play("dry_fire")
            elif t == "heli_mode":
                self.play("clunk")
            elif t == "wall_placed":
                self.play("placed")
            elif t in ("building_repaired", "field_repaired"):
                self.play("repaired")
            elif t == "cannot_move":
                self.play("error")
        except (TypeError, ValueError, KeyError):
            pass

    def stop_all(self) -> None:
        if self.enabled:
            try:
                pygame.mixer.stop()
            except Exception:
                pass
