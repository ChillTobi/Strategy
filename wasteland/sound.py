"""Synthesised sound effects (no audio files, no samples).

Every effect is ORIGINAL and procedurally synthesised in pure Python (stdlib
``math`` / ``random`` / ``array`` only, no numpy, no third-party recordings),
so the audio is part of this project and needs no extra licence.

Layout
------
* DSP helpers (one-pole / biquad filters, envelopes, tone sweeps, a cheap
  diffuse "room" tail, echoes, soft saturation) and the recipes built from
  them: gunshots, cannons, blasts, rockets, whistles, fire, engines and rotors
  (seamless loops), radio voices and death cries (formant synthesis), plus the
  UI chimes.
* :func:`synthesize_variants` renders every sound as 1-4 VARIANTS (different
  noise seeds and small pitch offsets) so repeats never sound identical.
* The bank (:func:`build_bank`): int16 PCM of all variants.  Synthesis takes
  a few seconds, so the bank is cached in ``<user dir>/cache`` (versioned and
  checksummed - a missing, stale or corrupt file is simply rebuilt) and can be
  built in a background thread (``SoundManager(background=True)``).
* :class:`SoundManager` maps world events to sounds: random variant and
  volume, stereo panning by screen x, distance attenuation, throttling,
  per-sound and per-category voice limits with priorities (explosions >
  cannons > rockets > small arms; the oldest voice of a full category is
  stolen), a bus limiter that keeps the summed level below clipping and ducks
  small arms under big blasts, a ~2 s engine / rotor burst when vehicles or
  helicopters near the camera are sent to a new position (one mixer channel
  per engine class, not per unit; no continuous engine or rotor bed) and
  radio acknowledgements of the player's orders.
"""
from __future__ import annotations

import json
import math
import os
import random
import struct
import sys
import threading
import time
import zlib
from array import array
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

from . import data, gunship
from .settings import TILE

#: synthesis sample rate (Hz); the bank is resampled if the mixer runs at another rate
RATE = 44100
#: bump whenever a recipe changes: invalidates the PCM cache
SYNTH_VERSION = 24
SEED = 99
CACHE_DIR = "cache"
_CACHE_MAGIC = b"WLSFX1"
TAU = 2.0 * math.pi
_SQRT2 = math.sqrt(2.0)
#: normalisation peak of every sound (-1 dBFS headroom)
PEAK = 0.89

#: minimum seconds between two plays of the same sound
_MIN_GAP = {"mg": 0.05, "rifle": 0.06, "pistol": 0.08, "heli_mg": 0.05, "autocannon": 0.07,
            "hq_cannon": 0.08, "flak": 0.08, "sniper": 0.3, "cannon": 0.12, "tank_cannon": 0.14,
            "tower_cannon": 0.14, "mortar": 0.2, "artillery": 0.16, "naval_cannon": 0.14, "heavy_rocket": 0.14,
            "torpedo": 0.3, "shell_burst": 0.08, "shell_whistle": 0.3, "rocket": 0.1, "guided_rocket": 0.1,
            "rocket_pods": 0.12, "salvo_rocket": 0.06, "rocket_hit": 0.06, "flak_burst": 0.06,
            "ricochet": 0.12, "explosion_small": 0.06, "explosion_medium": 0.1,
            "explosion_large": 0.15, "collapse": 0.4, "crumble": 0.15, "click": 0.03,
            "unit_ready": 0.4, "complete": 0.5, "build_complete": 0.5, "placed": 0.2, "alert": 2.0, "error": 0.6,
            "power_down": 2.0, "heal": 0.5, "impact": 0.05, "salvo": 0.5, "bomb_whistle": 0.25,
            "bomb": 0.12, "winch": 0.6, "clunk": 0.3, "repair": 0.8, "repaired": 0.6,
            "reloaded": 0.6, "radar_on": 1.0, "radar_off": 1.0, "cash": 0.3, "switch_on": 0.2,
            "switch_off": 0.2, "research": 1.0, "sonar": 1.0, "beacon": 0.5, "mark": 0.4,
            "hydraulic": 0.5, "alarm": 3.0, "tick": 1.0, "crush": 0.12, "zap": 0.1,
            "dry_fire": 1.0, "flame": 0.25, "barrel_throw": 0.3, "barrel_impact": 0.2,
            "crackle": 1.4, "ignite": 0.8, "fizzle": 0.8, "missile_launch": 1.0,
            "missile_incoming": 0.8, "missile_blast": 0.5, "missile_alarm": 3.0,
            "missile_ready": 1.0, "lock": 0.15, "death": 0.12, "burn_death": 0.3, "medic": 1.6, "wrench": 1.3,
            "construct": 2.2, "heli_land": 0.8, "heli_takeoff": 0.8, "prop_runup": 2.0, "prop_takeoff": 2.0, "rev_light": 0.3,
            "rev_truck": 0.3, "rev_heavy": 0.3, "rev_dozer": 0.3, "storm_gust": 3.0,
            "geiger_burst": 2.0, "uranium_charge": 1.0, "ship_horn": 1.0, "splash": 0.06,
            "ship_sink": 0.5, "sub_ping": 1.2, "sub_dive": 0.6, "sub_surface": 0.6}
#: maximum simultaneous instances of one sound
_MAX_VOICES = {"mg": 4, "rifle": 4, "pistol": 2, "heli_mg": 3, "autocannon": 3, "hq_cannon": 2,
               "flak": 3, "sniper": 2, "cannon": 3, "tank_cannon": 3, "tower_cannon": 2,
               "mortar": 3, "artillery": 3, "naval_cannon": 3, "heavy_rocket": 3,
               "shell_burst": 3, "rocket": 3, "guided_rocket": 3, "rocket_pods": 2, "salvo_rocket": 4,
               "rocket_hit": 3, "flak_burst": 3, "ricochet": 2, "explosion_small": 3,
               "explosion_medium": 3, "explosion_large": 3, "impact": 3, "bomb": 4,
               "bomb_whistle": 3, "crush": 3, "zap": 3, "barrel_impact": 3, "death": 3,
               "shell_whistle": 2, "crumble": 2, "splash": 4}
_DEFAULT_GAP = 0.08
_DEFAULT_VOICES = 2
#: per-sound base loudness (multiplies the channel volume)
_GAIN = {"mg": 0.42, "rifle": 0.38, "pistol": 0.3, "heli_mg": 0.4, "autocannon": 0.5,
         "hq_cannon": 0.55, "flak": 0.5, "sniper": 0.62, "cannon": 0.78, "tank_cannon": 0.85,
         "tower_cannon": 0.8, "mortar": 0.65, "artillery": 0.95, "naval_cannon": 0.88, "heavy_rocket": 0.8,
         "torpedo": 0.65, "shell_burst": 0.8, "shell_whistle": 0.4, "rocket": 0.7,
         "guided_rocket": 0.68, "rocket_pods": 0.68, "salvo_rocket": 0.5, "rocket_hit": 0.7, "flak_burst": 0.42,
         "ricochet": 0.3, "explosion_small": 0.6, "explosion_medium": 0.8,
         "explosion_large": 0.95, "collapse": 0.6, "crumble": 0.5, "click": 0.5,
         "unit_ready": 0.55, "complete": 0.6, "build_complete": 0.62, "placed": 0.6, "alert": 0.6, "error": 0.5,
         "power_down": 0.6, "heal": 0.5, "impact": 0.65, "salvo": 0.7, "bomb_whistle": 0.4,
         "bomb": 1.0, "winch": 0.5, "clunk": 0.6, "repair": 0.45, "repaired": 0.55,
         "reloaded": 0.5, "radar_on": 0.5, "radar_off": 0.5, "cash": 0.55, "switch_on": 0.45,
         "switch_off": 0.45, "research": 0.6, "sonar": 0.5, "beacon": 0.45, "mark": 0.45,
         "hydraulic": 0.55, "alarm": 0.55, "tick": 0.4, "crush": 0.95, "zap": 0.5,
         "dry_fire": 0.5, "flame": 0.55, "barrel_throw": 0.6, "barrel_impact": 0.8,
         "crackle": 0.4, "ignite": 0.8, "fizzle": 0.45, "missile_launch": 0.95,
         "missile_incoming": 0.55, "missile_blast": 1.0, "missile_alarm": 0.55,
         "missile_ready": 0.6, "lock": 0.45, "death": 0.5, "burn_death": 0.55, "medic": 0.4, "wrench": 0.4,
         "construct": 0.42, "heli_land": 0.55, "heli_takeoff": 0.55, "prop_runup": 0.6, "prop_takeoff": 0.7, "rev_light": 0.45,
         "rev_truck": 0.5, "rev_heavy": 0.55, "rev_dozer": 0.5, "storm_gust": 0.6,
         "geiger_burst": 0.45, "uranium_charge": 0.6, "ship_horn": 0.6, "splash": 0.5,
         "ship_sink": 0.85, "sub_ping": 0.6, "sub_dive": 0.7, "sub_surface": 0.75}
_VOICE_GAIN = 0.55          # radio acknowledgements (all "voice_*" sounds)

#: mixing categories: priority (higher wins a channel) and simultaneous voices
_CAT_PRIO = {"ui": 9, "alarm": 8, "boom": 7, "cannon": 6, "rocket": 5, "voice": 4, "gun": 3,
             "fx": 2, "engine": 1}
_CAT_VOICES = {"ui": 4, "alarm": 2, "boom": 6, "cannon": 5, "rocket": 5, "voice": 3, "gun": 7,
               "fx": 4, "engine": 2}
_CATEGORY: Dict[str, str] = {}
for _cat, _names in (
        ("alarm", ("alert", "alarm", "missile_alarm", "power_down")),
        ("boom", ("explosion_small", "explosion_medium", "explosion_large", "bomb",
                  "missile_blast", "barrel_impact", "ignite", "collapse", "missile_launch",
                  "ship_sink")),
        ("cannon", ("cannon", "tank_cannon", "tower_cannon", "naval_cannon", "artillery", "mortar",
                    "impact", "shell_burst", "shell_whistle",
                    "sniper", "crumble")),
        ("rocket", ("rocket", "guided_rocket", "heavy_rocket", "torpedo", "rocket_pods",
                    "salvo_rocket", "salvo",
                    "rocket_hit", "bomb_whistle", "missile_incoming", "barrel_throw")),
        ("gun", ("mg", "rifle", "pistol", "heli_mg", "autocannon", "hq_cannon", "flak",
                 "flak_burst", "ricochet", "flame")),
        ("voice", ("death", "burn_death")),
        ("fx", ("crackle", "crush", "zap", "fizzle", "medic", "wrench", "construct", "winch",
                "clunk", "repair", "hydraulic", "heli_land", "heli_takeoff", "prop_runup", "prop_takeoff",
                "dry_fire", "beacon", "tick", "splash", "sub_dive", "sub_surface")),
        ("engine", ("rev_light", "rev_truck", "rev_heavy", "rev_dozer", "ship_horn",
                    "sub_ping"))):
    for _n_ in _names:
        _CATEGORY[_n_] = _cat
#: at most this many one-shot voices at once (engine loops come on top)
_MAX_ONESHOTS = 24
_NUM_CHANNELS = 40
#: s of a frame a background load may spend creating mixer sounds
_LOAD_BUDGET = 0.006

#: bus limiter: the predicted peak of the mix is held at about this value
_LIMIT_LEVEL = 0.95
_LIMIT_RELEASE = 1.2        # gain recovery per second
#: weight of the coherent (worst case) sum in the peak prediction (rest: power sum)
_COHERENCE = 0.15
#: block length (s) of the stored peak envelopes
ENV_BLOCK = 0.02
#: small arms / fx are ducked to this factor right after a big blast starts
_DUCK = 0.6
_DUCK_TIME = 0.35

#: sound by weapon id (the soldier's rifle, the hawk's chin gun, ...)
_WEAPON_SOUND = {"rifle": "rifle", "sidearm": "pistol", "buggy_mg": "mg", "jeep_mg": "mg", "bastion_mg": "mg",
                 "heli_mg": "heli_mg", "hawk_cannon": "autocannon",
                 "tower_mg": "autocannon", "hq_machine_cannon": "hq_cannon", "aa_cannon": "flak",
                 "ifv_cannon": "hq_cannon", "shell_cannon": "cannon", "boat_cannon": "hq_cannon",
                 "tower_flak": "flak", "boat_flak": "flak", "sniper_rifle": "sniper", "truck_cannon": "artillery",
                 "heavy_cannon": "tank_cannon", "tower_cannon": "tower_cannon", "harbor_cannon": "naval_cannon",
                 "rocket_launcher": "rocket", "guided_rocket": "guided_rocket",
                 "rocket_pods": "rocket_pods", "ifv_rocket": "rocket", "salvo_rocket": "salvo_rocket",
                 "flamethrower": "flame", "tower_flame": "flame", "tank_flame": "flame",
                 "fire_barrel": "barrel_throw", "corvette_cannon": "naval_cannon",
                 "torpedo": "torpedo", "gunship_cannon": "tank_cannon",
                 "sub_rocket": "heavy_rocket",
                 "tank_rocket": "heavy_rocket", "tank_rocket_aa": "heavy_rocket",
                 "tank_rocket_dz_air": "heavy_rocket", "tank_rocket_dz_ground": "heavy_rocket",
                 "mutant_rifle": "rifle", "mortar_grenade": "mortar",
                 "aa_missile": "guided_rocket", "bomber_cannon": "autocannon"}
#: fallback by warhead for weapons not listed above
_WARHEAD_SOUND = {"mg": "mg", "autocannon": "autocannon", "ap": "autocannon", "cannon": "cannon", "shellcannon": "cannon",
                  "rocket": "rocket", "flak": "flak", "he": "salvo_rocket", "flame": "flame",
                  "fire": "barrel_throw", "firebomb": "barrel_throw", "sniper": "sniper", "torpedo": "torpedo"}
#: quietest a missile blast gets, however far from the camera (it shakes the map)
_BLAST_MIN_VOLUME = 0.35
#: impact sounds by warhead (bombs have their own "bomb_explode" event)
_IMPACT_SOUND = {"cannon": ("impact", 0.8), "rocket": ("rocket_hit", 0.75),
                 "he": ("explosion_small", 0.8), "mortar": ("explosion_small", 0.75)}
#: heavier shells and rockets burst louder than the rest of their warhead
_WEAPON_IMPACT = {"shell_cannon": ("explosion_small", 0.55), "truck_cannon": ("shell_burst", 0.9), "gunship_cannon": ("shell_burst", 0.7),
                  "tank_rocket": ("explosion_small", 0.95),
                  "tank_rocket_dz_ground": ("explosion_small", 0.95),
                  "torpedo": ("explosion_small", 0.9)}
#: bullet impacts sometimes ricochet
_RICOCHET_WARHEADS = ("mg", "autocannon", "ap", "sniper")
_RICOCHET_CHANCE = 0.12
#: a shell flying further than this many times its weapon's range is an
#: artillery strike (fortified cannon truck): an incoming whistle precedes it
_ARTILLERY_RANGE = 1.25
#: lobbed weapons whose shell always whistles in, at any distance (the Mortar Team, section 75)
_ALWAYS_WHISTLE = ("mortar_grenade",)
_WHISTLE_LEAD = 0.85

# -- looping engine / rotor beds --------------------------------------------
_LOOP_OF_ROLE = {"buggy": "loop_light", "aa_jeep": "loop_light", "patrol_jeep": "loop_light",
                 "cannon_truck": "loop_truck", "minelayer": "loop_truck", "scavenger": "loop_harvester", "rocket_truck": "loop_truck", "ifv": "loop_heavy",
                 "catapult_truck": "loop_truck", "flame_tank": "loop_truck", "light_tank": "loop_heavy", "heavy": "loop_heavy",
                 "bulldozer": "loop_dozer", "harvester": "loop_harvester", "oil_tanker": "loop_ship", "corvette": "loop_ship", "u_boat": "loop_sub",
                 "light_heli": "rotor_light", "heavy_heli": "rotor_heavy",
                 "gunship": "prop_plane", "bomber": "prop_plane"}
#: the sandstorm's wind bed (section 27): a loop like the engines, but its
#: level follows ``World.storm_level()`` instead of the units
STORM_LOOP = "storm_wind"
#: the radiation zones' Geiger counter (section 46): a loop whose level
#: follows the nearest zone (or uranium crate) the player sees near the camera
GEIGER_LOOP = "geiger"
#: ships (section 45 of main's naval update): a slow diesel under hull wash
SHIP_LOOP = "loop_ship"
#: the gunship's four propellers (section 79): a bed for as long as its engines run
PROP_LOOP = "prop_plane"
#: level of that bed by flight state; parked / refuelling: engines off
_PROP_LEVEL = {gunship.TAXI_OUT: 0.45, gunship.ROLL: 1.0, gunship.AIR: 1.0, gunship.RETURN: 1.0,
               gunship.HOLD: 1.0, gunship.FINAL: 0.8, gunship.ROLLIN: 0.6, gunship.TAXI_IN: 0.4,
               gunship.FIELD_IN: 1.0, gunship.FIELD_FINAL: 0.8, gunship.FIELD_ROLL: 0.6,
               gunship.FIELD_OUT: 1.0}
#: the U-Boat (section 82): no diesel and no horn - water pushed aside by the hull
SUB_LOOP = "loop_sub"
#: the oil tanker (section 83.2): its diesel mixed with the water it pushes
TANKER_LOOP = "loop_tanker"
#: the Raiders' Speed Boat (section 83.3): screaming outboards and spray
SPEEDBOAT_LOOP = "loop_speedboat"
#: ships that use the water bed instead of the diesel (user request)
_WATER_BED_ROLES = ()        # (the Corvette went back to its diesel, section 83.4)
LOOP_NAMES = ("loop_light", "loop_truck", "loop_heavy", "loop_dozer", "loop_harvester",
              SHIP_LOOP, SUB_LOOP, TANKER_LOOP, SPEEDBOAT_LOOP, "rotor_light", "rotor_heavy", PROP_LOOP, STORM_LOOP,
              GEIGER_LOOP)
_LOOP_GAIN = {"loop_light": 0.2, "loop_truck": 0.22, "loop_heavy": 0.28, "loop_dozer": 0.22,
              "loop_harvester": 0.16, SHIP_LOOP: 0.3, SUB_LOOP: 0.34, TANKER_LOOP: 0.32, SPEEDBOAT_LOOP: 0.26,
              "rotor_light": 0.26, "rotor_heavy": 0.32,
              PROP_LOOP: 0.5,
              STORM_LOOP: 0.42, GEIGER_LOOP: 0.3}
_LOOP_FADE = 1.6            # volume change per second (fade in / out)
#: section 14 (R6): rotors are no continuous bed any more - a helicopter given
#: a move order to a new position is heard for ROTOR_BURST s (the last
#: ROTOR_FADE s fading out); a group order plays one burst per rotor class
ROTOR_LOOPS = ("rotor_light", "rotor_heavy")
ROTOR_BURST = 2.0
#: engines work the same way since: every vehicle sent to a new position is
#: heard for ROTOR_BURST s (one burst per engine class for a group order), and
#: there is no engine bed while vehicles just keep driving
BURST_LOOPS = tuple(n for n in LOOP_NAMES if n not in (STORM_LOOP, GEIGER_LOOP, PROP_LOOP))
ROTOR_FADE = 0.8
#: a new burst of the same rotor class starts no sooner than this (s) after the last
ROTOR_RETRIGGER = 0.6
#: a new destination (px) closer than this to the old one is no new position
ROTOR_NEW_POS = 1.5 * TILE
#: helicopter orders that count as a move to a new position
_ROTOR_ORDERS = ("move", "attack_move", "unload", "pickup", "rearm", "land")
_AMBIENT_EVERY = 0.15       # s between two scans of the units near the camera
#: engine "rev" played when vehicles of this loop class are ordered to move
_REV_OF_LOOP = {"loop_light": "rev_light", "loop_truck": "rev_truck",
                "loop_heavy": "rev_heavy", "loop_dozer": "rev_dozer",
                "loop_harvester": "rev_heavy", SHIP_LOOP: "ship_horn",
                TANKER_LOOP: "ship_horn"}
#: order of preference when a group of vehicles is ordered (the last one wins)
_REV_RANK = ("loop_light", "loop_truck", "loop_dozer", "loop_harvester", "loop_heavy",
             SPEEDBOAT_LOOP, SHIP_LOOP, SUB_LOOP, TANKER_LOOP)
#: impacts in open water: splash level by warhead (bullets only plink)
_SPLASH_LEVEL = {"mg": 0.35, "autocannon": 0.45, "ap": 0.45, "firebomb": 0.8, "sniper": 0.3, "cannon": 0.8, "shellcannon": 0.6, "rocket": 0.75,
                 "he": 0.9, "bomb": 1.0, "missile": 1.0, "flak": 0.4}


def _loop_of(defn, role: str) -> Optional[str]:
    """Engine / rotor loop class of a unit (None: silent)."""
    if getattr(defn, "submarine", False) or role in _WATER_BED_ROLES:
        return SUB_LOOP
    if role == "oil_tanker":
        return TANKER_LOOP
    if role == "speed_boat":
        return SPEEDBOAT_LOOP
    if getattr(defn, "naval", False):
        return SHIP_LOOP
    cls = _LOOP_OF_ROLE.get(role)
    if cls is None:
        cls = {"vehicle": "loop_truck", "air": "rotor_light"}.get(defn.category)
    return cls

# -- order acknowledgements ------------------------------------------------------
#: unit fields compared before / after an input event: a change is an order
_ORDER_FIELDS = ("order", "goal", "target_id", "attack_pos", "build_id", "fix_id",
                 "sabotage_id", "carry_target_id", "repair_id", "bomb_target",
                 "salvo_target", "scanner_target", "unload_pos", "fortify_state", "heli_mode",
                 "rearm_state", "rig_id", "heal_id")
_ATTACK_ORDERS = ("attack", "attack_move", "bomb", "salvo", "sabotage", "attack_ground",
                  "bombard", "ram", "knife", "remote_plant")
ACK_KINDS = ("select", "move", "attack")
_ACK_GAP = 0.25
#: a re-selection this soon after an answer does not interrupt it (recorded lines
#: are 1-2 s long; orders always cut in)
_ACK_TALK_GAP = 0.6


# ---------------------------------------------------------------------------
# DSP helpers (pure Python)
# ---------------------------------------------------------------------------

def _n(sec: float) -> int:
    return max(1, int(sec * RATE))


_NOISE_LEN = 1 << 17
_NOISE_TABLE: List[float] = []


def _noise(rng: random.Random, n: int) -> List[float]:
    """White noise in [-1, 1]: a random stretch of a 3 s table (fast; a fresh
    random offset per call keeps the layers uncorrelated)."""
    if not _NOISE_TABLE:
        r = random.Random(0x5EED).random
        _NOISE_TABLE.extend(r() * 2.0 - 1.0 for _ in range(_NOISE_LEN))
    t = _NOISE_TABLE
    off = rng.randrange(_NOISE_LEN)
    out = t[off:off + n]
    while len(out) < n:
        out.extend(t[:n - len(out)])
    if rng.random() < 0.5:
        out = [-v for v in out]
    return out


def _k(fc: float) -> float:
    """One-pole coefficient for a cutoff of ``fc`` Hz."""
    return 1.0 - math.exp(-TAU * max(1.0, fc) / RATE)


def _lp(x: List[float], fc: float) -> List[float]:
    """One-pole low-pass at ``fc`` Hz."""
    k = _k(fc)
    y = 0.0
    out = [0.0] * len(x)
    for i, v in enumerate(x):
        y += (v - y) * k
        out[i] = y
    return out


def _hp(x: List[float], fc: float) -> List[float]:
    """One-pole high-pass at ``fc`` Hz."""
    k = _k(fc)
    y = 0.0
    out = [0.0] * len(x)
    for i, v in enumerate(x):
        y += (v - y) * k
        out[i] = v - y
    return out


def _lp_sweep(x: List[float], f0: float, f1: float) -> List[float]:
    """One-pole low-pass whose cutoff glides exponentially from f0 to f1 Hz."""
    n = len(x)
    out = [0.0] * n
    if n == 0:
        return out
    q = (f1 / f0) ** (1.0 / max(1, n - 1))
    f = f0
    c = TAU / RATE
    y = 0.0
    for i, v in enumerate(x):
        w = f * c
        y += (v - y) * (w / (1.0 + w))
        out[i] = y
        f *= q
    return out


def _bandpass(x: List[float], fc: float, q: float) -> List[float]:
    """Biquad band-pass (0 dB peak) at ``fc`` Hz with quality ``q``."""
    w = TAU * min(fc, RATE * 0.45) / RATE
    al = math.sin(w) / (2.0 * q)
    a0 = 1.0 + al
    b0, b2 = al / a0, -al / a0
    a1, a2 = -2.0 * math.cos(w) / a0, (1.0 - al) / a0
    x1 = x2 = y1 = y2 = 0.0
    out = [0.0] * len(x)
    for i, v in enumerate(x):
        y = b0 * v + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, v, y1, y
        out[i] = y
    return out


def _cyclic(fn, x: List[float], *args) -> List[float]:
    """Apply filter ``fn`` to ``x`` as if it repeated forever (seamless loops):
    the filter is warmed up on the end of the signal."""
    w = min(len(x), _n(0.25))
    return fn(x[-w:] + x, *args)[w:]


def _decay(n: int, tau: float, attack: float = 0.0005) -> List[float]:
    """Linear attack, then exponential decay with time constant ``tau`` s."""
    out = [0.0] * n
    a = min(n, int(attack * RATE))
    for i in range(a):
        out[i] = (i + 1) / a
    m = math.exp(-1.0 / (max(1e-4, tau) * RATE))
    e = 1.0
    for i in range(a, n):
        out[i] = e
        e *= m
    return out


def _sweep(f0: float, f1: float, n: int, phase: float = 0.0) -> List[float]:
    """Sine gliding exponentially from f0 to f1 Hz over n samples."""
    out = [0.0] * n
    q = (f1 / f0) ** (1.0 / max(1, n - 1))
    f = f0 * TAU / RATE
    ph = phase
    sin = math.sin
    for i in range(n):
        out[i] = sin(ph)
        ph += f
        f *= q
    return out


def _mul(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x * y for x, y in zip(a, b)]


def _scale(x: Sequence[float], g: float) -> List[float]:
    return [v * g for v in x]


def _mix(dst: List[float], src: Sequence[float], at: int = 0, g: float = 1.0) -> List[float]:
    """Add ``src * g`` into ``dst`` from sample ``at`` (``dst`` grows as needed)."""
    at = max(0, at)
    end = at + len(src)
    if end > len(dst):
        dst.extend([0.0] * (end - len(dst)))
    dst[at:end] = [a + b * g for a, b in zip(dst[at:end], src)]
    return dst


def _mix_wrap(dst: List[float], src: Sequence[float], at: int, g: float = 1.0) -> None:
    """Add ``src * g`` into the loop ``dst`` from ``at``, wrapping at its end."""
    L = len(dst)
    for i, v in enumerate(src):
        dst[(at + i) % L] += v * g


def _fade(n: int, attack: float, release: float) -> List[float]:
    """Trapezoid envelope: linear fade in over ``attack`` s, out over ``release`` s."""
    a, r = max(1, _n(attack)), max(1, _n(release))
    return [min(1.0, i / a, (n - i) / r) for i in range(n)]


def _peak(x: Sequence[float]) -> float:
    return max(max(x), -min(x)) if x else 0.0


def _norm(x: List[float], peak: float = PEAK) -> List[float]:
    m = _peak(x)
    if m <= 1e-9:
        return list(x)
    g = peak / m
    return [v * g for v in x]


def _sat(x: Sequence[float], drive: float) -> List[float]:
    """tanh saturation (punch, harmonics for small speakers); unity at small levels."""
    t = math.tanh
    g = 1.0 / t(drive)
    return [t(v * drive) * g for v in x]


def _room(x: List[float], rng: random.Random, tau: float, mix: float, fc: float = 2500.0,
          predelay: float = 0.012) -> List[float]:
    """``x`` plus a diffuse decaying tail: filtered noise whose envelope follows
    the energy of ``x`` smeared over ``tau`` s (a cheap stand-in for a reverb).
    ``mix``: tail peak relative to the dry peak."""
    if mix <= 0.0:
        return x
    nx = len(x)
    n = nx + _n(tau * 3.0)
    pd = _n(predelay)
    m = math.exp(-1.0 / (tau * RATE))
    a = 1.0 - m
    env = [0.0] * n
    e = 0.0
    for i in range(n):
        j = i - pd
        if 0 <= j < nx:
            v = x[j]
            e = e * m + (v if v > 0 else -v) * a
        else:
            e *= m
        env[i] = e
    tail = _mul(_lp(_lp(_noise(rng, n), fc), fc * 1.6), env)
    out = list(x) + [0.0] * (n - nx)
    return _mix(out, _norm(tail, mix * _peak(x)))


def _echo(x: List[float], delay: float, g: float, fc: float = 1400.0, repeats: int = 1,
          fb: float = 0.45) -> List[float]:
    """Discrete, darker echoes of ``x`` (distant hills / buildings)."""
    out = list(x)
    src = _lp(_lp(x, fc), fc)
    for r in range(repeats):
        _mix(out, src, _n(delay * (r + 1)), g * fb ** r)
    return out


def _repitch(x: Sequence[float], f: float) -> List[float]:
    """``x`` played ``f`` times as fast (linear interpolation): f > 1 = higher, shorter."""
    if abs(f - 1.0) < 1e-6 or len(x) < 2:
        return list(x)
    n = max(1, int((len(x) - 1) / f))
    out = [0.0] * n
    for i in range(n):
        p = i * f
        j = int(p)
        a = x[j]
        out[i] = a + (x[j + 1] - a) * (p - j)
    return out


def _finish(x: List[float], peak: float = PEAK, fade: float = 0.008) -> List[float]:
    """Normalise, cut the silent end and fade the last ms (no click at the end)."""
    x = _norm(x, peak)
    thr = 0.004
    end = len(x)
    while end > 1 and -thr < x[end - 1] < thr:
        end -= 1
    x = x[:end + _n(0.004)]
    k = min(len(x), _n(fade))
    L = len(x)
    for i in range(k):
        x[L - k + i] *= (k - i) / k
    return x


def _am(rng: random.Random, n: int, hz: float, depth: float) -> List[float]:
    """Slow random amplitude modulation (1 - depth .. 1)."""
    m = _norm(_lp(_lp(_noise(rng, n), hz), hz), 1.0)
    return [1.0 - depth * 0.5 + depth * 0.5 * v for v in m]


def _rumble(rng: random.Random, n: int, fc: float, tau: float, attack: float = 0.03,
            am_hz: float = 5.0, depth: float = 0.6) -> List[float]:
    """Rolling low rumble (thunder-like) with a random slow modulation."""
    base = _norm(_lp(_lp(_noise(rng, n), fc), fc), 1.0)
    return _mul(_mul(base, _am(rng, n, am_hz, depth)), _decay(n, tau, attack))


def _debris(rng: random.Random, dur: float, count: int, start: float, spread: float,
            lo: float = 900.0, hi: float = 4200.0) -> List[float]:
    """Falling debris: sparse resonant clicks scattered after ``start`` s."""
    n = _n(dur)
    out = [0.0] * n
    for _ in range(count):
        t = start + spread * rng.random() ** 1.7
        at = _n(t)
        m = _n(0.004 + 0.018 * rng.random())
        if at + m >= n:
            continue
        f = lo + (hi - lo) * rng.random()
        click = _mul(_bandpass(_noise(rng, m), f, 2.0 + 4.0 * rng.random()),
                     _decay(m, m / RATE * 0.3, 0.0002))
        g = (0.35 + 0.65 * rng.random()) * max(0.15, 1.0 - (t - start) / (spread + 0.01))
        _mix(out, _norm(click, 1.0), at, g)
    return out


def _metal(freqs: Sequence[float], n: int, tau: float, rng: random.Random) -> List[float]:
    """Inharmonic metallic ring (clang, breech, barrel)."""
    out = [0.0] * n
    for i, f in enumerate(freqs):
        g = 1.0 / (1.0 + 0.6 * i)
        _mix(out, _mul(_sweep(f, f * 0.995, n, rng.random() * TAU),
                       _decay(n, tau / (1.0 + 0.3 * i), 0.0005)), 0, g)
    return out


def _crack(rng: random.Random, sec: float = 0.0025, fc: float = 3000.0) -> List[float]:
    """Very short broadband transient (muzzle / supersonic crack)."""
    m = _n(sec)
    return _norm(_mul(_hp(_noise(rng, m), fc), _decay(m, sec * 0.3, 0.00005)), 1.0)


# ---------------------------------------------------------------------------
# recipes: weapons
# ---------------------------------------------------------------------------

def _gunshot(rng: random.Random, *, crack: float = 0.9, crack_fc: float = 3000.0,
             body: float = 1.0, body_fc: float = 2200.0, body_tau: float = 0.018,
             thump: float = 0.7, thump_hz: float = 140.0, thump_tau: float = 0.035,
             mech: float = 0.0, mech_hz: float = 3400.0, dur: float = 0.2,
             drive: float = 2.2, punch: float = 0.0, punch_hz: float = 420.0,
             snap: float = 0.0) -> List[float]:
    """One dry shot: muzzle crack + short noise body + pitched-down low thump
    (+ an optional mid "punch" of the gas blast, a supersonic snap and a mechanical
    ping of the bolt)."""
    n = _n(dur)
    out = [0.0] * n
    _mix(out, _crack(rng, 0.0025, crack_fc), 0, crack)
    b = _mul(_lp(_lp(_noise(rng, n), body_fc), body_fc * 1.5), _decay(n, body_tau, 0.0004))
    _mix(out, _norm(b, 1.0), 0, body)
    _mix(out, _mul(_sweep(thump_hz * 1.8, thump_hz, n), _decay(n, thump_tau, 0.0006)), 0,
         thump)
    if punch:                       # the gas blast: a quick falling mid tone gives the shot weight
        npn = min(n, _n(0.03))
        _mix(out, _mul(_sweep(punch_hz * 1.5, punch_hz * 0.55, npn), _decay(npn, 0.011, 0.0004)),
             0, punch)
    if snap:                        # a second, brighter crack just behind the first
        _mix(out, _crack(rng, 0.0015, crack_fc * 1.8), _n(0.0016), snap)
    if mech:
        k = _n(0.04)
        ping = _metal((mech_hz, mech_hz * 1.47, mech_hz * 2.09), k, 0.012, rng)
        _mix(out, ping, _n(0.01), mech)
    return _sat(_norm(out, 1.0), drive)


def _burst(rng: random.Random, count: int, gap: float, shot: dict, *, jitter: float = 0.15,
           tail_tau: float = 0.12, tail: float = 0.3, tail_fc: float = 2500.0,
           echo: float = 0.0, echo_delay: float = 0.3) -> List[float]:
    """``count`` shots ``gap`` s apart with a shared room tail."""
    out: List[float] = []
    t = 0.0
    for i in range(count):
        g = 1.0 - 0.15 * rng.random() * (i > 0)
        _mix(out, _gunshot(rng, **shot), _n(t), g)
        t += gap * (1.0 + jitter * (rng.random() * 2.0 - 1.0))
    out = _room(_norm(out), rng, tail_tau, tail, tail_fc)
    if echo:
        out = _echo(out, echo_delay, echo, 1200.0)
    return _finish(out)


def _blast(rng: random.Random, *, dur: float = 1.0, crack: float = 0.6, crack_fc: float = 2500.0,
           blast: float = 1.0, blast_tau: float = 0.06, fc0: float = 5000.0, fc1: float = 400.0,
           sub: float = 0.9, sub_hz: float = 55.0, sub_tau: float = 0.12, roll: float = 0.5,
           roll_fc: float = 350.0, roll_tau: float = 0.35, roll_attack: float = 0.03,
           ring: float = 0.0, ring_hz: Sequence[float] = (), ring_tau: float = 0.25,
           debris: int = 0, debris_at: float = 0.2, dirt: float = 0.0, drive: float = 1.8,
           tail: float = 0.2, tail_tau: float = 0.3, echo: float = 0.0,
           echo_delay: float = 0.3, whoosh: float = 0.0, whoosh_dur: float = 0.35,
           ring_at: float = 0.0, echo_repeats: int = 1, kick: float = 0.0,
           kick_hz: float = 48.0, body: float = 0.0, body_fc: float = 380.0,
           body_tau: float = 0.12, fire: float = 0.0, shrapnel: int = 0,
           crunch: float = 0.0) -> List[float]:
    """Cannon shots, shell hits and explosions: crack + fireball noise with a
    closing low-pass + falling sub thump + rolling rumble (+ ring, dirt, debris,
    room tail, echo).  Hits and explosions add: ``kick`` (one and a half cycles of a
    low sine: the pressure wave in the chest), ``body`` (the fireball's mid-low
    "whoomp" swelling in a few ms), ``crunch`` (gravel and metal torn up at the
    point of impact), ``shrapnel`` (fragments whizzing away) and ``fire`` (the
    fireball roaring and crackling as it burns out)."""
    n = _n(dur)
    out = [0.0] * n
    if kick:
        nk = min(n, int(1.5 * RATE / kick_hz))
        kk = [math.sin(TAU * kick_hz * i / RATE) * (1.0 - i / nk) ** 1.5 for i in range(nk)]
        _mix(out, kk, 0, kick)
    if body:
        nb2 = min(n, _n(body_tau * 6.0))
        bd = _bandpass(_noise(rng, nb2), body_fc, 0.7)
        att = _n(0.008)
        env = _decay(nb2, body_tau, 0.002)
        for i in range(min(att, nb2)):
            env[i] *= i / att
        _mix(out, _norm(_mul(bd, env), 1.0), 0, body)
    if crunch:
        nc = min(n, _n(0.09))
        cr = _mul(_bandpass(_noise(rng, nc), 1400.0, 1.2), _am(rng, nc, 160.0, 0.9))
        _mix(out, _norm(_mul(cr, _decay(nc, 0.025, 0.003)), 1.0), _n(0.002), crunch)
    if shrapnel:
        for _ in range(shrapnel):
            at = _n(0.03 + 0.35 * rng.random())
            m = _n(0.04 + 0.09 * rng.random())
            if at + m >= n:
                continue
            f0 = 2600.0 + 3400.0 * rng.random()
            wz = _mul(_sweep(f0, f0 * (0.45 + 0.2 * rng.random()), m),
                      [(1.0 - abs(2.0 * i / m - 1.0)) ** 2 for i in range(m)])
            _mix(out, wz, at, 0.07 + 0.08 * rng.random())
    if crack:
        _mix(out, _crack(rng, 0.003, crack_fc), 0, crack)
    nb = min(n, _n(blast_tau * 6.0))
    fb = _lp_sweep(_mul(_noise(rng, nb), _decay(nb, blast_tau, 0.001)), fc0, fc1)
    _mix(out, _norm(fb, 1.0), 0, blast)
    ns = min(n, _n(sub_tau * 6.0))
    _mix(out, _mul(_sweep(sub_hz * 2.6, sub_hz, ns), _decay(ns, sub_tau, 0.002)), 0, sub)
    if roll:
        _mix(out, _rumble(rng, n, roll_fc, roll_tau, roll_attack), 0, roll)
    if ring:
        nr = min(n, _n(ring_tau * 5.0))
        _mix(out, _metal(ring_hz, nr, ring_tau, rng), _n(ring_at), ring)
    if whoosh:                      # the shell tearing away down the barrel and out over the field
        nw = min(n - _n(0.01), _n(whoosh_dur))
        wv = _mul(_bandpass(_noise(rng, nw), 1800.0, 0.9), _decay(nw, whoosh_dur * 0.4, 0.02))
        _mix(out, _norm(_lp_sweep(wv, 4200.0, 700.0), 1.0), _n(0.01), whoosh)
    if dirt:
        nd = _n(0.12)
        _mix(out, _norm(_mul(_hp(_noise(rng, nd), 1800.0), _decay(nd, 0.03, 0.004)), 1.0),
             _n(0.006), dirt)
    if debris:
        _mix(out, _debris(rng, dur, debris, debris_at, dur * 0.6), 0, 0.35)
    if fire:
        nf = n - _n(0.04)
        roar = _mul(_norm(_lp(_hp(_noise(rng, nf), 120.0), 700.0), 1.0), _am(rng, nf, 9.0, 0.5))
        fenv = [math.exp(-i / (RATE * dur * 0.35)) * min(1.0, i / _n(0.06)) for i in range(nf)]
        _mix(out, _mul(roar, fenv), _n(0.04), fire * 0.35)
        cpk = _mul(_pops(rng, nf, max(4, int(dur * 22)), 0.05), fenv)
        _mix(out, cpk, _n(0.04), fire * 0.5)
    out = _sat(_norm(out, 1.0), drive)
    if tail:
        out = _room(out, rng, tail_tau, tail, 1600.0, 0.02)
    if echo:
        out = _echo(out, echo_delay, echo, 900.0, echo_repeats)
    return _finish(out)


def _boom(rng: random.Random, size: float, *, crunch: float = 0.0, fire: float = 0.0,
          fragments: int = 0, debris: int = 0, echoes: int = 2,
          drive: float = 1.4) -> List[float]:
    """An explosion built like a recording, not a burst of noise (section 63.2).

    ``size`` 0 (a shell hit) .. 1 (a cruise missile) scales every layer:

    - an N-wave: a sharp positive spike and its slower negative undershoot - the
      shock front that makes a blast "snap" (it sets the peak; all else sits below,
      so the sound keeps its dynamics instead of a flat, saturated block);
    - the fireball: noise in five bands with their own decays (``_layers``), and for
      bigger charges a second push when the fuel catches up;
    - a low boom with its overtones (``_thud``): laptop speakers cannot play
      40 Hz, the ear rebuilds it from 80-150 Hz;
    - a rolling rumble with slow random swells (the blast rolling over the land);
    - the ground slap, a diffuse tail and echoes off the hills (``_outdoors``);
    - optional crunch (ground and metal torn up), fragments, debris and fire.
    """
    s = max(0.0, min(1.0, size))
    dur = 0.9 + 1.4 * s           # the bank caps a sound at 3.6 s (echoes and room add on)
    n = _n(dur)
    out = [0.0] * n
    # N-wave shock front
    _mix(out, _shock(rng, s), 0, 1.0)
    # the fireball: five bands, each dying at its own speed (section 78)
    _mix(out, _layers(rng, n, (
        (3000.0, 11000.0, 0.3, 0.018 + 0.03 * s, 0.0005),
        (1000.0, 3000.0, 0.55, 0.045 + 0.08 * s, 0.001),
        (350.0, 1000.0, 0.75, 0.085 + 0.2 * s, 0.002 + 0.004 * s),
        (130.0, 380.0, 0.28, 0.13 + 0.32 * s, 0.003 + 0.008 * s),
        (32.0, 130.0, 0.2 + 0.04 * s, 0.2 + 0.5 * s, 0.006 + 0.012 * s)), 0.55), 0, 0.85)
    _mix(out, _thud(n, 64.0 - 30.0 * s, 0.07 + 0.13 * s), 0, 0.42)
    if s >= 0.15:                   # the charge's second push: fuel and air catching up
        nb2 = _n(0.25 + 0.4 * s)
        _mix(out, _layers(rng, nb2, ((90.0, 420.0, 0.35, 0.06 + 0.12 * s, 0.025),
                                     (420.0, 1600.0, 0.3, 0.05 + 0.08 * s, 0.018)), 0.6),
             _n(0.035 + 0.05 * s), 0.45 + 0.3 * s)
    # rolling rumble
    _mix(out, _rumble(rng, n, 220.0 + 120.0 * s, 0.25 + 0.9 * s, 0.02 + 0.06 * s, 3.0, 0.75),
         _n(0.01), 0.22 + 0.25 * s)
    if crunch:
        nc = _n(0.12)
        cr = _mul(_bandpass(_noise(rng, nc), 1600.0, 1.0), _am(rng, nc, 140.0, 0.9))
        _mix(out, _norm(_mul(cr, _decay(nc, 0.03, 0.002)), 1.0), _n(0.003), crunch * 0.6)
        _mix(out, _norm(_mul(_hp(_noise(rng, nc), 3000.0), _decay(nc, 0.015, 0.001)), 1.0),
             _n(0.004), crunch * 0.3)
    for _ in range(fragments):
        at = _n(0.04 + (0.25 + 0.4 * s) * rng.random())
        m = _n(0.05 + 0.1 * rng.random())
        if at + m >= n:
            continue
        fz = 2400.0 + 3600.0 * rng.random()
        wz = _mul(_sweep(fz, fz * (0.4 + 0.25 * rng.random()), m),
                  [(1.0 - abs(2.0 * i / m - 1.0)) ** 2 for i in range(m)])
        _mix(out, wz, at, 0.05 + 0.06 * rng.random())
    if debris:
        _mix(out, _debris(rng, dur, debris, 0.12 + 0.2 * s, dur * 0.55), 0, 0.16)
        # clods and wreckage thumping down again: darker and later than the clicks
        _mix(out, _debris(rng, dur, 4 + debris // 3, 0.22 + 0.25 * s, dur * 0.6, 140.0, 600.0),
             0, 0.2)
    if fire:
        st = _n(0.05)
        nfi = n - st
        fenv = [math.exp(-i / (RATE * dur * 0.3)) * min(1.0, i / _n(0.08)) for i in range(nfi)]
        roar = _mul(_norm(_lp(_hp(_noise(rng, nfi), 150.0), 1100.0), 1.0),
                    _am(rng, nfi, 7.0, 0.6))
        _mix(out, _mul(roar, fenv), st, fire * 0.16)
        _mix(out, _mul(_pops(rng, nfi, max(6, int(dur * 26)), 0.04), fenv), st, fire * 0.3)
    out = _sat(_norm(out, 1.0), drive)
    out = _outdoors(rng, out, size=s, tail=0.28, hills=echoes, delay=0.17 + 0.2 * s)
    return _finish(out)


def _whistle(rng: random.Random, dur: float, f0: float, f1: float, *, vib_hz: float = 7.0,
             vib: float = 0.012, air: float = 0.3, rise: float = 1.6) -> List[float]:
    """Falling bomb / incoming shell: a descending, swelling whistle + rushing air."""
    n = _n(dur)
    out = [0.0] * n
    q = (f1 / f0) ** (1.0 / max(1, n - 1))
    f = f0
    ph = 0.0
    c = TAU / RATE
    vw = TAU * vib_hz / RATE
    sin = math.sin
    for i in range(n):
        s = sin(ph)
        out[i] = s + 0.18 * sin(2.0 * ph)
        ph += f * c * (1.0 + vib * sin(vw * i))
        f *= q
    env = [(i / n) ** rise for i in range(n)]
    fo = _n(0.03)
    for i in range(fo):
        env[n - fo + i] *= 1.0 - i / fo
    out = _mul(out, env)
    _mix(out, _mul(_norm(_bandpass(_noise(rng, n), (f0 + f1) * 0.5, 1.2), 1.0), env), 0, air)
    return _finish(out, 0.8)


def _flame(rng: random.Random, dur: float = 0.5) -> List[float]:
    """Flamethrower: an igniter click and a soft "foomp" as the gas lights, then a
    pressurised roar of turbulent flame (several slow swirls), a hissing jet, low
    body and crackling pops. The ends fade so streams of shots blend into a steady roar."""
    n = _n(dur)
    out = [0.0] * n
    roar = _norm(_lp(_lp(_hp(_noise(rng, n), 100.0), 1100.0), 1700.0), 1.0)
    swirl = [a * b for a, b in zip(_am(rng, n, 17.0, 0.55), _am(rng, n, 31.0, 0.35))]
    _mix(out, _mul(roar, swirl), 0, 1.0)
    whoosh = _norm(_bandpass(_noise(rng, n), 520.0, 0.8), 1.0)
    _mix(out, _mul(whoosh, _am(rng, n, 7.0, 0.55)), 0, 0.55)
    jet = _norm(_bandpass(_noise(rng, n), 4200.0, 0.7), 1.0)           # gas hissing out of the nozzle
    _mix(out, _mul(jet, _am(rng, n, 41.0, 0.4)), 0, 0.22)
    _mix(out, _mul(_sweep(78.0, 50.0, n), _am(rng, n, 5.0, 0.5)), 0, 0.16)
    _mix(out, _pops(rng, n, 5 + int(dur * 8), 0.05), 0, 0.5)         # crackle of burning fuel
    nf = min(n, _n(0.09))                                              # the "foomp" of ignition
    _mix(out, _mul(_sweep(120.0, 55.0, nf), _decay(nf, 0.035, 0.004)), 0, 0.5)
    out = _mul(out, _fade(n, 0.04, 0.16))
    _mix(out, _crack(rng, 0.002, 4000.0), 0, 0.4)
    return _finish(_sat(_norm(out, 1.0), 1.5))


def _creak(rng: random.Random, dur: float, rate0: float, rate1: float, fc: float) -> List[float]:
    """Stick-slip creak (wood / metal under load): a jittery click train
    through a resonance."""
    n = _n(dur)
    out = [0.0] * n
    t = 0.0
    while t < dur:
        rate = rate0 + (rate1 - rate0) * t / dur
        at = _n(t)
        m = _n(0.006)
        click = _mul(_bandpass(_noise(rng, m), fc * (0.9 + 0.2 * rng.random()), 6.0),
                     _decay(m, 0.002, 0.0002))
        if at + m < n:
            _mix(out, _norm(click, 1.0), at, 0.5 + 0.5 * rng.random())
        t += (1.0 / rate) * (0.7 + 0.6 * rng.random())
    return out


def _barrel_throw(rng: random.Random) -> List[float]:
    """Catapult: the arm creaks under tension, thunks forward, the barrel tumbles away."""
    out = _creak(rng, 0.3, 40.0, 22.0, 820.0)
    _mix(out, _blast(rng, dur=0.35, crack=0.2, blast=0.6, blast_tau=0.02, fc0=1800.0,
                     fc1=300.0, sub=0.9, sub_hz=75.0, sub_tau=0.05, roll=0.0, drive=1.5,
                     tail=0.0), _n(0.28), 0.9)
    n = _n(0.55)
    wh = _mul(_lp(_noise(rng, n), 1100.0),
              [math.sin(math.pi * i / n) * (0.6 + 0.4 * math.sin(TAU * 7.0 * i / RATE))
               for i in range(n)])
    _mix(out, _norm(wh, 1.0), _n(0.3), 0.45)
    return _finish(out)


def _barrel_impact(rng: random.Random) -> List[float]:
    """Oil barrel bursting: metal clang + ignition whump + rushing flame."""
    n = _n(1.1)
    out = [0.0] * n
    _mix(out, _metal((310.0, 727.0, 1183.0, 1740.0), _n(0.5), 0.12, rng), 0, 0.6)
    _mix(out, _crack(rng, 0.003, 2000.0), 0, 0.5)
    _mix(out, _mul(_sweep(110.0, 42.0, n), _decay(n, 0.18, 0.004)), 0, 0.9)
    rush = _lp_sweep(_mul(_noise(rng, n), _decay(n, 0.3, 0.05)), 300.0, 2200.0)
    _mix(out, _mul(_norm(rush, 1.0), _am(rng, n, 18.0, 0.6)), _n(0.02), 1.0)
    _mix(out, _pops(rng, n, 14, 0.15), 0, 0.3)
    return _finish(_room(_sat(_norm(out, 1.0), 1.7), rng, 0.25, 0.25, 1500.0))


def _pops(rng: random.Random, n: int, count: int, start: float) -> List[float]:
    """Fire crackle: sparse sharp pops."""
    out = [0.0] * n
    s = _n(start)
    for _ in range(count):
        k = s + int((n - s - 600) * rng.random())
        m = rng.randrange(_n(0.002), _n(0.012))
        pop = _mul(_hp(_noise(rng, m), 1500.0 + 3000.0 * rng.random()), _decay(m, m / RATE * 0.25,
                                                                           0.0001))
        if 0 <= k and k + m < n:
            _mix(out, _norm(pop, 1.0), k, 0.3 + 0.7 * rng.random())
    return out


def _crackle(rng: random.Random) -> List[float]:
    n = _n(1.0)
    out = _norm(_lp(_hp(_noise(rng, n), 200.0), 900.0), 0.25)
    out = _mul(out, _am(rng, n, 4.0, 0.6))
    _mix(out, _pops(rng, n, 30, 0.0), 0, 0.8)
    fade = _fade(n, 0.1, 0.15)
    return _finish(_mul(out, fade), 0.6)


def _ignite(rng: random.Random) -> List[float]:
    """An oil rig going up: deep whump and a long rush of flame."""
    n = _n(1.4)
    out = _blast(rng, dur=1.4, crack=0.2, blast=0.8, blast_tau=0.08, fc0=900.0, fc1=200.0,
                 sub=1.0, sub_hz=42.0, sub_tau=0.2, roll=0.4, roll_tau=0.4, drive=1.6, tail=0.0)
    rush = _lp_sweep(_mul(_noise(rng, n), _decay(n, 0.45, 0.15)), 250.0, 1800.0)
    _mix(out, _mul(_norm(rush, 1.0), _am(rng, n, 15.0, 0.6)), 0, 0.9)
    _mix(out, _pops(rng, n, 18, 0.2), 0, 0.35)
    return _finish(out)


def _fizzle(rng: random.Random) -> List[float]:
    """Fire going out: a falling hiss with a few last pops."""
    n = _n(0.9)
    out = _norm(_mul(_lp_sweep(_hp(_noise(rng, n), 1200.0), 6000.0, 1500.0),
                     _decay(n, 0.25, 0.05)), 1.0)
    _mix(out, _pops(rng, n, 6, 0.05), 0, 0.5)
    return _finish(out, 0.6)


# -- the big-gun engine (section 78): every frequency band has its own decay ---

def _layers(rng: random.Random, n: int, bands: Sequence[tuple], grit: float = 0.0
            ) -> List[float]:
    """Noise built from ``(lo, hi, level, tau, attack)`` bands.  In a recorded blast the
    highs die within ms while the lows roll on; one noise under one envelope (the old
    recipes) sounds flat.  Levels are RMS based, so the spectrum is what the numbers
    say.  ``grit``: ragged amplitude of the first moments (torn, not smooth)."""
    out = [0.0] * n
    for lo, hi, level, tau, attack in bands:
        m = min(n, _n(tau * 7.0 + attack))
        x = _lp(_lp(_noise(rng, m), hi), hi)
        x = _hp(_hp(x, lo), lo)
        rms = math.sqrt(sum(v * v for v in x) / m) or 1.0
        x = _mul(x, _decay(m, tau, attack))
        if grit:
            x = _mul(x, _am(rng, m, 55.0 if lo > 300.0 else 14.0, grit))
        _mix(out, x, 0, level / rms)
    return out


def _shock(rng: random.Random, size: float) -> List[float]:
    """The pressure wave: a steep spike, its slower undershoot and two or three smaller
    fronts within the next ms (a big charge never burns as one clean click)."""
    up, dn = _n(0.0005 + 0.0007 * size), _n(0.003 + 0.007 * size)
    wave = [i / up for i in range(up)] + [1.0 - 1.7 * i / dn for i in range(dn)]
    wave += [-0.7 * math.exp(-i / _n(0.005 + 0.01 * size)) for i in range(_n(0.05))]
    out = _hp(wave, 22.0)
    _mix(out, _crack(rng, 0.003, 2200.0), 0, 0.6)
    for _ in range(2 + (rng.random() < 0.5)):
        _mix(out, _crack(rng, 0.0025, 1500.0 + 2500.0 * rng.random()),
             _n(0.002 + 0.012 * rng.random()), 0.2 + 0.25 * rng.random())
    return out


def _thud(n: int, hz: float, tau: float) -> List[float]:
    """Low falling boom with overtones: small speakers play the overtones and the ear
    adds the missing fundamental."""
    m = min(n, _n(tau * 6.0))
    env = _decay(m, tau, 0.002)
    out = [0.0] * m
    for h, g in ((1.0, 1.0), (2.0, 0.55), (3.1, 0.3)):
        _mix(out, _mul(_sweep(hz * h * 2.4, hz * h, m), env), 0, g)
    return _norm(_sat(out, 1.5), 1.0)


def _outdoors(rng: random.Random, x: List[float], *, size: float, tail: float,
              hills: int, delay: float) -> List[float]:
    """The place around the shot: the slap off the ground, a diffuse tail and echoes off
    hills and ruins, each later, darker, softer-edged and quieter."""
    dry = x
    out = list(x)
    dark = _lp(dry, 2200.0)
    for k in range(3):                                          # ground and walls close by
        _mix(out, dark, _n(0.009 + 0.011 * k + 0.006 * rng.random()), 0.3 * 0.7 ** k)
    out = _room(out, rng, 0.16 + 0.3 * size, tail, 1500.0, 0.025)
    for k in range(hills):
        fc = 1300.0 / (k + 1.0)
        e = _lp(_lp(dry, fc), fc)
        at = delay * (k + 1) * (0.92 + 0.16 * rng.random())
        g = 0.42 * 0.6 ** k
        for j in range(3):                                      # a hillside is no mirror
            _mix(out, e, _n(at + 0.017 * j + 0.01 * rng.random()), g * (0.8 - 0.22 * j))
    return out


def _heavy_gun(rng: random.Random, size: float, *, hz: float = 52.0, bright: float = 1.0,
               brake: float = 0.5, breech: float = 0.0, breech_at: float = 0.32,
               tear: float = 0.25, tail: float = 0.3, hills: int = 2, delay: float = 0.3,
               drive: float = 2.0, dur: Optional[float] = None) -> List[float]:
    """A gun that throws shells: shock front, propellant blast in five bands, the
    second push of gas out of the muzzle (``brake``), the shell tearing the air
    (``tear``), the thud, the breech working afterwards (``breech``) and the land
    answering.  ``size`` 0 (a light gun) .. 1 (the Artillery)."""
    z = max(0.0, min(1.0, size))
    n = _n(dur if dur else 0.8 + 1.1 * z)
    out = [0.0] * n
    _mix(out, _shock(rng, z), 0, 1.0)
    _mix(out, _layers(rng, n, (
        (3200.0, 12000.0, 0.36 * bright, 0.014 + 0.012 * z, 0.0004),
        (1100.0, 3200.0, 0.62 * bright, 0.034 + 0.03 * z, 0.0006),
        (380.0, 1100.0, 0.80, 0.07 + 0.08 * z, 0.001),
        (140.0, 420.0, 0.26, 0.12 + 0.16 * z, 0.002),
        (35.0, 140.0, 0.18 + 0.08 * z, 0.2 + 0.4 * z, 0.006)), 0.5), 0, 0.9)
    if brake:
        nb = _n(0.16 + 0.14 * z)
        gas = _layers(rng, nb, ((260.0, 1500.0, 0.4, 0.035 + 0.045 * z, 0.012),), 0.6)
        _mix(out, gas, _n(0.014 + 0.012 * z), brake)
    _mix(out, _thud(n, hz, 0.07 + 0.11 * z), 0, 0.5)
    if tear:
        nt = min(n, _n(0.3 + 0.35 * z))
        air = _mul(_bandpass(_noise(rng, nt), 1500.0, 0.8), _am(rng, nt, 90.0, 0.7))
        air = _lp_sweep(_mul(air, _decay(nt, 0.09 + 0.13 * z, 0.03)), 5000.0, 500.0)
        _mix(out, _norm(air, 1.0), _n(0.02), tear)
    out = _sat(_norm(out, 1.0), drive)
    if breech:                      # the bolt slams back and the case hits the floor
        for at, g, fs in ((breech_at, 1.0, (310.0, 690.0, 1240.0)),
                          (breech_at + 0.13, 0.55, (880.0, 1910.0, 3150.0))):
            k = _n(0.16)
            hit = _metal([f * (0.97 + 0.06 * rng.random()) for f in fs], k, 0.035, rng)
            _mix(hit, _mul(_lp(_noise(rng, _n(0.02)), 1800.0), _decay(_n(0.02), 0.005)), 0, 1.0)
            _mix(out, _norm(hit, 1.0), _n(at), breech * g)
    return _finish(_outdoors(rng, out, size=z, tail=tail, hills=hills, delay=delay))


def _doubled(x: List[float], d0: float, d1: float, g: float) -> List[float]:
    """``x`` plus its reflection off the ground, whose delay glides from ``d0`` to ``d1``
    s: the hollow, sliding "whoosh" of something flying off."""
    n = len(x)
    out = list(x)
    a, b = d0 * RATE, (d1 - d0) * RATE / max(1, n)
    for i in range(int(max(d0, d1) * RATE) + 2, n):
        q = i - a - b * i
        j = int(q)
        v = x[j]
        out[i] += g * (v + (x[j + 1] - v) * (q - j))
    return out


def _launch(rng: random.Random, size: float, *, dur: float = 1.0, bang: float = 0.8,
            burn: float = 0.16, fade: float = 0.28, crackle: float = 0.5, guide: float = 0.0,
            hiss: float = 1.0, tail: float = 0.22, hills: int = 1) -> List[float]:
    """A rocket leaving: the igniter's bang in the tube, a motor with a real body (a low
    roar, a tearing middle and hiss on top; the highs are gone first as it flies away),
    the crackle of the exhaust, the sliding ground reflection and an optional
    seeker / servo whine (``guide``)."""
    z = max(0.0, min(1.0, size))
    n = _n(dur)
    out = [0.0] * n
    _mix(out, _shock(rng, 0.3 * z), 0, bang)
    nb = min(n, _n(0.3))
    _mix(out, _layers(rng, nb, ((900.0, 5000.0, 0.3, 0.012, 0.0005),
                                (250.0, 1000.0, 0.4, 0.03 + 0.03 * z, 0.001),
                                (70.0, 260.0, 0.3, 0.05 + 0.06 * z, 0.002)), 0.4), 0, bang)
    _mix(out, _thud(nb, 74.0 - 28.0 * z, 0.05 + 0.06 * z), 0, bang * 0.6)
    motor = [0.0] * n
    for lo, hi, level, keep, attack in ((55.0, 240.0, 0.3 + 0.2 * z, 1.5, 0.05),
                                        (240.0, 900.0, 0.5, 1.15, 0.035),
                                        (900.0, 3000.0, 0.42, 0.8, 0.02),
                                        (3000.0, 11000.0, 0.22 * hiss, 0.55, 0.012)):
        x = _hp(_hp(_lp(_lp(_noise(rng, n), hi), hi), lo), lo)
        rms = math.sqrt(sum(v * v for v in x) / n) or 1.0
        a, h = _n(attack), _n(attack + burn)
        m = math.exp(-1.0 / (fade * keep * RATE))
        e, env = 1.0, [0.0] * n
        for i in range(n):
            if i < a:
                env[i] = i / a
            else:
                env[i] = e
                if i >= h:
                    e *= m
        _mix(motor, _mul(x, env), 0, level / rms)
    motor = _mul(motor, _am(rng, n, 38.0, 0.55))
    if crackle:                     # steep little shocks in the jet: the ripping sound
        t = 0.02
        while t < dur * 0.75:
            k = _n(0.0015 + 0.0035 * rng.random())
            g = math.exp(-t / (fade * 1.2)) * (0.4 + 0.6 * rng.random())
            _mix(motor, [(1.0 - i / k) ** 2 for i in range(k)], _n(t), crackle * g)
            t += 0.004 + 0.02 * rng.random()
    motor = _doubled(motor, 0.0009, 0.0055, 0.55)[:n]
    _mix(out, _hp(motor, 40.0), _n(0.006), 0.6)
    if guide:
        w = _mul(_sweep(1500.0, 760.0, n), _decay(n, fade, 0.05))
        _mix(out, _mul(w, _am(rng, n, 25.0, 0.5)), _n(0.03), guide * 0.4)
    out = _sat(_norm(out, 1.0), 1.7)
    return _finish(_outdoors(rng, out, size=0.3 * z, tail=tail, hills=hills, delay=0.24))


def _booster(rng: random.Random, dur: float, *, size: float, attack: float, hold: float,
             crackle: float = 0.6, near: float = 7000.0, far: float = 650.0) -> List[float]:
    """The booster's burn (section 112): a roar that swells up within ``attack`` s, burns
    at full thrust for ``hold`` s and flies off - the highs go first, then the level.  The
    chest of it is a ragged low rumble; ``crackle``: the shocks that tear through a jet."""
    n = _n(dur)
    a, h = _n(attack), _n(attack + hold)
    rest = max(1, n - h)
    env = [(i / a) ** 1.5 if i < a else 1.0 if i < h else (1.0 - (i - h) / rest) ** 2.2
           for i in range(n)]
    out = [0.0] * n
    # (lo, hi, level, how ragged, how fast)
    for lo, hi, level, depth, hz in ((38.0, 170.0, 0.55 + 0.35 * size, 0.55, 13.0),
                                     (170.0, 800.0, 0.75, 0.5, 31.0),
                                     (800.0, 2600.0, 0.5, 0.45, 47.0),
                                     (2600.0, 9000.0, 0.26, 0.4, 60.0)):
        x = _hp(_hp(_lp(_lp(_noise(rng, n), hi), hi), lo), lo)
        rms = math.sqrt(sum(v * v for v in x) / n) or 1.0
        _mix(out, _mul(x, _am(rng, n, hz, depth)), 0, level / rms)
    t = attack * 0.4
    while t < dur * 0.85:                       # steep front, slower fall: it rips, not clicks
        k = _n(0.002 + 0.005 * rng.random())
        g = crackle * (0.5 + 1.9 * rng.random() ** 2)
        _mix(out, [(1.0 - i / k) ** 2 - 0.3 for i in range(k)], _n(t), g)
        t += 0.005 + 0.024 * rng.random()
    out = _lp_sweep(_mul(out[:n], env), near, far)
    return _norm(_sat(_norm(_hp(_doubled(out, 0.0012, 0.008, 0.5)[:n], 34.0), 1.0), 2.0), 1.0)


def _boosted(rng: random.Random, size: float, *, dur: float, attack: float, hold: float,
             bang: float = 0.8, burn: float = 0.9, light: float = 0.05, crackle: float = 0.6,
             guide: float = 0.0, tail: float = 0.25, hills: int = 1) -> List[float]:
    """A rocket start you can follow: the igniter's crack in the tube, ``light`` s later the
    booster catches and roars off (:func:`_booster`)."""
    kick = _launch(rng, size, dur=0.5, bang=bang, burn=0.05, fade=0.12, crackle=0.4,
                   guide=guide, tail=0.1, hills=0)
    out = [0.0] * _n(dur + light)
    _mix(out, kick, 0, 0.75 * bang)
    _mix(out, _booster(rng, dur, size=size, attack=attack, hold=hold, crackle=crackle),
         _n(light), burn)
    return _finish(_outdoors(rng, _sat(_norm(out, 1.0), 1.4), size=0.3 * size, tail=tail,
                             hills=hills, delay=0.3))


def _torpedo(rng: random.Random) -> List[float]:
    """A torpedo tube: compressed air slams out, the water swallows it and the screws
    whirr away."""
    n = _n(1.3)
    out = _layers(rng, n, ((60.0, 240.0, 0.45, 0.12, 0.004), (240.0, 900.0, 0.4, 0.09, 0.008),
                           (900.0, 4000.0, 0.22, 0.16, 0.03)), 0.5)
    _mix(out, _thud(n, 58.0, 0.12), 0, 1.0)
    _mix(out, _norm(_splash(rng), 1.0), _n(0.12), 0.7)
    k = _n(0.95)
    screws = _mul(_norm(_bandpass(_noise(rng, k), 420.0, 1.5), 1.0),
                  [0.5 + 0.5 * math.sin(TAU * 27.0 * i / RATE) for i in range(k)])
    _mix(out, _mul(screws, _decay(k, 0.32, 0.12)), _n(0.3), 0.45)
    return _finish(_room(_sat(_norm(out, 1.0), 1.6), rng, 0.2, 0.2, 1000.0))


def _missile_launch(rng: random.Random) -> List[float]:
    """Cruise missile: the igniter hisses up, the booster lights with a bang and builds up
    to a long, crackling roar that climbs away over a rolling rumble (section 112)."""
    lead = 0.25
    pre = _n(lead + 0.05)
    hiss = _mul(_hp(_noise(rng, pre), 1800.0), [(i / pre) ** 2 for i in range(pre)])
    main = _boosted(rng, 1.0, dur=2.9, attack=0.2, hold=1.15, bang=1.0, burn=1.0, light=0.03,
                    crackle=0.8, tail=0.2, hills=1)
    out = [0.0] * (len(main) + _n(lead))
    _mix(out, _norm(hiss, 1.0), 0, 0.3)
    _mix(out, main, _n(lead), 1.0)
    n = _n(2.6)
    low = _mul(_rumble(rng, n, 120.0, 1.5, 0.25, 7.0, 0.5), _fade(n, 0.2, 0.8))
    return _finish(_mix(out, low, _n(lead + 0.05), 0.4))


def _missile_incoming(rng: random.Random) -> List[float]:
    """Incoming cruise missile: a fast falling scream over rushing air."""
    n = _n(1.2)
    out = _whistle(rng, 1.2, 2600.0, 900.0, vib_hz=13.0, vib=0.006, air=0.0, rise=2.0)
    air = _mul(_lp_sweep(_noise(rng, n), 800.0, 5000.0), [(i / n) ** 2.2 for i in range(n)])
    _mix(out, _norm(air, 1.0), 0, 0.7)
    return _finish(out, 0.75)


# ---------------------------------------------------------------------------
# recipes: engines, rotors (seamless loops) and their one-shots
# ---------------------------------------------------------------------------

def _pulse_shapes(rng: random.Random, count: int, tau: float, fc: float, res_hz: float,
                  res: float) -> List[List[float]]:
    """A few slightly different combustion pulses (the cylinders differ)."""
    m = _n(tau * 5.0)
    out = []
    for k in range(count):
        p = _norm(_mul(_lp(_lp(_noise(rng, m), fc), fc * 1.4), _decay(m, tau, 0.0008)), 1.0)
        if res:
            f = res_hz * (1.0 + 0.06 * k)
            _mix(p, _mul(_sweep(f, f * 0.97, m, rng.random()), _decay(m, tau * 1.5, 0.001)),
                 0, res)
        out.append(p)
    return out


def _engine_loop(rng: random.Random, *, length: float = 1.2, fire_hz: float = 40.0,
                 tau: float = 0.012, fc: float = 900.0, jitter: float = 0.25,
                 res_hz: float = 120.0, res: float = 0.5, rumble_fc: float = 160.0,
                 rumble: float = 0.4, whine_hz: float = 0.0, whine: float = 0.0,
                 clank_hz: float = 0.0, clank: float = 0.0, clank_fc: float = 2600.0,
                 hiss: float = 0.0, drive: float = 1.6) -> List[float]:
    """Seamless engine loop: an integer number of combustion pulses (+ cyclic
    rumble / hiss, an integer-cycle whine, track clanks) over ``length`` s."""
    L = _n(length)
    out = [0.0] * L
    ncyc = max(1, round(fire_hz * length))
    P = L / ncyc
    shapes = _pulse_shapes(rng, 4, tau, fc, res_hz, res)
    for c in range(ncyc):
        _mix_wrap(out, shapes[c % 4], int(c * P), 1.0 + jitter * (rng.random() * 2.0 - 1.0))
    if rumble:
        r = _cyclic(_lp, _cyclic(_lp, _noise(rng, L), rumble_fc), rumble_fc)
        _mix(out, _norm(r, 1.0), 0, rumble)
    if hiss:
        _mix(out, _norm(_cyclic(_hp, _noise(rng, L), 2500.0), 1.0), 0, hiss)
    if whine:
        f = max(1, round(whine_hz * length)) / length
        _mix(out, [math.sin(TAU * f * i / RATE) + 0.3 * math.sin(TAU * 2 * f * i / RATE)
                   for i in range(L)], 0, whine)
    if clank:
        nk = max(1, round(clank_hz * length))
        m = _n(0.025)
        for c in range(nk):
            ping = _mul(_bandpass(_noise(rng, m), clank_fc * (0.8 + 0.4 * rng.random()), 5.0),
                        _decay(m, 0.006, 0.0003))
            _mix_wrap(out, _norm(ping, 1.0), int(c * L / nk + rng.random() * P * 0.3),
                      clank * (0.5 + 0.5 * rng.random()))
    return _norm(_sat(_norm(out, 1.0), drive), PEAK)


# -- tonal engines, rotors and propellers (section 79) ---------------------------

def _harm(f: float, n: int, amps: Sequence[float], rng: random.Random) -> List[float]:
    """A periodic buzz: harmonics of ``f`` Hz with the given levels, random phases."""
    out = [0.0] * n
    sin = math.sin
    for h, a in enumerate(amps, 1):
        if a <= 0.0 or f * h > RATE * 0.4:
            continue
        w, ph = TAU * f * h / RATE, rng.random() * TAU
        for i in range(n):
            out[i] += a * sin(w * i + ph)
    return out


def _pipe_pulse(rng: random.Random, tau: float, pipes: Sequence[float], rasp: float
                ) -> List[float]:
    """One cylinder firing into its exhaust: the pipe rings at its own notes (a tone,
    not a puff of noise) and the gas rasps out on top."""
    m = _n(tau * 6.0)
    out = [0.0] * m
    for k, f in enumerate(pipes):
        f *= 0.97 + 0.06 * rng.random()
        _mix(out, _mul(_sweep(f * 1.12, f, m, 0.3 * k), _decay(m, tau / (1.0 + 0.5 * k), 0.0006)),
             0, 1.0 / (1.0 + 0.7 * k))
    if rasp:
        r = _bandpass(_noise(rng, m), 1700.0, 0.8)
        _mix(out, _norm(_mul(r, _decay(m, tau * 0.45, 0.0005)), 1.0), 0, rasp)
    return out


#: how hard and how late each of four cylinders fires: unequal pipes make the burble
_CYL_LEVEL = (1.0, 0.62, 0.86, 0.5)
_CYL_LATE = (0.0, 0.07, -0.03, 0.1)


def _motor(rng: random.Random, n: int, times: Sequence[float], levels: Sequence[float], *,
           tau: float, pipes: Sequence[float], rasp: float, wrap: bool) -> List[float]:
    """Firing pulses at ``times`` (s); cylinder k of four keeps its own voice."""
    out = [0.0] * n
    shapes = [_pipe_pulse(rng, tau, [f * (1.0 + 0.05 * k) for f in pipes], rasp)
              for k in range(4)]
    for c, (t, g) in enumerate(zip(times, levels)):
        g *= _CYL_LEVEL[c % 4] * (0.92 + 0.16 * rng.random())
        if wrap:
            _mix_wrap(out, shapes[c % 4], int(t * RATE) % n, g)
        else:
            at = int(t * RATE)
            if at < n:
                _mix(out, shapes[c % 4][:n - at], at, g)
    return out


def _buggy_loop(rng: random.Random, *, length: float = 1.0, fire_hz: float = 92.0,
                tau: float = 0.007, pipes: Sequence[float] = (185.0, 410.0, 930.0),
                rasp: float = 0.5, fan: float = 0.12, tick: float = 0.16,
                drive: float = 2.4) -> List[float]:
    """Seamless loop of a small air-cooled four: an uneven, raspy exhaust burble, the
    whirr of the cooling fan and the ticking valve gear."""
    L = _n(length)
    ncyc = 4 * max(1, round(fire_hz * length / 4.0))
    P = length / ncyc
    times = [(c + _CYL_LATE[c % 4]) * P for c in range(ncyc)]
    out = _motor(rng, L, times, [1.0] * ncyc, tau=tau, pipes=pipes, rasp=rasp, wrap=True)
    out = _norm(out, 1.0)
    # intake roar breathing with the cylinders
    air = _norm(_cyclic(_bandpass, _noise(rng, L), 650.0, 0.7), 1.0)
    _mix(out, [v * (0.55 + 0.45 * math.cos(TAU * ncyc * i / L)) for i, v in enumerate(air)],
         0, 0.22)
    if fan:
        f = round(7.3 * fire_hz * length) / length
        _mix(out, _harm(f, L, (1.0, 0.4, 0.2), rng), 0, fan)
    if tick:
        m = _n(0.004)
        for c in range(ncyc * 2):
            k = _mul(_hp(_noise(rng, m), 3500.0), _decay(m, 0.001, 0.0001))
            _mix_wrap(out, _norm(k, 1.0), int((c + 0.4) * P * 0.5 * RATE),
                      tick * (0.5 + 0.5 * rng.random()))
    # the whole car shakes twice a second: a little life in the loop
    out = [v * (1.0 + 0.07 * math.sin(TAU * 2.0 * i / L)) for i, v in enumerate(out)]
    return _norm(_cyclic(_hp, _sat(_norm(out, 1.0), drive), 70.0), PEAK)


def _buggy_rev(rng: random.Random, *, dur: float = 1.0, idle: float = 46.0, top: float = 150.0,
               tau: float = 0.007, pipes: Sequence[float] = (185.0, 410.0, 930.0),
               rasp: float = 0.55, drive: float = 2.4) -> List[float]:
    """The buggy sets off: a blip of the throttle, the revs fall back as the clutch
    bites, then it pulls away."""
    n = _n(dur)
    times, levels = [], []
    t, c = 0.0, 0
    while t < dur:
        x = t / dur
        if x < 0.22:                                # throttle blip
            sm = x / 0.22
            rpm, g = idle + (top - idle) * sm * sm * (3 - 2 * sm), 0.7 + 0.3 * sm
        elif x < 0.38:                              # clutch: the revs sag
            sm = (x - 0.22) / 0.16
            rpm, g = top - (top - idle) * 0.45 * sm, 1.0
        else:                                       # pulling away
            sm = (x - 0.38) / 0.62
            rpm, g = top * 0.55 + top * 0.3 * sm, 1.0 - 0.25 * sm
        times.append(t + _CYL_LATE[c % 4] / rpm)
        levels.append(g)
        t += 1.0 / rpm
        c += 1
    out = _norm(_motor(rng, n, times, levels, tau=tau, pipes=pipes, rasp=rasp, wrap=False), 1.0)
    _mix(out, _norm(_bandpass(_noise(rng, n), 650.0, 0.7), 1.0), 0, 0.15)
    m = _n(0.12)                                    # sand spraying from the tyres
    _mix(out, _norm(_mul(_hp(_noise(rng, m), 2200.0), _decay(m, 0.04, 0.02)), 1.0), _n(0.3 * dur),
         0.18)
    out = _hp(_sat(_norm(out, 1.0), drive), 70.0)
    return _finish(_mul(out, _fade(n, 0.02, 0.3)))


def _blade_pass(rng: random.Random, thump_hz: float, slap: float, slap_fc: float,
                tau: float) -> List[float]:
    """One rotor blade going by: a pressure swing (one and a half cycles of a low tone)
    and the sharp "slap" of the blade cutting the wake of the one before."""
    m = _n(max(tau * 5.0, 2.0 / thump_hz))
    k = min(m, int(1.5 * RATE / thump_hz))
    out = [0.0] * m
    for i in range(k):
        out[i] = math.sin(TAU * thump_hz * i / RATE) * math.sin(math.pi * i / k) ** 2
    sl = _bandpass(_noise(rng, m), slap_fc, 0.9)
    _mix(out, _norm(_mul(sl, _decay(m, tau, 0.0015)), 1.0), _n(0.002), slap)
    return out


def _turbine(rng: random.Random, L: int, hz: float, length: float) -> List[float]:
    """A turbine: two close whine tones that beat, their octave and the hiss of the jet."""
    out = [0.0] * L
    for f, g in ((hz, 1.0), (hz * 1.013, 0.7), (hz * 2.0, 0.3), (hz * 0.5, 0.25)):
        fq = max(1, round(f * length)) / length
        w, ph = TAU * fq / RATE, rng.random() * TAU
        for i in range(L):
            out[i] += g * math.sin(w * i + ph)
    out = _norm(out, 1.0)
    jet = _cyclic(_hp, _cyclic(_lp, _noise(rng, L), 7000.0), 2200.0)
    return _mix(out, _norm(jet, 1.0), 0, 0.8)


def _rotor_loop(rng: random.Random, *, length: float = 1.0, blade_hz: float = 18.0,
                thump_hz: float = 70.0, thump: float = 1.0, slap: float = 0.5,
                slap_fc: float = 700.0, tau: float = 0.02, tail_hz: float = 0.0,
                tail: float = 0.0, turbine_hz: float = 0.0, turbine: float = 0.0,
                wash: float = 0.3, alt: float = 0.12, drive: float = 1.6) -> List[float]:
    """Seamless helicopter loop: blade passes (thump + slap), the buzzing tail rotor,
    the turbine's whine and hiss, and the downwash pulsing with every blade."""
    L = _n(length)
    out = [0.0] * L
    N = max(2, 2 * round(blade_hz * length / 2.0))
    shapes = [_blade_pass(rng, thump_hz * (1.0 + 0.04 * k), slap, slap_fc, tau)
              for k in range(2)]
    for c in range(N):
        g = thump * (1.0 + (alt if c % 2 else -alt) + 0.05 * (rng.random() * 2.0 - 1.0))
        _mix_wrap(out, shapes[c % 2], int(c * L / N), g)
    out = _norm(out, 1.0)
    # sharp pulses of air, not a smooth tremolo: the blade is only briefly overhead
    pulse = [(0.5 + 0.5 * math.cos(TAU * N * i / L)) ** 4 for i in range(L)]
    if wash:
        h = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 350.0), 2600.0), 1.0)
        _mix(out, [v * (0.3 + 0.7 * q) for v, q in zip(h, pulse)], 0, wash)
    if tail:
        f = max(1, round(tail_hz * length)) / length
        buzz = _norm(_harm(f, L, [1.0 / (h ** 0.8) for h in range(1, 9)], rng), 1.0)
        _mix(out, [v * (0.6 + 0.4 * q) for v, q in zip(buzz, pulse)], 0, tail)
    if turbine:
        _mix(out, _turbine(rng, L, turbine_hz, length), 0, turbine)
    return _norm(_sat(_norm(out, 1.0), drive), PEAK)


def _storm_wind(rng: random.Random, length: float = 3.0) -> List[float]:
    """Seamless sandstorm bed: a low roar, a hissing sand band and a faint
    howl, all breathing with slow gusts (whole cycles per loop)."""
    L = _n(length)
    roar = _norm(_cyclic(_lp, _cyclic(_lp, _noise(rng, L), 260.0), 420.0), 1.0)
    sand = _norm(_cyclic(_hp, _cyclic(_lp, _noise(rng, L), 3800.0), 900.0), 1.0)
    howl = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 500.0), 700.0), 1.0)
    out = [0.0] * L
    p1, p2 = rng.uniform(0, TAU), rng.uniform(0, TAU)
    for i in range(L):
        a = TAU * i / L
        g1 = 0.72 + 0.28 * math.sin(a + p1)             # one big gust per loop
        g2 = 0.8 + 0.2 * math.sin(3 * a + p2)           # faster flutter
        out[i] = roar[i] * 0.95 * g1 + sand[i] * 0.42 * g2 * g1 + howl[i] * 0.3 * g2
    return _norm(_sat(_norm(out, 1.0), 1.3), PEAK)


def _storm_gust(rng: random.Random) -> List[float]:
    """The front of the sandstorm hitting: a rising and falling whoosh."""
    n = _n(2.6)
    body = _lp_sweep(_noise(rng, n), 300.0, 2400.0)
    hiss = _hp(_noise(rng, n), 1500.0)
    out = [0.0] * n
    for i in range(n):
        env = math.sin(math.pi * i / n) ** 2            # swells up and dies away
        out[i] = (body[i] + hiss[i] * 0.25 * env) * env
    return _norm(_mul(_sat(_norm(out, 1.0), 1.4), _fade(n, 0.01, 0.2)), PEAK)


# -- ships (main's naval update) ------------------------------------------------------
def _ship_loop(rng: random.Random, length: float = 2.0) -> List[float]:
    """Seamless ship bed: a slow, deep marine diesel thudding under the wash
    of the bow wave and the churn of the screw (whole cycles per loop)."""
    L = _n(length)
    diesel = _engine_loop(rng, length=length, fire_hz=13.0, tau=0.03, fc=380.0, jitter=0.15,
                          res_hz=55.0, res=0.8, rumble_fc=90.0, rumble=0.5, hiss=0.0,
                          drive=1.5)
    wash = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 180.0), 1400.0), 1.0)
    churn = _norm(_cyclic(_lp, _cyclic(_lp, _noise(rng, L), 300.0), 300.0), 1.0)
    out = [0.0] * L
    p1, p2 = rng.uniform(0, TAU), rng.uniform(0, TAU)
    for i in range(L):
        a = TAU * i / L
        swell = 0.7 + 0.3 * math.sin(a + p1)              # one slow swell per loop
        slosh = 0.75 + 0.25 * math.sin(5 * a + p2)        # waves slapping the hull
        out[i] = diesel[i] * 0.7 + wash[i] * 0.45 * swell * slosh + churn[i] * 0.4 * swell
    return _norm(_sat(_norm(out, 1.0), 1.3), PEAK)


def _sub_loop(rng: random.Random, length: float = 2.0) -> List[float]:
    """Seamless U-Boat bed: no engine - a heavy hull shoving water aside (a
    low, surging rush), the deep body of the sea and a faint electric hum."""
    L = _n(length)
    push = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 90.0), 520.0), 1.0)
    hiss = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 900.0), 2600.0), 1.0)
    deep = _norm(_cyclic(_lp, _cyclic(_lp, _noise(rng, L), 140.0), 140.0), 1.0)
    out = [0.0] * L
    p1, p2 = rng.uniform(0, TAU), rng.uniform(0, TAU)
    hum = round(58.0 * length)                          # whole cycles: seamless
    for i in range(L):
        a = TAU * i / L
        swell = 0.6 + 0.4 * math.sin(a + p1)            # one slow surge per loop
        surge = 0.7 + 0.3 * math.sin(3 * a + p2)        # the bow wave folding over
        out[i] = (push[i] * 0.85 * swell * surge + deep[i] * 0.5 * swell
                  + hiss[i] * 0.16 * surge + 0.07 * math.sin(hum * a))
    return _norm(_sat(_norm(out, 1.0), 1.2), PEAK)


def _speedboat_loop(rng: random.Random, length: float = 2.0) -> List[float]:
    """Seamless Speed Boat bed: two high-revving outboards (a fast, snarling
    buzz, slightly detuned so they beat) over the hiss of spray and the hull
    slapping from wave to wave."""
    L = _n(length)
    e1 = _engine_loop(rng, length=length, fire_hz=92.0, tau=0.006, fc=2400.0, jitter=0.06,
                      res_hz=184.0, res=0.7, rumble_fc=160.0, rumble=0.2, hiss=0.05,
                      drive=2.2)
    e2 = _engine_loop(rng, length=length, fire_hz=97.0, tau=0.006, fc=2200.0, jitter=0.06,
                      res_hz=194.0, res=0.6, rumble_fc=160.0, rumble=0.15, hiss=0.05,
                      drive=2.2)
    spray = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 1200.0), 5200.0), 1.0)
    wash = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 200.0), 900.0), 1.0)
    out = [0.0] * L
    p1 = rng.uniform(0, TAU)
    for i in range(L):
        a = TAU * i / L
        slap = max(0.0, math.sin(7 * a + p1)) ** 3          # the hull hitting each wave
        rev = 0.85 + 0.15 * math.sin(2 * a)
        out[i] = ((e1[i] * 0.5 + e2[i] * 0.42) * rev
                  + spray[i] * (0.22 + 0.3 * slap) + wash[i] * (0.25 + 0.25 * slap))
    return _norm(_sat(_norm(out, 1.0), 1.4), PEAK)


def _tanker_loop(rng: random.Random, length: float = 2.0) -> List[float]:
    """Seamless tanker bed: the ship's diesel mixed with the water bed."""
    a = _ship_loop(rng, length)
    b = _sub_loop(rng, length)
    return _norm([x * 0.6 + y * 0.6 for x, y in zip(a, b)], PEAK)


def _sub_ping(rng: random.Random) -> List[float]:
    """A sonar ping: one clear, ringing tone and its echoes coming back out
    of the deep, over a bed of dark water."""
    n = _n(2.0)
    out = [0.0] * n
    f = 1460.0 + 80.0 * rng.random()
    k = _n(1.1)
    _mix(out, _mul(_tone(f, k), _decay(k, 0.26, 0.002)), 0, 0.8)
    _mix(out, _mul(_tone(f * 2.0, k), _decay(k, 0.07, 0.002)), 0, 0.1)
    _mix(out, _mul(_tone(f * 0.996, k), _decay(k, 0.3, 0.012)), _n(0.5), 0.22)     # echo
    e = _n(0.8)
    _mix(out, _mul(_tone(f * 0.992, e), _decay(e, 0.3, 0.02)), _n(1.05), 0.08)     # far echo
    water = _mul(_lp(_noise(rng, n), 240.0), _fade(n, 0.3, 0.9))
    _mix(out, _norm(water, 1.0), 0, 0.16)
    return _finish(_norm(out, 1.0))


def _bubbles(out: List[float], rng: random.Random, count: int, t0: float, t1: float,
             g: float = 0.3) -> None:
    """Rising glugs of air mixed into ``out`` between ``t0`` and ``t1`` s."""
    n = len(out)
    for _ in range(count):
        at = _n(t0 + (t1 - t0) * rng.random())
        k = _n(0.03 + 0.05 * rng.random())
        if at + k >= n:
            continue
        f = 150.0 + 380.0 * rng.random()
        _mix(out, _mul(_sweep(f, f * 2.2, k), _decay(k, 0.018, 0.002)), at,
             g * (0.6 + 0.6 * rng.random()))


def _sub_dive(rng: random.Random) -> List[float]:
    """A U-Boat dives: the vents hiss, the sea closes over the hull with a
    sinking rush and the air gurgles up."""
    n = _n(2.3)
    out = [0.0] * n
    vent = _mul(_lp_sweep(_noise(rng, n), 4200.0, 420.0), _fade(n, 0.04, 1.6))
    _mix(out, _norm(vent, 1.0), 0, 0.6)
    _mix(out, _mul(_sweep(95.0, 38.0, n), _fade(n, 0.3, 1.1)), 0, 0.4)
    _bubbles(out, rng, 34, 0.25, 2.1)
    out = _mul(out, _fade(n, 0.01, 0.5))
    return _finish(_sat(_norm(out, 1.0), 1.3))


def _sub_surface(rng: random.Random) -> List[float]:
    """A U-Boat comes up: the tanks are blown (a rising roar of air), then
    the hull breaks the surface and the water streams off it."""
    n = _n(2.4)
    out = [0.0] * n
    blow = _mul(_lp_sweep(_noise(rng, n), 420.0, 4600.0), _fade(n, 0.7, 0.8))
    _mix(out, _norm(blow, 1.0), 0, 0.55)
    _mix(out, _mul(_sweep(40.0, 92.0, n), _fade(n, 0.4, 0.9)), 0, 0.35)
    _bubbles(out, rng, 16, 0.05, 1.0, 0.22)
    brk = _splash(rng)
    _mix(out, brk[:max(0, n - _n(1.15))], _n(1.15), 0.7)
    out = _mul(out, _fade(n, 0.02, 0.5))
    return _finish(_sat(_norm(out, 1.0), 1.3))


def _ship_horn(rng: random.Random, f0: float = 98.0) -> List[float]:
    """A ship's horn: two slightly detuned, reedy low tones (a fifth apart)
    swelling in, held, dying away, with a distant echo off the shore."""
    dur = 1.35
    n = _n(dur)
    out = [0.0] * n
    det = 1.0 + 0.004 * (rng.random() * 2.0 - 1.0)
    for f, g in ((f0, 1.0), (f0 * 1.5 * det, 0.6)):
        ph = rng.uniform(0, TAU)
        for i in range(n):
            t = i / RATE
            v = math.sin(TAU * f * t + ph + 0.02 * math.sin(TAU * 4.5 * t))
            # odd and even harmonics: a brassy reed, not a pure sine
            v += 0.55 * math.sin(2 * (TAU * f * t + ph)) + 0.35 * math.sin(3 * (TAU * f * t + ph))
            v += 0.2 * math.sin(4 * (TAU * f * t + ph))
            out[i] += v * g
    out = _lp(_sat(_norm(out, 1.0), 1.8), 1600.0)
    _mix(out, _norm(_bandpass(_noise(rng, n), f0 * 3.0, 2.0), 0.08), 0)   # breath of the air
    out = _mul(out, _fade(n, 0.12, 0.35))
    out = _echo(out, 0.42, 0.28, fc=700.0)
    return _finish(out)


def _splash(rng: random.Random) -> List[float]:
    """Something hits open water: a dull plop, a spray of white noise
    falling in pitch and the droplets raining back down."""
    n = _n(0.9)
    out = [0.0] * n
    m = _n(0.12)
    _mix(out, _mul(_sweep(160.0, 60.0, m), _decay(m, 0.04, 0.002)), 0, 0.8)    # the plop
    spray = _mul(_lp_sweep(_noise(rng, n), 5000.0, 700.0), _decay(n, 0.18, 0.004))
    _mix(out, _norm(spray, 1.0), 0, 0.9)
    for _ in range(14):                                     # droplets: tiny rising chirps
        at = _n(0.12 + 0.6 * rng.random() ** 1.4)
        k = _n(0.012 + 0.012 * rng.random())
        if at + k >= n:
            continue
        f = 700.0 + 1400.0 * rng.random()
        _mix(out, _mul(_sweep(f, f * 1.6, k), _decay(k, 0.004, 0.0005)), at,
             0.12 + 0.12 * rng.random())
    return _finish(_sat(_norm(out, 1.0), 1.3))


def _ship_sink(rng: random.Random) -> List[float]:
    """A ship going down: the hull groans and tears, water rushes in with a
    deep roar, then big bubbles gurgle up and fade."""
    dur = 3.2
    n = _n(dur)
    out = [0.0] * n
    rush = _mul(_lp_sweep(_noise(rng, n), 1400.0, 180.0), _fade(n, 0.08, 1.4))
    _mix(out, _norm(rush, 1.0), 0, 0.7)
    _mix(out, _mul(_sweep(55.0, 38.0, n), _fade(n, 0.2, 1.2)), 0, 0.45)       # the deep hull
    groan = _creak(rng, 1.6, 30.0, 12.0, 380.0)
    _mix(out, _norm(groan, 1.0), _n(0.1), 0.45)
    _mix(out, _norm(_metal((92.0, 131.0, 207.0), _n(1.4), 0.5, rng), 1.0), _n(0.05), 0.35)
    for _ in range(26):                                     # bubbles: rising glugs
        at = _n(0.6 + 2.3 * rng.random() ** 0.8)
        k = _n(0.03 + 0.05 * rng.random())
        if at + k >= n:
            continue
        f = 140.0 + 360.0 * rng.random()
        _mix(out, _mul(_sweep(f, f * 2.2, k), _decay(k, 0.018, 0.002)), at,
             0.25 + 0.3 * rng.random())
    out = _mul(out, _fade(n, 0.01, 0.5))
    return _finish(_sat(_norm(out, 1.0), 1.4))


def _geiger_click(rng: random.Random) -> List[float]:
    """One Geiger-counter tick: a 4 ms snap of filtered noise and a ringing
    3 kHz body."""
    n = _n(0.004)
    snap = _hp(_noise(rng, n), 2500.0)
    ring = _tone(rng.uniform(2800.0, 3400.0), n)
    env = _decay(n, 0.0008, 0.0002)
    return [(a * 0.7 + b * 0.6) * e for a, b, e in zip(snap, ring, env)]


def _geiger(rng: random.Random, length: float = 2.4) -> List[float]:
    """Seamless Geiger counter bed (section 46): irregular clicks whose rate
    swells and settles once per loop over a faint electronic hiss."""
    L = _n(length)
    bed = _norm(_cyclic(_hp, _cyclic(_lp, _noise(rng, L), 6000.0), 1500.0), 1.0)
    out = [v * 0.035 for v in bed]
    tail = _n(0.006)
    t = rng.uniform(0.0, 0.03)
    ph = rng.uniform(0, TAU)
    while t < length:
        rate = 16.0 * (1.0 + 0.7 * math.sin(TAU * t / length + ph))
        at = int(t * RATE)
        if at < L - tail:
            _mix_wrap(out, _geiger_click(rng), at, rng.uniform(0.55, 1.0))
            if rng.random() < 0.18:                 # a quick double tick
                _mix_wrap(out, _geiger_click(rng), at + _n(rng.uniform(0.012, 0.03)), 0.7)
        t += rng.expovariate(max(1.0, rate))
    return _norm(out, PEAK)


def _geiger_burst(rng: random.Random) -> List[float]:
    """Units walk into radiation: a Geiger counter racing up and dying away."""
    n = _n(1.0)
    out = [0.0] * n
    t = 0.0
    while t < 0.94:
        _mix(out, _geiger_click(rng), int(t * RATE), rng.uniform(0.6, 1.0))
        env = math.sin(math.pi * min(1.0, t / 0.94))
        t += rng.expovariate(10.0 + 90.0 * env)
    out = out[:n]
    return _norm(_mul(out, _fade(n, 0.002, 0.06)), PEAK)


def _uranium_charge(rng: random.Random) -> List[float]:
    """Uranium delivered: an electric hum swelling into a bright power-up."""
    n = _n(1.1)
    sw = _sweep(110.0, 440.0, n)
    sw2 = _sweep(220.0, 880.0, n, 0.5)
    buzz = _lp(_noise(rng, n), 3000.0)
    out = [0.0] * n
    for i in range(n):
        a = i / n
        env = min(1.0, a * 3.0) * (1.0 - a) ** 0.6
        out[i] = (sw[i] * 0.6 + sw2[i] * 0.35 + buzz[i] * 0.15 * (1.0 - a)) * env
    out = _sat(_norm(out, 1.0), 1.6)
    chime = _chime([(880.0, 0.12), (1318.5, 0.3)], "tri")
    _mix(out, chime, _n(0.55), 0.8)
    m = len(out)
    return _norm(_mul(out, _fade(m, 0.005, 0.12)), PEAK)


def _engine_rev(rng: random.Random, *, dur: float = 1.1, idle: float = 25.0, top: float = 60.0,
                rise: float = 0.3, settle: float = 0.65, tau: float = 0.012, fc: float = 900.0,
                res_hz: float = 110.0, res: float = 0.5, rumble: float = 0.35,
                rumble_fc: float = 150.0, whine: float = 0.0, w0: float = 400.0,
                w1: float = 900.0, clank: float = 0.0, clank_hz: float = 9.0,
                hiss: float = 0.0, drive: float = 1.6) -> List[float]:
    """Engine revving up as a vehicle sets off (move acknowledgement)."""
    n = _n(dur)
    out = [0.0] * n
    shapes = _pulse_shapes(rng, 4, tau, fc, res_hz, res)
    t = 0.0
    k = 0
    while t < dur:
        x = t / dur
        if x < rise:
            s = x / rise
            s = s * s * (3 - 2 * s)
        else:
            s = 1.0 - (1.0 - settle) * min(1.0, (x - rise) / (1.0 - rise))
        f = idle + (top - idle) * s
        _mix(out, shapes[k % 4], _n(t), 0.6 + 0.4 * s + 0.2 * (rng.random() - 0.5))
        t += 1.0 / f
        k += 1
    if rumble:
        _mix(out, _norm(_lp(_lp(_noise(rng, n), rumble_fc), rumble_fc), 1.0), 0, rumble)
    if hiss:
        _mix(out, _norm(_hp(_noise(rng, n), 3000.0), 1.0), 0, hiss)
    if whine:
        nw = n
        sweep = _sweep(w0, w1, nw)
        _mix(out, _mul(sweep, [min(1.0, i / (nw * 0.3)) for i in range(nw)]), 0, whine)
    if clank:
        tt = 0.15
        m = _n(0.025)
        while tt < dur - 0.05:
            ping = _mul(_bandpass(_noise(rng, m), 2400.0 * (0.8 + 0.4 * rng.random()), 5.0),
                        _decay(m, 0.006, 0.0003))
            _mix(out, _norm(ping, 1.0), _n(tt), clank * (0.5 + 0.5 * rng.random()))
            tt += 1.0 / clank_hz * (0.8 + 0.4 * rng.random())
    env = _fade(len(out), 0.04, 0.35)
    return _finish(_mul(_sat(_norm(out, 1.0), drive), env))


def _rotor_spool(rng: random.Random, *, up: bool, dur: float = 1.8, blade_hz: float = 16.0,
                 thump_hz: float = 80.0, turbine_hz: float = 1250.0) -> List[float]:
    """Helicopter taking off (the turbine winds up, the blades bite, it flies off) or
    landing (the blades slow down, the skids touch the pad)."""
    n = _n(dur)
    out = [0.0] * n
    shape = _blade_pass(rng, thump_hz, 0.55, 800.0, 0.02)
    t = 0.0
    while t < dur:
        x = t / dur
        rate = blade_hz * ((0.4 + 0.6 * min(1.0, x * 1.6)) if up else (1.0 - 0.6 * x))
        amp = (min(1.0, 0.25 + x * 1.5) * (1.0 - max(0.0, x - 0.7) / 0.3 * 0.8)) if up \
            else (1.0 - 0.85 * x)
        _mix(out, shape, _n(t), amp)
        t += 1.0 / rate
    out = _norm(out[:n], 1.0)
    wenv = [(min(1.0, i / (n * 0.45)) ** 1.5 if up else (1.0 - i / n) ** 1.3) for i in range(n)]
    f0, f1 = (turbine_hz * 0.45, turbine_hz * 1.05) if up else (turbine_hz, turbine_hz * 0.4)
    whine = _sweep(f0, f1, n)
    _mix(whine, _sweep(f0 * 1.013, f1 * 1.013, n), 0, 0.7)
    _mix(whine, _sweep(f0 * 2.0, f1 * 2.0, n), 0, 0.3)
    _mix(out, _mul(_norm(whine, 1.0), wenv), 0, 0.16)
    _mix(out, _mul(_norm(_hp(_lp(_noise(rng, n), 7000.0), 2200.0), 1.0), wenv), 0, 0.16)
    wash = _mul(_norm(_hp(_lp(_noise(rng, n), 2600.0), 350.0), 1.0), wenv)
    _mix(out, wash, 0, 0.2)
    if not up:
        _mix(out, _blast(rng, dur=0.3, crack=0.3, blast=0.5, blast_tau=0.015, fc0=1500.0,
                         fc1=300.0, sub=0.8, sub_hz=80.0, sub_tau=0.04, roll=0.0, tail=0.0,
                         ring=0.4, ring_hz=(460.0, 1130.0), ring_tau=0.08), _n(0.55), 0.6)
    return _finish(_mul(_sat(_norm(out, 1.0), 1.5), _fade(n, 0.1, 0.25)))


#: blade-pass notes (Hz) of the gunship's four propellers: never quite in step, so the
#: drone beats ("wow-wow"); all are whole cycles of the 2 s loop
_PROP_HZ = (74.0, 75.5, 77.0, 78.5)
_PROP_AMPS = tuple(1.0 / (h ** 0.85) for h in range(1, 13))


def _prop_loop(rng: random.Random, length: float = 2.0) -> List[float]:
    """Seamless loop of a four-engined propeller plane: four buzzing props beating
    against each other, the bark of the exhaust stacks and the rush of air."""
    L = _n(length)
    out = [0.0] * L
    for k, f in enumerate(_PROP_HZ):
        _mix(out, _harm(f, L, _PROP_AMPS, rng), 0, 1.0 - 0.12 * k)
    out = _norm(out, 1.0)
    for k, f in enumerate(_PROP_HZ[::2]):           # exhaust stacks: half the prop note, rough
        ncyc = round(f * 0.5 * length)
        P = length / ncyc
        bark = _motor(rng, L, [c * P for c in range(ncyc)], [1.0] * ncyc, tau=0.011,
                      pipes=(118.0 + 14.0 * k, 260.0), rasp=0.5, wrap=True)
        _mix(out, _norm(bark, 1.0), 0, 0.45)
    air = _norm(_cyclic(_lp, _cyclic(_hp, _noise(rng, L), 500.0), 3500.0), 1.0)
    _mix(out, air, 0, 0.3)
    return _norm(_cyclic(_hp, _sat(_norm(out, 1.0), 1.8), 45.0), PEAK)


def _prop_runup(rng: random.Random, dur: float = 3.3) -> List[float]:
    """The gunship's engines cough into life and run up for the take-off roll."""
    n = _n(dur)
    out = [0.0] * n
    for k, f1 in enumerate(_PROP_HZ):
        start = 0.12 * k                            # one engine after the other
        ph = [0.0] * n
        acc, f = 0.0, 0.0
        for i in range(n):
            x = (i / RATE - start) / (dur - start)
            f = 0.0 if x < 0.0 else f1 * (0.32 + 0.68 * min(1.0, x * 1.25) ** 0.7)
            acc += TAU * f / RATE
            ph[i] = acc
        eng = [0.0] * n
        for h, a in enumerate(_PROP_AMPS[:9], 1):
            o = rng.random() * TAU
            for i in range(n):
                eng[i] += a * math.sin(h * ph[i] + o)
        s0 = _n(start)
        env = [0.0 if i < s0 else min(1.0, (i - s0) / (0.5 * RATE)) for i in range(n)]
        _mix(out, _mul(eng, env), 0, 1.0 - 0.12 * k)
        m = _n(0.05)                                # the starting cough
        cough = _mul(_lp(_noise(rng, m), 900.0), _decay(m, 0.012, 0.001))
        _mix(out, _norm(cough, 3.0), s0, 1.0)
    out = _norm(out, 1.0)
    rise = [min(1.0, 0.15 + i / (n * 0.7)) for i in range(n)]
    _mix(out, _mul(_norm(_hp(_lp(_noise(rng, n), 3500.0), 500.0), 1.0), rise), 0, 0.2)
    _mix(out, _mul(_rumble(rng, n, 160.0, 3.0, 0.3, 9.0, 0.5), rise), 0, 0.35)
    return _finish(_mul(_hp(_sat(_norm(out, 1.0), 1.8), 45.0), _fade(n, 0.03, 0.5)))


def _prop_takeoff(rng: random.Random, dur: float = 3.55) -> List[float]:
    """Full throttle: the four propellers howl up during the 3 s take-off roll, peak at
    lift-off and settle back to the notes of the flight drone."""
    n = _n(dur)
    out = [0.0] * n
    lift = 2.9

    def pitch(t: float) -> float:
        if t < lift:
            return 0.85 + 0.4 * (t / lift) ** 0.8
        return 1.0 + 0.25 * math.exp(-(t - lift) / 0.5)

    bend = [pitch(i / RATE) for i in range(n)]
    for k, f1 in enumerate(_PROP_HZ):
        ph = [0.0] * n
        acc = 0.0
        for i in range(n):
            acc += TAU * f1 * bend[i] / RATE
            ph[i] = acc
        eng = [0.0] * n
        for h, a in enumerate(_PROP_AMPS[:10], 1):
            o = rng.random() * TAU
            for i in range(n):
                eng[i] += a * math.sin(h * ph[i] + o)
        _mix(out, eng, 0, 1.0 - 0.12 * k)
    out = _norm(out, 1.0)
    swell = [min(1.0, 0.45 + 0.55 * i / (lift * RATE)) for i in range(n)]
    _mix(out, _mul(_norm(_hp(_lp(_noise(rng, n), 4500.0), 600.0), 1.0), swell), 0, 0.35)
    ground = [1.0 if i < lift * RATE else math.exp(-(i / RATE - lift) / 0.12) for i in range(n)]
    _mix(out, _mul(_rumble(rng, n, 180.0, 3.0, 0.3, 11.0, 0.5), ground), 0, 0.5)   # the wheels
    out = _mul(_sat(_norm(out, 1.0), 2.0), swell)
    return _finish(_mul(_hp(out, 45.0), _fade(n, 0.25, 0.7)))


# ---------------------------------------------------------------------------
# recipes: voices (formant synthesis - garbled radio chatter, no real words)
# ---------------------------------------------------------------------------

#: rough formant frequencies (F1, F2, F3) of a few vowels
_VOWELS = ((730.0, 1090.0, 2440.0), (530.0, 1840.0, 2480.0), (300.0, 2200.0, 2950.0),
           (570.0, 840.0, 2410.0), (330.0, 900.0, 2250.0), (660.0, 1720.0, 2410.0),
           (520.0, 1190.0, 2390.0), (490.0, 1350.0, 1690.0))
_BLOCK = 64


def _vocal(rng: random.Random, n: int, pitch: List[float], amp: List[float],
           formants: List[Tuple[float, float, float]], rough: float) -> List[float]:
    """Glottal buzz (+ breath) through three formant resonators; ``pitch``,
    ``amp`` and ``formants`` are given per block of ``_BLOCK`` samples."""
    out = [0.0] * n
    ph = 0.0
    y = [0.0] * 6
    tilt = 0.0
    kt = _k(1600.0)
    r_ = random.random
    sr = 1.0 / RATE
    bws = (90.0, 110.0, 160.0)
    gains = (1.0, 0.55, 0.3)
    rs = [math.exp(-math.pi * b / RATE) for b in bws]
    cur = list(formants[0])
    for blk in range(min(len(pitch), (n + _BLOCK - 1) // _BLOCK)):
        f0 = pitch[blk] * (1.0 + 0.012 * (r_() - 0.5))
        a = amp[blk]
        tgt = formants[blk]
        coef = []
        for j in range(3):
            cur[j] += (tgt[j] - cur[j]) * 0.25        # formant glide between vowels
            r = rs[j]
            coef.append((2.0 * r * math.cos(TAU * cur[j] / RATE), -r * r, (1.0 - r) * gains[j]))
        (c1a, c1b, g1), (c2a, c2b, g2), (c3a, c3b, g3) = coef
        y11, y12, y21, y22, y31, y32 = y
        dph = f0 * sr
        i0 = blk * _BLOCK
        for i in range(i0, min(n, i0 + _BLOCK)):
            ph += dph
            if ph >= 1.0:
                ph -= 1.0
            src = (1.0 - 2.0 * ph) + rough * (r_() * 2.0 - 1.0)
            tilt += (src - tilt) * kt
            s = tilt * a
            v1 = g1 * s + c1a * y11 + c1b * y12
            v2 = g2 * s + c2a * y21 + c2b * y22
            v3 = g3 * s + c3a * y31 + c3b * y32
            y12, y11, y22, y21, y32, y31 = y11, v1, y21, v2, y31, v3
            out[i] = v1 + v2 + v3
        y = [y11, y12, y21, y22, y31, y32]
    return out


def _syllable_plan(rng: random.Random, count: int, speed: float) -> List[tuple]:
    """(start s, duration s, vowel, consonant) of a garbled phrase."""
    plan = []
    t = 0.0
    for _ in range(count):
        d = (0.07 + 0.09 * rng.random()) / speed
        cons = rng.choice(("p", "p", "s", "", "", "n"))
        if cons == "s":
            t += 0.04 / speed
        plan.append((t, d, rng.choice(_VOWELS), cons))
        t += d + (0.015 + 0.03 * rng.random()) / speed
    return plan


def _voice(rng: random.Random, *, kind: str, faction: str) -> List[float]:
    """Radio acknowledgement: squelch, a garbled formant phrase (pitch contour
    by ``kind``), band-limited and driven like a field radio; the Coalition's
    radio is cleaner with a roger beep, the Raiders' rougher and crunchier."""
    raid = faction == "raiders"
    count = {"select": rng.randint(2, 3), "move": rng.randint(2, 4),
             "attack": rng.randint(3, 4)}[kind]
    speed = {"select": 1.0, "move": 1.1, "attack": 1.3}[kind]
    base = (92.0 if raid else 118.0) * (0.92 + 0.16 * rng.random())
    lead = 0.06
    plan = _syllable_plan(rng, count, speed)
    end = plan[-1][0] + plan[-1][1]
    n = _n(lead + end + 0.03)
    nb = (n + _BLOCK - 1) // _BLOCK
    pitch, amp, forms = [base] * nb, [0.0] * nb, [_VOWELS[6]] * nb
    for si, (t0, d, vow, cons) in enumerate(plan):
        b0, b1 = int((lead + t0) * RATE / _BLOCK), int((lead + t0 + d) * RATE / _BLOCK)
        p_syl = base * (1.0 + 0.25 * (rng.random() - 0.4))
        last = si == len(plan) - 1
        for b in range(b0, min(nb, b1 + 1)):
            x = (b - b0) / max(1, b1 - b0)
            p = p_syl * (1.0 - 0.04 * x)
            if last:
                # a question-like rise for "select", a firm fall for orders
                p *= (1.0 + 0.25 * x) if kind == "select" else (1.0 - 0.2 * x)
            if kind == "attack":
                p *= 1.12
            pitch[b] = p
            amp[b] = min(1.0, x * 6.0, (1.0 - x) * 5.0 + 0.1)
            forms[b] = vow if cons != "n" or x > 0.3 else (250.0, 1100.0, 2400.0)
    out = _vocal(rng, n, pitch, amp, forms, 0.25 if raid else 0.12)
    out = _norm(out, 1.0)
    for t0, d, vow, cons in plan:
        if cons == "p":
            m = _n(0.012)
            _mix(out, _norm(_mul(_hp(_noise(rng, m), 2200.0), _decay(m, 0.004, 0.001)), 1.0),
                 _n(lead + t0) - m // 2, 0.5)
        elif cons == "s":
            m = _n(0.05)
            sib = _mul(_bandpass(_noise(rng, m), 4200.0 if not raid else 3400.0, 1.5),
                       [min(1.0, i / (m * 0.3), (m - i) / (m * 0.3)) for i in range(m)])
            _mix(out, _norm(sib, 1.0), _n(lead + t0 - 0.045), 0.3)
    return _radio(rng, out, raid)


def _radio(rng: random.Random, out: List[float], raid: bool) -> List[float]:
    """Field radio: band limit, drive, carrier hiss, squelch at both ends; the
    Coalition's set is cleaner and ends on a roger beep, the Raiders' crunchier."""
    lo, hi = (480.0, 2300.0) if raid else (380.0, 2900.0)
    out = _lp(_lp(_hp(_hp(out, lo), lo), hi), hi * 1.3)
    out = _sat(_norm(out, 1.0), 4.5 if raid else 2.6)
    total = len(out) + _n(0.12)
    out += [0.0] * (total - len(out))
    hiss = _norm(_bandpass(_noise(rng, total), 2000.0, 0.7), 1.0)
    _mix(out, hiss, 0, 0.09 if raid else 0.045)
    m = _n(0.035)
    _mix(out, _norm(_mul(_bandpass(_noise(rng, m), 1800.0, 0.8), _decay(m, 0.012)), 1.0), 0,
         0.45)
    m = _n(0.09)
    tail_at = total - m
    _mix(out, _norm(_mul(_bandpass(_noise(rng, m), 2300.0, 0.6), _decay(m, 0.03, 0.002)), 1.0),
         tail_at, 0.55 if raid else 0.4)
    if not raid:
        mb = _n(0.055)
        beep = _mul(_sweep(1250.0, 1250.0, mb), [min(1.0, i / 60, (mb - i) / 60)
                                                 for i in range(mb)])
        _mix(out, beep, tail_at - mb - _n(0.01), 0.35)
    return _finish(out, 0.85)


#: recorded voice lines (``tools/make_voices.py``): dry speech, radio added here
VOICE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "voices")


def voice_line_files(faction: str, kind: str) -> List[str]:
    """The recorded lines for one faction and acknowledgement kind (sorted)."""
    try:
        names = os.listdir(VOICE_DIR)
    except OSError:
        return []
    pre = f"{faction}_{kind}_"
    return [os.path.join(VOICE_DIR, f) for f in sorted(names)
            if f.startswith(pre) and f.endswith(".wav")]


def _load_wav(path: str) -> List[float]:
    """A mono 16-bit WAV as floats at ``RATE`` (linear resampling), with the
    silence before and after the words trimmed."""
    import wave
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: 16-bit samples expected")
    a = array("h")
    a.frombytes(raw)
    if sys.byteorder == "big":
        a.byteswap()
    src = [a[i] / 32768.0 for i in range(0, len(a), ch)]
    peak = max((abs(v) for v in src), default=0.0)
    if peak <= 0.0:
        return [0.0] * _n(0.1)
    gate = peak * 0.02
    lo = next(i for i, v in enumerate(src) if abs(v) > gate)
    hi = len(src) - next(i for i, v in enumerate(reversed(src)) if abs(v) > gate)
    src = src[max(0, lo - sr // 100):min(len(src), hi + sr // 25)]
    if sr == RATE:
        return src
    step = sr / RATE
    m = int((len(src) - 1) / step)
    out = [0.0] * m
    for i in range(m):
        x = i * step
        k = int(x)
        f = x - k
        out[i] = src[k] * (1.0 - f) + src[k + 1] * f
    return out


def _voice_line(rng: random.Random, path: str, *, kind: str, faction: str) -> List[float]:
    """A recorded line through the field radio: a short lead-in, a little
    extra drive when the unit is ordered to attack."""
    raid = faction == "raiders"
    try:
        speech = _load_wav(path)
    except Exception:                       # missing / unreadable file: radio chatter
        return _voice(rng, kind=kind, faction=faction)
    lead = _n(0.06)
    out = [0.0] * lead + _norm(speech, 1.0)
    if kind == "attack":
        out = _sat(out, 1.6)
    return _radio(rng, out, raid)


def _death(rng: random.Random) -> List[float]:
    """A short death cry: a strained vowel whose pitch breaks downwards, breathy."""
    dur = 0.38 + 0.25 * rng.random()
    n = _n(dur)
    nb = (n + _BLOCK - 1) // _BLOCK
    f_hi = 230.0 + 140.0 * rng.random()
    f_lo = f_hi * (0.45 + 0.15 * rng.random())
    v0 = rng.choice((_VOWELS[0], _VOWELS[5], _VOWELS[1]))
    v1 = rng.choice((_VOWELS[6], _VOWELS[4], _VOWELS[7]))
    pitch, amp, forms = [], [], []
    for b in range(nb):
        x = b / max(1, nb - 1)
        pitch.append(f_hi * (f_lo / f_hi) ** (x ** 1.4) * (1.0 + 0.04 * math.sin(x * 40.0)))
        amp.append(min(1.0, x * 14.0) * (1.0 - x) ** 0.7)
        forms.append(v0 if x < 0.35 else v1)
    out = _vocal(rng, n, pitch, amp, forms, 0.45)
    breath = _mul(_bandpass(_noise(rng, n), 1500.0, 0.8), [a for a in amp for _ in range(_BLOCK)])
    _mix(out, _norm(breath, _peak(out) * 0.35), 0, 1.0)
    out = _sat(_norm(out, 1.0), 1.8)
    return _finish(_room(out, rng, 0.12, 0.15, 2200.0))


def _burn_death(rng: random.Random) -> List[float]:
    """A soldier burning to death (section 131): a longer, wavering cry in roaring flames."""
    n = _n(0.95 + 0.25 * rng.random())
    nb = (n + _BLOCK - 1) // _BLOCK
    top = 300.0 + 130.0 * rng.random()
    wob = rng.uniform(26.0, 34.0)
    v0, v1 = _VOWELS[0], rng.choice((_VOWELS[5], _VOWELS[1]))
    pitch, amp, forms = [], [], []
    for b in range(nb):
        x = b / max(1, nb - 1)
        pitch.append(top * (0.82 + 0.3 * x if x < 0.35 else 0.925 - 0.62 * (x - 0.35))
                     * (1.0 + 0.055 * math.sin(x * wob)))
        amp.append(min(1.0, x * 12.0) * (1.0 - x) ** 0.6 * (0.8 + 0.2 * math.sin(x * wob * 0.7)))
        forms.append(v0 if x < 0.6 else v1)
    out = _norm(_vocal(rng, n, pitch, amp, forms, 0.55), 1.0)
    roar = _mul(_lp(_noise(rng, n), 900.0), _decay(n, 0.55, 0.05))
    _mix(out, _norm(roar, 1.0), 0, 0.5)
    _mix(out, _debris(rng, n / RATE, 16, 0.05, n / RATE * 0.8, 1500.0, 4200.0), 0, 0.25)
    return _finish(_room(_sat(_norm(out, 1.0), 1.6), rng, 0.12, 0.15, 2400.0))


# ---------------------------------------------------------------------------
# recipes: tools and impacts
# ---------------------------------------------------------------------------

def _ricochet(rng: random.Random) -> List[float]:
    n = _n(0.32)
    f0 = 3200.0 + 1400.0 * rng.random()
    out = _mul(_sweep(f0, f0 * 0.45, n), _decay(n, 0.09, 0.002))
    out = _mul(out, [1.0 + 0.3 * math.sin(TAU * 38.0 * i / RATE) for i in range(n)])
    _mix(out, _crack(rng, 0.002, 2500.0), 0, 0.6)
    return _finish(out, 0.7)


def _medic(rng: random.Random) -> List[float]:
    """Medic at work: a bandage tearing off its roll, then a soft medkit beep."""
    n = _n(0.35)
    rip = _mul(_mul(_hp(_noise(rng, n), 1200.0), _fade(n, 0.02, 0.05)),
               [(0.5 + 0.5 * math.sin(TAU * (140.0 - 200.0 * i / n) * i / RATE)) ** 4
                for i in range(n)])
    out = _norm(rip, 0.8)
    mb = _n(0.07)
    beep = _mul(_sweep(1660.0, 1660.0, mb), [min(1.0, i / 80, (mb - i) / 80) for i in range(mb)])
    _mix(out, beep, _n(0.42), 0.3)
    return _finish(out, 0.7)


def _wrench(rng: random.Random) -> List[float]:
    """Engineer / bulldozer repairing: ratchet clicks and a metallic knock."""
    out: List[float] = []
    t = 0.0
    m = _n(0.012)
    for _ in range(7):
        click = _mul(_bandpass(_noise(rng, m), 3200.0 + 800.0 * rng.random(), 4.0),
                     _decay(m, 0.002, 0.0002))
        _mix(out, _norm(click, 1.0), _n(t), 0.7 + 0.3 * rng.random())
        t += 0.045 + 0.01 * rng.random()
    _mix(out, _metal((820.0, 1950.0, 3100.0), _n(0.3), 0.07, rng), _n(t + 0.06), 0.5)
    return _finish(_room(out, rng, 0.08, 0.2, 3000.0), 0.7)


def _knock(rng: random.Random, fc: float, ring: Sequence[float], g_ring: float = 0.4,
           dur: float = 0.06) -> List[float]:
    """One short steel-on-steel knock: a filtered click with a little ring."""
    m = _n(dur)
    out = _norm(_mul(_bandpass(_noise(rng, m), fc * (0.9 + 0.2 * rng.random()), 3.0),
                     _decay(m, 0.006, 0.0004)), 1.0)
    _mix(out, _metal(ring, _n(dur * 2.5), 0.03, rng), 0, g_ring)
    return out


def _construct(rng: random.Random) -> List[float]:
    """A construction site at work (played every ~2 s while a builder works):
    a rivet-gun burst, an arc welder spitting sparks, a heavy steel plate set
    down with a clang and a few chain links rattling - shuffled per variant so
    the site never repeats exactly."""
    n = _n(1.7)
    out = [0.0] * n
    beats = [0.05, 0.6, 1.1]
    rng.shuffle(beats)
    # rivet gun: a fast hammering burst with a pneumatic hiss under it
    t0 = beats[0]
    hits = rng.randint(8, 12)
    rate = 15.0 + 5.0 * rng.random()
    for k in range(hits):
        _mix(out, _knock(rng, 2400.0, (1180.0, 2630.0, 3900.0), 0.3), _n(t0 + k / rate),
             0.55 + 0.25 * rng.random())
    m = _n(hits / rate + 0.05)
    hiss = _mul(_bandpass(_noise(rng, m), 5200.0, 0.8),
                [min(1.0, i / 200, (m - i) / 900) for i in range(m)])
    _mix(out, _norm(hiss, 1.0), _n(t0), 0.12)
    # arc welder: a buzzing 100 Hz arc with crackling spark pops
    t1 = beats[1]
    m = _n(0.42)
    arc = _mul(_hp(_noise(rng, m), 1500.0),
               [(0.55 + 0.45 * math.sin(TAU * 100.0 * i / RATE)) * min(1.0, i / 400, (m - i) / 800)
                for i in range(m)])
    _mix(out, _norm(arc, 1.0), _n(t1), 0.22)
    _mix(out, _debris(rng, 0.45, 14, 0.0, 0.42, 2500.0, 6500.0), _n(t1), 0.35)
    # heavy plate set down: a low thud and a long inharmonic clang
    t2 = beats[2]
    _mix(out, _blast(rng, dur=0.35, crack=0.3, blast=0.4, blast_tau=0.012, fc0=1600.0, fc1=300.0,
                     sub=0.8, sub_hz=75.0 + 20.0 * rng.random(), sub_tau=0.05, roll=0.0,
                     tail=0.0), _n(t2), 0.7)
    base = 280.0 + 80.0 * rng.random()
    _mix(out, _metal((base, base * 2.37, base * 4.11, base * 6.2), _n(0.55), 0.14, rng),
         _n(t2 + 0.005), 0.45)
    # a few chain links rattling at the end
    tc = 1.35 + 0.15 * rng.random()
    for k in range(rng.randint(3, 6)):
        _mix(out, _knock(rng, 3600.0, (2100.0, 4300.0), 0.2, 0.03), _n(tc + k * 0.035 * (1 + rng.random())),
             0.25)
    return _finish(_room(out, rng, 0.18, 0.3, 2600.0), 0.75)


def _build_complete(rng: random.Random) -> List[float]:
    """A building finishes: locking bolts clunk home, hydraulics hiss, the
    power comes up with a rising hum, then the radio chime."""
    n = _n(1.25)
    out = [0.0] * n
    for k, at in enumerate((0.0, 0.09)):
        _mix(out, _blast(rng, dur=0.25, crack=0.4, blast=0.5, blast_tau=0.01, fc0=2200.0,
                         fc1=400.0, sub=0.7, sub_hz=95.0 - 15.0 * k, sub_tau=0.03, roll=0.0,
                         tail=0.0, ring=0.4, ring_hz=(520.0, 1310.0), ring_tau=0.05), _n(at), 0.6)
    m = _n(0.35)
    hiss = _mul(_bandpass(_noise(rng, m), 3000.0, 0.7), [math.exp(-i / (m * 0.3)) for i in range(m)])
    _mix(out, _norm(hiss, 1.0), _n(0.12), 0.25)
    m = _n(0.55)
    hum = _add(_sweep(55.0, 110.0, m), _sweep(110.0, 220.0, m), 0.5)
    hum = _add(hum, _sweep(165.0, 330.0, m), 0.25)
    hum = _mul(_sat(hum, 1.8), [min(1.0, i / (m * 0.6)) * min(1.0, (m - i) / (m * 0.15))
                                for i in range(m)])
    _mix(out, _norm(hum, 1.0), _n(0.2), 0.32)
    _mix(out, _chime([(523.3, 0.08), (784.0, 0.08), (1046.5, 0.26)]), _n(0.62), 0.55)
    return _finish(_room(out, rng, 0.12, 0.2, 3500.0), 0.8)


def _collapse(rng: random.Random) -> List[float]:
    """A building coming down: groaning steel, crumbling masonry, settling debris."""
    n = _n(1.6)
    out = [0.0] * n
    groan = [0.0] * n
    ph = 0.0
    for i in range(n):
        f = 150.0 - 70.0 * i / n + 12.0 * math.sin(TAU * 3.5 * i / RATE)
        ph += TAU * f / RATE
        groan[i] = math.sin(ph) + 0.5 * math.sin(2.03 * ph) + 0.3 * math.sin(3.1 * ph)
    _mix(out, _mul(_sat(groan, 2.5), _decay(n, 0.5, 0.15)), 0, 0.4)
    _mix(out, _rumble(rng, n, 220.0, 0.6, 0.1, 7.0, 0.8), 0, 0.8)
    _mix(out, _debris(rng, 1.6, 50, 0.15, 1.0, 400.0, 3000.0), 0, 0.6)
    return _finish(_room(out, rng, 0.3, 0.25, 1200.0))


def _crumble(rng: random.Random) -> List[float]:
    """A concrete wall segment breaking up."""
    n = _n(0.8)
    out = _blast(rng, dur=0.5, crack=0.5, blast=0.6, blast_tau=0.03, fc0=2500.0, fc1=300.0,
                 sub=0.6, sub_hz=70.0, sub_tau=0.06, roll=0.2, tail=0.0)
    _mix(out, _debris(rng, 0.8, 30, 0.05, 0.5, 300.0, 1800.0), 0, 0.8)
    return _finish(out[:n] if len(out) > n else out)


def _crush(rng: random.Random) -> List[float]:
    """Tracks smash a soldier (section 131): a heavy thud, cracking bones and a wet
    squelch that is pressed out and drips."""
    n = _n(0.62)
    out = _mul(_sat(_sweep(120.0, 42.0, n), 2.0), _decay(n, 0.07, 0.002))
    _mix(out, _mul(_lp(_noise(rng, n), 700.0), _decay(n, 0.045, 0.001)), 0, 1.0)
    for i in range(rng.randint(5, 7)):              # bones: short, dry, resonant snaps
        m = _n(rng.uniform(0.018, 0.04))
        f = rng.uniform(900.0, 2300.0)
        snap = _mul(_hp(_noise(rng, m), 900.0), _decay(m, 0.004, 0.0002))
        _mix(snap, _mul(_sweep(f, f * 0.7, m), _decay(m, 0.007, 0.0002)), 0, 0.7)
        _mix(out, snap, _n(0.012 + i * rng.uniform(0.016, 0.034)), rng.uniform(0.5, 0.95))
    m = _n(0.36)                                    # flesh: noise through a wobbling filter
    wet = _lp_sweep(_noise(rng, m), 2600.0, 420.0)
    f0, ph = rng.uniform(17.0, 24.0), rng.uniform(0.0, TAU)
    env = _decay(m, 0.11, 0.03)
    wet = [v * env[i] * (0.25 + 0.75 * abs(math.sin(ph + math.pi * f0 * i / RATE
                                                    * (1.0 - 0.4 * i / m))) ** 1.5)
           for i, v in enumerate(wet)]
    _mix(out, _norm(_hp(wet, 160.0), 1.0), _n(0.045), 0.85)
    for _ in range(4):                              # bubbles and drops
        m = _n(rng.uniform(0.025, 0.05))
        f = rng.uniform(260.0, 620.0)
        _mix(out, _mul(_sweep(f, f * 1.9, m), _decay(m, 0.012, 0.004)),
             _n(rng.uniform(0.14, 0.42)), rng.uniform(0.12, 0.3))
    return _finish(_sat(out, 1.7))


# ---------------------------------------------------------------------------
# legacy helpers (UI chimes and signals - fine as they were)
# ---------------------------------------------------------------------------

def _env(n: int, attack: float, decay_pow: float = 2.0) -> List[float]:
    """Attack / power-law decay envelope of n samples."""
    a = max(1, int(attack * RATE))
    out = []
    for i in range(n):
        if i < a:
            out.append(i / a)
        else:
            t = (i - a) / max(1, n - a)
            out.append((1.0 - t) ** decay_pow)
    return out


def _lowpass(x: List[float], k: float) -> List[float]:
    """One-pole low-pass with a coefficient meant for 22050 Hz (legacy recipes)."""
    return _lp(x, -math.log(1.0 - min(0.999, k)) * 22050.0 / TAU)


def _tone(freq: float, n: int, shape: str = "sine", phase: float = 0.0) -> List[float]:
    out = []
    w = TAU * freq / RATE
    for i in range(n):
        p = phase + w * i
        if shape == "square":
            out.append(1.0 if math.sin(p) >= 0 else -1.0)
        elif shape == "tri":
            out.append(2.0 / math.pi * math.asin(math.sin(p)))
        else:
            out.append(math.sin(p))
    return out


def _add(a: List[float], b: List[float], gb: float = 1.0) -> List[float]:
    return _mix(list(a), b, 0, gb)


def _concat(*parts: List[float]) -> List[float]:
    out: List[float] = []
    for p in parts:
        out.extend(p)
    return out


def _silence(sec: float) -> List[float]:
    return [0.0] * int(sec * RATE)


def _chime(notes: List[Tuple[float, float]], shape: str = "sine") -> List[float]:
    out: List[float] = []
    for hz, dur in notes:
        n = int(dur * RATE)
        t = _add(_tone(hz, n, shape), _tone(hz * 2.0, n), 0.25)
        out.extend(_mul(t, _env(n, 0.005, 1.6)))
    return _norm(out, 0.7)


def _ui_sounds(rng: random.Random) -> Dict[str, List[float]]:
    """Interface chimes, alarms and machinery signals."""
    s: Dict[str, List[float]] = {}
    n = _n(0.03)
    s["click"] = _norm(_mul(_add(_tone(1800, n, "tri"), _tone(900, n), 0.5),
                            _env(n, 0.001, 3.0)), 0.6)
    s["unit_ready"] = _chime([(659.3, 0.12), (987.8, 0.24)])
    s["complete"] = _chime([(523.3, 0.1), (659.3, 0.1), (784.0, 0.1), (1046.5, 0.3)])
    placed = _blast(rng, dur=0.35, crack=0.3, blast=0.7, blast_tau=0.02, fc0=2000.0,
                    fc1=300.0, sub=1.0, sub_hz=70.0, sub_tau=0.07, roll=0.15, tail=0.0,
                    ring=0.3, ring_hz=(420.0, 980.0), ring_tau=0.06)
    _mix(placed, _debris(rng, 0.45, 12, 0.03, 0.3, 500.0, 2600.0), 0, 0.35)   # settling gravel
    m = _n(0.22)
    _mix(placed, _norm(_mul(_bandpass(_noise(rng, m), 2600.0, 0.9),
                            [min(1.0, i / 300) * math.exp(-i / (m * 0.35)) for i in range(m)]),
                       1.0), _n(0.08), 0.18)                                       # hydraulic sigh
    s["placed"] = _norm(placed, PEAK)
    s["alert"] = _norm(_concat(_mul(_tone(880, _n(0.16), "square"), _env(_n(0.16), 0.005, 0.6)),
                               _silence(0.04),
                               _mul(_tone(660, _n(0.22), "square"), _env(_n(0.22), 0.005, 0.8))),
                       0.35)
    n = _n(0.25)
    s["error"] = _norm(_mul(_add(_tone(140, n, "square"), _tone(147, n, "square")),
                            _env(n, 0.005, 0.7)), 0.3)
    n = _n(0.7)
    s["power_down"] = _norm(_mul(_sweep(420.0, 120.0, n), _env(n, 0.01, 1.2)), 0.45)
    s["heal"] = _chime([(880.0, 0.08), (1174.7, 0.12)], "tri")
    # winch: ratchet clicks over a motor hum
    n = _n(0.55)
    hum = _lowpass(_scale(_tone(95, n, "square"), 0.25), 0.2)
    step = int(RATE / 28)
    for k in range(0, n - _n(0.01), step):
        _mix(hum, _mul(_noise(rng, _n(0.008)), _env(_n(0.008), 0.0005, 6.0)), k, 0.7)
    s["winch"] = _norm(_mul(hum[:n], _env(n, 0.02, 0.6)), 0.6)
    # clunk: a vehicle set down on the ground
    s["clunk"] = _blast(rng, dur=0.35, crack=0.3, blast=0.6, blast_tau=0.02, fc0=1800.0,
                        fc1=300.0, sub=0.9, sub_hz=75.0, sub_tau=0.05, roll=0.0, tail=0.1,
                        tail_tau=0.08, ring=0.45, ring_hz=(620.0, 910.0, 1730.0), ring_tau=0.07)
    knock = _mul(_lowpass(_noise(rng, _n(0.04)), 0.4), _env(_n(0.04), 0.001, 3.0))
    ting = _mul(_add(_tone(2100, _n(0.12)), _tone(3150, _n(0.12)), 0.5),
                _env(_n(0.12), 0.001, 4.0))
    s["repair"] = _norm(_concat(_add(ting, knock, 0.8), _silence(0.06), ting, _silence(0.08),
                                _add(ting, knock, 0.6)), 0.6)
    s["repaired"] = _chime([(659.3, 0.08), (880.0, 0.08), (1318.5, 0.18)], "tri")
    s["reloaded"] = _norm(_concat(knock, _silence(0.05), knock,
                                  _chime([(987.8, 0.07), (1318.5, 0.12)])), 0.6)
    s["radar_on"] = _chime([(523.3, 0.07), (784.0, 0.07), (1046.5, 0.07), (1568.0, 0.2)], "tri")
    n1, n2 = _n(0.14), _n(0.3)
    s["radar_off"] = _norm(_concat(_mul(_tone(660, n1, "square"), _env(n1, 0.005, 0.8)),
                                   _silence(0.03),
                                   _mul(_tone(330, n2, "square"), _env(n2, 0.005, 1.4))), 0.3)
    s["cash"] = _norm(_add(_chime([(1568.0, 0.06), (2093.0, 0.2)], "tri"), knock, 0.6), 0.6)
    n = _n(0.18)
    for name, f0, f1 in (("switch_on", 300.0, 700.0), ("switch_off", 650.0, 220.0)):
        s[name] = _norm(_concat(knock, _mul(_sweep(f0, f1, n), _env(n, 0.01, 1.5))), 0.5)
    s["research"] = _chime([(392.0, 0.09), (523.3, 0.09), (659.3, 0.09), (784.0, 0.09),
                            (1046.5, 0.35)], "tri")
    n = _n(0.9)
    ping = _mul(_tone(1250, n), _env(n, 0.002, 4.0))
    s["sonar"] = _norm(_add(ping, _silence(0.28) + ping[:n - _n(0.28)], 0.35), 0.5)
    n = _n(0.07)
    beep = _mul(_tone(1760, n, "tri"), _env(n, 0.003, 1.0))
    s["beacon"] = _norm(_concat(knock, _silence(0.05), beep, _silence(0.06), beep), 0.5)
    s["mark"] = _chime([(1318.5, 0.05), (1760.0, 0.05), (1318.5, 0.05), (1760.0, 0.1)], "tri")
    n = _n(0.6)
    hiss = _lp_sweep(_hp(_noise(rng, n), 300.0), 6000.0, 900.0)
    motor = _lp(_scale(_tone(70, n, "square"), 0.3), 300.0)
    s["hydraulic"] = _norm(_mul(_add(_norm(hiss, 0.8), motor, 0.8), _env(n, 0.05, 0.9)), 0.55)
    part: List[float] = []
    for f in (950, 700, 950, 700):
        m = _n(0.14)
        part = _concat(part, _mul(_tone(f, m, "square"), _env(m, 0.005, 0.4)))
    s["alarm"] = _norm(_lp(part, 4000.0), 0.35)
    m = _n(0.02)
    tk = _mul(_tone(2400, m), _env(m, 0.001, 2.0))
    s["tick"] = _norm(_concat(tk, _silence(0.2), tk, _silence(0.2), tk), 0.4)
    n = _n(0.12)
    zap = _mul(_mul(_tone(3200, n, "square"), _noise(rng, n)), _env(n, 0.001, 2.0))
    s["zap"] = _norm(_concat(_lp(zap, 7000.0),
                             _blast(rng, dur=0.25, crack=0.5, blast=0.8, blast_tau=0.02,
                                    fc0=3000.0, fc1=600.0, sub=0.4, sub_hz=120.0,
                                    sub_tau=0.03, roll=0.0, tail=0.0)), 0.5)
    m = _n(0.025)
    dry = _mul(_lowpass(_noise(rng, m), 0.6), _env(m, 0.001, 3.0))
    s["dry_fire"] = _norm(_concat(dry, _silence(0.12), dry), 0.5)
    n = _n(0.7)
    ph, siren = 0.0, []
    for i in range(2 * n):
        t = (i % n) / n
        ph += TAU * (520 + 520 * math.sin(math.pi * t)) / RATE
        siren.append(1.0 if math.sin(ph) > 0 else -1.0)
    s["missile_alarm"] = _norm(_mul(_lp(siren, 3000.0), _env(2 * n, 0.02, 0.3)), 0.35)
    s["missile_ready"] = _chime([(392.0, 0.1), (587.3, 0.1), (784.0, 0.1), (784.0, 0.25)],
                                "square")
    n = _n(0.06)
    beep = _mul(_tone(2350, n, "tri"), _env(n, 0.002, 1.0))
    s["lock"] = _norm(_concat(beep, _silence(0.04), beep), 0.5)
    return {k: _finish(v, _peak(v) or PEAK, 0.004) for k, v in s.items()}


# ---------------------------------------------------------------------------
# the catalogue
# ---------------------------------------------------------------------------

_P2 = (1.0, 0.95)
_P3 = (1.0, 0.94, 1.05)
_P4 = (1.0, 0.95, 1.04, 0.91)


def _recipes() -> Dict[str, Tuple[Callable[[random.Random], List[float]], int, tuple]]:
    """name -> (recipe(rng), distinct syntheses, pitch factor per variant)."""
    R: Dict[str, Tuple[Callable[[random.Random], List[float]], int, tuple]] = {}

    def add(name, fn, bases=1, pitches=(1.0,)):
        R[name] = (fn, bases, pitches)

    # -- small arms -------------------------------------------------------------
    rifle = dict(crack=1.0, crack_fc=2500.0, body_fc=4200.0, body_tau=0.012, thump=0.35,
                 thump_hz=180.0, thump_tau=0.02, dur=0.15, drive=2.4)
    add("rifle", lambda r: _burst(r, 3, 0.075, rifle, tail_tau=0.13, tail=0.32), 3, _P3)
    add("pistol", lambda r: _burst(r, 1, 0.1, dict(crack=0.8, crack_fc=3000.0, body_fc=4500.0,
                                                    body_tau=0.008, thump=0.3, thump_hz=260.0,
                                                    thump_tau=0.018, dur=0.12, drive=2.0),
                                   tail_tau=0.09, tail=0.28, tail_fc=3200.0), 2, _P3)
    mg = dict(crack=0.9, crack_fc=2400.0, body_fc=3200.0, body_tau=0.016, thump=0.45,
              thump_hz=130.0, thump_tau=0.03, mech=0.2, mech_hz=3000.0, dur=0.17, drive=2.6,
              punch=0.35, punch_hz=480.0, snap=0.45)
    add("mg", lambda r: _burst(r, 1, 0.1, mg, tail_tau=0.11, tail=0.28, echo=0.2,
                               echo_delay=0.085), 3, _P4)
    heli = dict(crack=0.9, crack_fc=2600.0, body_fc=3800.0, body_tau=0.01, thump=0.35,
                thump_hz=160.0, thump_tau=0.022, dur=0.11, drive=2.4, punch=0.3,
                punch_hz=520.0, snap=0.4)
    add("heli_mg", lambda r: _burst(r, 2, 0.05, heli, jitter=0.05, tail_tau=0.07, tail=0.18,
                                    tail_fc=3500.0), 3, _P3)
    auto = dict(crack=0.9, crack_fc=2200.0, body_fc=2400.0, body_tau=0.026, thump=0.8,
                thump_hz=95.0, thump_tau=0.05, mech=0.3, mech_hz=2700.0, dur=0.25, drive=2.2,
                punch=0.4, punch_hz=330.0, snap=0.3)
    add("autocannon", lambda r: _burst(r, 1, 0.1, auto, tail_tau=0.16, tail=0.32, echo=0.18,
                                       echo_delay=0.11), 2, _P3)
    hq = dict(auto, thump=0.85, thump_hz=80.0, body_fc=2000.0, body_tau=0.03, mech=0.3,
              mech_hz=2300.0)
    add("hq_cannon", lambda r: _burst(r, 2, 0.11, hq, tail_tau=0.16, tail=0.32), 2, _P2)
    flak = dict(crack=0.7, crack_fc=2000.0, body_fc=1900.0, body_tau=0.028, thump=0.9,
                thump_hz=100.0, thump_tau=0.05, dur=0.22, drive=2.0)
    add("flak", lambda r: _burst(r, 2, 0.11, flak, jitter=0.05, tail_tau=0.16, tail=0.3), 2,
        _P3)
    add("sniper", lambda r: _burst(r, 1, 0.1, dict(crack=1.0, crack_fc=2800.0, body_fc=3600.0,
                                                    body_tau=0.018, thump=0.6, thump_hz=120.0,
                                                    thump_tau=0.04, dur=0.25, drive=2.8),
                                   tail_tau=0.35, tail=0.3, tail_fc=2000.0, echo=0.3,
                                   echo_delay=0.32), 2, _P2)
    # -- cannons -----------------------------------------------------------------
    add("cannon", lambda r: _heavy_gun(r, 0.2, hz=62.0, bright=1.1, tear=0.22, delay=0.24), 2,
        _P3)
    # artillery: a deep, drawn-out boom that rolls over the hills and comes back
    add("artillery", lambda r: _heavy_gun(r, 1.0, hz=36.0, bright=0.8, brake=0.75, breech=0.1,
                                          breech_at=0.75, tear=0.35, tail=0.4, hills=3,
                                          delay=0.42, drive=2.2), 2, _P3)
    # mortar (section 75): the hollow "thunk" of a charge kicking the grenade out of the tube,
    # a short metallic ring of the barrel and a thin echo - far lighter than the artillery
    add("mortar", lambda r: _blast(r, dur=0.8, crack=0.45, crack_fc=1500.0, blast_tau=0.05,
                                   fc0=2400.0, fc1=260.0, sub=0.95, sub_hz=82.0, sub_tau=0.12,
                                   roll=0.3, roll_fc=280.0, roll_tau=0.25, whoosh=0.35,
                                   whoosh_dur=0.3, ring=0.28, ring_hz=(520.0, 1180.0),
                                   ring_tau=0.16, ring_at=0.02, tail=0.18, tail_tau=0.25,
                                   echo=0.2, echo_delay=0.4, drive=1.8), 2, _P3)
    add("tank_cannon", lambda r: _heavy_gun(r, 0.5, hz=46.0, brake=0.65, breech=0.14,
                                            breech_at=0.36, tail=0.32, delay=0.33), 2, _P3)
    # the tower's gun: harder and brighter, its steel mount rings
    add("tower_cannon", lambda r: _heavy_gun(r, 0.35, hz=56.0, bright=1.35, brake=0.35,
                                             breech=0.2, breech_at=0.27, tail=0.28,
                                             delay=0.27), 2, _P2)
    # naval guns: a round, open boom that skips far over the water
    add("naval_cannon", lambda r: _heavy_gun(r, 0.6, hz=42.0, bright=0.85, brake=0.8, tear=0.3,
                                             tail=0.42, hills=3, delay=0.38), 2, _P3)
    add("shell_whistle", lambda r: _whistle(r, 1.0, 1900.0, 650.0, vib_hz=9.0, vib=0.008,
                                            air=0.45, rise=1.8), 2, _P2)
    # -- rockets -----------------------------------------------------------------
    add("rocket", lambda r: _boosted(r, 0.35, dur=1.4, attack=0.05, hold=0.22, bang=0.9,
                                     light=0.03, crackle=0.5), 2, _P3)
    add("guided_rocket", lambda r: _boosted(r, 0.4, dur=1.6, attack=0.07, hold=0.32, bang=0.65,
                                            guide=0.35, crackle=0.45), 2, _P3)
    # the big single rockets (Longbow, ships): the booster catches, burns and flies off
    add("heavy_rocket", lambda r: _boosted(r, 0.85, dur=2.6, attack=0.12, hold=0.65, bang=1.0,
                                           light=0.07, crackle=0.7, tail=0.3, hills=2), 2, _P3)

    def pods(r):
        out = _launch(r, 0.2, dur=0.8, bang=0.8, burn=0.09, fade=0.2)
        return _finish(_mix(list(out), _launch(r, 0.2, dur=0.8, bang=0.8, burn=0.09, fade=0.2),
                            _n(0.13), 0.85))
    add("rocket_pods", pods, 2, _P2)
    add("salvo_rocket", lambda r: _launch(r, 0.25, dur=0.7, bang=0.7, burn=0.06, fade=0.16,
                                          crackle=0.45, tail=0.15), 2, _P4)
    add("torpedo", _torpedo, 2, _P2)

    def salvo(r):
        # the launcher slews onto the target, then the first rockets ignite
        n = _n(0.45)
        servo = _mul(_sweep(180.0, 260.0, n), _fade(n, 0.01, 0.02))
        out = _norm(_lp(_sat(servo, 3.0), 2500.0), 0.3)
        _mix(out, _norm(_mul(_lp(_noise(r, n), 1500.0), _decay(n, 0.1)), 0.15), 0)
        for k in range(3):
            _mix(out, _launch(r, 0.25, dur=0.7, bang=0.8, burn=0.07, fade=0.18),
                 _n(0.4 + k * 0.15), 0.9 - 0.1 * k)
        return _finish(out)
    add("salvo", salvo)
    add("flame", lambda r: _flame(r, 0.6), 3, _P3)
    add("barrel_throw", _barrel_throw, 2, _P2)
    # -- impacts and explosions -----------------------------------------------------
    add("impact", lambda r: _boom(r, 0.0, crunch=1.0, fragments=3, debris=8, echoes=2), 3, _P3)
    # an Artillery shell bursting: more earth and a longer roll than a tank shell
    add("shell_burst", lambda r: _boom(r, 0.38, crunch=0.8, fragments=6, debris=24, echoes=3),
        2, _P3)
    add("rocket_hit", lambda r: _boom(r, 0.12, crunch=0.4, fire=0.8, fragments=3, debris=6,
                                      echoes=2), 3, _P3)
    add("flak_burst", lambda r: _blast(r, dur=0.45, crack=1.0, crack_fc=3500.0, blast_tau=0.02,
                                       fc0=6000.0, fc1=1200.0, sub=0.3, sub_hz=110.0,
                                       sub_tau=0.03, roll=0.0, tail=0.35, tail_tau=0.18,
                                       drive=2.2), 2, _P3)
    add("ricochet", _ricochet, 3, _P2)
    add("explosion_small", lambda r: _boom(r, 0.2, crunch=0.4, fire=0.6, fragments=4,
                                           debris=12, echoes=2), 3, _P3)
    add("explosion_medium", lambda r: _boom(r, 0.45, crunch=0.3, fire=0.7, fragments=6,
                                            debris=22, echoes=3), 2, _P3)
    add("explosion_large", lambda r: _boom(r, 0.7, crunch=0.2, fire=0.8, fragments=8,
                                           debris=40, echoes=3), 2, _P3)
    add("bomb_whistle", lambda r: _whistle(r, 0.75, 1500.0, 520.0, air=0.25, rise=1.3), 2, _P3)
    add("bomb", lambda r: _boom(r, 0.8, crunch=0.3, fire=0.7, fragments=8, debris=45,
                                echoes=3), 2, _P3)
    add("missile_blast", lambda r: _boom(r, 1.0, crunch=0.2, fire=0.9, fragments=10,
                                         debris=60, echoes=4))
    add("collapse", _collapse, 2)
    add("crumble", _crumble, 2, _P2)
    add("crush", _crush, 3, _P2)
    add("barrel_impact", _barrel_impact, 2, _P2)
    add("crackle", _crackle, 2)
    add("ignite", _ignite)
    add("fizzle", _fizzle)
    add("missile_launch", _missile_launch)
    add("missile_incoming", _missile_incoming)
    # -- engines and rotors ------------------------------------------------------------
    add("loop_light", _buggy_loop)
    add("loop_truck", lambda r: _engine_loop(r, length=1.2, fire_hz=38.0, tau=0.012, fc=1000.0,
                                             res_hz=120.0, res=0.6, rumble=0.35, jitter=0.3,
                                             hiss=0.04, drive=1.8))
    add("loop_heavy", lambda r: _engine_loop(r, length=1.5, fire_hz=28.0, tau=0.016, fc=700.0,
                                             res_hz=80.0, res=0.7, rumble=0.45, rumble_fc=120.0,
                                             whine_hz=420.0, whine=0.05, clank_hz=9.0,
                                             clank=0.45, clank_fc=2300.0, drive=1.7))
    add("loop_dozer", lambda r: _engine_loop(r, length=1.2, fire_hz=33.0, tau=0.014, fc=850.0,
                                             res_hz=100.0, res=0.6, rumble=0.35, clank_hz=6.0,
                                             clank=0.3, clank_fc=1800.0, hiss=0.04,
                                             drive=1.9))
    add("loop_harvester", lambda r: _engine_loop(r, length=1.4, fire_hz=30.0, tau=0.015,
                                                 fc=750.0, res_hz=90.0, res=0.6, rumble=0.5,
                                                 rumble_fc=130.0, whine_hz=230.0, whine=0.1,
                                                 drive=1.6))
    add("rotor_light", lambda r: _rotor_loop(r, length=1.0, blade_hz=18.0, thump_hz=88.0,
                                             slap=0.6, slap_fc=850.0, tau=0.016, tail_hz=118.0,
                                             tail=0.16, turbine_hz=1650.0, turbine=0.1,
                                             wash=0.32))
    add("rotor_heavy", lambda r: _rotor_loop(r, length=1.2, blade_hz=11.0, thump_hz=56.0,
                                             slap=0.45, slap_fc=520.0, tau=0.032, tail_hz=84.0,
                                             tail=0.14, turbine_hz=980.0, turbine=0.16,
                                             wash=0.42, alt=0.2))
    add(PROP_LOOP, _prop_loop)
    add("prop_runup", _prop_runup)
    add("prop_takeoff", _prop_takeoff)
    add("rev_light", _buggy_rev, 2, _P2)
    add("rev_truck", lambda r: _engine_rev(r, dur=1.1, idle=24.0, top=55.0, hiss=0.05), 2, _P2)
    add("rev_heavy", lambda r: _engine_rev(r, dur=1.4, idle=18.0, top=40.0, tau=0.016, fc=700.0,
                                           res_hz=80.0, res=0.7, rumble=0.45, rumble_fc=120.0,
                                           whine=0.06, w0=250.0, w1=520.0, clank=0.4,
                                           clank_hz=8.0), 2, _P2)
    add("rev_dozer", lambda r: _engine_rev(r, dur=1.2, idle=22.0, top=48.0, tau=0.014, fc=850.0,
                                           res_hz=100.0, rumble=0.35, clank=0.25,
                                           clank_hz=6.0, hiss=0.05, drive=1.9), 2, _P2)
    add("heli_takeoff", lambda r: _rotor_spool(r, up=True))
    add("heli_land", lambda r: _rotor_spool(r, up=False))
    # -- weather (section 27) -------------------------------------------------------------
    add(STORM_LOOP, _storm_wind)
    add("storm_gust", _storm_gust)
    # -- old-world landmarks (section 46) ------------------------------------------------
    add(GEIGER_LOOP, _geiger)
    add("geiger_burst", _geiger_burst)
    add("uranium_charge", _uranium_charge)
    # -- ships (main's naval update) -------------------------------------------------------
    add(SHIP_LOOP, _ship_loop)
    add("ship_horn", _ship_horn, 2, _P2)
    add(SUB_LOOP, _sub_loop)
    add(TANKER_LOOP, _tanker_loop)
    add(SPEEDBOAT_LOOP, _speedboat_loop)
    add("sub_ping", _sub_ping, 2, _P2)
    add("sub_dive", _sub_dive, 2)
    add("sub_surface", _sub_surface, 2)
    add("splash", _splash, 3, _P3)
    add("ship_sink", _ship_sink, 2)
    # -- people --------------------------------------------------------------------------
    for fac in data.FACTION_IDS:
        for kind in ACK_KINDS:
            files = voice_line_files(fac, kind)
            if files:                       # recorded lines, one variant each
                def lines(f=fac, k=kind, fs=files, it=[0]):
                    def make(r):
                        path = fs[it[0] % len(fs)]
                        it[0] += 1
                        return _voice_line(r, path, kind=k, faction=f)
                    return make
                add(f"voice_{fac}_{kind}", lines(), len(files))
            else:                           # no recordings: garbled radio chatter
                add(f"voice_{fac}_{kind}", (lambda f, k: lambda r: _voice(r, kind=k,
                                                                          faction=f))(fac, kind), 3)
    add("death", _death, 4)
    add("burn_death", _burn_death, 3)
    add("medic", _medic, 1, _P2)
    add("wrench", _wrench, 2)
    add("construct", _construct, 3, _P2)
    add("build_complete", _build_complete, 1)
    return R


def sound_names() -> List[str]:
    """Every sound of the catalogue (recipes + UI)."""
    return sorted(set(_recipes()) | set(_UI_NAMES))


_UI_NAMES = ("click", "unit_ready", "complete", "placed", "alert", "error", "power_down", "heal",
             "winch", "clunk", "repair", "repaired", "reloaded", "radar_on", "radar_off", "cash",
             "switch_on", "switch_off", "research", "sonar", "beacon", "mark", "hydraulic",
             "alarm", "tick", "zap", "dry_fire", "missile_alarm", "missile_ready", "lock")


def synthesize_variants(seed: int = SEED, names: Optional[Sequence[str]] = None
                        ) -> Dict[str, List[List[float]]]:
    """Every sound (or only ``names``) as a list of float variants in [-1, 1]
    (mono, ``RATE`` Hz).  Deterministic for a seed."""
    want = set(names) if names is not None else None
    out: Dict[str, List[List[float]]] = {}
    if want is None or want & set(_UI_NAMES):
        for k, v in _ui_sounds(random.Random(seed)).items():
            if want is None or k in want:
                out[k] = [v]
    for i, (name, (fn, bases, pitches)) in enumerate(sorted(_recipes().items())):
        if want is not None and name not in want:
            continue
        rng = random.Random(seed * 7919 + zlib.crc32(name.encode()))
        made = [fn(rng) for _ in range(max(1, bases))]
        count = max(len(pitches), len(made))
        vs = []
        for j in range(count):
            base = made[j % len(made)]
            p = pitches[j % len(pitches)]
            vs.append(base if name in LOOP_NAMES else _repitch(base, p))
        out[name] = vs
    return out


def synthesize_all(seed: int = SEED) -> Dict[str, List[float]]:
    """All game sounds (first variant each) as float sample lists (mono, ``RATE`` Hz)."""
    return {k: v[0] for k, v in synthesize_variants(seed).items()}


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


def _resample(samples: Sequence[int], src: int, dst: int) -> array:
    """int16 mono samples from ``src`` Hz to ``dst`` Hz (linear interpolation)."""
    if src == dst or len(samples) < 2:
        return array("h", samples)
    k = src / dst
    n = max(1, int((len(samples) - 1) / k))
    out = array("h", bytes(2 * n))
    for i in range(n):
        p = i * k
        j = int(p)
        a = samples[j]
        out[i] = int(a + (samples[j + 1] - a) * (p - j))
    return out


# ---------------------------------------------------------------------------
# the bank: int16 PCM of every variant, cached on disk
# ---------------------------------------------------------------------------

class SoundBank:
    """int16 mono PCM (``RATE`` Hz) of every variant plus, per sound, its peak
    envelope (max |sample| of all variants per ``ENV_BLOCK``, used by the
    limiter to predict the peak of the mix)."""

    def __init__(self, pcm: Dict[str, List[array]], envs: Dict[str, List[float]], source: str):
        self.pcm = pcm
        self.envs = envs
        self.source = source            # "cache" | "synth"

    @classmethod
    def from_floats(cls, variants: Dict[str, List[List[float]]]) -> "SoundBank":
        pcm: Dict[str, List[array]] = {}
        envs: Dict[str, List[float]] = {}
        blk = _n(ENV_BLOCK)
        for name, vs in variants.items():
            pcm[name] = [array("h", [int(v * 32767.0) for v in x]) for x in vs]
            env: List[float] = []
            for x in vs:
                for k, i in enumerate(range(0, len(x), blk)):
                    seg = x[i:i + blk]
                    p = max(max(seg), -min(seg))
                    if k < len(env):
                        env[k] = max(env[k], p)
                    else:
                        env.append(p)
            envs[name] = [round(v, 4) for v in env]
        return cls(pcm, envs, "synth")


def cache_path() -> str:
    """Versioned cache file in the user directory."""
    from .settings import user_dir
    return os.path.join(user_dir(), CACHE_DIR, f"sfx_v{SYNTH_VERSION}_{RATE}.bin")


def _cache_key() -> str:
    return f"{SYNTH_VERSION}:{RATE}:{SEED}"


def save_cache(bank: SoundBank, path: str) -> bool:
    """Write ``bank`` atomically (temp file + rename); older versions are removed."""
    try:
        d = os.path.dirname(path)
        os.makedirs(d, exist_ok=True)
        index: Dict[str, List[List[int]]] = {}
        blob = array("h")
        for name in sorted(bank.pcm):
            spans = []
            for x in bank.pcm[name]:
                spans.append([len(blob), len(x)])
                blob.extend(x)
            index[name] = spans
        if sys.byteorder != "little":
            blob.byteswap()
        raw = blob.tobytes()
        header = json.dumps({"key": _cache_key(), "index": index, "envs": bank.envs,
                             "size": len(raw), "crc": zlib.crc32(raw)}).encode()
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(_CACHE_MAGIC + struct.pack("<I", len(header)) + header + raw)
        os.replace(tmp, path)
        for fn in os.listdir(d):         # drop the caches of older synth versions
            if fn.startswith("sfx_v") and fn.endswith(".bin") and \
                    os.path.join(d, fn) != path:
                try:
                    os.remove(os.path.join(d, fn))
                except OSError:
                    pass
        return True
    except (OSError, ValueError, TypeError):
        return False


def load_cache(path: str) -> Optional[SoundBank]:
    """The cached bank, or None if the file is missing, stale or corrupt."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
        m = len(_CACHE_MAGIC)
        if blob[:m] != _CACHE_MAGIC:
            return None
        (hl,) = struct.unpack("<I", blob[m:m + 4])
        head = json.loads(blob[m + 4:m + 4 + hl].decode())
        raw = blob[m + 4 + hl:]
        if head.get("key") != _cache_key() or head.get("size") != len(raw) or \
                head.get("crc") != zlib.crc32(raw):
            return None
        data_ = array("h")
        data_.frombytes(raw)
        if sys.byteorder != "little":
            data_.byteswap()
        pcm: Dict[str, List[array]] = {}
        for name, spans in head["index"].items():
            vs = []
            for off, n in spans:
                if off < 0 or n <= 0 or off + n > len(data_):
                    return None
                vs.append(data_[off:off + n])
            pcm[name] = vs
        if set(pcm) != set(sound_names()):
            return None
        envs = {k: [float(e) for e in v] for k, v in head["envs"].items()}
        if set(envs) != set(pcm):
            return None
        return SoundBank(pcm, envs, "cache")
    except (OSError, ValueError, KeyError, TypeError, struct.error, UnicodeDecodeError):
        return None


def build_bank(use_cache: bool = True, path: Optional[str] = None) -> SoundBank:
    """Load the bank from the cache or synthesise it (and write the cache)."""
    if use_cache:
        try:
            path = path or cache_path()
        except OSError:
            path = None
        if path:
            bank = load_cache(path)
            if bank is not None:
                return bank
    bank = SoundBank.from_floats(synthesize_variants())
    if use_cache and path:
        save_cache(bank, path)
    return bank


_BANK: Optional[SoundBank] = None
_BANK_LOCK = threading.Lock()
_BANK_THREAD: Optional[threading.Thread] = None
_BANK_ERROR: Optional[str] = None


def _bank_worker() -> None:
    global _BANK, _BANK_ERROR
    try:
        bank = build_bank()
    except Exception as exc:          # pragma: no cover - a broken synth must not crash
        _BANK_ERROR = str(exc)
        return
    with _BANK_LOCK:
        if _BANK is None:
            _BANK = bank


def get_bank(block: bool = True) -> Optional[SoundBank]:
    """The process-wide bank.  ``block=False`` starts (or keeps) building it
    in a background thread and returns None until it is ready."""
    global _BANK, _BANK_THREAD
    with _BANK_LOCK:
        if _BANK is not None:
            return _BANK
        t = _BANK_THREAD
        if not block:
            if t is None or not t.is_alive():
                t = threading.Thread(target=_bank_worker, name="sfx-synth", daemon=True)
                _BANK_THREAD = t
                t.start()
            return None
    if t is not None and t.is_alive():
        t.join()
    with _BANK_LOCK:
        if _BANK is None:
            _BANK = build_bank()
        return _BANK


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


def pan_gains(pan: float) -> Tuple[float, float]:
    """Equal-power left / right gains for ``pan`` in -1 (left) .. 1 (right);
    a centred sound plays at full volume on both sides."""
    th = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi * 0.25
    return min(1.0, _SQRT2 * math.cos(th)), min(1.0, _SQRT2 * math.sin(th))


def sound_category(name: str) -> str:
    if name.startswith("voice_"):
        return "voice"
    return _CATEGORY.get(name, "ui")


class _Voice:
    """One playing one-shot."""
    __slots__ = ("ch", "snd", "name", "cat", "prio", "start", "length", "vol", "l", "r",
                 "env", "applied", "ack", "key")

    def __init__(self, ch, snd, name, start, length, vol, l, r, env, ack=False):
        self.ch, self.snd, self.name = ch, snd, name
        self.cat = sound_category(name)
        self.prio = _CAT_PRIO[self.cat]
        self.start, self.length = start, length
        self.vol, self.l, self.r = vol, l, r
        self.env = env
        self.applied = -1.0
        self.ack = ack
        self.key = 0                    # serial number (trace)


class _Loop:
    """A looping engine / rotor bed (one mixer channel per engine class)."""
    __slots__ = ("ch", "snd", "vol", "target", "pan", "applied")

    def __init__(self):
        self.ch = None
        self.snd = None
        self.vol = 0.0
        self.target = 0.0
        self.pan = 0.0
        self.applied = (-1.0, -1.0)


class SoundManager:
    """Plays synthesised effects for world events.

    ``SoundManager(volume)`` initialises the mixer if needed; when that fails
    every method silently does nothing (``enabled`` is False).  With
    ``background=True`` the sounds are loaded / synthesised in a background
    thread (``ready`` turns True when they are available; until then plays
    are silently skipped).

    Set ``listener`` to the camera's world rect (``pygame.Rect``) to get
    distance attenuation and stereo panning; ``human_pid`` selects whose
    notifications (unit ready, construction complete, ...) are voiced.
    ``trace`` (a list, None = off) records every voice start / volume change
    for offline analysis.
    """

    def __init__(self, volume: float = 0.6, enabled: bool = True,
                 clock: Callable[[], float] = time.perf_counter, background: bool = False):
        self.volume = _volume(volume, 0.6)
        self.enabled = False
        self.sounds: Dict[str, "pygame.mixer.Sound"] = {}
        self.variants: Dict[str, List["pygame.mixer.Sound"]] = {}
        self.human_pid = 0
        self.listener: Optional[pygame.Rect] = None
        self.trace: Optional[list] = None
        self._clock = clock
        self._rng = random.Random()
        self._last: Dict[str, float] = {}
        self._last_variant: Dict[str, int] = {}
        self._lengths: Dict[str, float] = {}
        self._envs: Dict[str, List[float]] = {}
        self._voices: List[_Voice] = []
        self._loops: Dict[str, _Loop] = {n: _Loop() for n in LOOP_NAMES}
        self._bus = 1.0
        self._duck_until = -1e9
        self._update_t: Optional[float] = None
        self._ambient_t = 0.0
        self._geiger_t = 0.0
        self._geiger_level: Tuple[float, float] = (0.0, 0.0)
        self._heli_landed: Dict[int, bool] = {}
        #: section 14 (R6): last destination of each helicopter, and per rotor
        #: class [burst start, burst end, attenuation, pan]
        self._heli_goal: Dict[int, Optional[tuple]] = {}
        self._plane_state: Dict[int, str] = {}      # gunship flight state at the last scan
        self._rotor_burst: Dict[str, list] = {n: [-1e9, -1e9, 0.0, 0.0] for n in BURST_LOOPS}
        self._ack_t = -1e9
        self._seq = 0
        self._loaded = False
        self._pending_names: Optional[List[str]] = None
        self._freq = RATE
        self._channels = 2
        #: sounds waiting for their time: [due, name, volume, x, y, tag]
        self._pending: List[list] = []
        if enabled:
            self._init(background)

    # ------------------------------------------------------------------
    # set-up
    # ------------------------------------------------------------------
    def _init(self, background: bool) -> None:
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
            self._freq, self._channels = freq, channels
            if pygame.mixer.get_num_channels() < _NUM_CHANNELS:
                pygame.mixer.set_num_channels(_NUM_CHANNELS)
            self.enabled = True
            bank = get_bank(block=not background)
            if bank is not None:
                self._loaded = self._load(bank)
        except Exception as exc:       # no audio device, broken driver, ...
            self.sounds.clear()
            self.variants.clear()
            self.enabled = False
            print(f"[sound] disabled: {exc}", file=sys.stderr)

    def _load(self, bank: SoundBank, budget: Optional[float] = None) -> bool:
        """Create the mixer sounds from the int16 bank (C-level copies).  With
        a ``budget`` (s) only as many sounds as fit in it are made, the rest on
        the next calls, so a background load never stalls a frame.  Returns
        True when every sound is loaded."""
        if self._pending_names is None:
            self._pending_names = sorted(bank.pcm)
        t0 = time.perf_counter()
        stereo = self._channels == 2
        while self._pending_names:
            name = self._pending_names.pop()
            vs = bank.pcm[name]
            snds = []
            for mono in vs:
                if self._freq != RATE:
                    mono = _resample(mono, RATE, self._freq)
                if stereo:
                    buf = array("h", bytes(4 * len(mono)))
                    buf[0::2] = mono
                    buf[1::2] = mono
                elif self._channels == 1:
                    buf = mono
                else:
                    buf = array("h", bytes(2 * self._channels * len(mono)))
                    for c in range(self._channels):
                        buf[c::self._channels] = mono
                snds.append(pygame.mixer.Sound(buffer=buf.tobytes()))
            self.variants[name] = snds
            self.sounds[name] = snds[0]
            self._lengths[name] = max(len(m) for m in vs) / RATE
            self._envs[name] = bank.envs.get(name) or [PEAK]
            if name in self._loops:
                self._loops[name].snd = snds[0]
            if budget is not None and time.perf_counter() - t0 > budget:
                break
        return not self._pending_names

    @property
    def ready(self) -> bool:
        """True once every sound is loaded (at once with ``background=False``;
        asking finishes a background load that has its bank already)."""
        return self._poll(None)

    def _poll(self, budget: Optional[float] = _LOAD_BUDGET) -> bool:
        """Load what is available; True if (some) sounds can be played."""
        if self._loaded:
            return True
        if not self.enabled:
            return False
        if _BANK is not None:
            try:
                self._loaded = self._load(_BANK, budget)
            except Exception as exc:     # pragma: no cover
                self.enabled = False
                self.sounds.clear()
                self.variants.clear()
                print(f"[sound] disabled: {exc}", file=sys.stderr)
                return False
            return self._loaded if budget is None else bool(self.sounds)
        if _BANK_ERROR is not None:
            self.enabled = False
        return False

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
        f = 1.0 - (d - half) / (half * 2.0)
        return f * f * (3.0 - 2.0 * f)

    def _pan(self, x: Optional[float]) -> float:
        lr = self.listener
        if lr is None or x is None:
            return 0.0
        return max(-1.0, min(1.0, (x - lr.centerx) / max(1.0, lr.w * 0.5))) * 0.8

    def _trace(self, *rec) -> None:
        if self.trace is not None:
            self.trace.append(rec)

    # ------------------------------------------------------------------
    # one-shots
    # ------------------------------------------------------------------
    def _alive(self, now: float) -> List[_Voice]:
        keep = []
        for v in self._voices:
            if now - v.start < v.length + 0.05:
                try:
                    if v.ch.get_busy():
                        keep.append(v)
                        continue
                except Exception:
                    pass
            self._trace("end", now, v.key)
        self._voices = keep
        return keep

    def _release(self, v: _Voice, now: float, fade_ms: int = 0) -> None:
        try:
            if v.ch.get_sound() is v.snd:
                if fade_ms > 0:
                    v.ch.fadeout(fade_ms)
                else:
                    v.ch.stop()
        except Exception:
            pass
        if v in self._voices:
            self._voices.remove(v)
        self._trace("end", now, v.key)

    def play(self, name: str, volume: float = 1.0, x: Optional[float] = None,
             y: Optional[float] = None) -> bool:
        """Play a sound by name (a random variant, throttled, positioned).
        Returns True if it was started."""
        return self._start(name, volume, x, y) is not None

    def _start(self, name: str, volume: float, x: Optional[float], y: Optional[float],
               ack: bool = False) -> Optional[_Voice]:
        if not self.enabled or self.volume <= 0.0 or not self._poll():
            return None
        snds = self.variants.get(name)
        if not snds:
            return None
        att = self._attenuation(x, y)
        vol = volume * self.volume * att
        if vol <= 0.02:
            return None
        now = self._clock()
        if now - self._last.get(name, -1e9) < _MIN_GAP.get(name, _DEFAULT_GAP):
            return None
        voices = self._alive(now)
        if sum(1 for v in voices if v.name == name) >= _MAX_VOICES.get(name, _DEFAULT_VOICES):
            return None
        cat = sound_category(name)
        prio = _CAT_PRIO[cat]
        same = [v for v in voices if v.cat == cat]
        if len(same) >= _CAT_VOICES[cat]:
            # the category is full: the oldest of its kind makes room (fades out)
            self._release(min(same, key=lambda v: v.start), now, 25)
        ch = None
        if len(self._voices) < _MAX_ONESHOTS:
            try:
                ch = pygame.mixer.find_channel(False)
            except Exception:
                ch = None
        if ch is None:
            # no channel left: steal the oldest voice of the lowest priority below ours
            cands = [v for v in self._voices if v.prio < prio or (v.prio == prio and
                                                                   v.cat == cat)]
            if not cands:
                return None
            victim = min(cands, key=lambda v: (v.prio, v.start))
            ch = victim.ch
            self._release(victim, now)
        # a different variant than last time, a little random level variation
        k = len(snds)
        i = self._rng.randrange(k)
        if k > 1 and i == self._last_variant.get(name):
            i = (i + 1 + self._rng.randrange(k - 1)) % k
        self._last_variant[name] = i
        snd = snds[i]
        gain = _VOICE_GAIN if name.startswith("voice_") else _GAIN.get(name, 0.6)
        vol = min(1.0, vol * gain * (1.0 - 0.12 * self._rng.random()))
        l, r = pan_gains(self._pan(x))
        v = _Voice(ch, snd, name, now, self._lengths.get(name, 0.3), vol, l, r,
                   self._envs.get(name) or [PEAK], ack)
        if v.prio >= _CAT_PRIO["boom"]:
            self._duck_until = now + _DUCK_TIME
        self._seq += 1
        v.key = self._seq
        self._voices.append(v)
        self._limit(now, 0.0)
        g = self._voice_gain(v, now)
        try:
            ch.set_volume(vol * g * l, vol * g * r)
            ch.play(snd)
        except Exception:
            self._voices.remove(v)
            return None
        v.applied = g
        self._last[name] = now
        self._trace("start", now, v.key, name, i, vol * g * l, vol * g * r)
        return v

    def _voice_gain(self, v: _Voice, now: float) -> float:
        g = self._bus
        if v.prio <= _CAT_PRIO["gun"] and now < self._duck_until:
            g *= _DUCK
        return g

    def bus_level(self, now: Optional[float] = None) -> float:
        """Predicted peak of the mix before the limiter.  Each voice contributes
        its volume x its peak envelope over the next ``ENV_BLOCK`` s; the
        loudest one is assumed to add coherently, the rest as a power sum
        (uncorrelated noise), plus ``_COHERENCE`` of their coherent excess."""
        now = self._clock() if now is None else now
        amps = []
        for v in self._voices:
            k = int(max(0.0, now - v.start) / ENV_BLOCK)
            env = v.env
            if k < len(env):
                amps.append(v.vol * max(env[k:k + 2]))
        for lp in self._loops.values():
            if lp.ch is not None and lp.vol > 0.0:
                amps.append(lp.vol * self.volume * PEAK)
        if not amps:
            return 0.0
        top = max(amps)
        rest = sum(amps) - top
        power = math.sqrt(max(0.0, sum(a * a for a in amps) - top * top))
        return top + power + _COHERENCE * (rest - power)

    def _limit(self, now: float, dt: float) -> None:
        """Bus limiter: instant attack, slow release; re-applies the channel volumes."""
        level = self.bus_level(now)
        target = 1.0 if level <= _LIMIT_LEVEL else _LIMIT_LEVEL / level
        if target < self._bus:
            self._bus = target
        else:
            self._bus = min(target, self._bus + _LIMIT_RELEASE * dt)
        for v in self._voices:
            g = self._voice_gain(v, now)
            if abs(g - v.applied) > 0.02:
                try:
                    if v.ch.get_sound() is v.snd:
                        v.ch.set_volume(v.vol * g * v.l, v.vol * g * v.r)
                        self._trace("vol", now, v.key, v.vol * g * v.l, v.vol * g * v.r)
                except Exception:
                    pass
                v.applied = g

    def schedule(self, delay: float, name: str, volume: float = 1.0,
                 x: Optional[float] = None, y: Optional[float] = None, tag=None) -> None:
        """Play ``name`` in ``delay`` seconds (see :meth:`update`)."""
        if self.enabled:
            self._pending.append([self._clock() + max(0.0, delay), name, volume, x, y, tag])
            if len(self._pending) > 24:
                self._pending.pop(0)

    def update(self) -> None:
        """Play the scheduled sounds that are due, run the limiter (once per frame)."""
        if not self.enabled or not self._poll():
            return
        now = self._clock()
        dt = 0.0 if self._update_t is None else max(0.0, min(0.25, now - self._update_t))
        self._update_t = now
        if self._pending:
            due = [p for p in self._pending if p[0] <= now]
            if due:
                self._pending = [p for p in self._pending if p[0] > now]
                for p in due:
                    self.play(p[1], p[2], p[3], p[4])
        if self._voices or self._bus < 1.0:
            self._alive(now)
            self._limit(now, dt)

    def fire_ambience(self, points) -> bool:
        """Crackle of the burning fields at world ``points`` (throttled by the
        sound's minimum gap); louder the more fires burn near the camera."""
        if not self.enabled or not points:
            return False
        lr = self.listener
        if lr is None:
            x, y = points[0]
            return self.play("crackle", 0.6, x, y)
        cx, cy = lr.center
        x, y = min(points, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        near = sum(1 for p in points if lr.collidepoint(p[0], p[1]))
        return self.play("crackle", min(1.0, 0.5 + 0.1 * near), x, y)

    # ------------------------------------------------------------------
    # world events
    # ------------------------------------------------------------------
    def handle(self, event: dict) -> None:
        """Voice one world event (unknown types are ignored)."""
        if not self.enabled:
            return
        t = event.get("type")
        x, y = event.get("x"), event.get("y")
        try:
            if t == "shot":
                self._shot(event)
            elif t == "explosion":
                size = event.get("size", "medium")
                if size == "small" and not event.get("air"):
                    # may be a soldier dying ("destroyed" follows): decided in update()
                    self.schedule(0.0, "explosion_small", 1.0, x, y, tag=(x, y))
                else:
                    self.play(f"explosion_{size}", 1.0, x, y)
                if event.get("blast"):
                    # a loaded oil harvester: the crude goes up in a roaring fireball
                    self.play("bomb", 1.0, x, y)
                    self.play("ignite", 1.0, x, y)
            elif t == "destroyed":
                self._destroyed(event)
            elif t == "impact":
                w = event.get("warhead")
                snd = _WEAPON_IMPACT.get(event.get("weapon")) or _IMPACT_SOUND.get(w)
                if event.get("water") and w in _SPLASH_LEVEL:
                    # a hit in open water throws up a splash (section 45: ships)
                    self.play("splash", _SPLASH_LEVEL[w], x, y)
                    if w in ("mg", "autocannon", "ap", "sniper", "flak", "cannon"):
                        return                          # no ricochet / blast off water
                if w == "ram" or event.get("ram"):
                    self.play("crumble", 0.7, x, y)     # the blade grinds into the target
                elif snd is not None:
                    self.play(snd[0], snd[1], x, y)
                elif w == "flak" and float(event.get("z", 0.0) or 0.0) > 4.0:
                    self.play("flak_burst", 0.8, x, y)
                elif w in _RICOCHET_WARHEADS and self._rng.random() < _RICOCHET_CHANCE:
                    self.play("ricochet", 0.7, x, y)
            elif t == "salvo":
                self.play("salvo", 1.0, x, y)
            elif t == "bomb_drop":
                self.play("bomb_whistle", 1.0, x, y)
            elif t == "para_jump":
                self.play("hydraulic", 0.45, x, y)
            elif t == "bomb_explode":
                self.play("bomb", 1.0, x, y)
            elif t == "unload" and event.get("bailout"):
                # section 15: the crew of a wrecked Patrol Jeep scrambles out
                self.play("clunk", 0.7, x, y)
            elif t in ("pickup", "unload") and event.get("boat"):
                # transport boat (section 52): over the bow ramp - boots, or a
                # heavier clunk for a vehicle
                self.play("clunk", 0.4 if event.get("infantry") else 0.7, x, y)
            elif t in ("pickup", "unload") and event.get("infantry"):
                # soldiers climb in / jump out of the landed transport
                # (a Patrol Jeep: a softer door clunk)
                self.play("clunk", 0.35 if event.get("ground") else 0.45, x, y)
            elif t == "pickup":
                self.play("winch", 1.0, x, y)
            elif t == "unload":
                self.play("clunk", 1.0, x, y)
            elif t == "crush":
                self.play("crush", 1.0, x, y)
            elif t == "intercept":
                self.play("zap", 1.0, x, y)
            elif t == "smoke":
                self.play("zap", 0.7, x, y)             # (section 118: the grenades pop
                self.play("fizzle", 1.0, x, y)          # and hiss)
            elif t == "flare":
                self.play("zap", 0.8, x, y)             # (section 71: a flare pops)
            elif t == "gunship_taxi":
                self.play("prop_runup", 1.0, x, y)      # the engines start and run up
            elif t in ("gunship_liftoff", "gunship_landed"):
                self.play("clunk", 0.6, x, y)
            elif t == "gunship_divert":
                self.play("clunk", 0.8, x, y)
            elif t in ("gunship_refuel", "plane_fuelled"):
                self.play("winch", 0.8, x, y)
            elif t == "barrel_impact":
                self.play("barrel_impact", 1.0, x, y)
            elif t == "mine_laid":
                self.play("clunk", 0.7, x, y)       # a sea mine drops into the water
            elif t == "sub_state":
                # (section 82) the tanks vent and it sinks / the tanks are blown and it
                # breaks the surface; only its owner hears it while it is still hidden
                st = event.get("state")
                own = event.get("pid") == self.human_pid
                if st == "diving":
                    self.play("sub_dive", 0.9, x, y)
                elif (st == "surfacing" and own) or (st == "surf" and not own):
                    self.play("sub_surface", 0.9, x, y)
            elif t == "salvage":
                self.play("winch", 0.7, x, y)       # section 132: the claw takes hold of a wreck
            elif t == "wreck_salvaged":
                self.play("clunk", 0.8, x, y)
            elif t == "barrel_collected":
                # a harvester loads a loose barrel (oil at once): a heavy clunk
                self.play("clunk", 0.9, x, y)
            elif t == "barrel_explode":
                pass       # (its "explosion" event, flagged blast, is the voice)
            elif t == "ignite":
                self.play("crackle", 0.8, x, y)
            elif t == "rig_burning":
                self.play("ignite", 1.0, x, y)
                if event.get("pid") == self.human_pid:
                    self.play("alert")                  # our rig is burning
            elif t == "rig_extinguished":
                self.play("fizzle", 0.8, x, y)
            elif t == "landed":
                self.play("heli_land", 0.9, x, y)
            elif t == "missile_launched":
                own = event.get("pid") == self.human_pid
                # the launch roars for its owner wherever the camera is
                self.play("missile_launch", 1.0, None if own else x, None if own else y)
                eta = float(event.get("eta", 0.0) or 0.0)
                self.schedule(max(0.0, eta - 1.0), "missile_incoming", 1.0,
                              event.get("tx"), event.get("ty"))
            elif t == "missile_impact":
                att = self._attenuation(x, y)
                self.play("missile_blast", max(_BLAST_MIN_VOLUME, att))
            elif t == "charge_planted":
                if event.get("owner") == self.human_pid:
                    self.play("alarm")                  # a charge ticks on our building
                elif event.get("pid") == self.human_pid:
                    self.play("tick", 1.0, x, y)
            elif t in ("dug_in", "dug_out", "remote_charge_set"):
                self.play("tick", 0.6, x, y)
            elif t == "knife_rush":
                self.play("pistol", 0.5, x, y)
            elif t in ("garrison_taken", "garrison_enter", "garrison_left"):
                self.play("placed" if t == "garrison_taken" else "tick", 0.7, x, y)
            elif t == "knife_kill":
                self.play("pistol", 0.8, x, y)
            elif t == "remote_detonated":
                self.play("explosion_large", 1.0, x, y)
            elif t == "sabotage_started":
                if event.get("owner") == self.human_pid:
                    self.play("alarm")                  # an enemy plants a charge
                elif event.get("pid") == self.human_pid:
                    self.play("tick", 1.0, x, y)
            elif t == "sabotage":
                if not event.get("destroyed"):
                    self.play("explosion_large", 1.0, x, y)   # the charge blows, it stands
            elif t == "mark" and event.get("designate") and \
                    event.get("target_pid") == self.human_pid and \
                    event.get("pid") != self.human_pid:
                self.play("lock")                       # an enemy laser is on a unit
            elif t == "player_defeated":
                # free-for-all (section 26): our base fell / an opponent is out
                self.play("power_down" if event.get("pid") == self.human_pid else "complete")
            elif t == "storm_warning":
                self.play("alarm")                      # a sandstorm is coming (section 27)
            elif t == "storm_start":
                self.play("storm_gust")
                self.play("radar_off")
            elif t == "storm_end":
                self.play("radar_on")
            elif t in ("storm_crash", "storm_damage") and event.get("pid") == self.human_pid:
                self.play("explosion_medium" if t == "storm_crash" else "crumble", 1.0, x, y)
            elif t == "bridge_destroyed":
                # section 32: the deck blows apart and crashes into the water
                self.play("explosion_large", 1.0, x, y)
                self.schedule(0.25, "collapse", 1.0, x, y)
            elif t == "bridge_damaged":
                if float(event.get("hp", 1.0) or 0.0) > 0.0:
                    self.play("crumble", 0.6, x, y)
            elif t in ("bridge_rebuilt", "bridge_repaired"):
                self.play("repaired", 1.0, x, y)
            elif t == "uranium_lost":
                # section 46: a uranium load sinks (anyone's, heard where it happens)
                self.play("fizzle", 0.8, x, y)
            elif event.get("pid") != self.human_pid:
                return
            elif t == "hospital_heal":
                self.play("heal", 0.4, x, y)            # a landmark hospital's pulse
            elif t == "loot_cache":
                self.play("cash")
            elif t == "radiation":
                self.play("geiger_burst")               # own units in a radiation zone
            elif t == "uranium_loading":
                self.play("winch", 0.8, x, y)
            elif t == "uranium_loaded":
                self.play("clunk", 1.0, x, y)
            elif t == "uranium_delivered":
                self.play("uranium_charge")
            elif t == "uranium_dropped":
                self.play("geiger_burst", 0.8, x, y)
            elif t == "repair_started":
                self.play("repair", 1.0, x, y)
            elif t == "repair_finished":
                self.play("repaired")
            elif t == "reloaded":
                self.play("reloaded")
            elif t == "radar":
                if event.get("reason") != "sandstorm":      # (storm_start / end play it)
                    self.play("radar_on" if event.get("online") else "radar_off")
            elif t == "unit_ready":
                self.play("unit_ready")
            elif t == "building_complete":
                if event.get("role") not in (data.WALL_ROLE, data.SEA_WALL_ROLE):   # walls stay quiet
                    self.play("build_complete")
            elif t in ("building_placed", "build_queued"):
                self.play("placed")
            elif t == "under_attack":
                self.play("alert")
            elif t in ("insufficient_oil", "cannot_build", "unload_failed", "no_rearm_pad",
                       "repair_aborted", "cannot_dig", "cannot_knife", "cannot_detonate",
                       "plan_lost"):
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
            elif t in ("tanker_mode",):
                self.play("switch_on", 0.7, x, y)
            elif t in ("storage_full",):
                self.play("error", 0.5)
            elif t in ("reservoir_burst",):
                self.play("explosion_large", 1.0, x, y)
            elif t in ("recon", "detector"):
                self.play("sonar")
            elif t == "scanner_drop":
                self.play("beacon", 1.0, x, y)
            elif t == "expired":
                self.play("switch_off", 0.6, x, y)
            elif t == "mark":
                # section 14: a sniper's target designation beeps like a laser lock
                self.play("lock" if event.get("designate") else "mark")
            elif t == "fortify":
                if event.get("state") in ("deploying", "undeploying"):
                    self.play("hydraulic", 1.0, x, y)
            elif t in ("ammo_empty", "mines_empty"):
                self.play("dry_fire")
            elif t in ("heli_mode", "td_mode", "shell_mode", "ship_module"):
                self.play("clunk")
            elif t == "med_vehicle":
                # section 15: a Patrol Jeep with two trained medics is a MedVehicle
                if event.get("active"):
                    self.play("repaired")
            elif t == "outpost":
                # section 34: a Patrol Jeep with two snipers is a Recon Outpost
                if event.get("active"):
                    self.play("repaired")
            elif t == "mortar_jeep":
                # section 75: a Patrol Jeep with a Mortar Team and a Repair Depot
                if event.get("active"):
                    self.play("clunk", 0.7, x, y)
            elif t == "med_heal":
                self.play("heal", 0.5, x, y)            # soft chime (throttled)
            elif t == "wall_placed":
                self.play("placed")
            elif t in ("building_repaired", "field_repaired"):
                self.play("repaired")

            elif t == "cannot_move":
                self.play("error")
            elif t == "missile_warning":
                self.play("missile_alarm")              # the enemy launched a missile
            elif t == "missile_ready":
                self.play("missile_ready")
            elif t == "missile_bought":
                self.play("hydraulic")
            elif t == "missile_cancelled":
                self.play("click")
        except (TypeError, ValueError, KeyError):
            pass

    def _shot(self, event: dict) -> None:
        w = data.WEAPONS.get(event.get("weapon"))
        if w is None:
            return
        name = _WEAPON_SOUND.get(w.id) or _WARHEAD_SOUND.get(w.warhead, "mg")
        x, y = event.get("x"), event.get("y")
        self.play(name, 1.0, x, y)
        tx, ty = event.get("tx"), event.get("ty")
        if w.projectile == "shell" and w.range > 0 and None not in (x, y, tx, ty):
            d = math.hypot(tx - x, ty - y)
            if (d > w.range_px * _ARTILLERY_RANGE or event.get("mark") is not None
                    or w.id in _ALWAYS_WHISTLE):
                # a long-range artillery strike: the shell whistles in before it lands
                eta = d / max(1.0, w.projectile_speed)
                self.schedule(max(0.0, eta - _WHISTLE_LEAD), "shell_whistle", 1.0, tx, ty)

    def _destroyed(self, event: dict) -> None:
        x, y = event.get("x"), event.get("y")
        role = event.get("role")
        if event.get("kind") == "unit":
            if _unit_naval(role):
                # a ship goes down: the blast, then the hull groans and gurgles under
                self.schedule(0.25, "ship_sink", 1.0, x, y)
            elif _unit_category(role) == "infantry":
                # a soldier dies: a cry instead of the generic small explosion
                self._pending = [p for p in self._pending
                                 if not (p[5] is not None and p[5] == (x, y))]
                self.play("burn_death" if event.get("burnt") else "death", 1.0, x, y)
        elif role in (data.WALL_ROLE, data.SEA_WALL_ROLE):
            self._pending = [p for p in self._pending if not (p[5] is not None and
                                                                p[5] == (x, y))]
            self.play("crumble", 1.0, x, y)
        else:
            self.schedule(0.2, "collapse", 0.9, x, y)

    # ------------------------------------------------------------------
    # engines, rotors and work sounds of the units near the camera
    # ------------------------------------------------------------------
    def update_world(self, world, pid: int, dt: float) -> None:
        """Engine / rotor loops, take-offs and medic / repair / construction
        sounds of the units the player can see near the camera (call once per
        frame; the units are scanned every ``_AMBIENT_EVERY`` s)."""
        if not self.enabled or not self._poll():
            return
        self._ambient_t -= dt
        if self._ambient_t <= 0.0:
            self._ambient_t = _AMBIENT_EVERY
            try:
                self._scan_units(world, pid)
            except (AttributeError, TypeError, KeyError, ValueError):
                pass
        level = getattr(world, "storm_level", None)
        try:
            lvl = float(level()) if level is not None else 0.0
        except (TypeError, ValueError):
            lvl = 0.0
        wind = self._loops[STORM_LOOP]
        wind.target = _LOOP_GAIN[STORM_LOOP] * max(0.0, min(1.0, lvl))
        wind.pan = 0.0
        self._geiger_t -= dt
        if self._geiger_t <= 0.0:
            self._geiger_t = _AMBIENT_EVERY
            try:
                self._geiger_level = self._geiger_scan(world, pid)
            except (AttributeError, TypeError, KeyError, ValueError, IndexError):
                self._geiger_level = (0.0, 0.0)
        gg = self._loops[GEIGER_LOOP]
        gg.target = _LOOP_GAIN[GEIGER_LOOP] * self._geiger_level[0]
        gg.pan = self._geiger_level[1]
        self._run_loops(dt)

    def _geiger_scan(self, world, pid: int) -> Tuple[float, float]:
        """(level 0..1, pan) of the Geiger loop: the nearest radiation zone
        (``World.radiation_zones()``) or uranium crate the player has explored /
        sees, by its distance from the camera centre - full inside the zone,
        fading out over one screen beyond its edge (section 46)."""
        lr = self.listener
        zones = getattr(world, "radiation_zones", None)
        if lr is None or zones is None:
            return (0.0, 0.0)
        cx, cy = lr.center
        reach = max(lr.w, lr.h) * 0.5
        best, bx = 0.0, None
        cands = []
        explored = world.players[pid].explored
        W = world.map.width
        for z in zones() or ():
            x, y, r = float(z["x"]), float(z["y"]), float(z["radius"])
            if explored[int(y // TILE) * W + int(x // TILE)]:
                cands.append((x, y, r, 1.0))
        crate_r = float(getattr(data, "CRATE_RAD_RADIUS", 1.5)) * TILE
        for c in getattr(world, "uranium_drops", None) or ():
            if world.tile_visible(pid, int(c["x"] // TILE), int(c["y"] // TILE)):
                cands.append((float(c["x"]), float(c["y"]), crate_r, 0.6))
        for (x, y, r, g) in cands:
            d = max(0.0, math.hypot(x - cx, y - cy) - r)
            lvl = g * max(0.0, 1.0 - d / max(1.0, reach))
            if lvl > best:
                best, bx = lvl, x
        return (best, self._pan(bx) if bx is not None else 0.0)

    def _scan_units(self, world, pid: int) -> None:
        lr = self.listener
        targets = {n: [0, 0.0, 0.0, 0.0] for n in BURST_LOOPS + (PROP_LOOP,)}  # count, best att, sum x*a, sum a
        seen: Dict[int, bool] = {}
        goals: Dict[int, Optional[tuple]] = {}
        planes: Dict[int, str] = {}
        now = self._clock()
        work = {}
        if lr is not None:
            reach = lr.inflate(lr.w, lr.h)
            for e in world.entities.values():
                if e.kind != "unit" or not e.alive:
                    continue
                d = e.defn
                if d.is_object or getattr(e, "carried_by", None) is not None:
                    continue
                if not reach.collidepoint(e.x, e.y):
                    continue
                if e.owner != pid and not world.is_visible_to(e, pid):
                    continue
                cls = _loop_of(d, e.role)
                level = 1.0
                if cls == PROP_LOOP:
                    # the gunship drones on from the taxi to the apron (no burst)
                    st = getattr(e, "gs_state", None)
                    level = _PROP_LEVEL.get(st, 0.0)
                    active = level > 0.0
                    planes[e.id] = st
                    if st == gunship.ROLL and self._plane_state.get(e.id, st) != st:
                        self.play("prop_takeoff", 1.0, e.x, e.y)
                elif d.category == "air":
                    landed = bool(e.landed) or e.z < 2.0
                    rotor = cls if cls in ROTOR_LOOPS else "rotor_light"
                    if self._heli_landed.get(e.id) and not landed:
                        self.play("heli_takeoff", 0.9, e.x, e.y)
                        self._rotor_start(rotor, e.x, e.y, now)    # (it lifts off to go)
                    seen[e.id] = landed
                    # R6: no rotor bed - a burst when sent to a new position
                    goal = getattr(e, "attack_pos", None) if e.order == "attack_move" \
                        else getattr(e, "goal", None)
                    goals[e.id] = goal
                    old = self._heli_goal.get(e.id)
                    if (goal is not None and e.order in _ROTOR_ORDERS and e.id in self._heli_goal
                            and (old is None or math.hypot(goal[0] - old[0], goal[1] - old[1])
                                 > ROTOR_NEW_POS)):
                        self._rotor_start(rotor, e.x, e.y, now)
                    active = False
                else:
                    # like the rotors: no engine bed while driving - a short
                    # burst when the vehicle is sent to a new position
                    goal = getattr(e, "attack_pos", None) if e.order == "attack_move" \
                        else getattr(e, "goal", None)
                    goals[e.id] = goal
                    old = self._heli_goal.get(e.id)
                    if getattr(e, "sub_state", "surf") in ("sub", "diving") and \
                            getattr(d, "submarine", False):
                        cls = None           # dived: the sonar ping only, no water bed
                    if (cls is not None and goal is not None and e.id in self._heli_goal
                            and (old is None or math.hypot(goal[0] - old[0], goal[1] - old[1])
                                 > ROTOR_NEW_POS)):
                        self._rotor_start(cls, e.x, e.y, now)
                    active = False
                if cls is not None and active:
                    a = self._attenuation(e.x, e.y) * level
                    if a > 0.0:
                        t = targets[cls]
                        t[0] += 1
                        t[1] = max(t[1], a)
                        t[2] += e.x * a
                        t[3] += a
                if not lr.collidepoint(e.x, e.y):
                    continue
                if d.can_heal and e.healing:
                    work.setdefault("medic", e)
                elif e.fix_state == "repairing":
                    work.setdefault("wrench", e)
                elif d.can_build and e.order == "build" and e.build_id is not None \
                        and e.goal is None and not e.moving:
                    work.setdefault("construct", e)
                elif e.fix_state == "rebuilding":       # a bridge going back up
                    work.setdefault("construct", e)
        self._heli_landed = seen
        self._heli_goal = goals
        self._plane_state = planes
        for name, (start, end, att, pan) in self._rotor_burst.items():
            if now < end:
                t = targets[name]
                t[0] = max(t[0], 1)
                fade = min(1.0, max(0.0, (end - now) / ROTOR_FADE))
                t[1] = max(t[1], att * fade)
        for name, e in work.items():
            self.play(name, 0.8, e.x, e.y)
        for name, (count, best, sx, sa) in targets.items():
            lp = self._loops[name]
            if count and name in BURST_LOOPS:
                lp.target = _LOOP_GAIN[name] * best
                lp.pan = self._rotor_burst[name][3]
            elif count:
                lp.target = _LOOP_GAIN[name] * best * (0.75 + 0.25 * min(1.0, (count - 1) / 3.0))
                lp.pan = self._pan(sx / sa) if sa > 0 else 0.0
            else:
                lp.target = 0.0

    def _rotor_start(self, name: str, x: float, y: float, now: float) -> None:
        """Start (or, for a later order, restart) the ~2 s rotor burst of rotor
        class ``name`` for a helicopter at (x, y); several helicopters of one
        group order share one burst (the loudest one sets the level)."""
        b = self._rotor_burst.get(name)
        if b is None:
            return
        att = self._attenuation(x, y)
        if now - b[0] < ROTOR_RETRIGGER and now < b[1]:
            if att > b[2]:                       # the same order: the nearest one counts
                b[2], b[3] = att, self._pan(x)
            return
        if att <= 0.0:
            return
        b[0], b[1], b[2], b[3] = now, now + ROTOR_BURST, att, self._pan(x)
        self._trace("rotor_burst", now, name)

    def rotor_burst_left(self, name: str = "rotor_light") -> float:
        """Seconds left of the current rotor burst of ``name`` (tests, debug)."""
        b = self._rotor_burst.get(name)
        return max(0.0, b[1] - self._clock()) if b is not None else 0.0

    def _run_loops(self, dt: float) -> None:
        step = _LOOP_FADE * max(0.0, dt)
        for name, lp in self._loops.items():
            if lp.snd is None:
                continue
            target = lp.target if self.volume > 0.0 else 0.0
            lp.vol += max(-step, min(step, target - lp.vol))
            if lp.ch is not None:
                try:
                    if lp.ch.get_sound() is not lp.snd:
                        lp.ch = None                 # the channel was taken over
                except Exception:
                    lp.ch = None
            if lp.vol <= 0.003 and target <= 0.0:
                lp.vol = 0.0
                if lp.ch is not None:
                    try:
                        lp.ch.stop()
                    except Exception:
                        pass
                    lp.ch = None
                    self._trace("loop_off", self._clock(), name)
                continue
            if lp.ch is None:
                try:
                    ch = pygame.mixer.find_channel(False)
                    if ch is None:
                        continue                     # all busy: engines are the lowest priority
                    ch.set_volume(0.0, 0.0)
                    ch.play(lp.snd, loops=-1)
                except Exception:
                    continue
                lp.ch = ch
                lp.applied = (-1.0, -1.0)
            l, r = pan_gains(lp.pan)
            v = lp.vol * self.volume * self._bus
            lv = (v * l, v * r)
            if abs(lv[0] - lp.applied[0]) > 0.004 or abs(lv[1] - lp.applied[1]) > 0.004:
                try:
                    lp.ch.set_volume(*lv)
                except Exception:
                    pass
                lp.applied = lv
                self._trace("loop", self._clock(), name, lv[0], lv[1])

    def loop_volume(self, name: str) -> float:
        """Current (pre-master) volume of an engine / rotor loop (tests, debug)."""
        lp = self._loops.get(name)
        return lp.vol if lp is not None else 0.0

    # ------------------------------------------------------------------
    # acknowledgements of the player's orders
    # ------------------------------------------------------------------
    def order_snapshot(self, world, selection, pid: int) -> Optional[Dict[int, tuple]]:
        """Order state of the selected own units (compare with :meth:`acknowledge`)."""
        if not self.enabled:
            return None
        out: Dict[int, tuple] = {}
        try:
            for i in selection:
                e = world.entities.get(i)
                if e is None or e.kind != "unit" or e.owner != pid or not e.alive or \
                        e.defn.is_object:
                    continue
                out[i] = tuple(getattr(e, f, None) for f in _ORDER_FIELDS)
        except (AttributeError, TypeError):
            return None
        return out

    def acknowledge(self, world, before: Optional[Dict[int, tuple]], selection,
                    pid: int) -> Optional[str]:
        """Answer an input event: a radio voice when own units were selected or
        ordered, an engine rev when vehicles set off.  Returns the kind
        ("select" / "move" / "attack") or None."""
        if before is None:
            return None
        after = self.order_snapshot(world, selection, pid)
        if not after:
            return None
        new = [i for i in after if i not in before]
        if new:
            kind, ids = "select", new
        else:
            ids = [i for i in after if before.get(i) != after[i]]
            if not ids:
                return None
            kind = "move"
            for i in ids:
                e = world.entities[i]
                if e.order in _ATTACK_ORDERS or (e.target_id is not None and
                                                 not getattr(e, "auto_target", False)):
                    kind = "attack"
                    break
        units = [world.entities[i] for i in ids]
        now = self._clock()
        if now - self._ack_t < _ACK_GAP:
            return None
        talking = [v for v in self._voices if v.ack and now - v.start < v.length * 0.7]
        if talking:
            if kind == "select" and now - self._ack_t < _ACK_TALK_GAP:
                return None                  # quick re-selection: let it finish
            for v in talking:                # a new order cuts the old answer short
                self._release(v, now, 60)
        speaker = next((u for u in units if u.defn.category == "infantry"), None) or \
            next((u for u in units if u.defn.category == "air"), None) or units[0]
        name = None
        if speaker.defn.category == "vehicle" and kind == "move":
            cls = max(((_loop_of(u.defn, u.role) or "loop_truck") for u in units
                       if u.defn.category == "vehicle"),
                      key=lambda c: _REV_RANK.index(c) if c in _REV_RANK else 0)
            name = _REV_OF_LOOP.get(cls, "rev_truck")
            if cls == SUB_LOOP:
                # a U-Boat has no horn: submerged it answers with a sonar ping, on the
                # surface only the water it pushes is heard (its move burst); a
                # Corvette shares the water bed but keeps its horn
                subs = [u for u in units if getattr(u.defn, "submarine", False)]
                if any(getattr(u, "sub_state", "") in ("sub", "diving") for u in subs):
                    name = "sub_ping"
                else:
                    name = None if subs else "ship_horn"
        else:
            fac = speaker.faction if speaker.faction in data.FACTION_IDS else \
                data.FACTION_IDS[0]
            name = f"voice_{fac}_{kind}"
        v = self._start(name, 1.0, None, None, ack=True)
        if v is None:
            return None
        self._ack_t = now
        return kind

    # ------------------------------------------------------------------
    def stop_all(self) -> None:
        """Silence every effect and engine loop of this manager (other users
        of the mixer, e.g. the music, are left alone)."""
        self._pending.clear()
        if not self.enabled:
            return
        now = self._clock()
        for v in list(self._voices):
            self._release(v, now)
        self._voices = []
        self.silence_loops()
        self._bus = 1.0

    def silence_loops(self) -> None:
        """Stop the engine / rotor loops at once (e.g. while the pause menu
        covers the game); the next :meth:`update_world` fades them back in."""
        for lp in self._loops.values():
            if lp.ch is not None:
                try:
                    if lp.ch.get_sound() is lp.snd:
                        lp.ch.stop()
                except Exception:
                    pass
            lp.ch = None
            lp.vol = lp.target = 0.0


def _unit_naval(role: str) -> bool:
    """True if ``role`` is a ship (any faction)."""
    return any(r == role and getattr(d, "naval", False) for (fac, r), d in data.UNITS.items())


def _unit_category(role: str) -> str:
    """'infantry' | 'vehicle' | 'air' | 'object' of a unit role (any faction)."""
    for (fac, r), d in data.UNITS.items():
        if r == role:
            return d.category
    return ""
