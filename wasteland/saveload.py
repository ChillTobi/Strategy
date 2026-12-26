"""Save games: gzip-compressed JSON files in ``settings.saves_dir()``.

File layout (``SAVE_FORMAT_VERSION``)::

    {"format": "wasteland-save", "version": 1,
     "meta": {...},                      # name, faction, difficulty, date, ...
     "world": World.to_dict(),
     "ai": [{"pid": 1, "state": AIController.to_dict()}, ...]}

Slots: an ``int`` (or digit string) ``n`` is stored as ``slot_NN.sav``; any
other plain name (e.g. ``"quicksave"``) as ``<name>.sav``; a string that
looks like a path (contains a directory separator or ends in ``.sav`` /
``.json`` / ``.gz``) is used as-is.

``meta`` holds the HUD-independent game state the app needs to resume:
``name``, ``human_pid``, ``human_faction``, ``difficulty``, ``map_size``,
``seed``, ``game_time``, ``camera`` ([x, y] world px), ``date`` (unix time),
``players`` (count, section 26), ``map_type``, ``weather`` and ``water``
(section 32; older saves lack the last four: 2, "mixed", "clear", "normal").
``water`` is one of ``settings.WATER_LEVELS``: "normal", "high", "lakes" or
"islands" (section 47; the last two need map generator 4).  A save whose map
was made by a newer generator or with an unknown water level is refused
("This save needs a newer version of the game") instead of being loaded onto
a different map.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from . import data
from .settings import MAP_TYPES, MAX_PLAYERS, WATER_LEVELS, saves_dir

SAVE_FORMAT_VERSION = 1
SAVE_FORMAT_ID = "wasteland-save"
#: highest ``GameMap.variant`` a save may hold (section 109; far more than are compared)
MAX_VARIANT = 255
NUM_SLOTS = 10
QUICKSAVE = "quicksave"
_EXT = ".sav"

Slot = Union[int, str]


class SaveError(Exception):
    """A save could not be written / read (missing, corrupt, wrong version)."""


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------

def _looks_like_path(s: str) -> bool:
    return (os.sep in s or (os.altsep and os.altsep in s)
            or s.endswith((".sav", ".json", ".gz")))


def slot_path(path_or_slot: Slot) -> str:
    """Absolute file path for a slot number, slot name or explicit path."""
    if isinstance(path_or_slot, int) or (isinstance(path_or_slot, str)
                                         and path_or_slot.isdigit()):
        return os.path.join(saves_dir(), f"slot_{int(path_or_slot):02d}{_EXT}")
    s = str(path_or_slot)
    if _looks_like_path(s):
        return os.path.abspath(s)
    safe = re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_") or "save"
    return os.path.join(saves_dir(), safe + _EXT)


def slot_id_from_path(path: str):
    """Inverse of :func:`slot_path` for files in the saves dir (int or name)."""
    base = os.path.basename(path)
    m = re.fullmatch(r"slot_(\d+)\.sav", base)
    if m:
        return int(m.group(1))
    if base.endswith(_EXT):
        return base[:-len(_EXT)]
    return path


# ---------------------------------------------------------------------------
# write / read
# ---------------------------------------------------------------------------

def _ai_list(ai_controllers) -> List[dict]:
    if not ai_controllers:
        return []
    items = ai_controllers.items() if isinstance(ai_controllers, dict) else \
        ((getattr(a, "pid", i + 1), a) for i, a in enumerate(ai_controllers))
    out = []
    for pid, ai in items:
        if ai is None:
            continue
        out.append({"pid": int(getattr(ai, "pid", pid)), "state": ai.to_dict()})
    return out


def build_meta(world, meta: Optional[dict] = None) -> dict:
    """Fill in default meta fields from the world (``meta`` values win)."""
    m = dict(meta or {})
    human = m.get("human_pid", 0)
    try:
        faction = world.players[human].faction
    except (AttributeError, IndexError, TypeError):
        faction = getattr(world, "human_faction", "coalition")
    m.setdefault("human_pid", human)
    m.setdefault("human_faction", faction)
    m.setdefault("difficulty", getattr(world, "difficulty", "normal"))
    m.setdefault("map_size", getattr(world, "map_size", "medium"))
    m.setdefault("players", len(getattr(world, "players", ()) or ()) or 2)
    m.setdefault("map_type", getattr(world, "map_type", "mixed"))
    m.setdefault("weather", getattr(world, "weather", "clear"))
    m.setdefault("water", getattr(world, "water", "normal"))
    m.setdefault("seed", getattr(world, "seed", 0))
    m["game_time"] = float(getattr(world, "time", 0.0))
    m.setdefault("camera", None)
    m["date"] = time.time()
    if not m.get("name"):
        fname = data.FACTIONS[faction].name if faction in data.FACTIONS else faction
        m["name"] = f"{fname} - {format_game_time(m['game_time'])}"
    return m


def save_game(path_or_slot: Slot, world, ai_controllers=None, meta: Optional[dict] = None) -> str:
    """Write a save game; returns the file path. Raises :class:`SaveError`."""
    path = slot_path(path_or_slot)
    doc = {"format": SAVE_FORMAT_ID, "version": SAVE_FORMAT_VERSION,
           "meta": build_meta(world, meta), "world": world.to_dict(),
           "ai": _ai_list(ai_controllers)}
    try:
        raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SaveError(f"Game state is not serialisable: {exc}") from exc
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(tmp, "wb", compresslevel=5) as fh:
            fh.write(raw)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise SaveError(f"Could not write save: {exc}") from exc
    return path


def _read_doc(path: str) -> dict:
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise SaveError("Save file not found" if not os.path.exists(path)
                        else f"Could not read save: {exc}") from exc
    try:
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, EOFError, ValueError, UnicodeDecodeError) as exc:
        raise SaveError("Save file is corrupt") from exc
    if not isinstance(doc, dict) or doc.get("format") != SAVE_FORMAT_ID:
        raise SaveError("Not a Wasteland Command save file")
    return doc


def _check_version(doc: dict) -> None:
    v = doc.get("version")
    if v != SAVE_FORMAT_VERSION:
        raise SaveError(f"Incompatible save version {v} (expected {SAVE_FORMAT_VERSION})")
    try:
        from .world import SAVE_VERSION as WORLD_VERSION
    except ImportError:                    # pragma: no cover - world always present
        return
    world = doc.get("world")
    if not isinstance(world, dict):
        raise SaveError("Save data is damaged (no world)")
    wv = world.get("version", WORLD_VERSION)
    if wv != WORLD_VERSION:
        raise SaveError(f"Incompatible world data version {wv}")
    _check_generator(world.get("map"))


def _check_generator(m) -> None:
    """Refuse a map made by a newer generator or with a water level this
    build does not know: an older generator would silently draw a different
    map under the saved units (section 47)."""
    if not isinstance(m, dict):
        return                             # damaged: World.from_dict reports it
    from .mapgen import GENERATOR_VERSION
    if m.get("custom") is not None:        # a hand-made map (section 120)
        from .custommap import FORMAT, MapError, checked
        fmt = m["custom"].get("format") if isinstance(m["custom"], dict) else None
        if isinstance(fmt, int) and fmt > FORMAT:
            raise SaveError("This save needs a newer version of the game")
        try:
            checked(m["custom"])
        except MapError as exc:
            raise SaveError(f"Save data is damaged (map: {exc})") from exc
        return
    gen = m.get("generator", 1)
    if isinstance(gen, int) and not isinstance(gen, bool) and gen > GENERATOR_VERSION:
        raise SaveError("This save needs a newer version of the game")
    if "water" in m and m.get("water") not in WATER_LEVELS:
        raise SaveError("This save needs a newer version of the game")
    if "map_type" in m and m.get("map_type") not in MAP_TYPES:
        raise SaveError("This save needs a newer version of the game")
    # section 109: the candidate map the fairness check kept (generator 8 on)
    v = m.get("variant", 0)
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= MAX_VARIANT:
        raise SaveError("Save data is damaged (map variant)")


def read_meta(path_or_slot: Slot) -> dict:
    """Only the meta block of a save (raises :class:`SaveError`)."""
    doc = _read_doc(slot_path(path_or_slot))
    raw = doc.get("meta")
    meta = dict(raw) if isinstance(raw, dict) else {}
    meta["version"] = doc.get("version")
    meta["compatible"] = True
    try:
        _check_version(doc)
    except SaveError:
        meta["compatible"] = False
    return meta


def load_game(path_or_slot: Slot) -> Tuple[object, List[object], dict]:
    """Read a save; returns ``(world, ai_controllers, meta)``.

    Raises :class:`SaveError` for missing / corrupt / incompatible files.
    ``ai_controllers`` is a list (empty if the AI module is unavailable).
    """
    doc = _read_doc(slot_path(path_or_slot))
    _check_version(doc)
    from .world import World
    try:
        world = World.from_dict(doc["world"])
    except Exception as exc:              # any malformed value is a damaged save
        raise SaveError(f"Save data is damaged ({exc.__class__.__name__})") from exc
    validate_world(world)
    ais: List[object] = []
    ai_docs = doc.get("ai") or []
    if not isinstance(ai_docs, list):
        raise SaveError("Save data is damaged (AI state)")
    if ai_docs:
        try:
            from .ai import AIController
        except ImportError:
            AIController = None           # noqa: N806 - AI module not installed
        for item in ai_docs:
            if AIController is None:
                break
            if not isinstance(item, dict):
                raise SaveError("Save data is damaged (AI state)")
            try:
                ais.append(AIController.from_dict(world, item["state"]))
            except Exception as exc:       # AI state must not block loading
                pid = item.get("pid", 1)
                if isinstance(pid, bool) or not isinstance(pid, int) or \
                        not 0 <= pid < len(world.players):
                    raise SaveError("Save data is damaged (AI player)") from exc
                try:
                    ais.append(AIController(world, pid, _ai_difficulty(world, pid)))
                except Exception:
                    raise SaveError(f"AI state could not be restored: {exc}") from exc
        # every computer player gets a controller (one missing from the save
        # would just stand idle); a save without any AI state stays without
        have = {getattr(a, "pid", None) for a in ais}
        for p in world.players:
            if AIController is not None and p.is_ai and p.id not in have:
                ais.append(AIController(world, p.id, _ai_difficulty(world, p.id)))
    raw = doc.get("meta")
    meta = dict(raw) if isinstance(raw, dict) else {}
    pid = meta.get("human_pid", 0)
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 <= pid < len(world.players):
        raise SaveError("Save data is damaged (human player)")
    meta["human_pid"] = pid
    return world, ais, meta


def _ai_difficulty(world, pid: int) -> str:
    """Difficulty of computer player ``pid`` (its own, else the world's)."""
    try:
        d = world.players[pid].difficulty
    except (AttributeError, IndexError, TypeError):
        d = None
    return d or getattr(world, "difficulty", "normal")


def _finite(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def validate_world(world) -> None:
    """Semantic checks of a freshly loaded world (raises :class:`SaveError`).

    ``World.from_dict`` only parses; a hand-edited or forged save could still
    hold values that would crash the game on its first frame (unknown
    owners, a missing opponent, non-numeric hit points, ...).
    """
    def bad(what: str) -> SaveError:
        return SaveError(f"Save data is damaged ({what})")

    try:
        players = list(world.players)
        n = len(players)
        if not 2 <= n <= MAX_PLAYERS:
            raise bad("players")
        m = world.map
        if int(getattr(m, "num_players", n)) < n or len(m.start_positions) < n:
            raise bad("map starts")
        n_tiles = m.width * m.height
        for i, p in enumerate(players):
            if p.id != i or p.faction not in data.FACTIONS or not _finite(p.oil):
                raise bad("players")
            if len(p.explored) != n_tiles or len(p.visible) != n_tiles:
                raise bad("fog of war")
        if world.winner is not None and (isinstance(world.winner, bool) or
                                         not isinstance(world.winner, int) or
                                         not 0 <= world.winner < n):
            raise bad("winner")
        if not _finite(world.time):
            raise bad("time")
        for eid, e in world.entities.items():
            if e.id != eid or isinstance(e.owner, bool) or not isinstance(e.owner, int) \
                    or not 0 <= e.owner < n:
                raise bad("entity owner")
            # ALL_*: roles still waiting for their models are valid content too
            roles = data.ALL_UNIT_ROLES if e.kind == "unit" else (
                data.ALL_BUILDING_ROLES if e.kind == "building" else ())
            if e.role not in roles or e.faction not in data.FACTIONS:
                raise bad("entity type")
            if not all(_finite(v) for v in (e.x, e.y, e.hp, e.max_hp)):
                raise bad("entity values")
            if e.defn is None:
                raise bad("entity type")
            if e.kind == "unit":
                _check_passengers(e, bad)
    except SaveError:
        raise
    except Exception as exc:
        raise bad(exc.__class__.__name__) from exc


def _check_passengers(e, bad) -> None:
    """Passengers of an Atlas / a Patrol Jeep (sections 13, 15) are saved inside
    their carrier: infantry of a known role.  A transport boat (section 52)
    also carries ground vehicles, which keep their own (infantry) riders."""
    boat = bool(getattr(e.defn, "boat_transport", False))
    if getattr(e.defn, "fortify_seat", False):
        # section 75: a Mortar Team's seat holds one ordinary soldier, never another team
        pl = list(getattr(e, "passengers", ()) or ())
        if len(pl) > e.defn.troop_capacity or any(
                getattr(p.defn, "fortify_seat", False) or p.carried_by != e.id for p in pl):
            raise bad("passengers")
    for pas in getattr(e, "passengers", ()) or ():
        if (pas.role not in data.ALL_UNIT_ROLES or pas.defn is None
                or not all(_finite(v) for v in (pas.hp, pas.max_hp))):
            raise bad("passengers")
        if pas.is_infantry:
            continue
        if not boat or pas.defn.naval or pas.defn.flying or not pas.defn.carryable:
            raise bad("passengers")
        _check_passengers(pas, bad)
    dk = getattr(e, "deck", None)
    if dk is not None:
        # section 69: the Longbow / Bastion on a Corvette's stern
        if (dk.role not in data.DECK_WEAPONS or dk.defn is None or dk.defn.naval
                or not all(_finite(v) for v in (dk.hp, dk.max_hp))):
            raise bad("deck")
        _check_passengers(dk, bad)


def list_saves(include_quicksave: bool = True) -> List[dict]:
    """All save files in the saves dir, newest first.

    Each entry: ``slot`` (int or name), ``path``, ``name``, ``faction``,
    ``difficulty``, ``map_size``, ``date``, ``game_time``, ``compatible``.
    Unreadable files are listed with ``compatible=False``.
    """
    out = []
    try:
        d = saves_dir()
        names = os.listdir(d)
    except OSError:
        return out
    for fn in names:
        if not fn.endswith(_EXT):
            continue
        path = os.path.join(d, fn)
        slot = slot_id_from_path(path)
        if slot == QUICKSAVE and not include_quicksave:
            continue
        entry = {"slot": slot, "path": path, "name": fn, "faction": "", "difficulty": "",
                 "map_size": "", "date": _mtime(path), "game_time": 0.0, "compatible": False}
        try:
            meta = read_meta(path)
            entry.update({"name": _str(meta.get("name"), fn),
                          "faction": _str(meta.get("human_faction"), ""),
                          "difficulty": _str(meta.get("difficulty"), ""),
                          "map_size": _str(meta.get("map_size"), ""),
                          "date": _num(meta.get("date"), entry["date"]),
                          "game_time": _num(meta.get("game_time"), 0.0),
                          "compatible": bool(meta.get("compatible"))})
        except SaveError as exc:
            entry["name"] = f"{fn} ({exc})"
        except Exception:                 # never let one bad file break the list
            entry["name"] = f"{fn} (Save file is corrupt)"
            entry["compatible"] = False
        out.append(entry)
    out.sort(key=lambda e: -e["date"])
    return out


def _str(v, default: str) -> str:
    return v if isinstance(v, str) and v else default


def _num(v, default: float) -> float:
    return float(v) if _finite(v) else float(default)


def saves_by_slot() -> Dict[object, dict]:
    """``{slot: entry}`` mapping of :func:`list_saves`."""
    return {e["slot"]: e for e in list_saves()}


def delete_save(slot: Slot) -> bool:
    """Delete a save; returns True if a file was removed."""
    path = slot_path(slot)
    try:
        os.remove(path)
        return True
    except OSError:
        return False


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


# ---------------------------------------------------------------------------
# formatting helpers (used by the menus)
# ---------------------------------------------------------------------------

def format_game_time(t: float) -> str:
    """Seconds -> ``"h:mm:ss"`` or ``"mm:ss"``."""
    t = max(0, int(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def format_date(ts: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts)))
    except (OverflowError, ValueError, OSError, TypeError):
        return "-"


def free_slot(existing: Sequence[object] = ()) -> int:
    """First numbered slot not in ``existing`` (1..NUM_SLOTS, else 1)."""
    used = set(existing)
    for i in range(1, NUM_SLOTS + 1):
        if i not in used:
            return i
    return 1
