"""What the editor edits: the four stats files with undo, checks and saving.

No Qt in here.  A value is addressed by a path: ``("weapons", weapon id, field)`` or
``("units", faction, role, field)`` (buildings and upgrades alike); one more part for
a field of an ability (``("units", "coalition", "heavy", "fortify", "range_mult")``).
"""
from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union, get_args, get_origin, get_type_hints

from wasteland import data, stats
from wasteland.settings import user_dir

Path = Tuple[str, ...]

CLASSES = {"weapons": data.WeaponDef, "units": data.UnitDef,
           "buildings": data.BuildingDef, "upgrades": data.UpgradeDef}
#: fields that come from the place in the file
PLACE_FIELDS = {"weapons": ("id",), "units": ("role", "faction"),
                "buildings": ("role", "faction"), "upgrades": ("id",)}


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


#: "this field is not in the file": it has the default of its class
MISSING = _Missing()


#: the mark of a settings file (all four stats files in one)
SETTINGS = "wasteland-command-stats"
WHOLE: Path = ()                    # the "path" of a step that changed everything at once


def settings_dir() -> str:
    """Folder of the player's saved settings (created on demand)."""
    d = os.path.join(user_dir(), "stats")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


class Conflict(Exception):
    """A stats file was changed by someone else since it was read."""


# ---------------------------------------------------------------------------
# fields of the defs
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Field:
    name: str
    kind: str                 # bool | int | float | str | names | part | pairs | fixed
    default: Any              # JSON value, MISSING: the field is required
    help: str
    part: Optional[type] = None     # kind "part": its dataclass
    optional: bool = False          # may be null (str)


def _clean(text: str) -> str:
    text = re.sub(r"\(?\b(ARCHITECTURE\.md )?sections? \d+( and \d+)?\)?", "", text)
    text = text.replace("``", "").replace("`", "")
    text = re.sub(r"[(,;:]\s*\)", ")", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"\s+", " ", text))
    return text.strip(" ,;:")


def field_help(cls) -> Dict[str, str]:
    """The comments of the dataclass fields in the game's source."""
    try:
        lines = inspect.getsource(cls).split("\n")
    except OSError:
        return {}
    names = {f.name for f in dataclasses.fields(cls)}
    out: Dict[str, str] = {}
    above: List[str] = []
    last = None                                     # field whose comment may go on
    for ln in lines:
        s = ln.strip()
        m = re.match(r"(\w+)\s*:\s*[^#]*(?:#\s*(.*))?$", s)
        if m and m.group(1) in names and ln.startswith("    ") and not ln.startswith("     "):
            last = m.group(1)
            out[last] = " ".join(above + [m.group(2) or ""])
            above = []
        elif s.startswith("#:"):
            above.append(s[2:].strip())
            last = None
        elif s.startswith("# --") or not s:
            last, above = None, []
        elif s.startswith("#"):
            if above:
                above.append(s[1:].strip())
            elif last is not None:
                out[last] += " " + s[1:].strip()
        else:
            last = None
    return {k: _clean(v) for k, v in out.items()}


def _json(v):
    if dataclasses.is_dataclass(v):
        return stats.plain(v, full=True)
    if isinstance(v, tuple):
        return [_json(x) for x in v]
    return v


_FIELDS: Dict[type, Dict[str, Field]] = {}


def fields_of(cls) -> Dict[str, Field]:
    """{field name: Field} of a def class, in its order."""
    if cls in _FIELDS:
        return _FIELDS[cls]
    hints, helps, out = get_type_hints(cls), field_help(cls), {}
    for f in dataclasses.fields(cls):
        tp, optional, part = hints[f.name], False, None
        if get_origin(tp) is Union:
            optional = True
            tp = next(a for a in get_args(tp) if a is not type(None))
        if dataclasses.is_dataclass(tp):
            kind, part = "part", tp
        elif get_origin(tp) is tuple:
            args = get_args(tp)
            inner = args[0]
            if inner is str and args[-1] is Ellipsis:
                kind = "names"
            elif get_origin(inner) is tuple and get_args(inner) == (str, float):
                kind = "pairs"
            else:
                kind = "fixed"              # footprint, pad tiles: made for the 3D model
        else:
            kind = {bool: "bool", int: "int", float: "float", str: "str"}[tp]
        default = MISSING if f.default is dataclasses.MISSING else _json(f.default)
        out[f.name] = Field(f.name, kind, default, helps.get(f.name, ""), part, optional)
    _FIELDS[cls] = out
    return out


def new_part(cls) -> dict:
    """A part (ability) with its default values, as it is written in the file."""
    return {n: copy.deepcopy(f.default) for n, f in fields_of(cls).items()
            if f.default is not MISSING}


# ---------------------------------------------------------------------------
# typed numbers
# ---------------------------------------------------------------------------

def parse_number(text: str, old, whole: bool):
    """The number a user typed: ``120``, ``7,5``, or a change of the old value:
    ``+10%``, ``-5 %``, ``*1.2``, ``/2``.  ``whole``: the field takes whole numbers only.
    Raises ``ValueError`` with a message for the user."""
    s = text.strip().replace(" ", "").replace(",", ".").replace("\u2212", "-")
    base = old if isinstance(old, (int, float)) and not isinstance(old, bool) else 0
    num = r"(\d+(?:\.\d*)?|\.\d+)"
    if m := re.fullmatch(rf"([+-]){num}%", s):
        v = base * (1 + (1 if m[1] == "+" else -1) * float(m[2]) / 100)
    elif m := re.fullmatch(rf"([*x/]){num}", s):
        if m[1] == "/" and float(m[2]) == 0:
            raise ValueError("cannot divide by 0")
        v = base / float(m[2]) if m[1] == "/" else base * float(m[2])
    elif re.fullmatch(rf"[+-]?{num}", s):
        v = float(s)
        if whole and v != int(v):
            raise ValueError("whole numbers only")
    else:
        raise ValueError("not a number (120, 7.5, +10%, *1.2)")
    if whole:
        return int(round(v))
    v = round(v, 4)
    # (a whole number stays one, like the others in the file)
    return int(v) if v == int(v) and not isinstance(old, float) else v


def number_text(v) -> str:
    """A number as the editor shows it (56.00000000000001 -> 56)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return ""
    if abs(v) >= 1e9 and v == int(v):
        return f"{v:.0f}"
    return f"{round(v, 4):.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


# ---------------------------------------------------------------------------
# the document
# ---------------------------------------------------------------------------

class Document:
    def __init__(self):
        self.reload()

    def reload(self) -> None:
        """Read the files; drops all changes."""
        self._disk = {n: self._read_text(n) for n in stats.FILES}
        self.raw: Dict[str, dict] = {n: stats.read(n) for n in stats.FILES}
        self.saved = copy.deepcopy(self.raw)
        self._done: List[Tuple[Path, Any, Any]] = []
        self._undone: List[Tuple[Path, Any, Any]] = []

    @staticmethod
    def _read_text(name: str) -> Optional[str]:
        try:
            with open(stats.path_of(name), encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            return None

    # -- values ------------------------------------------------------------
    @staticmethod
    def _split(path: Path) -> Tuple[Path, Path]:
        """(place of the entry, field and part field)"""
        n = 2 if path[0] == "weapons" else 3
        return path[:n], path[n:]

    @staticmethod
    def field(path: Path) -> Field:
        place, rest = Document._split(path)
        f = fields_of(CLASSES[place[0]])[rest[0]]
        for name in rest[1:]:
            f = fields_of(f.part)[name]
        return f

    @staticmethod
    def _look(tree, path: Path):
        for k in path:
            if not isinstance(tree, dict) or k not in tree:
                return MISSING
            tree = tree[k]
        return tree

    def get(self, path: Path):
        """The value in the file (:data:`MISSING`: not there)."""
        return self._look(self.raw, path)

    def value(self, path: Path):
        """The value the game uses: the one in the file or the default."""
        v = self.get(path)
        return self.field(path).default if v is MISSING else v

    def saved_value(self, path: Path):
        v = self._look(self.saved, path)
        return self.field(path).default if v is MISSING else v

    def is_changed(self, path: Path) -> bool:
        return self.value(path) != self.saved_value(path)

    def set(self, path: Path, value) -> bool:
        """Change one value (undoable); False: it had it already."""
        _place, rest = self._split(path)
        if len(rest) == 1 and value == self.field(path).default:
            value = MISSING                 # the files leave defaults out
        old = self.get(path)
        if old is value or old == value:
            return False
        old = copy.deepcopy(old)
        self._put(path, value)
        self._done.append((path, old, copy.deepcopy(value)))
        self._undone.clear()
        return True

    def set_all(self, raw: Dict[str, dict]) -> bool:
        """Change everything in one step; False: it is like that already."""
        if raw == self.raw:
            return False
        self._done.append((WHOLE, self.raw, copy.deepcopy(raw)))
        self._undone.clear()
        self.raw = copy.deepcopy(raw)
        return True

    # -- default and settings files ----------------------------------------
    def set_default(self, place: Optional[Path] = None) -> bool:
        """Back to the values the game comes with: of one entry or of everything."""
        new = {n: stats.read(n, default=True) for n in stats.FILES}
        if place is not None:
            entry, new = self._look(new, place), copy.deepcopy(self.raw)
            if entry is MISSING:
                return False
            self._look(new, place[:-1])[place[-1]] = entry
        return self.set_all(new)

    def save_as(self, path: str) -> None:
        """Write all values, saved or not, to a settings file."""
        text = stats.dumps({"format": SETTINGS, "version": 1, **self.raw})
        with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(path + ".tmp", path)

    def load_from(self, path: str) -> Tuple[bool, int, int]:
        """Take over a settings file (one step; nothing is saved yet).  What it does not know
        keeps its default, what this version does not know is left out: (changed, entries of
        the first kind, values of the second).  ``StatsError``: the file cannot be used."""
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError, RecursionError) as e:
            raise stats.StatsError("it cannot be read") from e
        if not isinstance(d, dict) or d.get("format") != SETTINGS:
            raise stats.StatsError("this is not a settings file of the editor")
        new = {n: stats.read(n, default=True) for n in stats.FILES}
        kept = dropped = 0
        for n in stats.FILES:
            table = d.get(n) if isinstance(d.get(n), dict) else {}
            for place in self.entries(n, new):
                mine = self._look(table, place[1:])
                if not isinstance(mine, dict):
                    kept += 1
                    continue
                known = {k: v for k, v in mine.items() if k in fields_of(CLASSES[n])
                         and k not in PLACE_FIELDS[n]}
                dropped += len(mine) - len(known)
                self._look(new, place[:-1])[place[-1]] = known
            theirs = {(n, *p) for a, t in table.items() if isinstance(t, dict)
                      for p in ([(a,)] if n == "weapons" else [(a, r) for r in t])}
            dropped += len(theirs - set(self.entries(n, new)))
        data.load_stats(new)                # (says what is wrong with it)
        return self.set_all(new), kept, dropped

    def _put(self, path: Path, value) -> None:
        if path == WHOLE:
            self.raw = copy.deepcopy(value)
            return
        place, rest = self._split(path)
        cls, holder, at = CLASSES[place[0]], self.raw, path[:-1]
        for name in rest[:-1]:
            cls = fields_of(cls)[name].part
        for k in at:
            holder = holder[k]
        if value is MISSING:
            holder.pop(path[-1], None)
            return
        new = path[-1] not in holder
        holder[path[-1]] = copy.deepcopy(value)
        if new:                             # keep the order of the class
            content = {n: holder[n] for n in fields_of(cls) if n in holder}
            holder.clear()
            holder.update(content)

    # -- undo --------------------------------------------------------------
    @property
    def can_undo(self) -> bool:
        return bool(self._done)

    @property
    def can_redo(self) -> bool:
        return bool(self._undone)

    def undo(self) -> Optional[Path]:
        if not self._done:
            return None
        path, old, new = self._done.pop()
        self._put(path, old)
        self._undone.append((path, old, new))
        return path

    def redo(self) -> Optional[Path]:
        if not self._undone:
            return None
        path, old, new = self._undone.pop()
        self._put(path, new)
        self._done.append((path, old, new))
        return path

    # -- changes -----------------------------------------------------------
    def entries(self, name: str, raw: Optional[dict] = None):
        """Places of all entries of a file: ``("units", faction, role)``."""
        raw = self.raw if raw is None else raw
        if name == "weapons":
            return [(name, w) for w in raw[name]]
        return [(name, f, r) for f, table in raw[name].items() for r in table]

    def entry_changed(self, place: Path) -> bool:
        return self._look(self.raw, place) != self._look(self.saved, place)

    def changes(self) -> List[Tuple[Path, Any, Any]]:
        """(path, saved value, new value) of everything that is not saved yet."""
        out = []

        def compare(path, cls):
            for name, f in fields_of(cls).items():
                p = path + (name,)
                a, b = self._look(self.saved, p), self._look(self.raw, p)
                if f.kind == "part" and isinstance(a, dict) and isinstance(b, dict):
                    compare(p, f.part)
                    continue
                a = f.default if a is MISSING else a
                b = f.default if b is MISSING else b
                if a != b:
                    out.append((p, a, b))

        for n in stats.FILES:
            for place in self.entries(n):
                if self.entry_changed(place):
                    compare(place, CLASSES[n])
        return out

    @property
    def dirty(self) -> bool:
        return any(self.raw[n] != self.saved[n] for n in stats.FILES)

    def problem(self) -> str:
        """What the game would refuse ("": nothing)."""
        try:
            data.load_stats(self.raw)
        except stats.StatsError as e:
            return str(e)
        return ""

    def outdated_text(self, place: Path) -> bool:
        """Numbers of the entry changed, but not its description, which names some."""
        if place[0] == "weapons" or not re.search(r"\d", str(self.value(place + ("description",)))):
            return False
        ch = [p for p, _a, _b in self.changes() if p[:len(place)] == place]
        return bool(ch) and not any(p[len(place)] == "description" for p in ch) and any(
            self.field(p).kind in ("int", "float", "pairs") for p in ch)

    def sale_gap(self, place: Path) -> str:
        """A unit is sold where its "built at" and the building's "builds units" agree:
        says which half is missing after a change ("": none)."""
        if place[0] not in ("units", "buildings"):
            return ""
        kind, fid, role = place
        if kind == "units":
            pairs = [(role, b) for b in self.raw["buildings"][fid]]
        else:
            pairs = [(u, role) for u in self.raw["units"][fid]]
        for u, b in pairs:
            at, makes = ("units", fid, u, "produced_at"), ("buildings", fid, b, "produces")
            if not self.value(at[:3] + ("available",)) or not (self.is_changed(at) or self.is_changed(makes)):
                continue
            here, there = b in self.value(at), u in self.value(makes)
            if here != there and (b in self.saved_value(at), u in self.saved_value(makes)) != (here, there):
                unit, building = self.name_of(at[:3]), self.name_of(makes[:3])
                return (f"{building} does not sell {unit} yet: add it there under Builds units." if here else
                        f"{building} does not sell {unit}: add the building to the unit under Built at.")
        return ""

    # -- saving ------------------------------------------------------------
    def save(self, overwrite: bool = False) -> List[str]:
        """Write the changed files; returns their names.  Raises ``StatsError`` when the
        game would refuse them and :class:`Conflict` when a file is not the one that was
        read (``overwrite``: write it anyway)."""
        data.load_stats(self.raw)
        names = [n for n in stats.FILES if self.raw[n] != self.saved[n]]
        others = [n for n in names if self._read_text(n) != self._disk[n]]
        if others and not overwrite:
            raise Conflict(", ".join(n + ".json" for n in others))
        texts = {n: stats.dumps(self.raw[n]) for n in names}
        temps = []
        try:
            for n, text in texts.items():
                temps.append(stats.path_of(n) + ".tmp")
                with open(temps[-1], "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
            for n in names:
                os.replace(stats.path_of(n) + ".tmp", stats.path_of(n))
                self._disk[n] = texts[n]
                self.saved[n] = copy.deepcopy(self.raw[n])
        finally:
            for t in temps:
                if os.path.exists(t):
                    os.remove(t)
        return names

    # -- links between the files -------------------------------------------
    def name_of(self, place: Path) -> str:
        n = self.get(place + ("name",))
        return n if isinstance(n, str) else place[-1]

    def carriers(self, wid: str) -> List[Path]:
        """Units and buildings that use a weapon, also in an ability."""
        def uses(v):
            if isinstance(v, dict):
                return any(uses(x) for k, x in v.items() if k not in ("name", "description"))
            if isinstance(v, list):
                return any(uses(x) for x in v)
            return v == wid
        return [p for n in ("units", "buildings") for p in self.entries(n)
                if uses(self._look(self.raw, p))]

    def choices(self, path: Path) -> Optional[List[str]]:
        """What a text or list field can hold (None: free text)."""
        name, parent = path[-1], path[-2]
        units, buildings = (list(self.raw[n]["coalition"]) for n in ("units", "buildings"))
        if name in ("weapons", "fortified_weapons", "weapon", "gun", "barrel"):
            return list(self.raw["weapons"])
        if name in ("produced_at", "prereqs", "researched_at", "requires"):
            return buildings
        if name in ("produces", "free_unit", "water_free_unit"):
            return units
        if name == "researches":
            return list(self.raw["upgrades"]["coalition"])
        if name == "roles":
            return ["*"] + units + buildings
        if name == "armor":
            return list(data.ARMOR_TYPES)
        if name in ("warhead", "immune_warheads", "resist_warheads"):
            return list(data.DAMAGE_TABLE)
        if name in ("name", "description"):
            return None
        # everything the game's own files (and defaults) use for this field
        seen: Dict[str, None] = {}

        def add(v):
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, str):
                    seen[x] = None
        add(self.field(path).default)
        _place, rest = self._split(path)
        for place in self.entries(path[0]):
            for tree in (self.saved, self.raw):
                add(self._look(tree, place + rest))
        if parent == "fortify" and name == "mark_when":
            add(["fortified", "mobile"])
        return sorted(seen)
