"""Reads and writes the stats files in ``wasteland/assets/stats/`` (section 116).

``weapons.json`` is ``{weapon id: {field: value}}``; ``units.json``,
``buildings.json`` and ``upgrades.json`` are ``{faction: {role: {field: value}}}``.  The fields are those
of ``data.WeaponDef`` / ``UnitDef`` / ``BuildingDef`` / ``UpgradeDef`` (their comments say what each
one means); a field that is left out has the default of the class.  The values are
final: no faction modifier is applied to them any more.

Descriptions may hold ``{building_role}`` for the faction's name of a building.

A mistake in a file (unknown field, wrong type, missing value) raises
:class:`StatsError`, which names the file, the entry and the field.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import MISSING, fields, is_dataclass
from typing import Any, Dict, Union, get_args, get_origin, get_type_hints

STATS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "stats")
FILES = ("weapons", "units", "buildings", "upgrades")


class StatsError(ValueError):
    """A stats file is missing or holds a mistake."""


def path_of(name: str, default: bool = False) -> str:
    """A stats file, or (``default``) the copy with the values the game comes with, which the
    editor goes back to.  Nothing else reads the copies; ``python -m wasteland.stats``
    makes them anew after a balance change (section 127)."""
    return os.path.join(STATS_DIR, *(["default"] if default else []), name + ".json")


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"{k!r} is there twice")
        out[k] = v
    return out


def read(name: str, default: bool = False) -> dict:
    """The plain content of one stats file."""
    path = path_of(name, default)
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh, object_pairs_hook=_no_duplicates)
    except (OSError, ValueError) as e:
        raise StatsError(f"{name}.json cannot be read: {e}") from e
    if not isinstance(raw, dict):
        raise StatsError(f"{name}.json: expected an object")
    return raw


def _value(tp, v: Any, where: str) -> Any:
    """``v`` from a file as a value of the field type ``tp``."""
    origin = get_origin(tp)
    if origin is Union:                         # Optional[...]
        if v is None:
            return None
        return _value(next(a for a in get_args(tp) if a is not type(None)), v, where)
    if origin is tuple:
        args = get_args(tp)
        if not isinstance(v, list):
            raise StatsError(f"{where}: expected a list, found {v!r}")
        if args[-1] is Ellipsis:
            args = (args[0],) * len(v)
        if len(args) != len(v):
            raise StatsError(f"{where}: expected {len(args)} values, found {len(v)}")
        return tuple(_value(a, x, f"{where}[{i}]") for i, (a, x) in enumerate(zip(args, v)))
    if is_dataclass(tp):
        return build(tp, v, where)
    # (True is an int in Python; a whole number is fine where a float is expected)
    number = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    ok = {bool: isinstance(v, bool), str: isinstance(v, str),
          int: number and isinstance(v, int), float: number}[tp]
    if not ok:
        kind = {bool: "true or false", str: "a text", int: "a whole number", float: "a number"}[tp]
        raise StatsError(f"{where}: expected {kind}, found {v!r}")
    return v


_HINTS: Dict[type, dict] = {}


def build(cls, raw: Any, where: str, **fixed):
    """An instance of the dataclass ``cls`` from its JSON object; ``fixed`` are the
    fields that come from the entry's place in the file (role, faction, id)."""
    if not isinstance(raw, dict):
        raise StatsError(f"{where}: expected an object, found {raw!r}")
    hints = _HINTS.get(cls)
    if hints is None:
        hints = _HINTS[cls] = get_type_hints(cls)
    unknown = [k for k in raw if k not in hints or k in fixed]
    if unknown:
        raise StatsError(f"{where}: unknown field {unknown[0]!r}")
    missing = [f.name for f in fields(cls) if f.name not in raw and f.name not in fixed
               and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise StatsError(f"{where}: field {missing[0]!r} is missing")
    return cls(**fixed, **{k: _value(hints[k], v, f"{where}.{k}") for k, v in raw.items()})


def plain(obj, skip=(), full=False) -> dict:
    """The reverse of :func:`build`: the JSON object of a def, without the fields
    that have their default value.  Its parts (fortify, salvo ...) come in ``full``."""
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        # (repr: 0 and 0.0 are equal, but not the same number)
        if f.name in skip or (not full and f.default is not MISSING
                              and repr(v) == repr(f.default)):
            continue
        out[f.name] = _plain_value(v)
    return out


def _plain_value(v):
    if is_dataclass(v):
        return plain(v, full=True)
    if isinstance(v, tuple):
        return [_plain_value(x) for x in v]
    return v


def dumps(raw: dict) -> str:
    """The text of a stats file: one field per line, lists on one line."""
    def text(v, ind):
        if isinstance(v, dict) and v:
            pad = "  " * (ind + 1)
            rows = (f"{pad}{json.dumps(k)}: {text(x, ind + 1)}" for k, x in v.items())
            return "{\n" + ",\n".join(rows) + "\n" + "  " * ind + "}"
        return json.dumps(v, ensure_ascii=False, allow_nan=False)
    return text(raw, 0) + "\n"


def fingerprint(*tables: dict) -> str:
    """Short id of the stats in use: the computers of a multiplayer game compare it."""
    return hashlib.sha256(json.dumps(tables, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def make_default() -> None:
    """The present values become the ones the editor's DEFAULT goes back to."""
    for n in FILES:
        text = dumps(read(n))
        with open(path_of(n, True), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)


if __name__ == "__main__":
    make_default()
    print("The present stats are the default now.")
