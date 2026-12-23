"""Scenery of generator 8 maps (docs/ARCHITECTURE.md section 102): dunes, dead forests and
wreck fields, an overlay (``GameMap.scenery``) that slows ground units down."""
from __future__ import annotations


def place_scenery(m) -> None:
    """Fill ``m.scenery`` (a finished map)."""
