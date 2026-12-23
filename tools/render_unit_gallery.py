"""Render the sidebar picture of every unit of both factions into docs/units/<faction>/<role>.png.

The pictures are the game's own 3D models, drawn with the same code as the sidebar buttons.
Run from the repository root:  python tools/render_unit_gallery.py
"""
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pygame  # noqa: E402

from wasteland import data  # noqa: E402
from wasteland.hud import safe_icon  # noqa: E402
from wasteland.sprites import SpriteBank  # noqa: E402

SIZE = (192, 128)


def main() -> None:
    pygame.init()
    pygame.display.set_mode((64, 64))
    bank = SpriteBank()
    out = os.path.join(ROOT, "docs", "units")
    for fid in data.FACTION_IDS:
        folder = os.path.join(out, fid)
        os.makedirs(folder, exist_ok=True)
        for role in data.faction_units(fid):
            pygame.image.save(safe_icon(bank, fid, role, SIZE), os.path.join(folder, role + ".png"))
        print(fid, len(data.faction_units(fid)), "pictures")


if __name__ == "__main__":
    main()
