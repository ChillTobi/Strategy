"""Global constants and persistent user settings."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

GAME_TITLE = "Wasteland Command"

# --- geometry -------------------------------------------------------------
TILE = 32                 # world pixels per map tile
SIDEBAR_W = 260           # width of the right-hand navigation panel (screen px)
MINIMAP_SIZE = 236        # square minimap drawn at the top of the sidebar

# --- timing ---------------------------------------------------------------
FPS = 60                  # render frame cap
SIM_HZ = 30               # fixed simulation tick rate
SIM_DT = 1.0 / SIM_HZ

# --- 3D projection --------------------------------------------------------
# Classic 2D top-down view with an oblique "height" axis: a point at world
# (x, y, z) appears on screen at (x, y - z * HEIGHT_SCALE). Ground stays a
# square grid; anything with height rises up the screen and shows its
# south-facing (+y) side.
HEIGHT_SCALE = 0.75
# Light comes from the north-west and above (unit vector, world coords,
# +x east, +y south, +z up).
LIGHT_DIR = (-0.45, -0.55, 0.70)

# --- map sizes (tiles) ----------------------------------------------------
MAP_SIZES = {"small": 64, "medium": 96, "large": 128}

DIFFICULTIES = ("easy", "normal", "hard")

RESOLUTIONS = [(1280, 720), (1366, 768), (1600, 900), (1920, 1080)]


def user_dir() -> str:
    """Directory for settings.json and save games (created on demand)."""
    base = os.environ.get("WASTELAND_HOME") or os.path.join(
        os.path.expanduser("~"), ".wasteland_command")
    os.makedirs(base, exist_ok=True)
    return base


def saves_dir() -> str:
    d = os.path.join(user_dir(), "saves")
    os.makedirs(d, exist_ok=True)
    return d


@dataclass
class UserSettings:
    resolution: list = field(default_factory=lambda: [1280, 720])
    fullscreen: bool = False
    scroll_speed: int = 900          # camera px per second
    edge_scroll: bool = True
    edge_margin: int = 12            # px from window border that triggers scrolling
    sfx_volume: float = 0.6          # 0..1
    show_fps: bool = False
    # defaults pre-filled in the New Game screen
    difficulty: str = "normal"
    map_size: str = "medium"
    fog_of_war: bool = True

    @classmethod
    def path(cls) -> str:
        return os.path.join(user_dir(), "settings.json")

    @classmethod
    def load(cls) -> "UserSettings":
        s = cls()
        try:
            with open(cls.path(), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            for k, v in data.items():
                if hasattr(s, k):
                    setattr(s, k, v)
        except (OSError, ValueError):
            pass
        return s

    def save(self) -> None:
        try:
            with open(self.path(), "w", encoding="utf-8") as fh:
                json.dump(asdict(self), fh, indent=2)
        except OSError:
            pass
