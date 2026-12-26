"""Global constants and persistent user settings."""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields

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
MAP_SIZES = {"small": 64, "medium": 96, "large": 128, "huge": 160, "giant": 196}

#: players (free-for-all) per map size: a small map is a duel, 6 is the maximum
MAX_PLAYERS = 6
MAP_MAX_PLAYERS = {"small": 2, "medium": 4, "large": 6, "huge": 6, "giant": 6}


def max_players(map_size) -> int:
    """Most players a map of ``map_size`` (MAP_SIZES key or tiles) can hold."""
    if not isinstance(map_size, str):
        map_size = next((k for k, v in MAP_SIZES.items() if v == map_size), "medium")
    return MAP_MAX_PLAYERS.get(map_size, 2)


#: map type (New Game screen): the share of mountains ("open", "mountain") or a theme
#: (MAP_THEMES).  "mixed" is the classic generation (old saves regenerate exactly as before)
MAP_TYPES = ("open", "mountain", "mixed", "canyon", "crater", "city", "riverbed")
MAP_TYPE_NAMES = {"open": "Open land", "mountain": "Mountain", "mixed": "Mixed",
                  "canyon": "Canyon", "crater": "Crater", "city": "Ruined city",
                  "riverbed": "Dry riverbed"}
#: map themes (section 109): need map generator 8, older generators play them as "mixed"
MAP_THEMES = ("canyon", "crater", "city", "riverbed")

#: weather option: "sandstorm" sends a heavy sandstorm now and then (data.STORM_*)
WEATHERS = ("clear", "sandstorm")
WEATHER_NAMES = {"clear": "Clear", "sandstorm": "Sandstorms"}

#: water level (New Game screen, map generator 2+): "high" adds a connected
#: network of rivers and lakes (room for boats) crossed by bridges; "lakes"
#: (generator 4+) great lakes or inland seas no bridge spans and no gun
#: reaches across, plus narrow bridged rivers, every player still joined by
#: land with every bridge down; "islands" (generator
#: 3+) one island per player, ground units cross only by transport helicopter
WATER_LEVELS = ("normal", "high", "lakes", "islands")
WATER_NAMES = {"normal": "Normal", "high": "High", "lakes": "Lakes", "islands": "Islands"}
#: water levels that need map generator 4 (older generators play them as "normal")
WATER_GEN3 = frozenset(("lakes", "islands"))
#: one-line summary per water level (New Game status line; none for "normal")
WATER_SUMMARY = {"high": "rivers and bridges", "lakes": "great lakes and rivers",
                 "islands": "islands - airlift only"}

DIFFICULTIES = ("easy", "normal", "hard")

#: map resources (New Game screen): how much oil the map holds.  "mid" is the
#: classic generation; "low" / "high" scale every field's reserve (x0.6 / x1.6)
#: and remove / add two mid-map fields (mirrored, so it stays fair)
RESOURCE_LEVELS = ("low", "mid", "high")
RESOURCE_RESERVE_MULT = {"low": 0.6, "mid": 1.0, "high": 1.6}
RESOURCE_EXTRA_FIELDS = {"low": -2, "mid": 0, "high": 2}

RESOLUTIONS = [(1280, 720), (1366, 768), (1600, 900), (1920, 1080)]


def _makedirs(path: str) -> None:
    """Create ``path``; failure (read-only home, ...) is not fatal here - the
    actual read / write then fails with an OSError that the callers handle
    (no settings are stored, saving reports an error)."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        pass


def user_dir() -> str:
    """Directory for settings.json and save games (created on demand)."""
    base = os.environ.get("WASTELAND_HOME") or os.path.join(
        os.path.expanduser("~"), ".wasteland_command")
    _makedirs(base)
    return base


def saves_dir() -> str:
    d = os.path.join(user_dir(), "saves")
    _makedirs(d)
    return d


def screenshots_dir() -> str:
    """Where F12 puts its pictures."""
    d = os.path.join(user_dir(), "screenshots")
    _makedirs(d)
    return d


#: limits for values read from settings.json
RESOLUTION_MIN = (1024, 600)
RESOLUTION_MAX = (7680, 4320)
SCROLL_SPEED_RANGE = (300, 2400)
EDGE_MARGIN_RANGE = (0, 64)


def _number(v):
    """``v`` as a finite float, or None (bools and strings are rejected)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


@dataclass
class UserSettings:
    resolution: list = field(default_factory=lambda: [1280, 720])
    fullscreen: bool = False
    scroll_speed: int = 900          # camera px per second
    edge_scroll: bool = True
    edge_margin: int = 12            # px from window border that triggers scrolling
    sfx_volume: float = 0.6          # 0..1
    music_volume: float = 0.4        # 0..1, 0 = no music (nothing is generated)
    show_fps: bool = False
    # defaults pre-filled in the New Game screen
    difficulty: str = "normal"
    map_size: str = "medium"
    resources: str = "mid"
    fog_of_war: bool = True
    map_type: str = "mixed"
    weather: str = "clear"
    water: str = "normal"
    #: name of the hand-made map of the last setup (section 120), "" = a generated one
    custom_map: str = ""
    #: players in the last New Game setup (human included)
    num_players: int = 2
    #: the computer players of the last setup: [{"faction", "difficulty"}, ...]
    ai_slots: list = field(default_factory=list)
    #: multiplayer (section 81): the name shown to other players and the
    #: last host address typed into the game browser
    player_name: str = "Commander"
    last_host: str = ""

    @classmethod
    def path(cls) -> str:
        return os.path.join(user_dir(), "settings.json")

    @classmethod
    def load(cls) -> "UserSettings":
        """Settings from settings.json; missing, unreadable or invalid values
        fall back to the defaults (a hand-edited file can never crash the game)."""
        s = cls()
        try:
            with open(cls.path(), "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return s
        if isinstance(data, dict):
            s.apply(data)
        return s

    def apply(self, values: dict) -> None:
        """Set every known, valid value of ``values`` (others are ignored)."""
        default = type(self)()
        for f in fields(self):
            if f.name not in values:
                continue
            v = self._coerce(f.name, values[f.name], getattr(default, f.name))
            if v is not None:
                setattr(self, f.name, v)

    @staticmethod
    def _coerce(name: str, v, default):
        """Validated / clamped ``v`` for setting ``name``, or None if unusable."""
        if name == "resolution":
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                return None
            w, h = _number(v[0]), _number(v[1])
            if w is None or h is None:
                return None
            return [int(min(max(w, RESOLUTION_MIN[0]), RESOLUTION_MAX[0])),
                    int(min(max(h, RESOLUTION_MIN[1]), RESOLUTION_MAX[1]))]
        if isinstance(default, bool):
            if isinstance(v, bool):
                return v
            return bool(v) if v in (0, 1) and not isinstance(v, float) else None
        if name == "difficulty":
            return v if v in DIFFICULTIES else None
        if name == "map_size":
            return v if isinstance(v, str) and v in MAP_SIZES else None
        if name in ("player_name", "last_host"):
            if not isinstance(v, str):
                return None
            v = "".join(ch for ch in v if ch.isprintable()).strip()
            return (v[:16] or None) if name == "player_name" else v[:40]
        if name == "custom_map":
            return v[:80] if isinstance(v, str) else None
        if name == "resources":
            return v if isinstance(v, str) and v in RESOURCE_LEVELS else None
        if name == "map_type":
            return v if isinstance(v, str) and v in MAP_TYPES else None
        if name == "weather":
            return v if isinstance(v, str) and v in WEATHERS else None
        if name == "water":
            return v if isinstance(v, str) and v in WATER_LEVELS else None
        if name == "ai_slots":
            if not isinstance(v, list):
                return None
            out = []
            for slot in v[:MAX_PLAYERS - 1]:
                if not isinstance(slot, dict):
                    continue
                fac, dif = slot.get("faction"), slot.get("difficulty")
                out.append({"faction": fac if isinstance(fac, str) else "random",
                            "difficulty": dif if dif in DIFFICULTIES else "normal"})
                if slot.get("none") is True:
                    out[-1]["none"] = True          # an empty slot (section 115)
            return out
        if name == "num_players":
            n = _number(v)
            return None if n is None else int(min(max(n, 2), MAX_PLAYERS))
        n = _number(v)
        if n is None:
            return None
        if name == "scroll_speed":
            return int(min(max(n, SCROLL_SPEED_RANGE[0]), SCROLL_SPEED_RANGE[1]))
        if name == "edge_margin":
            return int(min(max(n, EDGE_MARGIN_RANGE[0]), EDGE_MARGIN_RANGE[1]))
        if name in ("sfx_volume", "music_volume"):
            return min(max(n, 0.0), 1.0)
        return type(default)(n)

    def save(self) -> None:
        try:
            with open(self.path(), "w", encoding="utf-8") as fh:
                json.dump(asdict(self), fh, indent=2)
        except OSError:
            pass
