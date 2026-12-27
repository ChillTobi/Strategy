"""The simulation world: players, entities, commands, events and save data.

:class:`World` owns the :class:`~wasteland.mapgen.GameMap`, the
:class:`Player` objects (2..6 sides of a free-for-all; player 0 is the
human), every entity and projectile, and runs the fixed-step simulation
(``update(SIM_DT)`` at ``SIM_HZ``).  The human UI and the AI talk
to it exclusively through the query methods and the ``cmd_*`` commands; the
app consumes the event dicts returned by :meth:`World.drain_events`.

Order of one tick (``update``)::

    spatial buckets -> power -> path requests (budgeted) -> buildings
    -> units -> crushing -> separation / push-out -> fires (burn pass every
    FIRE_EVERY ticks) -> garrisons -> landmark bonuses -> radiation (every
    FIRE_EVERY ticks) -> reveals / marks -> trophy -> projectiles
    -> fog of war (every FOG_EVERY ticks) -> victory check
"""
from __future__ import annotations

import base64
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import data, gunship
from .entities import (FIRE_HOLD, FORTIFIED_REASON, NO_LAND_ROUTE_REASON, MODE_CHANGE_REACH, PATROL_MAX_POINTS, STANCES, Building, Entity, Projectile, Unit, angdiff, gap,
                       point_rect_dist)
from .bridges import BridgeMixin
from .mapgen import GENERATOR_VERSION, MOUNTAIN, OIL, WATER, GameMap, OilField
from .pathfinding import LINE_STEPS_PER_EXPANSION, PathFinder
from .settings import (DIFFICULTIES, HEIGHT_SCALE, MAP_SIZES, MAP_TYPES, MAX_PLAYERS,
                       RESOURCE_LEVELS, SIM_DT, TILE, WATER_LEVELS, WEATHERS)
from .weather import STORM_HOLD_TEXT, STORM_RECON_REASON, StormMixin

#: fog of war is recomputed every this many ticks (~0.27 s at 30 Hz)
FOG_EVERY = 8
#: radius (tiles) around each start that is explored from the beginning
START_REVEAL_TILES = 12
#: oil fields whose centre is this close (tiles) to a start are explored too
START_FIELD_TILES = 17
#: A* expansions allowed per tick; a search that needs more is suspended and
#: resumed next tick, requests beyond it wait for the next tick
PATH_BUDGET = 3000
#: seconds between two "under_attack" events for the same player
FRONT_ARC = math.radians(70.0)     # dozer blade: shots within this angle of the heading are blunted
UNDER_ATTACK_THROTTLE = 8.0
#: friends under attack call idle armed units: within this many tiles of a
#: building / a unit, at most once per ``HELP_COOLDOWN`` s per victim
HELP_RADIUS_BUILDING = 20.0
HELP_RADIUS_UNIT = 12.0
HELP_COOLDOWN = 2.0
#: seconds a helper stays out at the fight before it may go back to its post
HELP_STAY = 6.0
#: px between a tank and a light vehicle that still count as a collision (section 118)
RAM_SLACK = 3.0
#: unguided shells (cannons, artillery): a unit within its body radius + this
#: (px) of the impact point takes the direct hit
SHELL_HIT_SLACK = 6.0
#: spatial bucket size (px) for target / radius queries
BUCKET = 128
#: ground units push-out speed (px/s) when standing on a blocked tile
PUSH_OUT_SPEED = 90.0
#: a moving unit counts as driving into another one when its heading is
#: within acos(HEAD_ON_COS) of the line between them...
HEAD_ON_COS = 0.7
#: ...and then sidesteps to its right by this fraction of the overlap per tick
SIDESTEP = 0.8
SAVE_VERSION = 1
#: tiles around a drop point searched for a free spot to set a vehicle down
UNLOAD_SEARCH_TILES = 8
#: passengers bailing out of a destroyed Patrol Jeep look this far for a
#: walkable spot without fire (section 15)
BAIL_SEARCH_TILES = 6
#: a heavy helicopter hovering within this many tiles of a free own heliport
#: pad may switch Bomb / Transport mode (it then lands on the pad; H1)
PAD_SWITCH_TILES = 2.5
#: helicopters sent to a busy pad take a free one within this many tiles of it (section 85)
PAD_SPREAD_TILES = 24.0
#: refusal reasons of the force attack / artillery bombardment (section 13)
MIN_RANGE_REASON = "Too close - inside the minimum range"
NO_BRIDGE_DAMAGE_REASON = "Cannot damage bridges"
FORTIFY_FIRST_REASON = "Fortify first"
MARK_RANGE_REASON = "Out of range - place between the rings and fortify"
#: right-click actions shown with an existing cursor (``World.smart_action``)
_SMART_ALIASES = {"park": "repair", "board": "pickup", "deck": "pickup", "bombard": "attack", "ram": "attack",
                  "harvest_field": "harvest", "fuel_plane": "harvest", "collect": "harvest", "remote": "sabotage",
                  "garrison": "pickup", "take_uranium": "collect",
                  "deliver_uranium": "unload", "haul": "harvest", "tank_unload": "harvest"}
#: px added to a target's score (``World.target_score``) when the weapons
#: do no damage to it at all (scaled by the missing effectiveness)
TARGET_EFF_WEIGHT = 4 * TILE
#: an AI tanker's route (section 63) is used for a goal at most this far (px)
#: from its end (another berth of the same building)
TANK_ROUTE_GOAL_PX = 3 * TILE
#: oil field tooltip lines / refusal reasons (section 14)
SHALLOW_FIELD_NOTE = "Shallow field - harvesters can collect directly (slow)"
DEEP_FIELD_NOTE = "Deep field - needs an oil rig"
SURFACE_DEPLETED_NOTE = "Surface oil depleted - build an oil rig"
#: offshore oil fields (section 48, map generator 4): for the naval units that
#: come later - no rig, harvester, tanker or AI plan uses them yet
OFFSHORE_OIL_REASON = "Offshore oil - needs a Sea Oil Rig"
OFFSHORE_FIELD_NOTE = "Offshore oil field - needs a Sea Oil Rig (Main Dock + Support Ship)"
#: sniper designation refusals (section 14)
DESIGNATE_RANGE_REASON = "Out of range"
DESIGNATE_TARGET_REASON = "Designate an enemy vehicle, ship or aircraft"
#: nothing can be built inside a nuclear plant's radiation zone (section 46)
RADIATION_BUILD_REASON = "Radiation - cannot build here"
URANIUM_CRATE_BUILD_REASON = "A uranium crate lies here"
#: burning fields damage / slow what stands in them every this many ticks
FIRE_EVERY = 6
assert FIRE_EVERY * SIM_DT < FIRE_HOLD

#: armed building role -> (muzzle distance from the centre, muzzle height) of
#: its gun in world px, so projectiles leave the barrel the sprite shows
#: (matches the muzzle flashes in ``effects._MUZZLE``); default (14, 40)
_BUILDING_MUZZLE = {
    "main_building": (14.0, 24.0),
    "cannon_tower": (20.0, 23.5),
    "flak_tower": (13.0, 39.0),
}

#: How far (px) the drawn sprite of a building rises above the north edge of
#: its footprint: (finished, construction site) per (faction, role).  Clicks
#: and hovers on the visible tall part of a building (towers, chimneys, roofs)
#: must hit it, not the ground behind it.  The values follow the pre-rendered
#: sprites (tests/test_world.py checks them against the SpriteBank).
BUILDING_RISE: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("coalition", "main_building"): (15, 21), ("coalition", "power_plant"): (10, 13),
    ("coalition", "refinery"): (20, 19), ("coalition", "oil_rig"): (4, 5),
    ("coalition", "barracks"): (9, 10), ("coalition", "light_tower"): (32, 19),
    ("coalition", "vehicle_factory"): (30, 21), ("coalition", "heliport"): (13, 10),
    ("raiders", "main_building"): (12, 21), ("raiders", "power_plant"): (26, 18),
    ("raiders", "refinery"): (14, 17), ("raiders", "oil_rig"): (23, 18),
    ("raiders", "barracks"): (12, 10), ("raiders", "light_tower"): (37, 21),
    ("raiders", "vehicle_factory"): (16, 17), ("raiders", "heliport"): (10, 7),
    # content update (measured from the sprites; towers include their turret)
    ("coalition", "com_station"): (20, 20), ("coalition", "repair_station"): (12, 15),
    ("coalition", "cannon_tower"): (15, 13), ("coalition", "flak_tower"): (18, 13),
    ("raiders", "com_station"): (20, 19), ("raiders", "repair_station"): (12, 16),
    ("raiders", "cannon_tower"): (11, 9), ("raiders", "flak_tower"): (17, 12),
    # feature update 3 (a wall segment stays inside its tile)
    ("coalition", "science_center"): (6, 14), ("coalition", "concrete_wall"): (0, 0),
    ("raiders", "science_center"): (4, 15), ("raiders", "concrete_wall"): (0, 0),
    # faction update (the raised missile stays inside the footprint)
    ("coalition", "missile_launcher"): (14, 12), ("raiders", "missile_launcher"): (14, 12),
    # oil reservoir (section 23)
    ("coalition", "oil_reservoir"): (10, 12), ("raiders", "oil_reservoir"): (10, 12),
    # harbor and sea oil rig (section 45; measured from the sprites)
    ("coalition", "harbor"): (12, 14), ("raiders", "harbor"): (12, 14),
    ("coalition", "sea_oil_rig"): (28, 18), ("raiders", "sea_oil_rig"): (28, 18),
    # airfield and sea wall (measured from the sprites; the wall stays inside its tile)
    ("coalition", "airfield"): (24, 20), ("raiders", "airfield"): (24, 20),
    ("coalition", "sea_wall"): (0, 0), ("raiders", "sea_wall"): (0, 0),
    # neutral fortified ruins (section 22)
    ("coalition", "garrison_low"): (18, 16), ("raiders", "garrison_low"): (18, 16),
    ("coalition", "garrison_mid"): (29, 21), ("raiders", "garrison_mid"): (29, 21),
    ("coalition", "garrison_high"): (40, 24), ("raiders", "garrison_high"): (40, 24),
    # old-world landmarks (section 46; measured from the pre-war core models -
    # the scenery around them is baked into the terrain and is not clickable)
    ("coalition", "garrison_military"): (13, 20), ("raiders", "garrison_military"): (13, 20),
    ("coalition", "garrison_station"): (21, 21), ("raiders", "garrison_station"): (21, 21),
    ("coalition", "garrison_airport"): (20, 19), ("raiders", "garrison_airport"): (20, 19),
    ("coalition", "garrison_hospital"): (30, 22), ("raiders", "garrison_hospital"): (30, 22),
    ("coalition", "garrison_nuclear"): (10, 20), ("raiders", "garrison_nuclear"): (10, 20),
}
_MAX_RISE = max(max(v) for v in BUILDING_RISE.values())


def resolve_faction(faction, seed, slot: int) -> str:
    """The concrete faction of player slot ``slot`` (section 26): ``faction``
    itself when it is a faction id, else ("random" or an unknown id) a draw
    keyed by the map seed and the slot only, so the New Game screen
    (menus.slot_colors), ``App.new_game_options`` and
    :meth:`World.player_slots` all get the same faction for the same seed."""
    if faction in data.FACTIONS:
        return faction
    return random.Random(f"faction:{int(seed)}:{int(slot)}").choice(data.FACTION_IDS)


def _rgb(v) -> Optional[Tuple[int, int, int]]:
    """``v`` as an (r, g, b) tuple of ints 0..255, or None if it is not one."""
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return None
    out = []
    for c in v:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= 255:
            return None
        out.append(int(c))
    return tuple(out)


#: difficulty order: the hardest AI gives the world's summary difficulty
_DIFF_RANK = {d: i for i, d in enumerate(DIFFICULTIES)}

STAT_KEYS = ("units_built", "units_lost", "units_killed", "buildings_built",
             "buildings_lost", "buildings_killed", "oil_harvested", "bridges_destroyed",
             # old-world landmarks (section 46)
             "uranium_delivered", "landmarks_taken", "loot_oil")


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------

class Player:
    """One side of the battle."""

    def __init__(self, pid: int, faction: str, is_ai: bool, n_tiles: int,
                 oil: float = data.STARTING_OIL, difficulty: Optional[str] = None,
                 color=None):
        self.id = pid
        self.faction = faction
        #: trim / minimap / label colour (section 26): ``data.PLAYER_COLORS``,
        #: the faction colour unless another player already has it
        self.color = _rgb(color) or tuple(data.FACTIONS[faction].color)
        self.is_ai = is_ai
        #: AI difficulty (settings.DIFFICULTIES) of a computer player, None for the human
        self.difficulty: Optional[str] = (difficulty if difficulty in DIFFICULTIES else "normal") \
            if is_ai else None
        self.oil = float(oil)
        self.power_produced = 0
        self.power_consumed = 0
        self.explored = bytearray(n_tiles)
        self.visible = bytearray(n_tiles)
        self.defeated = False
        self.stats: Dict[str, float] = {k: 0 for k in STAT_KEYS}
        self.was_low_power = False
        #: radar (minimap) state of the last tick, for the "radar" event
        self.had_radar = False
        #: researched upgrade ids, in the order they were completed
        self.upgrades: List[str] = []
        #: uranium (section 46): permanent energy from delivered loads (stacks)
        #: and the number of loads delivered
        self.energy_bonus = 0
        self.uranium_loads = 0
        #: team / alliance (section 80): players with the same team are allies
        #: (no friendly fire by auto-targeting, shared vision, shared victory);
        #: default: a team of one's own - the classic free-for-all
        self._team = pid
        #: (transient) the world's hook that refreshes its team caches
        self._team_changed = None
        #: (from the map) start slot of the New Game screen; differs from the
        #: id when slots before it are empty (section 115)
        self.slot = pid

    @property
    def team(self) -> int:
        return self._team

    @team.setter
    def team(self, value: int) -> None:
        self._team = int(value)
        if self._team_changed is not None:
            self._team_changed()

    @property
    def name(self) -> str:
        return data.FACTIONS[self.faction].name

    @property
    def number(self) -> int:
        """1-based player number (the start marker of the map preview)."""
        return self.slot + 1

    @property
    def label(self) -> str:
        """Short UI name: "You" for the human, "AI 3 (Hard)" for a computer player;
        in a network game the player's name (``nick``, section 81)."""
        nick = getattr(self, "nick", None)
        if nick:
            return nick
        if not self.is_ai:
            return "You" if self.id == 0 else f"Player {self.number}"
        return f"AI {self.number} ({(self.difficulty or 'normal').capitalize()})"

    @property
    def low_power(self) -> bool:
        """True when the base consumes more energy than it produces."""
        return self.power_consumed > self.power_produced

    @property
    def power_ratio(self) -> float:
        """Fraction of the demand that is covered (1.0 = fully powered)."""
        if self.power_consumed <= 0:
            return 1.0
        return min(1.0, self.power_produced / self.power_consumed)

    def to_dict(self) -> dict:
        return {"id": self.id, "faction": self.faction, "is_ai": self.is_ai, "oil": self.oil,
                "power_produced": self.power_produced, "power_consumed": self.power_consumed,
                "explored": base64.b64encode(bytes(self.explored)).decode("ascii"),
                "visible": base64.b64encode(bytes(self.visible)).decode("ascii"),
                "defeated": self.defeated, "stats": dict(self.stats),
                "was_low_power": self.was_low_power, "had_radar": self.had_radar,
                "upgrades": list(self.upgrades),
                "difficulty": self.difficulty, "color": list(self.color),
                "energy_bonus": self.energy_bonus, "uranium_loads": self.uranium_loads,
                "team": self._team}

    @classmethod
    def from_dict(cls, d: dict) -> "Player":
        """Rebuild a saved player.  Old saves have no "difficulty" / "color":
        :meth:`World.from_dict` fills those in from the world's difficulty and
        :func:`data.assign_player_colors`."""
        explored = base64.b64decode(d["explored"])
        p = cls(int(d["id"]), d["faction"], bool(d["is_ai"]), len(explored), d["oil"],
                difficulty=d.get("difficulty"), color=d.get("color"))
        p.oil = float(d["oil"])
        p.power_produced = int(d["power_produced"])
        p.power_consumed = int(d["power_consumed"])
        p.explored[:] = explored
        p.visible[:] = base64.b64decode(d["visible"])
        p.defeated = bool(d["defeated"])
        p.stats.update(d.get("stats", {}))
        p.was_low_power = bool(d.get("was_low_power", False))
        p.had_radar = bool(d.get("had_radar", False))
        p.energy_bonus = int(d.get("energy_bonus", 0))         # (section 46)
        p.uranium_loads = int(d.get("uranium_loads", 0))
        # section 80: saves before the teams are free-for-alls
        t = d.get("team")
        p._team = t if isinstance(t, int) and not isinstance(t, bool) else p.id
        # an upgrade the faction can no longer research (old Raiders saves:
        # the Trophy System, section 14) is dropped
        p.upgrades = [str(u) for u in d.get("upgrades", [])
                      if data.UPGRADES.get((p.faction, str(u))) is None
                      or data.UPGRADES[(p.faction, str(u))].available]
        return p


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------

#: an oil tanker changes its mode only at an own harbor
TANK_MODE_HARBOR_REASON = "Change the support ship's mode at a Main Dock"
SHIP_MODULE_HARBOR_REASON = "Change the corvette's module at a Main Dock"
CRANE_NEEDED_REASON = "Needs a support ship in Constructor mode (crane)"
#: section 72: a crane builds only what has a water mode (dock, refinery, depot, ...)
CRANE_NOT_THIS_REASON = "A support ship cannot build that"
CRANE_NO_WATER_REASON = "No open water next to it for the ship"

class World(StormMixin, BridgeMixin):
    """Complete simulation state plus the command / query API (the
    sandstorm rules live in :class:`wasteland.weather.StormMixin`, the
    bridges in :class:`wasteland.bridges.BridgeMixin`)."""

    #: (transient) set while :meth:`cmd_smart` dispatches: it gave the
    #: "no land route" notice itself (section 47), :meth:`cmd_move` stays quiet
    _route_notice_off = False

    def __init__(self, seed: int, map_size="medium", human_faction: str = "coalition",
                 difficulty: str = "normal", fog_of_war: bool = True, _empty: bool = False,
                 _map: Optional[GameMap] = None, resources: str = "mid",
                 players: Optional[List[dict]] = None, map_type: str = "mixed",
                 weather: str = "clear", water: str = "normal",
                 generator: Optional[int] = None, map_players: Optional[int] = None):
        """Create a new game.

        ``players`` lists the sides of a free-for-all (section 26), slot i
        becoming player i: ``{"faction": fid | "random", "ai": bool,
        "difficulty": str}``; slot 0 is the human.  None gives the classic
        duel: ``human_faction`` against an AI of the other faction playing at
        ``difficulty``.  ``_empty=True`` creates the map and the players but no
        entities (used by :meth:`from_dict` and by tests).  A slot's ``"start"``
        (default: its index) and ``map_players`` (starts of the map, default: one
        per player) leave starts empty (section 115).  ``_map`` lets
        callers reuse an already generated map (it needs a start per player).
        ``water`` (settings.WATER_LEVELS) and ``generator`` (map generator
        version, None: ``mapgen.GENERATOR_VERSION``; section 32) are passed
        to :meth:`GameMap.generate`; a given ``_map`` keeps its own.
        """
        slots = self.player_slots(players, human_faction, difficulty, seed)
        self.seed = int(seed)
        if isinstance(map_size, int):
            size = map_size
            map_size = next((k for k, v in MAP_SIZES.items() if v == size), str(size))
        else:
            size = MAP_SIZES[map_size]
        self.map_size = map_size
        self.human_faction = slots[0]["faction"]
        #: legacy summary of the AI difficulty (the hardest AI); see the property
        self._difficulty = difficulty if players is None else max(
            (sl["difficulty"] for sl in slots if sl["ai"]), key=_DIFF_RANK.get, default=difficulty)
        self.fog_of_war = bool(fog_of_war)
        self.resources = resources if resources in RESOURCE_LEVELS else "mid"
        #: map type (settings.MAP_TYPES) and weather option (settings.WEATHERS)
        self.map_type = map_type if map_type in MAP_TYPES else "mixed"
        self.weather = weather if weather in WEATHERS else "clear"
        if generator is None:
            generator = GENERATOR_VERSION
        seats = [sl["start"] for sl in slots]
        n_starts = max(len(slots), int(map_players or 0), max(seats) + 1)
        if _map is not None and _map.num_players < n_starts:
            raise ValueError(f"the map has {_map.num_players} starts for {n_starts} players")
        self._init_weather()            # sandstorm schedule (section 27)
        self.map: GameMap = _map if _map is not None else \
            GameMap.generate(self.seed, size, num_players=n_starts, resources=self.resources,
                             map_type=self.map_type,
                             water=water if water in WATER_LEVELS else "normal",
                             generator=int(generator))
        m = self.map
        if seats != list(range(len(seats))):
            m.seat(seats)
        #: water level of the map (settings.WATER_LEVELS; section 32)
        self.water = getattr(m, "water", "normal")
        #: live state of the map's bridges (section 32, ``BridgeMixin``)
        self._make_bridges()
        W, H = m.width, m.height
        self.rng = random.Random(self.seed * 7919 + 17)
        self.time = 0.0
        self.tick = 0
        self.winner: Optional[int] = None
        self.entities: Dict[int, Entity] = {}
        self.projectiles: List[Projectile] = []
        self.building_grid: List[int] = [0] * (W * H)
        self._plan_ids: set = set()  # blueprints (section 130; derived from ``Building.plan``)
        self._layout_ver = 0         # counts changes of the grid / the blueprints
        self._layouts: Dict[int, tuple] = {}
        self._has_walls = False      # any wall ever placed (cheap line-of-fire exit)
        self.next_id = 1
        self._events: List[dict] = []
        self.path_queue: List[int] = []
        self._hq_tick = -1
        self._hq: List[bool] = []
        self._dozer_tiles = None
        #: sniper designations (section 14): target id -> pids designating
        #: it, rebuilt once per tick (``_designated``)
        self._desig_tick = -1
        self._desig: Dict[int, set] = {}
        #: a game was decided (also set for a draw, when ``winner`` stays None)
        self.game_over = False
        #: entities have existed (an empty sandbox world never ends)
        self._populated = False
        #: sliced path search in progress: (unit id, goal, PathSearch)
        self._active_search = None
        #: per player: world time of the last "under_attack" event
        self.under_attack_t: List[float] = [-1e9] * len(slots)
        self._help_t: Dict[int, float] = {}     # victim id -> last call for help
        self.depleted_fields: List[int] = [f.id for f in m.all_fields if f.reserve <= 0]
        #: temporary fog reveals: dicts with "pid", "x", "y" (world px),
        #: "radius" (px), "until" (world time), "kind" ("recon": com station;
        #: "flash": a glimpse of a long-range shooter, with its id as "src")
        self.reveals: List[dict] = []
        # naval update 2 (section 51): laid sea mines {id, owner, x, y, t0, ship, rev{pid: until}}
        self.mines: List[dict] = []
        self._mine_id = 1
        #: section 132: wrecks with oil {id, x, y, oil, max, t0, seen: [pid], no: [unit id]}
        self.wrecks: List[dict] = []
        self._wreck_id = 1
        #: sniper artillery marks: dicts with "id", "pid", "sniper" (unit id),
        #: "x", "y", "radius" (px), "placed" and "until" (world time; marks
        #: stay, ``until`` is ``placed + MARK_PERMANENT``; section 13)
        self.marks: List[dict] = []
        self.next_mark_id = 1
        #: loose oil barrels lying around the map (section 16): dicts with "id",
        #: "x", "y" (px), "oil", "hp", "burn" (s in a burning field) and, once
        #: set off, "fuse" (s until it blows).  A harvester that drives up to
        #: one takes its oil at once; blasts / fire / fire set them off.
        self.barrels: List[dict] = []
        self.next_barrel_id = 1
        #: neutral fortified ruins infantry can occupy (section 22): dicts with
        #: "id", "kind" ("low" | "mid" | "high"), "tx", "ty", "w", "h" (the
        #: building footprint, at the ruin's corner) and "bid" (the garrison
        #: building while somebody holds it, else None)
        self.sites: List[dict] = []
        #: old-world landmarks (section 46): dropped uranium crates
        #: ({"id", "x", "y"} px) and derived caches (``_index_landmarks``)
        self.uranium_drops: List[dict] = []
        self.next_drop_id = 1
        self._lm_sites: List[dict] = []
        self._station_sites: List[dict] = []
        self._rad_zones: List[tuple] = []
        self._rad_warn_t: Dict[int, float] = {}
        self._rail_boost: List[bool] = []
        self._rail_tick = -1
        if not _empty:
            self._make_sites()
        if not _empty:
            for (tx, ty, oil) in m.barrels:
                self.barrels.append({"id": self.next_barrel_id, "x": (tx + 0.5) * TILE,
                                     "y": (ty + 0.5) * TILE, "oil": float(oil),
                                     "hp": data.BARREL_HP, "burn": 0.0})
                self.next_barrel_id += 1
        #: burning fields (faction update, section 11): dicts with "id", "pid"
        #: (who started it), "x", "y", "radius" (px), "start", "until" (world
        #: time), "duration" (s), "intensity" (x data.FIRE_DPS, napalm included),
        #: "kind" ("patch" | "barrel" | "rig"), "source" (burning rig id or None)
        self.fires: List[dict] = []
        #: smoke clouds (section 118): id, pid, x, y, radius, start, until, miss, sight
        self.smokes: List[dict] = []
        #: target marks of cruise missiles that already hit: they stay visible
        #: ``MISSILE_MARK_AFTER`` s after the impact (not saved)
        self.missile_afterglow: List[dict] = []
        #: timed charges of Sand Mutants on buildings (section 21):
        #: {"bid", "by", "pid", "t", "resistant", "resistant_damage", "reveal", "reveal_dug"}
        self.charges: List[dict] = []
        self.next_fire_id = 1
        #: fire id -> tiles it adds to the path finder's cost overlay (derived)
        self._fire_cells: Dict[int, List[Tuple[int, int]]] = {}
        self.pf = PathFinder(W, H, m.ground_passable)
        #: ships (section 45) move on WATER only: their own path finder; buildings standing
        #: in the water (harbor, refinery dock, sea rigs) block it
        self.npf = PathFinder(W, H, lambda x, y: not m.ship_blocked(x, y))
        # ground units never drive over an oil field (section 37): its tiles are blocked for
        # path finding like a building (placement still uses the terrain layer);
        # offshore fields (section 48) are open water already
        for f in m.land_fields():
            for (fx, fy) in f.tiles:
                self.pf.set_blocked(fx, fy, True)
        self.pf.fire_cost = data.FIRE_PATH_COST
        #: plateaus (section 45): per-tile combat level (``GameMap.combat_levels``:
        #: a ramp counts as its lower level), None on flat maps - every
        #: elevation rule is skipped then (exactly the old behaviour)
        self.levels: Optional[bytearray] = None
        self._read_levels()
        self._index_landmarks()         # radiation zones, path costs (section 46)
        self._speed = [m.speed_mult(tx, ty) for ty in range(H) for tx in range(W)]
        self._ones = b"\x01" * W
        self._zero = bytes(W * H)
        self._circles: Dict[int, List[Tuple[int, int]]] = {}
        self._bw = (W * TILE + BUCKET - 1) // BUCKET
        self._bh = (H * TILE + BUCKET - 1) // BUCKET
        self._buckets: List[List[Entity]] = [[] for _ in range(self._bw * self._bh)]
        self._buckets_dirty = True
        colors = data.assign_player_colors([sl["faction"] for sl in slots])
        self.players: List[Player] = [
            Player(i, sl["faction"], sl["ai"], W * H, difficulty=sl["difficulty"], color=colors[i])
            for i, sl in enumerate(slots)]
        for p, sl in zip(self.players, slots):
            p._team = sl.get("team", p.id)
        self._sync_slots()
        self._sync_teams()
        if not _empty:
            self._setup_start()
            self._update_power()
            self._update_fog()
            self._reveal_start_areas()

    @staticmethod
    def player_slots(players, human_faction: str = "coalition", difficulty: str = "normal",
                     seed: int = 0) -> List[dict]:
        """Validated copy of a ``players`` list (see :meth:`__init__`): every
        slot gets a concrete faction ("random" or an unknown id is resolved
        from the seed, so a game is reproducible), an ``ai`` flag and a valid
        difficulty (None for the human).  Raises ValueError for an empty or
        too long list or when slot 0 is not the human."""
        if players is None:
            players = [{"faction": human_faction, "ai": False},
                       {"faction": data.other_faction(human_faction), "ai": True,
                        "difficulty": difficulty}]
        players = list(players)
        if not 1 <= len(players) <= MAX_PLAYERS:
            raise ValueError(f"{len(players)} players (1..{MAX_PLAYERS} allowed)")
        out = []
        for i, sl in enumerate(players):
            sl = sl if isinstance(sl, dict) else {}
            ai = bool(sl.get("ai", i > 0))
            if i == 0 and ai:
                raise ValueError("player 0 must be the human")
            start = sl.get("start")
            if isinstance(start, bool) or not isinstance(start, int):
                start = i
            fac = resolve_faction(sl.get("faction"), seed, start)
            dif = sl.get("difficulty")
            team = sl.get("team")
            if isinstance(team, bool) or not isinstance(team, int):
                team = i            # section 80: no / an invalid team -> a team of its own
            out.append({"faction": fac, "ai": ai,
                        "difficulty": (dif if dif in DIFFICULTIES else "normal") if ai else None,
                        "team": team, "start": start})
        return out

    def _sync_slots(self) -> None:
        """``Player.slot`` from the map's seats (section 115)."""
        for p, slot in zip(self.players, self.map.seats):
            p.slot = slot

    # ------------------------------------------------------------------
    # teams (section 80)
    # ------------------------------------------------------------------
    def _sync_teams(self) -> None:
        """Rebuild the team caches from ``Player.team`` (called when a team
        changes, when the player list is replaced and once per tick)."""
        players = self.players
        #: team id per pid (hot loops: ``team[a.owner] != team[b.owner]``)
        self._team = team = [p._team for p in players]
        #: any team has more than one member (False: the plain free-for-all,
        #: every team rule is skipped)
        self._team_mode = len(set(team)) < len(team)
        #: pids of each player's team (its own included), per pid
        self._mates = [[q for q, t in enumerate(team) if t == mine] for mine in team]
        hook = self._sync_teams
        for p in players:
            p._team_changed = hook

    def allied(self, a, b) -> bool:
        """Are players ``a`` and ``b`` on one team (a player is its own ally)?
        An unknown / missing pid is nobody's ally but its own."""
        if a == b:
            return True
        if not self._team_mode:
            return False
        try:
            team = self._team
            return a >= 0 and b >= 0 and team[a] == team[b]
        except (TypeError, IndexError):
            return False

    def hostile(self, a, b) -> bool:
        """Not :meth:`allied`: may ``a`` and ``b`` fight each other?"""
        if a == b:
            return False
        if not self._team_mode:
            return True
        try:
            team = self._team
            return not (a >= 0 and b >= 0 and team[a] == team[b])
        except (TypeError, IndexError):
            return True

    def team_pids(self, pid) -> List[int]:
        """Pids of ``pid``'s team, ``pid`` included (ascending)."""
        try:
            if pid >= 0:
                return list(self._mates[pid])
        except (TypeError, IndexError):
            pass
        return [pid]

    def set_team(self, pid: int, team: int) -> None:
        """Put player ``pid`` on ``team`` (same as assigning ``Player.team``)."""
        self.players[pid].team = team

    def has_won(self, pid) -> bool:
        """Did player ``pid`` win the (decided) game?  Every surviving member
        of the winning team has; a defeated player has lost regardless."""
        if self.winner is None or not isinstance(pid, int) or not 0 <= pid < len(self.players):
            return False
        return not self.players[pid].defeated and self.allied(pid, self.winner)

    @property
    def winning_team(self) -> Optional[int]:
        """Team of the winner(s) of a decided game (None: running / a draw)."""
        w = self.winner
        if w is None or not isinstance(w, int) or not 0 <= w < len(self.players):
            return None
        return self.players[w]._team

    @property
    def difficulty(self) -> str:
        """Legacy single AI difficulty (save meta, old code): the hardest
        computer player's.  Assigning it sets every AI player's difficulty
        (what it meant in the classic duel)."""
        return self._difficulty

    @difficulty.setter
    def difficulty(self, value: str) -> None:
        self._difficulty = value
        for p in getattr(self, "players", ()):
            if p.is_ai:
                p.difficulty = value if value in DIFFICULTIES else "normal"

    def income_mult(self, pid: int) -> float:
        """Oil income multiplier of ``pid``: the AI bonus of its difficulty
        (``data.AI_INCOME_MULT``), 1.0 for the human."""
        p = self.players[pid]
        if not p.is_ai:
            return 1.0
        return data.AI_INCOME_MULT.get(p.difficulty or self._difficulty, 1.0)

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _setup_start(self) -> None:
        for p in self.players:
            sx, sy = self.map.start_positions[p.id]
            hq = self.spawn_building(p.id, "main_building", sx, sy, complete=True)
            for role in data.start_units(p.faction):
                spot = self.spawn_spot(hq)
                if spot is None:
                    spot = (hq.x, hq.y + 2 * TILE)
                self.spawn_unit(p.id, role, spot[0], spot[1])
        self._setup_placed()

    def _setup_placed(self) -> None:
        """The units and buildings a hand-made map gives its players (section 127).  What a
        player's faction does not have is left out, and so is all of an empty start."""
        m = self.map
        c = m.custom or {}
        if not c.get("buildings") and not c.get("units"):
            return
        seats = m.seats or range(len(self.players))
        owner = {start: p for p, start in zip(self.players, seats)}
        for tx, ty, role, start in c.get("buildings", ()):
            p = owner.get(start)
            if p is None:
                continue
            d = data.building_def(p.faction, role)
            if d.available and not any(self.building_grid[y * m.width + x] for x in range(tx, tx + d.footprint[0])
                                       for y in range(ty, ty + d.footprint[1])):
                b = self.spawn_building(p.id, role, tx, ty, complete=True)
                b.free_unit_given = True        # (harvesters are placed like any other unit)
        for tx, ty, role, start in c.get("units", ()):
            p = owner.get(start)
            if p is None or not data.unit_def(p.faction, role).available:
                continue
            d = data.unit_def(p.faction, role)
            if d.gunship is not None:           # planes stand on the airfield
                home = next((b for b in self.entities.values() if b.kind == "building" and b.owner == p.id
                             and b.role == "airfield" and gunship.room(self, b, d)), None)
                if home is not None:
                    gunship.on_spawn(self, self.spawn_unit(p.id, role, home.x, home.y), home)
                continue
            if d.category != "air":
                pf = self.npf if d.naval else self.pf
                if not pf.passable(tx, ty):
                    near = pf.nearest_passable(tx, ty)
                    if near is None:
                        continue
                    tx, ty = near
            u = self.spawn_unit(p.id, role, (tx + 0.5) * TILE, (ty + 0.5) * TILE)
            if d.can_harvest:
                self.harvester_seek_work(u)

    def _reveal_start_areas(self) -> None:
        """Mark each player's home area and its nearby oil fields as explored.

        Construction needs explored land (see :meth:`placement_problem`), so
        the oil fields next to the start are known from the beginning, as in
        the classic games; everything further out must be scouted.
        """
        m = self.map
        W, H = m.width, m.height
        for p in self.players:
            sx, sy = m.start_positions[p.id]
            cx, cy = sx + 1.5, sy + 1.5
            exp = p.explored
            r = START_REVEAL_TILES
            for y in range(max(0, int(cy - r)), min(H, int(cy + r) + 1)):
                for x in range(max(0, int(cx - r)), min(W, int(cx + r) + 1)):
                    if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r:
                        exp[y * W + x] = 1
            for f in m.land_fields():
                if math.hypot(f.cx + 0.5 - cx, f.cy + 0.5 - cy) > START_FIELD_TILES:
                    continue
                for (fx, fy) in f.tiles:
                    for y in range(max(0, fy - 1), min(H, fy + 2)):
                        for x in range(max(0, fx - 1), min(W, fx + 2)):
                            exp[y * W + x] = 1

    def _new_id(self) -> int:
        i = self.next_id
        self.next_id += 1
        return i

    def spawn_unit(self, pid: int, role: str, x: float, y: float,
                   angle: float = math.pi / 2) -> Unit:
        """Create a unit (no cost, no event). Used by production, setup and tests."""
        u = Unit(self._new_id(), pid, self.players[pid].faction, role, x, y, angle)
        self.apply_upgrades(u)
        if u.defn.scanner is not None and self.has_upgrade(pid, "recon_drop"):
            u.scanners = u.defn.scanner.count
        self.entities[u.id] = u
        self._buckets_dirty = True
        return u

    def spawn_building(self, pid: int, role: str, tx: int, ty: int,
                       complete: bool = True) -> Building:
        """Create a building on the grid (no cost, no validation)."""
        b = Building(self._new_id(), pid, self.players[pid].faction, role, tx, ty, complete)
        self.apply_upgrades(b)
        self.entities[b.id] = b
        self._hq_tick = -1
        if complete:
            self._occupy(b)
        else:
            b.plan = True                   # (section 130: on the grid once a bulldozer begins)
            self._plan_ids.add(b.id)
            self._layout_ver += 1
        if b.defn.requires_oil_field:
            f = self.map.field_at(b.tx, b.ty) or self.map.offshore_at(b.tx, b.ty)
            b.field_id = f.id if f is not None else None   # (a sea rig: the offshore field)
        b.in_water = any(self.map.tile(x, y) == WATER for (x, y) in b.tiles())
        if role == "harbor":
            b.rest_angle = b.turret_angle = self.dock_rest_angle(b)
        self._buckets_dirty = True
        self._refresh_docks()
        return b

    def dock_rest_angle(self, b: Building) -> float:
        """Where the Main Dock's idle cannon points (section 96): away from the dock.

        It stands in the north-east corner, so only north, north-east and east keep the
        barrel off the yard and the roof; of these the one with the most water in front
        (north-east on a tie)."""
        cx, cy = b.tx + b.w - 1, b.ty
        best, best_share = -math.pi / 4, -1.0
        for ang in (-math.pi / 4, -math.pi / 2, 0.0):
            ux, uy = math.cos(ang), math.sin(ang)
            wet = n = 0
            for dy in range(-7, 8):
                for dx in range(-7, 8):
                    d = math.hypot(dx, dy)
                    if 1.0 <= d <= 7.0 and dx * ux + dy * uy >= 0.9 * d:
                        n += 1
                        x, y = cx + dx, cy + dy
                        if self.map.in_bounds(x, y) and self.map.tile(x, y) == WATER:
                            wet += 1
            if wet / n > best_share + 1e-9:
                best, best_share = ang, wet / n
        return best

    def _occupy(self, b: Building) -> None:
        """Put a building on the grid: all footprint tiles, blocking all but its pad."""
        W = self.map.width
        self._layout_ver += 1
        if b.defn.wall:
            self._has_walls = True
        for (x, y) in b.tiles():
            if self.map.in_bounds(x, y):
                self.building_grid[y * W + x] = b.id
        for (x, y) in b.blocked_tiles():
            if self.map.in_bounds(x, y):
                self.pf.set_blocked(x, y, True)
        for (x, y) in b.tiles():
            if self.map.tile(x, y) == WATER:
                self.npf.set_blocked(x, y, True)

    # -- blueprints (section 130) ----------------------------------------------
    def layout_grid(self, pid: int) -> List[int]:
        """``building_grid`` plus the blueprints of ``pid`` and its allies: what
        ``pid`` plans its base with (read only)."""
        if not self._plan_ids:
            return self.building_grid
        hit = self._layouts.get(pid)
        if hit is None or hit[0] != self._layout_ver:
            grid = list(self.building_grid)
            W = self.map.width
            for i in sorted(self._plan_ids):
                b = self.entities.get(i)
                if b is not None and self.allied(b.owner, pid):
                    for x, y in b.tiles():
                        if self.map.in_bounds(x, y) and not grid[y * W + x]:
                            grid[y * W + x] = i
            hit = self._layouts[pid] = (self._layout_ver, grid)
        return hit[1]

    def begin_construction(self, b: Building) -> str:
        """A bulldozer starts on blueprint ``b``: it becomes a real site, seen by all.
        First come, first served - every other blueprint in its way is cancelled and
        paid back, and so is ``b`` itself if somebody else already builds there.
        Returns why it could not begin ("": it did)."""
        if not b.plan:
            return ""
        W = self.map.width
        tiles = set(b.tiles())
        rig = b.defn.requires_oil_field and b.field_id is not None
        if any(self.building_grid[y * W + x] for x, y in tiles) or (
                rig and self.field_rig(b.field_id) is not None):
            self._cancel_plan(b)
            return "Somebody else already builds here"
        x0, y0, x1, y1 = b.rect_px()
        for e in self._query(b.x, b.y, max(b.w, b.h) * TILE):
            if (e.kind == "unit" and e.alive and e.immobile and not e.is_air
                    and x0 - 2 <= e.x <= x1 + 2 and y0 - 2 <= e.y <= y1 + 2):
                return "Blocked by a fortified unit"
        for i in sorted(self._plan_ids):
            o = self.entities.get(i)
            if o is not None and o is not b and (
                    not tiles.isdisjoint(o.tiles())
                    or (rig and o.defn.requires_oil_field and o.field_id == b.field_id)):
                self._cancel_plan(o)
        b.plan = False
        self._plan_ids.discard(b.id)
        self._occupy(b)
        self._nudge_units_from(b)
        self._repath_through(set(b.blocked_tiles()))
        self._refresh_docks()
        return ""

    def _cancel_plan(self, b: Building) -> None:
        """Blueprint ``b`` lost its ground: gone, with all its oil back."""
        self.players[b.owner].oil += b.paid
        b.alive = False
        self._unregister_building(b)
        self.entities.pop(b.id, None)
        self._buckets_dirty = True
        self.emit("plan_lost", pid=b.owner, id=b.id, role=b.role, x=b.x, y=b.y, amount=b.paid)

    def refresh_terrain(self) -> None:
        """Re-read terrain passability / speed after the map tiles were edited
        (bridges whose deck was painted over are dropped, section 32)."""
        m = self.map
        self._sync_bridges()
        self.pf.reset_static(m.ground_passable)
        self.npf.reset_static(lambda x, y: not m.ship_blocked(x, y))
        self._speed = [m.speed_mult(tx, ty) for ty in range(m.height) for tx in range(m.width)]
        self._refresh_docks()
        self._read_levels()
        for e in self._all_entities():
            self._attach_terrain(e)

    # -- plateaus / high ground (section 45) ----------------------------------
    def _read_levels(self) -> None:
        """(Re)read ``levels`` from the map: its combat levels, None on a flat
        map (no levels, no raised tile, or no CLIFF / RAMP tile left - a test
        arena painted flat over a generator 4 map plays flat)."""
        from .mapgen import CLIFF, RAMP
        m = self.map
        f = getattr(m, "combat_levels", None)
        lv = f() if f is not None else None
        if lv is not None and (not any(lv) or (CLIFF not in m.tiles and RAMP not in m.tiles)):
            lv = None
        self.levels = lv

    def _attach_terrain(self, e: Entity) -> None:
        """Give entity ``e`` the map's levels (``Entity.terrain_level``);
        every creation path calls it (via :meth:`apply_upgrades`)."""
        if self.levels is not None:
            e._lv, e._lvw = self.levels, self.map.width
        elif e._lv is not None:
            e._lv, e._lvw = None, 0
        # sandstorm: the shared weapon range factor (the Sand Mutant sees and
        # shoots through the dust)
        e._storm = None if getattr(e.defn, "storm_immune", False) else self._storm_box
        e._dzw = self                 # designated-only weapons ask the world (Longbow)

    def _all_entities(self):
        """Every entity, also those outside ``entities``: transport / jeep
        passengers, slung vehicles (and their riders) and garrisons."""
        for e in self.entities.values():
            yield e
            yield from self._inner_entities(e)

    @classmethod
    def _inner_entities(cls, e):
        """Everybody carried by ``e``, nested (a vehicle on a transport boat
        keeps its own riders, section 52)."""
        if e.kind == "unit" and e.carried is not None:
            yield e.carried
            yield from cls._inner_entities(e.carried)
        if e.kind == "unit" and e.deck is not None:
            yield e.deck                    # (section 69: a Corvette's tank)
            yield from cls._inner_entities(e.deck)
        for p in e.passengers:
            yield p
            yield from cls._inner_entities(p)

    def level_at(self, tx: int, ty: int) -> int:
        """Combat level of tile (tx, ty) (0 on flat maps / off the map)."""
        lv = self.levels
        if lv is None:
            return 0
        W = self.map.width
        if 0 <= tx < W and 0 <= ty < self.map.height:
            return lv[ty * W + tx]
        return 0

    def level_px(self, x: float, y: float) -> int:
        """Combat level of the ground point (x, y) px."""
        if self.levels is None:
            return 0
        return self.level_at(int(x // TILE), int(y // TILE))

    def _on_level(self, tx: int, ty: int, level: int) -> bool:
        """Is tile (tx, ty) on ``level`` (a ramp: either of its two levels)?"""
        lv = self.levels
        if lv is None:
            return True
        m = self.map
        if not (0 <= tx < m.width and 0 <= ty < m.height):
            return level == 0
        i = ty * m.width + tx
        if lv[i] == level:
            return True
        ramps = getattr(m, "ramps", None)
        return bool(ramps is not None and ramps[i] and lv[i] + 1 == level)

    # ------------------------------------------------------------------
    # events
    # ------------------------------------------------------------------
    def open_water_at(self, x: float, y: float) -> bool:
        """True if the point (px) lies on open WATER (not a bridge deck): the
        sound layer splashes impacts there.  Read-only, no simulation effect."""
        m = self.map
        tx, ty = int(x // TILE), int(y // TILE)
        if not (0 <= tx < m.width and 0 <= ty < m.height):
            return False
        return m.tiles[ty * m.width + tx] == WATER

    def emit(self, etype: str, **kw) -> None:
        """Queue an event dict for the app (see ARCHITECTURE.md)."""
        kw["type"] = etype
        self._events.append(kw)

    def drain_events(self) -> List[dict]:
        """Return and clear the events produced since the last call."""
        ev = self._events
        self._events = []
        return ev

    # ------------------------------------------------------------------
    # basic queries
    # ------------------------------------------------------------------
    def get(self, eid) -> Optional[Entity]:
        """Alive entity by id (or None)."""
        if eid is None:
            return None
        return self.entities.get(eid)

    def units_of(self, pid: int) -> List[Unit]:
        return [e for e in self.entities.values() if e.kind == "unit" and e.owner == pid]

    def buildings_of(self, pid: int) -> List[Building]:
        return [e for e in self.entities.values() if e.kind == "building" and e.owner == pid]

    def has_building(self, pid: int, role: str, completed: bool = True) -> bool:
        for e in self.entities.values():
            if (e.kind == "building" and e.owner == pid and e.role == role
                    and (e.complete or not completed)):
                return True
        return False

    def ground_passable(self, tx: int, ty: int) -> bool:
        """Terrain passable and no building on the tile."""
        return self.pf.passable(tx, ty)

    def passable_px(self, x: float, y: float) -> bool:
        return self.pf.passable(int(x // TILE), int(y // TILE))

    def npassable_px(self, x: float, y: float) -> bool:
        """Open water (no building) at world point (x, y): where ships sail."""
        return self.npf.passable(int(x // TILE), int(y // TILE))

    def pf_of(self, u) -> PathFinder:
        """The path finder of ``u``'s domain (ships: water, the rest: land)."""
        return self.npf if u.defn.naval else self.pf

    def fire_spot(self, u: Unit, x: float, y: float, rng: float,
                  min_rng: float = 0.0) -> Optional[Tuple[float, float]]:
        """Centre (px) of the passable tile nearest to ground unit ``u`` that
        it can reach and from which the point (x, y) is between ``min_rng``
        and ~90 % of ``rng`` (force attack on a point, section 13), or None
        if there is none (e.g. the middle of a wide lake)."""
        pf = self.pf
        ut = (int(u.x // TILE), int(u.y // TILE))
        comp = pf.component(*ut)
        if not comp:
            near = pf.nearest_passable(ut[0], ut[1], max_radius=6)
            comp = pf.component(*near) if near is not None else 0
        if not comp:
            return None
        hi = max(rng * 0.9, min(rng, min_rng + TILE))
        levels = self.levels
        if levels is not None:
            # high ground (section 45): from a tile above the point the reach
            # grows (``rng`` is the base range; the minimum range does not)
            tl = self.level_px(x, y)
            his = [max(r * 0.9, min(r, min_rng + TILE))
                   for r in (rng * data.elev_range_mult(k, tl)
                             for k in range(data.MAX_TERRAIN_LEVEL + 1))]
            W = self.map.width
            reach = int(his[-1] // TILE) + 1
        else:
            reach = int(hi // TILE) + 1
        cx, cy = int(x // TILE), int(y // TILE)
        best, bestd = None, 1e18
        for ty in range(max(0, cy - reach), min(self.map.height - 1, cy + reach) + 1):
            for tx in range(max(0, cx - reach), min(self.map.width - 1, cx + reach) + 1):
                px, py = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                d = math.hypot(px - x, py - y)
                if levels is not None:
                    hi = his[min(levels[ty * W + tx], data.MAX_TERRAIN_LEVEL)]
                if not min_rng <= d <= hi or pf.component(tx, ty) != comp:
                    continue
                du = (px - u.x) ** 2 + (py - u.y) ** 2
                if du < bestd:
                    best, bestd = (px, py), du
        return best

    def speed_mult_at(self, x: float, y: float, pid: int = -1) -> float:
        """Ground speed factor of the tile at (x, y) px; on a railway the
        holder of a train station (``pid``) drives RAIL_HOLDER_MULT faster
        (section 46)."""
        tx, ty = int(x // TILE), int(y // TILE)
        m = self.map
        if 0 <= tx < m.width and 0 <= ty < m.height:
            i = ty * m.width + tx
            v = self._speed[i]
            if pid >= 0 and self._station_sites and m.rail[i] and self.rail_boost(pid):
                v *= data.RAIL_HOLDER_MULT
            return v
        return 1.0

    def clamp_point(self, x: float, y: float) -> Tuple[float, float]:
        m = self.map
        return (min(max(float(x), 2.0), m.width * TILE - 2.0),
                min(max(float(y), 2.0), m.height * TILE - 2.0))

    # ------------------------------------------------------------------
    # spatial buckets
    # ------------------------------------------------------------------
    def _rebuild_buckets(self) -> None:
        bw, bh = self._bw, self._bh
        buckets = self._buckets
        for b in buckets:
            b.clear()
        for e in self.entities.values():
            if not e.alive:
                continue
            if e.kind == "unit":
                bx = min(bw - 1, max(0, int(e.x // BUCKET)))
                by = min(bh - 1, max(0, int(e.y // BUCKET)))
                buckets[by * bw + bx].append(e)
            else:
                x0, y0, x1, y1 = e.rect_px()
                by_end = min(bh - 1, int((y1 - 1) // BUCKET))
                for by in range(max(0, int(y0 // BUCKET)), by_end + 1):
                    for bx in range(max(0, int(x0 // BUCKET)),
                                    min(bw - 1, int((x1 - 1) // BUCKET)) + 1):
                        buckets[by * bw + bx].append(e)
        self._buckets_dirty = False

    def _query(self, x: float, y: float, r: float) -> List[Entity]:
        """Entities in the buckets overlapping the circle (unfiltered, unique)."""
        if self._buckets_dirty:
            self._rebuild_buckets()
        bw, bh = self._bw, self._bh
        bx0 = max(0, int((x - r) // BUCKET))
        bx1 = min(bw - 1, int((x + r) // BUCKET))
        by0 = max(0, int((y - r) // BUCKET))
        by1 = min(bh - 1, int((y + r) // BUCKET))
        out: List[Entity] = []
        seen_b = None
        buckets = self._buckets
        for by in range(by0, by1 + 1):
            row = by * bw
            for bx in range(bx0, bx1 + 1):
                for e in buckets[row + bx]:
                    if e.kind == "building":
                        if seen_b is None:
                            seen_b = set()
                        if e.id in seen_b:
                            continue
                        seen_b.add(e.id)
                    out.append(e)
        return out

    def entities_in_radius(self, x: float, y: float, r: float) -> List[Entity]:
        """Alive entities within ``r`` px (unit centres / building footprints)."""
        out = []
        r2 = r * r
        for e in self._query(x, y, r):
            if not e.alive:
                continue
            if e.kind == "unit":
                dx = e.x - x
                dy = e.y - y
                if dx * dx + dy * dy <= r2:
                    out.append(e)
            elif point_rect_dist(x, y, *e.rect_px()) <= r:
                out.append(e)
        return out

    def entity_at(self, x: float, y: float, pid_filter: Optional[int] = None,
                  visible_to: Optional[int] = None) -> Optional[Entity]:
        """Topmost entity at the ground point (x, y).

        Entities are hit-tested where they are drawn: aircraft raised by their
        altitude, and on a plateau (section 45) everything lifted with its
        ground - the point is projected (``GameMap.project``) and compared
        with the drawn positions.  Aircraft first, then ground units, then
        buildings.  ``pid_filter`` restricts the result to that owner;
        ``visible_to`` ignores entities that player cannot see.
        """
        m = self.map
        lifted = m.has_levels
        best = None
        bestd = 1e18
        if lifted:
            from .mapgen import MAX_LIFT
            vx, vy = m.project(x, y)
            cands = self._query(x, y, 3 * TILE + MAX_LIFT)
        else:
            MAX_LIFT = 0.0
            vx, vy = x, y
            cands = self._query(x, y, 3 * TILE)
        for e in cands:
            if not e.alive or e.kind != "unit" or not e.is_air:
                continue
            if pid_filter is not None and e.owner != pid_filter:
                continue
            if visible_to is not None and not self.is_visible_to(e, visible_to):
                continue
            d = math.hypot(e.x - vx, e.y - self.drawn_z(e) * HEIGHT_SCALE - vy)
            if d <= e.selected_radius + 2 and d < bestd:
                best, bestd = e, d
        if best is not None:
            return best
        for e in cands:
            if not e.alive or e.kind != "unit" or e.is_air:
                continue
            if pid_filter is not None and e.owner != pid_filter:
                continue
            if visible_to is not None and not self.is_visible_to(e, visible_to):
                continue
            ey = e.y - m.lift_px(e.x, e.y) if lifted else e.y
            d = math.hypot(e.x - vx, ey - vy)
            if d <= e.selected_radius + 2 and d < bestd:
                best, bestd = e, d
        if best is not None:
            return best
        # buildings: the footprint plus the part of the sprite that rises above
        # it (both raised with a plateau); where sprites overlap the southern
        # (front-most, drawn last) wins
        tx = int(vx // TILE)
        if not 0 <= tx < m.width:
            return None
        W = m.width
        viewer = visible_to if visible_to is not None else pid_filter
        grid = self.building_grid if viewer is None else self.layout_grid(viewer)
        ty0 = max(0, int(vy // TILE))
        ty1 = min(m.height - 1, int((vy + _MAX_RISE + MAX_LIFT) // TILE))
        seen = set()
        for ty in range(ty0, ty1 + 1):
            b = self.entities.get(grid[ty * W + tx])
            if b is None or b.id in seen:
                continue
            seen.add(b.id)
            if not b.alive or (pid_filter is not None and b.owner != pid_filter):
                continue
            lb = m.lift_px((b.tx + b.w * 0.5) * TILE, (b.ty + b.h * 0.5) * TILE) if lifted else 0
            if vy < b.ty * TILE - self.building_rise(b) - lb or vy >= (b.ty + b.h) * TILE - lb:
                continue
            if visible_to is not None and not self.is_visible_to(b, visible_to):
                continue
            if best is None or b.ty + b.h > best.ty + best.h:
                best = b
        return best

    @staticmethod
    def building_rise(b: Building) -> float:
        """Px the drawn building sprite reaches above its footprint's north edge."""
        full, site = BUILDING_RISE.get((b.faction, b.role), (16.0, 16.0))
        if b.complete:
            return full
        # the finished building grows out of the scaffolding from 30 % on
        grown = full * max(0.0, (b.build_progress - 0.3) / 0.7)
        return max(site, grown)

    def units_in_rect(self, rect, pid: int) -> List[Unit]:
        """Own units of ``pid`` whose (drawn) centre lies in the world rect."""
        if hasattr(rect, "x"):
            x0, y0, w, h = rect.x, rect.y, rect.w, rect.h
        else:
            x0, y0, w, h = rect
        if w < 0:
            x0, w = x0 + w, -w
        if h < 0:
            y0, h = y0 + h, -h
        x1, y1 = x0 + w, y0 + h
        out = []
        m = self.map
        lifted = m.has_levels
        for e in self.entities.values():
            if e.kind != "unit" or e.owner != pid or not e.alive or e.defn.is_object:
                continue
            if not lifted:
                ey = e.y - e.z * HEIGHT_SCALE
            elif e.is_air:
                ey = e.y - self.drawn_z(e) * HEIGHT_SCALE
            else:
                ey = e.y - e.z * HEIGHT_SCALE - m.lift_px(e.x, e.y)
            if x0 <= e.x <= x1 and y0 <= ey <= y1:
                out.append(e)
        return out

    def drawn_z(self, e: Entity) -> float:
        """Height (world z above level 0) an aircraft is drawn at (section
        33): its altitude plus its ground's plateau z, which fades out
        towards cruising altitude so nothing jumps at a cliff - the same rule
        as ``view.WorldRenderer._air_gz``.  Ground units: their ground z."""
        m = self.map
        if not m.has_levels:
            return e.z
        gz = m.ground_z(e.x, e.y)
        if not e.is_air:
            return e.z + gz
        return e.z + gz * max(0.0, 1.0 - e.z / data.HELI_ALTITUDE)

    # ------------------------------------------------------------------
    # visibility
    # ------------------------------------------------------------------
    def is_visible_to(self, entity: Entity, pid: int, _solo: bool = False) -> bool:
        """Can player ``pid`` currently see ``entity``?

        Fog of war, plus stealth: an enemy's hidden sniper is invisible (also
        with the fog off).  Its owner always sees it.  Everything that draws,
        lists or targets enemies (renderer, minimap, auto-targeting, the AI,
        ``entity_at(visible_to=...)``) goes through this check.
        """
        if entity.owner == pid:
            return True
        if entity.kind == "building" and entity.plan:
            return not _solo and self.allied(entity.owner, pid)     # (section 130)
        if self._team_mode and not _solo:
            # section 80: an ally's things are seen like one's own, and what
            # any ally sees (designations, detectors) is seen by the team
            if not 0 <= pid < len(self._mates):
                return False
            mates = self._mates[pid]
            if len(mates) > 1:
                if entity.owner in mates:
                    return True
                for q in mates:
                    if self.is_visible_to(entity, q, True):
                        return True
                return False
        if entity.kind == "unit" and entity.hidden:
            if not (self._defence_sees(entity, pid)
                    or (entity.defn.submarine and self._scanner_sees(entity, pid))):
                return False
        if entity.kind == "unit" and entity.defn.is_object:
            return False            # a recon scanner box is never seen by enemies
        if not self.fog_of_war:
            return True
        if entity.kind == "unit":
            # a unit a sniper of ``pid`` designates is seen (section 14)
            desig = self._desig if self._desig_tick == self.tick else self._designated()
            if desig and pid in desig.get(entity.id, ()):
                return True
        vis = self.players[pid].visible
        W = self.map.width
        if entity.kind == "unit":
            tx, ty = int(entity.x // TILE), int(entity.y // TILE)
            if entity.defn.gunship is not None:     # past the edge: seen like at the edge
                tx, ty = min(max(tx, 0), W - 1), min(max(ty, 0), self.map.height - 1)
            if 0 <= tx < W and 0 <= ty < self.map.height:
                return vis[ty * W + tx] == 1
            return False
        for y in range(entity.ty, entity.ty + entity.h):
            row = y * W
            for x in range(entity.tx, entity.tx + entity.w):
                if vis[row + x]:
                    return True
        return False

    def _defence_sees(self, entity: Entity, pid: int) -> bool:
        """Does an armed building of ``pid`` stand close enough
        (``StealthDef.defense_detect``) to see a hidden unit?  Sensors never do."""
        sd = entity.defn.stealth
        if sd is None:
            op = entity.defn.outpost         # a fortified Recon Outpost (section 34)
            if op is None:
                return False
            r = op.reveal_px
        elif sd.defense_detect <= 0.0:
            return False
        else:
            r = sd.defense_detect_px
        for b in self.entities_in_radius(entity.x, entity.y, r + 3 * TILE):
            if (b.kind == "building" and b.owner == pid and b.alive and b.complete
                    and b.defn.weapons
                    and point_rect_dist(entity.x, entity.y, *b.rect_px()) <= r):
                return True
        return False

    def visible_enemies(self, pid: int, x: Optional[float] = None, y: Optional[float] = None,
                        radius: Optional[float] = None) -> List[Entity]:
        """Enemy entities player ``pid`` can see (fog and stealth), optionally
        only those within ``radius`` px of (x, y)."""
        if radius is not None and x is not None and y is not None:
            cands = self.entities_in_radius(x, y, radius)
        else:
            cands = [e for e in self.entities.values() if e.alive]
        if self._team_mode:
            hostile = self.hostile
            return [e for e in cands if hostile(e.owner, pid) and self.is_visible_to(e, pid)]
        return [e for e in cands if e.owner != pid and self.is_visible_to(e, pid)]

    def enemy_near(self, u: Entity, radius: float) -> bool:
        """Is any enemy unit / building within ``radius`` px of ``u``
        (seen or not: used for stealth detection)?"""
        team = self._team
        mine = team[u.owner]
        for e in self.entities_in_radius(u.x, u.y, radius):
            if team[e.owner] != mine:
                return True
        return False

    def tile_visible(self, pid: int, tx: int, ty: int) -> bool:
        if not self.fog_of_war:
            return True
        if not self.map.in_bounds(tx, ty):
            return False
        return self.players[pid].visible[ty * self.map.width + tx] == 1

    def _circle(self, r: int) -> List[Tuple[int, int]]:
        c = self._circles.get(r)
        if c is None:
            c = []
            for dy in range(-r, r + 1):
                hw = int(math.sqrt(max(0.0, (r + 0.5) ** 2 - dy * dy)))
                c.append((dy, hw))
            self._circles[r] = c
        return c

    def _update_fog(self) -> None:
        m = self.map
        W, H = m.width, m.height
        if not self.fog_of_war:
            full = b"\x01" * (W * H)
            for p in self.players:
                p.visible[:] = full
                p.explored[:] = full
            return
        ones = self._ones
        for p in self.players:
            p.visible[:] = self._zero
        storm = self.storm_on       # sandstorm: sight halved, no recon (section 27)
        for e in self.entities.values():
            if not e.alive:
                continue
            if storm and e.kind == "unit" and e.defn.is_object:
                continue        # a recon scanner box sees nothing in the storm
            p = self.players[e.owner]
            vis, exp = p.visible, p.explored
            cx, cy = int(e.x // TILE), int(e.y // TILE)
            r = int((self.sight_tiles_of(e) if storm else e.sight_tiles)
                    + (max(e.w, e.h) // 2 if e.kind == "building" else 0))
            if e.kind == "building" and not e.complete:
                if e.build_progress <= 0.0:
                    continue    # a bare site sees nothing until a bulldozer works on it
                r = min(r, 3)
            for dy, hw in self._circle(r):
                y = cy + dy
                if y < 0 or y >= H:
                    continue
                x0 = cx - hw
                x1 = cx + hw + 1
                if x0 < 0:
                    x0 = 0
                if x1 > W:
                    x1 = W
                if x0 >= x1:
                    continue
                row = y * W
                seg = ones[:x1 - x0]
                vis[row + x0:row + x1] = seg
                exp[row + x0:row + x1] = seg
        # temporary reveals (com station recon) work like normal vision
        for r in self.reveals:
            if r["until"] > self.time and not (storm and r.get("kind") == "recon"):
                self._reveal_circle(r["pid"], r["x"], r["y"], r["radius"])
        if self._team_mode:
            self._share_team_vision()       # allies see what each other sees (section 80)
        if self.bridges:
            self._remember_bridges()        # last-seen bridge looks (section 32)
        if self.sites:
            self._remember_sites()          # last-seen holders / stock (section 46)

    def _share_team_vision(self) -> None:
        """Section 80: OR the ``visible`` arrays within every team of two or
        more (and add the result to each member's ``explored``)."""
        players = self.players
        n = len(self._zero)
        for pid, mates in enumerate(self._mates):
            if len(mates) < 2 or mates[0] != pid:
                continue        # no allies / this team is already done
            acc = 0
            for q in mates:
                acc |= int.from_bytes(players[q].visible, "little")
            merged = acc.to_bytes(n, "little")
            for q in mates:
                pl = players[q]
                pl.visible[:] = merged
                pl.explored[:] = (int.from_bytes(pl.explored, "little") | acc).to_bytes(n, "little")

    def _reveal_circle(self, pid: int, x: float, y: float, radius_px: float,
                       _solo: bool = False) -> None:
        """Mark a circle around world point (x, y) visible + explored for
        ``pid`` (and, section 80, for its allies)."""
        if not 0 <= pid < len(self.players):
            return
        if self._team_mode and not _solo:
            for q in self._mates[pid]:
                if q != pid:
                    self._reveal_circle(q, x, y, radius_px, True)
        m = self.map
        W, H = m.width, m.height
        p = self.players[pid]
        vis, exp = p.visible, p.explored
        cx, cy = int(x // TILE), int(y // TILE)
        ones = self._ones
        for dy, hw in self._circle(max(0, int(round(radius_px / TILE)))):
            ty = cy + dy
            if ty < 0 or ty >= H:
                continue
            x0, x1 = max(0, cx - hw), min(W, cx + hw + 1)
            if x0 >= x1:
                continue
            row = ty * W
            seg = ones[:x1 - x0]
            vis[row + x0:row + x1] = seg
            exp[row + x0:row + x1] = seg

    # ------------------------------------------------------------------
    # build / train validation
    # ------------------------------------------------------------------
    def can_build_role(self, pid: int, role: str) -> Tuple[bool, str]:
        """May player ``pid`` construct ``role`` (main building + prerequisites)?"""
        if role not in data.ALL_BUILDING_ROLES:
            return False, "Unknown building"
        p = self.players[pid]
        defn = data.building_def(p.faction, role)
        if not defn.available:
            return False, f"Not available to the {p.name}"
        if not defn.buildable:
            return False, f"{defn.name} cannot be built"
        if role != "main_building" and not self.has_building(pid, "main_building"):
            name = data.building_def(p.faction, "main_building").name
            return False, f"Requires {name}"
        for pre in defn.prereqs:
            if not self.has_building(pid, pre):
                return False, f"Requires {data.building_def(p.faction, pre).name}"
        return True, ""

    def can_produce(self, pid: int, unit_role: str) -> Tuple[bool, str]:
        """Can player ``pid`` train ``unit_role`` (producer + prerequisites)?"""
        if unit_role not in data.ALL_UNIT_ROLES:
            return False, "Unknown unit"
        p = self.players[pid]
        udef = data.unit_def(p.faction, unit_role)
        if not udef.available:
            return False, f"Not available to the {p.name}"
        if not any(e.kind == "building" and e.owner == pid and e.complete
                   and e.role in udef.produced_at and unit_role in e.defn.produces
                   for e in self.entities.values()):
            if not udef.produced_at:
                return False, "Cannot be produced"
            names = " or ".join(data.building_def(p.faction, r).name for r in udef.produced_at)
            return False, f"Requires {names}"
        for pre in udef.prereqs:
            if not self.has_building(pid, pre):
                return False, f"Requires {data.building_def(p.faction, pre).name}"
        return True, ""

    def placement_problem(self, pid: int, role: str, tx: int, ty: int,
                          builder: Optional[Unit] = None, wet: bool = False) -> str:
        """Why ``role`` cannot be placed at (tx, ty) ("" if it can).

        ``builder`` is the bulldozer that will construct it; without one, any
        bulldozer of ``pid`` will do.  The site must be reachable by ground
        from the builder.  Human players can only build on explored land, and
        nothing the player cannot see (hidden enemy buildings / units) is
        reported as such.  (The computer player plans with the full map
        layout anyway, so the explored check does not apply to it.)

        ``wet`` (section 61): the computer player means to put a ``"partial"``
        building (the naval refinery) partly into the water on purpose; without
        it the AI is refused every water tile of such a building.
        """
        if role not in data.ALL_BUILDING_ROLES:
            return "Unknown building"
        p = self.players[pid]
        defn = data.building_def(p.faction, role)
        w, h = defn.footprint
        m = self.map
        W = m.width
        explored = p.explored if (self.fog_of_war and not p.is_ai) else None
        field = None
        grid = self.layout_grid(pid)        # (enemy blueprints do not count, section 130)
        wm = defn.water_mode
        if builder is not None and builder.defn.naval and not wm:
            return CRANE_NOT_THIS_REASON            # (section 72)
        if wm == "dual":
            # section 69 (the cannon tower): a support ship's crane builds it in the
            # water, a bulldozer on land (no builder: the tile decides)
            if builder is not None:
                wet_build = bool(builder.defn.naval)
            else:
                wet_build = m.in_bounds(tx, ty) and m.tile(tx, ty) == WATER
            wm = "sea" if wet_build else ""
            if wm and p.is_ai and not wet:
                return "Terrain is blocked"
        if wm == "sea" and builder is not None and not builder.defn.naval:
            return CRANE_NEEDED_REASON
        n_water = n_land = 0
        for y in range(ty, ty + h):
            for x in range(tx, tx + w):
                if not m.in_bounds(x, y):
                    return "Out of bounds"
                if explored is not None and not explored[y * W + x]:
                    return "Unexplored area"
                if defn.requires_oil_field and wm != "sea" and m.offshore_at(x, y) is not None:
                    return OFFSHORE_OIL_REASON          # (section 48)
                bid = grid[y * W + x]
                if bid:
                    other = self.entities.get(bid)
                    if (other is None or other.owner == pid or other.plan
                            or self.tile_visible(pid, x, y)):
                        return "Blocked by a building"
                    return "Cannot build here"      # do not reveal hidden buildings
                if wm and m.tile(x, y) == WATER:
                    if p.is_ai and wm not in ("sea", "shore") and not (wet and wm == "partial"):
                        # the computer player builds on land only (section 53:
                        # but harbors on the shore, and sea rigs on the field;
                        # section 61: a naval refinery when it asks for one)
                        return "Terrain is blocked"
                    n_water += 1
                    if wm == "sea" and not defn.requires_oil_field:
                        if m.bridge_at(x, y) is not None:
                            return "Cannot build under a bridge"
                    elif wm == "sea":
                        f = m.offshore_at(x, y)
                        if f is None or (field is not None and f is not field):
                            return "Must be placed on an offshore oil field"
                        field = f
                    continue
                if wm == "sea":
                    return "Must be placed in the water"
                n_land += 1
                if not self.pf.terrain_passable(x, y):
                    return "Terrain is blocked"
                if defn.requires_oil_field:
                    if m.tile(x, y) != OIL:
                        return "Must be placed on an oil field"
                    f = m.field_at(x, y)
                    if f is None or (field is not None and f is not field):
                        return "Must be placed on an oil field"
                    field = f
                elif not m.buildable(x, y):
                    return "Cannot build here"
        if wm == "shore" and (n_water == 0 or n_land == 0):
            return "Must be built on the shore, partly in the water"
        if wm in ("shore", "partial") and n_water and (
                n_land == 0 or not any(self.npf.passable(rx, ry)
                                       for rx, ry in self._ring_rect(tx, ty, w, h))):
            return "No open water next to it" if n_land else "Must touch the land"
        if self._rad_zones and any(self.radiation_at((x + 0.5) * TILE, (y + 0.5) * TILE, False) > 0.0
                                   for y in range(ty, ty + h) for x in range(tx, tx + w)):
            return RADIATION_BUILD_REASON           # (section 46)
        for c in self.uranium_drops:
            # a dropped uranium crate under (or right next to) the footprint
            # could never be picked up again (section 46)
            ctx, cty = int(c["x"] // TILE), int(c["y"] // TILE)
            if tx - 1 <= ctx <= tx + w and ty - 1 <= cty <= ty + h:
                if p.is_ai or self.tile_visible(pid, ctx, cty):
                    return URANIUM_CRATE_BUILD_REASON
                return "Cannot build here"          # (do not reveal it under the fog)
        if defn.requires_oil_field:
            if field is None:
                return "Must be placed on an oil field"
            if field.reserve <= 0:
                return "Oil field is depleted"
            for e in self.entities.values():
                if e.kind == "building" and e.defn.requires_oil_field and e.field_id == field.id \
                        and not (e.plan and self.hostile(e.owner, pid)):
                    return "Oil field already has a rig"
        if role == "oil_reservoir" and not self._depot_contact(pid, tx, ty, w, h):
            ref = data.building_def(p.faction, "refinery").name
            return f"Must touch a {ref} or another {defn.name}"
        x0, y0 = tx * TILE, ty * TILE
        x1, y1 = (tx + w) * TILE, (ty + h) * TILE
        for e in self._query((x0 + x1) / 2, (y0 + y1) / 2, max(w, h) * TILE):
            if (e.kind == "unit" and e.alive and e.owner != pid and not e.is_air
                    and x0 - 2 <= e.x <= x1 + 2 and y0 - 2 <= e.y <= y1 + 2
                    and self.is_visible_to(e, pid)):
                return "Blocked by enemy units"
            if (e.kind == "unit" and e.alive and e.owner == pid and e.immobile
                    and x0 - 2 <= e.x <= x1 + 2 and y0 - 2 <= e.y <= y1 + 2):
                return "Blocked by a fortified unit"
        ring = self._ring_rect(tx, ty, w, h)
        if wm == "sea" or (builder is not None and builder.defn.naval):
            ships = [builder] if builder is not None else [
                u for u in self.entities.values()
                if u.kind == "unit" and u.owner == pid and u.alive and u.builds and u.defn.naval]
            if not ships:
                return CRANE_NEEDED_REASON
            npf = self.npf
            if wm in ("shore", "partial") and not any(npf.passable(rx, ry) for rx, ry in ring):
                return CRANE_NO_WATER_REASON        # (section 72: a refinery on dry land)
            comps = set()
            for u in ships:
                utx, uty = u.tile()
                c = npf.component(utx, uty)
                if not c:
                    near = npf.nearest_passable(utx, uty, max_radius=4)
                    c = npf.component(*near) if near is not None else 0
                if c:
                    comps.add(c)
            if comps and not any(npf.passable(rx, ry) and npf.component(rx, ry) in comps
                                 for rx, ry in ring):
                return "The support ship cannot reach this place"
            return ""
        comps = self._builder_components(pid, builder)
        if comps and not any(self.pf.passable(rx, ry) and self.pf.component(rx, ry) in comps
                             for rx, ry in ring):
            return "Bulldozer cannot reach this place"
        return ""

    def _depot_contact(self, pid: int, tx: int, ty: int, w: int, h: int) -> bool:
        """An oil reservoir at (tx, ty) must sit directly against an own refinery or an
        own oil reservoir (a chain of depots; the first one touches the refinery)."""
        for e in self.entities.values():
            if (e.kind != "building" or not e.alive or e.owner != pid
                    or e.role not in ("refinery", "oil_reservoir")):
                continue
            ew, eh = e.defn.footprint
            horiz = (tx + w == e.tx or e.tx + ew == tx) and ty < e.ty + eh and e.ty < ty + h
            vert = (ty + h == e.ty or e.ty + eh == ty) and tx < e.tx + ew and e.tx < tx + w
            if horiz or vert:
                return True
        return False

    def _builder_components(self, pid: int, builder: Optional[Unit]) -> set:
        """Ground components the builder (or any bulldozer of ``pid``) can drive in."""
        if builder is not None:
            tiles = [builder.tile()]
        else:
            key = (pid, self.tick, self.next_id, len(self.entities))
            cache = self._dozer_tiles
            if cache is None or cache[0] != key:
                tiles = [u.tile() for u in self.entities.values()
                         if u.kind == "unit" and u.owner == pid and u.alive
                         and u.defn.can_build and not u.is_air]
                self._dozer_tiles = (key, tiles)
            else:
                tiles = cache[1]
        pf = self.pf
        out = set()
        for (x, y) in tiles:
            c = pf.component(x, y)
            if not c:
                near = pf.nearest_passable(x, y, max_radius=4)
                if near is not None:
                    c = pf.component(*near)
            if c:
                out.add(c)
        return out

    def can_place(self, pid: int, role: str, tx: int, ty: int,
                  builder: Optional[Unit] = None, wet: bool = False) -> bool:
        """Footprint check for placing ``role`` with its top-left at (tx, ty)."""
        return self.placement_problem(pid, role, tx, ty, builder, wet) == ""

    def has_main_building(self, pid: int) -> bool:
        """Does ``pid`` own a completed main building? (cached per tick)"""
        if self._hq_tick != self.tick:
            self._hq_tick = self.tick
            hq = [False] * len(self.players)
            for e in self.entities.values():
                if e.kind == "building" and e.role == "main_building" and e.complete \
                        and e.alive and 0 <= e.owner < len(hq):
                    hq[e.owner] = True
            self._hq = hq
        return self._hq[pid]

    def construction_problem(self, pid: int, role: Optional[str] = None) -> str:
        """Why bulldozers of ``pid`` cannot work (on a site of ``role``) right
        now ("" if they can).  A main building can always be built (section
        14: a player who lost the last one may rebuild it)."""
        if role == "main_building" or self.has_main_building(pid):
            return ""
        return f"Requires {data.building_def(self.players[pid].faction, 'main_building').name}"

    # ------------------------------------------------------------------
    # commands
    # ------------------------------------------------------------------
    def _units(self, ids: Iterable[int]) -> List[Unit]:
        """Alive units of ``ids`` that take orders (static objects never do)."""
        out = []
        for i in ids:
            e = self.entities.get(i)
            if e is not None and e.alive and e.kind == "unit" and not e.defn.is_object:
                out.append(e)
        return out

    def _mobile(self, units: List[Unit]) -> List[Unit]:
        """``units`` without the immobile (fortified / deploying) ones; those
        refuse the move with one ``cannot_move`` event per command.  In a
        sandstorm the grounded aircraft refuse too (section 27)."""
        units = self._airworthy(units)
        stuck = [u for u in units if u.immobile]
        if not stuck:
            return units
        self.emit("cannot_move", pid=stuck[0].owner, id=stuck[0].id,
                  ids=[u.id for u in stuck], reason=FORTIFIED_REASON)
        return [u for u in units if not u.immobile]

    def split_gunships(self, ids) -> Tuple[List[Unit], list]:
        """(section 71) Gunships among ``ids`` (they follow their own orders: circle a point,
        return to the airfield) and the other ids."""
        guns: List[Unit] = []
        rest = []
        for i in ids:
            e = self.entities.get(i)
            if e is not None and e.kind == "unit" and e.alive and e.defn.gunship is not None:
                guns.append(e)
            else:
                rest.append(i)
        return guns, rest

    def cmd_move(self, ids, x: float, y: float, queue: bool = False,
                 avoid: Optional[set] = None) -> None:
        """Move units to (x, y); groups spread into a formation around it.

        ``avoid``: tiles no ground unit's formation slot may lie on (e.g. a
        repair pad).  A gunship circles the point instead (section 71).
        """
        guns, ids = self.split_gunships(ids)
        for g in guns:
            gunship.cmd_orbit(self, g, x, y)
        units = self._mobile(self._units(ids))
        if not units:
            return
        if not self._route_notice_off:
            self._no_land_route_notice(units, x, y)
        slots = self._formation(units, x, y, avoid)
        for u in units:
            sx, sy = slots[u.id]
            if queue and u.order == "move" and (u.goal is not None or u.path_pending):
                u.move_queue.append((sx, sy))
                continue
            u.clear_orders(self)
            u.order = "move"
            u.set_goal(self, sx, sy)

    def _own_land_goal(self, group: Sequence[Unit], near: Tuple[int, int]
                       ) -> Optional[Tuple[int, int]]:
        """Formation helper (section 47): when the goal tile ``near`` lies
        on other terrain (water / a fallen bridge between) than every unit
        of the ground ``group``, the tile of the units' own component
        (the one most of them share, lowest label on a tie) nearest to the
        goal - their shore; else None."""
        pf = self.pf
        goal_t = pf.terrain_component(*near)
        if not goal_t:
            return None
        counts: Dict[int, int] = {}
        for u in group:
            utx, uty = int(u.x // TILE), int(u.y // TILE)
            if pf.terrain_component(utx, uty) == goal_t:
                return None
            c = pf.component(utx, uty)
            if c:
                counts[c] = counts.get(c, 0) + 1
        if not counts:
            return None
        comp = min(counts, key=lambda c: (-counts[c], c))
        return (pf.nearest_passable(near[0], near[1], comp)
                or pf.far_goal_tile(near[0], near[1], comp))

    def _no_land_route_notice(self, units: Sequence[Unit], x: float, y: float) -> bool:
        """Section 47: one ``cannot_move`` notice (``NO_LAND_ROUTE_REASON``)
        when the ground units of ``units`` are ordered to other land - no
        ground unit stands on the land (:meth:`potential_comp_at`: a fallen
        bridge does not count, it can be rebuilt) of the goal (x, y).  They
        still drive to the nearest shore.  True if the notice was given."""
        ground = [u for u in units if not u.is_air and u.carried_by is None
                  and not u.defn.naval]       # (ships sail: section 53)
        if not ground:
            return False
        goal = self.potential_comp_at(x, y)
        if not goal:
            return False
        comps = set()
        for u in ground:
            comps.add(self.potential_comp_at(u.x, u.y))
            if goal in comps:
                return False
        comps.discard(0)
        if not comps:
            return False
        self.emit("cannot_move", pid=ground[0].owner, id=ground[0].id,
                  ids=[u.id for u in ground], reason=NO_LAND_ROUTE_REASON, x=x, y=y)
        return True

    def _formation(self, units: Sequence[Unit], x: float, y: float,
                   avoid: Optional[set] = None) -> Dict[int, Tuple[float, float]]:
        """Formation slot (world px) per unit id around the destination.

        Ground slots never lie on a tile of ``avoid``.
        """
        x, y = self.clamp_point(x, y)
        out: Dict[int, Tuple[float, float]] = {}
        if len(units) == 1 and not avoid:
            out[units[0].id] = (x, y)
            return out
        for dom in ("ground", "naval", "air"):
            air = dom == "air"
            group = [u for u in units if ("air" if u.is_air else
                                          "naval" if u.defn.naval else "ground") == dom]
            if not group:
                continue
            n = len(group)
            fpf = self.npf if dom == "naval" else self.pf
            if air:
                spacing = 40.0
            else:
                spacing = max(16.0, min(36.0, max(u.radius for u in group) * 2 + 6))
            comp = 0
            goal_lv = None
            gx, gy = x, y
            if not air:
                tx, ty = int(x // TILE), int(y // TILE)
                near = fpf.nearest_passable(tx, ty, max_radius=40 if dom == "naval" else 12)
                if near is not None:
                    shore = self._own_land_goal(group, near) if dom == "ground" else None
                    if shore is not None:
                        # the goal is on other land (section 47): the slots
                        # spread on the units' own land, around its nearest
                        # point to the goal (they drive to the shore)
                        near = shore
                        gx, gy = (near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE
                    comp = fpf.component(*near)
                    if self.levels is not None and dom == "ground":
                        # plateaus (section 45): slots on the goal's level
                        # first, so half the group does not end up at the
                        # foot of the cliff
                        goal_lv = self.level_at(*near)
            slots: List[Tuple[float, float]] = []
            taken = set()
            passes = ((goal_lv, 9), (None, 30)) if goal_lv is not None else ((None, 30),)
            for want_lv, kmax in passes:
                k = 0
                while len(slots) < n and k < kmax:
                    if k == 0:
                        ring = [(gx, gy)]
                    else:
                        ring = []
                        for i in range(-k, k + 1):
                            ring.append((gx + i * spacing, gy - k * spacing))
                            ring.append((gx + i * spacing, gy + k * spacing))
                        for j in range(-k + 1, k):
                            ring.append((gx - k * spacing, gy + j * spacing))
                            ring.append((gx + k * spacing, gy + j * spacing))
                        ring.sort(key=lambda p: ((p[0] - gx) ** 2 + (p[1] - gy) ** 2,
                                                 math.atan2(p[1] - gy, p[0] - gx)))
                    for px, py in ring:
                        if len(slots) >= n:
                            break
                        if not (0 < px < self.map.width * TILE
                                and 0 < py < self.map.height * TILE):
                            continue
                        if not air:
                            ptx, pty = int(px // TILE), int(py // TILE)
                            if not fpf.passable(ptx, pty):
                                continue
                            if comp and fpf.component(ptx, pty) != comp:
                                continue
                            if avoid and (ptx, pty) in avoid:
                                continue
                            if want_lv is not None and dom == "ground" and not self._on_level(ptx, pty, want_lv):
                                continue
                        if goal_lv is not None:
                            if (px, py) in taken:
                                continue
                            taken.add((px, py))
                        slots.append((px, py))
                    k += 1
            while len(slots) < n:
                slots.append((gx, gy))
            remaining = list(group)
            for sx, sy in slots:
                best = min(remaining, key=lambda u: (u.x - sx) ** 2 + (u.y - sy) ** 2)
                remaining.remove(best)
                out[best.id] = (sx, sy)
        return out

    def cmd_attack(self, ids, target_id: int, force: bool = False) -> int:
        """Attack ``target_id``; units that cannot hit it move toward it.

        ``force`` (the ATTACK command, section 13): the target may also be
        an own entity (friendly fire on purpose); units without a weapon
        that can hit it ignore the order (one ``cannot_move`` notice).
        Without ``force`` own targets are ignored and unarmed units move
        toward the enemy (right-click).

        Bomber-mode heavy helicopters bomb ground targets, bulldozers ram
        buildings (order ``"ram"``; light vehicles after the Raiders' heavy
        armor), own armed buildings among ``ids`` (towers) take the target
        if it is in range.  Fortified units only take a target between their
        minimum range and their range; otherwise they refuse with a
        ``cannot_move`` notice.  Returns the number of units / towers given
        the target (bomb runs and rams included).
        """
        target = self.get(target_id)
        if target is None:
            return 0
        n = 0
        guns, ids = self.split_gunships(ids)
        for g in guns:                  # section 71: it circles the target and shoots it
            gunship.cmd_orbit(self, g, target.x, target.y,
                              target.id if force or self.hostile(target.owner, g.owner)
                              else None)
            n += 1
        for i in ids:
            b = self.entities.get(i)
            if (b is not None and b.kind == "building" and b.alive and b.weapons
                    and b is not target and (force or self.hostile(b.owner, target.owner))
                    and b.complete and b.can_attack(target)
                    and gap(b, target) <= b.range_vs(target)):
                b.target_id = target.id
                n += 1
        movers = []
        bombers = []
        refused: List[Tuple[Unit, str]] = []
        for u in self._airworthy(self._units(ids)):
            if u is target or (not force and self.allied(u.owner, target.owner)):
                continue
            if self._bomber_ready(u, need_bombs=False) and not target.air_layer:
                bombers.append(u)
            elif u.defn.can_ram:
                if self.can_ram(u, target, force=force):
                    u.clear_orders(self)
                    u.order = "ram"
                    u.target_id = target.id
                    u.attack_force = force
                    u.tries = 0
                    n += 1
                elif force:
                    refused.append((u, "Cannot attack that target"))
                else:
                    movers.append(u.id)
            elif u.immobile:
                # fortified: fires only at what it can reach from where it is
                g = gap(u, target)
                if not u.can_attack(target):
                    refused.append((u, "Cannot attack that target"))
                elif g > u.range_vs(target):
                    refused.append((u, FORTIFIED_REASON))
                elif g < u.min_range_vs(target):
                    refused.append((u, MIN_RANGE_REASON))
                else:
                    u.clear_orders(self)
                    u.order = "attack"
                    u.target_id = target.id
                    u.auto_target = False
                    u.attack_force = force
                    u.lost_t = 0.0
                    u.hold_fire = False     # an attack order ends STOP FIRING
                    n += 1
            elif u.can_attack(target):
                u.clear_orders(self)
                u.order = "attack"
                u.target_id = target.id
                u.auto_target = False
                u.attack_force = force
                u.lost_t = 0.0
                u.chase_t = 0.0
                u.hold_fire = False
                n += 1
            elif force:
                refused.append((u, "Cannot attack that target"))
            else:
                movers.append(u.id)
        if refused:
            u, reason = refused[0]
            self.emit("cannot_move", pid=u.owner, id=u.id, ids=[r[0].id for r in refused],
                      reason=reason)
        if bombers:
            if self.allied(target.owner, bombers[0].owner):
                # friendly fire on purpose: a bomb run on the spot
                n += self.cmd_bomb([u.id for u in bombers], target.x, target.y)
            else:
                n += self.cmd_bomb([u.id for u in bombers], target.x, target.y, target.id)
        if movers:
            self.cmd_move(movers, target.x, target.y)
        return n

    def cmd_attack_ground(self, ids, x: float, y: float) -> int:
        """Force attack on the ground point (x, y) (ATTACK on empty ground,
        section 13): every unit with a weapon that hits the ground closes in
        until the point is within its range (backing off out of a minimum
        range) and then fires at it until ordered otherwise (order
        ``"attack_ground"``, ``Unit.fire_pos``); splash weapons hurt whatever
        stands there, own units included.  Bomber-mode heavy helicopters fly
        a bomb run on the point.  Fortified units only fire if the point is
        between their minimum range and their range; units without a ground
        weapon (and bulldozers) ignore the order - one ``cannot_move`` notice
        names the reason.  A point on a seen standing bridge (section 32)
        marks the order as fire on that bridge (``Unit.fire_bridge``): the
        units go idle once it is down.  Returns the number of units ordered."""
        x, y = self.clamp_point(x, y)
        n = 0
        bombers = []
        fire_bridge = None
        at_bridge = False           # a standing deck, as the player knows it
        if self.bridges:
            own = self._units(ids)
            br = self.bridge_at(x, y, own[0].owner) if own else None
            # as the player knows it (section 32 fog memory) and as it is: a
            # deck that fell in the fog is plain ground fire, no instant idle
            if self.bridge_standing(br):
                at_bridge = True
                if self.bridge_standing(self.bridge(br["id"])):
                    fire_bridge = br["id"]
        refused: List[Tuple[Unit, str]] = []
        planes = [u for u in self._units(ids) if u.defn.bomber is not None]
        for u in planes:                # section 89: a run over the point
            n += self.cmd_bomber_run([u.id], gunship.run_load(u), x, y)
        for u in self._airworthy([u for u in self._units(ids) if u not in planes]):
            if self._bomber_ready(u, need_bombs=False):
                bombers.append(u.id)
                continue
            rng = u.ground_range()
            if rng <= 0.0:
                refused.append((u, "Cannot attack the ground"))
                continue
            if at_bridge and not u.can_hurt_bridges():
                refused.append((u, NO_BRIDGE_DAMAGE_REASON))
                continue
            if u.immobile:
                d = math.hypot(x - u.x, y - u.y)
                if d > rng * u.elev_mult_level(self.level_px(x, y)):
                    refused.append((u, FORTIFIED_REASON))
                    continue
                if d < u.ground_min_range():
                    refused.append((u, MIN_RANGE_REASON))
                    continue
            u.clear_orders(self)
            u.order = "attack_ground"
            u.fire_pos = (x, y)
            u.fire_bridge = fire_bridge
            u.attack_force = True
            u.hold_fire = False
            u.chase_t = 0.0
            u.tries = 0
            n += 1
        if refused:
            u, reason = refused[0]
            self.emit("cannot_move", pid=u.owner, id=u.id, ids=[r[0].id for r in refused],
                      reason=reason)
        if bombers:
            n += self.cmd_bomb(bombers, x, y)
        return n

    def cmd_stop(self, ids) -> None:
        """Stop: drop orders and stand still."""
        guns, ids = self.split_gunships(ids)
        for g in guns:
            gunship.cmd_stop(self, g)
        for u in self._units(ids):
            u.clear_orders(self)

    # -- feature update 3, part 2: attack mode (section 10.5) -----------------
    def cmd_patrol(self, ids, points) -> int:
        """Patrol: each unit walks from where it stands through ``points``
        (up to ``PATROL_MAX_POINTS - 1`` world points; groups keep their
        formation at each point) and back to its start, again and again,
        waiting ``PATROL_WAIT`` s at every point and fighting what it meets
        (order ``"patrol"``).  Bomber-mode heavy helicopters and immobile
        units are not sent.  Returns the number of units on patrol."""
        pts = [self.clamp_point(float(x), float(y)) for x, y in points][:PATROL_MAX_POINTS - 1]
        ids = self.split_gunships(ids)[1]          # (a gunship circles instead)
        units = self._mobile(self._units(ids))
        units = [u for u in units if not self._bomber_ready(u, need_bombs=False)]
        if not units or not pts:
            return 0
        slots = [self._formation(units, x, y) for x, y in pts]
        for u in units:
            u.clear_orders(self)
            u.order = "patrol"
            u.patrol_pts = [(u.x, u.y)] + [s[u.id] for s in slots]
            u.patrol_i = 1
            u.patrol_wait = 0.0
            u.tries = 0
            u.hold_fire = False
            u.set_goal(self, *u.patrol_pts[1])
        return len(units)

    def cmd_attack_move(self, ids, x: float, y: float) -> None:
        """Attack-move: armed units move to (x, y) in formation and fight the
        visible enemies they meet on the way (order ``"attack_move"``).

        Bomber-mode heavy helicopters fly a bomb run on the spot instead
        (empty ones rearm), unarmed units (and transports) simply move there,
        immobile (fortified) units ignore it.
        """
        guns, ids = self.split_gunships(ids)
        for g in guns:
            gunship.cmd_orbit(self, g, x, y)
        units = self._mobile(self._units(ids))
        if not units:
            return
        x, y = self.clamp_point(x, y)
        bombers = [u for u in units if self._bomber_ready(u, need_bombs=False)]
        if bombers:
            self.cmd_bomb([u.id for u in bombers], x, y)
        rest = [u for u in units if u not in bombers]
        if not rest:
            return
        slots = self._formation(rest, x, y)
        for u in rest:
            sx, sy = slots[u.id]
            u.clear_orders(self)
            if u.weapons:
                u.order = "attack_move"
                u.attack_pos = (sx, sy)
                u.tries = 0
                u.hold_fire = False
            else:
                u.order = "move"
            u.set_goal(self, sx, sy)

    @staticmethod
    def _bomber_ready(u: Unit, need_bombs: bool = True) -> bool:
        """Bomber-mode heavy helicopter without cargo (and with bombs)."""
        return (u.defn.bomb_load is not None and u.heli_mode == "bomber" and not u.has_cargo
                and (u.bombs > 0 or not need_bombs))

    def _attack_target_at(self, units: List[Unit], x: float, y: float) -> Optional[Entity]:
        """Visible entity under (x, y) for the ATTACK cursor (any owner: the
        ATTACK command is a force attack, section 13) or None."""
        pid = units[0].owner
        return self.entity_at(x, y, visible_to=pid)

    def _bombarding(self, units: List[Unit], x: float, y: float) -> Tuple[List[Unit],
                                                                         Optional[dict]]:
        """Fortified (or deploying) artillery of ``units`` and the own sniper
        mark at (x, y): ATTACK / right-click inside a mark bombards it."""
        if not units or not self.marks:
            return [], None
        mark = self.mark_at(units[0].owner, x, y)
        if mark is None:
            return [], None
        arty = [u for u in units if (u.immobile or u.mark_ready) and self.is_artillery(u)]
        return arty, (mark if arty else None)

    def attack_action(self, ids, x: float, y: float) -> str:
        """What a left-click in ATTACK mode at (x, y) does for ``ids``
        (a force attack, section 13).

        ``"bombard"`` (fortified artillery and a click inside an own sniper
        mark), ``"attack"`` (an enemy someone can shoot), ``"force_attack"``
        (an own / neutral entity someone can shoot: friendly fire),
        ``"bomb"`` (bomb run: a ground target / point only the bombers of
        the group can hit), ``"ram"`` (bulldozers on a building / a light
        vehicle), ``"attack_bridge"`` (a ground point on a seen standing
        bridge, section 32), ``"attack_ground"`` (a ground point) or ``""``
        (nobody selected can attack that - the UI shows an invalid cursor).
        """
        units = [u for u in self._units(ids) if u.defn.can_attack_cmd]
        if not units:
            towers = [self.entities[i] for i in ids if i in self.entities
                      and self.entities[i].kind == "building" and self.entities[i].weapons]
            if towers:
                b = towers[0]
                t = self.entity_at(x, y, visible_to=b.owner)
                if (t is not None and t is not b and b.can_attack(t)
                        and gap(b, t) <= b.range_vs(t)):
                    return "attack" if self.hostile(t.owner, b.owner) else "force_attack"
            return ""
        pid = units[0].owner
        arty, mark = self._bombarding(units, x, y)
        if arty:
            if any(self.artillery_can_fire_at_mark(u.id, mark["id"])[0] for u in arty):
                return "bombard"
            # out of the rings / not yet fortified: they refuse, the rest may act
            units = [u for u in units if u not in arty]
            if not units:
                return ""
        target = self._attack_target_at(units, x, y)
        bombers = [u for u in units if self._bomber_ready(u)]
        if target is not None:
            if any(u.can_attack(target) and not self._fixed_reach(u, target, x, y)
                   for u in units if u is not target):
                return "attack" if self.hostile(target.owner, pid) else "force_attack"
            if bombers and not target.air_layer:
                return "bomb"
            if any(self.can_ram(u, target, force=True) for u in units):
                return "ram"
            return ""
        if any(u.ground_range() > 0.0 and not self._fixed_reach(u, None, x, y) for u in units):
            if self.bridges and self.bridge_standing(self.bridge_at(x, y, pid)):
                # only weapons that can hurt the deck may be ordered at it
                if any(u.ground_range() > 0.0 and u.can_hurt_bridges()
                       and not self._fixed_reach(u, None, x, y) for u in units):
                    return "attack_bridge"
                return "bomb" if bombers else ""
            return "attack_ground"
        if bombers:
            return "bomb"
        return ""

    @staticmethod
    def _fixed_reach(u: Unit, target: Optional[Entity], x: float, y: float) -> str:
        """Why the immobile (fortified / switching) unit ``u`` cannot hit
        ``target`` (None: the ground point (x, y)) from where it stands -
        ``FORTIFIED_REASON`` (too far) or ``MIN_RANGE_REASON`` (in its dead
        zone); "" if it can or if ``u`` can move into range."""
        if not u.immobile:
            return ""
        if target is not None:
            g = gap(u, target)
            if g > u.range_vs(target):
                return FORTIFIED_REASON
            return MIN_RANGE_REASON if g < u.min_range_vs(target) else ""
        d = math.hypot(x - u.x, y - u.y)
        if d > u.ground_range() * u.elev_mult_level(u.point_level(x, y)):
            return FORTIFIED_REASON
        return MIN_RANGE_REASON if d < u.ground_min_range() else ""

    def _attack_refusal(self, units: List[Unit], x: float, y: float) -> str:
        """The reason shown when nobody of ``units`` can force-attack at (x, y)."""
        arty, mark = self._bombarding(units, x, y)
        if arty:
            return self.artillery_can_fire_at_mark(arty[0].id, mark["id"])[1] or \
                "Cannot attack that"
        target = self._attack_target_at(units, x, y)
        for u in units:
            able = u.can_attack(target) if target is not None else u.ground_range() > 0.0
            if able and u is not target:
                reason = self._fixed_reach(u, target, x, y)
                if reason:
                    return reason
        return "Cannot attack that"

    def cmd_attack_at(self, ids, x: float, y: float) -> str:
        """Left-click in ATTACK mode (force attack, section 13): fortified
        artillery bombards an own sniper mark clicked into
        (:meth:`cmd_fire_at_mark`), otherwise the entity under (x, y) -
        enemy, own or neutral - is attacked (:meth:`cmd_attack` with
        ``force``), else the ground point (:meth:`cmd_attack_ground`).
        Towers among ``ids`` take a target in their range.  Returns the
        action (see :meth:`attack_action`; ``""``: nothing could attack)."""
        ids = self._storm_ids(ids)          # grounded aircraft refuse (section 27)
        if not ids:
            return ""
        action = self.attack_action(ids, x, y)
        if not action:
            units = [u for u in self._units(ids) if u.defn.can_attack_cmd]
            if units:
                self.emit("cannot_move", pid=units[0].owner, id=units[0].id,
                          ids=[u.id for u in units], reason=self._attack_refusal(units, x, y))
            return ""
        units = self._units(ids)
        towers = [i for i in ids if i in self.entities and self.entities[i].kind == "building"]
        if not units:
            b = self.entities[towers[0]]
            t = self.entity_at(x, y, visible_to=b.owner)
            if t is not None:
                self.cmd_attack(towers, t.id, force=True)
            return action
        arty, mark = self._bombarding(units, x, y)
        if arty:
            self.cmd_fire_at_mark([u.id for u in arty], mark["id"])
            units = [u for u in units if u not in arty]
            if not units:
                return action
        rest = [u.id for u in units] + towers
        target = self._attack_target_at(units, x, y)
        if target is not None:
            self.cmd_attack(rest, target.id, force=True)
        else:
            self.cmd_attack_ground(rest, x, y)
        return action

    def cmd_smart(self, ids, x: float, y: float) -> None:
        """Right-click semantics (see ARCHITECTURE.md sections 5 and 9)."""
        units = self._airworthy(self._units(ids))     # (section 27)
        if not units:
            return
        pid = units[0].owner
        units = [u for u in units if u.owner == pid]
        target = self._smart_target(units, self.entity_at(x, y, visible_to=pid), x, y)
        plan = self._smart_plan(units, target, x, y)
        # section 47: one "no land route" notice for the ground units that
        # drive there (attackers already in range need no route)
        drivers = list(plan.get("move", ())) + list(plan.get("ram", ()))
        if target is not None:
            drivers += [u for u in plan.get("attack", ())
                        if gap(u, target) > u.range_vs(target)]
        if drivers:
            px, py = (target.x, target.y) if target is not None else (x, y)
            self._no_land_route_notice(drivers, px, py)
        self._route_notice_off = True
        try:
            self._smart_dispatch(units, target, plan, pid, x, y)
        finally:
            self._route_notice_off = False

    def _smart_dispatch(self, units: List[Unit], target: Optional[Entity], plan: dict,
                        pid: int, x: float, y: float) -> None:
        """The orders of :meth:`cmd_smart`'s plan."""

        def ids_of(key: str) -> List[int]:
            return [u.id for u in plan.get(key, ())]

        if plan.get("repair"):
            self.cmd_repair(ids_of("repair"), target.id)
        if plan.get("park"):
            self.cmd_repair(ids_of("park"), target.id, park=True)
        if plan.get("repair_building"):
            self.cmd_repair_building(ids_of("repair_building"), target.id)
        if plan.get("land"):
            self.cmd_land(ids_of("land"), target.id)
        if plan.get("unload"):
            self.cmd_unload(ids_of("unload"), x, y)
        if plan.get("bombard"):
            _arty, mark = self._bombarding(plan["bombard"], x, y)
            self.cmd_fire_at_mark(ids_of("bombard"), mark["id"] if mark else None)
        if plan.get("pickup"):
            # the nearest helicopter loads the unit, the others fly along
            helis = ids_of("pickup")
            self.cmd_load(helis, [target.id])
            others = [i for i in helis if self.get(i).order != "pickup"]
            if others:
                self.cmd_move(others, x, y)
        if plan.get("board"):
            self.cmd_board(ids_of("board"), target.id)
        if plan.get("deck"):
            self.cmd_deck_board(ids_of("deck"), target.id)
        if plan.get("ram"):
            self.cmd_attack(ids_of("ram"), target.id)
        if plan.get("bomb"):
            tid = target.id if target is not None else None
            self.cmd_bomb(ids_of("bomb"), x, y, tid)
        if plan.get("attack"):
            self.cmd_attack(ids_of("attack"), target.id)
        if plan.get("unload_oil"):
            for h in plan["unload_oil"]:
                h.return_cargo(self, target)
        elif plan.get("harvest"):
            self.cmd_harvest(ids_of("harvest"), target.id)
        if plan.get("haul"):
            self.cmd_tank_haul(ids_of("haul"), target.id)
        if plan.get("tank_unload"):
            self.cmd_tank_unload(ids_of("tank_unload"), target.id)
        if plan.get("harvest_field"):
            f = self.field_at_px(x, y)
            if f is not None:
                self.cmd_harvest_field(ids_of("harvest_field"), f.id)
        if plan.get("rebuild_bridge") or plan.get("repair_bridge"):
            br = self.bridge_at(x, y, pid)
            if br is not None:
                dz = ids_of("rebuild_bridge") + ids_of("repair_bridge")
                if not self.bridge_needs_work(self.bridge(br["id"])):
                    # the player's last look (under the fog) differs from the
                    # live deck: the dozers just drive there and see for themselves
                    self.cmd_move(dz, x, y)
                else:
                    self.cmd_rebuild_bridge(dz, br["id"])
        if plan.get("collect"):
            b = self.barrel_at(x, y, pid)
            if b is not None:
                self.cmd_collect_barrel(ids_of("collect"), b["id"])
            else:
                q = self.wreck_at(x, y, pid)
                if q is not None:
                    self.cmd_salvage(ids_of("collect"), q["id"])
        if plan.get("take_uranium"):
            src = self._uranium_source(pid, target, x, y)
            if src is not None:
                sid, drop = src
                dz = ids_of("take_uranium")
                if any(self.can_take_uranium(u, sid, drop)[0] for u in self._units(dz)):
                    self.cmd_take_uranium(dz, sid, drop)
                else:
                    # the player's last look (under the fog) differs from the
                    # live plant: the dozers just drive there and see for themselves
                    self.cmd_move(dz, x, y)
        if plan.get("deliver_uranium"):
            self.cmd_deliver_uranium(ids_of("deliver_uranium"), target.id)
        if plan.get("build"):
            self.cmd_resume_build(ids_of("build"), target.id)
        if plan.get("heal"):
            self.cmd_heal(ids_of("heal"), target.id)
        if plan.get("fuel_plane"):
            self.cmd_fuel_plane(ids_of("fuel_plane"), target.id)
        if plan.get("field_repair"):
            self.cmd_field_repair(ids_of("field_repair"), target.id)
        if plan.get("garrison"):
            st = (self.site_of_building(target.id) if target is not None
                  else self.site_at(x, y))
            if st is not None:
                self.cmd_garrison(ids_of("garrison"), st["id"])
            elif target is None:
                # taken under the fog (the player saw it free): just go there
                self.cmd_move(ids_of("garrison"), x, y)
        if plan.get("sabotage"):
            self.cmd_sabotage(ids_of("sabotage"), target.id)
        if plan.get("remote"):
            self.cmd_remote_charge(ids_of("remote"), target.id)
        if plan.get("move"):
            if target is not None and target.owner != pid:
                # units that cannot hit the enemy move toward it
                self.cmd_move(ids_of("move"), target.x, target.y)
            elif target is not None and self.repair_usable(target):
                # units without repair need gather next to the station, never
                # on its pad (they would block the repair queue)
                movers = plan["move"]
                cx = sum(u.x for u in movers) / len(movers)
                cy = sum(u.y for u in movers) / len(movers)
                sx, sy = self.adjacent_spot(target, cx, cy)
                self.cmd_move(ids_of("move"), sx, sy, avoid=set(target.tiles()))
            else:
                self.cmd_move(ids_of("move"), x, y)

    def cmd_build(self, dozer_id: int, role: str, tx: int, ty: int,
                  queue: bool = False, wet: bool = False) -> bool:
        """Place a construction site, pay for it and send the bulldozer.

        ``queue`` (Ctrl + click, section 12): a bulldozer that is already
        constructing keeps its job and builds the new site afterwards (event
        ``build_queued``); an idle / otherwise busy bulldozer starts at once.
        ``wet``: see :meth:`placement_problem` (the AI's naval refinery).
        """
        dozer = self.get(dozer_id)
        if (dozer is not None and dozer.kind == "unit" and dozer.defn.naval
                and dozer.defn.crane and not dozer.builds):
            self.emit("cannot_build", pid=dozer.owner, reason=CRANE_NEEDED_REASON)
            return False                # a support ship in Tanker mode (section 72)
        if dozer is None or dozer.kind != "unit" or not dozer.builds:
            return False
        pid = dozer.owner
        p = self.players[pid]
        ok, reason = self.can_build_role(pid, role)
        if not ok:
            self.emit("cannot_build", pid=pid, reason=reason)
            return False
        problem = self.placement_problem(pid, role, tx, ty, builder=dozer, wet=wet)
        if problem:
            self.emit("cannot_build", pid=pid, reason=problem)
            return False
        defn = data.building_def(p.faction, role)
        cost = self.build_cost(pid, role, tx, ty)
        if p.oil < cost:
            self.emit("insufficient_oil", pid=pid)
            return False
        p.oil -= cost
        b = self.spawn_building(pid, role, tx, ty, complete=False)
        b.paid = float(cost)
        self.emit("building_placed", pid=pid, id=b.id, role=role)
        if queue and self._building_now(dozer):
            dozer.build_queue.append(b.id)
            self.emit("build_queued", pid=pid, id=b.id, dozer=dozer.id, role=role,
                      pos=len(self.build_plan(dozer.id)))
        else:
            self.cmd_resume_build([dozer.id], b.id)
        return True

    def build_cost(self, pid: int, role: str, tx: int, ty: int) -> int:
        """Oil ``role`` costs at (tx, ty): a refinery standing partly in the water
        costs its naval price (section 45)."""
        defn = data.building_def(self.players[pid].faction, role)
        if defn.naval_cost:
            w, h = defn.footprint
            if any(self.map.tile(x, y) == WATER for y in range(ty, ty + h)
                   for x in range(tx, tx + w) if self.map.in_bounds(x, y)):
                return defn.naval_cost
        return defn.cost

    def _building_now(self, dozer: Unit) -> bool:
        """Is ``dozer`` on a construction job (current site or queued ones)?"""
        return dozer.order == "build" and bool(self.build_plan(dozer.id))

    def build_plan(self, dozer_id: int) -> List[int]:
        """Construction order of bulldozer ``dozer_id``: the site it builds now
        followed by its queued sites (unfinished own sites only, in order);
        ``[]`` when it is not constructing."""
        u = self.get(dozer_id)
        if u is None or u.kind != "unit" or u.order != "build":
            return []
        out = []
        for sid in [u.build_id] + list(u.build_queue):
            s = self.get(sid) if sid is not None else None
            if (s is not None and s.kind == "building" and s.alive and not s.complete
                    and s.owner == u.owner and s.id not in out):
                out.append(s.id)
        return out

    def _nudge_units_from(self, b: Building) -> None:
        """Get the owner's ground units off a new footprint without losing orders.

        Idle / guarding units step to the nearest free spot next to the site.
        Units already on their way somewhere keep their order and only get a
        new path around the site (their goal moves next to the site if it
        lay on it).  Other players' units are never given orders: the
        separation pass pushes them off the blocked tiles.
        """
        x0, y0, x1, y1 = b.rect_px()
        for e in self._query(b.x, b.y, max(b.w, b.h) * TILE):
            if (e.kind != "unit" or e.is_air or not e.alive or e.owner != b.owner
                    or e.immobile):
                continue
            if not (x0 - 2 <= e.x <= x1 + 2 and y0 - 2 <= e.y <= y1 + 2):
                continue
            if e.goal is None and not e.path_pending:
                if e.order in ("idle", "guard"):
                    e.clear_orders(self)
                    e.order = "move"
                    e.set_goal(self, *self.adjacent_spot(b, e.x, e.y))
                # units with other orders are pushed out by the separation pass
                continue
            if e.goal is None:
                continue
            gx, gy = e.goal
            if x0 <= gx < x1 and y0 <= gy < y1:
                gx, gy = self.adjacent_spot(b, gx, gy)
            e.set_goal(self, gx, gy)        # re-path around the site, same order

    def cmd_resume_build(self, dozer_ids, site_id: int) -> None:
        """Send bulldozers to (continue to) construct ``site_id``."""
        site = self.get(site_id)
        if site is None or site.kind != "building" or site.complete:
            return
        problem = self.construction_problem(site.owner, site.role)
        if problem:
            if any(u.builds and u.owner == site.owner for u in self._units(dozer_ids)):
                self.emit("cannot_build", pid=site.owner, reason=problem)
            return
        for u in self._units(dozer_ids):
            if not u.builds or u.owner != site.owner:
                continue
            u.clear_orders(self)
            u.order = "build"
            u.build_id = site.id
            u.tries = 0

    def cmd_harvest(self, harvester_ids, rig_id: int) -> None:
        """Make harvesters work the given oil rig."""
        rig = self.get(rig_id)
        if rig is None or rig.kind != "building" or rig.role != "oil_rig":
            return
        for u in self._units(harvester_ids):
            if u.defn.can_harvest and not u.defn.scavenges and u.owner == rig.owner:
                u.harvest_rig(self, rig)

    def cmd_heal(self, medic_ids, target_id: int) -> None:
        """Order medics to heal an own infantry unit."""
        t = self.get(target_id)
        if t is None or t.kind != "unit" or not t.is_infantry:
            return
        for u in self._units(medic_ids):
            if u.defn.can_heal and u.owner == t.owner and u is not t:
                u.clear_orders(self)
                u.order = "heal"
                u.heal_id = t.id

    def cmd_train(self, building_id: int, unit_role: str) -> bool:
        """Pay for and enqueue a unit at a producing building."""
        b = self.get(building_id)
        if b is None or b.kind != "building":
            return False
        pid = b.owner
        p = self.players[pid]
        if not b.complete or unit_role not in b.defn.produces:
            self.emit("cannot_build", pid=pid, reason="Cannot produce that here")
            return False
        ok, reason = self.can_produce(pid, unit_role)
        if not ok:
            self.emit("cannot_build", pid=pid, reason=reason)
            return False
        if len(b.queue) >= data.MAX_QUEUE:
            self.emit("cannot_build", pid=pid, reason="Queue is full")
            return False
        reason = self.apron_problem(b, unit_role)
        if reason:
            self.emit("cannot_build", pid=pid, reason=reason)
            return False
        cost = data.unit_def(p.faction, unit_role).cost
        if p.oil < cost:
            self.emit("insufficient_oil", pid=pid)
            return False
        p.oil -= cost
        b.queue.append({"role": unit_role, "progress": 0.0, "cost": cost})
        return True

    def apron_problem(self, b: Building, role: str) -> str:
        """Why airfield ``b`` cannot take another plane ``role`` ("" if it can, or no plane)."""
        ud = data.unit_def(b.faction, role)
        if ud.gunship is None or gunship.can_order(self, b, ud):
            return ""
        n = ud.gunship.bay
        return f"Airfield full: needs {n} free parking spot{'s' if n > 1 else ''}"

    def can_fuel_plane(self, u: Unit, v: Optional[Entity]) -> bool:
        """May tanker ``u`` (a harvester, a bulldozer in tanker mode) with oil on board fill
        up plane ``v`` standing in the open (section 97)?"""
        return (v is not None and v.kind == "unit" and v.owner == u.owner
                and u.defn.can_harvest and u.cargo > 1e-6 and gunship.wants_oil(v))

    def cmd_fuel_plane(self, ids, uid: int) -> int:
        """Tankers drive to own plane ``uid`` in the open and pump their oil into its tanks
        (fuel only: ammunition is loaded at the airfield).  Returns the number sent."""
        v = self.get(uid)
        n = 0
        for u in self._units(ids):
            if self.can_fuel_plane(u, v):
                u.clear_orders(self)
                u.order = "fuel_plane"
                u.fix_id = v.id
                u.fix_state = "to_site"
                n += 1
        return n

    def cmd_cancel_train(self, building_id: int, index: int = -1) -> None:
        """Remove a queue entry (default: the last one) and refund its cost."""
        b = self.get(building_id)
        if b is None or b.kind != "building" or not b.queue:
            return
        try:
            item = b.queue.pop(index)
        except IndexError:
            return
        self.players[b.owner].oil += item.get("cost", 0)

    def cmd_set_rally(self, building_id: int, x: float, y: float) -> None:
        """Set the rally point new units of a producing building drive to."""
        b = self.get(building_id)
        if b is None or b.kind != "building" or not b.defn.produces:
            return
        b.rally = self.clamp_point(x, y)

    # -- feature update 3, part 1: economy and buildings (section 10) ---------
    # upgrades ---------------------------------------------------------------
    def has_upgrade(self, pid: int, uid: str) -> bool:
        """Has player ``pid`` researched upgrade ``uid``?"""
        return 0 <= pid < len(self.players) and uid in self.players[pid].upgrades

    def _researched(self, pid: int) -> List[data.UpgradeDef]:
        if not 0 <= pid < len(self.players):
            return []
        p = self.players[pid]
        # an upgrade the faction cannot research (old saves: the Raiders'
        # Trophy System, section 14) has no effect
        return [data.UPGRADES[(p.faction, u)] for u in p.upgrades
                if (p.faction, u) in data.UPGRADES and data.UPGRADES[(p.faction, u)].available]

    def upgrade_factor(self, pid: int, role: str, attr: str) -> float:
        """Product of the ``UpgradeDef`` multiplier ``attr`` (e.g. ``"damage_mult"``)
        over ``pid``'s researched upgrades that affect ``role``."""
        f = 1.0
        for u in self._researched(pid):
            if role in u.roles or "*" in u.roles:
                f *= getattr(u, attr)
        return f

    def ability_unlocked(self, pid: int, role: str, ability: str) -> bool:
        """Is an upgrade-gated ability (``"scanner"``, ``"trophy"``) of ``role``
        unlocked for ``pid``?"""
        return any(role in u.roles and ability in u.unlocks for u in self._researched(pid))

    def apply_upgrades(self, e: Entity) -> None:
        """Refresh the cached upgrade multipliers of one entity (and attach
        the map's levels, section 45)."""
        self._attach_terrain(e)
        pid, role = e.owner, e.role
        e.upgrade_damage = self.upgrade_factor(pid, role, "damage_mult")
        e.upgrade_range = self.upgrade_factor(pid, role, "range_mult")
        e.upgrade_shell_speed = self.upgrade_factor(pid, role, "shell_speed_mult")
        if e.kind == "unit":
            # section 100: the Deck Rocket Launcher and the planes' flares are upgrades
            if e.defn.submarine:
                e.deck_rocket = self.ability_unlocked(pid, role, "deck_rocket")
            if e.defn.gunship is not None or e.defn.flares:
                full = e.defn.gunship.flares if e.defn.gunship is not None else e.defn.flares
                n = full if self.ability_unlocked(pid, role, "flares") else 0
                # (fitted at once, loaded)
                e.gs_flares = min(n, e.gs_flares + max(0, n - e.flares_max))
                e.flares_max = n
            e.upgrade_mortar = self.upgrade_factor(pid, "mortar_team", "range_mult")
            e.upgrade_speed = self.upgrade_factor(pid, role, "speed_mult")
            e.upgrade_heal = (self.upgrade_factor(pid, role, "heal_mult")
                              * self.upgrade_factor(pid, role, "heal_speed_mult"))
            e.upgrade_armor = self.upgrade_factor(pid, role, "armor_mult")
            for u in self._researched(pid):         # per-role overrides (Scrap Plating on a Crawler)
                for r, m in u.armor_by_role:
                    if r == role and role in u.roles:
                        e.upgrade_armor = e.upgrade_armor / u.armor_mult * m
            e.upgrade_ram = self.upgrade_factor(pid, role, "ram_mult")
            e.upgrade_front = self.upgrade_factor(pid, role, "front_mult")
        # section 35: damage by warhead (Uranium Ammunition) and vs armour classes (Hollow Point)
        wh: Dict[str, float] = {}
        vs: Dict[str, float] = {}
        for u in self._researched(pid):
            if role in u.roles or "*" in u.roles:
                for k, m in u.warhead_mult:
                    wh[k] = wh.get(k, 1.0) * m
                for k, m in u.vs_armor:
                    vs[k] = vs.get(k, 1.0) * m
        e.upgrade_warhead = wh
        e.upgrade_vs = vs

    def _apply_all_upgrades(self) -> None:
        # (a Patrol Jeep in an Atlas sling keeps its riders inside; a
        # garrison's passengers sit in its building - also after a load)
        for e in self._all_entities():
            self.apply_upgrades(e)

    def can_research(self, bid, uid: str, ignore_busy: bool = False) -> Tuple[bool, str]:
        """May building ``bid`` start researching ``uid`` now? (oil not checked).
        ``ignore_busy``: answer as if no research were running (is it merely
        waiting for the current one?)."""
        b = self.get(bid)
        if b is None or b.kind != "building":
            return False, "No building"
        p = self.players[b.owner]
        if (p.faction, uid) in data.UPGRADES and not data.upgrade_available(p.faction, uid):
            return False, f"Not available to the {p.name}"
        if uid not in b.defn.researches or (p.faction, uid) not in data.UPGRADES:
            return False, "Not available here"
        up = data.upgrade_def(p.faction, uid)
        if uid in p.upgrades:
            return False, "Already researched"
        if not b.complete:
            return False, "Under construction"
        if b.research and not ignore_busy:
            if b.research["id"] == uid:
                return False, "Researching"
            return False, f"Busy researching {data.upgrade_def(p.faction, b.research['id']).name}"
        for e in self.entities.values():
            if (e.kind == "building" and e.owner == b.owner and e.research
                    and e.research["id"] == uid and not ignore_busy):
                return False, "Being researched elsewhere"
        for pre in up.requires:
            if not self.has_building(b.owner, pre):
                return False, f"Requires {data.building_def(p.faction, pre).name}"
        return True, ""

    def cmd_research(self, bid, uid: str) -> bool:
        """Pay for and start researching upgrade ``uid`` at building ``bid``."""
        b = self.get(bid)
        if b is None or b.kind != "building":
            return False
        pid = b.owner
        ok, reason = self.can_research(bid, uid)
        if not ok:
            self.emit("cannot_build", pid=pid, reason=reason)
            return False
        p = self.players[pid]
        cost = data.upgrade_def(p.faction, uid).cost
        if p.oil < cost:
            self.emit("insufficient_oil", pid=pid)
            return False
        p.oil -= cost
        b.research = {"id": uid, "progress": 0.0, "cost": cost}
        self.emit("research_started", pid=pid, id=b.id, upgrade=uid)
        return True

    def cmd_cancel_research(self, bid) -> None:
        """Stop the research of building ``bid`` and refund its cost."""
        b = self.get(bid)
        if b is None or b.kind != "building" or not b.research:
            return
        r = b.research
        b.research = None
        amount = float(r.get("cost", 0)) * data.RESEARCH_REFUND
        self.players[b.owner].oil += amount
        self.emit("research_cancelled", pid=b.owner, id=b.id, upgrade=r["id"],
                  amount=round(amount, 1))

    def advance_research(self, b: Building, dt: float) -> None:
        """Advance ``b``'s research; halted while disabled or unpowered."""
        r = b.research
        if not r or not b.operational:
            return
        up = data.upgrade_def(b.faction, r["id"])
        r["progress"] = min(1.0, float(r["progress"]) + dt / max(0.1, up.time))
        if r["progress"] >= 1.0:
            b.research = None
            self.complete_research(b.owner, r["id"], b)

    def complete_research(self, pid: int, uid: str, b: Optional[Building] = None) -> None:
        """Grant upgrade ``uid`` to ``pid`` (effects apply at once)."""
        p = self.players[pid]
        if uid in p.upgrades or (p.faction, uid) not in data.UPGRADES:
            return
        p.upgrades.append(uid)
        self._apply_all_upgrades()
        up = data.upgrade_def(p.faction, uid)
        if "scanner" in up.unlocks:
            # every helicopter that can carry a scanner gets its box now
            for e in self.entities.values():
                if (e.kind == "unit" and e.owner == pid and e.defn.scanner is not None
                        and e.role in up.roles):
                    e.scanners = e.defn.scanner.count
        self.emit("research_complete", pid=pid, id=b.id if b is not None else None,
                  upgrade=uid, name=up.name)

    def research_state(self, bid) -> dict:
        """Research panel of building ``bid`` for the HUD.

        ``{"active": id|None, "progress": 0..1, "halted": bool, "options": [
        {"id", "name", "cost", "time", "description", "state", "reason"}]}``
        with ``state`` one of ``"done"``, ``"active"``, ``"available"``,
        ``"busy"`` (only waiting for the running research to finish) or
        ``"locked"`` (a missing prerequisite; ``reason`` says why).  ``{}``
        for buildings without research.
        """
        b = self.get(bid)
        if b is None or b.kind != "building" or not b.defn.researches:
            return {}
        r = b.research
        opts = []
        for up in data.upgrades_at(b.faction, b.role):
            if self.has_upgrade(b.owner, up.id):
                state, reason = "done", "Researched"
            elif r and r["id"] == up.id:
                state, reason = "active", ""
            else:
                ok, reason = self.can_research(b.id, up.id)
                if ok:
                    state = "available"
                else:
                    state = "busy" if self.can_research(b.id, up.id, ignore_busy=True)[0] \
                        else "locked"
            opts.append({"id": up.id, "name": up.name, "cost": up.cost, "time": up.time,
                         "description": up.description, "state": state, "reason": reason})
        return {"active": r["id"] if r else None,
                "progress": float(r["progress"]) if r else 0.0,
                "halted": bool(r) and not b.operational, "options": opts}

    # disable / sell buildings ---------------------------------------------------
    def can_disable(self, bid) -> bool:
        """Does building ``bid`` have the DISABLE button (an energy consumer)?"""
        b = self.get(bid)
        return b is not None and b.kind == "building" and b.defn.can_disable

    def cmd_set_enabled(self, bid, enabled: bool) -> bool:
        """Switch an energy-consuming building off (``False``) or on again."""
        b = self.get(bid)
        if b is None or b.kind != "building" or not b.defn.can_disable:
            return False
        enabled = bool(enabled)
        if b.enabled != enabled:
            b.enabled = enabled
            if not enabled:
                b.target_id = None
            self._update_power()
            self.emit("building_toggled", pid=b.owner, id=b.id, role=b.role, enabled=enabled)
        return True

    def sell_value(self, bid) -> int:
        """Oil a sale of building ``bid`` refunds (``SELL_RATIO`` of the price paid;
        all of it for a site whose construction never started)."""
        b = self.get(bid)
        if b is None or b.kind != "building" or not b.defn.sellable:
            return 0
        if not b.complete and b.build_progress <= 0.0:
            return int(round(b.paid))       # construction never started: full refund
        value = b.paid * data.SELL_RATIO
        free = self.get(b.free_unit_id) if b.free_unit_id is not None else None
        if (free is not None and free.kind == "unit" and free.alive
                and free.owner == b.owner):
            # the free unit (refinery harvester) came with the price: while it
            # lives, its value stays out of the refund - otherwise building and
            # selling refineries would hand out cheap harvesters
            value -= free.defn.cost * data.SELL_RATIO
        return int(round(max(0.0, value)))

    def can_sell(self, bid) -> Tuple[bool, str]:
        b = self.get(bid)
        if b is None or b.kind != "building" or not b.alive:
            return False, "Nothing to sell"
        if not b.defn.sellable:
            return False, f"The {b.defn.name} cannot be sold"
        return True, ""

    def cmd_sell(self, bid) -> int:
        """Sell building ``bid``: refund ``sell_value`` plus its production queue
        and research (full price, like cancelling) and remove it.  Returns the
        oil credited for the building itself (0: refused)."""
        b = self.get(bid)
        if b is None or b.kind != "building":
            return 0
        ok, reason = self.can_sell(bid)
        if not ok:
            self.emit("cannot_build", pid=b.owner, reason=reason)
            return 0
        value = self.sell_value(bid)
        self.players[b.owner].oil += value
        refund = int(round(self._refund_production(b, full=True)))
        b.alive = False
        self._unregister_building(b)
        self.entities.pop(b.id, None)
        self._buckets_dirty = True
        self._refresh_docks()
        self._update_power()
        # ``amount``: everything credited (building + queue / research / missile)
        self.emit("sold", pid=b.owner, id=b.id, kind="building", role=b.role, x=b.x, y=b.y,
                  amount=value + refund, refund=refund)
        return value

    def unit_sell_value(self, uid) -> int:
        """Oil a sale of unit ``uid`` refunds (``UNIT_SELL_RATIO`` of the price
        paid for it: a free unit such as a refinery's harvester is worth 0)."""
        u = self.get(uid)
        if u is None or u.kind != "unit":
            return 0
        paid = u.defn.cost if u.paid is None else u.paid
        return int(round(max(0.0, paid) * data.UNIT_SELL_RATIO))

    def can_sell_unit(self, uid) -> Tuple[bool, str]:
        """Can unit ``uid`` be sold now (docked on an own repair station pad)?"""
        u = self.get(uid)
        if u is None or u.kind != "unit" or not u.alive:
            return False, "Nothing to sell"
        name = data.building_def(u.faction, "repair_station").name
        if not u.defn.repairable:
            return False, "Only vehicles and helicopters can be sold"
        if u.carried is not None:
            return False, "Unload the vehicle first"
        if u.passengers:
            return False, "Unload the passengers first"
        if not u.parked or not self.repair_usable(self.get(u.repair_id), u):
            return False, f"Park it on a {name} to sell it"
        return True, ""

    def cmd_sell_unit(self, uid) -> int:
        """Sell a unit standing on a repair station pad (flat ``UNIT_SELL_RATIO``
        of its price, whatever its health).  Returns the oil credited."""
        u = self.get(uid)
        if u is None or u.kind != "unit":
            return 0
        ok, reason = self.can_sell_unit(uid)
        if not ok:
            self.emit("cannot_build", pid=u.owner, reason=reason)
            return 0
        value = self.unit_sell_value(uid)
        self.players[u.owner].oil += value
        u.release_dock(self)
        if u.uranium:
            self._drop_uranium(u)               # (section 46)
        u.alive = False
        self.entities.pop(u.id, None)
        self._buckets_dirty = True
        self.emit("sold", pid=u.owner, id=u.id, kind="unit", role=u.role, x=u.x, y=u.y,
                  amount=value)
        return value

    def pad_wanted(self, st: Building, holder: Unit) -> bool:
        """Is another unit waiting for ``st``'s pad that ``holder`` occupies?"""
        for e in self.entities.values():
            if (e.kind == "unit" and e is not holder and e.alive and e.order == "repair"
                    and e.repair_id == st.id and e.repair_state == "waiting"):
                return True
        return False

    # bulldozer: repair own buildings ---------------------------------------------
    def building_repairable(self, b: Optional[Entity], dozer: Optional[Unit] = None) -> bool:
        """Is ``b`` a completed building ``dozer`` (an own bulldozer) may repair?"""
        if b is None or not b.alive or b.kind != "building" or not b.complete:
            return False
        if dozer is None:
            return True
        return dozer.owner == b.owner and dozer.can_fix_buildings

    def building_repair_rate(self, b: Building, dozer: Unit) -> float:
        """Hp / s one bulldozer restores on ``b`` (bigger buildings go faster)."""
        return dozer.fix_rate * max(1.0, math.sqrt(b.w * b.h) / 2.0)

    @staticmethod
    def building_repair_cost(b: Building) -> float:
        """Oil per repaired hp: a full repair costs ``BUILDING_REPAIR_COST`` of
        the building's price (``BuildingDef.value``)."""
        return b.defn.value * data.BUILDING_REPAIR_COST / max(1.0, b.max_hp)

    def repair_building_step(self, b: Building, dozer: Unit, dt: float) -> bool:
        """``dozer`` repairs ``b`` for ``dt`` s, paying oil.  False: no oil left."""
        p = self.players[b.owner]
        gain = min(self.building_repair_rate(b, dozer) * dt, b.max_hp - b.hp)
        if gain <= 0.0:
            return True
        per_hp = self.building_repair_cost(b)
        cost = gain * per_hp
        if cost > p.oil:
            if p.oil <= 1e-9:
                return False
            gain = p.oil / per_hp if per_hp > 0 else gain
            cost = p.oil
        p.oil -= cost
        b.hp = min(b.max_hp, b.hp + gain)
        dozer.last_fire = self.time
        if b.hp >= b.max_hp - 1e-6:
            b.hp = b.max_hp
            self.emit("building_repaired", pid=b.owner, id=b.id, role=b.role, x=b.x, y=b.y)
        return True

    def cmd_repair_building(self, dozer_ids, bid) -> int:
        """Bulldozers drive next to an own damaged building and repair it.
        Returns the number of bulldozers sent."""
        b = self.get(bid)
        if not self.building_repairable(b) or b.hp >= b.max_hp - 1e-6:
            return 0
        n = 0
        for u in self._units(dozer_ids):
            if not self.building_repairable(b, u):
                continue
            u.clear_orders(self)
            u.order = "repair_building"
            u.fix_id = b.id
            u.fix_state = "to_site"
            u.tries = 0
            n += 1
        return n

    # concrete walls -----------------------------------------------------------
    @staticmethod
    def wall_line(tx0: int, ty0: int, tx1: int, ty1: int,
                  max_len: int = data.WALL_MAX_SEGMENTS) -> List[Tuple[int, int]]:
        """Tiles of a straight wall dragged from (tx0, ty0) toward (tx1, ty1).

        The direction snaps to the nearest of the 8 directions (horizontal,
        vertical, 45 degrees); the length is the drag projected onto it, at
        most ``max_len`` segments.
        """
        dx, dy = int(tx1) - int(tx0), int(ty1) - int(ty0)
        if dx == 0 and dy == 0:
            return [(int(tx0), int(ty0))]
        k = int(round(math.atan2(dy, dx) / (math.pi / 4))) % 8
        ux, uy = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))[k]
        n = int(round((dx * ux + dy * uy) / float(ux * ux + uy * uy)))
        n = max(0, min(max_len - 1, n))
        return [(int(tx0) + ux * i, int(ty0) + uy * i) for i in range(n + 1)]

    def wall_plan(self, pid: int, cells, builder: Optional[Unit] = None,
                  role: Optional[str] = None) -> List[Tuple[int, int, str]]:
        """Placement ghost of a wall line: ``(tx, ty, problem)`` per segment
        (``problem`` "" = valid); duplicates dropped, at most WALL_MAX_SEGMENTS.
        ``role``: the wall role (default: the concrete wall; the support ship's
        Concrete Sea Wall, section 69)."""
        role = role or data.WALL_ROLE
        out = []
        seen = set()
        for tx, ty in list(cells):
            tx, ty = int(tx), int(ty)
            if (tx, ty) in seen:
                continue
            seen.add((tx, ty))
            if len(out) >= data.WALL_MAX_SEGMENTS:
                break
            out.append((tx, ty, self.placement_problem(pid, role, tx, ty, builder)))
        return out

    def cmd_build_wall(self, dozer_ids, cells, queue: bool = False,
                       role: Optional[str] = None) -> int:
        """Place a line of wall segments (paid each) for the bulldozers to build.

        Invalid segments are skipped; placement stops when the oil runs out.
        The bulldozers then build the segments one after another (a group
        spreads over the line).  ``queue`` (Ctrl + drag): bulldozers that are
        constructing append the line to their build queue instead.  Returns
        the number of segments placed.  ``role``: the wall role (default: the
        concrete wall for bulldozers; support ships with their crane up build
        the Concrete Sea Wall, section 69).
        """
        builders = [u for u in self._units(dozer_ids) if u.builds]
        if role is None:
            role = (data.SEA_WALL_ROLE if builders and all(u.defn.naval for u in builders)
                    else data.WALL_ROLE)
        sea = data.building_def(builders[0].faction, role).water_mode == "sea" \
            if builders else False
        dozers = [u for u in builders if bool(u.defn.naval) == sea]
        if not dozers:
            return 0
        pid = dozers[0].owner
        dozers = [u for u in dozers if u.owner == pid]
        ok, reason = self.can_build_role(pid, role)
        if not ok:
            self.emit("cannot_build", pid=pid, reason=reason)
            return 0
        p = self.players[pid]
        cost = data.building_def(p.faction, role).cost
        placed: List[Building] = []
        problem = ""
        short = False
        for tx, ty, prob in self.wall_plan(pid, cells, dozers[0], role):
            if prob:
                problem = problem or prob
                continue
            # an earlier segment of this line may have changed the situation
            prob = self.placement_problem(pid, role, tx, ty, dozers[0])
            if prob:
                problem = problem or prob
                continue
            if p.oil < cost:
                short = True
                break
            p.oil -= cost
            b = self.spawn_building(pid, role, tx, ty, complete=False)
            b.paid = float(cost)
            placed.append(b)
        if short:
            self.emit("insufficient_oil", pid=pid)
        if not placed:
            if problem and not short:
                self.emit("cannot_build", pid=pid, reason=problem)
            return 0
        ids = [b.id for b in placed]
        n = len(dozers)
        queued = False
        for k, u in enumerate(dozers):
            start = (k * len(ids)) // n
            if queue and self._building_now(u):
                u.build_queue.extend(ids[start:] + ids[:start])
                queued = True
                continue
            u.clear_orders(self)
            u.order = "build"
            u.build_id = ids[start]
            u.build_queue = ids[start + 1:] + ids[:start]
            u.tries = 0
        self.emit("wall_placed", pid=pid, ids=list(ids), count=len(ids),
                  cost=cost * len(ids), queued=queued)
        return len(ids)

    def wall_links(self, b: Building) -> List[Tuple[int, int]]:
        """Offsets (dx, dy) of the 8 neighbour tiles holding a wall segment of the
        same owner (finished or not) - the GFX joins the segments there."""
        out = []
        if not b.defn.wall:
            return out
        W = self.map.width
        # (a real wall does not lean on blueprints: enemies would see it)
        grid = self.layout_grid(b.owner) if b.plan else self.building_grid
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                x, y = b.tx + dx, b.ty + dy
                if not self.map.in_bounds(x, y):
                    continue
                o = self.entities.get(grid[y * W + x])
                if o is not None and o.owner == b.owner and o.defn.wall:
                    out.append((dx, dy))
        return out

    def sites_in_work(self, dozer: Unit) -> set:
        """Ids of the sites other bulldozers of ``dozer``'s owner work on."""
        return {e.build_id for e in self.entities.values()
                if e.kind == "unit" and e is not dozer and e.owner == dozer.owner
                and e.order == "build" and e.build_id is not None}

    def _repath_through(self, tiles: set, skip_goals_inside: bool = False) -> None:
        """Ground units whose path crosses newly blocked ``tiles`` re-path
        (same order and goal).  ``skip_goals_inside``: units whose goal lies
        on one of the tiles keep their path (a new fire on their way there)."""
        if not tiles:
            return
        step = TILE * 0.5
        for e in self.entities.values():
            if (e.kind != "unit" or not e.alive or e.is_air or e.goal is None
                    or e.path_pending or not e.path):
                continue
            if skip_goals_inside and (int(e.goal[0] // TILE), int(e.goal[1] // TILE)) in tiles:
                continue
            px, py = e.x, e.y
            hit = False
            for wx, wy in e.path:
                n = max(1, int(math.hypot(wx - px, wy - py) / step))
                for i in range(n + 1):
                    f = i / n
                    if (int((px + (wx - px) * f) // TILE),
                            int((py + (wy - py) * f) // TILE)) in tiles:
                        hit = True
                        break
                if hit:
                    break
                px, py = wx, wy
            if hit:
                e.set_goal(self, *e.goal)


    # -- content update: abilities (ARCHITECTURE.md section 9) ---------------
    def cmd_salvo(self, ids, x: float, y: float) -> int:
        """Rocket trucks fire their salvo at the ground area around (x, y).

        Trucks out of range drive into range first.  Trucks whose salvo is
        still reloading ignore the order.  Returns the number of trucks ordered.
        """
        x, y = self.clamp_point(x, y)
        n = 0
        for u in self._units(ids):
            if not u.salvo_ready:
                continue
            u.clear_orders(self)
            u.order = "salvo"
            u.salvo_target = (x, y)
            u.salvo_left = u.defn.salvo.count
            u.salvo_t = 0.0
            u.tries = 0
            n += 1
        return n

    def can_salvo(self, eid) -> Tuple[bool, str]:
        """Can unit ``eid`` fire its salvo now? (ready, reason)."""
        u = self.get(eid)
        if u is None or u.kind != "unit" or u.defn.salvo is None:
            return False, "No salvo"
        if u.salvo_cooldown > 0.0:
            return False, f"Reloading {int(math.ceil(u.salvo_cooldown))} s"
        if u.order == "salvo":
            return False, "Salvo in progress"
        return True, ""

    def cmd_set_heli_mode(self, ids, mode: str) -> int:
        """Switch heavy helicopters between ``"transport"`` and ``"bomber"``.

        Only on an own heliport (section 10.1): landed on its pad, or
        hovering idle next to a pad that is free (``PAD_SWITCH_TILES``; it
        then lands there - section 13, H1).  Loaded bombs never block the
        switch: they are unloaded on the pad when switching to transport;
        switching to bomber loads them there (``BombDef.reload`` s).  A
        helicopter with a vehicle or passengers on board stays in transport
        mode.  The helicopter stays landed (order ``"land"``).  Returns the
        number of helicopters switched.
        """
        if mode not in ("transport", "bomber"):
            return 0
        n = 0
        units = self._units(ids)
        units = [u for u in units if u.landed] + self._airworthy(
            [u for u in units if not u.landed])     # (section 27)
        for u in units:
            ok, _reason = self.can_set_heli_mode(u.id, mode)
            if not ok or u.heli_mode == mode:
                continue
            if not u.landed:
                # hovering beside a free pad: land on it (reloads there)
                self.cmd_land([u.id], self._switch_pad(u).id)
            u.heli_mode = mode
            u.bombs = 0                 # unloaded on the pad (transport) / reloaded there
            u.order = "land"            # stays on the pad
            u.rearm_return = None
            if mode == "bomber" and u.landed:
                u.rearm_state = "reloading"
                u.reload = 0.0
            self.emit("heli_mode", pid=u.owner, id=u.id, mode=mode)
            n += 1
        return n

    def can_set_shell(self, uid, shell: str) -> Tuple[bool, str]:
        """May Artillery ``uid`` switch to shell type ``shell`` ("blast" | "long")?"""
        u = self.get(uid)
        if u is None or u.kind != "unit" or not u.defn.shells:
            return False, "Not an Artillery"
        if shell not in ("blast", "long"):
            return False, "Unknown shell type"
        if not self.ability_unlocked(u.owner, u.role, "shells"):
            fac = self.players[u.owner].faction
            if not data.upgrade_available(fac, "advanced_shells"):
                return False, "Not available to the Rust Raiders"
            return False, f"Research {data.upgrade_def(fac, 'advanced_shells').name} first"
        return True, ""

    def cmd_set_shell(self, ids, shell: str) -> int:
        """SHELL: switch the Artillery of ``ids`` between blast shells (+15 % blast damage) and
        long-range shells (+50 % range, -15 % damage, no blast, 3x the mark reach, more
        precise at a mark) - section 35, needs Advanced Artillery Shells.  Takes effect with
        the next shot; an artillery that can no longer reach its mark stops bombarding.
        Returns the number switched (event ``shell_mode``)."""
        n = 0
        for u in self._units(ids):
            ok, _reason = self.can_set_shell(u.id, shell)
            if not ok or u.shell == shell:
                continue
            u.shell = shell
            u.target_id = None
            self.emit("shell_mode", pid=u.owner, id=u.id, shell=shell)
            n += 1
        return n

    def cmd_td_mode(self, ids, on: bool) -> int:
        """Switch Hawks / Vulture Copters between the chin gun and the tank
        destroyer rockets (section 32).  Needs the heliport upgrade and an
        own heliport pad (landed, or hovering next to a free pad, like the
        heavy helicopter's mode switch); the helicopter lands there and
        reloads.  Returns the number of helicopters switched."""
        n = 0
        units = self._units(ids)
        units = [u for u in units if u.landed] + self._airworthy(
            [u for u in units if not u.landed])
        for u in units:
            ok, _reason = self.can_td_mode(u.id, on)
            if not ok or u.td == on:
                continue
            if not u.landed:
                self.cmd_land([u.id], self._switch_pad(u).id)
            u.apply_td(on)
            u.ammo = 0                  # the racks / the belt are loaded on the pad
            u.missiles = 0              # (the air-to-air missiles make room, section 89)
            u.scanners = 0              # the scanner box stays behind
            u.scanner_target = None
            u.order = "land"
            u.rearm_return = None
            u.target_id = None
            if u.landed:
                u.rearm_state = "reloading"
                u.reload = 0.0
            self.emit("td_mode", pid=u.owner, id=u.id, on=on)
            n += 1
        return n

    def can_td_mode(self, eid, on: bool) -> Tuple[bool, str]:
        """May Hawk ``eid`` switch tank destroyer mode on / off now?"""
        u = self.get(eid)
        if u is None or u.kind != "unit" or u.role != "light_heli":
            return False, "Not a Hawk"
        if on and not data.upgrade_available(self.players[u.owner].faction, "tank_destroyer"):
            return False, "Not available to the Rust Raiders"
        if on and not self.ability_unlocked(u.owner, u.role, "td"):
            up = data.upgrade_def(self.players[u.owner].faction, "tank_destroyer")
            return False, f"Research {up.name} at the heliport first"
        if u.storm_grounded and not u.landed:
            return False, "Sandstorm - only on a heliport pad"
        if u.td == on:
            return True, ""
        if u.landed and self.rearm_pad_usable(self.get(u.dock_id), u.owner):
            return True, ""
        if self._switch_pad(u) is not None:
            return True, ""
        pad = data.building_def(self.players[u.owner].faction, "heliport").name
        return False, f"Land on a {pad} to switch mode"

    def can_set_heli_mode(self, eid, mode: str) -> Tuple[bool, str]:
        """May heavy helicopter ``eid`` switch to ``mode`` now? (ok, reason)."""
        u = self.get(eid)
        if u is None or u.kind != "unit" or not (u.defn.can_transport and u.defn.can_bomb):
            return False, "Not a heavy helicopter"
        if mode not in ("transport", "bomber"):
            return False, "Unknown mode"
        if u.storm_grounded and not u.landed:
            return False, "Sandstorm - only on a heliport pad"
        if mode == "bomber" and u.carried is not None:
            return False, "Unload the vehicle first"
        if mode == "bomber" and u.passengers:
            return False, "Unload the passengers first"
        if u.heli_mode == mode:
            return True, ""
        if u.landed and self.rearm_pad_usable(self.get(u.dock_id), u.owner):
            return True, ""
        if self._switch_pad(u) is not None:
            return True, ""
        pad = data.building_def(self.players[u.owner].faction, "heliport").name
        return False, f"Land on a {pad} to switch mode"

    def _switch_pad(self, u: Unit) -> Optional[Building]:
        """Own usable heliport whose pad ``u`` hovers next to (within
        ``PAD_SWITCH_TILES``, idle or holding there) with its landing slot
        free (or held by ``u``): the mode may be switched there."""
        if u.order not in ("idle", "land", "rearm") or u.has_cargo or u.landed:
            return None
        if u.order != "idle" and u.rearm_state not in ("waiting", "to_pad", "no_pad", ""):
            return None
        reach = PAD_SWITCH_TILES * TILE
        taken = None
        for b in self.entities.values():
            if (b.kind != "building" or b.owner != u.owner
                    or not self.rearm_pad_usable(b, u.owner)):
                continue
            if not self.dock_free(b, u):
                continue
            px, py = b.pad_point()
            if math.hypot(px - u.x, py - u.y) <= reach:
                if self.pad_open(b, u):
                    return b
                taken = taken or b      # (another helicopter is about to land there)
        return taken

    def cmd_bomb(self, ids, x: float, y: float, target_id: Optional[int] = None) -> int:
        """Bomb run of heavy helicopters (bomber mode, loaded) on a target / spot.

        Each helicopter flies over the target and drops its bombs in a line
        along its flight path, then returns to the nearest heliport to reload.
        Empty bombers are sent to rearm instead.  Returns the number of runs.
        """
        t = self.get(target_id)
        if t is not None:
            x, y = t.x, t.y
        x, y = self.clamp_point(x, y)
        n = 0
        for u in self._airworthy(self._units(ids)):
            d = u.defn
            if d.bomb_load is None or u.heli_mode != "bomber" or u.has_cargo:
                continue
            if t is not None and (self.allied(t.owner, u.owner) or t.air_layer):
                continue
            if u.bombs <= 0:
                if u.order != "rearm" and not self.start_rearm(u):
                    self.hold_no_pad(u, None, notify=True)
                continue
            origin = (u.x, u.y)
            u.clear_orders(self)
            u.order = "bomb"
            u.bomb_origin = origin
            u.bomb_target = (x, y)
            u.bomb_target_id = t.id if t is not None else None
            u.bomb_phase = "approach"
            dx, dy = x - u.x, y - u.y
            u.bomb_dir = math.atan2(dy, dx) if math.hypot(dx, dy) > 1.0 else u.angle
            n += 1
        return n

    def cmd_rearm(self, ids, back: bool = False) -> None:
        """Send helicopters with something to reload (bombs, ammunition, the
        scanner box) to the best own heliport; they lift off when done.

        ``back`` (the RELOAD button): they fly back to where they were when
        ordered; without it they leave the pad and stay beside it."""
        guns, ids = self.split_gunships(ids)
        for g in guns:                  # section 71: to the airfield (``back``: and out again)
            if not gunship.cmd_land(self, g, back=back):
                self.emit("cannot_move", pid=g.owner, id=g.id, ids=[g.id],
                          reason="No airfield to land on")
        self.cmd_mine_reload([u.id for u in self._units(ids) if u.lays_mines])
        for u in self._airworthy([u for u in self._units(ids) if not u.landed and u.is_air]):
            if u.landed or u.order == "rearm" or u.has_cargo or not u.needs_rearm(self):
                continue
            here = (u.x, u.y) if back else None
            if not self.start_rearm(u, here):
                self.hold_no_pad(u, None, notify=True)
                u.rearm_return = here

    def auto_rearm(self, u: Unit) -> None:
        """A helicopter ran out of ammunition: rearm, then fly back here."""
        back = (u.x, u.y)
        if self.start_rearm(u, back):
            return
        self.hold_no_pad(u, None)
        u.rearm_return = back

    def cmd_land(self, ids, pad_id: Optional[int] = None) -> int:
        """Helicopters fly to a heliport (``pad_id`` or the best one), queue
        for its landing slot, land, reload and stay landed (order ``"land"``)
        until ordered away or another helicopter waits for the pad.  A pad
        takes the nearest helicopter; the others spread over the free pads
        around it (section 85) and only queue when none is left.

        Helicopters already landed just stay.  Returns the number ordered.
        """
        pad = self.get(pad_id) if pad_id is not None else None
        n = 0
        guns, ids = self.split_gunships(ids)
        for g in guns:                  # section 71: back to the airfield and stay
            if gunship.cmd_land(self, g, back=False):
                n += 1
            else:
                self.emit("cannot_move", pid=g.owner, id=g.id, ids=[g.id],
                          reason="No airfield to land on")
        units = self._units(ids)
        # section 27: in a sandstorm only helicopters already on a pad may
        # take the order (they stay there)
        units = [u for u in units if u.landed] + self._airworthy(
            [u for u in units if not u.landed])
        if pad is not None:
            units.sort(key=lambda u: (not u.landed, math.hypot(u.x - pad.x, u.y - pad.y), u.id))
        for u in units:
            if "land" not in u.defn.abilities or not u.is_air:
                continue
            if pad is not None and not self.rearm_pad_usable(pad, u.owner):
                continue
            n += 1
            if u.landed and (pad is None or u.dock_id == pad.id):
                u.order = "land"
                u.rearm_return = None
                continue
            if pad is None:
                target = self.nearest_rearm_pad(u.owner, u.x, u.y, u)
            elif self.pad_open(pad, u):
                target = pad
            elif u.landed and self.rearm_pad_usable(self.get(u.dock_id), u.owner):
                u.order = "land"        # that one is taken: it stays on its own pad
                u.rearm_return = None
                continue
            else:
                target = self.free_pad_near(pad, u, pad.x, pad.y) or pad
            u.clear_orders(self)
            u.order = "land"
            if target is None:
                u.rearm_state = "no_pad"
                u.wait_t = 1.0
                self.emit("no_rearm_pad", pid=u.owner, id=u.id, x=u.x, y=u.y)
                continue
            u.rearm_id = target.id
            u.rearm_state = "to_pad"
        return n

    def cmd_land_at(self, ids, x: float, y: float) -> int:
        """LAND on open ground (section 36): helicopters fly to the free ground
        spot nearest (x, y), set down there and stay (a ground target) until
        ordered away.  They do not reload there (that needs a heliport pad),
        but a helicopter already down when a sandstorm hits is left alone: no
        forced-landing roll.  A transport carrying cargo unloads instead.
        Returns the number ordered; ``cannot_move`` explains a refusal."""
        guns, ids = self.split_gunships(ids)
        n = 0
        for g in guns:                  # section 97: a plane needs a free strip
            why = gunship.cmd_land_at(self, g, x, y)
            if why:
                self.emit("cannot_move", pid=g.owner, id=g.id, ids=[g.id], reason=why)
            else:
                n += 1
        fliers = [u for u in self._units(ids) if u.defn.flying and "land" in u.defn.abilities
                  and u.carried_by is None and not u.has_cargo]
        units = self._airworthy(fliers)             # (section 27)
        if not units:
            return n
        taken = [e.land_pos for e in self.entities.values()
                 if e.kind == "unit" and e.alive and e.order == "land"
                 and e.rearm_state == "field" and e.land_pos is not None
                 and e.id not in {u.id for u in units}]
        taken += [(px, py) for px, py, _r in self._grounded_aircraft(None)]
        no_room = []
        for u in sorted(units, key=lambda e: e.id):
            spot = self._storm_landing_spot(u, taken, at=(x, y))
            if spot is None:
                no_room.append(u)
                continue
            u.clear_orders(self)
            u.order = "land"
            u.rearm_state = "field"
            u.land_pos = (float(spot[0]), float(spot[1]))
            u.field_landed = False
            u.stop_moving()
            taken.append(u.land_pos)
            n += 1
        if no_room:
            self.emit("cannot_move", pid=no_room[0].owner, id=no_room[0].id,
                      ids=[u.id for u in no_room], reason="No room to land there")
        return n

    def hold_no_pad(self, u: Unit, home: Optional[Tuple[float, float]] = None,
                    notify: bool = False) -> None:
        """A bomber with no heliport to reload at: order ``rearm`` in the
        ``"no_pad"`` state (it keeps looking for a pad every second).

        With ``home`` it first flies back there (after a bomb run: away from
        the target's defences); ``notify`` emits ``no_rearm_pad``.
        """
        u.clear_orders(self)
        u.order = "rearm"
        u.rearm_state = "no_pad"
        u.wait_t = 1.0
        if (home is not None and math.hypot(home[0] - u.x, home[1] - u.y) > TILE
                and not u.storm_grounded):
            u.set_goal(self, *home)
        if notify:
            self.emit("no_rearm_pad", pid=u.owner, id=u.id, x=u.x, y=u.y)

    def base_point(self, pid: int, x: float, y: float) -> Optional[Tuple[float, float]]:
        """Centre of ``pid``'s main building nearest to (x, y), else of the
        nearest own building (None without buildings)."""
        best = None
        bestd = 1e18
        for e in self.entities.values():
            if e.kind != "building" or e.owner != pid or not e.alive:
                continue
            d = math.hypot(e.x - x, e.y - y) + (0.0 if e.role == "main_building" else 1e7)
            if d < bestd:
                best, bestd = (e.x, e.y + e.h * TILE * 0.5 + TILE), d
        return best

    def fit_bomb_line(self, x: float, y: float, ang: float, half: float,
                      extra: float) -> Tuple[float, float]:
        """Slide a bomb line along its direction until it fits on the map.

        The line runs from ``half`` px before (x, y) to ``half + extra`` px
        beyond it (the overshoot) along ``ang``.  Returns the (possibly
        shifted) line centre; unchanged when it already fits.
        """
        m = TILE * 0.5
        dx, dy = math.cos(ang), math.sin(ang)
        lo_t, hi_t = -1e18, 1e18
        for c, d, size in ((x, dx, self.map.width * TILE), (y, dy, self.map.height * TILE)):
            if abs(d) < 1e-6:
                continue
            for k in (half + extra, -half):
                # m <= c + d * (t + k) <= size - m
                a = (m - c) / d - k
                b = (size - m - c) / d - k
                if a > b:
                    a, b = b, a
                lo_t, hi_t = max(lo_t, a), min(hi_t, b)
        if lo_t > hi_t:
            return x, y
        t = min(max(0.0, lo_t), hi_t)
        return x + dx * t, y + dy * t
    def cmd_pickup(self, heli_ids, vehicle_id: int) -> bool:
        """The nearest free transport helicopter flies to an own vehicle,
        lands next to it and lifts it (see :meth:`cmd_load`).

        The vehicle stops and waits.  Other helicopters of ``heli_ids`` are
        not affected.  Returns True if a helicopter was assigned.
        """
        return self.cmd_load(heli_ids, [vehicle_id]) > 0

    def can_lift(self, heli: Optional[Unit], v: Optional[Entity]) -> bool:
        """Can ``heli`` (transport mode, empty) pick up vehicle ``v``?"""
        return (heli is not None and v is not None and heli.alive and v.alive
                and heli.kind == "unit" and heli.defn.can_transport
                and heli.heli_mode == "transport" and not heli.has_cargo
                and v.kind == "unit" and v is not heli and v.owner == heli.owner
                and v.defn.carryable and not v.is_air and v.carried_by is None
                and not v.immobile)

    def can_load(self, heli: Optional[Unit], e: Optional[Entity]) -> bool:
        """Can transport ``heli`` take ``e`` on board now: an own vehicle
        (:meth:`can_lift`) or own infantry while it has room (no vehicle on
        the sling, fewer than ``troop_capacity`` passengers; section 13)?"""
        if e is None or e.kind != "unit" or heli is None:
            return False
        if heli.kind == "unit" and heli.defn.boat_transport:
            return self.boat_can_load(heli, e)
        if not e.is_infantry:
            return self.can_lift(heli, e)
        if e.defn.fortify_seat and (e.fortify_state or e.passengers):
            return False        # a mortar team that is set up (or holds a rider) cannot get in
        if heli.defn.fortify_seat and (heli.fortify_state != "fortified"
                                       or e.defn.fortify_seat or e.passengers):
            return False        # section 76: the seat of a Mortar Team: fortified, one soldier
        return (heli.alive and e.alive and self.troop_carrier(heli)
                and heli.cargo_room >= heli.slot_of(e)
                and e.owner == heli.owner and e.carried_by is None and e is not heli
                and not e.defn.is_object)

    def boat_can_load(self, boat: Unit, e: Optional[Entity]) -> bool:
        """Can transport boat ``boat`` take own ground unit ``e`` on board now
        (section 52)?  Infantry while a slot is free; a ground vehicle
        (``defn.carryable``, not a ship, not fortified) while
        ``vehicle_room`` > 0 - a vehicle keeps its own passengers."""
        if (e is None or e.kind != "unit" or not boat.alive or not e.alive
                or e is boat or e.owner != boat.owner or e.carried_by is not None
                or e.defn.is_object or e.defn.flying or e.is_air or e.defn.naval):
            return False
        if e.is_infantry:
            return boat.cargo_room >= boat.slot_of(e)
        return (e.defn.carryable and not e.immobile and e.carried is None
                and boat.vehicle_room > 0)

    @staticmethod
    def troop_carrier(u: Optional[Entity]) -> bool:
        """Can ``u`` take infantry on board at all now (section 15): an Atlas
        in transport mode (lands to load) or a ground troop carrier (the
        Patrol Jeep: ``UnitDef.ground_transport``, infantry only)?"""
        if u is None or u.kind != "unit" or u.defn.troop_capacity <= 0:
            return False
        if u.defn.flying:
            return u.defn.can_transport and u.heli_mode == "transport"
        return True

    @staticmethod
    def _loader(u: Unit) -> bool:
        """``u`` takes cargo orders (cmd_load): a transport-mode Atlas or a
        ground troop carrier."""
        d = u.defn
        return ((d.can_transport and u.heli_mode == "transport")
                or (d.ground_transport and not d.fortify_seat))

    def landing_spot(self, x: float, y: float, heli: Unit) -> Optional[Tuple[float, float]]:
        """Clear spot at / near (x, y) for transport ``heli`` to land on
        (passable ground - no water, no building - free of ground units), or
        None within ``UNLOAD_SEARCH_TILES``."""
        if heli.carried is not None:
            return self.drop_spot(x, y, heli.carried)
        return self.drop_spot(x, y, heli)

    def _order_load(self, heli: Unit, cargo: List[Unit]) -> bool:
        berth = None
        if heli.defn.boat_transport:
            # section 52: the boat sails to the shore nearest the units
            cx = sum(e.x for e in cargo) / len(cargo)
            cy = sum(e.y for e in cargo) / len(cargo)
            berth = self.boat_berth(heli, cx, cy, data.BOAT_PICKUP_SEARCH,
                                    ground_from=cargo)
            if berth is None:
                self.emit("cannot_move", pid=heli.owner, id=heli.id,
                          ids=[heli.id] + [e.id for e in cargo],
                          reason="No shore the boat can reach")
                return False
        heli.clear_orders(self)
        heli.order = "pickup"
        heli.load_ids = [e.id for e in cargo]
        heli.carry_target_id = cargo[0].id if not cargo[0].is_infantry else None
        # a ground carrier (Patrol Jeep) just stands still and waits
        heli.carry_state = "to_unit" if heli.defn.flying else "loading"
        heli.land_pos = None
        if berth is not None:
            heli.carry_target_id = None
            heli.carry_state = "to_unit"
            heli.land_pos, heli.shore_pos = berth
            heli.tries = 0
        for e in cargo:
            if e.is_infantry or berth is not None:
                e.clear_orders(self)
                e.order = "board"
                e.board_id = heli.id
            elif e.order != "idle" or e.moving:
                e.clear_orders(self)
        return True

    def _boat_take(self, boat: Unit, units: List[Unit], pending: Optional[List[Unit]] = None
                   ) -> List[Unit]:
        """The units of ``units`` that fit on transport boat ``boat`` besides
        those already on board and ``pending`` (nearest to the boat first;
        section 52: 1 slot per infantry, ``BOAT_VEHICLE_SLOTS`` and one of
        ``vehicle_capacity`` per vehicle)."""
        pending = pending or []
        room = boat.cargo_room - sum(boat.slot_of(e) for e in pending)
        vroom = boat.defn.vehicle_capacity - boat.cargo_vehicles - sum(
            1 for e in pending if not e.is_infantry)
        out = []
        for e in sorted(units, key=lambda e: math.hypot(e.x - boat.x, e.y - boat.y)):
            if e in pending or not self.boat_can_load(boat, e):
                continue
            need = boat.slot_of(e)
            if need > room or (not e.is_infantry and vroom <= 0):
                continue
            out.append(e)
            room -= need
            if not e.is_infantry:
                vroom -= 1
        return out

    def cmd_load(self, heli_ids, target_ids) -> int:
        """Transport helicopters of ``heli_ids`` pick up the own units of
        ``target_ids`` (section 13): each vehicle is lifted by the nearest
        empty helicopter; the infantry fill the others (``troop_capacity``
        each, nearest first).  A helicopter flies to the cargo, lands on a
        clear spot next to it (order ``"pickup"``: ``carry_state``
        ``"to_unit"`` -> ``"landing"`` -> ``"loading"``), the vehicle is
        lifted / the infantry walk over and board (order ``"board"``), then
        it takes off.  Returns the number of helicopters ordered."""
        helis = self._airworthy([u for u in self._units(heli_ids) if self._loader(u)])
        cargo = [e for e in self._units(target_ids) if e not in helis]
        n = 0
        # transport boats (section 52) take vehicles and infantry alike
        boats = [h for h in helis if h.defn.boat_transport]
        helis = [h for h in helis if h not in boats]
        while cargo and boats:
            cx = sum(e.x for e in cargo) / len(cargo)
            cy = sum(e.y for e in cargo) / len(cargo)
            b = min(boats, key=lambda u: math.hypot(u.x - cx, u.y - cy))
            boats.remove(b)
            take = self._boat_take(b, cargo)
            if take and self._order_load(b, take):
                cargo = [e for e in cargo if e not in take]
                n += 1
        used = set()
        for v in [e for e in cargo if not e.is_infantry]:
            best = None
            bestd = 1e18
            for h in helis:
                if h.id in used or not self.can_lift(h, v):
                    continue
                d = math.hypot(h.x - v.x, h.y - v.y)
                if d < bestd:
                    best, bestd = h, d
            if best is not None and self._order_load(best, [v]):
                used.add(best.id)
                n += 1
        inf = [e for e in cargo if e.is_infantry]
        free = [h for h in helis if h.id not in used and h.carried is None]
        while inf and free:
            cx = sum(e.x for e in inf) / len(inf)
            cy = sum(e.y for e in inf) / len(inf)
            h = min(free, key=lambda u: math.hypot(u.x - cx, u.y - cy))
            free.remove(h)
            take = [e for e in inf if self.can_load(h, e)]
            take.sort(key=lambda e: math.hypot(e.x - h.x, e.y - h.y))
            take = take[:h.cargo_room]
            if not take or not self._order_load(h, take):
                continue
            inf = [e for e in inf if e not in take]
            n += 1
        return n

    def cmd_board(self, inf_ids, heli_id: int) -> int:
        """Infantry of ``inf_ids`` board own transport ``heli_id`` (infantry
        selected + right-click on the transport): the helicopter lands next
        to them and they walk over (as :meth:`cmd_load`); a transport already
        landing for other infantry takes them along.  Only as many as it has
        room for; refused with a ``cannot_move`` notice when it cannot take
        any.  Returns the number of infantry ordered to board."""
        h = self.get(heli_id)
        if h is not None and h.kind == "unit" and h.defn.boat_transport:
            return self._board_boat(inf_ids, h)
        inf = [e for e in self._units(inf_ids) if e.is_infantry and e is not h]
        if not inf:
            return 0
        if (h is None or h.kind != "unit"
                or not (h.defn.can_transport or h.defn.ground_transport)
                or h.owner != inf[0].owner):
            return 0
        take = [e for e in inf if self.can_load(h, e)]
        if take and h.storm_grounded:
            self._airworthy([h])        # a grounded Atlas cannot land to load (section 27)
            return 0
        if not take:
            reason = ("Switch to transport mode" if h.defn.flying
                      and h.heli_mode != "transport" else "No room on board")
            if h.defn.fortify_seat and h.fortify_state != "fortified":
                reason = "Fortify the mortar team first"
            elif h.defn.fortify_seat and any(e.defn.fortify_seat for e in inf):
                reason = "A mortar team holds an ordinary soldier"
            self.emit("cannot_move", pid=inf[0].owner, id=h.id, ids=[e.id for e in inf],
                      reason=reason)
            return 0
        pending = []
        if h.order == "pickup" and h.carry_target_id is None:
            pending = [self.get(i) for i in h.load_ids]
            pending = [e for e in pending if e is not None and e.is_infantry
                       and e not in take]
        room = h.cargo_room - len(pending)
        take.sort(key=lambda e: math.hypot(e.x - h.x, e.y - h.y))
        fit, used = [], 0
        for e in take:                      # (a Mortar Team takes two seats, section 76)
            if used + h.slot_of(e) <= max(0, room):
                fit.append(e)
                used += h.slot_of(e)
        take = fit
        if not take:
            self.emit("cannot_move", pid=inf[0].owner, id=h.id, ids=[e.id for e in inf],
                      reason="No room on board")
            return 0
        if pending:
            h.load_ids = [e.id for e in pending + take]
            for e in take:
                e.clear_orders(self)
                e.order = "board"
                e.board_id = h.id
        elif not self._order_load(h, take):
            return 0
        return len(take)

    def _board_boat(self, ids, boat: Unit) -> int:
        """Ground units of ``ids`` board own transport boat ``boat`` (selected
        units + right-click on the boat, section 52): the boat sails to the
        shore nearest them (a pickup in progress takes them along) and they
        go there and get in.  Refused with ``cannot_move`` "No room on board"
        when none fits.  Returns the number of units ordered to board."""
        units = [e for e in self._units(ids) if e is not boat and e.owner == boat.owner
                 and not e.is_air and not e.defn.naval and not e.defn.is_object]
        if not units:
            return 0
        pending = []
        if boat.order == "pickup":
            pending = [self.get(i) for i in boat.load_ids]
            pending = [e for e in pending if e is not None and e not in units]
        take = self._boat_take(boat, units, pending)
        if not take:
            self.emit("cannot_move", pid=boat.owner, id=boat.id, ids=[e.id for e in units],
                      reason="No room on board")
            return 0
        if pending:
            boat.load_ids = [e.id for e in pending + take]
            for e in take:
                e.clear_orders(self)
                e.order = "board"
                e.board_id = boat.id
        elif not self._order_load(boat, take):
            return 0
        return len(take)

    def board(self, heli: Unit, inf: Unit) -> None:
        """Infantry ``inf`` gets into the landed transport ``heli``: it leaves
        the battlefield and rides in ``heli.passengers``."""
        inf.clear_orders(self)
        inf.release_dock(self)
        self.entities.pop(inf.id, None)
        self._buckets_dirty = True
        inf.carried_by = heli.id
        inf.x, inf.y = heli.x, heli.y
        heli.passengers.append(inf)
        if inf.id in heli.load_ids:
            heli.load_ids.remove(inf.id)
        boat = heli.defn.boat_transport
        self.emit("pickup", pid=heli.owner, id=heli.id, unit=inf.id, role=inf.role,
                  x=heli.x, y=heli.y, infantry=inf.is_infantry or not boat,
                  passengers=len(heli.passengers), ground=not heli.defn.flying,
                  boat=boat, vehicle=not inf.is_infantry)

    def unload_cargo(self, heli: Unit) -> bool:
        """The landed transport sets its vehicle down / lets its passengers
        out around it (``unload`` event).  True once nothing is left on
        board (passengers without a free spot stay inside)."""
        if heli.carried is not None:
            spot = self.drop_spot(heli.x, heli.y, heli.carried)
            if spot is None:
                return False
            self.set_down(heli, spot)
            return True
        out = list(heli.passengers)
        if self.outpost_deployed(heli):
            out = [p for p in out if p in self.outpost_extras(heli)]    # the snipers stay inside
        n = len(out)
        if not n:
            return not heli.passengers
        ring = heli.radius + 0.6 * TILE
        first = None
        # (plateaus, section 45: they step out on the transport's level)
        lv = self.level_px(heli.x, heli.y) if self.levels is not None else None
        for i, p in enumerate(out):
            ang = heli.angle + math.pi + (i - (n - 1) / 2.0) * (2.0 * math.pi / max(n, 6))
            spot = self.drop_spot(heli.x + math.cos(ang) * ring, heli.y + math.sin(ang) * ring,
                                  p, max_radius=3, avoid_decks=bool(heli.defn.flying),
                                  level=lv)
            if spot is None:
                continue
            heli.passengers.remove(p)
            self._place_passenger(p, spot, ang)
            first = first or p
        if first is not None:
            self.emit("unload", pid=heli.owner, id=heli.id, unit=first.id, role=first.role,
                      x=heli.x, y=heli.y, infantry=True, count=n - len(heli.passengers),
                      ground=not heli.defn.flying)
        return not heli.passengers

    def _place_passenger(self, p: Unit, spot: Tuple[float, float], ang: float) -> None:
        """Put passenger ``p`` back on the battlefield at ``spot`` (idle)."""
        p.carried_by = None
        p.x, p.y = float(spot[0]), float(spot[1])
        p.z = 0.0
        p.last_pos = (p.x, p.y)
        p.stop_moving()
        p.become_idle()
        p.chase_pos = None
        p.guard_pos = (p.x, p.y)
        p.angle = ang
        # research may have finished while it was on board (cached factors)
        self.apply_upgrades(p)
        self.entities[p.id] = p
        self._buckets_dirty = True

    def bail_spot(self, x: float, y: float, p: Unit,
                  max_radius: int = BAIL_SEARCH_TILES,
                  level: Optional[int] = None) -> Optional[Tuple[float, float]]:
        """Nearest free walkable point at / around (x, y) for passenger ``p``
        bailing out of a destroyed ground carrier: passable, not burning, no
        ground unit there (section 15).  Falls back to the nearest passable
        tile that is not burning, then to any passable tile; None only when
        there is no passable tile within ``max_radius``.  Plateaus (section
        33): tiles on ``level`` (default: the level of (x, y)) first, so
        nobody bails out at the foot of a cliff."""
        x, y = self.clamp_point(x, y)
        tx, ty = int(x // TILE), int(y // TILE)
        pf = self.pf
        crowded = burning = None        # fallbacks: occupied / burning walkable spots
        want = None
        if self.levels is not None:
            want = self.level_at(tx, ty) if level is None else level

        def ok(rx: int, ry: int, cx: float, cy: float) -> bool:
            nonlocal crowded, burning
            if not pf.passable(rx, ry):
                return False
            if want is not None and not self._on_level(rx, ry, want):
                return False
            if pf.burning(rx, ry) or self.is_burning(cx, cy):
                if burning is None:
                    burning = (cx, cy)
                return False
            if self._spot_free(cx, cy, p):
                return True
            if crowded is None:
                crowded = (cx, cy)
            return False

        while True:
            if ok(tx, ty, x, y):
                return (x, y)
            for r in range(1, max_radius + 1):
                ring = []
                for oy in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        if max(abs(ox), abs(oy)) != r:
                            continue
                        cx, cy = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                        ring.append(((cx - x) ** 2 + (cy - y) ** 2, tx + ox, ty + oy, cx, cy))
                ring.sort()
                for _d, rx, ry, cx, cy in ring:
                    if ok(rx, ry, cx, cy):
                        return (cx, cy)
            if want is None or crowded or burning:
                break
            want = None                 # nothing on that level: any level
        return crowded or burning

    def _bail_out(self, carrier: Unit, riders: List[Unit]) -> None:
        """The passengers of a destroyed ground carrier (Patrol Jeep) get out
        alive around the wreck, each losing ``BAIL_OUT_HP_LOSS`` of its
        current hp (at least 1 hp left); a wreck in fire / water puts them on
        the nearest free walkable tile (:meth:`bail_spot`).  Event ``unload``
        with ``bailout: True``."""
        n = len(riders)
        ring = carrier.radius + 0.6 * TILE
        out = []
        lv = self.level_px(carrier.x, carrier.y) if self.levels is not None else None
        for i, p in enumerate(riders):
            ang = carrier.angle + math.pi + (i - (n - 1) / 2.0) * (2.0 * math.pi / max(n, 6))
            spot = self.bail_spot(carrier.x + math.cos(ang) * ring,
                                  carrier.y + math.sin(ang) * ring, p, level=lv)
            if spot is None:
                spot = self.bail_spot(carrier.x, carrier.y, p, max_radius=12)
            if spot is None:
                spot = (carrier.x, carrier.y)     # nowhere at all: on the wreck
            p.hp = max(1.0, p.hp * (1.0 - data.BAIL_OUT_HP_LOSS))
            self._place_passenger(p, spot, ang)
            out.append(p)
        if out:
            self.emit("unload", pid=carrier.owner, id=carrier.id, unit=out[0].id,
                      role=out[0].role, x=carrier.x, y=carrier.y, infantry=True,
                      count=len(out), ground=True, bailout=True,
                      ids=[p.id for p in out])

    def cmd_unload(self, heli_ids, x: float, y: float) -> None:
        """Transports with cargo fly to (x, y), land on a clear spot there and
        set the vehicle down / let the passengers out, then take off (order
        ``"unload"``: ``carry_state`` ``"to_drop"`` -> ``"landing"`` ->
        ``"unloading"``).

        With no clear spot within ``UNLOAD_SEARCH_TILES`` of (x, y) the order
        is refused with an ``unload_failed`` event (the helicopter keeps its
        cargo and its current order).

        Section 27: a transport grounded by the sandstorm in the field lets
        its passengers out where it sits; other grounded ones refuse.
        """
        units = self._units(heli_ids)
        if self.storm_on:
            down = [u for u in units if u.storm_grounded and u.storm_down]
            for u in down:
                if u.passengers:
                    before = len(u.passengers)
                    self.unload_cargo(u)
                    if len(u.passengers) == before:
                        self.emit("unload_failed", pid=u.owner, id=u.id, x=u.x, y=u.y,
                                  reason=self.unload_fail_reason(u.x, u.y))
            units = self._airworthy([u for u in units if u not in down])
        for u in units:
            if u.deck is not None:
                self.corvette_unload(u, x, y)       # (section 69)
                continue
            if not u.has_cargo:
                continue
            if u.defn.boat_transport:
                # section 52: sail to the shore nearest (x, y) and put them ashore
                berth = self.boat_berth(u, x, y, data.BOAT_UNLOAD_SEARCH)
                if berth is None:
                    self.emit("unload_failed", pid=u.owner, id=u.id, x=x, y=y,
                              reason="No shore the boat can reach there")
                    continue
                u.clear_orders(self)
                u.order = "unload"
                u.unload_pos, u.shore_pos = berth
                u.land_pos = None
                u.carry_state = "to_drop"
                u.tries = 0
                continue
            if u.defn.ground_transport:
                # a Patrol Jeep lets its passengers out where it is (section 15)
                self.unload_here(u)
                continue
            spot = self.landing_spot(x, y, u)
            if spot is None:
                self.emit("unload_failed", pid=u.owner, id=u.id, x=x, y=y,
                          reason=self.unload_fail_reason(x, y))
                continue
            u.clear_orders(self)
            u.order = "unload"
            u.unload_pos = spot
            u.land_pos = spot
            u.carry_state = "to_drop"

    def cmd_paradrop(self, ids, x: float, y: float) -> int:
        """PARADROP (section 89): transport helicopters with infantry on board fly over
        (x, y) without landing; the soldiers jump along the flight path and float down
        (``CHUTE_TIME`` s), the helicopter returns to where it is now.  A vehicle on board
        cannot be dropped, it needs a landing (``cannot_move``).  Returns the number of
        helicopters ordered."""
        x, y = self.clamp_point(float(x), float(y))
        n = 0
        vehicle = []
        for u in self._airworthy([u for u in self._units(ids)
                                  if u.defn.flying and u.defn.can_transport]):
            if u.carried is not None:
                vehicle.append(u)
            if not u.passengers:
                continue
            origin = (u.x, u.y)
            a = math.atan2(y - u.y, x - u.x) if math.hypot(x - u.x, y - u.y) > 1.0 else u.angle
            k = ((n + 1) // 2) * (1 if n % 2 else -1) * 3.0 * TILE     # side by side
            u.clear_orders(self)
            u.order = "paradrop"
            u.unload_pos = self.clamp_point(x - math.sin(a) * k, y + math.cos(a) * k)
            u.bomb_origin = origin
            u.bomb_dir = a
            u.bomb_phase = "approach"
            n += 1
        if vehicle:
            self.emit("cannot_move", pid=vehicle[0].owner, id=vehicle[0].id,
                      ids=[u.id for u in vehicle],
                      reason="A vehicle cannot be dropped - UNLOAD lands the helicopter")
        return n

    def para_jump(self, heli: Unit, x: float, y: float) -> Optional[Unit]:
        """The next passenger jumps and floats down onto the free spot at (x, y); None
        when there is none (it stays on board)."""
        p = heli.passengers[0]
        spot = self.drop_spot(x, y, p, max_radius=3)
        if spot is None:
            return None
        heli.passengers.pop(0)
        self._place_passenger(p, spot, heli.angle)
        p.hidden = False
        p.chute_t = data.CHUTE_TIME
        p.z = float(data.HELI_ALTITUDE)
        self.emit("para_jump", pid=heli.owner, id=heli.id, unit=p.id, role=p.role,
                  x=heli.x, y=heli.y, z=heli.z)
        return p

    def unload_here(self, u: Unit) -> int:
        """Ground troop carrier ``u`` lets its passengers out around its
        current position at once (it keeps its order; a waiting pickup
        ends).  Nobody fits: ``unload_failed``.  Returns passengers out."""
        before = len(u.passengers)
        if not before:
            return 0
        if u.order == "pickup":
            u._take_off()
        if self.outpost_deployed(u) and not self.outpost_extras(u):
            self.emit("cannot_move", pid=u.owner, id=u.id, ids=[u.id],
                      reason="Fold up the outpost first - the snipers stay inside while it is deployed")
            return 0
        self.unload_cargo(u)
        n = before - len(u.passengers)
        if n == 0:
            self.emit("unload_failed", pid=u.owner, id=u.id, x=u.x, y=u.y,
                      reason=self.unload_fail_reason(u.x, u.y, avoid_decks=False))
        return n

    def cmd_unload_here(self, ids) -> int:
        """UNLOAD button: every carrier of ``ids`` with cargo unloads where it
        is (ground carriers at once; an Atlas lands right there, as
        ``cmd_unload(ids, u.x, u.y)``).  Returns the carriers ordered."""
        n = 0
        for u in self._units(ids):
            if u.deck is not None:
                n += 1 if self.corvette_unload(u) else 0     # (section 69)
                continue
            if not u.has_cargo:
                continue
            if u.defn.boat_transport:
                # section 52: only where the boat touches a shore
                shore = self.boat_shore(u)
                if shore is None:
                    self.emit("unload_failed", pid=u.owner, id=u.id, x=u.x, y=u.y,
                              reason="Move the boat to a shore")
                    continue
                if u.order == "pickup":
                    u._take_off()
                before = len(u.passengers)
                self.boat_unload(u, shore)
                if len(u.passengers) == before:
                    self.emit("unload_failed", pid=u.owner, id=u.id, x=u.x, y=u.y,
                              reason="no_room")
                n += 1
                continue
            self.cmd_unload([u.id], u.x, u.y)
            n += 1
        return n

    # -- transport boat (section 52) ------------------------------------------------
    def _shore_tile(self, tx: int, ty: int, gcomp: int = 0) -> bool:
        """Is tile (tx, ty) land a unit can be put on / gather on: passable
        ground (no building), not a bridge deck, in ground component
        ``gcomp`` when given?"""
        pf = self.pf
        if not pf.passable(tx, ty) or self.map.bridge_at(tx, ty) is not None:
            return False
        return not gcomp or pf.component(tx, ty) == gcomp

    def boat_berth(self, boat: Unit, x: float, y: float, max_tiles: int,
                   ground_from: Optional[List[Unit]] = None
                   ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Where transport boat ``boat`` loads / unloads for point (x, y):
        ``(berth, shore)`` - the open water tile (centre, px) in the boat's
        own water body next to land (8 neighbours) and that land tile's centre,
        the shore tile nearest (x, y) within ``max_tiles`` tiles; berths other
        ships sit on count 4 tiles further.  ``ground_from`` (units to pick
        up): only land the first of them that can walk there reaches.  None
        when there is no such shore."""
        npf, m = self.npf, self.map
        btx, bty = boat.tile()
        bcomp = npf.component(btx, bty)
        if not bcomp:
            near = npf.nearest_passable(btx, bty, max_radius=3)
            bcomp = npf.component(*near) if near is not None else 0
        gcomp = 0
        if ground_from:
            for e in ground_from:
                c = self.pf.component(int(e.x // TILE), int(e.y // TILE))
                if c:
                    gcomp = c
                    break
        x, y = self.clamp_point(x, y)
        cx0, cy0 = int(x // TILE), int(y // TILE)
        best, bestd = None, 1e18
        for ty in range(max(0, cy0 - max_tiles), min(m.height, cy0 + max_tiles + 1)):
            for tx in range(max(0, cx0 - max_tiles), min(m.width, cx0 + max_tiles + 1)):
                if not self._shore_tile(tx, ty, gcomp):
                    continue
                sx, sy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                d0 = math.hypot(sx - x, sy - y)
                if d0 > max_tiles * TILE or d0 >= bestd:
                    continue
                for oy in (-1, 0, 1):
                    for ox in (-1, 0, 1):
                        wx, wy = tx + ox, ty + oy
                        if ((ox or oy) and npf.passable(wx, wy)
                                and npf.component(wx, wy) == bcomp
                                and m.bridge_at(wx, wy) is None):
                            px, py = (wx + 0.5) * TILE, (wy + 0.5) * TILE
                            d = d0 + (0.2 * TILE if ox and oy else 0.0)
                            if any(e.kind == "unit" and e is not boat and e.alive
                                   and e.defn.naval and abs(e.x - px) < TILE * 0.6
                                   and abs(e.y - py) < TILE * 0.6
                                   for e in self._query(px, py, TILE)):
                                d += 4 * TILE
                            if d < bestd:
                                best, bestd = ((px, py), (sx, sy)), d
        return best

    def boat_shore(self, boat: Unit) -> Optional[Tuple[float, float]]:
        """The land tile centre the transport boat touches where it lies (a
        passable, non-bridge land tile whose centre lies within
        ``BOAT_SHORE_REACH`` tiles of the boat's centre, the nearest), or None
        (section 52)."""
        tx, ty = boat.tile()
        best, bestd = None, data.BOAT_SHORE_REACH * TILE
        for oy in (-2, -1, 0, 1, 2):
            for ox in (-2, -1, 0, 1, 2):
                if not self._shore_tile(tx + ox, ty + oy):
                    continue
                sx, sy = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                d = math.hypot(sx - boat.x, sy - boat.y)
                if d <= bestd:
                    best, bestd = (sx, sy), d
        return best

    def boat_unload(self, boat: Unit, shore: Tuple[float, float]) -> bool:
        """Transport boat ``boat`` puts its passengers ashore on free land
        spots around ``shore`` (vehicles need room of their own; bridge decks
        and water never).  Who does not fit stays on board.  ``unload``
        event (``boat``, ``count``, ``vehicles``).  True once nobody is left."""
        out = list(boat.passengers)
        if not out:
            return True
        # vehicles first: they need the most room
        out.sort(key=lambda p: p.is_infantry)
        sx, sy = shore
        ang0 = math.atan2(sy - boat.y, sx - boat.x)
        lv = self.level_px(sx, sy) if self.levels is not None else None
        n = veh = 0
        first = None
        for i, p in enumerate(out):
            spot = self.drop_spot(sx, sy, p, max_radius=4, level=lv)
            if spot is None:
                continue
            boat.passengers.remove(p)
            self._place_passenger(p, spot, ang0)
            for q in p.passengers:          # riders of a vehicle stay inside it
                q.x, q.y = p.x, p.y
            n += 1
            veh += 0 if p.is_infantry else 1
            first = first or p
        if first is not None:
            self.emit("unload", pid=boat.owner, id=boat.id, unit=first.id, role=first.role,
                      x=boat.x, y=boat.y, infantry=veh == 0, count=n, vehicles=veh,
                      ground=True, boat=True)
        return not boat.passengers

    def cmd_repair(self, ids, station_id: int, park: bool = False) -> int:
        """Send damaged vehicles / helicopters to an own repair station.

        They come back to where they were when the order was given once
        fully repaired.  Infantry is ignored; so are undamaged units unless
        ``park``: then they drive onto the pad and stay there (it can be
        sold on the pad) until ordered away or another unit needs the pad.
        Returns the number of units sent.
        """
        st = self.get(station_id)
        n = 0
        for u in self._mobile(self._units(ids)):
            if not self.repair_usable(st, u):
                continue
            full = u.hp >= u.max_hp - 1e-6
            if full and not park and not u.wants_land_mines:
                continue
            self._start_repair(u, st, None if full else (u.x, u.y))
            u.repair_park = full
            n += 1
        return n

    def _start_repair(self, u: Unit, st: Building, back) -> None:
        u.clear_orders(self)
        u.wait_t = 0.0
        u.order = "repair"
        u.repair_id = st.id
        u.repair_state = "to_station"
        u.repair_return = back

    def repair_usable(self, st: Optional[Entity], u: Optional[Unit] = None) -> bool:
        """Is ``st`` a completed repair station (accepting ``u``, an own unit)?"""
        if (st is None or not st.alive or st.kind != "building" or not st.complete
                or st.defn.repair_rate <= 0 or not st.enabled):
            return False
        if u is None:
            return True
        if u.defn.gunship is not None:
            return False            # a Gunship is repaired on its airfield
        return u.owner == st.owner and u.defn.category in st.defn.repairs

    def repair_step(self, st: Building, u: Unit, dt: float) -> bool:
        """Repair ``u`` on the pad of ``st`` for ``dt`` s, paying oil.

        Low power stops the repair.  Returns False when the owner has no oil
        left to pay for it (nothing repaired).
        """
        p = self.players[u.owner]
        if p.low_power:
            return True                 # the unit waits on the pad (section 114)
        gain = min(st.defn.repair_rate * dt, u.max_hp - u.hp)
        if gain <= 0.0:
            return True
        per_hp = u.defn.cost / max(1.0, u.max_hp) * st.defn.repair_cost
        cost = gain * per_hp
        if cost > p.oil:
            if p.oil <= 1e-9:
                return False
            gain = p.oil / per_hp if per_hp > 0 else gain
            cost = p.oil
        p.oil -= cost
        u.hp = min(u.max_hp, u.hp + gain)
        st.last_fire = self.time
        return True

    def repair_scan(self, st: Building) -> None:
        """A free repair station takes an idle damaged unit standing on its pad
        (not while its owner has no oil to pay for the repair)."""
        if (not self.dock_free(st, None) or self.players[st.owner].oil <= 1e-9
                or self.players[st.owner].low_power):
            return
        px, py = st.pad_point()
        best = None
        bestd = 1e18
        for e in self._query(px, py, TILE * 1.5):
            if (e.kind != "unit" or not e.alive or e.order != "idle" or e.moving
                    or e.immobile or e.hp >= e.max_hp - 1e-6
                    or not self.repair_usable(st, e)):
                continue
            d = math.hypot(e.x - px, e.y - py)
            if d <= TILE * 1.25 and d < bestd:
                best, bestd = e, d
        if best is not None:
            self._start_repair(best, st, None)

    def clear_pad(self, b: Building, claimant: Unit) -> None:
        """``claimant`` drives onto ``b``'s pad: idle own ground units parked
        on it make room (damaged ones it repairs queue up for their turn)."""
        pad = set((b.tx + dx, b.ty + dy) for dx, dy in b.defn.pad_tiles)
        if not pad:
            return
        for e in self._query(b.x, b.y, max(b.w, b.h) * TILE):
            if (e.kind != "unit" or e is claimant or not e.alive or e.is_air
                    or e.owner != b.owner or e.order != "idle" or e.moving or e.immobile
                    or (int(e.x // TILE), int(e.y // TILE)) not in pad):
                continue
            if e.hp < e.max_hp - 1e-6 and self.repair_usable(b, e):
                self._start_repair(e, b, None)
            else:
                e.clear_orders(self)
                e.order = "move"
                e.set_goal(self, *self.pad_exit(b, e))

    def pad_exit(self, b: Building, u: Unit) -> Tuple[float, float]:
        """Where a unit goes when it is done on ``b``'s pad (just off it)."""
        px, py = b.pad_point()
        if u.is_air:
            return self.clamp_point(px, b.rect_px()[3] + TILE)
        best = None
        bestd = 1e18
        for tx, ty in self._ring_tiles(b):
            if not self.pf.passable(tx, ty):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = (cx - px) ** 2 + (cy - py) ** 2
            if self._spot_free(cx, cy, u):
                d -= 1e6        # free spots first
            if d < bestd:
                best, bestd = (cx, cy), d
        return best if best is not None else self.adjacent_spot(b, px, py)

    def start_rearm(self, u: Unit, back: Optional[Tuple[float, float]] = None) -> bool:
        """Send a helicopter to the best own heliport to reload (False: none).

        ``back``: where it flies to after reloading (default: beside the pad).
        """
        if u.storm_grounded:
            return False        # held on the ground by the sandstorm (section 27)
        pad = self.nearest_rearm_pad(u.owner, u.x, u.y, u)
        if pad is None:
            return False
        u.clear_orders(self)
        u.order = "rearm"
        u.rearm_id = pad.id
        u.rearm_state = "to_pad"
        u.rearm_return = back
        return True

    def rearm_pad_usable(self, b: Optional[Entity], pid: int) -> bool:
        """Is ``b`` a completed, enabled own heliport (helicopters land there)?"""
        return (b is not None and b.alive and b.kind == "building" and b.owner == pid
                and b.complete and b.defn.rearms_aircraft and b.enabled)

    def nearest_rearm_pad(self, pid: int, x: float, y: float,
                          u: Optional[Unit] = None) -> Optional[Building]:
        """Best own heliport to land on from (x, y): distance + 8 tiles if a
        helicopter holds its slot + 6 tiles per other helicopter queued at /
        heading for it (``u`` itself is not counted)."""
        pads = [e for e in self.entities.values() if self.rearm_pad_usable(e, pid)]
        if not pads:
            return None
        heading = self._pads_heading(pid, u) if len(pads) > 1 else {}
        best = None
        bestd = 1e18
        for e in pads:
            d = math.hypot(e.x - x, e.y - y)
            occ = self.get(e.docked_id)
            if e.defn.heli_spots:           # an airfield: busy only when every spot is taken
                occ = None if gunship.free_heli_spot(self, e, u) is not None else occ
            if occ is not None and occ is not u:
                d += 8 * TILE
            d += 6 * TILE * heading.get(e.id, 0)
            if d < bestd:
                best, bestd = e, d
        if best is not None and len(pads) > 1 and not self.pad_open(best, u):
            return self.free_pad_near(best, u, x, y) or best
        return best

    def _pads_heading(self, pid: int, u: Optional[Unit]) -> Dict[int, int]:
        """Heliport id -> own helicopters (not ``u``) flying to / queued at it."""
        out: Dict[int, int] = {}
        for e in self.entities.values():
            if (e.kind == "unit" and e is not u and e.owner == pid and e.rearm_id is not None
                    and e.order in ("rearm", "land") and e.dock_id != e.rearm_id):
                out[e.rearm_id] = out.get(e.rearm_id, 0) + 1
        return out

    def _pad_room(self, pad: Building, u: Optional[Unit]) -> int:
        """Landing slots of ``pad`` no other helicopter stands on."""
        if pad.defn.heli_spots:
            return len(data.AIRFIELD_SPOTS) - len(gunship.spots_used(self, pad, u))
        return 1 if self.dock_free(pad, u) else 0

    def pad_open(self, pad: Building, u: Optional[Unit] = None) -> bool:
        """Would ``u`` get a landing slot of ``pad`` without waiting: more free
        ones than other helicopters already on their way there?"""
        room = self._pad_room(pad, u)
        return room > 0 and room > self._pads_heading(pad.owner, u).get(pad.id, 0)

    def free_pad_near(self, pad: Building, u: Optional[Unit], x: float,
                      y: float) -> Optional[Building]:
        """The open heliport (:meth:`pad_open`) nearest to (x, y) among those
        within ``PAD_SPREAD_TILES`` of ``pad`` (not ``pad`` itself), or None."""
        heading = self._pads_heading(pad.owner, u)
        best, bestd = None, 1e18
        for e in self.entities.values():
            if (e is pad or not self.rearm_pad_usable(e, pad.owner)
                    or math.hypot(e.x - pad.x, e.y - pad.y) > PAD_SPREAD_TILES * TILE):
                continue
            d = math.hypot(e.x - x, e.y - y)
            if d < bestd and self._pad_room(e, u) > heading.get(e.id, 0):
                best, bestd = e, d
        return best

    def pad_queue_clean(self, pad: Building) -> List[int]:
        """``pad.pad_queue`` without helicopters that no longer wait for it."""
        q = []
        for i in pad.pad_queue:
            h = self.entities.get(i)
            if (h is not None and h.kind == "unit" and h.alive and i not in q
                    and h.order in ("rearm", "land") and h.rearm_id == pad.id
                    and h.dock_id != pad.id):
                q.append(i)
        if q != pad.pad_queue:
            pad.pad_queue[:] = q
        return pad.pad_queue

    def pad_queue_waiting(self, pad: Building, holder: Optional[Unit] = None) -> bool:
        """Does a helicopter (other than ``holder``) wait for ``pad``'s slot?"""
        return any(i != (holder.id if holder is not None else None)
                   for i in self.pad_queue_clean(pad))

    #: hover directions (rad) around a busy heliport, in queue order
    _HOVER_ANGLES = (0.25 * math.pi, 0.75 * math.pi, -0.25 * math.pi, -0.75 * math.pi,
                     0.5 * math.pi, 0.0, math.pi, -0.5 * math.pi)

    def pad_hover_spot(self, pad: Building, u: Optional[Unit] = None) -> Tuple[float, float]:
        """Where a helicopter waiting for ``pad`` hovers: ``LAND_HOVER_TILES``
        from the pad centre, spread around it by its place in the queue
        (``u`` None: the next free place)."""
        q = pad.pad_queue
        i = q.index(u.id) if u is not None and u.id in q else len(q)
        a = self._HOVER_ANGLES[i % len(self._HOVER_ANGLES)]
        r = data.LAND_HOVER_TILES * TILE * (1.0 + 0.4 * (i // len(self._HOVER_ANGLES)))
        px, py = pad.pad_point()
        return self.clamp_point(px + math.cos(a) * r, py + math.sin(a) * r)

    def rearm_time(self, u: Unit) -> float:
        """Seconds a landed helicopter needs on the pad to reload (0: nothing)."""
        t = 0.0
        if (u.ammo_max > 0 and u.ammo < u.ammo_max) or u.missiles < u.missiles_max:
            t = max(t, u.defn.ammo_reload)
        bl = u.defn.bomb_load
        if bl is not None and u.heli_mode == "bomber" and u.bombs < bl.count:
            t = max(t, bl.reload)
        return max(0.1, t) if t > 0.0 else 0.0

    def lift(self, heli: Unit, v: Unit) -> None:
        """Hook vehicle ``v`` under ``heli``: it leaves the battlefield."""
        v.clear_orders(self)
        v.release_dock(self)
        self.entities.pop(v.id, None)
        self._buckets_dirty = True
        v.carried_by = heli.id
        v.x, v.y = heli.x, heli.y
        heli.carried = v
        self.emit("pickup", pid=heli.owner, id=heli.id, unit=v.id, role=v.role,
                  x=v.x, y=v.y)

    def set_down(self, heli: Unit, spot: Tuple[float, float]) -> None:
        """Put the carried vehicle down at ``spot`` (back on the battlefield)."""
        v = heli.carried
        if v is None:
            return
        heli.carried = None
        v.carried_by = None
        v.x, v.y = float(spot[0]), float(spot[1])
        v.z = 0.0
        v.last_pos = (v.x, v.y)
        v.stop_moving()
        v.become_idle()
        v.chase_pos = None
        v.angle = heli.angle
        v.turret_angle = heli.angle
        self.entities[v.id] = v
        self._buckets_dirty = True
        self.emit("unload", pid=heli.owner, id=heli.id, unit=v.id, role=v.role,
                  x=v.x, y=v.y)

    def _spot_free(self, x: float, y: float, u: Optional[Unit]) -> bool:
        r = u.radius if u is not None else 10.0
        for e in self._query(x, y, r + 2 * TILE):
            if (e.kind == "unit" and e is not u and e.alive and not e.is_air
                    and math.hypot(e.x - x, e.y - y) < (r + e.radius) * 0.8):
                return False
        return True

    def drop_spot(self, x: float, y: float, u: Unit,
                  max_radius: int = UNLOAD_SEARCH_TILES,
                  avoid_decks: bool = True,
                  level: Optional[int] = None) -> Optional[Tuple[float, float]]:
        """Free passable point at or near (x, y) to set vehicle ``u`` down on.

        ``avoid_decks``: skip bridge decks (section 32) - aircraft never land
        or set a vehicle down there.  Passengers stepping out of a ground
        troop carrier (``avoid_decks=False``) may: the carrier itself stands
        on the deck.  ``level`` (plateaus, section 45): points on that level
        first (passengers stepping out stay on their transport's level)."""
        x, y = self.clamp_point(x, y)
        tx, ty = int(x // TILE), int(y // TILE)
        deck = self.bridge_on_tile if (self.bridges and avoid_decks) \
            else (lambda _x, _y: False)
        passes = (level, None) if (level is not None and self.levels is not None) else (None,)
        for want in passes:
            if (self.pf.passable(tx, ty) and not deck(tx, ty)
                    and (want is None or self._on_level(tx, ty, want))
                    and self._spot_free(x, y, u)):
                return (x, y)
            for r in range(1, max_radius + 1):
                ring = []
                for oy in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        if max(abs(ox), abs(oy)) != r:
                            continue
                        cx, cy = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                        ring.append(((cx - x) ** 2 + (cy - y) ** 2, tx + ox, ty + oy, cx, cy))
                ring.sort()
                for _d, rx, ry, cx, cy in ring:
                    if (self.pf.passable(rx, ry) and not deck(rx, ry)
                            and (want is None or self._on_level(rx, ry, want))
                            and self._spot_free(cx, cy, u)):
                        return (cx, cy)
        return None

    def unload_fail_reason(self, x: float, y: float,
                           max_radius: int = UNLOAD_SEARCH_TILES,
                           avoid_decks: bool = True) -> str:
        """Reason of an ``unload_failed`` at (x, y) (section 47): ``"no_land"``
        when no land tile at all (terrain passable, buildings ignored; no
        bridge deck with ``avoid_decks``) lies within ``max_radius`` tiles -
        out over open water - else ``"no_room"`` (land, but taken)."""
        x, y = self.clamp_point(x, y)
        tx, ty = int(x // TILE), int(y // TILE)
        pf = self.pf
        decks = bool(self.bridges) and avoid_decks
        m = self.map
        for oy in range(-max_radius, max_radius + 1):
            for ox in range(-max_radius, max_radius + 1):
                rx, ry = tx + ox, ty + oy
                if pf.terrain_passable(rx, ry) and not (decks and m.bridge_at(rx, ry) is not None):
                    return "no_room"
        return "no_land"

    def carrier_of(self, unit_id: int) -> Optional[Unit]:
        """The transport currently carrying unit ``unit_id`` (a helicopter's
        vehicle or passenger, a Patrol Jeep's passenger - also while that
        jeep hangs under an Atlas), or None."""
        for e in self.entities.values():
            if e.kind != "unit":
                continue
            if e.carried is not None:
                if e.carried.id == unit_id:
                    return e
                # a rider of a Patrol Jeep hanging under an Atlas: its jeep
                for p in e.carried.passengers:
                    if p.id == unit_id:
                        return e.carried
            for p in e.passengers:
                if p.id == unit_id:
                    return e
                # a rider of a vehicle on a transport boat (section 52): its vehicle
                for q in p.passengers:
                    if q.id == unit_id:
                        return p
        return None

    def carried_units(self, pid: Optional[int] = None) -> List[Unit]:
        """Vehicles currently hanging under helicopters (of ``pid``)."""
        return [e.carried for e in self.entities.values()
                if e.kind == "unit" and e.carried is not None
                and (pid is None or e.owner == pid)]

    def salvo_scatter_px(self, sd) -> float:
        """Radius a rocket salvo scatters over: larger in a sandstorm (section 112)."""
        return sd.scatter_px * (data.STORM_SALVO_SCATTER_MULT if self.storm_on else 1.0)

    def fire_salvo_rocket(self, truck: Unit, x: float, y: float) -> None:
        """Launch one salvo rocket at a random point of the area around (x, y)."""
        sd = truck.defn.salvo
        w = data.WEAPONS[sd.weapon]
        r = self.salvo_scatter_px(sd) * math.sqrt(self.rng.random())
        a = self.rng.random() * 2 * math.pi
        tx, ty = self.clamp_point(x + math.cos(a) * r, y + math.sin(a) * r)
        ang = truck.turret_angle if truck.has_turret else truck.angle
        mx = truck.x + math.cos(ang) * truck.radius * 0.6
        my = truck.y + math.sin(ang) * truck.radius * 0.6
        z0 = truck.z + 10.0
        dmg = w.damage * truck.damage_mult
        self.projectiles.append(Projectile(mx, my, z0, w, truck.owner, None, tx, ty, 0.0,
                                           dmg, truck.id))
        self.emit("shot", x=truck.x, y=truck.y, tx=tx, ty=ty, weapon=w.id, owner=truck.owner,
                  z=truck.z, tz=0.0, id=truck.id)

    def drop_bomb(self, heli: Unit, x: float, y: float, index: int, count: int) -> None:
        """Release one bomb from ``heli``; it falls onto the drop point (x, y)."""
        w = data.WEAPONS[heli.defn.bomb_load.weapon]
        x, y = self.clamp_point(x, y)
        dmg = w.damage * heli.damage_mult
        z0 = max(0.0, heli.z - 6.0)
        self.projectiles.append(Projectile(heli.x, heli.y, z0, w, heli.owner, None, x, y, 0.0,
                                           dmg, heli.id))
        heli.last_fire = self.time
        self.emit("bomb_drop", pid=heli.owner, id=heli.id, x=heli.x, y=heli.y, z=z0,
                  tx=x, ty=y, index=index, count=count)

    # -- Fire Bomber: attack runs along a line (section 89) ---------------------
    def cmd_bomber_run(self, ids, kind: str, x: float, y: float,
                       angle: Optional[float] = None) -> int:
        """GUN RUN (``kind`` ``"guns"``) / BARRELS (``"barrels"``) of the Fire Bombers among
        ``ids``: they fly along the line through (x, y) in direction ``angle`` (rad; None:
        as each comes from where it is) and empty the load along it.  Several fly beside
        each other, ``BomberDef.lane`` tiles apart.  Planes without that load refuse
        (``cannot_move``) until they reloaded.  Returns the number of runs."""
        planes = [u for u in self._units(ids) if u.defn.bomber is not None]
        if kind not in gunship.RUN_KINDS or not planes:
            return 0
        x, y = self.clamp_point(float(x), float(y))
        ready = [u for u in planes if gunship.load_of(u, kind) > 0] or planes
        n = 0
        empty = [u for u in planes if u not in ready]
        for u in ready:
            a = float(angle) if angle is not None else math.atan2(y - u.y, x - u.x)
            k = ((n + 1) // 2) * (1 if n % 2 else -1) * u.defn.bomber.lane * TILE
            if gunship.cmd_run(self, u, kind, x - math.sin(a) * k, y + math.cos(a) * k, a):
                n += 1
            elif gunship.load_of(u, kind) <= 0:     # (else it said itself why not)
                empty.append(u)
        if empty:
            what = "machine cannon rounds" if kind == "guns" else "barrels"
            self.emit("cannot_move", pid=empty[0].owner, id=empty[0].id,
                      ids=[u.id for u in empty], reason=f"No {what} left - reload first")
        return n

    def strafe_shot(self, plane: Unit, weapon: str, x: float, y: float, side: int) -> None:
        """One round of a gun run, from the ``side`` (-1 / 1) gun of ``plane`` to (x, y)."""
        w = data.WEAPONS[weapon]
        c, s = math.cos(plane.angle), math.sin(plane.angle)
        mx = plane.x + c * 12.0 - s * side * 9.0
        my = plane.y + s * 12.0 + c * side * 9.0
        x, y = self.clamp_point(x, y)
        self.projectiles.append(Projectile(mx, my, plane.z, w, plane.owner, None, x, y, 0.0,
                                           w.damage * plane.damage_for(w), plane.id))
        plane.last_fire = self.time
        self.emit("shot", x=mx, y=my, tx=x, ty=y, weapon=w.id, owner=plane.owner,
                  z=plane.z, tz=0.0, id=plane.id)

    def drop_barrel(self, plane: Unit, weapon: str, x: float, y: float, index: int,
                    count: int) -> None:
        """One burning barrel of a barrel run falls onto (x, y)."""
        w = data.WEAPONS[weapon]
        x, y = self.clamp_point(x, y)
        z0 = max(0.0, plane.z - 6.0)
        p = Projectile(plane.x, plane.y, z0, w, plane.owner, None, x, y, 0.0,
                       w.damage * plane.damage_for(w), plane.id)
        p.fall_time = data.BOMB_FALL_TIME
        self.projectiles.append(p)
        plane.last_fire = self.time
        self.emit("bomb_drop", pid=plane.owner, id=plane.id, x=plane.x, y=plane.y, z=z0,
                  tx=x, ty=y, index=index, count=count, barrel=True)

    # -- feature update 3, part 2: recon ability and scanner drop --------------
    def can_recon(self, bid) -> Tuple[bool, str]:
        """Can building ``bid`` (com station) use its recon now? (ok, reason)."""
        b = self.get(bid)
        if b is None or b.kind != "building" or b.defn.recon is None:
            return False, "No recon"
        if not b.complete:
            return False, "Under construction"
        if not b.enabled:
            return False, "Disabled"
        if not b.operational:
            return False, "No power"
        if self.recon_blocked():
            return False, STORM_RECON_REASON    # section 27
        if b.recon_cd > 0.0:
            return False, f"Recharging {int(math.ceil(b.recon_cd))} s"
        return True, ""

    def can_detect(self, bid) -> Tuple[bool, str]:
        """Can the main building ``bid`` fire its detector now? (ok, reason)."""
        b = self.get(bid)
        if b is None or b.kind != "building" or b.defn.detector is None:
            return False, "No detector"
        if not b.complete:
            return False, "Under construction"
        if not b.enabled:
            return False, "Disabled"
        if b.recon_cd > 0.0:
            return False, f"Recharging {int(math.ceil(b.recon_cd))} s"
        return True, ""

    def cmd_detect(self, bid) -> bool:
        """DETECTOR: every hidden enemy unit within its radius is uncovered for
        ``DetectorDef.duration`` s; ``cooldown`` s to recharge (shares ``recon_cd``)."""
        b = self.get(bid)
        if b is None or b.kind != "building":
            return False
        ok, reason = self.can_detect(bid)
        if not ok:
            self.emit("cannot_build", pid=b.owner, reason=reason)
            return False
        dd = b.defn.detector
        found = 0
        for e in self.entities_in_radius(b.x, b.y, dd.radius_px):
            if (e.kind == "unit" and e.alive and e.defn.stealth is not None
                    and self.hostile(e.owner, b.owner)):
                if e.hidden or e.reveal_t <= 0.0:
                    found += 1
                e.reveal(dd.duration)
        for m in self.mines:
            if (self.hostile(m["owner"], b.owner)
                    and math.hypot(m["x"] - b.x, m["y"] - b.y) <= dd.radius_px):
                m["rev"][b.owner] = self.time + dd.duration        # radar shows the mine
                found += 1
        b.recon_cd = dd.cooldown
        b.detect_t = dd.duration
        self.emit("detector", pid=b.owner, id=b.id, x=b.x, y=b.y, radius=dd.radius_px,
                  found=found, duration=dd.duration)
        return True

    def cmd_recon(self, bid, x: float, y: float) -> bool:
        """Com station recon: reveal a circle around (x, y) for the owner
        (``ReconDef.radius`` / ``duration``), then ``cooldown`` s to recharge."""
        b = self.get(bid)
        if b is None or b.kind != "building":
            return False
        ok, reason = self.can_recon(bid)
        if not ok:
            self.emit("cannot_build", pid=b.owner, reason=reason)
            return False
        rd = b.defn.recon
        x, y = self.clamp_point(x, y)
        self.reveals.append({"pid": b.owner, "x": x, "y": y, "radius": rd.radius_px,
                             "until": self.time + rd.duration, "kind": "recon"})
        b.recon_cd = rd.cooldown
        if self.fog_of_war:
            self._reveal_circle(b.owner, x, y, rd.radius_px)   # visible at once
        self.emit("recon", pid=b.owner, id=b.id, x=x, y=y, radius=rd.radius_px,
                  duration=rd.duration)
        return True

    def reveals_of(self, pid: int) -> List[dict]:
        """Active temporary reveals of player ``pid`` (GFX draws them; a
        com station scan is suspended - not shown - in a sandstorm)."""
        storm = self.storm_on
        return [r for r in self.reveals if r["pid"] == pid and r["until"] > self.time
                and not (storm and r.get("kind") == "recon")]

    def cmd_drop_scanner(self, ids, x: float, y: float) -> int:
        """Helicopters carrying a scanner box fly to (x, y) and drop it there
        (order ``"drop_scanner"``; they keep shooting at what is in range).
        With a group only the helicopter nearest to the spot drops.  Returns
        the number of helicopters sent (0 or 1)."""
        x, y = self.clamp_point(x, y)
        best = None
        bestd = 1e18
        units = self._units(ids)
        if self.recon_blocked():
            # section 27: no recon in a sandstorm (the helicopters are grounded)
            droppers = [u for u in units if u.scanners > 0 and u.defn.scanner is not None]
            if droppers:
                self.emit("cannot_move", pid=droppers[0].owner, id=droppers[0].id,
                          ids=[u.id for u in droppers], reason=STORM_RECON_REASON)
            return 0
        for u in units:
            if u.scanners <= 0 or u.defn.scanner is None or u.carried_by is not None:
                continue
            d = math.hypot(u.x - x, u.y - y)
            if d < bestd:
                best, bestd = u, d
        if best is None:
            return 0
        best.clear_orders(self)
        best.order = "drop_scanner"
        best.scanner_target = (x, y)
        return 1

    def drop_scanner(self, heli: Unit, x: float, y: float) -> Optional[Unit]:
        """Drop one scanner box of ``heli`` at (x, y) - exactly there, also
        into water (the box is a static object, it needs no passable ground)."""
        sd = heli.defn.scanner
        if sd is None or heli.scanners <= 0:
            return None
        spot = self.clamp_point(x, y)
        box = self.spawn_unit(heli.owner, sd.role, spot[0], spot[1])
        heli.scanners -= 1
        heli.last_fire = self.time
        self.emit("scanner_drop", pid=heli.owner, id=heli.id, x=box.x, y=box.y,
                  scanner=box.id)
        return box

    def expire(self, u: Unit) -> None:
        """A unit's lifetime ran out (scanner box): removed without a fight."""
        if not u.alive:
            return
        u.alive = False
        u.release_dock(self)
        if u.uranium:
            self._drop_uranium(u)               # (section 46)
        self.entities.pop(u.id, None)
        self._buckets_dirty = True
        self.emit("expired", pid=u.owner, id=u.id, role=u.role, x=u.x, y=u.y)

    # -- feature update 3, part 3: infantry and armour (section 10.5) -----------
    # fortified mode ---------------------------------------------------------------
    def cmd_fortify(self, ids, on: Optional[bool] = True) -> int:
        """Deploy (``on`` True) / undeploy (False) units with ``UnitDef.fortify``;
        ``None`` toggles each unit.  The switch takes ``deploy_time`` s each
        way (a switch in progress is reversed, keeping its progress); deploying
        stops the unit and drops its order.  Returns the number of units
        switched (event ``fortify`` each)."""
        n = 0
        for u in self._units(ids):
            f = u.defn.fortify
            op = u.defn.outpost
            if f is None and op is None:
                continue
            total = f.deploy_time if f is not None else op.deploy_time
            st = u.fortify_state
            want = (st in ("", "undeploying")) if on is None else bool(on)
            if f is None and want and not u.outpost_active:
                self.emit("cannot_build", pid=u.owner,
                          reason=self.outpost_check(u)[1] or "Not a Recon Outpost")
                continue
            if want:
                if st in ("deploying", "fortified"):
                    continue
                left = (total - u.fortify_t) if st == "undeploying" else total
                u.clear_orders(self)
                u.fortify_state = "deploying"
            else:
                if st in ("", "undeploying"):
                    continue
                left = (total - u.fortify_t) if st == "deploying" else total
                u.fortify_state = "undeploying"
                if u.order not in ("idle", "attack"):
                    u.clear_orders(self)
            u.fortify_t = max(0.0, min(total, left))
            n += 1
            self.emit("fortify", pid=u.owner, id=u.id, state=u.fortify_state, x=u.x, y=u.y)
        return n

    @staticmethod
    def can_stance(u) -> bool:
        """Armed fighters (not builders, harvesters or medics) have a stance."""
        d = u.defn
        return (u.kind == "unit" and bool(u.weapons) and not d.can_harvest and not d.can_build
                and not d.can_heal and not u.immobile and d.bomber is None)

    def cmd_stance(self, ids, stance: Optional[str] = None) -> int:
        """Set the stance of fighters: "normal", "offense" (chase enemies far longer) or
        "defense" (stay around the post).  ``None`` cycles normal -> offense -> defense.
        Returns the number changed."""
        n = 0
        for u in self._units(ids):
            if not self.can_stance(u):
                continue
            want = stance
            if want is None:
                want = STANCES[(STANCES.index(u.stance) + 1) % len(STANCES)]
            if want not in STANCES or want == u.stance:
                continue
            u.stance = want
            if want == "defense" and u.order in ("idle", "guard"):
                u.guard_pos = (u.x, u.y)         # defends where it stands now
            if u.order in ("idle", "guard") and u.chase_pos is not None:
                u.chase_pos = None
            n += 1
        return n

    def cmd_auto_designate(self, ids, on: Optional[bool] = None) -> int:
        """AUTO DESIGNATE toggle of the designators (snipers, Recon Outposts): ``on`` True =
        an idle one laser-designates a visible enemy in reach by itself (the most
        expensive first, then the nearest), False = only on order, ``None`` toggles each.
        Returns the number switched."""
        n = 0
        for u in self._units(ids):
            if not (u.defn.can_designate or u.defn.outpost is not None):
                continue
            want = (not u.auto_designate) if on is None else bool(on)
            if want == u.auto_designate:
                continue
            u.auto_designate = want
            n += 1
            if not want and u.order == "designate" and u.designate_auto:
                self.end_designation(u, "cleared")
                u.designate_auto = False
        return n

    def try_auto_designate(self, u: Unit) -> bool:
        """(entities) An idle auto-designating ``u`` picks a target; True when it started
        one.  Never while it holds a sniper mark (a sniper marks or designates)."""
        if (u.carried_by is not None or not self.designator(u) or self.mark_of(u.id) is not None
                or u.fortify_state in ("deploying", "undeploying")):
            return False
        reach = self.designate_range(u)
        best = None
        for e in self.entities_in_radius(u.x, u.y, reach + 3 * TILE):
            if e.kind != "unit" or not e.alive or self.allied(e.owner, u.owner):
                continue
            if not self.can_designate(u.id, e.id)[0]:
                continue
            key = (self.is_designated(e.id, u.owner), -e.defn.cost,
                   (e.x - u.x) ** 2 + (e.y - u.y) ** 2, e.id)
            if best is None or key < best[0]:
                best = (key, e)
        if best is None or not self.cmd_designate(u.id, best[1].id):
            return False
        u.designate_auto = True
        return True

    def cmd_gunship_auto(self, ids, on: Optional[bool] = None) -> int:
        """AUTO ATTACK toggle of gunships: with it on, a gunship also shoots at what it meets
        on its way out and back; off, it only starts shooting once it has reached the battle
        zone (the circle around the point it was sent to).  Returns how many changed."""
        n = 0
        for u in self._units(ids):
            if u.defn.gunship is None:
                continue
            want = (not u.gs_auto) if on is None else bool(on)
            if want != u.gs_auto:
                u.gs_auto = want
                n += 1
        return n

    def cmd_fire_on_sight(self, ids, on: Optional[bool] = None) -> int:
        """FIRE ON SIGHT toggle of units with ``UnitDef.can_fire_on_sight`` (the
        sniper): ``on`` False = the unit never fires by itself (an automatic
        target is dropped; an ordered attack, designation or mark is kept),
        True = it fires at what it sees again; ``None`` toggles each.  Returns
        the number of units switched."""
        n = 0
        for u in self._units(ids):
            if not u.defn.can_fire_on_sight:
                continue
            want = (not u.fire_on_sight) if on is None else bool(on)
            if want == u.fire_on_sight:
                continue
            u.fire_on_sight = want
            n += 1
            if not want and u.auto_target:
                u.target_id = None
                u.auto_target = False
                u.chase_pos = None
                if u.order == "attack":
                    u.stop_moving()
                    u.become_idle()
        return n

    def cmd_hold_fire(self, ids, on: Optional[bool] = True) -> int:
        """STOP FIRING toggle (section 14): units with ``UnitDef.can_hold_fire``
        (artillery, heavy tank) stop firing at anything while ``hold_fire``
        is on - no auto targets, no retaliation, no bombardment shells.
        ``on`` None toggles each unit.  Switching it on ends ``attack`` /
        ``attack_ground`` orders (the unit stays where it is) and turns an
        attack-move into a plain move; a ``bombard`` order is kept and the
        barrage continues once it is switched off again (if the mark still
        exists).  An attack order given later switches it off.  Returns the
        number of units switched (no event)."""
        n = 0
        for u in self._units(ids):
            if not u.defn.can_hold_fire:
                continue
            want = (not u.hold_fire) if on is None else bool(on)
            if want == u.hold_fire:
                continue
            u.hold_fire = want
            n += 1
            if not want:
                continue
            u.target_id = None
            u.auto_target = False
            u.chase_pos = None
            if u.order in ("attack", "attack_ground"):
                u.fire_pos = None
                u.attack_force = False
                u.stop_moving()
                u.become_idle()
            elif u.order == "attack_move":
                dest = u.attack_pos
                u.attack_pos = None
                u.order = "move"
                if dest is not None and u.goal is None and not u.path_pending:
                    u.set_goal(self, *dest)
        return n

    def warhead_factor(self, warhead: str, target: Entity) -> float:
        """Damage multiplier of ``warhead`` on ``target``: the armour table,
        x ``FortifyDef.resist_mult`` vs bullets on a fortified unit."""
        if warhead in getattr(target.defn, "immune_warheads", ()):
            return 0.0
        f = data.damage_multiplier(warhead, target.armor)
        if target.kind == "unit" and target.fortify_state == "fortified":
            fd = target.defn.fortify
            if fd is not None and warhead in fd.resist_warheads:
                f *= fd.resist_mult
        return f

    # sniper: artillery marks ------------------------------------------------------
    def can_mark(self, sniper_id, x: float, y: float) -> Tuple[bool, str]:
        """May sniper ``sniper_id`` mark world point (x, y)? (within its sight)"""
        u = self.get(sniper_id)
        if u is None or u.kind != "unit" or u.defn.mark is None:
            return False, "No mark"
        if u.defn.outpost is not None and not u.outpost_ready:
            return False, "Fortify the Recon Outpost first"
        if not self.map.in_bounds(int(x // TILE), int(y // TILE)):
            return False, "Outside the map"
        if math.hypot(x - u.x, y - u.y) > self.mark_range_px(u):
            return False, "Out of sight"
        return True, ""

    def cmd_mark(self, sniper_id, x: float, y: float) -> bool:
        """Place the sniper's artillery mark at (x, y), replacing its old one.

        A mark stays until the sniper places a new one, it is cleared
        (:meth:`cmd_clear_mark`) or the sniper dies (section 13).  Marking
        does not reveal the sniper and does not change its order.
        Refused: ``cannot_build`` event with the :meth:`can_mark` reason.
        """
        u = self.get(sniper_id)
        ok, reason = self.can_mark(sniper_id, x, y)
        if not ok:
            if u is not None:
                self.emit("cannot_build", pid=u.owner, reason=reason)
            return False
        md = u.defn.mark
        # a sniper either marks or designates: a new mark ends its designation
        if u.order == "designate":
            self.end_designation(u, "marked")
        self.marks = [m for m in self.marks if m["sniper"] != u.id]
        mid = self.next_mark_id
        self.next_mark_id += 1
        self.marks.append({"id": mid, "pid": u.owner, "sniper": u.id, "x": float(x),
                           "y": float(y), "radius": md.radius_px, "placed": self.time,
                           "until": self.time + md.duration})
        self.emit("mark", pid=u.owner, id=u.id, mark=mid, x=float(x), y=float(y),
                  radius=md.radius_px, duration=md.duration)
        return True

    def cmd_clear_mark(self, sniper_id) -> bool:
        """Remove the mark of sniper ``sniper_id`` (CLEAR MARK).  Artillery
        bombarding it stops.  True if there was one."""
        n = len(self.marks)
        self.marks = [m for m in self.marks if m["sniper"] != sniper_id]
        return len(self.marks) != n

    # sniper: laser designation for the cruise missile (section 14) -----------------
    @staticmethod
    def designator(u: Optional[Entity]) -> bool:
        """Can ``u`` laser-designate at all: a sniper, or a FORTIFIED Recon
        Outpost (its two sniper crew do it from inside, section 34)."""
        if u is None or u.kind != "unit":
            return False
        d = u.defn
        return d.can_designate or (d.outpost is not None and u.outpost_ready)

    def designate_range(self, u: Unit, t: Optional[Entity] = None) -> float:
        """How far (px, gap) sniper ``u`` designates: ``DESIGNATE_RANGE_MULT``
        x its weapon range (x the high-ground factor against target ``t``,
        section 45).  A Recon Outpost: its mark range (``Unit.outpost_range``)."""
        op = u.defn.outpost
        if op is not None and not u.defn.can_designate:
            r = u.outpost_range
            if t is not None and self.levels is not None:
                r *= u.elev_mult(t)
            if self.storm_hinders(u):
                r *= data.STORM_MARK_RANGE_MULT
            return r
        r = u.ground_range() * data.DESIGNATE_RANGE_MULT
        if t is not None and self.levels is not None:
            r *= u.elev_mult(t)
        if self.storm_hinders(u):
            # sandstorm (section 27): STORM_MARK_RANGE_MULT of the clear-weather
            # reach (ground_range already carries STORM_RANGE_MULT)
            r *= data.STORM_MARK_RANGE_MULT / data.STORM_RANGE_MULT
        return r

    def _designatable(self, u: Unit, t: Optional[Entity]) -> str:
        """Why ``u`` cannot keep / get a designation on ``t`` ("" if it can;
        range and visibility not checked)."""
        if u.defn.outpost is not None and not u.defn.can_designate and not u.outpost_ready:
            return "Fortify the Recon Outpost first"
        if t is None or not t.alive or t.kind != "unit" or t.carried_by is not None:
            return DESIGNATE_TARGET_REASON
        if self.allied(t.owner, u.owner) or t.defn.is_object \
                or t.defn.category == "infantry":
            return DESIGNATE_TARGET_REASON
        if t.hidden:
            return "Target not visible"
        return ""

    def can_designate(self, sniper_id, target_id) -> Tuple[bool, str]:
        """May sniper ``sniper_id`` designate unit ``target_id``?  A VISIBLE
        enemy vehicle, ship or aircraft (no infantry, no buildings) within
        :meth:`designate_range`."""
        u = self.get(sniper_id)
        if u is None or u.kind != "unit" or not (u.defn.can_designate
                                                 or u.defn.outpost is not None):
            return False, "Cannot designate"
        if not self.designator(u):
            return False, "Fortify the Recon Outpost first"
        t = self.get(target_id) if target_id is not None else None
        problem = self._designatable(u, t)
        if problem:
            return False, problem
        if not self.is_visible_to(t, u.owner):
            return False, "Target not visible"
        if gap(u, t) > self.designate_range(u, t):
            return False, DESIGNATE_RANGE_REASON
        return True, ""

    def cmd_designate(self, sniper_id, target_id) -> bool:
        """Sniper ``sniper_id`` laser-designates enemy unit ``target_id`` for
        the cruise missile (order ``designate``; replaces its old
        designation).  The target shows a red dot (:meth:`designations`) and
        counts as visible to the sniper's owner; the sniper stops shooting
        and follows it when it gets out of :meth:`designate_range`.  Ends on
        a new order / :meth:`cmd_clear_designation`, the death of either,
        the target hiding, or a cruise missile hitting it.  Designating does
        not reveal the sniper.  Refused: one ``cannot_move`` with the
        :meth:`can_designate` reason.  Event ``mark`` with ``designate``."""
        u = self.get(sniper_id)
        ok, reason = self.can_designate(sniper_id, target_id)
        if not ok:
            if u is not None and u.kind == "unit":
                self.emit("cannot_move", pid=u.owner, id=u.id, ids=[u.id], reason=reason)
            return False
        t = self.get(target_id)
        # a sniper either marks or designates: designating removes its mark
        self.cmd_clear_mark(u.id)
        u.clear_orders(self)
        u.order = "designate"
        u.designate_auto = False                    # (try_auto_designate sets it after)
        u.designate_id = t.id
        u.designate_pos = (t.x, t.y)
        self._desig_tick = -1
        self.emit("mark", pid=u.owner, id=u.id, mark=None, x=t.x, y=t.y, radius=0.0,
                  duration=0.0, designate=True, target=t.id, target_pid=t.owner)
        return True

    def cmd_designate_at(self, sniper_id, x: float, y: float) -> bool:
        """DESIGNATE target mode: designate the enemy unit under (x, y)."""
        u = self.get(sniper_id)
        if u is None or u.kind != "unit":
            return False
        t = self.entity_at(x, y, visible_to=u.owner)
        return self.cmd_designate(sniper_id, t.id if t is not None else None)

    def cmd_clear_designation(self, sniper_id) -> bool:
        """CLEAR the designation of sniper ``sniper_id`` (it stays where it
        is, idle).  True if it had one."""
        u = self.get(sniper_id)
        if u is None or u.kind != "unit" or u.order != "designate":
            return False
        self.end_designation(u, "cleared")
        return True

    def end_designation(self, u: Unit, reason: str = "") -> None:
        """(entities) Sniper ``u``'s designation ends: idle on the spot."""
        u.stop_moving()
        u.chase_pos = None
        u.become_idle()
        self._desig_tick = -1

    def designation_valid(self, u: Unit, t: Optional[Entity]) -> bool:
        """(entities) Does ``u``'s designation of ``t`` still hold?"""
        return u.alive and self._designatable(u, t) == ""

    def _designated(self) -> Dict[int, set]:
        """Target id -> pids designating it (rebuilt once per tick)."""
        out: Dict[int, set] = {}
        for u in self.entities.values():
            if (u.kind == "unit" and u.alive and u.order == "designate"
                    and u.designate_id is not None):
                t = self.entities.get(u.designate_id)
                if t is not None and self._designatable(u, t) == "":
                    out.setdefault(t.id, set()).add(u.owner)
        self._desig = out
        self._desig_tick = self.tick
        return out

    def is_designated(self, target_id, pid: Optional[int] = None) -> bool:
        """Is unit ``target_id`` designated (by a sniper of ``pid``)?"""
        desig = self._desig if self._desig_tick == self.tick else self._designated()
        pids = desig.get(target_id)
        return bool(pids) and (pid is None or pid in pids)

    def designations(self, pid: Optional[int] = None) -> List[dict]:
        """Active designations (of snipers of ``pid``, or all): dicts
        ``{"sniper", "pid", "target", "target_pid", "role", "x", "y"}``.
        GFX: a pulsing RED DOT on the target for its owner AND the
        sniper's owner (and the laser line for the sniper's owner)."""
        out = []
        for u in self.entities.values():
            if (u.kind == "unit" and u.alive and u.order == "designate"
                    and (pid is None or u.owner == pid)):
                t = self.get(u.designate_id)
                if t is not None and self._designatable(u, t) == "":
                    out.append({"sniper": u.id, "pid": u.owner, "target": t.id,
                                "target_pid": t.owner, "role": t.role, "x": t.x, "y": t.y})
        return out

    def designations_seen_by(self, pid: int) -> List[dict]:
        """The designations player ``pid`` sees a red dot for: its own and
        those on its units (a warning)."""
        return [d for d in self.designations() if pid in (d["pid"], d["target_pid"])]

    def designation_of(self, sniper_id) -> Optional[dict]:
        """The designation of one sniper (or None)."""
        for d in self.designations():
            if d["sniper"] == sniper_id:
                return d
        return None

    def designated_at(self, pid: int, x: float, y: float) -> Optional[Entity]:
        """The unit designated by a sniper of ``pid`` under (x, y) (or None)."""
        t = self.entity_at(x, y, visible_to=pid)
        if t is not None and t.kind == "unit" and self.is_designated(t.id, pid):
            return t
        return None

    def _missile_hit_designations(self, p: Projectile, splash: float) -> None:
        """A cruise missile hit: designations of targets in its blast (or
        the one it tracked) end (section 14)."""
        for u in list(self.entities.values()):
            if u.kind != "unit" or u.order != "designate" or u.designate_id is None:
                continue
            t = self.entities.get(u.designate_id)
            if u.designate_id == p.track_id or (
                    t is not None and math.hypot(t.x - p.x, t.y - p.y) <= splash + t.radius):
                self.end_designation(u, "missile")

    def marks_of(self, pid: int) -> List[dict]:
        """Artillery marks of player ``pid`` (drawn for their owner only)."""
        return [m for m in self.marks if m["pid"] == pid and m["until"] > self.time]

    def mark_of(self, sniper_id) -> Optional[dict]:
        """The mark of one sniper (or None)."""
        for m in self.marks:
            if m["sniper"] == sniper_id and m["until"] > self.time:
                return m
        return None

    def mark_by_id(self, mark_id) -> Optional[dict]:
        """The mark with id ``mark_id`` (or None once it is gone)."""
        if mark_id is None:
            return None
        for m in self.marks:
            if m["id"] == mark_id and m["until"] > self.time:
                return m
        return None

    def mark_at(self, pid: int, x: float, y: float) -> Optional[dict]:
        """``pid``'s mark whose circle contains (x, y) (the nearest centre)."""
        best = None
        bestd = 1e18
        for m in self.marks:
            if m["pid"] != pid or m["until"] <= self.time:
                continue
            d = math.hypot(x - m["x"], y - m["y"])
            if d <= m["radius"] and d < bestd:
                best, bestd = m, d
        return best

    def in_mark(self, pid: int, target: Entity) -> bool:
        """Does ``target`` stand (its centre / footprint) inside a mark of
        player ``pid``?"""
        if not self.marks:
            return False
        for m in self.marks:
            if m["pid"] != pid or m["until"] <= self.time:
                continue
            if target.kind == "building":
                d = point_rect_dist(m["x"], m["y"], *target.rect_px())
            else:
                d = math.hypot(target.x - m["x"], target.y - m["y"])
            if d <= m["radius"]:
                return True
        return False

    # artillery bombardment of marks (section 13) ---------------------------------
    @staticmethod
    def is_artillery(u: Optional[Entity]) -> bool:
        """A unit that bombards sniper marks when fortified (cannon truck)."""
        if u is None or u.kind != "unit":
            return False
        f = u.defn.fortify
        return f is not None and f.mark_range_mult > 0.0 and any(
            w.targets_ground and not w.designated_only for w in u.weapons)

    def _artillery_rings(self, pid: int, defn: data.UnitDef,
                         radius: float = 0.0, long_shell: bool = False) -> Tuple[float, float]:
        """(inner, outer) px of the mark rings of ``pid``'s artillery type
        ``defn`` for a mark of ``radius`` px: the outer ring is
        ``mark_range_mult`` x its normal ground range (the 150mm upgrade
        included); the inner ring keeps every shell - scattered over the
        mark radius plus the ``mark_scatter`` growth with distance - out of
        the fortified minimum range (G4: nothing lands in the dead zone).
        Section 14: the inner ring is computed for the reference reach
        ``mark_inner_ref`` with unscaled scatter when set, so the longer
        reach and the more precise shells leave it where it was."""
        f = defn.fortify
        weapons = [data.WEAPONS[w] for w in defn.weapons]
        rng = max((w.range_px for w in weapons if w.targets_ground), default=0.0)
        upg = self.upgrade_factor(pid, defn.role, "range_mult")
        outer = rng * upg * f.mark_range_mult
        if long_shell:
            outer *= (data.SHIP_LONG_MARK_RANGE if defn.naval      # ships: only +50 %
                      else data.SHELL_LONG_MARK_RANGE)  # long-range shells (section 35)
        inner = max([f.min_range_px] + [w.min_range_px for w in weapons if w.targets_ground])
        if f.mark_inner_ref > 0.0:
            ref, spread = rng * upg * f.mark_inner_ref, radius
        else:
            ref, spread = outer, radius * f.mark_precision
            if long_shell:
                spread *= data.SHELL_LONG_PRECISION
        if spread > 0.0 and ref > 0.0:
            # d - spread * (1 + scatter * d / ref) >= inner, solved for d
            inner = (inner + spread) / max(0.5, 1.0 - spread * f.mark_scatter / ref)
        return inner, outer

    def mark_rings(self, mark: dict) -> dict:
        """Range rings drawn around ``mark`` for its owner (section 13):
        ``{"inner": px, "outer": px}`` - a fortified artillery of the owner
        whose centre is between the two distances from the mark's centre
        can bombard it (``{"inner": 0, "outer": 0}`` without an artillery
        type, e.g. a faction without one)."""
        pid = mark["pid"]
        if not 0 <= pid < len(self.players):
            return {"inner": 0.0, "outer": 0.0, "outer_levels": [0.0, 0.0]}
        faction = self.players[pid].faction
        best = (0.0, 0.0)
        for role in data.faction_units(faction):
            d = data.unit_def(faction, role)
            f = d.fortify
            if f is None or f.mark_range_mult <= 0.0:
                continue
            rings = self._artillery_rings(
                pid, d, float(mark.get("radius", 0.0)),
                long_shell=(d.shells and self.has_upgrade(pid, "advanced_shells")))
            if rings[1] > best[1]:
                best = rings
        # plateaus (section 45): the outer ring for an artillery standing 1 /
        # 2 levels above the mark (the UI may draw them faintly)
        return {"inner": best[0], "outer": best[1],
                "outer_levels": [best[1] * k for k in data.ELEV_RANGE_MULT[1:]]}

    def artillery_can_fire_at_mark(self, uid, mark_id=None) -> Tuple[bool, str]:
        """May artillery ``uid`` bombard mark ``mark_id`` (None: the nearest
        own mark it can reach) now?  ``(ok, reason)``; reasons: ``"Not
        artillery"``, ``"No mark"``, ``"Fortify first"``, ``"Out of range -
        place between the rings and fortify"``."""
        ok, reason, _m = self._mark_check(self.get(uid), mark_id)
        return ok, reason

    def mark_for(self, uid, mark_id=None) -> Optional[dict]:
        """The mark artillery ``uid`` would bombard (see
        :meth:`artillery_can_fire_at_mark`), or None."""
        ok, _reason, m = self._mark_check(self.get(uid), mark_id)
        return m if ok else None

    def _mark_check(self, u: Optional[Entity], mark_id) -> Tuple[bool, str, Optional[dict]]:
        if not self.is_artillery(u):
            return False, "Not artillery", None
        if mark_id is not None:
            m = self.mark_by_id(mark_id)
            marks = [m] if m is not None and m["pid"] == u.owner else []
        else:
            marks = self.marks_of(u.owner)
        if not marks:
            return False, "No mark", None
        if not u.mark_ready:
            if u.defn.fortify.mark_when == "mobile":
                return False, "Unfortify first", None
            return False, FORTIFY_FIRST_REASON, None
        best = None
        bestd = 1e18
        for m in marks:
            inner, outer = self._artillery_rings(u.owner, u.defn, m["radius"], u.shell_long)
            if self.levels is not None:
                # high ground (section 45): the outer ring reaches further
                # down; the inner one (dead zone) stays
                outer *= u.elev_mult_level(self.level_px(m["x"], m["y"]))
            d = math.hypot(m["x"] - u.x, m["y"] - u.y)
            if inner <= d <= outer and d < bestd:
                best, bestd = m, d
        if best is None:
            return False, MARK_RANGE_REASON, None
        return True, "", best

    def cmd_fire_at_mark(self, ids, mark_id=None) -> int:
        """FIRE AT MARK: fortified artillery of ``ids`` bombards mark
        ``mark_id`` (None: each the nearest own mark between its rings) -
        order ``"bombard"``: every shell lands at a random point inside the
        mark (plus some scatter at long range) and hurts whatever is there,
        own units too, until STOP / a new order / undeploying or the mark is
        gone.  Artillery that cannot (not fortified, out of the rings) is
        skipped with one ``cannot_move`` notice naming the reason.  Returns
        the number of artillery units bombarding."""
        n = 0
        refused: List[Tuple[Unit, str]] = []
        for u in self._units(ids):
            if not self.is_artillery(u):
                continue
            ok, reason, m = self._mark_check(u, mark_id)
            if not ok:
                refused.append((u, reason))
                continue
            u.clear_orders(self)
            u.order = "bombard"
            u.mark_id = m["id"]
            u.attack_force = True
            u.hold_fire = False
            n += 1
        if refused:
            u, reason = refused[0]
            self.emit("cannot_move", pid=u.owner, id=u.id, ids=[r[0].id for r in refused],
                      reason=reason)
        return n

    def fire_at_point(self, shooter: Entity, weapon: data.WeaponDef, x: float, y: float,
                      mark: Optional[dict] = None) -> None:
        """Fire one shot of ``weapon`` at the ground point (x, y) (force
        attack / artillery bombardment, section 13): a non-homing projectile
        whose impact hurts every side (``Projectile.force``).  On a ``mark``
        the shell lands at a random point inside the mark's circle (the
        circle grows by ``FortifyDef.mark_scatter`` at the full reach) and
        splashes ``FortifyDef.mark_splash`` px at least."""
        splash = None
        if mark is not None:
            f = shooter.defn.fortify
            reach = shooter.mark_range(weapon) or 1.0
            if self.levels is not None:
                reach *= shooter.elev_mult_level(self.level_px(x, y))     # section 45
            d = math.hypot(x - shooter.x, y - shooter.y)
            spread = (mark["radius"] * (1.0 + f.mark_scatter * min(1.0, d / reach))
                      * f.mark_precision)       # section 14: 25 % more precise
            if shooter.kind == "unit" and shooter.shell_long:
                spread *= data.SHELL_LONG_PRECISION     # long-range shells (section 35)
            if self.storm_on:
                spread *= data.STORM_MARK_SPREAD_MULT   # sandstorm (section 27)
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            r = spread * math.sqrt(self.rng.random())
            x, y = x + math.cos(ang) * r, y + math.sin(ang) * r
            minr = shooter.ground_min_range() if shooter.kind == "unit" else 0.0
            dx, dy = x - shooter.x, y - shooter.y
            dd = math.hypot(dx, dy)
            if 0.0 < minr and dd < minr:
                # never into the own dead zone (G4): pushed out to its edge
                if dd < 1e-6:
                    dx, dy = mark["x"] - shooter.x, mark["y"] - shooter.y
                    dd = max(1e-6, math.hypot(dx, dy))
                x, y = shooter.x + dx * minr / dd, shooter.y + dy * minr / dd
            x, y = self.clamp_point(x, y)
            splash = max(weapon.splash, f.mark_splash)
        if mark is None and weapon.scatter > 0.0:
            x, y = self.scatter_point(x, y, weapon.scatter)         # (section 76: mortar)
        ang = math.atan2(y - shooter.y, x - shooter.x)
        if shooter.kind == "building":
            r0, z0 = _BUILDING_MUZZLE.get(shooter.role, (14.0, 40.0))
        else:
            r0 = shooter.defn.radius * 0.8
            z0 = shooter.z + 8.0
        mx = shooter.x + math.cos(ang) * r0
        my = shooter.y + math.sin(ang) * r0
        dmg = weapon.damage * shooter.damage_for(weapon)
        blast = 1.0
        if shooter.kind == "unit" and shooter.defn.shells:
            if shooter.shell_long:
                splash = 0.0                # long-range shells have no blast (section 35)
            elif self.has_upgrade(shooter.owner, "advanced_shells"):
                blast = data.SHELL_BLAST_SPLASH
                splash = ((weapon.splash if splash is None else splash)
                          * data.SHELL_BLAST_RADIUS)
        for k in range(max(1, weapon.burst)):
            off = (k - (weapon.burst - 1) / 2.0) * 5.0
            px = mx - math.sin(ang) * off
            py = my + math.cos(ang) * off
            proj = Projectile(px, py, z0, weapon, shooter.owner, None, x, y, 0.0, dmg,
                              shooter.id, force=True, splash=splash)
            proj.blast_mult = blast
            if weapon.projectile == "shell":
                proj.speed *= shooter.upgrade_shell_speed
            self.projectiles.append(proj)
        self.emit("shot", x=shooter.x, y=shooter.y, tx=x, ty=y, weapon=weapon.id,
                  owner=shooter.owner, z=shooter.z, tz=0.0, id=shooter.id, ground=True,
                  mark=mark["id"] if mark is not None else None)
        if shooter.kind == "unit" and (shooter.defn.stealth is not None
                                       or shooter.defn.outpost is not None):
            shooter.shot_fired(self)

    # engineer: field repair and sabotage -----------------------------------------
    def field_repairable(self, v: Optional[Entity], eng: Optional[Unit] = None) -> bool:
        """Is ``v`` a damaged own ground vehicle ``eng`` (an engineer) may repair?"""
        if (v is None or not v.alive or v.kind != "unit" or v.defn.category != "vehicle"
                or v.hp >= v.max_hp - 1e-6 or v.carried_by is not None):
            return False
        if eng is None:
            return True
        return eng.defn.can_field_repair and eng.owner == v.owner and eng is not v

    def find_field_repair_target(self, eng: Unit) -> Optional[Unit]:
        """Closest damaged own ground vehicle within the engineer's sight."""
        best = None
        bestd = 1e18
        sight = self.sight_px_of(eng)
        for e in self._query(eng.x, eng.y, sight):
            if not self.field_repairable(e, eng):
                continue
            d = math.hypot(e.x - eng.x, e.y - eng.y)
            if d <= sight and d < bestd:
                best, bestd = e, d
        return best

    def cmd_field_repair(self, eng_ids, uid) -> int:
        """Engineers walk to an own damaged ground vehicle and repair it
        (``field_repair_rate`` hp/s, free).  Returns the number sent."""
        v = self.get(uid)
        n = 0
        for u in self._units(eng_ids):
            if not self.field_repairable(v, u):
                continue
            u.clear_orders(self)
            u.order = "field_repair"
            u.fix_id = v.id
            u.fix_state = "to_site"
            n += 1
        return n

    def cmd_sabotage(self, eng_ids, bid) -> int:
        """Engineers walk next to a visible enemy building and plant a charge
        (``SabotageDef.plant_time`` s standing within its reach).  Returns the
        number sent."""
        b = self.get(bid)
        if b is None or b.kind != "building" or not b.alive:
            return 0
        n = 0
        for u in self._units(eng_ids):
            if (not u.defn.can_sabotage or self.allied(u.owner, b.owner)
                    or not self.is_visible_to(b, u.owner)):
                continue
            u.clear_orders(self)
            u.order = "sabotage"
            u.sabotage_id = b.id
            u.sabotage_t = 0.0
            u.tries = 0
            n += 1
        return n

    # -- Sand Mutant (ARCHITECTURE.md section 21) ------------------------------
    def cmd_dig(self, ids, on: Optional[bool] = None) -> int:
        """DIG: dig in / climb out (``None`` toggles each).  Returns the number
        of units that started."""
        n = 0
        for u in self._units(ids):
            if u.defn.dig is None:
                continue
            want = (u.dig_state not in ("dug", "digging")) if on is None else bool(on)
            if u.start_dig(self, want):
                n += 1
        return n

    def cmd_knife(self, ids) -> int:
        """KNIFE: rush the nearest visible enemy infantry (up to 5 in a row)."""
        return sum(1 for u in self._units(ids) if u.start_knife(self))

    def cmd_remote_charge(self, ids, tid) -> int:
        """Walk to a visible ground vehicle (any owner) and set the remote charge."""
        t = self.get(tid)
        if (t is None or t.kind != "unit" or not t.alive or t.is_infantry or t.is_air
                or t.defn.is_object or t.carried_by is not None):
            return 0
        n = 0
        for u in self._units(ids):
            if (u.defn.remote_charge is None or t is u
                    or not self.is_visible_to(t, u.owner)):
                continue
            u.clear_orders(self)
            if u.dig_state == "dug":
                u.dig_state = ""
            u.order = "remote_plant"
            u.remote_target = t.id
            u.remote_t = 0.0
            u.knife_repath = 0.0
            n += 1
        return n

    def cmd_detonate(self, ids) -> int:
        """DETONATE: set off the remote charges (within range of the mutant)."""
        return sum(1 for u in self._units(ids)
                   if u.defn.remote_charge is not None and u.detonate_remote(self))

    # -- neutral fortified ruins (ARCHITECTURE.md section 22) ----------------------
    def _make_sites(self) -> None:
        """Pick a few of the map's destroyed buildings as occupiable sites
        (deterministic per seed; never near a start).  Low (2x2) holds 5,
        mid (3x2) 8, high (3x3) 12 infantry."""
        m = self.map
        rng = random.Random(self.seed * 104729 + 31)
        starts = [(sx + 1.5, sy + 1.5) for sx, sy in m.start_positions[:m.num_players]]
        pools = {"low": [], "mid": [], "high": []}
        for r in m.ruins:
            cx, cy = r.tx + r.w / 2.0, r.ty + r.h / 2.0
            if any(math.hypot(cx - sx, cy - sy) < data.SITE_KEEP_CLEAR for sx, sy in starts):
                continue
            if r.w >= 3 and r.h >= 3:
                pools["high"].append(r)
            elif r.w >= 3 and r.h >= 2:
                pools["mid"].append(r)
            elif r.w >= 2 and r.h >= 2:
                pools["low"].append(r)
        foot = {"low": (2, 2), "mid": (3, 2), "high": (3, 3)}
        quota = data.SITE_QUOTA.get(m.width, (2, 1, 1))
        self.sites = []
        for kind, n in zip(("low", "mid", "high"), quota):
            pool = list(pools[kind])
            rng.shuffle(pool)
            for r in pool[:n]:
                fw, fh = foot[kind]
                self.sites.append({"id": len(self.sites) + 1, "kind": kind, "tx": r.tx,
                                   "ty": r.ty, "w": fw, "h": fh, "bid": None})
        # old-world landmarks (generator 4+, section 46): after the ruins,
        # without touching their random stream
        self._make_landmark_sites()
        if getattr(self, "pf", None) is not None:
            self._index_landmarks()

    def _hq_site(self, b) -> dict:
        return {"id": -b.id, "kind": "hq", "tx": b.tx, "ty": b.ty, "w": b.w, "h": b.h,
                "bid": b.id}

    def site(self, sid) -> Optional[dict]:
        if isinstance(sid, int) and sid < 0:        # an own main building (garrison)
            b = self.entities.get(-sid)
            if b is not None and b.kind == "building" and b.alive and b.defn.garrison:
                return self._hq_site(b)
            return None
        for st in self.sites:
            if st["id"] == sid:
                return st
        return None

    def site_of_building(self, bid: int) -> Optional[dict]:
        hb = self.entities.get(bid)
        if hb is not None and hb.kind == "building" and hb.role == "main_building":
            return self._hq_site(hb)
        for st in self.sites:
            if st["bid"] == bid:
                return st
        return None

    def site_at(self, x: float, y: float, pid: Optional[int] = None) -> Optional[dict]:
        """The FREE (unoccupied) site whose footprint covers the px point;
        with ``pid``: free as that player knows it (:meth:`site_known`: a
        capture / evacuation under the fog does not show)."""
        tx, ty = int(x // TILE), int(y // TILE)
        for st in self.sites:
            if not (st["tx"] <= tx < st["tx"] + st["w"] and st["ty"] <= ty < st["ty"] + st["h"]):
                continue
            if pid is None or st["kind"] == "hq":
                if st["bid"] is None:
                    return st
            elif self.site_known(st, pid)["holder"] is None:
                return st
        return None

    # -- what each player knows of the sites (fog of war, section 46) ----------------
    def _site_mems(self) -> List[dict]:
        """:attr:`site_memory`, one dict per player (grown as needed)."""
        mems = getattr(self, "site_memory", None)
        if mems is None:
            mems = self.site_memory = []
        while len(mems) < len(self.players):
            mems.append({})
        return mems

    def _site_seen(self, st: dict, vis) -> bool:
        """Is any tile of site ``st`` in the visibility mask ``vis`` (like a
        building: then its garrison building is seen too)?"""
        W = self.map.width
        for y in range(st["ty"], st["ty"] + st["h"]):
            row = y * W
            for x in range(st["tx"], st["tx"] + st["w"]):
                if vis[row + x]:
                    return True
        return False

    def _site_state(self, st: dict) -> dict:
        """The live ``holder`` (pid or None), ``uranium`` and ``loot`` of ``st``."""
        b = self.entities.get(st["bid"]) if st["bid"] is not None else None
        return {"holder": b.owner if b is not None else None,
                "uranium": int(st.get("uranium", 0) or 0), "loot": int(st.get("loot", 0) or 0)}

    def _remember_sites(self) -> None:
        """After the fog pass: every player's memory of the sites they see."""
        if not self.sites or not self.fog_of_war:
            return
        mems = self._site_mems()
        for pid, p in enumerate(self.players):
            vis = p.visible
            mem = mems[pid]
            for st in self.sites:
                if st["kind"] != "hq" and self._site_seen(st, vis):
                    mem[st["id"]] = self._site_state(st)

    def site_known(self, st: dict, pid: Optional[int]) -> dict:
        """Site ``st`` as player ``pid`` knows it: ``holder`` (pid or None),
        ``uranium`` (loads, nuclear) and ``loot`` (oil, military) - live while
        the player sees it (or the fog is off / ``pid`` is None), else
        as last seen (never seen: free with the initial stock).  Every UI
        decision about a site (model, label, hover plate, cursor, right-click
        plan) goes through this.  Do not modify the returned dict."""
        if (pid is None or not self.fog_of_war or st["kind"] == "hq"
                or not 0 <= pid < len(self.players)):
            return self._site_state(st)
        if self._site_seen(st, self.players[pid].visible):
            return self._site_state(st)
        mems = getattr(self, "site_memory", None) or ()
        snap = mems[pid].get(st["id"]) if pid < len(mems) else None
        if snap is None:
            snap = {"holder": None,
                    "uranium": int(data.URANIUM_PER_SITE) if st["kind"] == "nuclear" else 0,
                    "loot": int(data.MILITARY_LOOT) if st["kind"] == "military" else 0}
        return snap

    def _site_memory_to_dict(self) -> List[list]:
        """Per player: ``[site id, holder, uranium, loot]`` rows (JSON-safe)."""
        if not self.sites:
            return []
        return [[[int(sid), k["holder"], int(k["uranium"]), int(k["loot"])]
                 for sid, k in sorted(mem.items())] for mem in self._site_mems()]

    def _site_memory_from_dict(self, d: dict) -> None:
        """Restore :attr:`site_memory` (``d["site_memory"]``; old saves: none,
        every unseen site then shows as generated)."""
        n = len(self.players)
        self.site_memory = [{} for _ in range(n)]
        saved = d.get("site_memory")
        if not isinstance(saved, list):
            return
        for pid, rows in enumerate(saved[:n]):
            if not isinstance(rows, list):
                continue
            for row in rows:
                try:
                    sid, holder, ur, loot = row
                    self.site_memory[pid][int(sid)] = {
                        "holder": int(holder) if holder is not None else None,
                        "uranium": int(ur), "loot": int(loot)}
                except (TypeError, ValueError):
                    continue

    @staticmethod
    def site_rect_px(st: dict) -> Tuple[float, float, float, float]:
        return (st["tx"] * TILE, st["ty"] * TILE, (st["tx"] + st["w"]) * TILE,
                (st["ty"] + st["h"]) * TILE)

    def site_capacity(self, st: dict) -> int:
        if st["kind"] == "hq":
            return self.entities[st["bid"]].defn.garrison
        return data.building_def(self.players[0].faction, "garrison_" + st["kind"]).garrison

    def site_spot(self, st: dict, u: Unit) -> Optional[Tuple[float, float]]:
        """A walkable tile next to the site's footprint, the nearest to ``u``."""
        best, bd = None, 1e18
        x0, y0, w, h = st["tx"], st["ty"], st["w"], st["h"]
        for ty in range(y0 - 1, y0 + h + 1):
            for tx in range(x0 - 1, x0 + w + 1):
                if x0 <= tx < x0 + w and y0 <= ty < y0 + h:
                    continue
                if not self.map.in_bounds(tx, ty) or not self.pf.passable(tx, ty):
                    continue
                if self.building_grid[ty * self.map.width + tx]:
                    continue
                px, py = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                d = math.hypot(px - u.x, py - u.y)
                if d < bd:
                    best, bd = (px, py), d
        return best

    def cmd_garrison(self, ids, sid: int) -> int:
        """Infantry walk to site ``sid`` (a free one, or one their side holds
        that still has room) and get in.  Returns the number sent."""
        st = self.site(sid)
        if st is None:
            return 0
        hq = st["kind"] == "hq"
        units = [u for u in self._units(ids)
                 if ((u.is_infantry and not u.defn.is_object)
                     or (hq and u.defn.can_build and u.defn.category == "vehicle"))
                 and u.carried_by is None]
        if not units:
            return 0
        b = self.entities.get(st["bid"]) if st["bid"] is not None else None
        pid = units[0].owner
        if b is not None and b.owner != pid:
            self.emit("cannot_move", pid=pid, ids=[u.id for u in units],
                      reason="The enemy holds it - destroy it first")
            return 0
        if hq:
            inf = [u for u in units if u.is_infantry]
            dz = [u for u in units if not u.is_infantry]
            if inf and dz:                     # infantry places and the bulldozer slot
                return (self.cmd_garrison([u.id for u in inf], sid)
                        + self.cmd_garrison([u.id for u in dz], sid))
        dozers = hq and not units[0].is_infantry
        if dozers:
            units = units[:1]
            room = b.dozer_room
            if room <= 0:
                self.emit("cannot_move", pid=pid, ids=[u.id for u in units],
                          reason="The bulldozer slot is taken")
                return 0
        else:
            room = self.site_capacity(st) - (
                sum(1 for p in b.passengers if p.is_infantry) if b is not None else 0)
        pending = sum(1 for e in self.entities.values()
                      if e.kind == "unit" and e.garrison_site == sid and e.owner == pid
                      and (not hq or e.is_infantry != dozers))
        if room - pending <= 0:
            self.emit("cannot_move", pid=pid, ids=[u.id for u in units], reason="It is full")
            return 0
        units.sort(key=lambda u: math.hypot(u.x - (st["tx"] + st["w"] / 2) * TILE,
                                            u.y - (st["ty"] + st["h"] / 2) * TILE))
        n = 0
        for u in units[:room - pending]:
            u.clear_orders(self)
            if u.dig_state == "dug":
                u.dig_state = ""
            u.order = "garrison"
            u.garrison_site = sid
            u.tries = 0
            n += 1
        return n

    def enter_site(self, u: Unit, st: dict) -> bool:
        """``u`` steps into the site: the first one turns the ruin into a
        garrison building of its owner (:attr:`Building.passengers` holds the
        garrison); False when it is held by the enemy or full."""
        b = self.entities.get(st["bid"]) if st["bid"] is not None else None
        if b is not None and (b.owner != u.owner or (
                b.garrison_room <= 0 if u.is_infantry else b.dozer_room <= 0)):
            return False
        if b is None:
            b = self.spawn_building(u.owner, "garrison_" + st["kind"], st["tx"], st["ty"])
            st["bid"] = b.id
            if st.get("landmark") is not None:
                # an old-world landmark (section 46): its holder gets the bonus
                p = self.players[u.owner]
                p.stats["landmarks_taken"] = p.stats.get("landmarks_taken", 0) + 1
                self.emit("garrison_taken", pid=u.owner, id=b.id, role=b.role, x=b.x, y=b.y,
                          landmark=st["kind"])
                loot = int(st.get("loot", 0))
                if loot > 0:
                    # the military base's cache: once, to the first taker
                    # (like refunds, not capped by the oil storage)
                    st["loot"] = 0
                    p.oil += loot
                    p.stats["loot_oil"] = p.stats.get("loot_oil", 0) + loot
                    self.emit("loot_cache", pid=u.owner, id=b.id, x=b.x, y=b.y, oil=loot,
                              site=st["id"])
            else:
                self.emit("garrison_taken", pid=u.owner, id=b.id, role=b.role, x=b.x, y=b.y)
        elif st["kind"] == "hq" and getattr(u, "uranium", 0) and b.complete:
            self.deliver_uranium(u, b)          # a carrier hides in its main building
        u.clear_orders(self)
        u.release_dock(self)
        self.entities.pop(u.id, None)
        self._buckets_dirty = True
        u.carried_by = b.id
        u.x, u.y = b.x, b.y
        u.target_id = None
        b.passengers.append(u)
        self.emit("garrison_enter", pid=u.owner, id=b.id, unit=u.id, role=u.role, x=b.x, y=b.y,
                  count=len(b.passengers))
        return True

    def _release_site(self, b: Building) -> None:
        st = self.site_of_building(b.id)
        if st is not None:
            st["bid"] = None

    def _garrison_level(self, b: Building) -> Optional[int]:
        """Level the garrison of ``b`` gets out on (plateaus, section 45: a
        ruin on a hill does not let it out at the foot of the cliff); None
        on flat maps."""
        return self.level_px(b.x, b.y) if self.levels is not None else None

    def _garrison_exit_spots(self, b: Building, n: int):
        ring = max(b.w, b.h) * TILE / 2.0 + 0.9 * TILE
        for i in range(n):
            ang = (i / max(n, 1)) * 2.0 * math.pi + 0.4
            yield ang, (b.x + math.cos(ang) * ring, b.y + math.sin(ang) * ring)

    def cmd_evacuate(self, bid: int) -> int:
        """EVACUATE: the garrison of building ``bid`` gets out; the empty
        building turns back into a neutral site.  Returns the number out."""
        b = self.entities.get(bid)
        if b is None or b.kind != "building" or not b.alive or not b.passengers:
            return 0
        riders, b.passengers = b.passengers, []
        n = len(riders)
        out = 0
        lv = self._garrison_level(b)
        for p, (ang, (sx, sy)) in zip(riders, self._garrison_exit_spots(b, n)):
            spot = self.bail_spot(sx, sy, p, max_radius=8, level=lv) or (sx, sy)
            self._place_passenger(p, spot, ang)
            out += 1
        if out:
            self.emit("unload", pid=b.owner, id=b.id, unit=riders[0].id, role=riders[0].role,
                      x=b.x, y=b.y, infantry=True, count=out, ground=True,
                      ids=[p.id for p in riders])
        self._release_empty_garrison(b)
        return out

    def _release_empty_garrison(self, b: Building) -> None:
        """No garrison left: the building goes away, the ruin is neutral again."""
        if b.passengers or not b.alive or not b.role.startswith("garrison_"):
            return
        b.alive = False
        self._unregister_building(b)
        self.entities.pop(b.id, None)
        self._buckets_dirty = True
        self._release_site(b)
        self.emit("garrison_left", pid=b.owner, id=b.id, role=b.role, x=b.x, y=b.y)

    def _garrison_collapse(self, b: Building, riders: List[Unit]) -> None:
        """The garrison building was destroyed: the occupants get out hurt
        (like a destroyed Patrol Jeep's riders) and the ruin is neutral again."""
        self._release_site(b)
        n = len(riders)
        lv = self._garrison_level(b)
        for p, (ang, (sx, sy)) in zip(riders, self._garrison_exit_spots(b, n)):
            spot = self.bail_spot(sx, sy, p, max_radius=10, level=lv) or (sx, sy)
            p.hp = max(1.0, p.hp * (1.0 - data.BAIL_OUT_HP_LOSS))
            self._place_passenger(p, spot, ang)
        if riders:
            self.emit("unload", pid=b.owner, id=b.id, unit=riders[0].id, role=riders[0].role,
                      x=b.x, y=b.y, infantry=True, count=n, ground=True, bailout=True,
                      ids=[p.id for p in riders])

    def _garrison_tick(self, b: Building, dt: float) -> None:
        """The occupants shoot out of the building with their own weapons."""
        b.garrison_t -= dt
        scan = b.garrison_t <= 0.0
        if scan:
            b.garrison_t += 0.3
        rate = b.defn.engineer_repair
        if rate > 0.0 and b.complete:
            # engineers inside repair the building and a hidden bulldozer; more
            # engineers work faster
            eng = sum(1 for p in b.passengers if p.role == "engineer")
            if eng:
                step = rate * eng * dt
                b.hp = min(b.max_hp, b.hp + b.max_hp * step)
                for p in b.passengers:
                    if not p.is_infantry:
                        p.hp = min(p.max_hp, p.hp + p.max_hp * step * 2.0)
        for p in b.passengers:
            p.x, p.y = b.x, b.y
            if not p.weapons:
                continue
            t = self.get(p.target_id) if p.target_id is not None else None
            if scan:
                if (t is None or not t.alive or self.allied(t.owner, p.owner)
                        or not self.is_visible_to(t, p.owner)
                        or gap(p, t) > p.reach_vs(self, t)):
                    t = self.find_target(p)
                    p.target_id = t.id if t is not None else None
                    p.auto_target = True
            if t is not None:
                p.angle = math.atan2(t.y - p.y, t.x - p.x)
            p.update_weapons(self, dt, can_fire=True)

    # -- old-world landmarks (ARCHITECTURE.md section 46) -----------------------------
    def _make_landmark_sites(self) -> None:
        """One garrison site per map landmark (generator 4+), appended after
        the ruin sites (never touches their random stream): kind = the
        landmark's kind (building role ``"garrison_" + kind``), footprint =
        its core.  Nuclear plants hold ``"uranium"`` loads, military bases a
        one-time ``"loot"`` cache."""
        for lm in getattr(self.map, "landmarks", ()):
            sx, sy, sw, sh = lm.site
            assert (sw, sh) == tuple(data.LANDMARK_FOOTPRINT[lm.kind]), lm
            st = {"id": len(self.sites) + 1, "kind": lm.kind, "tx": sx, "ty": sy,
                  "w": sw, "h": sh, "bid": None, "landmark": lm.id}
            if lm.kind == "nuclear":
                st["uranium"] = int(lm.uranium or data.URANIUM_PER_SITE)
            elif lm.kind == "military":
                st["loot"] = int(data.MILITARY_LOOT)
            self.sites.append(st)

    def _index_landmarks(self) -> None:
        """Rebuild the derived (unsaved) landmark caches from ``sites``: the
        landmark sites, the radiation zones of the nuclear plants and their
        static A* cost (``PathFinder.add_static_cost``).  Called after the
        sites are made / restored."""
        self._lm_sites = [st for st in self.sites if st.get("landmark") is not None]
        self._station_sites = [st for st in self._lm_sites if st["kind"] == "station"]
        self._rail_tick = -1
        self._rail_boost = []
        zones = []
        lms = getattr(self.map, "landmarks", ())
        for st in self._lm_sites:
            if st["kind"] != "nuclear":
                continue
            lid = st["landmark"]
            lm = lms[lid] if isinstance(lid, int) and 0 <= lid < len(lms) else None
            r = float(lm.radius) if lm is not None and lm.radius > 0 else \
                data.RAD_RADIUS.get(self.map.width) or data.RAD_RADIUS[
                    min(data.RAD_RADIUS, key=lambda s: (abs(s - self.map.width), s))]
            cx, cy = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
            zones.append((st["id"], cx, cy, r * TILE, r * TILE * data.RAD_CORE))
        self._rad_zones = zones
        pf = getattr(self, "pf", None)
        if pf is None:
            return
        pf.clear_static_cost()
        m = self.map
        for (_sid, cx, cy, r, core) in zones:
            n = int(r // TILE) + 1
            ctx, cty = int(cx // TILE), int(cy // TILE)
            for ty in range(cty - n, cty + n + 1):
                for tx in range(ctx - n, ctx + n + 1):
                    if not m.in_bounds(tx, ty):
                        continue
                    d = math.hypot((tx + 0.5) * TILE - cx, (ty + 0.5) * TILE - cy)
                    if d <= r:
                        pf.add_static_cost(tx, ty, data.RAD_PATH_COST * (2.0 if d <= core else 1.0))

    def landmark_sites(self) -> List[dict]:
        """The garrison sites made from the map's landmarks (section 46)."""
        return [st for st in self.sites if st.get("landmark") is not None]

    def _landmark_site(self, bid_or_sid, sid=None) -> Optional[dict]:
        """The landmark site held by building ``bid_or_sid``, else the
        landmark site with that id (None if neither); ``sid``: by site id
        only (site and entity ids overlap early in a game)."""
        if sid is not None:
            for st in self.sites:
                if st["id"] == sid and st.get("landmark") is not None:
                    return st
            return None
        if bid_or_sid is None:
            return None
        e = self.entities.get(bid_or_sid)
        if e is not None and e.kind == "building":
            for st in self.sites:
                if st["bid"] == e.id:
                    return st if st.get("landmark") is not None else None
        for st in self.sites:
            if st["id"] == bid_or_sid and st.get("landmark") is not None:
                return st
        return None

    #: the holder's bonus per landmark kind (HUD / hover text)
    LANDMARK_BONUS = {
        "military": "Mounted autocannon while held; loot cache for the first taker",
        "station": "Holder's ground units +25% speed on railways",
        "airport": "Holder's helicopters rearm here and are repaired for free",
        "hospital": "Heals the holder's infantry within 6 tiles and inside",
        "nuclear": "Radiation hurts every ground unit nearby; uranium: +200 energy per load",
    }

    def landmark_info(self, bid_or_sid=None, sid=None) -> Optional[dict]:
        """HUD / hover data of a landmark (by its garrison building id or its
        site id; ``sid=``: by site id only): ``kind``, ``name``, ``bonus``
        (text), ``uranium`` (loads left, nuclear only), ``loot`` (oil,
        military only), ``radius_px`` (radiation, nuclear only), ``holder``
        (pid or None), ``site`` (id), ``capacity``; None if it is no
        landmark.  (Live values: the UI under the fog uses :meth:`site_known`.)"""
        st = self._landmark_site(bid_or_sid, sid)
        if st is None:
            return None
        kind = st["kind"]
        b = self.entities.get(st["bid"]) if st["bid"] is not None else None
        defn = data.building_def(self.players[0].faction, "garrison_" + kind)
        radius = None
        for (sid, _x, _y, r, _c) in getattr(self, "_rad_zones", ()):
            if sid == st["id"]:
                radius = r
        return {"kind": kind, "name": defn.name, "bonus": self.LANDMARK_BONUS.get(kind, ""),
                "uranium": int(st.get("uranium", 0)) if kind == "nuclear" else None,
                "loot": int(st.get("loot", 0)) if kind == "military" else None,
                "radius_px": radius, "holder": b.owner if b is not None else None,
                "site": st["id"], "capacity": defn.garrison}

    def _landmark_tick(self, dt: float) -> None:
        """Holder bonuses of the landmarks (section 46): hospitals heal own
        infantry around and inside every ``HOSPITAL_EVERY`` s, airports repair
        own landed aircraft.  (Rail boost: :meth:`speed_mult_at`; radiation:
        :meth:`_update_radiation`.)"""
        every = max(1, int(round(data.HOSPITAL_EVERY / SIM_DT)))
        heal_now = self.tick % every == 0
        pulse = max(1, int(round(data.HOSPITAL_PULSE / SIM_DT)))
        for st in self._lm_sites:
            kind = st["kind"]
            if st["bid"] is None or kind not in ("hospital", "airport"):
                continue
            b = self.entities.get(st["bid"])
            if b is None or not b.alive:
                continue
            if kind == "hospital":
                if heal_now:
                    self._hospital_heal(b, every * dt, self.tick % pulse < every)
            else:
                a = self.entities.get(b.docked_id) if b.docked_id is not None else None
                if (a is not None and a.kind == "unit" and a.alive and a.owner == b.owner
                        and a.dock_id == b.id and a.hp < a.max_hp
                        and a.z <= a.target_altitude() + 0.5):
                    a.hp = min(a.max_hp, a.hp + a.max_hp * data.AIRPORT_REPAIR * dt)
                    if a.hp >= a.max_hp - 1e-6:
                        a.hp = a.max_hp
                        self.emit("repair_finished", pid=a.owner, id=a.id, station=b.id,
                                  x=a.x, y=a.y, airport=True)

    def airport_repairs(self, pad: Optional[Entity], u: Unit) -> bool:
        """Does held airport ``pad`` still repair aircraft ``u`` landed on it?
        (it then stays on the pad until it is whole)"""
        return (pad is not None and pad.kind == "building" and pad.role == "garrison_airport"
                and pad.alive and pad.owner == u.owner and u.hp < u.max_hp - 1e-6)

    def _hospital_heal(self, b: Building, dt: float, pulse: bool) -> None:
        """Hospital ``b`` heals its holder's infantry within HOSPITAL_RADIUS
        of the footprint and its garrison inside."""
        healed = []
        amount = data.HOSPITAL_HEAL * dt
        for p in b.passengers:
            if p.is_infantry and p.hp < p.max_hp:
                p.hp = min(p.max_hp, p.hp + data.HOSPITAL_HEAL_INSIDE * dt)
        r = data.HOSPITAL_RADIUS * TILE
        rect = b.rect_px()
        for e in self._query(b.x, b.y, r + max(b.w, b.h) * TILE):
            if (e.kind != "unit" or not e.alive or e.owner != b.owner or not e.is_infantry
                    or e.defn.is_object or e.carried_by is not None or e.hp >= e.max_hp):
                continue
            if point_rect_dist(e.x, e.y, *rect) > r:
                continue
            e.hp = min(e.max_hp, e.hp + amount)
            healed.append(e.id)
        if healed and pulse:
            self.emit("hospital_heal", pid=b.owner, id=b.id, targets=healed, x=b.x, y=b.y)

    def _update_rail_boost(self) -> None:
        """Which players hold a train station (rail boost), once per tick."""
        boost = [False] * len(self.players)
        for st in self._station_sites:
            b = self.entities.get(st["bid"]) if st["bid"] is not None else None
            if b is not None and b.alive and 0 <= b.owner < len(boost):
                boost[b.owner] = True
        self._rail_boost = boost
        self._rail_tick = self.tick

    def rail_boost(self, pid: int) -> bool:
        """Does ``pid`` hold a train station (its ground units drive
        ``RAIL_HOLDER_MULT`` faster on railways)?"""
        if not self._station_sites:
            return False
        if self._rail_tick != self.tick:
            self._update_rail_boost()
        return 0 <= pid < len(self._rail_boost) and self._rail_boost[pid]

    # -- radiation ------------------------------------------------------------------
    @staticmethod
    def _rad_strength(d: float, r: float, core: float) -> float:
        """Radiation strength at distance ``d`` from a source of radius ``r``
        (full inside ``core``, linear to 0 at the edge)."""
        if d <= core:
            return 1.0
        if d >= r:
            return 0.0
        return (r - d) / max(1e-6, r - core)

    def _crate_zone(self, c: dict) -> Tuple[float, float, float, float]:
        r = data.CRATE_RAD_RADIUS * TILE
        return c["x"], c["y"], r, r * data.RAD_CORE

    def radiation_at(self, x: float, y: float, crates: bool = True) -> float:
        """Radiation strength 0..1 at world point (x, y): the nuclear plants'
        zones and (``crates``) dropped uranium crates at half strength
        (the strongest source wins)."""
        best = 0.0
        for (_sid, cx, cy, r, core) in self._rad_zones:
            d = math.hypot(x - cx, y - cy)
            if d < r:
                best = max(best, self._rad_strength(d, r, core))
        for c in (self.uranium_drops if crates else ()):
            cx, cy, r, core = self._crate_zone(c)
            d = math.hypot(x - cx, y - cy)
            if d < r:
                best = max(best, 0.5 * self._rad_strength(d, r, core))
        return best

    def radiation_zones(self) -> List[dict]:
        """The nuclear plants' radiation zones: ``sid``, ``x``, ``y``,
        ``radius`` and ``core`` (px).  Dropped crates: ``uranium_drops``
        with ``data.CRATE_RAD_RADIUS``."""
        return [{"sid": sid, "x": cx, "y": cy, "radius": r, "core": core}
                for (sid, cx, cy, r, core) in self._rad_zones]

    def in_radiation(self, u: Entity) -> bool:
        """Was ``u`` hurt by radiation in the last pass?"""
        return u.kind == "unit" and self.time - getattr(u, "rad_t", -1e9) <= FIRE_HOLD

    def _rad_immune(self, e: Entity) -> bool:
        return (e.kind != "unit" or not e.alive or e.defn.flying or e.defn.is_object
                or e.carried_by is not None or "radiation" in e.defn.immune_warheads)

    def _update_radiation(self, dt: float) -> None:
        """Radiation damage (every FIRE_EVERY ticks): ground units inside a
        nuclear plant's zone or near a dropped crate (x0.5) take
        ``RAD_DPS[armor]`` x strength, own units too; aircraft, Sand Mutants,
        passengers / garrisons and buildings are immune.  Idle units step
        out; one throttled ``radiation`` warning per player."""
        hit: Dict[int, list] = {}
        srcs = [(cx, cy, r, core, 1.0) for (_s, cx, cy, r, core) in self._rad_zones]
        srcs += [self._crate_zone(c) + (0.5,) for c in self.uranium_drops]
        for (cx, cy, r, core, k) in srcs:
            for e in self._query(cx, cy, r + TILE):
                if self._rad_immune(e):
                    continue
                d = max(0.0, math.hypot(e.x - cx, e.y - cy) - e.radius * 0.5)
                if d >= r:
                    continue
                f = k * self._rad_strength(d, r, core)
                h = hit.get(e.id)
                if h is None:
                    hit[e.id] = [f, e]
                elif f > h[0]:
                    h[0] = f
        if not hit:
            return
        warn: Dict[int, list] = {}
        for f, e in hit.values():
            if not e.alive or f <= 0.0:
                continue
            e.rad_t = self.time
            dmg = data.RAD_DPS.get(e.armor, 0.0) * f * dt
            if dmg > 0.0:
                self.damage(e, dmg, None)
            if not e.alive:
                continue
            warn.setdefault(e.owner, []).append(e.id)
            self._flee_radiation(e)
        wt = self._rad_warn_t
        for pid, ids in warn.items():
            if self.time - wt.get(pid, -1e9) >= data.RAD_EVENT_GAP:
                wt[pid] = self.time
                u = self.entities.get(ids[0])
                self.emit("radiation", pid=pid, ids=ids, x=u.x if u else 0.0,
                          y=u.y if u else 0.0)

    def _flee_radiation(self, u: Unit) -> None:
        """An idle ground unit in radiation steps out of it (like fire)."""
        if (u.order != "idle" or u.moving or u.path_pending or u.immobile
                or u.defn.is_object or u.dock_id is not None or u.defn.speed <= 0):
            return
        spot = self.radiation_escape(u)
        if spot is not None:
            u.clear_orders(self)
            u.order = "move"
            u.set_goal(self, *spot)

    def radiation_escape(self, u: Entity) -> Optional[Tuple[float, float]]:
        """Centre of a reachable passable tile without radiation near ``u``:
        first around the point radially out of the zone it stands in, then
        around ``u`` (None if there is none)."""
        pf = self.pf
        utx, uty = int(u.x // TILE), int(u.y // TILE)
        comp = pf.component(utx, uty)
        starts = []
        best_src = None
        for (_sid, cx, cy, r, _core) in self._rad_zones:
            d = math.hypot(u.x - cx, u.y - cy)
            if d < r and (best_src is None or d / r < best_src[0]):
                best_src = (d / r, cx, cy, r, d)
        for c in self.uranium_drops:
            cx, cy, r, _core = self._crate_zone(c)
            d = math.hypot(u.x - cx, u.y - cy)
            if d < r and best_src is None:
                best_src = (d / r, cx, cy, r, d)
        if best_src is not None:
            _f, cx, cy, r, d = best_src
            if d < 1.0:
                ux, uy = 1.0, 0.0
            else:
                ux, uy = (u.x - cx) / d, (u.y - cy) / d
            out = r + TILE
            starts.append((int((cx + ux * out) // TILE), int((cy + uy * out) // TILE), 4))
        starts.append((utx, uty, int(max((z[3] for z in self._rad_zones), default=TILE)
                                         // TILE) + 4))
        for (sx, sy, rmax) in starts:
            for rr in range(0, rmax + 1):
                best, bestd = None, 1e18
                for ty in range(sy - rr, sy + rr + 1):
                    edge = ty in (sy - rr, sy + rr)
                    for tx in (range(sx - rr, sx + rr + 1) if edge else (sx - rr, sx + rr)):
                        if not pf.passable(tx, ty) or (comp and pf.component(tx, ty) != comp):
                            continue
                        px, py = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                        if self.radiation_at(px, py) > 0.0:
                            continue
                        dd = (px - u.x) ** 2 + (py - u.y) ** 2
                        if dd < bestd:
                            best, bestd = (px, py), dd
                if best is not None:
                    return best
        return None

    # -- uranium ----------------------------------------------------------------------
    def uranium_at(self, x: float, y: float, pid: Optional[int] = None,
                   r: float = 30.0) -> Optional[dict]:
        """The dropped uranium crate within ``r`` px of (x, y) that ``pid``
        sees now (crates come and go: a visible tile, like the renderer and
        the minimap; fog off: any), nearest first."""
        best, bd = None, r
        for c in self.uranium_drops:
            d = math.hypot(c["x"] - x, c["y"] - y)
            if d <= bd and (pid is None or self.tile_visible(
                    pid, int(c["x"] // TILE), int(c["y"] // TILE))):
                best, bd = c, d
        return best

    def uranium_drop(self, cid) -> Optional[dict]:
        for c in self.uranium_drops:
            if c["id"] == cid:
                return c
        return None

    def _uranium_loading(self, sid=None, drop=None, but: Optional[Unit] = None,
                         pid: Optional[int] = None) -> int:
        """Bulldozers (of ``pid``) on their way to / loading at site ``sid``
        (crate ``drop``).  The reservations of :meth:`can_take_uranium` count
        only the own ones: an enemy merely ordered there (perhaps under the
        fog) must not block a dozer nor reveal its intent; races between
        players are settled by who finishes loading first (each loader
        re-checks the stock / crate every tick)."""
        n = 0
        for e in self.entities.values():
            if (e.kind == "unit" and e is not but and e.alive and e.order == "take_uranium"
                    and (pid is None or e.owner == pid)
                    and ((sid is not None and e.uranium_site == sid)
                         or (drop is not None and e.uranium_drop == drop))):
                n += 1
        return n

    def can_take_uranium(self, u: Optional[Unit], sid=None, drop=None,
                         known: bool = False) -> Tuple[bool, str]:
        """May bulldozer ``u`` take a uranium load from nuclear site ``sid``
        (free or held by its owner) or pick up crate ``drop``?  (ok, reason)
        ``known``: judge the site as ``u``'s owner knows it (cursor and
        right-click plan; :meth:`site_known`), not by its live state."""
        if u is None or u.kind != "unit" or u.role != "bulldozer":
            return False, "Only bulldozers can carry uranium"
        if u.tanker:
            return False, "Switch to build mode first"
        if u.uranium:
            return False, "Already carrying uranium"
        if u.carried_by is not None:
            return False, "Not while inside"
        if drop is not None:
            c = self.uranium_drop(drop)
            if c is None:
                return False, "The uranium is gone"
            if self._uranium_loading(drop=drop, but=u, pid=u.owner) > 0:
                return False, "Another bulldozer is getting it"
            return True, ""
        st = self.site(sid) if sid is not None else None
        if st is None or st.get("landmark") is None or st["kind"] != "nuclear":
            return False, "No uranium here"
        if known:
            k = self.site_known(st, u.owner)
            holder, left = k["holder"], k["uranium"]
            left -= self._uranium_loading(sid=sid, but=u, pid=u.owner)
        else:
            b = self.entities.get(st["bid"]) if st["bid"] is not None else None
            holder = b.owner if b is not None else None
            left = int(st.get("uranium", 0)) - self._uranium_loading(sid=sid, but=u,
                                                                     pid=u.owner)
        if holder is not None and holder != u.owner:
            return False, "The enemy holds it - destroy it first"
        if left <= 0:
            return False, "No uranium left"
        return True, ""

    def cmd_take_uranium(self, ids, sid=None, drop_id=None) -> int:
        """Send the nearest suitable bulldozer of ``ids`` to load uranium at
        nuclear site ``sid`` (or pick up crate ``drop_id``); the others drive
        next to it.  Order ``take_uranium``; once loaded it delivers by
        itself.  Returns the number sent (0 or 1)."""
        units = [u for u in self._units(ids) if u.role == "bulldozer"]
        if not units:
            return 0
        if drop_id is not None:
            c = self.uranium_drop(drop_id)
            tx, ty = (c["x"], c["y"]) if c is not None else (units[0].x, units[0].y)
        else:
            st = self.site(sid) if sid is not None else None
            if st is None:
                return 0
            tx, ty = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
        units.sort(key=lambda u: (math.hypot(u.x - tx, u.y - ty), u.id))
        reason = ""
        chosen = None
        for u in units:
            ok, why = self.can_take_uranium(u, sid if drop_id is None else None, drop_id)
            if ok:
                chosen = u
                break
            reason = reason or why
        if chosen is None:
            self.emit("cannot_build", pid=units[0].owner, reason=reason or "No uranium here")
            return 0
        u = chosen
        u.clear_orders(self)
        if u.dig_state == "dug":
            u.dig_state = ""
        u.order = "take_uranium"
        u.uranium_site = sid if drop_id is None else None
        u.uranium_drop = drop_id
        u.uranium_t = 0.0
        u.tries = 0
        others = [o for o in units if o is not u]
        if others:
            # next to it: just outside its radiation (never into the core)
            zone = None
            if drop_id is not None:
                c = self.uranium_drop(drop_id)
                zone = self._crate_zone(c) if c is not None else None
            else:
                zone = next(((cx, cy, r, core) for (zs, cx, cy, r, core) in self._rad_zones
                             if zs == sid), None)
            if zone is not None:
                cx, cy, r, _core = zone
                gx = sum(o.x for o in others) / len(others)
                gy = sum(o.y for o in others) / len(others)
                d = math.hypot(gx - cx, gy - cy)
                ux, uy = ((gx - cx) / d, (gy - cy) / d) if d >= 1.0 else (1.0, 0.0)
                out = r + TILE
                m = self.map
                tx = min(max(cx + ux * out, TILE * 0.5), (m.width - 0.5) * TILE)
                ty = min(max(cy + uy * out, TILE * 0.5), (m.height - 0.5) * TILE)
            self.cmd_move([o.id for o in others], tx, ty)
        return 1

    def uranium_reach(self, u: Unit) -> bool:
        """Is ``u`` close enough to load at its site / crate?"""
        if u.uranium_drop is not None:
            c = self.uranium_drop(u.uranium_drop)
            return c is not None and math.hypot(c["x"] - u.x, c["y"] - u.y) <= \
                data.BARREL_PICKUP + u.radius * 0.5 + 6.0
        st = self.site(u.uranium_site) if u.uranium_site is not None else None
        return st is not None and point_rect_dist(u.x, u.y, *self.site_rect_px(st)) <= \
            data.URANIUM_REACH * TILE

    def uranium_spot(self, u: Unit) -> Optional[Tuple[float, float]]:
        """Where ``u`` drives to load: the crate, or the plant's loading
        spot (``Landmark.spots["uranium"]``) when it is free, else a tile
        next to the site."""
        if u.uranium_drop is not None:
            c = self.uranium_drop(u.uranium_drop)
            return (c["x"], c["y"]) if c is not None else None
        st = self.site(u.uranium_site) if u.uranium_site is not None else None
        if st is None:
            return None
        lms = getattr(self.map, "landmarks", ())
        lid = st.get("landmark")
        lm = lms[lid] if isinstance(lid, int) and 0 <= lid < len(lms) else None
        spot = lm.spots.get("uranium") if lm is not None else None
        if spot is not None and u.tries % 2 == 0:
            tx, ty = spot
            px, py = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            if (self.pf.passable(tx, ty) and point_rect_dist(px, py, *self.site_rect_px(st))
                    <= data.URANIUM_REACH * TILE - 4.0
                    and self.pf.component(tx, ty) == self.pf.component(*u.tile())):
                return px, py
        return self.site_spot(st, u)

    def load_uranium(self, u: Unit) -> None:
        """``u`` finished loading: the site has one load less (or the crate
        is gone), ``u`` carries it and drives it home by itself."""
        pid = u.owner
        st = self.site(u.uranium_site) if u.uranium_drop is None and u.uranium_site is not None \
            else None
        c = self.uranium_drop(u.uranium_drop) if u.uranium_drop is not None else None
        if c is None and (st is None or int(st.get("uranium", 0)) <= 0):
            # (another player's dozer got it first)
            self.emit("cannot_move", pid=pid, ids=[u.id],
                      reason="The uranium is gone" if u.uranium_drop is not None
                      else "No uranium left")
            u.uranium_site = u.uranium_drop = None
            u.uranium_t = 0.0
            u.stop_moving()
            u.become_idle()
            return
        if u.uranium_drop is not None:
            self.uranium_drops.remove(c)
            self.emit("uranium_loaded", pid=pid, id=u.id, site=None, drop=u.uranium_drop,
                      left=None, x=u.x, y=u.y)
        else:
            st["uranium"] = int(st.get("uranium", 0)) - 1
            left = st["uranium"]
            self.emit("uranium_loaded", pid=pid, id=u.id, site=u.uranium_site, drop=None,
                      left=left, x=u.x, y=u.y)
        u.uranium = 1
        u.uranium_site = u.uranium_drop = None
        u.uranium_t = 0.0
        u.stop_moving()
        u.become_idle()
        self.cmd_deliver_uranium([u.id])

    def uranium_target_ok(self, b: Optional[Entity], pid: int) -> bool:
        return (b is not None and b.kind == "building" and b.alive and b.complete
                and b.owner == pid and b.role in data.URANIUM_TARGET_ROLES)

    def uranium_target(self, u: Unit) -> Optional[Building]:
        """The own finished main building / power plant nearest to ``u``."""
        best, bd = None, 1e18
        for e in self.entities.values():
            if self.uranium_target_ok(e, u.owner):
                d = math.hypot(e.x - u.x, e.y - u.y)
                if d < bd:
                    best, bd = e, d
        return best

    def cmd_deliver_uranium(self, ids, bid=None) -> int:
        """Carriers of ``ids`` bring their uranium to building ``bid`` (an own
        finished main building / power plant; None: the nearest).  Order
        ``deliver_uranium``.  Returns the number sent."""
        n = 0
        refused = ""
        pid = None
        for u in self._units(ids):
            pid = u.owner
            if not u.uranium:
                refused = refused or "Not carrying uranium"
                continue
            b = self.get(bid) if bid is not None else None
            if not self.uranium_target_ok(b, u.owner):
                b = self.uranium_target(u)
            if b is None:
                refused = "Needs a main building or power plant"
                continue
            u.clear_orders(self)
            u.order = "deliver_uranium"
            u.uranium_bid = b.id
            u.tries = 0
            n += 1
        if refused and pid is not None and not n:
            self.emit("cannot_build", pid=pid, reason=refused)
        return n

    def deliver_uranium(self, u: Unit, b: Building) -> None:
        """``u`` hands its load over at ``b``: +URANIUM_ENERGY permanent energy."""
        if not u.uranium:
            return
        p = self.players[u.owner]
        u.uranium = 0
        u.uranium_bid = None
        p.energy_bonus += int(data.URANIUM_ENERGY)
        p.uranium_loads += 1
        p.stats["uranium_delivered"] = p.stats.get("uranium_delivered", 0) + 1
        self.emit("uranium_delivered", pid=u.owner, id=u.id, bid=b.id, role=b.role,
                  energy=int(data.URANIUM_ENERGY), total=p.energy_bonus, x=b.x, y=b.y)

    def _drop_uranium(self, u: Unit) -> None:
        """Carrier ``u`` is lost: its load falls where it is as a crate any
        bulldozer can pick up (lost in the water)."""
        if not getattr(u, "uranium", 0):
            return
        u.uranium = 0
        from .mapgen import WATER
        m = self.map
        tx, ty = int(u.x // TILE), int(u.y // TILE)
        spot = None
        if m.in_bounds(tx, ty) and m.tile(tx, ty) != WATER:
            if self.pf.terrain_passable(tx, ty):
                spot = (u.x, u.y)
            else:
                near = self.pf.nearest_passable(tx, ty, max_radius=3)
                if near is not None:
                    spot = ((near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE)
        if spot is None:
            self.emit("uranium_lost", pid=u.owner, id=u.id, x=u.x, y=u.y)
            return
        c = {"id": self.next_drop_id, "x": float(spot[0]), "y": float(spot[1])}
        self.next_drop_id += 1
        self.uranium_drops.append(c)
        self.emit("uranium_dropped", pid=u.owner, id=u.id, x=c["x"], y=c["y"], drop=c["id"])


    def plant_charge(self, u: Unit, b: Building) -> None:
        """A timed charge on ``b`` (it goes off after ``SabotageDef.fuse`` s)."""
        sd = u.defn.sabotage
        if sd is None or not b.alive:
            return
        for c in self.charges:
            if c["bid"] == b.id:
                return                  # already rigged
        self.charges.append({"bid": b.id, "by": u.id, "pid": u.owner, "t": sd.fuse,
                             "resistant": list(sd.resistant),
                             "resistant_damage": sd.resistant_damage,
                             "reveal": sd.blast_reveal, "reveal_dug": sd.blast_reveal_dug})
        self.emit("charge_planted", pid=u.owner, id=u.id, building=b.id, role=b.role,
                  owner=b.owner, x=b.x, y=b.y, fuse=sd.fuse)

    def _tick_charges(self, dt: float) -> None:
        keep = []
        for c in self.charges:
            b = self.get(c["bid"])
            if b is None or not b.alive:
                continue
            c["t"] -= dt
            if c["t"] > 0.0:
                keep.append(c)
                continue
            u = self.get(c["by"])
            if b.role in c["resistant"]:
                self.damage(b, c["resistant_damage"] * b.max_hp, c["pid"], c["by"])
            else:
                self.kill(b, c["pid"], c["by"])
            self.emit("sabotage", pid=c["pid"], id=c["by"], building=b.id, role=b.role,
                      owner=b.owner, x=b.x, y=b.y, destroyed=not b.alive)
            if u is not None and u.alive:
                # the blast gives the planter away; dug in, only briefly
                u.reveal(c["reveal_dug"] if u.dig_state == "dug" else c["reveal"])
        self.charges = keep

    def charges_of(self, pid: int) -> List[dict]:
        """Own timed charges (x, y, seconds left) for the display."""
        out = []
        for c in self.charges:
            if c["pid"] != pid:
                continue
            b = self.get(c["bid"])
            if b is not None and b.alive:
                out.append({"x": b.x, "y": b.y, "left": max(0.0, c["t"]), "id": b.id})
        return out

    def remote_charges_of(self, pid: int) -> List[dict]:
        """Own remote charges: the vehicle carrying it, the mutant and its range."""
        out = []
        for u in self.entities.values():
            if (u.kind == "unit" and u.owner == pid and u.alive and u.remote_id is not None
                    and u.defn.remote_charge is not None):
                t = self.get(u.remote_id)
                if t is not None and t.alive:
                    out.append({"x": t.x, "y": t.y, "mutant": u.id, "target": t.id,
                                "range": u.defn.remote_charge.range_px,
                                "in_range": math.hypot(t.x - u.x, t.y - u.y)
                                <= u.defn.remote_charge.range_px})
        return out

    def remote_blast(self, u: Unit, t: Entity) -> None:
        """The remote charge on vehicle ``t`` goes off: it takes the full damage,
        everything within the splash radius half of it."""
        rc = u.defn.remote_charge
        r = rc.splash * TILE
        x, y = t.x, t.y
        victims = [e for e in self.entities_in_radius(x, y, r + 24)
                   if e is not t and e.alive and not (e.kind == "unit" and e.is_air)]
        self._defer_bailouts()
        try:
            self.damage(t, rc.damage, u.owner, u.id)
            for e in victims:
                if e.kind == "unit":
                    d = math.hypot(e.x - x, e.y - y)
                    hit = d <= r + e.radius
                else:       # (buildings have no radius: distance to the footprint)
                    d = point_rect_dist(x, y, *e.rect_px())
                    hit = d <= r
                if hit:
                    self.damage(e, 0.5 * rc.damage * max(0.0, 1.0 - d / (r + 24)),
                                u.owner, u.id)
        finally:
            self._flush_bailouts()
        if self.bridges:
            self.damage_bridges(x, y, r, 0.5 * rc.damage, "bomb", u.owner)
        self.emit("impact", x=x, y=y, z=0.0, warhead="bomb", splash=r,
                  water=self.open_water_at(x, y))
        self.emit("bomb_explode", pid=u.owner, x=x, y=y, radius=r)
        self.emit("remote_detonated", pid=u.owner, id=u.id, target=t.id, x=x, y=y)

    def detonate(self, eng: Unit, b: Building) -> None:
        """The engineer's charge goes off: ``b`` is destroyed, a resistant
        building (main building) loses ``resistant_damage`` of its max hp."""
        sd = eng.defn.sabotage
        if sd is None or not b.alive:
            return
        if b.role in sd.resistant:
            self.damage(b, sd.resistant_damage * b.max_hp, eng.owner, eng.id)
        else:
            self.kill(b, eng.owner, eng.id)
        self.emit("sabotage", pid=eng.owner, id=eng.id, building=b.id, role=b.role,
                  owner=b.owner, x=b.x, y=b.y, destroyed=not b.alive)

    # -- faction update: fire (ARCHITECTURE.md section 11) -------------------
    # bulldozer blade and harvester fireball (section 13) -------------------------
    def can_ram(self, u: Optional[Entity], t: Optional[Entity], force: bool = False) -> bool:
        """Can bulldozer ``u`` ram ``t``: an enemy building (walls and sites
        too) or - with the Raiders' heavy armor (``RamDef.unlock``) - an
        enemy light ground vehicle?  ``force`` (ATTACK) also allows own
        targets.  Never infantry or aircraft."""
        if u is None or t is None or u.kind != "unit" or u.defn.ram is None:
            return False
        if not t.alive or t is u or (not force and self.allied(t.owner, u.owner)):
            return False
        if t.kind == "building":
            return True
        return (t.kind == "unit" and not t.is_air and not t.is_infantry
                and not t.defn.is_object and t.carried_by is None and t.armor == "light"
                and self.ability_unlocked(u.owner, u.role, u.defn.ram.unlock))

    def harvester_blast(self, h: Unit, by_pid: Optional[int] = None) -> None:
        """See :meth:`_harvester_blast` (riders of a jeep it destroys bail
        out once the blast and its fire are resolved)."""
        self._defer_bailouts()
        try:
            self._harvester_blast(h, by_pid)
        finally:
            self._flush_bailouts()

    def _harvester_blast(self, h: Unit, by_pid: Optional[int] = None) -> None:
        """A harvester destroyed with oil on board explodes (``BlastDef``):
        damage to every ground unit and building around it (own too, the
        killer gets the credit), scaled by the load, plus a short burning
        field; another loaded harvester caught in it explodes as well."""
        bd = h.defn.blast
        cap = h.defn.cargo_capacity
        if bd is None or cap <= 0 or h.cargo <= 0.0:
            return
        load = min(1.0, h.cargo / cap)
        self._oil_blast(h.x, h.y, load, bd, h, by_pid if by_pid is not None else h.owner)

    def _oil_blast(self, x: float, y: float, load: float, bd, h, credit: int) -> None:
        """The fireball of ``bd`` scaled by ``load`` (0..1) at (x, y); ``h`` is
        the exploding unit / building (spared)."""
        radius = max(bd.min_radius, bd.radius * load) * TILE
        dmg = bd.damage * load
        self.emit("explosion", x=x, y=y, z=0.0, size="large", air=False, blast=True,
                  radius=radius)
        if self.bridges:
            self.damage_bridges(x, y, radius, dmg, bd.warhead, credit)
        for e in self.entities_in_radius(x, y, radius + TILE):
            if e is h or not e.alive or e.air_layer:
                continue
            if e.kind == "unit":
                if e.defn.is_object:
                    continue
                d = max(0.0, math.hypot(e.x - x, e.y - y) - e.radius * 0.5)
            else:
                d = point_rect_dist(x, y, *e.rect_px())
            if d > radius:
                continue
            f = 1.0 - d / radius
            hit = dmg * f * self.warhead_factor(bd.warhead, e)
            eb = e.defn.blast if e.kind == "unit" else None
            if eb is not None and e.cargo > 0.0 and e.carried_by is None:
                # its own oil ignites: the chain reaction (BlastDef.chain)
                own = min(1.0, e.cargo / max(1, e.defn.cargo_capacity))
                hit += eb.chain * f * own * e.max_hp
            self.damage(e, hit, credit, None, burn=bd.fire is not None)
        if bd.fire is not None:
            fr = max(bd.min_fire, bd.fire.radius * load)
            fdef = data.FireDef(kind=bd.fire.kind, radius=fr, duration=bd.fire.duration,
                                intensity=bd.fire.intensity)
            self.add_fire(credit, x, y, fdef)

    def _reservoir_burst(self, b: Building, by_pid: Optional[int]) -> None:
        """A destroyed oil reservoir loses the oil it held (its share of the
        stock) and bursts in a fireball scaled by that fill (section 23)."""
        if not b.complete:
            return
        p = self.players[b.owner]
        cap = self.oil_capacity(b.owner) + b.defn.oil_store     # it counted until now
        fill = min(1.0, p.oil / cap) if cap > 0 else 0.0
        held = b.defn.oil_store * fill
        p.oil = max(0.0, p.oil - held)
        if held < 1.0:
            return
        self._defer_bailouts()
        try:
            self._oil_blast(b.x, b.y, held / b.defn.oil_store, data.RESERVOIR_BLAST, b,
                            by_pid if by_pid is not None else b.owner)
        finally:
            self._flush_bailouts()
        self.emit("reservoir_burst", pid=b.owner, x=b.x, y=b.y, oil=round(held))

    def fire_factor(self, pid: Optional[int], attr: str) -> float:
        """Product of the ``UpgradeDef`` fire multiplier ``attr``
        (``"fire_damage_mult"`` / ``"fire_duration_mult"``) over ``pid``'s
        researched upgrades (napalm)."""
        f = 1.0
        if pid is None:
            return f
        for u in self._researched(pid):
            f *= getattr(u, attr)
        return f

    def fire_cells(self, x: float, y: float, radius: float) -> List[Tuple[int, int]]:
        """Tiles a burning field at (x, y) of ``radius`` px covers (centre
        within the radius, plus the tile under its centre)."""
        m = self.map
        cx, cy = int(x // TILE), int(y // TILE)
        out = [(cx, cy)] if m.in_bounds(cx, cy) else []
        n = int(radius // TILE) + 1
        r2 = radius * radius
        for ty in range(cy - n, cy + n + 1):
            for tx in range(cx - n, cx + n + 1):
                if (tx, ty) == (cx, cy) or not m.in_bounds(tx, ty):
                    continue
                if ((tx + 0.5) * TILE - x) ** 2 + ((ty + 0.5) * TILE - y) ** 2 <= r2:
                    out.append((tx, ty))
        return out

    def _mark_fire(self, f: dict) -> List[Tuple[int, int]]:
        """Put field ``f`` on the path finder's cost overlay."""
        cells = self.fire_cells(f["x"], f["y"], f["radius"])
        self._fire_cells[f["id"]] = cells
        for (tx, ty) in cells:
            self.pf.add_fire(tx, ty, 1)
        return cells

    def _unmark_fire(self, f: dict) -> None:
        for (tx, ty) in self._fire_cells.pop(f["id"], ()):
            self.pf.add_fire(tx, ty, -1)

    def add_fire(self, pid: int, x: float, y: float, fdef: data.FireDef,
                 source: Optional[int] = None) -> Optional[dict]:
        """Start a burning field of ``fdef`` at (x, y) for player ``pid``.

        The owner's napalm upgrade scales its intensity and duration.  A
        flame patch close to another patch of the same player only refreshes
        that one; a field of the same ``source`` (a burning rig) is extended.
        New fields that burn ``FIRE_REPATH_MIN`` s or longer re-path the
        ground units whose path crosses them.  Returns the field.
        """
        x, y = self.clamp_point(x, y)
        dur = fdef.duration * self.fire_factor(pid, "fire_duration_mult")
        inten = fdef.intensity * self.fire_factor(pid, "fire_damage_mult")
        until = self.time + dur
        r = fdef.radius_px
        for f in self.fires:
            same = (source is not None and f.get("source") == source) or (
                source is None and fdef.kind == "patch" and f["kind"] == "patch"
                and f["pid"] == pid and math.hypot(f["x"] - x, f["y"] - y) < r * 0.75)
            if same:
                if until > f["until"]:
                    f["start"], f["until"], f["duration"] = self.time, until, dur
                f["intensity"] = max(f["intensity"], inten)
                return f
        if len(self.fires) >= data.FIRE_MAX_FIELDS:
            # make room: the oldest patch goes first, else the field burning out first
            patches = [f for f in self.fires if f["kind"] == "patch"]
            old = min(patches or self.fires, key=lambda f: (f["until"], f["id"]))
            self.fires.remove(old)
            self._unmark_fire(old)
        f = {"id": self.next_fire_id, "pid": pid, "x": x, "y": y, "radius": r,
             "start": self.time, "until": until, "duration": dur, "intensity": inten,
             "kind": fdef.kind, "source": source}
        self.next_fire_id += 1
        self.fires.append(f)
        cells = self._mark_fire(f)
        self.emit("ignite", pid=pid, id=f["id"], x=x, y=y, radius=r, duration=dur,
                  kind=fdef.kind)
        if dur >= data.FIRE_REPATH_MIN:
            self._repath_through(set(cells), skip_goals_inside=True)
        return f

    def _impact_fire(self, p: Projectile, w: data.WeaponDef, target: Optional[Entity]) -> None:
        """Fire effects of a projectile that arrived: rig ignition and the
        burning field (a flame on a building burns at its edge facing the
        shooter, not in the middle of the footprint)."""
        fx, fy = p.x, p.y
        if target is not None and target.kind == "building":
            x0, y0, x1, y1 = target.rect_px()
            fx = min(max(p.sx, x0 + 4.0), x1 - 4.0)
            fy = min(max(p.sy, y0 + 4.0), y1 - 4.0)
        if w.ignites:
            rig = target if (target is not None and target.kind == "building") else None
            if rig is None:
                tx, ty = int(p.x // TILE), int(p.y // TILE)
                if self.map.in_bounds(tx, ty):
                    rig = self.get(self.building_grid[ty * self.map.width + tx])
            # enemy rigs burn when hit; an own / any rig only when it was the
            # aimed target of a force attack (D2: "any rig it is ordered to attack")
            if (rig is not None and rig.alive and rig.defn.requires_oil_field
                    and (self.hostile(rig.owner, p.owner)
                         or (p.force and (rig is target or point_rect_dist(
                             p.tx, p.ty, *rig.rect_px()) <= 0.0)))):
                self.ignite_rig(rig, p.owner)
        if w.fire is not None:
            fx, fy = self._fire_clear_of_shooter(p, w.fire, fx, fy)
            self.add_fire(p.owner, fx, fy, w.fire)

    def _fire_clear_of_shooter(self, p: Projectile, fdef: data.FireDef,
                               fx: float, fy: float) -> Tuple[float, float]:
        """Burning field centre (fx, fy) moved along the line of fire so the
        field does not reach the ground unit that fired it (a flamethrower
        right next to its target must not set itself on fire)."""
        sh = self.get(p.shooter_id) if p.shooter_id is not None else None
        if sh is None or not sh.alive or sh.kind != "unit" or sh.air_layer:
            return fx, fy
        # _burn: a unit burns while (distance - radius / 2) <= field radius
        need = fdef.radius_px + sh.radius * 0.5 + 2.0
        dx, dy = fx - sh.x, fy - sh.y
        d = math.hypot(dx, dy)
        if d >= need:
            return fx, fy
        if d < 1e-6:
            dx, dy = p.tx - p.sx, p.ty - p.sy
            d = math.hypot(dx, dy)
            if d < 1e-6:
                dx, dy, d = math.cos(sh.angle), math.sin(sh.angle), 1.0
        return sh.x + dx / d * need, sh.y + dy / d * need

    def ignite_rig(self, rig: Building, pid: int) -> bool:
        """Set a completed oil rig on fire (``data.RIG_FIRE``, napalm of ``pid``
        included): it stops pumping, takes ``RIG_BURN_DPS`` and is a burning
        field for everything next to it.  Burning again extends it."""
        if (rig is None or not rig.alive or rig.kind != "building" or not rig.complete
                or not rig.defn.requires_oil_field):
            return False
        dur = data.RIG_FIRE.duration * self.fire_factor(pid, "fire_duration_mult")
        new = rig.burn_t <= 0.0
        rig.burn_t = max(rig.burn_t, dur)
        rig.burn_by = pid
        self.add_fire(pid, rig.x, rig.y, data.RIG_FIRE, source=rig.id)
        if new:
            self.emit("rig_burning", pid=rig.owner, id=rig.id, x=rig.x, y=rig.y, by=pid,
                      duration=dur)
        return True

    def burn_rig(self, rig: Building, dt: float) -> None:
        """One step of a burning oil rig (called by ``Building.update``)."""
        by = rig.burn_by
        dps = data.RIG_BURN_DPS * self.fire_factor(by, "fire_damage_mult")
        rig.burn_t = max(0.0, rig.burn_t - dt)
        self.damage(rig, dps * dt, by if by is not None and self.hostile(by, rig.owner) else None)
        if rig.alive and rig.burn_t <= 0.0:
            rig.burn_by = None
            self.emit("rig_extinguished", pid=rig.owner, id=rig.id, x=rig.x, y=rig.y)

    def _update_fires(self, dt: float) -> None:
        """Expire burnt-out fields; every ``FIRE_EVERY`` ticks burn what is in them."""
        t = self.time
        if any(f["until"] <= t for f in self.fires):
            keep = []
            for f in self.fires:
                if f["until"] <= t:
                    self._unmark_fire(f)
                else:
                    keep.append(f)
            self.fires = keep
        if self.fires and self.tick % FIRE_EVERY == 0:
            self._burn(FIRE_EVERY * dt)

    def _burn(self, dt: float) -> None:
        """Damage everything on the ground inside burning fields (own units
        too), mark units as standing in fire (heavy armour is slowed) and
        send idle units out of it.  Overlapping fields add up to
        ``FIRE_STACK_CAP``; the strongest field's owner gets the credit."""
        heat: Dict[int, list] = {}
        for f in self.fires:
            r = f["radius"]
            fx, fy = f["x"], f["y"]
            src = f.get("source")
            k = f["intensity"]
            for e in self._query(fx, fy, r + TILE):
                if not e.alive or e.id == src:
                    continue
                if e.kind == "unit":
                    if e.air_layer or e.chute_t > 0.0:
                        continue        # aircraft (a landed transport burns), paratroopers
                    d = math.hypot(e.x - fx, e.y - fy) - e.radius * 0.5
                else:
                    d = point_rect_dist(fx, fy, *e.rect_px())
                if d > r:
                    continue
                h = heat.get(e.id)
                if h is None:
                    heat[e.id] = [k, e, f["pid"], k]
                else:
                    h[0] += k
                    if k > h[3]:
                        h[2], h[3] = f["pid"], k
        for k, e, pid, _ in heat.values():
            if not e.alive:
                continue
            if "flame" in getattr(e.defn, "immune_warheads", ()):
                continue                # a Torcher walks through its own fire
            if e.kind == "unit":
                e.fire_t = self.time
            dmg = data.FIRE_DPS.get(e.armor, 0.0) * min(k, data.FIRE_STACK_CAP) * dt
            if dmg > 0:
                self.damage(e, dmg, pid if self.hostile(pid, e.owner) else None, burn=True)
            if e.alive and e.kind == "unit":
                self._flee_fire(e)

    def _flee_fire(self, u: Unit) -> None:
        """An idle ground unit standing in a fire steps out of it (to the
        nearest passable tile that does not burn, if one is close)."""
        if (u.order != "idle" or u.moving or u.path_pending or u.immobile
                or u.defn.is_object or u.dock_id is not None or u.defn.speed <= 0):
            return
        spot = self.fire_escape(u)
        if spot is not None:
            u.clear_orders(self)
            u.order = "move"
            u.set_goal(self, *spot)

    def fire_escape(self, u: Unit) -> Optional[Tuple[float, float]]:
        """Centre of the nearest passable tile without fire within
        ``FIRE_ESCAPE_TILES`` that ``u`` can reach (None if there is none)."""
        pf = self.pf
        cx, cy = int(u.x // TILE), int(u.y // TILE)
        comp = pf.component(cx, cy)
        best = None
        bestd = 1e18
        for r in range(1, data.FIRE_ESCAPE_TILES + 1):
            for ty in range(cy - r, cy + r + 1):
                edge = ty in (cy - r, cy + r)
                for tx in (range(cx - r, cx + r + 1) if edge else (cx - r, cx + r)):
                    if not pf.passable(tx, ty) or pf.burning(tx, ty):
                        continue
                    if comp and pf.component(tx, ty) != comp:
                        continue
                    px, py = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                    d = (px - u.x) ** 2 + (py - u.y) ** 2
                    if d < bestd:
                        best, bestd = (px, py), d
            if best is not None:
                return best
        return None

    def is_burning(self, x: float, y: float) -> bool:
        """Is world point (x, y) inside a burning field?"""
        return any(math.hypot(f["x"] - x, f["y"] - y) <= f["radius"] for f in self.fires)

    def fire_at(self, x: float, y: float) -> float:
        """Fire intensity at (x, y): sum of the fields there, capped."""
        k = sum(f["intensity"] for f in self.fires
                if math.hypot(f["x"] - x, f["y"] - y) <= f["radius"])
        return min(k, data.FIRE_STACK_CAP)

    def fires_near(self, x: float, y: float, radius: float) -> List[dict]:
        """Burning fields whose circle comes within ``radius`` px of (x, y)."""
        return [f for f in self.fires
                if math.hypot(f["x"] - x, f["y"] - y) <= f["radius"] + radius]

    def fire_strength(self, f: dict) -> float:
        """0..1: how much of field ``f``'s burn time is left (GFX fade-out)."""
        dur = f.get("duration", 0.0)
        if dur <= 0:
            return 0.0
        return max(0.0, min(1.0, (f["until"] - self.time) / dur))

    # -- faction update: cruise missile (ARCHITECTURE.md section 11) -----------
    def _launcher(self, bid) -> Optional[Building]:
        b = self.get(bid)
        if b is None or b.kind != "building" or b.defn.missile is None:
            return None
        return b

    def can_buy_missile(self, bid) -> Tuple[bool, str]:
        """Can launcher ``bid`` buy a missile now? (oil included)."""
        b = self._launcher(bid)
        if b is None:
            return False, "No missile"
        if not b.complete:
            return False, "Under construction"
        if b.missile_state == "loading":
            return False, f"Loading {int(b.missile_progress * 100)}%"
        if b.missile_state == "ready":
            return False, "Missile ready"
        cost = b.defn.missile.cost
        if self.players[b.owner].oil < cost:
            return False, f"Needs {cost} oil"
        return True, ""

    def cmd_buy_missile(self, bid) -> bool:
        """Pay ``MissileDef.cost`` and start loading a missile (``load_time``)."""
        b = self._launcher(bid)
        if b is None:
            return False
        ok, reason = self.can_buy_missile(bid)
        if not ok:
            if reason.startswith("Needs"):
                self.emit("insufficient_oil", pid=b.owner)
            else:
                self.emit("cannot_build", pid=b.owner, reason=reason)
            return False
        cost = b.defn.missile.cost
        self.players[b.owner].oil -= cost
        b.missile_state = "loading"
        b.missile_progress = 0.0
        b.missile_paid = float(cost)
        self.emit("missile_bought", pid=b.owner, id=b.id, cost=cost)
        return True

    def cmd_cancel_missile(self, bid) -> int:
        """Stop loading the missile of launcher ``bid`` and refund its price."""
        b = self._launcher(bid)
        if b is None or b.missile_state != "loading":
            return 0
        amount = int(round(b.missile_paid))
        self.players[b.owner].oil += amount
        b.missile_state = ""
        b.missile_progress = 0.0
        b.missile_paid = 0.0
        self.emit("missile_cancelled", pid=b.owner, id=b.id, amount=amount)
        return amount

    def advance_missile(self, b: Building, dt: float) -> None:
        """Load ``b``'s missile (halted while disabled or unpowered)."""
        md = b.defn.missile
        if md is None or b.missile_state != "loading" or not (b.complete and b.enabled):
            return
        f = data.LOW_POWER_MISSILE_FACTOR if self.players[b.owner].low_power else 1.0
        b.missile_progress = min(1.0, b.missile_progress + f * dt / max(0.1, md.load_time))
        if b.missile_progress >= 1.0:
            b.missile_state = "ready"
            self.emit("missile_ready", pid=b.owner, id=b.id, x=b.x, y=b.y)

    def can_launch_missile(self, bid) -> Tuple[bool, str]:
        """Can launcher ``bid`` fire now (target not checked)?"""
        b = self._launcher(bid)
        if b is None:
            return False, "No missile"
        if not b.complete:
            return False, "Under construction"
        if not b.enabled:
            return False, "Disabled"
        if b.missile_state == "loading":
            return False, f"Loading {int(b.missile_progress * 100)}%"
        if b.missile_state != "ready":
            return False, "Buy a missile first"
        return True, ""

    def can_target_missile(self, pid: int, x: float, y: float) -> bool:
        """May ``pid`` aim a cruise missile at (x, y)?  Only a point on the
        map that the player can see right now (no fog, not just explored)."""
        m = self.map
        if not (0 <= x < m.width * TILE and 0 <= y < m.height * TILE):
            return False
        return self.tile_visible(pid, int(x // TILE), int(y // TILE))

    def cmd_launch_missile(self, bid, x: float, y: float,
                           target_id: Optional[int] = None) -> bool:
        """Launch the ready missile of ``bid`` at the VISIBLE point (x, y).

        The missile flies fast and cannot be intercepted; the enemy gets a
        ``missile_warning``.  Refused (``cannot_build`` with the reason) when
        not ready or the target is not visible.

        Section 14: ``target_id`` (or, without it, a unit under (x, y)) that
        a sniper of the owner DESIGNATES makes it a homing missile: it
        tracks the unit while the designation lasts, then flies on to the
        last designated position (blast as before).
        """
        b = self._launcher(bid)
        if b is None:
            return False
        if target_id is None:
            t = self.designated_at(b.owner, x, y)
        else:
            t = self.get(target_id)
            if t is None or not self.is_designated(t.id, b.owner):
                t = None
                ok, reason = self.can_launch_missile(bid)
                self.emit("cannot_build", pid=b.owner,
                          reason=reason if not ok else "Target not designated")
                return False
        if t is not None:
            x, y = t.x, t.y
        ok, reason = self.can_launch_missile(bid)
        if ok and not self.can_target_missile(b.owner, x, y) and t is None:
            ok, reason = False, "Target not visible"
        if not ok:
            self.emit("cannot_build", pid=b.owner, reason=reason)
            return False
        w = data.WEAPONS[b.defn.missile.weapon]
        p = Projectile(b.x, b.y, 24.0, w, b.owner, None, float(x), float(y), 0.0,
                       w.damage, b.id)
        if t is not None:
            p.track_id = t.id
            p.track_pid = b.owner
        if self.storm_on:
            # sandstorm (section 27): the strike is imprecise
            self._scatter_missile(p, f"launch:{b.id}:{self.tick}")
        self.projectiles.append(p)
        b.missile_state = ""
        b.missile_progress = 0.0
        b.missile_paid = 0.0
        eta = math.hypot(x - b.x, y - b.y) / max(1.0, w.projectile_speed)
        self.emit("missile_launched", pid=b.owner, id=b.id, x=b.x, y=b.y, tx=float(x),
                  ty=float(y), eta=eta, target=t.id if t is not None else None,
                  homing=t is not None)
        for o in self.players:
            if self.hostile(o.id, b.owner):
                self.emit("missile_warning", pid=o.id, by=b.owner, id=b.id, eta=eta)
        return True

    def cmd_launch_at_designation(self, bid, sniper_id=None) -> bool:
        """TARGET DESIGNATED quick option: launch the ready missile of
        ``bid`` at the unit designated by ``sniper_id`` (None: the owner's
        designation nearest to the launcher) as a homing missile."""
        b = self._launcher(bid)
        if b is None:
            return False
        ds = [d for d in self.designations(b.owner)
              if sniper_id is None or d["sniper"] == sniper_id]
        if not ds:
            self.emit("cannot_build", pid=b.owner, reason="No designated target")
            return False
        d = min(ds, key=lambda d: (d["x"] - b.x) ** 2 + (d["y"] - b.y) ** 2)
        return self.cmd_launch_missile(bid, d["x"], d["y"], target_id=d["target"])

    def missile_marks(self, pid: Optional[int] = None) -> List[dict]:
        """Target marks of ``pid``'s cruise missiles: ``{"x", "y", "radius",
        "pid", "flying", "left"}``.  A mark shows from the launch until
        ``MISSILE_MARK_AFTER`` s after the impact (``left``: s still to go,
        None while the missile flies)."""
        now = self.time
        self.missile_afterglow = [m for m in self.missile_afterglow if m["until"] > now]
        # (a storm-scattered missile: the mark sits on the AIMED point and
        # grows by the possible miss - section 27)
        out = [{"x": self.missile_aim(p)[0], "y": self.missile_aim(p)[1],
                "radius": p.weapon.splash + p.scatter, "pid": p.owner,
                "flying": True, "left": None, "scatter": p.scatter}
               for p in self.missiles_in_flight(pid)]
        out += [{"x": m["x"], "y": m["y"], "radius": m["radius"], "pid": m["pid"],
                 "flying": False, "left": m["until"] - now}
                for m in self.missile_afterglow if pid is None or m["pid"] == pid]
        return out

    def missiles_in_flight(self, pid: Optional[int] = None) -> List[Projectile]:
        """Cruise missiles on their way (of ``pid``, or everyone's)."""
        return [p for p in self.projectiles if p.alive and p.kind == "missile"
                and (pid is None or p.owner == pid)]

    def missile_state(self, bid) -> dict:
        """Missile panel of launcher ``bid`` for the HUD ({} for other buildings)."""
        b = self._launcher(bid)
        if b is None:
            return {}
        md = b.defn.missile
        w = data.WEAPONS[md.weapon]
        can_buy, buy_reason = self.can_buy_missile(bid)
        can_launch, launch_reason = self.can_launch_missile(bid)
        loading = b.missile_state == "loading"
        prog = 1.0 if b.missile_state == "ready" else float(b.missile_progress)
        return {"state": b.missile_state, "progress": prog,
                "left": md.load_time * (1.0 - prog) if loading else 0.0,
                "load_time": md.load_time, "cost": md.cost, "loading": loading,
                "ready": b.missile_state == "ready", "halted": loading and not b.enabled,
                "can_buy": can_buy, "buy_reason": buy_reason, "can_launch": can_launch,
                "launch_reason": launch_reason, "radius": w.splash, "damage": w.damage,
                "in_flight": len(self.missiles_in_flight(b.owner)),
                # section 14: TARGET DESIGNATED quick option
                "designations": self.designations(b.owner),
                "can_launch_designated": can_launch and bool(self.designations(b.owner))}

    def has_radar(self, pid: int) -> bool:
        """Does ``pid`` own a completed, powered radar building (com station)?

        The minimap only works while this is True.
        """
        if not 0 <= pid < len(self.players) or self.players[pid].low_power:
            return False
        if self.storm_on:
            return False        # disturbed by the sandstorm (section 27)
        for e in self.entities.values():
            if (e.kind == "building" and e.owner == pid and e.complete
                    and e.defn.provides_radar and e.enabled):
                return True
        return False

    def ability_state(self, eid) -> dict:
        """Ability state of unit ``eid`` for the HUD (empty dict if it has none).

        See ARCHITECTURE.md section 9 for the keys.
        """
        u = self.get(eid)
        if u is None:
            return {}
        if u.kind == "building":
            return self._building_ability_state(u)
        out = {}
        d = u.defn
        if d.is_object:
            return {"lifetime": {"left": max(0.0, u.life_t), "total": d.lifetime}} \
                if d.lifetime > 0 else {}
        if d.can_attack_cmd:
            out["attack"] = {"ground": u.ground_range() > 0.0, "ram": d.can_ram,
                             "order": u.order if u.order in ("attack", "attack_ground",
                                                             "bombard", "ram") else "",
                             "point": u.fire_pos if u.order == "attack_ground" else None}
        if u.storm_grounded:
            # section 27: held on the ground by the sandstorm until it ends
            out["storm"] = {"grounded": True, "landing": u.storm_spot is not None,
                            "left": max(0.0, self.storm_end - self.time),
                            "passengers": bool(u.passengers) and u.storm_down}
        if u.ammo_max > 0:
            out["ammo"] = {"ammo": u.ammo, "max": u.ammo_max, "reload": u.reload,
                           "state": u.rearm_state}
        if u.missiles_max > 0:              # section 89: the Hawk's heat-seeking missiles
            out["missiles"] = {"left": u.missiles, "max": u.missiles_max}
        if u.flares_max and u.defn.gunship is None:     # section 102: the Vulture
            out["flares"] = {"left": u.gs_flares, "max": u.flares_max,
                             "next": u.gs_flare_t if u.gs_flares < u.flares_max else 0.0}
        if d.smoke is not None:             # section 118
            out["smoke"] = {"left": u.smoke_cd, "total": d.smoke.reload}
        if u.defn.gunship is not None:      # section 71
            gd = u.defn.gunship
            if u.defn.bomber is not None:
                out["bomber"] = {"barrels": u.bombs, "barrels_max": u.bombs_max,
                                 "run": u.gs_run, "phase": u.gs_run_phase}
            out["gunship"] = {"state": u.gs_state, "fuel": u.gs_fuel, "fuel_max": gd.fuel,
                              "flares": u.gs_flares, "flares_max": u.flares_max,
                                "auto": u.gs_auto, "engaged": u.gs_engaged,
                              "flare_left": u.gs_flare_t if u.gs_flares < u.flares_max else 0.0,
                              "wait": u.gs_wait, "cost": gd.refuel_cost,
                              "refuel": min(1.0, u.gs_t / gd.refuel_time)
                              if u.gs_state == "refuel" and u.gs_paid else 0.0}
        if u.role == "bulldozer" and (u.uranium or u.order == "take_uranium"):
            # uranium (section 46): carrying / loading progress / delivery target
            loading = None
            if u.order == "take_uranium" and u.uranium_t > 0.0:
                need = data.URANIUM_PICKUP_TIME if u.uranium_drop is not None \
                    else data.URANIUM_LOAD_TIME
                loading = min(1.0, u.uranium_t / need)
            out["uranium"] = {"carrying": bool(u.uranium), "loading": loading,
                              "target": u.uranium_bid if u.order == "deliver_uranium" else None,
                              "site": u.uranium_site, "drop": u.uranium_drop}
        if "land" in d.abilities:
            pad = self.get(u.rearm_id)
            qpos = None
            if pad is not None and pad.kind == "building" and u.id in pad.pad_queue:
                qpos = pad.pad_queue.index(u.id)
            out["land"] = {"state": u.rearm_state if u.order in ("rearm", "land") else "",
                           "pad": u.rearm_id, "queue_pos": qpos, "landed": u.landed,
                           "field": u.order == "land" and u.rearm_state == "field",
                           "field_down": u.field_down}
        if d.scanner is not None:
            out["scanner"] = {"count": u.scanners, "max": d.scanner.count,
                              "unlocked": self.ability_unlocked(u.owner, u.role, "scanner")}
        if u.can_fix_buildings:
            out["dozer"] = {"state": u.order, "fix_id": u.fix_id, "fix_state": u.fix_state,
                            "build_id": u.build_id, "queued": len(u.build_queue),
                            "ram": u.target_id if u.order == "ram" else None,
                            "plated": u.plated,
                            "ram_light": d.ram is not None and self.ability_unlocked(
                                u.owner, u.role, d.ram.unlock)}
        if d.repairable:
            ok, reason = self.can_sell_unit(u.id)
            out["sell"] = {"can": ok, "value": self.unit_sell_value(u.id), "reason": reason}
        if d.salvo is not None:
            sd = d.salvo
            out["salvo"] = {
                "ready": u.salvo_cooldown <= 0.0 and u.order != "salvo",
                "cooldown": u.salvo_cooldown, "reload": sd.reload,
                "progress": 1.0 - u.salvo_cooldown / sd.reload if sd.reload > 0 else 1.0,
                "firing": u.order == "salvo" and u.salvo_left < sd.count,
                "moving": u.order == "salvo" and u.salvo_left >= sd.count,
                "left": u.salvo_left, "count": sd.count,
                "range": sd.range_px, "radius": self.salvo_scatter_px(sd),
            }
        if d.bomb_load is not None or d.can_transport:
            v = u.carried
            out["heli"] = {
                "mode": u.heli_mode, "bombs": u.bombs, "max_bombs": u.bombs_max,
                "reload": u.reload, "rearm_state": u.rearm_state,
                "carrying": v.role if v is not None else None,
                "carried_id": v.id if v is not None else None,
                "carried_hp": v.hp_ratio() if v is not None else None,
                "can_bomb": (u.heli_mode == "bomber" and u.bombs > 0 and not u.has_cargo),
                "state": u.order,
                # section 13: troops on board, landing in the field
                "passengers": len(u.passengers), "capacity": u.troop_cap,
                "passenger_roles": [p.role for p in u.passengers],
                "carry_state": u.carry_state, "touchdown": u.touchdown,
                "boarding": len(u.load_ids) if u.order == "pickup" else 0,
            }
            if d.can_transport and d.can_bomb:
                other = "transport" if u.heli_mode == "bomber" else "bomber"
                ok, reason = self.can_set_heli_mode(u.id, other)
                pad = self.get(u.rearm_id)
                out["heli"].update(
                    landed=u.landed, can_switch=ok, switch_reason=reason,
                    queue=len(pad.pad_queue) if pad is not None and pad.kind == "building"
                    else 0)
        if d.ground_transport:
            # Patrol Jeep (section 15): troops on board, UNLOAD
            out["passengers"] = {
                "count": u.cargo_slots, "capacity": u.troop_cap,
                "roles": [p.role for p in u.passengers],
                "ids": [p.id for p in u.passengers],
                "names": [p.defn.name for p in u.passengers],
                "loading": u.order == "pickup",
                "boarding": len(u.load_ids) if u.order == "pickup" else 0,
                "can_unload": bool(u.passengers),
            }
            if d.boat_transport:
                # transport boat (section 52): vehicles and slots
                out["passengers"].update(
                    boat=True, vehicles=u.cargo_vehicles,
                    infantry=len(u.passengers) - u.cargo_vehicles,
                    vehicle_capacity=d.vehicle_capacity, slots=u.cargo_slots,
                    vehicle_slots=data.BOAT_VEHICLE_SLOTS,
                    shore=self.boat_shore(u) is not None,
                    can_unload=bool(u.passengers) and self.boat_shore(u) is not None)
        if d.med_vehicle is not None:
            out["med_vehicle"] = self.med_vehicle_state(u.id)
        if d.repairable and u.order == "repair":
            out["repair"] = {"state": u.repair_state, "station": u.repair_id}
        # part 3: infantry and armour
        f = d.fortify
        if f is None and d.outpost is not None and u.outpost_active:
            total = d.outpost.deploy_time
            prog = (1.0 - u.fortify_t / total
                    if u.fortify_state in ("deploying", "undeploying") else 1.0)
            out["fortify"] = {"state": u.fortify_state, "progress": prog, "time": total,
                              "fortified": u.fortified, "left": u.fortify_t,
                              "mark_range": 0.0, "min_range": 0.0}
        if d.outpost is not None:
            out["outpost"] = self.outpost_state(u.id)
        if d.mortar_jeep is not None:
            ok, why = self.mortar_jeep_check(u)
            out["mortar_jeep"] = {"active": ok, "reason": why, "name": d.mortar_jeep.name,
                                  "team": any(p.role == d.mortar_jeep.crew_role
                                              for p in u.passengers)}
        if f is not None:
            total = f.deploy_time
            if u.fortify_state in ("deploying", "undeploying") and total > 0:
                prog = 1.0 - u.fortify_t / total
            else:
                prog = 1.0
            out["fortify"] = {"state": u.fortify_state, "progress": prog, "time": total,
                              "fortified": u.fortified, "left": u.fortify_t,
                              "mark_range": u.max_mark_range(),
                              "min_range": f.min_range_px}
            if self.is_artillery(u):
                ok, reason = self.artillery_can_fire_at_mark(u.id)
                near = self.mark_by_id(u.mark_id) if u.order == "bombard" else None
                if near is None:
                    near = min(self.marks_of(u.owner), default=None,
                               key=lambda m: (m["x"] - u.x) ** 2 + (m["y"] - u.y) ** 2)
                inner, outer = self._artillery_rings(u.owner, d,
                                                     near["radius"] if near else 0.0)
                out["bombard"] = {"can": ok, "reason": reason,
                                  "marks": len(self.marks_of(u.owner)),
                                  "mark": u.mark_id if u.order == "bombard" else None,
                                  "inner": inner, "outer": outer}
        if d.can_fire_on_sight:
            out["fire_on_sight"] = {"on": u.fire_on_sight}
        if self.can_stance(u):
            out["stance"] = {"value": u.stance}
        if d.can_hold_fire:
            out["hold_fire"] = {"on": u.hold_fire,
                                "paused": u.order if u.hold_fire and u.order == "bombard"
                                else ""}
        if d.trophy is not None:
            unlocked = self.ability_unlocked(u.owner, u.role, "trophy")
            out["trophy"] = {"unlocked": unlocked, "cooldown": u.trophy_cd,
                             "reload": d.trophy.reload,
                             "ready": (unlocked and u.trophy_cd <= 0.0
                                       and (u.fortified or not d.trophy.needs_fortified))}
        if d.stealth is not None:
            out["stealth"] = {"hidden": u.hidden, "reveal": u.reveal_t}
        if d.can_designate or (d.outpost is not None and u.outpost_ready):
            ds = self.designation_of(u.id)
            out["designate"] = {"active": ds is not None, "auto": u.auto_designate,
                                "target": ds["target"] if ds else None,
                                "x": ds["x"] if ds else None, "y": ds["y"] if ds else None,
                                "following": bool(ds) and (u.goal is not None
                                                           or u.path_pending),
                                "range": self.designate_range(u)}
        if d.mark is not None:
            m = self.mark_of(u.id)
            out["mark"] = {"active": m is not None, "x": m["x"] if m else None,
                           "y": m["y"] if m else None, "id": m["id"] if m else None,
                           "left": max(0.0, m["until"] - self.time) if m else 0.0,
                           "permanent": True,
                           "age": self.time - m.get("placed", self.time) if m else 0.0,
                           "rings": self.mark_rings(m) if m else None,
                           "range": self.mark_range_px(u), "radius": d.mark.radius_px,
                           "duration": d.mark.duration}
        if d.can_sabotage:
            sd = d.sabotage
            active = u.order == "sabotage"
            out["sabotage"] = {"target": u.sabotage_id if active else None,
                               "progress": min(1.0, u.sabotage_t / sd.plant_time)
                               if active and sd.plant_time > 0 else 0.0,
                               "planting": active and u.sabotage_t > 0.0}
        if d.can_field_repair:
            active = u.order == "field_repair"
            out["field_repair"] = {"target": u.fix_id if active else None,
                                   "state": u.fix_state if active else "",
                                   "rate": d.field_repair_rate}
        return out

    # -- Patrol Jeep / MedVehicle (section 15) ------------------------------------
    # -- Recon Outpost (section 34) ---------------------------------------------------
    def outpost_check(self, u: Optional[Entity]) -> Tuple[bool, str]:
        """Is ``u`` a Recon Outpost right now: a unit with an ``OutpostDef`` carrying
        at least ``crew`` (2) snipers while its owner has the upgrade (Recon Drop)?
        Reasons: "Recon Outpost: needs 2 snipers on board (n/2)" /
        "Recon Outpost: needs <upgrade>"."""
        if u is None or u.kind != "unit" or u.defn.outpost is None or not u.alive:
            return False, "Not a Patrol Jeep"
        op = u.defn.outpost
        crew = sum(1 for p in u.passengers if p.role == op.crew_role)
        if crew < op.crew:
            return False, f"Recon Outpost: needs {op.crew} snipers on board ({crew}/{op.crew})"
        if not self.has_upgrade(u.owner, op.upgrade):
            return False, f"Recon Outpost: needs {self._upgrade_name(u.owner, op.upgrade)}"
        return True, ""

    def outpost_extras(self, u: Unit) -> List[Unit]:
        """The passengers of an outpost that are not its sniper crew: they shoot out of it."""
        op = u.defn.outpost
        need = op.crew if op is not None else 0
        out = []
        for p in u.passengers:
            if p.role == (op.crew_role if op is not None else "") and need > 0:
                need -= 1
                continue
            out.append(p)
        return out

    def outpost_deployed(self, u: Unit) -> bool:
        """A Recon Outpost that is fortifying / fortified: only its extra riders may get out
        (section 37); the two snipers can leave once it is folded up again."""
        return (u.defn.outpost is not None and u.outpost_active
                and u.fortify_state in ("deploying", "fortified"))

    def update_outpost(self, u: Unit, dt: float) -> None:
        """(Unit.update, every tick) Recon Outpost state: ``outpost_active`` (event
        ``outpost`` on a change; the outpost folds up again when it ends), hidden
        while fortified, the uncovering of hidden enemies nearby and the extra
        infantry shooting out of a fortified outpost."""
        op = u.defn.outpost
        active, reason = self.outpost_check(u)
        if active != u.outpost_active:
            u.outpost_active = active
            self.emit("outpost", pid=u.owner, id=u.id, x=u.x, y=u.y, active=active,
                      reason=reason)
            if not active:
                if u.fortify_state:
                    u.fortify_state, u.fortify_t = "", 0.0
                    self.emit("fortify", pid=u.owner, id=u.id, state="mobile", x=u.x, y=u.y)
                if len(u.passengers) > u.troop_cap:
                    self.cmd_unload([u.id], u.x, u.y)   # nobody stays on a seat that is gone
        if u.reveal_t > 0.0:
            u.reveal_t = max(0.0, u.reveal_t - dt)
        if not active:
            u.hidden = False
            return
        # a sensor: hidden enemies close by are uncovered (also while driving)
        for e in self.entities_in_radius(u.x, u.y, op.detect_px):
            if (e.kind == "unit" and e.alive and e.defn.stealth is not None
                    and self.hostile(e.owner, u.owner)):
                e.reveal(0.6)
        if u.fortify_state == "fortified":
            if self.enemy_near(u, op.reveal_px):
                u.reveal_t = max(u.reveal_t, op.reveal_time)    # an enemy came too close
            u.hidden = u.reveal_t <= 0.0
            if u.fire_on_sight and not u.hold_fire:
                self._outpost_garrison_tick(u, dt)
        else:
            u.hidden = False

    def mortar_jeep_check(self, u: Optional[Entity]) -> Tuple[bool, str]:
        """Is ``u`` a Mortar Jeep right now (section 76): a Patrol Jeep with a Mortar Team on
        board (it takes both seats) while its owner has a finished Repair Depot?
        Reasons: "Mortar Jeep: needs a Repair Depot" / "Not a Patrol Jeep"."""
        if u is None or u.kind != "unit" or u.defn.mortar_jeep is None or not u.alive:
            return False, "Not a Patrol Jeep"
        mj = u.defn.mortar_jeep
        if not any(p.role == mj.crew_role for p in u.passengers):
            return False, "Mortar Jeep: needs a Mortar Team on board"
        if not self.has_building(u.owner, mj.building):
            return False, f"Mortar Jeep: needs a {self._building_name(u.owner, mj.building)}"
        return True, ""

    def _building_name(self, pid: int, role: str) -> str:
        d = data.BUILDINGS.get((self.players[pid].faction, role))
        return d.name if d is not None else role

    def update_mortar_jeep(self, u: Unit, dt: float) -> None:
        """(Unit.update, every tick) ``mortar_active`` follows the crew and the Repair Depot
        (event ``mortar_jeep`` on a change); the weapon swaps MG <-> mortar grenade."""
        active, reason = self.mortar_jeep_check(u)
        if active != u.mortar_active:
            u.mortar_active = active
            u.sync_weapons()
            self.emit("mortar_jeep", pid=u.owner, id=u.id, x=u.x, y=u.y, active=active,
                      reason=reason)
        elif active and not u.weapons:
            u.sync_weapons()

    def update_crew_seat(self, u: Unit, dt: float) -> None:
        """(Unit.update) The rider of a Bastion Tank (section 38): an engineer repairs the tank
        (``field_repair_rate`` hp/s, free), a medic does nothing, any other infantry shoots out
        of it with its own weapons (unless the tank holds fire).

        The seat of a Mortar Team (section 76, ``UnitDef.fortify_seat``) exists while the team is
        fortified: its rider gets out when the team folds up (:meth:`release_seat`); a medic
        heals the team and the own infantry next to it, an engineer repairs the team."""
        seat = u.defn.fortify_seat
        if seat and u.fortify_state != "fortified":
            if u.passengers:
                self.release_seat(u)
            return
        u.garrison_t = getattr(u, "garrison_t", 0.0) - dt
        scan = u.garrison_t <= 0.0
        if scan:
            u.garrison_t += 0.3
        for p in u.passengers:
            p.x, p.y = u.x, u.y
            if p.defn.can_field_repair:
                if u.hp < u.max_hp:
                    u.hp = min(u.max_hp, u.hp + p.defn.field_repair_rate * dt)
                continue
            if p.role == "medic" and seat:
                self._seat_heal(u, p, dt)
                continue
            if p.role == "medic" or not p.weapons or u.hold_fire:
                continue
            t = self.get(p.target_id) if p.target_id is not None else None
            if scan:
                if (t is None or not t.alive or self.allied(t.owner, p.owner)
                        or not self.is_visible_to(t, p.owner)
                        or gap(p, t) > p.reach_vs(self, t)):
                    t = self.find_target(p)
                    p.target_id = t.id if t is not None else None
                    p.auto_target = True
            if t is not None:
                p.angle = math.atan2(t.y - p.y, t.x - p.x)
            p.update_weapons(self, dt, can_fire=True)

    #: a medic in a Mortar Team heals at most this many own infantry at once
    SEAT_HEAL_TARGETS = 3

    def _seat_heal(self, u: Unit, medic: Unit, dt: float) -> None:
        """The medic seated in a fortified Mortar Team heals the team and up to
        ``SEAT_HEAL_TARGETS - 1`` more hurt own infantry within its heal range
        (most damaged first) at its normal heal rate."""
        reach = medic.defn.heal_range * TILE
        rate = medic.defn.heal_rate * medic.upgrade_heal * dt
        cands = []
        for e in self._query(u.x, u.y, reach + TILE):
            if (e.kind != "unit" or not e.alive or e.owner != u.owner or not e.is_infantry
                    or e.carried_by is not None or e.defn.is_object
                    or e.hp >= e.max_hp - 1e-6):
                continue
            if e is not u and math.hypot(e.x - u.x, e.y - u.y) - e.radius > reach:
                continue
            cands.append((e.hp / max(1e-6, e.max_hp), e.id, e))
        if u.hp < u.max_hp - 1e-6 and not any(c[2] is u for c in cands):
            cands.append((u.hp / max(1e-6, u.max_hp), u.id, u))
        cands.sort(key=lambda c: c[:2])
        for _, _, e in cands[:self.SEAT_HEAL_TARGETS]:
            e.hp = min(e.max_hp, e.hp + rate)

    def release_seat(self, u: Unit) -> int:
        """The rider of a Mortar Team gets out beside it (the team packs up or an order
        says so).  Nobody fits: it waits inside and is tried again.  Returns riders out."""
        before = len(u.passengers)
        if before:
            self.unload_cargo(u)
            if u.passengers:
                self._bail_out(u, list(u.passengers))      # (any free walkable spot nearby)
                u.passengers = []
        return before - len(u.passengers)

    def _outpost_garrison_tick(self, u: Unit, dt: float) -> None:
        """The extra infantry of a fortified outpost shoot out of it (FIRE ON SIGHT)."""
        u.garrison_t = getattr(u, "garrison_t", 0.0) - dt
        scan = u.garrison_t <= 0.0
        if scan:
            u.garrison_t += 0.3
        for p in self.outpost_extras(u):
            p.x, p.y = u.x, u.y
            if not p.weapons:
                continue
            t = self.get(p.target_id) if p.target_id is not None else None
            if scan:
                if (t is None or not t.alive or self.allied(t.owner, p.owner)
                        or not self.is_visible_to(t, p.owner)
                        or gap(p, t) > p.reach_vs(self, t)):
                    t = self.find_target(p)
                    p.target_id = t.id if t is not None else None
                    p.auto_target = True
            if t is not None:
                p.angle = math.atan2(t.y - p.y, t.x - p.x)
            before = p.last_fire
            p.update_weapons(self, dt, can_fire=True)
            if p.last_fire != before:
                u.reveal_t = max(u.reveal_t, u.defn.outpost.reveal_time)   # a shot gives it away
                u.hidden = False

    def outpost_state(self, uid) -> dict:
        """HUD / AI view of a Patrol Jeep's outpost status ({} for other units)."""
        u = self.get(uid)
        if u is None or u.kind != "unit" or u.defn.outpost is None:
            return {}
        op = u.defn.outpost
        active, reason = self.outpost_check(u)
        return {"active": active, "reason": reason, "name": u.display_name,
                "snipers": sum(1 for p in u.passengers if p.role == op.crew_role),
                "needed": op.crew, "upgrade": self.has_upgrade(u.owner, op.upgrade),
                "upgrade_name": self._upgrade_name(u.owner, op.upgrade),
                "ready": u.outpost_ready, "hidden": u.hidden,
                "mark_range": u.outpost_range, "detect_radius": op.detect_px,
                "blip_radius": op.blip_px, "extras": len(self.outpost_extras(u)) if active else 0}

    def outposts(self, pid: Optional[int] = None, ready: Optional[bool] = None) -> List[Unit]:
        """Working Recon Outposts (of ``pid``); ``ready`` True: only fortified ones."""
        return [e for e in self.entities.values()
                if e.kind == "unit" and e.alive and e.defn.outpost is not None
                and e.outpost_active and (pid is None or e.owner == pid)
                and (ready is None or e.outpost_ready == ready)]

    def outpost_blips(self, pid: int) -> List[Tuple[float, float, int]]:
        """Markers (x, y, id) of enemy entities that fortified outposts of ``pid`` sense
        within their blip radius although the owner cannot see them (fog of war or
        hidden): only a marker, nothing else is revealed.  Never a submerged
        U-Boat (section 91)."""
        out = {}
        for u in self.outposts(pid, ready=True):
            for e in self.entities_in_radius(u.x, u.y, u.defn.outpost.blip_px):
                if (e.alive and e.owner != pid and e.id not in out and e.kind in ("unit", "building")
                        and not (e.kind == "unit" and (e.defn.is_object
                                                       or (e.defn.submarine and e.hidden)))
                        and not self.is_visible_to(e, pid)):
                    out[e.id] = (e.x, e.y, e.id)
        return list(out.values())

    def med_vehicle_check(self, u: Optional[Entity]) -> Tuple[bool, str]:
        """Is ``u`` a MedVehicle right now: a unit with a ``MedVehicleDef``
        carrying EXACTLY ``medics`` (2) medics while its owner has the upgrade
        (Advanced Medic Training)?  Reasons: "Not a Patrol Jeep",
        "MedVehicle: needs 2 medics on board (n/2)",
        "MedVehicle: needs Advanced Medic Training" (the faction's name)."""
        if u is None or u.kind != "unit" or u.defn.med_vehicle is None or not u.alive:
            return False, "Not a Patrol Jeep"
        mv = u.defn.med_vehicle
        medics = sum(1 for p in u.passengers if p.role == mv.medic_role)
        if medics != mv.medics:
            return False, f"MedVehicle: needs {mv.medics} medics on board ({medics}/{mv.medics})"
        if not self.has_upgrade(u.owner, mv.upgrade):
            return False, f"MedVehicle: needs {self._upgrade_name(u.owner, mv.upgrade)}"
        return True, ""

    def _upgrade_name(self, pid: int, uid: str) -> str:
        f = self.players[pid].faction
        d = data.UPGRADES.get((f, uid))
        return d.name if d is not None else uid

    def med_heal_rate(self, pid: int, mv: Optional[data.MedVehicleDef] = None) -> float:
        """hp / s a MedVehicle of ``pid`` gives each patient: the trained
        medic's rate (``heal_rate x heal_mult x heal_speed_mult``)."""
        role = mv.medic_role if mv is not None else "medic"
        md = data.unit_def(self.players[pid].faction, role)
        return (md.heal_rate * self.upgrade_factor(pid, role, "heal_mult")
                * self.upgrade_factor(pid, role, "heal_speed_mult"))

    def med_heal_candidates(self, u: Unit) -> List[Unit]:
        """Up to ``max_targets`` (5) damaged own infantry within the
        MedVehicle's range (centre distance minus the patient's radius), the
        most damaged (lowest hp share) first.  Never vehicles, aircraft,
        carried units or the jeep itself."""
        mv = u.defn.med_vehicle
        if mv is None:
            return []
        reach = mv.range_px
        cands = []
        for e in self._query(u.x, u.y, reach + TILE):
            if (e.kind != "unit" or e is u or not e.alive or e.owner != u.owner
                    or not e.is_infantry or e.is_air or e.defn.is_object
                    or e.carried_by is not None or e.hp >= e.max_hp - 1e-6):
                continue
            d = math.hypot(e.x - u.x, e.y - u.y)
            if d - e.radius > reach:
                continue
            cands.append((e.hp / max(1e-6, e.max_hp), d, e.id, e))
        cands.sort(key=lambda c: c[:3])
        return [c[3] for c in cands[:mv.max_targets]]

    def update_med_vehicle(self, u: Unit, dt: float) -> None:
        """(Unit.update, every tick) MedVehicle state and healing: refresh
        ``med_active`` (event ``med_vehicle`` on a change), choose the patients
        every ``scan_every`` s and heal each by ``med_heal_rate * dt``
        (moving or standing; the medics inside never heal by themselves).
        While it heals, a ``med_heal`` event every ``pulse_every`` s."""
        mv = u.defn.med_vehicle
        active, reason = self.med_vehicle_check(u)
        if active != u.med_active:
            u.med_active = active
            u.med_t = 0.0
            u.med_pulse_t = 0.0
            self.emit("med_vehicle", pid=u.owner, id=u.id, x=u.x, y=u.y, active=active,
                      reason=reason)
        if not active:
            u.med_targets = []
            return
        u.med_t -= dt
        if u.med_t <= 0.0:
            u.med_t = mv.scan_every
            u.med_targets = [e.id for e in self.med_heal_candidates(u)]
        if not u.med_targets:
            return
        rate = self.med_heal_rate(u.owner, mv) * dt
        reach = mv.range_px
        healed = []
        for tid in u.med_targets:
            t = self.entities.get(tid)
            if (t is None or not t.alive or t.kind != "unit" or t.carried_by is not None
                    or t.hp >= t.max_hp - 1e-6
                    or math.hypot(t.x - u.x, t.y - u.y) - t.radius > reach):
                continue
            t.hp = min(t.max_hp, t.hp + rate)
            healed.append(tid)
        u.med_targets = healed
        u.med_pulse_t -= dt
        if healed and u.med_pulse_t <= 0.0:
            u.med_pulse_t = mv.pulse_every
            self.emit("med_heal", pid=u.owner, id=u.id, x=u.x, y=u.y, targets=list(healed),
                      count=len(healed))

    def med_vehicle_state(self, uid) -> dict:
        """HUD / AI view of a Patrol Jeep's MedVehicle status ({} for other
        units): {"active", "reason", "name" (display name), "medics" (on
        board), "needed" (2), "upgrade" (researched), "upgrade_name",
        "targets" (ids healed now), "max_targets", "range" px, "rate" hp/s}."""
        u = self.get(uid)
        if u is None or u.kind != "unit" or u.defn.med_vehicle is None:
            return {}
        mv = u.defn.med_vehicle
        active, reason = self.med_vehicle_check(u)
        return {"active": active, "reason": reason, "name": u.display_name,
                "medics": sum(1 for p in u.passengers if p.role == mv.medic_role),
                "needed": mv.medics, "upgrade": self.has_upgrade(u.owner, mv.upgrade),
                "upgrade_name": self._upgrade_name(u.owner, mv.upgrade),
                "targets": list(u.med_targets) if active else [],
                "max_targets": mv.max_targets, "range": mv.range_px,
                "rate": self.med_heal_rate(u.owner, mv)}

    def med_vehicles(self, pid: Optional[int] = None, active: Optional[bool] = True
                     ) -> List[Unit]:
        """Patrol Jeeps (of ``pid``) that are (``active`` True) / are not
        (False) MedVehicles; ``active`` None: every jeep with a MedVehicleDef."""
        return [e for e in self.entities.values()
                if e.kind == "unit" and e.alive and e.defn.med_vehicle is not None
                and (pid is None or e.owner == pid)
                and (active is None or e.med_active == active)]

    def med_heal_targets(self, pid: Optional[int] = None) -> Dict[int, int]:
        """Infantry id -> MedVehicle id for everything MedVehicles (of
        ``pid``) heal right now (GFX: draw the heal effect on them)."""
        out = {}
        for u in self.med_vehicles(pid):
            for tid in u.med_targets:
                out.setdefault(tid, u.id)
        return out

    def troop_carriers(self, pid: int, ground: Optional[bool] = None) -> List[Unit]:
        """Own units of ``pid`` that can take infantry on board now
        (:meth:`troop_carrier`); ``ground`` True: only Patrol Jeeps, False:
        only Atlases."""
        return [e for e in self.entities.values()
                if e.kind == "unit" and e.alive and e.owner == pid and self.troop_carrier(e)
                and not e.defn.fortify_seat and (ground is None or e.defn.ground_transport == ground)]

    def unit_name(self, uid) -> str:
        """Display name of entity ``uid`` ("MedVehicle" for an active one)."""
        e = self.get(uid)
        if e is None:
            return ""
        return e.display_name if e.kind == "unit" else e.defn.name

    def _building_ability_state(self, b: Building) -> dict:
        """Building part of :meth:`ability_state` (section 10.5)."""
        ok, reason = self.can_sell(b.id)
        out = {"sell": {"can": ok, "value": self.sell_value(b.id), "reason": reason,
                        "refund": int(round(self.production_refund_value(b, full=True)))},
               "power": {"can_disable": b.defn.can_disable, "enabled": b.enabled}}
        if b.defn.researches:
            out["research"] = self.research_state(b.id)
        dd = b.defn.detector
        if dd is not None:
            ok, reason = self.can_detect(b.id)
            out["detect"] = {"ready": ok, "cooldown": b.recon_cd, "total": dd.cooldown,
                             "radius": dd.radius_px, "duration": dd.duration, "reason": reason}
        if b.role.startswith("garrison_") and self._lm_sites:
            info = self.landmark_info(b.id)         # (section 46)
            if info is not None:
                out["landmark"] = info
        if b.defn.garrison and b.role == "main_building":
            out["garrison"] = {"count": sum(1 for p in b.passengers if p.is_infantry),
                               "cap": b.defn.garrison,
                               "dozer": any(not p.is_infantry for p in b.passengers),
                               "dozer_cap": b.defn.dozer_slot}
        rd = b.defn.recon
        if rd is not None:
            ok, reason = self.can_recon(b.id)
            out["recon"] = {"ready": ok, "cooldown": b.recon_cd, "total": rd.cooldown,
                            "radius": rd.radius_px, "duration": rd.duration, "reason": reason}
        if b.defn.rearms_aircraft:
            out["pad"] = {"landed": b.docked_id, "queue": list(self.pad_queue_clean(b))}
        if b.defn.missile is not None:
            out["missile"] = self.missile_state(b.id)
        if b.burn_t > 0.0:
            out["burning"] = {"left": b.burn_t, "by": b.burn_by}
        return out

    def smart_action(self, ids, x: float, y: float) -> str:
        """What :meth:`cmd_smart` would do for ``ids`` at (x, y) (context cursor).

        One of ``"bomb"``, ``"pickup"``, ``"unload"``, ``"repair"`` (also:
        parking on a repair pad), ``"land"`` (helicopters on an own
        heliport), ``"harvest"``, ``"build"``,
        ``"repair_building"``, ``"heal"``, ``"field_repair"`` (engineers on an
        own damaged vehicle), ``"sabotage"`` (engineers on an enemy building),
        ``"attack"`` (also: bulldozers ramming, fortified artillery
        bombarding a clicked own sniper mark), ``"rebuild_bridge"`` /
        ``"repair_bridge"`` (bulldozers on a seen destroyed / damaged bridge,
        section 32), ``"pickup"`` (also: infantry
        boarding a clicked own transport), ``"move"`` or ``""`` (no own
        units).  The most specific action of the group wins.
        """
        units = self._units(ids)
        if not units:
            return ""
        pid = units[0].owner
        units = [u for u in units if u.owner == pid]
        target = self._smart_target(units, self.entity_at(x, y, visible_to=pid), x, y)
        plan = self._smart_plan(units, target, x, y)
        for kind in ("bomb", "pickup", "board", "deck", "unload", "repair", "park", "land", "harvest",
                     "haul", "tank_unload",
                     "rebuild_bridge", "repair_bridge", "collect", "deliver_uranium",
                     "take_uranium", "harvest_field", "build", "repair_building", "heal",
                     "fuel_plane", "field_repair", "sabotage",
                     "garrison", "remote", "bombard", "ram", "attack"):
            if plan.get(kind):
                return _SMART_ALIASES.get(kind, kind)
        return "move"

    def _smart_target(self, units: List[Unit], target: Optional[Entity], x: float,
                      y: float) -> Optional[Entity]:
        """The entity a right-click at (x, y) is meant for.

        A click on a unit standing on an own repair station's pad counts as a
        click on the station when the group has damaged units it repairs.
        """
        if target is None or target.kind != "unit" or not units:
            return target
        pid = units[0].owner
        tx, ty = int(x // TILE), int(y // TILE)
        if target.owner != pid or not self.map.in_bounds(tx, ty):
            return target
        st = self.entities.get(self.building_grid[ty * self.map.width + tx])
        if st is None or st.owner != pid or not self.repair_usable(st):
            return target
        for u in units:
            if (u is not target and u.defn.repairable and u.hp < u.max_hp - 1e-6
                    and self.repair_usable(st, u)):
                return st
        return target

    def _uranium_source(self, pid: int, target: Optional[Entity], x: Optional[float],
                        y: Optional[float]) -> Optional[Tuple[Optional[int], Optional[int]]]:
        """(site id, crate id) a right-click of ``pid`` takes uranium from:
        an own nuclear plant (``target``), a free one at (x, y) or a seen
        crate there (section 46); None if there is none."""
        if target is not None:
            if target.kind == "building" and target.role == "garrison_nuclear" \
                    and target.owner == pid:
                st = self.site_of_building(target.id)
                if st is not None:
                    return (st["id"], None)
            return None
        if x is None or y is None:
            return None
        st = self.site_at(x, y, pid)
        if st is not None and st.get("landmark") is not None and st["kind"] == "nuclear":
            return (st["id"], None)
        if self.uranium_drops:
            c = self.uranium_at(x, y, pid)
            if c is not None:
                return (None, c["id"])
        return None

    def _uranium_takers(self, units: List[Unit], src) -> List[Unit]:
        """The bulldozers of ``units`` that may take uranium from ``src``."""
        if src is None:
            return []
        sid, drop = src
        return [u for u in units if u.role == "bulldozer" and not u.tanker
                and self.can_take_uranium(u, sid, drop, known=True)[0]]

    def _smart_plan(self, units: List[Unit], target: Optional[Entity],
                    x: Optional[float] = None, y: Optional[float] = None) -> Dict[str, list]:
        """Split a right-click group by action (shared by cmd_smart / smart_action).

        Bombers bomb only an explicitly clicked enemy ground target: a
        right-click on empty ground is always a plain move (section 10.1; the
        ATTACK command bombs a spot).  Helicopters land on a clicked own
        heliport.  A carrying transport whose drop zone has no free spot
        just moves there.
        """
        pid = units[0].owner
        plan: Dict[str, list] = {}
        rest = []
        if target is None and x is not None and y is not None and self.bridges:
            # bulldozers: a right-click on a seen destroyed / damaged bridge
            # rebuilds / repairs it (section 32)
            br = self.bridge_at(x, y, pid)
            if self.bridge_needs_work(br):
                dz = [u for u in units if self.can_work_bridge(u)]
                if dz:
                    key = "rebuild_bridge" if br["state"] == "destroyed" else "repair_bridge"
                    plan[key] = dz
                    units = [u for u in units if u not in dz]
        if target is None and x is not None and y is not None and self.barrels:
            # harvesters, tankers: a right-click on a seen loose barrel fetches its oil
            if self.barrel_at(x, y, pid) is not None:
                hv = [u for u in units if self.takes_barrels(u)]
                if hv:
                    plan["collect"] = hv
                    units = [u for u in units if u not in hv]
        if self.wrecks and x is not None and y is not None and not plan.get("collect") \
                and target is None and self.wreck_at(x, y, pid) is not None:
            sc = [u for u in units if u.defn.scavenges]     # Scavengers: strip the wreck
            if sc:
                plan["collect"] = sc
                units = [u for u in units if u not in sc]
        if x is not None and y is not None and (target is None or target.owner != pid):
            # fortified artillery: a right-click into an own sniper mark bombards it
            arty, _mark = self._bombarding(units, x, y)
            if arty:
                plan["bombard"] = arty
                units = [u for u in units if u not in arty]
        for u in units:
            d = u.defn
            if (target is not None and target.owner == pid and target.kind == "building"
                    and d.repairable and u.hp < u.max_hp - 1e-6
                    and self.repair_usable(target, u)):
                plan.setdefault("repair", []).append(u)
            elif (len(units) == 1 and target is not None and target.owner == pid
                  and target.kind == "building" and not u.has_cargo
                  and self.repair_usable(target, u)):
                # a single undamaged vehicle / helicopter parks on the pad
                plan.setdefault("park", []).append(u)
            elif (target is not None and "land" in d.abilities and not u.has_cargo
                  and self.rearm_pad_usable(target, pid)):
                plan.setdefault("land", []).append(u)
            elif d.can_transport and u.heli_mode == "transport":
                if (target is not None and target.kind == "unit" and target is not u
                        and self.can_load(u, target)):
                    plan.setdefault("pickup", []).append(u)
                else:
                    # a loaded Atlas moves normally on a ground click; it
                    # unloads only with the UNLOAD button (it lands where it is)
                    rest.append(u)
            elif (d.ground_transport and not d.fortify_seat and target is not None
                  and target.kind == "unit"
                  and target is not u and target.owner == pid and self.can_load(u, target)):
                # Patrol Jeep on own infantry: load it (it walks over and gets in);
                # with passengers a ground click is a plain move (section 15)
                plan.setdefault("pickup", []).append(u)
            elif (self._bomber_ready(u) and target is not None
                  and self.hostile(target.owner, pid)
                  and not target.air_layer):
                plan.setdefault("bomb", []).append(u)
            else:
                rest.append(u)
        if target is None:
            if x is not None and y is not None:
                # bulldozers on a free nuclear plant / a seen uranium crate:
                # take the uranium (section 46)
                dz = self._uranium_takers(rest, self._uranium_source(pid, None, x, y))
                if dz:
                    plan["take_uranium"] = dz
                    rest = [u for u in rest if u not in dz]
                inf = [u for u in rest if u.is_infantry and not u.defn.is_object]
                if inf and self.site_at(x, y, pid) is not None:
                    plan["garrison"] = inf              # a free fortified ruin (section 22)
                    rest = [u for u in rest if u not in inf]
                # harvesters on a shallow oil field: scoop it (section 14)
                hv = [u for u in rest if u.defn.can_harvest and not u.defn.scavenges]
                f = self.field_at_px(x, y) if hv else None
                if f is not None and (any(self.field_scoopable(f.id, h) for h in hv) or (
                        self.field_rig(f.id) is not None
                        and self.field_rig(f.id).owner == pid
                        and self.rig_usable(self.field_rig(f.id), pid))):
                    plan["harvest_field"] = hv
                    rest = [u for u in rest if u not in hv]
            plan["move"] = rest
            return plan
        if target.owner != pid and self.allied(target.owner, pid):
            # section 80: an ally's unit / building is no target (and nothing
            # of an ally can be boarded, used or repaired): a plain move
            plan["move"] = rest
            return plan
        if (target.owner != pid and target.kind == "unit" and not target.is_infantry
                and not target.is_air and not target.defn.is_object
                and target.carried_by is None):
            rem = [u for u in rest if u.defn.remote_charge is not None]
            if rem:
                plan["remote"] = rem                # Sand Mutants rig an enemy vehicle
                rest = [u for u in rest if u not in rem]
        if target.owner != pid:
            if target.kind == "building":
                sab = [u for u in rest if u.defn.can_sabotage]
                if sab:
                    plan["sabotage"] = sab
                    rest = [u for u in rest if u not in sab]
            ram = [u for u in rest if self.can_ram(u, target)]
            if ram:
                # bulldozers ram enemy buildings (light vehicles: heavy armor)
                plan["ram"] = ram
                rest = [u for u in rest if u not in ram]
            att = [u for u in rest if u.can_attack(target)]
            plan["attack"] = att
            plan["move"] = [u for u in rest if not u.can_attack(target)]
            return plan
        if target.kind == "building":
            # uranium (section 46): carriers deliver at an own main building /
            # power plant, bulldozers load at an own nuclear plant
            if self.uranium_target_ok(target, pid):
                car = [u for u in rest if u.uranium]
                if car:
                    plan["deliver_uranium"] = car
                    rest = [u for u in rest if u not in car]
            elif target.role == "garrison_nuclear":
                dz = self._uranium_takers(rest, self._uranium_source(pid, target, x, y))
                if dz:
                    plan["take_uranium"] = dz
                    rest = [u for u in rest if u not in dz]
            if target.defn.garrison > 0:
                inf = [u for u in rest if u.is_infantry and not u.defn.is_object]
                if inf and target.garrison_room > 0:
                    plan["garrison"] = inf              # join an own garrison (section 22)
                    rest = [u for u in rest if u not in inf]
                if target.defn.dozer_slot and target.dozer_room > 0 and (
                        target.hp >= target.max_hp - 1e-6):
                    dz = [u for u in rest if u.defn.can_build and not u.is_infantry
                          and u.defn.category == "vehicle"]
                    if dz:                              # a bulldozer hides in the main building
                        plan["garrison"] = plan.get("garrison", []) + dz[:1]
                        rest = [u for u in rest if u not in dz[:1]]
            if target.role == "oil_rig" and target.complete:
                hv = [u for u in rest if u.defn.can_harvest and not u.defn.scavenges]
                if hv:
                    plan["harvest"] = hv
                    rest = [u for u in rest if u not in hv]
            elif target.role == "sea_oil_rig" and target.complete:
                tk = [u for u in rest if u.defn.naval and u.defn.cargo_capacity]
                if tk:
                    plan["haul"] = tk
                    rest = [u for u in rest if u not in tk]
            elif target.role == "refinery" and target.complete:
                hv = [u for u in rest if u.defn.can_harvest and u.cargo > 0]
                if hv:
                    plan["unload_oil"] = hv
                    plan["harvest"] = hv
                    rest = [u for u in rest if u not in hv]
                tk = [u for u in rest if u.defn.naval and u.defn.cargo_capacity and u.cargo > 0]
                if tk and target.in_water:
                    plan["tank_unload"] = tk
                    rest = [u for u in rest if u not in tk]
            if not target.complete:
                dz = [u for u in rest if u.builds]
                if dz:
                    plan["build"] = dz
                    rest = [u for u in rest if u not in dz]
            elif target.hp < target.max_hp - 1e-6:
                dz = [u for u in rest if self.building_repairable(target, u)]
                if dz:
                    plan["repair_building"] = dz
                    rest = [u for u in rest if u not in dz]
        elif target.kind == "unit" and any(self.can_fuel_plane(u, target) for u in rest):
            # section 97: loaded tankers right-clicking an own plane in the open
            tk = [u for u in rest if self.can_fuel_plane(u, target)]
            plan["fuel_plane"] = tk
            rest = [u for u in rest if u not in tk]
        elif (target.kind == "unit" and "module" in target.defn.abilities
              and any(self.deck_reason(target, u) != "-" for u in rest)):
            # a Longbow / Bastion right-clicking an own Corvette: onto its stern (section 69)
            on = [u for u in rest if self.deck_reason(target, u) != "-"]
            plan["deck"] = on
            rest = [u for u in rest if u not in on]
        elif (target.kind == "unit" and target.defn.boat_transport
              and any(self.boat_can_load(target, u) for u in rest)):
            # ground units right-clicking an own transport boat: board it (section 52)
            on = [u for u in rest if self.boat_can_load(target, u)]
            plan["board"] = on
            rest = [u for u in rest if u not in on]
        elif (target.kind == "unit"
              and (target.defn.can_transport or target.defn.ground_transport)
              and any(u.is_infantry and self.can_load(target, u) for u in rest)):
            # infantry right-clicking an own transport / Patrol Jeep: board it
            # (engineers repair a damaged jeep first: section 15; a tank seat is boarded
            # instead - the engineer inside repairs it, section 38)
            eng = [u for u in rest if self.field_repairable(target, u)
                   and not (target.defn.crew_seat and self.can_load(target, u))]
            if eng:
                plan["field_repair"] = eng
                rest = [u for u in rest if u not in eng]
            inf = [u for u in rest if u.is_infantry]
            if inf:
                plan["board"] = inf
                rest = [u for u in rest if u not in inf]
        elif target.kind == "unit" and target.is_infantry and target.hp < target.max_hp:
            md = [u for u in rest if u.defn.can_heal and u.id != target.id]
            if md:
                plan["heal"] = md
                rest = [u for u in rest if u not in md]
        elif target.kind == "unit" and self.field_repairable(target):
            eng = [u for u in rest if self.field_repairable(target, u)]
            if eng:
                plan["field_repair"] = eng
                rest = [u for u in rest if u not in eng]
        plan["move"] = rest
        return plan

    # ------------------------------------------------------------------
    # helpers used by entities
    # ------------------------------------------------------------------
    def request_path(self, unit: Unit) -> None:
        """Queue a path computation toward ``unit.goal`` (served by budget)."""
        if not unit.path_pending:
            unit.path_pending = True
            self.path_queue.append(unit.id)

    def _serve_paths(self) -> None:
        """Serve queued path requests within the per-tick expansion budget.

        Units of a group that start close together and go to nearby goals
        share one A* search: the waypoints of a path computed earlier in the
        same tick are reused when the unit can see its first waypoint and the
        last shared waypoint can see the unit's own goal.

        A search is never allowed to blow the budget: once the budget of the
        tick is used up, the search in progress is suspended and resumed
        first thing next tick (the unit keeps waiting with ``path_pending``).
        """
        q = self.path_queue
        if q:
            for uid in [i for i in q if getattr(self.entities.get(i), "kind", "") == "unit"
                        and self.entities[i].defn.naval]:
                q.remove(uid)
                self._ship_path(self.entities[uid])
        pf = self.pf
        work0 = pf.work
        searched = 0
        shared: List[Tuple[int, int, int, int, List[Tuple[float, float]]]] = []
        while True:
            # A* expansions + line-of-sight work (smoothing, shared paths)
            spent = searched + (pf.work - work0) // LINE_STEPS_PER_EXPANSION
            if spent >= PATH_BUDGET:
                break
            act = self._active_search
            if act is not None:
                uid, goal, search = act
                u = self.entities.get(uid)
                if u is None or not u.alive or not u.path_pending or search.abandoned:
                    # unit gone / stopped meanwhile (or the search was reset)
                    self._active_search = None
                    if u is not None and u.alive and u.path_pending:
                        q.insert(0, uid)
                    continue
                before = search.expansions
                done = search.run(PATH_BUDGET - spent)
                searched += search.expansions - before + 20
                if not done:
                    break
                self._active_search = None
                if u.goal != goal:
                    q.insert(0, uid)         # re-ordered while we searched: search again
                    continue
                u.path_pending = False
                path = search.path()
                self._share(shared, u, goal, path, search)
                u.path = list(path)
                continue
            if not q:
                break
            uid = q.pop(0)
            u = self.entities.get(uid)
            if u is None or not u.alive or not u.path_pending:
                continue
            if u.goal is None:
                u.path_pending = False
                continue
            gx, gy = u.goal
            clearance = min(12.0, u.radius + 2.0)
            stx, sty = int(u.x // TILE), int(u.y // TILE)
            gtx, gty = int(gx // TILE), int(gy // TILE)
            path = None
            if pf.passable(gtx, gty):
                for (a, b, c, d, pts) in shared:
                    if abs(a - stx) > 6 or abs(b - sty) > 6 or abs(c - gtx) > 5 \
                            or abs(d - gty) > 5:
                        continue
                    lx, ly = pts[-2]
                    if not pf.line_clear(lx, ly, gx, gy, clearance):
                        continue
                    # join the shared path at the furthest visible early waypoint
                    for i in range(min(3, len(pts) - 1) - 1, -1, -1):
                        fx, fy = pts[i]
                        if pf.line_clear(u.x, u.y, fx, fy, clearance):
                            path = pts[i:-1] + [(gx, gy)]
                            break
                    if path is not None:
                        break
            if path is None:
                self._active_search = (uid, u.goal,
                                       pf.start_search(u.x, u.y, gx, gy, clearance=clearance))
                continue
            u.path_pending = False
            u.path = list(path)

    def _ship_path(self, u: Unit) -> None:
        """Path of a ship over water (computed at once: few ships, small grids)."""
        if not u.alive or not u.path_pending:
            return
        u.path_pending = False
        if u.goal is None:
            return
        npf = self.npf
        gx, gy = u.goal
        gtx, gty = int(gx // TILE), int(gy // TILE)
        if not npf.passable(gtx, gty):
            near = npf.nearest_passable(gtx, gty, max_radius=40)
            if near is None:
                u.stop_moving()
                return
            gx, gy = (near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE
        u.goal = (gx, gy)
        if u.tank_routes and u.order == "tank":
            path = self._tank_route_path(u, gx, gy)       # (an AI tanker: section 63)
            if path:
                u.path = path
                return
        path = npf.find_path(u.x, u.y, gx, gy, clearance=min(14.0, u.radius))
        if not path:
            u.stop_moving()
            return
        u.path = list(path)

    def _tank_route_path(self, u: Unit, gx: float, gy: float) -> Optional[list]:
        """Path of an AI tanker along the route of its haul leg (section 63):
        from the route's waypoint nearest to it (the next one once it is past
        it) to the goal (gx, gy); a stretch the ship cannot sail straight
        (pushed off the route, another berth) is searched.  None: no route for
        this leg / goal (the plain path is used)."""
        leg = "ref" if u.tank_state in ("to_ref", "unloading") else "rig"
        wps = u.tank_routes.get(leg)
        if not wps or math.hypot(wps[-1][0] - gx, wps[-1][1] - gy) > TANK_ROUTE_GOAL_PX:
            return None
        npf = self.npf
        clr = min(14.0, u.radius)
        i = min(range(len(wps)), key=lambda k: ((wps[k][0] - u.x) ** 2 + (wps[k][1] - u.y) ** 2, k))
        if i + 1 < len(wps) and math.hypot(wps[i + 1][0] - u.x, wps[i + 1][1] - u.y) <= \
                math.hypot(wps[i + 1][0] - wps[i][0], wps[i + 1][1] - wps[i][1]):
            i += 1                      # (already past waypoint i)
        pts = [tuple(p) for p in wps[i:-1]] + [(gx, gy)]
        out: list = []
        x, y = u.x, u.y
        for px, py in pts:
            if math.hypot(px - x, py - y) < 1.0:
                continue
            if npf.line_clear(x, y, px, py, clr):
                out.append((px, py))
            else:
                leg_path = npf.find_path(x, y, px, py, clearance=clr)
                if not leg_path:
                    return None
                out.extend(leg_path)
            x, y = out[-1]
        if not out:
            out = [(gx, gy)]
        out[-1] = (gx, gy)
        return out

    def route_berth(self, b: Building, u: Unit, pt) -> Optional[Tuple[float, float]]:
        """The berth (tile centre, px) of an AI route's end ``pt`` at building
        ``b`` (section 63): ``pt``'s tile when it is an open water tile next to
        ``b`` in ``u``'s water body; when another ship sits there, the free one
        of those nearest to it.  None: ``pt`` is no berth of ``b``."""
        npf = self.npf
        ptx, pty = int(pt[0] // TILE), int(pt[1] // TILE)
        comp = npf.component(*u.tile())
        ring = [t for t in self._ring_tiles(b)
                if npf.passable(*t) and (not comp or npf.component(*t) == comp)]
        if (ptx, pty) not in ring:
            return None
        best, bestk = None, None
        for tx, ty in ring:
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            if any(e.kind == "unit" and e is not u and e.alive and e.defn.naval
                   and abs(e.x - cx) < TILE * 0.6 and abs(e.y - cy) < TILE * 0.6
                   for e in self._query(cx, cy, TILE)):
                continue
            k = ((tx - ptx) ** 2 + (ty - pty) ** 2, ty, tx)
            if bestk is None or k < bestk:
                best, bestk = (cx, cy), k
        if best is None:
            return ((ptx + 0.5) * TILE, (pty + 0.5) * TILE)
        return best

    @staticmethod
    def _share(shared, u: Unit, goal, path, search) -> None:
        """Offer a freshly searched path for reuse by the rest of the tick."""
        if len(path) >= 3 and search.expansions > 50:
            shared.append((int(u.x // TILE), int(u.y // TILE), int(goal[0] // TILE),
                           int(goal[1] // TILE), path))
            if len(shared) > 8:
                shared.pop(0)

    def adjacent_spot(self, b: Building, x: float, y: float) -> Tuple[float, float]:
        """Centre of the passable tile around ``b`` closest to (x, y)."""
        best = None
        bestd = 1e18
        for tx, ty in self._ring_tiles(b):
            if not self.pf.passable(tx, ty):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < bestd:
                best, bestd = (cx, cy), d
        if best is None:
            near = self.pf.nearest_passable(int(b.x // TILE), int(b.y // TILE))
            if near is None:
                return (b.x, b.y)
            return ((near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE)
        return best

    def build_spot(self, site: Building, unit: Unit, attempt: int = 0
                   ) -> Tuple[float, float]:
        """Where a bulldozer should drive to work on ``site``.

        Candidates are the passable tiles around the footprint that the unit
        can reach, free ones (no other ground unit on them) first, each
        group closest first.  ``attempt`` > 0 (the previous approach failed)
        cycles to the next candidate instead of retrying the same crowded
        tile.
        """
        pf = self.pf
        utx, uty = unit.tile()
        comp = pf.component(utx, uty)
        if not comp:
            near = pf.nearest_passable(utx, uty, max_radius=4)
            comp = pf.component(*near) if near is not None else 0
        free = []
        busy = []
        for tx, ty in self._ring_tiles(site):
            if not pf.passable(tx, ty) or (comp and pf.component(tx, ty) != comp):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = (cx - unit.x) ** 2 + (cy - unit.y) ** 2
            occupied = any(e.kind == "unit" and e is not unit and e.alive and not e.is_air
                           and abs(e.x - cx) < TILE * 0.5 and abs(e.y - cy) < TILE * 0.5
                           for e in self._query(cx, cy, TILE))
            (busy if occupied else free).append((d, cx, cy))
        cands = sorted(free) + sorted(busy)
        if not cands:
            return self.adjacent_spot(site, unit.x, unit.y)
        _d, cx, cy = cands[attempt % len(cands)]
        return cx, cy

    @staticmethod
    def _ring_tiles(b: Building) -> List[Tuple[int, int]]:
        """Tiles surrounding a footprint, south side first (exit order)."""
        return World._ring_rect(b.tx, b.ty, b.w, b.h)

    @staticmethod
    def _ring_rect(tx: int, ty: int, w: int, h: int) -> List[Tuple[int, int]]:
        """Tiles surrounding the footprint rect, south side first (exit order)."""
        cx = tx + (w - 1) / 2.0
        south = sorted(range(tx - 1, tx + w + 1), key=lambda x: (abs(x - cx), x))
        out = [(x, ty + h) for x in south]
        side = sorted(range(ty, ty + h), key=lambda y: (-y, y))
        out += [(tx + w, y) for y in side]
        out += [(tx - 1, y) for y in side]
        north = sorted(range(tx - 1, tx + w + 1), key=lambda x: (abs(x - cx), x))
        out += [(x, ty - 1) for x in north]
        return out

    def spawn_spot(self, b: Building, naval: bool = False) -> Optional[Tuple[float, float]]:
        """Free passable tile centre next to the building's exit (south first); ships
        appear on open water next to it."""
        first = None
        grid = self.npf if naval else self.pf
        for tx, ty in self._ring_tiles(b):
            if not grid.passable(tx, ty):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            if first is None:
                first = (cx, cy)
            busy = False
            for e in self.entities.values():
                if (e.kind == "unit" and not e.is_air and abs(e.x - cx) < 14
                        and abs(e.y - cy) < 14):
                    busy = True
                    break
            if not busy:
                return (cx, cy)
        return first

    def _refresh_docks(self) -> None:
        """Put the dock of every rig / refinery on the first passable ring
        tile (south first).  A bridge deck (section 32) is only taken when
        no land tile is free: the deck can fall, and with it the dock."""
        deck = self.bridge_on_tile if self.bridges else None
        for e in self.entities.values():
            if e.kind == "building" and e.role in ("oil_rig", "refinery"):
                spot = None
                on_deck = None
                for tx, ty in self._ring_tiles(e):
                    if self.pf.passable(tx, ty):
                        if deck is not None and deck(tx, ty):
                            if on_deck is None:
                                on_deck = ((tx + 0.5) * TILE, (ty + 0.5) * TILE)
                            continue
                        spot = ((tx + 0.5) * TILE, (ty + 0.5) * TILE)
                        break
                if spot is None:
                    spot = on_deck
                if spot is not None:
                    e.dock = spot

    def find_target(self, ent: Entity, radius: Optional[float] = None,
                    only=None) -> Optional[Entity]:
        """Best visible enemy ``ent`` can hit, within weapon range (or ``radius``).

        Targets inside the minimum range (lobbed weapons, a fortified
        artillery's dead zone) are skipped.  Snipers only pick infantry (their
        rifle is useless against anything else and every shot reveals them).
        Units with a magazine (the Hawk) skip targets their weapons barely
        hurt (``data.AMMO_MIN_EFF``); a unit holding fire picks nothing.
        The best target has the lowest :meth:`target_score` (section 14).
        ``only(entity)`` narrows the choice (a Gunship's two guns, section 108).
        """
        if getattr(ent, "hold_fire", False) or not getattr(ent, "fire_on_sight", True):
            return None
        rmax = radius if radius is not None else ent.max_range() * ent.elev_top_mult()
        if rmax <= 0:
            return None
        best = None
        bests = 1e18
        owner = ent.owner
        team = self._team
        mine = team[owner]          # section 80: allies are no targets
        picky = self._infantry_hunter(ent)
        ammo = ent.ammo_max > 0
        lobber = any(w.indirect for w in ent.weapons)
        for e in self._query(ent.x, ent.y, rmax + TILE):
            if team[e.owner] == mine or not e.alive:
                continue
            if not ent.can_attack(e) or (only is not None and not only(e)):
                continue
            if e.kind == "building" and not e.defn.auto_target:
                continue        # walls are only attacked on explicit orders
            if picky and not (e.kind == "unit" and e.is_infantry):
                continue
            if ammo and self.effectiveness(ent, e) < data.AMMO_MIN_EFF:
                continue        # no magazine dumps on armour / buildings
            rng = ent.reach_vs(self, e) if radius is None else radius
            d = gap(ent, e)
            if d > rng:
                continue
            if ent.has_min_range and d < ent.min_range_vs(e):
                continue        # too close for a lobbed shot
            if not self.is_visible_to(e, owner):
                continue
            if (self._has_walls or lobber) and not self._can_shoot_over(ent, e):
                continue        # a wall / mountain is in the way of every weapon that could hit
            score = self.target_score(ent, e, d)
            if score < bests:
                best, bests = e, score
        return best

    def wall_between(self, x0: float, y0: float, x1: float, y1: float,
                     ignore: Tuple[int, ...] = ()) -> bool:
        """True if a standing wall lies on the straight line (x0, y0)-(x1, y1).

        Walls of every side block; the tiles of the ``ignore`` entities (the
        shooter's and the target's own) never do."""
        if not self._has_walls:
            return False
        W = self.map.width
        grid = self.building_grid
        dx, dy = x1 - x0, y1 - y0
        steps = max(1, int(math.hypot(dx, dy) / (TILE * 0.4)))
        last = None
        for i in range(steps + 1):
            t = i / steps
            tx = int((x0 + dx * t) // TILE)
            ty = int((y0 + dy * t) // TILE)
            if (tx, ty) == last or not self.map.in_bounds(tx, ty):
                continue
            last = (tx, ty)
            bid = grid[ty * W + tx]
            if bid and bid not in ignore:
                b = self.entities.get(bid)
                if b is not None and b.alive and b.kind == "building" and b.defn.wall:
                    return True
        return False

    def mountain_between(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Does the straight line (x0, y0) -> (x1, y1) cross a MOUNTAIN tile?
        (The tiles under both end points do not count.)"""
        m = self.map
        W = m.width
        tiles = m.tiles
        sx, sy = int(x0 // TILE), int(y0 // TILE)
        ex, ey = int(x1 // TILE), int(y1 // TILE)
        dx, dy = x1 - x0, y1 - y0
        steps = max(1, int(math.hypot(dx, dy) / (TILE * 0.4)))
        for i in range(1, steps):
            t = i / steps
            tx = int((x0 + dx * t) // TILE)
            ty = int((y0 + dy * t) // TILE)
            if (tx, ty) == (sx, sy) or (tx, ty) == (ex, ey):
                continue
            if 0 <= tx < W and 0 <= ty < m.height and tiles[ty * W + tx] == MOUNTAIN:
                return True
        return False

    def line_blocked(self, shooter: Entity, weapon: data.WeaponDef, x: float, y: float,
                     target: Optional[Entity] = None, marked: bool = False) -> bool:
        """Does a wall (or, for a lobbed weapon, a mountain) stop a shot of ``weapon`` from
        ``shooter`` to (x, y)?

        Direct-fire weapons on the ground are blocked by walls; lobbed weapons
        (``WeaponDef.indirect``: artillery, rocket truck, catapult) fly over walls but not
        over mountains - except when they bombard a sniper ``marked`` area.  Air shooters,
        air targets and buildings' guns are never blocked."""
        if (shooter.air_layer or shooter.kind == "building"       # defence buildings see over
                or (target is not None and target.air_layer)):
            return False
        if weapon.indirect:
            return (not marked) and self.mountain_between(shooter.x, shooter.y, x, y)
        if not self._has_walls:
            return False
        ign = (shooter.id,) if target is None else (shooter.id, target.id)
        return self.wall_between(shooter.x, shooter.y, x, y, ign)

    def _can_shoot_over(self, ent: Entity, e: Entity) -> bool:
        """Some weapon of ``ent`` that can hit ``e`` is not stopped by a wall."""
        if ent.air_layer or e.air_layer or ent.kind == "building":
            return True
        blocked = None
        for w in ent.weapons:
            if not w.targets_ground:
                continue
            if w.indirect:
                if not self.mountain_between(ent.x, ent.y, e.x, e.y):
                    return True
                continue                  # a mountain is in the way of the lobbed shot
            if blocked is None:
                blocked = self.wall_between(ent.x, ent.y, e.x, e.y, (ent.id, e.id))
            if not blocked:
                return True
        return not ent.weapons

    @staticmethod
    def effectiveness(ent: Entity, e: Entity) -> float:
        """Best armour multiplier (``data.damage_multiplier``) of ``ent``'s
        weapons that can hit ``e`` (0: none can)."""
        air = e.air_layer
        best = 0.0
        for w in ent.weapons:
            if w.secondary:
                continue        # (it does not choose the main gun's target)
            if w.targets_air if air else w.targets_ground:
                f = data.damage_multiplier(w.warhead, e.armor)
                if f > best:
                    best = f
        return best

    def target_score(self, ent: Entity, e: Entity, d: Optional[float] = None) -> float:
        """How good a target ``e`` is for ``ent`` (px, lower is better;
        section 14): the gap, plus up to ``TARGET_EFF_WEIGHT`` for weapons
        that barely hurt it, +2 tiles for buildings, -1 tile for armed units
        and another -1 tile if it can hurt ``ent`` (a threat), -1 tile for
        the last attacker.  Slow specialised weapons (cannons, rockets) so
        prefer the tank shooting at them over the infantry next to them."""
        if d is None:
            d = gap(ent, e)
        eff = self.effectiveness(ent, e)
        score = d + (1.0 - min(1.0, eff)) * TARGET_EFF_WEIGHT
        if e.kind == "building":
            score += 2 * TILE
        elif e.weapons:
            score -= TILE
            if e.can_attack(ent):
                score -= TILE
        if e.id == ent.last_attacker:
            score -= TILE
        return score

    @staticmethod
    def _infantry_hunter(ent: Entity) -> bool:
        """Does ``ent`` only auto-engage infantry (a stealth unit: sniper)?"""
        return ent.kind == "unit" and ent.defn.stealth is not None

    def find_heal_target(self, medic: Unit) -> Optional[Unit]:
        """Closest damaged own infantry within the medic's sight."""
        best = None
        bestd = 1e18
        sight = self.sight_px_of(medic)
        for e in self._query(medic.x, medic.y, sight):
            if (e.kind != "unit" or e is medic or e.owner != medic.owner or not e.alive
                    or not e.is_infantry or e.hp >= e.max_hp):
                continue
            d = math.hypot(e.x - medic.x, e.y - medic.y)
            if d <= sight and d < bestd:
                best, bestd = e, d
        return best

    # -- combat ------------------------------------------------------------
    def scatter_point(self, x: float, y: float, radius: float) -> Tuple[float, float]:
        """A random point of the disc of ``radius`` px around (x, y), uniformly distributed
        (the world's deterministic RNG; the Mortar Team's grenade, section 76)."""
        a = self.rng.uniform(0.0, 2.0 * math.pi)
        r = radius * math.sqrt(self.rng.random())
        return self.clamp_point(x + math.cos(a) * r, y + math.sin(a) * r)

    def fire(self, shooter: Entity, weapon: data.WeaponDef, target: Entity) -> None:
        """Launch the projectile(s) of one shot and emit a ``shot`` event."""
        ang = math.atan2(target.y - shooter.y, target.x - shooter.x)
        if shooter.kind == "building":
            r, z0 = _BUILDING_MUZZLE.get(shooter.role, (14.0, 40.0))
        else:
            r = shooter.defn.radius * 0.8
            z0 = shooter.z + 8.0
        mx = shooter.x + math.cos(ang) * r
        my = shooter.y + math.sin(ang) * r
        tz = target.z + (4.0 if target.kind == "unit" else 10.0)
        dmg = weapon.damage * shooter.damage_for(weapon)
        if shooter.kind == "unit" and shooter.td_designated(self, target):
            # rockets at a designated target: the Longbow +25 %, the Hawk's +20 %
            dmg *= (data.LONGBOW_DESIGNATED_DAMAGE if shooter.defn.designated_fire
                    else data.TD_DESIGNATED_DAMAGE)
        tx, ty = target.x, target.y
        if (weapon.id == "tower_cannon" and target.kind == "unit"
                and target.defn.category == "infantry"):
            # defence cannons are poor against infantry (section 35)
            dmg *= data.TOWER_CANNON_INFANTRY_DAMAGE
            if self.rng.random() < data.TOWER_CANNON_INFANTRY_MISS:
                a = self.rng.uniform(0.0, 2.0 * math.pi)
                r = self.rng.uniform(1.5, 2.5) * TILE
                tx, ty = self.clamp_point(tx + math.cos(a) * r, ty + math.sin(a) * r)
        elif (weapon.id == "gunship_cannon" and target.kind == "unit" and target.is_infantry
                and self.rng.random() < data.GUNSHIP_CANNON_INFANTRY_MISS):
            # (section 108: the shell comes down beside them)
            a = self.rng.uniform(0.0, 2.0 * math.pi)
            r = self.rng.uniform(1.5, 2.5) * TILE
            tx, ty = self.clamp_point(tx + math.cos(a) * r, ty + math.sin(a) * r)
        if weapon.scatter > 0.0 and not weapon.homing:
            tx, ty = self.scatter_point(tx, ty, weapon.scatter)     # (section 76: mortar)
        shell_splash = None
        blast = 1.0
        if shooter.kind == "unit" and shooter.defn.shells and weapon.indirect:
            if shooter.shell_long:
                shell_splash = 0.0
            elif self.has_upgrade(shooter.owner, "advanced_shells"):
                blast = data.SHELL_BLAST_SPLASH
                shell_splash = weapon.splash * data.SHELL_BLAST_RADIUS
        # lobbed weapons fly to where the target was (splash only, no homing)
        aim = target if weapon.homing else None
        if self.smokes and self._smoke_spoils(shooter, target):
            # (section 118: it flies wide of a target it can hardly see)
            a = self.rng.uniform(0.0, 2.0 * math.pi)
            r = self.rng.uniform(1.5, 2.5) * TILE
            tx, ty = self.clamp_point(tx + math.cos(a) * r, ty + math.sin(a) * r)
            aim = None
        # friendly fire on purpose (force attack on an own entity, section 13)
        force = self.allied(target.owner, shooter.owner)
        if aim is None:
            tz = 0.0
        for k in range(max(1, weapon.burst)):
            off = (k - (weapon.burst - 1) / 2.0) * 5.0
            px = mx - math.sin(ang) * off
            py = my + math.cos(ang) * off
            proj = Projectile(px, py, z0, weapon, shooter.owner, aim, tx, ty, tz, dmg,
                              shooter.id, force=force, splash=shell_splash)
            proj.blast_mult = blast
            if weapon.projectile == "shell":
                proj.speed *= shooter.upgrade_shell_speed
            self.projectiles.append(proj)
        self.emit("shot", x=shooter.x, y=shooter.y, tx=tx, ty=ty,
                  weapon=weapon.id, owner=shooter.owner, z=shooter.z, tz=tz, id=shooter.id)
        if shooter.kind == "unit" and (shooter.defn.stealth is not None
                                       or shooter.defn.outpost is not None):
            shooter.shot_fired(self)     # a quick second shot gives it away
        if shooter.kind == "unit" and shooter.defn.submarine and shooter.sub_state == "sub":
            # the first torpedo leaves submerged; now it comes up (section 51)
            shooter.sub_state, shooter.sub_t = "surfacing", data.SUB_SURFACE_TIME
            self.emit("sub_state", pid=shooter.owner, id=shooter.id, state="surfacing",
                      x=shooter.x, y=shooter.y)

    # ------------------------------------------------------------------
    # deferred bail-out: riders of a jeep destroyed by a blast get out only
    # once that blast (direct hit, splash, new fire) is fully resolved, so
    # the same shot does not hit them again and bail_spot sees its fire
    @property
    def _bail_defer(self) -> int:
        return self.__dict__.get("_bail_defer_n", 0)

    @property
    def _bail_queue(self) -> list:
        q = self.__dict__.get("_bail_queue_l")
        if q is None:
            q = self.__dict__["_bail_queue_l"] = []
        return q

    def _defer_bailouts(self) -> None:
        self.__dict__["_bail_defer_n"] = self._bail_defer + 1

    def _flush_bailouts(self) -> None:
        n = self.__dict__["_bail_defer_n"] = max(0, self._bail_defer - 1)
        if n == 0:
            q = self._bail_queue
            while q:
                carrier, riders = q.pop(0)
                self._bail_out(carrier, riders)

    def projectile_impact(self, p: Projectile, target: Optional[Entity]) -> None:
        """Apply direct and splash damage of a projectile that arrived
        (riders of a jeep it destroys bail out afterwards)."""
        self._defer_bailouts()
        try:
            self._projectile_impact(p, target)
        finally:
            self._flush_bailouts()

    def _projectile_impact(self, p: Projectile, target: Optional[Entity]) -> None:
        w = data.WEAPONS[p.weapon_id]
        # force attack (section 13): own entities are hit too, never the shooter
        force = p.force
        if target is None and not w.homing and w.projectile == "shell":
            # unguided shell: it hits whatever stands where it lands (the target
            # only if it did not drive away in the meantime)
            target = self._shell_hit(p, force)
        if (target is not None and w.hit_chance < 1.0
                and self.rng.random() >= w.hit_chance):
            target = None            # flew wide: only the blast near it counts
        if target is not None and target.alive and (force or self.hostile(target.owner, p.owner)):
            if target.air_layer == p.air:
                self.damage(target, p.damage * self.warhead_factor(w.warhead, target),
                            p.owner, p.shooter_id, burn=w.warhead in data.BURN_WARHEADS)
        splash = p.splash if p.splash is not None else w.splash
        if splash > 0:
            for e in self.entities_in_radius(p.x, p.y, splash):
                if e is target or not e.alive:
                    continue
                if (not force or e.id == p.shooter_id) and self.allied(e.owner, p.owner):
                    continue
                if e.air_layer != p.air:
                    continue
                if e.kind == "unit":
                    d = math.hypot(e.x - p.x, e.y - p.y)
                else:
                    d = point_rect_dist(p.x, p.y, *e.rect_px())
                f = max(0.0, 1.0 - w.splash_falloff * d / splash)
                if f > 0:
                    self.damage(e, p.damage * f * p.blast_mult
                                * self.warhead_factor(w.warhead, e), p.owner, p.shooter_id,
                                burn=w.warhead in data.BURN_WARHEADS)
        if self.bridges and not p.air:
            # section 32: splash always, the direct hit only for point fire
            self.damage_bridges(p.x, p.y, splash, p.damage, w.warhead, p.owner,
                                direct=p.target_id is None, falloff=w.splash_falloff)
        self.emit("impact", x=p.x, y=p.y, z=p.z, warhead=w.warhead, splash=splash,
                  weapon=w.id,
                  water=p.z < 4.0 and self.open_water_at(p.x, p.y))
        if p.kind == "bomb":
            self.emit("bomb_explode", pid=p.owner, x=p.x, y=p.y, radius=w.splash)
        if w.fire is not None or w.ignites:
            self._impact_fire(p, w, target)
        if p.kind == "barrel":
            self.emit("barrel_impact", pid=p.owner, id=p.shooter_id, x=p.x, y=p.y,
                      radius=w.splash, fire_radius=w.fire.radius_px if w.fire else 0.0)
        elif p.kind == "missile":
            self.emit("missile_impact", pid=p.owner, id=p.shooter_id, x=p.x, y=p.y,
                      radius=w.splash)
            self.missile_afterglow.append({"x": p.x, "y": p.y, "pid": p.owner,
                                           "radius": w.splash,
                                           "until": self.time + data.MISSILE_MARK_AFTER})
            self._missile_hit_designations(p, splash)

    def _shell_hit(self, p: Projectile, force: bool) -> Optional[Entity]:
        """The ground entity an unguided shell landing at (p.x, p.y) hits
        directly: a unit whose body covers the point (nearest first) or a
        building whose footprint contains it; None: only the blast."""
        best, bestd = None, None
        for e in self.entities_in_radius(p.x, p.y, 2 * TILE):
            if not e.alive or e.air_layer != p.air:
                continue
            if e.id == p.shooter_id or (not force and self.allied(e.owner, p.owner)):
                continue
            if e.kind == "unit":
                if e.defn.is_object or e.carried_by is not None:
                    continue
                d = math.hypot(e.x - p.x, e.y - p.y)
                if d > e.defn.radius + SHELL_HIT_SLACK:
                    continue
            else:
                d = point_rect_dist(p.x, p.y, *e.rect_px())
                if d > 0.0:
                    continue
            if bestd is None or d < bestd:
                best, bestd = e, d
        return best

    def damage(self, target: Entity, amount: float, by_pid: Optional[int] = None,
               by_id: Optional[int] = None, burn: bool = False) -> None:
        """Apply ``amount`` damage, trigger alerts / retaliation, kill at 0 hp
        (``burn``: by flames, it dies burning: section 131)."""
        if not target.alive or amount <= 0 or (target.kind == "building" and target.plan):
            return
        if target.kind == "unit":
            amount *= target.upgrade_armor      # heavy armor (Raiders' bulldozers)
            if target.upgrade_front < 1.0 and by_id is not None:
                att = self.get(by_id)       # dozer blade: shots from the front
                if att is not None and att is not target:
                    to_att = math.atan2(att.y - target.y, att.x - target.x)
                    if abs(angdiff(target.angle, to_att)) <= FRONT_ARC:
                        amount *= target.upgrade_front
        if by_id is not None:
            att_v = self.get(by_id)         # Hollow Point: more vs heavy / medium armour
            if att_v is not None and att_v.upgrade_vs:
                amount *= att_v.upgrade_vs.get(target.armor, 1.0)
        target.hp -= amount
        if by_id is not None:
            target.last_attacker = by_id
        if by_pid is not None and by_pid != target.owner and (
                not self._team_mode or self.hostile(by_pid, target.owner)):
            o = target.owner
            if 0 <= o < len(self.under_attack_t) and self.time - self.under_attack_t[o] >= \
                    UNDER_ATTACK_THROTTLE:
                self.under_attack_t[o] = self.time
                # (``kind``: the HUD's "Base / Unit under attack" even when
                # this hit destroys the target - a missile on a power plant)
                self.emit("under_attack", pid=o, id=target.id, x=target.x, y=target.y,
                          kind=target.kind)
            attacker = self.get(by_id)
            if attacker is not None and attacker.kind == "unit" and self.fog_of_war:
                self._muzzle_flash(target.owner, attacker, target)
            if attacker is not None and target.hp > 0:
                self._retaliate(target, attacker)
            if attacker is not None:
                self._call_for_help(target, attacker)
        if target.hp <= 0:
            self.kill(target, by_pid, by_id, burnt=burn)

    def _muzzle_flash(self, pid: int, shooter: Entity, victim: Entity) -> None:
        """``pid`` was hit by ``shooter`` from far away without seeing it: a
        short glimpse of the shooter (``data.MUZZLE_FLASH``), one reveal per
        shooter and player that every further hit refreshes."""
        mf = data.MUZZLE_FLASH
        if not 0 <= pid < len(self.players) or \
                math.hypot(shooter.x - victim.x, shooter.y - victim.y) < mf.min_range_px:
            return
        until = self.time + mf.duration
        for r in self.reveals:
            if r.get("kind") == "flash" and r["pid"] == pid and r.get("src") == shooter.id:
                r["x"], r["y"], r["until"] = shooter.x, shooter.y, until
                break
        else:
            if self.is_visible_to(shooter, pid):
                return                      # already in plain sight
            self.reveals.append({"pid": pid, "x": shooter.x, "y": shooter.y,
                                 "radius": mf.radius_px, "until": until, "kind": "flash",
                                 "src": shooter.id})
        self._reveal_circle(pid, shooter.x, shooter.y, mf.radius_px)    # seen at once

    def _call_for_help(self, victim: Entity, attacker: Entity) -> None:
        """A building or unit is hit: the idle armed units of its owner nearby
        go to its help.  They attack the attacker when they can see it (else they
        walk to the victim and look around), fight on a leash around the fight
        and walk back to their post afterwards.  Support units, harvesters,
        builders, units holding fire and units busy with an order stay out."""
        now = self.time
        if self._help_t.get(victim.id, -1e9) > now - HELP_COOLDOWN:
            return
        self._help_t[victim.id] = now
        owner = victim.owner
        base_radius = (HELP_RADIUS_BUILDING if victim.kind == "building" else HELP_RADIUS_UNIT) * TILE
        radius = base_radius * 1.5     # offense units come from further (stance filter below)
        seen = self.is_visible_to(attacker, owner)
        vx, vy = victim.x, victim.y
        for u in self._query(vx, vy, radius):
            if (u is victim or u.kind != "unit" or u.owner != owner or not u.alive
                    or u.order not in ("idle", "guard") or not u.weapons or u.immobile):
                continue
            d = u.defn
            if (d.can_heal or d.can_field_repair or d.can_harvest or d.can_build
                    or u.carried_by is not None or getattr(u, "hold_fire", False)
                    or not u.fire_on_sight or u.stance == "defense"):
                continue                    # (a defending unit holds its post)
            if u.stance != "offense" and math.hypot(u.x - vx, u.y - vy) > base_radius:
                continue
            cur = self.get(u.target_id) if u.target_id is not None else None
            if cur is not None and cur.alive:
                continue                    # busy fighting already
            if seen:
                if not u.can_attack(attacker):
                    continue
                if self._infantry_hunter(u) and not (attacker.kind == "unit"
                                                     and attacker.is_infantry):
                    continue
                if u.ammo_max > 0 and self.effectiveness(u, attacker) < data.AMMO_MIN_EFF:
                    continue
                u.target_id = attacker.id
                u.auto_target = True
            if u.help_home is None:
                u.help_home = u.guard_pos or (u.x, u.y)
            u.guard_pos = (attacker.x, attacker.y) if seen else (vx, vy)
            u.help_until = now + HELP_STAY
            u.left_post = True
            if not seen:
                u.set_goal(self, vx, vy)

    def _retaliate(self, victim: Entity, attacker: Entity) -> None:
        if not victim.weapons or not victim.can_attack(attacker):
            return
        if getattr(victim, "hold_fire", False) or not getattr(victim, "fire_on_sight", True):
            return          # STOP FIRING (section 14) / FIRE ON SIGHT off
        if not self.is_visible_to(attacker, victim.owner):
            return          # a hidden sniper is not seen: nobody can shoot back
        if self._infantry_hunter(victim) and not (attacker.kind == "unit"
                                                  and attacker.is_infantry):
            return          # a sniper does not give itself away shooting at armour
        if victim.ammo_max > 0 and self.effectiveness(victim, attacker) < data.AMMO_MIN_EFF:
            return          # a Hawk does not empty its magazine into armour
        if victim.kind == "unit":
            if victim.order not in ("idle", "guard"):
                return
            cur = self.get(victim.target_id)
            if (cur is not None and cur.alive and cur is not attacker
                    and gap(victim, cur) <= victim.reach_vs(self, cur)):
                # keep an ordered target or one that is a threat itself;
                # a harmless auto target gives way to an attacker in range
                if (not victim.auto_target or (cur.weapons and cur.can_attack(victim))
                        or gap(victim, attacker) > victim.reach_vs(self, attacker)):
                    return
            victim.target_id = attacker.id
            victim.auto_target = True
        else:
            cur = self.get(victim.target_id)
            if cur is None and gap(victim, attacker) <= victim.range_vs(attacker):
                victim.target_id = attacker.id

    def kill(self, e: Entity, by_pid: Optional[int] = None, by_id: Optional[int] = None,
             blast: bool = True, burnt: bool = False) -> None:
        """Destroy an entity: events, stats, grid clean-up, removal.

        A loaded harvester explodes (:meth:`harvester_blast`) unless
        ``blast`` is False (it dies with the helicopter carrying it).
        Passengers die with their transport; a sniper's mark goes with it.
        """
        if not e.alive:
            return
        e.alive = False
        e.hp = 0.0
        owner = self.players[e.owner]
        killer = self.players[by_pid] if by_pid is not None and 0 <= by_pid < len(
            self.players) and self.hostile(by_pid, e.owner) else None
        if e.kind == "building":
            size = "small" if e.defn.wall else "large"
            owner.stats["buildings_lost"] += 1
            if killer is not None:
                killer.stats["buildings_killed"] += 1
            # production / research are prepaid: give back what was not yet done
            self._refund_production(e, full=False)
            self._unregister_building(e)
            if e.passengers:
                riders, e.passengers = e.passengers, []
                self._garrison_collapse(e, riders)       # they jump out hurt (section 22)
        else:
            if e.is_infantry:
                size = "small"
            else:
                size = "large" if e.role in ("heavy", "harvester") else "medium"
            owner.stats["units_lost"] += 1
            if killer is not None:
                killer.stats["units_killed"] += 1
            e.release_dock(self)
            cargo = e.carried
            if cargo is not None:
                # the vehicle hanging under a downed helicopter dies with it
                e.carried = None
                cargo.carried_by = None
                cargo.x, cargo.y = e.x, e.y
                cargo.z = max(0.0, e.z - data.CARRY_HANG_Z)
                self.kill(cargo, by_pid, by_id, blast=False)
            if e.deck is not None:
                # section 69: the tank on a sinking Corvette's stern goes down with it
                dk, e.deck = e.deck, None
                dk.carried_by = None
                dk.x, dk.y = e.x, e.y
                self.kill(dk, by_pid, by_id, blast=False)
            if e.passengers:
                riders, e.passengers = e.passengers, []
                if (e.defn.ground_transport and (blast or e.defn.fortify_seat)
                        and not e.defn.boat_transport):
                    # a ground carrier's passengers bail out (section 15) -
                    # after the blast / splash / fire that killed it is over
                    if self._bail_defer > 0:
                        self._bail_queue.append((e, riders))
                    else:
                        self._bail_out(e, riders)
                else:
                    # the infantry on board dies with the transport (an Atlas,
                    # or a jeep going down with the Atlas carrying it); a sinking
                    # transport boat takes everyone down, vehicles and their
                    # riders too (section 52)
                    for p in riders:
                        p.carried_by = None
                        p.x, p.y, p.z = e.x, e.y, e.z
                        self.kill(p, by_pid, by_id, blast=False)
            if e.defn.mark is not None and self.marks:
                self.marks = [m for m in self.marks if m["sniper"] != e.id]
            if e.uranium:
                self._drop_uranium(e)           # the load falls as a crate (section 46)
        shooter = self.get(by_id)
        if shooter is not None and shooter.alive and killer is not None:
            shooter.kills += 1
            shooter.veterancy = sum(1 for k in (3, 7, 12) if shooter.kills >= k)
        z = e.z
        troop = {"troop": True} if e.kind == "unit" and e.is_infantry else {}
        self.emit("explosion", x=e.x, y=e.y, z=z, size=size, air=z > 4, **troop)
        self.emit("destroyed", pid=e.owner, id=e.id, kind=e.kind, role=e.role, x=e.x, y=e.y,
                  z=z, angle=e.angle, by=(by_pid if killer is not None else None),
                  **({"burnt": True} if burnt else {}))
        self.entities.pop(e.id, None)
        self._buckets_dirty = True
        if e.kind == "unit":
            self._leave_wreck(e)
        if e.kind == "building":
            self._refresh_docks()
        elif blast and e.defn.blast is not None and e.cargo > 0.0 and e.carried_by is None:
            self.harvester_blast(e, by_pid)
        if e.kind == "building" and e.defn.explodes_with_oil:
            self._reservoir_burst(e, by_pid)

    def _unregister_building(self, e: Building) -> None:
        """Take a dying / sold building off the grid and release its pad."""
        W = self.map.width
        self._layout_ver += 1
        self._plan_ids.discard(e.id)
        blocked = set(e.blocked_tiles())
        for (x, y) in e.tiles():
            if self.map.in_bounds(x, y) and self.building_grid[y * W + x] == e.id:
                self.building_grid[y * W + x] = 0
                if (x, y) in blocked:
                    self.pf.set_blocked(x, y, False)
                if self.map.tile(x, y) == WATER:
                    self.npf.set_blocked(x, y, False)
        occ = self.get(e.docked_id)
        if occ is not None and occ.kind == "unit":
            occ.dock_id = None
        if e.defn.heli_spots:               # every helicopter on the apron
            for u in self.entities.values():
                if u.kind == "unit" and u.dock_id == e.id:
                    u.dock_id = None
                    u.dock_spot = -1
        e.docked_id = None
        if e.role == "main_building":
            self._hq_tick = -1

    @staticmethod
    def production_refund_value(b: Building, full: bool) -> float:
        """Oil :meth:`_refund_production` would give back for ``b`` now: its
        production queue, research and bought missile (see there)."""
        refund = 0.0
        for item in b.queue:
            done = 0.0 if full else float(item.get("progress", 0.0))
            refund += float(item.get("cost", 0)) * (1.0 - done)
        r = b.research
        if r:
            done = 0.0 if full else float(r.get("progress", 0.0))
            refund += float(r.get("cost", 0)) * (1.0 - done)
        if b.missile_state:
            # a bought missile: the unloaded part (selling: all of it) comes back
            done = 0.0 if full else (1.0 if b.missile_state == "ready"
                                     else float(b.missile_progress))
            refund += float(b.missile_paid) * (1.0 - done)
        return refund

    def _refund_production(self, b: Building, full: bool) -> float:
        """Refund ``b``'s production queue and research (``production_refund``).

        ``full``: the whole price of every entry (selling, like cancelling);
        otherwise only the part not yet produced / researched (destruction).
        """
        refund = self.production_refund_value(b, full)
        b.queue = []
        b.research = None
        if b.missile_state:
            b.missile_state = ""
            b.missile_progress = 0.0
            b.missile_paid = 0.0
        if refund > 0:
            self.players[b.owner].oil += refund
            self.emit("production_refund", pid=b.owner, id=b.id, amount=round(refund, 1))
        return refund

    # -- construction / production / oil -------------------------------------
    def advance_construction(self, site: Building, dt: float) -> None:
        """One bulldozer works ``dt`` seconds on ``site``."""
        if site.complete or not site.alive:
            return
        if site.role != "main_building" and not self.has_main_building(site.owner):
            return          # the main building is required for all construction
        if site.plan and self.begin_construction(site):
            return
        bt = max(0.1, site.defn.build_time)
        dp = min(dt / bt, 1.0 - site.build_progress)
        site.build_progress += dp
        site.hp = min(site.max_hp, site.hp + site.max_hp * 0.9 * dp)
        if site.build_progress >= 1.0 - 1e-9:
            self.complete_building(site)

    def complete_building(self, b: Building) -> None:
        """Finish construction (free unit, events, stats)."""
        if b.plan and self.begin_construction(b):
            return
        b.complete = True
        b.build_progress = 1.0
        if b.role == "main_building":
            self._hq_tick = -1          # has_main_building: a new one (section 14)
        p = self.players[b.owner]
        p.stats["buildings_built"] += 1
        self.emit("building_complete", pid=b.owner, id=b.id, role=b.role)
        self._update_power()
        if b.defn.free_unit and not b.free_unit_given:
            b.free_unit_given = True
            free_role = b.defn.free_unit
            if b.in_water and b.defn.water_free_unit:
                free_role = b.defn.water_free_unit      # a ship instead of a harvester
            naval = data.unit_def(b.faction, free_role).naval
            spot = self.spawn_spot(b, naval) or (b.x, b.y + b.h * TILE / 2 + TILE / 2)
            u = self.spawn_unit(b.owner, free_role, spot[0], spot[1])
            u.paid = 0.0                # nothing was paid for it: sells for nothing
            b.free_unit_id = u.id
            self.emit("unit_ready", pid=b.owner, id=u.id, role=u.role)
            if u.defn.can_harvest:
                self.harvester_seek_work(u)

    def advance_production(self, b: Building, dt: float) -> None:
        """Advance the active queue entry; spawn the unit when done."""
        item = b.queue[0]
        p = self.players[b.owner]
        udef = data.unit_def(p.faction, item["role"])
        # low power slows only producers that consume energy (the main
        # building and the barracks need none)
        f = data.LOW_POWER_PRODUCTION_FACTOR if (p.low_power and b.defn.power < 0) else 1.0
        item["progress"] = min(1.0, item["progress"] + dt / max(0.1, udef.build_time) * f)
        if item["progress"] < 1.0:
            return
        if self.storm_holds_production(udef):
            item["wait"] = "storm"      # section 27: it waits for the storm to pass
            return
        item.pop("wait", None)
        if udef.gunship is not None:
            if not gunship.room(self, b, udef):
                item["wait"] = "room"       # (section 71) every parking slot is taken
                return
            pos = (b.x, b.y)
        elif udef.flying:
            pos = (b.x, b.y)
            occ = self.get(b.docked_id) if b.defn.rearms_aircraft else None
            if occ is not None and occ.kind == "unit" and occ.dock_id == b.id:
                pos = self.pad_hover_spot(b)      # the landing slot is taken
        else:
            pos = self.spawn_spot(b, udef.naval)
            if pos is None:
                return      # exit blocked - hold the finished unit
        b.queue.pop(0)
        u = self.spawn_unit(b.owner, item["role"], pos[0], pos[1])
        u.paid = float(item.get("cost", udef.cost))
        if self.water == "islands" and udef.can_transport and udef.can_bomb:
            # Islands (section 47): the only way across - it comes out as a
            # transport (switch to bomber on a heliport pad as usual)
            u.heli_mode = "transport"
            u.bombs = 0
        p.stats["units_built"] += 1
        self.emit("unit_ready", pid=b.owner, id=u.id, role=u.role)
        if udef.gunship is not None:
            gunship.on_spawn(self, u, b)    # parked on the apron, fuelled and armed
            if b.rally is not None and udef.bomber is None:     # (a Fire Bomber stays parked)
                gunship.cmd_orbit(self, u, *b.rally)
            return
        if b.rally is not None:
            u.order = "move"
            u.set_goal(self, *b.rally)
        elif u.defn.can_harvest:
            self.harvester_seek_work(u)
        else:
            # step away from the door so the exit stays free
            dx, dy = u.x - b.x, u.y - b.y
            d = math.hypot(dx, dy) or 1.0
            if udef.flying:
                dx, dy, d = 0.0, 1.0, 1.0
            off = 1.5 * TILE + (self.tick % 3) * 6
            tx, ty = u.x + dx / d * off, u.y + dy / d * off
            if udef.flying or (self.npassable_px if udef.naval else self.passable_px)(tx, ty):
                u.order = "move"
                u.set_goal(self, tx, ty)

    def pump_rig(self, rig: Building, dt: float) -> None:
        """Pump oil from the rig's field into its storage."""
        if rig.field_id is None:
            return
        field = self.map.field_by_id(rig.field_id)
        if field is None or field.reserve <= 0 or self.deep_field_stalled(rig):
            return
        space = rig.defn.storage - rig.stored_oil
        if space <= 0:
            return
        amt = min(self.pump_rate(rig) * dt, field.reserve, space)
        field.reserve -= amt
        rig.stored_oil += amt
        if field.reserve <= 1e-9:
            field.reserve = 0.0
            if field.id not in self.depleted_fields:
                self.depleted_fields.append(field.id)
                self.emit("field_depleted", field_id=field.id)

    def deep_field_stalled(self, rig: Building) -> bool:
        """Low power: a deep field below half its reserve cannot be pumped (section 114)."""
        f = self.map.field_by_id(rig.field_id) if rig.field_id is not None else None
        return (f is not None and f.deep and self.players[rig.owner].low_power
                and f.reserve < f.capacity * data.LOW_POWER_DEEP_FIELD_MIN)

    def pump_rate(self, rig: Building) -> float:
        """Oil / s ``rig`` pumps (deep fields: upgrade bonus; rich fields: section 109)."""
        rate = rig.defn.pump_rate
        f = self.map.field_by_id(rig.field_id) if rig.field_id is not None else None
        if getattr(f, "deep", False):
            rate *= self.upgrade_factor(rig.owner, rig.role, "pump_mult")
        if getattr(f, "rich", False):
            rate *= data.RICH_FIELD_PUMP_MULT
        return rate

    def field_dry(self, rig: Building) -> bool:
        if rig.field_id is None:
            return True
        f = self.map.field_by_id(rig.field_id)
        return f is None or f.reserve <= 0

    def rig_usable(self, rig: Entity, pid: int) -> bool:
        """Is ``rig`` an alive, completed own rig that has (or will have) oil?"""
        return (rig is not None and rig.alive and rig.kind == "building"
                and rig.role == "oil_rig" and rig.owner == pid and rig.complete
                and (rig.stored_oil > 1e-6 or not self.field_dry(rig)))

    def claim_pad(self, pad: Building, u: Unit) -> None:
        """Helicopter ``u`` takes a landing place on ``pad`` (an airfield: one parking
        spot of its apron; a heliport: its single pad)."""
        if pad.defn.heli_spots:
            i = gunship.free_heli_spot(self, pad, u)
            u.dock_spot = i if i is not None else 0
            occ = self.get(pad.docked_id)
            if occ is None or not occ.alive or occ.dock_id != pad.id:
                pad.docked_id = u.id
        else:
            pad.docked_id = u.id

    def refresh_dock(self, b: Building) -> None:
        """Airfield: ``docked_id`` names one of the helicopters sitting on it (or None)."""
        occ = self.get(b.docked_id)
        if occ is not None and occ.alive and occ.dock_id == b.id:
            return
        b.docked_id = None
        for u in self.entities.values():
            if u.kind == "unit" and u.alive and u.dock_id == b.id and u.dock_spot >= 0:
                b.docked_id = u.id
                return

    def dock_free(self, b: Building, unit: Unit) -> bool:
        if b.defn.heli_spots:               # airfield (section 71): any free parking spot
            return (unit is not None and unit.dock_id == b.id) or \
                gunship.free_heli_spot(self, b, unit) is not None
        occ = self.get(b.docked_id)
        return (occ is None or occ is unit or not occ.alive
                or getattr(occ, "dock_id", None) != b.id)

    def ground_comp_at(self, x: float, y: float) -> int:
        """Ground component of the point (x, y) px - of the nearest passable
        tile when it stands on a blocked one; 0: unknown (no filtering)."""
        pf = self.pf
        tx, ty = int(x // TILE), int(y // TILE)
        comp = pf.component(tx, ty)
        if not comp:
            near = pf.nearest_passable(tx, ty, max_radius=3)
            comp = pf.component(*near) if near is not None else 0
        return comp

    def dock_reachable(self, b: Building, comp: int) -> bool:
        """Can a ground unit in component ``comp`` (0: unknown) reach the dock
        of ``b``?  (A fallen bridge can cut a rig / refinery off.)"""
        if not comp:
            return True
        # a dock on a blocked tile (e.g. a deck that just fell) counts by
        # the nearest passable tile, not as "unknown"
        dc = self.ground_comp_at(b.dock[0], b.dock[1])
        return not dc or dc == comp

    def nearest_refinery(self, pid: int, x: float, y: float,
                         exclude: Optional[int] = None) -> Optional[Building]:
        """The own refinery nearest to (x, y) whose dock is reachable by
        ground from there (an occupied dock counts 6 tiles further)."""
        best = None
        bestd = 1e18
        comp = self.ground_comp_at(x, y)
        for e in self.entities.values():
            if (e.kind != "building" or e.owner != pid or e.role != "refinery"
                    or not e.complete or not e.enabled or e.id == exclude):
                continue
            if not self.dock_reachable(e, comp):
                continue
            d = math.hypot(e.dock[0] - x, e.dock[1] - y)
            if e.docked_id is not None and self.get(e.docked_id) is not None:
                d += 6 * TILE
            if d < bestd:
                best, bestd = e, d
        return best

    # -- naval update (section 45) -----------------------------------------------
    def ship_berth(self, b: Building, u: Unit) -> Optional[Tuple[float, float]]:
        """Open water tile (centre, px) next to building ``b`` nearest to ship ``u``
        (in the water body it sails in; tiles other ships sit on count further)."""
        npf = self.npf
        utx, uty = u.tile()
        comp = npf.component(utx, uty)
        best, bestd = None, 1e18
        for tx, ty in self._ring_tiles(b):
            if not npf.passable(tx, ty) or (comp and npf.component(tx, ty) != comp):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = math.hypot(cx - u.x, cy - u.y)
            if any(e.kind == "unit" and e is not u and e.alive and e.defn.naval
                   and abs(e.x - cx) < TILE * 0.6 and abs(e.y - cy) < TILE * 0.6
                   for e in self._query(cx, cy, TILE)):
                d += 4 * TILE
            if d < bestd:
                best, bestd = (cx, cy), d
        return best

    def ship_build_spot(self, site: Building, unit: Unit, attempt: int = 0
                        ) -> Tuple[float, float]:
        """Where a tanker with its crane up sails to work on ``site`` (open water next
        to it, ``attempt`` cycles through the candidates)."""
        npf = self.npf
        comp = npf.component(*unit.tile())
        cands = []
        for tx, ty in self._ring_tiles(site):
            if npf.passable(tx, ty) and (not comp or npf.component(tx, ty) == comp):
                cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                cands.append(((cx - unit.x) ** 2 + (cy - unit.y) ** 2, cx, cy))
        if not cands:
            return unit.x, unit.y
        cands.sort()
        _d, cx, cy = cands[attempt % len(cands)]
        return cx, cy

    def nearest_naval_refinery(self, pid: int, x: float, y: float) -> Optional[Building]:
        """The own working refinery standing in the water (with a dock for ships)
        nearest to (x, y)."""
        best, bestd = None, 1e18
        for e in self.entities.values():
            if (e.kind != "building" or e.owner != pid or e.role != "refinery" or not e.in_water
                    or not e.complete or not e.alive or not e.enabled):
                continue
            d = math.hypot(e.x - x, e.y - y)
            if d < bestd:
                best, bestd = e, d
        return best

    def at_harbor(self, u: Entity) -> bool:
        """Ship ``u`` lies within ``data.HARBOR_REACH`` tiles of an own complete
        harbor (where it can be repaired and an oil tanker may change its mode)."""
        rng = data.HARBOR_REACH * TILE
        for b in self._query(u.x, u.y, rng + TILE):
            if (b.kind == "building" and b.owner == u.owner and b.alive and b.complete
                    and b.defn.ship_repair > 0
                    and math.hypot(u.x - b.x, u.y - b.y) <= rng):
                return True
        return False

    def crane_ship_repair(self, u: Unit, dt: float) -> None:
        """A support ship in Constructor mode mends the own ships within
        ``CRANE_SHIP_REPAIR_RANGE`` tiles of its edge (``crane_ship_repair`` hp / s
        each, for oil like the Main Dock; not itself, section 69)."""
        rate = u.defn.crane_ship_repair
        if rate <= 0.0 or u.carried_by is not None:
            return
        p = self.players[u.owner]
        rng = data.CRANE_SHIP_REPAIR_RANGE * TILE
        fixed = []
        for e in self._query(u.x, u.y, rng + 2 * TILE):
            if (e.kind != "unit" or e is u or e.owner != u.owner or not e.alive
                    or not e.defn.naval or e.carried_by is not None
                    or e.hp >= e.max_hp - 1e-6 or gap(u, e) > rng):
                continue
            amt = min(rate * dt, e.max_hp - e.hp)
            cost = amt * e.defn.cost / max(1.0, e.max_hp) * data.CRANE_SHIP_REPAIR_COST
            if p.oil < cost:
                continue
            p.oil -= cost
            e.hp += amt
            fixed.append(e.id)
        if fixed:
            u.crane_fix_ids = tuple(fixed)
            u.crane_fix_t = self.time

    def harbor_repair(self, b: Building, dt: float) -> None:
        """A working harbor repairs the own ships around it for a little oil."""
        if not b.powered:
            return
        p = self.players[b.owner]
        rng = data.HARBOR_REACH * TILE
        fixed = []
        for u in self._query(b.x, b.y, rng + TILE):
            if (u.kind != "unit" or u.owner != b.owner or not u.alive or not u.defn.naval
                    or u.hp >= u.max_hp - 1e-6 or math.hypot(u.x - b.x, u.y - b.y) > rng):
                continue
            amt = min(b.defn.ship_repair * dt, u.max_hp - u.hp)
            cost = amt * u.defn.cost / max(1.0, u.max_hp) * b.defn.repair_cost
            if p.oil < cost:
                continue
            p.oil -= cost
            u.hp += amt
            fixed.append(u.id)
        if fixed:
            b.dock_fix_ids = tuple(fixed)
            b.dock_fix_t = self.time

    def cmd_tank_haul(self, ids, rig_id: int) -> None:
        """Order oil tanker ships to haul the oil of a sea oil rig to a refinery."""
        rig = self.get(rig_id)
        if rig is None or rig.kind != "building" or rig.role != "sea_oil_rig":
            return
        for u in self._units(ids):
            if u.defn.naval and u.defn.cargo_capacity and u.owner == rig.owner:
                if u.tank_capacity <= 0:
                    # section 69: a Constructor loads no oil
                    self.emit("cannot_build", pid=u.owner,
                              reason="Constructor mode loads no oil - switch to Tanker "
                                     "at a Main Dock")
                    continue
                if self.ship_berth(rig, u) is None:
                    self.emit("cannot_build", pid=u.owner,
                              reason="No sea route: the rig is in another body of water")
                    continue
                u.clear_orders(self)
                u.order = "tank"
                u.tank_rig = rig.id
                u.tank_state = "to_ref" if u.cargo >= u.tank_capacity - 1e-6 else "to_rig"
                u.wait_t = 0.0

    def cmd_tank_route(self, ids, rig_route, ref_route) -> bool:
        """Set the water routes of hauling oil tankers (``Unit.tank_routes``, an
        AI order, section 63): ``rig_route`` for the way to the rig, ``ref_route``
        for the way to the naval refinery, each a list of waypoints (px) ending
        at the berth; empty lists: the plain way.  A tanker sailing a leg
        re-plans it at once.  True when some tanker's routes changed."""
        routes = {}
        for k, r in (("rig", rig_route), ("ref", ref_route)):
            if r:
                routes[k] = [(float(p[0]), float(p[1])) for p in r]
        done = False
        for u in self._units(ids):
            if not (u.defn.naval and u.defn.cargo_capacity) or u.tank_routes == routes:
                continue
            u.tank_routes = {k: list(v) for k, v in routes.items()}
            done = True
            if u.order == "tank" and u.tank_state in ("to_rig", "to_ref") and \
                    (u.goal is not None or u.path_pending):
                u.stop_moving()         # (_update_tank sets the goal again: new path)
        return done

    def cmd_tank_unload(self, ids, ref_id: int) -> None:
        """Order oil tanker ships to unload at refinery ``ref_id`` (standing in the water)."""
        ref = self.get(ref_id)
        if ref is None or ref.kind != "building" or ref.role != "refinery" or not ref.in_water:
            return
        for u in self._units(ids):
            if u.defn.naval and u.defn.cargo_capacity and u.owner == ref.owner:
                if self.ship_berth(ref, u) is None:
                    self.emit("cannot_build", pid=u.owner,
                              reason="No sea route: the refinery is in another body of water")
                    continue
                keep = u.tank_rig
                u.clear_orders(self)
                u.order = "tank"
                u.tank_rig = keep
                u.tank_state = "to_ref"
                u.wait_t = 0.0

    # -- naval update 2: the U-Boat and sea mines (ARCHITECTURE.md section 51) ----------
    def start_dive(self, u: Unit) -> None:
        """A surfaced U-Boat starts to dive (2 s, no fire meanwhile)."""
        if u.sub_state == "surf":
            u.sub_state, u.sub_t = "diving", data.SUB_SURFACE_TIME
            self.emit("sub_state", pid=u.owner, id=u.id, state="diving", x=u.x, y=u.y)

    def cmd_dive(self, ids) -> bool:
        """DIVE / SURFACE: a surfaced U-Boat dives (and then holds fire, so it stays
        down); a submerged one comes up (2 s)."""
        done = False
        for u in self._units(ids):
            if not u.defn.submarine:
                continue
            if u.sub_state == "surf":
                u.target_id = None
                u.auto_target = False
                u.hold_fire = True
                self.start_dive(u)
                done = True
            elif u.sub_state == "sub":
                u.hold_fire = False
                u.sub_state, u.sub_t = "surfacing", data.SUB_SURFACE_TIME
                self.emit("sub_state", pid=u.owner, id=u.id, state="surfacing", x=u.x, y=u.y)
                done = True
        return done

    def mines_of(self, uid: int) -> int:
        """Sea mines still lying from ship ``uid``."""
        return sum(1 for m in self.mines if m["ship"] == uid)

    def can_lay_mine(self, u: Unit) -> Tuple[bool, str]:
        if "mine" not in u.defn.abilities:
            return False, "This ship cannot lay mines"
        if u.defn.land_mines:
            return self._can_lay_land_mine(u)
        if u.ship_module != "mining":
            return False, "Auxiliary module: no mines - switch to Mining at a Main Dock"
        if not self.ability_unlocked(u.owner, u.role, "mine"):
            return False, "Needs the Sea Mines upgrade"
        if u.mines <= 0:
            return False, "Out of mines - RELOAD at the Main Dock"
        if u.mine_cd > 0.0:
            return False, f"Next mine in {u.mine_cd:.0f} s"
        return True, ""

    def _can_lay_land_mine(self, u: Unit) -> Tuple[bool, str]:
        """Section 132: the Minelayer, where it stands."""
        if u.mines <= 0:
            return False, "Out of mines - RELOAD at a repair station"
        if u.mine_cd > 0.0:
            return False, f"Next mine in {u.mine_cd:.1f} s"
        tx, ty = u.tile()
        if (u.carried_by is not None or not self.map.in_bounds(tx, ty)
                or self.map.tile(tx, ty) == WATER
                or self.building_grid[ty * self.map.width + tx]):
            return False, "Cannot lay a mine here"
        gap = data.LAND_MINE_GAP * TILE
        if any(m.get("land") and self.allied(m["owner"], u.owner)
               and math.hypot(m["x"] - u.x, m["y"] - u.y) < gap for m in self.mines):
            return False, "Too close to another mine"
        return True, ""

    def cmd_lay_mine(self, ids) -> int:
        """MINE: every selected Corvette lays one sea mine where it is.  It carries
        ``MINE_STOCK`` and must sail back to an own Main Dock to reload them."""
        n = 0
        for u in self._units(ids):
            ok, reason = self.can_lay_mine(u)
            if not ok:
                if "mine" in u.defn.abilities:
                    self.emit("cannot_build", pid=u.owner, reason=reason)
                continue
            self.mines.append({"id": self._mine_id, "owner": u.owner, "x": u.x, "y": u.y,
                               "t0": self.time, "ship": u.id, "rev": {},
                               **({"land": True} if u.defn.land_mines else {})})
            self._mine_id += 1
            u.mine_cd = data.LAND_MINE_COOLDOWN if u.defn.land_mines else data.MINE_COOLDOWN
            u.mines -= 1
            u.mine_rl = 0.0
            self.emit("mine_laid", pid=u.owner, id=u.id, x=u.x, y=u.y,
                      **({"land": True} if u.defn.land_mines else {}))
            if u.mines <= 0:
                self.emit("mines_empty", pid=u.owner, id=u.id, x=u.x, y=u.y)
            n += 1
        return n

    def cmd_mine_reload(self, ids) -> int:
        """RELOAD for Corvettes: sail to the nearest own Main Dock (they load a mine
        every ``MINE_RELOAD_TIME`` s while they lie within its reach).  Returns the
        number of ships sent."""
        n = 0
        for u in self._mobile(self._units(ids)):
            if u.wants_land_mines and not u.parked:     # section 132: to a repair station
                st = min((b for b in self.entities.values() if self.repair_usable(b, u)),
                         key=lambda b: (math.hypot(b.x - u.x, b.y - u.y), b.id), default=None)
                if st is None:
                    self.emit("cannot_build", pid=u.owner, reason="No repair station to reload at")
                    continue
                self._start_repair(u, st, (u.x, u.y))
                n += 1
                continue
            if (not u.defn.naval or "mine" not in u.defn.abilities
                    or u.ship_module != "mining"
                    or u.mines >= data.MINE_STOCK or self.at_harbor(u)):
                continue
            best, bestd = None, 1e18
            for b in self.entities.values():
                if (b.kind == "building" and b.owner == u.owner and b.alive and b.complete
                        and b.defn.ship_repair > 0):
                    d = math.hypot(b.x - u.x, b.y - u.y)
                    if d < bestd:
                        best, bestd = b, d
            if best is None:
                self.emit("cannot_build", pid=u.owner, reason="No Main Dock to reload at")
                continue
            spot = self.ship_berth(best, u)
            if spot is None:
                continue
            self.cmd_move([u.id], spot[0], spot[1])
            n += 1
        return n

    def mine_visible_to(self, m: dict, pid: int) -> bool:
        """Own mines are seen; an enemy mine only while radar detection shows it."""
        if m["owner"] == pid or m["rev"].get(pid, -1.0) > self.time:
            return True
        if self._team_mode:         # section 80: allies' mines, allies' radar
            rev = m["rev"]
            return self.allied(m["owner"], pid) or any(
                rev.get(q, -1.0) > self.time for q in self.team_pids(pid))
        return False

    def _update_mines(self) -> None:
        """Armed mines have a proximity fuse: an enemy ship whose hull comes within
        ``MINE_TRIGGER`` sets one off (any ship in the blast is hurt)."""
        if any(m.get("land") for m in self.mines):
            self._update_land_mines()
        arm = data.MINE_ARM_TIME
        trig = data.MINE_TRIGGER * TILE
        blast = data.MINE_BLAST * TILE
        hull = 32.0                     # more than the largest ship's radius
        keep = []
        for m in self.mines:
            if m.get("land") or self.time - m["t0"] < arm:
                keep.append(m)
                continue
            hit = False
            for e in self.entities_in_radius(m["x"], m["y"], trig + hull):
                if (e.kind == "unit" and e.alive and e.defn.naval
                        and self.hostile(e.owner, m["owner"])
                        and e.carried_by is None
                        and math.hypot(e.x - m["x"], e.y - m["y"]) - e.radius <= trig):
                    hit = True
                    break
            if not hit:
                for k in [k for k, v in m["rev"].items() if v <= self.time]:
                    del m["rev"][k]
                keep.append(m)
                continue
            self.emit("mine_blast", pid=m["owner"], x=m["x"], y=m["y"], radius=blast)
            self.emit("explosion", x=m["x"], y=m["y"], z=0.0, size="large", air=False)
            for e in self.entities_in_radius(m["x"], m["y"], blast + hull):
                if e.kind == "unit" and e.alive and e.defn.naval:
                    d = max(0.0, math.hypot(e.x - m["x"], e.y - m["y"]) - e.radius)
                    if d > blast:
                        continue
                    self.damage(e, data.MINE_DAMAGE * (1.0 - 0.5 * min(1.0, d / blast)),
                                by_pid=m["owner"])
        self.mines = keep

    def _update_land_mines(self) -> None:
        """Section 132: an armed land mine blows under the first enemy ground unit and hurts
        every ground unit around it (own ones too)."""
        blast = data.LAND_MINE_BLAST * TILE
        hull = 32.0

        def ground(e) -> bool:
            return (e.kind == "unit" and e.alive and not e.defn.naval and not e.air_layer
                    and e.z < 4.0 and e.carried_by is None and not e.defn.is_object)
        for m in list(self.mines):
            if not m.get("land"):
                continue
            if self.time - m["t0"] < data.MINE_ARM_TIME or not any(
                    ground(e) and self.hostile(e.owner, m["owner"])
                    and math.hypot(e.x - m["x"], e.y - m["y"]) - e.radius
                    <= data.LAND_MINE_TRIGGER * TILE
                    for e in self._query(m["x"], m["y"], data.LAND_MINE_TRIGGER * TILE + hull)):
                for k in [k for k, v in m["rev"].items() if v <= self.time]:
                    del m["rev"][k]
                continue
            self.mines.remove(m)
            self.emit("mine_blast", pid=m["owner"], x=m["x"], y=m["y"], radius=blast, land=True)
            self.emit("explosion", x=m["x"], y=m["y"], z=0.0, size="medium", air=False)
            for e in self.entities_in_radius(m["x"], m["y"], blast + hull):
                if ground(e):
                    d = max(0.0, math.hypot(e.x - m["x"], e.y - m["y"]) - e.radius)
                    if d <= blast:
                        self.damage(e, data.LAND_MINE_DAMAGE * (1.0 - 0.5 * d / blast),
                                    by_pid=m["owner"])

    def _scanner_sees(self, entity: Entity, pid: int) -> bool:
        """Does a recon scanner box of ``pid`` lie close enough to spot a submarine?"""
        for e in self.entities.values():
            if (e.kind == "unit" and e.owner == pid and e.alive and e.defn.is_object
                    and math.hypot(e.x - entity.x, e.y - entity.y) <= e.defn.sight * TILE):
                return True
        return False

    # -- naval update 3: the Corvette's module and deck (ARCHITECTURE.md section 69) ----
    def cmd_ship_module(self, ids, mode: str) -> bool:
        """MODULE: switch Corvettes between ``"mining"`` (sea mines) and ``"aux"``
        (a Longbow or Bastion on the stern) - only at an own Main Dock, and back
        to Mining only with an empty deck."""
        if mode not in data.SHIP_MODULES:
            return False
        done = False
        for u in self._units(ids):
            if "module" not in u.defn.abilities or u.ship_module == mode:
                continue
            if not self.at_harbor(u):
                self.emit("cannot_build", pid=u.owner, reason=SHIP_MODULE_HARBOR_REASON)
                continue
            if mode == "mining" and u.deck is not None:
                self.emit("cannot_build", pid=u.owner, reason="Unload the tank first")
                continue
            u.ship_module = mode
            u.mine_rl = 0.0
            self.emit("ship_module", pid=u.owner, id=u.id, mode=mode, x=u.x, y=u.y)
            done = True
        return done

    @staticmethod
    def deck_reason(c: Optional[Entity], v: Optional[Entity]) -> str:
        """Why vehicle ``v`` cannot get onto Corvette ``c``'s stern now ("" = it
        can; the shore is checked by the order)."""
        if (c is None or v is None or c.kind != "unit" or v.kind != "unit"
                or "module" not in c.defn.abilities or v.role not in data.DECK_WEAPONS
                or v.owner != c.owner or v.defn.naval or v.is_air):
            return "-"
        if not c.alive or not v.alive or v.carried_by is not None:
            return "-"
        if c.ship_module != "aux":
            return "Switch the corvette to the Auxiliary module at a Main Dock"
        if c.deck is not None:
            return "The corvette already carries a tank"
        if v.immobile:
            return FORTIFIED_REASON
        return ""

    def deck_can_load(self, c: Optional[Entity], v: Optional[Entity]) -> bool:
        return self.deck_reason(c, v) == ""

    def cmd_deck_board(self, ids, corvette_id: int) -> int:
        """Right-click on an own Corvette with a Longbow / Bastion: the nearest
        one drives to the shore point the Corvette lies at and gets on its
        stern (order ``board_deck``).  The Corvette must lie at a shore (or the
        Main Dock's quay).  Returns 1 when a tank was sent."""
        c = self.get(corvette_id)
        units = [u for u in self._units(ids) if self.deck_reason(c, u) != "-"]
        if not units:
            return 0
        reason = self.deck_reason(c, units[0])
        ok = [u for u in units if self.deck_can_load(c, u)]
        if not ok:
            self.emit("cannot_build", pid=units[0].owner, reason=reason or "Cannot board")
            return 0
        shore = self.boat_shore(c)
        if shore is None:
            self.emit("cannot_build", pid=c.owner,
                      reason="Move the corvette to a shore first")
            return 0
        v = min(ok, key=lambda u: (math.hypot(u.x - shore[0], u.y - shore[1]), u.id))
        v.clear_orders(self)
        v.order = "board_deck"
        v.board_id = c.id
        v.tries = 0
        v.set_goal(self, shore[0], shore[1])
        return 1

    def deck_load(self, c: Unit, v: Unit) -> None:
        """Tank ``v`` gets onto Corvette ``c``'s stern: it leaves the battlefield
        (hidden) and lends ``c`` its weapons (``DECK_WEAPONS``)."""
        v.clear_orders(self)
        v.release_dock(self)
        self.entities.pop(v.id, None)
        self._buckets_dirty = True
        v.carried_by = c.id
        v.x, v.y = c.x, c.y
        c.deck = v
        c.sync_weapons()
        self.emit("pickup", pid=c.owner, id=c.id, unit=v.id, role=v.role, x=c.x, y=c.y,
                  infantry=False, passengers=1, ground=True, boat=True, vehicle=True,
                  deck=True)

    def deck_unload(self, c: Unit, shore: Tuple[float, float]) -> bool:
        """Corvette ``c`` puts the tank on its stern ashore near ``shore``
        (unchanged: hp, veterancy, riders).  False when there is no room."""
        v = c.deck
        if v is None:
            return True
        sx, sy = shore
        lv = self.level_px(sx, sy) if self.levels is not None else None
        spot = self.drop_spot(sx, sy, v, max_radius=4, level=lv)
        if spot is None:
            return False
        c.deck = None
        c.sync_weapons()
        self._place_passenger(v, spot, math.atan2(sy - c.y, sx - c.x))
        for q in v.passengers:          # a Bastion's rider stays inside
            q.x, q.y = v.x, v.y
        self.emit("unload", pid=c.owner, id=c.id, unit=v.id, role=v.role, x=c.x, y=c.y,
                  infantry=False, count=1, vehicles=1, ground=True, boat=True, deck=True)
        return True

    def corvette_unload(self, u: Unit, x: Optional[float] = None,
                        y: Optional[float] = None) -> bool:
        """UNLOAD for a Corvette's deck: where it lies at a shore (no point), or
        Alt + right-click: sail to the shore nearest (x, y) and put it ashore
        there (order ``deck_unload``)."""
        if u.deck is None:
            return False
        if x is None or y is None:
            shore = self.boat_shore(u)
            if shore is None:
                self.emit("unload_failed", pid=u.owner, id=u.id, x=u.x, y=u.y,
                          reason="Move the corvette to a shore")
                return False
            if not self.deck_unload(u, shore):
                self.emit("unload_failed", pid=u.owner, id=u.id, x=u.x, y=u.y,
                          reason="no_room")
                return False
            return True
        berth = self.boat_berth(u, x, y, data.BOAT_UNLOAD_SEARCH)
        if berth is None:
            self.emit("unload_failed", pid=u.owner, id=u.id, x=x, y=y,
                      reason="No shore the corvette can reach there")
            return False
        u.clear_orders(self)
        u.order = "deck_unload"
        u.unload_pos, u.shore_pos = berth
        u.tries = 0
        return True

    #: section 69: the Support Ship's mode names (the stored values stay)
    TANK_MODE_ALIASES = {"tanker": "transport", "constructor": "mixed"}

    def cmd_tank_mode(self, ids, mode: str) -> bool:
        """Switch support ships between Tanker mode (``"transport"``: 1000 oil) and
        Constructor mode (``"mixed"``: no oil, a crane that builds and repairs;
        ``"tanker"`` / ``"constructor"`` are accepted too).  Constructor mode is
        refused while oil is on board; any switch away from an own Main Dock
        (:meth:`at_harbor`)."""
        mode = self.TANK_MODE_ALIASES.get(mode, mode)
        if mode not in ("transport", "mixed"):
            return False
        done = False
        for u in self._units(ids):
            if not u.defn.crane:
                continue
            if u.tank_mode != mode and not self.at_harbor(u):
                self.emit("cannot_build", pid=u.owner, reason=TANK_MODE_HARBOR_REASON)
                continue
            if mode == "mixed" and u.cargo > u.defn.mixed_capacity + 1e-6:
                self.emit("cannot_build", pid=u.owner,
                          reason="Unload the oil first (Constructor mode carries none)")
                continue
            if u.tank_mode != mode:
                u.tank_mode = mode
                if mode == "mixed" and u.order == "tank":
                    u.clear_orders(self)
                    u.become_idle()
                done = True
        return done

    def harvester_seek_work(self, u: Unit, exclude: Optional[int] = None) -> None:
        """Send an idle (or redirected) harvester to the best rig / refinery."""
        cap = u.defn.cargo_capacity
        if u.cargo >= cap - 1e-6:
            u._go_refinery(self)
            return
        if u.tanker:                   # a tanker works only on orders: refinery or stand by
            if u.cargo > 0 and self.nearest_refinery(u.owner, u.x, u.y) is not None:
                u._go_refinery(self)
                return
            u.release_dock(self)
            u.stop_moving()
            u.become_idle()
            u.harvest_state = ""
            u.rig_id = u.field_id = u.refinery_id = None
            u.scoop_pos = None
            return
        if u.defn.scavenges:
            # section 132: the next wreck around here or around its last one
            q = self.wreck_for(u)
            if q is not None:
                u.salvage(self, q)
                return
            u.rig_id = None
        best = self.rig_for(u, exclude) if not u.defn.scavenges else None
        if best is not None:
            u.harvest_rig(self, best)
            return
        # no rig: the nearest shallow field with surface oil left (section 14;
        # only worth it with a refinery to bring the oil to)
        field = (self.field_for(u) if not u.defn.scavenges
                 and self.nearest_refinery(u.owner, u.x, u.y) is not None
                 else None)
        if field is not None:
            u.harvest_field(self, field, auto=True)
            return
        if u.cargo > 0 and self.nearest_refinery(u.owner, u.x, u.y) is not None:
            u._go_refinery(self)
            return
        u.release_dock(self)
        if u.order != "idle":
            u.stop_moving()
            u.become_idle()
        u.harvest_state = ""
        u.rig_id = None
        u.field_id = None
        u.scoop_pos = None
        u.refinery_id = None
        u.idle_t = 0.0

    # -- direct field harvesting (section 14) ------------------------------
    def oil_field(self, field_id) -> Optional[OilField]:
        """The oil field with id ``field_id`` (or None)."""
        if field_id is None:
            return None
        try:
            i = int(field_id)
        except (TypeError, ValueError):
            return None
        return self.map.field_by_id(i)

    def field_rig(self, field_id, pid: Optional[int] = None) -> Optional[Building]:
        """The oil rig (or rig construction site, any owner) on a field; with
        ``pid`` also a blueprint of this player or its allies (section 130)."""
        for e in self.entities.values():
            if (e.kind == "building" and e.alive and e.defn.requires_oil_field
                    and e.field_id == field_id
                    and (not e.plan or (pid is not None and self.allied(e.owner, pid)))):
                return e
        return None

    def can_set_tanker(self, uid, on: bool) -> Tuple[bool, str]:
        """Can bulldozer ``uid`` change into (``on``) / out of a tanker? (section 23)"""
        u = self.get(uid)
        if u is None or u.kind != "unit" or u.role != "bulldozer":
            return False, "Only bulldozers can do this"
        if u.carried_by is not None:
            return False, "Not while inside a building"
        if bool(u.tanker) == bool(on):
            return False, "Already in this mode"
        if not on and u.cargo > 1e-6:
            return False, "Unload the oil at a refinery first"
        if on and u.uranium:
            return False, "Deliver the uranium first"       # (section 46)
        return True, ""

    def nearest_main_building(self, u: Unit):
        """The own finished main building (Command Center / Stronghold) nearest to ``u``."""
        best, bd = None, 1e18
        for b in self.buildings_of(u.owner):
            if b.alive and b.complete and b.role == "main_building":
                d = math.hypot(b.x - u.x, b.y - u.y)
                if d < bd:
                    best, bd = b, d
        return best

    def apply_tanker(self, u: Unit, on: bool) -> None:
        """The actual mode switch (orders end; a tanker cannot build or repair)."""
        u.clear_orders(self)
        u.tanker = bool(on)
        u.defn = data.tanker_def(u.faction) if on else data.unit_def(u.faction, "bulldozer")
        u.harvest_state = ""
        self.emit("tanker_mode", pid=u.owner, id=u.id, on=bool(on), x=u.x, y=u.y)

    def cmd_tanker(self, ids, on: bool) -> int:
        """Switch bulldozers between build mode and tanker mode.  A bulldozer must
        be at its main building to change: next to it it switches at once, else it
        drives there first (order ``modechange``).  Returns the number switched or
        sent."""
        n = 0
        for u in self._units(ids):
            ok, reason = self.can_set_tanker(u.id, on)
            if not ok:
                self.emit("cannot_build", pid=u.owner, reason=reason)
                continue
            hq = self.nearest_main_building(u)
            if hq is None:
                self.emit("cannot_build", pid=u.owner, reason="Needs a main building to change mode")
                continue
            if point_rect_dist(u.x, u.y, *hq.rect_px()) <= MODE_CHANGE_REACH * TILE:
                self.apply_tanker(u, on)
            else:
                u.clear_orders(self)
                u.order = "modechange"
                u.mode_bid, u.mode_want, u.tries = hq.id, bool(on), 0
            n += 1
        return n

    def tanker_field_left(self, f) -> float:
        """Oil a tanker may still take from field ``f`` (the first 10% of it)."""
        return max(0.0, f.reserve - f.capacity * (1.0 - data.TANKER_FIELD_SHARE))

    def field_problem(self, field_id, u: Optional[Unit] = None) -> str:
        """Why harvesters cannot scoop oil field ``field_id`` directly ("" if
        they can): deep fields need a rig, the surface oil (the first
        ``data.SURFACE_OIL_SHARE`` of its capacity) may be used up, or a
        finished rig stands on it (harvest at the rig instead; a rig under
        construction does not block scooping)."""
        f = self.oil_field(field_id)
        if f is None:
            return "No oil field"
        if getattr(f, "offshore", False):
            return OFFSHORE_OIL_REASON          # (section 48: naval units later)
        if f.reserve <= 0:
            return "Oil field is depleted"
        if u is not None and u.tanker:
            # a tanker pumps any field, but only its first 10% (section 23)
            if self.tanker_field_left(f) <= 1e-6:
                return "A tanker can only take 10% of a field"
            if self._field_rig_done(f.id):
                return "Oil field has a rig"
            return ""
        if f.deep:
            return DEEP_FIELD_NOTE
        if f.surface_oil <= 1e-6:
            return SURFACE_DEPLETED_NOTE
        if self._field_rig_done(f.id):
            return "Oil field has a rig"
        return ""

    def _field_rig_done(self, field_id) -> bool:
        """A finished rig stands on the field.  A rig still under construction
        does not block direct scooping (harvesters keep working the field's
        free tiles until the rig is done, then switch to it)."""
        rig = self.field_rig(field_id)
        return rig is not None and bool(rig.complete)

    def field_scoopable(self, field_id, u: Optional[Unit] = None) -> bool:
        """Can harvesters collect oil from field ``field_id`` without a rig?"""
        return self.field_problem(field_id, u) == ""

    def oil_field_note(self, field_id) -> str:
        """Tooltip line of an oil field (section 14; offshore: section 48)."""
        f = self.oil_field(field_id)
        if f is None:
            return ""
        if getattr(f, "offshore", False):
            return OFFSHORE_FIELD_NOTE
        if f.reserve <= 0:
            return "Oil field is depleted"
        if f.deep:
            return DEEP_FIELD_NOTE
        if f.surface_oil <= 1e-6:
            return SURFACE_DEPLETED_NOTE
        return SHALLOW_FIELD_NOTE

    def field_info(self, field_id) -> dict:
        """State of an oil field for the HUD / AI (section 14)."""
        f = self.oil_field(field_id)
        if f is None:
            return {}
        rig = self.field_rig(f.id)
        return {"id": f.id, "deep": f.deep, "offshore": bool(getattr(f, "offshore", False)),
                "rich": bool(getattr(f, "rich", False)), "reserve": f.reserve, "capacity": f.capacity,
                "surface_left": f.surface_oil, "scoopable": self.field_scoopable(f.id),
                "rig": rig.id if rig is not None else None, "note": self.oil_field_note(f.id),
                "harvesters": sum(1 for e in self.entities.values()
                                  if e.kind == "unit" and e.alive and e.defn.can_harvest
                                  and e.order == "harvest" and e.field_id == f.id)}

    def field_at_px(self, x: float, y: float):
        """The oil field under world point (x, y) (or None)."""
        return self.map.field_at(int(x // TILE), int(y // TILE))

    def offshore_at_px(self, x: float, y: float):
        """The offshore oil field (section 48) under world point (x, y) (or None)."""
        return self.map.offshore_at(int(x // TILE), int(y // TILE))

    def field_for(self, u: Unit, exclude: Optional[int] = None):
        """Nearest shallow field harvester ``u`` can scoop (fields already
        worked by other harvesters count as a little further away)."""
        best = None
        bests = 1e18
        for f in self.map.land_fields():      # (offshore fields: section 48)
            if f.id == exclude or not self.field_scoopable(f.id):
                continue
            n = sum(1 for e in self.entities.values()
                    if e.kind == "unit" and e is not u and e.alive and e.defn.can_harvest
                    and e.order == "harvest" and e.field_id == f.id)
            s = math.hypot((f.cx + 0.5) * TILE - u.x, (f.cy + 0.5) * TILE - u.y) + n * 4 * TILE
            if s < bests:
                best, bests = f, s
        return best

    def field_spot(self, u: Unit, f) -> Optional[Tuple[float, float]]:
        """Where on field ``f`` harvester ``u`` scoops: a free field tile
        (passable, no building), the least crowded by other harvesters
        working the field, then the nearest."""
        taken: Dict[Tuple[int, int], int] = {}
        for e in self.entities.values():
            if (e.kind == "unit" and e is not u and e.alive and e.defn.can_harvest
                    and e.order == "harvest" and e.field_id == f.id and e.scoop_pos):
                t = (int(e.scoop_pos[0] // TILE), int(e.scoop_pos[1] // TILE))
                taken[t] = taken.get(t, 0) + 1
        W = self.map.width
        best = None
        bests = 1e18
        own = set(f.tiles)
        cands = set()
        for (fx, fy) in f.tiles:        # oil fields are not driven on: scoop from the edge
            for ddy in (-1, 0, 1):
                for ddx in (-1, 0, 1):
                    q = (fx + ddx, fy + ddy)
                    if q not in own:
                        cands.add(q)
        for (tx, ty) in sorted(cands):
            if (not (0 <= tx < W and 0 <= ty < self.map.height) or self.building_grid[ty * W + tx]
                    or not self.pf.passable(tx, ty)):
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            s = math.hypot(cx - u.x, cy - u.y) + taken.get((tx, ty), 0) * 40 * TILE
            if s < bests:
                best, bests = (cx, cy), s
        return best

    def cmd_harvest_field(self, harvester_ids, field_id) -> int:
        """Harvest oil field ``field_id`` (section 14): own harvesters drive
        onto it and scoop oil directly at half the rig load rate (shallow
        fields only, while surface oil is left).  A field with an own rig:
        they work the rig instead.  Refused (deep field, surface oil gone,
        an enemy rig): one ``cannot_move`` with the reason.  Returns the
        number of harvesters ordered."""
        units = [u for u in self._units(harvester_ids)
                 if u.defn.can_harvest and not u.defn.scavenges]
        if not units:
            return 0
        f = self.oil_field(field_id)
        rig = self.field_rig(f.id) if f is not None else None
        if (rig is not None and rig.owner == units[0].owner and rig.complete
                and self.rig_usable(rig, rig.owner)):
            self.cmd_harvest([u.id for u in units], rig.id)
            return len(units)
        problem = self.field_problem(field_id, units[0])
        if problem:
            self.emit("cannot_move", pid=units[0].owner, id=units[0].id,
                      ids=[u.id for u in units], reason=problem)
            return 0
        for u in units:
            u.harvest_field(self, f)
        return len(units)

    def scoop_field(self, u: Unit, f, dt: float) -> float:
        """One tick of direct harvesting: ``u`` takes oil from the surface
        of field ``f`` (``HARVEST_LOAD_RATE x FIELD_LOAD_FACTOR``).  Returns
        the amount loaded."""
        cap = u.defn.cargo_capacity
        left = self.tanker_field_left(f) if u.tanker else f.surface_oil
        amt = min(data.HARVEST_LOAD_RATE * data.FIELD_LOAD_FACTOR * dt,
                  cap - u.cargo, left)
        if amt <= 0.0:
            return 0.0
        f.reserve -= amt
        u.cargo += amt
        if f.reserve <= 1e-9:
            f.reserve = 0.0
            if f.id not in self.depleted_fields:
                self.depleted_fields.append(f.id)
                self.emit("field_depleted", field_id=f.id)
        return amt

    def rig_for(self, u: Unit, exclude: Optional[int] = None) -> Optional[Building]:
        """The best usable own rig for harvester ``u`` (near, with oil
        waiting, few other harvesters assigned) or None."""
        assigned: Dict[int, int] = {}
        for e in self.entities.values():
            if e.kind == "unit" and e is not u and e.defn.can_harvest and e.order == "harvest" \
                    and e.rig_id is not None:
                assigned[e.rig_id] = assigned.get(e.rig_id, 0) + 1
        best = None
        bests = 1e18
        comp = self.ground_comp_at(u.x, u.y) if not u.is_air else 0
        for e in self.entities.values():
            if e.kind != "building" or e.role != "oil_rig" or e.id == exclude:
                continue
            if not self.rig_usable(e, u.owner) or not self.dock_reachable(e, comp):
                continue
            s = (math.hypot(e.dock[0] - u.x, e.dock[1] - u.y)
                 + assigned.get(e.id, 0) * 12 * TILE - e.stored_oil * 0.05)
            if s < bests:
                best, bests = e, s
        return best

    def rig_with_oil(self, u: Unit, need: float, exclude: Optional[int] = None
                     ) -> Optional[Building]:
        """Closest other own rig holding at least ``min(need, 250)`` oil whose
        dock is free and that no other harvester is heading to."""
        want = min(need, 250.0)
        busy = set()
        for e in self.entities.values():
            if e.kind == "unit" and e is not u and e.defn.can_harvest and e.order == "harvest" \
                    and e.rig_id is not None and e.harvest_state in ("to_rig", "loading",
                                                                      "waiting"):
                busy.add(e.rig_id)
        best = None
        bestd = 1e18
        comp = self.ground_comp_at(u.x, u.y) if not u.is_air else 0
        for e in self.entities.values():
            if (e.kind != "building" or e.role != "oil_rig" or e.id == exclude
                    or e.id in busy or e.owner != u.owner or not e.complete
                    or e.stored_oil < want):
                continue
            if not self.dock_reachable(e, comp):
                continue
            d = math.hypot(e.dock[0] - u.x, e.dock[1] - u.y)
            if d < bestd:
                best, bestd = e, d
        return best

    def oil_capacity(self, pid: int) -> float:
        """How much oil player ``pid`` can keep (section 23): every completed
        main building (2500), refinery (2000) and oil reservoir (1000)."""
        return float(sum(b.defn.oil_store for b in self.buildings_of(pid)
                         if b.alive and b.complete and b.defn.oil_store))

    def oil_room(self, pid: int) -> float:
        """Oil still fitting into the storage of ``pid`` (income stops above it)."""
        return max(0.0, self.oil_capacity(pid) - self.players[pid].oil)

    def deliver_oil(self, pid: int, amount: float) -> float:
        """Credit refined oil (AI income multiplier applied), as far as the storage
        has room (section 23). Returns credited amount."""
        p = self.players[pid]
        got = min(amount * self.income_mult(pid), self.oil_room(pid))
        p.oil += got
        p.stats["oil_harvested"] += got
        return got

    # ------------------------------------------------------------------
    # simulation step
    # ------------------------------------------------------------------
    def _update_power(self) -> None:
        prod = [0] * len(self.players)
        cons = [0] * len(self.players)
        for e in self.entities.values():
            if e.kind == "building" and e.complete and e.alive and e.enabled:
                pw = e.defn.power
                if pw >= 0:
                    prod[e.owner] += pw
                else:
                    cons[e.owner] -= pw
        for p in self.players:
            # delivered uranium (section 46): permanent energy, also without
            # a power plant (nothing for a defeated player)
            p.power_produced = prod[p.id] + (p.energy_bonus if not p.defeated else 0)
            p.power_consumed = cons[p.id]
            low = p.low_power
            if low and not p.was_low_power:
                self.emit("low_power", pid=p.id)
            p.was_low_power = low
        radar = [False] * len(self.players)
        jammed = self.storm_on          # the sandstorm disturbs every radar (section 27)
        for e in self.entities.values():
            if e.kind == "building":
                e.powered = not self.players[e.owner].low_power
                if e.defn.provides_radar:
                    e.jammed = jammed
                    if e.complete and e.powered and e.enabled:
                        radar[e.owner] = True
        storm_flip = self._storm_flip_tick == self.tick
        for p in self.players:
            on = radar[p.id] and not jammed
            if on != p.had_radar:
                if radar[p.id] and (jammed or storm_flip):
                    self.emit("radar", pid=p.id, online=on, reason="sandstorm")
                else:
                    self.emit("radar", pid=p.id, online=on)
            p.had_radar = on

    def update(self, dt: float = SIM_DT) -> None:
        """Advance the simulation by ``dt`` seconds (one fixed tick)."""
        self.tick += 1
        self.time += dt
        ev0 = len(self._events)
        if len(self._team) != len(self.players) or self.players[0]._team_changed is None:
            self._sync_teams()          # the player list was replaced (section 80)
        if self.weather == "sandstorm":
            self._update_weather()          # storm warning / start / end (section 27)
        self._rebuild_buckets()
        self._update_power()
        self._serve_paths()
        ents = list(self.entities.values())
        for e in ents:
            if e.alive and e.kind == "building":
                e.update(self, dt)
        ground: List[Unit] = []
        air: List[Unit] = []
        ships: List[Unit] = []
        crushers: List[Tuple[Unit, float, float]] = []
        trophies: List[Unit] = []
        gunships: List[Unit] = []
        for e in ents:
            if e.alive and e.kind == "unit":
                d = e.defn
                x0, y0 = e.x, e.y
                e.update(self, dt)
                if e.alive:
                    if d.gunship is not None:
                        gunships.append(e)
                    elif e.flares_max:          # a helicopter with flares (section 102)
                        gunship.tick_heli_flares(e, dt)
                        gunships.append(e)
                    (air if e.is_air else ships if d.naval else ground).append(e)
                    if d.crushes and not e.is_air and (e.x != x0 or e.y != y0):
                        crushers.append((e, e.x - x0, e.y - y0))
                    if d.trophy is not None and e.trophy_cd <= 0.0:
                        trophies.append(e)
        if crushers:
            self._crush(crushers)
            ground = [u for u in ground if u.alive]
        self._separate(ground, air, dt)
        if ships:
            self._separate_ships(ships, dt)
        if self.fires:
            self._update_fires(dt)
        if self.smokes:
            self._update_smokes()
        if self.charges:
            self._tick_charges(dt)
        if self.sites:
            for st in self.sites:
                gb = self.entities.get(st["bid"]) if st["bid"] is not None else None
                if gb is not None and gb.passengers:
                    self._garrison_tick(gb, dt)
        if self._lm_sites:
            self._landmark_tick(dt)         # holder bonuses (section 46)
        if (self._rad_zones or self.uranium_drops) and self.tick % FIRE_EVERY == 0:
            self._update_radiation(FIRE_EVERY * dt)
        for pl in self.players:
            for hb in self.buildings_of(pl.id):
                if hb.defn.garrison and hb.role == "main_building" and hb.passengers:
                    self._garrison_tick(hb, dt)
        if self.reveals:
            self.reveals = [r for r in self.reveals if r["until"] > self.time]
        if self.mines:
            self._update_mines()
        if self.marks:
            self.marks = [m for m in self.marks if m["until"] > self.time]
        if trophies and self.projectiles:
            self._trophy_defence(trophies)
        if gunships and self.projectiles:
            gunship.flare_defence(self, gunships)
        if self.projectiles:
            for p in list(self.projectiles):
                if p.alive:
                    p.update(self, dt)
            self.projectiles = [p for p in self.projectiles if p.alive]
        if self.barrels:
            self._update_barrels(dt, ev0)
        if self.wrecks:
            self._update_wrecks()
        if self.bridges:
            self._update_bridges(dt)
        if self.tick % FOG_EVERY == 0:
            self._update_fog()
        self._check_victory()

    # ------------------------------------------------------------------
    # loose oil barrels
    # ------------------------------------------------------------------
    def barrel_at(self, x: float, y: float, pid: Optional[int] = None,
                  r: float = 30.0) -> Optional[dict]:
        """The loose barrel within ``r`` px of (x, y) that player ``pid`` has
        seen (its tile is explored; fog off: any), nearest first."""
        best, bd = None, r
        for b in self.barrels:
            d = math.hypot(b["x"] - x, b["y"] - y)
            if d <= bd and (pid is None or self.barrel_seen(b, pid)):
                best, bd = b, d
        return best

    def barrel_seen(self, b: dict, pid: int) -> bool:
        """Has player ``pid`` explored the tile of barrel ``b`` (always with the fog off)?"""
        if not self.fog_of_war:
            return True
        m = self.map
        tx, ty = int(b["x"] // TILE), int(b["y"] // TILE)
        if not m.in_bounds(tx, ty) or not 0 <= pid < len(self.players):
            return False
        return bool(self.players[pid].explored[ty * m.width + tx])

    @staticmethod
    def takes_barrels(u) -> bool:
        """Oil harvesters and bulldozers in tanker mode load loose barrels (no ships)."""
        return u.kind == "unit" and u.defn.can_harvest and not u.defn.naval

    def cmd_collect_barrel(self, harvester_ids, barrel_id: int) -> int:
        """Send harvesters / tankers (``takes_barrels``) to a barrel; the first to arrive loads
        up to its capacity (a plain move: they pick it up by driving close) and must bring
        the oil to a refinery.  Returns the number sent."""
        b = next((b for b in self.barrels if b["id"] == barrel_id), None)
        if b is None:
            return 0
        hv = [u.id for u in self._units(harvester_ids) if self.takes_barrels(u)]
        if hv:
            self.cmd_move(hv, b["x"], b["y"])
        return len(hv)

    # -- wrecks (ARCHITECTURE.md section 132) --------------------------------
    def _leave_wreck(self, u: Unit) -> None:
        """A destroyed vehicle or aircraft leaves a wreck with ``WRECK_OIL_SHARE`` of its
        price in oil (none on water, none from ships, soldiers and boxes)."""
        d = u.defn
        tx, ty = int(u.x // TILE), int(u.y // TILE)
        if (d.category not in ("vehicle", "air") or d.naval or not self.map.in_bounds(tx, ty)
                or self.map.tile(tx, ty) == WATER):
            return
        oil = float(max(data.WRECK_MIN_OIL, int(d.cost * data.WRECK_OIL_SHARE / 10.0) * 10))
        q = {"id": self._wreck_id, "x": u.x, "y": u.y, "oil": oil, "max": oil,
             "t0": self.time, "seen": [], "no": []}
        self._wreck_id += 1
        self.wrecks.append(q)
        self._see_wreck(q)

    def _see_wreck(self, q: dict) -> None:
        tx, ty = int(q["x"] // TILE), int(q["y"] // TILE)
        for p in self.players:
            if p.id not in q["seen"] and self.tile_visible(p.id, tx, ty):
                q["seen"].append(p.id)

    def _update_wrecks(self) -> None:
        self.wrecks = [q for q in self.wrecks
                       if q["oil"] >= 1.0 and self.time - q["t0"] < data.WRECK_LIFE]
        if self.tick % FOG_EVERY == 0:
            for q in self.wrecks:
                if len(q["seen"]) < len(self.players):
                    self._see_wreck(q)

    def wreck(self, wid: Optional[int]) -> Optional[dict]:
        return next((q for q in self.wrecks if q["id"] == wid), None) if wid is not None else None

    def wreck_at(self, x: float, y: float, pid: int, r: float = 26.0) -> Optional[dict]:
        """The wreck with oil within ``r`` px of (x, y) that ``pid`` has seen."""
        best, bd = None, r
        for q in self.wrecks:
            d = math.hypot(q["x"] - x, q["y"] - y)
            if d <= bd and pid in q["seen"]:
                best, bd = q, d
        return best

    def wreck_for(self, u: Unit, radius: float = data.SALVAGE_SEEK) -> Optional[dict]:
        """The nearest seen wreck around Scavenger ``u`` or its last wreck that it can reach
        and no other Scavenger works on."""
        spots = [(u.x, u.y)] + ([u.salvage_pos] if u.salvage_pos else [])
        near = [q for q in self.wrecks if u.owner in q["seen"] and u.id not in q["no"]
                and any(math.hypot(q["x"] - x, q["y"] - y) <= radius * TILE for x, y in spots)]
        if not near:
            return None
        taken = {e.wreck_id for e in self.entities.values()
                 if e.kind == "unit" and e is not u and e.alive and e.defn.scavenges
                 and self.allied(e.owner, u.owner) and e.order == "harvest"}
        comp = self.ground_comp_at(u.x, u.y)
        near = [q for q in near if q["id"] not in taken
                and (not comp or self.ground_comp_at(q["x"], q["y"]) == comp)]
        return min(near, key=lambda q: (math.hypot(q["x"] - u.x, q["y"] - u.y), q["id"]),
                   default=None)

    def cmd_salvage(self, ids, wreck_id: int) -> int:
        """Send Scavengers to a wreck; afterwards they go on with others near it."""
        q = self.wreck(wreck_id)
        n = 0
        for u in self._units(ids) if q is not None else ():
            if u.defn.scavenges:
                u.clear_orders(self)
                u.salvage(self, q)
                n += 1
        return n

    def take_wreck_oil(self, u: Unit, q: dict, dt: float) -> None:
        amt = min(data.SALVAGE_RATE * dt, q["oil"], u.defn.cargo_capacity - u.cargo)
        q["oil"] -= amt
        u.cargo += amt
        if q["oil"] < 1.0 and q in self.wrecks:
            self.wrecks.remove(q)
            self.emit("wreck_salvaged", pid=u.owner, id=u.id, x=q["x"], y=q["y"], oil=q["max"])

    def damage_barrels(self, x: float, y: float, radius: float, amount: float,
                       delay: float = 0.05) -> None:
        """Hurt the barrels within ``radius`` px of (x, y) by ``amount`` hp
        (linear falloff to 0 at ``radius``; at the centre in full); one that
        reaches 0 hp blows after ``delay`` s."""
        for b in self.barrels:
            if "fuse" in b:
                continue
            d = math.hypot(b["x"] - x, b["y"] - y)
            if d > radius:
                continue
            f = 1.0 if radius <= 0 else max(0.35, 1.0 - 0.65 * d / radius)
            b["hp"] -= amount * f
            if b["hp"] <= 0:
                b["fuse"] = delay

    def _update_barrels(self, dt: float, ev0: int) -> None:
        """Pick-ups by harvesters, damage from this tick's impacts / blasts and
        burning fields, and the fuses of set-off barrels."""
        barrels = self.barrels
        # 1. a harvester / tanker drives up to a barrel and loads its oil (what does not fit stays in
        #    the barrel); the oil counts once it is unloaded at a refinery
        for b in list(barrels):
            if "fuse" in b:
                continue
            for e in self._query(b["x"], b["y"], 48.0):
                if (not self.takes_barrels(e) or not e.alive
                        or e.carried_by is not None or e.air_layer):
                    continue
                if math.hypot(e.x - b["x"], e.y - b["y"]) <= data.BARREL_PICKUP + e.radius * 0.5:
                    room = e.defn.cargo_capacity - e.cargo
                    if room < 1.0:
                        continue            # the tank is full: the barrel waits
                    take = min(b["oil"], room)
                    e.cargo += take
                    b["oil"] -= take
                    if b["oil"] < 1.0:
                        barrels.remove(b)
                    self.emit("barrel_collected", pid=e.owner, id=e.id, x=b["x"], y=b["y"],
                              oil=take)
                    if e.cargo >= e.defn.cargo_capacity - 1.0 or b["oil"] < 1.0:
                        # (sent here for this barrel: done; one driving past goes on)
                        done = e.order in ("idle", "move") and (
                            not e.moving or (e.goal is not None and not e.move_queue and
                                             math.hypot(e.goal[0] - b["x"], e.goal[1] - b["y"]) <= 1.5 * TILE))
                        if done or e.cargo >= e.defn.cargo_capacity - 1.0:
                            self.harvester_seek_work(e)      # full (or barrel emptied): home
                    break
        # 2. blasts of this tick (shell / rocket / bomb impacts, harvester fireballs)
        if barrels:
            for ev in self._events[ev0:]:
                if ev.get("barrel"):
                    continue
                t = ev["type"]
                if t == "impact":
                    s = float(ev.get("splash", 0.0))
                    self.damage_barrels(ev["x"], ev["y"], s + 8.0 if s > 0 else 10.0,
                                        60.0 if s > 0 else 20.0)
                elif t == "explosion" and ev.get("blast") and ev.get("radius"):
                    self.damage_barrels(ev["x"], ev["y"], float(ev["radius"]), 100.0)
        # 3. burning fields
        if barrels and self.fires:
            for b in barrels:
                if "fuse" in b:
                    continue
                burning = any(math.hypot(f["x"] - b["x"], f["y"] - b["y"]) <= f["radius"]
                              for f in self.fires)
                b["burn"] = b["burn"] + dt if burning else max(0.0, b["burn"] - dt)
                if b["burn"] >= data.BARREL_FIRE_FUSE:
                    b["fuse"] = 0.05
        # 4. fuses
        for b in list(barrels):
            if "fuse" in b:
                b["fuse"] -= dt
                if b["fuse"] <= 0.0 and b in barrels:
                    barrels.remove(b)
                    self._explode_barrel(b)

    def _explode_barrel(self, b: dict) -> None:
        """A barrel blows: damage to every ground unit and building around it
        (own too), scaled by its oil; a loaded harvester caught in it ruptures
        like in any fireball; other barrels in the blast go off a moment later."""
        load = max(0.0, min(1.0, b["oil"] / float(data.BARREL_OIL[1])))
        radius = max(data.BARREL_BLAST_MIN_RADIUS, data.BARREL_BLAST_RADIUS * load) * TILE
        dmg = data.BARREL_BLAST_DAMAGE * load
        x, y = b["x"], b["y"]
        self.emit("explosion", x=x, y=y, z=0.0, size="large", air=False, blast=True,
                  radius=radius, barrel=True)
        self.emit("barrel_explode", x=x, y=y, radius=radius, oil=b["oil"], id=b["id"])
        if self.bridges:
            self.damage_bridges(x, y, radius, dmg, "blast", None)
        for e in self.entities_in_radius(x, y, radius + TILE):
            if not e.alive or e.air_layer:
                continue
            if e.kind == "unit":
                if e.defn.is_object:
                    continue
                d = max(0.0, math.hypot(e.x - x, e.y - y) - e.radius * 0.5)
            else:
                d = point_rect_dist(x, y, *e.rect_px())
            if d > radius:
                continue
            f = 1.0 - d / radius
            hit = dmg * f * self.warhead_factor("blast", e)
            eb = e.defn.blast if e.kind == "unit" else None
            if eb is not None and e.cargo > 0.0 and e.carried_by is None:
                own = min(1.0, e.cargo / max(1, e.defn.cargo_capacity))
                hit += eb.chain * f * own * e.max_hp
            self.damage(e, hit, None, None)
        for o in self.barrels:
            if "fuse" in o:
                continue
            d = math.hypot(o["x"] - x, o["y"] - y)
            if d <= radius:
                o["hp"] = 0.0
                o["fuse"] = 0.15 + 0.35 * d / max(1.0, radius)

    def _crush(self, movers: List[Tuple[Unit, float, float]]) -> None:
        """Heavy ground vehicles that drove this tick kill the enemy infantry
        they run over (hidden snipers too): infantry overlapping the vehicle
        and not behind it (relative to this tick's movement ``(dx, dy)``).
        Own infantry is only pushed aside."""
        for v, mdx, mdy in movers:
            if not v.alive:
                continue
            reach_base = v.radius
            for e in self._query(v.x, v.y, reach_base + TILE):
                if v.defn.ram_light > 0.0 and self._ram_light(v, e, mdx, mdy):
                    continue
                if (e.kind != "unit" or not e.alive or not e.is_infantry or e.is_air
                        or e.chute_t > 0.0 or self.allied(e.owner, v.owner)):
                    continue
                ex, ey = e.x - v.x, e.y - v.y
                if ex * mdx + ey * mdy < 0.0:
                    continue        # behind the vehicle: it drives away from it
                if math.hypot(ex, ey) < (reach_base + e.radius) * data.CRUSH_REACH:
                    self.emit("crush", pid=v.owner, id=v.id, victim=e.id, role=e.role,
                              owner=e.owner, x=e.x, y=e.y, angle=math.atan2(mdy, mdx))
                    self.kill(e, v.owner, v.id)

    def _ram_light(self, v: Unit, e: Entity, mdx: float, mdy: float) -> bool:
        """Section 118: ``v`` drives into the enemy light vehicle ``e`` in front of it:
        ``ram_light`` damage every ``RAM_EVERY`` s.  False: ``e`` is nothing to ram."""
        if (e.kind != "unit" or not e.alive or e.is_infantry or e.is_air or e.defn.naval
                or e.defn.is_object or e.armor != "light" or e.carried_by is not None
                or self.allied(e.owner, v.owner)):
            return False
        ex, ey = e.x - v.x, e.y - v.y
        if (v.ram_t <= 0.0 and ex * mdx + ey * mdy > 0.0
                and math.hypot(ex, ey) < v.radius + e.radius + RAM_SLACK):
            v.ram_t = data.RAM_EVERY
            self.emit("impact", x=(v.x + e.x) * 0.5, y=(v.y + e.y) * 0.5, z=4.0, warhead="ram",
                      splash=0.0, pid=v.owner, id=v.id, target=e.id, ram=True)
            self.damage(e, v.defn.ram_light * self.warhead_factor("ram", e), v.owner, v.id)
        return True

    # -- smoke (section 118) ------------------------------------------------
    def can_smoke(self, u: Unit) -> Tuple[bool, str]:
        if u.defn.smoke is None:
            return False, "No smoke launchers"
        if u.carried_by is not None:
            return False, "Not while it is carried"
        if u.smoke_cd > 0.0:
            return False, f"Smoke ready in {math.ceil(u.smoke_cd)} s"
        return True, ""

    def cmd_smoke(self, ids) -> int:
        """SMOKE: every selected tank with loaded launchers puts a cloud around itself."""
        n = 0
        for u in self._units(ids):
            if not self.can_smoke(u)[0]:
                continue
            sd = u.defn.smoke
            self.smokes.append({"id": u.id, "pid": u.owner, "x": u.x, "y": u.y,
                                "radius": sd.radius_px, "start": self.time,
                                "until": self.time + sd.duration, "miss": sd.miss,
                                "sight": sd.sight_mult})
            u.smoke_cd = sd.reload
            self.emit("smoke", pid=u.owner, id=u.id, x=u.x, y=u.y, radius=sd.radius_px)
            n += 1
        return n

    def _update_smokes(self) -> None:
        """Remove clouds that are gone; enemy ground units inside one see less."""
        self.smokes = [s for s in self.smokes if s["until"] > self.time]
        for e in self.entities.values():
            if e.kind == "unit":
                k = 1.0
                if not e.is_air:
                    for s in self.smokes:
                        if (math.hypot(e.x - s["x"], e.y - s["y"]) <= s["radius"]
                                and self.hostile(s["pid"], e.owner)):
                            k = min(k, s["sight"])
                e.smoked = k

    def _smoke_spoils(self, shooter: Entity, target: Entity) -> bool:
        """Does this shot fly wide because of an enemy's smoke (one roll per shot)?"""
        miss = 0.0
        for s in self.smokes:
            if s["miss"] > miss and self.hostile(s["pid"], shooter.owner) and any(
                    not e.air_layer and math.hypot(e.x - s["x"], e.y - s["y"]) <= s["radius"]
                    for e in (target, shooter)):
                miss = s["miss"]
        return miss > 0.0 and self.rng.random() < miss

    def _trophy_defence(self, units: List[Unit]) -> None:
        """Trophy system: each ready unit (upgrade researched, fortified if
        required) destroys the nearest enemy projectile of its ``kinds``
        within ``range_px`` (a projectile aimed at it: plus its radius), then
        reloads.  Projectiles aimed at aircraft are left alone."""
        for u in units:
            td = u.defn.trophy
            if not u.alive or u.trophy_cd > 0.0:
                continue
            if td.needs_fortified and not u.fortified:
                continue
            if not self.ability_unlocked(u.owner, u.role, "trophy"):
                continue
            best = None
            bestd = 1e18
            for p in self.projectiles:
                if not p.alive or p.kind not in td.kinds or self.allied(p.owner, u.owner):
                    continue
                aimed = p.target_id == u.id
                if p.air and not aimed:
                    continue
                d = math.hypot(p.x - u.x, p.y - u.y)
                if d <= td.range_px + (u.radius if aimed else 0.0) and d < bestd:
                    best, bestd = p, d
            if best is not None:
                best.alive = False
                u.trophy_cd = td.reload
                self.emit("intercept", pid=u.owner, id=u.id, x=best.x, y=best.y, z=best.z,
                          weapon=best.weapon_id, owner=best.owner)

    def _separate(self, ground: List[Unit], air: List[Unit], dt: float) -> None:
        """Soft separation between units and push-out from blocked tiles."""
        W = self.map.width
        cells: Dict[int, List[Unit]] = {}
        for u in ground:
            key = int(u.y // TILE) * W + int(u.x // TILE)
            lst = cells.get(key)
            if lst is None:
                cells[key] = [u]
            else:
                lst.append(u)
        push: Dict[int, List[float]] = {}
        for u in ground:
            cx, cy = int(u.x // TILE), int(u.y // TILE)
            ru = u.radius
            for oy in (-1, 0, 1):
                base = (cy + oy) * W
                for ox in (-1, 0, 1):
                    lst = cells.get(base + cx + ox)
                    if not lst:
                        continue
                    for v in lst:
                        if v.id <= u.id:
                            continue
                        dx = v.x - u.x
                        dy = v.y - u.y
                        md = (ru + v.radius) * 0.8
                        d2 = dx * dx + dy * dy
                        if d2 >= md * md:
                            continue
                        d = math.sqrt(d2)
                        if d < 1e-3:
                            a = (u.id * 2.399) % (2 * math.pi)
                            dx, dy, d = math.cos(a), math.sin(a), 1.0
                        overlap = min(md - d, 6.0) * 0.5
                        wu = self._push_weight(u, v)
                        wv = self._push_weight(v, u)
                        tot = wu + wv
                        if tot <= 0:
                            continue
                        nx, ny = dx / d * overlap, dy / d * overlap
                        if wu > 0:
                            pu = push.setdefault(u.id, [0.0, 0.0, u])
                            k = 2 * wu / tot
                            pu[0] -= nx * k
                            pu[1] -= ny * k
                        if wv > 0:
                            pv = push.setdefault(v.id, [0.0, 0.0, v])
                            k = 2 * wv / tot
                            pv[0] += nx * k
                            pv[1] += ny * k
                        # head-on: a push along the centre line alone cannot
                        # resolve it, so a unit driving into the other one
                        # also sidesteps to its own right (both do when they
                        # meet face to face, which lets them pass)
                        if wu > 0 and u.moving:
                            hx, hy = math.cos(u.angle), math.sin(u.angle)
                            if (hx * dx + hy * dy) > HEAD_ON_COS * d and not (
                                    v.moving and math.cos(v.angle - u.angle) > 0.3):
                                pu = push.setdefault(u.id, [0.0, 0.0, u])
                                pu[0] -= hy * overlap * SIDESTEP
                                pu[1] += hx * overlap * SIDESTEP
                        if wv > 0 and v.moving:
                            hx, hy = math.cos(v.angle), math.sin(v.angle)
                            if -(hx * dx + hy * dy) > HEAD_ON_COS * d and not (
                                    u.moving and math.cos(u.angle - v.angle) > 0.3):
                                pv = push.setdefault(v.id, [0.0, 0.0, v])
                                pv[0] -= hy * overlap * SIDESTEP
                                pv[1] += hx * overlap * SIDESTEP
        for px, py, u in push.values():
            m = math.hypot(px, py)
            if m > 3.0:
                px, py = px / m * 3.0, py / m * 3.0
            nx, ny = u.x + px, u.y + py
            if self.passable_px(nx, ny):
                u.x, u.y = nx, ny
            elif self.passable_px(nx, u.y):
                u.x = nx
            elif self.passable_px(u.x, ny):
                u.y = ny
        # push-out of blocked tiles
        pf = self.pf
        for u in ground:
            tx, ty = int(u.x // TILE), int(u.y // TILE)
            if pf.passable(tx, ty):
                continue
            near = pf.nearest_passable(tx, ty, max_radius=5)
            if near is None:
                continue
            gx, gy = (near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE
            dx, dy = gx - u.x, gy - u.y
            d = math.hypot(dx, dy)
            step = min(d, PUSH_OUT_SPEED * dt)
            if d > 1e-6:
                u.x += dx / d * step
                u.y += dy / d * step
        # aircraft keep some distance from each other (a helicopter sitting on
        # a pad or hooking / setting down a vehicle holds its spot)
        n = len(air)
        held = [a.dock_id is not None or a.carry_state in ("hooking", "lowering")
                or a.storm_grounded for a in air]       # (grounded by a sandstorm)
        for i in range(n):
            a = air[i]
            for j in range(i + 1, n):
                b = air[j]
                dx = b.x - a.x
                dy = b.y - a.y
                md = (a.radius + b.radius) * 1.1
                d2 = dx * dx + dy * dy
                if d2 >= md * md:
                    continue
                d = math.sqrt(d2)
                if d < 1e-3:
                    ang = (a.id * 2.399) % (2 * math.pi)
                    dx, dy, d = math.cos(ang), math.sin(ang), 1.0
                k = min(md - d, 4.0) * 0.25
                ka = 0.0 if held[i] else (2 * k if held[j] else k)
                kb = 0.0 if held[j] else (2 * k if held[i] else k)
                a.x -= dx / d * ka
                a.y -= dy / d * ka
                b.x += dx / d * kb
                b.y += dy / d * kb

    def _separate_ships(self, ships: List[Unit], dt: float) -> None:
        """Soft separation between ships (open water only; there are few of them)."""
        npf = self.npf
        n = len(ships)
        for i in range(n):
            a = ships[i]
            for j in range(i + 1, n):
                b = ships[j]
                dx, dy = b.x - a.x, b.y - a.y
                md = (a.radius + b.radius) * 0.9
                d2 = dx * dx + dy * dy
                if d2 >= md * md:
                    continue
                d = math.sqrt(d2)
                if d < 1e-3:
                    ang = (a.id * 2.399) % (2 * math.pi)
                    dx, dy, d = math.cos(ang), math.sin(ang), 1.0
                k = min(md - d, 4.0) * 0.25
                for u, sgn in ((a, -1.0), (b, 1.0)):
                    if u.moving and not (a.moving and b.moving):
                        continue
                    nx, ny = u.x + sgn * dx / d * k, u.y + sgn * dy / d * k
                    if npf.passable(int(nx // TILE), int(ny // TILE)):
                        u.x, u.y = nx, ny
        for u in ships:                    # push-out of building tiles / land
            tx, ty = int(u.x // TILE), int(u.y // TILE)
            if npf.passable(tx, ty):
                continue
            near = npf.nearest_passable(tx, ty, max_radius=5)
            if near is None:
                continue
            gx, gy = (near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE
            dx, dy = gx - u.x, gy - u.y
            d = math.hypot(dx, dy)
            step = min(d, PUSH_OUT_SPEED * dt)
            if d > 1e-6:
                u.x += dx / d * step
                u.y += dy / d * step

    @staticmethod
    def _push_weight(u: Unit, other: Unit) -> float:
        """How much ``u`` yields when overlapping ``other``."""
        if u.defn.is_object:
            return 0.0      # a dropped scanner box stays where it was put
        if u.dock_id is not None and u.harvest_state in ("loading", "unloading"):
            return 0.0
        if u.order == "build" and not u.moving and not u.path_pending:
            return 0.0      # a working bulldozer holds its spot at the site
        if u.dock_id is not None and u.repair_state in ("repairing", "no_oil", "no_power", "parked", "loading_mines"):
            return 0.0      # a unit on the repair pad holds its spot
        if u.fortify_state:
            return 0.0      # dug in: fortified / deploying units do not budge
        if other.role == "bulldozer" and u.armor == "heavy" and not u.is_air:
            return 0.0      # a bulldozer (blade or not, tanker too) cannot shove heavy armour
        if u.role == "bulldozer" and other.armor == "heavy" and not other.is_air:
            return 1.0      # ... it gives way itself
        if (u.order == "sabotage" and u.sabotage_t > 0.0) or (
                u.order == "field_repair" and u.fix_state == "repairing"):
            return 0.0      # an engineer at work holds its spot
        if u.moving and not other.moving:
            return 0.3
        if not u.moving and other.moving:
            return 0.7
        return 0.5

    def _check_victory(self) -> None:
        if self.game_over:
            return
        counts = [0] * len(self.players)
        # what can still fight back: buildings and armed units (a lone
        # bulldozer / harvester / medic can neither build without a main
        # building nor ever destroy anything)
        assets = [0] * len(self.players)
        # section 14: a bulldozer whose owner can pay for a new main building
        # may still rebuild the base
        rich = [p.oil >= data.building_def(p.faction, "main_building").cost
                for p in self.players]
        for e in self.entities.values():
            if e.alive and not (e.kind == "building" and e.plan):
                counts[e.owner] += 1
                if (e.defn.counts_for_victory if e.kind == "building"
                        else e.armed or (e.defn.can_build and rich[e.owner])):
                    assets[e.owner] += 1
        if any(counts):
            self._populated = True
        elif not self._populated:
            return          # empty sandbox world (tests / editor): nothing to decide
        for p in self.players:
            if not p.defeated and assets[p.id] == 0:
                p.defeated = True
                # free-for-all (section 26): every elimination is announced;
                # the human's ends its game even while two AIs fight on
                self.emit("player_defeated", pid=p.id)
        alive = [p for p in self.players if not p.defeated]
        if len(alive) <= 1 or (self._team_mode and len({p._team for p in alive}) == 1):
            # one survivor (section 80: one team of survivors) wins; if the
            # last forces died together it is a draw.  ``winner`` is the
            # lowest surviving pid of the winning team (see ``has_won``)
            self.game_over = True
            self.winner = alive[0].id if alive else None
            ev = {"winner": self.winner}
            if len(alive) > 1:
                ev["winners"] = [p.id for p in alive]
                ev["team"] = alive[0]._team
            self.emit("game_over", **ev)

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Full JSON-safe snapshot of the simulation."""
        v, internal, gauss = self.rng.getstate()
        return {
            "version": SAVE_VERSION,
            "seed": self.seed,
            "map_size": self.map_size,
            "human_faction": self.human_faction,
            "difficulty": self.difficulty,
            "fog_of_war": self.fog_of_war,
            "resources": self.resources,
            "map_type": self.map_type,
            "map": self.map.to_dict(),
            "time": self.time,
            "tick": self.tick,
            "winner": self.winner,
            "game_over": self.game_over,
            "populated": self._populated,
            "next_id": self.next_id,
            "rng": [v, list(internal), gauss],
            "players": [p.to_dict() for p in self.players],
            "entities": [e.to_dict() for e in self.entities.values()],
            "projectiles": [p.to_dict() for p in self.projectiles],
            "path_queue": self._pending_path_ids(),
            "under_attack_t": list(self.under_attack_t),
            # calls for help still cooling down (the rest no longer matter)
            "help_t": [[int(i), t] for i, t in sorted(self._help_t.items())
                       if t > self.time - HELP_COOLDOWN],
            "depleted_fields": list(self.depleted_fields),
            "reveals": [dict(r) for r in self.reveals],
            "mines": [dict(m, rev={str(k): v for k, v in m["rev"].items()}) for m in self.mines],
            "mine_id": self._mine_id,
            "wrecks": [dict(q, seen=list(q["seen"]), no=list(q["no"])) for q in self.wrecks],
            "wreck_id": self._wreck_id,
            "marks": [dict(m) for m in self.marks],
            "barrels": [dict(b) for b in self.barrels],
            "charges": [dict(c) for c in self.charges],
            "sites": [dict(s) for s in self.sites],
            "uranium_drops": [dict(c) for c in self.uranium_drops],     # (section 46)
            "next_drop_id": self.next_drop_id,
            "bridges": self._bridges_to_dict(),
            "bridge_memory": self._bridge_memory_to_dict(),
            "site_memory": self._site_memory_to_dict(),         # (section 46)
            "next_barrel_id": self.next_barrel_id,
            "next_mark_id": self.next_mark_id,
            "fires": [dict(f) for f in self.fires],
            "smokes": [dict(s) for s in self.smokes],
            "next_fire_id": self.next_fire_id,
            **self._weather_to_dict(),      # weather (section 27)
        }

    def _pending_path_ids(self) -> List[int]:
        """Path requests to save: the suspended search (if any) comes first."""
        out = list(self.path_queue)
        if self._active_search is not None and self._active_search[0] not in out:
            out.insert(0, self._active_search[0])
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "World":
        """Rebuild a world saved with :meth:`to_dict`."""
        game_map = GameMap.from_dict(d["map"])
        w = cls(d["seed"], d.get("map_size", game_map.width), d.get("human_faction", "coalition"),
                d.get("difficulty", "normal"), d.get("fog_of_war", True), _empty=True,
                _map=game_map, resources=d.get("resources", "mid"),
                map_type=d.get("map_type", getattr(game_map, "map_type", "mixed")))
        w.time = float(d["time"])
        w.tick = int(d["tick"])
        w.winner = d.get("winner")
        w.game_over = bool(d.get("game_over", w.winner is not None))
        w.next_id = int(d["next_id"])
        v, internal, gauss = d["rng"]
        w.rng.setstate((v, tuple(internal), gauss))
        w.players = [Player.from_dict(p) for p in d["players"]]
        w._sync_slots()
        w._sync_teams()
        # section 26: saves before the free-for-all have no per-player
        # difficulty / colour - the world's difficulty and the faction colours
        colors = data.assign_player_colors([p.faction for p in w.players])
        for p, pd in zip(w.players, d["players"]):
            if p.is_ai and pd.get("difficulty") not in DIFFICULTIES:
                p.difficulty = w.difficulty if w.difficulty in DIFFICULTIES else "normal"
            if _rgb(pd.get("color")) is None:
                p.color = colors[p.id] if 0 <= p.id < len(colors) else p.color
        for ed in d["entities"]:
            if ed["kind"] == "building":
                b = Building.from_dict(ed)
                w.entities[b.id] = b
                if b.plan:
                    w._plan_ids.add(b.id)
                else:
                    w._occupy(b)
                if b.role == "harbor" and b.rest_angle is None:     # (a save before section 96)
                    b.rest_angle = w.dock_rest_angle(b)
            else:
                u = Unit.from_dict(ed)
                w.entities[u.id] = u
        for e in w.entities.values():
            # saves from before the fix: a sea oil rig that never got its offshore field
            if (e.kind == "building" and e.defn.requires_oil_field and e.field_id is None):
                f = w.map.field_at(e.tx, e.ty) or w.map.offshore_at(e.tx, e.ty)
                e.field_id = f.id if f is not None else None
        w.projectiles = [Projectile.from_dict(p) for p in d.get("projectiles", [])]
        w.path_queue = [int(i) for i in d.get("path_queue", [])]
        w.under_attack_t = [float(t) for t in d.get("under_attack_t", [])][:len(w.players)]
        w.under_attack_t += [-1e9] * (len(w.players) - len(w.under_attack_t))
        w._help_t = {int(i): float(t) for i, t in d.get("help_t", [])}   # (old saves: none)
        w.depleted_fields = [int(i) for i in d.get("depleted_fields", [])]
        w.reveals = [dict(r) for r in d.get("reveals", [])]
        w.mines = [dict(m, rev={int(k): float(v) for k, v in m.get("rev", {}).items()})
                   for m in d.get("mines", [])]                      # (old saves: none)
        w._mine_id = int(d.get("mine_id", 1 + max((m["id"] for m in w.mines), default=0)))
        w.wrecks = [dict(q, seen=list(q["seen"]), no=list(q["no"]))
                    for q in d.get("wrecks", [])]                    # (old saves: none)
        w._wreck_id = int(d.get("wreck_id", 1))
        w.marks = [dict(m) for m in d.get("marks", [])]
        w.barrels = [dict(b) for b in d.get("barrels", [])]       # (old saves: none)
        w.charges = [dict(c) for c in d.get("charges", [])]       # (old saves: none)
        if "sites" in d:
            w.sites = [dict(s) for s in d["sites"]]
            if "uranium_drops" not in d:
                # a save from before the landmark sites (section 46)
                w.sites = [s for s in w.sites if s.get("landmark") is None]
                w._make_landmark_sites()
        else:
            w._make_sites()                                         # (old saves: fresh ruins)
        # old-world landmarks (section 46): crates, then the derived caches
        w.uranium_drops = [dict(c) for c in d.get("uranium_drops", [])]
        w.next_drop_id = int(d.get("next_drop_id", 1 + max((c["id"] for c in w.uranium_drops),
                                                             default=0)))
        w._index_landmarks()
        w._site_memory_from_dict(d)
        w._bridges_from_dict(d)                                     # (section 32)
        w.next_barrel_id = int(d.get("next_barrel_id", 1 + max((b["id"] for b in w.barrels),
                                                               default=0)))
        w.next_mark_id = int(d.get("next_mark_id", 1))
        for m in w.marks:
            if "id" not in m:
                # a save from before the artillery rework: ids, and the mark stays
                m["id"] = w.next_mark_id
                w.next_mark_id += 1
            m.setdefault("placed", float(m.get("until", w.time)) - 30.0)
            m["until"] = max(float(m.get("until", 0.0)),
                             float(m["placed"]) + data.MarkDef().duration)
        w.next_mark_id = max([w.next_mark_id] + [int(m["id"]) + 1 for m in w.marks])
        w.next_fire_id = int(d.get("next_fire_id", 1))
        w.smokes = [dict(s) for s in d.get("smokes", [])]
        for f in d.get("fires", []):
            f = dict(f)
            w.fires.append(f)
            w._mark_fire(f)
        for e in w.entities.values():
            r = getattr(e, "research", None) if e.kind == "building" else None
            if r and 0 <= e.owner < len(w.players):
                fac = w.players[e.owner].faction
                up = data.UPGRADES.get((fac, r.get("id")))
                if up is not None and not up.available:
                    # research the faction no longer has (section 14): refunded
                    e.research = None
                    w.players[e.owner].oil += float(r.get("cost", 0)) * data.RESEARCH_REFUND
        w._apply_all_upgrades()
        w._populated = bool(d.get("populated", bool(w.entities)))
        w._buckets_dirty = True
        w._weather_from_dict(d)             # weather (section 27; old saves: clear)
        return w
