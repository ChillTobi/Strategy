"""Static game data: factions, weapons, units and buildings.

Everything here is plain data. Look-ups:

    unit_def(faction, role)      -> UnitDef
    building_def(faction, role)  -> BuildingDef
    damage_multiplier(warhead, armor) -> float

Distances in this module are in TILES unless the field name ends in ``_px``;
the ``*_px`` properties convert using settings.TILE.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from .settings import TILE

# ---------------------------------------------------------------------------
# Factions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Faction:
    id: str
    name: str
    color: Tuple[int, int, int]        # team colour (unit trim, minimap dots)
    dark: Tuple[int, int, int]         # darker variant
    style: str                         # visual style key for the 3D models
    blurb: str


FACTIONS: Dict[str, Faction] = {
    "coalition": Faction(
        id="coalition", name="Iron Coalition",
        color=(70, 130, 215), dark=(30, 60, 115), style="military",
        blurb="Remnants of the old army. Disciplined, well armoured, "
              "slightly slower and more expensive."),
    "raiders": Faction(
        id="raiders", name="Rust Raiders",
        color=(215, 75, 45), dark=(110, 35, 20), style="scrap",
        blurb="Scavenger clans riding welded scrap. Cheap and fast, "
              "but thinner armour and cruder guns."),
}
FACTION_IDS = tuple(FACTIONS)


def other_faction(fid: str) -> str:
    return "raiders" if fid == "coalition" else "coalition"


# ---------------------------------------------------------------------------
# Damage model
# ---------------------------------------------------------------------------

ARMOR_TYPES = ("infantry", "light", "medium", "heavy", "building", "air")

# warhead -> armor -> damage multiplier
DAMAGE_TABLE: Dict[str, Dict[str, float]] = {
    #              inf   light  med   heavy  bldg  air
    "mg":         dict(infantry=1.00, light=0.60, medium=0.30, heavy=0.15, building=0.10, air=0.60),
    "autocannon": dict(infantry=0.80, light=0.90, medium=0.60, heavy=0.35, building=0.30, air=1.00),
    "cannon":     dict(infantry=0.40, light=0.90, medium=1.00, heavy=0.90, building=0.90, air=0.00),
    "rocket":     dict(infantry=0.30, light=1.00, medium=1.00, heavy=1.00, building=0.70, air=1.00),
    "flak":       dict(infantry=0.50, light=0.60, medium=0.40, heavy=0.20, building=0.20, air=1.50),
    # area weapons (salvo rockets, bombs): ground only, never hit aircraft
    "he":         dict(infantry=1.00, light=0.90, medium=0.80, heavy=0.60, building=0.80, air=0.00),
    "bomb":       dict(infantry=0.80, light=1.00, medium=1.00, heavy=1.00, building=1.00, air=0.00),
}


def damage_multiplier(warhead: str, armor: str) -> float:
    return DAMAGE_TABLE.get(warhead, {}).get(armor, 1.0)


# ---------------------------------------------------------------------------
# Weapons
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WeaponDef:
    id: str
    name: str
    damage: float
    range: float                 # tiles
    cooldown: float              # seconds between shots
    warhead: str                 # key of DAMAGE_TABLE
    projectile: str              # 'bullet' | 'shell' | 'rocket' | 'flak' | 'bomb'
    projectile_speed: float      # px / s (bombs: unused, they fall in BOMB_FALL_TIME)
    targets_ground: bool = True
    targets_air: bool = False
    splash: float = 0.0          # splash radius in px (0 = single target)
    burst: int = 1               # projectiles per shot (spread slightly)
    turret: bool = False         # True: weapon on a rotating turret
    arc: float = 0.0             # px apex of a ballistic arc (0: none; shells always arc)

    @property
    def range_px(self) -> float:
        return self.range * TILE


WEAPONS: Dict[str, WeaponDef] = {w.id: w for w in [
    WeaponDef("rifle", "Assault Rifle", 8, 4.5, 0.7, "mg", "bullet", 900),
    WeaponDef("rocket_launcher", "Rocket Launcher", 45, 6.0, 2.2, "rocket", "rocket", 320,
              targets_air=True),
    WeaponDef("buggy_mg", "Machine Gun", 9, 5.0, 0.25, "mg", "bullet", 950, turret=True),
    WeaponDef("truck_cannon", "Field Cannon", 55, 6.0, 2.0, "cannon", "shell", 420,
              splash=16, turret=True),
    WeaponDef("aa_cannon", "AA Cannon", 18, 7.0, 0.5, "flak", "flak", 650,
              targets_air=True, splash=12, turret=True),
    WeaponDef("heavy_cannon", "Heavy Cannon", 100, 6.5, 2.6, "cannon", "shell", 460,
              splash=20, turret=True),
    WeaponDef("rocket_pods", "Twin Rocket Pods", 34, 6.5, 1.8, "rocket", "rocket", 340,
              burst=2, turret=True),
    WeaponDef("heli_mg", "Chin Gun", 9, 5.0, 0.2, "mg", "bullet", 1000),
    WeaponDef("hq_machine_cannon", "Machine Cannon", 22, 8.0, 0.35, "autocannon", "bullet", 900,
              targets_air=True, turret=True),
    WeaponDef("tower_mg", "Tower Autocannon", 12, 7.0, 0.3, "autocannon", "bullet", 950,
              targets_air=True, turret=True),
    # -- content update: towers, rocket truck, heavy helicopter ------------
    WeaponDef("tower_cannon", "Tower Cannon", 85, 7.5, 2.2, "cannon", "shell", 480,
              splash=16, turret=True),
    WeaponDef("tower_flak", "Flak Battery", 24, 9.0, 0.6, "flak", "flak", 700,
              targets_ground=False, targets_air=True, splash=16, burst=2, turret=True),
    WeaponDef("guided_rocket", "Guided Rocket", 48, 8.0, 1.8, "rocket", "rocket", 300,
              targets_air=True, turret=True),
    # not auto-fired: used by the salvo ability (SalvoDef) and the bomb load (BombDef)
    WeaponDef("salvo_rocket", "Salvo Rocket", 75, 12.0, 0.0, "he", "rocket", 420,
              splash=28, arc=90.0),
    WeaponDef("heavy_bomb", "Heavy Bomb", 110, 0.0, 0.0, "bomb", "bomb", 0,
              splash=40),
]}


@dataclass(frozen=True)
class SalvoDef:
    """Rocket salvo ability (rocket truck): ``count`` rockets of ``weapon``
    fired ``interval`` s apart at a ground area, then ``reload`` s cooldown."""
    weapon: str = "salvo_rocket"   # WEAPONS key of one rocket
    count: int = 8
    interval: float = 0.15         # s between two rockets of the salvo
    range: float = 12.0            # tiles, max distance truck -> area centre
    scatter: float = 1.6           # tiles, radius the rockets scatter over
    reload: float = 28.0           # s cooldown, starts with the first rocket

    @property
    def range_px(self) -> float:
        return self.range * TILE

    @property
    def scatter_px(self) -> float:
        return self.scatter * TILE


@dataclass(frozen=True)
class BombDef:
    """Bomb load (heavy helicopter): ``count`` bombs of ``weapon`` dropped
    ``spacing`` tiles apart along the flight line, reloaded on a heliport pad."""
    weapon: str = "heavy_bomb"     # WEAPONS key of one bomb
    count: int = 6
    spacing: float = 0.75          # tiles between two drop points
    reload: float = 10.0           # s on the pad at full power

    @property
    def spacing_px(self) -> float:
        return self.spacing * TILE


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnitDef:
    role: str                    # faction independent role id
    faction: str
    name: str
    category: str                # 'infantry' | 'vehicle' | 'air'
    armor: str                   # one of ARMOR_TYPES
    hp: float
    speed: float                 # px / s
    turn_rate: float             # radians / s (body)
    sight: float                 # tiles
    cost: int                    # oil
    build_time: float            # seconds at full power
    produced_at: Tuple[str, ...] # building roles that can produce it
    prereqs: Tuple[str, ...] = ()  # extra building roles required
    weapons: Tuple[str, ...] = ()  # WEAPONS keys
    radius: float = 8.0          # collision / selection radius in px
    can_build: bool = False      # bulldozer
    can_harvest: bool = False    # harvester
    can_heal: bool = False       # medic
    heal_rate: float = 0.0       # hp / s
    heal_range: float = 0.0      # tiles
    cargo_capacity: int = 0      # harvester oil capacity
    flying: bool = False
    damage_mult: float = 1.0     # faction weapon quality (multiplies weapon damage)
    description: str = ""
    # -- content update -------------------------------------------------
    abilities: Tuple[str, ...] = ()  # 'salvo' | 'transport' | 'bomb' (sidebar buttons)
    salvo: Optional[SalvoDef] = None   # rocket salvo ability
    bomb_load: Optional[BombDef] = None  # bomb load (heavy helicopter)

    @property
    def sight_px(self) -> float:
        return self.sight * TILE

    @property
    def model(self) -> str:
        return f"{self.faction}_{self.role}"

    @property
    def is_infantry(self) -> bool:
        return self.category == "infantry"

    @property
    def can_transport(self) -> bool:
        """Can pick up and carry one ground vehicle (heavy helicopter)."""
        return "transport" in self.abilities

    @property
    def can_bomb(self) -> bool:
        return self.bomb_load is not None

    @property
    def can_salvo(self) -> bool:
        return self.salvo is not None

    @property
    def carryable(self) -> bool:
        """Can be lifted by a transport helicopter (ground vehicles only)."""
        return self.category == "vehicle"

    @property
    def repairable(self) -> bool:
        """Accepted by repair stations (vehicles and aircraft, not infantry)."""
        return self.category in ("vehicle", "air")


# Base (faction-neutral) stats. Faction modifiers are applied below.
_UNIT_BASE = {
    "bulldozer": dict(category="vehicle", armor="medium", hp=600, speed=55, turn_rate=3.0,
                      sight=6, cost=1000, build_time=15, produced_at=("main_building",),
                      radius=12, can_build=True,
                      description="Constructs buildings. Unarmed."),
    "harvester": dict(category="vehicle", armor="heavy", hp=900, speed=60, turn_rate=2.6,
                      sight=5, cost=1000, build_time=15,
                      produced_at=("main_building", "vehicle_factory"),
                      radius=14, can_harvest=True, cargo_capacity=500,
                      description="Collects oil from oil rigs and delivers it to a refinery."),
    "soldier": dict(category="infantry", armor="infantry", hp=60, speed=36, turn_rate=8.0,
                    sight=6, cost=100, build_time=5, produced_at=("barracks",),
                    weapons=("rifle",), radius=5,
                    description="Basic infantry with an assault rifle. Good vs infantry."),
    "rocket_soldier": dict(category="infantry", armor="infantry", hp=50, speed=32, turn_rate=8.0,
                           sight=6, cost=250, build_time=8, produced_at=("barracks",),
                           weapons=("rocket_launcher",), radius=5,
                           description="Anti-tank and anti-air rockets."),
    "medic": dict(category="infantry", armor="infantry", hp=45, speed=38, turn_rate=8.0,
                  sight=6, cost=150, build_time=7, produced_at=("barracks",),
                  radius=5, can_heal=True, heal_rate=10, heal_range=2.5,
                  description="Heals nearby infantry. Unarmed."),
    "buggy": dict(category="vehicle", armor="light", hp=180, speed=120, turn_rate=4.5,
                  sight=8, cost=400, build_time=9, produced_at=("vehicle_factory",),
                  weapons=("buggy_mg",), radius=9,
                  description="Fast light vehicle with a machine gun."),
    "cannon_truck": dict(category="vehicle", armor="medium", hp=420, speed=70, turn_rate=2.6,
                         sight=7, cost=700, build_time=14, produced_at=("vehicle_factory",),
                         weapons=("truck_cannon",), radius=12,
                         description="Medium armour, cannon. Good vs vehicles and buildings."),
    "aa_jeep": dict(category="vehicle", armor="light", hp=260, speed=95, turn_rate=3.8,
                    sight=8, cost=600, build_time=12, produced_at=("vehicle_factory",),
                    weapons=("aa_cannon",), radius=10,
                    description="AA cannon. Deadly vs aircraft, also hits ground units."),
    "heavy": dict(category="vehicle", armor="heavy", hp=800, speed=50, turn_rate=1.9,
                  sight=7, cost=1200, build_time=22, produced_at=("vehicle_factory",),
                  prereqs=("power_plant",), radius=14,
                  description="Heavy armoured vehicle."),
    "light_heli": dict(category="air", armor="air", hp=220, speed=170, turn_rate=4.0,
                       sight=12, cost=900, build_time=18, produced_at=("heliport",),
                       weapons=("heli_mg",), radius=14, flying=True,
                       description="Very fast recon helicopter with a machine gun. Weak armour."),
    # -- content update ------------------------------------------------------
    "rocket_truck": dict(category="vehicle", armor="medium", hp=320, speed=72, turn_rate=2.6,
                         sight=9, cost=1100, build_time=18, produced_at=("vehicle_factory",),
                         prereqs=("com_station",), weapons=("guided_rocket",), radius=12,
                         abilities=("salvo",), salvo=SalvoDef(),
                         description="Guided rockets vs ground and air. Salvo: 8 rockets "
                                     "on a ground area, long reload. Requires com station."),
    "heavy_heli": dict(category="air", armor="air", hp=650, speed=120, turn_rate=2.4,
                       sight=9, cost=1500, build_time=26, produced_at=("heliport",),
                       radius=18, flying=True, abilities=("transport", "bomb"),
                       bomb_load=BombDef(),
                       description="Heavy helicopter. Transport: carries one vehicle. "
                                   "Bomber: drops 6 bombs in a line, rearms at a heliport."),
}

UNIT_ROLES = tuple(_UNIT_BASE)

_UNIT_NAMES = {
    "coalition": dict(bulldozer="Dozer", harvester="Oil Harvester", soldier="Trooper",
                      rocket_soldier="Rocket Trooper", medic="Field Medic",
                      buggy="Scout Buggy", cannon_truck="Cannon Truck",
                      aa_jeep="Skyguard Jeep", heavy="Bastion Tank",
                      light_heli="Hawk Helicopter", rocket_truck="Longbow Rocket Truck",
                      heavy_heli="Atlas Heavy Copter"),
    "raiders": dict(bulldozer="Scrap Dozer", harvester="Guzzler", soldier="Raider",
                    rocket_soldier="Tube Gunner", medic="Patcher",
                    buggy="Dune Buggy", cannon_truck="Boomstick Truck",
                    aa_jeep="Flak Jeep", heavy="Scrap Crawler",
                    light_heli="Vulture Copter", rocket_truck="Screamer Truck",
                    heavy_heli="Scrap Condor"),
}

# faction-specific stat modifiers: (hp mult, speed mult, cost mult, damage mult).
# Tuned with equal-cost same-role fights: cheaper, faster raider units with
# thinner armour and cruder guns trade roughly evenly with the coalition's.
_FACTION_MODS = {
    "coalition": (1.00, 1.00, 1.00, 1.00),
    "raiders": (0.85, 1.12, 0.90, 0.92),
}
# the oil economy costs the same for both factions (no faction discount)
_FLAT_COST_UNITS = ("harvester",)
_FLAT_COST_BUILDINGS = ("oil_rig", "refinery")

# faction-unique heavy weapons
_HEAVY_WEAPONS = {"coalition": ("heavy_cannon",), "raiders": ("rocket_pods",)}
_HEAVY_DESC = {
    "coalition": "Heavy tank with a long-barrel cannon. Slow but very tough.",
    "raiders": "Tracked scrap fortress with twin rocket pods.",
}


def _round_cost(c: float) -> int:
    return int(round(c / 10.0)) * 10


def _build_units() -> Dict[Tuple[str, str], UnitDef]:
    out = {}
    for fid in FACTION_IDS:
        hp_m, sp_m, cost_m, dmg_m = _FACTION_MODS[fid]
        for role, base in _UNIT_BASE.items():
            kw = dict(base)
            kw["hp"] = round(kw["hp"] * hp_m)
            kw["speed"] = kw["speed"] * sp_m
            if role not in _FLAT_COST_UNITS:
                kw["cost"] = _round_cost(kw["cost"] * cost_m)
            kw["damage_mult"] = dmg_m
            if role == "heavy":
                kw["weapons"] = _HEAVY_WEAPONS[fid]
                kw["description"] = _HEAVY_DESC[fid]
            out[(fid, role)] = UnitDef(role=role, faction=fid, name=_UNIT_NAMES[fid][role], **kw)
    return out


UNITS: Dict[Tuple[str, str], UnitDef] = _build_units()


def unit_def(faction: str, role: str) -> UnitDef:
    return UNITS[(faction, role)]


# ---------------------------------------------------------------------------
# Buildings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BuildingDef:
    role: str
    faction: str
    name: str
    footprint: Tuple[int, int]     # (w, h) in tiles
    hp: float
    cost: int
    build_time: float              # seconds for ONE bulldozer
    power: int                     # +produced / -consumed
    sight: float                   # tiles
    prereqs: Tuple[str, ...] = ()  # building roles the owner must already have (completed)
    produces: Tuple[str, ...] = () # unit roles
    weapons: Tuple[str, ...] = ()
    buildable: bool = True         # can a bulldozer construct it?
    requires_oil_field: bool = False
    needs_power_to_fire: bool = False
    free_unit: Optional[str] = None  # unit role spawned once on completion
    pump_rate: float = 0.0         # oil rig: oil / s pumped from the field
    storage: int = 0               # oil rig: max stored oil
    armor: str = "building"
    description: str = ""
    # -- content update -------------------------------------------------
    provides_radar: bool = False   # completed + powered: the owner's minimap works
    repair_rate: float = 0.0       # hp / s restored to the unit on the pad (0: no repair)
    repair_cost: float = 0.0       # oil per repaired hp = unit cost / unit max hp * this
    repairs: Tuple[str, ...] = ()  # unit categories accepted on the pad
    pad_tiles: Tuple[Tuple[int, int], ...] = ()  # footprint tiles (dx, dy) ground units
                                   # can drive on (not blocked); the pad centre is their middle
    rearms_aircraft: bool = False  # heavy helicopters reload their bombs on it

    @property
    def sight_px(self) -> float:
        return self.sight * TILE

    @property
    def pad_offset(self) -> Tuple[float, float]:
        """Pad centre relative to the footprint's top-left corner (px).

        Buildings without ``pad_tiles`` use the footprint centre (heliport pad).
        """
        if not self.pad_tiles:
            return (self.footprint[0] * TILE / 2.0, self.footprint[1] * TILE / 2.0)
        xs = [t[0] for t in self.pad_tiles]
        ys = [t[1] for t in self.pad_tiles]
        return ((min(xs) + max(xs) + 1) * TILE / 2.0, (min(ys) + max(ys) + 1) * TILE / 2.0)

    @property
    def model(self) -> str:
        return f"{self.faction}_{self.role}"


_BUILDING_BASE = {
    "main_building": dict(footprint=(3, 3), hp=3000, cost=0, build_time=0, power=40, sight=9,
                          produces=("bulldozer", "harvester"),
                          weapons=("hq_machine_cannon",), buildable=False,
                          description="Heart of the base. Required for all construction. "
                                      "Machine cannon defends against ground and air."),
    "power_plant": dict(footprint=(2, 2), hp=700, cost=300, build_time=10, power=100, sight=5,
                        description="Generates energy for the base."),
    "refinery": dict(footprint=(3, 2), hp=1100, cost=1000, build_time=18, power=-30, sight=5,
                     free_unit="harvester",
                     description="Harvesters unload crude oil here. Comes with one harvester."),
    "oil_rig": dict(footprint=(2, 2), hp=600, cost=500, build_time=12, power=-10, sight=5,
                    requires_oil_field=True, pump_rate=20.0, storage=1500,
                    description="Must be placed on an oil field. Pumps oil for harvesters."),
    "barracks": dict(footprint=(2, 2), hp=800, cost=400, build_time=12, power=-20, sight=5,
                     produces=("soldier", "rocket_soldier", "medic"),
                     description="Trains infantry."),
    "light_tower": dict(footprint=(1, 1), hp=500, cost=350, build_time=8, power=-15, sight=11,
                        weapons=("tower_mg",), needs_power_to_fire=True,
                        description="Search-light tower: wide vision and an autocannon "
                                    "against ground and air. Needs power."),
    "vehicle_factory": dict(footprint=(3, 3), hp=1400, cost=1200, build_time=22, power=-40,
                            sight=5, prereqs=("barracks",),
                            produces=("buggy", "cannon_truck", "aa_jeep", "rocket_truck",
                                      "heavy", "harvester"),
                            description="Builds light and heavy armoured vehicles. "
                                        "Requires barracks."),
    "heliport": dict(footprint=(2, 2), hp=900, cost=1000, build_time=18, power=-30, sight=6,
                     prereqs=("barracks",), produces=("light_heli", "heavy_heli"),
                     rearms_aircraft=True,
                     description="Builds helicopters and reloads heavy helicopter bombs. "
                                 "Requires barracks."),
    # -- content update ------------------------------------------------------
    "com_station": dict(footprint=(2, 2), hp=900, cost=800, build_time=16, power=-40, sight=10,
                        prereqs=("barracks",), provides_radar=True,
                        description="Radar and communications: the minimap works while it "
                                    "has power. Unlocks the flak tower and the rocket truck. "
                                    "Requires barracks."),
    "repair_station": dict(footprint=(3, 3), hp=1000, cost=900, build_time=16, power=-30,
                           sight=5, prereqs=("vehicle_factory",), repair_rate=30.0,
                           repair_cost=0.25, repairs=("vehicle", "air"),
                           pad_tiles=((0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)),
                           description="Repairs vehicles and helicopters on its pad for a "
                                       "little oil. Requires vehicle factory."),
    "cannon_tower": dict(footprint=(1, 1), hp=900, cost=700, build_time=14, power=-25, sight=8,
                         prereqs=("vehicle_factory",), weapons=("tower_cannon",),
                         needs_power_to_fire=True,
                         description="Heavy cannon against ground targets, strong vs "
                                     "vehicles. Cannot hit aircraft. Needs power. "
                                     "Requires vehicle factory."),
    "flak_tower": dict(footprint=(1, 1), hp=600, cost=600, build_time=12, power=-20, sight=10,
                       prereqs=("com_station",), weapons=("tower_flak",),
                       needs_power_to_fire=True,
                       description="Long-range flak against aircraft only. Needs power. "
                                   "Requires com station."),
}

BUILDING_ROLES = tuple(_BUILDING_BASE)
# order in which the bulldozer build menu lists buildings
CONSTRUCTION_MENU = ("power_plant", "refinery", "oil_rig", "barracks", "light_tower",
                     "vehicle_factory", "heliport", "com_station", "repair_station",
                     "cannon_tower", "flak_tower")

_BUILDING_NAMES = {
    "coalition": dict(main_building="Command Center", power_plant="Power Plant",
                      refinery="Refinery", oil_rig="Oil Rig", barracks="Barracks",
                      light_tower="Light Tower", vehicle_factory="Vehicle Factory",
                      heliport="Heliport", com_station="Com Station",
                      repair_station="Repair Depot", cannon_tower="Cannon Tower",
                      flak_tower="Flak Tower"),
    "raiders": dict(main_building="Stronghold", power_plant="Scrap Generator",
                    refinery="Crude Refinery", oil_rig="Oil Derrick", barracks="Raider Camp",
                    light_tower="Lamp Tower", vehicle_factory="Chop Shop",
                    heliport="Rotor Pad", com_station="Junk Radio",
                    repair_station="Grease Pit", cannon_tower="Thumper Tower",
                    flak_tower="Sky Shredder"),
}

_BUILDING_MODS = {  # (hp mult, cost mult)
    "coalition": (1.00, 1.00),
    "raiders": (0.90, 0.90),
}


def _build_buildings() -> Dict[Tuple[str, str], BuildingDef]:
    out = {}
    for fid in FACTION_IDS:
        hp_m, cost_m = _BUILDING_MODS[fid]
        for role, base in _BUILDING_BASE.items():
            kw = dict(base)
            kw["hp"] = round(kw["hp"] * hp_m)
            if role not in _FLAT_COST_BUILDINGS:
                kw["cost"] = _round_cost(kw["cost"] * cost_m)
            out[(fid, role)] = BuildingDef(role=role, faction=fid,
                                           name=_BUILDING_NAMES[fid][role], **kw)
    return out


BUILDINGS: Dict[Tuple[str, str], BuildingDef] = _build_buildings()


def building_def(faction: str, role: str) -> BuildingDef:
    return BUILDINGS[(faction, role)]


# ---------------------------------------------------------------------------
# Economy / misc tuning
# ---------------------------------------------------------------------------

STARTING_OIL = 2500
OIL_FIELD_RESERVE = 30000        # oil per field before it runs dry (25 min for one rig)
HARVEST_LOAD_RATE = 100.0        # oil / s loaded at a rig
HARVEST_UNLOAD_RATE = 150.0      # oil / s unloaded at a refinery
LOW_POWER_PRODUCTION_FACTOR = 0.5  # production speed when consumption > production
MAX_QUEUE = 5                    # production queue length per building
HELI_ALTITUDE = 48               # px (world z) cruising altitude for aircraft

# -- content update tuning -------------------------------------------------
LOW_POWER_REPAIR_FACTOR = 0.5    # repair / bomb reload speed on low power
PAD_ALTITUDE = 14                # px: helicopter height while reloading / repairing on a pad
HOOK_ALTITUDE = 26               # px: heavy helicopter height while hooking / setting down
CARRY_HANG_Z = 50                # px a carried vehicle hangs below its helicopter (draw z)
CARRY_ALTITUDE = 62              # px: heavy helicopter height while carrying a vehicle
BOMB_FALL_TIME = 0.7             # s from release to impact
BOMB_LEAD_PX = 14.0              # bombs are released this far before their drop point

# AI economy bonus per difficulty (multiplies oil delivered to AI refineries)
AI_INCOME_MULT = {"easy": 0.75, "normal": 1.0, "hard": 1.3}
