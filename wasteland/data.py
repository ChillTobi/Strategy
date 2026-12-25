"""Static game data: factions, weapons, units and buildings.

Everything here is plain data. Look-ups:

    unit_def(faction, role)      -> UnitDef
    building_def(faction, role)  -> BuildingDef
    upgrade_def(faction, upgrade_id) -> UpgradeDef
    upgrades_at(faction, role)   -> list of UpgradeDef researched there
    damage_multiplier(warhead, armor) -> float

The factions are asymmetric since the faction update (ARCHITECTURE.md
section 11): every def exists for both factions (so look-ups never fail and
old saves load), but ``available`` says whether the faction can build /
train / research it.  ``unit_available`` / ``building_available`` /
``upgrade_available``, ``faction_units``, ``faction_buildings`` and
``construction_menu(faction)`` answer per faction; ``BuildingDef.produces``
and ``BuildingDef.researches`` already only list what the faction has.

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

#: player colours (free-for-all with up to 6 players and only two factions):
#: unit trim, minimap, labels.  The first two are the faction colours.
PLAYER_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (70, 130, 215),     # blue   (Iron Coalition)
    (215, 75, 45),      # red    (Rust Raiders)
    (70, 170, 80),      # green
    (225, 185, 45),     # gold
    (150, 90, 205),     # purple
    (50, 180, 190),     # cyan
)


def assign_player_colors(factions) -> List[Tuple[int, int, int]]:
    """Colour of each player (in pid order): the first player of each faction
    gets the faction colour, every further one the first palette colour no
    one has - the non-faction colours (green, gold, ...) first, so blue keeps
    meaning Coalition and red Raiders as long as possible, and a lone
    Coalition AI stays blue even when two Raiders come before it.  Player 0
    (the human) therefore always keeps its faction colour, and a 1v1 looks
    as before."""
    factions = list(factions)
    out: List[Optional[Tuple[int, int, int]]] = [None] * len(factions)
    for i, fid in enumerate(factions):
        col = tuple(FACTIONS[fid].color) if fid in FACTIONS else PLAYER_COLORS[0]
        if col not in out:
            out[i] = col
    fac_cols = {tuple(f.color) for f in FACTIONS.values()}
    order = [c for c in PLAYER_COLORS if c not in fac_cols] + \
        [c for c in PLAYER_COLORS if c in fac_cols]
    for i in range(len(out)):
        if out[i] is None:
            out[i] = next((c for c in order if c not in out), order[i % len(order)])
    return out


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
    # explosive autocannon shells (Raiders' light tank, section 116): good against everything
    # but heavy armour, ground only
    "shellcannon": dict(infantry=0.90, light=1.00, medium=0.75, heavy=0.40, building=0.70, air=0.00),
    "cannon":     dict(infantry=0.40, light=0.90, medium=1.00, heavy=0.90, building=0.90, air=0.00),
    "rocket":     dict(infantry=0.30, light=1.00, medium=1.00, heavy=1.00, building=0.70, air=1.00),
    "flak":       dict(infantry=0.50, light=0.60, medium=0.40, heavy=0.20, building=0.20, air=1.50),
    # area weapons (salvo rockets, bombs): ground only, never hit aircraft
    "he":         dict(infantry=1.00, light=0.90, medium=0.80, heavy=0.60, building=0.80, air=0.00),
    "bomb":       dict(infantry=0.80, light=1.00, medium=1.00, heavy=1.00, building=1.00, air=0.00),
    # feature update 3: precision rifle, deadly to infantry, useless vs armour
    "sniper":     dict(infantry=1.00, light=0.10, medium=0.05, heavy=0.03, building=0.15, air=0.00),
    # faction update: flame stream (Raiders' flamethrower), burning oil barrel
    # (catapult truck) and the Coalition's cruise missile
    "flame":      dict(infantry=1.00, light=0.45, medium=0.25, heavy=0.12, building=0.90, air=0.00),
    # mounted flame cannons (Raiders' Lamp Tower and Flame Tank, section 39): hotter than the
    # trooper's flamer against infantry and light vehicles, little against heavier armour
    "flamer":     dict(infantry=1.00, light=1.00, medium=0.35, heavy=0.12, building=0.55, air=0.00),
    "fire":       dict(infantry=1.00, light=0.90, medium=0.60, heavy=0.35, building=0.80, air=0.00),
    # Raiders' Fire Bomber (section 89): its barrels are made for units, not for buildings; the
    # machine cannons fire armour-piercing rounds
    "firebomb":   dict(infantry=1.00, light=0.90, medium=0.65, heavy=0.45, building=0.30, air=0.00),
    "ap":         dict(infantry=0.80, light=1.00, medium=1.00, heavy=0.90, building=0.25, air=0.00),
    "missile":    dict(infantry=1.00, light=1.00, medium=0.90, heavy=0.75, building=1.00, air=0.00),
    # artillery rework: the bulldozer's blade (buildings; light vehicles with
    # the Raiders' heavy armor) and an exploding oil harvester's fireball
    "ram":        dict(infantry=0.00, light=1.00, medium=0.00, heavy=0.00, building=1.00, air=0.00),
    # naval update 2: torpedoes and sea mines hurt ships (medium armour) and waterside buildings
    "torpedo":    dict(infantry=0.50, light=1.00, medium=1.00, heavy=1.00, building=0.90, air=0.00),
    "blast":      dict(infantry=1.00, light=1.00, medium=0.85, heavy=0.65, building=0.80, air=0.00),
    # Mortar Team grenade (section 75): hurts infantry, little against armour and buildings
    "mortar":     dict(infantry=1.00, light=0.60, medium=0.30, heavy=0.12, building=0.20, air=0.00),
}


def damage_multiplier(warhead: str, armor: str) -> float:
    return DAMAGE_TABLE.get(warhead, {}).get(armor, 1.0)


# ---------------------------------------------------------------------------
# Weapons
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FireDef:
    """A burning field left behind by a weapon impact or a burning oil rig.

    Everything on the ground inside ``radius`` tiles (own units too) takes
    ``FIRE_DPS[armor] * intensity`` damage per second for ``duration`` s;
    heavy armour is slowed (``FIRE_SLOW``).  The owner's ``napalm`` upgrade
    multiplies intensity and duration (``UpgradeDef.fire_*_mult``).
    """
    kind: str = "patch"             # "patch" (flamethrower) | "barrel" | "rig"
    radius: float = 0.75            # tiles
    duration: float = 2.5           # s
    intensity: float = 0.6          # x FIRE_DPS

    @property
    def radius_px(self) -> float:
        return self.radius * TILE


#: short burning patch where a flame stream hits
FLAME_PATCH = FireDef(kind="patch", radius=0.75, duration=2.5, intensity=0.6)
#: burning field of a catapult's oil barrel
BARREL_FIRE = FireDef(kind="barrel", radius=2.0, duration=8.0, intensity=1.0)
#: the gunship's incendiary cannon round: a short burning patch at every hit
INCENDIARY_PATCH = FireDef(kind="patch", radius=1.1, duration=3.0, intensity=0.6)
#: the Flame Tank's stream scorches the ground for only one second after it
TANK_FLAME_PATCH = FireDef(kind="patch", radius=0.9, duration=1.0, intensity=0.8)
#: a burning oil rig is a burning field for everything next to it
RIG_FIRE = FireDef(kind="rig", radius=2.0, duration=8.0, intensity=1.0)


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
    # -- faction update -------------------------------------------------------
    min_range: float = 0.0       # tiles: targets closer than this cannot be hit (lobbed)
    homing: bool = True          # False: flies to the target's position at launch (lobbed
                                 # barrel, cruise missile) and only does splash damage
    fire: Optional[FireDef] = None  # burning field left where it hits
    ignites: bool = False        # sets an enemy oil rig it hits on fire
    splash_falloff: float = 1.0  # splash factor = 1 - falloff * d / splash (1: down to 0)
    hit_chance: float = 1.0      # < 1: a homing shot flies wide this often (less precise)
    stream: float = 0.0          # s of CONSTANT fire per burst (0: single shots every ``cooldown``);
    stream_rest: float = 0.0     # s the weapon rests after a stream (flame cannons, section 39)
    indirect: bool = False       # lobbed over walls (artillery, rocket truck, catapult,
                                 # bombs, missiles); every other weapon is blocked by walls
    naval_only: bool = False     # torpedoes: only ships and buildings standing in the water
    surface_only: bool = False   # a submarine fires it only on the surface (deck rocket)
    boost: float = 0.0           # s the rocket first climbs straight up (vertical launch);
                                 # such a weapon needs no aiming of the hull
    #: fires only at a target an own sniper designates (the Longbow's extra rockets)
    designated_only: bool = False
    spares_infantry: bool = False  # never fired at soldiers (IFV rocket, section 102)
    #: px: every shot lands at a random point within this radius around the aim point
    #: (the Mortar Team's grenade: half a tile, independent of the distance; section 75)
    scatter: float = 0.0
    #: own magazine (``Unit.missiles``, ``UnitDef.missiles`` of them): it does not use the
    #: unit's ``ammo`` (the Hawk's heat-seeking missiles, section 89)
    own_stock: bool = False

    @property
    def range_px(self) -> float:
        return self.range * TILE

    @property
    def min_range_px(self) -> float:
        return self.min_range * TILE


#: Mortar Team (section 75): the grenade lands within half a tile of the aim point
MORTAR_SCATTER_PX = 0.5 * TILE

#: Hawk tank destroyer mode: rockets per sortie, and the bonus at designated targets
TD_AMMO = 10
TD_DESIGNATED_DAMAGE = 1.2
TD_DESIGNATED_RANGE = 1.5
#: the Longbow Rocket Tank's rocket at a sniper-designated target: +25 % damage
#: (the Hawk's tank-destroyer rockets keep TD_DESIGNATED_DAMAGE)
LONGBOW_DESIGNATED_DAMAGE = 1.25
# Advanced Artillery Shells (Coalition upgrade, section 35): "long" shells reach 1.5x as
# far (3x as far at a sniper mark), do 15 % less damage, no blast, scatter 40 % less at
# a mark; "blast" shells do 15 % more blast (splash) damage in a 10 % wider blast
SHELL_LONG_RANGE = 1.5
SHELL_LONG_DAMAGE = 0.85
SHELL_LONG_MARK_RANGE = 3.0
#: ships (Corvette) with long shells: only +50 % of the mark reach (Artillery: x3)
SHIP_LONG_MARK_RANGE = 1.5
SHELL_LONG_PRECISION = 0.6
SHELL_BLAST_SPLASH = 1.15
SHELL_BLAST_RADIUS = 1.10
# defence cannons (the cannon tower) are poor against infantry: 10 % less damage and
# 30 % of the shells land 1.5 - 2.5 tiles beside the target
TOWER_CANNON_INFANTRY_DAMAGE = 0.9
TOWER_CANNON_INFANTRY_MISS = 0.3
#: the Gunship's cannon (section 108): share of its shells at infantry that fly wide
GUNSHIP_CANNON_INFANTRY_MISS = 0.30

#: The Gunship's guns reach as far as a fortified Artillery (field cannon 6.0 x 2.1 = 12.6 tiles).
GUNSHIP_GUN_RANGE = 6.0 * 2.1

WEAPONS: Dict[str, WeaponDef] = {w.id: w for w in [
    WeaponDef("rifle", "Assault Rifle", 8, 4.5, 0.7, "mg", "bullet", 900),
    WeaponDef("rocket_launcher", "Rocket Launcher", 45, 6.0, 2.2, "rocket", "rocket", 320,
              targets_air=True),
    # Buggy, Patrol Jeep and Light/Lamp Tower guns hit ground targets only
    WeaponDef("buggy_mg", "Machine Gun", 9, 5.0, 0.25, "mg", "bullet", 950, turret=True),
    # Patrol Jeep (section 15): roof machine gun, a little heavier than the buggy's
    WeaponDef("jeep_mg", "Roof Machine Gun", 10, 5.0, 0.25, "mg", "bullet", 950, turret=True),
    # cannons fire unguided shells: aimed at the target's position at the shot,
    # a target that drives away is missed (only the blast can still reach it)
    WeaponDef("truck_cannon", "Field Cannon", 55, 6.0, 2.0, "cannon", "shell", 420,
              splash=26, turret=True, homing=False, splash_falloff=0.8, indirect=True),
    WeaponDef("aa_cannon", "AA Cannon", 18, 7.7, 0.5, "flak", "flak", 650,
              targets_air=True, splash=12, turret=True),
    WeaponDef("heavy_cannon", "Heavy Cannon", 100, 8.45, 2.6, "cannon", "shell", 690,
              turret=True, homing=False),
    WeaponDef("rocket_pods", "Twin Rocket Pods", 34, 8.45, 1.8, "rocket", "rocket", 340,
              burst=2, turret=True),
    # feature update 3: the Hawk's gun also hits aircraft (ammo: UnitDef.ammo)
    WeaponDef("heli_mg", "Chin Gun", 9, 7.15, 0.2, "mg", "bullet", 1000, targets_air=True),
    # the Hawk's auto cannon (section 102): 10 % more damage than the chin gun
    WeaponDef("hawk_cannon", "Auto Cannon", 9.9, 6.5, 0.2, "autocannon", "bullet", 1000,
              targets_air=True),
    # the Hawk's heat-seeking missiles (section 89): aircraft only, 4 of them beside the chin
    # gun; they find their target by themselves - a designation gives them nothing
    WeaponDef("aa_missile", "Heat-Seeking Missile", 90, 9.0, 1.6, "rocket", "rocket", 420,
              targets_ground=False, targets_air=True, own_stock=True),
    # Fire Bomber (section 89): fired only in a gun run along a line, two barrels at a time
    WeaponDef("bomber_cannon", "Machine Cannons", 60, 8.0, 0.08, "ap", "bullet", 1000,
              splash=18, homing=False, splash_falloff=0.5),
    # ... and its burning barrels (BomberDef): like the Barrel Slinger's, but dropped
    WeaponDef("bomber_barrel", "Fire Barrel", 80, 0.0, 0.0, "firebomb", "barrel", 0,
              splash=48, homing=False, fire=BARREL_FIRE, ignites=True, indirect=True),
    # Gunship (section 71): side-mounted cannon and gatling, ground and ships only
    WeaponDef("gunship_cannon", "Incendiary Cannon", 69, GUNSHIP_GUN_RANGE, 1.8, "cannon", "shell", 520,
              splash=26, turret=True, homing=False, splash_falloff=0.8,
              fire=INCENDIARY_PATCH, ignites=True),
    WeaponDef("gunship_gatling", "Gatling", 8, GUNSHIP_GUN_RANGE, 0.14, "autocannon", "bullet", 1000,
              turret=True),
    WeaponDef("hq_machine_cannon", "Machine Cannon", 22, 10.125, 0.35, "autocannon", "bullet", 900,
              targets_air=True, turret=True),
    # balance pass: the IFV's own cannon - the main building's warhead, but
    # lighter (12 instead of 22) and short-ranged (6.5 tiles instead of
    # 10.125: the main building's gun alone keeps its long range)
    WeaponDef("ifv_cannon", "IFV Cannon", 12, 6.5, 0.35, "autocannon", "bullet", 900,
              targets_air=False, turret=True),       # aircraft: the rocket only (section 102)
    # Raiders' light tank (section 116): a real gun with explosive shells, reach of the IFV's
    WeaponDef("shell_cannon", "Explosive Autocannon", 26, 6.5, 0.7, "shellcannon", "shell", 700,
              splash=24, turret=True, homing=False),
    # the Speed Boat's version of it (section 101): 10 % more damage and range
    WeaponDef("boat_cannon", "Boat Cannon", 13.2, 7.15, 0.35, "autocannon", "bullet", 900,
              targets_air=True, turret=True),
    # IFV: rocket against aircraft, vehicles, ships and buildings (not soldiers), reloads
    # in 4 s; shorter range and a fifth of the rockets fly wide
    WeaponDef("ifv_rocket", "IFV Rocket", 60, 5.5, 4.0, "rocket", "rocket", 320,
              targets_air=True, turret=True, hit_chance=0.8, spares_infantry=True),
    WeaponDef("tower_mg", "Tower Autocannon", 12, 7.0, 0.3, "autocannon", "bullet", 950,
              turret=True, targets_air=False),
    # old military base (section 46): the base's own mounted gun (no turret model)
    WeaponDef("base_mg", "Mounted Autocannon", 12, 7.0, 0.3, "autocannon", "bullet", 950),
    # Raiders' Lamp Tower (section 39): a flame cannon instead of the autocannon. Shorter range,
    # hotter against infantry and light vehicles, a constant 2 s stream then a short rest
    WeaponDef("tower_flame", "Lamp Flamer", 16, 4.5, 0.3, "flamer", "flame", 360,
              turret=True, fire=FLAME_PATCH, ignites=True, stream=2.0, stream_rest=1.0),
    # Raiders' Flame Tank (section 39): medium range, a constant 3 s stream; the ground
    # burns for just 1 s afterwards (Napalm stretches both)
    WeaponDef("tank_flame", "Flame Cannon", 16, 4.0, 0.25, "flamer", "flame", 360,
              turret=True, fire=TANK_FLAME_PATCH, ignites=True, stream=3.0, stream_rest=4.0),
    # -- content update: towers, rocket truck, heavy helicopter ------------
    WeaponDef("harbor_cannon", "Harbor Cannon", 70, 10.5, 2.0, "cannon", "shell", 500,
              splash=24.0, turret=True),
    # naval update 2 (section 51): the Corvette's auto cannon fires 3-round bursts; the
    # U-Boat's torpedo homes in on ships and waterside buildings only
    WeaponDef("corvette_cannon", "Ship Cannon", 60, 7.5, 2.2, "cannon", "shell", 440,
              splash=22, turret=True, homing=False, splash_falloff=0.8, indirect=True),
    WeaponDef("torpedo", "Torpedo", 150, 8.0, 5.0, "torpedo", "torpedo", 150,
              splash=20.0, naval_only=True),
    # the U-Boat's deck rocket (section 82): fired on the surface only, straight up out of
    # its tube, then it homes in on a ground or an air target; the reach of a fortified
    # Artillery (6.0 x 1.4 x 1.5 = 12.6 tiles, as the Gunship's guns)
    WeaponDef("sub_rocket", "Deck Rocket", 90, 12.6, 5.0, "rocket", "rocket", 330,
              targets_air=True, splash=18.0, indirect=True, surface_only=True, boost=0.6),
    WeaponDef("tower_cannon", "Tower Cannon", 85, 9.4, 2.2, "cannon", "shell", 480,
              splash=16, turret=True, homing=False),
    WeaponDef("tower_flak", "Flak Battery", 24, 9.0, 0.6, "flak", "flak", 700,
              targets_ground=False, targets_air=True, splash=16, burst=2, turret=True),
    # transport boat (section 52): a deck flak gun, air targets only (no ship carries it
    # since naval update 3, section 69; kept for old references)
    WeaponDef("boat_flak", "Deck Flak", 20, 8.0, 0.55, "flak", "flak", 680,
              targets_ground=False, targets_air=True, splash=14, turret=True),
    # Hawk / Vulture tank destroyer mode (needs the heliport upgrade): ground only,
    # 10 of them per sortie; at a sniper-designated target +20 % damage, +50 % range
    WeaponDef("td_rocket", "Tank Rocket", 70, 7.5, 1.4, "rocket", "rocket", 380,
              targets_air=False),
    WeaponDef("guided_rocket", "Guided Rocket", 48, 8.0, 1.8, "rocket", "rocket", 300,
              targets_air=True, turret=True, indirect=True),
    # Coalition Rocket Tank (replaces the rocket truck): ONE big rocket, slow to
    # reload.  Mobile it hits ground targets (a sniper-designated one from
    # 1.5x as far, +25 % damage) and bombards sniper marks; fortified it swaps
    # to the air-only twin and reaches 1.5x as far (15 tiles).
    WeaponDef("tank_rocket", "Heavy Rocket", 130, 10.0, 4.5, "rocket", "rocket", 340,
              targets_air=False, turret=True, splash=22, indirect=True),
    WeaponDef("tank_rocket_aa", "AA Rocket", 130, 10.0, 3.2, "rocket", "rocket", 380,
              targets_ground=False, targets_air=True, turret=True, indirect=True),
    # the same rocket at a sniper-DESIGNATED target of the other layer: mobile it also hits a
    # designated aircraft, fortified it also hits a designated ground unit
    WeaponDef("tank_rocket_dz_air", "Designated Rocket", 130, 10.0, 4.5, "rocket", "rocket", 340,
              targets_ground=False, targets_air=True, turret=True, indirect=True,
              designated_only=True),
    WeaponDef("tank_rocket_dz_ground", "Designated Rocket", 130, 10.0, 4.5, "rocket", "rocket",
              340, targets_ground=True, targets_air=False, turret=True, splash=22,
              indirect=True, designated_only=True),
    # Mortar Team (section 75): a lobbed grenade (passes over walls, 3-tile dead zone), unguided
    # and not precise: it lands up to half a tile (16 px) from the aim point, at any distance
    WeaponDef("mortar_grenade", "Mortar Grenade", 45, 9.5, 4.0, "mortar", "shell", 260,
              splash=42, homing=False, splash_falloff=0.6, min_range=3.0, indirect=True,
              scatter=MORTAR_SCATTER_PX),
    # not auto-fired: used by the salvo ability (SalvoDef) and the bomb load (BombDef)
    WeaponDef("salvo_rocket", "Salvo Rocket", 75, 12.0, 0.0, "he", "rocket", 420,
              splash=28, arc=90.0, indirect=True),
    WeaponDef("heavy_bomb", "Heavy Bomb", 110, 0.0, 0.0, "bomb", "bomb", 0,
              splash=40, indirect=True),
    # -- feature update 3 ------------------------------------------------------
    # sniper: 3x the soldier's range (13.5 tiles since the artillery rework:
    # 9 x 1.5), one-shots (nearly) any infantry, slow
    WeaponDef("sniper_rifle", "Sniper Rifle", 70, 13.5, 3.0, "sniper", "bullet", 1400),
    # medic / engineer: 40 % of the soldier's rifle (damage per shot and per second)
    WeaponDef("sidearm", "Sidearm", 3.2, 4.0, 0.7, "mg", "bullet", 900),
    # Sand Mutant: the soldier's rifle with double damage and +10 % range
    WeaponDef("mutant_rifle", "Mutant Rifle", 16, 4.95, 0.7, "mg", "bullet", 900),
    # -- faction update ---------------------------------------------------------
    # Raiders: short flame stream (40 dps vs infantry / buildings), small fires
    WeaponDef("flamethrower", "Flamethrower", 12, 2.5, 0.3, "flame", "flame", 360,
              fire=FLAME_PATCH, ignites=True),
    # Raiders: lobbed burning barrel - long range with a minimum range, slow
    # reload, area damage and a burning field (ground only, not homing)
    WeaponDef("fire_barrel", "Burning Oil Barrel", 70, 12.1, 5.5, "fire", "barrel", 240,
              splash=48, turret=True, arc=110.0, min_range=3.0, homing=False,
              fire=BARREL_FIRE, ignites=True, indirect=True),
    # Coalition: cruise missile (not auto-fired: MissileDef); 1300 at the
    # centre destroys a power plant / heliport / repair station, not the main
    # building; cannot be intercepted (projectile kind "missile")
    WeaponDef("cruise_missile", "Cruise Missile", 1300, 0.0, 0.0, "missile", "missile", 1100,
              splash=80, arc=160.0, homing=False, splash_falloff=0.6, indirect=True),
]}


@dataclass(frozen=True)
class SalvoDef:
    """Rocket salvo ability (rocket truck): ``count`` rockets of ``weapon``
    fired ``interval`` s apart at a ground area, then ``reload`` s cooldown."""
    weapon: str = "salvo_rocket"   # WEAPONS key of one rocket
    count: int = 8
    interval: float = 0.15         # s between two rockets of the salvo
    range: float = 15.6            # tiles, max distance truck -> area centre (12.0 + 30 %)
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


# -- feature update 3: ability parameters (ARCHITECTURE.md section 10) --------

@dataclass(frozen=True)
class FortifyDef:
    """Fortified (deployed) mode of the artillery (cannon truck) and the heavy tank.

    Switching takes ``deploy_time`` s each way; while fortified or switching
    the unit cannot move.  Fortified: weapon range x ``range_mult``, damage
    from ``resist_warheads`` x ``resist_mult``.  ``min_range`` > 0: while
    fortified the unit cannot hit ground targets closer than that (a dead
    zone around it).  ``mark_range_mult`` > 0 (artillery): a fortified unit
    may bombard an own sniper mark whose centre is between ``min_range`` and
    that multiple of its NORMAL weapon range (``World.cmd_fire_at_mark``);
    each shell lands at a random point of the mark (extra scatter at long
    range: ``mark_scatter`` x the mark radius at the outer ring) with a splash
    of ``mark_splash`` px.
    """
    deploy_time: float = 3.0
    range_mult: float = 1.5         # weapon range while fortified (artillery: 2.1)
    resist_warheads: Tuple[str, ...] = ("mg", "autocannon", "sniper")   # bullets
    resist_mult: float = 0.5
    mark_range_mult: float = 0.0
    # -- artillery rework (ARCHITECTURE.md section 13) --------------------------
    min_range: float = 0.0          # tiles: fortified dead zone (ground targets)
    mark_splash: float = 32.0       # px splash of a shell fired at a mark
    mark_scatter: float = 0.35      # extra scatter (x mark radius) at the outer ring
    # -- balance tweaks (ARCHITECTURE.md section 14) -----------------------------
    #: every scatter radius of a shell fired at a mark is multiplied by this
    #: (0.75: 25 % more precise)
    mark_precision: float = 1.0
    #: the INNER mark ring is computed as for an outer ring of this multiple
    #: of the normal range and unscaled scatter (0: ``mark_range_mult`` and
    #: ``mark_precision``).  Keeps the inner ring where it was before the
    #: longer reach / the more precise shells: it only gets safer.
    mark_inner_ref: float = 0.0
    # -- rocket tank / shells (ARCHITECTURE.md section 35) ------------------------
    #: weapons used while FORTIFIED instead of the normal ones (Rocket Tank: air only)
    fortified_weapons: Tuple[str, ...] = ()
    #: "fortified": marks are bombarded from the fortified mode (artillery);
    #: "mobile": while NOT fortified (Rocket Tank)
    mark_when: str = "fortified"

    @property
    def min_range_px(self) -> float:
        return self.min_range * TILE


@dataclass(frozen=True)
class StealthDef:
    """Sniper camouflage: hidden from enemies while standing still.

    Moving up to ``free_move`` tiles away from the point where it last stood
    still keeps it hidden; moving further, or ANY movement while an enemy
    unit / building is within ``detect_range`` tiles, reveals it while it
    moves and ``move_reveal`` s after.  Each shot reveals it ``shot_reveal`` s.
    """
    free_move: float = 1.5          # tiles
    detect_range: float = 3.0       # tiles
    move_reveal: float = 2.0        # s
    shot_reveal: float = 2.0        # s
    #: a shot only gives the unit away when the previous one was fired less
    #: than ``shot_gap`` s before (a sniper that waits 5 s between shots stays hidden)
    shot_gap: float = 0.0           # s (0: every shot reveals)
    #: armed enemy buildings (defence systems) this close (tiles) see it even
    #: while it stands still (0: none)
    defense_detect: float = 0.0

    @property
    def free_move_px(self) -> float:
        return self.free_move * TILE

    @property
    def detect_range_px(self) -> float:
        return self.detect_range * TILE

    @property
    def defense_detect_px(self) -> float:
        return self.defense_detect * TILE


@dataclass(frozen=True)
class MuzzleFlashDef:
    """Counter-play against long-range fire (fortified artillery, snipers):
    a hit from a unit at least ``min_range`` tiles away that the victim's
    owner cannot see gives that player a glimpse of the shooter - a fog
    reveal of ``radius`` tiles around it for ``duration`` s (``World.reveals``
    entries of kind ``"flash"``).  It shows only what is not camouflaged: a
    sniper is seen during its own ``StealthDef.shot_reveal``.  The AI sends
    hunters to such glimpses (``AIController._manage_counterfire``)."""
    min_range: float = 7.0          # tiles
    radius: float = 1.0             # tiles
    duration: float = 3.0           # s

    @property
    def radius_px(self) -> float:
        return self.radius * TILE

    @property
    def min_range_px(self) -> float:
        return self.min_range * TILE


MUZZLE_FLASH = MuzzleFlashDef()


#: ``MarkDef.duration`` of a mark that stays until it is replaced or
#: cleared or its sniper dies (the artillery rework: marks never expire)
MARK_PERMANENT = 1.0e9


@dataclass(frozen=True)
class MarkDef:
    """Sniper artillery mark: a ground circle fortified artillery of the
    owner can bombard (``World.cmd_fire_at_mark``) from between its minimum
    range and ``FortifyDef.mark_range_mult`` x its range.  Placed within the
    sniper's sight; one mark per sniper.  Since the artillery rework a mark
    STAYS until the sniper places a new one, it is cleared
    (``World.cmd_clear_mark``) or the sniper dies; ``duration`` is
    ``MARK_PERMANENT`` (the mark dicts keep an ``until`` far in the future
    so that ``until - duration`` is the time it was placed)."""
    radius: float = 2.5             # tiles
    duration: float = MARK_PERMANENT  # s (no expiry)

    @property
    def radius_px(self) -> float:
        return self.radius * TILE


@dataclass(frozen=True)
class SabotageDef:
    """Engineer sabotage: stand next to an enemy building for ``plant_time`` s,
    then it is destroyed; ``resistant`` roles instead lose ``resistant_damage``
    of their max hp (the main building)."""
    plant_time: float = 5.0
    reach: float = 1.05             # tiles from the footprint edge (like a bulldozer)
    resistant: Tuple[str, ...] = ("main_building",)
    resistant_damage: float = 0.4   # fraction of max hp
    #: > 0: a timed charge - after ``plant_time`` s the planter may leave and
    #: the building goes off ``fuse`` s later (the Sand Mutant)
    fuse: float = 0.0
    #: how long the planter is uncovered after the blast (s), and when it is dug in
    blast_reveal: float = 5.0
    blast_reveal_dug: float = 2.0

    @property
    def reach_px(self) -> float:
        return self.reach * TILE


@dataclass(frozen=True)
class DigDef:
    """Sand Mutant: dig into the ground.  Dug in, it crawls at ``speed_mult``
    of its speed, never gives itself away by moving and regenerates
    ``regen`` hp/s while it stands still.  Only on sand / dirt."""
    dig_time: float = 1.5           # s to dig in / climb out
    speed_mult: float = 0.132
    regen: float = 6.0              # hp/s (dug in and not moving)


@dataclass(frozen=True)
class KnifeDef:
    """Sand Mutant knife rush: kills up to ``count`` enemy infantry within
    ``radius`` tiles in a row, very fast; then ``cooldown`` s to recharge."""
    count: int = 5
    radius: float = 7.0             # tiles
    cooldown: float = 30.0          # s
    speed_mult: float = 5.0         # run speed during the rush
    reveal: float = 3.0             # s uncovered afterwards


@dataclass(frozen=True)
class RemoteChargeDef:
    """Sand Mutant remote charge on a vehicle (any owner, one at a time),
    detonated by hand while the mutant is within ``range`` tiles (a sniper shot)."""
    range: float = 13.5             # tiles (= the sniper rifle)
    damage: float = 450.0
    splash: float = 1.2             # tiles
    reach: float = 1.2              # tiles: it must be this close to place it
    plant_time: float = 1.0

    @property
    def range_px(self) -> float:
        return self.range * TILE

    @property
    def reach_px(self) -> float:
        return self.reach * TILE


@dataclass(frozen=True)
class TrophyDef:
    """Active protection (upgrade ``trophy_system``): shoots down ONE incoming
    projectile of ``kinds`` aimed at the unit or passing within ``range``
    tiles, then reloads for ``reload`` s.  Only while fortified when
    ``needs_fortified``."""
    range: float = 1.5              # tiles
    reload: float = 3.0             # s
    kinds: Tuple[str, ...] = ("rocket",)   # Projectile.kind values it can hit
    needs_fortified: bool = True

    @property
    def range_px(self) -> float:
        return self.range * TILE


@dataclass(frozen=True)
class ScannerDef:
    """Recon drop (upgrade ``recon_drop``): the helicopter carries ``count``
    scanner box(es) of unit role ``role`` (a static ground object whose
    ``sight`` reveals the fog, expiring after its ``lifetime``); reloaded by
    landing on a heliport."""
    role: str = "recon_scanner"
    count: int = 1


@dataclass(frozen=True)
class BomberDef:
    """The attack runs of the Raiders' Fire Bomber (section 89): it flies along a line and
    either drops its ``barrels`` or empties its two machine cannons along it."""
    barrel: str = "bomber_barrel"   # WEAPONS key
    barrels: int = 8                # one load
    spacing: float = 1.1            # tiles between two barrels
    gun: str = "bomber_cannon"      # WEAPONS key
    gun_line: float = 10.0          # tiles strafed by one magazine (``UnitDef.ammo`` rounds)
    gun_lead: float = 4.0           # tiles ahead of the plane the rounds strike
    gun_gap: float = 7.0            # px: the two guns' tracks lie this far off the line
    line_up: float = 8.0            # tiles it flies straight before the line
    lane: float = 2.0               # tiles between the lines of several bombers

    def length_px(self, kind: str) -> float:
        """Length (px) of the attack line of a ``"guns"`` / ``"barrels"`` run."""
        return (self.gun_line if kind == "guns" else (self.barrels - 1) * self.spacing) * TILE


@dataclass(frozen=True)
class GunshipDef:
    """Gunship (Raiders, section 71): a heavy aircraft that circles a point, shooting every
    ground unit and ship in reach.  It burns ``fuel`` s of flight, then must land on its
    airfield, which refuels and reloads it for ``refuel_cost`` oil.  ``flares`` charges
    decoy incoming rockets; each reloads in ``flare_reload`` s."""
    fuel: float = 144.0             # s of flight
    refuel_cost: int = 800          # oil per landing refuel
    refuel_time: float = 8.0        # s on the apron
    repair_rate: float = 30.0       # hp / s repaired on the apron (like the repair station)
    repair_cost: float = 0.25       # oil for a full repair, as a fraction of the price
    orbit_radius: float = 12.0      # tiles (just inside the gun range: the centre is always in reach)
    taxi_time: float = 3.0          # s: apron -> runway
    roll_time: float = 3.0          # s: runway -> lift-off (and the landing roll)
    flares: int = 2                 # charges (with the Flare Launcher upgrade, section 100)
    flare_reload: float = 20.0      # s per charge
    flare_range: float = 5.0        # tiles: a rocket this close is decoyed
    bingo: float = 0.15             # share of the fuel left at which it turns back ...
    home_reserve: float = 6.0       # ... or earlier: the flight time home plus this (s)
    bay: int = 3                    # neighbouring apron spots it takes when parked

    @property
    def orbit_px(self) -> float:
        return self.orbit_radius * TILE

    @property
    def flare_px(self) -> float:
        return self.flare_range * TILE


# Airfield geometry (px relative to the footprint's top-left; the footprint is 5 x 4 tiles):
# the runway runs west -> east along the second tile row, the apron (parking slots) below it
AIRFIELD_FOOTPRINT = (5, 4)
AIRFIELD_RUNWAY_Y = 1.0         # tiles from the top: the runway centre line
AIRFIELD_RUNWAY_X0 = 0.6        # tiles from the left: where the take-off roll starts / the landing ends
AIRFIELD_RUNWAY_X1 = 4.4        # tiles from the left: the end of the runway (lift-off)
AIRFIELD_APRON_Y = 2.8          # tiles from the top: the parking row
#: the five parking spots on the apron (tiles from the left): a helicopter that lands to
#: reload takes one, a Fire Bomber one, a gunship three - helicopters block the planes' bays
AIRFIELD_SPOTS = (0.65, 1.575, 2.5, 3.425, 4.35)
#: tiles up / down a Fire Bomber stands off the parking row on each spot (staggered wings)
AIRFIELD_STAGGER = (-0.3, 0.3, -0.3, 0.3, -0.3)
AIRFIELD_HELI_SPOTS = 5         # helicopters that can sit on the apron at once


@dataclass(frozen=True)
class DetectorDef:
    """Main building ability: every hidden unit within ``radius`` tiles (75% of a
    sniper shot) is uncovered for ``duration`` s, then ``cooldown`` s to recharge."""
    radius: float = 10.125          # tiles
    duration: float = 10.0          # s
    cooldown: float = 150.0         # s

    @property
    def radius_px(self) -> float:
        return self.radius * TILE


@dataclass(frozen=True)
class ReconDef:
    """Com station ability: reveal a circle of ``radius`` tiles anywhere on
    the map for ``duration`` s, then ``cooldown`` s until the next use."""
    radius: float = 6.0             # tiles
    duration: float = 10.0          # s
    cooldown: float = 120.0         # s

    @property
    def radius_px(self) -> float:
        return self.radius * TILE


@dataclass(frozen=True)
class RamDef:
    """Bulldozer blade (artillery rework, I2): the bulldozer drives up to an
    ordered target and rams it, ``dps`` damage per second (x the warhead
    table) while within ``reach`` tiles.  Buildings only (walls and sites
    too); light vehicles as well once the ``unlock`` ability is researched
    (the Raiders' heavy armor).  Never used for automatic attacks."""
    dps: float = 25.0
    reach: float = 1.05             # tiles from the footprint / vehicle edge
    warhead: str = "ram"
    unlock: str = "ram_light"       # upgrade unlock: also light vehicles
    event_every: float = 0.5        # s between two blade "impact" events (sound / sparks)

    @property
    def reach_px(self) -> float:
        return self.reach * TILE


@dataclass(frozen=True)
class BlastDef:
    """A harvester destroyed with oil on board explodes (artillery rework,
    I1): ``damage`` at the centre with linear falloff to 0 at ``radius``
    tiles, both scaled by the load (cargo / capacity), hitting every ground
    unit and building (own too), plus a burning field ``fire`` (its radius
    scaled by the load as well, at least ``min_fire`` tiles).

    Another harvester with oil on board caught in the fireball has its tanks
    ruptured: it takes an extra ``chain`` x falloff x its own load x its max
    hp, so a loaded harvester right beside the blast explodes too (a chain
    reaction), one further out or nearly empty is only damaged."""
    radius: float = 2.5             # tiles at a full load
    damage: float = 250.0           # at the centre, full load
    warhead: str = "blast"
    min_radius: float = 1.0         # tiles: smallest blast of a nearly empty one
    fire: Optional[FireDef] = None
    min_fire: float = 0.75          # tiles
    chain: float = 2.2              # tank rupture of loaded harvesters (see above)

    @property
    def radius_px(self) -> float:
        return self.radius * TILE


#: burning oil left by an exploding harvester (a short burning field)
BLAST_FIRE = FireDef(kind="blast", radius=1.75, duration=5.0, intensity=1.0)
#: the fireball of a loaded harvester
HARVESTER_BLAST = BlastDef(fire=BLAST_FIRE)
#: bulldozer tanker mode (section 23): small tank, small fireball
TANKER_CAPACITY = 100
TANKER_FULL_SLOWDOWN = 0.20        # the oil tanker ship: speed lost when loaded to capacity
WATER_TOWER_EXTRA = 300            # a cannon tower built in the water costs this much more (section 69)
TANKER_FIELD_SHARE = 0.10          # of a field's capacity a tanker may take
TANKER_BLAST = BlastDef(radius=1.8, damage=140.0, min_radius=0.7, fire=BLAST_FIRE, chain=1.5)
#: oil reservoir (section 23): a full one bursts like this (scaled by its fill)
RESERVOIR_BLAST = BlastDef(radius=3.2, damage=420.0, min_radius=1.0, fire=BLAST_FIRE,
                           chain=1.2)


@dataclass(frozen=True)
class MortarJeepDef:
    """Patrol Jeep turned MORTAR JEEP (section 75): a Mortar Team on board (it takes both
    seats) and a finished ``building`` (the Repair Depot) of the owner: the jeep fires
    ``weapon`` instead of its machine gun, with no fortification, while it stands still."""
    crew_role: str = "mortar_team"
    building: str = "repair_station"
    weapon: str = "mortar_grenade"
    name: str = "Mortar Jeep"


@dataclass(frozen=True)
class OutpostDef:
    """Patrol Jeep turned RECON OUTPOST (section 34): with ``crew`` snipers on
    board and the owner's ``upgrade`` (Recon Drop) researched it
    * uncovers every hidden enemy unit within ``detect_radius`` tiles (also
      while driving),
    * takes ``extra_slots`` more infantry on board,
    * can FORTIFY (``deploy_time`` s each way, it cannot move then): a
      fortified outpost is hidden, marks targets for the artillery up to
      ``mark_range`` tiles away, shows unseen enemies within ``blip_radius``
      tiles as markers (also in the fog), fires its machine gun / lets the
      extra infantry shoot out of it (FIRE ON SIGHT) and is only found by an
      enemy within ``reveal_range`` tiles."""
    crew: int = 2
    crew_role: str = "sniper"
    upgrade: str = "recon_drop"
    extra_slots: int = 2
    deploy_time: float = 4.0
    detect_radius: float = 5.0
    blip_radius: float = 12.0
    mark_range: float = 19.44       # at least; = crew_mult x a sniper's designate reach (16.2)
    crew_mult: float = 1.2          # marks / designates this x its sniper crew's reach (section 91)
    sight_mult: float = 1.2         # fortified: it sees this x its mark range (section 91)
    reveal_range: float = 3.0
    reveal_time: float = 2.0
    name: str = "Recon Outpost"

    @property
    def detect_px(self) -> float:
        return self.detect_radius * TILE

    @property
    def blip_px(self) -> float:
        return self.blip_radius * TILE

    @property
    def mark_range_px(self) -> float:
        return self.mark_range * TILE

    @property
    def reveal_px(self) -> float:
        return self.reveal_range * TILE


@dataclass(frozen=True)
class MedVehicleDef:
    """Patrol Jeep turned ambulance (section 15): with exactly ``medics``
    passengers of role ``medic_role`` on board and the owner's ``upgrade``
    researched, the jeep is shown as ``name`` and heals up to ``max_targets``
    own infantry within ``range`` tiles at once (most damaged first), each at
    the trained medic rate (``heal_rate x heal_mult x heal_speed_mult`` of the
    owner's medic)."""
    medics: int = 2
    medic_role: str = "medic"
    upgrade: str = "medic_training"
    max_targets: int = 5
    range: float = 3.0              # tiles (centre distance minus the patient's radius)
    name: str = "MedVehicle"
    scan_every: float = 0.25        # s between target choices (healing itself is per tick)
    pulse_every: float = 1.0        # s between "med_heal" events while it heals

    @property
    def range_px(self) -> float:
        return self.range * TILE


@dataclass(frozen=True)
class MissileDef:
    """Cruise missile launcher (faction update): buy a missile for ``cost``
    oil, it loads ``load_time`` s (paused while the launcher is disabled or
    unpowered), then it can be launched at any VISIBLE map point."""
    weapon: str = "cruise_missile"  # WEAPONS key (damage, blast radius, speed)
    cost: int = 3500
    load_time: float = 300.0        # s

    @property
    def radius_px(self) -> float:
        return WEAPONS[self.weapon].splash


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
    #: not hindered by a sandstorm (full sight): the Sand Mutant
    storm_immune: bool = False
    damage_mult: float = 1.0     # faction weapon quality (multiplies weapon damage)
    description: str = ""
    # -- content update -------------------------------------------------
    abilities: Tuple[str, ...] = ()  # 'salvo' | 'transport' | 'bomb' (sidebar buttons)
    salvo: Optional[SalvoDef] = None   # rocket salvo ability
    bomb_load: Optional[BombDef] = None  # bomb load (heavy helicopter)
    # -- feature update 3 ---------------------------------------------------
    ammo: int = 0                  # shots before rearming (0 = unlimited)
    ammo_reload: float = 0.0       # s on a heliport pad for a full reload
    crushes: bool = False          # drives over enemy infantry and kills it
    immune_warheads: Tuple[str, ...] = ()   # warheads that do no damage (Torcher: flame)
    fortify: Optional[FortifyDef] = None    # fortified mode (deploy)
    stealth: Optional[StealthDef] = None    # hidden while standing still (sniper)
    mark: Optional[MarkDef] = None          # artillery mark ability (sniper)
    field_repair_rate: float = 0.0  # hp / s restored to an own vehicle (engineer)
    field_repair_range: float = 0.0  # tiles
    sabotage: Optional[SabotageDef] = None  # destroys enemy buildings (engineer)
    # -- Sand Mutant (ARCHITECTURE.md section 21) ------------------------------
    dig: Optional[DigDef] = None            # dig in
    knife: Optional[KnifeDef] = None        # knife rush
    remote_charge: Optional[RemoteChargeDef] = None  # remote charge on a vehicle
    building_repair_rate: float = 0.0  # hp / s on own buildings (bulldozer), x size factor
    crane_repair_rate: float = 0.0     # the same for a support ship, only in Constructor mode (crane up)
    #: hp / s a Constructor support ship restores to each own ship within
    #: ``CRANE_SHIP_REPAIR_RANGE`` tiles (section 69)
    crane_ship_repair: float = 0.0
    trophy: Optional[TrophyDef] = None      # rocket interception (needs its upgrade)
    scanner: Optional[ScannerDef] = None    # recon drop (needs its upgrade)
    lifetime: float = 0.0          # s until the unit expires by itself (0 = never)
    # -- faction update --------------------------------------------------------
    available: bool = True         # this faction can train it (``factions`` of the base)
    # -- artillery rework (ARCHITECTURE.md section 13) ----------------------------
    troop_capacity: int = 0        # infantry a transport carries (instead of a vehicle)
    ram: Optional[RamDef] = None   # bulldozer blade (ordered attacks only)
    blast: Optional[BlastDef] = None  # explodes when destroyed with cargo (harvester)
    # -- Patrol Jeep (ARCHITECTURE.md section 15) ---------------------------------
    crew_seat: bool = False        # its infantry seat is a gunner / repair seat (Bastion Tank, section 38)
    #: the seat exists only while the unit is fortified (the Mortar Team, section 75): the rider
    #: shoots, a medic heals, an engineer repairs the team; it gets out when the team packs up
    fortify_seat: bool = False
    med_vehicle: Optional[MedVehicleDef] = None  # becomes a MedVehicle with 2 medics
    outpost: Optional[OutpostDef] = None         # becomes a Recon Outpost with 2 snipers
    mortar_jeep: Optional[MortarJeepDef] = None  # becomes a Mortar Jeep with a Mortar Team (section 75)
    #: rockets fly 1.5x as far / hit 20 % harder at a sniper-designated target (Rocket Tank)
    designated_fire: bool = False
    # -- naval update (ARCHITECTURE.md section 45) --------------------------------
    naval: bool = False            # a ship: moves on water only (own path finder)
    mixed_capacity: int = 0        # oil it carries with its crane on (Constructor mode: 0)
    crane: bool = False            # a crane (Constructor mode) builds naval buildings
    submarine: bool = False        # dives (hidden, cannot be shot at) and surfaces (U-Boat)
    shells: bool = False           # fires shells that Advanced Artillery Shells can switch
                                   # (Artillery, Corvette)
    # -- transport boat (ARCHITECTURE.md section 52) -------------------------------
    #: ground vehicles a boat carries (each takes ``BOAT_VEHICLE_SLOTS`` of the
    #: ``troop_capacity`` slots, an infantry unit takes 1); 0 = no vehicles
    vehicle_capacity: int = 0
    # -- airfield / gunship (ARCHITECTURE.md section 71) -------------------------------
    flares: int = 0              # flare charges of a helicopter (section 102)
    gunship: Optional[GunshipDef] = None   # fuel, circling flight, flares
    bomber: Optional[BomberDef] = None     # attack runs along a line (section 89)
    missiles: int = 0              # shots of its ``own_stock`` weapon (the Hawk, section 89)

    @property
    def sight_px(self) -> float:
        return self.sight * TILE

    @property
    def can_ram(self) -> bool:
        return self.ram is not None

    @property
    def can_carry_troops(self) -> bool:
        return self.troop_capacity > 0

    @property
    def ground_transport(self) -> bool:
        """A carrier that does not fly and carries ``troop_capacity`` infantry
        (the Patrol Jeep, section 15): no landing, no mode switch.  Also true
        for the transport boat (:attr:`boat_transport`, section 52), which in
        addition takes ground vehicles and loads / unloads only at a shore."""
        return self.troop_capacity > 0 and not self.flying

    @property
    def boat_transport(self) -> bool:
        """A ship that carries troops and vehicles (the Landing Craft,
        section 52): loads and unloads at a shore."""
        return self.naval and self.troop_capacity > 0

    @property
    def is_object(self) -> bool:
        """A static, uncommandable ground object (recon scanner box)."""
        return self.category == "object"

    @property
    def can_attack_cmd(self) -> bool:
        """Gets the ATTACK button / hotkey: has weapons, a bomb load or a ram
        (the bulldozer's blade)."""
        return (bool(self.weapons) or self.bomb_load is not None or self.ram is not None
                or (self.fortify is not None and bool(self.fortify.fortified_weapons)))

    @property
    def can_fortify(self) -> bool:
        # ships never deploy; the Corvette's FortifyDef only carries its mark-fire numbers
        return self.fortify is not None and not self.naval

    @property
    def can_mark(self) -> bool:
        return self.mark is not None

    @property
    def can_designate(self) -> bool:
        """Sniper laser designation for the cruise missile (section 14)."""
        return "designate" in self.abilities

    @property
    def can_fire_on_sight(self) -> bool:
        """Gets the FIRE ON SIGHT toggle (the sniper): off = it never opens fire on
        its own, it stays hidden and shoots only what it is ordered to."""
        return "fire_on_sight" in self.abilities

    @property
    def can_hold_fire(self) -> bool:
        """Gets the STOP FIRING (hold fire) toggle (section 14): the units
        that can fortify (artillery, heavy tank)."""
        return "hold_fire" in self.abilities

    @property
    def can_sabotage(self) -> bool:
        return self.sabotage is not None

    @property
    def can_field_repair(self) -> bool:
        return self.field_repair_rate > 0

    @property
    def can_repair_buildings(self) -> bool:
        return self.building_repair_rate > 0

    @property
    def model(self) -> str:
        return f"{self.faction}_{self.role}"

    @property
    def is_infantry(self) -> bool:
        return self.category == "infantry"

    @property
    def can_transport(self) -> bool:
        """Can carry one ground vehicle or ``troop_capacity`` infantry (heavy
        helicopter); loading and unloading need a landing."""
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
        return self.category in ("vehicle", "air") and not self.naval


# Base (faction-neutral) stats. Faction modifiers are applied below.
_UNIT_BASE = {
    "bulldozer": dict(category="vehicle", armor="medium", hp=600, speed=55, turn_rate=3.0,
                      sight=6, cost=1000, build_time=15, produced_at=("main_building",),
                      radius=12, can_build=True, crushes=True, building_repair_rate=25.0,
                      abilities=("repair_building", "tanker"), ram=RamDef(),
                      description="Constructs buildings and walls, repairs own buildings "
                                  "for a little oil. No gun, but its blade demolishes "
                                  "enemy buildings when ordered to attack."),
    # naval update (section 45): ships are slower than vehicles
    # naval update 3 (section 69): the oil tanker is the Support Ship - Tanker or
    # Constructor mode (the role id stays "oil_tanker" for old saves)
    "oil_tanker": dict(category="vehicle", armor="medium", hp=800, speed=38, turn_rate=1.3,
                       sight=6, cost=1000, build_time=20, produced_at=("harbor",),
                       radius=18, cargo_capacity=1000, mixed_capacity=0, crane=True,
                       crane_repair_rate=20.0, crane_ship_repair=15.0,
                       naval=True, abilities=("tanker_mode",), blast=TANKER_BLAST,
                       trophy=TrophyDef(needs_fortified=False),
                       description="Ship with two modes, switched at the {harbor}. TANKER: "
                                   "carries up to 1000 oil from Sea Oil Rigs to a refinery "
                                   "standing in the water. CONSTRUCTOR: no oil, but a crane "
                                   "that builds Sea Oil Rigs, Cannon Towers in the water and "
                                   "Concrete Sea Walls, repairs own buildings and repairs own "
                                   "ships near it. Slower than any vehicle and up to 20% "
                                   "slower when full; bursts when destroyed with oil on "
                                   "board. Built at the {harbor}."),
    # naval update 2 (section 51): the Coalition's Corvette and the Raiders' U-Boat
    "corvette": dict(category="vehicle", armor="heavy", hp=650, speed=44, turn_rate=1.6,
                     sight=8, cost=1800, build_time=20, produced_at=("harbor",),
                     weapons=("corvette_cannon",), radius=17, naval=True, shells=True,
                     abilities=("mine", "module"), factions=("coalition",),
                     trophy=TrophyDef(needs_fortified=False),
                     fortify=FortifyDef(mark_when="mobile", mark_range_mult=2.5,
                                        mark_precision=0.75, min_range=3.0,
                                        mark_splash=28.0, mark_scatter=0.3),
                     description="Patrol ship with a normal shell cannon (ground targets; the "
                                 "150mm Cannon and Advanced Artillery Shells upgrades work on "
                                 "it) that also bombards sniper marks from 2.5x range while "
                                 "sailing (FIRE AT MARK). MODULE (switched at the {harbor}): "
                                 "MINING - with the Sea Mines upgrade it lays up to 3 sea "
                                 "mines, one at a time (500 oil per mine to reload); "
                                 "AUXILIARY - it takes a Longbow Rocket Tank (a vertical "
                                 "launcher: AA rockets, and rockets at sniper-designated air "
                                 "and ground targets) or a Bastion Tank (a second gun turret) "
                                 "on the stern: right-click the corvette at a shore with the "
                                 "tank, UNLOAD at a shore. Slower than any vehicle. "
                                 "Built at the {harbor}."),
    "u_boat": dict(category="vehicle", armor="medium", hp=550, speed=40, turn_rate=1.5,
                   sight=7, cost=1100, build_time=24, produced_at=("harbor",),
                   weapons=("torpedo", "sub_rocket"), radius=21, naval=True, submarine=True,
                   abilities=("dive",), factions=("raiders",),
                   description="Submarine, hidden under water and out of reach of ships. Its "
                               "first torpedo is fired submerged, then it surfaces (2 s) and "
                               "keeps firing homing torpedoes at ships and waterside "
                               "buildings. With the Deck Rocket Launcher upgrade "
                               "({science_center}) it also fires a rocket at ground and "
                               "air targets on the surface: it launches straight up and reaches "
                               "as far as a fortified Artillery. DIVE takes 2 s and stops "
                               "the fire. Only a recon scanner box or a sea mine finds it. "
                               "Built at the {harbor}."),
    # transport boat (section 52): 5 vehicles or 20 infantry (a vehicle takes
    # BOAT_VEHICLE_SLOTS of the 20 slots); unarmed since naval update 3 (section 69)
    # Raiders' Speed Boat (section 83): the fastest ship, the IFV's auto cannon
    "speed_boat": dict(category="vehicle", armor="medium", hp=380, speed=74, turn_rate=2.8,
                       sight=8, cost=800, build_time=14, produced_at=("harbor",),
                       weapons=("boat_cannon",), radius=12, naval=True,
                       factions=("raiders",),
                       description="Speed boat: by far the fastest ship, medium armour and "
                                   "an auto cannon (a little stronger than the IFV's) that hits ground, ships "
                                   "and aircraft. Good for raids on tankers and for "
                                   "hunting helicopters over the water. Built at the "
                                   "{harbor}."),
    "landing_craft": dict(category="vehicle", armor="medium", hp=1000, speed=42,
                          turn_rate=1.4, sight=7, cost=1200, build_time=20,
                          produced_at=("harbor",), radius=18, naval=True,
                          troop_capacity=20, vehicle_capacity=5,
                          trophy=TrophyDef(needs_fortified=False),
                          description="Ship. Carries 5 vehicles or 20 infantry (a vehicle "
                                      "takes the room of 4 soldiers: e.g. 3 vehicles and 8 "
                                      "infantry). Loads and unloads at a shore: right-click "
                                      "it with ground units, UNLOAD at the shore or "
                                      "Alt+right-click land to unload there. Unarmed. "
                                      "Everyone on board goes down with it. Built at the "
                                      "{harbor}."),
    "harvester": dict(category="vehicle", armor="heavy", hp=900, speed=60, turn_rate=2.6,
                      sight=5, cost=1000, build_time=15,
                      produced_at=("vehicle_factory",),
                      radius=14, can_harvest=True, cargo_capacity=500, crushes=True,
                      blast=HARVESTER_BLAST,
                      description="Collects oil from oil rigs and delivers it to a refinery. "
                                  "Explodes in a fireball when destroyed with oil on board."),
    "soldier": dict(category="infantry", armor="infantry", hp=60, speed=36, turn_rate=8.0,
                    sight=6, cost=100, build_time=5, produced_at=("barracks",),
                    weapons=("rifle",), radius=5,
                    description="Basic infantry with an assault rifle. Good vs infantry."),
    "rocket_soldier": dict(category="infantry", armor="infantry", hp=50, speed=32, turn_rate=8.0,
                           sight=6, cost=200, build_time=8, produced_at=("barracks",),
                           weapons=("rocket_launcher",), radius=5,
                           description="Anti-tank and anti-air rockets."),
    # section 75: Coalition mortar crew - no weapon on the move, a lobbed grenade once fortified
    "mortar_team": dict(category="infantry", armor="infantry", hp=120, speed=28, turn_rate=8.0,
                        sight=6, cost=250, build_time=12, produced_at=("barracks",),
                        prereqs=("vehicle_factory",), weapons=(), radius=6,
                        abilities=("fortify", "hold_fire"), factions=("coalition",),
                        fortify=FortifyDef(deploy_time=3.0, range_mult=1.0,
                                           fortified_weapons=("mortar_grenade",)),
                        troop_capacity=1, crew_seat=True, fortify_seat=True,
                        description="Two-man mortar crew, tougher than a soldier (120 hp). It "
                                    "cannot shoot while moving: FORTIFY (3 s) sets up the "
                                    "mortar, which lobs a grenade over walls at ground "
                                    "targets 3 - 9.5 tiles away (small blast, strong vs "
                                    "infantry, weak vs buildings; it lands up to half a tile "
                                    "from the aim point). While fortified it holds one more "
                                    "soldier: a rifleman or rocket trooper shoots, a medic "
                                    "heals, an engineer repairs. Requires {vehicle_factory}."),
    "medic": dict(category="infantry", armor="infantry", hp=45, speed=38, turn_rate=8.0,
                  sight=6, cost=150, build_time=7, produced_at=("barracks",),
                  weapons=("sidearm",), radius=5, can_heal=True, heal_rate=10, heal_range=2.5,
                  factions=("coalition",),
                  description="Heals nearby infantry. Carries a light sidearm."),
    "buggy": dict(category="vehicle", armor="light", hp=180, speed=120, turn_rate=4.5,
                  sight=8, cost=400, build_time=9, produced_at=("vehicle_factory",),
                  weapons=("buggy_mg",), radius=9, factions=("raiders",),
                  description="Fast light vehicle with a machine gun."),
    # Patrol Jeep (section 15): Coalition only; its buggy is Raiders only
    "ifv": dict(category="vehicle", armor="medium", hp=520, speed=80, turn_rate=2.8,
                sight=9, cost=700, build_time=16, produced_at=("vehicle_factory",),
                weapons=("ifv_cannon", "ifv_rocket"), radius=13, troop_capacity=5,
                factions=("coalition",),
                description="Infantry fighting vehicle: medium armour, a machine cannon "
                            "and a rocket launcher against aircraft, vehicles and "
                            "buildings (reloads in 4 s, short range, not very "
                            "precise). Carries 5 infantry."),
    "patrol_jeep": dict(category="vehicle", armor="light", hp=220, speed=112, turn_rate=4.0,
                        sight=8, cost=450, build_time=10, produced_at=("vehicle_factory",),
                        weapons=("jeep_mg",), radius=10, troop_capacity=2,
                        med_vehicle=MedVehicleDef(), outpost=OutpostDef(),
                        mark=MarkDef(), abilities=("fire_on_sight",),
                        factions=("coalition",),
                        description="Light jeep with a roof machine gun. Carries 2 infantry. "
                                    "With 2 medics on board and Advanced Medic Training it "
                                    "becomes a MedVehicle that heals up to 5 soldiers at "
                                    "once. With 2 snipers on board and Recon Drop it "
                                    "becomes a Recon Outpost: it uncovers hidden units, "
                                    "takes 2 more infantry and can fortify (hidden, marks "
                                    "targets from far away, shows unseen enemies)."),
    # artillery rework: the cannon truck is the ARTILLERY (needs a com station)
    "cannon_truck": dict(category="vehicle", armor="medium", hp=420, speed=70, turn_rate=2.6,
                         sight=7, cost=900, build_time=14, produced_at=("vehicle_factory",),
                         prereqs=("com_station",),
                         weapons=("truck_cannon",), radius=12, crushes=True, shells=True,
                         abilities=("fortify", "hold_fire"),
                         # balance tweaks (section 14): fortified range 1.5x -> 2.1x
                         # (+40 %), mark reach 3x -> 4.5x (+50 %), shells into a
                         # mark 25 % more precise; Coalition only since v8 (R7)
                         fortify=FortifyDef(range_mult=2.1, mark_range_mult=4.5,
                                            min_range=4.0, mark_precision=0.75,
                                            mark_inner_ref=3.0),
                         trophy=TrophyDef(), factions=("coalition",),
                         description="Artillery: medium armour, cannon. Good vs vehicles and "
                                     "buildings. Fortify: 2.1x range but a 4-tile dead zone; "
                                     "bombards sniper marks precisely from up to 4.5x range. "
                                     "Can hold fire. Requires {com_station}."),
    "aa_jeep": dict(category="vehicle", armor="light", hp=260, speed=95, turn_rate=3.8,
                    sight=8, cost=600, build_time=12, produced_at=("vehicle_factory",),
                    weapons=("aa_cannon",), radius=10, factions=("raiders",),
                    prereqs=("com_station",),
                    description="AA cannon. Deadly vs aircraft, also hits ground units. "
                                "Requires {com_station}."),
    "heavy": dict(category="vehicle", armor="heavy", hp=800, speed=50, turn_rate=1.9,
                  sight=7, cost=1600, build_time=22, produced_at=("vehicle_factory",),
                  prereqs=("science_center", "power_plant"), radius=14, crushes=True,
                  abilities=("fortify", "hold_fire"), fortify=FortifyDef(),
                  trophy=TrophyDef(),
                  description="Heavy armoured vehicle."),
    "light_heli": dict(category="air", armor="air", hp=220, speed=170, turn_rate=4.0,
                       sight=12, cost=900, build_time=18, produced_at=("heliport",),
                       weapons=("heli_mg",), radius=14, flying=True,
                       ammo=40, ammo_reload=4.0, abilities=("land", "scanner"),
                       scanner=ScannerDef(),
                       description="Very fast recon helicopter. Its machine gun hits ground "
                                   "and air targets; rearms at a heliport. Weak armour."),
    # -- content update ------------------------------------------------------
    "rocket_truck": dict(category="vehicle", armor="medium", hp=320, speed=72, turn_rate=2.6,
                         sight=9, cost=800, build_time=18, produced_at=("vehicle_factory",),
                         prereqs=("com_station",), weapons=("guided_rocket",), radius=12,
                         abilities=("salvo",), salvo=SalvoDef(), crushes=True,
                         description="Guided rockets vs ground and air. Salvo: 8 rockets "
                                     "on a ground area, long reload. Requires {com_station}."),
    "heavy_heli": dict(category="air", armor="air", hp=650, speed=120, turn_rate=2.4,
                       sight=9, cost=1500, build_time=26, produced_at=("heliport",),
                       radius=18, flying=True, abilities=("transport", "bomb", "land"),
                       bomb_load=BombDef(), troop_capacity=10, factions=("coalition",),
                       description="Heavy helicopter. Transport: carries one vehicle or up "
                                   "to 10 infantry (lands to load and unload; infantry can "
                                   "also jump by parachute in a fly-by). Bomber: drops "
                                   "6 bombs in a line, rearms at a heliport. The mode is "
                                   "switched on a heliport."),
    # -- airfield (section 71) ---------------------------------------------
    "gunship": dict(category="air", armor="medium", hp=1100, speed=92, turn_rate=1.1,
                    sight=11, cost=4000, build_time=40, produced_at=("airfield",),
                    prereqs=("science_center",),
                    weapons=("gunship_cannon", "gunship_gatling"), radius=22, flying=True,
                    ammo=420, ammo_reload=8.0, abilities=("land", "flares"),
                    gunship=GunshipDef(), factions=("raiders",),
                    description="Heavy four-engine propeller aircraft (a classic plane, no vertical take-off) with an incendiary side cannon (its hits burn on) and a gatling "
                                "gun. Ordered to a point it circles it and shoots every "
                                "ground unit and ship in reach (no aircraft): the cannon "
                                "prefers buildings, ships and heavier vehicles, the gatling "
                                "infantry and light vehicles. 144 s of fuel "
                                "and limited ammunition: it lands on its airfield and "
                                "refuels for 800 oil. Medium armour; with the Flare "
                                "Launcher upgrade ({airfield}) 2 flares (20 s reload each) "
                                "decoy incoming rockets. Rocket and flak fire hurts it. "
                                "Requires {science_center}."),
    # -- fire bomber (section 89): lives on the airfield like the Gunship, 30 % faster ------
    "bomber": dict(category="air", armor="medium", hp=650, speed=120, turn_rate=1.6,
                   sight=10, cost=2000, build_time=28, produced_at=("airfield",),
                   weapons=("bomber_cannon",), radius=17, flying=True,
                   ammo=60, ammo_reload=8.0, abilities=("land", "flares"),
                   gunship=GunshipDef(fuel=300.0, refuel_cost=200, refuel_time=6.0, flares=1,
                                      orbit_radius=6.0, bay=1),
                   bomber=BomberDef(), factions=("raiders",),
                   description="Twin-engine propeller bomber. One load per sortie: 8 burning "
                               "oil barrels, and two machine cannons that go through armour. "
                               "GUN RUN and BARRELS: press on the ground, hold and turn the "
                               "attack line, release. Weak against buildings, cannot hit "
                               "aircraft. 5 min of fuel; refuels and reloads on its airfield "
                               "for 200 oil. Napalm makes the barrels burn hotter, the "
                               "Flare Launcher upgrade ({airfield}) adds one flare."),
    # -- feature update 3 ----------------------------------------------------
    "sniper": dict(category="infantry", armor="infantry", hp=40, speed=34, turn_rate=8.0,
                   sight=14, cost=800, build_time=12, produced_at=("barracks",),
                   prereqs=("com_station",), weapons=("sniper_rifle",), radius=5,
                   abilities=("mark", "designate", "fire_on_sight"),
                   stealth=StealthDef(shot_reveal=3.0, shot_gap=5.0), mark=MarkDef(),
                   factions=("coalition",),
                   description="Long-range rifle that kills infantry with a single shot; "
                               "useless vs vehicles, buildings and aircraft. Hidden while "
                               "standing still. Mark: target area fortified artillery "
                               "can bombard. Designate: laser-marks an enemy vehicle, "
                               "ship or aircraft for a homing cruise missile. FIRE ON SIGHT "
                               "(on by default): off, it never fires by itself and "
                               "stays hidden until ordered."),
    "engineer": dict(category="infantry", armor="infantry", hp=50, speed=36, turn_rate=8.0,
                     sight=6, cost=250, build_time=10, produced_at=("barracks",),
                     weapons=("sidearm",), radius=5,
                     abilities=("field_repair", "sabotage"),
                     field_repair_rate=7.5, field_repair_range=1.5, sabotage=SabotageDef(),
                     description="Repairs vehicles in the field (free, slower than a "
                                 "{repair_station}). Sabotage: destroys an enemy building "
                                 "after 5 s next to it. Light sidearm."),
    # -- Sand Mutant (Raiders only) ------------------------------------------------
    "sand_mutant": dict(category="infantry", armor="infantry", hp=200, speed=36, turn_rate=8.0,
                        sight=6, cost=1000, build_time=60, produced_at=("barracks",),
                        prereqs=("science_center",), weapons=("mutant_rifle",), radius=5,
                        abilities=("dig", "knife", "detonate", "remote", "fire_on_sight"),
                        stealth=StealthDef(free_move=3.5, detect_range=1.5, move_reveal=2.0,
                                           shot_reveal=3.0, shot_gap=5.0, defense_detect=2.0),
                        sabotage=SabotageDef(plant_time=1.0, fuse=3.0),
                        dig=DigDef(), knife=KnifeDef(), remote_charge=RemoteChargeDef(),
                        factions=("raiders",), storm_immune=True,
                        immune_warheads=("radiation",),
                        description="Hidden infantry that digs into the sand. Plants a charge "
                                    "on a building (3 s fuse, then it is destroyed; the main "
                                    "building is badly damaged) or a remote charge on a "
                                    "vehicle, own or enemy, set off by hand within sniper "
                                    "range. Dug in: crawls, regenerates, harder to spot. "
                                    "Knife rush kills 5 soldiers (30 s recharge). Rifle: "
                                    "double soldier damage. Needs a {science_center}."),
    # recon scanner box dropped by a helicopter (upgrade "recon_drop"); not produced
    "recon_scanner": dict(category="object", armor="light", hp=60, speed=0, turn_rate=0.0,
                          factions=("coalition",),
                          sight=7, cost=0, build_time=0, produced_at=(), radius=6,
                          lifetime=240.0,
                          description="Recon scanner: reveals the area around it for 4 min "
                                      "(it can also be dropped into water)."),
    # -- faction update (Raiders only) ------------------------------------------
    "flamethrower": dict(category="infantry", armor="infantry", hp=70, speed=34, turn_rate=8.0,
                         sight=5, cost=300, build_time=8, produced_at=("barracks",),
                         weapons=("flamethrower",), radius=5, factions=("raiders",),
                         description="Short-range flame stream: devastating vs infantry and "
                                     "buildings, weak vs vehicles, cannot hit aircraft. Leaves "
                                     "small fires and sets oil rigs ablaze."),
    "catapult_truck": dict(category="vehicle", armor="medium", hp=300, speed=58, turn_rate=2.4,
                           sight=8, cost=1000, build_time=18, produced_at=("vehicle_factory",),
                           weapons=("fire_barrel",), radius=12, crushes=True,
                           factions=("raiders",),
                           description="Hurls burning oil barrels far (not at close range): "
                                       "area damage and a burning field that hurts everyone "
                                       "and slows heavy armour. Ground targets only."),
    # section 39: the Raiders' flame tank
    "flame_tank": dict(category="vehicle", armor="medium", hp=380, speed=60, turn_rate=2.4,
                       sight=8, cost=1000, build_time=20, produced_at=("vehicle_factory",),
                       prereqs=("science_center",), weapons=("tank_flame",), radius=13,
                       crushes=True, factions=("raiders",),
                       description="Medium armour, medium range. A constant 3 s stream of "
                                   "flame, then the ground burns for 1 s more; Napalm makes "
                                   "it worse. Ground targets only. Requires {science_center}."),
    # -- light tank (section 116) ---------------------------------------------
    "light_tank": dict(category="vehicle", armor="medium", hp=620, speed=74, turn_rate=2.8,
                       sight=9, cost=800, build_time=16, produced_at=("vehicle_factory",),
                       weapons=("shell_cannon",), radius=13,
                       crushes=True, factions=("raiders",),
                       description="Light tank with medium armour. Its autocannon fires "
                                   "explosive shells that burst among groups; good against "
                                   "infantry, vehicles and buildings, weak against heavy "
                                   "armour. Ground and sea targets only."),
}

#: every unit role the simulation knows (incl. roles still waiting for models)
ALL_UNIT_ROLES = tuple(_UNIT_BASE)

_UNIT_NAMES = {
    "coalition": dict(bulldozer="Dozer", harvester="Oil Harvester", soldier="Trooper",
                      rocket_soldier="Rocket Trooper", medic="Field Medic",
                      mortar_team="Mortar Team", buggy="Scout Buggy", cannon_truck="Artillery", ifv="IFV",
                      aa_jeep="Skyguard Jeep", heavy="Bastion Tank",
                      light_heli="Hawk Helicopter", rocket_truck="Longbow Rocket Tank",
                      heavy_heli="Atlas Heavy Copter", gunship="Gunship", bomber="Fire Bomber", sniper="Sniper",
                      engineer="Combat Engineer", recon_scanner="Recon Scanner",
                      flamethrower="Flame Trooper", catapult_truck="Catapult Truck",
                      patrol_jeep="Patrol Jeep", sand_mutant="Sand Mutant",
                      flame_tank="Flame Tank", light_tank="Light Tank", oil_tanker="Support Ship",
                      corvette="Corvette", u_boat="U-Boat",
                      landing_craft="Landing Craft", speed_boat="Speed Boat"),
    "raiders": dict(bulldozer="Scrap Dozer", harvester="Guzzler", soldier="Raider",
                    rocket_soldier="Tube Gunner", medic="Patcher",
                    mortar_team="Mortar Team", buggy="Dune Buggy", cannon_truck="Boomstick Truck",
                    aa_jeep="Flak Jeep", heavy="Scrap Crawler",
                    light_heli="Vulture Copter", rocket_truck="Screamer Truck",
                    heavy_heli="Scrap Condor", gunship="Gunship", bomber="Fire Bomber", sniper="Deadeye", engineer="Wrecker",
                    recon_scanner="Junk Scanner", flamethrower="Torcher",
                    catapult_truck="Barrel Slinger", patrol_jeep="Patrol Jeep", ifv="IFV",
                    sand_mutant="Sand Mutant", flame_tank="Flame Tank", light_tank="Rust Hound", oil_tanker="Support Barge",
                    corvette="Corvette", u_boat="Dredger Sub",
                    landing_craft="Scrap Ferry", speed_boat="Speed Boat"),
}

# faction-specific stat modifiers: (hp mult, speed mult, cost mult, damage mult).
# Tuned with equal-cost same-role fights: cheaper, faster raider units with
# thinner armour and cruder guns trade roughly evenly with the coalition's.
_FACTION_MODS = {
    "coalition": (1.00, 1.00, 1.00, 1.00),
    "raiders": (0.85, 1.12, 0.90, 0.92),
}
#: heat-seeking missiles a Hawk carries (standard mode only, section 89)
HAWK_MISSILES = 4
# the oil economy costs the same for both factions (no faction discount)
_FLAT_COST_UNITS = ("harvester", "sand_mutant", "flame_tank", "landing_craft", "gunship", "bomber")
#: prices set by hand (user request): the Raiders' final oil cost, no faction discount
_RAIDER_COSTS = {"heavy": 1500, "flame_tank": 1200, "aa_jeep": 600, "rocket_truck": 700,
                 "buggy": 300, "light_tank": 800}
_FLAT_COST_BUILDINGS = ("oil_rig", "refinery", "main_building", "oil_reservoir", "harbor",
                        "sea_oil_rig", "sea_wall", "airfield", "science_center")

# faction-unique heavy weapons
_HEAVY_WEAPONS = {"coalition": ("heavy_cannon",), "raiders": ("rocket_pods",)}
_HEAVY_DESC = {
    "coalition": "Heavy tank with a long-barrel cannon. Slow but very tough. Has one infantry "
                 "seat: a rider shoots out of it, an engineer repairs the tank, a medic gives "
                 "no benefit. Requires {science_center}.",
    "raiders": "Tracked scrap fortress with twin rocket pods. Requires {science_center}.",
}


#: the Raiders have no snipers (no marks) and, since the balance tweaks
#: (section 14), no artillery at all: legacy trucks of old saves keep this text
_ARTILLERY_DESC = {
    "raiders": "Artillery: medium armour, cannon. Good vs vehicles and buildings. Fortify: "
               "2.1x range but a 4-tile dead zone. No longer built by the Rust Raiders.",
}


#: the Coalition's buggy (section 15): legacy buggies of old saves keep this text
_BUGGY_DESC = {
    "coalition": "Fast light vehicle with a machine gun. No longer built by the Iron "
                 "Coalition (replaced by the Patrol Jeep).",
}


def _round_cost(c: float) -> int:
    return int(round(c / 10.0)) * 10


# Raiders-only armour classes (the Coalition keeps the shared base values)
_RAIDER_ARMOR = {"heavy": "medium", "harvester": "medium", "catapult_truck": "light"}
# Raiders-only immunities: the Torcher is fireproof
_RAIDER_IMMUNE = {"flamethrower": ("flame",)}


#: the Coalition "Longbow Rocket Tank" (section 35): medium armour, ONE heavy rocket that
#: reloads slowly, no salvo; mobile it fires at ground targets (a sniper-designated one from
#: 1.5x as far, +25 % damage) and bombards sniper marks, fortified (3 s) it shoots air targets
#: only (and designated ground ones), 1.5x as far (15 tiles); both rockets reach 10 tiles (the
#: mark reach is ~14.4 tiles)
_COALITION_ROCKET_TANK = dict(
    cost=1200, hp=420, turn_rate=2.0, radius=13, weapons=("tank_rocket", "tank_rocket_dz_air"), salvo=None,
    abilities=("fortify", "hold_fire"), crushes=True, designated_fire=True,
    fortify=FortifyDef(deploy_time=3.0, range_mult=1.5, fortified_weapons=("tank_rocket_aa", "tank_rocket_dz_ground"),
                       mark_range_mult=1.44, mark_when="mobile", mark_precision=0.5,
                       mark_splash=26.0, mark_scatter=0.2),
    description="Medium rocket tank (as fast as the Bastion Tank). One heavy rocket, slow to "
                "reload: ground targets, sniper-designated ones from 1.5x as far for 25% more "
                "damage, and sniper "
                "marks (FIRE AT MARK). Fortified (3 s) it shoots air targets, 1.5x as "
                "far. Sniper-designated targets are hit in both modes - aircraft too, and "
                "fortified also ground units. Requires {com_station}.",
)


def _build_units() -> Dict[Tuple[str, str], UnitDef]:
    out = {}
    for fid in FACTION_IDS:
        hp_m, sp_m, cost_m, dmg_m = _FACTION_MODS[fid]
        for role, base in _UNIT_BASE.items():
            kw = dict(base)
            if fid == "raiders":
                kw["armor"] = _RAIDER_ARMOR.get(role, kw["armor"])
                kw["immune_warheads"] = tuple(kw.get("immune_warheads", ())) + \
                    _RAIDER_IMMUNE.get(role, ())
                if role == "light_heli":      # no Junk Scanner for the Raiders
                    kw["abilities"] = tuple(a for a in kw["abilities"] if a != "scanner")
                    kw["scanner"] = None
                    kw["produced_at"] = ("airfield",)       # (the Raiders have no heliport)
                    kw["description"] = ("Very fast recon helicopter. Its machine gun hits "
                                         "ground and air targets; built and rearmed at the "
                                         "{airfield}. Weak armour.")
            kw["hp"] = round(kw["hp"] * hp_m)
            kw["speed"] = kw["speed"] * sp_m
            if role not in _FLAT_COST_UNITS:
                kw["cost"] = _round_cost(kw["cost"] * cost_m)
            kw["damage_mult"] = dmg_m
            kw["available"] = fid in kw.pop("factions", FACTION_IDS)
            raider_cost = _RAIDER_COSTS.get(role) if fid == "raiders" else None
            if role == "light_heli" and fid == "coalition":     # section 89: the Hawk
                kw["weapons"] = ("hawk_cannon", "aa_missile")   # section 102
                kw["hp"] = round(kw["hp"] * 1.10)
                kw["missiles"] = HAWK_MISSILES
                kw["description"] = ("Very fast recon helicopter. Its auto cannon hits ground "
                                     "and air targets, 4 heat-seeking missiles hit aircraft "
                                     "only (not in tank destroyer mode); rearms at a heliport. "
                                     "Weak armour.")
            if role == "light_heli" and fid == "raiders":     # section 102: the Vulture
                kw["speed"] = _UNIT_BASE["light_heli"]["speed"] * 1.10 * 1.20
                kw["ammo"] = round(kw["ammo"] * 1.20)
                kw["flares"] = 1                                # with the Flare Launcher upgrade
            if role == "heavy":
                kw["weapons"] = _HEAVY_WEAPONS[fid]
                if fid == "raiders":     # the Scrap Crawler cannot fortify
                    kw["abilities"] = tuple(a for a in kw.get("abilities", ()) if a != "fortify")
                    kw["fortify"] = None
                if fid == "coalition":   # section 38: one seat - a gunner, or an engineer who repairs it
                    kw["troop_capacity"] = 1
                    kw["crew_seat"] = True
                kw["description"] = _HEAVY_DESC[fid]
            elif role == "cannon_truck" and fid in _ARTILLERY_DESC:
                kw["description"] = _ARTILLERY_DESC[fid]
            elif role == "buggy" and fid in _BUGGY_DESC:
                kw["description"] = _BUGGY_DESC[fid]
            elif role == "patrol_jeep" and fid == "coalition":
                kw["mortar_jeep"] = MortarJeepDef()         # section 75
            elif role == "rocket_truck" and fid == "coalition":
                # section 35: the Coalition's rocket truck is a medium tank (Bastion speed)
                kw.update(_COALITION_ROCKET_TANK)
                kw["speed"] = _UNIT_BASE["heavy"]["speed"] * sp_m
                kw["hp"] = round(kw["hp"] * hp_m)
            if kw.get("trophy") is not None and fid not in _UPGRADE_BASE["trophy_system"].get(
                    "factions", FACTION_IDS):
                kw["trophy"] = None     # no Trophy System for this faction (section 14)
            if raider_cost is not None:
                kw["cost"] = raider_cost
            kw["description"] = _faction_text(fid, kw.get("description", ""))
            out[(fid, role)] = UnitDef(role=role, faction=fid, name=_UNIT_NAMES[fid][role], **kw)
    return out


def _faction_text(fid: str, text: str) -> str:
    """Fill ``{building_role}`` placeholders with the faction's building names
    (descriptions say "Requires Factory" / "Requires Chop Shop")."""
    if "{" not in text:
        return text
    return text.format(**_BUILDING_NAMES[fid])


def unit_def(faction: str, role: str) -> UnitDef:
    return UNITS[(faction, role)]


_TANKERS: Dict[str, UnitDef] = {}


def tanker_def(faction: str) -> UnitDef:
    """The bulldozer in tanker mode (section 23): carries up to ``TANKER_CAPACITY``
    oil to a refinery, scoops oil fields (10% of a field) and bursts when destroyed
    with oil on board; it cannot build, repair or ram in this mode."""
    t = _TANKERS.get(faction)
    if t is None:
        base = UNITS[(faction, "bulldozer")]
        t = _TANKERS[faction] = replace(
            base, can_build=False, can_harvest=True, cargo_capacity=TANKER_CAPACITY,
            blast=TANKER_BLAST, ram=None, building_repair_rate=0.0,
            abilities=("tanker",),
            description="Bulldozer as a small oil tanker: carries 100 oil to the "
                        "refinery (and loose oil barrels) and pumps up to 10% of an oil field. Cannot build "
                        "in this mode; bursts into flames when destroyed with oil.")
    return t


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
    #: > 0: a landing field with this many parking spots instead of one pad (the airfield,
    #: section 71); every helicopter on it holds one spot
    heli_spots: int = 0
    # -- feature update 3 ---------------------------------------------------
    wall: bool = False             # wall segment: drag-placed in lines, drawn connected
    auto_target: bool = True       # False: enemies never auto-acquire it (walls)
    counts_for_victory: bool = True  # False: owning it does not keep a player alive
    sellable: bool = True          # SELL button (refund SELL_RATIO of the price paid)
    garrison: int = 0              # infantry it holds (neutral fortified ruins, section 22)
    oil_store: int = 0             # oil it lets the owner keep (main building, refinery, reservoir)
    explodes_with_oil: bool = False  # oil reservoir: bursts in a fireball when destroyed full
    repair_value: int = 0          # price used for bulldozer repair costs (0: cost)
    researches: Tuple[str, ...] = ()  # upgrade ids bought here (UPGRADES)
    abilities: Tuple[str, ...] = ()   # 'recon' (sidebar buttons)
    recon: Optional[ReconDef] = None  # com station recon ability
    detector: Optional[DetectorDef] = None  # main building: uncovers hidden units
    dozer_slot: int = 0            # main building: bulldozers it can hide (and repair)
    engineer_repair: float = 0.0   # share of max hp per engineer inside and second
    # -- faction update --------------------------------------------------------
    missile: Optional[MissileDef] = None  # cruise missile launcher ability ('missile')
    available: bool = True         # this faction can build it (``factions`` of the base)
    # -- naval update (section 45) ---------------------------------------------------
    #: "" land only; "shore" the footprint touches land AND water (harbor); "partial"
    #: land, or partly in the water (refinery: dock + free tanker); "sea" water only
    #: "dual" (section 69, the cannon tower): all on land (bulldozer) or all in the
    #: water (a support ship's crane, ``naval_cost``)
    water_mode: str = ""
    naval_cost: int = 0            # price when built (partly) in the water (refinery, tower)
    #: (section 69: no building gives a free ship any more; kept for old data)
    water_free_unit: Optional[str] = None
    ship_repair: float = 0.0       # hp / s restored to own ships near it (harbor)

    @property
    def sight_px(self) -> float:
        return self.sight * TILE

    @property
    def can_disable(self) -> bool:
        """Energy consumers get the DISABLE button (power < 0)."""
        return self.power < 0

    @property
    def value(self) -> int:
        """Nominal price for repair costs (``repair_value`` or ``cost``)."""
        return self.repair_value or self.cost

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
    # balance tweaks (section 14): bulldozers can build more (4000 oil, 45 s)
    "main_building": dict(footprint=(3, 3), hp=3000, cost=4000, build_time=45, power=40,
                          sight=11, produces=("bulldozer",),
                          weapons=("hq_machine_cannon",), sellable=False,
                          repair_value=3000, garrison=6, dozer_slot=1,
                          engineer_repair=0.004, abilities=("detect",), oil_store=2500,
                          detector=DetectorDef(),
                          description="Heart of the base. Required for all construction; "
                                      "builds bulldozers. Machine cannon defends against "
                                      "ground and air. Holds 6 infantry that shoot out of "
                                      "it and one bulldozer; engineers inside repair it "
                                      "and the bulldozer. DETECTOR uncovers hidden units. "
                                      "A bulldozer can build another one (also without "
                                      "one). Cannot be sold."),
    # section 23: half a power plant, no energy, light armour, holds 1000 oil
    "oil_reservoir": dict(footprint=(2, 1), hp=450, cost=300, build_time=8, power=0, sight=3,
                          armor="light", oil_store=1000, explodes_with_oil=True,
                          water_mode="dual",
                          description="Stores up to 1000 oil, which raises the oil limit "
                                      "of the base. Needs no energy but has only light "
                                      "armour and explodes in a fireball when destroyed "
                                      "while filled with oil. Must touch a {refinery} or "
                                      "another one. Built on land by bulldozers, or in "
                                      "the water on a concrete caisson by a support ship "
                                      "in Constructor mode (same price)."),
    "power_plant": dict(footprint=(2, 2), hp=700, cost=300, build_time=10, power=100, sight=5,
                        description="Generates energy for the base."),
    "refinery": dict(footprint=(3, 2), hp=1100, cost=2000, build_time=18, power=-30, sight=5,
                     free_unit="harvester", oil_store=2000, water_mode="partial",
                     naval_cost=2500,
                     description="Harvesters unload crude oil here. Comes with one harvester. "
                                 "May stand partly in the water (2500): it then gets a dock "
                                 "where support ships in Tanker mode unload (no free ship - "
                                 "build them at the {harbor}); bulldozers still reach it "
                                 "from the land. A support ship in Constructor mode "
                                 "builds it too, from the water next to it."),
    "oil_rig": dict(footprint=(2, 2), hp=600, cost=500, build_time=12, power=-10, sight=5,
                    requires_oil_field=True, pump_rate=30.0, storage=1500,
                    description="Must be placed on an oil field. Pumps oil for harvesters."),
    # naval update (section 45)
    "harbor": dict(footprint=(3, 3), hp=1600, cost=3500, build_time=32, power=-40, sight=10,
                   prereqs=("vehicle_factory",),
                   produces=("oil_tanker", "landing_craft", "corvette", "u_boat", "speed_boat"),
                   weapons=("harbor_cannon",), abilities=("detect",), detector=DetectorDef(),
                   researches=("sea_mines", "deck_rocket"),
                   water_mode="shore", ship_repair=25.0, repair_cost=0.25, repair_value=3500,
                   description="Naval base: build it on the shore, partly in the water. "
                               "Builds ships, repairs own ships near it for a little oil, "
                               "has a cannon against ground and sea targets and a DETECTOR "
                               "that uncovers hidden units. Bulldozers build it from the "
                               "shore, support ships in Constructor mode from the water. "
                               "Requires {vehicle_factory}."),
    "sea_oil_rig": dict(footprint=(2, 2), hp=700, cost=1200, build_time=16, power=-20, sight=6,
                        prereqs=("harbor",), requires_oil_field=True, pump_rate=50.0,
                        storage=1500, water_mode="sea",
                        description="Sea only: must be placed on an offshore oil field, built "
                                    "by a support ship in Constructor mode (crane). Pumps 50 "
                                    "oil/s for support ships in Tanker mode. Requires {harbor}."),
    "barracks": dict(footprint=(2, 2), hp=800, cost=400, build_time=12, power=0, sight=5,
                     produces=("soldier", "rocket_soldier", "medic", "sniper", "engineer",
                               "flamethrower", "sand_mutant", "mortar_team"),
                     researches=("medic_training", "special_forces"),
                     description="Trains infantry. Needs no energy."),
    "light_tower": dict(footprint=(1, 1), hp=500, cost=350, build_time=8, power=0, sight=11,
                        weapons=("tower_mg",),
                        description="Search-light tower: wide vision, a fortified base and an "
                                    "autocannon against ground units (not aircraft). Needs no "
                                    "energy."),
    "vehicle_factory": dict(footprint=(3, 3), hp=1400, cost=2000, build_time=22, power=-40,
                            sight=5, prereqs=("barracks",),
                            produces=("buggy", "patrol_jeep", "ifv", "light_tank", "cannon_truck", "aa_jeep", "rocket_truck",
                                      "heavy", "harvester", "catapult_truck", "flame_tank"),
                            description="Builds light and heavy armoured vehicles and "
                                        "harvesters. Requires {barracks}."),
    "heliport": dict(footprint=(2, 2), hp=900, cost=500, build_time=18, power=-30, sight=6,
                     prereqs=("barracks",), factions=("coalition",), produces=("light_heli", "heavy_heli"),
                     researches=("tank_destroyer",), rearms_aircraft=True,
                     description="Builds helicopters; one helicopter at a time lands on its "
                                 "pad to rearm, reload or switch mode. Requires {barracks}."),
    # -- airfield (section 71) -----------------------------------------------
    "airfield": dict(footprint=AIRFIELD_FOOTPRINT, hp=1800, cost=3000, build_time=34, power=-50,
                     sight=7, prereqs=("barracks", "com_station"), produces=("gunship", "bomber", "light_heli"), researches=("flares",),
                     factions=("raiders",), rearms_aircraft=True, heli_spots=AIRFIELD_HELI_SPOTS,
                     description="Runway and apron, five times the size of a heliport. Builds "
                                 "helicopters, Fire Bombers and Gunships. The planes live and are "
                                 "repaired here: they take off after a taxi and a take-off "
                                 "roll and land here to refuel (Gunship 800 oil, Fire Bomber "
                                 "200). "
                                 "Helicopters can land on its apron to reload too (up to "
                                 "5 at once) but they take up the room the planes need "
                                 "(a Gunship takes three of the five spots, a Fire Bomber "
                                 "and a helicopter one each); with every spot spoken for no "
                                 "more planes can be ordered. Helicopters are repaired here "
                                 "too, for oil. Requires {com_station}."),
    # -- content update ------------------------------------------------------
    "com_station": dict(footprint=(2, 2), hp=900, cost=800, build_time=16, power=-40, sight=10,
                        prereqs=("barracks",), provides_radar=True,
                        abilities=("recon",), recon=ReconDef(),
                        description="Radar and communications: the minimap works while it "
                                    "has power. Recon: reveals any spot of the map for 10 s "
                                    "(2 min reload). Unlocks the {flak_tower} and the rocket "
                                    "truck. Requires {barracks}."),
    "repair_station": dict(footprint=(3, 3), hp=1000, cost=900, build_time=16, power=-30,
                           sight=5, prereqs=("vehicle_factory",), repair_rate=30.0,
                           repair_cost=0.25, repairs=("vehicle", "air"),
                           pad_tiles=((0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)),
                           description="Repairs vehicles and helicopters on its pad for a "
                                       "little oil; units parked on the pad can be sold. "
                                       "Requires {vehicle_factory}."),
    # section 69: also in the water (``water_mode`` "dual"), built there by a support
    # ship's crane for ``WATER_TOWER_EXTRA`` more (``naval_cost``, set per faction below)
    "cannon_tower": dict(footprint=(1, 1), hp=900, cost=700, build_time=14, power=-25, sight=8,
                         prereqs=("vehicle_factory",), weapons=("tower_cannon",),
                         needs_power_to_fire=True, water_mode="dual",
                         description="Heavy cannon against ground and sea targets, strong vs "
                                     "vehicles. Cannot hit aircraft. Needs power. Built on "
                                     "land by bulldozers, or in the water on a concrete "
                                     "caisson by a support ship in Constructor mode (300 "
                                     "oil more). Requires {vehicle_factory}."),
    "flak_tower": dict(footprint=(1, 1), hp=600, cost=600, build_time=12, power=-20, sight=10,
                       prereqs=("com_station",), weapons=("tower_flak",),
                       needs_power_to_fire=True,
                       description="Long-range flak against aircraft only. Needs power. "
                                   "Requires {com_station}."),
    # -- feature update 3 ----------------------------------------------------
    "concrete_wall": dict(footprint=(1, 1), hp=600, cost=30, build_time=2.5, power=0, sight=1,
                          wall=True, auto_target=False, counts_for_victory=False,
                          description="Wall segment that blocks ground units. Drag to "
                                      "place a line of segments."),
    # section 69: the wall for water tiles, built by a support ship's crane; blocks ships
    "sea_wall": dict(footprint=(1, 1), hp=700, cost=70, build_time=3.5, power=0, sight=1,
                     wall=True, auto_target=False, counts_for_victory=False, water_mode="sea",
                     description="Concrete blocks in the water that stop ships. Built by a "
                                 "support ship in Constructor mode: drag to place a line of "
                                 "segments."),
    # neutral fortified ruins infantry can occupy (section 22): created by the
    # world on a map site, never built; the garrison is its weapon
    "garrison_low": dict(footprint=(2, 2), hp=700, cost=0, build_time=0, power=0, sight=8,
                         garrison=5, sellable=False, counts_for_victory=False,
                         description="Fortified ruin: holds 5 infantry that shoot out of it."),
    "garrison_mid": dict(footprint=(3, 2), hp=1100, cost=0, build_time=0, power=0, sight=9,
                         garrison=8, sellable=False, counts_for_victory=False,
                         description="Fortified house: holds 8 infantry that shoot out of it."),
    "garrison_high": dict(footprint=(3, 3), hp=1600, cost=0, build_time=0, power=0, sight=10,
                          garrison=12, sellable=False, counts_for_victory=False,
                          description="Fortified tower block: holds 12 infantry that shoot "
                                      "out of it."),
    # old-world landmarks (section 46): garrison sites on generator 4 maps,
    # never built; the holder (the side whose infantry is inside) gets a bonus
    "garrison_military": dict(footprint=(3, 3), hp=3000, cost=0,
                              build_time=0, power=0, sight=10, garrison=12,
                              weapons=("base_mg",), sellable=False, buildable=False,
                              counts_for_victory=False,
                              description="Old military base: holds 12 infantry and fires "
                                          "its own mounted autocannon while held. The first "
                                          "side to take it finds a loot cache of oil."),
    "garrison_station": dict(footprint=(4, 2), hp=1500, cost=0,
                             build_time=0, power=0, sight=9, garrison=10, sellable=False,
                             buildable=False, counts_for_victory=False,
                             description="Train station: holds 10 infantry. While held, "
                                         "the holder's ground units drive faster on the "
                                         "old railways."),
    "garrison_airport": dict(footprint=(4, 2), hp=1500, cost=0,
                             build_time=0, power=0, sight=12, garrison=6, sellable=False,
                             buildable=False, counts_for_victory=False, rearms_aircraft=True,
                             description="Old airport: holds 6 infantry. While held, the "
                                         "holder's helicopters land on it to rearm and are "
                                         "repaired there for free."),
    "garrison_hospital": dict(footprint=(4, 3), hp=1400, cost=0,
                              build_time=0, power=0, sight=8, garrison=8, sellable=False,
                              buildable=False, counts_for_victory=False,
                              description="Old hospital: holds 8 infantry. While held, the "
                                          "holder's infantry nearby and inside heals."),
    "garrison_nuclear": dict(footprint=(3, 3), hp=2000, cost=0,
                             build_time=0, power=0, sight=8, garrison=5, sellable=False,
                             buildable=False, counts_for_victory=False,
                             description="Nuclear plant: holds 5 infantry. Its radiation "
                                         "hurts every ground unit nearby. A bulldozer can "
                                         "take uranium from it: +200 energy for good per "
                                         "load delivered to a main building or power plant."),
    "science_center": dict(footprint=(3, 3), hp=1200, cost=3000, build_time=24, power=-50,
                           sight=6, prereqs=("vehicle_factory",),
                           researches=("cannon_150mm", "drill_improvement", "recon_drop",
                                       "trophy_system", "napalm", "heavy_armor", "dozer_blade",
                                       "hollow_point", "uranium_ammo", "advanced_shells",
                                       ),
                           description="Researches upgrades. Research halts while it is "
                                       "disabled or the base is low on power. "
                                       "Requires {vehicle_factory}."),
    # -- faction update (Coalition only) ----------------------------------------
    "missile_launcher": dict(footprint=(2, 2), hp=900, cost=2000, build_time=30, power=-60,
                             sight=5, prereqs=("science_center",), abilities=("missile",),
                             missile=MissileDef(), factions=("coalition",),
                             description="Cruise missile: buy one for 3500 oil, it loads for "
                                         "5 min, then strike any spot you can see - or a unit "
                                         "a sniper designates (the missile tracks it). "
                                         "Destroys a {power_plant}, {heliport} or "
                                         "{repair_station} in one hit. Requires "
                                         "{science_center}."),
}

#: every building role the simulation knows (incl. roles still waiting for models)
ALL_BUILDING_ROLES = tuple(_BUILDING_BASE)
# order in which the bulldozer build menu lists buildings (before the
# PENDING_MODEL_ROLES filter below)
_CONSTRUCTION_ORDER = ("power_plant", "refinery", "oil_rig", "barracks", "light_tower",
                       "vehicle_factory", "heliport", "com_station", "repair_station",
                       "cannon_tower", "flak_tower", "science_center", "missile_launcher",
                       "airfield", "main_building", "concrete_wall", "oil_reservoir", "harbor",
                       "sea_oil_rig", "sea_wall")

#: Roles whose 3D models / icons the GFX owner still has to add
#: (``models.py``).  Such roles are fully defined (``unit_def`` /
#: ``building_def`` work, the simulation builds, trains and runs them), but are
#: kept out of the role tuples the renderer pre-renders and the HUD shows
#: (``UNIT_ROLES``, ``BUILDING_ROLES``, ``CONSTRUCTION_MENU``,
#: ``BuildingDef.produces``).  Every role of feature update 3 has its models;
#: the faction update's roles wait for theirs (GFX: add the models for the
#: faction that has them - see ``unit_available`` / ``building_available`` -
#: then clear this tuple).
PENDING_MODEL_ROLES: Tuple[str, ...] = ()

UNIT_ROLES = tuple(r for r in ALL_UNIT_ROLES if r not in PENDING_MODEL_ROLES)
BUILDING_ROLES = tuple(r for r in ALL_BUILDING_ROLES if r not in PENDING_MODEL_ROLES)
CONSTRUCTION_MENU = tuple(r for r in _CONSTRUCTION_ORDER if r not in PENDING_MODEL_ROLES)

#: old-world landmarks (section 46): the same names for both factions
_LANDMARK_NAMES = dict(garrison_military="Old Military Base", garrison_station="Train Station",
                       garrison_airport="Old Airport", garrison_hospital="Old Hospital",
                       garrison_nuclear="Nuclear Plant")

_BUILDING_NAMES = {
    "coalition": dict(main_building="Command Center", power_plant="Power Plant",
                      refinery="Refinery", oil_rig="Oil Rig", barracks="Barracks",
                      light_tower="Light Tower", vehicle_factory="Factory",
                      heliport="Heliport", com_station="Com Station",
                      repair_station="Repair Depot", cannon_tower="Cannon Tower",
                      flak_tower="Flak Tower", concrete_wall="Concrete Wall",
                      science_center="Science Center", oil_reservoir="Oil Reservoir",
                      missile_launcher="Cruise Missile Launcher", harbor="Main Dock",
                      airfield="Airfield",
                      sea_oil_rig="Sea Oil Rig", sea_wall="Concrete Sea Wall",
                      garrison_low="Watch Post", garrison_mid="Fortified House",
                      garrison_high="Bunker Tower", **_LANDMARK_NAMES),
    "raiders": dict(main_building="Stronghold", power_plant="Scrap Generator",
                    refinery="Crude Refinery", oil_rig="Oil Derrick", barracks="Raider Camp",
                    light_tower="Lamp Tower", vehicle_factory="Chop Shop",
                    heliport="Rotor Pad", com_station="Junk Radio",
                    repair_station="Grease Pit", cannon_tower="Thumper Tower",
                    flak_tower="Sky Shredder", concrete_wall="Scrap Wall",
                    science_center="Tinker Lab", missile_launcher="Scrap Missile Rack",
                    oil_reservoir="Fuel Tank", harbor="Scrap Dock", airfield="Scrap Airfield",
                    sea_oil_rig="Sea Derrick", sea_wall="Scrap Sea Wall",
                    garrison_low="Lookout Shack", garrison_mid="Scrap Fort",
                    garrison_high="Junk Citadel", **_LANDMARK_NAMES),
}

#: "dual" buildings that cost the same in the water (section 72: the oil depot)
_NO_WATER_SURCHARGE = ("oil_reservoir",)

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
            kw["repair_value"] = _round_cost(kw.get("repair_value", 0) * cost_m)
            if kw.get("water_mode") == "dual" and role not in _NO_WATER_SURCHARGE:
                kw["naval_cost"] = kw["cost"] + WATER_TOWER_EXTRA    # (section 69)
            kw["available"] = fid in kw.pop("factions", FACTION_IDS)
            if fid == "raiders" and role == "light_tower":    # section 39: a flame cannon
                kw["weapons"] = ("tower_flame",)
                kw["description"] = ("Search-light tower: wide vision and a flame cannon. "
                                     "Hotter than an autocannon against infantry and light "
                                     "vehicles, but a shorter range and no help against aircraft. "
                                     "Needs no energy.")
            kw["produces"] = tuple(r for r in kw.get("produces", ())
                                   if r not in PENDING_MODEL_ROLES
                                   and fid in _UNIT_BASE[r].get("factions", FACTION_IDS))
            if fid == "coalition" and role == "light_tower":   # section 102: hits aircraft too
                kw["cost"] = kw["cost"] + 100
                kw["hp"] = round(kw["hp"] * 1.30)
            kw["researches"] = tuple(u for u in kw.get("researches", ())
                                     if fid in _UPGRADE_BASE[u].get("factions", FACTION_IDS))
            kw["description"] = _faction_text(fid, kw.get("description", ""))
            out[(fid, role)] = BuildingDef(role=role, faction=fid,
                                           name=_BUILDING_NAMES[fid][role], **kw)
    return out


def building_def(faction: str, role: str) -> BuildingDef:
    return BUILDINGS[(faction, role)]


# ---------------------------------------------------------------------------
# Economy / misc tuning
# ---------------------------------------------------------------------------

#: 3500 since the refinery costs 2000 (section 14): the opening (power plant,
#: refinery, rig, barracks) is as affordable as before
STARTING_OIL = 3500
#: offshore oil (generator 4): the lake around a sea field has at least this many tiles
#: and a field keeps this far (tiles) from every start
SEA_LAKE_MIN = 60
SEA_FIELD_KEEP = 14
#: rich oil fields (map generator 8, section 109; ``OilField.rich``): the contested ones in
#: the middle of the map hold more oil and a rig pumps it faster
RICH_FIELD_RESERVE_MULT = 2.0
RICH_FIELD_PUMP_MULT = 1.5
OIL_FIELD_RESERVE = 30000        # oil per field before it runs dry (25 min for one rig)
#: the field of view reaches at least the longest weapon range x this (5% further)
SIGHT_RANGE_MARGIN = 1.05
HARVEST_LOAD_RATE = 100.0        # oil / s loaded at a rig

# -- oil barrels (loose barrels lying around the map) ---------------------------
#: a harvester that drives up to one takes its oil at once (no refinery trip)
BARREL_OIL = (200, 1000)         # oil in a barrel: random, multiples of 10
# naval update 2 (section 51): sea mines and the U-Boat's dive
MINE_DAMAGE = 260.0              # blast on every ship in range
# (both measured from the mine to the ship's hull, section 91)
MINE_BLAST = 3.0                 # tiles
MINE_TRIGGER = 2.0               # tiles: proximity fuse, an enemy ship this close sets it off
MINE_ARM_TIME = 2.0              # s after laying
MINE_STOCK = 3                  # mines a Corvette carries; it reloads at an own Main Dock
MINE_MAX_PER_SHIP = MINE_STOCK  # (old name)
MINE_RELOAD_TIME = 2.5          # s per mine while it lies at the Main Dock
MINE_COOLDOWN = 3.0              # s between two mines of one corvette
# -- naval update 3 (ARCHITECTURE.md section 69) ----------------------------------
MINE_RELOAD_COST = 500           # oil per mine reloaded at the Main Dock (waits without oil)
#: the Corvette's module (``Unit.ship_module``): "mining" (mines) or "aux" (a tank on deck)
SHIP_MODULES = ("mining", "aux")
#: vehicles a Corvette in Auxiliary mode carries on its stern, and the weapons each
#: lends it: the Longbow's AA rocket and its designated-only ground rocket (designated
#: aircraft are hit by the AA rocket, with the designated bonus), the Bastion's cannon
DECK_WEAPONS = {"rocket_truck": ("tank_rocket_aa", "tank_rocket_dz_ground"),
                "heavy": ("heavy_cannon",)}
CRANE_SHIP_REPAIR_RANGE = 3.0    # tiles: a Constructor support ship repairs ships this near
CRANE_SHIP_REPAIR_COST = 0.25    # oil per hp = ship price / ship max hp * this (as the dock)
SUB_SURFACE_TIME = 2.0           # s to come up / to dive
SUB_AUTO_DIVE = 7.0              # s without a target on the surface, then it dives again
BARREL_HP = 35.0                 # a bullet burst, a shell or any blast sets it off
BARREL_PICKUP = 20.0             # px from the barrel to the harvester's rim
#: barrels per map: about one per 1100 tiles, in point-mirrored pairs
BARREL_PER_TILE = 1.0 / 1100.0
BARREL_KEEP_CLEAR = 13.0         # tiles around every start: no barrels
#: neutral fortified ruins (section 22): how many (low, mid, high) per map width
#: and how far (tiles) they stay from every start
SITE_QUOTA = {64: (2, 1, 1), 96: (3, 2, 1), 128: (4, 3, 2), 160: (6, 4, 3), 196: (8, 6, 4)}
SITE_KEEP_CLEAR = 14.0
BARREL_FIRE_FUSE = 1.5           # s a barrel may stand in a burning field
BARREL_BLAST_RADIUS = 2.6        # tiles for a full barrel (1000 oil)
BARREL_BLAST_MIN_RADIUS = 1.1    # tiles for the smallest one
BARREL_BLAST_DAMAGE = 230.0      # at the centre of a full barrel; linear falloff
HARVEST_UNLOAD_RATE = 150.0      # oil / s unloaded at a refinery
FUEL_PLANE_RATE = 60.0           # oil / s a tanker pumps into a plane in the open (section 97)
FUEL_PLANE_RANGE = 0.8           # tiles between the two

# -- plateaus / high ground (generator 4 maps, ARCHITECTURE.md section 45) ----
MAX_TERRAIN_LEVEL = 2
ELEV_RANGE_BONUS = 0.15     # +range per level the shooter stands above a ground target
ELEV_SIGHT_BONUS = 0.15     # +sight per level the viewer stands on
ELEV_RANGE_MULT = tuple(1.0 + ELEV_RANGE_BONUS * k for k in range(MAX_TERRAIN_LEVEL + 1))
ELEV_SIGHT_MULT = tuple(1.0 + ELEV_SIGHT_BONUS * k for k in range(MAX_TERRAIN_LEVEL + 1))


def elev_range_mult(shooter_level: int, target_level: int) -> float:
    """Range factor of a shooter on ``shooter_level`` against a ground target
    on ``target_level`` (levels < 0: air layer, no bonus)."""
    d = shooter_level - target_level
    if d <= 0 or target_level < 0 or shooter_level < 0:
        return 1.0
    return ELEV_RANGE_MULT[min(d, MAX_TERRAIN_LEVEL)]


# -- old-world landmarks (generator 4 maps, ARCHITECTURE.md section 46) --------
LANDMARK_KINDS = ("military", "station", "airport", "hospital", "nuclear")
#: core footprint (garrison site, building role "garrison_<kind>") per kind
LANDMARK_FOOTPRINT: Dict[str, Tuple[int, int]] = {
    "military": (3, 3), "station": (4, 2), "airport": (4, 2), "hospital": (4, 3),
    "nuclear": (3, 3)}
assert all(_BUILDING_BASE["garrison_" + k]["footprint"] == v for k, v in LANDMARK_FOOTPRINT.items())
MILITARY_LOOT = 1500            # oil, once, to the first player that takes the base
HOSPITAL_RADIUS = 6.0           # tiles from the footprint edge
HOSPITAL_HEAL = 4.0             # hp/s, own infantry nearby
HOSPITAL_HEAL_INSIDE = 8.0      # hp/s, the garrison
HOSPITAL_EVERY = 0.5            # s between heal passes
HOSPITAL_PULSE = 1.0            # s between "hospital_heal" events
AIRPORT_REPAIR = 0.02           # share of max hp per s for own aircraft landed on it
RAIL_HOLDER_MULT = 1.25         # station holder's ground units on railway tiles
RAD_RADIUS: Dict[int, float] = {64: 4.5, 96: 5.0, 128: 6.0, 160: 6.0, 196: 6.0}
RAD_CORE = 0.4                  # full strength inside RAD_CORE * radius
RAD_DPS: Dict[str, float] = {"infantry": 8.0, "light": 6.0, "medium": 5.0, "heavy": 3.0}
RAD_PATH_COST = 3.0             # extra A* cost per tile inside the zone (core x2)
RAD_EVENT_GAP = 10.0            # s between "radiation" warnings per player
CRATE_RAD_RADIUS = 1.5          # tiles around a dropped uranium crate (DPS x 0.5)
URANIUM_PER_SITE = 3
URANIUM_LOAD_TIME = 8.0         # s at the site
URANIUM_PICKUP_TIME = 2.0       # s for a dropped crate
URANIUM_ENERGY = 200            # permanent energy per delivered load (stacks)
URANIUM_SPEED_MULT = 0.8        # a loaded bulldozer drives slower
URANIUM_REACH = 2.0             # tiles from the delivery building
URANIUM_TARGET_ROLES = ("main_building", "power_plant")


# -- bridges (generator 2 maps, ARCHITECTURE.md section 32) -------------------
#: neutral: anybody's explosives wear them down, anybody's bulldozer rebuilds
BRIDGE_HP_PER_TILE = 200.0       # max hp of a bridge = this x its deck tiles
BRIDGE_COLLAPSE_DELAY = 0.6      # s from 0 hp until the deck falls (crumble)
BRIDGE_REBUILD_TIME_PER_TILE = 3.0   # s per deck tile for one bulldozer
BRIDGE_REBUILD_COST_PER_TILE = 40.0  # oil per deck tile, paid as the work goes on
#: a full 0 -> max hp repair of a standing bridge costs this x the rebuild cost
BRIDGE_REPAIR_COST = 0.35
BRIDGE_REPAIR_RATE = 60.0        # hp / s one bulldozer restores on a standing bridge
#: s between two "bridge_damaged" events of one bridge
BRIDGE_DAMAGED_EVENT_GAP = 1.0
#: damage multiplier per warhead on a bridge (others: the "building" column of
#: DAMAGE_TABLE): bullets, flames and the blade do nothing to the concrete
BRIDGE_WARHEAD_MULT: Dict[str, float] = {"mg": 0.0, "sniper": 0.0, "flame": 0.0,
                                         "fire": 0.0, "firebomb": 0.0, "ram": 0.0, "autocannon": 0.1, "ap": 0.1,
                                         "flak": 0.1}


def bridge_damage_multiplier(warhead: str) -> float:
    """Damage multiplier of ``warhead`` on a bridge deck."""
    if warhead in BRIDGE_WARHEAD_MULT:
        return BRIDGE_WARHEAD_MULT[warhead]
    return damage_multiplier(warhead, "building")

#: consumption > production (section 114): vehicles, aircraft and ships are built, and ammunition
#: and fuel resupplied, three times slower; repair stations and airfields do not repair
LOW_POWER_PRODUCTION_FACTOR = 1.0 / 3.0
LOW_POWER_RESUPPLY_FACTOR = 1.0 / 3.0
#: ... and a deep field below this share of its reserve cannot be pumped
LOW_POWER_DEEP_FIELD_MIN = 0.5
MAX_QUEUE = 10                   # production queue length per building
QUEUE_BATCH = 5                  # units queued by one Shift-click on a production button
HELI_ALTITUDE = 48               # px (world z) cruising altitude for aircraft

# -- content update tuning -------------------------------------------------
MISSILE_MARK_AFTER = 3.0         # s a cruise missile's target mark stays after the impact
LOW_POWER_MISSILE_FACTOR = 0.5   # cruise missile loading speed on low power (keeps running)
PAD_ALTITUDE = 1                 # px: helicopter height while reloading / repairing on a pad (skids touch down)
HOOK_ALTITUDE = 26               # px: heavy helicopter height while hooking / setting down
CARRY_HANG_Z = 50                # px a carried vehicle hangs below its helicopter (draw z)
CARRY_ALTITUDE = 62              # px: heavy helicopter height while carrying a vehicle
BOMB_FALL_TIME = 0.7             # s from release to impact
CHUTE_TIME = 3.0                 # s a paratrooper floats down (section 89)
CHUTE_SPACING = 0.9              # tiles between two jumpers of a fly-by
BOMB_LEAD_PX = 14.0              # bombs are released this far before their drop point

# AI economy bonus per difficulty (multiplies oil delivered to AI refineries)
AI_INCOME_MULT = {"easy": 0.75, "normal": 1.0, "hard": 1.3}

# --- weather: sandstorm (option "sandstorm", ARCHITECTURE.md section 27) ------
STORM_DURATION = 120.0            # s a sandstorm rages
STORM_WARNING = 30.0              # s of warning before it hits (land the aircraft!)
STORM_FIRST = (420.0, 660.0)      # s game time of the first storm (uniform)
STORM_INTERVAL = (540.0, 900.0)   # s from the end of a storm to the next one
STORM_RAMP = 6.0                  # s the visuals fade in / out
STORM_SIGHT_MULT = 0.5            # sight of units and buildings (not storm_immune)
STORM_MARK_RANGE_MULT = 0.5       # sniper designation / mark range
STORM_RANGE_MULT = 0.5            # weapon range of units and buildings (not storm_immune): no one
                                  # shoots further than the dust lets them see
STORM_MISSILE_SCATTER = 1.5       # x missile splash: max miss distance of a cruise missile
STORM_MARK_SPREAD_MULT = 2.0      # artillery shells into a sniper mark spread this much more
STORM_SALVO_SCATTER_MULT = 2.0    # ... and the radius a rocket salvo scatters over (range unchanged)
STORM_CRASH_CHANCE = 0.15         # an aircraft caught in the air crashes ...
STORM_DAMAGE_CHANCE = 0.45        # ... or lands hard (heavy damage) ...
STORM_DAMAGE_FRAC = (0.35, 0.65)  # ... losing this share of its max hp (else lands safely)

# -- feature update 3 tuning (ARCHITECTURE.md section 10) -------------------
#: every player's units next to the main building, per faction (section 15:
#: "a buggy is always available at the start" - the Coalition's is the Patrol Jeep)
START_UNITS: Dict[str, Tuple[str, ...]] = {"coalition": ("bulldozer", "patrol_jeep"),
                                           "raiders": ("bulldozer", "buggy")}


def start_units(faction: str) -> Tuple[str, ...]:
    """The start units of ``faction`` (``START_UNITS``)."""
    return START_UNITS.get(faction, ("bulldozer",))


WALL_ROLE = "concrete_wall"      # the building role cmd_build_wall places
SEA_WALL_ROLE = "sea_wall"       # ... for a support ship's crane (section 69)
SELL_RATIO = 0.8                 # buildings: refund of the price paid
UNIT_SELL_RATIO = 0.8            # units sold on a repair station pad: refund of the price
BUILDING_REPAIR_COST = 0.35      # a full 0 -> max hp bulldozer repair costs this
                                 # fraction of the building's price (BuildingDef.value)
WALL_MAX_SEGMENTS = 24           # segments of one dragged wall line
OFFSHORE_RESERVE_MULT = 2.0       # offshore fields hold 100% more oil than a (deep) land field
DEEP_FIELD_SHARE = 0.5           # share of the oil fields that are "deep" (see mapgen)
RESEARCH_REFUND = 1.0            # cancelled research: refund share of its cost
CRUSH_REACH = 0.8                # crush when centres are closer than (r_vehicle + r_inf) * this
LAND_HOVER_TILES = 2.5           # helicopters waiting for a busy pad hover this far from it
SELL_CONFIRM_TIME = 3.0          # s the UI's SELL button waits for the confirming click

# -- faction update tuning (ARCHITECTURE.md section 11) ----------------------
#: damage per second of a burning field of intensity 1 by armour class (own
#: units burn too): infantry heavy, light vehicles severe, medium moderate,
#: heavy armour little (but slowed), buildings small, aircraft none
FIRE_DPS: Dict[str, float] = dict(infantry=30.0, light=24.0, medium=10.0, heavy=3.0,
                                  building=6.0, air=0.0)
#: speed factor of ground units of these armour classes while in a fire
FIRE_SLOW: Dict[str, float] = dict(heavy=0.5)
FIRE_STACK_CAP = 1.5             # overlapping fields add up to at most this intensity
FIRE_PATH_COST = 8.0             # extra A* cost of a burning tile (detour of up to 8 tiles)
FIRE_REPATH_MIN = 4.0            # s: fields burning at least this long re-path units
FIRE_MAX_FIELDS = 160            # cap of simultaneous fields (oldest patches go first)
FIRE_ESCAPE_TILES = 5            # idle units look this far for a spot out of the fire
RIG_BURN_DPS = 40.0              # damage per second a burning oil rig takes itself

# -- artillery rework tuning (ARCHITECTURE.md section 13) ---------------------
#: tiles from an own harbor's footprint within which ships are repaired and an
#: oil tanker may change its mode
HARBOR_REACH = 7
LANDED_ALTITUDE = 3              # px: a transport landed in the field (loading / unloading)
BOARD_REACH = 0.9                # tiles from a landed transport's edge at which infantry boards
#: transport boat (section 52): slots a ground vehicle takes of the boat's
#: ``troop_capacity`` (an infantry unit takes 1)
BOAT_VEHICLE_SLOTS = 4
#: tiles from the boat's edge at which units on the shore get in
BOAT_BOARD_REACH = 1.5
#: tiles around the units / the unload point searched for a shore berth
BOAT_PICKUP_SEARCH = 30
#: a boat "touches a shore" (UNLOAD where it is) when a land tile's centre lies
#: within this many tiles of its centre (a berth next to land: 1 - 1.41)
BOAT_SHORE_REACH = 1.8
BOAT_UNLOAD_SEARCH = 8
BOARD_PATIENCE = 20.0            # s a landed transport waits for infantry that does not come
CARGO_DWELL = 0.5                # s a landed transport sits while its cargo gets in / out

# -- Patrol Jeep (ARCHITECTURE.md section 15) ------------------------------------
#: passengers bailing out of a destroyed Patrol Jeep lose this share of their
#: current hp (an Atlas' passengers die with it)
BAIL_OUT_HP_LOSS = 0.5

# -- balance tweaks (ARCHITECTURE.md section 14) ---------------------------------
#: harvesters scooping a SHALLOW field directly (no rig) load at this share of
#: ``HARVEST_LOAD_RATE`` (0.5: it takes 100 % longer)
FIELD_LOAD_FACTOR = 0.5
#: without a rig only this share of a field's capacity can be extracted: once
#: its reserve is below (1 - share) x capacity harvesters cannot scoop it any
#: more (oil pumped by rigs counts too); a rig still pumps the rest
SURFACE_OIL_SHARE = 0.3
#: a sniper designates (laser-marks) enemy ground units for the cruise missile
#: within this multiple of its weapon range (section 14)
DESIGNATE_RANGE_MULT = 1.2
#: a designating sniper that follows its target closes in to this share of
#: the designation range before it stops again
DESIGNATE_FOLLOW_STOP = 0.8
#: ammo-limited units (the Hawk) never auto-target what their weapons hurt
#: less than this (heavy armour, buildings): explicit attack orders still do
AMMO_MIN_EFF = 0.3


# ---------------------------------------------------------------------------
# Upgrades (science center / barracks research)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UpgradeDef:
    """A one-time upgrade a player buys at a ``researched_at`` building.

    Effects are generic: every unit / building whose role is in ``roles``
    gets the multipliers (all its weapons), ``pump_mult`` applies to rigs of
    ``roles`` on deep oil fields only, and ``unlocks`` names abilities of the
    affected units that need the upgrade (``"scanner"``, ``"trophy"``).
    """
    id: str
    name: str
    cost: int
    time: float                    # research seconds (halted while disabled / low power)
    researched_at: str             # building role that offers it
    requires: Tuple[str, ...] = ()  # completed building roles needed to start it
    description: str = ""
    roles: Tuple[str, ...] = ()     # unit / building roles it affects
    damage_mult: float = 1.0       # weapon damage of ``roles``
    range_mult: float = 1.0        # weapon range of ``roles``
    heal_mult: float = 1.0         # hp healed per tick (medics)
    heal_speed_mult: float = 1.0   # heal ticks per second (medics)
    pump_mult: float = 1.0         # oil pumped by rigs of ``roles`` on deep fields
    unlocks: Tuple[str, ...] = ()  # abilities of ``roles`` it unlocks
    # -- faction update --------------------------------------------------------
    fire_damage_mult: float = 1.0  # damage of every burning field the owner starts
    fire_duration_mult: float = 1.0  # burn time of those fields and of burning rigs
    shell_speed_mult: float = 1.0    # flight speed of the shells of ``roles`` (150mm Cannon)
    available: bool = True         # this faction can research it (``factions`` of the base)
    # -- artillery rework (ARCHITECTURE.md section 13) ----------------------------
    armor_mult: float = 1.0        # damage taken by ``roles`` (heavy armor: 0.6)
    ram_mult: float = 1.0          # ram (blade) damage of ``roles``
    front_mult: float = 1.0        # damage taken from the front arc by ``roles`` (dozer blade)
    #: per-role override of ``armor_mult`` (("heavy", 0.9),): the Scrap Crawler gets less than the dozer
    armor_by_role: Tuple[Tuple[str, float], ...] = ()
    # -- section 35 ---------------------------------------------------------------
    #: damage of weapons with these warheads (("mg", 1.1), ...); ``roles`` may be ("*",)
    warhead_mult: Tuple[Tuple[str, float], ...] = ()
    #: damage dealt BY ``roles`` to targets of these armour classes (("heavy", 1.4), ...)
    vs_armor: Tuple[Tuple[str, float], ...] = ()
    # -- section 75 -----------------------------------------------------------------
    speed_mult: float = 1.0        # move speed of ``roles`` (Special Force Training: +10 %)


#: every infantry role (the roles Special Force Training affects)
_INFANTRY_ROLES = tuple(r for r, b in _UNIT_BASE.items() if b["category"] == "infantry")

_UPGRADE_BASE = {
    "cannon_150mm": dict(cost=2500, time=60.0, researched_at="science_center",
                         roles=("cannon_tower", "heavy", "cannon_truck", "corvette"),
                         damage_mult=1.25, range_mult=1.2, shell_speed_mult=1.15,
                         factions=("coalition",),
                         description="+25 % damage, +20 % range and 15 % faster shells for the "
                                     "{cannon_tower}, the heavy tank and the artillery."),
    "drill_improvement": dict(cost=3000, time=45.0, researched_at="science_center",
                              roles=("oil_rig",), pump_mult=1.6,
                              description="{oil_rig}s on deep oil fields pump 60 % more "
                                          "oil."),
    "recon_drop": dict(cost=800, time=40.0, researched_at="science_center",
                       factions=("coalition",),
                       roles=("light_heli",), unlocks=("scanner",),
                       description="Each Hawk carries one recon scanner box: dropped on a "
                                   "spot it reveals the area for 2 min. Reloaded on a "
                                   "{heliport}."),
    "medic_training": dict(cost=600, time=30.0, researched_at="barracks",
                           requires=("science_center",), roles=("medic",),
                           heal_mult=1.6, heal_speed_mult=1.4, factions=("coalition",),
                           description="Medics heal 60 % more per tick and 40 % faster. "
                                       "Requires a {science_center}."),
    # Coalition only since the balance tweaks (section 14)
    # section 69: 3000, and it also protects the ships (no fortify needed there)
    "trophy_system": dict(cost=3000, time=50.0, researched_at="science_center",
                          roles=("heavy", "cannon_truck", "corvette", "oil_tanker",
                                 "landing_craft"), unlocks=("trophy",),
                          factions=("coalition",),
                          description="Fortified heavy tanks and artillery, and every "
                                      "Corvette, Support Ship and Landing Craft, shoot down "
                                      "an incoming rocket, then reload for 3 s."),
    # -- faction update (Raiders only) ------------------------------------------
    "napalm": dict(cost=1200, time=45.0, researched_at="science_center",
                   roles=("flamethrower", "catapult_truck", "flame_tank", "light_tower", "bomber"), fire_damage_mult=1.4,
                   fire_duration_mult=1.5, factions=("raiders",),
                   description="Sticky fuel: fires started by flamethrowers, barrel "
                               "catapults, Fire Bombers and burning oil rigs do 40 % more damage and burn "
                               "50 % longer."),
    # -- artillery rework (Raiders only) --------------------------------------------
    "heavy_armor": dict(cost=1000, time=40.0, researched_at="science_center",
                        roles=("bulldozer", "heavy"), armor_mult=0.6, ram_mult=1.5,
                        armor_by_role=(("heavy", 0.9),),
                        unlocks=("ram_light",), factions=("raiders",),
                        description="Welded plates for every bulldozer: 40 % less damage "
                                    "taken, +50 % ram damage vs buildings, and the blade can "
                                    "also attack light vehicles. Scrap Crawlers get 10 % less "
                                    "damage taken."),
    # -- tank destroyer / dozer blade ----------------------------------------------------
    "tank_destroyer": dict(cost=1200, time=45.0, researched_at="heliport",
                           roles=("light_heli",), unlocks=("td",), factions=("coalition",),
                           description="Rocket racks for the Hawk: on a {heliport} pad it "
                                       "switches to TANK DESTROYER mode - 10 rockets for "
                                       "ground targets only (no machine gun, no scanner "
                                       "drop). At a sniper-designated target the rockets "
                                       "do 20 % more damage and reach 50 % further."),
    "dozer_blade": dict(cost=1000, time=40.0, researched_at="science_center",
                        roles=("heavy",), front_mult=0.4, factions=("raiders",),
                        description="A welded dozer blade on the front of the Scrap Crawler "
                                    "(the tank with the two rocket pods): shots from the "
                                    "front do 60 % less damage."),
    # -- section 35 -------------------------------------------------------------------
    "hollow_point": dict(cost=1500, time=90.0, researched_at="science_center",
                         roles=("heavy",), factions=("raiders",),
                         vs_armor=(("heavy", 1.4), ("medium", 1.15)),
                         description="Hollow-point rocket loads for the Scrap Crawler (the tank "
                                     "with the two rocket pods): 40 % more damage to heavy "
                                     "armour, 15 % more to medium, none to light armour."),
    "uranium_ammo": dict(cost=1800, time=75.0, researched_at="science_center",
                         roles=("*",), factions=("raiders",),
                         warhead_mult=(("mg", 1.1), ("autocannon", 1.1), ("cannon", 1.1),
                                       ("shellcannon", 1.1)),
                         description="Depleted-uranium rounds: +10 % damage for every machine "
                                     "gun and cannon of the Rust Raiders."),
    # section 75: every infantry unit of both factions
    "special_forces": dict(cost=2500, time=90.0, researched_at="barracks",
                           requires=("com_station",),
                           roles=_INFANTRY_ROLES, speed_mult=1.10, range_mult=1.10,
                           factions=("coalition",),
                           description="Elite drill for all infantry: they move 10 % faster "
                                       "and their weapons reach 10 % further (the mortar "
                                       "too; sight is unchanged). "
                                       "Requires a {com_station}."),
    "sea_mines": dict(cost=3000, time=90.0, researched_at="harbor",
                      requires=("science_center",),
                      roles=("corvette",), unlocks=("mine",),
                      factions=("coalition",),
                      description="The Corvette can lay sea mines (MINE button), up to 3 per "
                                  "ship, one at a time. Mines are invisible to the enemy, "
                                  "blow up when an enemy ship comes within 2 tiles - U-Boats "
                                  "included - and show up under radar detection. "
                                  "Requires a {science_center}."),
    # section 100
    "deck_rocket": dict(cost=3000, time=90.0, researched_at="harbor",
                        requires=("science_center",),
                        roles=("u_boat",), unlocks=("deck_rocket",), factions=("raiders",),
                        description="A launcher on the deck of every submarine: on the surface "
                                    "it also fires a guided rocket at ground and air targets, "
                                    "as far as a fortified Artillery reaches. "
                                    "Requires a {science_center}."),
    "flares": dict(cost=1000, time=40.0, researched_at="airfield",
                   roles=("gunship", "bomber", "light_heli"), unlocks=("flares",), factions=("raiders",),
                   description="Flares decoy incoming rockets by themselves: 2 for every "
                               "Gunship, 1 for every Fire Bomber and Vulture Copter. "
                               "Each reloads in 20 s."),
    "advanced_shells": dict(cost=2500, time=75.0, researched_at="science_center",
                            roles=("cannon_truck", "corvette"), unlocks=("shells",),
                            factions=("coalition",),
                            description="The Artillery can switch its shells (SHELL button). "
                                        "Blast shells: +15 % blast damage, +10 % blast radius. "
                                        "Long-range shells: "
                                        "+50 % range, 15 % less damage, no blast, more precise "
                                        "at a sniper mark and 3x the mark reach (ships: 1.5x)."),
}

#: upgrade ids in menu order
UPGRADE_IDS = tuple(_UPGRADE_BASE)

_UPGRADE_NAMES = {
    "coalition": dict(cannon_150mm="150mm Cannon", drill_improvement="Drill Improvement",
                      recon_drop="Recon Drop", medic_training="Advanced Medic Training",
                      trophy_system="Trophy System", napalm="Napalm",
                      heavy_armor="Heavy Armor", tank_destroyer="Tank Destroyer Kit",
                      dozer_blade="Dozer Blade", hollow_point="Hollow Point Load",
                      uranium_ammo="Uranium Ammunition", advanced_shells="Advanced Artillery Shells",
                      special_forces="Special Force Training", sea_mines="Sea Mines",
                      deck_rocket="Deck Rocket Launcher", flares="Flare Launcher"),
    "raiders": dict(cannon_150mm="Big Bore Barrels", drill_improvement="Deep Drill Bits",
                    recon_drop="Junk Scanner Drop", medic_training="Field Surgery",
                    trophy_system="Rocket Swatter", napalm="Napalm",
                    heavy_armor="Scrap Plating", tank_destroyer="Rocket Rack",
                    dozer_blade="Dozer Blade", hollow_point="Hollow Point Load",
                    uranium_ammo="Uranium Ammunition", advanced_shells="Advanced Artillery Shells",
                    special_forces="Special Force Training", sea_mines="Sea Mines",
                      deck_rocket="Deck Rocket Launcher", flares="Flare Launcher"),
}


#: per-faction upgrade texts: the Raiders have no artillery (section 14)
_UPGRADE_DESC = {
    ("raiders", "cannon_150mm"): "Not available to the Rust Raiders.",
    ("raiders", "trophy_system"): "Not available to the Rust Raiders.",
    ("raiders", "advanced_shells"): "Not available to the Rust Raiders.",
    ("raiders", "sea_mines"): "Not available to the Rust Raiders.",
    ("raiders", "special_forces"): "Not available to the Rust Raiders.",
    ("raiders", "medic_training"): "Not available to the Rust Raiders.",
    ("raiders", "recon_drop"): "Not available to the Rust Raiders.",
    ("coalition", "deck_rocket"): "Not available to the Iron Coalition.",
    ("coalition", "flares"): "Not available to the Iron Coalition.",
    ("coalition", "hollow_point"): "Not available to the Iron Coalition.",
    ("coalition", "uranium_ammo"): "Not available to the Iron Coalition.",
}


def _build_upgrades() -> Dict[Tuple[str, str], UpgradeDef]:
    out = {}
    for fid in FACTION_IDS:
        for uid, base in _UPGRADE_BASE.items():
            kw = dict(base)
            kw["available"] = fid in kw.pop("factions", FACTION_IDS)
            kw["description"] = _faction_text(
                fid, _UPGRADE_DESC.get((fid, uid), kw.get("description", "")))
            out[(fid, uid)] = UpgradeDef(id=uid, name=_UPGRADE_NAMES[fid][uid], **kw)
    return out


UPGRADES: Dict[Tuple[str, str], UpgradeDef] = _build_upgrades()
BUILDINGS: Dict[Tuple[str, str], BuildingDef] = _build_buildings()
UNITS: Dict[Tuple[str, str], UnitDef] = _build_units()


def upgrade_def(faction: str, uid: str) -> UpgradeDef:
    return UPGRADES[(faction, uid)]


def upgrades_at(faction: str, role: str) -> List[UpgradeDef]:
    """Upgrades offered by building ``role`` (in ``researches`` order)."""
    return [UPGRADES[(faction, u)] for u in BUILDINGS[(faction, role)].researches]


# ---------------------------------------------------------------------------
# Faction availability (faction update, ARCHITECTURE.md section 11)
# ---------------------------------------------------------------------------

#: roles a faction can no longer train that may still exist in old saves
#: (they keep working and must stay renderable): the Raiders' snipers and
#: artillery, the Coalition's buggy (section 15)
LEGACY_UNIT_ROLES: Dict[str, Tuple[str, ...]] = {"coalition": ("buggy",),
                                                 "raiders": ("sniper", "cannon_truck")}


def unit_available(faction: str, role: str) -> bool:
    """Can ``faction`` train unit ``role`` at all (ignoring prerequisites)?"""
    d = UNITS.get((faction, role))
    return d is not None and d.available


def building_available(faction: str, role: str) -> bool:
    """Can ``faction`` construct / own building ``role`` at all?"""
    d = BUILDINGS.get((faction, role))
    return d is not None and d.available


def upgrade_available(faction: str, uid: str) -> bool:
    """Can ``faction`` research upgrade ``uid`` at all?"""
    d = UPGRADES.get((faction, uid))
    return d is not None and d.available


def faction_units(faction: str) -> Tuple[str, ...]:
    """``UNIT_ROLES`` (roles with models) that ``faction`` has."""
    return tuple(r for r in UNIT_ROLES if UNITS[(faction, r)].available)


def faction_buildings(faction: str) -> Tuple[str, ...]:
    """``BUILDING_ROLES`` (roles with models) that ``faction`` has."""
    return tuple(r for r in BUILDING_ROLES if BUILDINGS[(faction, r)].available)


def construction_menu(faction: str, naval: bool = False) -> Tuple[str, ...]:
    """The bulldozer's build menu of ``faction`` (``CONSTRUCTION_MENU`` order); with
    ``naval`` the menu of a support ship's crane: every building with a water mode (the
    sea rig, the "dual" cannon tower and oil depot, the Main Dock and the Refinery
    from the water next to them, section 72) and the sea wall."""
    out = []
    for r in CONSTRUCTION_MENU:
        b = BUILDINGS[(faction, r)]
        if not b.available:
            continue
        if (b.water_mode != "") if naval else (b.water_mode != "sea"):
            out.append(r)
    if naval:       # the crane's menu: sea rig, dock, refinery, depot, water tower, sea wall
        out.sort(key=lambda r: CRANE_MENU_ORDER.index(r) if r in CRANE_MENU_ORDER else 99)
    return tuple(out)


#: order of the support ship's crane menu (section 72)
CRANE_MENU_ORDER = ("sea_oil_rig", "harbor", "refinery", "oil_reservoir", "cannon_tower",
                    "sea_wall")


def faction_upgrades(faction: str) -> Tuple[str, ...]:
    """``UPGRADE_IDS`` that ``faction`` can research."""
    return tuple(u for u in UPGRADE_IDS if UPGRADES[(faction, u)].available)
