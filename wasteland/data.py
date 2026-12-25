"""Static game data: factions, weapons, units and buildings.

Everything here is plain data.  The stats of the weapons, units and buildings are
read from ``wasteland/assets/stats/*.json`` (section 116).  Look-ups:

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

from . import stats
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

#: weapons, units and buildings live in ``wasteland/assets/stats/*.json`` (section 116)
WEAPONS: Dict[str, WeaponDef] = {
    wid: stats.build(WeaponDef, raw, f"weapons.json: {wid}", id=wid)
    for wid, raw in stats.read("weapons").items()}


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


_RAW_UNITS = stats.read("units")
#: every unit role the simulation knows (incl. roles still waiting for models)
ALL_UNIT_ROLES = tuple(_RAW_UNITS.get("coalition", ()))

def _faction_text(fid: str, text: str) -> str:
    """Fill ``{building_role}`` placeholders with the faction's building names
    (descriptions say "Requires Factory" / "Requires Chop Shop")."""
    if "{" not in text:
        return text
    return text.format(**_BUILDING_NAMES[fid])


def _build_table(cls, name: str, raw: dict, roles: Tuple[str, ...]) -> dict:
    """{(faction, role): def} of one stats file; both factions need every role."""
    if set(raw) != set(FACTION_IDS):
        raise stats.StatsError(f"{name}.json: expected the factions {', '.join(FACTION_IDS)}")
    out = {}
    for fid in FACTION_IDS:
        odd = set(raw[fid]) ^ set(roles)
        if odd:
            raise stats.StatsError(f"{name}.json: {sorted(odd)[0]!r} is not there for both factions")
        for role in roles:
            where = f"{name}.json: {fid}.{role}"
            d = stats.build(cls, raw[fid][role], where, faction=fid, role=role)
            try:
                text = _faction_text(fid, d.description)
            except (KeyError, IndexError, ValueError) as e:
                raise stats.StatsError(f"{where}.description: bad placeholder {e}") from e
            out[(fid, role)] = replace(d, description=text)
    return out


def _check_links() -> None:
    """Every weapon, unit, building, upgrade and armour class the tables name must exist."""
    for wid, wp in WEAPONS.items():
        if wp.warhead not in DAMAGE_TABLE:
            raise stats.StatsError(f"weapons.json: {wid}.warhead: there is no {wp.warhead!r}")
    for name, table in (("units", UNITS), ("buildings", BUILDINGS)):
        for (fid, role), d in table.items():
            links = [("weapons", d.weapons, WEAPONS), ("prereqs", d.prereqs, ALL_BUILDING_ROLES),
                     ("armor", (d.armor,), ARMOR_TYPES)]
            if name == "units":
                links.append(("produced_at", d.produced_at, ALL_BUILDING_ROLES))
                if d.fortify is not None:
                    links.append(("fortify.fortified_weapons", d.fortify.fortified_weapons, WEAPONS))
                for key in ("salvo", "bomb_load"):
                    if getattr(d, key) is not None:
                        links.append((key + ".weapon", (getattr(d, key).weapon,), WEAPONS))
            else:
                free = tuple(u for u in (d.free_unit, d.water_free_unit) if u is not None)
                links += [("produces", d.produces, ALL_UNIT_ROLES), ("free_unit", free, ALL_UNIT_ROLES),
                          ("researches", d.researches, UPGRADE_IDS)]
                if d.missile is not None:
                    links.append(("missile.weapon", (d.missile.weapon,), WEAPONS))
            for key, ids, known in links:
                for x in ids:
                    if x not in known:
                        raise stats.StatsError(f"{name}.json: {fid}.{role}.{key}: there is no {x!r}")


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


_RAW_BUILDINGS = stats.read("buildings")
#: every building role the simulation knows (incl. roles still waiting for models)
ALL_BUILDING_ROLES = tuple(_RAW_BUILDINGS.get("coalition", ()))
#: building names per faction ({role} placeholders in the descriptions)
_BUILDING_NAMES = {fid: {r: b.get("name") for r, b in table.items()}
                   for fid, table in _RAW_BUILDINGS.items()}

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
_INFANTRY_ROLES = tuple(r for r, b in _RAW_UNITS.get("coalition", {}).items()
                        if b.get("category") == "infantry")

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
                         warhead_mult=(("mg", 1.1), ("autocannon", 1.1), ("cannon", 1.1)),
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
BUILDINGS: Dict[Tuple[str, str], BuildingDef] = _build_table(
    BuildingDef, "buildings", _RAW_BUILDINGS, ALL_BUILDING_ROLES)
UNITS: Dict[Tuple[str, str], UnitDef] = _build_table(UnitDef, "units", _RAW_UNITS, ALL_UNIT_ROLES)
_check_links()
assert all(BUILDINGS[("coalition", "garrison_" + k)].footprint == v for k, v in LANDMARK_FOOTPRINT.items())
#: id of the weapon, unit and building stats in use (multiplayer: all computers need the same)
STATS_ID = stats.fingerprint(stats.read("weapons"), _RAW_UNITS, _RAW_BUILDINGS)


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
