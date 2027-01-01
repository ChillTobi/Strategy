"""Computer opponent for Wasteland Command.

:class:`AIController` plays one side of the battle using exactly the same
interface as the human player: the public :class:`~wasteland.world.World`
queries and the ``cmd_*`` commands.  It never reads hidden information about
the enemy -- enemy entities are only "known" once they have been seen through
the fog of war (the only bonus is the economy multiplier
``data.AI_INCOME_MULT`` that the simulation applies on delivery).

The controller is split into four "brains" that run round-robin, one per
``think_interval / 4`` seconds, so the per-tick cost stays tiny:

``intel``       remember seen enemy buildings / units, detect attacks on own
                property (hp drops, enemies in the base) and decide threats.
``economy``     build order, building placement, bulldozers, harvesters.
``production``  trains dozers / harvesters / a counter-weighted army.
``military``    base defense, staging, scouting, attack waves, retreats.

All persistent state is plain JSON data (see :meth:`to_dict`).
"""
from __future__ import annotations

import math
import os
import random
import sys
import traceback
import zlib
from array import array
from collections import Counter, deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import data, gunship
from .entities import angdiff, gap, point_rect_dist
from .mapgen import OIL, WATER
from .mapgen import RAMP as _RAMP
from .pathfinding import MAX_EXPANSIONS
from .settings import SIM_DT, TILE

AI_SAVE_VERSION = 1

#: Difficulty profiles.  Times are in simulated seconds, distances in tiles.
PROFILES: Dict[str, dict] = {
    "easy": dict(
        think=1.2,              # seconds for one full think cycle (4 brains)
        first_attack=360.0,     # earliest first attack wave
        attack_interval=170.0,  # pause between waves
        wave_min=4,             # units in the first wave
        wave_growth=1,          # extra units per following wave
        wave_max=10,
        army_cap=12,            # combat units alive at once
        army_spill=False,       # banked oil stretches army_cap (ARMY_SPILL_OIL; not on easy)
        spend_rich=0,           # section 124, spare oil: 1 fewer cheap units, 2 dearer ones, more
                                # factories, a higher army cap sooner and the last upgrades
        rich_upgrades=0,        # ... so many of ``upgrades`` come from spare oil only
        keep_home=0,            # combat units that stay home during a wave
        queue_depth=1,          # production queue length the AI keeps filled
        towers=1,               # light towers in the base
        max_rigs=3,
        max_dozers=2,
        heliport_after=600.0,   # earliest time to build a heliport
        factory2_after=99999.0,
        retreat_hp=0.0,         # hp ratio below which wave units retreat (0 = never)
        wave_retreat=0.0,       # fraction of a wave left alive that triggers a recall
        smart_targets=False,
        recall_waves=False,
        jitter=30.0,
        # -- content update: com station, towers, repair, rocket trucks, heavy helis
        com_after=600.0,        # earliest com station (unlocks flak towers, rocket trucks)
        repair_after=900.0,     # earliest repair station
        cannon_towers=1,        # cannon towers on the enemy side of the base
        cannon_after=720.0,     # earliest cannon tower
        repair_rebuild=420.0,   # least time between losing a repair station and rebuilding it
        flak_towers=1,          # flak towers once enemy aircraft were seen
        repair_hp=0.35,         # hp ratio below which idle vehicles / helis get repaired
        salvo_min=3.5,          # least target value worth a rocket salvo
        heavy_helis=1,          # heavy helicopters (bombers) kept alive
        heavy_after=900.0,      # earliest heavy helicopter
        heavy_gap=420.0,        # least time between two heavy helicopter orders
        bomb_danger=45.0,       # air defence a bomber accepts (flight path included)
        bomb_pause=120.0,       # least time between two bomb runs
        ferry=False,            # heavy helicopters fly vehicles to the front
        # -- feature update 3: science, infantry specialists, artillery, recon
        science_after=900.0,    # earliest science center
        upgrades=2,             # upgrades researched at most
        research_pause=240.0,   # least time between two research starts
        research_slots=1,       # researches running at once
        snipers=1,              # snipers kept alive
        engineers=1,            # engineers kept alive
        mutants=0,              # Sand Mutants (Raiders) kept alive: ambush, raids, knife
        ruins=0,                # neutral ruins near the base held by a rifle squad (section 22)
        landmarks=0,            # old-world landmarks held by a rifle squad (section 46)
        uranium=False,          # bulldozers fetch uranium from a nuclear plant (section 46)
        loot=True,              # riflemen grab a military base's loot cache (section 46)
        specialist_gap=300.0,   # least time between two sniper / engineer orders
        wave_engineers=1,       # engineers that go with an attack wave
        raids=False,            # engineers sabotage exposed buildings on their own
        artillery=0,            # cannon trucks fortified at the front of the base
        siege=False,            # waves siege defenses (fortified trucks + sniper marks)
        recon_pause=240.0,      # least time between two com station recons
        dozer_repair_hp=0.5,    # bulldozers repair buildings below this hp ratio
        manage_power=False,     # disable idle energy consumers on low power
        dodge=False,            # infantry steps aside of enemy crushing vehicles
        crush_hunt=False,       # heavy vehicles run over enemy infantry on purpose
        walls=0,                # wall lines in front of the base
        sell_spent=False,       # sell oil rigs on dry fields
        # -- faction update: fire (Raiders), cruise missiles (Coalition)
        catapults=1,            # catapult trucks kept at most
        burn_raids=False,       # flamethrowers set exposed enemy oil rigs on fire
        launcher_after=1080.0,  # earliest cruise missile launcher ...
        launcher_oil=6000.0,    # ... and the oil it takes to start one ...
        launcher_wait=99999.0,  # ... or saved for this long after launcher_after
        missile_save=False,     # production saves oil for the next missile
        missile_reserve=2500.0,  # oil kept besides the missile's price when buying one
        missile_min=1500.0,     # least worth (oil) of a missile strike when it is ready
        counter_hunters=0,      # units sent after a glimpsed long-range shooter
        # -- sneaky attack approaches (section 24): easy attacks straight
        route_danger=0.0,       # route cost per tile per point of known defence (0 = off)
        route_margin=0,         # extra tiles on each defence radius for routes
        route_units=False,      # routes also avoid recently seen enemy armies
        flank_chance=0.0,       # chance that a wave swings to a flank / the rear
        rear_share=0.0,         # share of those that come from the rear
        flank_noise=0.0,        # random score of the flank point choice (unpredictable)
        flank_regroup=False,    # the wave regroups at the flank point before the push
        approach_memory=0.0,    # s a failed approach side is avoided (0 = off)
        sneak_conduct=False,    # flank waves slip past side fights and sieges en route
        # -- section 47 (Islands): airlifts by transport helicopter; only read
        # while some enemy lives on other land (``_island_mode``)
        transports=1,           # transport-mode heavy helicopters kept (lifters)
        airlift_after=600.0,    # earliest first airlift
        lift_assault_share=0.5,  # share of the wave landed before it attacks ...
        lift_hold_s=120.0,      # ... or this long after the first drop
        lift_flank=False,       # landing zones on the flank / rear of the target
        lift_escort=False,      # the wave's aircraft clear the landing zone first
        lift_sead=False,        # bombers hit anti-air near the landing zone first
        lift_pack_ifv=False,    # infantry boards IFVs / Patrol Jeeps before a lift
        lift_reinforce=False,   # units left at the pickup zone keep coming
        lift_evacuate=False,    # a few survivors of a failed landing are flown home
        lift_commando=False,    # engineers dropped next to an exposed building
        # -- section 54 (Islands): sealifts by transport boat (landing craft)
        boats=1,                # landing craft kept at the AI's harbor
        harbor_after=840.0,     # earliest harbor (saved for from +120 s)
        # -- section 60: warships (Coalition corvettes / Raiders U-Boats)
        warships=1,             # warships kept at the harbor
        navy_after=960.0,       # earliest harbor off Islands maps (once a navy is useful)
        warship_gap=420.0,      # least time between losing a warship and replacing it
        navy_reach=False,       # a harbor for water near the enemy base (not only after ships)
        navy_shared=40.0,       # section 84: ... or water that comes this near (tiles) to an enemy start
        navy_save=120.0,        # s after ``navy_after`` from which the harbor is saved for
        # -- section 84: the Scrap Airfield and its Gunships (Raiders only)
        gunships=1,             # gunships kept
        fire_bombers=1,         # section 89: Fire Bombers kept
        airfield_after=1200.0,  # earliest airfield (needs the com station)
        gunship_hp=0.6,        # a sortie is broken off below this share of the hp
        bomber_aim=False,       # section 126: Fire Bombers weigh the damage of a run, hold their fire
        bomber_wait=150.0,      # ... s without a group before a known building is attacked
        land_mines=0,           # section 132: land mines kept in front of the base (Coalition)
        scavengers=0,           # section 132: Scavengers kept (Raiders)
        sea_mines=0,            # sea mines kept lying (Coalition, Sea Mines upgrade)
        navy_sweep=False,       # section 69: ready ships patrol toward the enemy for targets
        outposts=0,             # section 69: Recon Outposts spotting for the artillery
        aa_posts=1,             # section 69: Longbows fortified as anti-air at the base
        aa_after=1080.0,        # section 84: from here one stands guard even without aircraft seen
        convoy_escorts=0,       # warships escorting the oil tankers at most (section 62)
        convoy_always=False,    # escort the tankers with spare ships even without a threat
        # -- section 71: the Corvette's Auxiliary module (Longbow / Bastion on deck)
        aux_corvettes=1,        # auxiliary corvettes at most (also <= half of them, min 1)
        aux_after=1200.0,       # earliest auxiliary module (game time)
        aux_train=False,        # trains a Longbow / Bastion for the deck if it has none
        aux_spare=False,        # a Bastion on a spare corvette (3+) without a shore target
        # -- section 77: Mortar Teams (Coalition), Mortar Jeep, Special Force Training
        mortar_teams=0,         # Mortar Teams kept at most (hard: +1 with 4+ combat vehicles)
        mortar_jeeps=0,         # Mortar Jeeps at most (normal: only with a spare team)
        mortar_attack=False,    # a team / jeep deploys at the enemy base when a wave stops there
        special_forces=1,       # research: 0 never, 1 once rich after 20 min, 2 with 6+ infantry
        # -- section 123: finishing off a beaten enemy
        finish_share=0.0,       # known worth of an enemy / own worth that counts as beaten (0 = off)
        edge=0.0,               # own army / known army and guns of the enemy: from here it is clearly
                                # stronger and presses on (0 = off)
        full_pause=0.0,         # s until the next wave then, or with a full army at home (0 = off)
        hunt_squad=0,           # units that look for the last hidden buildings / units
        # -- section 61: sea oil (only on maps with offshore fields it reaches by water)
        sea_rigs=1,             # sea oil rigs kept at most (0 = never)
        sea_oil_after=1200.0,   # earliest sea oil plan
        sea_land_rigs=3,        # land rigs pumping before the sea oil plan starts
        sea_tankers=1,          # oil tankers per sea rig at most
        sea_early=False,        # from half of sea_oil_after when the land fields are short
        # -- section 125: new oil before the old runs out
        oil_ahead=0.0,          # a rig whose field lasts less than this many s is fading (0 = off)
        oil_short=0,            # with fewer lasting rigs than this the next field is urgent
        oil_far=False,          # ... and may lie on the enemy's side, once the army stands
        tank_hawks=0.0,         # section 129: this share of the Hawks carries tank rockets
        weights=dict(soldier=4.0, rocket_soldier=1.5, medic=1.0, buggy=3.0, patrol_jeep=3.0,
                     cannon_truck=2.0, aa_jeep=1.0, heavy=0.5, light_heli=1.0,
                     rocket_truck=0.8, sniper=0.4, engineer=0.3, flamethrower=0.4,
                     catapult_truck=0.3, ifv=1.5, flame_tank=0.4, light_tank=0.3),
    ),
    "normal": dict(
        think=0.8, first_attack=270.0, attack_interval=135.0, wave_min=6, wave_growth=2,
        wave_max=16, army_cap=22, keep_home=2, queue_depth=1, towers=2, max_rigs=4,
        max_dozers=2, heliport_after=300.0, factory2_after=99999.0, retreat_hp=0.0,
        wave_retreat=0.25, smart_targets=False, recall_waves=True, jitter=20.0,
        com_after=420.0, repair_after=540.0, cannon_towers=1, cannon_after=360.0,
        repair_rebuild=240.0, flak_towers=2, repair_hp=0.5,
        salvo_min=3.0, heavy_helis=2, heavy_after=600.0, heavy_gap=240.0, bomb_danger=80.0, bomb_pause=45.0,
        ferry=True,
        science_after=600.0, upgrades=4, research_pause=90.0, research_slots=1,
        snipers=2, engineers=2, mutants=1, ruins=1, specialist_gap=150.0, wave_engineers=1, raids=False, artillery=2, siege=True,
        landmarks=1, uranium=True, loot=True,
        recon_pause=0.0, dozer_repair_hp=0.65, manage_power=True, dodge=True,
        crush_hunt=False, walls=0, sell_spent=True,
        catapults=3, burn_raids=True, launcher_after=720.0, launcher_oil=4000.0,
        launcher_wait=60.0, missile_save=True, missile_reserve=500.0, missile_min=1200.0,
        missile_first=True,
        counter_hunters=3,
        route_danger=0.025, route_margin=1, route_units=False, flank_chance=0.25,
        rear_share=0.0, flank_noise=15.0, flank_regroup=False, approach_memory=240.0,
        sneak_conduct=False,
        transports=2, airlift_after=420.0, lift_assault_share=0.6, lift_hold_s=90.0,
        lift_flank=False, lift_escort=True, lift_sead=True, lift_pack_ifv=True,
        lift_reinforce=True, lift_evacuate=False, lift_commando=False,
        boats=2, harbor_after=480.0,
        warships=3, navy_after=330.0, navy_save=60.0, warship_gap=240.0, navy_reach=True, sea_mines=3, land_mines=5, scavengers=1,
        navy_shared=40.0, gunships=1, fire_bombers=3, airfield_after=600.0, gunship_hp=0.6,
        bomber_aim=True, bomber_wait=0.0,
        navy_sweep=True, outposts=1, aa_posts=2, aa_after=660.0,
        convoy_escorts=1, convoy_always=False,
        aux_corvettes=1, aux_after=0.0, aux_train=True, aux_spare=False,
        mortar_teams=1, mortar_jeeps=1, mortar_attack=False, special_forces=2,
        finish_share=0.12, edge=2.5, full_pause=90.0, hunt_squad=3,
        sea_rigs=1, sea_oil_after=600.0, sea_land_rigs=2, sea_tankers=2, sea_early=True,
        oil_ahead=180.0, oil_short=2, oil_far=False,
        # balance pass: fewer IFVs than hard (one per 14 combat units)
        ifv_share=14, army_spill=True,
        spend_rich=0,           # (1 made the Raiders' lead on normal too large, section 124)
        tank_hawks=0.5,
        weights=dict(soldier=3.0, rocket_soldier=2.0, medic=1.0, buggy=2.0, patrol_jeep=2.0,
                     cannon_truck=3.0, aa_jeep=1.5, heavy=1.5, light_heli=1.5,
                     rocket_truck=2.0, sniper=0.9, engineer=0.6, flamethrower=1.2,
                     catapult_truck=0.9, ifv=1.3, flame_tank=0.9, light_tank=1.6),
    ),
    "hard": dict(
        think=0.5, first_attack=180.0, attack_interval=110.0, wave_min=6, wave_growth=3,
        wave_max=24, army_cap=32, keep_home=3, queue_depth=2, towers=3, max_rigs=6,
        max_dozers=3, heliport_after=240.0, factory2_after=720.0, retreat_hp=0.3,
        wave_retreat=0.3, smart_targets=True, recall_waves=True, jitter=10.0,
        com_after=330.0, repair_after=450.0, cannon_towers=1, cannon_after=360.0,
        repair_rebuild=180.0, flak_towers=3, repair_hp=0.6,
        salvo_min=2.5, heavy_helis=3, heavy_after=480.0, heavy_gap=150.0, bomb_danger=110.0, bomb_pause=20.0,
        ferry=True,
        science_after=450.0, upgrades=8, rich_upgrades=3, research_pause=30.0, research_slots=2,
        snipers=3, engineers=3, mutants=2, ruins=2, specialist_gap=90.0, wave_engineers=2, raids=True, artillery=3, siege=True,
        landmarks=2, uranium=True, loot=True,
        recon_pause=0.0, dozer_repair_hp=0.75, manage_power=True, dodge=True,
        crush_hunt=True, walls=1, sell_spent=True,
        # the launcher (Coalition only) is due at 11 min (launcher_after +
        # launcher_wait) and its first missile is saved for at once
        # (``missile_first``), so it fires before most hard games are decided
        catapults=4, burn_raids=True, launcher_after=540.0, launcher_oil=4000.0,
        launcher_wait=120.0, missile_save=True, missile_reserve=500.0, missile_min=1000.0,
        missile_first=True,
        army_spill=True, spend_rich=2,
        counter_hunters=4,
        route_danger=0.04, route_margin=3, route_units=True, flank_chance=0.55,
        rear_share=0.35, flank_noise=40.0, flank_regroup=True, approach_memory=600.0,
        sneak_conduct=True,
        transports=3, airlift_after=300.0, lift_assault_share=0.7, lift_hold_s=75.0,
        lift_flank=True, lift_escort=True, lift_sead=True, lift_pack_ifv=True,
        lift_reinforce=True, lift_evacuate=True, lift_commando=True,
        boats=3, harbor_after=360.0,
        warships=5, navy_after=300.0, navy_save=60.0, warship_gap=150.0, navy_reach=True, sea_mines=6, land_mines=10, scavengers=2,
        navy_shared=40.0, gunships=1, fire_bombers=5, airfield_after=480.0, gunship_hp=0.6,
        bomber_aim=True, bomber_wait=0.0,
        navy_sweep=True, outposts=1, aa_posts=3, aa_after=480.0,
        convoy_escorts=2, convoy_always=True,
        aux_corvettes=2, aux_after=0.0, aux_train=True, aux_spare=True,
        mortar_teams=2, mortar_jeeps=1, mortar_attack=True, special_forces=2,
        finish_share=0.2, edge=1.5, full_pause=45.0, hunt_squad=5,
        sea_rigs=2, sea_oil_after=420.0, sea_land_rigs=2, sea_tankers=2, sea_early=True,
        oil_ahead=300.0, oil_short=3, oil_far=True,
        tank_hawks=0.67,
        weights=dict(soldier=2.0, rocket_soldier=2.5, medic=1.0, buggy=2.0, patrol_jeep=2.0,
                     cannon_truck=3.0, aa_jeep=2.0, heavy=2.5, light_heli=2.0,
                     rocket_truck=2.5, sniper=1.0, engineer=0.8, flamethrower=1.6,
                     catapult_truck=1.8, ifv=2.5, flame_tank=1.6, light_tank=2.0),
    ),
}

#: unit roles trained for the army (everything except economy units)
ARMY_ROLES = ("soldier", "rocket_soldier", "medic", "buggy", "cannon_truck", "aa_jeep",
              "heavy", "light_heli", "rocket_truck", "sniper", "engineer",
              # faction update (Raiders only; production filters by faction)
              "flamethrower", "catapult_truck", "flame_tank", "light_tank",
              # section 15: the Coalition's Patrol Jeep (its buggy is gone)
              # and (balance pass) its IFV
              "patrol_jeep", "ifv",
              # section 21: the Raiders' Sand Mutant (a few, from spare oil)
              "sand_mutant")
#: fast ground scouts / raiders: the Raiders' buggy, the Coalition's Patrol Jeep
SCOUT_ROLES = ("light_heli", "buggy", "patrol_jeep")

#: hard AI target preference (multiplies the distance-based target score)
SMART_TARGET_WEIGHT = {"harvester": 0.35, "oil_rig": 0.5, "power_plant": 0.55,
                       "refinery": 0.65, "bulldozer": 0.5, "vehicle_factory": 0.85,
                       "barracks": 0.9, "heliport": 0.9, "light_tower": 1.1,
                       "main_building": 1.15, "com_station": 0.7, "repair_station": 0.8,
                       "cannon_tower": 1.1, "flak_tower": 1.0, "rocket_truck": 0.8,
                       "heavy_heli": 0.8, "science_center": 0.7, "sniper": 0.6,
                       "engineer": 0.5, "flamethrower": 0.6, "catapult_truck": 0.6,
                       "flame_tank": 0.6, "missile_launcher": 0.6}

#: oil fields further away than this (tiles) are only claimed after 5 minutes
NEAR_EXPANSION_TILES = 34
#: oil reservoirs: at most this many per AI, built once less than this share of the
#: storage is free (income would be lost)
RESERVOIR_MAX = 3
RESERVOIR_FULL = 0.10

#: tanker mode (AI): spare bulldozers pump the first 10 % of free fields.  Not before
#: TANKER_AFTER s, at most TANKER_MAX tankers, only fields within TANKER_RANGE_TILES of a
#: refinery with at least TANKER_MIN_LEFT oil in the tanker share; no switch for
#: TANKER_DANGER_S s after a threat; TANKER_SWITCH_S s between two mode switches
#: Sand Mutants (AI): not before MUTANT_AFTER s, from oil above the unit price plus
#: MUTANT_SPARE_OIL; ambush point MUTANT_PICKET_TILES in front of the staging area; a knife
#: rush needs MUTANT_KNIFE_MIN enemy infantry within the knife radius; a remote charge is
#: set on enemy vehicles within MUTANT_CHARGE_TILES and blown up when it hurts
#: neutral ruins (AI): a rifle squad of RUIN_SQUAD holds a free explored ruin within
#: RUIN_RADIUS_TILES of the base (at most ``prof["ruins"]`` of them), not before RUIN_AFTER s
RUIN_AFTER = 240.0
RUIN_SQUAD = 4
RUIN_RADIUS_TILES = 26.0
#: old-world landmarks (section 46): earliest time, how far from the base,
#: squad size (the military base gets a bigger one), value per kind
LANDMARK_AFTER = 180.0
LANDMARK_RADIUS_TILES = 40.0
LANDMARK_SQUAD = 4
LANDMARK_SQUAD_MILITARY = 6
LANDMARK_VALUE = {"military": 3.0, "hospital": 2.0, "airport": 1.5, "station": 1.0,
                  "nuclear": 1.2}
LANDMARK_LOOT_VALUE = 2.0           # extra value of an unlooted military base
LOOT_GRAB_SQUAD = 2                 # riflemen sent for a loot cache (also on easy)
LOOT_GRAB_MAX = 3                   # loot grabs per game at most
#: a landmark squad never strips the army: no fresh landmark job while the
#: first wave is due within LANDMARK_WAVE_MARGIN s (or overdue), squads come
#: only out of the home fighters above the next wave's size, and the landmark
#: garrisons hold at most LANDMARK_ARMY_SHARE of the fighters (at least one
#: military squad)
LANDMARK_WAVE_MARGIN = 60.0
LANDMARK_ARMY_SHARE = 0.35
#: uranium (section 46): earliest trip, no threat for this long, how far
#: from the main building a plant / a crate may be
URANIUM_AFTER = 300.0
URANIUM_SAFE_S = 25.0
URANIUM_SITE_TILES = 45.0          # ... at least; or 0.7 x the map width
URANIUM_CRATE_TILES = 30.0
URANIUM_RETRY_S = 180.0            # a source a trip failed at rests this long
MUTANT_AFTER = 600.0
MUTANT_SPARE_OIL = 200.0
MUTANT_PICKET_TILES = 9.0
MUTANT_KNIFE_MIN = 3
MUTANT_CHARGE_TILES = 12.0
MUTANT_CHARGE_PAUSE = 12.0       # s between two remote-charge orders of one mutant
MUTANT_GUARD_TILES = 7.0         # armed enemies this close to a vehicle protect it
MUTANT_RAID_PAUSE = 150.0
TANKER_AFTER = 420.0
TANKER_MAX = 1
TANKER_RANGE_TILES = 28.0
TANKER_MIN_LEFT = 150.0
TANKER_DANGER_S = 25.0
TANKER_SWITCH_S = 40.0

#: a rig further than this (tiles) from every refinery gets its own refinery
FAR_RIG_TILES = 18

#: rough defensive value of armed enemy buildings (compared to wave power)
#: and the radius (tiles from the building centre) they cover
DEFENSE_VALUE = {"main_building": (150.0, 10.0), "light_tower": (60.0, 8.0),
                 "cannon_tower": (120.0, 9.0)}
#: plateaus (section 45): score bonus (tiles of distance) per level of a
#: tower / flak spot in ``_find_spot``
HIGH_GROUND_SPOT_BONUS = 3.0
#: plateaus (section 45): offsets (tiles) a siege truck spot also tries
#: around each step of its ray (the ray point first)
_SIEGE_AROUND = ((0, 0), (-2, -2), (0, -2), (2, -2), (-2, 0), (2, 0), (-2, 2), (0, 2), (2, 2))
#: (enemy faction, role) -> weapon range (tiles) with every range upgrade (section 24)
_ROUTE_RANGE: Dict[Tuple[str, str], float] = {}

# -- content update (ARCHITECTURE.md section 9) -------------------------------
#: orders given by abilities: the army code leaves such units alone until done
ABILITY_ORDERS = frozenset(("salvo", "repair", "bomb", "rearm", "pickup", "unload",
                            # feature update 3
                            "land", "drop_scanner", "repair_building", "field_repair",
                            "sabotage",
                            # artillery / transport update (section 13)
                            "bombard", "board", "attack_ground", "ram",
                            # balance tweaks (section 14): sniper laser designation
                            "designate",
                            # main building garrison (section 23)
                            "garrison"))
#: section 14: a designation that no missile follows within this many s is dropped
DESIGNATE_PATIENCE = 30.0
#: section 15: medics that crew a MedVehicle, s between two crewing checks
MED_CREW = 2
MED_CHECK_EVERY = 6.0
#: a designated unit is worth a homing missile from this share of the profile's bar
DESIGNATE_WORTH = 0.6
#: a rich AI (this much oil, after ``SECOND_HQ_AFTER`` s) adds a second main building;
#: a lost one is rebuilt from ``data`` cost + this much spare oil
SECOND_HQ_OIL = 9000.0
SECOND_HQ_AFTER = 900.0
HQ_REBUILD_SPARE = 1500.0
#: below this much oil, repairs that are not running (no oil / queued) are called off
REPAIR_GIVE_UP_OIL = 40.0
#: a queued / approaching unit at least this healthy leaves the repair to defend the base
REPAIR_DEFEND_HP = 0.35
#: an easy AI lets at most this many good salvo chances in a row pass
EASY_SALVO_SKIPS = 2
#: s of waiting for a safe bomb target after which a bomber accepts twice the
#: profile's air defence (the limit grows linearly up to that)
BOMB_PATIENCE = 300.0
#: air defence of enemy buildings against a bomber: (value, radius in tiles)
AIR_DEFENSE_VALUE = {"main_building": (40.0, 7.5), "light_tower": (35.0, 7.5),
                     "flak_tower": (110.0, 9.5)}
#: balance pass: at most one IFV per this many combat units (its medium
#: armour shrugs off the Raiders' MGs and flames - a few go a long way);
#: a profile may override it with ``ifv_share``
IFV_SHARE = 12
#: balance pass: the ``army_cap`` counts heads, so an AI of cheap units
#: (the Raiders' infantry) hit it with the oil piling up to a full storage.
#: Oil banked above this stretches the cap by one unit per ARMY_SPILL_STEP
#: (at most half the cap again) - spare oil becomes army, not waste.
#: Only for profiles with ``army_spill`` (normal / hard: easy banks the most
#: oil and would field half again its cap for half of every game)
ARMY_SPILL_OIL = 2500.0
ARMY_SPILL_STEP = 500.0
#: ... and a normal AI adds the second vehicle factory hard has from
#: ``factory2_after`` once this much oil lies unspent after this time
FACTORY2_RICH_OIL = 4000.0
FACTORY2_RICH_AFTER = 600.0
#: section 124, an AI with oil to spare (this much beyond what it saves for): once RICH_TAKEN of
#: its army cap is taken - the places are what is short then, before that the production speed -
#: units cheaper than RICH_CHEAP_COST only up to RICH_CHEAP_SHARE of the cap
RICH_OIL = 2500.0
RICH_TAKEN = 0.66
RICH_CHEAP_COST = 500
RICH_CHEAP_SHARE = {"easy": 1.0, "normal": 0.5, "hard": 0.25}
#: ... hard: the dearer a unit, the likelier (its cost over RICH_COST; it also turns more oil
#: into army per second of a factory), but no more of one role than this share of the cap (the
#: tanks outlive the others: 29 of 48 units were Scrap Crawlers)
RICH_COST = 800.0
RICH_ROLE_SHARE = 0.4
#: ... a second and a third vehicle factory with this much oil after this time while all of them
#: are busy; the last upgrades with this much left after paying
RICH_FACTORY_OIL = {1: 3500.0, 2: 6000.0}
RICH_FACTORY_AFTER = 360.0
RICH_RESEARCH_OIL = 2500.0
#: ... and the army cap is stretched this many times as fast as ``ARMY_SPILL_STEP`` says, to the
#: full once less than this share of the storage is free
RICH_SPILL = 2.0
RICH_FULL = 0.10
#: parts of the missing artillery weight the Raiders give their heavies
#: and catapult trucks (were 0.25 / 0.25)
RAIDER_HEAVY_SHARE = 0.75
RAIDER_LOBBER_SHARE = 0.1
#: air defence of recently seen enemy units near a bomb target
AIR_DEFENSE_UNITS = {"aa_jeep": 45.0, "rocket_soldier": 14.0, "rocket_truck": 25.0,
                     "light_heli": 15.0,     # feature update 3: Hawks shoot aircraft
                     # balance pass: the IFV's cannon and rockets
                     # (Buggy and Patrol Jeep MGs hit ground only)
                     "ifv": 45.0}
#: worth of enemy buildings as bomb-run targets (high-value economy first)
BOMB_TARGET_VALUE = {"refinery": 10.0, "power_plant": 9.0, "vehicle_factory": 9.0,
                     "heliport": 7.0, "com_station": 7.0, "oil_rig": 6.0, "barracks": 6.0,
                     "repair_station": 6.0, "cannon_tower": 5.0, "flak_tower": 6.0,
                     "light_tower": 4.0, "main_building": 5.0, "science_center": 8.0,
                     "missile_launcher": 9.0, "airfield": 8.0}
#: vehicles a heavy helicopter ferries to the front (most valuable first)
FERRY_ROLES = ("heavy", "light_tank", "rocket_truck", "cannon_truck", "catapult_truck", "aa_jeep")
#: a wave at least this far (tiles) from the staging point gets ferried reinforcements
FERRY_MIN_TILES = 24
#: a ferry flight is abandoned after this long (seconds)
FERRY_TIMEOUT = 120.0

# -- section 47: Lakes / Islands - airlifts (only in ``_island_mode``) ------
#: vehicles lifted first (anti-air early protects the beachhead)
LIFT_ORDER = ("heavy", "aa_jeep", "rocket_truck", "ifv", "light_tank", "cannon_truck", "catapult_truck",
              "patrol_jeep", "buggy")
#: landing zone candidates: rings (tiles) around the target, bearings per ring
LIFT_RINGS = (11, 14, 17)
LIFT_BEARINGS = 24
#: assemble at the pickup zone this long at most / until this share is there
LIFT_ASSEMBLE_S = 40.0
LIFT_ASSEMBLE_SHARE = 0.6
#: watchdogs: no drop and no cargo in the air for this long; the whole lift
LIFT_STALL_S = 90.0
LIFT_TIMEOUT = 300.0
#: units within this many tiles of the pickup zone count as assembled
LIFT_PZ_TILES = 7
#: landed units hold within this many tiles of the landing zone
LIFT_HOLD_TILES = 4
#: transports set down this far apart around the landing zone (tiles)
LIFT_SLOT_TILES = 3.0
#: an armed enemy this close to the landing zone (tiles) makes it unsafe
LIFT_LZ_THREAT_TILES = 7
#: escorts fight at the landing zone this long before transports come anyway
LIFT_ESCORT_WAIT = 10.0
#: landing zone score penalty per transport lost near its flight path
LIFT_LOST_PEN = 60.0
#: a lifter with cargo goes on in a storm warning only with this much time to spare
LIFT_STORM_MARGIN = 6.0
#: a safe drop in a storm warning looks this far for land (tiles)
LIFT_SAFE_DROP_TILES = 30
#: hard: at most this many survivors of a failed landing are flown home
LIFT_EVAC_MAX = 4
#: SEAD: anti-air this close to the landing zone's flight path (tiles)
LIFT_SEAD_TILES = 6
LIFT_STATES = ("assemble", "lift", "hold", "assault")
#: island-mode ground army: ``6 x transports + 4`` (about two lift rounds)
ISLAND_ARMY_PER_LIFTER = 6
ISLAND_ARMY_BASE = 4
# -- section 54: Islands - sealifts by landing craft ---------------------------
#: ground units a landing craft adds to the island army cap (a mixed load)
ISLAND_ARMY_PER_BOAT = 6
#: the harbor is searched on the shore within this many tiles of the main building
HARBOR_SITE_TILES = 34
#: sea route cache: shores of the enemy land per water body (s of game time)
SEA_REACH_TTL = 20.0
#: the pier is the shore tile nearest the harbor within this many tiles
SEA_PIER_TILES = 12
#: tiles round the wave target scanned for a landing shore
SEA_LZ_TILES = 46
#: free land tiles (radius 2) a landing shore needs to put a load down
SEA_SHORE_ROOM = 6
#: units this near the pier (tiles) are loaded; the others keep gathering
SEA_LOAD_TILES = 14
#: a loaded boat that could not start its unload order this often ends the sealift
SEA_UNLOAD_TRIES = 3
#: a boat at most this many tiles from its harbor counts as parked
SEA_PARK_TILES = 6
#: an empty boat with less hp than this share goes back to the harbor to be repaired
SEA_REPAIR_HP = 0.5

# -- section 60: warships ---------------------------------------------------
#: the AI's warships (Coalition / Raiders)
WARSHIP_ROLES = ("corvette", "u_boat")
#: s between two checks of the water near the enemy base (``navy_reach``)
NAVY_CHECK_S = 10.0
#: tiles: a home water body this close to a known enemy key building makes a
#: navy useful (the Corvette's gun reaches 7.5 - 9 tiles from the water)
NAVY_REACH_TILES = 12
#: water tiles a body needs at least to be worth a harbor (no ponds)
NAVY_MIN_WATER = 80
#: enemy buildings whose nearness to the home water makes a navy useful
NAVY_KEY_ROLES = ("main_building", "refinery", "vehicle_factory", "power_plant", "barracks",
                  "oil_rig", "sea_oil_rig", "harbor", "science_center", "com_station")
# -- section 84: gunships ----------------------------------------------------
#: the first harbor / warship / airfield / gunship no longer waits for the army after this
BIG_WAIT_S = 200.0
#: the airfield is saved for this long after ``airfield_after``
AIRFIELD_SAVE_S = 150.0
#: a gunship accepts this much more air defence than a bomber (armour, flares)
GUNSHIP_DANGER = 1.2
#: a sortie starts from this hp share, with the oil for the refuel to spare
GUNSHIP_READY_HP = 0.8
GUNSHIP_SPARE = 400.0
#: s a sortie circles one target at most; s before a spot without targets is tried again
GUNSHIP_JOB_S = 100.0
GUNSHIP_RETRY = 180.0
#: section 89, Fire Bombers: radius (tiles) of a group a run is flown over, the least worth
#: (oil) of its units, s without one before a known oil rig is set on fire instead, and the
#: s a crew waits between two looks for a target
BOMBER_GROUP = 3.5
BOMBER_WORTH = 500.0
BOMBER_RIG_AFTER = 150.0
BOMBER_LOOK = 2.0
#: share of its hp a Fire Bomber may be expected to lose on a run (by difficulty; over the
#: own base BOMBER_RISK_HOME times that)
BOMBER_RISK = {"easy": 0.8, "normal": 0.5, "hard": 0.5}
BOMBER_RISK_HOME = 1.6
#: waiting for a target it accepts more, at most this much more after BOMB_PATIENCE s
BOMBER_PATIENCE = 0.6
#: it flies on this far (tiles) behind the target before it turns, and helicopters follow it
#: this far
BOMBER_OVERSHOOT = 6.0
BOMBER_CHASED = 3.0
#: what an enemy base is assumed to have against aircraft beyond what is known (the AI does
#: not see it from afar): damage per second, reach in tiles
BOMBER_UNSEEN = (60.0, 16.0)
#: on its way it aims anew at what the group does, until this close (tiles)
BOMBER_REAIM = 11.0
#: ... and only at a group this near (tiles) to the old aim, not behind the plane (rad)
BOMBER_FOLLOW = 10.0
BOMBER_AHEAD = 0.8
#: a moving group is led by its way of at most this long (s)
BOMBER_LEAD_S = 6.0
#: a lone unit is worth the flight only over the own base or from this cost on
BOMBER_LONE = 1500.0
#: section 126, a run weighed by the damage it should do (``bomber_aim``).  Least damage (oil)
#: worth a flight from the airfield / a run of a plane that is there already
BOMBER_GAIN = 200.0
BOMBER_GAIN_AIR = 120.0
#: a target may be this share of the way it could drive meanwhile beside where it is expected:
#: standing / on the move
BOMBER_DRIFT = (0.12, 0.35)
#: worth of the damage to a building that survives (it is repaired), of a kill and of an oil rig
#: (its income is gone too), x the price
BOMBER_HURT = 0.6
BOMBER_KILL = 1.5
BOMBER_RIG = 2.0
#: average strength of a shot or barrel that falls near a target, s a unit stays in the fire
#: (standing / on the move; a building burns to the end)
BOMBER_NEAR_HIT = 0.75
BOMBER_IN_FIRE = (2.5, 1.5)
#: s from the order on the apron until the plane is on its way
BOMBER_START_S = 8.0
#: this close (tiles) it looks for its target in every think step ...
BOMBER_EYES = 20.0
#: ... and it needs this much way (tiles) before the first shot to line up anew
BOMBER_SETTLE = 1.3
#: rad: ... and may turn this far for it without a loop; the farthest a plane on its way turns
#: for another target
BOMBER_STRAIGHT = 0.45
BOMBER_TURN = 1.2
#: the danger of a whole flight, the way home included, may be this many times BOMBER_RISK; s
#: of fire every gun on the way has ready when the plane comes in reach
BOMBER_ROUND_TRIP = 1.5
BOMBER_SALVO = 1.5
#: share of the strength of an enemy aircraft lost from sight that is still reckoned with,
#: about its base
BOMBER_FLYERS = 0.35
#: spots of targets looked at per plane and load
BOMBER_SPOTS = 10
#: it flies on this close (tiles) to the place of a target it does not see yet
BOMBER_BLIND = 4.0
#: own troops this near (tiles) the line: no barrels
BOMBER_OWN = 2.2
#: s the parked planes stay down after a turn-back, times the number in a row; at most
BOMBER_REST = (90.0, 300.0)
#: section 133: Fire Bombers saved for; s until a lost one is replaced
BOMBER_SAVED = 2
BOMBER_GAP = 30.0
#: planes whose targets lie this close (tiles) attack together: every further one takes this
#: share of a plane's fire
BOMBER_WING = 9.0
BOMBER_COVER = 0.6
#: least damage (oil) of a wingman's run and of a further run with what is left of the load;
#: every other wingman prefers the guns this much
BOMBER_GAIN_MORE = 60.0
BOMBER_STRAFE = 2.5
#: a plane on its way turns back when the danger costs this many times what its run is worth (the
#: flight and its refuel are paid for already)
BOMBER_NERVE = 4.0
BOMBER_STATS = ("built", "lost", "gun_runs", "barrel_runs", "retreats")
#: statistics (saved under "gunships")
GUNSHIP_STATS = ("built", "lost", "sorties", "defences", "retreats", "first_t")
#: oil kept besides a further warship's price
WARSHIP_SPARE = 600.0
#: ready warships a raid needs
FLEET_RAID_MIN = 2
#: a warship below this hp share sails home to be repaired ...
FLEET_REPAIR_HP = 0.4
#: ... and is ready again from this share
FLEET_READY_HP = 0.9
#: s a raid lasts at most; s between two raids (and after a failed target search)
FLEET_RAID_TIMEOUT = 300.0
FLEET_RAID_PAUSE = 60.0
FLEET_SEARCH_PAUSE = 20.0
# section 69: patrols (sweeps) of the fleet when no raid target is known
FLEET_SWEEP_STEP = 4            # tiles between the candidate water spots
FLEET_SWEEP_POINTS = 3          # legs of one patrol
FLEET_SWEEP_MIN_TILES = 10.0    # a patrol spot is at least this far from the harbor
FLEET_SWEEP_ARRIVE = 3.0        # tiles: a leg is done when a ship is this near its spot
FLEET_SWEEP_LEG = 150.0         # s: a leg is given up after this long
FLEET_SWEEP_PAUSE = 45.0        # s at home between two patrols
# section 69: the Recon Outpost (Patrol Jeep + 2 snipers) spotting for the artillery
AA_POST_KEEP = 240.0            # s after the last enemy aircraft all ``aa_posts`` Longbows stay
                                # fortified (later one stands guard: section 84)
AA_TRAIN_GAP = 45.0             # s between two Longbows trained for the posts
#: section 93: a finished harbor below this share of its hp is repaired at once
#: (by up to ``HARBOR_CREWS`` bulldozers, before the next building is started),
#: once no enemy ship has been at it for ``HARBOR_CALM_S``
HARBOR_URGENT_HP = 0.5
HARBOR_CREWS = 2
HARBOR_CALM_S = 10.0
#: section 93: armed enemy ships at an own harbor count for this long after they
#: were last seen there / last shot at it (the first warship comes first)
HARBOR_RAID_KEEP = 180.0
#: known enemy buildings that send aircraft: one Longbow stands guard at once
AIR_BASES = ("heliport", "airfield")
OUTPOST_AFTER = 360.0           # earliest outpost
OUTPOST_BOARD_S = 90.0          # s the snipers have to get in
OUTPOST_TILES = 6.0             # tiles in front of the home artillery
OUTPOST_SIDE = 4.0              # tiles to the side of the way to the staging point
OUTPOST_RETREAT_HP = 0.45       # the outpost folds up and drives home below this
OUTPOST_RETRY = 180.0           # s before a lost / folded outpost is formed again
#: tiles round the harbor / own waterside buildings the fleet guards
FLEET_GUARD_TILES = 16
#: tiles round the landing shore a Corvette looks for defences to shell
FLEET_SHORE_TILES = 10
#: least distance (tiles) of a Corvette's firing spot from its target
FLEET_MIN_TILES = 4.0
#: share of the weapon range a firing spot uses (a margin for drift)
FLEET_RANGE_SHARE = 0.85
#: harbor posts: water tiles this far (tiles) from the harbor centre
FLEET_POST_TILES = (3.0, 6.5)
#: sea mines: this far (tiles) from the harbor on the way to the enemy, this far apart
MINE_HARBOR_KEEP = 9.0
MINE_FAR_TILES = 18.0
MINE_GAP_TILES = 3.0
#: s a corvette tries to reach a mine spot
MINE_JOB_S = 60.0
#: section 62 (tanker escorts): an alert (enemy warship on the tankers' water,
#: a tanker / sea rig hit or lost) gives a reason for escorts this long (s)
CONVOY_ALERT_S = 180.0
#: tiles round an escorted tanker the escort engages enemies in
CONVOY_GUARD_TILES = 8.0
#: tiles round the tanker the escort converges on the tanker's attacker
CONVOY_REACT_TILES = 14.0
#: an escort sails this far (tiles) ahead of the tanker on its route ...
CONVOY_LEAD_TILES = 2.5
#: ... and is ordered again only farther than this from the tanker (tiles) ...
CONVOY_FAR_TILES = 4.0
#: ... or when its spot moved this far (tiles: the tanker turned)
CONVOY_MOVE_TILES = 2.5
#: an escort stays with a tanker that pauses (new orders, nothing to load) this long (s)
CONVOY_KEEP_S = 25.0
#: tank states of a tanker on the move between rig and refinery
CONVOY_STATES = ("to_rig", "loading", "to_ref", "unloading")
# -- section 71: the Corvette's Auxiliary module (Longbow / Bastion on its stern)
#: enemy aircraft this close (tiles) to an own ship / sea rig / harbor are an
#: air threat at sea ...
AUX_AIR_TILES = 14.0
#: ... which wants a Longbow corvette this long (s) after the last sighting
AUX_AIR_S = 180.0
#: enemy aircraft seen (anywhere, last 150 s) with a known enemy heliport that
#: also count as an air threat
AUX_AIR_FLEET = 3
#: a raid / sealift escort against shore targets wants a Bastion corvette this long (s)
AUX_SHORE_S = 300.0
#: an equip / unload job gives up after this long (s) ...
AUX_JOB_S = 90.0
#: ... and the next job waits this long (s)
AUX_RETRY_S = 120.0
#: a deck vehicle is taken only this close (tiles) to the harbor
AUX_VEH_TILES = 40.0
#: shore tiles round the harbor the corvette looks for a boarding berth in
AUX_BERTH_TILES = 12
#: oil kept besides a vehicle's price when the AI trains one for the deck
AUX_SPARE = 500.0
#: a job without a vehicle at home gives up when production has not ordered
#: one this long (s) after the job started
AUX_TRAIN_WAIT = 30.0
#: value of naval raid targets (others: 1.5)
FLEET_TARGET_VALUE = {"harbor": 6.0, "sea_oil_rig": 5.0, "oil_tanker": 4.0, "landing_craft": 4.0,
                      "corvette": 3.5, "u_boat": 3.5, "refinery": 3.5, "oil_rig": 3.0,
                      "power_plant": 3.0, "vehicle_factory": 2.5, "barracks": 2.0,
                      "main_building": 2.0, "cannon_tower": 1.0, "flak_tower": 1.0}
#: a ground scout is not ordered again within this long (island mode)
# -- section 61: sea oil (naval refinery, sea oil rigs, oil tankers)
#: offshore fields farther than this from the main building are not pumped
#: (section 99: was 40, which left out nearly every field of a Medium or larger
#: map; the tanker hauls from the refinery at the shore, not from the base)
SEA_FIELD_TILES = 100
#: harbor / naval refinery sites are looked for this far out when no open water
#: comes within ``HARBOR_SITE_TILES`` (maps with offshore fields only)
SHORE_FAR_TILES = 56
#: fields with a longer way by water (tiles, no diagonals) from the home shore /
#: the own harbor are not pumped
SEA_SAIL_TILES = 120
#: extra score (tiles) of a field whose way passes this close to the enemy base
SEA_WAY_DANGER_TILES = 26
SEA_WAY_DANGER_SCORE = 60.0
#: no harbor / naval refinery is started with armed enemies seen this close
SHORE_SITE_CALM_TILES = 16
#: a known enemy building this close to an offshore field makes it exposed
SEA_EXPOSED_TILES = 12
#: no new sea oil plan this long after an attack on the base
SEA_QUIET_S = 30.0
#: land fields count as short (none left to claim) only from this time on
SEA_SHORT_AFTER = 420.0
#: the sea oil buildings are saved for this long after ``sea_oil_after``
SEA_SAVE_S = 120.0
#: a further sea rig (``sea_rigs`` 2) only with this much oil in the bank (or land oil low)
SEA_MORE_OIL = 3000.0
#: harbor / naval refinery sites checked with ``World.can_place``
SEA_SITE_TRIES = 40
#: a lost sea rig (or a failed build order) is tried again after this
SEA_REBUILD_S = 90.0
#: rigs lost / failed orders on one field before it is given up ...
SEA_FIELD_LOSSES = 3
#: ... for this long
SEA_BAD_S = 600.0
#: least time between losing an oil tanker and ordering the next one
SEA_TANKER_GAP = 120.0
#: oil kept besides the price of an extra tanker
SEA_TANKER_SPARE = 300.0
#: a rig farther than this from the naval refinery gets a second tanker
SEA_HAUL_FAR_TILES = 10

# -- section 63: AI tankers avoid shore fire ---------------------------------
#: tiles kept off a shore gun's reach (its range, with every range upgrade and
#: the high-ground factor, measured from its footprint) besides that reach
SHORE_MARGIN_TILES = 1.5
#: extra A* cost of a water tile per gun that covers it
SHORE_GUN_COST = 14.0
#: an enemy land unit / building that hit an own tanker, or a fortified /
#: dug-in enemy unit seen near the water, is remembered this long (s)
SHORE_HIT_S = 240.0
#: least time between two route plans of one rig (s), unless its refinery changed
SHORE_REPLAN_S = 2.0
#: guns covering one tile of the best route that pause the hauling to a rig
SHORE_HEAVY = 2.0
#: line samples (px) when a route is checked against the guns' reach
SHORE_STEP_PX = 8.0
#: raid value (``FLEET_TARGET_VALUE``) added to a known enemy building that
#: keeps the hauling to an own rig paused
SHORE_RAID_BONUS = 3.0
#: tiles ahead a route's string pulling looks for a straight stretch
SHORE_SMOOTH_SPAN = 24
#: (enemy faction, role) -> ground weapon range (tiles) with every range upgrade
_SHORE_RANGE: Dict[Tuple[str, str], float] = {}

SCOUT_REORDER_S = 5.0
#: a failed wave route is not planned again within this long (Lakes / Islands)
ROUTE_FAIL_PAUSE = 8.0

#: the home army never chases enemies further than this from the base (tiles)
DEFENSE_ZONE_TILES = 28

#: attack waves advance in legs of about this much path distance (tiles)
WAVE_LEG_TILES = 11
#: a wave whose path distance to its target has not dropped by this much
#: (tiles) ...
WAVE_PROGRESS_TILES = 4
#: ... within this many seconds stops leg-stepping and moves straight to the
#: target (the units' own path finding takes over) ...
WAVE_DIRECT_AFTER = 30.0
#: ... and is called off altogether (merged into the home army) after this long
WAVE_ABORT_AFTER = 60.0
#: a wave further than this (tiles) from its planned route re-plans it
WAVE_OFF_ROUTE_TILES = 10
#: after an enemy building falls, the area around it is searched (points on a
#: ring of this radius, tiles) before the AI falls back to map-wide guesses
RUIN_SEARCH_TILES = 7
#: search points older than this (seconds) are dropped
SEARCH_SPOT_TTL = 300.0
#: own oil reserve (per own rig) below which contested oil fields are claimed
LOW_RESERVE_PER_RIG = 3000.0
#: fields are "contested" when own distance > this * enemy distance; normally
#: only uncontested fields are claimed, with dwindling oil up to the wider ratio
EXPANSION_RATIO = 0.9
#: fields this close (tiles) to the main building are next to the base: always claimed
NEAR_FIELD_TILES = 17
EXPANSION_RATIO_LOW_OIL = 1.1
#: rich fields (section 109): this many tiles nearer in the site score; once the army
#: stands they are claimed up to the wider ratio early; rigs beyond ``max_rigs`` on a map
#: that has some, per difficulty; best fields tried (else the 4 best)
RICH_FIELD_BONUS = 12
RICH_EXTRA_RIGS = {"easy": 0, "normal": 1, "hard": 2}
RICH_FIELDS_TRIED = 8
#: from this time (seconds) on contested fields are claimed in any case
CONTEST_FIELDS_AFTER = 900.0
#: opening on generator 8 maps (they have a third field close to every base): with two
#: rigs, the next one waits for this many fighters or this time (s); its harvesters and
#: a refinery next to it until the second time (its storage lasts that long)
THIRD_RIG_ARMY = 12
THIRD_RIG_AFTER = {"easy": 300.0, "normal": 300.0, "hard": 240.0}
THIRD_RIG_HARVEST = {"easy": 330.0, "normal": 330.0, "hard": 300.0}
#: harvesters allowed beyond two per rig for each rich rig (it pumps faster: section 109)
RICH_EXTRA_HARVESTERS = 1
#: escort size for a rig on a contested field
ESCORT_MAX = 4
#: a field away from the base whose rig was destroyed rests this long (s)
FIELD_REST_S = 240.0
#: section 125 (``oil_ahead``): a side short of oil comes back after this many s per rig lost
#: there; no bulldozer goes where an armed enemy was seen this near (tiles), this lately (s;
#: at a field next to the base, which the AI sees anyway: the second time)
FIELD_REST_SHORT_S = 60.0
FIELD_WATCH_TILES = 9.0
FIELD_WATCH_S = 45.0
FIELD_WATCH_NEAR_S = 8.0
#: ``oil_far``: fields on the enemy's side, and the way there, keep this far (tiles) from every
#: other start; in the site score they come after the others (tiles).  The escort looks at such
#: a field first and gives it up after this many s
FAR_CLAIM_TILES = 20.0
FAR_CLAIM_SCORE = 40.0
CLAIM_S = 100.0

# -- sneaky attack approaches (ARCHITECTURE.md section 24) --------------------
#: route overlay: most cost per tile from one known defence ...
ROUTE_TILE_MAX = 6.0
#: ... and most added cost per tile summed over all sources
ROUTE_COST_CAP = 10.0
#: expansion cap of a search with the route overlay (else: a plain search)
ROUTE_MAX_EXP = 40000
#: shorter leg (tiles) when the next leg would cut through a known defence's disc
ROUTE_SAFE_LEG_TILES = 6
#: a seen enemy army counts for the route overlay this long (s) ...
ROUTE_UNIT_TTL = 90.0
#: ... with at least this many armed ground units in one 8x8-tile cell ...
ROUTE_UNIT_MIN = 3
#: ... as a disc of this radius (tiles) and this cost per tile
ROUTE_UNIT_RADIUS = 6
ROUTE_UNIT_COST = 1.5
#: weight of the defence discs that cover the target itself (the wave must enter them)
ROUTE_TARGET_WEIGHT = 0.3
#: route plans per target that refresh the progress watchdog (longer detours)
ROUTE_RESET_MAX = 3
#: cost per tile of the corridor band a failed wave took (hard)
ROUTE_BAND_COST = 2.0
#: route tiles at the end (the target's own approach) that are not banded
ROUTE_BAND_SKIP = 12
#: remembered failed sides / corridor cells at most
MAX_BAD_SECTORS = 4
MAX_BAD_CELLS = 64
#: no flank / rear waypoint for targets closer than this (tiles) to the staging point
FLANK_MIN_TILES = 24
#: a waypoint route longer than this many times the straight (octile) distance
#: (+ 10 tiles) drops the waypoint
FLANK_MAX_STRETCH = 2.5
#: approach angle bands (degrees off the bearing from the target to the staging point)
FLANK_BAND = (60.0, 120.0)
REAR_BAND = (135.0, 180.0)
#: waypoint score penalty per 15 degrees outside the band; points further
#: than FLANK_BAND_SLACK degrees outside it are not used
FLANK_ANGLE_PEN = 40.0
FLANK_BAND_SLACK = 15.0
#: hard: the wave waits at the flank point up to this long (s) until this share is in
FLANK_REGROUP_S = 20.0
FLANK_REGROUP_SHARE = 0.75
#: the flank point counts as passed this many route tiles before it
FLANK_PASS_TILES = 8
#: hard flank / rear waves sneak (no side sieges, no bystander fights) while
#: more than this many path tiles from the target ...
SNEAK_HOLD_TILES = 14
#: ... and only fight armed units this close (tiles) or shooting at the wave
SNEAK_CONTACT_TILES = 6
#: the first half of a flank / rear route (to the waypoint) keeps this far
#: (tiles) off the target, so the wave goes round instead of past it
FLANK_KEEP_OFF_TILES = 7
#: a failed wave only blames its approach (side, corridor) when it failed
#: within this many tiles (path or straight) of its target ...
APPROACH_BLAME_TILES = 20
#: ... and on hard only the corridor this many route tiles behind that point
ROUTE_BAND_BACK = 32
#: normal / hard: a wave this long (s) overdue launches with this share of its size
LATE_LAUNCH_AFTER = 240.0
LATE_LAUNCH_SHARE = 0.35
#: approach modes of a wave (``wave_mode``)
WAVE_MODES = ("direct", "avoid", "flank", "rear")

#: unit roles that fly (ignored when hunting last-seen enemy positions)
FLYING_ROLES = frozenset(r for (_f, r), d in data.UNITS.items() if d.flying)

# -- feature update 3 (ARCHITECTURE.md section 10) ----------------------------
#: own roles the "150mm cannon" upgrade improves
CANNON_ROLES = ("heavy", "cannon_truck", "cannon_tower")
#: own roles the trophy system protects
TROPHY_ROLES = ("heavy", "cannon_truck")
#: enemy unit roles that fire rockets / missiles (the trophy system's prey)
ROCKET_ROLES = frozenset(r for (_f, r), d in data.UNITS.items()
                         if any(data.WEAPONS[w].projectile == "rocket" for w in d.weapons)
                         or d.salvo is not None)
#: enemy unit roles whose weapons start burning fields (faction update)
FIRE_ROLES = frozenset(r for (_f, r), d in data.UNITS.items()
                       if any(data.WEAPONS[w].fire is not None for w in d.weapons))
#: how much a bulldozer repair of an own building is worth (missing hp x this)
REPAIR_IMPORTANCE = {"main_building": 3.0, "refinery": 2.5, "power_plant": 2.2,
                     "vehicle_factory": 2.0, "oil_rig": 1.6, "barracks": 1.5,
                     "cannon_tower": 1.5, "flak_tower": 1.3, "light_tower": 1.3,
                     "harbor": 2.0, "concrete_wall": 0.3}
#: section 129: the full share of Hawks with tank rockets from this share of vehicles on
TANK_HAWK_VEHICLES = 0.4
#: with this much oil the AI also buys upgrades it has no special use for
#: (in this order)
SPARE_OIL = 4000.0
#: section 88: upgrades cost up to 3000 - with this many researched, a due cruise
#: missile launcher and its first missile come first, for this long (s) at most
LAUNCHER_FIRST_UPGRADES = 1
LAUNCHER_FIRST_TIME = 900.0
#: ... but for these (section 129): cheap and used at once, or paid back by the oil
LAUNCHER_NOT_BEFORE = ("tank_destroyer", "drill_improvement")
SPARE_UPGRADES = ("cannon_150mm", "trophy_system", "napalm", "medic_training", "recon_drop")
SPECIAL_FORCES_EASY_S = 1200.0  # easy: Special Force Training after 20 min, when rich
#: -- section 77: Mortar Teams, the Mortar Jeep, Special Force Training
#: section 132: Minelayer and Scavengers - earliest, combat units owned first, oil kept beyond
#: the price, s between two; mines this far (tiles) from the base centre, this far apart
FIELD_CREW_AFTER = 420.0
FIELD_CREW_ARMY = 6
FIELD_CREW_SPARE = 500.0
FIELD_CREW_GAP = 150.0
LAND_MINE_FROM = 13.0
LAND_MINE_TO = 24.0
LAND_MINE_APART = 2.5
LAND_MINE_JOB_S = 45.0
SALVAGE_AI_TILES = 34.0         # a Scavenger is sent to wrecks this close to the base

MORTAR_AFTER = 200.0            # earliest Mortar Team
MORTAR_ARMY_MIN = 4             # combat units the AI owns before it trains one
MORTAR_SPARE = 300.0            # oil kept beyond the price of a Mortar Team
MORTAR_GAP = 60.0               # least time between two trained teams
MORTAR_NEAR_TILES = 22.0        # a wave this close to its target: the teams deploy at it
MORTAR_ATK_TILES = (8.0, 7.0, 9.0, 6.5)    # firing distance from the wave target (range 9.5)
MORTAR_DEF_TILES = (6.0, 5.0, 7.0, 8.0)    # tiles behind the defence line
MORTAR_IDLE_S = 40.0            # a fortified attack team without a target packs up after this
MORTAR_SEAT_S = 60.0            # a rider has this long to get in
MORTAR_SEAT_RETRY = 120.0       # ... and the team waits this long before the next try
MORTAR_SEARCH_PAUSE = 8.0       # last stand: s until a failed search for a fire post is repeated
MORTAR_JEEP_BOARD_S = 60.0      # the crew has this long to board the jeep
MORTAR_JEEP_RETRY = 120.0       # pause after a failed / reverted jeep job
MORTAR_JEEP_BACK = 3.2          # tiles: an enemy this close makes the jeep back off (min range 3)
MORTAR_JEEP_HP = 0.5            # below this share of hp the jeep goes to repair
MORTAR_TOWERS = ("light_tower", "cannon_tower")
#: least oil kept when a bulldozer starts a building repair
BUILDING_REPAIR_MIN_OIL = 250.0
#: energy consumers the AI switches off on low power (first to last); they
#: are switched on again in the reverse order once the power is back
#: the science center waits this long (after ``science_after``) for the first heavy helicopter
SCIENCE_HELI_WAIT = 120.0
#: enemy starts up to this much further away than the nearest count as equally near
START_TIE = 1.1
#: enemy engineers this close to an own building are hunted by this many defenders
SABOTEUR_ALERT_TILES = 4
SABOTEUR_HUNTERS = 3
#: counter-fire (data.MUZZLE_FLASH): glimpses of long-range shooters are
#: remembered this long (s); hunters look for one at most this long (s),
#: only units within this many tiles of the glimpse are sent and only after
#: shooters at most this many tiles beyond the defense zone
COUNTER_MEMORY = 30.0
COUNTER_TIMEOUT = 60.0
COUNTER_TILES = 40
COUNTER_ZONE_EXTRA = 6
#: a wave meeting a field army this much stronger (within the tiles) falls back
OUTMATCHED_RATIO = 1.5
OUTMATCHED_TILES = 12
OUTMATCHED_HOME_TILES = 18
OUTMATCHED_BASE_TILES = 20
#: finishing off a beaten enemy (section 123): not before this time (s), only if its base was in
#: sight during the last ``FOE_LOOK_TTL`` s; the next wave follows after ``FINISH_PAUSE`` s with
#: this share of the usual size
FINISH_AFTER = 360.0
FOE_LOOK_TTL = 300.0
FINISH_PAUSE = 20.0
FINISH_SIZE = 0.4
#: ... and clearly stronger than the enemy (the look not older than so many s): this share
EDGE_LOOK_TTL = 150.0
EDGE_SIZE = 0.6
#: three or more players: whom the waves go for is looked at this often (s) and kept for so long;
#: a beaten enemy counts as this much nearer (share of the way + ``PREY_NEAR_TILES``), what belongs
#: to the others as this much further away
PREY_EVERY = 4.0
PREY_HOLD = 180.0
PREY_NEAR_TILES = 15.0
PREY_BEATEN = 0.55
PREY_OTHERS = 2.5
#: a base counts as looked at when most points on a circle of so many tiles round its middle are
#: explored; three or more players: a base not in sight for so long (s) gets the Com Station's look
WALKED_TILES = 8.0
RECON_FOE_S = 240.0
#: hunt for the remains: the map is looked at in squares of so many tiles, a square with an oil
#: field counts as this much nearer; s for one square, s until the next squad
HUNT_CELL = 10
HUNT_FIELD_TILES = 15.0
HUNT_CELL_S = 45.0
HUNT_RETRY = 60.0
#: ... times this for each hunt for the same enemy in vain (up to the second)
HUNT_VAIN = 3.0
#: broke without bulldozer / refinery: buildings sold first to restart
EMERGENCY_SELL_ORDER = ("missile_launcher", "science_center", "com_station", "repair_station",
                        "heliport", "concrete_wall", "flak_tower", "cannon_tower", "light_tower",
                        "barracks", "vehicle_factory")
EMERGENCY_SELL_AFTER = 240.0
#: s between two emergency sales (the refund must reach the bulldozer / refinery first)
EMERGENCY_SELL_PAUSE = 10.0
#: broke: a spare harvester is sold (on a repair station pad) before a building;
#: at least this many harvesters stay, the drive to the pad may take this long (s)
EMERGENCY_KEEP_HARVESTERS = 2
EMERGENCY_HARV_WAIT = 40.0
#: a harvester that did not reach the pad in time: buildings are sold instead for this long (s)
EMERGENCY_HARV_RETRY = 120.0
#: no oil rig: s the reserve may try to save up its price before anything is sold
EMERGENCY_RIG_GRACE = 30.0
#: this long (s) without any income (no rig, or nobody to fetch the oil) and with less oil
#: than this: the next wave goes with whatever army is left - it will not grow any more
LAST_STAND_AFTER = 300.0
LAST_STAND_OIL = 2000.0
#: the last stand ends with an income, or with this much oil (a refund does not end it)
LAST_STAND_OFF_OIL = 4500.0
#: s without income after which a field that nobody made use of no longer counts as hope
LAST_STAND_NO_HOPE = 900.0
#: last stand without any field left: with less oil than this the next building is sold, in
#: this order (one building that trains fighters stays); a new wave follows this soon (s)
LAST_STAND_SELL_BELOW = 500.0
LAST_STAND_SELL_ORDER = EMERGENCY_SELL_ORDER[:-2] + (
    "oil_rig", "sea_oil_rig", "harbor", "airfield", "oil_reservoir", "refinery", "vehicle_factory",
    "barracks", "power_plant", "main_building")
LAST_STAND_TRAINERS = ("barracks", "vehicle_factory")
LAST_STAND_PAUSE = 45.0
#: ... once this has begun it goes on for at least so long (s)
LAST_STAND_HOLD = 60.0
#: ... and with nothing trained for this long (s) the next building goes, whatever oil is left
LAST_STAND_UNUSED = 60.0
#: ... a harvester / bulldozer that did not reach the pad in time is sent again after this long (s);
#: after so many failed drives the repair station is no longer kept for it
LAST_STAND_PAD_RETRY = 30.0
LAST_STAND_PAD_TRIES = 2
#: ... but while there is oil or a building to turn into fighters it first waits for this many
#: (a few at a time die in front of the main building's gun), this long (s) after the last sale
LAST_STAND_MASS = 32
LAST_STAND_ARM_S = 120.0
#: ... and runs at a known gun from this far (tiles) instead of regrouping in its reach
LAST_STAND_CHARGE_TILES = 16
#: a last wave that did nothing for this long (s: no kill, no loss, no damage, no new ground -
#: this many tiles from everywhere it has been) is released, the next one takes over
LAST_STAND_IDLE = 120.0
LAST_STAND_STEP_TILES = 6
#: ... as is one that has not fought for this long (s) while so many times its fighters that
#: can break buildings stand ready at home
LAST_STAND_QUIET = 20.0
LAST_STAND_REST = 4
#: once a side has had a last stand its tanker is an income for this long (s) after a delivery
LAST_STAND_TANKER = 180.0
#: ... and those are mostly the ones that bring buildings down
LAST_STAND_WEIGHT = {"rocket_soldier": 4.0, "flamethrower": 2.0}
POWER_SAVE_ORDER = ("science_center", "missile_launcher", "repair_station", "com_station")
#: siege: fortified cannon trucks stand this far (tiles) from the defence they
#: shell (the first distance outside every known defence wins) ...
SIEGE_TRUCK_TILES = (12.0, 13.5, 15.0, 16.5)
#: ... the spotting sniper this far from the defence's footprint (inside its
#: sight, outside the range of light / cannon towers and main buildings)
SIEGE_SNIPER_TILES = 9.5
#: a siege is given up after this long (s); the same defence is not besieged
#: again for SIEGE_RETRY s
SIEGE_TIMEOUT = 150.0
SIEGE_RETRY = 240.0
#: a siege-capable wave (cannon truck + sniper) takes on this much more defence
SIEGE_POWER_MULT = 3.0
#: a siege-capable wave besieges every known defence within this many tiles
SIEGE_NEAR_TILES = 16.0
#: least time between two artillery marks of one sniper (s)
MARK_PAUSE = 4.0
#: engineer sabotage raids: given up after this long, pause between two (s)
RAID_TIMEOUT = 150.0
RAID_PAUSE = 150.0
#: least time between two scanner drops (s)
SCANNER_PAUSE = 45.0
#: defensive artillery: not before this time (s), only with this many other
#: fighters at home; re-positioned at most every ARTILLERY_MOVE s
ARTILLERY_AFTER = 300.0
ARTILLERY_MIN_HOME = 4
ARTILLERY_MOVE = 120.0
#: the picket sniper stands this far (tiles) beyond the staging point
PICKET_TILES = 5.0
#: own infantry this close (tiles) in front of a moving enemy crusher steps aside
DODGE_TILES = 2.5
#: hard AIs drive heavy vehicles over enemy infantry this close (tiles)
CRUSH_HUNT_TILES = 3.5
#: walls: earliest time, least oil, retry pause; distance (tiles) from the main
#: building, segments per side and half the width of the gap in the middle
WALL_AFTER = 600.0
WALL_MIN_OIL = 1500.0
WALL_RETRY = 120.0
WALL_TILES = 12
WALL_HALF = 4
WALL_GAP = 2
#: walls must not cut paths: checked by a flood fill this far (tiles) around the HQ
WALL_CHECK_TILES = 30

# -- faction update (ARCHITECTURE.md section 11) ------------------------------
#: lobbing units (catapult trucks) besiege a defence from this far (tiles from
#: its centre; the first distance outside every known defence and inside the
#: weapon's reach wins)
SIEGE_LOB_TILES = (9.0, 10.0, 11.0, 12.0)
#: idle bulldozers ram undefended enemy buildings within this many tiles of
#: the base core - spare ones also of the own rigs / refineries (section 13, I2)
RAM_TILES = 16.0
#: a barrel is not thrown where own units (other than heavy armour) stand
#: within this many tiles of the impact (the burning field hurts them too)
BARREL_SAFE_TILES = 2.5
#: flamethrower burn raids on exposed enemy oil rigs: given up after this
#: long, pause between two (s); flamethrowers sent, escort size by difficulty
BURN_TIMEOUT = 150.0
BURN_PAUSE = 120.0
BURN_FLAMERS = 2
#: worth (in oil) of enemy buildings for a cruise missile strike, scaled by
#: the share of their hp the blast takes (a kill counts 1.5x); units are
#: worth their price.  Power plants are cheap but a low-power base is crippled.
MISSILE_WORTH = {"power_plant": 1500.0, "refinery": 1800.0, "vehicle_factory": 1800.0,
                 "heliport": 1300.0, "repair_station": 1100.0, "science_center": 1700.0,
                 "missile_launcher": 2200.0, "com_station": 1000.0, "barracks": 700.0,
                 "oil_rig": 700.0, "cannon_tower": 800.0, "flak_tower": 700.0,
                 "light_tower": 400.0, "main_building": 600.0, "concrete_wall": 0.0}
#: missiles are saved for (army production waits) at once while at least this
#: share of ``army_cap`` fighters stands ...
MISSILE_ARMY_SHARE = 0.5
#: ... or, with a basic defence force (``_army_ready``), once a launcher has
#: stood empty this long (s): a launcher that is never fed wastes its price
MISSILE_IDLE_SAVE = 120.0
#: the least strike worth halves over this long (s) once a missile is ready
MISSILE_PATIENCE = 240.0
#: a ready missile is looked at (and aimed) at most this often (s)
MISSILE_CHECK = 2.0
#: ground units are never sent to a burning tile: the destination moves to
#: the nearest tile without fire within this many tiles
FIRE_AVOID_TILES = 6

#: brains run in this order, one per think slot
BRAINS = ("intel", "economy", "production", "military")


def _strict_default() -> bool:
    """Exceptions propagate under pytest or with ``WASTELAND_AI_STRICT=1``."""
    return bool(os.environ.get("WASTELAND_AI_STRICT") == "1"
                or os.environ.get("PYTEST_CURRENT_TEST"))


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def _rect_d(x: float, y: float, x0: float, y0: float, x1: float, y1: float) -> float:
    """Distance of point (x, y) from the rectangle (x0, y0)-(x1, y1) (0 inside)."""
    return math.hypot(max(0.0, x0 - x, x - x1), max(0.0, y0 - y, y - y1))


def _octile(ax: int, ay: int, bx: int, by: int) -> float:
    """Shortest 8-way grid distance (tiles) between two tiles."""
    dx, dy = abs(ax - bx), abs(ay - by)
    return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)


def _path_len(tiles) -> float:
    """Length (tiles) of a tile path."""
    return sum(math.hypot(tiles[k + 1][0] - tiles[k][0], tiles[k + 1][1] - tiles[k][1])
               for k in range(len(tiles) - 1))


def _seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Distance of point (px, py) from the segment (ax, ay)-(bx, by)."""
    dx, dy = bx - ax, by - ay
    ln2 = dx * dx + dy * dy
    t = 0.0 if ln2 <= 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / ln2))
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def siege_power(unit) -> float:
    """How much a unit contributes to assaulting a defended position.

    Durability (hp) times damage per second against buildings, so that
    rifle infantry barely counts while cannon trucks / heavies do.
    """
    dps = 0.0
    for w in unit.weapons:
        if w.targets_ground:
            dps = max(dps, w.damage * w.burst * data.damage_multiplier(w.warhead, "building")
                      / max(0.05, w.cooldown))
    return unit.hp / 100.0 * (dps + 5.0)


def field_power(unit) -> float:
    """Rough strength of a unit in a field battle (durability x firepower)."""
    dps = 0.0
    for w in unit.weapons:
        dps = max(dps, w.damage * w.burst / max(0.05, w.cooldown))
    return unit.hp / 100.0 * (dps + 5.0)


_OFFSETS_CACHE: Dict[int, List[Tuple[int, int]]] = {}


def _offsets(radius: int) -> List[Tuple[int, int]]:
    """Tile offsets within ``radius`` sorted by distance (cached)."""
    off = _OFFSETS_CACHE.get(radius)
    if off is None:
        off = [(dx, dy) for dy in range(-radius, radius + 1)
               for dx in range(-radius, radius + 1) if dx * dx + dy * dy <= radius * radius]
        off.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], p[1], p[0]))
        _OFFSETS_CACHE[radius] = off
    return off


class AIController:
    """Computer player ``pid`` of ``world`` at the given difficulty.

    Call :meth:`update` once per simulation tick (before or after
    ``world.update``).  The controller only issues ``cmd_*`` commands.
    """

    #: if True, exceptions inside the AI propagate (tests); otherwise they are
    #: logged once and the AI keeps going.  ``None`` = decide from environment.
    strict: Optional[bool] = None

    def __init__(self, world, pid: int, difficulty: str = "normal"):
        self.world = world
        self.pid = int(pid)
        self.difficulty = difficulty if difficulty in PROFILES else "normal"
        self.prof = PROFILES[self.difficulty]
        self.rng = random.Random((int(getattr(world, "seed", 0)) * 1009 + 31 * self.pid + 7)
                                 & 0xFFFFFFFF)
        self.clock = 0.0                    # accumulated update() time
        self.slot_t = 0.0                   # time until the next brain runs
        self.slot = self.pid % len(BRAINS)  # stagger the two AIs
        self.errors = 0
        # --- intel ---
        #: id -> [role, x, y, tx, ty, w, h, last_seen, owner]  (the owner is
        #: missing in old saves / hand-made entries: see :meth:`_kb_owner`)
        self.known_buildings: Dict[int, list] = {}
        #: free-for-all (section 26): the enemy whose base the army aims at
        self.focus_pid: Optional[int] = None
        #: section 123: enemy -> last time the middle of its base was in sight
        self.foe_look: Dict[int, float] = {}
        self.beaten: List[int] = []                  # enemies that are nearly gone, as far as known
        self.edge = False                            # clearly stronger than ``prey``, as far as known
        self.prey: Optional[int] = None              # the enemy the waves go for, since
        self.prey_t = -1e9
        self.judged_t = -1e9                         # last look at these three
        #: squad looking for the last buildings / units of an enemy {"foe", "units": [ids],
        #: "x", "y", "t", "seen": [squares looked at]}
        self.hunt: Optional[dict] = None
        #: a wave below the usual size was sent for this enemy only (three or more players)
        self.wave_for: Optional[int] = None
        #: enemy -> [time of the next hunt, hunts in vain]
        self.hunt_rest: Dict[int, list] = {}
        self.hunts = 0                               # counter (statistics / tests)
        #: id -> [role, last_seen, x, y, faction, owner]   (recently seen enemy units,
        #: for counters; older entries may be shorter)
        self.seen_units: Dict[int, list] = {}
        self.hp_memory: Dict[int, float] = {}
        self.threats: List[int] = []                 # enemy ids threatening the base
        self.threat_pos: Optional[Tuple[float, float]] = None
        self.threat_t = -1e9                         # last time a threat was seen
        self.dry_threat_t = -1e9                     # ... one that is no ship (section 93)
        self.enemy_guess: Tuple[float, float] = self._initial_enemy_guess()
        self.search_done: List[int] = []             # oil field ids already searched
        self.own_rigs: Dict[int, int] = {}           # field id -> own rig id
        self.field_lost: Dict[int, float] = {}       # field id -> time its rig was lost
        self.field_losses: Dict[int, int] = {}       # field id -> rigs lost there
        #: [field id, since] the escort looks at before a rig goes there (section 125)
        self.claim: Optional[list] = None
        self.claim_wish: Optional[int] = None        # ... the field wanted at the last look
        #: [x, y, time] points to search (around destroyed enemy buildings)
        self.search_spots: List[list] = []
        # --- economy ---
        self.site_attempts: Dict[int, int] = {}     # site id -> resume attempts
        self.blacklist: List[int] = []              # unreachable construction sites
        self.planned: Optional[str] = None          # next building we save oil for
        self.planned_essential = False
        self.no_spot: Dict[str, float] = {}         # role -> time no site was found
        self._rig_cache: Dict[tuple, Optional[Tuple[int, int]]] = {}
        # --- production ---
        self.next_unit: Optional[str] = None
        # --- military ---
        self.staging: Optional[Tuple[float, float]] = None
        self.defending = False
        self.wave: List[int] = []
        self.wave_size0 = 0
        self.wave_no = 0
        self.wave_target: Optional[list] = None      # [x, y, eid or None]
        self.wave_leg: Optional[Tuple[float, float]] = None
        self.wave_leg_t = 0.0
        #: ground route of the wave to its target (A* tile path) and the index
        #: of the route tile the wave has progressed to
        self.wave_route: Optional[List[Tuple[int, int]]] = None
        self.wave_route_i = 0
        self._route_rem: List[float] = []            # path tiles left from route[i]
        self._replan_t = -1e9                        # last time the route was planned
        self.wave_best = 1e9                         # least path distance seen (tiles)
        self.wave_prog_t = 0.0                       # last time the wave made progress
        self.wave_direct = False                     # stalled: moving straight at the target
        # sneaky approaches (section 24): "direct" | "avoid" | "flank" | "rear"
        self.wave_mode = "direct"
        self.wave_wp: Optional[List[float]] = None   # flank / rear waypoint [x, y] px
        self.wave_wp_i = -1                          # route index of the waypoint
        self.wave_wp_t = 0.0                         # regroup start at the waypoint (0: none)
        self.wave_side = -1                          # approach sector 0..7 seen from the target
        self.wave_replans = 0                        # watchdog refreshes by re-plans (per target)
        self.flank_next = False                      # hard: the next wave must flank
        self.bad_sectors: List[list] = []            # [sector, until] of failed approaches
        self.bad_route_cells: List[int] = []         # 4x4 cells of a failed corridor (hard)
        self.bad_route_until = 0.0
        self._detour_counted = False                 # route_detours counted for this target
        self.avoid_waves = 0                         # counters (statistics / tests)
        self.flank_waves = 0
        self.rear_waves = 0
        self.route_detours = 0
        self.approach_switches = 0
        self.failed_approaches = 0
        self.flank_degrades = 0
        self.escort: List[int] = []                  # home units guarding a contested rig
        self.next_attack_t = self.prof["first_attack"] + self.rng.uniform(
            -self.prof["jitter"], self.prof["jitter"])
        self.scout_id: Optional[int] = None
        self.retreating: List[int] = []
        self.attacks_launched = 0
        # --- content update: abilities ---
        self.air_seen_t = -1e9                       # last time enemy aircraft were seen
        self.bomb_t = -1e9                           # last bomb run ordered
        self.bomb_wait_t: Optional[float] = None     # since when ready bombers find no target
        self.salvo_skips = 0                         # easy: good salvo chances let pass
        self.repair_seen = False                     # owned a repair station last think
        self.repair_lost_t = -1e9                    # last time the repair station was lost
        self.heavy_next_t = 0.0                      # earliest next heavy helicopter order
        #: heavy helicopter flying a vehicle to the front:
        #: {"heli": id, "unit": id, "dest": [x, y], "state": "pickup"|"carry", "t": start}
        self.ferry: Optional[dict] = None
        #: counters (statistics / tests): salvos fired, bomb runs, repairs, ferry flights
        self.salvos = 0
        self.bomb_runs = 0
        self.repairs = 0
        self.ferries = 0
        # --- feature update 3 ---
        self.research_t = -1e9                       # last research started
        self.recon_t = -1e9                          # last com station recon
        self.scanner_t = -1e9                        # last scanner drop
        self.wall_t = -1e9                           # last wall attempt
        self.raid_t = -1e9                           # last sabotage raid launched
        self.artillery_t = -1e9                      # last artillery re-positioning
        self.sniper_t = -1e9                         # last sniper ordered
        self.mutant_t = -1e9                         # last Sand Mutant ordered
        self.mutant_jobs: Dict[int, dict] = {}       # mutant id -> {"target": building id, "t"}
        self.mutant_raid_t = -1e9                    # last mutant raid launched
        self.mutant_dig_t: Dict[int, float] = {}     # uid -> last dig-in attempt
        self.mutant_cmd_t: Dict[int, float] = {}     # uid -> last remote-charge order
        self.ruin_garrisons = 0                      # riflemen sent into neutral ruins
        self.landmark_garrisons = 0                  # riflemen sent into landmarks (section 46)
        self.loot_grabs = 0                          # loot cache grabs (military bases)
        self.uranium_trips = 0                       # bulldozers sent for uranium
        self.uranium_aborts = 0                      # trips called off (an enemy got there first)
        self.uranium_loads = 0                       # carriers sent to deliver it
        self.uranium_job: Optional[Tuple[int, Optional[int], Optional[int]]] = None
        #   (dozer id, site id, crate id) of the uranium trip under way
        self.uranium_failed: Dict[str, float] = {}   # "s<sid>" / "c<crate>" -> time a trip failed
        self.rad_escapes = 0                         # units moved out of radiation
        self.mutant_raids = 0                        # sabotage raids sent
        self.mutant_knives = 0                       # knife rushes
        self.mutant_charges = 0                      # remote charges set
        self.mutant_blasts = 0                       # remote charges detonated
        self.engineer_t = -1e9                       # last engineer ordered
        self.switched_off: List[int] = []            # buildings the AI disabled (low power)
        #: home cannon trucks fortified at the front: id -> [x, y] of their spot
        self.artillery: Dict[int, list] = {}
        self.picket_id: Optional[int] = None         # sniper spotting for the artillery
        #: section 69: the Recon Outpost {"jeep", "snipers": [ids], "state": "board" |
        #: "move" | "post" | "back", "spot": [x, y], "t"}
        self.outpost: Optional[dict] = None
        #: section 69: Longbows fortified as anti-air at the base: id -> [x, y]
        self.aa_posts: Dict[int, list] = {}
        self.aa_train_t = -1e9                       # last Longbow trained for a post
        self.outpost_next_t = 0.0                    # earliest next outpost
        self.outposts_formed = 0                     # outposts that reached their post
        #: siege of a defence by the wave: {"target", "x", "y", "spot": [x, y],
        #: "sspot": [x, y], "trucks": [ids], "snipers": [ids], "t"}
        self.siege: Optional[dict] = None
        self.siege_failed: Dict[int, float] = {}     # building id -> time a siege gave up
        #: engineer sabotage raid: {"eng": id, "escort": [ids], "target": id, "t"}
        self.raid: Optional[dict] = None
        #: counters (statistics / tests)
        self.building_repairs = 0
        self.bridge_rebuilds = 0        # fallen bridges sent a bulldozer to (section 32)
        self.researches = 0
        self.sabotages = 0
        self.marks = 0
        self.recons = 0
        self.sieges = 0
        self.scanner_drops = 0
        self.sold = 0
        self.walls = 0
        self.field_repairs = 0
        # --- faction update (ARCHITECTURE.md section 11) ---
        #: flamethrower burn raid on an exposed enemy oil rig:
        #: {"units": [flamer ids], "escort": [ids], "target": id, "t"}
        self.burn: Optional[dict] = None
        self.burn_t = -1e9                           # last burn raid launched
        self.missile_wait_t: Optional[float] = None  # since when a ready missile waits
        self.launcher_empty_t: Optional[float] = None  # since when a launcher stands empty
        #: counters (statistics / tests)
        self.missiles_bought = 0
        self.missiles = 0                            # missiles launched
        self.homing_missiles = 0                     # ... at a sniper's designation
        self.designations_made = 0                   # section 14: laser designations
        self.burn_raids = 0
        self.med_t = 0.0            # next MedVehicle crewing check (section 15)
        self.rig_attacks = 0                         # flamer / barrel orders on enemy rigs
        self.fire_escapes = 0                        # units moved out of a fire
        # --- artillery / transport update (ARCHITECTURE.md section 13) ---
        self.detections = 0                          # DETECTOR pulses fired
        self.hq_garrisons = 0                        # infantry sent into the main building
        self.dozer_hides = 0                         # bulldozers hidden in it
        self.reservoirs = 0                          # oil reservoirs started
        self.tanker_modes = 0                        # bulldozers switched to tanker mode
        self.tanker_trips = 0                        # tanker orders to a field
        self.tanker_list: List = []                  # bulldozers in tanker mode (this tick)
        self.tanker_t: Dict[int, float] = {}         # uid -> last mode switch (flip-flop guard)
        self.hq_quiet_t = -1e9                       # last time an enemy was close to the HQ
        self.rams = 0                                # bulldozers sent to ram a building
        self.walls_seen = 0                          # most enemy wall segments seen at once
        #: counter-fire: glimpsed long-range shooters {id: [x, y, time seen]}
        #: and the hunt for one {"src", "x", "y", "units": [ids], "t"}
        self.flash_seen: Dict[int, List[float]] = {}
        self.counter: Optional[dict] = None
        self.counter_hunts = 0
        # transient (recomputed): oil to save for the next upgrade, visible
        # enemy crushers, last mark per sniper, last missile check
        self.research_save = 0.0
        self._crushers: List[int] = []
        self._mark_t: Dict[int, float] = {}
        self._missile_check_t = -1e9
        self._missile_recon = False                  # a ready missile wants the recon
        self.missile_save = 0.0                      # oil production keeps for a missile
        self.emergency_need = 0                      # oil kept to restart the economy
        self.emergency_t = -1e9                      # last emergency sale (world time)
        self.emergency_harv = (None, 0.0)            # harvester driving to be sold, since
        #: all in: vehicle -> [failed drives to the pad, time of the next one]
        self.pad_tries: Dict[int, List[float]] = {}
        self.norig_t: Optional[float] = None         # since when no oil rig stands
        self.broke_t: Optional[float] = None         # since when there is no income at all
        self.restart = False                         # broke without a harvester: build only for it
        self.last_on = False                         # the last stand has begun (``_last_stand``)
        self.last_t: Optional[float] = None          # begin of the newest last stand
        self.all_in_t: Optional[float] = None        # begin of the all-in that is on
        self.income_t: Optional[float] = None        # since when it has what brings an income
        self.train_t = -1e9                          # last army order (or the army was full)
        self.air_t = -1e9                            # all in: last time armed aircraft were at work
        self.earned = [0.0, -1e9]                    # oil delivered so far, time of the last load
        #: the last wave at work {"no", "t": last deed, "n", "kills", "low": {target: hp},
        #: "seen": [[x, y]], "hit": last fight} (``_wave_spent``)
        self.wave_watch: Optional[dict] = None
        self._desig_t: Dict[int, float] = {}         # sniper -> start of its designation
        # --- section 47: Lakes / Islands (airlifts; used only in _island_mode) ---
        #: heavy helicopters kept in transport mode for airlifts (not bombers)
        self.lifters: set = set()
        #: the airlift of the current wave: {"tid", "lz": [x, y], "pz": [x, y],
        #: "state", "t", "prog_t", "first_drop_t", "last_t", "n_there",
        #: "sent": [heli ids flying cargo to the LZ], "esc_t"}
        self.airlift: Optional[dict] = None
        #: wave units left on enemy land when a wave ended (they hold there)
        self.beachhead: List[int] = []
        self.beach_pt: Optional[List[float]] = None  # [x, y] the beachhead holds
        self.lift_next_t = 0.0                       # earliest replacement lifter order
        self.lift_lost: List[list] = []              # [x, y, time] lifters lost
        self.lift_trips = 0                          # counters (statistics / tests)
        self.lift_losses = 0
        self.lift_stalls = 0
        self.airlifts = 0
        self.lift_recons = 0
        self.lift_evacs = 0
        self.lift_commandos = 0
        self._route_fail_t = -1e9                    # last failed wave route (Lakes / Islands)
        self._scout_t = -1e9                         # last ground scout order (island mode)
        self.lift_recon_t = -1e9                     # last recon asked for by an airlift
        self.beach_evac = False                      # hard: fly the beachhead home
        self._snap_comp = 0                          # building-aware comp for _snap (assault)
        self._ground_full = False                    # island mode: only aircraft are trained
        self._island_key = None                      # cache of _island_mode
        self._island_val = False
        self._dfields: Dict[tuple, object] = {}      # ground distance fields (Lakes / Islands)
        # --- section 54: Islands (sealifts by landing craft) ---
        #: landing craft the AI owns (ids; a lost one is noticed and replaced later)
        self.boats: set = set()
        self.boat_next_t = 0.0                       # earliest replacement boat order
        self.sealifts = 0                            # counters (statistics / tests)
        self.sea_trips = 0
        self.sea_stalls = 0
        self.boat_losses = 0
        self.harbors = 0
        self._sea_cache = None                       # (key, {water body: shore tiles})
        self.sea_fail_t = -1e9                       # last sealift without a landing shore
        self._sea_unexplored = False                 # the last landing shore search met fog
        # --- section 60: warships (corvettes / U-Boats) and their fleet ---
        #: a navy is useful off Islands maps (latched once seen: ``navy_why``
        #: "ships" / "attacked" / "reach"; ``navy_pt`` a water point of that body)
        self.navy_on = False
        self.navy_why = ""
        self.navy_pt: Optional[List[float]] = None
        self.navy_check_t = -1e9                     # last look at the water near the enemy
        self.warships: set = set()                   # own corvettes / U-Boats (ids)
        self.warship_next_t = 0.0                    # earliest replacement warship order
        #: the fleet's job: {"kind": "raid" | "escort", "tid", "spot": [x, y], "t", "ships"}
        self.fleet: Optional[dict] = None
        self.fleet_next_t = 0.0                      # earliest next raid
        self.sweep_next_t = 0.0                      # earliest next patrol (section 69)
        self.fleet_repair: List[int] = []            # warships sailing home to be repaired
        self.mine_plan: List[list] = []              # [x, y] sea mine spots
        self.mine_h: Optional[int] = None            # the harbor the plan was made for
        #: section 132: land mine spots, [minelayer id, spot index, start time], next training
        self.field_plan: List[list] = []
        self.field_plan_t = -1e9
        self.field_job: Optional[list] = None
        self.field_next_t = 0.0
        self.mine_job: Optional[list] = None         # [corvette id, spot index, start time]
        #: section 62: tanker escorts ``{warship id: oil tanker id}``, the last
        #: alert (enemy warship on the tankers' water, tanker / sea rig hit or
        #: lost), the hp of the tankers / sea rigs at the last look, the time of
        #: that look
        self.convoy: Dict[int, int] = {}
        self.convoy_alert_t = -1e9
        self.convoy_hp: Dict[int, float] = {}
        self.convoy_tick_t = -1.0
        #: ... and when an escorted tanker was last at work
        self.convoy_seen: Dict[int, float] = {}
        #: section 71: the Corvette's Auxiliary module - the running equip /
        #: unload job {"ship", "kind" (deck role, "" = back to Mining), "veh",
        #: "state" ("dock" / "berth" / "board" / "unload"), "t", "berth",
        #: "shore", "trained"}, the last air threat at sea / shore target, the
        #: earliest next job, the deck roles at the last look {ship id: role}
        self.aux_job: Optional[dict] = None
        self.aux_air_t = -1e9
        self.aux_shore_t = -1e9
        self.aux_next_t = 0.0
        self.aux_decks: Dict[int, str] = {}
        self._aux_avail: Dict[str, List[int]] = {}   # deck vehicles at home (each military think)
        #: section 77: Mortar Teams {id: {"mode": "" | "def" | "atk", "ref": [x, y] | None,
        #: "post": [x, y] | None, "tgt_t": last time it had a target, "seat_next": earliest
        #: next rider}}, the rider job {"team", "unit", "t"}, the Mortar Jeep job {"jeep", "team",
        #: "state": "board" | "post" | "back" | "repair" | "unload", "t", "spot", "ref"}
        self.mortar: Dict[int, dict] = {}
        self.mortar_seat: Optional[dict] = None
        self.mortar_jeep: Optional[dict] = None
        self.mortar_jeep_next_t = 0.0
        self.mortar_train_t = -1e9
        #: last stand: failed searches for a fire post {slot | "jeep": [try again at, x, y]}
        self.mortar_wait: Dict[object, list] = {}
        self.mortar_stats = {k: 0 for k in MORTAR_STATS}
        #: counters (statistics / tests)
        self.navy = {k: (-1.0 if k.endswith("_t") else 0) for k in NAVY_COUNTERS}
        self._sail_cache = None                      # (npf labels, {field id: way by water})
        self._hw_cache = None                        # (key, {water body: size})
        # --- section 84: gunships ---
        #: gunship id -> its sortie [building id (-1: none), x, y, start time]
        self.gs_jobs: Dict[int, list] = {}
        self.gs_ids: set = set()                     # own gunships (ids)
        self.gs_next_t = 0.0                         # earliest replacement order
        self.gs_wait_t: Optional[float] = None       # no safe target since
        self.gs_tried: List[list] = []               # [x, y, time] sorties that are done
        self.gs_stats = {k: (-1.0 if k.endswith("_t") else 0) for k in GUNSHIP_STATS}
        # --- section 89: Fire Bombers ---
        self.fb_ids: set = set()                     # own ones (ids)
        self.fb_next_t = 0.0                         # earliest replacement order
        self.fb_rescue_t = 0.0                       # next look after planes in the open
        self.fb_look_t = 0.0                         # next look for a target
        self.fb_wait_t: Optional[float] = None       # no target since
        self.fb_stats = {k: 0 for k in BOMBER_STATS}
        self.fb_rest_t = 0.0                         # no take-off before
        self.fb_backs = 0                            # turned back since the last run flown
        self.fb_wing = 0        # parked bombers that would start together (section 133)
        self.fb_goals: Dict[int, list] = {}          # section 126: plane id -> [x, y, worth]
        # --- section 61: sea oil (naval refinery, sea oil rigs, oil tankers) ---
        self.sea_fids: List[int] = []                # offshore fields pumped / planned (in order)
        self.sea_rigs: Dict[int, list] = {}          # field id -> [own sea rig id, finished 0/1]
        self.sea_lost: Dict[int, list] = {}          # field id -> [time, rigs lost / failed orders]
        self.sea_tankers: set = set()                # own oil tankers (ids)
        self.sea_crane: Optional[int] = None         # the tanker on the crane job
        self.sea_next_t = 0.0                        # earliest replacement tanker order
        self.planned_wet = False                     # ``planned`` refinery goes into the water
        # --- section 63: tankers avoid shore fire ---
        #: rig id -> route plan {"ref", "sig", "t", "rig_r", "ref_r", "risk",
        #: "pause", "block"} (see ``_shore_plan``)
        self.sea_routes: Dict[int, dict] = {}
        #: remembered shore guns that are no known building: id -> [x0, y0, x1,
        #: y1 (tiles), reach (tiles), time] (hits on own tankers, fortified units)
        self.shore: Dict[int, list] = {}
        self.shore_hp: Dict[int, list] = {}          # tanker id -> [hp, attacker | -1] at the last look
        #: counters (statistics / tests)
        self.sea = {k: (-1.0 if k.endswith("_t") else 0) for k in SEA_COUNTERS}

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------
    def update(self, dt: float = SIM_DT) -> None:
        """Advance the AI clock; runs at most one brain per call (cheap)."""
        self.clock += dt
        self.slot_t -= dt
        if self.slot_t > 0.0:
            return
        self.slot_t += self.prof["think"] / len(BRAINS)
        if self.slot_t < 0.0:
            self.slot_t = 0.0
        brain = BRAINS[self.slot]
        self.slot = (self.slot + 1) % len(BRAINS)
        player = self._player()
        if player is None or player.defeated or self.world.winner is not None:
            return
        strict = self.strict if self.strict is not None else _strict_default()
        if strict:
            getattr(self, "_think_" + brain)()
            return
        try:
            getattr(self, "_think_" + brain)()
        except Exception:      # pragma: no cover - defensive: never crash the game
            self.errors += 1
            if self.errors <= 3:
                print(f"[ai {self.pid}] error in {brain} brain:", file=sys.stderr)
                traceback.print_exc()

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------
    def _player(self):
        try:
            return self.world.players[self.pid]
        except (IndexError, AttributeError):
            return None

    @property
    def faction(self) -> str:
        return self.world.players[self.pid].faction

    @property
    def time(self) -> float:
        return float(self.world.time)

    def _enemy_pids(self) -> List[int]:
        """Players this AI fights: everyone still in the game who is not an
        ally (section 80: team mates are never targets or threats)."""
        w = self.world
        allied = getattr(w, "allied", None)
        return [p.id for p in w.players if p.id != self.pid and not p.defeated
                and not (allied is not None and allied(p.id, self.pid))]

    def _hq(self):
        for b in self.world.buildings_of(self.pid):
            if b.role == "main_building":
                return b
        return None

    def _start_centre(self) -> Tuple[float, float]:
        m = self.world.map
        try:
            sx, sy = m.start_positions[self.pid]
            return ((sx + 1.5) * TILE, (sy + 1.5) * TILE)
        except (IndexError, TypeError, ValueError):
            return (m.width * TILE / 2.0, m.height * TILE / 2.0)

    def _initial_enemy_guess(self) -> Tuple[float, float]:
        """Without scouting info, assume the nearest other start holds an enemy
        (free-for-all); in a duel the opposite corner, as always.  Two players on
        a bigger map (section 115) need not sit in opposite corners."""
        m = self.world.map
        x, y = self._start_centre()
        starts = self._enemy_starts() if m.num_players > 2 else None
        if starts:
            return self._next_start(x, y, starts)
        return (m.width * TILE - x, m.height * TILE - y)

    def _next_start(self, x: float, y: float, starts) -> Tuple[float, float]:
        """The nearest of ``starts``.  Several about equally near (a symmetric map, section
        122): the next one round the map, the same way round for every AI of a game, so
        that nobody gets all the attackers and nobody none."""
        dist = {p: _dist(x, y, p[0], p[1]) for p in starts}
        near = min(dist.values()) * START_TIE
        tied = [p for p in starts if dist[p] <= near]
        if len(tied) == 1:
            return tied[0]
        m = self.world.map
        cx, cy = m.width * TILE / 2.0, m.height * TILE / 2.0
        way = 1 if self.world.seed % 2 else -1
        own = math.atan2(y - cy, x - cx)
        return min(tied, key=lambda p: (
            round((way * (math.atan2(p[1] - cy, p[0] - cx) - own)) % math.tau, 6), dist[p], p))

    def _enemy_starts(self, unexplored: bool = False) -> List[Tuple[float, float]]:
        """Start centres (px) of the other players still in the game;
        ``unexplored``: only those this AI has never seen."""
        w = self.world
        m = w.map
        out = []
        players = getattr(w, "players", ())
        starts = list(getattr(m, "start_positions", ()) or ())
        for p in players:
            if p.id == self.pid or p.defeated or not 0 <= p.id < len(starts):
                continue
            if w.allied(p.id, self.pid):
                continue        # an ally's start is no enemy base (section 80)
            sx, sy = starts[p.id]
            if unexplored:
                exp = w.players[self.pid].explored
                if exp[int(sy + 1) * m.width + int(sx + 1)]:
                    continue
            out.append(((sx + 1.5) * TILE, (sy + 1.5) * TILE))
        return out

    def _base_centre(self) -> Tuple[float, float]:
        hq = self._hq()
        if hq is not None:
            return (hq.x, hq.y)
        own = self.world.buildings_of(self.pid)
        if own:
            return (sum(b.x for b in own) / len(own), sum(b.y for b in own) / len(own))
        return self._start_centre()

    def _kb_owner(self, bid: int, v: list) -> Optional[int]:
        """Owner of a known building (recorded, else looked up while it exists)."""
        if len(v) > 8 and v[8] is not None:
            return int(v[8])
        e = self.world.get(bid)
        return e.owner if e is not None else None

    def _kb_faction(self, bid: int, v: list) -> Optional[str]:
        """Faction of a known building's owner (None: unknown; free-for-all
        and mirror matches, section 26)."""
        o = self._kb_owner(bid, v)
        players = self.world.players
        return players[o].faction if o is not None and 0 <= o < len(players) else None

    def _enemy_base(self) -> Tuple[float, float]:
        """Best estimate of the enemy base position (known HQ > known buildings > guess).

        Free-for-all (section 26): the known buildings are grouped per owner
        and the army aims at one focus enemy - the one whose base is closest
        (it stays the focus while it is not much further than the closest)."""
        kb = self.known_buildings
        if len(self.world.players) > 2 and kb:
            return self._focus_base()
        for v in kb.values():
            if v[0] == "main_building":
                return (v[1], v[2])
        if kb:
            xs = [v[1] for v in kb.values()]
            ys = [v[2] for v in kb.values()]
            return (sum(xs) / len(xs), sum(ys) / len(ys))
        return self.enemy_guess

    def _enemy_spots(self) -> Dict[Optional[int], Tuple[float, float]]:
        """Known bases by owner (free-for-all; at least one building is known)."""
        groups: Dict[Optional[int], list] = {}
        for bid, v in self.known_buildings.items():
            groups.setdefault(self._kb_owner(bid, v), []).append(v)
        players = self.world.players
        alive = {o: g for o, g in groups.items()
                 if o is None or not (0 <= o < len(players)) or not players[o].defeated}
        groups = alive or groups
        spots = {}
        for o, g in groups.items():
            hq = next((v for v in g if v[0] == "main_building"), None)
            if hq is not None:
                spots[o] = (hq[1], hq[2])
            else:
                spots[o] = (sum(v[1] for v in g) / len(g), sum(v[2] for v in g) / len(g))
        return spots

    def _focus_base(self) -> Tuple[float, float]:
        spots = self._enemy_spots()
        bx, by = self._base_centre()
        dist = {o: _dist(bx, by, *p) for o, p in spots.items()}
        best = min(dist, key=lambda o: (dist[o], -1 if o is None else o))
        if self.focus_pid in dist and dist[self.focus_pid] <= dist[best] * 1.3 + 4 * TILE:
            best = self.focus_pid
        self.focus_pid = best
        return spots[best]

    def _enemy_bases(self) -> List[Tuple[float, float]]:
        """``_enemy_base`` for every enemy that could come into focus (it changes)."""
        if len(self.world.players) <= 2 or not self.known_buildings:
            return [self._enemy_base()]
        bx, by = self._base_centre()
        spots = self._enemy_spots()
        near = min(_dist(bx, by, *p) for p in spots.values())
        return [p for p in spots.values() if _dist(bx, by, *p) <= near * 1.3 + 4 * TILE]

    def _front_dir(self) -> Tuple[float, float]:
        if getattr(self.world, "water", "normal") == "lakes":
            fd = self._front_dir_lakes()
            if fd is not None:
                return fd
        bx, by = self._base_centre()
        ex, ey = self._enemy_base()
        d = _dist(bx, by, ex, ey)
        if d < 1.0:
            return (0.0, 1.0)
        return ((ex - bx) / d, (ey - by) / d)

    def _front_dir_lakes(self) -> Optional[Tuple[float, float]]:
        """Lakes (section 47): the direction of the first 20 tiles of the
        ground way to the enemy (towers, walls and staging face the land
        approach, not the water)."""
        roads = self._road_fields()
        hq = self._hq()
        if roads is None or hq is None:
            return None
        pf = self._pf()
        f = roads[1]
        spot = self._exit_tile(hq) or (int(hq.x // TILE), int(hq.y // TILE))
        key = ("front", spot, roads[2], pf.tcomp_version, id(pf))
        c = self._dfields.get(key)
        if c is not None:
            return c
        i = pf.index(*spot)
        if f[i] == 0xFFFF:
            return None
        pw = pf.pw
        nb = (1, -1, pw, -pw, pw + 1, pw - 1, -pw + 1, -pw - 1)
        for _ in range(20):
            j = min((i + o for o in nb), key=lambda k: (f[k], k))
            if f[j] >= f[i]:
                break
            i = j
        x, y = pf.tile_of(i)
        dx, dy = x - spot[0], y - spot[1]
        d = math.hypot(dx, dy)
        out = (dx / d, dy / d) if d >= 1.0 else None
        if out is not None:
            self._dfields[key] = out
        return out

    def _pf(self):
        return getattr(self.world, "pf", None)

    # -- plateaus / high ground (section 45) ------------------------------
    def _has_levels(self) -> bool:
        """The map has plateaus (``World.levels``); False: every elevation
        rule is skipped (flat maps play exactly as before)."""
        return getattr(self.world, "levels", None) is not None

    def _level(self, x: float, y: float) -> int:
        """Combat level of the ground point (x, y) px (0 on flat maps)."""
        w = self.world
        return w.level_px(x, y) if getattr(w, "levels", None) is not None else 0

    def _elev(self, sx: float, sy: float, tx: float, ty: float) -> float:
        """High-ground range factor of a shooter at (sx, sy) against a ground
        point (tx, ty) - the sim's rule (``data.elev_range_mult``)."""
        if not self._has_levels():
            return 1.0
        return data.elev_range_mult(self._level(sx, sy), self._level(tx, ty))

    def _elev_top(self, x: float, y: float) -> float:
        """The widest high-ground factor of a shooter at (x, y) (against
        level 0): the conservative reach of a known defence."""
        if not self._has_levels():
            return 1.0
        return data.elev_range_mult(self._level(x, y), 0)

    def _component(self, tx: int, ty: int) -> int:
        pf = self._pf()
        if pf is None:
            return 1 if self.world.ground_passable(tx, ty) else 0
        return pf.component(tx, ty)

    def _snap(self, x: float, y: float, comp: Optional[int] = None) -> Tuple[float, float]:
        """Nearest ground-passable tile centre to world point (x, y).

        ``comp`` (a :meth:`_component` label) restricts the search to that
        ground component (radius 24, then 48) and never falls back to other
        land; island mode (section 47) does the same with the component of
        the landed wave (``_snap_comp``) or the main building's."""
        m = self.world.map
        tx = min(max(int(x // TILE), 0), m.width - 1)
        ty = min(max(int(y // TILE), 0), m.height - 1)
        pf = self._pf()
        near = None
        if pf is not None and comp is None and self._island_mode():
            comp = self._snap_comp or self._hq_component()
        if pf is not None and comp:
            near = pf.nearest_passable(tx, ty, comp, max_radius=24) or \
                pf.nearest_passable(tx, ty, comp, max_radius=48)
        elif pf is not None:
            hq = self._hq()
            comp = 0
            if hq is not None:
                spot = self._exit_tile(hq)
                if spot is not None:
                    comp = self._component(*spot)
            near = pf.nearest_passable(tx, ty, comp, max_radius=24) if comp else None
            if near is None:
                near = pf.nearest_passable(tx, ty, max_radius=24)
        else:
            for dx, dy in _offsets(12):
                if self.world.ground_passable(tx + dx, ty + dy):
                    near = (tx + dx, ty + dy)
                    break
        if near is None:
            return (x, y)
        return self._unburnt((near[0] + 0.5) * TILE, (near[1] + 0.5) * TILE)

    def _hq_component(self) -> int:
        """Ground component (:meth:`_component`) of the main building's exit."""
        hq = self._hq()
        spot = self._exit_tile(hq) if hq is not None else None
        return self._component(*spot) if spot is not None else 0

    def _burning_tile(self, tx: int, ty: int) -> bool:
        """Does tile (tx, ty) burn now (cheap: the path finder's overlay)?"""
        pf = self._pf()
        return pf is not None and bool(pf.fire_tiles) and pf.burning(tx, ty)

    def _unburnt(self, x: float, y: float) -> Tuple[float, float]:
        """(x, y), or - if that tile burns - the centre of the nearest
        passable tile without fire (same ground component) within
        ``FIRE_AVOID_TILES``.  Ground units are never sent into a fire -
        nor into a radiation zone (section 46, :meth:`_unirradiated`)."""
        if getattr(self.world, "_rad_zones", None):
            x, y = self._unirradiated(x, y)
        pf = self._pf()
        if pf is None or not pf.fire_tiles:
            return (x, y)
        tx, ty = int(x // TILE), int(y // TILE)
        if not pf.burning(tx, ty):
            return (x, y)
        comp = pf.component(tx, ty)
        for dx, dy in _offsets(FIRE_AVOID_TILES):
            nx, ny = tx + dx, ty + dy
            if pf.passable(nx, ny) and not pf.burning(nx, ny) and \
                    (not comp or pf.component(nx, ny) == comp):
                return ((nx + 0.5) * TILE, (ny + 0.5) * TILE)
        return (x, y)

    def _clear(self, x: float, y: float) -> Tuple[float, float]:
        """:meth:`_snap`, and out of a fire (easy goes where it always went)."""
        x, y = self._snap(x, y)
        return (x, y) if self.difficulty == "easy" else self._unburnt(x, y)

    def _unirradiated(self, x: float, y: float) -> Tuple[float, float]:
        """(x, y), or - inside a nuclear plant's radiation zone - the
        nearest passable tile without radiation just outside the zone,
        radially out from its centre (toward the own base when (x, y) is
        the centre).  Rally points, staging, waves and gathering never
        park units in radiation (section 46)."""
        w = self.world
        for (_sid, cx, cy, r, _core) in w._rad_zones:
            d = _dist(x, y, cx, cy)
            if d >= r:
                continue
            if d < 1.0:
                bx, by = self._base_centre()
                d = max(1.0, _dist(bx, by, cx, cy))
                ux, uy = (bx - cx) / d, (by - cy) / d
            else:
                ux, uy = (x - cx) / d, (y - cy) / d
            out = r + TILE
            tx, ty = int((cx + ux * out) // TILE), int((cy + uy * out) // TILE)
            pf = self._pf()
            for dx, dy in _offsets(8):
                nx, ny = tx + dx, ty + dy
                if not (pf.passable(nx, ny) if pf is not None else w.ground_passable(nx, ny)):
                    continue
                px, py = (nx + 0.5) * TILE, (ny + 0.5) * TILE
                if w.radiation_at(px, py, False) <= 0.0:
                    return (px, py)
            return (x, y)
        return (x, y)

    def _exit_tile(self, b) -> Optional[Tuple[int, int]]:
        """First passable tile south of ``b`` (its exit / dock side)."""
        cx = b.tx + b.w // 2
        for dx in (0, -1, 1, -2, 2):
            for dy in (0, 1):
                t = (cx + dx, b.ty + b.h + dy)
                if self.world.ground_passable(*t):
                    return t
        return None

    def _tile_visible(self, tx: int, ty: int) -> bool:
        w = self.world
        if not w.fog_of_war:
            return True
        m = w.map
        if not (0 <= tx < m.width and 0 <= ty < m.height):
            return False
        return w.players[self.pid].visible[ty * m.width + tx] == 1

    def _classify_units(self):
        """(dozers, harvesters, combat units) of this player."""
        dozers, harvesters, combat = [], [], []
        self.tanker_list = []
        for u in self.world.units_of(self.pid):
            if not u.alive:
                continue
            d = u.defn
            if u.tanker:                 # a bulldozer in tanker mode: neither builder nor harvester
                self.tanker_list.append(u)
            elif d.can_build:
                dozers.append(u)
            elif d.scavenges or d.land_mines:
                continue                # section 132: _manage_field_crews only
            elif d.can_harvest:
                harvesters.append(u)
            elif d.gunship is not None:
                continue                # section 84: flown by _manage_gunships only
            elif (u.weapons or d.can_heal) and not d.is_object and not d.naval:
                # (ships - the landing craft of section 54 - are no army)
                if d.fortify_seat or (self.mortar_jeep is not None
                                      and u.id == self.mortar_jeep["jeep"]):
                    continue            # section 77: teams and the Mortar Jeep go their own way
                combat.append(u)
        return dozers, harvesters, combat

    @staticmethod
    def _is_engineer(u) -> bool:
        return (u.defn.sabotage is not None and u.defn.dig is None) or u.defn.field_repair_rate > 0

    @staticmethod
    def _is_mutant(u) -> bool:
        """A Sand Mutant (Raiders): digs in, knife rush, charges - handled apart."""
        return u.defn.dig is not None

    @staticmethod
    def _is_sniper(u) -> bool:
        return u.defn.stealth is not None and u.defn.dig is None

    @staticmethod
    def _is_flamer(u) -> bool:
        """A unit whose weapon sets oil rigs on fire up close (flamethrower)."""
        return any(w.ignites and w.homing for w in u.weapons)

    @staticmethod
    def _is_lobber(u) -> bool:
        """A ground unit with a lobbed long-range weapon (catapult truck)."""
        return u.has_min_range and not u.is_air

    @classmethod
    def _is_support(cls, u) -> bool:
        """Medics and engineers: armed, but they heal / repair / sabotage first."""
        return bool(u.defn.can_heal) or cls._is_engineer(u)

    @classmethod
    def _is_fighter(cls, u) -> bool:
        """Armed units that fight (everything in the army but the support)."""
        return bool(u.weapons) and not cls._is_support(u)

    def _home_gun(self, u) -> bool:
        """A unit that may hold a fortified spot at the front of the base: the
        artillery - or, for a faction without it (the Rust Raiders, section
        14), a heavy tank that can fortify."""
        if self._is_artillery_truck(u):
            return True
        return (u.defn.can_fortify and not self._is_lobber(u)
                and not data.unit_available(self.faction, "cannon_truck"))

    @staticmethod
    def _is_artillery_truck(u) -> bool:
        """A unit that may shell sniper marks once fortified (cannon truck)."""
        f = u.defn.fortify
        return f is not None and f.mark_range_mult > 0.0 and f.mark_when != "mobile"

    @staticmethod
    def _is_aa_tank(u) -> bool:
        """A tank that turns into an anti-air post when it fortifies (Longbow)."""
        f = u.defn.fortify
        return f is not None and f.mark_when == "mobile" and bool(f.fortified_weapons) \
            and not u.defn.naval and u.defn.can_fortify

    # ==================================================================
    # INTEL
    # ==================================================================
    def _think_intel(self) -> None:
        w = self.world
        now = self.time
        enemies = set(self._enemy_pids())
        visible_enemies = []
        seen_now = set()
        crushers = []
        walls = 0
        for e in list(w.entities.values()):
            if not e.alive or e.owner not in enemies:
                continue
            # (stealth: an enemy's hidden sniper is invisible here, also with
            # the fog off - the AI never plans with it)
            if not w.is_visible_to(e, self.pid):
                continue
            visible_enemies.append(e)
            if e.kind == "building":
                if e.defn.wall:
                    walls += 1      # (they make the bulldozer plating worth it)
                    continue        # walls are no targets (and never win a game)
                self.known_buildings[e.id] = [e.role, e.x, e.y, e.tx, e.ty, e.w, e.h, now,
                                              e.owner]
            else:
                # [role, last seen, last x, last y, faction, owner]
                self.seen_units[e.id] = [e.role, now, e.x, e.y, e.faction, e.owner]
                seen_now.add(e.id)
                if e.is_air:
                    self.air_seen_t = now
                elif e.defn.crushes:
                    crushers.append(e.id)
        self._crushers = crushers
        self.walls_seen = max(self.walls_seen, walls)
        # forget buildings we can see are gone (and search the area around them)
        for bid in list(self.known_buildings):
            ent = w.get(bid)
            if ent is not None and ent.alive:
                continue
            tx, ty, bw, bh = self.known_buildings[bid][3:7]
            if any(self._tile_visible(x, y) for y in range(ty, ty + bh)
                   for x in range(tx, tx + bw)):
                self._forget_building(bid)
        for uid in list(self.seen_units):
            v = self.seen_units[uid]
            if now - v[1] > 150.0:
                del self.seen_units[uid]
            elif uid not in seen_now and len(v) >= 4 and v[2] is not None and \
                    self._tile_visible(int(v[2] // TILE), int(v[3] // TILE)):
                v[2] = v[3] = None          # looked there again: it has moved on
        # search points we have looked at (or that are too old) are done
        self.search_spots = [s for s in self.search_spots
                             if now - s[2] <= SEARCH_SPOT_TTL
                             and not self._tile_visible(int(s[0] // TILE), int(s[1] // TILE))]
        # remember where our rigs got destroyed (don't rebuild into a raid)
        rigs = {b.field_id: b.id for b in w.buildings_of(self.pid)
                if b.role == "oil_rig" and b.field_id is not None}
        for fid, rid in self.own_rigs.items():
            if rigs.get(fid) != rid and w.get(rid) is None:
                self.field_lost[fid] = now
                self.field_losses[fid] = self.field_losses.get(fid, 0) + 1
        self.own_rigs = rigs
        # a scout / wave that reaches the guessed position and finds nothing
        gx, gy = self.enemy_guess
        if not self.known_buildings and self._tile_visible(int(gx // TILE), int(gy // TILE)):
            self._advance_guess()
        self._watch_foes()
        self._detect_threats(visible_enemies)
        self._check_navy(visible_enemies)
        self._manage_recon()

    def _forget_building(self, bid: int) -> None:
        """Drop a destroyed known building and plan a search around it.

        Survivors of a base (a bulldozer next to the ruins, units just out of
        sight) are usually close by, so the area is swept before any wave
        falls back to map-wide guesses (see :meth:`_search_target`).
        """
        v = self.known_buildings.pop(bid, None)
        if v is None:
            return
        x, y = v[1], v[2]
        pts = [(x, y)]
        for k in range(6):
            a = k * math.pi / 3.0
            pts.append((x + math.cos(a) * RUIN_SEARCH_TILES * TILE,
                        y + math.sin(a) * RUIN_SEARCH_TILES * TILE))
        m = self.world.map
        for px, py in pts:
            px = min(max(px, TILE * 0.5), (m.width - 0.5) * TILE)
            py = min(max(py, TILE * 0.5), (m.height - 0.5) * TILE)
            if any(_dist(px, py, s[0], s[1]) < 3 * TILE for s in self.search_spots):
                continue
            self.search_spots.append([px, py, self.time])
        del self.search_spots[:-32]

    def _search_target(self, cx: float, cy: float) -> Tuple[float, float]:
        """Where to look for the enemy when no enemy building is known.

        Unsearched points around destroyed enemy buildings first (closest),
        then the last-seen position of a ground unit (most recent), then the
        map-wide guess.
        """
        if self.search_spots:
            s = min(self.search_spots, key=lambda s: _dist(s[0], s[1], cx, cy))
            return (s[0], s[1])
        best = None
        for v in self.seen_units.values():
            if len(v) < 4 or v[2] is None or v[0] in FLYING_ROLES:
                continue
            key = (v[1], -_dist(v[2], v[3], cx, cy))
            if best is None or key > best[0]:
                best = (key, (v[2], v[3]))
        if best is not None:
            return best[1]
        return self.enemy_guess

    def _advance_guess(self) -> None:
        """Move the enemy-position guess to the next unexplored candidate."""
        w = self.world
        bx, by = self._base_centre()
        if w.map.num_players > 2:
            # free-for-all: the starts of the other players come first
            starts = self._enemy_starts(unexplored=True)
            if starts:
                self.enemy_guess = self._next_start(bx, by, starts)
                return
        best = None
        bestd = 1e18
        for f in w.map.land_fields():         # (offshore fields: section 48)
            if f.id in self.search_done:
                continue
            fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
            if self._tile_visible(f.cx, f.cy):
                self.search_done.append(f.id)
                continue
            d = -_dist(fx, fy, bx, by)      # prefer far-away fields (enemy side)
            if d < bestd:
                best, bestd = (fx, fy), d
        if best is None:
            # everything searched once: sweep a random far point
            self.search_done = []
            m = w.map
            best = (self.rng.uniform(4, m.width - 4) * TILE,
                    self.rng.uniform(4, m.height - 4) * TILE)
        self.enemy_guess = best

    def _in_zone(self, e) -> bool:
        """Is ``e`` close enough to the base that the army should defend there?"""
        bx, by = self._base_centre()
        return _dist(e.x, e.y, bx, by) <= DEFENSE_ZONE_TILES * TILE

    def _far_shore(self, e, home_comp: int, own_b) -> bool:
        """Island mode: is enemy ground unit ``e`` on other land than the base
        and unable to hit any own building from there (no threat, section 47)?"""
        if e.kind != "unit" or e.is_air:
            return False
        c = self._ground_comp(e.x, e.y)
        if not c or c == home_comp:
            return False
        reach = e.ground_range() if e.weapons else 0.0
        if reach <= 0.0:
            return True
        for b in own_b:
            if point_rect_dist(e.x, e.y, *b.rect_px()) <= \
                    reach * self._elev(e.x, e.y, b.x, b.y) + TILE:
                return False
        return True

    def _detect_threats(self, visible_enemies: Sequence) -> None:
        """Find enemies attacking or approaching own buildings / workers."""
        w = self.world
        own_b = w.buildings_of(self.pid)
        hq = self._hq()
        threats: Dict[int, object] = {}
        blind: Optional[Tuple[float, float]] = None
        blind_dry = False                   # (... by a hidden attacker that is no ship)
        # 1) property that lost hp: the attacker is a threat (seen or not)
        new_mem: Dict[int, float] = {}
        wave_ids = set(self.wave)
        for e in list(own_b) + [u for u in w.units_of(self.pid)
                                if u.defn.can_harvest or u.defn.can_build
                                or (u.id not in wave_ids and u.weapons)]:
            last = self.hp_memory.get(e.id)
            new_mem[e.id] = e.hp
            if last is not None and e.hp < last - 0.5:
                att = w.get(getattr(e, "last_attacker", None))
                if e.kind == "building" and e.role == "harbor" and att is not None and \
                        att.alive and att.kind == "unit" and att.defn.naval and \
                        w.hostile(att.owner, self.pid) and \
                        _dist(att.x, att.y, e.x, e.y) < FLEET_GUARD_TILES * TILE:
                    # (section 93: a ship shot at the harbor - one that is still
                    # afloat and near: ``last_attacker`` outlives the shot)
                    self.navy["foe_t"] = self.time
                # (any own building or unit that is hit, not only workers: an
                # attacked guard or outpost counts too; 16 tiles reach artillery
                # and rocket trucks as well)
                if att is not None and att.alive and w.hostile(att.owner, self.pid) and \
                        _dist(att.x, att.y, e.x, e.y) < 16 * TILE and self._in_zone(att):
                    if att.kind == "unit" and att.hidden:
                        # a camouflaged sniper: its position is unknown, the
                        # army can only go where the damage happened
                        blind = (e.x, e.y)
                        blind_dry = blind_dry or not self._is_ship(att)
                    else:
                        threats[att.id] = att
        self.hp_memory = new_mem
        self._watch_harbor(own_b)
        # 2) visible enemies inside the base / next to outlying buildings
        if own_b:
            if hq is not None:
                cx, cy = hq.x, hq.y
                radius = 12 * TILE
                for b in own_b:
                    if b.role != "oil_rig":
                        radius = max(radius, _dist(b.x, b.y, cx, cy) + 6 * TILE)
                radius = min(radius, 22 * TILE)
            else:
                cx, cy, radius = 0.0, 0.0, -1.0
            far = [b for b in own_b if radius < 0 or _dist(b.x, b.y, cx, cy) > radius - 4 * TILE]
            home_comp = self._home_comp() if self._island_mode() else 0
            for e in visible_enemies:
                if e.kind == "building" and not e.weapons:
                    continue
                if home_comp and self._far_shore(e, home_comp, own_b):
                    continue        # (section 47: across the water, out of reach)
                if radius > 0 and _dist(e.x, e.y, cx, cy) <= radius:
                    threats[e.id] = e
                    continue
                for b in far:
                    if _dist(e.x, e.y, b.x, b.y) <= 10 * TILE:
                        threats[e.id] = e
                        break
        self.threats = list(threats)
        if threats:
            self.threat_t = self.time
            if any(not self._is_ship(e) for e in threats.values()):
                self.dry_threat_t = self.time
            # threat position: the threat closest to the base core
            bx, by = self._base_centre()
            t = min(threats.values(), key=lambda e: _dist(e.x, e.y, bx, by))
            self.threat_pos = (t.x, t.y)
        elif blind is not None:
            self.threat_t = self.time
            self.threat_pos = blind
        if blind_dry:
            # (a hidden sniper is no ship - also when ships threaten the base in
            # the same look; a U-Boat under water is one: section 93)
            self.dry_threat_t = self.time

    @staticmethod
    def _is_ship(e) -> bool:
        """Is threat ``e`` a ship?  While nothing but ships threatens the base
        the army cannot help: the first warship is saved for (section 93)."""
        return e.kind == "unit" and bool(e.defn.naval)

    # ==================================================================
    # ECONOMY
    # ==================================================================
    def _think_economy(self) -> None:
        w = self.world
        dozers, harvesters, _ = self._classify_units()
        self._manage_harvesters(harvesters)
        own_b = w.buildings_of(self.pid)
        self._manage_tankers(dozers, own_b)
        self._sea_plan(own_b)                   # (section 61: sea oil)
        self._manage_sea_oil(own_b)
        self._manage_field_crews(own_b)
        self._manage_uranium(dozers, own_b)
        self._manage_power(own_b)
        self._manage_research(own_b)
        self._sell_spent_rigs(own_b)
        self._emergency_sell(own_b, dozers)
        for d in dozers:
            # a repair is not worth a bulldozer: back off when a fight comes
            if d.order in ("repair_building", "ram", "rebuild_bridge", "take_uranium") and \
                    self._enemy_armed_near(d.x, d.y, 7 * TILE):
                w.cmd_stop([d.id])
            elif d.order == "build" and d.build_id is not None:
                # (section 125: only if the site itself is no better, as for ``sites`` below -
                # else it would be sent there again in the same step)
                s = w.get(d.build_id)
                if s is not None and self._watched(s.x, s.y) and \
                        self._enemy_armed_near(d.x, d.y, 7 * TILE):
                    w.cmd_stop([d.id])
        hq = self._hq()
        if hq is None or not dozers:
            self.planned = None
            return
        own_b = w.buildings_of(self.pid)
        # (a sea rig site is the crane tanker's job, section 61; a far one waits while an
        # armed enemy is about, section 125)
        sites = [b for b in own_b if not b.complete and b.id not in self.blacklist
                 and b.defn.water_mode != "sea" and not self._watched(b.x, b.y)]
        working: Dict[int, List] = {}
        idle = []
        for d in dozers:
            bid = getattr(d, "build_id", None)
            if d.order == "build" and bid is not None and w.get(bid) is not None:
                working.setdefault(bid, []).append(d)
            elif d.order in ("idle", "guard") or (d.order == "move" and not d.moving):
                idle.append(d)
        # forget resume counters of finished sites
        for sid in list(self.site_attempts):
            if w.get(sid) is None or w.get(sid).complete:
                del self.site_attempts[sid]
        self.planned = self._next_build(own_b)
        home = self._home_comp() if self._land_split() else 0
        idle = self._rescue_harbor(dozers, idle, own_b)
        for d in idle:
            # 0) cut off from home by a fallen bridge (section 32): rebuild
            # the way back first; never send it to work across the water
            stranded = bool(home) and self._ground_comp(d.x, d.y) not in (0, home)
            if stranded and self._rebuild_bridge(d):
                continue
            # 1) resume an abandoned construction site
            orphan = [s for s in sites if s.id not in working
                      and not self._dozer_cut_off(d, s.x, s.y)]
            if orphan:
                s = min(orphan, key=lambda s: _dist(s.x, s.y, d.x, d.y))
                n = self.site_attempts.get(s.id, 0) + 1
                self.site_attempts[s.id] = n
                if n > 6:
                    self.blacklist.append(s.id)
                    if s.role == "oil_rig" and self.prof["oil_ahead"] > 0:
                        w.cmd_sell(s.id)        # (section 125: the field is free again)
                    continue
                w.cmd_resume_build([d.id], s.id)
                working.setdefault(s.id, []).append(d)
                continue
            # 2) start the next building of the plan
            role = self.planned
            if role is not None and not self.planned_essential and not self._army_ready():
                bdef = data.building_def(self.faction, role)
                spare = (bdef.naval_cost if self.planned_wet else bdef.cost) + 500
                if w.players[self.pid].oil < spare:
                    role = None
            if role is not None and not stranded and self._try_build(d, role, own_b):
                own_b = w.buildings_of(self.pid)
                self.planned = self._next_build(own_b)
                continue
            # 2b) repair a damaged building, (hard) wall off the front, or
            # demolish an undefended enemy wall / building near the base
            if stranded:
                if self._repair_building(d, own_b):
                    continue
            elif self._rebuild_bridge(d) or self._repair_building(d, own_b) or \
                    self._build_wall(d, own_b) or self._ram_building(d):
                own_b = w.buildings_of(self.pid)
                continue
            # 3) help with the biggest site
            near_sites = [s for s in sites if not self._dozer_cut_off(d, s.x, s.y)]
            if near_sites:
                s = max(near_sites, key=lambda s: s.defn.build_time * (1.0 - s.build_progress))
                if len(working.get(s.id, [])) < 2 and s.defn.build_time >= 12:
                    w.cmd_resume_build([d.id], s.id)
                    working.setdefault(s.id, []).append(d)
                    continue
            # 4) wait near the base core, out of the way
            hx, hy = hq.x, hq.y
            if _dist(d.x, d.y, hx, hy) > 9 * TILE and not stranded:
                fx, fy = self._front_dir()
                w.cmd_move([d.id], *self._clear(hx - fx * 3 * TILE + 2 * TILE,
                                                hy - fy * 3 * TILE))

    # -- build order ---------------------------------------------------
    def _role_counts(self, own_b) -> Dict[str, int]:
        c: Dict[str, int] = {r: 0 for r in data.BUILDING_ROLES}
        for b in own_b:
            if b.id in self.blacklist or self._rig_spent(b):
                continue
            c[b.role] = c.get(b.role, 0) + 1
        return c

    def _rig_spent(self, b) -> bool:
        """A completed rig whose field ran dry and whose storage is empty.

        Spent rigs are worthless: they must not count toward ``max_rigs``,
        or the AI would never claim a new field once its first ones run dry.
        """
        return (b.role in ("oil_rig", "sea_oil_rig") and b.complete and self.world.field_dry(b)
                and b.stored_oil < 1.0)

    def _contest_fields(self) -> bool:
        """May expansions go to contested oil fields?

        In the late game (or once the own fields run dry) the safe fields are
        usually exhausted or taken; without the contested fields in the
        middle of the map the economy would die and the game stall.
        """
        if self.time < 420.0:
            return False
        return self.time >= CONTEST_FIELDS_AFTER or self._oil_running_low()

    def _rich_fields(self) -> bool:
        """Does the map have a rich oil field that still holds oil? (section 109)"""
        return any(f.rich and f.reserve > 0 for f in self.world.map.land_fields())

    def _max_rigs(self) -> int:
        """Oil rigs the AI wants: more on maps with rich fields (section 109)."""
        n = int(self.prof["max_rigs"])
        return n + RICH_EXTRA_RIGS.get(self.difficulty, 0) if self._rich_fields() else n

    def _rig_rate(self, b) -> float:
        """Oil / s to expect from rig ``b`` when sharing out harvesters."""
        f = self.world.map.field_by_id(b.field_id) if b.field_id is not None else None
        if f is not None and f.rich:
            return self.world.pump_rate(b)
        return b.defn.pump_rate

    def _oil_running_low(self) -> bool:
        """The fields the AI pumps are nearly exhausted (time to contest more)."""
        m = self.world.map
        n = 0
        left = rate = 0.0
        for b in self.world.buildings_of(self.pid):
            # (sea rigs count too, section 61)
            if b.role in ("oil_rig", "sea_oil_rig") and b.field_id is not None and \
                    not self._rig_spent(b):
                f = m.field_by_id(b.field_id)
                if f is None:
                    continue
                n += 1
                left += f.reserve + b.stored_oil
                rate += self.world.pump_rate(b)
        return left < max(LOW_RESERVE_PER_RIG * max(1, n), self.prof["oil_ahead"] * rate)

    # -- new oil before the old runs out (section 125) ---------------------
    def _rig_fading(self, b) -> bool:
        """Own rig ``b`` (finished or not) will run dry within ``oil_ahead`` s."""
        ahead = self.prof["oil_ahead"]
        f = self.world.map.field_by_id(b.field_id) if b.field_id is not None else None
        return ahead > 0 and (f is None or
                              f.reserve + b.stored_oil < ahead * self.world.pump_rate(b))

    def _lasting_rigs(self) -> int:
        """Own rigs and rig sites, at sea too, that still pump for a while."""
        return sum(1 for b in self.world.buildings_of(self.pid)
                   if b.role in ("oil_rig", "sea_oil_rig") and b.id not in self.blacklist
                   and not self._rig_spent(b) and not self._rig_fading(b))

    def _oil_short(self) -> bool:
        """The next field is urgent: too few rigs that last."""
        return self._lasting_rigs() < self.prof["oil_short"]

    def _field_rests(self, fid: int, short: bool) -> bool:
        """The enemy destroyed our rig on field ``fid`` lately."""
        rest = FIELD_REST_S
        if short:
            rest = min(rest, FIELD_REST_SHORT_S * self.field_losses.get(fid, 1))
        return self.time - self.field_lost.get(fid, -1e9) < rest

    def _watched(self, x: float, y: float, near_s: float = 0.0) -> bool:
        """Was an armed enemy (no aircraft) seen near (x, y) lately?  Next to the base only the
        last ``near_s`` s count."""
        if self.prof["oil_ahead"] <= 0:
            return False
        bx, by = self._base_centre()
        lately = near_s if _dist(x, y, bx, by) <= NEAR_FIELD_TILES * TILE else FIELD_WATCH_S
        for v in self.seen_units.values():
            if len(v) > 4 and v[2] is not None and self.time - v[1] < lately and \
                    v[0] not in FLYING_ROLES and \
                    _dist(x, y, v[2], v[3]) < FIELD_WATCH_TILES * TILE and \
                    data.unit_def(v[4], v[0]).weapons:
                return True
        return False

    def _claims_far(self, short: bool) -> bool:
        """May a side short of oil take fields on the enemy's side?  With an army."""
        return short and self.prof["oil_far"] and self._contest_fields() and \
            not self.last_on and self._army_ready()

    def _far_field_ok(self, x: float, y: float) -> bool:
        """Is the field at (x, y) neither behind an enemy's base nor an ally's home field?"""
        w = self.world
        bx, by = self._base_centre()
        if any(_seg_dist(sx, sy, bx, by, x, y) <= FAR_CLAIM_TILES * TILE
               for sx, sy in self._enemy_starts()):
            return False
        starts = list(getattr(w.map, "start_positions", ()) or ())
        return all(_dist(x, y, (sx + 1.5) * TILE, (sy + 1.5) * TILE) > FAR_CLAIM_TILES * TILE
                   for p, (sx, sy) in zip(w.players, starts)
                   if p.id != self.pid and not p.defeated)

    def _claim_spot(self) -> Optional[Tuple[float, float]]:
        """The risky field the escort looks at before a rig goes there."""
        fid = self.claim_wish
        if fid is None and self.claim is not None and self.escort and \
                self.claim[0] not in self.own_rigs and self.time - self.claim[1] <= CLAIM_S and \
                self.world.field_rig(self.claim[0], self.pid) is None:
            fid = self.claim[0]         # (in sight now, but the site is not placed yet: stay)
        f = self.world.map.field_by_id(fid) if fid is not None else None
        if f is None or f.reserve <= 0 or not self._oil_short():
            self.claim = self.claim_wish = None
            return None
        if self.claim is None or self.claim[0] != fid or not self.escort:
            self.claim = [fid, self.time]
        elif self.time - self.claim[1] > CLAIM_S:           # (nobody gets there: another one)
            self.field_lost[fid] = self.time
            self.field_losses[fid] = self.field_losses.get(fid, 0) + 1
            self.claim = self.claim_wish = None
            return None
        return (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE

    def _spare_refineries(self, own_b) -> int:
        """Finished refineries that no lasting rig is near any more."""
        if self.prof["oil_ahead"] <= 0:
            return 0
        rigs = [b for b in own_b if b.role == "oil_rig" and not self._rig_spent(b)
                and not self._rig_fading(b)]
        return sum(1 for r in own_b if r.role == "refinery" and r.complete and not any(
            _dist(r.x, r.y, b.x, b.y) <= FAR_RIG_TILES * TILE for b in rigs))

    def _power_balance(self, own_b) -> int:
        """Projected power surplus counting construction sites as finished
        (delivered uranium included, section 46)."""
        bal = int(getattr(self.world.players[self.pid], "energy_bonus", 0))
        for b in own_b:
            if b.id not in self.blacklist:
                bal += b.defn.power
        return bal

    def _opening(self, until: Dict[str, float]) -> bool:
        """Too early for a third rig?  Generator 8 puts a third field close to every
        base: rig, harvesters and a refinery there would cost half of the first army.
        (Not on Islands: nobody walks over early.)"""
        if self.world.map.generator < 8 or self.time >= until[self.difficulty] or \
                self._island_mode():
            return False
        return sum(1 for u in self._classify_units()[2] if self._is_fighter(u)) < THIRD_RIG_ARMY

    def _next_build(self, own_b) -> Optional[str]:
        """Pick the next building role (adaptive build order).

        Also sets ``self.planned_essential``: essential buildings (economy
        and the first production buildings) make the production brain save
        oil for them; optional ones (towers, heliport, extra factories) are
        only started from spare oil.
        """
        p = self.prof
        c = self._role_counts(own_b)
        rigs = c["oil_rig"]
        # rigs that pump for the income gates below (section 61: sea rigs too)
        pumping = rigs + c.get("sea_oil_rig", 0)
        t = self.time
        under_fire = self.time - self.threat_t < 10.0
        near_rig = self._rig_candidate(own_b, expansion=False) is not None
        # (section 125: a field that is nearly empty does not count, the next one is due now)
        fading = sum(1 for b in own_b if b.role == "oil_rig" and b.id not in self.blacklist
                     and not self._rig_spent(b) and self._rig_fading(b))
        max_rigs = self._max_rigs() + fading
        want: List[Tuple[str, bool]] = []
        # rigs first: they pump into their storage while the refinery is built
        if rigs == 0 and (near_rig or self._rig_candidate(own_b, expansion=True) is not None):
            want.append(("oil_rig", True))       # (all near fields dry: the first one further away)
        if c["refinery"] == 0 and self._oil_left(own_b):
            want.append(("refinery", True))
        if rigs >= 2 and self._opening(THIRD_RIG_AFTER):
            max_rigs = 2                         # (a third rig first waits for an army)
        if near_rig and rigs < max(2, max_rigs):
            # free fields next to the base are cheap, safe income (rebuilt too)
            want.append(("oil_rig", True))       # (the power check adds a plant first)
        if c["power_plant"] == 0:
            want.append(("power_plant", True))
        if c["barracks"] == 0:
            want.append(("barracks", True))
        if c["vehicle_factory"] == 0:
            want.append(("vehicle_factory", True))
        if under_fire and c["light_tower"] < p["towers"] + 1:
            want.append(("light_tower", True))
        # expansions are worth saving for only once the army can protect them
        expand_now = rigs - fading < 2 or self._army_ready()
        if rigs < max_rigs and self._oil_short() and \
                self._rig_candidate(own_b, expansion=True) is not None:
            want.append(("oil_rig", expand_now))        # (before the dear refinery)
        if self._far_rig(own_b) is not None and \
                c["refinery"] - self._spare_refineries(own_b) < 3 and \
                not self._opening(THIRD_RIG_HARVEST):
            # a refinery next to a distant rig comes with its own harvester
            want.append(("refinery", expand_now))
        if rigs < max_rigs and self._rig_candidate(own_b, expansion=True) is not None:
            want.append(("oil_rig", expand_now))
        island = self._island_mode()
        heli_after = p["heliport_after"]
        if island:
            # section 47: transports are the only way over the water
            heli_after = min(heli_after, p["airlift_after"] - 120.0)
        if c["heliport"] == 0 and t >= heli_after and \
                data.building_available(self.faction, "heliport"):
            # optional at first, then saved for (helicopters scout and raid)
            want.append(("heliport", t >= heli_after + 120 and pumping >= 2))
        elif island and c["heliport"] == 1 and self.difficulty == "hard" and self.lift_trips:
            # one pad lands one helicopter at a time (mode switch, rearming)
            want.append(("heliport", False))
        if island and c["harbor"] == 0 and c["vehicle_factory"] and t >= p["harbor_after"] \
                and self._sea_route():
            # section 54: landing craft carry the wave over the water (saved
            # for from 2 minutes later, once two rigs pump)
            want.append(("harbor", t >= p["harbor_after"] + 120 and pumping >= 2))
        elif not island and self.navy_on and c["harbor"] == 0 and c["vehicle_factory"] and \
                t >= p["navy_after"] and self._navy_goal():
            # section 60: a navy is useful here (enemy ships seen on the home
            # water, or that water reaches the enemy base): from spare oil, saved
            # for once the army stands and two rigs pump
            want.append(("harbor", t >= p["navy_after"] + p["navy_save"] and pumping >= 2
                         and self._save_for_big(p["navy_after"])))
        # radar, flak towers and rocket trucks come with the com station; it is
        # saved for once the economy runs (or right away when enemy air shows up)
        air_threat = t - self.air_seen_t < 240.0
        if c["com_station"] == 0 and c["vehicle_factory"] and (
                t >= p["com_after"] or (air_threat and t >= p["com_after"] * 0.6)):
            want.append(("com_station", pumping >= 2 and (t >= p["com_after"] + 90 or air_threat)))
        # flak towers grow with the enemy air force seen lately
        flyers = sum(1 for v in self.seen_units.values() if v[0] in FLYING_ROLES)
        flak_target = min(p["flak_towers"], 1 + flyers // 3) if air_threat else 0
        if island and air_threat:
            flak_target += 1            # (section 47: the enemy comes by air)
        if c["com_station"] and c["flak_tower"] < flak_target:
            raid = under_fire and t - self.air_seen_t < 10.0
            want.append(("flak_tower", raid or c["flak_tower"] == 0))
        towers_target = p["towers"] if t > 150 else 0
        if self.difficulty == "hard":
            towers_target += max(0, rigs - 2)
        if c["light_tower"] < towers_target:
            want.append(("light_tower", False))
        if self._repair_station_wanted(c):
            want.append(("repair_station", False))
        cannon_target = p["cannon_towers"] if t > p["cannon_after"] else 0
        if self.difficulty == "hard":
            cannon_target += max(0, rigs - 3)
        if c["vehicle_factory"] and c["cannon_tower"] < cannon_target:
            want.append(("cannon_tower", False))
        # feature update 3: the science center sells upgrades (saved for a
        # while after it became due, so that it is not postponed forever)
        # (a heavy helicopter of a profile that keeps some comes first)
        # (since K1 the heavy tank needs it too: the wait is short, and once
        # due it is saved for)
        heli_first = c["heliport"] and p["heavy_helis"] > 0 and not self._heavies() and \
            t < p["science_after"] + SCIENCE_HELI_WAIT
        if c["science_center"] == 0 and c["vehicle_factory"] and pumping >= 2 and \
                t >= p["science_after"] and not heli_first:
            want.append(("science_center", not under_fire))
        # faction update: a rich Coalition AI adds a cruise missile launcher
        # (only from spare oil: the missiles cost another 3500 each)
        # (normal / hard AIs save for it a while after it became due)
        if data.building_available(self.faction, "missile_launcher") and \
                c.get("missile_launcher", 0) == 0 and c["science_center"] and \
                t >= p["launcher_after"] and not under_fire:
            # (from spare oil only when half a missile can follow at once; a
            # launcher that is due is fed later: ``MISSILE_IDLE_SAVE``)
            due = t >= p["launcher_after"] + p["launcher_wait"] and pumping >= 2 and \
                self._army_ready()
            mdef = data.building_def(self.faction, "missile_launcher")
            rich = max(p["launcher_oil"], mdef.cost + (
                mdef.missile.cost / 2 if mdef.missile is not None else 0))
            if due or self.world.players[self.pid].oil >= rich:
                want.append(("missile_launcher", due))
        # section 84: the Raiders' airfield (saved for once the economy runs)
        if self._airfield_due(c) and not under_fire:
            want.append(("airfield", t >= p["airfield_after"] + AIRFIELD_SAVE_S and pumping >= 2
                         and self._save_for_big(p["airfield_after"])))
        if self.sea_fids:
            self._sea_wants(want, c, own_b)         # (section 61: sea oil)
        if (c["vehicle_factory"] < 2 and self._second_factory_due()) or self._rich_factory_due(own_b, c):
            want.append(("vehicle_factory", False))
        if c["barracks"] < 2 and t > 480 and self.difficulty != "easy" and \
                self.world.players[self.pid].oil > 2500:
            want.append(("barracks", False))
        # section 14: bulldozers build main buildings - rebuild a lost one, add a
        # second one when rich (never from early oil: optional, spare oil only)
        hq_cost = data.building_def(self.faction, "main_building").cost
        oil = self.world.players[self.pid].oil
        if c["main_building"] == 0 and t > 300 and oil >= hq_cost + HQ_REBUILD_SPARE:
            want.append(("main_building", False))
        elif c["main_building"] == 1 and t > SECOND_HQ_AFTER and oil >= SECOND_HQ_OIL \
                and self.difficulty != "easy":
            want.append(("main_building", False))
        if self._power_balance(own_b) < 30 and c["power_plant"] and t > 300:
            want.append(("power_plant", False))      # keep some power headroom
        if self._reservoir_wanted(c):
            want.append(("oil_reservoir", True))     # income is being lost (cheap, so essential)
        self.planned_essential = False
        self.planned_wet = False
        if self.restart:        # (every other building would eat the harvester's price)
            want = [x for x in want if x[0] in ("oil_rig", "refinery", "vehicle_factory")
                    and not c[x[0]]]
        if self._all_in(own_b):     # (nothing pays any more but a place that trains fighters)
            want = [("barracks", True)] if self._trainer(own_b) is None else []
            if self._stranded(own_b):           # (a heliport needs a barracks)
                want = [("heliport" if c["barracks"] else "barracks", True)]
        # essential items first (in order), then the optional ones
        want = [x for x in want if x[1]] + [x for x in want if not x[1]]
        for item in want:
            role, essential = item[0], item[1]
            wet = len(item) > 2 and bool(item[2])      # (section 61: naval refinery)
            if not self.world.can_build_role(self.pid, role)[0]:
                continue            # prerequisites missing (e.g. barracks destroyed)
            if t - self.no_spot.get(role + "_wet" if wet else role, -1e9) < 60.0:
                continue            # no room for it lately: don't block the plan
            # make sure the new consumer will be powered
            need = -data.building_def(self.faction, role).power
            if role != "power_plant" and need > 0 and \
                    self._power_balance(own_b) - need < (10 if c["power_plant"] else 0):
                role, essential, wet = "power_plant", True, False
            self.planned_essential = essential
            self.planned_wet = wet
            return role
        return None

    def _second_factory_due(self) -> bool:
        """A second vehicle factory: from ``factory2_after`` (hard), or - balance
        pass - for a normal AI whose oil piles up unspent (one factory cannot
        turn it into vehicles fast enough)."""
        t = self.time
        return t >= self.prof["factory2_after"] or (
            t > FACTORY2_RICH_AFTER and self.difficulty != "easy"
            and self.world.players[self.pid].oil > FACTORY2_RICH_OIL)

    def _rich_factory_due(self, own_b, c: Dict[str, int]) -> bool:
        """Section 124: oil piles up although the vehicle factories are at work - the production
        speed is what is short."""
        if self.prof["spend_rich"] < 2 or self.time < RICH_FACTORY_AFTER or \
                self.world.players[self.pid].oil < RICH_FACTORY_OIL.get(c["vehicle_factory"], 1e9):
            return False
        return all(b.complete and b.queue for b in own_b if b.role == "vehicle_factory")

    # -- tanker mode (section 23) ----------------------------------------
    def _tanker_field(self, u, refs):
        """Best oil field for a tanker: a free field (no rig) that still has a tanker share
        left, near an own refinery, nobody armed close; nearest to the unit first."""
        w = self.world
        best, best_d = None, 1e18
        for f in w.map.land_fields():         # (offshore fields: section 48)
            if f.reserve <= 0 or w.tanker_field_left(f) < TANKER_MIN_LEFT:
                continue
            if w.field_rig(f.id, self.pid) is not None:
                continue
            fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
            if not self._reach_ok(u.x, u.y, fx, fy):
                continue                    # (section 47: across the water)
            back = min(_dist(fx, fy, r.dock[0], r.dock[1]) for r in refs)
            if back > TANKER_RANGE_TILES * TILE or self._enemy_armed_near(fx, fy, 9 * TILE):
                continue
            d = _dist(u.x, u.y, fx, fy) + back
            if d < best_d:
                best, best_d = f, d
        return best

    def _manage_tankers(self, builders, own_b) -> None:
        """Spare bulldozers pump oil in tanker mode (10 % of a free field, no rig needed).

        * A builder switches only when at least two exist, it is idle, nothing is planned
          or unfinished, the storage has room, no enemy is about and a field is free.
        * A tanker with oil goes to the refinery; an empty one takes the next field.
        * It switches back when builders are missing, something essential is to be built,
          danger shows up, or no field is left (always empty first: loaded ones explode)."""
        w = self.world
        refs = [b for b in own_b if b.role == "refinery" and b.complete]
        t = self.time
        danger = t - self.threat_t < TANKER_DANGER_S
        tankers = [u for u in self.tanker_list if u.alive]
        # --- the tankers ---------------------------------------------------
        for u in tankers:
            if u.order in ("harvest", "modechange") or (u.order == "move" and u.moving):
                if danger and u.cargo > 0 and refs and u.order == "harvest" and \
                        u.harvest_state in ("to_field", "loading"):
                    w.harvester_seek_work(u)          # take the oil home
                continue
            need_builder = (not builders) or (self.planned is not None and self.planned_essential
                                              and not any(d.order in ("idle", "guard") for d in builders))
            if u.cargo > 0:
                if refs:
                    w.harvester_seek_work(u)          # idle with oil: unload first
                continue
            idle_ok = not (danger or need_builder or not refs or w.oil_room(self.pid) < 200)
            if idle_ok and self._fetch_barrel(u):
                self.tanker_trips += 1                # a loose barrel (oil goes to the refinery)
                continue
            field = self._tanker_field(u, refs) if idle_ok else None
            if field is not None:
                w.cmd_harvest_field([u.id], field.id)
                self.tanker_trips += 1
            elif t - self.tanker_t.get(u.id, -1e9) > TANKER_SWITCH_S:
                if w.cmd_tanker([u.id], False):
                    self.tanker_t[u.id] = t
        # --- builders that become tankers ------------------------------------
        if self.difficulty == "easy" or t < TANKER_AFTER or not refs or danger:
            return
        if len(builders) < 2 or len(tankers) >= TANKER_MAX or self.planned is not None:
            return
        if w.oil_room(self.pid) < 600 or any(not b.complete for b in own_b):
            return
        # keep one builder that is not hiding / building: pick an idle one
        for d in builders:
            if d.order not in ("idle", "guard") or d.carried_by is not None or d.moving:
                continue
            if t - self.tanker_t.get(d.id, -1e9) < TANKER_SWITCH_S:
                continue
            if self._tanker_field(d, refs) is None and self._nearest_barrel(d) is None:
                return
            if w.cmd_tanker([d.id], True):
                self.tanker_t[d.id] = t
                self.tanker_modes += 1
            return

    def _reservoir_wanted(self, c: Dict[str, int]) -> bool:
        """Build an oil reservoir? Only while the storage is (nearly) full, i.e. income
        is lost, and the economy runs (a refinery).  Easy: one, else up to 3."""
        if not c["oil_reservoir"] < (1 if self.difficulty == "easy" else RESERVOIR_MAX):
            return False
        if not c["refinery"] or self.time < 240.0:
            return False
        w = self.world
        cap = w.oil_capacity(self.pid)
        return cap > 0 and w.oil_room(self.pid) < RESERVOIR_FULL * cap

    def _repair_station_wanted(self, c: Dict[str, int]) -> bool:
        """Build a repair station now? (``c``: own building counts)

        Not before ``repair_after`` and, once one was lost, not again for
        ``repair_rebuild`` s (it would go straight back into the same spot).
        """
        t = self.time
        if c["repair_station"]:
            self.repair_seen = True
            return False
        if self.repair_seen:
            self.repair_seen = False
            self.repair_lost_t = t
        return (bool(c["vehicle_factory"]) and t >= self.prof["repair_after"]
                and t - self.repair_lost_t >= self.prof["repair_rebuild"])

    def _army_ready(self) -> bool:
        """True when a basic defense force exists, so buildings may take the oil."""
        _, _, combat = self._classify_units()
        n = sum(1 for u in combat if self._is_fighter(u))
        return n >= min(self._wave_size(), self.prof["wave_min"] + 2) or \
            n >= self.prof["army_cap"] * 0.7

    def _save_for_big(self, since: float) -> bool:
        """Section 80: may the first harbor / warship / airfield / gunship be saved
        for?  Once the army stands - or ``BIG_WAIT_S`` after it became due: the
        attack waves keep the army small, so it would be put off for ever."""
        return self._army_ready() or (self.time >= since + BIG_WAIT_S
                                      and self.time - self.threat_t > 20.0)

    def _army_share(self) -> float:
        """Fighters alive as a share of the profile's ``army_cap``."""
        _, _, combat = self._classify_units()
        return sum(1 for u in combat if self._is_fighter(u)) / max(1, self.prof["army_cap"])

    def _military_urgent(self) -> bool:
        """An attack is due soon (or we are attacked) and the army is too small.

        Only the first wave gets this priority; its window closes 90 s after
        the attack time so that the economy is never starved for long.
        """
        if self.time - self.threat_t < 8.0:
            return True
        if self.wave_no > 0:
            return False            # later waves are paid from the running income
        return (self.next_attack_t - 75.0 < self.time < self.next_attack_t + 90.0
                and not self._army_ready())

    def _try_build(self, dozer, role: str, own_b) -> bool:
        """Find a spot for ``role`` and order ``dozer`` to build it."""
        w = self.world
        defn = data.building_def(self.faction, role)
        wet = role == "refinery" and self.planned_wet        # (section 61)
        if w.players[self.pid].oil < (defn.naval_cost if wet else defn.cost):
            return False
        if role == "oil_rig":
            spot = (self._rig_candidate(own_b, expansion=False)
                    or self._rig_candidate(own_b, expansion=True))
        elif wet:
            spot = self._naval_ref_spot(own_b)
        else:
            spot = self._find_spot(role, own_b)
        if spot is None:
            self.no_spot[role + "_wet" if wet else role] = self.time
            return False
        if wet:
            ok = bool(w.cmd_build(dozer.id, role, spot[0], spot[1], wet=True))
            if ok:
                self.sea["naval_refs"] += 1
            return ok
        ok = bool(w.cmd_build(dozer.id, role, spot[0], spot[1]))
        if ok and role == "oil_rig" and self.prof["oil_ahead"] > 0:
            # (section 125: ``_think_intel`` would miss one shot before its next look)
            self.own_rigs.update((b.field_id, b.id) for b in w.buildings_of(self.pid)
                                 if b.role == role and (b.tx, b.ty) == tuple(spot))
        if ok and role == "oil_reservoir":
            self.reservoirs += 1
        elif ok and role == "harbor":
            self.harbors += 1
        return ok

    # -- oil fields ----------------------------------------------------
    def _rig_spots(self, field, base_x: float, base_y: float) -> List[Tuple[int, int]]:
        """Valid 2x2 rig positions on ``field``, closest to the base first."""
        w = self.world
        out = []
        for (tx, ty) in field.tiles:
            if w.can_place(self.pid, "oil_rig", tx, ty):
                out.append((tx, ty))
        out.sort(key=lambda s: _dist((s[0] + 1) * TILE, (s[1] + 1) * TILE, base_x, base_y))
        return out

    def _rig_candidate(self, own_b, expansion: bool) -> Optional[Tuple[int, int]]:
        """Top-left tile for a new oil rig.

        ``expansion=False`` only considers the fields close to the base
        (within ~16 tiles); ``expansion=True`` also considers fields further
        out that are still closer to us than to the (estimated) enemy.
        """
        key = (bool(expansion), self.world.tick, len(own_b))
        if key in self._rig_cache:
            return self._rig_cache[key]
        if len(self._rig_cache) > 8:
            self._rig_cache.clear()
        res = self._rig_candidate_uncached(expansion)
        self._rig_cache[key] = res
        return res

    def _rig_candidate_uncached(self, expansion: bool) -> Optional[Tuple[int, int]]:
        w = self.world
        bx, by = self._base_centre()
        ex, ey = self._enemy_base()
        rigged = {b.field_id for b in w.entities.values()
                  if b.kind == "building" and b.role == "oil_rig"
                  and b.owner == self.pid and b.field_id is not None}
        fields = []
        # contested fields (about as close to the enemy as to us) are only
        # claimed once our own oil dwindles; an escort guards them then
        ratio = EXPANSION_RATIO
        if expansion and self._contest_fields():
            ratio = EXPANSION_RATIO_LOW_OIL
        rich = self._rich_fields()
        # (section 109: rich fields lie in the middle - worth a fight, with an army)
        rich_ratio = EXPANSION_RATIO_LOW_OIL if rich and self.time >= 420.0 \
            and self._army_ready() else ratio
        island = self._island_mode()
        roads = self._road_fields()
        short = self._oil_short()
        far = expansion and self._claims_far(short)
        # (``_enemy_base`` is only the nearest enemy: a field next to another one is his - but a
        # side without oil and without the army to look first has nothing to lose)
        foes = self._enemy_starts() if self.prof["oil_far"] and len(w.players) > 2 and (
            far or self._lasting_rigs() > 0) else ()
        # (one that would be fading at once is not worth the way)
        worth = self.prof["oil_ahead"] * data.building_def(self.faction, "oil_rig").pump_rate
        unseen = set()
        if expansion:
            self.claim_wish = None
        for f in w.map.land_fields():         # (offshore fields: naval units later)
            if f.reserve <= 0 or f.id in rigged:
                continue
            if f.id in self.own_rigs and self.prof["oil_ahead"] > 0:
                continue        # (section 125: just lost, ``_think_intel`` notes it first)
            fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
            if island and not self._reach_ok(bx, by, fx, fy):
                continue        # (section 47: unreachable fields before the top-4 cut)
            d_own = _dist(fx, fy, bx, by)
            d_enemy = _dist(fx, fy, ex, ey)
            if roads is not None:
                # Lakes / Islands: the way round the water counts
                d_own = max(d_own, self._field_dist(roads[0], fx, fy))
                d_enemy = max(d_enemy, self._field_dist(roads[1], fx, fy))
            if not expansion and d_own > NEAR_FIELD_TILES * TILE:
                continue
            theirs = expansion and (d_own > d_enemy * (rich_ratio if f.rich else ratio) or any(
                d_own > EXPANSION_RATIO_LOW_OIL * _dist(fx, fy, x, y) for x, y in foes))
            contested = d_own > d_enemy * EXPANSION_RATIO
            # (a contested field where a rig was lost: look first, else it rests as long as ever)
            look = far and (theirs or (contested and f.id in self.field_losses))
            if theirs and not (far and f.reserve >= worth and self._far_field_ok(fx, fy)):
                continue
            if expansion and d_own > NEAR_EXPANSION_TILES * TILE and self.time < 420.0:
                continue            # distant fields only once the base stands
            if d_own > NEAR_FIELD_TILES * TILE and \
                    self._field_rests(f.id, short and (look or not contested)):
                continue            # its rig was just destroyed: the enemy raids there
            watched = self._watched(fx, fy, FIELD_WATCH_NEAR_S)
            if watched and not (look and self.claim is not None and self.claim[0] == f.id):
                continue            # (a site there would be shot at once)
            # skip fields that are known to sit next to enemy buildings
            if any(_dist(fx, fy, v[1], v[2]) < 9 * TILE for v in self.known_buildings.values()):
                continue
            score = d_own - 0.25 * d_enemy
            if contested:
                score += 20 * TILE          # safe fields first
            if theirs:
                score += FAR_CLAIM_SCORE * TILE
            if f.rich:
                score -= RICH_FIELD_BONUS * TILE
            if look and (watched or not self._tile_visible(f.cx, f.cy)):
                unseen.add(f.id)
            fields.append((score, f))
        fields.sort(key=lambda t: t[0])
        for _, f in fields[:RICH_FIELDS_TRIED if rich or far else 4]:
            spots = self._rig_spots(f, bx, by)
            if spots:
                hq = self._hq()
                if hq is not None and self._pf() is not None:
                    ex_t = self._exit_tile(hq)
                    near = self._ring_passable(spots[0][0], spots[0][1], 2, 2)
                    if ex_t is not None and near is not None and \
                            self._component(*ex_t) != self._component(*near) and \
                            not self.last_on and not self._ring_joins(spots[0], ex_t):
                        # (that tile may be a pocket between cliffs and the field open from
                        # the other side: ``can_place`` knows, a broke side trusts it)
                        continue
                if f.id in unseen:
                    # (section 125: a blind site there is shot before the bulldozer arrives)
                    if self.claim_wish is None:
                        self.claim_wish = f.id
                    continue
                self.claim_wish = None
                return spots[0]
        return None

    def _ring_passable(self, tx: int, ty: int, w: int, h: int) -> Optional[Tuple[int, int]]:
        for y in range(ty - 1, ty + h + 1):
            for x in range(tx - 1, tx + w + 1):
                if (tx <= x < tx + w and ty <= y < ty + h):
                    continue
                if self.world.ground_passable(x, y):
                    return (x, y)
        return None

    def _ring_joins(self, spot: Tuple[int, int], home: Tuple[int, int]) -> bool:
        """Can a tile next to a 2x2 rig at ``spot`` be driven to from tile ``home``?  (Section
        125: with cliffs round the field the first free tile may be a pocket.)"""
        c = self._component(*home)
        tx, ty = spot
        return self.prof["oil_ahead"] > 0 and any(
            self.world.ground_passable(x, y) and self._component(x, y) == c
            for y in range(ty - 1, ty + 3) for x in range(tx - 1, tx + 3))

    def _far_rig(self, own_b):
        """A completed rig far from every refinery (wants its own refinery)."""
        refs = [b for b in own_b if b.role == "refinery"]
        if not refs:
            return None
        road = self._home_field()       # (Lakes / Islands: round the water)
        for b in own_b:
            if b.role != "oil_rig" or not b.complete:
                continue
            if b.field_id is not None and (self.world.map.oil_fields[b.field_id].reserve < 3000
                                           or self._rig_fading(b)):
                continue
            if min(self._road(b.x, b.y, r.x, r.y, road) for r in refs) > FAR_RIG_TILES * TILE:
                return b
        return None

    # -- building placement ------------------------------------------------
    def _reserved_tiles(self, own_b) -> set:
        """Exit lanes / docks of own buildings that must stay free."""
        res = set()
        for b in own_b:
            if b.defn.produces or b.role in ("refinery", "main_building", "repair_station"):
                for y in (b.ty + b.h, b.ty + b.h + 1):
                    for x in range(b.tx - 1, b.tx + b.w + 1):
                        res.add((x, y))
            if b.role == "oil_rig":
                for y in range(b.ty - 1, b.ty + b.h + 1):
                    for x in range(b.tx - 1, b.tx + b.w + 1):
                        res.add((x, y))
        return res

    def _anchor(self, role: str, own_b) -> Tuple[float, float, int]:
        """World point around which ``role`` is placed, and the search radius."""
        hq = self._hq()
        hx, hy = (hq.x, hq.y) if hq is not None else self._base_centre()
        fx, fy = self._front_dir()
        px, py = -fy, fx                         # perpendicular
        side = 1.0 if (self.pid % 2 == 0) else -1.0
        if role == "power_plant":
            n = sum(1 for b in own_b if b.role == "power_plant")
            s = side if n % 2 == 0 else -side
            return (hx - fx * 4 * TILE + px * s * 3 * TILE,
                    hy - fy * 4 * TILE + py * s * 3 * TILE, 14)
        if role == "refinery":
            far = self._far_rig(own_b)
            if far is not None and any(b.role == "refinery" for b in own_b):
                return (far.x, far.y, 9)
            rig = self._rig_candidate(own_b, expansion=False)
            rigs = [b for b in own_b if b.role == "oil_rig"]
            if rigs:
                r = min(rigs, key=lambda b: _dist(b.x, b.y, hx, hy))
                tx, ty = r.x, r.y
            elif rig is not None:
                tx, ty = (rig[0] + 1) * TILE, (rig[1] + 1) * TILE
            else:
                tx, ty = hx, hy
            d = _dist(tx, ty, hx, hy)
            k = min(0.5, 7 * TILE / d) if d > 1 else 0.0
            return (hx + (tx - hx) * k, hy + (ty - hy) * k, 14)
        if role == "light_tower":
            n = sum(1 for b in own_b if b.role == "light_tower")
            if n >= self.prof["towers"]:
                rigs = [b for b in own_b if b.role == "oil_rig"]
                if rigs:
                    r = rigs[n % len(rigs)]
                    return (r.x + fx * 2 * TILE, r.y + fy * 2 * TILE, 6)
            ang = math.atan2(fy, fx) + (0.0, 0.7, -0.7, 1.3, -1.3)[n % 5]
            return (hx + math.cos(ang) * 8 * TILE, hy + math.sin(ang) * 8 * TILE, 6)
        if role in ("barracks", "vehicle_factory"):
            s = side if role == "barracks" else -side
            return (hx + fx * 3 * TILE + px * s * 4 * TILE,
                    hy + fy * 3 * TILE + py * s * 4 * TILE, 14)
        if role == "oil_reservoir":
            # deep behind the core (an exploding reservoir must not take the base along),
            # in a row next to the science center's corner
            n = sum(1 for b in own_b if b.role == "oil_reservoir")
            refs = [b for b in own_b if b.role == "refinery"]
            if refs:                # a reservoir must touch a refinery or another reservoir
                r = refs[0]
                return (r.x, r.y, 7)
            return (hx - fx * 9 * TILE + px * side * (2 + 2 * n) * TILE,
                    hy - fy * 9 * TILE + py * side * (2 + 2 * n) * TILE, 12)
        if role == "heliport":
            return (hx - fx * 2 * TILE - px * side * 5 * TILE,
                    hy - fy * 2 * TILE - py * side * 5 * TILE, 14)
        if role == "com_station":
            # behind the base core, out of the line of fire
            return (hx - fx * 5 * TILE - px * side * 2 * TILE,
                    hy - fy * 5 * TILE - py * side * 2 * TILE, 14)
        if role == "science_center":
            # deep inside the base, behind the core
            return (hx - fx * 7 * TILE + px * side * 1 * TILE,
                    hy - fy * 7 * TILE + py * side * 1 * TILE, 14)
        if role == "missile_launcher":
            # deep inside the base, on the other side of the core than the
            # science center (a missile strike must not take both)
            return (hx - fx * 6 * TILE - px * side * 5 * TILE,
                    hy - fy * 6 * TILE - py * side * 5 * TILE, 14)
        if role == "repair_station":
            # on the far side of the base from the enemy (the heliport takes
            # the other back corner), out of reach of the first raids
            return (hx - fx * 3 * TILE + px * side * 6 * TILE,
                    hy - fy * 3 * TILE + py * side * 6 * TILE, 14)
        if role == "cannon_tower":
            # toward the enemy; extra ones guard the outlying rigs
            n = sum(1 for b in own_b if b.role == "cannon_tower")
            if n >= self.prof["cannon_towers"]:
                rigs = [b for b in own_b if b.role == "oil_rig"]
                if rigs:
                    rigs.sort(key=lambda b: -_dist(b.x, b.y, hx, hy))   # outlying first
                    r = rigs[(n - self.prof["cannon_towers"]) % len(rigs)]
                    return (r.x + fx * 2 * TILE, r.y + fy * 2 * TILE, 6)
            ang = math.atan2(fy, fx) + (0.35, -0.35, 0.9, -0.9)[n % 4]
            return (hx + math.cos(ang) * 10 * TILE, hy + math.sin(ang) * 10 * TILE, 6)
        if role == "flak_tower":
            # around the core: the factories, refinery and the heliport
            n = sum(1 for b in own_b if b.role == "flak_tower")
            ang = math.atan2(fy, fx) + (0.0, 2.1, -2.1, math.pi)[n % 4]
            return (hx + math.cos(ang) * 6 * TILE, hy + math.sin(ang) * 6 * TILE, 7)
        if role == "airfield":          # behind the base, out of the way of the front
            return (hx - fx * 9 * TILE, hy - fy * 9 * TILE, 14)
        return (hx, hy, 14)

    def _find_spot(self, role: str, own_b) -> Optional[Tuple[int, int]]:
        """Top-left tile for ``role`` near its anchor, keeping lanes free.

        Searches around the role's anchor first, then (base full) in a wider
        radius around the main building.
        """
        w = self.world
        if role == "harbor":
            return self._harbor_spot(own_b)         # (section 54: on the shore)
        bw, bh = data.building_def(self.faction, role).footprint
        ax, ay, radius = self._anchor(role, own_b)
        hq = self._hq()
        hx, hy = (hq.x, hq.y) if hq is not None else (ax, ay)
        reserved = self._reserved_tiles(own_b)
        hq_comp = 0
        if hq is not None:
            et = self._exit_tile(hq)
            if et is not None:
                hq_comp = self._component(*et)
        # plateaus (section 45): towers prefer high ground (they reach further
        # down from it); a wider look at the candidates
        high = self._has_levels() and role != "main_building" and \
            (role in DEFENSE_VALUE or role in AIR_DEFENSE_VALUE)
        cap = 24 if high else 12
        rounds = [(ax, ay, radius), (hx, hy, 20)]
        if role == "airfield":
            rounds.append((hx, hy, 34))     # 5x4 tiles: a full base puts it further out
        for sx, sy, r in rounds:
            best = None
            bests = 1e18
            found = 0
            atx = int(sx // TILE) - bw // 2
            aty = int(sy // TILE) - bh // 2
            for dx, dy in _offsets(r):
                tx, ty = atx + dx, aty + dy
                if not w.can_place(self.pid, role, tx, ty) or \
                        not self._spot_ok(role, tx, ty, bw, bh, reserved, hq_comp):
                    continue
                cx, cy = (tx + bw / 2.0) * TILE, (ty + bh / 2.0) * TILE
                score = _dist(cx, cy, ax, ay) + 0.35 * _dist(cx, cy, hx, hy)
                score += self.rng.uniform(0.0, 0.5 * TILE)
                if high:
                    score -= HIGH_GROUND_SPOT_BONUS * TILE * self._level(cx, cy)
                if score < bests:
                    best, bests = (tx, ty), score
                found += 1
                if found >= cap:
                    break
            if best is not None:
                return best
        return None

    def _is_depot(self, bid) -> bool:
        """Is building id ``bid`` an own refinery / oil reservoir?"""
        b = self.world.get(bid)
        return (b is not None and b.kind == "building" and b.owner == self.pid
                and b.role in ("refinery", "oil_reservoir"))

    def _spot_ok(self, role: str, tx: int, ty: int, bw: int, bh: int,
                 reserved: set, hq_comp: int) -> bool:
        """Base-layout rules for a footprint that ``World.can_place`` accepts.

        * it must not cover the exit lanes / docks of own buildings,
        * it keeps a 1-tile ring of open, building-free, non-oil ground
          around it (so buildings never wall anything in or block rigs),
        * producers / refineries need their own two-row exit lane,
        * the exit must be reachable from the main building.
        """
        w = self.world
        m = w.map
        grid = w.layout_grid(self.pid)
        W = m.width
        for y in range(ty, ty + bh):
            for x in range(tx, tx + bw):
                if (x, y) in reserved:
                    return False
        for y in range(ty - 1, ty + bh + 1):
            for x in range(tx - 1, tx + bw + 1):
                if tx <= x < tx + bw and ty <= y < ty + bh:
                    continue
                if (role == "oil_reservoir" and m.in_bounds(x, y) and grid[y * W + x]
                        and self._is_depot(grid[y * W + x])):
                    continue        # a reservoir must touch a refinery / reservoir (section 37)
                if not m.in_bounds(x, y) or grid[y * W + x] or \
                        not m.ground_passable(x, y) or m.tile(x, y) == OIL:
                    return False
        defn = data.building_def(self.faction, role)
        if defn.produces or role in ("refinery", "repair_station"):
            y2 = ty + bh + 1
            for x in range(tx, tx + bw):
                if not m.in_bounds(x, y2) or grid[y2 * W + x] or not m.ground_passable(x, y2):
                    return False
        if hq_comp and self._component(tx - 1 + (bw + 2) // 2, ty + bh) != hq_comp:
            return False
        return True

    # -- harvesters ----------------------------------------------------
    def _manage_harvesters(self, harvesters) -> None:
        """Send idle harvesters to work and re-balance empty-handed ones.

        A harvester heading for a rig (no cargo, not docked) is redirected
        when another rig promises clearly more oil per second of travel --
        this keeps one harvester from commuting to a distant rig while the
        rigs next to the refinery overflow.
        """
        w = self.world
        own_b = w.buildings_of(self.pid)
        rigs = [b for b in own_b if b.role == "oil_rig" and w.rig_usable(b, self.pid)]
        refs = [b for b in own_b if b.role == "refinery" and b.complete]
        if not rigs or not refs:
            return
        speed = data.unit_def(self.faction, "harvester").speed
        cap = data.unit_def(self.faction, "harvester").cargo_capacity
        road = self._home_field()       # (Lakes / Islands: round the water)
        back = {r.id: min(self._road(r.dock[0], r.dock[1], f.dock[0], f.dock[1], road)
                          for f in refs)
                for r in rigs}
        claimed: Dict[int, float] = {r.id: 0.0 for r in rigs}
        for h in harvesters:
            rid = getattr(h, "rig_id", None)
            if h.order == "harvest" and rid in claimed and \
                    h.harvest_state in ("to_rig", "loading", "waiting"):
                claimed[rid] += cap - h.cargo

        def rate(h, r) -> float:
            """Oil per second delivered by a trip of ``h`` via rig ``r``."""
            travel = self._road(h.x, h.y, r.dock[0], r.dock[1], road) / speed
            avail = r.stored_oil + self._rig_rate(r) * travel - claimed[r.id]
            if getattr(h, "rig_id", None) == r.id and h.order == "harvest":
                avail += cap - h.cargo       # its own claim
            get = max(0.0, min(cap - h.cargo, avail))
            return (h.cargo + get) / (travel + back[r.id] / speed + 8.0)

        for h in harvesters:
            idle = h.order == "idle" and not h.moving
            heading = (h.order == "harvest" and h.harvest_state == "to_rig"
                       and getattr(h, "dock_id", None) is None)
            if not idle and not heading:
                continue
            # only docks it can reach by ground (a fallen bridge, section 32)
            comp = w.ground_comp_at(h.x, h.y) if hasattr(w, "ground_comp_at") else 0
            h_rigs = [r for r in rigs if w.dock_reachable(r, comp)] if comp else rigs
            h_refs = [f for f in refs if w.dock_reachable(f, comp)] if comp else refs
            if not h_rigs:
                continue
            best = max(h_rigs, key=lambda r: rate(h, r))
            best_rate = rate(h, best)
            if h.cargo >= 200 and h_refs:
                ref = min(h_refs, key=lambda f: _dist(f.dock[0], f.dock[1], h.x, h.y))
                unload = h.cargo / (_dist(h.x, h.y, ref.dock[0], ref.dock[1]) / speed + 6.0)
                if unload > best_rate * 1.2:
                    # partial load and only distant oil left: deliver what we have
                    if heading and getattr(h, "rig_id", None) in claimed:
                        claimed[h.rig_id] -= cap - h.cargo
                    w.cmd_smart([h.id], ref.x, ref.y)
                    continue
            cur = w.get(getattr(h, "rig_id", None)) if heading else None
            if cur is not None and cur.id in claimed:
                if cur.id == best.id or best_rate < rate(h, cur) * 1.5 + 0.5:
                    continue
                claimed[cur.id] -= cap - h.cargo
            w.cmd_harvest([h.id], best.id)
            claimed[best.id] += cap - h.cargo

    def _nearest_barrel(self, h):
        """The nearest loose barrel ``h`` may fetch (seen, within 22 tiles, no enemy close)."""
        w = self.world
        best, bd = None, 22.0 * TILE
        for b in getattr(w, "barrels", ()):
            if "fuse" in b or not w.barrel_seen(b, self.pid):
                continue
            d = _dist(h.x, h.y, b["x"], b["y"])
            if d >= bd or not self._reach_ok(h.x, h.y, b["x"], b["y"]):
                continue
            if any(w.hostile(e.owner, self.pid) and e.kind == "unit" and not e.defn.is_object
                   and _dist(e.x, e.y, b["x"], b["y"]) < 9 * TILE and w.is_visible_to(e, self.pid)
                   for e in w.entities_in_radius(b["x"], b["y"], 9 * TILE)):
                continue
            best, bd = b, d
        return best

    def _fetch_barrel(self, h) -> bool:
        """Send an idle, empty tanker to the nearest loose oil barrel it can reach
        (``_nearest_barrel``); it loads up to its capacity and must bring the oil to a
        refinery.  True if it was sent."""
        best = self._nearest_barrel(h)
        if best is None:
            return False
        self.world.cmd_collect_barrel([h.id], best["id"])
        return True

    def _wanted_harvesters(self) -> int:
        """Harvesters needed to keep up with the rigs' pump rate (1-2 per rig, more for a
        rich one)."""
        w = self.world
        own_b = w.buildings_of(self.pid)
        refs = [b for b in own_b if b.role == "refinery" and b.complete]
        if not refs:
            return 0
        need = 0.0
        n = most = 0
        road = self._home_field()       # (Lakes / Islands: round the water)
        for b in own_b:
            if b.role != "oil_rig" or not b.complete or not w.rig_usable(b, self.pid):
                continue
            n += 1
            rate = self._rig_rate(b)
            most += 2 + (RICH_EXTRA_HARVESTERS if rate > b.defn.pump_rate else 0)
            d = min(self._road(b.x, b.y, r.x, r.y, road) for r in refs)
            udef = data.unit_def(self.faction, "harvester")
            cycle = 2 * d / udef.speed + udef.cargo_capacity / data.HARVEST_LOAD_RATE \
                + udef.cargo_capacity / data.HARVEST_UNLOAD_RATE + 10.0
            need += 0.3 + rate * cycle / udef.cargo_capacity
        if n == 0:
            return 1 if self._oil_left(own_b) else 0
        if n > 2 and self._opening(THIRD_RIG_HARVEST):
            most = 4
        return max(1, min(most, int(math.ceil(need))))

    # ==================================================================
    # PRODUCTION
    # ==================================================================
    def _think_production(self) -> None:
        w = self.world
        player = w.players[self.pid]
        dozers, harvesters, combat = self._classify_units()
        own_b = w.buildings_of(self.pid)
        producers = [b for b in own_b if b.complete and b.defn.produces]
        if not producers:
            return
        defending = self.time - self.threat_t < 8.0
        reserve = 0
        if self.planned is not None and self.planned_essential and not defending and dozers \
                and self._hq() is not None:
            cheap_eco = self.planned in ("oil_rig", "power_plant", "refinery")
            if cheap_eco or not self._military_urgent():
                bdef = data.building_def(self.faction, self.planned)
                reserve = bdef.naval_cost if self.planned_wet else bdef.cost

        def queued(role: str) -> int:
            return sum(1 for b in producers for q in b.queue if q.get("role") == role)

        def free_producer(role: str):
            depth = self.prof["queue_depth"]
            best = None
            for b in producers:
                if b.role == "airfield" and b.queue and role not in ("gunship", "bomber"):
                    continue            # (a helicopter never delays the planes)
                if role in b.defn.produces and len(b.queue) < depth and \
                        w.can_produce(self.pid, role)[0]:
                    if best is None or len(b.queue) < len(best.queue) or (
                            b.role == "main_building" and len(b.queue) == len(best.queue)):
                        best = b
            return best

        # --- economy units first (unless the base is overrun) ---
        overrun = defending and sum(1 for u in combat if self._is_fighter(u)) < 4 and \
            any(w.can_produce(self.pid, r)[0] for r in ARMY_ROLES)
        if not overrun:
            if self._train_economy_units(dozers, harvesters, own_b, producers, reserve,
                                         defending, queued, free_producer):
                return
            if len(harvesters) + queued("harvester") < self._wanted_harvesters() \
                    and free_producer("harvester") is not None \
                    and not (defending or (harvesters and self._military_urgent())):
                # save up for the missing harvester before buying more army
                reserve = max(reserve, data.unit_def(self.faction, "harvester").cost)
        # (the last stand with no oil left anywhere: all of it goes into the army)
        all_in = self._all_in(own_b)
        if all_in:
            if self._train_crossing(own_b, queued, free_producer):
                return
        elif not self.last_on and self._train_special(     # (nothing is saved for any more)
                combat, reserve, defending, queued, free_producer):
            return
        # --- an upgrade the AI saves up for (after the heavy helicopters) ---
        if self.research_save > 0 and not defending and self._army_ready():
            reserve = max(reserve, int(self.research_save))
        # --- broke without a bulldozer / refinery: keep the oil to restart ---
        if self.emergency_need > 0 and not defending:
            reserve = max(reserve, int(self.emergency_need))
        # --- the next cruise missile (faction update) ---
        if self.missile_save > 0 and not defending and self._army_ready():
            reserve = max(reserve, int(self.missile_save))
        # --- army ---
        n_army = len(combat) + sum(queued(r) for r in ARMY_ROLES)
        spare = player.oil - reserve
        cap = self._army_cap(self._spill(spare))
        if all_in:
            cap = max(cap, LAST_STAND_MASS + 8)
        if n_army >= cap:
            self.train_t = self.time
            return
        self._ground_full = False
        if self._island_mode():
            # section 47: about two lift rounds of ground units; the oil
            # beyond goes to aircraft (light helicopters, bombers), flak, missiles
            lifts = max(len(self.lifters), int(self.prof.get("transports", 1)))
            gcap = min(cap, ISLAND_ARMY_PER_LIFTER * lifts + ISLAND_ARMY_BASE
                       + ISLAND_ARMY_PER_BOAT * len(self.boats))
            n_ground = sum(1 for u in combat if not u.is_air) + sum(
                queued(r) for r in ARMY_ROLES if r not in FLYING_ROLES)
            # (all in: everybody crosses, in as many rounds as it takes - or nobody ever will)
            self._ground_full = n_ground >= gcap if not all_in else \
                not self._way_over() and self._crossing(own_b) is None
        self._set_rally(producers)
        for _ in range(3):
            role = self._pick_unit(producers, combat, all_in, cap if spare > RICH_OIL else 0)
            if role is None:
                return
            b = free_producer(role)
            if b is None:
                self.next_unit = None
                return
            cost = data.unit_def(self.faction, role).cost
            if player.oil - reserve < cost:
                return              # save up for it
            if not w.cmd_train(b.id, role):
                self.next_unit = None
                return
            self.next_unit = None
            self.train_t = self.time
            if role in ("sniper", "engineer"):
                setattr(self, role + "_t", self.time)
            elif role == "sand_mutant":
                self.mutant_t = self.time
            n_army += 1
            if n_army >= cap:
                return

    def _way_over(self) -> bool:
        """Islands: does this side have transports (landing craft load at a harbor)?"""
        return bool(self.lifters) or bool(self.boats and self._harbor() is not None)

    def _stranded(self, own_b) -> bool:
        """All in on an island without a transport or anything that builds one or a helicopter,
        but with somebody who could still build a heliport (Coalition only)."""
        return data.building_available(self.faction, "heliport") and self._island_mode() \
            and not self._way_over() and self._crossing(own_b) is None and not any(
                "light_heli" in b.defn.produces for b in own_b) and (
                self._hq() is not None or any(u.alive and u.defn.can_build
                                              for u in self.world.units_of(self.pid)))

    def _crossing(self, own_b) -> Optional[str]:
        """All in on an island: the transport to buy (None: there is one, or nothing builds any)."""
        w = self.world
        if not self._island_mode() or self._way_over():
            return None
        roles = [r for r in ("heavy_heli", "landing_craft")
                 if any(b.complete and r in b.defn.produces for b in own_b)
                 and w.can_produce(self.pid, r)[0] and (r == "heavy_heli" or self._sea_route())]
        return min(roles, key=lambda r: data.unit_def(self.faction, r).cost, default=None)

    def _train_crossing(self, own_b, queued, free_producer) -> bool:
        """All in on an island: first of all one transport - bought from what there is or still
        can be sold, never waited for otherwise.  True: ordered, or the sales will pay for it."""
        role = self._crossing(own_b)
        if role is None or queued(role):
            return False
        b = free_producer(role)
        if b is None:
            return False
        if self.world.players[self.pid].oil >= data.unit_def(self.faction, role).cost:
            if not self.world.cmd_train(b.id, role):
                return False
            self.train_t = self.time
            return True
        keep = self._trainer(own_b)
        return keep is not None and keep.complete and bool(self._sellable(own_b, keep))

    def _train_special(self, combat, reserve, defending, queued, free_producer) -> bool:
        """Units with a job of their own, before the army.  True: ordered or saved for."""
        # --- support ships for the sea rigs (section 61; before the boats and
        # warships since section 69: the naval refinery brings no free one) ---
        if self._train_sea_tankers(reserve, defending, queued, free_producer):
            return True
        # --- a Longbow for an anti-air post (section 84) ---
        if self._train_aa_tank(combat, reserve, defending, queued, free_producer):
            return True
        # --- landing craft (Islands, section 54) ---
        if self._train_boats(reserve, defending, queued, free_producer):
            return True
        # --- warships (section 60) ---
        if self._train_warships(reserve, defending, queued, free_producer):
            return True
        # --- a Longbow / Bastion for a corvette's deck (section 71) ---
        if self._train_aux_vehicle(reserve, defending, queued, free_producer):
            return True
        # --- a Mortar Team (section 77) ---
        if self._train_mortar(combat, self.world.players[self.pid].oil - reserve, defending,
                              queued, free_producer):
            return True
        # --- a Minelayer / Scavengers (section 132) ---
        if self._train_field_crew(combat, self.world.players[self.pid].oil - reserve, defending,
                                  queued, free_producer):
            return True
        # --- Fire Bombers before the gunship (section 133) ---
        if self.prof["bomber_aim"] and \
                self._train_fire_bomber(reserve, defending, queued, free_producer):
            return True
        # --- gunships (section 84) ---
        if self._train_gunship(reserve, defending, queued, free_producer):
            return True
        # --- Fire Bombers (section 89) ---
        if self._train_fire_bomber(reserve, defending, queued, free_producer):
            return True
        # --- heavy helicopters (bombers / transports) from spare oil ---
        if self._train_heavy_heli(reserve, defending, queued, free_producer):
            return True
        return False

    def _army_cap(self, spare_oil: float) -> int:
        """Combat units the AI trains at most: the profile's ``army_cap``,
        stretched while unspent oil piles up (see ARMY_SPILL_OIL)."""
        cap = self.prof["army_cap"]
        if not self.prof.get("army_spill", True):
            return cap                  # (easy: the cap stays the profile's)
        extra = spare_oil - ARMY_SPILL_OIL
        if extra > 0:
            cap += min(cap // 2, 1 + int(extra // ARMY_SPILL_STEP))
        return cap

    def _spill(self, spare_oil: float) -> float:
        """Section 124: spare oil as ``_army_cap`` counts it - more of it on hard, and with the
        storage full (income is lost, however small the storage is) the highest cap at once."""
        if self.prof["spend_rich"] >= 2 and spare_oil > RICH_OIL:
            w = self.world
            if w.oil_room(self.pid) < RICH_FULL * w.oil_capacity(self.pid):
                return 1e9
            return ARMY_SPILL_OIL + RICH_SPILL * (spare_oil - ARMY_SPILL_OIL)
        return spare_oil

    def _train_economy_units(self, dozers, harvesters, own_b, producers, reserve,
                             defending, queued, free_producer) -> bool:
        """Replace / add bulldozers and harvesters. True if something was queued."""
        w = self.world
        player = w.players[self.pid]
        hidden = sum(1 for b in own_b for p in b.passengers if p.defn.can_build)
        # (hidden ones and tankers count: both are bulldozers that can build again)
        n_dozers = len(dozers) + hidden + len(self.tanker_list) + queued("bulldozer")
        has_ref = any(b.role == "refinery" and b.complete for b in own_b)
        want_dozers = 1
        if has_ref and self.time > 300:
            want_dozers = 2
        if self.time > 600 and w.map.width >= 96:
            want_dozers = 3
        want_dozers = min(want_dozers, self.prof["max_dozers"])
        if self._all_in(own_b):     # (one, and only to build a place that trains fighters)
            want_dozers = int(self._trainer(own_b) is None or self._stranded(own_b))
        if self._hq() is not None and n_dozers < want_dozers:
            cost = data.unit_def(self.faction, "bulldozer").cost
            # the first dozer is vital; extra ones are bought from surplus oil
            if player.oil >= cost + (reserve + 300 if n_dozers > 0 else 0):
                b = free_producer("bulldozer")
                if b is not None and w.cmd_train(b.id, "bulldozer"):
                    return True
        n_harv = len(harvesters) + queued("harvester")
        if n_harv < self._wanted_harvesters():
            # harvesters are the income: they come before the army
            cost = data.unit_def(self.faction, "harvester").cost
            b = free_producer("harvester")
            if b is not None and player.oil >= cost and w.cmd_train(b.id, "harvester"):
                return True
        return False

    def _train_heavy_heli(self, reserve, defending, queued, free_producer) -> bool:
        """Keep ``heavy_helis`` heavy helicopters once a basic army exists.

        Returns True if one was queued or the army waits while the AI saves
        up for it.
        """
        w = self.world
        p = self.prof
        if self._island_mode():
            return self._train_island_helis(reserve, defending, queued, free_producer)
        if self.time < max(p["heavy_after"], self.heavy_next_t) or defending or \
                not self._army_ready():
            return False
        if len(self._heavies()) + queued("heavy_heli") >= p["heavy_helis"]:
            return False
        b = free_producer("heavy_heli")
        if b is None:
            return False
        cost = data.unit_def(self.faction, "heavy_heli").cost
        if w.players[self.pid].oil - reserve < cost:
            return True         # save up for it
        if not w.cmd_train(b.id, "heavy_heli"):
            return False
        self.heavy_next_t = self.time + p["heavy_gap"]   # losses are not replaced at once
        return True

    def _train_island_helis(self, reserve, defending, queued, free_producer) -> bool:
        """Island mode (section 47): ``transports`` lifters come first (from
        ``airlift_after`` - 60 s, before the army is ready; a lost one is
        replaced after ``heavy_gap``), then 1 bomber (hard: 2)."""
        w = self.world
        p = self.prof
        if defending:
            return False
        self._sync_lifters()
        q = queued("heavy_heli")
        n_lift = len(self.lifters)
        want_l = int(p.get("transports", 1))
        want_b = min(p["heavy_helis"], 2 if self.difficulty == "hard" else 1)
        if n_lift + q < want_l:
            if self.time < max(p["airlift_after"] - 60.0, self.lift_next_t):
                return False
        elif n_lift < want_l or len(self._heavies()) + q - max(0, want_l - n_lift) >= want_b:
            return False
        elif self.time < max(p["heavy_after"], self.heavy_next_t) or not self._army_ready():
            return False
        b = free_producer("heavy_heli")
        if b is None:
            return False
        cost = data.unit_def(self.faction, "heavy_heli").cost
        if w.players[self.pid].oil - reserve < cost:
            return True         # save up for it
        if not w.cmd_train(b.id, "heavy_heli"):
            return False
        if n_lift >= want_l:
            self.heavy_next_t = self.time + p["heavy_gap"]
        return True

    def _set_rally(self, producers) -> None:
        if self.staging is None:
            self.staging = self._compute_staging()
        sx, sy = self.staging
        for i, b in enumerate(producers):
            if b.role in ("main_building", "airfield") or b.defn.water_mode == "shore":
                continue            # dozers / harvesters go to work, not to the front
            ox = ((i % 3) - 1) * TILE
            want = (sx + ox, sy)
            if b.rally is None or _dist(b.rally[0], b.rally[1], want[0], want[1]) > 2 * TILE:
                self.world.cmd_set_rally(b.id, want[0], want[1])

    def _enemy_mix(self) -> Dict[str, float]:
        """Fractions of recently seen enemy units per class."""
        mix = {"air": 0.0, "infantry": 0.0, "light": 0.0, "armored": 0.0, "fire": 0.0,
               "aa": 0.0}
        n = 0
        ef = data.other_faction(self.faction)
        for v in self.seen_units.values():
            role = v[0]
            try:
                # (the recorded faction; old entries: the other faction)
                fac = v[4] if len(v) > 4 and v[4] in data.FACTIONS else ef
                d = data.unit_def(fac, role)
            except KeyError:
                continue
            if d.can_build or d.can_harvest:
                continue
            n += 1
            if role in FIRE_ROLES:
                mix["fire"] += 1        # (also counted in its class below)
            if not d.flying and any(data.WEAPONS[wid].targets_air and not data.WEAPONS[wid].designated_only
                                          for wid in d.weapons):
                mix["aa"] += 1          # ground anti-air (also counted below)
            if d.flying:
                mix["air"] += 1
            elif d.category == "infantry":
                mix["infantry"] += 1
            elif d.armor == "light":
                mix["light"] += 1
            else:
                mix["armored"] += 1
        if n:
            for k in mix:
                mix[k] /= n
        mix["count"] = float(n)
        return mix

    def _pick_unit(self, producers, combat, all_in: bool = False, rich_cap: int = 0) -> Optional[str]:
        """Choose the next army unit (sticky until trained so we save for it; ``all_in``: one
        that is paid for now and can finish off a base; ``rich_cap``: the army cap while there
        is oil to spare, section 124)."""
        w = self.world
        avail = [r for r in ARMY_ROLES
                 if any(r in b.defn.produces for b in producers) and w.can_produce(self.pid, r)[0]]
        if not avail:
            return None
        threats = [self.world.get(i) for i in self.threats]
        air_raid = any(t is not None and t.kind == "unit" and t.is_air for t in threats)
        if air_raid:
            # aircraft over the base: only units that can shoot back
            anti_air = [r for r in avail if any(
                data.WEAPONS[wid].targets_air and not data.WEAPONS[wid].designated_only
                for wid in data.unit_def(self.faction, r).weapons)]
            if anti_air:
                if self.next_unit not in anti_air:
                    self.next_unit = None
                avail = anti_air
        if all_in:
            oil = w.players[self.pid].oil
            avail = [r for r in avail if self._ends_games(r)
                     and data.unit_def(self.faction, r).cost <= oil]
            if not avail:
                return None
        if self._ground_full:
            # island mode: the ground army is as big as the transports can use
            avail = [r for r in avail if r in FLYING_ROLES]
            if not avail:
                return None
        if self.next_unit in avail:
            return self.next_unit
        weights = dict(self.prof["weights"])
        mix = self._enemy_mix()
        weights["aa_jeep"] *= (1 + 5 * mix["air"]) * (1 if mix["air"] > 0 else 0.6)
        weights["rocket_soldier"] *= 1 + 2.5 * mix["air"] + 1.5 * mix["armored"]
        weights["cannon_truck"] *= 1 + 2 * mix["armored"] + mix["light"]
        weights["heavy"] *= 1 + 2 * mix["armored"]
        weights["buggy"] *= 1 + 2.5 * mix["infantry"]
        weights["patrol_jeep"] = weights.get("patrol_jeep", 0.0) * (1 + 2.5 * mix["infantry"])
        weights["soldier"] *= 1 + 1.5 * mix["infantry"]
        weights["light_tank"] = weights.get("light_tank", 0.0) * (
            1 + mix["infantry"] + mix["light"]) * max(0.2, 1 - 2 * mix["air"])   # (section 117)
        weights["light_heli"] *= 1 + 1.5 * mix["infantry"] - 0.8 * mix["air"]
        # balance pass: helicopters lose to ground anti-air per oil - fewer of
        # them the more of the enemy army shoots up
        weights["light_heli"] *= max(0.3, 1 - 1.5 * mix["aa"])
        if self.prof.get("tank_hawks", 0.0) > 0 and w.ability_unlocked(self.pid, "light_heli", "td"):
            weights["light_heli"] *= 1 + mix["armored"]     # (section 129: they hunt tanks)
        # faction update: against flamethrowers / burning barrels infantry
        # burns - medium / heavy armour does not (light vehicles take 0.9 of
        # the fire damage and aircraft are immune anyway)
        if mix["fire"] > 0:
            for r in ("soldier", "rocket_soldier", "medic"):
                weights[r] = weights.get(r, 0.0) * max(0.3, 1 - 1.5 * mix["fire"])
            for r in ("cannon_truck", "heavy", "ifv", "light_tank"):
                weights[r] = weights.get(r, 0.0) * (1 + 3 * mix["fire"])
            for r in ("buggy", "patrol_jeep"):
                weights[r] = weights.get(r, 0.0) * max(0.5, 1 - 1.5 * mix["fire"])
        queued = Counter(q.get("role") for b in producers for q in b.queue)
        # rocket trucks: guided rockets hit air, the salvo cracks clusters and bases
        # (the Coalition's rocket TANK is ground-only unless fortified - no air bonus)
        trucks = sum(1 for u in combat if u.role == "rocket_truck")
        air_bonus = 1.5 * mix["air"] if self.faction != "coalition" else 0.0
        weights["rocket_truck"] = weights.get("rocket_truck", 0.0) * (
            1 + air_bonus + 0.5 * mix["armored"])
        if trucks >= max(2, len(combat) // 4):
            weights["rocket_truck"] = 0.0
        # balance pass (Coalition only units): one IFV per ``ifv_share``
        # combat units, Patrol Jeeps at most a quarter of the army
        ifvs = sum(1 for u in combat if u.role == "ifv") + queued["ifv"]
        if ifvs >= max(1, len(combat) // self.prof.get("ifv_share", IFV_SHARE)):
            weights["ifv"] = 0.0
        # section 117: light tanks cannot hit aircraft - at most one per six combat units, or
        # the Raiders' air defence goes short
        hounds = sum(1 for u in combat if u.role == "light_tank") + queued["light_tank"]
        if hounds >= max(1, len(combat) // 6):
            weights["light_tank"] = 0.0
        jeeps = sum(1 for u in combat if u.role == "patrol_jeep") + queued["patrol_jeep"]
        if jeeps >= max(3, len(combat) // 4):
            weights["patrol_jeep"] = 0.0
        inf = sum(1 for u in combat if u.is_infantry and not self._is_support(u))
        medics = sum(1 for u in combat if u.defn.can_heal)
        weights["medic"] = weights["medic"] * 2 if inf >= 4 and medics * 4 < inf else 0.0
        if self._med_crew_wanted() > medics:
            # section 15: two medics to crew a MedVehicle
            weights["medic"] = max(weights["medic"], 2.0 * self.prof["weights"].get("medic", 1.0))
        # feature update 3: a few snipers (vs infantry, spotters for the
        # artillery) and engineers (field repair, sabotage); losses are
        # replaced only after ``specialist_gap``
        gap = self.prof["specialist_gap"]
        snipers = sum(1 for u in combat if self._is_sniper(u)) + queued["sniper"]
        weights["sniper"] = weights.get("sniper", 0.0) * (1 + 2 * mix["infantry"]) * (
            2.0 if snipers == 0 else 1.0) \
            if snipers < self.prof["snipers"] + self._outpost_crew_wanted() \
            and self.time > 200.0 and \
            (self.time - self.sniper_t >= gap or self._outpost_crew_wanted()) else 0.0
        engineers = sum(1 for u in combat if self._is_engineer(u)) + queued["engineer"]
        weights["engineer"] = weights.get("engineer", 0.0) * (4.0 if engineers == 0 else 2.0) \
            if engineers < self.prof["engineers"] and self.time > 300.0 and \
            self.time - self.engineer_t >= gap else 0.0
        # Sand Mutants (Raiders, needs the science center): a couple, from spare oil
        if "sand_mutant" in avail:
            mut = sum(1 for u in combat if self._is_mutant(u)) + queued["sand_mutant"]
            mcost = data.unit_def(self.faction, "sand_mutant").cost
            weights["sand_mutant"] = 3.0 if (
                mut < self.prof["mutants"] and self.time > MUTANT_AFTER
                and self.time - self.mutant_t >= gap
                and self.world.players[self.pid].oil >= mcost + MUTANT_SPARE_OIL) else 0.0
        # faction update (Raiders): flamethrowers burn infantry and buildings
        # (useless against armour); catapult trucks crack clusters and bases
        # from afar - a few of them, behind the wave
        if "flamethrower" in avail:
            flamers = sum(1 for u in combat if self._is_flamer(u)) + queued["flamethrower"]
            weights["flamethrower"] = weights.get("flamethrower", 0.0) * (
                1 + 2 * mix["infantry"]) * max(0.3, 1 - 0.8 * mix["armored"]) \
                if flamers < 2 + len(combat) // 3 else 0.0
        if not data.unit_available(self.faction, "cannon_truck"):
            # section 14: the Rust Raiders have no artillery - heavies and
            # catapult trucks (still capped below) take a part of its share
            # (balance pass: mostly the Scrap Crawler - in AI-vs-AI games it
            # destroys about 3x its price, the catapult about half of it)
            share = self.prof["weights"].get("cannon_truck", 0.0)
            weights["heavy"] = weights.get("heavy", 0.0) + RAIDER_HEAVY_SHARE * share
            weights["catapult_truck"] = weights.get("catapult_truck", 0.0) + \
                RAIDER_LOBBER_SHARE * share
        if "catapult_truck" in avail:
            lobbers = sum(1 for u in combat if self._is_lobber(u)) + queued["catapult_truck"]
            defences = any(v[0] in DEFENSE_VALUE for v in self.known_buildings.values())
            weights["catapult_truck"] = weights.get("catapult_truck", 0.0) * (
                1 + mix["infantry"] + (0.6 if defences else 0.0)) \
                if lobbers < self.prof["catapults"] else 0.0
        if self._island_mode():
            # section 47: the enemy comes by air; heavy units are worth most
            # per lift slot, light scouts least (IFVs carry riders along)
            weights["light_heli"] = weights.get("light_heli", 0.0) * 2.0
            for r in ("aa_jeep", "rocket_soldier", "rocket_truck"):
                weights[r] = weights.get(r, 0.0) * 1.5
            for r in ("heavy", "rocket_truck"):
                weights[r] = weights.get(r, 0.0) * 1.5
            for r in ("buggy", "patrol_jeep"):
                weights[r] = weights.get(r, 0.0) * 0.5
            if self.prof.get("lift_pack_ifv", False):
                weights["ifv"] = weights.get("ifv", 0.0) * 1.5
        # once vehicles are available, infantry becomes the cheap filler;
        # before that, cheap riflemen make up the numbers
        if any(r in avail for r in ("cannon_truck", "catapult_truck", "ifv")):
            weights["soldier"] *= 0.6
        elif mix["armored"] + mix["air"] < 0.3:
            weights["rocket_soldier"] *= 0.5
        if all_in:
            for r, k in LAST_STAND_WEIGHT.items():
                weights[r] = weights.get(r, 0.0) * k
        elif rich_cap and self.prof["spend_rich"] and not air_raid:
            self._rich_weights(weights, combat, queued, rich_cap)
        total = 0.0
        pool = []
        for r in avail:
            wgt = max(0.0, weights.get(r, 0.0))
            if wgt > 0:
                pool.append((r, wgt))
                total += wgt
        if not pool:
            return None
        x = self.rng.uniform(0.0, total)
        for r, wgt in pool:
            x -= wgt
            if x <= 0:
                self.next_unit = r
                return r
        self.next_unit = pool[-1][0]
        return self.next_unit

    def _rich_weights(self, weights: Dict[str, float], combat, queued, cap: int) -> None:
        """Section 124: with oil to spare the places in the army are what is short.  Turns the
        weights of ``_pick_unit`` to dearer units; the cheap ones keep a share of the places."""
        air = self._enemy_mix()["air"]
        flak = [r for r in weights if data.unit_available(self.faction, r) and r not in FLYING_ROLES
                and any(data.WEAPONS[i].targets_air and not data.WEAPONS[i].designated_only
                        for i in data.unit_def(self.faction, r).weapons)] if air > 0 else []
        if sum(1 for u in combat if u.role in flak) >= max(0.2, air) * len(combat):
            flak = []
        cheap = [r for r in weights if data.unit_available(self.faction, r) and
                 r not in ("medic", "engineer") and r not in flak and
                 data.unit_def(self.faction, r).cost < RICH_CHEAP_COST]
        have = Counter(u.role for u in combat) + queued
        no_room = sum(have[r] for r in ARMY_ROLES) >= int(RICH_TAKEN * cap) and \
            sum(have[r] for r in cheap) >= int(RICH_CHEAP_SHARE[self.difficulty] * cap)
        dear = self.prof["spend_rich"] >= 2
        for r in weights:
            if (r in cheap and no_room) or (dear and have[r] >= RICH_ROLE_SHARE * cap):
                weights[r] = 0.0
            elif dear and data.unit_available(self.faction, r) and r not in flak:
                weights[r] *= data.unit_def(self.faction, r).cost / RICH_COST

    # ==================================================================
    # MILITARY
    # ==================================================================
    def _compute_staging(self) -> Tuple[float, float]:
        """Rally point in front of the base, toward the enemy."""
        bx, by = self._base_centre()
        fx, fy = self._front_dir()
        return self._snap(bx + fx * 6 * TILE, by + fy * 6 * TILE)

    def _think_military(self) -> None:
        w = self.world
        _, _, combat = self._classify_units()
        storm = self._storm_state()
        if storm != "clear":
            # sandstorm (section 27): aircraft land before it hits and sit it
            # out - grounded ones leave the waves and the defence
            self._storm_air(storm)
            combat = [u for u in combat if not getattr(u, "storm_grounded", False)]
        alive = {u.id for u in combat}
        if self.lifters or self.airlift is not None or self.beachhead or self._island_mode():
            # section 47: wave units flown by an own transport (they are off
            # the battlefield meanwhile) stay in the wave
            self._sync_lifters()
            self._sync_boats()
            alive |= self._airborne_ids()
            self.beachhead = [i for i in self.beachhead if i in alive and i not in self.wave]
        if self.wave and not any(i in alive for i in self.wave):
            self._wave_failed()                 # wiped out (section 24)
        self.wave = [i for i in self.wave if i in alive]
        self.retreating = [i for i in self.retreating if i in alive]
        self.escort = [i for i in self.escort if i in alive and i not in self.wave]
        if self.scout_id not in alive and self.scout_id not in self.lifters:
            self.scout_id = None
        self.artillery = {i: s for i, s in self.artillery.items() if i in alive}
        if self.picket_id not in alive:
            self.picket_id = None
        self.staging = self._compute_staging()
        last = self._last_stand()
        if last:
            self._call_everybody(combat)
        busy = set(self.wave) | set(self.retreating) | set(self.escort) | set(self.artillery)
        if self.beachhead:
            busy.update(self.beachhead)
        if self.scout_id is not None:
            busy.add(self.scout_id)
        if self.picket_id is not None:
            busy.add(self.picket_id)
        self.aa_posts = {i: p for i, p in self.aa_posts.items() if i in alive}
        busy.update(self.aa_posts)
        if self.outpost is not None:
            if self.outpost["jeep"] not in alive:
                self.outpost = None
                self.outpost_next_t = self.time + OUTPOST_RETRY
            else:
                busy.add(self.outpost["jeep"])
                busy.update(self.outpost["snipers"])
        if self.ferry is not None:
            busy.add(self.ferry["unit"])
        if self.raid is not None:
            busy.add(self.raid["eng"])
            busy.update(self.raid["escort"])
        if self.burn is not None:
            busy.update(self.burn["units"])
            busy.update(self.burn["escort"])
        if self.counter is not None:
            busy.update(self.counter["units"])
        if self.hunt is not None:
            busy.update(self.hunt["units"])
        self._undeploy_strays(combat, busy)
        # section 14: the AI never holds fire - a unit holding it (e.g. a save
        # handed over from a player) fires at will again
        holding = [u.id for u in combat if getattr(u, "hold_fire", False)]
        if holding:
            w.cmd_hold_fire(holding, False)
        threatened = bool(self.threats) or self.time - self.threat_t < 5.0
        self._release_repairs(threatened)
        # units busy with an ability (salvo, repair) rejoin once it is done;
        # fortified units cannot move (a siege's trucks are wave units)
        home = [u for u in combat if u.id not in busy and u.order not in ABILITY_ORDERS
                and not u.immobile]
        if self._island_mode():
            # section 47: own units on enemy land (set down there) cannot walk
            # home - they hold a beachhead and join the next wave
            bx, by = self._base_centre()
            strays = [u for u in home if not u.is_air and self._needs_air(u.x, u.y, bx, by)]
            if strays:
                self.beachhead.extend(u.id for u in strays if u.id not in self.beachhead)
                self.beach_pt = None
                gone = {u.id for u in strays}
                home = [u for u in home if u.id not in gone]
        # retreating units become home units once back
        sx, sy = self.staging
        for uid in list(self.retreating):
            u = w.get(uid)
            if u is None or _dist(u.x, u.y, sx, sy) < 5 * TILE or u.order == "idle":
                self.retreating.remove(uid)
        if self.prof["retreat_hp"] > 0 and not last:
            self._retreat_damaged()
        if not last:
            home = self._manage_counterfire(home)
        home = self._manage_main_building(home, threatened)
        if not last:
            home = self._aux_vehicles(home, threatened)     # (section 71: deck vehicles)
        if threatened:
            self._defend(home)
        elif self.defending:
            self.defending = False
            for u in home:
                if _dist(u.x, u.y, sx, sy) > 6 * TILE:
                    self._move([u.id], sx, sy)
        else:
            self._gather_home(home)
        if last:                    # (posts, garrisons and raids: everybody joins the wave)
            home = self._manage_snipers(home, combat)
            home = self._manage_hunt(home, False)
        else:
            home = self._manage_escort(home, threatened)
            # feature update 3: defensive artillery, its spotter, sabotage raids
            home = self._manage_artillery(home, threatened)
            home = self._manage_aa_posts(home)
            home = self._manage_outpost(home, combat, threatened)
            home = self._manage_snipers(home, combat)
            home = self._manage_raid(home, threatened)
            home = self._manage_mutants(home, threatened)
            home = self._manage_ruins(home, threatened)
            home = self._manage_landmarks(home, threatened)
            home = self._manage_burn(home, threatened)
            home = self._manage_med_vehicle(home, threatened)
            home = self._manage_hunt(home, threatened)
        home = self._manage_mortar(home, threatened or last)
        self._manage_wave(home)
        if not last:
            self._manage_scout(home)
        if self.beachhead:
            self._manage_beachhead()
        # content update: abilities
        auxv = self._aux_vehicle_id()
        if auxv is not None:
            combat = [u for u in combat if u.id != auxv]
        if not last:
            self._manage_repairs(combat, threatened)
        self._manage_salvos(combat)
        if self.lifters:
            self._park_lifters()
        if self.boats:
            self._park_boats()
        if self.warships or self.navy_on or self._island_mode():
            self._manage_fleet(threatened)
        if not self._island_mode():
            self._manage_ferry()        # (island mode: the airlift replaces it)
        self._manage_bombers(threatened)
        self._manage_gunships(threatened)
        self._manage_fire_bombers(threatened)
        self._manage_missiles(threatened)
        # feature update 3: abilities
        self._home_engineers(home)
        self._manage_hawks(combat)
        self._dodge_crushers()
        self._use_smoke(combat)
        self._escape_fire(combat)
        self._escape_radiation(combat)

    # -- commands (units busy with an ability are left alone) ----------------
    def _free_ids(self, ids) -> List[int]:
        """``ids`` without units in the middle of an ability (salvo, repair, ...)
        and without fortified units (they refuse to move)."""
        w = self.world
        out = []
        for i in ids:
            u = w.get(i)
            if u is not None and u.kind == "unit" and u.order not in ABILITY_ORDERS \
                    and not u.immobile and not getattr(u, "storm_grounded", False):
                out.append(i)
        return out

    def _move(self, ids, x: float, y: float) -> None:
        ids = self._free_ids(ids)
        if ids:
            # (never into a burning field: the destination moves out of it)
            x, y = self._unburnt(x, y)
            self.world.cmd_move(ids, x, y)

    def _attack(self, ids, target_id: int) -> None:
        ids = self._free_ids(ids)
        if ids:
            self.world.cmd_attack(ids, target_id)

    # -- escorts -----------------------------------------------------------
    def _contested(self, x: float, y: float) -> bool:
        """Is world point (x, y) about as close to the enemy as to us?"""
        bx, by = self._base_centre()
        foes = [self._enemy_base()]
        if self.prof["oil_far"] and len(self.world.players) > 2:
            foes += self._enemy_starts()        # (section 125: as in ``_rig_candidate``)
        d = _dist(x, y, bx, by)
        return any(d > EXPANSION_RATIO * _dist(x, y, ex, ey) for ex, ey in foes)

    def _contested_rig(self):
        """An own (working or unfinished) rig on a contested oil field."""
        bx, by = self._base_centre()
        rigs = [b for b in self.world.buildings_of(self.pid)
                if b.role == "oil_rig" and not self._rig_spent(b) and self._contested(b.x, b.y)]
        if not rigs:
            return None
        sites = self.prof["oil_far"] and [b for b in rigs if not b.complete]
        return min(sites or rigs, key=lambda b: _dist(b.x, b.y, bx, by))

    def _manage_escort(self, home, threatened: bool):
        """Guard a rig on a contested field with a few home units.

        Returns the home units that are still free for waves / scouting.
        """
        w = self.world
        rig = self._contested_rig()
        spot = (rig.x, rig.y) if rig is not None else None
        if rig is None or rig.complete:
            spot = self._claim_spot() or spot       # (section 125: the next field first)
        else:
            self.claim = None
        if spot is None:
            if self.escort:
                # the rig is gone (or dry): come home
                sx, sy = self.staging
                self._move(list(self.escort), sx, sy)
                self.escort = []
            return home
        bx, by = self._base_centre()
        rx, ry = spot
        d = _dist(rx, ry, bx, by)
        k = min(1.0, 3 * TILE / d) if d > 1 else 0.0
        gx, gy = self._snap(rx + (bx - rx) * k, ry + (by - ry) * k)
        fighters = [u for u in home if self._is_fighter(u)]
        want = min(ESCORT_MAX, len(fighters) // 3)
        if len(self.escort) < want and not threatened:
            fighters.sort(key=lambda u: _dist(u.x, u.y, gx, gy))
            new = [u.id for u in fighters[:want - len(self.escort)]]
            if new:
                self._move(new, gx, gy)
                self.escort += new
                home = [u for u in home if u.id not in new]
        # escorts fight what comes near the rig, but never wander off
        back = []
        for uid in self.escort:
            u = w.get(uid)
            if u is None:
                continue
            if u.order == "idle" and not u.moving and _dist(u.x, u.y, gx, gy) > 5 * TILE:
                back.append(uid)
            elif u.order == "attack" and _dist(u.x, u.y, rx, ry) > 12 * TILE:
                back.append(uid)
        if back:
            self._move(back, gx, gy)
        return home

    def _gather_home(self, home) -> None:
        """Idle home units drift back to the staging point."""
        sx, sy = self.staging
        stray = [u.id for u in home if u.order == "idle" and not u.moving
                 and _dist(u.x, u.y, sx, sy) > 9 * TILE]
        if stray:
            self._move(stray, sx, sy)
        # defenders that chase too far are called back
        far = [u.id for u in home if u.order == "attack" and not self._in_zone(u)]
        if far:
            self._move(far, sx, sy)

    def _retreat_damaged(self) -> None:
        w = self.world
        sx, sy = self.staging
        lim = self.prof["retreat_hp"]
        back = []
        for uid in list(self.wave):
            u = w.get(uid)
            if u is None:
                continue
            if u.hp < u.max_hp * lim and not u.defn.can_heal:
                self.wave.remove(uid)
                self.retreating.append(uid)
                back.append(uid)
        if back:
            if not self.wave:
                # the whole wave limps home: its approach failed (section 24)
                bu = [w.get(i) for i in back]
                self._wave_failed(sum(u.x for u in bu) / len(bu), sum(u.y for u in bu) / len(bu))
            if self._island_mode():
                # section 47: units on enemy land cannot walk home - they
                # join the beachhead instead
                gone = {u.id for u in self._send_home([w.get(i) for i in back]) or []}
                for uid in back:
                    if uid not in gone and uid in self.retreating:
                        self.retreating.remove(uid)
                return
            self._move(back, sx, sy)

    # -- defense -----------------------------------------------------------
    def _defend(self, home) -> None:
        w = self.world
        self.defending = True
        threats = [w.get(i) for i in self.threats]
        threats = [t for t in threats if t is not None and t.alive]
        # an engineer next to our buildings is about to blow one up (also at
        # outlying buildings): it comes first for the closest defenders
        hunters = self._hunt_saboteurs(home, [t for t in threats if w.is_visible_to(t, self.pid)])
        home = [u for u in home if u.id not in hunters]
        threats = [t for t in threats if self._in_zone(t)]
        visible = [t for t in threats if w.is_visible_to(t, self.pid)]
        # never chase out of the defense zone (into the enemy's guns)
        sx, sy = self.staging
        far = [u.id for u in home if u.order == "attack" and (
            not self._in_zone(u) or (w.get(u.target_id) is not None
                                     and not self._in_zone(w.get(u.target_id))))]
        if far:
            self._move(far, sx, sy)
            home = [u for u in home if u.id not in far]
        # a large assault on the core: call the attack wave back
        if self.wave and self.prof["recall_waves"] and not self._last_stand():
            bx, by = self._base_centre()
            core = [t for t in visible if t.kind == "unit" and _dist(t.x, t.y, bx, by) < 14 * TILE]
            if len(core) >= max(3, len(home)):
                ids = list(self.wave)
                self.wave = []
                self._reset_wave_nav()
                self.next_attack_t = self.time + self.prof["attack_interval"] * 0.5
                back = [u for u in (w.get(i) for i in ids) if u is not None]
                if self._island_mode():
                    self.airlift = None
                    bx, by = self._base_centre()
                    stay = [u for u in back if not u.is_air and self._needs_air(u.x, u.y, bx, by)]
                    self.beachhead.extend(u.id for u in stay if u.id not in self.beachhead)
                    back = [u for u in back if u not in stay]
                home = home + back
        island = self._island_mode()
        if not visible:
            if self.threat_pos is not None:
                tx, ty = self.threat_pos
                movers = [u.id for u in home if u.order in ("idle", "move")
                          and _dist(u.x, u.y, tx, ty) > 5 * TILE
                          and (not island or u.is_air or self._reach_ok(u.x, u.y, tx, ty))]
                if movers:
                    self._move(movers, tx, ty)
            return
        medics = []
        for u in home:
            if self._is_support(u):
                medics.append(u.id)       # medics / engineers stay behind the fight
                continue
            cur = w.get(u.target_id) if u.order == "attack" else None
            if cur is not None and cur.alive and w.is_visible_to(cur, self.pid):
                continue
            cands = visible
            if island and not u.is_air:
                # section 47: ground defenders only take what they can reach
                # or already hit; the rest is left to towers and aircraft
                cands = [t for t in visible if self._reach_ok(u.x, u.y, t.x, t.y)
                         or _dist(u.x, u.y, t.x, t.y) <= u.range_vs(t)]
            t = self._best_target(u, cands)
            if t is not None:
                self._attack([u.id], t.id)
            elif self.threat_pos is not None and u.order == "idle" and (
                    not island or u.is_air or self._reach_ok(u.x, u.y, *self.threat_pos)) and \
                    not (u.td and not any(u.can_attack(v) for v in visible)):
                # (section 129: tank rockets are no use against aircraft over the base)
                self._move([u.id], *self.threat_pos)
        if medics and self.threat_pos is not None:
            bx, by = self._base_centre()
            tx, ty = self.threat_pos
            # medics stay a bit behind the fight
            mx, my = tx + (bx - tx) * 0.25, ty + (by - ty) * 0.25
            lag = [m for m in medics if w.get(m).order not in ("heal",)
                   and _dist(w.get(m).x, w.get(m).y, mx, my) > 4 * TILE]
            if lag:
                self._move(lag, mx, my)

    @staticmethod
    def _stand_off(u) -> bool:
        """A shooter that fights from beyond its victims' sight on its own:
        a camouflaged sniper or fortified (immobile) artillery."""
        return u.kind == "unit" and (u.defn.stealth is not None or u.immobile)

    def _manage_counterfire(self, home) -> list:
        """Counter-play against long-range fire: a stand-off shooter glimpsed
        by its muzzle flash (``data.MUZZLE_FLASH`` - fortified artillery or a
        sniper picking off units from beyond their sight) that shells the
        base area is hunted by a few home units, preferably fast vehicles (a
        sniper hardly hurts armour), that attack-move to where it was seen
        and attack it whenever it shows itself.  Returns ``home`` without
        the hunters."""
        w = self.world
        n = self.prof["counter_hunters"]
        for r in w.reveals_of(self.pid):
            if r.get("kind") == "flash" and r.get("src") is not None:
                self.flash_seen[int(r["src"])] = [float(r["x"]), float(r["y"]), self.time]
        self.flash_seen = {k: v for k, v in self.flash_seen.items()
                           if self.time - v[2] < COUNTER_MEMORY}
        job = self.counter
        if job is not None:
            units = [u for u in (w.get(i) for i in job["units"]) if u is not None and u.alive]
            src = w.get(job["src"])
            seen = self.flash_seen.get(job["src"])
            if seen is not None:
                job["x"], job["y"] = seen[0], seen[1]          # follow fresh glimpses
            if not units or src is None or not src.alive or \
                    self.time - job["t"] > COUNTER_TIMEOUT:
                self.counter = None                             # back to the home army
                self.flash_seen.pop(job["src"], None)
                return home
            job["units"] = [u.id for u in units]
            visible = w.is_visible_to(src, self.pid)
            for u in units:
                if visible and u.can_attack(src):
                    if not (u.order == "attack" and u.target_id == src.id):
                        self._attack([u.id], src.id)
                elif u.order == "idle" and _dist(u.x, u.y, job["x"], job["y"]) > 3 * TILE:
                    w.cmd_attack_move([u.id], *self._unburnt(job["x"], job["y"]))
            taken = set(job["units"])
            return [u for u in home if u.id not in taken]
        # only shooters that shell the base area (never into the enemy's base)
        bx, by = self._base_centre()
        near = [kv for kv in self.flash_seen.items()
                if _dist(kv[1][0], kv[1][1], bx, by) <= (DEFENSE_ZONE_TILES + COUNTER_ZONE_EXTRA)
                * TILE]
        if n <= 0 or not near:
            return home
        sid, (x, y, _t) = max(near, key=lambda kv: kv[1][2])
        src = w.get(sid)
        if src is None or not src.alive or src.owner == self.pid or not self._stand_off(src):
            self.flash_seen.pop(sid, None)       # (shooters of an attack wave: _defend)
            return home
        vs_sniper = src.kind == "unit" and src.defn.stealth is not None

        def cost(u) -> float:
            t = _dist(u.x, u.y, x, y) / max(20.0, u.defn.speed)
            return t * (2.0 if vs_sniper and u.is_infantry else 1.0)

        cands = [u for u in home if not self._is_support(u) and not u.is_air
                 and not self._is_artillery_truck(u) and not self._is_lobber(u)
                 and u.can_attack(src) and _dist(u.x, u.y, x, y) < COUNTER_TILES * TILE
                 and self._reach_ok(u.x, u.y, x, y)]
        hunters = sorted(cands, key=cost)[:n]
        if not hunters:
            return home
        ids = [u.id for u in hunters]
        w.cmd_attack_move(ids, *self._unburnt(x, y))
        self.counter = {"src": sid, "x": x, "y": y, "units": ids, "t": self.time}
        self.counter_hunts += 1
        taken = set(ids)
        return [u for u in home if u.id not in taken]

    def _hunt_saboteurs(self, home, visible) -> set:
        """Send the closest defenders after enemy engineers at our buildings.
        Returns the ids of the units sent."""
        w = self.world
        sent: set = set()
        for t in visible:
            if t.kind != "unit" or t.defn.sabotage is None or not any(
                    e.kind == "building" and e.owner == self.pid
                    for e in w.entities_in_radius(t.x, t.y, SABOTEUR_ALERT_TILES * TILE)):
                continue
            cands = sorted((u for u in home if u.id not in sent and not self._is_support(u)
                            and u.can_attack(t) and _dist(u.x, u.y, t.x, t.y) < 18 * TILE),
                           key=lambda u: _dist(u.x, u.y, t.x, t.y))[:SABOTEUR_HUNTERS]
            for u in cands:
                if not (u.order == "attack" and u.target_id == t.id):
                    self._attack([u.id], t.id)
                sent.add(u.id)
        return sent

    def _best_target(self, u, cands: Iterable, max_d: float = 26 * TILE):
        """Most attractive enemy for unit ``u`` (distance, threat, effectiveness)."""
        best = None
        bests = 1e18
        smart = self.prof["smart_targets"]
        sniper = self._is_sniper(u)
        # faction update: lobbers skip targets inside their minimum range and
        # never throw fire onto own troops; flamethrowers go for enemy oil
        # rigs (a burning rig pumps nothing); short-range units do not pick
        # targets standing in a fire (they would have to stand in it too)
        lob = self._is_lobber(u)
        flamer = self._is_flamer(u)
        pf = self._pf()
        short = pf is not None and bool(pf.fire_tiles) and not u.is_air and \
            u.armor != "heavy" and u.max_range() <= 3 * TILE
        for e in cands:
            if not u.can_attack(e):
                continue
            if sniper and not (e.kind == "unit" and e.is_infantry):
                continue        # a sniper's rifle only kills infantry (and shots reveal it)
            d = _dist(u.x, u.y, e.x, e.y)
            if d > max_d:
                continue
            if lob and d < u.min_range_vs(e) + 0.5 * TILE:
                continue
            mult = 0.0
            for wpn in u.weapons:
                if wpn.targets_air if e.is_air else wpn.targets_ground:
                    mult = max(mult, data.damage_multiplier(wpn.warhead, e.armor))
            score = d / (0.35 + mult)
            if e.kind == "building":
                score += (2 if e.weapons else 5) * TILE
            elif e.weapons:
                score -= 1.5 * TILE
            if smart:
                score *= SMART_TARGET_WEIGHT.get(e.role, 1.0)
            if flamer and self._ignitable(e):
                score *= 0.4
            if short and pf.burning(int(e.x // TILE), int(e.y // TILE)):
                score += 6 * TILE
            if score < bests and not (lob and not self._barrel_safe(e.x, e.y)):
                best, bests = e, score
        return best

    @staticmethod
    def _ignitable(e) -> bool:
        """An enemy oil rig that a flame would set on fire (not burning yet)."""
        return e.kind == "building" and e.defn.requires_oil_field and e.complete and \
            not e.burning

    def _barrel_safe(self, x: float, y: float) -> bool:
        """May a burning barrel come down at (x, y)?  Not where own ground
        units (heavy armour aside: it barely burns) stand in the field."""
        for e in self.world.entities_in_radius(x, y, BARREL_SAFE_TILES * TILE):
            if self.world.allied(e.owner, self.pid) and e.kind == "unit" and not e.is_air and \
                    e.armor != "heavy" and e.carried_by is None and not e.defn.is_object:
                return False
        return True

    # -- attack waves ------------------------------------------------------
    def _wave_size(self) -> int:
        p = self.prof
        return min(p["wave_max"], p["wave_min"] + p["wave_growth"] * self.wave_no)

    def _manage_wave(self, home) -> None:
        if not self.wave and self.wave_mode != "direct":
            # the wave is gone (ended, recalled, wiped out): forget its approach
            self.wave_mode = "direct"
            self.wave_wp = None
            self.wave_wp_i = -1
            self.wave_wp_t = 0.0
            self.wave_side = -1
        if not self.wave:
            self.airlift = None
            if self.wave_target is not None:
                # the previous wave is gone
                self._reset_wave_nav()
                self.next_attack_t = self.time + self.prof["attack_interval"] + \
                    self.rng.uniform(-self.prof["jitter"], self.prof["jitter"])
            if self.last_on:
                self.next_attack_t = min(self.next_attack_t, self.time + LAST_STAND_PAUSE)
            self._shorten_pause(home)
            self._maybe_launch(home)
            return
        if self.last_on and self._wave_spent(home):
            self._end_wave(self._wave_units(), LAST_STAND_PAUSE)
            return
        self._drive_wave()

    @classmethod
    def _breaker(cls, u) -> bool:
        """Can this unit bring a building down (no medic, engineer, sniper, pure anti-air)?"""
        return cls._is_fighter(u) and not cls._is_sniper(u) and any(
            wp.targets_ground and not wp.designated_only for wp in u.weapons)

    def _known_target(self, units) -> bool:
        """Is there anything that one of ``units`` could shoot at: a known building (one that is
        gone still has to be looked for), a visible enemy - or nothing known at all?"""
        w = self.world
        if not all(self._is_sniper(u) for u in units if u.weapons):     # (they shoot no buildings)
            return True
        if not all(w.get(i) is not None for i in self.known_buildings) or not self.known_buildings:
            return True
        foes = set(self._enemy_pids())
        seen = [e for e in w.visible_enemies(self.pid) if e.kind == "unit" and e.owner in foes]
        return any(e.is_infantry and u.can_attack(e) for u in units if u.weapons for e in seen)

    def _wave_spent(self, home) -> bool:
        """Last stand (no wave is called back): is this one good for nothing any more, so that
        it only blocks the next?  Nobody in it can bring a building down while somebody at home
        can, nobody has a target at all, it has done nothing for ``LAST_STAND_IDLE`` s - or it is
        not fighting and only a small rest compared with the army that is ready at home."""
        w = self.world
        units = self._wave_units()
        lift = self.airlift
        if not units or (lift is not None and lift["state"] != "assault"):
            # (a lift has its own watchdogs until the assault)
            self.wave_watch = None
            return False
        strong = sum(1 for u in units if self._breaker(u))
        fresh = sum(1 for u in home if self._breaker(u))
        if not strong and (fresh or not self._known_target(units)):
            return True
        st = w.players[self.pid].stats
        kills = st["units_killed"] + st["buildings_killed"]
        o = self.wave_watch
        if o is None or o["no"] != self.wave_no:
            o = self.wave_watch = {"no": self.wave_no, "t": self.time, "hit": self.time,
                                   "n": len(units), "kills": kills, "low": {}, "seen": []}
        deed = len(units) < o["n"] or kills > o["kills"]
        o["n"], o["kills"] = len(units), kills
        for t in {u.target_id for u in units if u.target_id is not None}:
            e = w.get(t)
            if e is None or not e.alive:
                continue
            low = o["low"].get(t)
            if low is None or e.hp < low - 0.5:     # (what is repaired as fast does not count)
                o["low"][t] = float(e.hp)
                deed = deed or low is not None
        if deed:
            o["t"] = o["hit"] = self.time
        x = sum(u.x for u in units) / len(units)
        y = sum(u.y for u in units) / len(units)
        if all(_dist(x, y, p[0], p[1]) > LAST_STAND_STEP_TILES * TILE for p in o["seen"]):
            o["seen"].append([x, y])                # (a wave on its way sees new ground)
            o["t"] = self.time
        if self.time - o["t"] > LAST_STAND_IDLE:
            return True
        return fresh >= LAST_STAND_REST * strong and self.time - o["hit"] > LAST_STAND_QUIET and \
            not self._arming(sum(1 for u in home if self._is_fighter(u)))

    def _maybe_launch(self, home) -> None:
        if self.defending or self.time < self.next_attack_t:
            return
        fighters = [u for u in home if self._is_fighter(u)]
        # no income for a long time: the army only gets smaller - go with all of it
        last = self._last_stand()
        if last and not fighters:
            fighters = [u for u in home if u.weapons]       # (medics and engineers are armed too)
        # section 47: units holding a beachhead on enemy land join the wave
        beach = self._beach_units() if self.beachhead and not self.beach_evac else []
        nf = len(fighters) + len(beach)
        need = self._wave_size()
        overdue = self.time > self.next_attack_t + 120.0
        full = nf >= self.prof["army_cap"] * 0.8
        # normal / hard: long overdue (a broke AI that cannot grow to the next
        # wave size) - go with what there is rather than never again
        late = self.difficulty != "easy" and \
            self.time > self.next_attack_t + LATE_LAUNCH_AFTER and \
            nf >= max(4, int(need * LATE_LAUNCH_SHARE))
        last = last and nf > 0 and self._known_target(home + beach)
        if last and (self._arming(nf) or any(
                u.fortify_state == "undeploying" and not u.defn.fortify_seat
                for u in self.world.units_of(self.pid))):
            return              # (there is more to come, or the posts are still folding up)
        # section 123: what is left of a beaten enemy does not take a whole wave
        finish = self._finishing() and nf >= max(4, int(need * FINISH_SIZE)) or \
            self.edge and nf >= max(4, int(need * EDGE_SIZE))
        if nf < need and not (overdue and nf >= max(4, int(need * 0.7))) \
                and not full and not late and not last and not finish:
            return
        if self._island_mode() and self.time < self.prof["airlift_after"] and not beach and \
                not any(u.is_air for u in fighters):
            return          # (no transports yet: an island cannot be reached)
        keep = self.prof["keep_home"] if self.wave_no > 0 and not last else 0
        if finish and all(o in self.beaten for o in self._enemy_pids()):
            keep = 0            # (nobody left who could use the empty base)
        mix = self._enemy_mix()
        # keep AA at home first if the enemy flies, otherwise the slowest units
        if mix["air"] > 0:
            fighters.sort(key=lambda u: (u.role == "aa_jeep", -u.defn.speed))
        else:
            fighters.sort(key=lambda u: u.defn.speed)
        keep = min(keep, max(0, len(fighters) - 3))
        send = fighters[:len(fighters) - keep] if keep else fighters
        medics = [u for u in home if u.defn.can_heal and u not in send]
        inf = sum(1 for u in send if u.is_infantry)
        send += medics if last else medics[:max(0, inf // 3)]
        # engineers go along: field repairs, sabotage of what the wave reaches
        engineers = [u for u in home if self._is_engineer(u) and u not in send]
        send += engineers if last else engineers[:self.prof["wave_engineers"]]
        if beach:
            send += [u for u in beach if u not in send]
        # the first wave and overdue waves go anyway as a probing raid: they
        # only engage what lies outside the enemy defenses (see _drive_wave)
        force = full or overdue or last or self.wave_no == 0
        goal = self._pick_target(send, force=force)
        if goal is None:
            return              # only strong defenses known: keep building up
        small = finish and len(self.world.players) > 2 and nf < need and not full and \
            not late and not last and not (overdue and nf >= max(4, int(need * 0.7)))
        if small and not self._goal_of(goal, self.prey):
            return              # (... and what is left of the beaten one is too well defended)
        self.wave_for = self.prey if small else None
        self.wave = [u.id for u in send]
        self.wave_size0 = len(self.wave)
        self.wave_no += 1
        self.attacks_launched += 1
        self._reset_wave_nav()
        self._choose_wave_target(force=force)
        if self.wave and self._island_mode():
            if beach:
                ids = {u.id for u in beach}
                self.beachhead = [i for i in self.beachhead if i not in ids]
                self.beach_pt = None
            if not self._launch_island():
                return
        if self.wave:
            # section 24: how the wave approaches its target
            mode = self._apply_wave_mode(self._pick_wave_mode(self._wave_units()))
            if mode == "flank":
                self.flank_waves += 1
            elif mode == "rear":
                self.rear_waves += 1
            elif mode == "avoid":
                self.avoid_waves += 1

    def _wave_units(self):
        """Alive wave units (helicopters away rearming do not count)."""
        w = self.world
        return [u for u in (w.get(i) for i in self.wave)
                if u is not None and u.alive and u.order not in ("rearm", "land")]

    def _danger_at(self, x: float, y: float, skip=None) -> float:
        """Known static defense covering world point (x, y) (building ids in
        ``skip`` left out).  Plateaus (section 45): a defence above the
        point reaches further (the sim's high-ground factor)."""
        d = 0.0
        if self._has_levels():
            w = self.world
            pl = w.level_px(x, y)
            for bid, v in self.known_buildings.items():
                val = DEFENSE_VALUE.get(v[0])
                if val and (skip is None or bid not in skip) and \
                        _dist(x, y, v[1], v[2]) <= val[1] * TILE * data.elev_range_mult(
                            w.level_px(v[1], v[2]), pl):
                    d += val[0]
            return d
        for bid, v in self.known_buildings.items():
            val = DEFENSE_VALUE.get(v[0])
            if val and (skip is None or bid not in skip) and \
                    _dist(x, y, v[1], v[2]) <= val[1] * TILE:
                d += val[0]
        return d

    def _pick_target(self, units, force: bool = False) -> Optional[list]:
        """[x, y, building id | None] for a wave made of ``units``.

        Normal / hard AIs skip targets whose known defenses outweigh the
        wave's :func:`siege_power` (``force`` takes the least defended one
        instead).  Returns None when nothing worthwhile is known/feasible;
        with no known enemy building a search point is returned (see
        :meth:`_search_target`).
        """
        if not units:
            return None
        cx = sum(u.x for u in units) / len(units)
        cy = sum(u.y for u in units) / len(units)
        power = sum(siege_power(u) for u in units)
        if self._siege_capable(units):
            power *= SIEGE_POWER_MULT     # fortified trucks + sniper marks crack defences
        careful = self.difficulty != "easy"
        best = None
        bests = 1e18
        safest = None
        safest_d = 1e18
        bx, by = self._base_centre()
        # ground waves prefer targets they can reach (fallen bridges, section 32)
        wcomp = 0
        if self._land_split() and not all(u.is_air for u in units):
            ground = [u for u in units if not u.is_air]
            wcomp = self._ground_comp(sum(u.x for u in ground) / len(ground),
                                      sum(u.y for u in ground) / len(ground))
        # section 47: a wave that must be airlifted picks by flight distance
        # from the pickup zone (economy before the defended core, on every
        # difficulty); the land a beachhead holds comes first
        lift = False
        if wcomp and self._island_mode() and wcomp == self._home_comp():
            lift = True
            hcomp = wcomp
            wcomp = 0
            px, py = self.staging or self._compute_staging()
            beach = self._beach_units()
            bcomp = self._ground_comp(beach[0].x, beach[0].y) if beach else 0
        prey = self.prey if len(self.world.players) > 2 else None
        for bid, v in self.known_buildings.items():
            role, x, y = v[0], v[1], v[2]
            if lift:
                tc = self._ground_comp(x, y)
                if tc == hcomp:
                    score = _dist(x, y, cx, cy)         # (on our land: no lift needed)
                else:
                    score = _dist(x, y, px, py) + 20 * TILE
                    if bcomp and tc == bcomp:
                        score *= 0.6
            elif self.difficulty == "easy":
                score = _dist(x, y, bx, by)
            else:
                score = _dist(x, y, cx, cy)
            if prey is not None and self._kb_owner(bid, v) != prey:
                score *= PREY_OTHERS        # (section 123: one enemy after the other)
            if wcomp:
                tc = self._ground_comp(x, y)
                if tc and tc != wcomp:
                    score = score * 4.0 + 200 * TILE
            if self.prof["smart_targets"] or lift:
                score *= SMART_TARGET_WEIGHT.get(role, 1.0)
            elif role == "light_tower":
                score *= 1.3
            if careful:
                danger = self._danger_at(x, y)
                if danger < safest_d or (danger == safest_d and safest is not None
                                         and score < safest[3]):
                    safest, safest_d = [x, y, bid, score], danger
                if danger > power:
                    continue
            if score < bests:
                best, bests = [x, y, bid], score
        if best is None and force and safest is not None:
            best = safest[:3]
        if best is None and not self.known_buildings:
            gx, gy = self._search_target(cx, cy)
            best = [gx, gy, None]
        return best

    def _reset_wave_nav(self) -> None:
        """Forget the wave's target, route, leg and progress watchdog."""
        self.wave_target = None
        self.wave_leg = None
        self.wave_route = None
        self.wave_route_i = 0
        self._route_rem = []
        self.wave_best = 1e9
        self.wave_prog_t = self.time
        self.wave_direct = False
        # section 24: the waypoint is only computed at launch (a re-target
        # routes straight to the new target); the mode and side stay
        self.wave_wp = None
        self.wave_wp_i = -1
        self.wave_wp_t = 0.0
        self.wave_replans = 0
        self._detour_counted = False

    def _choose_wave_target(self, force: bool = False) -> None:
        units = self._wave_units()
        force = force or len(units) >= self.prof["army_cap"] * 0.7 or self._last_stand()
        old = self.wave_target
        tgt = self._pick_target(units, force=force)
        if tgt is not None and self.wave_for is not None and not self._last_stand() and \
                not self._goal_of(tgt, self.wave_for):
            tgt = None          # (sent out small for one enemy: home, not on to the next one)
        if old is None or tgt is None or tgt[2] != old[2] or \
                _dist(tgt[0], tgt[1], old[0], old[1]) > 3 * TILE:
            # a new destination: new route, new leg, fresh progress watchdog
            self._reset_wave_nav()
        self.wave_target = tgt
        if self.wave_target is None and units:
            # nothing we can take on: regroup at home and grow the army
            sx, sy = self.staging
            if self._island_mode():
                self._send_home(units)
            else:
                self._move([u.id for u in units], sx, sy)
            self.wave = []
            self.airlift = None
            self.next_attack_t = self.time + 45.0

    def _end_wave(self, units, delay: float) -> None:
        """Call the wave off: it rejoins the home army, the next one comes soon
        (island mode: units on enemy land hold there as a beachhead)."""
        sx, sy = self.staging
        if units:
            if self._island_mode():
                self._send_home(units)
            else:
                self._move([u.id for u in units], sx, sy)
        self.wave = []
        self.airlift = None
        self._reset_wave_nav()
        self.next_attack_t = self.time + delay

    def _send_home(self, units) -> list:
        """Island mode: units on the home land go to the staging point, the
        others (on enemy land, no way back by ground) join the beachhead.
        Returns the units sent home."""
        sx, sy = self.staging or self._compute_staging()
        bx, by = self._base_centre()
        back = []
        for u in units:
            if not u.is_air and self._needs_air(u.x, u.y, bx, by):
                if u.id not in self.beachhead:
                    self.beachhead.append(u.id)
                    self.beach_pt = None
            else:
                back.append(u)
        if back:
            self._move([u.id for u in back], sx, sy)
        return back

    # -- finishing off a beaten enemy (section 123) --------------------------
    def _foe_cores(self, foes) -> Dict[int, Tuple[float, float]]:
        """The middle of every enemy's base: its known main building, else its start."""
        starts = self.world.map.start_positions
        core = {o: ((starts[o][0] + 1.5) * TILE, (starts[o][1] + 1.5) * TILE)
                for o in foes if o < len(starts)}
        for bid, v in self.known_buildings.items():
            if v[0] == "main_building" and self._kb_owner(bid, v) in core:
                core[self._kb_owner(bid, v)] = (v[1], v[2])
        return core

    def _watch_foes(self) -> None:
        """When was each enemy's base last in sight?  Now and then: who is beaten, and whom do the
        waves go for?"""
        if self.prof["finish_share"] <= 0:
            return
        now = self.time
        foes = self._enemy_pids()
        for o, (x, y) in self._foe_cores(foes).items():
            if self._tile_visible(int(x // TILE), int(y // TILE)):
                self.foe_look[o] = now
        if now - self.judged_t >= PREY_EVERY or (self.prey is not None and self.prey not in foes):
            self.judged_t = now
            self._judge_foes(foes)

    def _foe_worth(self, fight: bool = False) -> Dict[Optional[int], float]:
        """What is known of every enemy, in oil: its known buildings (``fight``: only the guns)
        and the armed units seen lately (a unit that was not there any more at a second look does
        not count)."""
        out: Dict[Optional[int], float] = {}
        players = self.world.players

        def cost(table, faction, role) -> float:
            d = table.get((faction, role))
            return d.cost if d is not None else 0.0

        for bid, v in self.known_buildings.items():
            o = self._kb_owner(bid, v)
            if o is not None and 0 <= o < len(players) and (not fight or v[0] in DEFENSE_VALUE):
                out[o] = out.get(o, 0.0) + cost(data.BUILDINGS, players[o].faction, v[0])
        for v in self.seen_units.values():
            if len(v) > 5 and v[2] is not None:
                d = data.UNITS.get((v[4], v[0]))
                if d is not None and (d.weapons or d.bomb_load is not None):
                    out[v[5]] = out.get(v[5], 0.0) + d.cost
        return out

    def _looked(self, o: int) -> float:
        """Seconds since the middle of ``o``'s base was in sight."""
        return self.time - self.foe_look.get(o, -1e9)

    def _walked(self, x: float, y: float) -> bool:
        """Is most of the ground round the middle (x, y) of a base explored?  (One look at the
        middle shows too little of it to call it small.)"""
        m = self.world.map
        exp = self.world.players[self.pid].explored
        n = k = 0
        for a in range(16):
            tx = int(x / TILE + math.cos(a * math.pi / 8) * WALKED_TILES)
            ty = int(y / TILE + math.sin(a * math.pi / 8) * WALKED_TILES)
            if 0 <= tx < m.width and 0 <= ty < m.height:
                n += 1
                k += bool(exp[ty * m.width + tx])
        return k >= 0.7 * n or not self.world.fog_of_war

    def _recon_foe(self) -> Optional[Tuple[float, float]]:
        """Three or more players: the base that was not in sight for the longest time (is it still
        worth fearing, or a beaten one?)."""
        foes = self._enemy_pids()
        if self.prof["finish_share"] <= 0 or len(foes) < 2:
            return None
        core = self._foe_cores(foes)
        o = max(core, key=lambda o: (self._looked(o), -o), default=None)
        return core[o] if o is not None and self._looked(o) >= RECON_FOE_S else None

    def _judge_foes(self, foes) -> None:
        """Beaten: the base was in sight lately and what is known of it is only a small share of
        what this side has."""
        w = self.world
        worth = self._foe_worth()
        own = sum(b.defn.cost for b in w.buildings_of(self.pid) if b.complete) + \
            sum(u.defn.cost for u in w.units_of(self.pid) if u.alive and u.weapons)
        limit = own * self.prof["finish_share"]
        core = self._foe_cores(foes)
        self.beaten = [o for o in foes if self.time >= FINISH_AFTER
                       and self._looked(o) <= FOE_LOOK_TTL and worth.get(o, 0.0) <= limit
                       and self._walked(*core[o])]
        self._choose_prey(foes)
        army = sum(u.defn.cost for u in self._classify_units()[2] if self._is_fighter(u))
        self.edge = self.prey is not None and self.time >= FINISH_AFTER and \
            self._looked(self.prey) <= EDGE_LOOK_TTL and self._walked(*core[self.prey]) and \
            army > self.prof["edge"] * self._foe_worth(fight=True).get(self.prey, 0.0)

    def _choose_prey(self, foes) -> None:
        """Three or more players: the waves go for one enemy after the other, the nearest one or a
        beaten one that is not much further away, and stay with it."""
        if len(self.world.players) <= 2:
            self.prey = foes[0] if foes else None
            return
        spots = {o: p for o, p in self._enemy_spots().items() if o in foes} \
            if self.known_buildings else {}
        if not spots:
            self.prey = None
            return
        bx, by = self._base_centre()
        home = self._ground_comp(bx, by) if self._land_split() and not self._island_mode() else 0
        far = {}
        for o, p in spots.items():
            far[o] = (_dist(bx, by, *p) + PREY_NEAR_TILES * TILE) * (
                PREY_BEATEN if o in self.beaten else 1.0)
            if home and self._ground_comp(*p) not in (0, home):
                far[o] *= 4.0               # (no way there: as in _pick_target)
        best = min(far, key=lambda o: (far[o], o))
        if self.prey in far and self.prey != best:
            # stay: with a wave in the field, with a beaten one, or because it is not long ago
            if self.wave or self.prey in self.beaten or (
                    best not in self.beaten and self.time - self.prey_t < PREY_HOLD):
                return
        if self.prey != best:
            self.prey, self.prey_t = best, self.time

    def _goal_of(self, goal, pid: Optional[int]) -> bool:
        """Is target ``goal`` a building of player ``pid`` (or only a place to search)?"""
        v = self.known_buildings.get(goal[2]) if goal[2] is not None else None
        return goal[2] is None or v is not None and self._kb_owner(goal[2], v) == pid

    def _finishing(self) -> bool:
        """Do the waves go for a beaten enemy?"""
        return self.prey is not None and self.prey in self.beaten

    def _full_army(self, home) -> bool:
        """Does the biggest wave stand at home?"""
        return sum(1 for u in home if self._is_fighter(u)) >= self.prof["wave_max"]

    def _shorten_pause(self, home) -> None:
        """No long rest between two waves against a beaten or clearly weaker enemy, or while the
        army at home is full anyway (it would only stand there)."""
        pause = self.prof["full_pause"]
        if pause <= 0 or self.wave_no == 0:
            return              # (the first wave has its own time)
        if self._finishing():
            pause = FINISH_PAUSE
        elif not (self.edge or self._full_army(home)):
            return
        self.next_attack_t = min(self.next_attack_t, self.time + pause)

    def _mop_up(self, units, cx: float, cy: float) -> bool:
        """A beaten enemy: also a small rest of a wave goes on, unless what is left can hold it."""
        t = self.wave_target
        if not self._finishing() or t is None or t[2] is None or not any(
                self._breaker(u) for u in units):
            return False                # (nothing left to shoot at: _manage_hunt looks for it)
        if self._danger_at(t[0], t[1]) > sum(siege_power(u) for u in units):
            return False
        foe = sum(field_power(e) for e in self.world.visible_enemies(
            self.pid, cx, cy, OUTMATCHED_TILES * TILE) if e.kind == "unit" and e.weapons)
        return foe <= sum(field_power(u) for u in units)

    def _vanished(self, o: int) -> bool:
        """An enemy still in the game whose base was found, but nothing of it is known any more."""
        return o in self.foe_look and not any(
            self._kb_owner(bid, v) == o for bid, v in self.known_buildings.items())

    def _hunt_squad(self, units, keep: int) -> list:
        """Fast fighters out of ``units`` for the hunt (``keep`` others must be left); one can shoot
        at aircraft, one at buildings."""
        n = self.prof["hunt_squad"]
        island = self._island_mode()        # (only aircraft get everywhere there)
        cands = sorted((u for u in units if self._is_fighter(u) and not self._is_lobber(u)
                        and not self._is_sniper(u) and not self._is_mutant(u)
                        and not self._home_gun(u) and (u.is_air or not island)
                        and u.hp >= 0.6 * u.max_hp), key=lambda u: (-u.defn.speed, u.id))
        if len(cands) < n + keep:
            return []
        squad = cands[:n]
        for i, ok in ((-2, lambda u: any(wp.targets_air and not wp.designated_only and not
                                         wp.own_stock for wp in u.weapons)),
                      (-1, self._breaker)):
            if not any(ok(u) for u in squad):
                more = next((u for u in cands[n:] if ok(u) and u not in squad), None)
                if more is None:
                    return []
                squad[i] = more
        return squad

    def _manage_hunt(self, home, threatened: bool) -> list:
        """An enemy without a known building is still in the game: a small squad looks through the
        map for what is left of it, its start and the oil fields preferred.  Returns ``home`` without
        the squad."""
        w = self.world
        if self.prof["hunt_squad"] <= 0 or (self.hunt is None and self.time < FINISH_AFTER):
            return home
        job = self.hunt
        foes = self._enemy_pids()
        if job is None:
            if threatened:
                return home
            gone = [o for o in foes if self._vanished(o)
                    and self.time >= self.hunt_rest.get(o, (0.0,))[0]]
            if not gone:
                return home
            t = self.wave_target
            wave = self._wave_units() if t is not None and t[2] is None \
                and not self._island_mode() else []     # (it only searches, too)
            squad = self._hunt_squad(home + wave, self.prof["keep_home"])
            if not squad:
                return home
            left = {u.id for u in squad}
            n = len(self.wave)
            self.wave = [i for i in self.wave if i not in left]
            self.wave_size0 -= n - len(self.wave)
            sx, sy = self.staging
            starts = w.map.start_positions
            foe = min(gone, key=lambda o: (_dist(sx, sy, starts[o][0] * TILE,
                                                 starts[o][1] * TILE), o))
            job = self.hunt = {"foe": foe, "units": [u.id for u in squad], "x": None, "y": None,
                               "t": self.time, "i": -1, "seen": [], "met": False}
            self.hunts += 1
        units = [u for u in (w.get(i) for i in job["units"]) if u is not None and u.alive]
        foe = job["foe"]
        if units and foe in foes:
            if self._drive_hunt(job, units):
                job["units"] = [u.id for u in units]
                gone = set(job["units"])
                return [u for u in home if u.id not in gone]
        self.hunt = None
        if foe in foes:
            # (nothing found, or nobody came back: the next squad would fare the same soon)
            n = self.hunt_rest.get(foe, (0.0, 0))[1]
            n = 0 if job["met"] and units else n + 1
            self.hunt_rest[foe] = [
                self.time + HUNT_RETRY * HUNT_VAIN ** min(max(0, n - 1), 2), n]
        else:
            self.hunt_rest.pop(foe, None)
        if units:
            self._move([u.id for u in units], *self.staging)
        return home

    def _drive_hunt(self, job: dict, units) -> bool:
        """Lead the squad; False: it is over (too well defended, or nothing it can shoot at)."""
        w = self.world
        foe = job["foe"]
        cx = sum(u.x for u in units) / len(units)
        cy = sum(u.y for u in units) / len(units)
        seen = [e for e in w.visible_enemies(self.pid) if e.owner == foe
                and not (e.kind == "building" and e.defn.wall)]
        known = [(e.x, e.y) for e in seen] + [
            (v[1], v[2]) for bid, v in self.known_buildings.items()
            if self._kb_owner(bid, v) == foe] + [
            (v[2], v[3]) for v in self.seen_units.values()      # (where it was a moment ago)
            if len(v) > 5 and v[5] == foe and v[2] is not None]
        air = all(u.is_air for u in units)
        known = [p for p in known if air or self._reach_ok(cx, cy, *p)]
        power = sum(siege_power(u) for u in units)
        job["met"] = job.get("met", False) or bool(seen)
        if known:
            x, y = min(known, key=lambda p: _dist(p[0], p[1], cx, cy))
            if self._danger_at(x, y) > power or seen and \
                    not any(u.can_attack(e) for u in units for e in seen):
                return False
            turn = job["x"] is not None         # (they are on the way to a square)
            for u in units:
                t = self._best_target(u, seen)
                if t is not None:
                    if u.order != "attack" or u.target_id != t.id:
                        self._attack([u.id], t.id)
                elif turn or not u.moving or u.order == "idle":
                    self._move([u.id], *((x, y) if air else self._snap(x, y)))
            job["x"] = None
            return True
        cells = self._hunt_cells()
        done = set(job["seen"])
        for i, (x, y, _f) in enumerate(cells):
            if i not in done and self._tile_visible(int(x // TILE), int(y // TILE)):
                done.add(i)
        if job["x"] is not None and (self.time - job["t"] > HUNT_CELL_S or all(
                not u.moving and u.order == "idle" for u in units)):
            done.add(job["i"])              # (no closer look possible)
        if job["x"] is None or job["i"] in done:
            sx, sy = self.world.map.start_positions[foe]
            left = [(_dist(x, y, cx, cy) + 0.5 * _dist(x, y, sx * TILE, sy * TILE)
                     - (HUNT_FIELD_TILES * TILE if f else 0.0), i)
                    for i, (x, y, f) in enumerate(cells)
                    if i not in done and (air or self._reach_ok(cx, cy, x, y))
                    and self._danger_at(x, y) <= power]     # (not into another enemy's guns)
            if not left:
                return False
            job["i"] = min(left)[1]
            x, y, _f = cells[job["i"]]
            job["x"], job["y"] = (x, y) if air else self._unburnt(*self._snap(x, y))
            job["t"] = self.time
            w.cmd_attack_move(self._free_ids([u.id for u in units]), job["x"], job["y"])
        job["seen"] = sorted(done)
        return True

    def _hunt_cells(self) -> list:
        """The map in squares: (centre x, y, holds an oil field)."""
        m = self.world.map
        nx, ny = -(-m.width // HUNT_CELL), -(-m.height // HUNT_CELL)
        fields = {(f.cy // HUNT_CELL) * nx + f.cx // HUNT_CELL: f for f in m.land_fields()}
        out = []
        for i in range(nx * ny):
            f = fields.get(i)
            tx = f.cx if f is not None else min(i % nx * HUNT_CELL + HUNT_CELL // 2, m.width - 1)
            ty = f.cy if f is not None else min(i // nx * HUNT_CELL + HUNT_CELL // 2, m.height - 1)
            out.append(((tx + 0.5) * TILE, (ty + 0.5) * TILE, f is not None))
        return out

    # -- wave routes -------------------------------------------------------
    def _plan_route(self, units, tx: float, ty: float) -> None:
        """A* ground route from the wave to (tx, ty); legs follow it.

        A straight-line leg can point at the far side of a ridge whose detour
        starts in the opposite direction; following the real route means a
        leg never asks the wave to move away from its target.

        A wave that does not attack ``"direct"`` (section 24) routes around
        known defences (:meth:`_route_costs`) and, as a flank / rear wave,
        through its waypoint first.
        """
        self.wave_route = None
        self.wave_route_i = 0
        self._route_rem = []
        self._replan_t = self.time
        pf = self._pf()
        ground = [u for u in units if not u.is_air]
        if pf is None or not ground:
            return              # air units fly straight
        gx = sum(u.x for u in ground) / len(ground)
        gy = sum(u.y for u in ground) / len(ground)
        lead = min(ground, key=lambda u: _dist(u.x, u.y, gx, gy))
        sx, sy = int(lead.x // TILE), int(lead.y // TILE)
        gtx, gty = int(tx // TILE), int(ty // TILE)
        if self.wave_mode == "direct":
            tiles = pf.find_tiles(sx, sy, gtx, gty)
            if len(tiles) < 2:
                if self._water_rules():
                    self._route_fail_t = self.time     # (no re-plan every think)
                return
            self.wave_route = [(int(a), int(b)) for a, b in tiles]
            self._compute_route_rem()
            return
        costs = self._route_costs(tx, ty)
        straight = _octile(sx, sy, gtx, gty)
        tiles: List[Tuple[int, int]] = []
        if self.wave_wp is not None and \
                _dist(lead.x, lead.y, self.wave_wp[0], self.wave_wp[1]) > FLANK_PASS_TILES * TILE:
            wtx, wty = int(self.wave_wp[0] // TILE), int(self.wave_wp[1] // TILE)
            # the way to the waypoint goes round the target, not past it
            a = self._find_route(sx, sy, wtx, wty, self._route_costs(tx, ty, keep_off=True))
            if len(a) >= 2:
                b = self._find_route(a[-1][0], a[-1][1], gtx, gty, costs)
                tiles = list(a) + list(b[1:])
                if _path_len(tiles) > FLANK_MAX_STRETCH * straight + 10:
                    tiles = []              # too far round: plain avoid route
                else:
                    self.wave_wp_i = len(a) - 1
        if not tiles:
            self.wave_wp = None
            self.wave_wp_i = -1
            tiles = self._find_route(sx, sy, gtx, gty, costs)
        if len(tiles) < 2:
            self.wave_wp = None
            self.wave_wp_i = -1
            if self._water_rules():
                self._route_fail_t = self.time
            return
        self.wave_route = [(int(a), int(b)) for a, b in tiles]
        self._compute_route_rem()
        if costs is not None and not self._detour_counted and \
                self._route_rem[0] > 1.15 * straight:
            self._detour_counted = True
            self.route_detours += 1
        if self.wave_replans < ROUTE_RESET_MAX:
            # a (longer) detour must not look like a stall to the watchdog
            self.wave_best = 1e9
            self.wave_replans += 1
        if self.wave_mode not in ("flank", "rear"):
            self.wave_side = self._route_sector(self.wave_route, tx, ty)

    def _find_route(self, sx: int, sy: int, gx: int, gy: int, costs) -> List[Tuple[int, int]]:
        """A* tile route with the cost overlay ``costs`` (None: plain); a
        search that hits :data:`ROUTE_MAX_EXP` falls back to a plain one."""
        pf = self._pf()
        if costs is None:
            return pf.find_tiles(sx, sy, gx, gy)
        t = pf.find_tiles(sx, sy, gx, gy, max_expansions=ROUTE_MAX_EXP, extra=costs)
        if pf.last_expansions >= ROUTE_MAX_EXP or len(t) < 2:
            return pf.find_tiles(sx, sy, gx, gy)
        return t

    def _covers(self, v, val, tx: float, ty: float) -> bool:
        """Does known defence ``v`` (DEFENSE_VALUE entry ``val``) cover (tx, ty)?
        (high ground included, section 45)"""
        if self._has_levels():
            return _dist(tx, ty, v[1], v[2]) <= (
                val[1] * self._elev(v[1], v[2], tx, ty) + 1) * TILE
        return _dist(tx, ty, v[1], v[2]) <= (val[1] + 1) * TILE

    def _route_radius(self, role: str, val, faction: Optional[str] = None) -> float:
        """Radius (tiles) a route keeps off a known defence of ``role``: its
        real weapon range with every range upgrade the enemy could have (the
        AI cannot see research), at least the ``DEFENSE_VALUE`` radius, plus
        ``route_margin``.  ``faction``: the defence owner's (default: the
        other faction, as in a duel)."""
        foe = faction if faction in data.FACTIONS else data.other_faction(self.faction)
        key = (foe, role)
        r = _ROUTE_RANGE.get(key)
        if r is None:
            r = 0.0
            try:
                bd = data.building_def(foe, role)
                rng = max((data.WEAPONS[wid].range for wid in bd.weapons), default=0.0)
                mult = 1.0
                for (fid, _uid), up in data.UPGRADES.items():
                    if fid == foe and up.available and role in up.roles:
                        mult *= up.range_mult
                r = rng * mult
            except KeyError:
                pass
            _ROUTE_RANGE[key] = r
        return max(val[1], r) + self.prof["route_margin"]

    def _route_costs(self, tx: float, ty: float, keep_off: bool = False) -> Optional[list]:
        """A private A* cost overlay (``list(pf.extra)`` plus danger) for a
        route to (tx, ty) px, or None when there is nothing to avoid.

        Sources: discs around known defences (``DEFENSE_VALUE`` x
        ``route_danger``, radius :meth:`_route_radius`; those that cover the
        target at :data:`ROUTE_TARGET_WEIGHT`), recently seen enemy armies
        (``route_units``) and the corridor of a failed wave (hard).
        ``keep_off`` adds a disc of :data:`FLANK_KEEP_OFF_TILES` around the
        target itself (the way to a flank / rear waypoint goes round it).
        Built fresh for each plan: never written to ``pf.extra``, never cached.
        """
        p = self.prof
        pf = self._pf()
        if p["route_danger"] <= 0 or pf is None:
            return None
        W, H, pw = pf.width, pf.height, pf.pw
        add: Dict[int, float] = {}

        def disc(ccx: float, ccy: float, R: float, c0: float) -> None:
            if R <= 0 or c0 <= 0:
                return
            x0, x1 = max(0, int(ccx - R)), min(W - 1, int(ccx + R) + 1)
            y0, y1 = max(0, int(ccy - R)), min(H - 1, int(ccy + R) + 1)
            for y in range(y0, y1 + 1):
                dy = y + 0.5 - ccy
                row = (y + 1) * pw + 1
                for x in range(x0, x1 + 1):
                    d = math.hypot(x + 0.5 - ccx, dy)
                    if d <= R:
                        i = row + x
                        add[i] = add.get(i, 0.0) + c0 * (1.0 - 0.5 * d / R)

        for bid, v in self.known_buildings.items():
            val = DEFENSE_VALUE.get(v[0])
            if not val:
                continue
            c0 = min(ROUTE_TILE_MAX, val[0] * p["route_danger"])
            if self._covers(v, val, tx, ty):
                c0 *= ROUTE_TARGET_WEIGHT     # the wave must enter the target's cover
            R = self._route_radius(v[0], val, self._kb_faction(bid, v))
            if self._has_levels():
                # a defence on a plateau reaches further down (section 45;
                # the worst case, against level 0)
                R *= self._elev_top(v[1], v[2])
            disc(v[3] + v[5] / 2.0, v[4] + v[6] / 2.0, R, c0)
        if keep_off:
            disc(tx / TILE, ty / TILE, FLANK_KEEP_OFF_TILES, ROUTE_TILE_MAX)
        if p["route_units"]:
            now = self.time
            foe = data.other_faction(self.faction)
            cells: Dict[Tuple[int, int], list] = {}
            for v in self.seen_units.values():
                if len(v) < 4 or v[2] is None or now - v[1] > ROUTE_UNIT_TTL:
                    continue
                try:
                    # the recorded faction (section 26); old entries: the other one
                    ud = data.unit_def(v[4] if len(v) > 4 and v[4] in data.FACTIONS else foe,
                                       v[0])
                except KeyError:
                    continue
                if not ud.weapons or ud.flying or ud.can_build or ud.can_harvest:
                    continue
                key = (int(v[2] // TILE) // 8, int(v[3] // TILE) // 8)
                c = cells.get(key)
                if c is None:
                    cells[key] = [1, v[2], v[3]]
                else:
                    c[0] += 1
                    c[1] += v[2]
                    c[2] += v[3]
            for key in sorted(cells):
                n, sxp, syp = cells[key]
                if n >= ROUTE_UNIT_MIN:
                    disc(sxp / n / TILE, syp / n / TILE, ROUTE_UNIT_RADIUS, ROUTE_UNIT_COST)
        if self.bad_route_cells and self.time < self.bad_route_until:
            cw = (W + 3) // 4
            for c in self.bad_route_cells:
                cy, cx = divmod(int(c), cw)
                for y in range(cy * 4, min(H, cy * 4 + 4)):
                    row = (y + 1) * pw + 1
                    for x in range(cx * 4, min(W, cx * 4 + 4)):
                        i = row + x
                        add[i] = add.get(i, 0.0) + ROUTE_BAND_COST
        if not add:
            return None
        ov = list(pf.extra)
        for i, a in add.items():
            ov[i] += min(ROUTE_COST_CAP, a)
        return ov

    def _route_sector(self, route, tx: float, ty: float) -> int:
        """Approach sector (0..7, 45 degrees each, seen from the target at
        (tx, ty) px) of a route: where it is a dozen tiles before its end."""
        if not route:
            return -1
        rx, ry = route[max(0, len(route) - 13)]
        a = math.atan2((ry + 0.5) * TILE - ty, (rx + 0.5) * TILE - tx)
        return int(round(a / (math.pi / 4))) % 8

    def _leg_crosses_danger(self, cx: float, cy: float, lx: float, ly: float,
                            tx: float, ty: float) -> bool:
        """Does the leg (cx, cy) -> (lx, ly) cut through the disc of a known
        defence that does not cover the target (tx, ty)?"""
        for bid, v in self.known_buildings.items():
            val = DEFENSE_VALUE.get(v[0])
            if val and not self._covers(v, val, tx, ty) and \
                    _seg_dist(v[1], v[2], cx, cy, lx, ly) < \
                    self._route_radius(v[0], val, self._kb_faction(bid, v)) * TILE:
                return True
        return False

    # -- approach modes (section 24) -----------------------------------------
    def _pick_wave_mode(self, units) -> str:
        """How a new wave approaches its target: "direct" (easy, air waves),
        "avoid" (around known defences), "flank" or "rear" (via a waypoint).
        At most two rng draws, only on normal / hard from the second wave on."""
        p = self.prof
        if p["route_danger"] <= 0 and p["flank_chance"] <= 0:
            return "direct"
        if not units or all(u.is_air for u in units) or self.wave_target is None:
            return "direct"
        now = self.time
        self.bad_sectors = [e for e in self.bad_sectors if e[1] > now]
        tgt = self.wave_target
        if tgt[2] is None or self.wave_no <= 1 or self.staging is None or \
                _dist(self.staging[0], self.staging[1], tgt[0], tgt[1]) < FLANK_MIN_TILES * TILE:
            return "avoid"
        force = self.flank_next
        self.flank_next = False
        if force or self.rng.random() < p["flank_chance"]:
            if p["rear_share"] > 0 and self.rng.random() < p["rear_share"]:
                return "rear"
            return "flank"
        return "avoid"

    def _apply_wave_mode(self, mode: str) -> str:
        """Set the wave's approach ``mode`` (and the flank / rear waypoint);
        returns the mode in effect ("avoid" when no waypoint was found)."""
        self.wave_mode = mode if mode in WAVE_MODES else "direct"
        self.wave_wp = None
        self.wave_wp_i = -1
        self.wave_wp_t = 0.0
        self.wave_side = -1
        if self.wave_mode in ("flank", "rear"):
            ap = None
            if self.wave_target is not None:
                ap = self._approach_point(self.wave_target[0], self.wave_target[1],
                                          self.wave_mode)
            if ap is None and self.wave_mode == "rear" and self.wave_target is not None:
                # no room behind the target (map edge, terrain): try a flank
                self.wave_mode = "flank"
                ap = self._approach_point(self.wave_target[0], self.wave_target[1], "flank")
            if ap is None:
                self.wave_mode = "avoid"
            else:
                self.wave_wp = [ap[0], ap[1]]
                self.wave_side = ap[2]
        return self.wave_mode

    def _approach_point(self, tx: float, ty: float,
                        mode: str) -> Optional[Tuple[float, float, int]]:
        """Waypoint (x, y px, sector) beside ("flank") or behind ("rear") the
        target at (tx, ty), seen from the staging point: the best of 8
        sectors by known defence along the way, angle band, failed sides
        (``bad_sectors``) and a little noise.  None if no sector is usable."""
        pf = self._pf()
        if pf is None or self.staging is None:
            return None
        sx, sy = self.staging
        a0 = math.atan2(sy - ty, sx - tx)
        D = _dist(sx, sy, tx, ty) / TILE
        if mode == "rear":
            R, band = min(14.0, max(10.0, 0.3 * D)), REAR_BAND
        else:
            R, band = min(20.0, max(12.0, 0.45 * D)), FLANK_BAND
        comp = pf.component(int(sx // TILE), int(sy // TILE))
        own = set()
        for bid, v in self.known_buildings.items():
            val = DEFENSE_VALUE.get(v[0])
            if val and self._covers(v, val, tx, ty):
                own.add(bid)
        now = self.time
        bad = [e[0] for e in self.bad_sectors if e[1] > now]
        noise = self.prof["flank_noise"]
        W, H = pf.width, pf.height
        best, bests = None, 1e18
        for k in range(8):
            a = k * math.pi / 4
            cx = min(max(int(round(tx / TILE + R * math.cos(a))), 4), W - 5)
            cy = min(max(int(round(ty / TILE + R * math.sin(a))), 4), H - 5)
            pt = pf.nearest_passable(cx, cy, comp=comp, max_radius=4)
            if pt is None:
                continue
            wx, wy = (pt[0] + 0.5) * TILE, (pt[1] + 0.5) * TILE
            if _dist(wx, wy, tx, ty) < 6 * TILE:
                continue            # squeezed against the map edge
            # the angle and sector of the point actually used (edge clamping
            # and snapping can turn it away from the nominal direction)
            ap = math.atan2(wy - ty, wx - tx)
            ks = int(round(ap / (math.pi / 4))) % 8
            dev = abs((ap - a0 + math.pi) % (2 * math.pi) - math.pi) * 180.0 / math.pi
            if dev < band[0] - FLANK_BAND_SLACK or dev > band[1] + FLANK_BAND_SLACK:
                continue            # not a flank / the rear any more
            pen = FLANK_ANGLE_PEN * (max(0.0, band[0] - dev) + max(0.0, dev - band[1])) / 15.0
            danger = self._danger_at(wx, wy, skip=own)
            for t in (0.25, 0.5, 0.75):
                danger += self._danger_at(wx + (tx - wx) * t, wy + (ty - wy) * t, skip=own)
            mem = 0.0
            for b in bad:
                if b == ks:
                    mem += 250.0
                elif (b - ks) % 8 in (1, 7):
                    mem += 100.0
            score = danger + pen + mem + self.rng.uniform(0.0, noise)
            if score < bests:
                best, bests = (wx, wy, ks), score
        if best is not None and bad and best[2] not in bad:
            self.approach_switches += 1
        return best

    def _note_approach(self, failed: bool) -> None:
        """Remember how the wave's approach went (normal / hard): a failed
        side is avoided for ``approach_memory`` s (hard: up to
        :data:`MAX_BAD_SECTORS` sides and the corridor the wave took)."""
        mem = self.prof["approach_memory"]
        if mem <= 0 or self.wave_side < 0 or self.wave_mode == "direct":
            return
        side = self.wave_side
        now = self.time
        if failed:
            if self.difficulty != "hard":
                self.bad_sectors = [[side, now + mem]]
            else:
                self.bad_sectors = [e for e in self.bad_sectors if e[0] != side]
                self.bad_sectors.append([side, now + mem])
                self.bad_sectors = self.bad_sectors[-MAX_BAD_SECTORS:]
                if self.wave_mode == "avoid":
                    self.flank_next = True    # do not repeat a plain approach
                pf = self._pf()
                cells: List[int] = []
                if pf is not None and self.wave_route:
                    cw = (pf.width + 3) // 4
                    seen = set()
                    # only the stretch the wave failed on, not its way from home
                    i0 = max(0, min(self.wave_route_i, len(self.wave_route) - 1) - ROUTE_BAND_BACK)
                    for x, y in self.wave_route[i0:-ROUTE_BAND_SKIP]:
                        c = (y // 4) * cw + x // 4
                        if c not in seen:
                            seen.add(c)
                            cells.append(c)
                            if len(cells) >= MAX_BAD_CELLS:
                                break
                self.bad_route_cells = cells
                self.bad_route_until = now + mem
            self.failed_approaches += 1
        else:
            self.bad_sectors = [e for e in self.bad_sectors if e[0] != side]
            self.bad_route_cells = []

    def _sneaking(self, cx: Optional[float] = None, cy: Optional[float] = None) -> bool:
        """A hard flank / rear wave still far from its target slips past side
        fights and sieges (section 24): more than :data:`SNEAK_HOLD_TILES`
        path tiles from it and, with the wave centre (cx, cy) given, as many
        straight tiles (a route to the rear point can pass the target)."""
        if not self.prof["sneak_conduct"] or self.wave_mode not in ("flank", "rear"):
            return False
        r, rem = self.wave_route, self._route_rem
        if not r or not rem:
            return False
        tgt = self.wave_target
        if cx is not None and tgt is not None and \
                _dist(cx, cy, tgt[0], tgt[1]) <= SNEAK_HOLD_TILES * TILE:
            return False
        return rem[min(self.wave_route_i, len(rem) - 1)] > SNEAK_HOLD_TILES

    def _approach_tested(self, cx: Optional[float] = None,
                         cy: Optional[float] = None) -> bool:
        """Did the wave fail near its target, i.e. on the approach it chose?
        Within :data:`APPROACH_BLAME_TILES` path tiles of it, or straight from
        the wave centre (cx, cy) - or, without one, from the route tile it
        had reached.  A wave beaten in mid-field says nothing about the side."""
        tgt = self.wave_target
        if tgt is None:
            return False
        lim = APPROACH_BLAME_TILES
        r, rem = self.wave_route, self._route_rem
        i = min(self.wave_route_i, len(rem) - 1) if r and rem else -1
        if i >= 0 and rem[i] <= lim:
            return True
        if cx is None and i >= 0:
            cx, cy = (r[i][0] + 0.5) * TILE, (r[i][1] + 0.5) * TILE
        return cx is not None and _dist(cx, cy, tgt[0], tgt[1]) <= lim * TILE

    def _wave_failed(self, cx: Optional[float] = None, cy: Optional[float] = None) -> None:
        """A wave of at least 4 units failed (recalled, wiped out, emptied by
        retreats, stalled): its approach is blamed if it was tested."""
        if self.wave_size0 >= 4 and self._approach_tested(cx, cy):
            self._note_approach(True)

    def _compute_route_rem(self) -> None:
        r = self.wave_route or []
        rem = [0.0] * len(r)
        for k in range(len(r) - 2, -1, -1):
            rem[k] = rem[k + 1] + math.hypot(r[k + 1][0] - r[k][0], r[k + 1][1] - r[k][1])
        self._route_rem = rem

    def _route_progress(self, cx: float, cy: float) -> Tuple[int, float]:
        """(route index the wave has reached, distance of the wave from it, px).

        Only a window ahead of the last index is searched and the index never
        moves backwards, so legs always advance along the route.
        """
        r = self.wave_route
        i0 = min(self.wave_route_i, len(r) - 1)
        best_i, best_d = i0, 1e18
        for k in range(max(0, i0 - 6), min(len(r), i0 + 48)):
            d = _dist((r[k][0] + 0.5) * TILE, (r[k][1] + 0.5) * TILE, cx, cy)
            if d < best_d - 1e-6:
                best_i, best_d = k, d
        return max(i0, best_i), best_d

    def _route_leg(self, i: int, tiles: float = WAVE_LEG_TILES,
                   stop: Optional[int] = None) -> Tuple[float, float]:
        """World point about ``tiles`` of path distance past ``i`` (not past
        route index ``stop``)."""
        r = self.wave_route
        rem = self._route_rem
        j = i
        end = len(r) - 1 if stop is None else min(len(r) - 1, max(i, stop))
        while j < end and rem[i] - rem[j] < tiles:
            j += 1
        return ((r[j][0] + 0.5) * TILE, (r[j][1] + 0.5) * TILE)

    def _outmatched(self, units, cx: float, cy: float) -> bool:
        """Does the wave meet a clearly stronger enemy army in the open field
        (visible to us; not at the enemy base, which is a siege's business)?"""
        if self.staging is None or _dist(cx, cy, self.staging[0], self.staging[1]) < \
                OUTMATCHED_HOME_TILES * TILE:
            return False
        r = OUTMATCHED_BASE_TILES * TILE
        if any(abs(v[1] - cx) < r and abs(v[2] - cy) < r for v in self.known_buildings.values()):
            return False
        foe = 0.0
        for e in self.world.visible_enemies(self.pid, cx, cy, OUTMATCHED_TILES * TILE):
            if e.kind == "unit" and e.weapons and not e.immobile:
                foe += field_power(e)
        return foe > OUTMATCHED_RATIO * sum(field_power(u) for u in units)

    def _drive_wave(self) -> None:
        """Lead the attack wave (an airlift first, section 47)."""
        if self.airlift is not None and self._drive_airlift():
            return
        self._drive_wave_body()

    def _drive_wave_body(self) -> None:
        w = self.world
        units = self._wave_units()
        if not units:
            self._wave_failed()                    # wiped out on the way
            self.wave = []
            return
        n = len(units)
        cx = sum(u.x for u in units) / n
        cy = sum(u.y for u in units) / n
        # recall a beaten wave, or one that meets a much stronger army in
        # the field (it fights it at home, under the towers)
        last = self._last_stand()       # (nobody goes home, no defence is too strong)
        if self.prof["wave_retreat"] > 0 and self.wave_size0 >= 4 and not last and (
                (n < self.wave_size0 * self.prof["wave_retreat"] and not self._mop_up(units, cx, cy))
                or self._outmatched(units, cx, cy)):
            sx, sy = self.staging
            if self._island_mode():
                back = self._send_home(units)      # (section 47: not across the water)
            else:
                back = units
                self._move([u.id for u in units], sx, sy)
            self.retreating.extend(u.id for u in back)
            self._wave_failed(cx, cy)
            self.wave = []
            self.airlift = None
            self._end_siege()
            return
        # a siege in progress (fortified trucks shelling a defence); a wave
        # that can siege does so with every defence it comes close to
        if self.siege is not None and self._drive_siege(units):
            return
        # (a hard flank / rear wave sneaks past defences on its way)
        sneak = self._sneaking(cx, cy)
        if self.siege is None and not sneak and \
                self._start_siege(units, cx, cy, SIEGE_NEAR_TILES * TILE):
            return
        # fight whatever is visible around the wave
        spread = max(_dist(u.x, u.y, cx, cy) for u in units)
        radius = 9 * TILE + min(spread, 8 * TILE)
        enemies = set(self._enemy_pids())
        # only what the wave can actually shoot at (helicopters cannot hit
        # aircraft: two heli waves must not freeze facing each other)
        hits_air = any(wp.targets_air and not wp.designated_only
                       for u in units for wp in u.weapons)
        hits_ground = any(wp.targets_ground and not wp.designated_only
                          for u in units for wp in u.weapons)
        near = [e for e in w.entities_in_radius(cx, cy, radius)
                if e.owner in enemies and e.alive and (hits_air if e.is_air else hits_ground)
                and w.is_visible_to(e, self.pid)]
        if near and sneak:
            # sneaking: only fight armed units up close or that hit the wave
            # (``last_attacker``: our own units know who shot them)
            hit_by = {u.last_attacker for u in units}
            reach = SNEAK_CONTACT_TILES * TILE
            near = [e for e in near if e.kind == "unit" and e.weapons and (
                e.id in hit_by
                or any(_dist(e.x, e.y, u.x, u.y) < reach for u in units))]
        elif near and self.wave_mode != "direct" and self.wave_target is not None:
            near = self._pass_side_defences(units, near)
        if near and self.difficulty != "easy" and not sneak and not last:
            # don't bleed against defenses the wave cannot crack: fight what
            # is outside them (or shooting at us up close), else re-target
            power = sum(siege_power(u) for u in units)
            ok = []
            for e in near:
                dz = self._danger_at(e.x, e.y)
                if dz <= power or (e.kind == "unit" and e.weapons and any(
                        _dist(e.x, e.y, u.x, u.y) < 5 * TILE for u in units)):
                    ok.append(e)
            if not ok:
                if self._start_siege(units, cx, cy):
                    return
                if self.wave_target is not None and \
                        self._danger_at(self.wave_target[0], self.wave_target[1]) > power:
                    self._choose_wave_target()
                    if not self.wave:
                        return
                near = []
            else:
                near = ok
        if last and not any(e.weapons for e in near) and self._charge(units, cx, cy):
            return
        if near:
            self.wave_prog_t = self.time        # fighting is progress
            self._wave_fight(units, near, cx, cy)
            return
        # no contact: advance toward the target in legs, keeping the group together
        if self.wave_target is None or self._target_gone():
            self._choose_wave_target()
        if self.wave_target is None:
            return
        tx, ty = self.wave_target[0], self.wave_target[1]
        if self._island_mode() and not self._ground_reachable(units, tx, ty):
            # section 47: never walk to the shore - fly, or call it off
            if self.airlift is None and self._start_lift(units):
                return
            self._end_wave(units, self.prof["attack_interval"] * 0.5)
            return
        if (self.wave_route is None or not self._route_rem) and not (
                self._route_fail_t > -1e9 and self._water_rules()
                and self.time - self._route_fail_t < ROUTE_FAIL_PAUSE):
            self._plan_route(units, tx, ty)
        rem = _dist(cx, cy, tx, ty) / TILE      # tiles left (straight, air waves)
        i = 0
        if self.wave_route:
            i, off = self._route_progress(cx, cy)
            if off > WAVE_OFF_ROUTE_TILES * TILE and self.time - self._replan_t > 8.0:
                # pushed off the route (a fight, a detour): plan again from here
                self._plan_route(units, tx, ty)
                if self.wave_route:
                    i, off = self._route_progress(cx, cy)
            if self.wave_route:
                self.wave_route_i = i
                rem = self._route_rem[i] + off / TILE
                if self.wave_wp is not None and self.wave_wp_i >= 0 and \
                        i >= self.wave_wp_i - 2 and self._at_waypoint(units):
                    return              # hard: regrouping at the flank point
        route_end = False
        if self.wave_route and self._route_rem[i] < 2.0:
            r = self.wave_route
            ex, ey = (r[-1][0] + 0.5) * TILE, (r[-1][1] + 0.5) * TILE
            route_end = _dist(cx, cy, ex, ey) < 4 * TILE
            if route_end and _dist(ex, ey, tx, ty) > 5 * TILE and \
                    self.time - self._replan_t > 8.0:
                # the route stopped short (search cap): continue from here,
                # unless the target really is out of reach by ground
                self._plan_route(units, tx, ty)
                if self.wave_route and self.wave_route[-1] != r[-1]:
                    return
                self.wave_route, self.wave_route_i = r, i
                self._compute_route_rem()
        if _dist(cx, cy, tx, ty) < 4 * TILE or route_end:
            # arrived (or as close as the ground allows) and nothing to fight here
            eid = self.wave_target[2]
            if eid is None:
                if _dist(tx, ty, *self.enemy_guess) < 2 * TILE:
                    self._advance_guess()         # search on
                self.search_spots = [s for s in self.search_spots
                                     if _dist(s[0], s[1], tx, ty) > 3 * TILE]
            else:
                ent = w.get(eid)
                if ent is not None and self._land_split() and \
                        not self._ground_reachable(units, tx, ty):
                    # cut off by water (a fallen bridge, section 32): the
                    # building still stands - keep it, call the wave off
                    self._end_wave(units, self.prof["attack_interval"] * 0.5)
                    return
                if ent is None or not w.is_visible_to(ent, self.pid):
                    self._forget_building(eid)     # it is gone
                    self._note_approach(False)
                else:
                    # still standing but too well defended: siege it, or back home
                    if self._start_siege(units, cx, cy):
                        return
                    self._end_wave(units, self.prof["attack_interval"] * 0.5)
                    return
            self._reset_wave_nav()
            return
        # progress watchdog: path distance to the target must keep dropping
        if rem < self.wave_best - WAVE_PROGRESS_TILES:
            self.wave_best = rem
            self.wave_prog_t = self.time
        stalled = self.time - self.wave_prog_t
        if self.wave_direct and stalled > WAVE_ABORT_AFTER - WAVE_DIRECT_AFTER:
            # not even the units' own path finding gets closer: call it off so
            # that a fresh wave can launch
            self._wave_failed(cx, cy)
            self._end_wave(units, 30.0)
            return
        if not self.wave_direct and stalled > WAVE_DIRECT_AFTER and \
                self.wave_mode in ("flank", "rear"):
            # a stalled flank / rear wave first drops its waypoint (section 24)
            self.wave_mode = "avoid"
            self.wave_wp = None
            self.wave_wp_i = -1
            self.wave_wp_t = 0.0
            self.wave_route = None
            self._route_rem = []
            self.wave_leg = None
            self.wave_best = 1e9
            self.wave_prog_t = self.time
            self.flank_degrades += 1
            return
        if not self.wave_direct and stalled > WAVE_DIRECT_AFTER:
            self.wave_direct = True
            self.wave_prog_t = self.time
            self.wave_leg = None
        if self.wave_direct:
            gx, gy = (tx, ty) if all(u.is_air for u in units) else self._snap(tx, ty)
            if self.wave_leg != (gx, gy):
                self.wave_leg = (gx, gy)
                self.wave_leg_t = self.time
                self._move([u.id for u in units], gx, gy)
            else:
                idle = [u.id for u in units if u.order == "idle" and not u.moving]
                if idle:
                    self._move(idle, gx, gy)
            return
        leg = self.wave_leg
        arrived = 0
        if leg is not None:
            arrived = sum(1 for u in units if _dist(u.x, u.y, leg[0], leg[1]) < 5 * TILE
                          or (not u.moving and u.order == "idle"))
        if leg is None or arrived >= 0.65 * n or self.time - self.wave_leg_t > 30.0:
            if rem <= WAVE_LEG_TILES * 1.3:
                lx, ly = (tx, ty) if all(u.is_air for u in units) else self._snap(tx, ty)
            elif self.wave_route:
                # the next leg lies along the route: never away from the target
                # (not past a flank point; shorter where it cuts a defence's disc)
                stop = self.wave_wp_i if self.wave_wp_i >= 0 else None
                lx, ly = self._route_leg(self.wave_route_i, stop=stop)
                if self.wave_mode != "direct" and \
                        self._leg_crosses_danger(cx, cy, lx, ly, tx, ty):
                    lx, ly = self._route_leg(self.wave_route_i, ROUTE_SAFE_LEG_TILES, stop)
            else:
                d = _dist(cx, cy, tx, ty)
                step = WAVE_LEG_TILES * TILE
                lx, ly = cx + (tx - cx) / d * step, cy + (ty - cy) / d * step
                if not all(u.is_air for u in units):
                    lx, ly = self._snap(lx, ly)
            self.wave_leg = (lx, ly)
            self.wave_leg_t = self.time
            self._move([u.id for u in units], lx, ly)
        else:
            # stragglers that stopped (lost a fight, blocked) rejoin the leg
            idle = [u.id for u in units if u.order == "idle" and not u.moving
                    and _dist(u.x, u.y, leg[0], leg[1]) > 6 * TILE]
            if idle:
                self._move(idle, leg[0], leg[1])

    def _charge(self, units, cx: float, cy: float) -> bool:
        """Last stand: a known gun near the wave shoots further than the units see (the main
        building does), so everybody runs up to it (aircraft fly straight at it: the ground next
        to it may lie on another island), past what does not shoot.  False: there is none, they
        are there, or it has been going on for too long."""
        if self.time - self.wave_prog_t > WAVE_DIRECT_AFTER:
            return False
        guns = [(_dist(v[1], v[2], cx, cy), bid) for bid, v in self.known_buildings.items()
                if v[0] in DEFENSE_VALUE or v[0] == "main_building"]
        d, bid = min(guns, default=(1e18, None))
        if d > LAST_STAND_CHARGE_TILES * TILE:
            return False
        gx, gy = self.known_buildings[bid][1], self.known_buildings[bid][2]
        busy = False
        for air in (False, True):
            team = [u for u in units if u.is_air == air]
            if not team:
                continue
            x, y = (gx, gy) if air else self._snap(gx, gy)
            far = [u for u in team if _dist(u.x, u.y, x, y) > 3 * TILE]
            go = [u.id for u in far if not u.moving or u.goal is None
                  or _dist(u.goal[0], u.goal[1], x, y) > 3 * TILE]
            if go:
                self._move(go, x, y)
            busy = busy or bool(far)
        self.wave_leg = None
        return busy

    def _pass_side_defences(self, units, near) -> list:
        """``near`` without the defences a routed (not "direct") wave goes
        round: towers that do not cover its target, have not hit it and have
        no wave unit within their reach (weapon range with upgrades)."""
        tx, ty = self.wave_target[0], self.wave_target[1]
        hit_by = {u.last_attacker for u in units}
        out = []
        for e in near:
            val = DEFENSE_VALUE.get(e.role) if e.kind == "building" else None
            if val is not None and e.id not in hit_by and \
                    _dist(tx, ty, e.x, e.y) > (val[1] * self._elev(e.x, e.y, tx, ty) + 1) * TILE:
                reach = (self._route_radius(e.role, val, e.faction)
                         - self.prof["route_margin"]) * TILE
                if self._has_levels():
                    reach *= self._elev_top(e.x, e.y)       # section 45
                if not any(_dist(e.x, e.y, u.x, u.y) < reach for u in units):
                    continue            # off the route: pass it by
            out.append(e)
        return out

    def _at_waypoint(self, units) -> bool:
        """The wave reached its flank / rear waypoint.  A hard wave holds
        there (True) until most of it is in or :data:`FLANK_REGROUP_S` s
        passed; then the waypoint counts as passed and the push begins."""
        if self.prof["flank_regroup"]:
            if self.wave_wp_t <= 0:
                self.wave_wp_t = self.time
            wx, wy = self.wave_wp
            ground = [u for u in units if not u.is_air]
            near_n = sum(1 for u in ground if _dist(u.x, u.y, wx, wy) < 5 * TILE)
            if ground and near_n < FLANK_REGROUP_SHARE * len(ground) and \
                    self.time - self.wave_wp_t < FLANK_REGROUP_S:
                self.wave_prog_t = self.time        # holding is not a stall
                idle = [u.id for u in ground if u.order == "idle" and not u.moving
                        and _dist(u.x, u.y, wx, wy) > 5 * TILE]
                if idle:
                    self._move(idle, wx, wy)
                return True
        self.wave_wp = None                         # passed: push on
        self.wave_wp_i = -1
        self.wave_wp_t = 0.0
        self.wave_leg = None                        # issue the next leg now
        return False

    def _target_gone(self) -> bool:
        tgt = self.wave_target
        if tgt is None:
            return True
        if tgt[2] is not None:
            return tgt[2] not in self.known_buildings
        # a search point / guess: replaced as soon as a real building is known,
        # or once it is in sight (an enemy there would have started a fight)
        if self.known_buildings:
            return True
        return self._tile_visible(int(tgt[0] // TILE), int(tgt[1] // TILE))

    def _wave_fight(self, units, near, cx: float, cy: float) -> None:
        w = self.world
        self._wave_sabotage(units, near)
        hunt = self.prof["crush_hunt"]
        prey = [e for e in near if e.kind == "unit" and e.is_infantry] if hunt else []
        # last stand: first whatever shoots back - harvesters and factories do not run away
        guns = [e for e in near if e.weapons] if self.last_on else []
        medics = []
        alone = self.last_on and not any(self._breaker(u) for u in units)
        for u in units:
            if self._is_support(u) and not alone:
                if u.order not in ABILITY_ORDERS:
                    medics.append(u)
                continue
            if u.immobile or u.order in ABILITY_ORDERS:
                continue
            if self._is_lobber(u):
                self._lobber_fight(u, near, cx, cy)
                continue
            if prey and u.defn.crushes and not u.is_air:
                # run the infantry over (it cannot hurt a heavy vehicle much)
                p = min(prey, key=lambda e: _dist(e.x, e.y, u.x, u.y))
                if _dist(p.x, p.y, u.x, u.y) < CRUSH_HUNT_TILES * TILE and not any(
                        e.kind == "unit" and not e.is_infantry and e.weapons
                        and _dist(e.x, e.y, u.x, u.y) < 6 * TILE for e in near):
                    self._move([u.id], p.x, p.y)
                    continue
            if hunt and u.defn.ram_light > 0.0:
                # section 118: a light vehicle that stands right in front of it is rammed
                p = next((e for e in near if e.kind == "unit" and e.armor == "light"
                          and not e.is_infantry and not e.is_air and not e.defn.is_object
                          and not e.moving and _dist(e.x, e.y, u.x, u.y) < 2.5 * TILE), None)
                if p is not None and not u.fortified:
                    self._move([u.id], p.x, p.y)
                    continue
            cur = w.get(u.target_id) if u.order == "attack" else None
            if cur is not None and cur.alive and w.is_visible_to(cur, self.pid) and \
                    cur in (guns or near):
                # keep shooting, unless a building target is chosen while armed units attack us
                if cur.kind == "unit" or not any(e.kind == "unit" and e.weapons and u.can_attack(e)
                                                 and _dist(e.x, e.y, u.x, u.y) < 7 * TILE
                                                 for e in near):
                    continue
            t = self._best_target(u, guns) if guns else None
            if t is None:
                t = self._best_target(u, near)
            if t is not None:
                if t.id != u.target_id or u.order != "attack":
                    self._attack([u.id], t.id)
            elif u.order == "idle" and (not self._is_sniper(u)
                                        or _dist(u.x, u.y, cx, cy) > 6 * TILE):
                # (a sniper without infantry to shoot stays put: hidden)
                self._move([u.id], cx, cy)
        if medics:
            inf = [u for u in units if u.is_infantry and not self._is_support(u)]
            if inf:
                mx = sum(u.x for u in inf) / len(inf)
                my = sum(u.y for u in inf) / len(inf)
            else:
                mx, my = cx, cy
            lag = [m.id for m in medics if m.order != "heal"
                   and _dist(m.x, m.y, mx, my) > 4 * TILE]
            if lag:
                self._move(lag, mx, my)

    # -- lobbers (faction update: catapult trucks) -----------------------
    def _behind(self, cx: float, cy: float, tiles: float) -> Tuple[float, float]:
        """World point ``tiles`` from (cx, cy) toward the staging point."""
        sx, sy = self.staging or self._compute_staging()
        d = _dist(cx, cy, sx, sy)
        if d < 1.0:
            return (cx, cy)
        k = min(1.0, tiles * TILE / d)
        return (cx + (sx - cx) * k, cy + (sy - cy) * k)

    def _lob_target(self, u, cands):
        """Best target of ``cands`` for lobber ``u``: the densest group of
        enemies / buildings within its reach (+3 tiles), beyond its minimum
        range and away from own troops (the barrel's fire burns them too)."""
        reach = u.max_range() * u.elev_top_mult() + 3 * TILE     # (section 45)
        radius = 1.5 * TILE + 16.0
        ground = [e for e in cands if not e.is_air and e.alive]
        scored = []
        for c in ground:
            if not u.can_attack(c) or (c.kind == "building" and c.defn.wall):
                continue
            d = _dist(u.x, u.y, c.x, c.y)
            if d > reach or d < u.min_range_vs(c) + 0.5 * TILE:
                continue
            val, _pts = self._cluster(ground, c.x, c.y, radius)
            if self._ignitable(c):
                val += 2.0          # a burning rig pumps nothing
            scored.append((val / (1.0 + d / (20 * TILE)), c.id, c))
        scored.sort(key=lambda t: (-t[0], t[1]))
        for score, _i, c in scored[:6]:
            if score < 0.5:
                break
            if self._barrel_safe(c.x, c.y):
                return c
        return None

    def _lobber_fight(self, u, near, cx: float, cy: float) -> None:
        """A wave's catapult truck throws at clusters / buildings from behind
        the fight; with nothing safe to hit it keeps a few tiles back."""
        w = self.world
        cur = w.get(u.target_id) if u.order == "attack" else None
        if cur is not None and cur.alive and cur in near and w.is_visible_to(cur, self.pid) \
                and self._barrel_safe(cur.x, cur.y):
            return
        t = self._lob_target(u, near)
        if t is not None:
            if t.id != u.target_id or u.order != "attack":
                self._attack([u.id], t.id)
                if self._ignitable(t):
                    self.rig_attacks += 1
            return
        bx, by = self._behind(cx, cy, 4.0)
        if _dist(u.x, u.y, bx, by) > 3 * TILE and (u.order != "move" or not u.moving):
            self._move([u.id], *self._snap(bx, by))

    # -- MedVehicle (section 15) ------------------------------------------
    def _med_crew_wanted(self) -> int:
        """Medics the AI wants on its feet to crew one MedVehicle (2 while it
        has Advanced Medic Training and a Patrol Jeep that is not one yet)."""
        w = self.world
        if not hasattr(w, "med_vehicles") or not w.has_upgrade(self.pid, "medic_training"):
            return 0
        jeeps = w.med_vehicles(self.pid, active=None)
        if not jeeps or any(j.med_active for j in jeeps):
            return 0
        inside = max(sum(1 for p in j.passengers if p.role == "medic") for j in jeeps)
        return max(0, MED_CREW - inside)

    def _manage_med_vehicle(self, home, threatened: bool) -> list:
        """Once Advanced Medic Training is researched, crew ONE Patrol Jeep
        with two medics from the home army (``cmd_board``): it becomes a
        MedVehicle and goes with the army like any other unit (it heals while
        it moves).  Checked every ``MED_CHECK_EVERY`` s, never while the base
        is under attack; a failed attempt is simply retried later."""
        w = self.world
        if threatened or self.time < self.med_t or not hasattr(w, "med_vehicles"):
            return home
        self.med_t = self.time + MED_CHECK_EVERY
        if not w.has_upgrade(self.pid, "medic_training"):
            return home
        jeeps = w.med_vehicles(self.pid, active=None)
        if not jeeps or any(j.med_active for j in jeeps):
            return home
        jids = {j.id for j in jeeps}
        if any(u.order == "board" and u.board_id in jids for u in w.units_of(self.pid)):
            return home                     # a crew is already on its way
        sx, sy = self.staging
        cands = [j for j in jeeps if j.id != self.scout_id and j.carried_by is None
                 and all(p.role == "medic" for p in j.passengers)
                 and j.order not in ABILITY_ORDERS and not j.immobile]
        if not cands:
            return home
        jeep = min(cands, key=lambda j: (-len(j.passengers), _dist(j.x, j.y, sx, sy)))
        need = MED_CREW - len(jeep.passengers)
        medics = sorted((u for u in home if u.role == "medic" and u.defn.can_heal
                         and u.carried_by is None),
                        key=lambda u: _dist(u.x, u.y, jeep.x, jeep.y))
        if len(medics) < need or need <= 0:
            return home
        crew = medics[:need]
        if w.cmd_board([u.id for u in crew], jeep.id) <= 0:
            return home
        taken = {u.id for u in crew} | {jeep.id}
        return [u for u in home if u.id not in taken]

    # ==================================================================
    # SECTION 76: Mortar Teams, the Mortar Jeep, Special Force Training
    # ==================================================================
    def _mortar_on(self) -> bool:
        """Does this AI use Mortar Teams (Coalition, normal / hard)?"""
        return self.faction == "coalition" and int(self.prof.get("mortar_teams", 0)) > 0

    def _mortar_teams(self) -> list:
        return [u for u in self.world.units_of(self.pid) if u.alive and u.role == "mortar_team"]

    def _mortar_total(self) -> int:
        """Own Mortar Teams: on their feet and riding in a vehicle (a Mortar Jeep)."""
        n = 0
        for u in self.world.units_of(self.pid):
            if u.alive and u.role == "mortar_team":
                n += 1
            n += sum(1 for p in u.passengers if p.role == "mortar_team")
        return n

    def _mortar_cap(self, combat) -> int:
        """Mortar Teams kept at most: the profile's, hard +1 with 4+ combat vehicles."""
        cap = int(self.prof.get("mortar_teams", 0))
        if cap >= 2 and sum(1 for u in combat if not u.is_infantry and not u.is_air) >= 4:
            cap += 1
        return cap

    # ==================================================================
    # SECTION 132: the Minelayer (Coalition) and the Scavengers (Raiders)
    # ==================================================================
    def _field_crew(self) -> Tuple[str, int]:
        """(role, number kept) of this side's field crew."""
        if self.faction == "coalition":
            return "minelayer", 1 if self.prof.get("land_mines", 0) > 0 else 0
        return "scavenger", int(self.prof.get("scavengers", 0))

    def _train_field_crew(self, combat, spare, defending, queued, free_producer) -> bool:
        """Production: from spare oil only, never while the base is attacked."""
        role, n = self._field_crew()
        if (n <= 0 or defending or self.time < max(FIELD_CREW_AFTER, self.field_next_t)
                or len(combat) < FIELD_CREW_ARMY or self._island_mode() or self.last_on):
            return False
        ud = data.unit_def(self.faction, role)
        if spare < ud.cost + FIELD_CREW_SPARE or queued(role) + sum(
                1 for u in self.world.units_of(self.pid) if u.alive and u.role == role) >= n:
            return False
        b = free_producer(role)
        if b is None or not self.world.cmd_train(b.id, role):
            return False
        self.field_next_t = self.time + FIELD_CREW_GAP
        return True

    def _manage_field_crews(self, own_b) -> None:
        w = self.world
        crew = [u for u in w.units_of(self.pid)
                if u.alive and u.carried_by is None and (u.defn.scavenges or u.defn.land_mines)]
        if not crew:
            return
        bx, by = self._base_centre()
        layers = [u for u in crew if u.defn.land_mines]
        for u in crew:
            if u.order != "repair" and self._enemy_armed_near(u.x, u.y, 8 * TILE):
                if _dist(u.x, u.y, bx, by) > 5 * TILE and not (
                        u.order == "move" and u.goal is not None
                        and _dist(u.goal[0], u.goal[1], bx, by) < 5 * TILE):
                    self._move([u.id], *self._snap(bx, by))
                layers = [m for m in layers if m is not u]
            elif u.defn.scavenges and u.order == "idle" and not u.moving and (
                    u.cargo < u.defn.cargo_capacity - 1.0):
                near = [q for q in w.wrecks if self.pid in q["seen"] and u.id not in q["no"]
                        and _dist(q["x"], q["y"], bx, by) <= SALVAGE_AI_TILES * TILE
                        and not self._enemy_armed_near(q["x"], q["y"], 8 * TILE)
                        and not any(o.wreck_id == q["id"] for o in crew if o is not u)]
                if near:
                    q = min(near, key=lambda q: (_dist(q["x"], q["y"], u.x, u.y), q["id"]))
                    w.cmd_salvage([u.id], q["id"])
        if layers and not self.threats:
            self._lay_land_mines(layers[0], own_b)

    def _make_field_plan(self, u) -> List[list]:
        """Mine spots across the way from the base to the enemy, left and right of it."""
        w = self.world
        bx, by = self._base_centre()
        ex, ey = self._enemy_base()
        n = int(self.prof.get("land_mines", 0))
        sx, sy = self._snap(bx, by)
        path = w.pf.find_tiles(int(sx // TILE), int(sy // TILE), int(ex // TILE), int(ey // TILE))
        out: List[list] = []
        for i in range(1, len(path)):
            (ax, ay), (tx, ty) = path[i - 1], path[i]
            for side in (0, 2, -2):
                qx, qy = tx - (ty - ay) * side, ty + (tx - ax) * side
                x, y = (qx + 0.5) * TILE, (qy + 0.5) * TILE
                if not (LAND_MINE_FROM * TILE <= _dist(x, y, bx, by) <= LAND_MINE_TO * TILE):
                    continue
                if (w.map.in_bounds(qx, qy) and w.pf.passable(qx, qy)
                        and w.map.tile(qx, qy) != WATER
                        and not w.building_grid[qy * w.map.width + qx]
                        and all(_dist(x, y, p[0], p[1]) >= LAND_MINE_APART * TILE for p in out)):
                    out.append([x, y])
                    if len(out) >= n:
                        return out
        return out

    def _lay_land_mines(self, u, own_b) -> None:
        w = self.world
        if u.order == "repair":
            return
        if u.mines <= 0:
            self.field_job = None
            # (never from the oil saved for a building, an upgrade or a missile)
            saved = max(float(self.research_save), float(self.emergency_need),
                        float(self.missile_save),
                        float(data.building_def(self.faction, self.planned).cost)
                        if self.planned else 0.0)
            if w.players[self.pid].oil >= saved + 6 * data.LAND_MINE_RELOAD_COST and any(
                    w.repair_usable(b, u) for b in own_b):
                w.cmd_rearm([u.id], back=True)
            return
        if not self.field_plan and self.time - self.field_plan_t > 60.0:
            self.field_plan = self._make_field_plan(u)
            self.field_plan_t = self.time
        own = [m for m in w.mines if m.get("land") and m["owner"] == self.pid]
        todo = [i for i, p in enumerate(self.field_plan)
                if all(_dist(m["x"], m["y"], p[0], p[1]) >= 1.5 * TILE for m in own)
                and not w.pf.burning(int(p[0] // TILE), int(p[1] // TILE))]
        job = self.field_job
        if job is not None and (job[0] != u.id or job[1] not in todo):
            job = self.field_job = None
        if job is not None and self.time - job[2] > LAND_MINE_JOB_S:
            del self.field_plan[job[1]]             # it cannot get there: forget the spot
            self.field_job = None
            return
        if job is None:
            if not todo:
                bx, by = self._base_centre()
                if u.order == "idle" and not u.moving and _dist(u.x, u.y, bx, by) > 9 * TILE:
                    self._move([u.id], *self._snap(bx, by))
                return
            i = min(todo, key=lambda i: (_dist(u.x, u.y, *self.field_plan[i]), i))
            job = self.field_job = [u.id, i, self.time]
        x, y = self.field_plan[job[1]]
        if _dist(u.x, u.y, x, y) <= 0.7 * TILE:
            if w.can_lay_mine(u)[0] and w.cmd_lay_mine([u.id]):
                self.field_job = None
        elif not (u.order == "move" and u.moving and u.goal is not None
                  and _dist(u.goal[0], u.goal[1], x, y) < TILE):
            w.cmd_move([u.id], x, y)

    def _train_mortar(self, combat, spare, defending, queued, free_producer) -> bool:
        """Production: a Mortar Team from spare oil (needs the Factory: ``can_produce``),
        up to ``_mortar_cap``; never under attack with a weak army."""
        if not self._mortar_on() or self.time < MORTAR_AFTER or len(combat) < MORTAR_ARMY_MIN:
            return False
        if defending and sum(1 for u in combat if self._is_fighter(u)) < 4:
            return False
        if self.time - self.mortar_train_t < MORTAR_GAP:
            return False
        if self._mortar_total() + queued("mortar_team") >= self._mortar_cap(combat):
            return False
        b = free_producer("mortar_team")
        if b is None:
            return False
        if spare < data.unit_def(self.faction, "mortar_team").cost + MORTAR_SPARE:
            return False
        if self.world.cmd_train(b.id, "mortar_team"):
            self.mortar_train_t = self.time
            self.mortar_stats["trains"] += 1
            return True
        return False

    def _mortar_attack_ref(self) -> Optional[Tuple[float, float]]:
        """Hard: the target of an attack wave that has come close to it (its teams and the
        jeep deploy there), else None.  Last stand: the next target, wave or not."""
        if self.last_on:                # (the last stand: every team goes along)
            if self.wave and self.wave_target is not None and \
                    self._reach_ok(*self._base_centre(), *self.wave_target[:2]):
                return (self.wave_target[0], self.wave_target[1])
            bx, by = self._base_centre()
            return min(((v[1], v[2]) for v in self.known_buildings.values()
                        if self._reach_ok(bx, by, v[1], v[2])),
                       key=lambda p: (_dist(p[0], p[1], bx, by), p), default=None)
        if not self.prof.get("mortar_attack", False) or not self.wave or self.wave_target is None:
            return None
        units = [u for u in (self.world.get(i) for i in self.wave) if u is not None and u.alive]
        if not units:
            return None
        cx = sum(u.x for u in units) / len(units)
        cy = sum(u.y for u in units) / len(units)
        tx, ty = self.wave_target[0], self.wave_target[1]
        if _dist(cx, cy, tx, ty) > MORTAR_NEAR_TILES * TILE:
            return None
        return (tx, ty)

    def _mortar_def_ref(self) -> Tuple[float, float]:
        """The defence line: a recent threat near the base, else the staging point."""
        bx, by = self._base_centre()
        tp = self.threat_pos
        if tp is not None and self.time - self.threat_t < 45.0 and \
                _dist(tp[0], tp[1], bx, by) <= 22 * TILE:
            return (tp[0], tp[1])
        sx, sy = self.staging or self._compute_staging()
        return (sx, sy)

    def _in_tower_range(self, x: float, y: float, extra: float = 0.5) -> bool:
        """Is (x, y) inside the reach of a known enemy tower?"""
        enemies = set(self._enemy_pids())
        for bid, v in self.known_buildings.items():
            if v[0] not in MORTAR_TOWERS:
                continue
            o = self._kb_owner(bid, v)
            if o == self.pid or (o is not None and o not in enemies):
                continue
            if _dist(v[1], v[2], x, y) < (DEFENSE_VALUE[v[0]][1] + extra) * TILE:
                return True
        return False

    def _mortar_post(self, mode: str, ref, slot: int = 0) -> Optional[Tuple[float, float]]:
        """The fire post for a team: ``atk`` 7 - 9 tiles from the wave target on our side of it
        (inside the 9.5 range, never inside a known enemy tower's reach); ``def`` 5 - 8 tiles
        behind the defence line towards the base.  ``slot`` spreads several teams sideways."""
        bx, by = self._base_centre()
        rx, ry = ref
        d0 = _dist(rx, ry, bx, by)
        if d0 < 1.0:
            return None
        ux, uy = (bx - rx) / d0, (by - ry) / d0
        base_a = (0.0, 0.5, -0.5)[slot % 3]
        tiles = MORTAR_ATK_TILES if mode == "atk" else MORTAR_DEF_TILES
        angles = (0.0, 0.45, -0.45, 0.9, -0.9) if mode == "atk" else (0.0, 0.5, -0.5)
        for da in angles:
            a = base_a + da
            ca, sa = math.cos(a), math.sin(a)
            vx, vy = ux * ca - uy * sa, ux * sa + uy * ca
            for d in tiles:
                spot = self._open_spot_near(rx + vx * d * TILE, ry + vy * d * TILE)
                if spot is None:
                    continue
                dd = _dist(spot[0], spot[1], rx, ry) / TILE
                if mode == "atk" and not 4.0 <= dd <= 9.2:
                    continue
                if mode != "atk" and dd > 9.0:
                    continue
                if self._in_tower_range(spot[0], spot[1]):
                    continue
                if self.world.radiation_at(spot[0], spot[1], False) > 0.0:
                    continue        # (it would wait outside the plant's zone for ever)
                return spot
        return None

    def _mortar_search(self, who, mode: str, ref, slot: int) -> Optional[Tuple[float, float]]:
        """``_mortar_post``; in a last stand, where the target may well be out of reach, a failed
        search is not repeated for ``MORTAR_SEARCH_PAUSE`` s unless the target moves."""
        if not self.last_on:
            self.mortar_wait = {}
            return self._mortar_post(mode, ref, slot)
        o = self.mortar_wait.get(who)
        if o is not None and self.time < o[0] and _dist(ref[0], ref[1], o[1], o[2]) < 2 * TILE:
            return None
        post = self._mortar_post(mode, ref, slot)
        if post is None:
            self.mortar_wait[who] = [self.time + MORTAR_SEARCH_PAUSE, ref[0], ref[1]]
        else:
            self.mortar_wait.pop(who, None)
        return post

    def _manage_mortar(self, home, threatened: bool) -> list:
        """Military think: the Mortar Teams walk to a fire post, fortify and stay (``def``: behind
        the defence line, hard ``atk``: 7 - 9 tiles from the target of a wave that has stopped
        there; they pack up and follow when the wave moves on or nothing is left to shoot at),
        get a medic / soldier as their seat, and one team may ride a Patrol Jeep as a Mortar
        Jeep.  Returns the home units that are still free."""
        teams = self._mortar_teams()
        live = {t.id for t in teams}
        self.mortar = {k: v for k, v in self.mortar.items() if k in live}
        if not teams and self.mortar_jeep is None:
            self.mortar_seat = None
            return home
        free = [t for t in teams if t.carried_by is None]
        home, free = self._mortar_jeep_step(home, free, teams, threatened)
        atk = self._mortar_attack_ref()
        dref = self._mortar_def_ref()
        ids = {t.id for t in free}
        for tid in [k for k in self.mortar if k not in ids]:
            del self.mortar[tid]
        for slot, t in enumerate(sorted(free, key=lambda t: t.id)):
            e = self.mortar.get(t.id)
            if e is None:
                e = self.mortar[t.id] = {"mode": "", "ref": None, "post": None,
                                         "tgt_t": self.time, "seat_next": 0.0}
            self._mortar_team_step(t, e, slot, atk, dref)
        return self._mortar_seat_step(home, free, threatened)

    def _mortar_team_step(self, t, e: dict, slot: int, atk, dref) -> None:
        w = self.world
        if t.order in ABILITY_ORDERS:
            return
        want = "atk" if atk is not None else "def"
        ref = atk if atk is not None else dref
        fort = t.fortify_state
        if fort != "fortified":
            e["tgt_t"] = self.time      # (the idle clock starts once it stands fortified)
        else:
            tg = w.get(t.target_id) if t.target_id is not None else None
            if tg is not None and tg.alive:
                e["tgt_t"] = self.time
        if e["post"] is not None:
            leave = False
            if e["mode"] == "atk":
                if want != "atk" or _dist(ref[0], ref[1], e["ref"][0], e["ref"][1]) > 12 * TILE:
                    leave = True
                elif fort == "fortified" and self.time - e["tgt_t"] > MORTAR_IDLE_S:
                    leave = True
            elif want == "atk":
                leave = True
            elif fort == "fortified" and self.time - e["tgt_t"] > 3 * MORTAR_IDLE_S and \
                    _dist(e["post"][0], e["post"][1], ref[0], ref[1]) > 16 * TILE:
                leave = True            # (the front moved away from this post)
            if leave:
                e["post"] = None
                e["mode"] = ""
                self.mortar_stats["leaves"] += 1
                if fort in ("deploying", "fortified"):
                    w.cmd_fortify([t.id], False)
                    return
        if fort == "undeploying":
            return
        if e["post"] is None:
            if fort == "fortified":     # (a loaded save / a hand-set team: it stays where it is)
                e.update(mode=want, ref=[ref[0], ref[1]], post=[t.x, t.y], tgt_t=self.time)
                return
            post = self._mortar_search(slot, want, ref, slot)
            if post is None:
                return                  # (no safe post: it waits where it is)
            e.update(mode=want, ref=[ref[0], ref[1]], post=[post[0], post[1]], tgt_t=self.time)
            self.mortar_stats["posts"] += 1
        px, py = e["post"]
        if fort == "":
            if _dist(t.x, t.y, px, py) > 1.5 * TILE:
                g = t.goal
                if t.order == "idle" or not t.moving or (
                        g is not None and _dist(g[0], g[1], px, py) > 1.5 * TILE):
                    w.cmd_move([t.id], *self._unburnt(px, py))
            elif not t.moving:
                if w.cmd_fortify([t.id], True):
                    self.mortar_stats["fortifies"] += 1

    def _mortar_seat_step(self, home, free, threatened: bool) -> list:
        """A fortified defence team takes an idle home medic (preferred), else a soldier / rocket
        soldier, as its rider (``cmd_board``).  One job at a time; 60 s to get in, 2 min pause
        after a failure.  Never units of a wave (``home`` has none)."""
        w = self.world
        job = self.mortar_seat
        if job is not None:
            team = w.get(job["team"])
            unit = w.get(job["unit"])
            ok = team is not None and team.alive and team.fortify_state == "fortified"
            if ok and any(p.id == job["unit"] for p in team.passengers):
                self.mortar_stats["seats"] += 1         # (it is inside: no longer an entity)
                self.mortar_seat = None
            elif unit is None or not unit.alive:
                self.mortar_seat = None
            elif not ok:
                w.cmd_stop([unit.id])
                self.mortar_seat = None
            elif self.time - job["t"] > MORTAR_SEAT_S:
                w.cmd_stop([unit.id])
                self.mortar_stats["seat_fails"] += 1
                if job["team"] in self.mortar:
                    self.mortar[job["team"]]["seat_next"] = self.time + MORTAR_SEAT_RETRY
                self.mortar_seat = None
            else:
                return [u for u in home if u.id != unit.id]
        if threatened:
            return home
        idle = [u for u in home if u.order in ("idle", "guard") and not u.moving
                and u.carried_by is None and not u.immobile and u.hp >= 0.5 * u.max_hp]
        for t in sorted(free, key=lambda t: t.id):
            e = self.mortar.get(t.id)
            if e is None or e["mode"] != "def" or t.fortify_state != "fortified" or \
                    t.passengers or self.time < e["seat_next"]:
                continue
            medics = [u for u in idle if u.role == "medic" and u.defn.can_heal]
            fighters = [u for u in home if self._is_fighter(u) and not u.is_air]
            soldiers = [u for u in idle if u.role in ("soldier", "rocket_soldier")] \
                if len(fighters) >= 4 else []
            cands = [u for u in (medics or soldiers)
                     if _dist(u.x, u.y, t.x, t.y) <= 40 * TILE and w.can_load(t, u)]
            if not cands:
                continue
            u = min(cands, key=lambda u: (_dist(u.x, u.y, t.x, t.y), u.id))
            if w.cmd_board([u.id], t.id) > 0:
                self.mortar_seat = {"team": t.id, "unit": u.id, "t": self.time}
                return [h for h in home if h.id != u.id]
            e["seat_next"] = self.time + MORTAR_SEAT_RETRY
        return home

    # -- the Mortar Jeep ---------------------------------------------------------
    def _mortar_jeep_drop(self, failed: bool) -> None:
        j = self.mortar_jeep
        self.mortar_jeep = None
        if j is not None and failed:
            self.mortar_stats["jeep_fails"] += 1
            self.mortar_jeep_next_t = self.time + MORTAR_JEEP_RETRY

    def _mortar_jeep_step(self, home, free, teams, threatened: bool):
        """Returns ``(home, free)`` without the jeep and the team of the running job."""
        w = self.world
        j = self.mortar_jeep
        depot = w.has_building(self.pid, "repair_station")
        if j is None:
            cap = int(self.prof.get("mortar_jeeps", 0))
            if cap <= 0 or not depot or threatened or not free or \
                    self.time < self.mortar_jeep_next_t:
                return home, free
            if int(self.prof.get("mortar_teams", 0)) < 2 and len(teams) < 2:
                return home, free       # (normal: only a spare team becomes a jeep's crew)
            op = self.outpost["jeep"] if self.outpost is not None else None
            jeeps = [u for u in home if u.role == "patrol_jeep" and not u.passengers
                     and u.carried_by is None and u.id != op and not u.immobile
                     and u.order in ("idle", "guard") and u.hp >= 0.7 * u.max_hp]
            if not jeeps or not free:
                return home, free
            # (a team with a rider folds up first: the rider gets out, then the team boards)
            t = min(free, key=lambda t: (len(t.passengers), t.fortify_state != "", t.id))
            jeep = min(jeeps, key=lambda u: (_dist(u.x, u.y, t.x, t.y), u.id))
            self.mortar_jeep = {"jeep": jeep.id, "team": t.id, "state": "board", "t": self.time,
                                "spot": None, "ref": None, "st": 0.0}
            self.mortar.pop(t.id, None)
            self.mortar_stats["jeeps"] += 1
            return [u for u in home if u.id != jeep.id], [x for x in free if x.id != t.id]
        jeep = w.get(j["jeep"])
        team = w.get(j["team"])
        if jeep is None or not jeep.alive:
            self._mortar_jeep_drop(False)
            return home, free
        free = [x for x in free if x.id != j["team"]]
        inside = False
        if team is None:                # (on board it is no entity any more)
            team = next((p for p in jeep.passengers if p.id == j["team"]), None)
            inside = team is not None
        if j["state"] == "unload":
            if not jeep.passengers:
                self._mortar_jeep_drop(False)
            elif self.time - j["st"] > 5.0:
                j["st"] = self.time
                w.cmd_unload_here([jeep.id])
            return home, free
        if not depot and inside:
            # the Repair Depot is gone: the jeep reverts - the team gets out (a normal team again)
            self.mortar_stats["reverts"] += 1
            j["state"] = "unload"
            j["st"] = self.time
            self.mortar_jeep_next_t = self.time + MORTAR_JEEP_RETRY
            w.cmd_unload_here([jeep.id])
            return home, free
        if team is None or not team.alive or (j["state"] != "board" and not inside):
            self._mortar_jeep_drop(team is not None and team.alive)
            if team is not None and team.alive and team.carried_by is None:
                free = free + [team]
            return home, free
        if j["state"] == "board":
            if inside:
                j["state"] = "post"
                j["st"] = 0.0
            elif self.time - j["t"] > MORTAR_JEEP_BOARD_S or not depot:
                w.cmd_stop([team.id, jeep.id])
                self._mortar_jeep_drop(True)
            elif team.fortify_state in ("deploying", "fortified"):
                w.cmd_fortify([team.id], False)
            elif team.fortify_state == "" and not team.passengers and team.order != "board" and \
                    self.time - j["st"] >= 2.0:
                j["st"] = self.time
                w.cmd_board([team.id], jeep.id)
            return home, free
        self._mortar_jeep_drive(jeep, j)
        return home, free

    def _mortar_jeep_drive(self, jeep, j: dict) -> None:
        """One step of a Mortar Jeep: stand 6 - 8 tiles behind the front and fire (it fires only
        standing still), back off from anything within the minimum range, repair below half hp."""
        w = self.world
        bx, by = self._base_centre()
        enemies = set(self._enemy_pids())
        near = [e for e in w.visible_enemies(self.pid, jeep.x, jeep.y, 6.0 * TILE)
                if e.kind == "unit" and e.alive and not e.is_air and not e.defn.is_object
                and e.owner in enemies]
        close = [e for e in near if _dist(e.x, e.y, jeep.x, jeep.y) < MORTAR_JEEP_BACK * TILE]
        if jeep.hp < MORTAR_JEEP_HP * jeep.max_hp and j["state"] in ("post", "back"):
            j["state"] = "repair"
            j["st"] = self.time
            st = [b for b in w.buildings_of(self.pid) if w.repair_usable(b, jeep)]
            if st:
                b = min(st, key=lambda b: _dist(b.x, b.y, jeep.x, jeep.y))
                if w.cmd_repair([jeep.id], b.id):
                    self.mortar_stats["jeep_repairs"] += 1
                    return
            j["state"] = "back"
        if j["state"] == "repair":
            if jeep.order != "repair" and (jeep.hp >= 0.9 * jeep.max_hp
                                           or self.time - j["st"] > 20.0):
                j["state"] = "post"
            return
        if close and j["state"] == "post":
            j["state"] = "back"
            self.mortar_stats["jeep_retreats"] += 1
            j["st"] = 0.0
        if j["state"] == "back":
            tight = [e for e in near
                     if _dist(e.x, e.y, jeep.x, jeep.y) < (MORTAR_JEEP_BACK + 1.2) * TILE]
            if not tight and self.time - j["st"] > 2.0 and not jeep.moving:
                j["state"] = "post"     # (clear of the dead zone: it stands and fires again)
            else:
                if tight and (self.time - j["st"] > 4.0 or not jeep.moving):
                    j["st"] = self.time
                    # away from the nearest enemy, leaning towards the base
                    foe = min(near, key=lambda e: _dist(e.x, e.y, jeep.x, jeep.y)) \
                        if near else None
                    d = max(1.0, _dist(jeep.x, jeep.y, bx, by))
                    vx, vy = (bx - jeep.x) / d * 0.6, (by - jeep.y) / d * 0.6
                    if foe is not None:
                        f = max(1.0, _dist(foe.x, foe.y, jeep.x, jeep.y))
                        vx += (jeep.x - foe.x) / f
                        vy += (jeep.y - foe.y) / f
                    n = max(1e-6, math.hypot(vx, vy))
                    w.cmd_move([jeep.id], *self._unburnt(*self._snap(
                        jeep.x + vx / n * 7 * TILE, jeep.y + vy / n * 7 * TILE)))
                return
        # -- post: 6 - 8 tiles behind the front (hard: 8 tiles from a wave's target)
        atk = self._mortar_attack_ref()
        ref = atk if atk is not None else self._mortar_def_ref()
        if j["spot"] is None or j["ref"] is None or \
                _dist(ref[0], ref[1], j["ref"][0], j["ref"][1]) > 10 * TILE:
            spot = self._mortar_search("jeep", "atk" if atk is not None else "def", ref, 1)
            if spot is None:
                return
            j["spot"] = [spot[0], spot[1]]
            j["ref"] = [ref[0], ref[1]]
        px, py = self._unburnt(*j["spot"])
        if _dist(jeep.x, jeep.y, px, py) > 1.5 * TILE and not any(
                e.kind == "unit" and e.alive and not e.is_air and e.owner in enemies
                for e in w.visible_enemies(self.pid, px, py, (MORTAR_JEEP_BACK + 1.2) * TILE)):
            g = jeep.goal
            if jeep.order == "idle" or not jeep.moving or (
                    g is not None and _dist(g[0], g[1], px, py) > 1.5 * TILE):
                w.cmd_move([jeep.id], px, py)

    # -- scouting --------------------------------------------------------
    # -- sandstorm (ARCHITECTURE.md section 27) -------------------------------
    def _storm_state(self) -> str:
        """``"clear"``, ``"warning"`` (a sandstorm is coming) or ``"storm"``."""
        info = getattr(self.world, "storm_info", None)
        return info()["state"] if info is not None else "clear"

    def _storm_air(self, state: str) -> None:
        """Before a sandstorm hits, every own aircraft in the air lands: on a
        heliport (``cmd_land``; a full one queues and is forced down beside
        it), a transport with a vehicle on the sling sets it down where it
        is, without a heliport it just stops.  Once the storm rages the
        grounded aircraft get no orders at all."""
        if state != "warning":
            return
        w = self.world
        ferry_heli = self.ferry["heli"] if self.ferry is not None else None
        for u in w.units_of(self.pid):
            if (not u.alive or not u.is_air or u.carried_by is not None or u.id == ferry_heli
                    or getattr(u, "storm_grounded", False) or u.landed or u.touchdown):
                continue
            if u.order == "land" or u.order == "repair" or (
                    u.order == "rearm" and u.rearm_state != "no_pad"):
                continue        # on its way to a pad already
            if u.id in self.lifters and u.has_cargo:
                continue        # (section 47: the airlift's storm rule)
            if u.carried is not None:
                if u.order != "unload":
                    # never over open water (section 47): the nearest land
                    spot = (u.x, u.y) if w.landing_spot(u.x, u.y, u) is not None \
                        else self._safe_drop(u)
                    if spot is not None:
                        w.cmd_unload([u.id], spot[0], spot[1])
                continue
            if "land" in u.defn.abilities and \
                    w.nearest_rearm_pad(self.pid, u.x, u.y, u) is not None:
                w.cmd_land([u.id])
            elif u.order != "idle" or u.moving:
                w.cmd_stop([u.id])

    def _manage_scout(self, home) -> None:
        w = self.world
        if self.known_buildings:
            if self.scout_id is not None:
                # job done: rejoin the home army
                sx, sy = self.staging
                self._move([self.scout_id], sx, sy)
                self.scout_id = None
            return
        island = self._island_mode()
        if self.scout_id is None:
            # the starting buggy / Patrol Jeep (feature update 3) sets off at
            # once (never a jeep with passengers: a MedVehicle stays with the army)
            cands = [u for u in home if u.role in SCOUT_ROLES
                     and not getattr(u, "passengers", None)]
            if not cands and self.time > (200.0 if self.difficulty == "easy" else 120.0):
                cands = [u for u in home if u.weapons and u.is_infantry]
            if island:
                # section 47: the enemy is across the water - an aircraft
                # scouts (a light helicopter, else an idle empty lifter);
                # ground scouts only go where they can drive
                gx, gy = self.enemy_guess
                air = [u for u in home if u.is_air and u.role in SCOUT_ROLES]
                if not air and self.airlift is None:
                    air = [h for h in self._ready_lifters() if not h.has_cargo
                           and h.order in ("idle", "guard", "move", "land")]
                cands = air or [u for u in cands if not u.is_air
                                and not self._needs_air(u.x, u.y, gx, gy)]
            if not cands:
                return
            scout = max(cands, key=lambda u: (u.defn.speed, -u.id) if island else u.defn.speed)
            self.scout_id = scout.id
        u = w.get(self.scout_id)
        if u is None:
            self.scout_id = None
            return
        if u.is_air and self._storm_state() != "clear":
            return              # (sandstorm: an air scout sits it out)
        gx, gy = self.enemy_guess
        if island and not u.is_air:
            if self._needs_air(u.x, u.y, gx, gy):
                self._move([u.id], *self._staging_or_here(u))
                self.scout_id = None        # (release it: it cannot get there)
                return
            if u.order == "move" or self.time - self._scout_t < SCOUT_REORDER_S:
                if _dist(u.x, u.y, gx, gy) >= 3 * TILE:
                    return
            self._scout_t = self.time
        if not u.moving or u.order == "idle" or _dist(u.x, u.y, gx, gy) < 3 * TILE:
            if _dist(u.x, u.y, gx, gy) < 4 * TILE:
                self._advance_guess()
                gx, gy = self.enemy_guess
            if u.is_air:
                self._move([u.id], gx, gy)
            else:
                self._move([u.id], *self._snap(gx, gy))

    def _staging_or_here(self, u) -> Tuple[float, float]:
        sx, sy = self.staging or self._compute_staging()
        return (sx, sy) if not self._needs_air(u.x, u.y, sx, sy) else (u.x, u.y)

    # ==================================================================
    # ABILITIES (content update): repairs, rocket salvos, bomb runs, ferries
    # ==================================================================
    def _heavies(self) -> list:
        """Own heavy helicopters (no gun, so they are not in the army lists)."""
        return [u for u in self.world.units_of(self.pid)
                if u.alive and u.defn.bomb_load is not None and u.id not in self.lifters]

    # -- repairs -----------------------------------------------------------
    def _manage_repairs(self, combat, threatened: bool) -> None:
        """Send damaged vehicles / helicopters at home to a repair station.

        Wave, escort and scout units keep fighting (hard AIs pull theirs back
        with ``retreat_hp`` first); during an attack on the base only badly
        damaged ones leave the fight.
        """
        w = self.world
        if w.players[self.pid].oil < 150.0:
            return
        stations = [b for b in w.buildings_of(self.pid) if w.repair_usable(b)]
        if not stations:
            return
        lim = self.prof["repair_hp"]
        if threatened:
            lim = min(lim, 0.25)
        busy = set(self.wave) | set(self.escort)
        if self.scout_id is not None:
            busy.add(self.scout_id)
        if self.ferry is not None:
            busy.update((self.ferry["unit"], self.ferry["heli"]))
        load = {b.id: 0 for b in stations}
        for u in w.units_of(self.pid):
            if u.order == "repair" and u.repair_id in load:
                load[u.repair_id] += 1
        bx, by = self._base_centre()
        for u in list(combat) + self._heavies():
            if (u.id in busy or not u.defn.repairable or u.order in ABILITY_ORDERS
                    or u.immobile or u.id in self.artillery
                    or u.hp >= u.max_hp * lim or getattr(u, "storm_grounded", False)
                    or _dist(u.x, u.y, bx, by) > DEFENSE_ZONE_TILES * TILE):
                continue
            if u.defn.bomb_load is not None and u.bombs < u.bombs_max:
                continue        # it rearms first (an empty bomber flies home on its own)
            st = min(stations, key=lambda b: _dist(b.x, b.y, u.x, u.y) + load[b.id] * 4 * TILE)
            if load[st.id] >= 4:
                continue        # a queue is forming: the rest waits for the next round
            if w.cmd_repair([u.id], st.id):
                load[st.id] += 1
                self.repairs += 1
                if u.id in self.retreating:
                    self.retreating.remove(u.id)

    def _release_repairs(self, threatened: bool) -> None:
        """Call off repairs that block units: with (almost) no oil the queue
        and the halted unit on the pad drive back; while the base is under
        attack, units still queueing / on the way that can fight go defend it
        (a unit being repaired with oil to pay finishes first)."""
        w = self.world
        broke = w.players[self.pid].oil < REPAIR_GIVE_UP_OIL
        for u in w.units_of(self.pid):
            if u.order != "repair" or not u.alive or getattr(u, "storm_grounded", False) or \
                    u.id == self.emergency_harv[0]:     # (it is on its way to be sold)
                continue
            state = u.repair_state
            if state == "repairing" and not broke:
                continue
            if not (broke or (threatened and state in ("waiting", "to_station")
                              and u.weapons and u.hp >= u.max_hp * REPAIR_DEFEND_HP)):
                continue
            st = w.get(u.repair_id)
            back = u.repair_return
            if back is None:
                back = w.pad_exit(st, u) if st is not None else (u.x, u.y)
            w.cmd_move([u.id], *self._unburnt(*back))

    # -- rocket salvos -----------------------------------------------------
    @staticmethod
    def _salvo_value(e) -> float:
        """Worth of one enemy entity inside a salvo / bomb area."""
        if e.kind == "building":
            return 3.0 + (1.0 if e.weapons else 0.0)
        d = e.defn
        if d.can_harvest or d.can_build:
            return 2.0
        if e.is_infantry:
            return 0.8
        return 1.0 if e.armor == "heavy" else 1.5

    def _cluster(self, cands, cx: float, cy: float, radius: float) -> Tuple[float, list]:
        """(value, entities) of the ground enemies within ``radius`` of (cx, cy)."""
        val = 0.0
        pts = []
        for e in cands:
            d = _dist(e.x, e.y, cx, cy)
            if d > radius:
                continue
            v = self._salvo_value(e) * (1.0 - 0.5 * d / radius)
            if e.kind == "unit" and e.moving:
                v *= 0.6            # it may be gone when the rockets land
            val += v
            pts.append(e)
        return val, pts

    def _manage_salvos(self, combat) -> None:
        """Ready rocket trucks fire their salvo at clusters of enemies / buildings."""
        w = self.world
        skip = self.ferry["unit"] if self.ferry is not None else None
        trucks = [u for u in combat if u.defn.salvo is not None and u.salvo_ready
                  and u.order != "salvo" and u.id != skip]
        if not trucks:
            return
        enemies = set(self._enemy_pids())
        wave = set(self.wave)
        used: Dict[int, int] = {}
        for u in trucks:
            sd = u.defn.salvo
            # wave trucks may close in a little; home trucks fire from where they are
            reach = sd.range_px + (2.5 * TILE if u.id in wave else 0.5 * TILE)
            radius = w.salvo_scatter_px(sd) + 16.0
            cands = [e for e in w.entities_in_radius(u.x, u.y, reach + radius)
                     if e.owner in enemies and e.alive
                     and not (e.kind == "unit" and e.is_air)
                     and w.is_visible_to(e, self.pid)]
            best, bests, bpts = None, 0.0, []
            for c in cands:
                if _dist(c.x, c.y, u.x, u.y) > reach:
                    continue
                if used.get(c.id, 0) >= (2 if c.kind == "building" else 1):
                    continue        # another truck already covers it
                val, pts = self._cluster(cands, c.x, c.y, radius)
                if val > bests:
                    best, bests, bpts = c, val, pts
            if best is None or bests < self.prof["salvo_min"]:
                continue
            if self.difficulty == "easy" and self.salvo_skips < EASY_SALVO_SKIPS \
                    and self.rng.random() < 0.5:
                self.salvo_skips += 1           # slow reactions (but not forever)
                continue
            if best.kind == "building":
                ax, ay = best.x, best.y
            else:
                ax, ay = self._salvo_aim(u, bpts)
            if w.cmd_salvo([u.id], ax, ay):
                self.salvos += 1
                self.salvo_skips = 0
                for e in bpts:
                    used[e.id] = used.get(e.id, 0) + 1

    @staticmethod
    def _salvo_aim(truck, pts) -> Tuple[float, float]:
        """Aim point of a salvo at a group of units: their centre, led by
        where the moving ones will be when the rockets come down."""
        sd = truck.defn.salvo
        cx = sum(e.x for e in pts) / len(pts)
        cy = sum(e.y for e in pts) / len(pts)
        d = _dist(truck.x, truck.y, cx, cy)
        if d > sd.range_px:
            return cx, cy               # it drives into range first: no telling
        speed = max(1.0, data.WEAPONS[sd.weapon].projectile_speed)
        # turning the launcher + half the salvo + the flight
        lead_t = 0.4 + sd.count * sd.interval * 0.5 + d / speed
        movers = [e for e in pts if getattr(e, "moving", False)]
        vx = sum(math.cos(e.angle) * e.defn.speed for e in movers) / len(pts)
        vy = sum(math.sin(e.angle) * e.defn.speed for e in movers) / len(pts)
        lx, ly = vx * lead_t, vy * lead_t
        k = min(1.0, 3 * TILE / max(1e-6, math.hypot(lx, ly)))
        return cx + lx * k, cy + ly * k

    # -- bomb runs ---------------------------------------------------------
    def _air_danger(self, x: float, y: float, x0: Optional[float] = None,
                    y0: Optional[float] = None) -> float:
        """Known enemy air defence a bomber meets at world point (x, y).

        With a start point (x0, y0) the whole flight counts: every known
        anti-air building whose reach touches the line from the start over
        (x, y) and 4 tiles beyond it (the run goes on after the drop), plus
        recently seen anti-air units around the target.
        """
        d = 0.0
        if x0 is None or y0 is None:
            x0, y0 = x, y
        ln = _dist(x0, y0, x, y)
        if ln > 1.0:
            x1 = x + (x - x0) / ln * 4 * TILE
            y1 = y + (y - y0) / ln * 4 * TILE
        else:
            x1, y1 = x, y
        for v in self.known_buildings.values():
            val = AIR_DEFENSE_VALUE.get(v[0])
            if val and _seg_dist(v[1], v[2], x0, y0, x1, y1) <= val[1] * TILE:
                d += val[0]
        now = self.time
        for v in self.seen_units.values():
            val = AIR_DEFENSE_UNITS.get(v[0])
            if val and len(v) >= 4 and v[2] is not None and now - v[1] < 60.0 and \
                    _dist(x, y, v[2], v[3]) <= 7 * TILE:
                d += val
        return d

    def _escorted(self, x: float, y: float) -> bool:
        """Is an own attack wave (of 3+ units) near world point (x, y)?"""
        units = self._wave_units()
        if len(units) < 3:
            return False
        cx = sum(u.x for u in units) / len(units)
        cy = sum(u.y for u in units) / len(units)
        return _dist(cx, cy, x, y) < 12 * TILE

    def _bomb_target(self, heli, n: int = 1) -> Optional[Tuple[float, float, Optional[int]]]:
        """(x, y, building id) of the best known building to bomb, or None.

        High-value economy buildings and building / tower clusters score
        highest; the known air defence around them must stay below the
        profile's ``bomb_danger`` unless an own wave fights there.  ``n``
        bombers flying together split the defenders' fire.
        """
        limit = self.prof["bomb_danger"] * math.sqrt(max(1, n))
        if self.bomb_wait_t is not None:
            # no safe target for a long time: accept more air defence
            limit *= 1.0 + min(1.0, (self.time - self.bomb_wait_t) / BOMB_PATIENCE)
        if self.last_on:
            limit = 1e18            # (the last stand: whatever it costs)
        easy = self.difficulty == "easy"
        best = None
        bests = 0.0
        kb = self.known_buildings
        # section 47 (SEAD): anti-air covering an airlift's corridor first
        a = self.airlift if self.prof.get("lift_sead", False) else None
        if a is not None and a["state"] not in ("assemble", "lift"):
            a = None
        for bid, v in kb.items():
            role, x, y = v[0], v[1], v[2]
            danger = self._air_danger(x, y, heli.x, heli.y)
            if self._escorted(x, y):
                danger *= 0.5
            if danger > limit:
                continue
            d = _dist(x, y, heli.x, heli.y)
            if easy:
                score = 1.0 / (1.0 + d)         # the closest acceptable target
            else:
                val = BOMB_TARGET_VALUE.get(role, 3.0)
                for bid2, v2 in kb.items():     # clusters: the line hits neighbours too
                    if bid2 != bid and _dist(v2[1], v2[2], x, y) < 3 * TILE:
                        val += 0.5 * BOMB_TARGET_VALUE.get(v2[0], 3.0)
                if a is not None and role in AIR_DEFENSE_VALUE and _seg_dist(
                        x, y, a["pz"][0], a["pz"][1], a["lz"][0], a["lz"][1]) <= \
                        (AIR_DEFENSE_VALUE[role][1] + LIFT_SEAD_TILES) * TILE:
                    val *= 3.0
                score = val / (1.0 + danger / 40.0) / (1.0 + d / (50 * TILE))
            if score > bests:
                best, bests = (x, y, bid), score
        return best

    def _defensive_bomb_target(self) -> Optional[Tuple[float, float, Optional[int]]]:
        """A cluster of enemy ground units attacking the base (or None)."""
        w = self.world
        cands = [t for t in (w.get(i) for i in self.threats)
                 if t is not None and t.alive and t.kind == "unit" and not t.is_air
                 and w.is_visible_to(t, self.pid)]
        best, bests, bpts = None, 0.0, []
        for c in cands:
            val, pts = self._cluster(cands, c.x, c.y, 2.5 * TILE)
            if val > bests:
                best, bests, bpts = c, val, pts
        if best is None or bests < 4.0:
            return None
        return (sum(e.x for e in bpts) / len(bpts), sum(e.y for e in bpts) / len(bpts), None)

    def _manage_bombers(self, threatened: bool) -> None:
        """Loaded, idle heavy helicopters fly bomb runs (they rearm on their own)."""
        w = self.world
        if self._storm_state() != "clear":
            return              # no air orders around a sandstorm (section 27)
        ferry_heli = self.ferry["heli"] if self.ferry is not None else None
        ready = []
        for h in self._heavies():
            if h.id == ferry_heli:
                continue
            if h.heli_mode != "bomber":
                # a leftover transport (a finished ferry, a loaded save): back
                # to bombing - the mode is switched on a heliport pad
                if h.carried is not None:
                    if h.order != "unload":
                        sx, sy = self.staging or self._compute_staging()
                        w.cmd_unload([h.id], sx, sy)
                elif h.landed:
                    w.cmd_set_heli_mode([h.id], "bomber")
                elif h.order in ("idle", "move", "guard") and \
                        w.nearest_rearm_pad(self.pid, h.x, h.y, h) is not None:
                    w.cmd_land([h.id])
                continue
            if h.order == "bomb" and h.bomb_phase == "approach" and h.hp < 0.45 * h.max_hp \
                    and not self.last_on:
                # shot up on the way in: turn back (the repair station fixes it; not in a last
                # stand: two damaged ones without a base took off and turned round for ever)
                bx, by = self._base_centre()
                w.cmd_move([h.id], bx, by)
                continue
            if h.carried is None and h.bombs >= h.bombs_max and (
                    h.order in ("idle", "move")
                    or (h.order == "land" and h.landed and h.rearm_state == "landed")):
                ready.append(h)
        if not ready:
            self.bomb_wait_t = None
            return
        if self.time - self.bomb_t < self.prof["bomb_pause"]:
            return
        group = ready[:{"easy": 1, "normal": 2}.get(self.difficulty, len(ready))]
        target = self._defensive_bomb_target() if threatened else None
        if target is None:
            target = self._bomb_target(group[0], len(group))
        if target is None:
            if self.bomb_wait_t is None:
                self.bomb_wait_t = self.time
            return
        self.bomb_wait_t = None
        x, y, tid = target
        ent = w.get(tid) if tid is not None else None
        if ent is not None and not w.is_visible_to(ent, self.pid):
            ent = None          # bomb the remembered spot
        n = w.cmd_bomb([h.id for h in group], x, y, ent.id if ent is not None else None)
        if n:
            self.bomb_t = self.time
            self.bomb_runs += n

    # -- gunships (section 84) ---------------------------------------------------
    def _airfield_due(self, c) -> bool:
        """The first airfield, or (section 89) a second one when the first cannot park all
        the planes wanted."""
        n = c.get("airfield", 0)
        if not data.building_available(self.faction, "airfield") or c["com_station"] <= 0 \
                or self.time < self.prof["airfield_after"]:
            return False
        want = self._plane_spots(int(self.prof.get("gunships", 0)),
                                 int(self.prof.get("fire_bombers", 0)))
        if n == 0:
            return want > 0
        return n == 1 and want > len(data.AIRFIELD_SPOTS) and c["science_center"] > 0 and \
            self.time >= self.prof["airfield_after"] + 2 * BIG_WAIT_S and \
            self.world.players[self.pid].oil > \
            1.5 * data.building_def(self.faction, "airfield").cost

    def _plane_spots(self, ships: int, bombers: int) -> int:
        """Apron spots that many gunships and Fire Bombers need."""
        return sum(n * data.unit_def("raiders", r).gunship.bay
                   for r, n in (("gunship", ships), ("bomber", bombers)))

    def _plane_fits(self, role: str, queued) -> bool:
        """Can every plane still land when one more ``role`` is built?"""
        n = {r: queued(r) + sum(1 for u in self.world.units_of(self.pid)
                                if u.alive and u.role == r) for r in ("gunship", "bomber")}
        n[role] += 1
        fields = sum(1 for b in self.world.buildings_of(self.pid)
                     if b.role == "airfield" and b.complete)
        return self._plane_spots(n["gunship"], n["bomber"]) <= \
            fields * len(data.AIRFIELD_SPOTS)

    def _gunships(self) -> list:
        return [u for u in self.world.units_of(self.pid)
                if u.alive and u.defn.gunship is not None and u.defn.bomber is None]

    def _sync_gunships(self) -> list:
        """Adopt new gunships, forget lost ones (a replacement waits)."""
        ships = self._gunships()
        ids = {u.id for u in ships}
        st = self.gs_stats
        for i in sorted(self.gs_ids - ids):
            st["lost"] += 1
            self.gs_jobs.pop(i, None)
            self.gs_next_t = self.time + 2.0 * self.prof["heavy_gap"]
        new = ids - self.gs_ids
        if new:
            st["built"] += len(new)
            if st["first_t"] < 0:
                st["first_t"] = self.time
        self.gs_ids = ids
        return ships

    def _train_gunship(self, reserve, defending, queued, free_producer) -> bool:
        """Keep ``gunships`` gunships at the airfield: the first one is saved for
        once the army stands, a further one comes from spare oil."""
        want = int(self.prof.get("gunships", 0))
        if want <= 0 or defending or not data.unit_available(self.faction, "gunship"):
            return False
        have = len(self._sync_gunships()) + queued("gunship")
        if self.prof["bomber_aim"] and sum(
                1 for u in self.world.units_of(self.pid) if u.alive and u.role == "bomber"
                ) < min(BOMBER_SAVED, self.prof["fire_bombers"]) and data.unit_available(self.faction, "bomber"):
            return False                # (section 133: first the cheaper planes)
        if have >= want or self.time < self.gs_next_t or \
                not self._save_for_big(self.prof["airfield_after"]):
            return False
        b = free_producer("gunship")
        if b is None or self.world.apron_problem(b, "gunship") or \
                not self._plane_fits("gunship", queued):
            return False
        cost = data.unit_def(self.faction, "gunship").cost
        spare = self.world.players[self.pid].oil - reserve
        if have == 0:
            if spare < cost:
                return True             # save up for the first one
        elif spare < cost + data.unit_def(self.faction, "gunship").gunship.refuel_cost:
            return False
        return bool(self.world.cmd_train(b.id, "gunship"))

    # -- Fire Bombers (section 89) ------------------------------------------------
    def _train_fire_bomber(self, reserve, defending, queued, free_producer) -> bool:
        """Keep ``fire_bombers`` Fire Bombers: the first one is saved for (section 133, normal
        and hard: the first ``BOMBER_SAVED``)."""
        want = int(self.prof.get("fire_bombers", 0))
        if want <= 0 or defending or not data.unit_available(self.faction, "bomber"):
            return False
        have = len(self._sync_fire_bombers()) + queued("bomber")
        if have >= want or self.time < self.fb_next_t or \
                not self._save_for_big(self.prof["airfield_after"]):
            return False
        b = free_producer("bomber")
        ud = data.unit_def(self.faction, "bomber")
        if b is None or self.world.apron_problem(b, "bomber") or \
                not self._plane_fits("bomber", queued):
            return False
        spare = self.world.players[self.pid].oil - reserve
        saved = BOMBER_SAVED if self.prof["bomber_aim"] else 1
        if spare < ud.cost + (ud.gunship.refuel_cost if have >= saved else 0):
            return have < saved         # save up for the first ones
        return bool(self.world.cmd_train(b.id, "bomber"))

    def _rescue_plane(self, u) -> None:
        """A plane that had to land in the open: home if the fuel lasts, else the nearest
        loaded harvester brings oil (section 97)."""
        w = self.world
        if u.gs_state != gunship.FIELD or u.gs_go or self.time < self.fb_rescue_t:
            return
        self.fb_rescue_t = self.time + 3.0
        home = gunship.nearest_airfield(w, u)
        if home is None:
            return
        need = _dist(u.x, u.y, *gunship.approach_point(home)) / u.defn.speed + 15.0
        if u.gs_fuel >= need:
            w.cmd_land([u.id])
            return
        crews = [h for h in w.units_of(self.pid) if w.can_fuel_plane(h, u)]
        if crews and not any(h.order == "fuel_plane" and h.fix_id == u.id for h in crews):
            h = min(crews, key=lambda e: (-(e.cargo >= 150), _dist(e.x, e.y, u.x, u.y), e.id))
            w.cmd_fuel_plane([h.id], u.id)

    def _sync_fire_bombers(self) -> list:
        planes = [u for u in self.world.units_of(self.pid)
                  if u.alive and u.defn.bomber is not None]
        ids = {u.id for u in planes}
        lost = len(self.fb_ids - ids)
        if lost:
            self.fb_stats["lost"] += lost
            self.fb_next_t = self.time + (BOMBER_GAP if self.prof["bomber_aim"] else
                                          2.0 * self.prof["heavy_gap"])
        self.fb_stats["built"] += len(ids - self.fb_ids)
        self.fb_ids = ids
        return planes

    def _air_guns(self, u, lost: bool = False) -> List[Tuple[float, float, float, float]]:
        """``(x, y, reach px, damage per second)`` against plane ``u`` of everything the AI
        knows that shoots at aircraft: known buildings, units seen within a minute.  From
        the weapons themselves, so it follows the stats files.  ``lost`` (section 126): and
        the aircraft that have left the place where they were seen (as long as they are
        remembered), wide about their base."""
        out = []

        def add(d, x, y, share=1.0, reach=0.0):
            dps = 0.0
            for name in d.weapons:
                wpn = data.WEAPONS[name]
                if wpn.targets_air and not wpn.naval_only:
                    reach = max(reach, wpn.range)
                    dps += share * wpn.damage * wpn.burst / max(0.1, wpn.cooldown) * \
                        data.damage_multiplier(wpn.warhead, u.armor)
            if dps > 0.0:
                if getattr(d, "fortify", None) is not None:
                    reach *= d.fortify.range_mult       # (a Longbow hits aircraft fortified)
                if getattr(d, "is_air", False):
                    reach += BOMBER_CHASED
                out.append((x, y, reach * TILE, dps))
        w = self.world
        for v in self.known_buildings.values():
            owner = w.players[v[8]] if len(v) > 8 and 0 <= v[8] < len(w.players) else None
            if owner is not None:
                add(data.building_def(owner.faction, v[0]), v[1], v[2])
        for v in self.seen_units.values():
            if len(v) >= 5 and v[2] is not None and self.time - v[1] < 60.0 and \
                    (v[4], v[0]) in data.UNITS:
                add(data.unit_def(v[4], v[0]), v[2], v[3])
        dps, reach = BOMBER_UNSEEN
        for uid, v in self.seen_units.items() if lost else ():
            e = w.get(uid)
            if e is not None and e.alive and e.is_air and len(v) >= 5 and \
                    (v[2] is None or self.time - v[1] >= 60.0) and \
                    (v[4], v[0]) in data.UNITS:
                add(data.unit_def(v[4], v[0]), *(self._enemy_spots().get(e.owner) or
                                                 self._enemy_base()), BOMBER_FLYERS, reach)
        out += [(x, y, reach * TILE, dps) for x, y in self._enemy_bases()]
        return out

    def _plane_risk(self, u, x: float, y: float, guns) -> float:
        """Share of its hp plane ``u`` is likely to lose on a run over (x, y): each gun fires
        while the flight there and a little beyond is within its reach."""
        ln = max(1.0, _dist(u.x, u.y, x, y))
        dx, dy = (x - u.x) / ln, (y - u.y) / ln
        end = ln + BOMBER_OVERSHOOT * TILE
        lost = 0.0
        for gx, gy, r, dps in guns:
            along = (gx - u.x) * dx + (gy - u.y) * dy
            off2 = (gx - u.x) ** 2 + (gy - u.y) ** 2 - along * along
            if off2 < r * r:
                half = math.sqrt(r * r - off2)
                lost += dps * max(0.0, min(end, along + half) - max(0.0, along - half))
        return lost / max(1.0, u.defn.speed) / max(1.0, u.hp)

    def _bomber_limit(self) -> float:
        waited = 0.0 if self.fb_wait_t is None else self.time - self.fb_wait_t
        return BOMBER_RISK[self.difficulty] * (
            1.0 + BOMBER_PATIENCE * min(1.0, waited / BOMB_PATIENCE))

    def _fire_bomber_target(self, u, threatened: bool, near=None):
        """``(x, y, angle, kind)`` of the best run for ``u``: the most valuable group of
        enemy ground units in sight whose air defence is acceptable; the line lies along
        the group, a moving one is led.  ``near`` (x, y): on the way there, only a group
        about there and ahead.  None: no such group."""
        if self.prof.get("bomber_aim"):
            return self._best_run(u, threatened, near)[0]
        w = self.world
        foes = [e for e in w.entities.values()
                if e.alive and e.kind == "unit" and not e.is_air and not e.defn.is_object
                and not e.defn.naval and e.carried_by is None and w.hostile(e.owner, self.pid)
                and w.is_visible_to(e, self.pid)]
        limit = self._bomber_limit()
        guns = self._air_guns(u)
        r = BOMBER_GROUP * TILE
        best, bests = None, 0.0
        for c in foes:
            group = [e for e in foes if _dist(e.x, e.y, c.x, c.y) <= r]
            hard = sum(e.defn.cost for e in group if e.armor in ("medium", "heavy"))
            worth = sum(e.defn.cost for e in group)
            gx = sum(e.x for e in group) / len(group)
            gy = sum(e.y for e in group) / len(group)
            home = threatened and _dist(gx, gy, *self._base_centre()) < 22 * TILE
            if worth < BOMBER_WORTH * (0.5 if home else 1.0) or (
                    len(group) == 1 and not home and worth < BOMBER_LONE):
                continue
            # where it will be
            lead = min(BOMBER_LEAD_S, _dist(gx, gy, u.x, u.y) / u.defn.speed) / len(group)
            for e in group:
                if e.moving:
                    gx += math.cos(e.angle) * e.defn.speed * lead
                    gy += math.sin(e.angle) * e.defn.speed * lead
            if near is not None and (
                    _dist(gx, gy, *near) > BOMBER_FOLLOW * TILE or
                    abs(angdiff(math.atan2(gy - u.y, gx - u.x), u.angle)) > BOMBER_AHEAD):
                continue
            # not on top of the own troops
            if any(v.alive and not v.is_air and _dist(v.x, v.y, gx, gy) < 2.5 * TILE
                   for v in w.units_of(self.pid)):
                continue
            risk = self._plane_risk(u, gx, gy, guns)
            if risk > limit * (BOMBER_RISK_HOME if home else 1.0):
                continue
            score = worth * (1.6 if home else 1.0) / (1.0 + 2.0 * risk) / \
                (1.0 + _dist(gx, gy, u.x, u.y) / (60 * TILE))
            if score <= bests:
                continue
            # the line along the group: its main axis, flown away from the plane
            sxx = sum((e.x - gx) ** 2 for e in group)
            syy = sum((e.y - gy) ** 2 for e in group)
            sxy = sum((e.x - gx) * (e.y - gy) for e in group)
            ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy) if sxx + syy > TILE * TILE else \
                math.atan2(gy - u.y, gx - u.x)
            if math.cos(ang) * (gx - u.x) + math.sin(ang) * (gy - u.y) < 0.0:
                ang += math.pi
            if near is not None:        # (no loop to line up among the enemies)
                ang = math.atan2(gy - u.y, gx - u.x)
            want = "guns" if hard >= 0.5 * worth else "barrels"
            if gunship.load_of(u, want) <= 0:
                want = "barrels" if want == "guns" else "guns"
            best, bests = (gx, gy, ang, want), score
        return best

    def _fire_bomber_rig(self, u):
        """Without a group for a while: barrels onto a known enemy oil rig."""
        if u.bombs <= 0:
            return None
        best, bestd = None, None
        guns, limit = self._air_guns(u), self._bomber_limit()
        for bid in sorted(self.known_buildings):
            v = self.known_buildings[bid]
            if v[0] != "oil_rig" or self._plane_risk(u, v[1], v[2], guns) > limit:
                continue
            d = _dist(v[1], v[2], u.x, u.y)
            if bestd is None or d < bestd:
                best, bestd = (v[1], v[2], math.atan2(v[2] - u.y, v[1] - u.x), "barrels"), d
        return best

    # -- where a run pays (section 126) --------------------------------------------
    def _run_marks(self, u, kind: str) -> list:
        """What a ``kind`` run can hit as far as the AI knows: the enemy's ground units in
        sight, each where it will be when the plane is there, and his known buildings.
        ``(x, y, half width, half height, oil per hp, hp, armour, drift px, moving, rig)``"""
        w = self.world
        v = u.defn.speed
        # (the rounds strike ahead of the plane; the barrels take a moment to fall)
        off = BOMBER_START_S if u.gs_state == gunship.PARKED else 0.0
        off -= u.defn.bomber.gun_lead * TILE / v if kind == "guns" else 0.0
        out = []
        for e in w.entities.values():
            if not e.alive or e.kind != "unit" or e.is_air or e.defn.is_object or \
                    e.defn.naval or e.carried_by is not None or \
                    not w.hostile(e.owner, self.pid) or not w.is_visible_to(e, self.pid):
                continue
            t = max(0.0, off + _dist(u.x, u.y, e.x, e.y) / v)
            x, y, go = e.x, e.y, 0.0
            if e.moving:
                go = e.defn.speed * min(t, BOMBER_LEAD_S)
                x, y = x + math.cos(e.angle) * go, y + math.sin(e.angle) * go
            out.append((x, y, 0.0, 0.0, e.defn.cost / e.max_hp, e.hp, e.armor,
                        BOMBER_DRIFT[bool(e.moving)] * e.defn.speed * t, bool(e.moving), False))
        for bid in sorted(self.known_buildings):
            b = self.known_buildings[bid]
            pid = self._kb_owner(bid, b)
            if pid is None or not 0 <= pid < len(w.players) or w.players[pid].defeated or \
                    not w.hostile(pid, self.pid):
                continue
            d = data.building_def(w.players[pid].faction, b[0])
            e = w.get(bid)
            hp = e.hp if e is not None and w.is_visible_to(e, self.pid) else d.hp
            rig = bool(d.requires_oil_field)
            if d.cost > 0:
                out.append((b[1], b[2], b[5] * TILE / 2.0, b[6] * TILE / 2.0,
                            d.cost * (BOMBER_RIG if rig else 1.0) / d.hp, hp, "building",
                            0.0, False, rig))
        return out

    def _run_harm(self, u, kind: str, x: float, y: float, ang: float,
                  marks) -> Tuple[float, int]:
        """``(damage in oil, targets)`` to expect of a ``kind`` run along the line through (x, y)
        in direction ``ang``, from the reach and damage of the weapon itself.  A building or
        a dear unit counts as two targets."""
        b = u.defn.bomber
        wpn = data.WEAPONS[b.gun if kind == "guns" else b.barrel]
        half = b.length_px(kind) / 2.0
        per_px = (u.defn.ammo if kind == "guns" else b.barrels) / (2.0 * half)
        shot = per_px * wpn.damage * u.damage_for(wpn) * BOMBER_NEAR_HIT
        fire = wpn.fire
        hot = long = 0.0
        if fire is not None:
            hot = self.world.fire_factor(self.pid, "fire_damage_mult")
            long = self.world.fire_factor(self.pid, "fire_duration_mult")
        c, s = math.cos(ang), math.sin(ang)
        far = wpn.splash if fire is None else max(wpn.splash, fire.radius_px)

        def chance(off, reach, drift):
            # ... that a target ``off`` px away, give or take ``drift``, is within ``reach``
            if drift < 1.0:
                return 1.0 if off <= reach else 0.0
            return max(0.0, min(off + drift, reach) - max(off - drift, -reach)) / (2.0 * drift)
        total, n = 0.0, 0
        for mx, my, hw, hh, price, hp, armor, drift, moving, rig in marks:
            along = abs((mx - x) * c + (my - y) * s)
            off = abs((my - y) * c - (mx - x) * s)
            wide, deep = abs(c) * hw + abs(s) * hh, abs(s) * hw + abs(c) * hh
            if off > deep + far + drift or along > half + wide + far + drift:
                continue
            r = wide + 0.8 * wpn.splash
            way = min(half, along + r) - max(-half, along - r)
            hit = burn = 0.0
            p = q = chance(off, deep + wpn.splash, drift) * chance(along, half + r, drift)
            if way > 0.0:
                hit = way * shot * data.damage_multiplier(wpn.warhead, armor)
            if fire is not None:
                r = wide + fire.radius_px
                heat = min(data.FIRE_STACK_CAP,
                           (min(half, along + r) - max(-half, along - r)) * per_px)
                if heat > 0.0:
                    q = chance(off, deep + fire.radius_px, drift) * \
                        chance(along, half + r, drift)
                    burn = data.FIRE_DPS.get(armor, 0.0) * heat * hot * (
                        fire.duration * long if armor == "building" else BOMBER_IN_FIRE[moving])
                if rig and off <= deep and along < half:
                    hit += data.RIG_BURN_DPS * data.RIG_FIRE.duration * hot * long
            got = 0.0
            for part, dmg in ((p, hit + burn), (q - p, burn)):
                got += part * (hp * BOMBER_KILL if dmg >= hp else
                               dmg * (BOMBER_HURT if armor == "building" else 1.0))
            if got > 0.0:
                n += 2 if armor == "building" or price * hp >= BOMBER_LONE else 1
                total += price * got
        return total, n

    def _run_start(self, u, kind: str) -> float:
        """px before the middle of its line at which a ``kind`` run begins."""
        b = u.defn.bomber
        return b.length_px(kind) / 2.0 + (b.gun_lead * TILE if kind == "guns" else
                                          0.8 * u.defn.speed * data.BOMB_FALL_TIME)

    def _run_lines(self, u, kind: str, marks, near) -> list:
        """``(x, y, angle, marks about there)`` of the runs worth a look: from the plane
        straight over the richest spots, along the group there, and through two targets."""
        rich = []
        for i, m in enumerate(marks):
            if near is not None and _dist(m[0], m[1], *near) > BOMBER_FOLLOW * TILE:
                continue
            about = [o for o in marks if _dist(o[0], o[1], m[0], m[1]) <= 8 * TILE]
            worth = sum(o[4] * o[5] for o in about
                        if _dist(o[0], o[1], m[0], m[1]) <= BOMBER_GROUP * TILE)
            rich.append((-worth / (1.0 + _dist(m[0], m[1], u.x, u.y) / (60 * TILE)), i, about))
        rich.sort(key=lambda v: v[:2])
        out, taken = [], []
        for _, i, about in rich:
            m = marks[i]
            if len(taken) >= BOMBER_SPOTS:
                break
            if any(_dist(m[0], m[1], *t) < 1.5 * TILE for t in taken):
                continue
            taken.append(m[:2])
            group = [o for o in about if _dist(o[0], o[1], m[0], m[1]) <= BOMBER_GROUP * TILE]
            gx = sum(o[0] for o in group) / len(group)
            gy = sum(o[1] for o in group) / len(group)
            for x, y in ((gx, gy), (m[0], m[1])):
                d = max(1.0, _dist(u.x, u.y, x, y))
                ang = math.atan2(y - u.y, x - u.x)
                if near is not None:
                    # no loop to line up among the enemies: it only turns a little, and what is
                    # too close for the middle of the line is hit by its beginning
                    if abs(angdiff(ang, u.angle)) > (BOMBER_AHEAD if d > BOMBER_EYES * TILE
                                                     else BOMBER_STRAIGHT):
                        continue
                    k = max(1.0, (self._run_start(u, kind) + BOMBER_SETTLE * TILE) / d)
                    x, y = u.x + (x - u.x) * k, u.y + (y - u.y) * k
                    if k > 1.0 and self.world.clamp_point(x, y) != (x, y):
                        continue
                out.append((x, y, ang, about))
            if near is not None or len(group) < 2 and len(about) < 2:
                continue
            sxx = sum((o[0] - gx) ** 2 for o in group)
            syy = sum((o[1] - gy) ** 2 for o in group)
            sxy = sum((o[0] - gx) * (o[1] - gy) for o in group)
            lines = [(gx, gy, 0.5 * math.atan2(2.0 * sxy, sxx - syy))] \
                if sxx + syy > TILE * TILE else []
            lines += [((m[0] + o[0]) / 2.0, (m[1] + o[1]) / 2.0, math.atan2(o[1] - m[1], o[0] - m[0]))
                      for o in sorted(about, key=lambda o: -o[4] * o[5])[:4] if o is not m]
            for x, y, ang in lines:         # (flown away from the plane)
                if math.cos(ang) * (x - u.x) + math.sin(ang) * (y - u.y) < 0.0:
                    ang += math.pi
                out.append((x, y, ang, about))
        return out

    def _own_ground(self, u) -> list:
        """Where the own and allied ground units are and will be when ``u`` gets there."""
        w = self.world
        out = []
        for e in w.entities.values():
            if e.alive and e.kind == "unit" and not e.is_air and e.carried_by is None and \
                    w.allied(e.owner, self.pid):
                out.append((e.x, e.y))
                if e.moving:
                    go = e.defn.speed * min(BOMBER_LEAD_S, _dist(e.x, e.y, u.x, u.y) / u.defn.speed)
                    out.append((e.x + math.cos(e.angle) * go, e.y + math.sin(e.angle) * go))
        return out

    def _burns_own(self, u, x: float, y: float, ang: float, own) -> bool:
        """Would barrels along that line burn own troops (the fire makes no difference)?"""
        half = u.defn.bomber.length_px("barrels") / 2.0
        c, s = math.cos(ang), math.sin(ang)
        return any(math.hypot(max(0.0, abs((ox - x) * c + (oy - y) * s) - half),
                              (oy - y) * c - (ox - x) * s) < BOMBER_OWN * TILE for ox, oy in own)

    def _route_guns(self, u) -> list:
        """``_air_guns``, but what is known to stand in an enemy base takes the place of what
        it is assumed to have."""
        guns = self._air_guns(u, True)
        bases = self._enemy_bases()
        known = guns[:len(guns) - len(bases)]
        dps, reach = BOMBER_UNSEEN
        for x, y in bases:
            rest = dps - sum(g[3] for g in known if _dist(g[0], g[1], x, y) < reach * TILE)
            if rest > 0.0:
                known.append((x, y, reach * TILE, rest))
        return known

    def _route_risk(self, u, x: float, y: float, ang: float, kind: str, guns,
                    near: bool = False) -> float:
        """Share of its hp ``u`` is likely to lose on a whole flight: to the point where it
        lines up (``near``: it has), along the line and home again.  Every gun it comes by
        has its first salvo ready."""
        c, s = math.cos(ang), math.sin(ang)
        back = self._run_start(u, kind) + u.defn.bomber.line_up * TILE
        over = u.defn.bomber.length_px(kind) / 2.0 + 2.0 * TILE
        way = [(u.x, u.y), (x + over * c, y + over * s)]
        if not near:
            way.insert(1, (x - back * c, y - back * s))
        home = gunship.nearest_airfield(self.world, u)
        if home is not None:
            way.append(gunship.approach_point(home))
        legs = []
        for (ax, ay), (ex, ey) in zip(way, way[1:]):
            ln = max(1.0, _dist(ax, ay, ex, ey))
            legs.append((ax, ay, (ex - ax) / ln, (ey - ay) / ln, ln))
        lost = 0.0
        for gx, gy, r, dps in guns:
            px = 0.0
            for ax, ay, dx, dy, ln in legs:
                along = (gx - ax) * dx + (gy - ay) * dy
                off2 = (gx - ax) ** 2 + (gy - ay) ** 2 - along * along
                if off2 < r * r:
                    half = math.sqrt(r * r - off2)
                    px += max(0.0, min(ln, along + half) - max(0.0, along - half))
            if px > 0.0:
                lost += dps * (px / u.defn.speed + BOMBER_SALVO)
        return lost / max(1.0, u.hp)

    def _wing_share(self, u, x: float, y: float) -> float:
        """Share of the enemy's fire ``u`` draws on a run at (x, y) with the planes that attack
        about there, too (section 133); the parked ones that are ready start with it."""
        mates = self.fb_wing if u.gs_state == gunship.PARKED else 0
        for v in self.world.units_of(self.pid):
            if v.id != u.id and v.alive and v.defn.bomber is not None and v.gs_run and \
                    _dist(v.gs_run_pos[0], v.gs_run_pos[1], x, y) < BOMBER_WING * TILE:
                mates += 1
        return 1.0 / (1.0 + BOMBER_COVER * mates)

    def _wingman(self, u, lead, i: int) -> Optional[tuple]:
        """The run ``(run, damage)`` of a plane that starts with the ``lead`` run: beside its line
        or along it.  Every other plane rather strafes with its guns."""
        x, y, ang = lead[:3]
        own, best, bests, bestd = self._own_ground(u), None, 0.0, 0.0
        for kind in gunship.RUN_KINDS:
            if gunship.load_of(u, kind) <= 0:
                continue
            marks = self._run_marks(u, kind)
            for side in (0.0, 2.0, -2.0, 4.0, -4.0):
                px = x - math.sin(ang) * side * TILE
                py = y + math.cos(ang) * side * TILE
                harm = self._run_harm(u, kind, px, py, ang, marks)[0]
                worth = harm * (BOMBER_STRAFE if kind == "guns" and i % 2 else 1.0)
                if harm < BOMBER_GAIN_MORE or worth <= bests or self.world.clamp_point(
                        px, py) != (px, py) or (
                        kind == "barrels" and self._burns_own(u, px, py, ang, own)):
                    continue
                best, bests, bestd = (px, py, ang, kind), worth, harm
        return None if best is None else (best, bestd)

    def _back_risk(self, u, guns) -> float:
        """The danger ``u`` is in anyway, when it turns back at once."""
        return self._route_risk(u, u.x, u.y, u.angle, "barrels", guns, True)

    @staticmethod
    def _plane_price(u, risk: float, back: float = 0.0) -> float:
        """What a flight with ``risk`` costs on average (oil), more than turning back with
        the risk ``back``: a little is repaired cheaply, from about its whole hp on the plane
        is gone."""
        return u.defn.cost * max(0.0, min(1.0, risk) ** 2 - min(1.0, back) ** 2)

    def _best_run(self, u, threatened: bool, near=None, ahead: bool = False,
                  kinds=gunship.RUN_KINDS) -> tuple:
        """``(run, damage)``: the run ``(x, y, angle, kind)`` that pays most, the danger for
        the plane taken off, and the damage in oil to expect; ``(None, 0.0)``: none pays.
        ``near``: the target of a plane on its way, only what lies about there and can be hit
        without a loop; ``ahead``: only what does not lie behind it."""
        w = self.world
        parked = u.gs_state == gunship.PARKED
        waited = 0.0 if self.fb_wait_t is None else self.time - self.fb_wait_t
        guns, limit = self._route_guns(u), self._bomber_limit() * BOMBER_ROUND_TRIP
        own = self._own_ground(u)
        bx, by = self._base_centre()
        back = 0.0 if parked else self._back_risk(u, guns)
        best, bests, bestd = None, 0.0, 0.0
        for kind in kinds:
            if gunship.load_of(u, kind) <= 0:
                continue
            marks = self._run_marks(u, kind)
            if parked and waited < self.prof["bomber_wait"]:
                marks = [m for m in marks if m[6] != "building"]
            for x, y, ang, about in self._run_lines(u, kind, marks, near):
                if ahead and abs(angdiff(math.atan2(y - u.y, x - u.x), u.angle)) > BOMBER_TURN:
                    continue
                home = threatened and _dist(x, y, bx, by) < 22 * TILE
                # (out already and the last line flown: the refuel is due anyway)
                spent = not parked and near is None and not ahead
                least = (BOMBER_GAIN if parked else BOMBER_GAIN_MORE if spent else
                         BOMBER_GAIN_AIR) * (0.5 if home else 1.0)
                harm, n = self._run_harm(u, kind, x, y, ang, about)
                if harm < least or n < 2 and near is None and not home and not spent:
                    continue                # (n: not for a single cheap unit)
                # far away or with a turn into the line it comes later
                late = (1.0 + _dist(x, y, u.x, u.y) / (60 * TILE)) * (
                    1.0 + 0.15 * abs(angdiff(ang, math.atan2(y - u.y, x - u.x))))
                gain = harm * (1.6 if home else 1.0)
                if gain / late <= 1.02 * bests:     # (the first line of a group is its middle)
                    continue
                risk = self._route_risk(u, x, y, ang, kind, guns, near is not None) * \
                    self._wing_share(u, x, y)
                pays = gain - self._plane_price(u, risk, back)
                if pays < least or pays / late <= 1.02 * bests or \
                        risk - back > limit * (BOMBER_RISK_HOME if home else 1.0):
                    continue
                if kind == "barrels" and self._burns_own(u, x, y, ang, own):
                    continue
                best, bests, bestd = (x, y, ang, kind), pays / late, harm
        return best, bestd

    def _fly_run(self, u, run, worth: float = 0.0) -> bool:
        """Order ``run`` (x, y, angle, kind) and remember where its target is and what the
        run is worth."""
        x, y, ang, kind = run
        if not self.world.cmd_bomber_run([u.id], kind, x, y, ang):
            return False
        self.fb_goals[u.id] = [x, y, worth]
        return True

    def _follow_run(self, u, threatened: bool) -> None:
        """A plane on its way (section 126) aims at where its target is now.  As long as it sees
        none it holds its fire; with nothing at the place either it takes another target or
        flies home with its load."""
        w = self.world
        x, y = u.gs_run_pos
        goal = self.fb_goals.setdefault(u.id, [x, y, BOMBER_GAIN])
        harm = self._run_harm(u, u.gs_run, x, y, u.gs_run_dir, self._run_marks(u, u.gs_run))[0]
        if u.gs_run == "barrels" and self._burns_own(u, x, y, u.gs_run_dir, self._own_ground(u)):
            harm = 0.0
        # (one sent to strafe does not change to its barrels on the way, section 133)
        run, more = self._best_run(u, threatened, (x, y), kinds=(
            "guns",) if u.gs_run == "guns" else gunship.RUN_KINDS)
        if run is not None and more >= harm and _dist(run[0], run[1], x, y) > TILE:
            self._fly_run(u, run, more)
            return
        d = _dist(u.x, u.y, goal[0], goal[1])
        ang = math.atan2(goal[1] - u.y, goal[0] - u.x)
        step = self.prof["think"] * u.defn.speed        # (it flies this far between two looks)
        start = self._run_start(u, u.gs_run) + BOMBER_SETTLE * TILE
        if d > max(BOMBER_REAIM * TILE, start + 2.0 * step):
            # (more danger on the way than its damage is worth, as far as is known by now)
            guns = self._route_guns(u)
            if self._plane_price(u, self._route_risk(u, x, y, u.gs_run_dir, u.gs_run, guns) *
                                 self._wing_share(u, x, y),
                                 self._back_risk(u, guns)) > BOMBER_NERVE * max(harm, goal[2]):
                w.cmd_rearm([u.id])
                self.fb_backs += 1
                self.fb_rest_t = self.time + min(BOMBER_REST[1], BOMBER_REST[0] * self.fb_backs)
                self.fb_stats["retreats"] += 1
            elif harm < BOMBER_GAIN_AIR:
                run, more = self._best_run(u, threatened, ahead=True)
                if run is not None:         # it moved on, or there is something better ahead
                    self._fly_run(u, run, more)
            return
        if harm >= BOMBER_GAIN_AIR:
            return
        if d > BOMBER_BLIND * TILE and abs(angdiff(ang, u.angle)) < 1.0:
            # nothing in sight yet: on to the place, the line begins farther on
            if _dist(u.x, u.y, x, y) < start + 2.0 * step:
                k = start + 3.0 * step
                w.cmd_bomber_run([u.id], u.gs_run, u.x + math.cos(ang) * k,
                                 u.y + math.sin(ang) * k, ang)
            return
        run, more = self._best_run(u, threatened)
        if run is None or not self._fly_run(u, run, more):
            w.cmd_rearm([u.id])
            self.fb_stats["retreats"] += 1

    def _reaim_bomber(self, u, threatened: bool) -> None:
        """The group moves on while the plane is on its way: aim at where it is now, or turn
        back when what was seen meanwhile makes the run too dangerous."""
        x, y = u.gs_run_pos
        if self.prof.get("bomber_aim"):
            self._follow_run(u, threatened)
            return
        if _dist(u.x, u.y, x, y) < BOMBER_REAIM * TILE:
            return
        got = self._fire_bomber_target(u, threatened, (x, y))
        if got is not None:
            if _dist(got[0], got[1], x, y) > TILE:
                self.world.cmd_bomber_run([u.id], u.gs_run, *got[:3])
        elif self._plane_risk(u, x, y, self._air_guns(u)) > \
                BOMBER_RISK[self.difficulty] * BOMBER_RISK_HOME:
            self.world.cmd_rearm([u.id])
            self.fb_stats["retreats"] += 1

    def _manage_fire_bombers(self, threatened: bool) -> None:
        """Order attack runs (section 89); home when shot up, before a storm or when
        there is nothing to attack.  They return by themselves with both loads spent."""
        w = self.world
        planes = self._sync_fire_bombers()
        if not planes:
            self.fb_wait_t = None
            return
        now = self.time
        clear = self._storm_state() == "clear"
        look = clear and now >= self.fb_look_t
        aim = bool(self.prof.get("bomber_aim"))
        searched = False
        self.fb_goals = {u.id: self.fb_goals[u.id] for u in planes
                         if u.gs_run and u.id in self.fb_goals}
        if look:
            self.fb_look_t = now + BOMBER_LOOK
        ready = [u for u in planes if aim and u.gs_state == gunship.PARKED and not u.gs_go
                 and not u.gs_run and u.hp >= GUNSHIP_READY_HP * u.max_hp]
        ready = ready[:int(w.players[self.pid].oil // planes[0].defn.gunship.refuel_cost)]
        self.fb_wing = max(0, len(ready) - 1)
        for u in planes:
            self._rescue_plane(u)
            if u.gs_run and u.gs_run_phase == "attack":
                self.fb_backs = 0
            if not clear:
                if u.gs_state == gunship.AIR or u.gs_go:
                    w.cmd_rearm([u.id])
                    u.gs_go = False
                continue
            if u.gs_state == gunship.AIR and u.hp < self.prof["gunship_hp"] * u.max_hp \
                    and u.gs_run_phase != "attack":
                w.cmd_rearm([u.id])
                self.fb_stats["retreats"] += 1
                continue
            if u.gs_run and u.gs_state == gunship.AIR and (look or aim and _dist(
                    u.x, u.y, *u.gs_run_pos) < BOMBER_EYES * TILE) and \
                    u.gs_run_phase != "attack" and gunship.load_of(u, u.gs_run) > 0:
                self._reaim_bomber(u, threatened)
                continue
            if u.gs_run or u.gs_state not in (gunship.PARKED, gunship.AIR) or not (
                    look or aim and u.gs_state == gunship.AIR):
                continue
            parked = u.gs_state == gunship.PARKED
            if parked and (u.gs_go or u.hp < GUNSHIP_READY_HP * u.max_hp or
                           w.players[self.pid].oil < u.defn.gunship.refuel_cost):
                continue
            if parked and aim:
                if now < self.fb_rest_t and not threatened:
                    continue                # (what drove the last one home is still about)
                if searched:
                    continue                # one search per look: the next plane has its turn soon
                searched = True
            worth = 0.0
            if aim:
                got, worth = self._best_run(u, threatened)
            else:
                got = self._fire_bomber_target(u, threatened)
            if got is None:
                if self.fb_wait_t is None:
                    self.fb_wait_t = now
                if parked and not aim and now - self.fb_wait_t >= BOMBER_RIG_AFTER:
                    got = self._fire_bomber_rig(u)
            if got is None:
                if not parked:
                    w.cmd_rearm([u.id])
                continue
            kind = got[3]
            if self._fly_run(u, got, worth):
                self.fb_wait_t = None
                self.fb_stats["gun_runs" if kind == "guns" else "barrel_runs"] += 1
                if parked and aim:      # section 133: the others that are ready come with it
                    for i, v in enumerate([v for v in ready if v is not u], 1):
                        more = self._wingman(v, got, i)
                        if more is not None and self._fly_run(v, *more):
                            self.fb_stats["gun_runs" if more[0][3] == "guns" else
                                          "barrel_runs"] += 1

    def _gunship_threat(self) -> Optional[Tuple[float, float]]:
        """Centre of the ground attackers at the base (the one nearest to it)."""
        w = self.world
        bx, by = self._base_centre()
        pts = [t for t in (w.get(i) for i in self.threats)
               if t is not None and t.alive and t.kind == "unit" and not t.is_air
               and w.is_visible_to(t, self.pid)]
        if not pts:
            return None
        t = min(pts, key=lambda e: (_dist(e.x, e.y, bx, by), e.id))
        return t.x, t.y

    def _gunship_target(self, u) -> Optional[list]:
        """``[building id, x, y]`` for a sortie: the most valuable known enemy
        building whose air defence stays below the limit (patience raises it, an
        own wave there halves it and makes the target better)."""
        limit = self.prof["bomb_danger"] * GUNSHIP_DANGER
        if self.gs_wait_t is not None:
            limit *= 1.0 + min(1.0, (self.time - self.gs_wait_t) / BOMB_PATIENCE)
        now = self.time
        self.gs_tried = [t for t in self.gs_tried if now - t[2] < GUNSHIP_RETRY]
        taken = [j for i, j in self.gs_jobs.items() if i != u.id]
        best = None
        bests = 0.0
        for bid in sorted(self.known_buildings):
            v = self.known_buildings[bid]
            x, y = v[1], v[2]
            if any(_dist(x, y, t[0], t[1]) < 4 * TILE for t in self.gs_tried):
                continue
            danger = self._air_danger(x, y, u.x, u.y)
            escorted = self._escorted(x, y)
            if escorted:
                danger *= 0.5
            if danger > limit:
                continue
            val = BOMB_TARGET_VALUE.get(v[0], 2.0) * (1.8 if escorted else 1.0)
            if any(_dist(x, y, j[1], j[2]) < 6 * TILE for j in taken):
                val *= 1.3              # (two gunships together)
            score = val / (1.0 + danger / 40.0) / (1.0 + _dist(x, y, u.x, u.y) / (60 * TILE))
            if score > bests:
                best, bests = [int(bid), float(x), float(y)], score
        return best

    def _manage_gunships(self, threatened: bool) -> None:
        """Fly the gunships (section 84): over attackers of the base, else a sortie
        over an enemy building; home to be repaired when shot up or without a target.
        They turn back for fuel and ammunition by themselves and then resume."""
        w = self.world
        ships = self._sync_gunships()
        if not ships:
            self.gs_jobs = {}
            self.gs_wait_t = None
            return
        if self._storm_state() != "clear":
            for u in ships:             # home before the storm; nobody takes off
                if u.gs_state == gunship.AIR or u.gs_go:
                    w.cmd_rearm([u.id])
                    u.gs_go = False
                self.gs_jobs.pop(u.id, None)
            return
        now = self.time
        fuel_oil = ships[0].defn.gunship.refuel_cost
        threat = self._gunship_threat() if threatened else None
        for u in ships:
            self._rescue_plane(u)
            st = u.gs_state
            job = self.gs_jobs.get(u.id)
            if st == gunship.AIR and u.hp < self.prof["gunship_hp"] * u.max_hp:
                w.cmd_rearm([u.id])         # (repaired at the airfield)
                if job is not None and job[0] != -1:
                    self.gs_tried.append([job[1], job[2], now])     # better defended than known
                self.gs_jobs.pop(u.id, None)
                self.gs_stats["retreats"] += 1
                continue
            if st not in (gunship.PARKED, gunship.AIR):
                continue
            if st == gunship.PARKED and (u.gs_go or u.hp < GUNSHIP_READY_HP * u.max_hp):
                continue
            if threat is not None:
                if job is None or job[0] != -1:
                    self.gs_stats["defences"] += 1
                if job is None or job[0] != -1 or st == gunship.PARKED or \
                        _dist(job[1], job[2], *threat) > 3 * TILE:
                    self.gs_jobs[u.id] = [-1, threat[0], threat[1], now]
                    w.cmd_move([u.id], *threat)
                continue
            if job is not None and st == gunship.AIR:
                on_station = _dist(u.x, u.y, job[1], job[2]) <= 15 * TILE
                gone = job[0] == -1 or job[0] not in self.known_buildings
                if not gone and (now - job[3] < GUNSHIP_JOB_S or not on_station):
                    continue
                if not gone:
                    self.gs_tried.append([job[1], job[2], now])     # enough there for now
            self.gs_jobs.pop(u.id, None)
            if st == gunship.PARKED and w.players[self.pid].oil < fuel_oil + GUNSHIP_SPARE:
                continue                    # (no oil for the refuel afterwards)
            got = self._gunship_target(u)
            if got is None:
                if self.gs_wait_t is None:
                    self.gs_wait_t = now
                if st == gunship.AIR:
                    w.cmd_rearm([u.id])
                continue
            self.gs_wait_t = None
            self.gs_jobs[u.id] = got + [now]
            self.gs_stats["sorties"] += 1
            w.cmd_move([u.id], got[1], got[2])

    # -- ferry flights -----------------------------------------------------
    def _ferry_dest(self) -> Optional[Tuple[float, float]]:
        """Drop point a few tiles behind the attack wave (None: no wave)."""
        ground = [u for u in self._wave_units() if not u.is_air]
        if len(ground) < 3:
            return None
        cx = sum(u.x for u in ground) / len(ground)
        cy = sum(u.y for u in ground) / len(ground)
        sx, sy = self.staging or self._compute_staging()
        d = _dist(cx, cy, sx, sy)
        if d < FERRY_MIN_TILES * TILE:
            return None
        k = min(1.0, 5 * TILE / d)
        return self._snap(cx + (sx - cx) * k, cy + (sy - cy) * k)

    def _manage_ferry(self) -> None:
        """A heavy helicopter flies a fresh vehicle from home to a distant wave."""
        storm = self._storm_state()
        if storm != "clear":
            # sandstorm (section 27): a ferry on its way sets the vehicle down
            # before the storm hits (or is called off); none starts meanwhile
            f = self.ferry
            if f is not None:
                h = self.world.get(f["heli"])
                f["t"] = self.time          # (the timeout pauses)
                if h is None or not h.alive:
                    self.ferry = None
                elif storm == "warning" and h.carried is None:
                    self._end_ferry(h)
                elif storm == "warning" and h.order != "unload" \
                        and not getattr(h, "storm_grounded", False):
                    spot = (h.x, h.y) if self.world.landing_spot(h.x, h.y, h) is not None \
                        else self._safe_drop(h)
                    if spot is not None:
                        self.world.cmd_unload([h.id], spot[0], spot[1])
                elif h.carried is None:
                    self._end_ferry(h)
            return
        if self.ferry is not None:
            self._drive_ferry(self.ferry)
            return
        if not self.prof["ferry"]:
            return
        dest = self._ferry_dest()
        if dest is None:
            return
        w = self.world
        helis = [h for h in self._heavies() if h.heli_mode == "bomber" and h.carried is None
                 and (h.order == "idle" or (h.order == "land" and h.landed))
                 and h.bombs >= h.bombs_max and h.hp > 0.6 * h.max_hp]
        if not helis:
            return
        if len(helis) == 1 and self.time - self.bomb_t >= self.prof["bomb_pause"] and \
                self._bomb_target(helis[0]) is not None:
            return              # the only bomber has a target: bombing comes first
        sx, sy = self.staging
        busy = set(self.wave) | set(self.escort) | set(self.retreating)
        cands = [u for u in self.world.units_of(self.pid)
                 if u.role in FERRY_ROLES and u.id not in busy and u.id != self.scout_id
                 and u.id not in self.artillery and not u.immobile
                 and u.order == "idle" and not u.moving and u.hp >= 0.7 * u.max_hp
                 and _dist(u.x, u.y, sx, sy) < 8 * TILE]
        if not cands:
            return
        v = min(cands, key=lambda u: FERRY_ROLES.index(u.role))
        h = min(helis, key=lambda h: _dist(h.x, h.y, v.x, v.y))
        # the transport mode is switched on a heliport pad: land first
        if not h.landed and (w.nearest_rearm_pad(self.pid, h.x, h.y, h) is None
                             or not w.cmd_land([h.id])):
            return
        self.ferry = {"heli": h.id, "unit": v.id, "dest": [dest[0], dest[1]],
                      "state": "land", "t": self.time}
        self.ferries += 1
        self._drive_ferry(self.ferry)

    def _drive_ferry(self, f: dict) -> None:
        w = self.world
        h = w.get(f["heli"])
        if h is None or not h.alive:
            self.ferry = None   # (a vehicle it carried went down with it)
            return
        if f["state"] == "land":
            v = w.get(f["unit"])
            if v is None or not v.alive or self.time - f["t"] > FERRY_TIMEOUT * 0.5:
                self._end_ferry(h)
            elif h.landed:
                # on the pad: switch to transport and fetch the vehicle
                w.cmd_set_heli_mode([h.id], "transport")
                if h.heli_mode != "transport" or not w.cmd_pickup([h.id], v.id):
                    self._end_ferry(h)
                    return
                f["state"] = "pickup"
                f["t"] = self.time
            elif h.order != "land":
                if not w.cmd_land([h.id]):  # displaced / interrupted: try again
                    self._end_ferry(h)
            return
        if f["state"] == "pickup":
            if h.carried is not None and h.carried.id == f["unit"]:
                f["state"] = "carry"
                f["t"] = self.time
                dest = self._ferry_dest() or tuple(f["dest"])
                f["dest"] = [dest[0], dest[1]]
                w.cmd_unload([h.id], dest[0], dest[1])
            elif h.order != "pickup" or w.get(f["unit"]) is None or \
                    self.time - f["t"] > FERRY_TIMEOUT * 0.5:
                self._end_ferry(h)
            return
        if h.carried is None:
            # set down: the vehicle joins the wave (or the home army)
            if self.wave and w.get(f["unit"]) is not None and f["unit"] not in self.wave:
                self.wave.append(f["unit"])
            self._end_ferry(h)
            return
        dest = self._ferry_dest()
        if self.time - f["t"] > FERRY_TIMEOUT:
            # taking too long (blocked drop zone, wave gone): set it down at home
            dest = self.staging or self._compute_staging()
            f["t"] = self.time
        elif dest is None or _dist(dest[0], dest[1], f["dest"][0], f["dest"][1]) < 6 * TILE:
            dest = None if h.order == "unload" else tuple(f["dest"])
        if dest is not None:
            f["dest"] = [dest[0], dest[1]]
            w.cmd_unload([h.id], dest[0], dest[1])

    def _end_ferry(self, h) -> None:
        """Ferry flight over: the helicopter goes back to bombing (it lands on
        a heliport to switch modes, see :meth:`_manage_bombers`)."""
        self.ferry = None
        w = self.world
        if h is not None and h.alive and h.carried is None:
            if h.order == "pickup":
                w.cmd_stop([h.id])
            if h.heli_mode != "bomber":
                if h.landed:
                    w.cmd_set_heli_mode([h.id], "bomber")
                elif w.nearest_rearm_pad(self.pid, h.x, h.y, h) is not None:
                    w.cmd_land([h.id])

    # -- airlifts (section 47: Islands) -------------------------------------
    def _airborne_ids(self) -> set:
        """Ids of own units off the battlefield inside a transport or a
        carrier (a vehicle on a sling, passengers, riders of a lifted IFV)."""
        out = set()
        stack = [u for u in self.world.units_of(self.pid)
                 if getattr(u, "carried", None) is not None or getattr(u, "passengers", None)]
        while stack:
            u = stack.pop()
            c = getattr(u, "carried", None)
            inner = ([c] if c is not None else []) + list(getattr(u, "passengers", None) or ())
            for e in inner:
                if e.id not in out:
                    out.add(e.id)
                    stack.append(e)
        return out

    def _sync_lifters(self) -> None:
        """Forget lost lifters (counted; a replacement waits ``heavy_gap``) and,
        in island mode, adopt heavy helicopters while fewer than the profile's
        ``transports`` serve (new ones first become lifters, then bombers)."""
        w = self.world
        for i in sorted(self.lifters):
            h = w.get(i)
            if h is None or not h.alive:
                self.lifters.discard(i)
                self.lift_losses += 1
                self.lift_next_t = self.time + self.prof["heavy_gap"]
                a = self.airlift
                if a is not None:
                    # remember the corridor (section 24's bad sectors, for lifts)
                    self.lift_lost.append([(a["lz"][0] + a["pz"][0]) / 2.0,
                                           (a["lz"][1] + a["pz"][1]) / 2.0, self.time])
                    self.lift_lost = self.lift_lost[-8:]
                if self.scout_id == i:
                    self.scout_id = None
        want = int(self.prof.get("transports", 1))
        if len(self.lifters) >= want or not self._island_mode():
            return
        ferry_heli = self.ferry["heli"] if self.ferry is not None else None
        cands = [u for u in w.units_of(self.pid)
                 if u.alive and u.defn.can_transport and u.defn.flying
                 and u.id not in self.lifters and u.id != ferry_heli and u.order != "bomb"]
        cands.sort(key=lambda u: (u.heli_mode != "transport", u.id))
        for u in cands:
            if len(self.lifters) >= want:
                break
            self.lifters.add(u.id)

    def _lifter_units(self) -> list:
        w = self.world
        return [h for h in (w.get(i) for i in sorted(self.lifters))
                if h is not None and h.alive]

    def _ready_lifters(self) -> list:
        """Lifters ready to fly a load: transport mode, airworthy, at least
        half their hp (or already loaded).  A lifter still in bomber mode is
        sent to a heliport pad and switched there (it stays a transport)."""
        w = self.world
        calm = self._storm_state() == "clear"
        out = []
        for h in self._lifter_units():
            if h.id == self.scout_id or getattr(h, "storm_grounded", False):
                continue
            if h.heli_mode != "transport":
                if calm and not h.has_cargo:
                    if h.landed:
                        w.cmd_set_heli_mode([h.id], "transport")
                    elif h.order not in ("land", "rearm", "repair") and \
                            w.nearest_rearm_pad(self.pid, h.x, h.y, h) is not None:
                        w.cmd_land([h.id])
                continue
            if h.order == "repair" or (h.hp < 0.5 * h.max_hp and not h.has_cargo
                                       and not self.last_on):       # (nobody will repair it)
                continue
            out.append(h)
        return out

    def _park_lifters(self) -> None:
        """Lifters without an airlift: switch to transport mode, get repaired,
        set down cargo left over from an ended airlift (on home land, never
        over water) and wait at the pickup zone (the staging point)."""
        w = self.world
        storm = self._storm_state()
        if storm != "clear":
            if storm == "warning" and self.airlift is None:
                for h in self._lifter_units():
                    if h.has_cargo:
                        self._storm_lifter(h, None)
            return
        ready = self._ready_lifters()
        if self.airlift is not None:
            return
        sx, sy = self.staging or self._compute_staging()
        stations = [b for b in w.buildings_of(self.pid) if w.repair_usable(b)]
        for h in ready:
            if h.id == self.scout_id or h.order in ("pickup", "unload", "repair"):
                continue
            if h.has_cargo:
                spot = self._safe_drop(h, (sx, sy))
                if spot is not None:
                    w.cmd_unload([h.id], spot[0], spot[1])
                continue
            if stations and h.hp < h.max_hp * self.prof["repair_hp"] and \
                    w.players[self.pid].oil >= 150.0:
                st = min(stations, key=lambda b: (_dist(b.x, b.y, h.x, h.y), b.id))
                if w.cmd_repair([h.id], st.id):
                    self.repairs += 1
                    continue
            if h.order in ("idle", "guard") and not h.moving and \
                    _dist(h.x, h.y, sx, sy) > 8 * TILE:
                w.cmd_move([h.id], sx, sy)

    def _safe_drop(self, h, prefer=None) -> Optional[Tuple[float, float]]:
        """Land (px) where transport ``h`` can set its cargo down: ``prefer``
        if that is land, else the nearest land around the helicopter
        (``World.nearest_land_drop`` up to ``LIFT_SAFE_DROP_TILES``).  Never
        a point over open water (section 47; ``unload_failed`` there)."""
        w = self.world
        f = getattr(w, "nearest_land_drop", None)
        if prefer is not None:
            if f is None:
                return prefer
            spot = f(prefer[0], prefer[1], 3)
            if spot is not None:
                return spot
        if f is None:
            return (h.x, h.y)
        return f(h.x, h.y, LIFT_SAFE_DROP_TILES)

    def _storm_lifter(self, h, lz) -> None:
        """A sandstorm is coming: a lifter with cargo flies on to ``lz`` only
        when it arrives well before the storm, else it sets the cargo down on
        the nearest land (the nearer of the landing / pickup zone first)."""
        w = self.world
        info = w.storm_info() if hasattr(w, "storm_info") else {}
        eta = info.get("eta")
        dest = None
        if lz is not None and eta is not None and \
                _dist(h.x, h.y, lz[0], lz[1]) / max(1.0, h.defn.speed) + LIFT_STORM_MARGIN < eta:
            dest = (lz[0], lz[1])
        if dest is None:
            a = self.airlift
            opts = [] if a is None else [tuple(a["lz"]), tuple(a["pz"])]
            opts = [p for p in opts if eta is not None and
                    _dist(h.x, h.y, p[0], p[1]) / max(1.0, h.defn.speed) + LIFT_STORM_MARGIN < eta]
            if opts:
                dest = min(opts, key=lambda p: _dist(h.x, h.y, p[0], p[1]))
            else:
                dest = self._safe_drop(h)
        if dest is None:
            return
        up = h.unload_pos if h.order == "unload" else None
        if up is not None and _dist(up[0], up[1], dest[0], dest[1]) < 4 * TILE:
            return
        w.cmd_unload([h.id], dest[0], dest[1])

    def _landing_zone(self, tx: float, ty: float, pz, heli) -> Optional[Tuple[float, float]]:
        """Landing zone (px) for an airlift to the target at (tx, ty) from the
        pickup zone ``pz``: points on rings around the target (and, normal /
        hard, the shore facing the pickup zone 4 tiles inland) that are on the
        target's land, explored, no bridge deck, not burning, not irradiated
        and have room to land.  Lowest known ground and air defence first,
        then a short flight (easy: the nearest one without ground defence,
        else the least defended);
        hard prefers the flanks / rear.  None: no explored candidate."""
        w = self.world
        m = w.map
        pf = self._pf()
        comp = self._ground_comp(tx, ty)
        if pf is None or not comp:
            return None
        W = m.width
        exp = w.players[self.pid].explored
        fog = w.fog_of_war
        px, py = pz
        easy = self.difficulty == "easy"
        cands = []
        for r in LIFT_RINGS:
            for k in range(LIFT_BEARINGS):
                ang = 2.0 * math.pi * k / LIFT_BEARINGS
                cands.append((tx + math.cos(ang) * r * TILE, ty + math.sin(ang) * r * TILE, r))
        d = _dist(tx, ty, px, py)
        if not easy and d > TILE:
            # the shore of the target's land that faces the pickup zone
            ux, uy = (px - tx) / d, (py - ty) / d
            last = 0
            for step in range(1, int(d // TILE)):
                ix, iy = int((tx + ux * step * TILE) // TILE), int((ty + uy * step * TILE) // TILE)
                if not m.in_bounds(ix, iy) or not pf.passable(ix, iy) or \
                        pf.terrain_component(ix, iy) != comp:
                    break
                last = step
            if last > 6:
                r = last - 4
                cands.append((tx + ux * r * TILE, ty + uy * r * TILE, r))
        fx, fy = px - tx, py - ty
        flank = self.prof.get("lift_flank", False)
        rads = getattr(w, "_rad_zones", None)
        now = self.time
        lost = [e for e in self.lift_lost if now - e[2] < max(240.0, self.prof["approach_memory"])]
        best, bests = None, None
        for x, y, r in cands:
            ix, iy = int(x // TILE), int(y // TILE)
            if not m.in_bounds(ix, iy) or not pf.passable(ix, iy) or \
                    (fog and not exp[iy * W + ix]):
                continue
            if pf.terrain_component(ix, iy) != comp:
                continue
            if (hasattr(w, "bridge_on_tile") and w.bridge_on_tile(ix, iy)) or \
                    (pf.fire_tiles and pf.burning(ix, iy)):
                continue
            if rads and w.radiation_at(x, y, False) > 0.0:
                continue
            danger = self._danger_at(x, y)
            spot = w.landing_spot(x, y, heli)
            if spot is None:
                continue
            sx, sy = spot
            if easy:
                # the nearest safe one; with none safe the least defended
                s = (1.0e6 + 50.0 * danger if danger > 0.0 else 0.0) + _dist(px, py, sx, sy)
            else:
                s = 50.0 * danger + 20.0 * self._air_danger(sx, sy, px, py) + \
                    0.3 * _dist(px, py, sx, sy) + 0.5 * r * TILE
                for e in lost:
                    if _seg_dist(e[0], e[1], px, py, sx, sy) < 8 * TILE:
                        s += 20.0 * LIFT_LOST_PEN
                if flank and fx * fx + fy * fy > 1.0:
                    cx, cy = sx - tx, sy - ty
                    n = math.hypot(cx, cy) * math.hypot(fx, fy)
                    if n > 0.0:
                        deg = math.degrees(math.acos(max(-1.0, min(1.0, (cx * fx + cy * fy) / n))))
                        if FLANK_BAND[0] <= deg <= FLANK_BAND[1] or deg >= REAR_BAND[0]:
                            s -= 4 * TILE
            key = (s, iy, ix)
            if bests is None or key < bests:
                best, bests = (sx, sy), key
        return best

    def _lift_recon(self, tx: float, ty: float) -> None:
        """No explored landing zone near the target: look first (a light
        helicopter flies over it, else the com station's recon)."""
        w = self.world
        if self.time - self.lift_recon_t < 30.0:
            return
        busy = set(self.wave) | set(self.escort)
        helis = [u for u in w.units_of(self.pid) if u.role == "light_heli" and u.alive
                 and u.id not in busy and u.order in ("idle", "move", "guard")]
        self.lift_recon_t = self.time
        if helis:
            h = min(helis, key=lambda u: (_dist(u.x, u.y, tx, ty), u.id))
            w.cmd_move([h.id], tx, ty)
            self.lift_recons += 1
            return
        for b in w.buildings_of(self.pid):
            if b.defn.recon is not None and w.can_recon(b.id)[0]:
                if w.cmd_recon(b.id, tx, ty):
                    self.recon_t = self.time
                    self.recons += 1
                    self.lift_recons += 1
                return

    def _start_airlift(self, units) -> bool:
        """Set up the airlift of the wave to its target (island mode).  False
        before ``airlift_after``, without a ready lifter or without a landing
        zone (then a recon is asked for).  Only units on home land wait for
        transports at the pickup zone (the staging point)."""
        if self.wave_target is None or self.time < self.prof["airlift_after"]:
            return False
        bx, by = self._base_centre()
        ground = [u for u in units if not u.is_air]
        if not ground or not any(not self._needs_air(u.x, u.y, bx, by) for u in ground):
            return False
        helis = self._ready_lifters()
        if not helis:
            return False
        tx, ty = self.wave_target[0], self.wave_target[1]
        pz = self.staging or self._compute_staging()
        lz = self._landing_zone(tx, ty, pz, helis[0])
        if lz is None:
            self._lift_recon(tx, ty)
            return False
        self.airlift = {"tid": self.wave_target[2], "lz": [lz[0], lz[1]],
                        "pz": [pz[0], pz[1]], "state": "assemble", "t": self.time,
                        "prog_t": self.time, "first_drop_t": None, "last_t": self.time,
                        "n_there": 0, "sent": [], "esc_t": None, "lz_t": self.time}
        self.airlifts += 1
        return True

    def _launch_island(self) -> bool:
        """A wave was just launched in island mode: units that cannot get to
        the target by ground are airlifted; without transports only an
        air wave (4+ aircraft) goes, else nothing (the army keeps growing).
        Returns False when the wave was called off."""
        units = self._wave_units()
        if self.wave_target is None or not units:
            return True
        tx, ty = self.wave_target[0], self.wave_target[1]
        cut = [u for u in units if not u.is_air and self._needs_air(u.x, u.y, tx, ty)]
        if not cut or self._start_lift(units):
            return True
        air = [u.id for u in units if u.is_air]
        if self.last_on and len(cut) < len(units):      # (last stand: whoever can get there)
            air += [u.id for u in units if not u.is_air and u not in cut]
        if len(air) >= 4 or (self.last_on and air):
            cut_ids = {u.id for u in cut}
            self.wave = [i for i in self.wave if i not in cut_ids]
            return True
        self.wave = []
        self._reset_wave_nav()
        self.wave_no = max(0, self.wave_no - 1)
        self.attacks_launched = max(0, self.attacks_launched - 1)
        self.next_attack_t = self.time + 30.0
        return False

    def _lz_slot(self, h, lz) -> Tuple[float, float]:
        """Drop point of lifter ``h`` around the landing zone: transports
        fan out ``LIFT_SLOT_TILES`` so that two do not wait for one spot."""
        order = sorted(self.lifters)
        k = order.index(h.id) if h.id in order else 0
        if k == 0:
            return (lz[0], lz[1])
        ang = 2.0 * math.pi * (k - 1) / max(1, len(order) - 1)
        x = lz[0] + math.cos(ang) * LIFT_SLOT_TILES * TILE
        y = lz[1] + math.sin(ang) * LIFT_SLOT_TILES * TILE
        pf = self._pf()
        ix, iy = int(x // TILE), int(y // TILE)
        if pf is None or not pf.passable(ix, iy) or \
                self._ground_comp(x, y) != self._ground_comp(lz[0], lz[1]):
            return (lz[0], lz[1])
        return (x, y)

    def _drive_airlift(self) -> bool:
        """Run the airlift of the current wave (section 47).  States:
        ``assemble`` (units gather at the pickup zone, IFVs take infantry on
        board), ``lift`` (transports fly loads to the landing zone),
        ``hold`` (landed units hold it while more come) and ``assault`` (the
        landed units attack through :meth:`_drive_wave_body`).  Watchdogs end
        a stalled or overlong lift; landed survivors stay as a beachhead.
        Returns True when the think was used."""
        w = self.world
        a = self.airlift
        if a.get("sea"):
            return self._drive_sealift()        # (section 54: by landing craft)
        now = self.time
        p = self.prof
        storm = self._storm_state()
        if storm != "clear":
            pause = max(0.0, now - a["last_t"])        # the watchdogs pause
            a["t"] += pause
            a["prog_t"] += pause
            if a["first_drop_t"] is not None:
                a["first_drop_t"] += pause
        a["last_t"] = now
        lz = (a["lz"][0], a["lz"][1])
        pz = (a["pz"][0], a["pz"][1])
        lz_comp = self._ground_comp(*lz)
        flying = self._airborne_ids()
        units = self._wave_units()
        ground = [u for u in units if not u.is_air]
        air = [u for u in units if u.is_air]
        there = [u for u in ground if self._ground_comp(u.x, u.y) == lz_comp]
        there_ids = {u.id for u in there}
        here = [u for u in ground if u.id not in there_ids]
        in_air = [i for i in self.wave if i in flying]
        lifters = self._lifter_units()
        loaded = [h for h in lifters if h.has_cargo]
        if not ground and not in_air:
            self.airlift = None
            return False                # (air units only: the plain wave goes on)
        if not lifters and not in_air:
            return self._finish_airlift(units, stalled=True)
        if a["state"] != "assault":
            if now - a["t"] > LIFT_TIMEOUT:
                if not there:
                    self.lift_stalls += 1
                    return self._finish_airlift(units, stalled=True)
                a["state"] = "assault"
            elif self.wave_target is None or self._target_gone():
                if not there:
                    return self._finish_airlift(units, stalled=False)
                a["state"] = "assault"
        if len(there) > a["n_there"] or in_air or loaded:
            a["prog_t"] = now
        if there and a["first_drop_t"] is None:
            a["first_drop_t"] = now
        a["n_there"] = len(there)
        if a["state"] != "assault" and now - a["prog_t"] > LIFT_STALL_S:
            self.lift_stalls += 1
            return self._finish_airlift(units, stalled=True)
        # the landing zone is re-chosen while nobody landed and it turned hot
        lz_hot = self._enemy_armed_near(lz[0], lz[1], LIFT_LZ_THREAT_TILES * TILE)
        if lz_hot and not there and not loaded and now - a["lz_t"] > 10.0 and \
                self.wave_target is not None:
            helis = self._ready_lifters()
            if helis:
                new = self._landing_zone(self.wave_target[0], self.wave_target[1], pz, helis[0])
                a["lz_t"] = now
                if new is not None:
                    a["lz"] = [new[0], new[1]]
                    lz = new
                    lz_hot = self._enemy_armed_near(lz[0], lz[1], LIFT_LZ_THREAT_TILES * TILE)
        if a["state"] == "assemble":
            at = sum(1 for u in here if _dist(u.x, u.y, pz[0], pz[1]) < LIFT_PZ_TILES * TILE)
            if at >= LIFT_ASSEMBLE_SHARE * max(1, len(here)) or now - a["t"] > LIFT_ASSEMBLE_S:
                a["state"] = "lift"
            elif p.get("lift_pack_ifv", False):
                self._pack_carriers(here, pz)
        if a["state"] == "lift" and there:
            a["state"] = "hold"
        total = len(ground) + len(in_air)
        if a["state"] in ("lift", "hold") and there and (
                len(there) >= p["lift_assault_share"] * total
                or (not here and not in_air and not loaded)
                or (a["first_drop_t"] is not None and now - a["first_drop_t"] > p["lift_hold_s"])):
            a["state"] = "assault"
        # escorts (the wave's aircraft) clear the landing zone first
        if air and p.get("lift_escort", False):
            idle_air = [u.id for u in air if u.order == "idle" and not u.moving
                        and _dist(u.x, u.y, lz[0], lz[1]) > 4 * TILE]
            if idle_air and a["state"] != "assault":
                w.cmd_attack_move(idle_air, lz[0], lz[1])
            if lz_hot and any(_dist(u.x, u.y, lz[0], lz[1]) < 9 * TILE for u in air):
                if a["esc_t"] is None:
                    a["esc_t"] = now
            elif not lz_hot:
                a["esc_t"] = None
        land_ok = not lz_hot or not p.get("lift_escort", False) or bool(there) or (
            a["esc_t"] is not None and now - a["esc_t"] > LIFT_ESCORT_WAIT) or not air
        # flying loads go to the landing zone (or down before a storm)
        sent = []
        for h in loaded:
            if h.order == "pickup":
                continue
            if storm == "warning":
                self._storm_lifter(h, lz)
            elif storm == "clear" and land_ok:
                up = h.unload_pos if h.order == "unload" else None
                slot = self._lz_slot(h, lz)
                if up is None or _dist(up[0], up[1], slot[0], slot[1]) > 6 * TILE:
                    w.cmd_unload([h.id], slot[0], slot[1])
                    if h.order != "unload":
                        spot = self._safe_drop(h, lz)
                        if spot is not None:
                            w.cmd_unload([h.id], spot[0], spot[1])
                    if h.order == "unload" and h.id not in a["sent"]:
                        self.lift_trips += 1
            if h.id in a["sent"] or h.order == "unload":
                sent.append(h.id)
        a["sent"] = sorted(set(sent))
        # new loads (not in a storm; after the assault only as reinforcements)
        lifting = a["state"] in ("lift", "hold") or (
            a["state"] == "assault" and p.get("lift_reinforce", False))
        if lifting and storm == "clear":
            self._assign_lifts(here, pz)
        # units waiting for a transport gather at the pickup zone
        taken = self._cargo_claims(lifters)
        wait = [u.id for u in here if u.id not in taken and u.order == "idle" and not u.moving
                and _dist(u.x, u.y, pz[0], pz[1]) > LIFT_PZ_TILES * TILE]
        if wait and (lifting or a["state"] == "assemble"):
            self._move(wait, pz[0], pz[1])
        if a["state"] == "assault" and there:
            return self._airlift_assault(there, air, here, in_air)
        if a["state"] == "assault":
            a["state"] = "hold"         # the landed units fell: lift on
        # the beachhead holds the landing zone and fights what comes
        if there:
            self._hold_lz(there, lz)
        return True

    def _cargo_claims(self, lifters) -> set:
        """Ids the lifters are about to pick up (they must stay put)."""
        out = set()
        for h in lifters:
            out.update(h.load_ids or ())
            if h.carry_target_id is not None:
                out.add(h.carry_target_id)
        return out

    def _assign_lifts(self, here, pz) -> int:
        """Empty ready lifters take the next load: vehicles first (by
        ``LIFT_ORDER``), then infantry by up to the transport's room
        (medics and engineers last); idle empty ones wait at the pickup zone.
        Returns the number of loads ordered."""
        w = self.world
        lifters = self._lifter_units()
        taken = self._cargo_claims(lifters)
        free = [u for u in here if u.id not in taken and u.carried_by is None
                and u.order != "board" and not u.immobile]
        n = 0
        for h in self._ready_lifters():
            if h.has_cargo or h.order in ("pickup", "unload", "rearm") or (
                    h.order == "land" and not h.landed):
                continue
            veh = [u for u in free if not u.is_infantry and w.can_lift(h, u)]
            inf = [u for u in free if u.is_infantry]
            if veh:
                v = min(veh, key=lambda u: (LIFT_ORDER.index(u.role) if u.role in LIFT_ORDER
                                            else len(LIFT_ORDER),
                                            _dist(u.x, u.y, pz[0], pz[1]), u.id))
                if w.cmd_load([h.id], [v.id]):
                    free = [u for u in free if u.id != v.id]
                    n += 1
                continue
            if inf:
                inf.sort(key=lambda u: (self._is_support(u), _dist(u.x, u.y, pz[0], pz[1]), u.id))
                take = inf[:max(1, h.cargo_room)]
                if w.cmd_load([h.id], [u.id for u in take]):
                    ids = {u.id for u in take}
                    free = [u for u in free if u.id not in ids]
                    n += 1
                continue
            if h.order in ("idle", "guard") and not h.moving and \
                    _dist(h.x, h.y, pz[0], pz[1]) > 6 * TILE:
                w.cmd_move([h.id], pz[0], pz[1])
        return n

    def _pack_carriers(self, here, pz) -> None:
        """Coalition (``lift_pack_ifv``): infantry at the pickup zone boards
        the IFVs / Patrol Jeeps of the wave, so one lift carries both."""
        w = self.world
        carriers = [u for u in here if u.defn.ground_transport and u.cargo_room > 0
                    and not u.defn.naval and _dist(u.x, u.y, pz[0], pz[1]) < LIFT_PZ_TILES * TILE]
        if not carriers:
            return
        inf = [u for u in here if u.is_infantry and u.order == "idle" and not u.moving
               and not self._is_support(u)
               and _dist(u.x, u.y, pz[0], pz[1]) < LIFT_PZ_TILES * TILE]
        for c in sorted(carriers, key=lambda u: u.id):
            if not inf:
                break
            inf.sort(key=lambda u: (_dist(u.x, u.y, c.x, c.y), u.id))
            take = inf[:c.cargo_room]
            if take and w.cmd_board([u.id for u in take], c.id):
                ids = {u.id for u in take}
                inf = [u for u in inf if u.id not in ids]

    def _hold_lz(self, there, lz) -> None:
        """Landed units hold the landing zone: riders get out, they fight
        what comes close and idle ones stay within ``LIFT_HOLD_TILES``."""
        w = self.world
        riders = [u.id for u in there if u.defn.ground_transport and u.passengers
                  and not u.defn.naval]
        if riders:
            w.cmd_unload_here(riders)
        enemies = set(self._enemy_pids())
        near = [e for e in w.entities_in_radius(lz[0], lz[1], 10 * TILE)
                if e.owner in enemies and e.alive and not e.is_air
                and w.is_visible_to(e, self.pid)]
        if near:
            self._wave_fight(there, near, lz[0], lz[1])
            return
        far = [u.id for u in there if u.order == "idle" and not u.moving
               and _dist(u.x, u.y, lz[0], lz[1]) > LIFT_HOLD_TILES * TILE]
        if far:
            self._move(far, lz[0], lz[1])

    def _airlift_assault(self, there, air, here, in_air) -> bool:
        """Assault: the landed units (and the wave's aircraft) attack with the
        normal wave logic, on the target's land; units still at the pickup
        zone or in the air join later (``lift_reinforce``)."""
        a = self.airlift
        rest = [i for i in in_air] + ([u.id for u in here] if self.prof.get("lift_reinforce")
                                      else [])
        self.wave = [u.id for u in there] + [u.id for u in air]
        lzx, lzy = a["lz"]
        self._snap_comp = self._component(int(lzx // TILE), int(lzy // TILE))
        try:
            self._drive_wave_body()
        finally:
            self._snap_comp = 0
        if self.wave:
            self.wave = self.wave + [i for i in rest if i not in self.wave]
        else:
            self.airlift = None
        return True

    def _finish_airlift(self, units, stalled: bool) -> bool:
        """End the airlift (and its wave): landed units hold as a beachhead,
        the rest rejoins the home army; hard flies a few survivors home."""
        sea = self.airlift is not None and self.airlift.get("sea")
        self.airlift = None
        if stalled:
            self._wave_failed()
        self._end_wave(units, self.prof["attack_interval"] * 0.5)
        if self.prof.get("lift_evacuate", False) and 0 < len(self.beachhead) <= LIFT_EVAC_MAX \
                and not sea:        # (only helicopters fly survivors home)
            self.beach_evac = True
        return True

    def _beach_units(self) -> list:
        w = self.world
        return [u for u in (w.get(i) for i in self.beachhead) if u is not None and u.alive]

    def _manage_beachhead(self) -> None:
        """Units left on enemy land hold where they stand (the landing zone of
        the last lift) and join the next wave; hard flies a few survivors of a
        failed landing home (``lift_evacuate``)."""
        w = self.world
        units = self._beach_units()
        if not units:
            self.beachhead = []
            self.beach_pt = None
            self.beach_evac = False
            return
        bx, by = self._base_centre()
        home_land = [u for u in units if not self._needs_air(u.x, u.y, bx, by)]
        if home_land:
            # back on home land (flown home): the home army again
            gone = {u.id for u in home_land}
            self.beachhead = [i for i in self.beachhead if i not in gone]
            units = [u for u in units if u.id not in gone]
            if not units:
                self.beach_evac = False
                return
        if self.beach_evac and self.airlift is None and self._storm_state() == "clear":
            lifters = self._lifter_units()
            taken = self._cargo_claims(lifters)
            sx, sy = self.staging or self._compute_staging()
            for h in lifters:
                if h.has_cargo and h.order not in ("pickup", "unload"):
                    w.cmd_unload([h.id], sx, sy)
            free = [u for u in units if u.id not in taken]
            if free:
                self.lift_evacs += self._assign_lifts(free, (free[0].x, free[0].y))
            return
        # units may hold on several islands: each group holds on its own
        # land (never a move order across water); the largest group's
        # point is the beachhead's
        groups: Dict[int, list] = {}
        for u in units:
            groups.setdefault(self._component(int(u.x // TILE), int(u.y // TILE)), []).append(u)
        order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        main_comp = order[0][0]
        if self.beach_pt is not None and \
                self._component(int(self.beach_pt[0] // TILE), int(self.beach_pt[1] // TILE)) != main_comp:
            self.beach_pt = None
        if self.beach_pt is None:
            g = order[0][1]
            self.beach_pt = list(self._snap(sum(u.x for u in g) / len(g), sum(u.y for u in g) / len(g),
                                            comp=main_comp or None))
        enemies = set(self._enemy_pids())
        for comp, g in order:
            if comp == main_comp:
                px, py = self.beach_pt
            else:
                px, py = sum(u.x for u in g) / len(g), sum(u.y for u in g) / len(g)
            near = [e for e in w.entities_in_radius(px, py, 10 * TILE)
                    if e.owner in enemies and e.alive and not e.is_air
                    and w.is_visible_to(e, self.pid)]
            if near:
                self._wave_fight(g, near, px, py)
                continue
            if not comp:
                continue
            far = [u.id for u in g if u.order == "idle" and not u.moving
                   and _dist(u.x, u.y, px, py) > LIFT_HOLD_TILES * TILE]
            if far:
                gx, gy = self._snap(px, py, comp=comp)
                self._move(far, gx, gy)

    # ==================================================================
    # SEALIFTS (ARCHITECTURE.md section 54): landing craft on Islands maps
    # ==================================================================
    def _harbor(self):
        """The AI's finished harbor (None: it has none)."""
        for b in self.world.buildings_of(self.pid):
            if b.role == "harbor" and b.complete and b.alive:
                return b
        return None

    def _boat_units(self) -> list:
        w = self.world
        return [b for b in (w.get(i) for i in sorted(self.boats))
                if b is not None and b.alive]

    def _sync_boats(self) -> None:
        """Forget lost landing craft (counted; a replacement waits ``heavy_gap``,
        the corridor of a sealift is remembered like a lost lifter's) and adopt
        the new ones."""
        w = self.world
        if not self.boats and not self._island_mode():
            return
        for i in sorted(self.boats):
            b = w.get(i)
            if b is None or not b.alive:
                self.boats.discard(i)
                self.boat_losses += 1
                self.boat_next_t = self.time + self.prof["heavy_gap"]
                a = self.airlift
                if a is not None and a.get("sea"):
                    self.lift_lost.append([(a["lz"][0] + a["pz"][0]) / 2.0,
                                           (a["lz"][1] + a["pz"][1]) / 2.0, self.time])
                    self.lift_lost = self.lift_lost[-8:]
        for u in w.units_of(self.pid):
            if u.alive and u.defn.boat_transport and u.id not in self.boats:
                self.boats.add(u.id)

    def _ready_boats(self) -> list:
        """Landing craft that can take a load now: empty, not busy with a pickup
        or an unload, at least ``SEA_REPAIR_HP`` of their hp."""
        return [b for b in self._boat_units()
                if not b.has_cargo and b.order not in ("pickup", "unload")
                and b.hp >= SEA_REPAIR_HP * b.max_hp]

    # -- the sea route ------------------------------------------------------
    def _sea_reach(self) -> Dict[int, list]:
        """``{water body: [land tiles of the enemy land next to it]}`` (npf
        components, open water only): where a landing craft can put an army
        ashore.  Cached on the terrain / water components."""
        w = self.world
        pf = self._pf()
        npf = getattr(w, "npf", None)
        if pf is None or npf is None:
            return {}
        home = self._home_comp()
        ecomps = set()
        for x, y in self._enemy_starts():
            c = self._ground_comp(x, y)
            if c and c != home:
                ecomps.add(c)
        if not ecomps:
            return {}
        lst = npf._components()
        key = (pf.tcomp_version, tuple(sorted(ecomps)))
        c = self._sea_cache
        if c is not None and c[0] is lst and c[1] == key:
            return c[2]
        m = w.map
        out: Dict[int, list] = {}
        for ty in range(m.height):
            for tx in range(m.width):
                if pf.terrain_component(tx, ty) not in ecomps:
                    continue
                seen = set()
                for oy in (-1, 0, 1):
                    for ox in (-1, 0, 1):
                        nx, ny = tx + ox, ty + oy
                        if (ox or oy) and npf.passable(nx, ny) and m.bridge_at(nx, ny) is None:
                            wc = npf.component(nx, ny)
                            if wc and wc not in seen:
                                seen.add(wc)
                                out.setdefault(wc, []).append((tx, ty))
        self._sea_cache = (lst, key, out)
        return out

    def _sea_route(self) -> bool:
        """Does open water reach a shore of some enemy land (island mode)?"""
        return self._island_mode() and bool(self._sea_reach())

    def _harbor_spot(self, own_b) -> Optional[Tuple[int, int]]:
        """Top-left tile for the harbor: on the shore of the AI's own land
        (water and land tiles, a free water ring tile), on the water body that
        reaches the enemy shore nearest to the enemy base, as close to the
        main building as the water allows."""
        w = self.world
        m = w.map
        npf = w.npf
        pf = w.pf
        reach = self._sea_reach()
        hq = self._hq()
        if hq is None:
            return None
        goal = {}
        sail = None
        if reach:
            ex, ey = self._enemy_base()
            for c, tiles in reach.items():
                goal[c] = min(tiles, key=lambda t: (_dist((t[0] + 0.5) * TILE,
                                                           (t[1] + 0.5) * TILE, ex, ey), t))
        else:
            goal = self._navy_goal()        # (section 60: the useful water off Islands)
            sea = self._sea_goal()          # (section 61: the water of the sea oil field)
            # one harbor serves both: the sea oil field's water unless the navy
            # is there to meet enemy ships (a navy for "reach" only gives way;
            # section 99: on the same water too, else it stood at the enemy's door)
            if sea and (not goal or self.navy_why in ("reach", "shared")):
                goal = sea
                sail = self._sail_map(m.field_by_id(self.sea_fids[0]))
        if not goal:
            return None
        bw, bh = data.building_def(self.faction, "harbor").footprint
        reserved = self._reserved_tiles(own_b)
        home = self._home_comp()
        hx, hy = hq.x, hq.y
        cx0, cy0 = int(hx // TILE), int(hy // TILE)
        r = self._site_tiles()
        cands = []
        for ty in range(max(1, cy0 - r), min(m.height - bh - 1, cy0 + r)):
            for tx in range(max(1, cx0 - r), min(m.width - bw - 1, cx0 + r)):
                n_w = sum(1 for y in range(ty, ty + bh) for x in range(tx, tx + bw)
                          if m.tile(x, y) == WATER)
                if n_w == 0 or n_w == bw * bh:
                    continue
                if any((x, y) in reserved for y in range(ty, ty + bh) for x in range(tx, tx + bw)):
                    continue
                comp = 0
                land = 0
                for rx, ry in w._ring_rect(tx, ty, bw, bh):
                    if not comp and npf.passable(rx, ry) and npf.component(rx, ry) in goal:
                        comp = npf.component(rx, ry)
                    if pf.passable(rx, ry) and (not home or pf.terrain_component(rx, ry) == home):
                        land += 1
                if not comp or land < 3:
                    continue
                gx, gy = goal[comp]
                cx, cy = (tx + bw / 2.0) * TILE, (ty + bh / 2.0) * TILE
                score = _dist(cx, cy, (gx + 0.5) * TILE, (gy + 0.5) * TILE) + \
                    0.5 * _dist(cx, cy, hx, hy)
                if sail is not None:
                    # (section 99: for the sea oil alone it stays near the base)
                    way = self._sail_ring(sail, tx, ty, bw, bh)
                    if way < 0:
                        continue
                    score = _dist(cx, cy, hx, hy) + 0.3 * way * TILE
                elif not reach and self.navy_why in ("reach", "shared"):
                    score = _dist(cx, cy, hx, hy)       # (the ships sail, not the harbor)
                cands.append((score, ty, tx))
        cands.sort()
        for _s, ty, tx in cands[:40]:
            if w.can_place(self.pid, "harbor", tx, ty) and \
                    self._shore_calm(tx, ty, bw, bh, ships=sail is not None):
                return (tx, ty)
        return None

    def _shore_calm(self, tx: int, ty: int, bw: int, bh: int, ships: bool = True) -> bool:
        """No armed enemy is seen near this harbor / naval refinery site: a site
        started under fire only burns its price (section 99).  Not ``ships``:
        enemy ships do not count (a harbor against them is worth the risk)."""
        return not any(e.kind == "unit" and e.weapons and (ships or not e.defn.naval)
                       for e in self.world.visible_enemies(
                           self.pid, (tx + bw / 2.0) * TILE, (ty + bh / 2.0) * TILE,
                           SHORE_SITE_CALM_TILES * TILE))

    def _pier(self, harbor, boat):
        """``(berth, shore)`` of the harbor's pier: the shore tile of the home
        land nearest the harbor with open water (the boat's own) next to it,
        where the army boards.  None: no such shore."""
        got = self.world.boat_berth(boat, harbor.x, harbor.y, SEA_PIER_TILES)
        if got is None:
            return None
        home = self._home_comp()
        if home and self._ground_comp(*got[1]) != home:
            return None
        return got

    def _sea_landing_zone(self, tx: float, ty: float, pier, boat):
        """``(shore, berth)`` (px) where a sealift to the target at (tx, ty)
        puts its army ashore: a land tile of the target's land with open water
        of the boat's own water body next to it (the world's berth search for
        UNLOAD AT confirms it), explored, no bridge deck, not burning nor
        irradiated, with room for a load.  Lowest known defence first, then a
        short sail and a short walk; hard prefers the flanks / rear.  None:
        no water route (or no explored shore; ``_sea_unexplored`` says which)."""
        w = self.world
        m = w.map
        pf = self._pf()
        npf = w.npf
        comp = self._ground_comp(tx, ty)
        self._sea_unexplored = False
        if pf is None or not comp:
            return None
        btx, bty = boat.tile()
        bcomp = npf.component(btx, bty)
        if not bcomp:
            near = npf.nearest_passable(btx, bty, max_radius=3)
            bcomp = npf.component(*near) if near is not None else 0
        if not bcomp:
            return None
        W, H = m.width, m.height
        exp = w.players[self.pid].explored
        fog = w.fog_of_war
        px, py = pier
        flank = self.prof.get("lift_flank", False)
        fx, fy = px - tx, py - ty
        rads = getattr(w, "_rad_zones", None)
        now = self.time
        lost = [e for e in self.lift_lost if now - e[2] < max(240.0, self.prof["approach_memory"])]
        cx0, cy0 = int(tx // TILE), int(ty // TILE)
        cands = []
        for iy in range(max(0, cy0 - SEA_LZ_TILES), min(H, cy0 + SEA_LZ_TILES + 1)):
            for ix in range(max(0, cx0 - SEA_LZ_TILES), min(W, cx0 + SEA_LZ_TILES + 1)):
                if pf.terrain_component(ix, iy) != comp or not pf.passable(ix, iy) or \
                        m.bridge_at(ix, iy) is not None:
                    continue
                if not any(npf.passable(ix + ox, iy + oy) and npf.component(ix + ox, iy + oy) == bcomp
                           and m.bridge_at(ix + ox, iy + oy) is None
                           for oy in (-1, 0, 1) for ox in (-1, 0, 1) if ox or oy):
                    continue
                if fog and not exp[iy * W + ix]:
                    self._sea_unexplored = True
                    continue
                if pf.fire_tiles and pf.burning(ix, iy):
                    continue
                x, y = (ix + 0.5) * TILE, (iy + 0.5) * TILE
                if rads and w.radiation_at(x, y, False) > 0.0:
                    continue
                room = sum(1 for yy in range(iy - 2, iy + 3) for xx in range(ix - 2, ix + 3)
                           if pf.passable(xx, yy) and pf.terrain_component(xx, yy) == comp
                           and m.bridge_at(xx, yy) is None)
                if room < SEA_SHORE_ROOM:
                    continue
                danger = self._danger_at(x, y)
                if self.difficulty == "easy":
                    s = (1.0e6 + 50.0 * danger if danger > 0.0 else 0.0) + _dist(px, py, x, y)
                else:
                    s = 50.0 * danger + 0.3 * _dist(px, py, x, y) + \
                        0.5 * _dist(tx, ty, x, y)
                    for e in lost:
                        if _seg_dist(e[0], e[1], px, py, x, y) < 8 * TILE:
                            s += 20.0 * LIFT_LOST_PEN
                    if flank and fx * fx + fy * fy > 1.0:
                        cx, cy = x - tx, y - ty
                        n = math.hypot(cx, cy) * math.hypot(fx, fy)
                        if n > 0.0:
                            deg = math.degrees(math.acos(max(-1.0, min(1.0, (cx * fx + cy * fy) / n))))
                            if FLANK_BAND[0] <= deg <= FLANK_BAND[1] or deg >= REAR_BAND[0]:
                                s -= 4 * TILE
                cands.append((s, iy, ix))
        cands.sort()
        for _s, iy, ix in cands[:6]:
            got = w.boat_berth(boat, (ix + 0.5) * TILE, (iy + 0.5) * TILE, data.BOAT_UNLOAD_SEARCH)
            if got is not None and self._ground_comp(*got[1]) == comp:
                return got[1], got[0]
        return None

    def _start_lift(self, units) -> bool:
        """A wave must cross the water: by landing craft where a sea route
        exists (more room, vehicles too), else by transport helicopter."""
        return self._start_sealift(units) or self._start_airlift(units)

    def _start_sealift(self, units) -> bool:
        """Set up the sealift of the wave to its target (island mode): False
        before ``airlift_after``, without a harbor, a ready boat, a pier or a
        landing shore (then a recon is asked for when the shores are unexplored)."""
        if self.wave_target is None or self.time < self.prof["airlift_after"] or \
                self.time - self.sea_fail_t < 10.0:
            return False
        harbor = self._harbor()
        if harbor is None:
            return False
        bx, by = self._base_centre()
        ground = [u for u in units if not u.is_air]
        if not ground or not any(not self._needs_air(u.x, u.y, bx, by) for u in ground):
            return False
        boats = self._ready_boats()
        if not boats:
            return False
        tx, ty = self.wave_target[0], self.wave_target[1]
        pier = self._pier(harbor, boats[0])
        z = self._sea_landing_zone(tx, ty, pier[0], boats[0]) if pier is not None else None
        if z is None:
            self.sea_fail_t = self.time
            if pier is not None and self._sea_unexplored:
                self._lift_recon(tx, ty)
            return False
        (lx, ly), (bzx, bzy) = z
        (pbx, pby), (pzx, pzy) = pier
        self.airlift = {"tid": self.wave_target[2], "lz": [lx, ly], "pz": [pzx, pzy],
                        "state": "assemble", "t": self.time, "prog_t": self.time,
                        "first_drop_t": None, "last_t": self.time, "n_there": 0, "sent": [],
                        "esc_t": None, "lz_t": self.time,
                        "sea": True, "bz": [bzx, bzy], "pb": [pbx, pby], "tries": 0}
        self.sealifts += 1
        return True

    def _boat_batch(self, boat, free) -> list:
        """The units of ``free`` that ``boat`` takes next, by the slot rule:
        vehicles first (``LIFT_ORDER``; at most 3 while infantry waits, so a
        load mixes), then infantry (medics and engineers last), then the
        vehicles that still fit."""
        w = self.world
        veh = [u for u in free if not u.is_infantry and w.boat_can_load(boat, u)]
        inf = [u for u in free if u.is_infantry and w.boat_can_load(boat, u)]
        veh.sort(key=lambda u: (LIFT_ORDER.index(u.role) if u.role in LIFT_ORDER
                                else len(LIFT_ORDER), _dist(u.x, u.y, boat.x, boat.y), u.id))
        inf.sort(key=lambda u: (self._is_support(u), _dist(u.x, u.y, boat.x, boat.y), u.id))
        room = boat.cargo_room
        vroom = boat.vehicle_room
        out = []
        left = []
        vcap = min(vroom, 3) if inf else vroom
        for v in veh:
            need = boat.slot_of(v)
            if vcap > 0 and room >= need:
                out.append(v)
                room -= need
                vcap -= 1
                vroom -= 1
            else:
                left.append(v)
        for u in inf:
            if room <= 0:
                break
            out.append(u)
            room -= 1
        for v in left:
            need = boat.slot_of(v)
            if vroom > 0 and room >= need:
                out.append(v)
                room -= need
                vroom -= 1
        return out

    def _assign_boats(self, here, pz, boats) -> int:
        """Ready boats take the next load from the units gathered at the pier
        (``cmd_load``: the boat sails to the shore by them, they board).
        Returns the number of loads ordered."""
        w = self.world
        taken = self._cargo_claims(boats)
        free = [u for u in here if u.id not in taken and u.carried_by is None
                and u.order != "board" and not u.immobile
                and _dist(u.x, u.y, pz[0], pz[1]) < SEA_LOAD_TILES * TILE]
        n = 0
        for b in self._ready_boats():
            batch = self._boat_batch(b, free)
            if batch and w.cmd_load([b.id], [u.id for u in batch]):
                ids = {u.id for u in batch}
                free = [u for u in free if u.id not in ids]
                n += 1
        return n

    def _abort_sealift(self, units) -> bool:
        """End a sealift that cannot deliver its load (boats that cannot reach
        the shore, the loss counts as a stall); loaded boats come home."""
        self.sea_stalls += 1
        self.sea_fail_t = self.time
        return self._finish_airlift(units, stalled=True)

    def _drive_sealift(self) -> bool:
        """Run the sealift of the current wave (section 54).  The states are
        the airlift's: ``assemble`` (units gather at the pier), ``lift`` (the
        boats take loads over, ``cmd_load`` / ``cmd_unload``), ``hold`` (the
        landed units hold the shore while more come) and ``assault`` (through
        :meth:`_airlift_assault`).  Watchdogs end a stalled or overlong
        sealift; a sandstorm needs no rule (it does not touch ships).
        Returns True when the think was used."""
        w = self.world
        a = self.airlift
        now = self.time
        p = self.prof
        a["last_t"] = now
        lz = (a["lz"][0], a["lz"][1])
        pz = (a["pz"][0], a["pz"][1])
        lz_comp = self._ground_comp(*lz)
        flying = self._airborne_ids()
        units = self._wave_units()
        ground = [u for u in units if not u.is_air]
        air = [u for u in units if u.is_air]
        there = [u for u in ground if self._ground_comp(u.x, u.y) == lz_comp]
        there_ids = {u.id for u in there}
        here = [u for u in ground if u.id not in there_ids]
        aboard = [i for i in self.wave if i in flying]
        self._sync_boats()
        boats = self._boat_units()
        loaded = [b for b in boats if b.has_cargo]
        if not ground and not aboard:
            self.airlift = None
            return False                # (air units only: the plain wave goes on)
        if not boats and not aboard and (here or not there):
            return self._abort_sealift(units)
        if a["state"] != "assault":
            if now - a["t"] > LIFT_TIMEOUT:
                if not there:
                    return self._abort_sealift(units)
                a["state"] = "assault"
            elif self.wave_target is None or self._target_gone():
                if not there:
                    return self._finish_airlift(units, stalled=False)
                a["state"] = "assault"
        if len(there) > a["n_there"] or aboard or loaded or \
                any(b.order == "pickup" for b in boats):
            a["prog_t"] = now
        if there and a["first_drop_t"] is None:
            a["first_drop_t"] = now
        a["n_there"] = len(there)
        if a["state"] != "assault" and now - a["prog_t"] > LIFT_STALL_S:
            return self._abort_sealift(units)
        # the landing shore is re-chosen while nobody sails and it turned hot
        lz_hot = self._enemy_armed_near(lz[0], lz[1], LIFT_LZ_THREAT_TILES * TILE)
        if lz_hot and not there and now - a["lz_t"] > 10.0 and self.wave_target is not None \
                and not any(b.order == "unload" for b in loaded):
            ready = self._ready_boats() or boats
            if ready:
                a["lz_t"] = now
                z = self._sea_landing_zone(self.wave_target[0], self.wave_target[1], pz, ready[0])
                if z is not None:
                    a["lz"] = [z[0][0], z[0][1]]
                    a["bz"] = [z[1][0], z[1][1]]
                    lz = z[0]
        if a["state"] == "assemble":
            at = sum(1 for u in here if _dist(u.x, u.y, pz[0], pz[1]) < LIFT_PZ_TILES * TILE)
            if at >= LIFT_ASSEMBLE_SHARE * max(1, len(here)) or now - a["t"] > LIFT_ASSEMBLE_S:
                a["state"] = "lift"
        if a["state"] == "lift" and there:
            a["state"] = "hold"
        total = len(ground) + len(aboard)
        if a["state"] in ("lift", "hold") and there and (
                len(there) >= p["lift_assault_share"] * total
                or (not here and not aboard and not loaded)
                or (a["first_drop_t"] is not None and now - a["first_drop_t"] > p["lift_hold_s"])):
            a["state"] = "assault"
        # loaded boats sail to the landing shore and put the load ashore
        sent = [i for i in a["sent"] if any(b.id == i and b.has_cargo for b in boats)]
        for b in loaded:
            if b.order in ("pickup", "unload"):
                if b.order == "unload" and b.id not in sent:
                    sent.append(b.id)
                continue
            if b.id in sent:
                a["tries"] += 1            # it came back with its cargo
            if a["tries"] >= SEA_UNLOAD_TRIES:
                a["sent"] = sorted(sent)
                return self._abort_sealift(units)
            w.cmd_unload([b.id], lz[0], lz[1])
            if b.order == "unload":
                if b.id not in sent:
                    sent.append(b.id)
                    self.sea_trips += 1
            else:
                a["tries"] += 1
        a["sent"] = sorted(sent)
        # new loads (after the assault only as reinforcements)
        lifting = a["state"] in ("lift", "hold") or (
            a["state"] == "assault" and p.get("lift_reinforce", False))
        if lifting:
            self._assign_boats(here, pz, boats)
        # units waiting for a boat gather at the pier
        taken = self._cargo_claims(boats)
        wait = [u.id for u in here if u.id not in taken and u.order == "idle" and not u.moving
                and _dist(u.x, u.y, pz[0], pz[1]) > LIFT_PZ_TILES * TILE]
        if wait and (lifting or a["state"] == "assemble"):
            self._move(wait, pz[0], pz[1])
        if a["state"] == "assault" and there:
            return self._airlift_assault(there, air, here, aboard)
        if a["state"] == "assault":
            a["state"] = "hold"         # the landed units fell: lift on
        if there:
            self._hold_lz(there, lz)
        return True

    def _park_boats(self) -> None:
        """Boats that are not on a job go to the harbor and wait there (it
        repairs them); a boat with a load and no sealift to send it puts the
        load ashore at the pier."""
        w = self.world
        boats = self._boat_units()
        if not boats:
            return
        a = self.airlift
        sea = a is not None and a.get("sea")
        harbor = self._harbor()
        if harbor is None:
            return
        for b in boats:
            if b.order in ("pickup", "unload"):
                continue
            if b.has_cargo:
                if not sea and b.order in ("idle", "guard") and not b.moving:
                    pier = self._pier(harbor, b)
                    if pier is not None:
                        w.cmd_unload([b.id], pier[1][0], pier[1][1])
                continue
            if b.order in ("idle", "guard") and not b.moving and \
                    _dist(b.x, b.y, harbor.x, harbor.y) > SEA_PARK_TILES * TILE:
                spot = w.ship_berth(harbor, b)
                if spot is not None:
                    w.cmd_move([b.id], spot[0], spot[1])

    def _watch_harbor(self, own_b) -> None:
        """Section 93, every think: remember when armed enemy ships were last at
        an own harbor, a site included (``navy["foe_t"]``: one seen within
        ``FLEET_GUARD_TILES`` of it; :meth:`_detect_threats` adds one that shot at
        it)."""
        w = self.world
        for hb in own_b:
            if hb.role == "harbor" and hb.alive and any(
                    e.kind == "unit" and e.defn.naval and e.weapons
                    for e in w.visible_enemies(self.pid, hb.x, hb.y, FLEET_GUARD_TILES * TILE)):
                self.navy["foe_t"] = self.time
                break

    def _harbor_foe_age(self) -> float:
        """Seconds since armed enemy ships were last at an own harbor
        (:meth:`_watch_harbor`; never: a very long time)."""
        t = self.navy["foe_t"]
        return self.time - t if t >= 0.0 else 1e9

    def _harbor_raided(self) -> bool:
        """Section 93: were armed enemy ships at an own harbor within the last
        ``HARBOR_RAID_KEEP`` s?"""
        return self._harbor_foe_age() < HARBOR_RAID_KEEP

    def _warship_first(self, queued) -> bool:
        """Section 93: enemy warships are at the harbor and the AI has had no
        warship yet - its first one comes before the landing craft and is saved
        for at once.  Only the first one ever, and not before the profile's
        ``navy_after``."""
        role = self._warship_role()
        if role is None or int(self.prof.get("warships", 0)) <= 0 or \
                self.time < self.prof["navy_after"] or not self._harbor_raided() or \
                self._harbor() is None or not self._navy_wanted():
            return False
        self._sync_warships()
        return self.navy["warships_built"] == 0 and not queued(role)

    def _train_boats(self, reserve, defending, queued, free_producer) -> bool:
        """Island mode with a harbor: keep ``boats`` landing craft.  The first
        one is saved for; more come from spare oil; a lost one is replaced
        after ``heavy_gap``; with enemy warships about the first warship comes
        first (section 93).  True when the army should wait for the oil."""
        w = self.world
        if defending or not self._island_mode():
            return False
        self._sync_boats()
        if self._harbor() is None:
            return False
        have = len(self.boats)
        q = queued("landing_craft")
        if have + q >= int(self.prof.get("boats", 1)) or self.time < self.boat_next_t:
            return False
        if not self._sea_route():
            return False
        if self._warship_first(queued) and free_producer(self._warship_role()) is not None:
            return False                # (enemy warships at the harbor: section 93)
        b = free_producer("landing_craft")
        if b is None:
            return False
        cost = data.unit_def(self.faction, "landing_craft").cost
        spare = w.players[self.pid].oil - reserve
        if have + q == 0:
            if spare < cost:
                return True             # save up for the first boat
        elif spare < cost + 500.0:
            return False
        return bool(w.cmd_train(b.id, "landing_craft"))

    # ==================================================================
    # SECTION 60: warships - when a navy is useful, training, the fleet
    # ==================================================================
    def _warship_role(self) -> Optional[str]:
        """The faction's warship (Coalition: corvette, Raiders: U-Boat)."""
        for r in WARSHIP_ROLES:
            if data.unit_available(self.faction, r):
                return r
        return None

    def _site_tiles(self) -> int:
        """How far (tiles) from the main building harbors and naval refineries
        may stand: ``HARBOR_SITE_TILES``, ``SHORE_FAR_TILES`` when the shore is
        farther away (section 99)."""
        self._home_waters()
        return self._hw_cache[3] if self._hw_cache is not None else HARBOR_SITE_TILES

    def _home_waters(self) -> Dict[int, int]:
        """``{water body (npf component): its size}`` of the open water
        (bodies of at least ``NAVY_MIN_WATER`` tiles) that touches the home
        land within ``HARBOR_SITE_TILES`` of the main building: where a
        harbor could stand.  Cached on the water components and the main
        building's tile (derived from the world only, never saved)."""
        w = self.world
        npf = getattr(w, "npf", None)
        pf = self._pf()
        hq = self._hq()
        if npf is None or pf is None or hq is None:
            return {}
        lst = npf._components()
        home = self._home_comp()
        cx0, cy0 = int(hq.x // TILE), int(hq.y // TILE)
        key = (cx0, cy0, home, pf.tcomp_version)
        c = self._hw_cache
        if c is not None and c[0] is lst and c[1] == key:
            return c[2]
        out: Dict[int, int] = {}
        r = HARBOR_SITE_TILES
        for r in (HARBOR_SITE_TILES, SHORE_FAR_TILES):
            found = self._shore_waters(cx0, cy0, r, home)
            if found:
                sizes = Counter(v for v in lst if v in found)
                out = {k: n for k, n in sizes.items() if n >= NAVY_MIN_WATER}
            if out or not w.map.sea_fields:
                break
        self._hw_cache = (lst, key, out, r)
        return out

    def _shore_waters(self, cx0: int, cy0: int, r: int, home: int) -> set:
        """Water bodies that touch the home land within ``r`` tiles."""
        m, npf, pf = self.world.map, self.world.npf, self._pf()
        found = set()
        for ty in range(max(0, cy0 - r), min(m.height, cy0 + r + 1)):
            for tx in range(max(0, cx0 - r), min(m.width, cx0 + r + 1)):
                if not npf.passable(tx, ty) or m.bridge_at(tx, ty) is not None:
                    continue
                comp = npf.component(tx, ty)
                if not comp or comp in found:
                    continue
                for oy in (-1, 0, 1):
                    for ox in (-1, 0, 1):
                        if (ox or oy) and pf.terrain_passable(tx + ox, ty + oy) and \
                                (not home or pf.terrain_component(tx + ox, ty + oy) == home):
                            found.add(comp)
                            break
                    if comp in found:
                        break
        return found

    def _water_comp(self, x: float, y: float) -> int:
        """Water body (npf component) at (x, y) or next to it (0: none)."""
        npf = self.world.npf
        tx, ty = int(x // TILE), int(y // TILE)
        c = npf.component(tx, ty)
        if c:
            return c
        near = npf.nearest_passable(tx, ty, max_radius=2)
        return npf.component(*near) if near is not None else 0

    def _check_navy(self, visible) -> None:
        """Off Islands maps a navy is useful (``navy_on``, latched) once (a)
        an enemy ship or waterside building was seen on a water body that
        touches the home land, or a ship hit an own unit / building from such
        water, or (b) (``navy_reach``: normal / hard) that water comes within
        ``NAVY_REACH_TILES`` of a known enemy key building, or (c) near an enemy
        start (``_navy_shared``, section 84).  Reads the world only; on maps without such water nothing changes."""
        if self.navy_on or self._warship_role() is None or self._hq() is None:
            return
        w = self.world
        if getattr(w, "npf", None) is None or self._island_mode():
            return
        homes = self._home_waters()
        if not homes:
            return                      # (no water worth a harbor next to the base)
        enemies = set(self._enemy_pids())
        pts = []
        for e in visible:
            if e.owner not in enemies:
                continue
            if e.kind == "unit" and e.defn.naval:
                pts.append(("ships", e.x, e.y))
            elif e.kind == "building" and getattr(e, "in_water", False):
                for rx, ry in w._ring_rect(e.tx, e.ty, e.w, e.h):
                    if w.npf.passable(rx, ry):
                        pts.append(("ships", (rx + 0.5) * TILE, (ry + 0.5) * TILE))
                        break
        for e in list(w.buildings_of(self.pid)) + list(w.units_of(self.pid)):
            att = w.get(getattr(e, "last_attacker", None))
            if att is not None and att.alive and att.kind == "unit" and att.defn.naval and \
                    att.owner in enemies:
                pts.append(("attacked", att.x, att.y))
        if pts:
            for why, x, y in pts:
                if self._water_comp(x, y) in homes:
                    self._navy_latch(why, x, y)
                    return
        if self.time - self.navy_check_t < NAVY_CHECK_S:
            return
        self.navy_check_t = self.time
        if not self.prof.get("navy_reach", False) or not self._navy_reach(homes, enemies):
            self._navy_shared(homes)

    def _navy_shared(self, homes) -> None:
        """Section 80: the home water also comes within ``navy_shared`` tiles of an
        enemy start (the starts are known from the setup): both sides can sail on
        it, so ships are worth having before anything was scouted."""
        r = float(self.prof.get("navy_shared", 0.0)) * TILE
        if r <= 0:
            return
        npf = self.world.npf
        m = self.world.map
        n = int(r // TILE) + 1
        best = None
        for ex, ey in self._enemy_starts():
            cx, cy = int(ex // TILE), int(ey // TILE)
            for ty in range(max(0, cy - n), min(m.height, cy + n + 1)):
                for tx in range(max(0, cx - n), min(m.width, cx + n + 1)):
                    if not npf.passable(tx, ty) or npf.component(tx, ty) not in homes:
                        continue
                    x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                    d = _dist(x, y, ex, ey)
                    if d <= r and (best is None or d < best[0]):
                        best = (d, x, y)
        if best is not None:
            self._navy_latch("shared", best[1], best[2])

    def _navy_reach(self, homes, enemies) -> bool:
        """Home water close to a known enemy key building: latch it."""
        w = self.world
        npf = w.npf
        m = w.map
        r = NAVY_REACH_TILES
        for bid in sorted(self.known_buildings):
            v = self.known_buildings[bid]
            if v[0] not in NAVY_KEY_ROLES or self._kb_owner(bid, v) not in enemies:
                continue
            bx, by = v[1], v[2]
            cx0, cy0 = int(bx // TILE), int(by // TILE)
            best = None
            for ty in range(max(0, cy0 - r), min(m.height, cy0 + r + 1)):
                for tx in range(max(0, cx0 - r), min(m.width, cx0 + r + 1)):
                    if not npf.passable(tx, ty) or npf.component(tx, ty) not in homes:
                        continue
                    x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                    d = _dist(x, y, bx, by)
                    if d <= r * TILE and (best is None or d < best[0]):
                        best = (d, x, y)
            if best is not None:
                self._navy_latch("reach", best[1], best[2])
                return True
        return False

    def _navy_latch(self, why: str, x: float, y: float) -> None:
        self.navy_on = True
        self.navy_why = why
        self.navy_pt = [float(x), float(y)]

    def _navy_goal(self) -> Dict[int, Tuple[int, int]]:
        """``{water body: goal tile}`` of the useful water off Islands maps
        (for :meth:`_harbor_spot`): the body of ``navy_pt`` if it touches the
        home land, else {}."""
        if not self.navy_on or self.navy_pt is None or getattr(self.world, "npf", None) is None:
            return {}
        x, y = self.navy_pt
        c = self._water_comp(x, y)
        if not c or c not in self._home_waters():
            return {}
        return {c: (int(x // TILE), int(y // TILE))}

    def _navy_wanted(self) -> bool:
        """Does the AI keep warships (Islands with a sea route, or ``navy_on``)?"""
        if self._warship_role() is None:
            return False
        if self._island_mode():
            return self._sea_route()
        return self.navy_on

    def _warship_units(self) -> list:
        w = self.world
        return [s for s in (w.get(i) for i in sorted(self.warships))
                if s is not None and s.alive]

    def _sync_warships(self) -> None:
        """Forget lost warships (a replacement waits ``warship_gap``) and adopt
        the new ones."""
        w = self.world
        for i in sorted(self.warships):
            s = w.get(i)
            if s is None or not s.alive:
                self.warships.discard(i)
                self.navy["warship_losses"] += 1
                if self.aux_decks.pop(i, None):
                    self.navy["aux_losses"] += 1    # (its deck vehicle died with it)
                if self.aux_job is not None and self.aux_job["ship"] == i:
                    self._aux_drop(failed=False)
                self.warship_next_t = self.time + self.prof.get("warship_gap", 300.0)
        for u in w.units_of(self.pid):
            if u.alive and u.role in WARSHIP_ROLES and u.id not in self.warships:
                self.warships.add(u.id)
                self.navy["warships_built"] += 1
                if self.navy["first_ship_t"] < 0:
                    self.navy["first_ship_t"] = self.time
        alive = self.warships
        self.fleet_repair = [i for i in self.fleet_repair if i in alive]
        if self.fleet is not None:
            self.fleet["ships"] = [i for i in self.fleet["ships"] if i in alive]
        if self.mine_job is not None and self.mine_job[0] not in alive:
            self.mine_job = None

    def _train_warships(self, reserve, defending, queued, free_producer) -> bool:
        """Keep ``warships`` corvettes / U-Boats at the harbor while a navy is
        useful (Islands: after the first landing craft).  The first two are
        saved for once the army stands, further ones need spare oil
        (+ ``WARSHIP_SPARE``); a lost one is replaced after ``warship_gap``.
        Never while defending.  Section 93, enemy warships at the harbor and no
        warship built yet (:meth:`_warship_first`): the first one comes before
        the landing craft and is saved for at once - also while the base
        defends itself, as long as nothing but ships threatens it (the army
        cannot reach them) and at least 4 fighters stand.  True when one was
        ordered or the army waits for the oil."""
        w = self.world
        want = int(self.prof.get("warships", 0))
        role = self._warship_role()
        if want <= 0 or role is None or self._harbor() is None:
            return False
        first = self._warship_first(queued)
        if defending:
            if not first or self.time - self.dry_threat_t < 8.0:
                return False            # (an enemy on the ground or in the air: the army first)
            _, _, combat = self._classify_units()
            if sum(1 for u in combat if self._is_fighter(u)) < 4:
                return False            # (overrun: every drop of oil goes to the army)
        if not self._navy_wanted():
            return False
        self._sync_warships()
        if self._island_mode() and not self.boats and int(self.prof.get("boats", 0)) > 0 and \
                not first and self.time >= self.boat_next_t:
            # (the landing craft come first - unless enemy warships are at the harbor
            # or a lost landing craft cannot be replaced yet: section 93)
            return False
        have = len(self.warships)
        q = queued(role)
        if self._island_mode() and have >= 1 and self.time >= self.boat_next_t and \
                len(self.boats) + queued("landing_craft") < int(self.prof.get("boats", 0)):
            return False                # (a missing landing craft before more warships)
        if self.sea_fids and self._naval_refs(w.buildings_of(self.pid)):
            self._sync_sea_tankers()
            if not self.sea_tankers and not queued("oil_tanker") and self.time >= self.sea_next_t:
                return False            # (the first support ship of the sea oil comes first)
        if have + q >= want or self.time < self.warship_next_t:
            return False
        b = free_producer(role)
        if b is None:
            return False
        cost = data.unit_def(self.faction, role).cost
        spare = w.players[self.pid].oil - reserve
        if self.sea_crane is not None and any(self._sea_rig_of(f) is None for f in self.sea_fids):
            # (section 84: the crane is up for a sea oil rig - the income comes first)
            spare -= data.building_def(self.faction, "sea_oil_rig").cost
        if first or (have + q < min(FLEET_RAID_MIN, want) and (
                self._army_ready() or (have + q == 0 and self.navy["warships_built"] == 0 and
                                       self._save_for_big(self.prof["navy_after"])))):
            if spare < cost:
                return True             # save up for the first two (a raid needs them)
        elif spare < cost + WARSHIP_SPARE:
            return False
        return bool(w.cmd_train(b.id, role))

    # -- the fleet ------------------------------------------------------------
    def _manage_fleet(self, threatened: bool) -> None:
        """The warships' controller (every military think): damaged ships sail
        home to the harbor (``FLEET_REPAIR_HP`` -> ``FLEET_READY_HP``), the
        others escort a sealift, raid (``FLEET_RAID_MIN`` ready ships) or
        guard the home water (enemy ships, mines, posts at the harbor)."""
        self._sync_warships()
        ships = self._warship_units()
        if not ships:
            self.fleet = None
            return
        w = self.world
        now = self.time
        if self.navy["first_fire_t"] < 0 and any(s.last_fire > 0.0 for s in ships):
            self.navy["first_fire_t"] = now
        held = [s.id for s in ships if getattr(s, "hold_fire", False)]
        if held:
            w.cmd_hold_fire(held, False)
        harbor = self._harbor()
        ready = []
        for s in ships:
            if s.order == "bombard":
                continue                # (shelling a sniper / outpost mark: section 69)
            if s.id in self.fleet_repair:
                if harbor is None or s.hp >= FLEET_READY_HP * s.max_hp:
                    self.fleet_repair.remove(s.id)
                else:
                    self._ship_home(s, harbor)
                    continue
            elif harbor is not None and s.hp < FLEET_REPAIR_HP * s.max_hp:
                self.fleet_repair.append(s.id)
                self.navy["repairs"] += 1
                self._ship_home(s, harbor, force=True)
                continue
            ready.append(s)
        a = self.airlift
        sealift = a is not None and a.get("sea") and a["state"] in ("lift", "hold", "assault")
        ready = self._manage_aux(ships, ready, harbor, bool(sealift))
        if sealift and ready:
            if self.fleet is None or self.fleet.get("kind") != "escort":
                self.fleet = {"kind": "escort", "tid": None, "spot": None, "t": now,
                              "ships": [s.id for s in ready]}
                self.navy["escorts"] += 1
            self.convoy = {}                # (the sealift comes first: section 62)
            self._fleet_escort(ready, a)
            return
        if self.fleet is not None and self.fleet.get("kind") == "escort":
            self.fleet = None
        if self.convoy or self.sea_tankers:
            ready = self._fleet_convoy(ships, ready)
        if self.fleet is None and len(ready) >= FLEET_RAID_MIN and now >= self.fleet_next_t \
                and int(self.prof.get("warships", 0)) >= FLEET_RAID_MIN:
            self._fleet_start_raid(ready)
        if self.fleet is not None and self.fleet.get("kind") == "sweep":
            ready = self._fleet_drive_sweep(ready)
        if self.fleet is not None and self.fleet.get("kind") == "raid":
            ready = self._fleet_drive_raid(ready)
        self._fleet_defend(ready, harbor, threatened)

    def _ship_comp(self, s) -> int:
        return self._water_comp(s.x, s.y)

    # -- tanker escorts (section 62) ---------------------------------------------
    def _convoy_active(self, u) -> bool:
        """Is oil tanker ``u`` out on the water for its job (hauling between rig
        and refinery, or building a sea rig with its crane)?"""
        if u.order == "tank":
            return u.tank_state in CONVOY_STATES
        return u.order == "build" and u.build_id is not None

    def _convoy_dest(self, u) -> Tuple[float, float]:
        """Where tanker ``u`` is heading (its path goal, else its rig /
        refinery / building site)."""
        if u.goal is not None:
            return u.goal
        w = self.world
        if u.order == "build":
            b = w.get(u.build_id)
        elif u.tank_state in ("to_ref", "unloading"):
            b = w.nearest_naval_refinery(self.pid, u.x, u.y)
        else:
            b = w.get(u.tank_rig) if u.tank_rig is not None else None
        return (b.x, b.y) if b is not None else (u.x, u.y)

    def _convoy_watch(self, tankers) -> None:
        """Note alerts (``convoy_alert_t``): an armed enemy ship seen on the
        water of an own tanker, an own tanker or sea rig hit (hp drop since
        the last look) or a tanker lost."""
        w = self.world
        now = self.time
        alert = False
        hp = {}
        for u in tankers:
            hp[u.id] = u.hp
        for b in w.buildings_of(self.pid):
            if b.alive and b.role == "sea_oil_rig":
                hp[b.id] = b.hp
        for i in sorted(self.convoy_hp):
            # a tanker / rig gone (a rig sold on a dry field counts too) or hit
            if i not in hp or hp[i] < self.convoy_hp[i] - 1e-6:
                alert = True
        self.convoy_hp = hp
        if not alert and tankers:
            comps = {self._water_comp(u.x, u.y) for u in tankers}
            comps.discard(0)
            enemies = set(self._enemy_pids())
            for e in w.visible_enemies(self.pid):
                if e.owner in enemies and e.kind == "unit" and e.defn.naval and e.weapons \
                        and self._water_comp(e.x, e.y) in comps:
                    alert = True
                    break
        if alert:
            if now - self.convoy_alert_t >= CONVOY_ALERT_S:
                self.navy["convoy_alerts"] += 1
            self.convoy_alert_t = now

    def _convoy_reason(self, u) -> str:
        """Why tanker ``u`` wants an escort now: "alert" (recent alert),
        "danger" (known defences on its way), "always" (hard: spare ships)
        or "" (none)."""
        if self.time - self.convoy_alert_t < CONVOY_ALERT_S:
            return "alert"
        dx, dy = self._convoy_dest(u)
        pts = [(u.x, u.y), (dx, dy), ((u.x + dx) / 2, (u.y + dy) / 2)]
        rig = self.world.get(u.tank_rig) if u.order == "tank" and u.tank_rig is not None \
            else None
        if rig is not None:
            pts.append((rig.x, rig.y))          # (it comes back there)
        for x, y in pts:
            if self._sea_danger(x, y) > 0:
                return "danger"
        if self.prof.get("convoy_always", False):
            return "always"
        return ""

    def _fleet_convoy(self, ships, ready) -> list:
        """Escort the oil tankers out on the water (section 62): up to
        ``convoy_escorts`` ready warships, one per tanker / rig convoy while
        there is a reason (``_convoy_reason``); with 3+ warships one stays for
        the harbor.  An escort sails ahead of its tanker, fights enemies that
        come near it and converges on its attacker.  Returns the ready ships
        that are not escorting."""
        w = self.world
        now = self.time
        tankers = self._sea_tanker_units()
        if self.convoy_tick_t >= 0.0 and self.convoy:
            self.navy["convoy_s"] += len(self.convoy) * max(0.0, now - self.convoy_tick_t)
        self.convoy_tick_t = now
        self._convoy_watch(tankers)
        want = int(self.prof.get("convoy_escorts", 0))
        ready_ids = {s.id for s in ready}
        by_id = {u.id: u for u in tankers}
        reasons = {u.id: self._convoy_reason(u) for u in tankers if self._convoy_active(u)}
        # (a tanker that pauses for a moment keeps its escort)
        for tid in reasons:
            self.convoy_seen[tid] = now
        self.convoy_seen = {t: v for t, v in self.convoy_seen.items()
                            if t in by_id and now - v < CONVOY_KEEP_S}
        kept = {t: self._convoy_reason(by_id[t]) for t in set(self.convoy.values())
                if t in self.convoy_seen and t not in reasons}
        # end escorts: the tanker idles / is gone, the ship repairs, no reason left
        for sid in sorted(self.convoy):
            tid = self.convoy[sid]
            u = by_id.get(tid)
            if u is None:
                self.navy["convoy_losses"] += 1         # (the escorted tanker is lost)
                del self.convoy[sid]
            elif sid not in ready_ids or not (reasons.get(tid) or kept.get(tid)) or want <= 0:
                del self.convoy[sid]
            else:
                s = w.get(sid)
                if self._water_comp(s.x, s.y) != self._water_comp(u.x, u.y):
                    del self.convoy[sid]
        keep = 1 if len(ships) >= 3 else 0
        cap = min(want, max(0, len(ready) - keep))
        for sid in sorted(self.convoy, reverse=True):
            if len(self.convoy) > cap and (reasons.get(self.convoy[sid]) or "always") == "always":
                del self.convoy[sid]            # (a ship went home: keep one there)
        if want > 0 and reasons:
            raid = set(self.fleet["ships"]) if self.fleet is not None else set()
            # tankers by need: a real threat first, then the ones without escort
            todo = sorted((t for t in reasons if reasons[t]),
                          key=lambda t: (reasons[t] == "always", t))
            while len(self.convoy) < cap and todo:
                guarded = Counter(self.convoy.values())
                groups = Counter(self._convoy_group(by_id[t]) for t in guarded.elements())
                # one escort per rig convoy first, then a second one
                pick = None
                for t in todo:
                    k = (groups[self._convoy_group(by_id[t])], guarded[t],
                         reasons[t] == "always", t)
                    if pick is None or k < pick[0]:
                        pick = (k, t)
                t = pick[1]
                u = by_id[t]
                comp = self._water_comp(u.x, u.y)
                cands = [s for s in ready if s.id not in self.convoy and
                         (reasons[t] != "always" or s.id not in raid) and
                         self._water_comp(s.x, s.y) == comp]
                if not cands:
                    todo.remove(t)
                    continue
                s = min(cands, key=lambda s: (s.id in raid, self._aux_escort_rank(s),
                                              _dist(s.x, s.y, u.x, u.y), s.id))
                self.convoy[s.id] = t
                self.navy["convoys"] += 1
                if self.navy["convoy_t"] < 0:
                    self.navy["convoy_t"] = now
                if s.id in raid:
                    self.fleet["ships"] = [i for i in self.fleet["ships"] if i != s.id]
        if not self.convoy:
            return ready
        rank: Dict[int, int] = {}
        for sid in sorted(self.convoy):
            s = w.get(sid)
            u = by_id[self.convoy[sid]]
            n = rank.get(u.id, 0)
            rank[u.id] = n + 1
            self._convoy_drive(s, u, n)
        return [s for s in ready if s.id not in self.convoy]

    def _convoy_group(self, u) -> Tuple[str, int]:
        """The rig convoy of tanker ``u`` (tankers hauling from one rig)."""
        if u.order == "tank" and u.tank_rig is not None:
            return ("rig", u.tank_rig)
        return ("tanker", u.id)

    def _convoy_drive(self, s, u, n: int) -> None:
        """Escort ``s`` of tanker ``u`` (``n``: the tanker's second escort
        keeps behind it): fight the tanker's attacker and enemies near it,
        else sail ahead of it on its route."""
        w = self.world
        enemies = set(self._enemy_pids())
        foes = []
        att = w.get(getattr(u, "last_attacker", None))
        if att is not None and att.alive and att.owner in enemies and u.hp < u.max_hp and \
                self.time - self.convoy_alert_t < 10.0 and \
                _dist(att.x, att.y, u.x, u.y) <= CONVOY_REACT_TILES * TILE and \
                w.is_visible_to(att, self.pid) and s.can_attack(att):
            foes.append(att)                # (hit just now: converge on it)
        near = [e for e in w.visible_enemies(self.pid, u.x, u.y, CONVOY_GUARD_TILES * TILE)
                if e.owner in enemies and e.alive and s.can_attack(e) and
                not (e.kind == "building" and e.defn.wall) and
                ((e.kind == "unit" and e.defn.naval) or (s.defn.shells and e.weapons))]
        near.sort(key=lambda e: (not (e.kind == "unit" and e.defn.naval), not e.weapons,
                                 _dist(e.x, e.y, u.x, u.y), e.id))
        foes.extend(e for e in near if e not in foes)
        for e in foes[:4]:
            before = (s.order, s.target_id, getattr(s, "attack_pos", None))
            done = self._ship_attack(s, e)
            if not done and e.kind == "unit" and e.defn.naval:
                self._ship_go(s, e.x, e.y)
                done = True
            if not done:
                spot = self._firing_spot(s, e)
                if spot is not None and _dist(spot[0], spot[1], u.x, u.y) <= \
                        (CONVOY_GUARD_TILES + 4) * TILE:
                    self._ship_go(s, *spot)
                    done = True
            if done:
                if (s.order, s.target_id, getattr(s, "attack_pos", None)) != before:
                    self.navy["convoy_fights"] += 1     # (an engage order given)
                return
        # follow: ahead of the tanker on its way (the second escort behind it)
        dx, dy = self._convoy_dest(u)
        d = _dist(u.x, u.y, dx, dy)
        lead = CONVOY_LEAD_TILES * TILE * (1.0 if n == 0 else -0.8)
        off = _dist(s.x, s.y, u.x, u.y)
        if off > 2 * CONVOY_FAR_TILES * TILE and d > lead:
            # still far off: a warship is hardly faster than a tanker, so meet it on its
            # route where both can be at the same time (at the latest where it is going)
            v = max(1.0, u.defn.speed) / max(1.0, s.defn.speed)
            k = next((k / 8 for k in range(1, 8) if _dist(
                s.x, s.y, u.x + (dx - u.x) * k / 8, u.y + (dy - u.y) * k / 8) * v <= d * k / 8), 1.0)
            lead = max(abs(lead), k * d)
        if d > 1.0:
            lead = min(lead, d) if lead > 0 else lead
            x, y = u.x + (dx - u.x) / d * lead, u.y + (dy - u.y) / d * lead
        else:
            x, y = u.x, u.y
        npf = w.npf
        comp = self._water_comp(u.x, u.y)
        tx, ty = int(x // TILE), int(y // TILE)
        if not npf.passable(tx, ty) or npf.component(tx, ty) != comp:
            near_t = npf.nearest_passable(tx, ty, comp, max_radius=3)
            if near_t is not None:
                x, y = (near_t[0] + 0.5) * TILE, (near_t[1] + 0.5) * TILE
            else:
                x, y = u.x, u.y
        far = _dist(s.x, s.y, u.x, u.y) > CONVOY_FAR_TILES * TILE
        ap = getattr(s, "attack_pos", None)
        going = s.order == "attack_move" and ap is not None and s.moving
        if going and not far and _dist(ap[0], ap[1], x, y) <= CONVOY_MOVE_TILES * TILE:
            return
        if not going and not far and _dist(s.x, s.y, x, y) <= CONVOY_MOVE_TILES * TILE:
            return
        self._ship_go(s, x, y)

    def _ship_go(self, s, x: float, y: float) -> None:
        """Attack-move ship ``s`` to (x, y) unless it is already on the way or there."""
        ap = getattr(s, "attack_pos", None)
        if s.order == "attack_move" and ap is not None and \
                _dist(ap[0], ap[1], x, y) < 1.5 * TILE:
            return
        if s.order in ("idle", "guard") and not s.moving and _dist(s.x, s.y, x, y) < 1.5 * TILE:
            return
        self.world.cmd_attack_move([s.id], x, y)

    def _ship_attack(self, s, e) -> bool:
        """Ship ``s`` fires at ``e`` if it can hit it from where it is (no
        chase: a land target may be out of reach of every water tile)."""
        if not s.can_attack(e) or gap(s, e) > s.range_vs(e):
            return False
        if s.order == "attack" and s.target_id == e.id:
            return True
        if self.world.cmd_attack([s.id], e.id):
            self.navy["attack_orders"] += 1
            return True
        return False

    def _ship_home(self, s, harbor, force: bool = False) -> None:
        """Send ``s`` to its post at the harbor (it repairs ships there)."""
        if not force and s.order in ("move", "attack_move") and s.moving:
            return
        x, y = self._fleet_post(harbor, s)
        if _dist(s.x, s.y, x, y) > 1.5 * TILE:
            self.world.cmd_move([s.id], x, y)

    def _fleet_post(self, harbor, s) -> Tuple[float, float]:
        """The water spot near the harbor (``FLEET_POST_TILES``, inside its
        repair reach) where warship ``s`` waits; the ships spread over the
        spots by their order in ``warships``."""
        w = self.world
        npf = w.npf
        comp = self._ship_comp(s)
        hx, hy = harbor.x, harbor.y
        r0, r1 = FLEET_POST_TILES
        cx0, cy0 = int(hx // TILE), int(hy // TILE)
        r = int(r1) + 1
        posts = []
        for ty in range(cy0 - r, cy0 + r + 1):
            for tx in range(cx0 - r, cx0 + r + 1):
                if not npf.passable(tx, ty) or (comp and npf.component(tx, ty) != comp):
                    continue
                x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                d = _dist(x, y, hx, hy)
                if r0 * TILE <= d <= r1 * TILE and \
                        all(_dist(x, y, px, py) >= 2.0 * TILE for _d, px, py in posts):
                    posts.append((d, x, y))
        if not posts:
            spot = w.ship_berth(harbor, s)
            return spot if spot is not None else (s.x, s.y)
        posts.sort()
        ids = sorted(self.warships)
        i = ids.index(s.id) if s.id in ids else 0
        _d, x, y = posts[i % len(posts)]
        return x, y

    def _firing_spot(self, s, e) -> Optional[Tuple[float, float]]:
        """A water tile of ship ``s``'s own water body from which it reaches
        target ``e`` (``FLEET_RANGE_SHARE`` of its range, at least
        ``FLEET_MIN_TILES`` off for a Corvette), the one nearest the ship.
        None: no such tile (out of reach from the water)."""
        if not s.can_attack(e):
            return None
        w = self.world
        npf = w.npf
        comp = self._ship_comp(s)
        if not comp:
            return None
        rng = s.range_vs(e) * FLEET_RANGE_SHARE
        lo = FLEET_MIN_TILES * TILE if s.defn.shells else 0.0
        x0, y0, x1, y1 = e.rect_px()
        r = int(rng // TILE) + 2
        cx0, cy0 = int(e.x // TILE), int(e.y // TILE)
        m = w.map
        best = None
        for ty in range(max(0, cy0 - r), min(m.height, cy0 + r + 1)):
            for tx in range(max(0, cx0 - r), min(m.width, cx0 + r + 1)):
                if not npf.passable(tx, ty) or npf.component(tx, ty) != comp:
                    continue
                x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                d = point_rect_dist(x, y, x0, y0, x1, y1)
                if d > rng or d < lo:
                    continue
                k = (_dist(x, y, s.x, s.y), ty, tx)
                if best is None or k < best[0]:
                    best = (k, x, y)
        return None if best is None else (best[1], best[2])

    def _sea_danger(self, x: float, y: float) -> float:
        """Known defences covering (x, y) plus the cannons of enemy harbors."""
        d = self._danger_at(x, y)
        for bid, v in self.known_buildings.items():
            if v[0] == "harbor" and _dist(x, y, v[1], v[2]) <= 11 * TILE and \
                    self._kb_owner(bid, v) != self.pid:
                d += 100.0
        return d

    def _fleet_target(self, ships) -> Optional[Tuple[int, float, float]]:
        """``(target id, x, y of a firing spot)`` for a raid by ``ships``:
        enemy ships in sight and known enemy buildings that some ship can hit
        from a water tile of its own water body; the most valuable, near and
        least defended first.  None: nothing in reach."""
        w = self.world
        enemies = set(self._enemy_pids())
        cands = {}
        for e in w.visible_enemies(self.pid):
            if e.owner in enemies and e.kind == "unit" and e.defn.naval and e.alive:
                cands[e.id] = e
        for bid in sorted(self.known_buildings):
            e = w.get(bid)
            if e is not None and e.alive and e.kind == "building" and e.owner in enemies and \
                    not e.defn.wall:
                cands[bid] = e
        harbor = self._harbor()
        hx, hy = (harbor.x, harbor.y) if harbor is not None else (ships[0].x, ships[0].y)
        best = None
        blockers = self._shore_blockers() if self.sea_routes else ()
        for eid in sorted(cands):
            e = cands[eid]
            val = FLEET_TARGET_VALUE.get(e.role, 1.5)
            if e.kind == "building" and getattr(e, "in_water", False):
                val += 1.5
            if eid in blockers:
                val += SHORE_RAID_BONUS     # (it keeps an own rig's hauling paused: 63)
            if _dist(e.x, e.y, hx, hy) > 120 * TILE:
                continue
            for s in ships:
                if not s.can_attack(e):
                    continue
                spot = self._firing_spot(s, e)
                if spot is None:
                    continue
                score = 10.0 * val - 0.15 * _dist(spot[0], spot[1], hx, hy) / TILE - \
                    0.05 * self._sea_danger(*spot)
                if best is None or score > best[0]:
                    best = (score, eid, spot[0], spot[1])
                break
        return None if best is None else (best[1], best[2], best[3])

    def _fleet_start_raid(self, ready) -> None:
        got = self._fleet_target(ready)
        if got is None:
            self.fleet_next_t = self.time + FLEET_SEARCH_PAUSE
            if self.prof.get("navy_sweep", False):
                self._fleet_start_sweep(ready)
            return
        tid, x, y = got
        self.fleet = {"kind": "raid", "tid": tid, "spot": [x, y], "t": self.time,
                      "ships": [s.id for s in ready]}
        self.navy["raids"] += 1

    def _fleet_end_raid(self) -> None:
        self.fleet = None
        self.fleet_next_t = self.time + FLEET_RAID_PAUSE

    # -- patrols (section 69) ----------------------------------------------------
    def _sweep_points(self, ships) -> List[list]:
        """Water spots of the ships' water body for a patrol: the one nearest
        to the (guessed) enemy base first, then up to two more on the enemy's
        side, far from each other; none nearer than ``FLEET_SWEEP_MIN_TILES``
        to the harbor.  [] when the water does not lead anywhere."""
        w = self.world
        npf = w.npf
        m = w.map
        comp = self._ship_comp(ships[0])
        if not comp:
            return []
        harbor = self._harbor()
        hx, hy = (harbor.x, harbor.y) if harbor is not None else (ships[0].x, ships[0].y)
        ex, ey = self._enemy_base()
        cands = []
        step = FLEET_SWEEP_STEP
        for ty in range(step // 2, m.height, step):
            for tx in range(step // 2, m.width, step):
                if not npf.passable(tx, ty) or npf.component(tx, ty) != comp:
                    continue
                x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
                dh = _dist(x, y, hx, hy)
                if dh < FLEET_SWEEP_MIN_TILES * TILE:
                    continue
                de = _dist(x, y, ex, ey)
                if de < dh:             # (the enemy's side of the water)
                    cands.append((de, x, y))
        if not cands:
            return []
        cands.sort()
        pts = [[cands[0][1], cands[0][2]]]
        while len(pts) < FLEET_SWEEP_POINTS:
            best = None
            for de, x, y in cands:
                d = min(_dist(x, y, p[0], p[1]) for p in pts)
                if d >= 8 * TILE and (best is None or d > best[0]):
                    best = (d, x, y)
            if best is None:
                break
            pts.append([best[1], best[2]])
        return pts

    def _fleet_start_sweep(self, ready) -> None:
        """No raid target is known: the ready ships patrol the enemy's side of
        their water (attack-move) to find ships, sea rigs, harbors and
        buildings at the shore; one ship stays home when three or more sail
        (harbor guard, mine layer)."""
        if self.time < self.sweep_next_t:
            return
        ships = list(ready)
        if len(ships) >= 3:
            ships = sorted(ships, key=lambda s: (s.mines <= 0, -s.hp, s.id))[1:]
        pts = self._sweep_points(ships)
        if not pts:
            self.sweep_next_t = self.time + 4 * FLEET_SWEEP_PAUSE
            return
        self.fleet = {"kind": "sweep", "tid": None, "spot": list(pts[0]), "t": self.time,
                      "ships": [s.id for s in ships], "pts": pts, "i": 0, "wt": self.time}
        self.navy["sweeps"] += 1

    def _fleet_drive_sweep(self, ready) -> list:
        """Sail the patrol's legs; a target in reach turns it into a raid.
        Returns the ready ships that are not on the patrol."""
        f = self.fleet
        now = self.time
        ids = set(f["ships"])
        sweepers = [s for s in ready if s.id in ids]
        rest = [s for s in ready if s.id not in ids]
        if not sweepers:
            self.fleet = None
            self.sweep_next_t = now + FLEET_SWEEP_PAUSE
            return ready
        got = self._fleet_target(sweepers)
        if got is not None:
            f.update(kind="raid", tid=got[0], spot=[got[1], got[2]], t=now)
            for k in ("pts", "i", "wt"):    # the sweep is over (a loaded raid has none)
                f.pop(k, None)
            self.navy["raids"] += 1
            return ready                # (the raid drives them in this think)
        pts = f.get("pts") or [f["spot"]]
        i = int(f.get("i", 0))
        if i == 0 and len(rest) > 1:
            # ships that left the yard meanwhile join on the first leg (one stays home)
            rest.sort(key=lambda s: (s.mines <= 0, -s.hp, s.id))
            f["ships"].extend(s.id for s in rest[1:])
            sweepers += rest[1:]
            rest = rest[:1]
        x, y = pts[min(i, len(pts) - 1)]
        if any(_dist(s.x, s.y, x, y) <= FLEET_SWEEP_ARRIVE * TILE for s in sweepers) or \
                now - f.get("wt", now) > FLEET_SWEEP_LEG:
            i += 1
            if i >= len(pts):
                self.fleet = None
                self.sweep_next_t = now + FLEET_SWEEP_PAUSE
                return ready            # (home again: repairs, mines)
            f["i"], f["wt"], f["spot"] = i, now, list(pts[i])
            x, y = pts[i]
        for s in sweepers:
            self._ship_go(s, x, y)
        return rest

    def _fleet_drive_raid(self, ready) -> list:
        """Sail the raid's ships to the firing spot and shoot the target; a
        destroyed target makes way for the next one in reach.  Returns the
        ready ships that are not on the raid."""
        w = self.world
        f = self.fleet
        ids = set(f["ships"])
        raiders = [s for s in ready if s.id in ids]
        rest = [s for s in ready if s.id not in ids]
        if not raiders or self.time - f["t"] > FLEET_RAID_TIMEOUT:
            self._fleet_end_raid()
            return ready
        tgt = w.get(f["tid"]) if f["tid"] is not None else None
        if tgt is None or not tgt.alive or (tgt.kind == "unit" and
                                            not w.is_visible_to(tgt, self.pid)):
            got = self._fleet_target(raiders)
            if got is None:
                self._fleet_end_raid()
                return ready
            f["tid"], f["spot"] = got[0], [got[1], got[2]]
            tgt = w.get(f["tid"])
        if tgt.kind == "building":
            self.aux_shore_t = self.time        # (section 71: a Bastion helps)
        sx, sy = f["spot"]
        for i, s in enumerate(raiders):
            if self._ship_attack(s, tgt):
                continue
            if s.can_attack(tgt) and tgt.kind == "unit":
                self._ship_go(s, tgt.x, tgt.y)      # (a ship moves: follow it)
                continue
            spot = (sx, sy)
            if i and s.can_attack(tgt):
                spot = self._firing_spot(s, tgt) or spot
            self._ship_go(s, *spot)
        return rest

    def _fleet_escort(self, ships, a) -> None:
        """A sealift runs: the warships sail with the boats to the landing
        berth; a Corvette shells the defences next to the landing shore from
        the water first, U-Boats hunt the enemy ships on the way."""
        w = self.world
        bx, by = a["bz"]
        lx, ly = a["lz"]
        enemies = set(self._enemy_pids())
        near = [e for e in w.visible_enemies(self.pid, lx, ly, FLEET_SHORE_TILES * TILE)
                if e.owner in enemies and e.alive and (e.weapons or e.kind == "unit")
                and not (e.kind == "building" and e.defn.wall)]
        near.sort(key=lambda e: (e.kind != "building", not e.weapons,
                                 _dist(e.x, e.y, lx, ly), e.id))
        if any(e.kind == "building" and e.weapons for e in near):
            self.aux_shore_t = self.time        # (section 71: shore defences)
        for s in ships:
            done = False
            if s.defn.shells:
                for e in near[:6]:
                    if self._ship_attack(s, e):
                        done = True
                        break
                    spot = self._firing_spot(s, e)
                    if spot is not None:
                        self._ship_go(s, *spot)
                        done = True
                        break
            if not done:
                self._ship_go(s, bx, by)

    def _fleet_defend(self, ships, harbor, threatened: bool) -> None:
        """Ships at home: engage enemy ships near the harbor / own waterside
        buildings, shell enemies attacking the base from the water
        (Corvette), lay sea mines, else wait at the harbor posts."""
        if not ships:
            return
        w = self.world
        enemies = set(self._enemy_pids())
        guards = [b for b in w.buildings_of(self.pid)
                  if b.alive and (b.role == "harbor" or getattr(b, "in_water", False))]
        foes = {}
        for g in guards:
            for e in w.visible_enemies(self.pid, g.x, g.y, FLEET_GUARD_TILES * TILE):
                if e.owner in enemies and e.alive and e.kind == "unit" and e.defn.naval:
                    foes[e.id] = e
        foes_l = [foes[k] for k in sorted(foes)]
        threat = None
        if threatened and self.threat_pos is not None:
            threat = self.threat_pos
        idle = []
        for s in ships:
            hit = [e for e in foes_l if s.can_attack(e)]
            if hit:
                e = min(hit, key=lambda e: (_dist(e.x, e.y, s.x, s.y), e.id))
                if not self._ship_attack(s, e):
                    self._ship_go(s, e.x, e.y)
                continue
            if threat is not None and s.defn.shells:
                tx, ty = threat
                cand = [e for e in w.visible_enemies(self.pid, tx, ty, 4 * TILE)
                        if e.owner in enemies and e.alive and s.can_attack(e)]
                cand.sort(key=lambda e: (_dist(e.x, e.y, tx, ty), e.id))
                if cand:
                    e = cand[0]
                    if self._ship_attack(s, e):
                        continue
                    spot = self._firing_spot(s, e)
                    if spot is not None and harbor is not None and \
                            _dist(spot[0], spot[1], harbor.x, harbor.y) <= 30 * TILE:
                        self._ship_go(s, *spot)
                        continue
            idle.append(s)
        if harbor is None:
            return
        idle = self._lay_mines(idle, harbor)
        for s in idle:
            if s.order in ("idle", "guard") and not s.moving:
                self._ship_home(s, harbor)

    # -- sea mines --------------------------------------------------------------
    def _mine_goal(self, harbor) -> Optional[Tuple[int, int]]:
        """A water tile on the enemy's side of the harbor's water."""
        if self._island_mode():
            reach = self._sea_reach()
            ex, ey = self._enemy_base()
            best = None
            for c in sorted(reach):
                for t in reach[c]:
                    k = (_dist((t[0] + 0.5) * TILE, (t[1] + 0.5) * TILE, ex, ey), t)
                    if best is None or k < best:
                        best = k
            return None if best is None else best[1]
        if self.navy_pt is not None:
            return (int(self.navy_pt[0] // TILE), int(self.navy_pt[1] // TILE))
        return None

    def _make_mine_plan(self, harbor, s) -> List[list]:
        """Sea mine spots on the water route from the harbor toward the enemy:
        ``MINE_HARBOR_KEEP`` - ``MINE_FAR_TILES`` from the harbor (never at
        its berths: a blast hurts every ship), ``MINE_GAP_TILES`` apart."""
        w = self.world
        goal = self._mine_goal(harbor)
        n = int(self.prof.get("sea_mines", 0))
        if goal is None or n <= 0:
            return []
        sx, sy = s.tile()
        path = w.npf.find_tiles(sx, sy, goal[0], goal[1])
        out = []
        for tx, ty in path:
            x, y = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            d = _dist(x, y, harbor.x, harbor.y)
            if d < MINE_HARBOR_KEEP * TILE or d > MINE_FAR_TILES * TILE:
                continue
            if not w.npf.passable(tx, ty):
                continue
            if all(_dist(x, y, p[0], p[1]) >= MINE_GAP_TILES * TILE for p in out):
                out.append([x, y])
                if len(out) >= n:
                    break
        return out

    def _lay_mines(self, ships, harbor) -> list:
        """One Corvette at a time sails to the next empty mine spot and lays a
        mine there (Sea Mines researched, ``sea_mines`` > 0).  Returns the
        ships that stay at their posts."""
        w = self.world
        n = int(self.prof.get("sea_mines", 0))
        layers = [s for s in ships if "mine" in s.defn.abilities and s.ship_module == "mining"]
        if n <= 0 or not layers or not w.ability_unlocked(self.pid, layers[0].role, "mine"):
            return ships
        if self.mine_h != harbor.id:
            self.mine_plan = self._make_mine_plan(harbor, layers[0])
            self.mine_h = harbor.id
            self.mine_job = None
        own = [mn for mn in w.mines if mn["owner"] == self.pid]
        todo = [i for i, p in enumerate(self.mine_plan)
                if not any(_dist(mn["x"], mn["y"], p[0], p[1]) < 1.5 * TILE for mn in own)]
        job = self.mine_job
        if job is not None and (job[1] not in todo or self.time - job[2] > MINE_JOB_S
                                or job[0] not in {s.id for s in layers}):
            job = self.mine_job = None
        if job is None:
            if not todo or len(own) >= n:
                return ships
            free = [s for s in layers if s.mines > 0]
            if not free:
                return ships
            s = free[0]
            job = self.mine_job = [s.id, todo[0], self.time]
        s = w.get(job[0])
        x, y = self.mine_plan[job[1]]
        if _dist(s.x, s.y, x, y) <= 0.7 * TILE:
            if w.can_lay_mine(s)[0] and w.cmd_lay_mine([s.id]):
                self.navy["mines_laid"] += 1
                self.mine_job = None
        elif not (s.order == "move" and s.moving and s.goal is not None
                  and _dist(s.goal[0], s.goal[1], x, y) < TILE):
            w.cmd_move([s.id], x, y)
        return [o for o in ships if o.id != s.id]

    # ==================================================================
    # SECTION 70: the Corvette's Auxiliary module (Longbow / Bastion on deck)
    # ==================================================================
    def _aux_cap(self, n: int) -> int:
        """Auxiliary corvettes allowed with ``n`` corvettes: ``aux_corvettes``,
        at most half of them (at least 1), none before ``aux_after``."""
        cap = int(self.prof.get("aux_corvettes", 0))
        if cap <= 0 or n <= 0 or self.time < float(self.prof.get("aux_after", 0.0)):
            return 0
        return min(cap, max(1, n // 2))

    def _aux_watch(self, ships, harbor) -> None:
        """Note an air threat at sea (``aux_air_t``): enemy aircraft within
        ``AUX_AIR_TILES`` of an own ship, support ship, sea rig or the harbor,
        or a known enemy heliport with ``AUX_AIR_FLEET`` aircraft seen."""
        w = self.world
        now = self.time
        enemies = set(self._enemy_pids())
        spots = [(s.x, s.y) for s in ships] + [(u.x, u.y) for u in self._sea_tanker_units()]
        spots += [(b.x, b.y) for b in w.buildings_of(self.pid)
                  if b.alive and b.role == "sea_oil_rig"]
        spots.append((harbor.x, harbor.y))
        r = AUX_AIR_TILES * TILE
        for x, y in spots:
            for e in w.visible_enemies(self.pid, x, y, r):
                if e.owner in enemies and e.kind == "unit" and e.alive and e.is_air:
                    self.aux_air_t = now
                    return
        if not any(v[0] in AIR_BASES and self._kb_owner(bid, v) in enemies
                   for bid, v in self.known_buildings.items()):
            return
        n = 0
        for v in self.seen_units.values():
            d = data.UNITS.get((v[4], v[0])) if len(v) > 4 else None
            if d is not None and d.flying and now - v[1] <= 150.0:
                n += 1
        if n >= AUX_AIR_FLEET:
            self.aux_air_t = now

    def _aux_wanted(self, n: int) -> List[str]:
        """Deck roles with a reason now, by priority: a Longbow
        (``rocket_truck``) against an air threat at sea, a Bastion (``heavy``)
        for shore targets (hard: also on a spare corvette, 3+).  How many
        corvettes carry one is limited by ``_aux_cap``."""
        out = []
        if self.time - self.aux_air_t < AUX_AIR_S:
            out.append("rocket_truck")
        if self.time - self.aux_shore_t < AUX_SHORE_S or (
                self.prof.get("aux_spare", False) and n >= 3):
            out.append("heavy")
        return out

    def _aux_can_train(self, kind: str) -> bool:
        w = self.world
        # under attack production trains nothing for the deck - except a Longbow
        # against aircraft, which defends the base on its way to the dock too
        if not self.prof.get("aux_train", False) or not w.can_produce(self.pid, kind)[0] \
                or (self.time - self.threat_t < 8.0 and kind != "rocket_truck"):
            return False
        cost = data.unit_def(self.faction, kind).cost
        return w.players[self.pid].oil >= cost + AUX_SPARE

    def _aux_vehicle_id(self) -> Optional[int]:
        """The vehicle of the running equip job (it is left alone elsewhere)."""
        j = self.aux_job
        return j["veh"] if j is not None and j["kind"] else None

    def _aux_new(self, s, kind: str, state: str) -> dict:
        self.aux_job = {"ship": s.id, "kind": kind, "veh": None, "state": state,
                        "t": self.time, "berth": None, "shore": None, "need": 0,
                        "trained": 0, "unl": 1 if state == "unload" else 0}
        return self.aux_job

    def _aux_drop(self, failed: bool) -> None:
        """End the running job; a failed one (timeout, no berth) waits
        ``AUX_RETRY_S`` before the next.  A vehicle on its way stops."""
        j = self.aux_job
        self.aux_job = None
        if j is None:
            return
        v = self.world.get(j["veh"]) if j["veh"] is not None else None
        if v is not None and v.alive and v.kind == "unit" and v.carried_by is None and \
                v.order in ("board_deck", "move"):
            self.world.cmd_stop([v.id])
        if failed:
            self.navy["aux_fails"] += 1
            self.aux_next_t = self.time + AUX_RETRY_S

    def _aux_vehicles(self, home, threatened: bool) -> list:
        """Military think (before the defence and the waves): note the deck
        vehicles at home (``_aux_avail``: Longbows / Bastions near the harbor,
        not in a wave or busy), give the equip job its vehicle (or ask
        production for one: ``need``) and drive it to the boarding shore.
        Returns ``home`` without the job's vehicle."""
        self._aux_avail = {}
        w = self.world
        harbor = self._harbor()
        if harbor is None or not self.warships:
            return home
        pool: Dict[str, list] = {}
        for u in home:
            if u.role in data.DECK_WEAPONS and not u.immobile and u.carried_by is None and \
                    _dist(u.x, u.y, harbor.x, harbor.y) <= AUX_VEH_TILES * TILE and \
                    not self._needs_air(u.x, u.y, harbor.x, harbor.y):
                pool.setdefault(u.role, []).append(u)
        if threatened:
            # (the base is attacked: only vehicles that are not fighting)
            pool = {k: [u for u in v if u.order != "attack"] for k, v in pool.items()}
            pool = {k: v for k, v in pool.items() if v}
        self._aux_avail = {k: [u.id for u in v] for k, v in pool.items()}
        j = self.aux_job
        if j is None or not j["kind"]:
            return home
        s = w.get(j["ship"])
        if s is not None and s.deck is not None:
            return home                         # (it got on board: the fleet sees it)
        v = w.get(j["veh"]) if j["veh"] is not None else None
        if v is None or not v.alive or v.kind != "unit" or v.carried_by is not None:
            v = None
            j["veh"] = None
            if j["state"] == "board":
                j["state"] = "berth"
            cands = pool.get(j["kind"], [])
            if cands:
                v = min(cands, key=lambda u: (_dist(u.x, u.y, harbor.x, harbor.y), u.id))
                j["veh"] = v.id
                j["need"] = 0
            else:
                j["need"] = 0 if j["trained"] else 1
        if v is None:
            return home
        if j["state"] != "board" and j["shore"] is not None and v.order in ("idle", "guard", "move"):
            sx, sy = j["shore"]
            g = v.goal
            if _dist(v.x, v.y, sx, sy) > 2.0 * TILE and not (
                    v.moving and g is not None and _dist(g[0], g[1], sx, sy) < 1.5 * TILE):
                w.cmd_move([v.id], sx, sy)
        return [u for u in home if u.id != v.id]

    def _train_aux_vehicle(self, reserve, defending, queued, free_producer) -> bool:
        """Production: the equip job found no deck vehicle at home - train one
        (``aux_train`` profiles only, from spare oil, once per job)."""
        j = self.aux_job
        if j is None or not j["kind"] or not j["need"] or j["trained"] or (
                defending and j["kind"] != "rocket_truck"):
            return False
        kind = j["kind"]
        if queued(kind):
            return False
        b = free_producer(kind)
        if b is None or not self.prof.get("aux_train", False):
            return False
        cost = data.unit_def(self.faction, kind).cost
        if self.world.players[self.pid].oil - reserve < cost + AUX_SPARE:
            return False
        if self.world.cmd_train(b.id, kind):
            j["trained"] = 1
            j["need"] = 0
            self.navy["aux_trains"] += 1
            return True
        return False

    def _aux_escort_rank(self, s) -> int:
        """Convoy escort preference (section 71): a Longbow corvette first
        while enemy aircraft are about, a Bastion one last (kept for raids)."""
        role = s.deck.role if getattr(s, "deck", None) is not None else ""
        if role == "rocket_truck" and self.time - self.aux_air_t < AUX_AIR_S:
            return 0
        return 2 if role == "heavy" else 1

    def _manage_aux(self, ships, ready, harbor, busy: bool) -> list:
        """The corvettes' modules (every fleet think): watch for air threats,
        run one equip / unload job at a time (``aux_job``) and start the next
        (not while a sealift runs).  Returns the
        ready ships without the job's ship."""
        corv = [s for s in ships if "module" in s.defn.abilities]
        if not corv:
            if self.aux_job is not None:
                self._aux_drop(False)
            return ready
        self.aux_decks = {s.id: s.deck.role for s in corv if s.deck is not None}
        if harbor is None:
            if self.aux_job is not None:
                self._aux_drop(True)
            return ready
        self._aux_watch(ships, harbor)
        w = self.world
        j = self.aux_job
        if j is not None:
            s = w.get(j["ship"])
            if s is None or not s.alive:
                self._aux_drop(False)
            elif self.time - j["t"] > AUX_JOB_S or (
                    j["need"] and not j["trained"] and self.time - j["t"] > AUX_TRAIN_WAIT):
                self._aux_drop(True)
        if self.aux_job is None and not busy and self.time >= self.aux_next_t:
            self._aux_start(corv, ready)
        j = self.aux_job
        if j is None:
            return ready
        sid = j["ship"]
        s = w.get(sid)
        if any(r.id == sid for r in ready):
            self._aux_drive(s, harbor)
        return [r for r in ready if r.id != sid]

    def _aux_start(self, corv, ready) -> None:
        """Pick the next job: unload a deck vehicle no longer wanted (no
        reason, or over ``_aux_cap``), equip a wanted one (by priority; a
        vehicle at home or one production can train now), or switch an
        empty Auxiliary corvette back to Mining.  Only ships that are ready
        and on no raid / escort."""
        want = self._aux_wanted(len(corv))
        slots = self._aux_cap(len(corv))
        busy_ids = set(self.convoy) | (set(self.fleet["ships"]) if self.fleet is not None
                                       else set())
        free = {s.id for s in ready if s.id not in busy_ids}
        kept: set = set()
        surplus = []
        for s in corv:
            if s.deck is None:
                continue
            if s.deck.role in want and s.deck.role not in kept and slots > 0:
                kept.add(s.deck.role)
                slots -= 1
            else:
                surplus.append(s)
        for s in surplus:
            if s.id in free:
                self._aux_new(s, "", "unload")
                return
        harbor = self._harbor()
        empty = [s for s in corv if s.ship_module == "aux" and s.deck is None and s.id in free]
        n_aux = sum(1 for s in corv if s.ship_module == "aux" and s.deck is not None)
        for kind in want:
            if kind in kept or slots <= 0:
                continue
            if not self._aux_avail.get(kind) and not self._aux_can_train(kind):
                continue
            if empty:
                s = empty[0]
            else:
                cands = [s for s in corv if s.ship_module == "mining" and s.id in free
                         and (self.mine_job is None or self.mine_job[0] != s.id)]
                if not cands:
                    cands = [s for s in corv if s.ship_module == "mining" and s.id in free]
                if not cands or n_aux >= self._aux_cap(len(corv)):
                    continue
                s = min(cands, key=lambda s: (_dist(s.x, s.y, harbor.x, harbor.y), s.id))
            self._aux_new(s, kind, "dock")
            return
        if empty:
            self._aux_new(empty[0], "", "dock")

    def _aux_drive(self, s, harbor) -> None:
        """One step of the job for its ship ``s``: unload the deck vehicle
        ashore next to the harbor, switch the module at the harbor (MODULE,
        as the HUD does), sail to a boarding berth and let the vehicle board
        (the smart "deck" plan: ``cmd_deck_board``)."""
        w = self.world
        j = self.aux_job
        if j["state"] == "unload":
            if s.deck is not None:
                if s.order != "deck_unload":
                    w.corvette_unload(s, harbor.x, harbor.y)
                return
            j["state"] = "dock"
        if j["state"] == "dock":
            mode = "aux" if j["kind"] else "mining"
            if s.ship_module != mode:
                if not w.at_harbor(s):
                    spot = w.ship_berth(harbor, s)
                    g = s.goal
                    if spot is not None and not (s.moving and g is not None and
                                                 _dist(g[0], g[1], spot[0], spot[1]) < TILE):
                        w.cmd_move([s.id], spot[0], spot[1])
                    return
                if not w.cmd_ship_module([s.id], mode):
                    return
            if not j["kind"]:
                self.navy["aux_unloads" if j["unl"] else "aux_resets"] += 1
                self.aux_job = None
                return
            j["state"] = "berth"
        v = w.get(j["veh"]) if j["veh"] is not None else None
        if j["state"] == "board":
            if s.deck is not None:
                self.navy["aux_equips"] += 1
                if self.navy["aux_t"] < 0:
                    self.navy["aux_t"] = self.time
                self.aux_job = None
                return
            if v is None or not v.alive:
                j["state"] = "berth"
                return
            if v.order != "board_deck":
                if w.boat_shore(s) is None:
                    j["state"] = "berth"
                else:
                    w.cmd_deck_board([v.id], s.id)
            return
        # "berth": wait for the vehicle, then sail to a shore it reaches
        if v is None or not v.alive:
            return
        if j["berth"] is None:
            got = w.boat_berth(s, harbor.x, harbor.y, AUX_BERTH_TILES, ground_from=[v])
            if got is None:
                self._aux_drop(True)
                return
            j["berth"] = [got[0][0], got[0][1]]
            j["shore"] = [got[1][0], got[1][1]]
        bx, by = j["berth"]
        d = _dist(s.x, s.y, bx, by)
        if d <= 0.8 * TILE or (not s.moving and d <= 1.6 * TILE):
            if w.boat_shore(s) is not None and w.cmd_deck_board([v.id], s.id):
                j["state"] = "board"
            return
        g = s.goal
        if not (s.moving and g is not None and _dist(g[0], g[1], bx, by) < TILE):
            w.cmd_move([s.id], bx, by)

    # ==================================================================
    # SECTION 61: sea oil - naval refinery, sea oil rigs and oil tankers
    # ==================================================================
    def _sea_ok(self) -> bool:
        """Cheap gate: the profile keeps sea rigs and the map has offshore
        fields and water path finding (else nothing of section 61 runs)."""
        w = self.world
        return int(self.prof.get("sea_rigs", 0)) > 0 and bool(w.map.sea_fields) and \
            getattr(w, "npf", None) is not None

    def _ring_waters(self, tx: int, ty: int, bw: int, bh: int) -> set:
        """Water bodies (npf components) of the ring round a footprint."""
        npf = self.world.npf
        out = set()
        for rx, ry in self.world._ring_rect(tx, ty, bw, bh):
            if npf.passable(rx, ry):
                c = npf.component(rx, ry)
                if c:
                    out.add(c)
        return out

    def _field_waters(self, f) -> set:
        """Water bodies a tanker can reach offshore field ``f`` from."""
        xs = [x for x, _ in f.tiles]
        ys = [y for _, y in f.tiles]
        tx, ty = min(xs), min(ys)
        out = self._ring_waters(tx, ty, max(xs) - tx + 1, max(ys) - ty + 1)
        npf = self.world.npf
        for x, y in f.tiles:
            if npf.passable(x, y) and npf.component(x, y):
                out.add(npf.component(x, y))
        return out

    def _sail_map(self, f) -> List[int]:
        """Way by water (tiles, no diagonals) from offshore field ``f`` to every
        cell of the water path finder (``npf.index``; -1: no way).  Cached until
        the water changes (derived from the world only, never saved)."""
        npf = self.world.npf
        lst = npf._components()
        if self._sail_cache is None or self._sail_cache[0] is not lst:
            self._sail_cache = (lst, {})
        got = self._sail_cache[1].get(f.id)
        if got is not None:
            return got
        grid, pw = npf.grid, npf.pw
        out = [-1] * npf.size
        xs = [x for x, _ in f.tiles]
        ys = [y for _, y in f.tiles]
        tiles = list(f.tiles) + list(self.world._ring_rect(
            min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1))
        dq = deque()
        for x, y in tiles:
            if npf.passable(x, y):
                i = npf.index(x, y)
                if out[i] < 0:
                    out[i] = 0
                    dq.append(i)
        while dq:
            i = dq.popleft()
            d = out[i] + 1
            for j in (i + 1, i - 1, i + pw, i - pw):
                if grid[j] and out[j] < 0:
                    out[j] = d
                    dq.append(j)
        self._sail_cache[1][f.id] = out
        return out

    def _sail_ring(self, sail, tx: int, ty: int, bw: int, bh: int) -> int:
        """Shortest way of ``_sail_map`` ``sail`` to a footprint's ring (-1: none)."""
        npf = self.world.npf
        ds = [sail[npf.index(x, y)] for x, y in self.world._ring_rect(tx, ty, bw, bh)
              if npf.passable(x, y)]
        return min((d for d in ds if d >= 0), default=-1)

    def _sail_starts(self, own_b) -> list:
        """Water tiles the way to a sea field starts from: those round the own
        harbor (else the naval refinery), else the home waters' tile nearest to
        the main building each."""
        w = self.world
        npf = w.npf
        for role in ("harbor", "refinery"):
            for b in own_b:
                if b.role == role and b.alive and (role == "harbor" or getattr(b, "in_water", False)):
                    return [t for t in w._ring_rect(b.tx, b.ty, b.w, b.h) if npf.passable(*t)]
        homes = self._home_waters()
        hq = self._hq()
        r = self._site_tiles()
        cx, cy = int(hq.x // TILE), int(hq.y // TILE)
        best = {}
        for y in range(max(0, cy - r), min(npf.height, cy + r + 1)):
            for x in range(max(0, cx - r), min(npf.width, cx + r + 1)):
                c = npf.component(x, y)
                if c in homes:
                    k = ((x - cx) ** 2 + (y - cy) ** 2, y, x)
                    if c not in best or k < best[c]:
                        best[c] = k
        return [(x, y) for _d, y, x in sorted(best.values())]

    def _sail_way(self, f, starts) -> Tuple[int, float]:
        """``(length, closest to the enemy base)`` in tiles of the way by water
        from ``starts`` to field ``f``; ``(-1, 0)``: no way."""
        npf = self.world.npf
        sail = self._sail_map(f)
        cells = [(sail[npf.index(x, y)], npf.index(x, y)) for x, y in starts]
        cells = [c for c in cells if c[0] >= 0]
        if not cells:
            return -1, 0.0
        n, i = min(cells)
        ex, ey = self._enemy_base()
        near = 1e9
        d = n
        while True:
            x, y = npf.tile_of(i)
            near = min(near, _dist((x + 0.5) * TILE, (y + 0.5) * TILE, ex, ey))
            if d <= 0:
                break
            d -= 1
            i = next(j for j in (i + 1, i - 1, i + npf.pw, i - npf.pw) if sail[j] == d)
        return n, near / TILE

    def _naval_refs(self, own_b, complete: bool = False) -> list:
        """Own refineries standing in the water (sites too unless ``complete``)."""
        return [b for b in own_b if b.role == "refinery" and b.alive
                and getattr(b, "in_water", False) and (b.complete or not complete)]

    def _sea_need(self, own_b) -> Optional[set]:
        """Water bodies a sea field must touch: those of the own harbor and
        naval refinery (one harbor per AI; the tanker unloads at the refinery).
        None: no such building stands yet."""
        need = None
        for b in own_b:
            if not b.alive or not (b.role == "harbor" or (
                    b.role == "refinery" and getattr(b, "in_water", False))):
                continue
            c = self._ring_waters(b.tx, b.ty, b.w, b.h)
            need = c if need is None else (need & c)
        return need

    def _sea_rig_of(self, fid: int):
        """The sea oil rig (or its site) of any owner on field ``fid``."""
        return self.world.field_rig(fid, self.pid)

    def _sea_land_rigs(self, own_b) -> int:
        return sum(1 for b in own_b if b.role == "oil_rig" and b.complete
                   and not self._rig_spent(b))

    def _sea_due(self, own_b) -> bool:
        """May the AI go for (another) offshore field now?  From
        ``sea_oil_after`` once ``sea_land_rigs`` land rigs pump, or (``sea_early``:
        normal / hard) from half that time when its land fields are short (none
        left to claim, or the pumped ones run dry); never while the base is
        attacked."""
        p = self.prof
        t = self.time
        after = float(p.get("sea_oil_after", 99999.0))
        if t < 0.5 * after or t - self.threat_t < SEA_QUIET_S:
            return False
        land = self._sea_land_rigs(own_b)
        # (section 99: also with no land rig left at all - then it is needed most)
        short = bool(p.get("sea_early", True)) and ((land > 0 and self._oil_running_low()) or (
            t >= SEA_SHORT_AFTER and self._rig_candidate(own_b, expansion=False) is None
            and self._rig_candidate(own_b, expansion=True) is None))
        if short:
            return True
        return t >= after and land >= int(p.get("sea_land_rigs", 2))

    def _pick_sea_field(self, own_b):
        """The offshore field to pump next: reachable by water from the home
        land (a home water body that touches it, and the own harbor's /
        naval refinery's water), within ``SEA_FIELD_TILES`` of the main
        building and ``SEA_SAIL_TILES`` by water, not on the enemy's side;
        shortest way and least exposed (a way past the enemy base, known enemy
        buildings near it, a rig lost there lately) first.  None: no such field."""
        w = self.world
        hq = self._hq()
        if hq is None:
            return None
        homes = self._home_waters()
        if not homes:
            return None
        need = self._sea_need(own_b)
        bx, by = hq.x, hq.y
        ex, ey = self._enemy_base()
        # (section 99: ``_enemy_base`` wanders with every building seen, which put
        # fields between the bases on the enemy's side; the starts stand still)
        foes = self._enemy_starts() or [(ex, ey)]
        enemies = set(self._enemy_pids())
        t = self.time
        starts = self._sail_starts(own_b)
        best, bests = None, 1e18
        for f in w.map.sea_fields:
            if f.id in self.sea_fids or f.reserve <= 0:
                continue
            rig = self._sea_rig_of(f.id)
            if rig is not None and rig.owner != self.pid:
                continue
            lost = self.sea_lost.get(f.id)
            if lost is not None and lost[1] >= SEA_FIELD_LOSSES and t - lost[0] < SEA_BAD_S:
                continue
            comps = self._field_waters(f) & set(homes)
            if need is not None:
                comps &= need
            if not comps:
                continue
            fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
            d_own = _dist(fx, fy, bx, by)
            d_enemy = min(_dist(fx, fy, x, y) for x, y in foes)
            if d_own > SEA_FIELD_TILES * TILE or d_own > d_enemy * EXPANSION_RATIO_LOW_OIL:
                continue
            # (section 99: the way the ships really sail counts, not the crow's)
            way, near = self._sail_way(f, starts)
            if way < 0 or way > SEA_SAIL_TILES:
                continue
            score = max(d_own, way * TILE) - 0.25 * d_enemy
            if near < SEA_WAY_DANGER_TILES:
                score += SEA_WAY_DANGER_SCORE * TILE
            for bid in sorted(self.known_buildings):
                v = self.known_buildings[bid]
                if self._kb_owner(bid, v) in enemies and \
                        _dist(fx, fy, v[1], v[2]) < SEA_EXPOSED_TILES * TILE:
                    score += 30 * TILE
                    break
            if lost is not None and t - lost[0] < 240.0:
                score += 20 * TILE
            if score < bests:
                best, bests = f, score
        return best

    def _sea_plan(self, own_b) -> None:
        """Keep ``sea_fids`` (the offshore fields the AI pumps or means to):
        drop fields that became useless (taken, dry, given up, out of the
        harbor's water), note lost rigs, and add the next field when it is due
        (a further one only once every planned rig pumps)."""
        if not self.sea_fids and not self.sea_rigs and not self._sea_ok():
            return
        w = self.world
        m = w.map
        t = self.time
        # own sea rigs: completion and losses
        mine = {b.field_id: b for b in own_b if b.role == "sea_oil_rig" and b.alive
                and b.field_id is not None}
        for fid in sorted(self.sea_rigs):
            rid, done = self.sea_rigs[fid]
            b = mine.get(fid)
            if b is not None and b.id == rid:
                continue
            f = m.field_by_id(fid)
            if w.get(rid) is None and f is not None and f.reserve > 0:
                self._sea_loss(fid, fresh=bool(done))
                if done:
                    self.sea["rig_losses"] += 1
            del self.sea_rigs[fid]
        for fid in sorted(mine):
            b = mine[fid]
            v = self.sea_rigs.get(fid)
            if v is None:
                self.sea_rigs[fid] = v = [b.id, 0]
            if b.complete and not v[1]:
                v[1] = 1
                self.sea["rigs_built"] += 1
                if self.sea["rig_t"] < 0:
                    self.sea["rig_t"] = t
        need = self._sea_need(own_b)
        keep = []
        for fid in self.sea_fids:
            f = m.field_by_id(fid)
            if f is None or not f.offshore:
                continue
            rig = self._sea_rig_of(fid)
            if rig is not None and rig.owner != self.pid:
                continue
            if rig is None or not rig.complete:
                lost = self.sea_lost.get(fid)
                # (only while it rests: a field picked again after that stays)
                if f.reserve <= 0 or (lost is not None and lost[1] >= SEA_FIELD_LOSSES
                                      and t - lost[0] < SEA_BAD_S):
                    continue
                if need is not None and not (self._field_waters(f) & need):
                    continue
            keep.append(fid)
        self.sea_fids = keep
        if len(keep) >= int(self.prof.get("sea_rigs", 0)) or self._hq() is None:
            return
        if keep and not all(fid in mine and mine[fid].complete for fid in keep):
            return
        if keep and w.players[self.pid].oil < SEA_MORE_OIL and not self._oil_running_low():
            return                      # (a second sea rig: from spare oil)
        if not self._sea_ok() or not self._sea_due(own_b):
            return
        f = self._pick_sea_field(own_b)
        if f is not None:
            self.sea_fids.append(f.id)
            if self.sea["plan_t"] < 0:
                self.sea["plan_t"] = t

    def _sea_goal(self) -> Dict[int, Tuple[int, int]]:
        """``{water body: goal tile}`` for a harbor wanted for sea oil (the
        first planned field), for :meth:`_harbor_spot`."""
        if not self.sea_fids:
            return {}
        f = self.world.map.field_by_id(self.sea_fids[0])
        if f is None:
            return {}
        comps = self._field_waters(f) & set(self._home_waters())
        return {c: (f.cx, f.cy) for c in sorted(comps)}

    def _sea_essential(self, own_b) -> bool:
        """The sea oil buildings are saved for (not only built from spare
        oil): ``SEA_SAVE_S`` after ``sea_oil_after`` with two land rigs, when
        the land oil runs low, or once the harbor stands - and only with the army
        standing, or long after it became due (``_save_for_big``)."""
        if not self._save_for_big(float(self.prof.get("sea_oil_after", 99999.0))):
            return False
        t = self.time
        land = self._sea_land_rigs(own_b)
        if self._harbor() is not None:
            return True             # (section 99: the dear part stands, the rest makes it pay)
        due = t >= float(self.prof.get("sea_oil_after", 99999.0)) + SEA_SAVE_S
        return (due and land >= 2) or self._oil_running_low()

    def _sea_wants(self, want: list, c: Dict[str, int], own_b) -> None:
        """Buildings the sea oil plan needs (``_next_build``): the harbor
        (prerequisite of the sea rig, where the tanker raises its crane), then
        a refinery partly in the water on the field's water body (the tanker
        unloads there; it comes with the first tanker), and power for the rig."""
        ess = self._sea_essential(own_b)
        if c["harbor"] == 0:
            if c["vehicle_factory"]:
                want.append(("harbor", ess))
            return
        f = self.world.map.field_by_id(self.sea_fids[0])
        if f is None:
            return
        fw = self._field_waters(f)
        if not any(self._ring_waters(b.tx, b.ty, b.w, b.h) & fw for b in self._naval_refs(own_b)):
            want.append(("refinery", ess, True))
            return
        if self._harbor() is not None and any(self._sea_rig_of(fid) is None
                                              for fid in self.sea_fids) and \
                self._power_balance(own_b) < 30:
            want.append(("power_plant", ess))

    def _naval_ref_spot(self, own_b) -> Optional[Tuple[int, int]]:
        """Top-left tile for the naval refinery: partly in the water of the
        first planned field's water body (a free water ring tile there), with
        at least 3 land ring tiles of the home land (the bulldozer builds it
        from the land), off the reserved lanes; near the main building with a
        short way by water to the field."""
        w = self.world
        m = w.map
        hq = self._hq()
        if hq is None or not self.sea_fids:
            return None
        f = m.field_by_id(self.sea_fids[0])
        if f is None:
            return None
        comps = self._field_waters(f)
        if not comps:
            return None
        npf, pf = w.npf, w.pf
        bw, bh = data.building_def(self.faction, "refinery").footprint
        reserved = self._reserved_tiles(own_b)
        home = self._home_comp()
        hx, hy = hq.x, hq.y
        sail = self._sail_map(f)
        cx0, cy0 = int(hx // TILE), int(hy // TILE)
        r = self._site_tiles()
        cands = []
        for ty in range(max(1, cy0 - r), min(m.height - bh - 1, cy0 + r)):
            for tx in range(max(1, cx0 - r), min(m.width - bw - 1, cx0 + r)):
                n_w = sum(1 for y in range(ty, ty + bh) for x in range(tx, tx + bw)
                          if m.tile(x, y) == WATER)
                if n_w == 0 or n_w == bw * bh:
                    continue
                if any((x, y) in reserved for y in range(ty, ty + bh) for x in range(tx, tx + bw)):
                    continue
                wet = land = 0
                for rx, ry in w._ring_rect(tx, ty, bw, bh):
                    if not wet and npf.passable(rx, ry) and npf.component(rx, ry) in comps:
                        wet = 1
                    if pf.passable(rx, ry) and (not home or pf.terrain_component(rx, ry) == home):
                        land += 1
                if not wet or land < 3:
                    continue
                cx, cy = (tx + bw / 2.0) * TILE, (ty + bh / 2.0) * TILE
                way = self._sail_ring(sail, tx, ty, bw, bh)
                if way < 0:
                    continue
                score = _dist(cx, cy, hx, hy) + 0.7 * way * TILE
                cands.append((score, ty, tx))
        cands.sort()
        for _s, ty, tx in cands[:SEA_SITE_TRIES]:
            if w.can_place(self.pid, "refinery", tx, ty, wet=True) and \
                    self._shore_calm(tx, ty, bw, bh):
                return (tx, ty)
        return None

    # -- the tankers -------------------------------------------------------------
    def _sea_tanker_units(self) -> list:
        w = self.world
        return [u for u in (w.get(i) for i in sorted(self.sea_tankers))
                if u is not None and u.alive]

    def _sea_loss(self, fid: int, fresh: bool = False) -> None:
        """Count a failed try on offshore field ``fid``.  The crane ship and its
        unfinished rig, sunk within ``SEA_REBUILD_S``, are one failed try;
        ``fresh``: a finished rig was lost, that always counts."""
        t = self.time
        last, n = self.sea_lost.get(fid, (-1e9, 0))
        if fresh or n == 0 or t - last >= SEA_REBUILD_S:
            n += 1
        self.sea_lost[fid] = [t, n]

    def _sync_sea_tankers(self) -> None:
        """Forget lost oil tankers (counted; a replacement waits
        ``SEA_TANKER_GAP``) and adopt the new ones (trained or free)."""
        w = self.world
        for i in sorted(self.sea_tankers):
            u = w.get(i)
            if u is None or not u.alive:
                self.sea_tankers.discard(i)
                self.sea["tanker_losses"] += 1
                self.sea_next_t = self.time + SEA_TANKER_GAP
                if i == self.sea_crane:
                    # section 99: sunk on the way to build a rig: counts against
                    # that field like a lost rig, so it does not go for ever
                    for fid in self.sea_fids:
                        rig = self._sea_rig_of(fid)
                        if rig is None or not rig.complete:
                            self._sea_loss(fid)
                            break
        for u in w.units_of(self.pid):
            if u.alive and u.role == "oil_tanker" and u.id not in self.sea_tankers:
                self.sea_tankers.add(u.id)
                self.sea["tankers"] += 1
                if self.sea["tanker_t"] < 0:
                    self.sea["tanker_t"] = self.time
        if self.sea_crane is not None and self.sea_crane not in self.sea_tankers:
            self.sea_crane = None

    def _sea_live_rigs(self, own_b) -> list:
        """Own finished sea rigs that still give oil."""
        w = self.world
        return [b for b in own_b if b.role == "sea_oil_rig" and b.alive and b.complete
                and (b.stored_oil > 1e-6 or not w.field_dry(b))]

    def _sea_tankers_wanted(self, own_b) -> int:
        """Tankers to keep: per pumping rig one, two when it lies more than
        ``SEA_HAUL_FAR_TILES`` from the naval refinery (at most ``sea_tankers``);
        one while a rig is still to be built."""
        refs = self._naval_refs(own_b, complete=True)
        per = int(self.prof.get("sea_tankers", 1))
        n = 0
        for b in self._sea_live_rigs(own_b):
            d = min((_dist(b.x, b.y, r.x, r.y) for r in refs), default=0.0)
            n += min(per, 1 if d <= SEA_HAUL_FAR_TILES * TILE else 2)
        if self.sea_fids and any(self._sea_rig_of(fid) is None or not self._sea_rig_of(fid).complete
                                 for fid in self.sea_fids):
            n = max(n, 1)
        return n

    def _train_sea_tankers(self, reserve, defending, queued, free_producer) -> bool:
        """Replace / add support ships at the harbor (``_sea_tankers_wanted``).
        Once the naval refinery is placed (section 69: it no longer brings a
        free one; the first ship builds the rig meanwhile); the first one (it builds the rig, then hauls) and the one a
        pumping rig waits for are saved for, more come from spare oil (+
        ``SEA_TANKER_SPARE``).  True when the army should wait for the oil."""
        if defending or not self.sea_fids:
            return False
        w = self.world
        own_b = w.buildings_of(self.pid)
        if self._harbor() is None or not self._naval_refs(own_b):
            return False
        self._sync_sea_tankers()
        have = len(self.sea_tankers) + queued("oil_tanker")
        if have >= self._sea_tankers_wanted(own_b) or self.time < self.sea_next_t:
            return False
        b = free_producer("oil_tanker")
        if b is None:
            return False
        cost = data.unit_def(self.faction, "oil_tanker").cost
        spare = w.players[self.pid].oil - reserve
        if have == 0:
            if spare < cost:
                return True             # no ship to build or haul: save up
        elif spare < cost + SEA_TANKER_SPARE:
            return False
        if w.cmd_train(b.id, "oil_tanker"):
            self.sea["tankers_ordered"] += 1
            return True
        return False

    def _sea_to_harbor(self, u, harbor) -> None:
        """Sail tanker ``u`` to a berth at the harbor (unless on the way)."""
        if u.order == "move" and u.moving:
            return
        spot = self.world.ship_berth(harbor, u)
        if spot is not None and _dist(u.x, u.y, spot[0], spot[1]) > 0.7 * TILE:
            self.world.cmd_move([u.id], spot[0], spot[1])

    def _manage_sea_oil(self, own_b) -> None:
        """Run the oil tankers (economy brain): one tanker raises its crane at
        the harbor and builds the missing / lost sea rig; every other one (and
        the crane tanker once nothing is left to build) lowers it at the
        harbor and hauls a pumping rig's oil to the naval refinery
        (``cmd_tank_haul``, the simulation loops the trips)."""
        if not self.sea_tankers and not self.sea_fids:
            if not self._sea_ok():
                return
        self._sync_sea_tankers()
        tankers = self._sea_tanker_units()
        if not tankers:
            return
        w = self.world
        t = self.time
        harbor = self._harbor()
        refs = self._naval_refs(own_b, complete=True)
        sites, todo = [], []
        for fid in self.sea_fids:
            rig = self._sea_rig_of(fid)
            if rig is None:
                lost = self.sea_lost.get(fid)
                if lost is None or t - lost[0] >= SEA_REBUILD_S:
                    todo.append(fid)
            elif rig.owner == self.pid and not rig.complete:
                sites.append(rig)
        crane = w.get(self.sea_crane) if self.sea_crane is not None else None
        if (sites or todo) and harbor is not None:
            if crane is None:
                crane = min(tankers, key=lambda u: (u.tank_mode != "mixed", u.cargo > 1e-6,
                                                    _dist(u.x, u.y, harbor.x, harbor.y), u.id))
                self.sea_crane = crane.id
            self._drive_crane(crane, harbor, refs, sites, todo, own_b)
        else:
            self.sea_crane = crane = None
        live = self._sea_live_rigs(own_b)
        # section 63: routes round the shore guns; a rig whose way is under
        # heavy fire is not hauled from (its tankers wait at home)
        paused = self._shore_routes(tankers, crane, live)
        if paused:
            live = [b for b in live if b.id not in paused]
        live_ids = {b.id for b in live}
        load = {b.id: 0 for b in live}
        for u in tankers:
            if u is not crane and u.order == "tank" and u.tank_rig in load:
                load[u.tank_rig] += 1
        for u in tankers:
            if u is crane:
                continue
            if u.tank_mode == "mixed" and harbor is not None:
                if w.at_harbor(u):
                    if w.cmd_tank_mode([u.id], "transport"):
                        self.sea["mode_switches"] += 1
                else:
                    self._sea_to_harbor(u, harbor)
                continue
            if u.order == "tank" and u.tank_rig in paused and \
                    u.tank_state not in ("to_ref", "unloading"):
                # (paused: home with the oil on board, else wait at the harbor)
                if u.cargo > 1e-6 and refs:
                    w.cmd_tank_unload([u.id], refs[0].id)
                    p = self.sea_routes.get(u.tank_rig)
                    if p is not None:
                        w.cmd_tank_route([u.id], p["rig_r"], p["ref_r"])
                elif harbor is not None:
                    self._sea_to_harbor(u, harbor)
                continue
            if u.order == "tank" and (u.tank_rig in live_ids or u.tank_state in ("to_ref", "unloading")):
                continue
            if refs and live:
                rig = min(live, key=lambda b: (load[b.id], _dist(b.x, b.y, u.x, u.y), b.id))
                w.cmd_tank_haul([u.id], rig.id)
                p = self.sea_routes.get(rig.id)
                if p is not None and u.order == "tank":
                    w.cmd_tank_route([u.id], p["rig_r"], p["ref_r"])
                if u.order == "tank":
                    load[rig.id] += 1
                    self.sea["hauls"] += 1
                    if self.sea["haul_t"] < 0:
                        self.sea["haul_t"] = t
                continue
            if u.cargo > 1e-6 and refs:
                if u.order != "tank":
                    w.cmd_tank_unload([u.id], refs[0].id)
                continue
            if harbor is not None and u.order in ("idle", "guard") and not u.moving and \
                    _dist(u.x, u.y, harbor.x, harbor.y) > SEA_PARK_TILES * TILE:
                self._sea_to_harbor(u, harbor)

    def _drive_crane(self, u, harbor, refs, sites, todo, own_b) -> None:
        """The crane tanker: to the harbor and into mixed mode (unloading
        first if it carries more than mixed mode holds), then build the rig."""
        w = self.world
        if u.tank_mode != "mixed":
            if u.cargo > u.defn.mixed_capacity + 1e-6:
                if refs and not (u.order == "tank" and u.tank_state in ("to_ref", "unloading")):
                    w.cmd_tank_unload([u.id], refs[0].id)
                return
            if w.at_harbor(u):
                if w.cmd_tank_mode([u.id], "mixed"):
                    self.sea["mode_switches"] += 1
            else:
                self._sea_to_harbor(u, harbor)
            return
        if sites:
            s = sites[0]
            if u.order == "build" and u.build_id == s.id:
                return
            w.cmd_resume_build([u.id], s.id)
            return
        if u.order == "build" or not todo:
            return
        if self.time - self.threat_t < 8.0:
            return                      # (never while the base is attacked)
        cost = data.building_def(self.faction, "sea_oil_rig").cost
        if w.players[self.pid].oil < cost or self._power_balance(own_b) < 20:
            return
        f = w.map.field_by_id(todo[0])
        spots = sorted({(x, y) for x, y in f.tiles
                        if w.can_place(self.pid, "sea_oil_rig", x, y, builder=u)})
        if spots and w.cmd_build(u.id, "sea_oil_rig", spots[0][0], spots[0][1]):
            self.sea["rigs_ordered"] += 1
            return
        # no way to build it from here now (blocked, out of reach): try again
        # after SEA_REBUILD_S, give the field up after SEA_FIELD_LOSSES tries
        self.sea_lost[f.id] = [self.time, self.sea_lost.get(f.id, [0.0, 0])[1] + 1]

    # -- section 63: tankers avoid shore fire -------------------------------------
    def _shore_bld_reach(self, role: str, faction: Optional[str]) -> float:
        """Reach (tiles, from the footprint) of the ground weapons of an enemy
        building of ``role`` with every range upgrade its faction could have
        (the AI cannot see research); 0: it cannot shoot at a ship."""
        foe = faction if faction in data.FACTIONS else data.other_faction(self.faction)
        key = (foe, role)
        r = _SHORE_RANGE.get(key)
        if r is None:
            r = 0.0
            try:
                bd = data.building_def(foe, role)
                rng = max((data.WEAPONS[wid].range for wid in bd.weapons
                           if data.WEAPONS[wid].targets_ground), default=0.0)
                mult = 1.0
                for (fid, _uid), up in data.UPGRADES.items():
                    if fid == foe and up.available and role in up.roles:
                        mult *= up.range_mult
                r = rng * mult
            except KeyError:
                pass
            _SHORE_RANGE[key] = r
        return r

    def _shore_note(self, e, comps=None) -> bool:
        """Remember enemy ``e`` (a building or land unit) as a shore gun
        (``shore``: footprint, reach + ``SHORE_MARGIN_TILES``, time).  With
        ``comps`` only when its reach touches one of those water bodies.
        True when noted."""
        w = self.world
        r = e.ground_range() / TILE
        if r <= 0.0:
            return False
        if self._has_levels():
            r *= data.elev_range_mult(w.level_px(e.x, e.y), 0)
        R = r + SHORE_MARGIN_TILES
        if e.kind == "building":
            x0, y0, x1, y1 = float(e.tx), float(e.ty), float(e.tx + e.w), float(e.ty + e.h)
        else:
            x0 = x1 = e.x / TILE
            y0 = y1 = e.y / TILE
        if comps is not None:
            npf = w.npf
            touch = False
            for ty in range(max(0, int(y0 - R)), min(w.map.height, int(y1 + R) + 1)):
                for tx in range(max(0, int(x0 - R)), min(w.map.width, int(x1 + R) + 1)):
                    if npf.passable(tx, ty) and npf.component(tx, ty) in comps and \
                            _rect_d(tx + 0.5, ty + 0.5, x0, y0, x1, y1) <= R:
                        touch = True
                        break
                if touch:
                    break
            if not touch:
                return False
        self.shore[e.id] = [x0, y0, x1, y1, R, self.time]
        return True

    def _shore_watch(self, tankers) -> None:
        """Note shore guns: the attacker of an own tanker hit since the last
        look (an enemy building or land unit; its position is known from the
        shot even when it is not in sight) and fortified / dug-in enemy units
        seen within reach of a tanker's water."""
        w = self.world
        enemies = set(self._enemy_pids())
        hp = {}
        for u in tankers:
            att = -1 if u.last_attacker is None else int(u.last_attacker)
            hp[u.id] = [u.hp, att]
            prev = self.shore_hp.get(u.id)
            # (a hit: less hp, or a new attacker - the harbor may have mended the hp)
            if prev is None or att < 0 or (u.hp >= prev[0] - 1e-6 and att == prev[1]):
                continue
            e = w.get(u.last_attacker)
            if e is None or not e.alive or e.owner not in enemies or \
                    (e.kind == "unit" and (e.defn.naval or e.is_air)):
                continue
            self.sea["route_hits"] += 1
            self._shore_note(e)
        self.shore_hp = hp
        comps = {self._water_comp(u.x, u.y) for u in tankers}
        comps.discard(0)
        if not comps:
            return
        for e in w.visible_enemies(self.pid):
            if e.kind != "unit" or e.owner not in enemies or e.id in self.shore or \
                    e.defn.naval or e.is_air:
                continue
            if e.fortify_state == "fortified" or e.dig_state == "dug":
                self._shore_note(e, comps)

    def _shore_sources(self) -> list:
        """Shore guns the AI knows of: ``(id, x0, y0, x1, y1, reach)`` (tiles)
        - known enemy buildings with a ground weapon (towers, harbor cannons,
        main buildings, garrisons) and the remembered ``shore`` guns (expired
        ones and those seen gone are dropped)."""
        w = self.world
        enemies = set(self._enemy_pids())
        lv = self._has_levels()
        out = []
        for bid in sorted(self.known_buildings):
            v = self.known_buildings[bid]
            if self._kb_owner(bid, v) not in enemies:
                continue
            r = self._shore_bld_reach(v[0], self._kb_faction(bid, v))
            if r <= 0.0:
                continue
            if lv:
                r *= data.elev_range_mult(w.level_px(v[1], v[2]), 0)
            out.append((int(bid), float(v[3]), float(v[4]), float(v[3] + v[5]),
                        float(v[4] + v[6]), r + SHORE_MARGIN_TILES))
        now = self.time
        for k in sorted(self.shore):
            m = self.shore[k]
            e = w.get(k)
            if now - m[5] > SHORE_HIT_S or \
                    ((e is None or not e.alive) and self._tile_visible(int(m[0]), int(m[1]))):
                del self.shore[k]               # (expired, or seen gone)
            elif k not in self.known_buildings:
                out.append((int(k), m[0], m[1], m[2], m[3], m[4]))
        return out

    def _shore_cover(self, sources, comp: int) -> Dict[int, float]:
        """npf index -> number of ``sources`` that reach that water tile of
        water body ``comp``."""
        w = self.world
        npf = w.npf
        W, H = w.map.width, w.map.height
        cov: Dict[int, float] = {}
        for _k, x0, y0, x1, y1, R in sources:
            for ty in range(max(0, int(y0 - R) - 1), min(H, int(y1 + R) + 2)):
                for tx in range(max(0, int(x0 - R) - 1), min(W, int(x1 + R) + 2)):
                    if _rect_d(tx + 0.5, ty + 0.5, x0, y0, x1, y1) > R or \
                            not npf.passable(tx, ty) or npf.component(tx, ty) != comp:
                        continue
                    i = npf.index(tx, ty)
                    cov[i] = cov.get(i, 0.0) + 1.0
        return cov

    def _shore_line(self, cov, x0: float, y0: float, x1: float, y1: float) -> float:
        """Most guns covering a point of the straight line (x0, y0) -> (x1, y1) px."""
        npf = self.world.npf
        n = int(math.hypot(x1 - x0, y1 - y0) / SHORE_STEP_PX) + 1
        m = 0.0
        for s in range(n + 1):
            f = s / n
            c = cov.get(npf.index(int((x0 + (x1 - x0) * f) // TILE),
                                  int((y0 + (y1 - y0) * f) // TILE)), 0.0)
            if c > m:
                m = c
        return m

    def _shore_poly(self, cov, pts) -> float:
        """Most guns covering a point of the polyline ``pts`` (px)."""
        if len(pts) == 1:
            return self._shore_line(cov, pts[0][0], pts[0][1], pts[0][0], pts[0][1])
        return max((self._shore_line(cov, a[0], a[1], b[0], b[1])
                    for a, b in zip(pts, pts[1:])), default=0.0)

    def _shore_smooth(self, tiles, cov, clr: float) -> List[Tuple[float, float]]:
        """Waypoints (px, both ends included) of a water tile path: string
        pulling that never cuts a corner into more guns' reach than the tile
        path itself passes there."""
        npf = self.world.npf
        pts = [((tx + 0.5) * TILE, (ty + 0.5) * TILE) for tx, ty in tiles]
        c = [cov.get(npf.index(tx, ty), 0.0) for tx, ty in tiles]
        n = len(pts)
        out = [pts[0]]
        i = 0
        while i < n - 1:
            best = i + 1
            mx = max(c[i], c[i + 1])
            for k in range(i + 2, min(n, i + SHORE_SMOOTH_SPAN)):
                mx = max(mx, c[k])
                ax, ay = pts[i]
                bx, by = pts[k]
                if npf.line_clear(ax, ay, bx, by, clr) and \
                        self._shore_line(cov, ax, ay, bx, by) <= mx + 1e-9:
                    best = k
            out.append(pts[best])
            i = best
        return out

    def _shore_plan(self, rig, ref, sources, sig: int) -> Optional[dict]:
        """Route plan of the haul between ``rig`` and naval refinery ``ref``:
        ``rig_r`` / ``ref_r`` - waypoints (px) to the rig / to the refinery,
        each ending at its berth (empty: the plain way, nothing in reach of
        it), ``risk`` - most guns covering a point of the route, ``pause`` -
        the rig's every berth is in reach or ``risk`` >= ``SHORE_HEAVY``,
        ``block`` - known enemy buildings reaching the route of a paused rig.
        None: the two are on no common water."""
        w = self.world
        npf = w.npf
        rr = [t for t in w._ring_tiles(rig) if npf.passable(*t)]
        fr = [t for t in w._ring_tiles(ref) if npf.passable(*t)]
        comps = sorted({npf.component(*t) for t in rr} & {npf.component(*t) for t in fr})
        if not comps:
            return None
        comp = comps[0]
        rr = [t for t in rr if npf.component(*t) == comp]
        fr = [t for t in fr if npf.component(*t) == comp]
        plan = {"ref": int(ref.id), "sig": int(sig), "t": self.time, "rig_r": [], "ref_r": [],
                "risk": 0.0, "pause": False, "block": []}
        cov = self._shore_cover(sources, comp)
        if not cov:
            return plan

        def cen(t):
            return ((t[0] + 0.5) * TILE, (t[1] + 0.5) * TILE)

        def ct(t):
            return cov.get(npf.index(*t), 0.0)

        clr = min(14.0, data.unit_def(self.faction, "oil_tanker").radius)
        # the plain way (the berths nearest to the other end, the simulation's
        # path; every berth out of reach)
        pb = min(rr, key=lambda t: (_dist(*cen(t), ref.x, ref.y), t[1], t[0]))
        pr = min(fr, key=lambda t: (_dist(*cen(t), rig.x, rig.y), t[1], t[0]))
        a, b = cen(pb), cen(pr)
        plain = [a] + npf.find_path(a[0], a[1], b[0], b[1], clearance=clr)
        if all(ct(t) <= 0.0 for t in rr + fr) and self._shore_poly(cov, plain) <= 0.0:
            return plan                 # (whatever berth the simulation takes)
        # the way round: berths out of reach first, guns cost SHORE_GUN_COST a tile
        rb = min(rr, key=lambda t: (ct(t), _dist(*cen(t), ref.x, ref.y), t[1], t[0]))
        fb = min(fr, key=lambda t: (ct(t), _dist(*cen(t), rig.x, rig.y), t[1], t[0]))
        ov = list(npf.extra)
        for i, k in cov.items():
            ov[i] += SHORE_GUN_COST * k
        tiles = npf.find_tiles(rb[0], rb[1], fb[0], fb[1], extra=ov)
        if npf.last_expansions >= MAX_EXPANSIONS or len(tiles) < 2 or tiles[-1] != fb:
            tiles = npf.find_tiles(rb[0], rb[1], fb[0], fb[1])
        if len(tiles) < 2 or tiles[-1] != fb:
            return plan
        pts = self._shore_smooth(tiles, cov, clr)
        risk = self._shore_poly(cov, pts)
        plan["ref_r"] = pts
        plan["rig_r"] = list(reversed(pts))
        plan["risk"] = risk
        if ct(rb) > 0.0 or risk >= SHORE_HEAVY:
            plan["pause"] = True
            samples = []
            for p, q in zip(pts, pts[1:]):
                n = int(_dist(p[0], p[1], q[0], q[1]) / SHORE_STEP_PX) + 1
                samples += [((p[0] + (q[0] - p[0]) * s / n) / TILE,
                             (p[1] + (q[1] - p[1]) * s / n) / TILE) for s in range(n + 1)]
            plan["block"] = sorted(
                k for k, x0, y0, x1, y1, R in sources
                if k in self.known_buildings
                and any(_rect_d(x, y, x0, y0, x1, y1) <= R for x, y in samples))
        return plan

    def _shore_routes(self, tankers, crane, live) -> set:
        """Plan the routes of the haul to every pumping rig round the known
        shore guns (re-planned when they change, at most every
        ``SHORE_REPLAN_S`` per rig) and give them to the hauling tankers
        (``World.cmd_tank_route``).  Returns the rigs whose hauling pauses."""
        w = self.world
        self._shore_watch(tankers)
        haulers = [u for u in tankers if u is not crane]
        live_ids = {b.id for b in live}
        for rid in sorted(self.sea_routes):
            if rid not in live_ids or not haulers:
                del self.sea_routes[rid]
        paused = set()
        if haulers and live:
            sources = self._shore_sources()
            sig = zlib.crc32(repr(sources).encode())
            now = self.time
            for rig in sorted(live, key=lambda b: b.id):
                ref = w.nearest_naval_refinery(self.pid, rig.x, rig.y)
                p = self.sea_routes.get(rig.id)
                if ref is None:
                    self.sea_routes.pop(rig.id, None)
                    continue
                if p is None or p["ref"] != ref.id or \
                        (p["sig"] != sig and now - p["t"] >= SHORE_REPLAN_S):
                    q = self._shore_plan(rig, ref, sources, sig)
                    if q is None:
                        self.sea_routes.pop(rig.id, None)
                        continue
                    self.sea["route_plans"] += 1
                    if q["rig_r"] and (p is None or q["rig_r"] != p["rig_r"]):
                        self.sea["route_detours"] += 1
                    if q["pause"] and (p is None or not p["pause"]):
                        self.sea["route_pauses"] += 1
                    self.sea_routes[rig.id] = p = q
                if p["pause"]:
                    paused.add(rig.id)
        for u in haulers:
            if u.order != "tank":
                continue
            p = self.sea_routes.get(u.tank_rig)
            w.cmd_tank_route([u.id], p["rig_r"] if p else [], p["ref_r"] if p else [])
        return paused

    def _shore_blockers(self) -> set:
        """Known enemy buildings that keep the hauling to an own rig paused."""
        out = set()
        for p in self.sea_routes.values():
            if p["pause"]:
                out.update(p["block"])
        return out

    # ==================================================================
    # FEATURE UPDATE 3 (ARCHITECTURE.md section 10): upgrades, power,
    # building repairs, walls, artillery, snipers, engineers, recon, hawks
    # ==================================================================
    def _enemy_armed_near(self, x: float, y: float, radius: float) -> bool:
        """Is a visible armed enemy unit within ``radius`` px of (x, y)?"""
        for e in self.world.visible_enemies(self.pid, x, y, radius):
            if e.kind == "unit" and e.weapons:
                return True
        return False

    # -- bulldozer repairs -------------------------------------------------
    def _rescue_harbor(self, dozers, idle, own_b) -> list:
        """Section 93: a finished harbor below ``HARBOR_URGENT_HP`` is repaired at
        once by idle bulldozers - before the next building is started and
        although one is being saved for (the ships cannot do without it).  Up to
        ``HARBOR_CREWS`` of them, one bulldozer always stays free for the
        building.  Never into a fight (no armed enemy seen within 8 tiles, no
        enemy ship at the harbor for ``HARBOR_CALM_S``), only with
        ``BUILDING_REPAIR_MIN_OIL``.  Returns the bulldozers still idle."""
        w = self.world
        hb = next((b for b in own_b if b.role == "harbor" and b.complete and b.alive
                   and b.hp < HARBOR_URGENT_HP * b.max_hp), None)
        if hb is None or w.players[self.pid].oil < BUILDING_REPAIR_MIN_OIL or \
                self._harbor_foe_age() < HARBOR_CALM_S or \
                self._enemy_armed_near(hb.x, hb.y, 8 * TILE):
            return idle
        crews = sum(1 for d in dozers if d.order == "repair_building" and d.fix_id == hb.id)
        want = min(HARBOR_CREWS, len(dozers) - 1)      # (a lone bulldozer stays free)
        free = [d for d in idle if d.carried_by is None
                and w.building_repairable(hb, d) and not self._dozer_cut_off(d, hb.x, hb.y)
                and not self._enemy_armed_near(d.x, d.y, 7 * TILE)]
        free.sort(key=lambda d: (_dist(d.x, d.y, hb.x, hb.y), d.id))
        for d in free[:max(0, want - crews)]:
            if w.cmd_repair_building([d.id], hb.id):
                self.building_repairs += 1
                idle = [i for i in idle if i is not d]
        return idle

    def _repair_building(self, dozer, own_b) -> bool:
        """Send an idle bulldozer to repair the most important damaged building.

        Only from spare oil (an essential building being saved for comes
        first) and never into a fight.  Returns True if it was sent.
        """
        w = self.world
        oil = w.players[self.pid].oil
        if oil < BUILDING_REPAIR_MIN_OIL:
            return False
        if self.planned is not None and self.planned_essential and \
                oil < data.building_def(self.faction, self.planned).cost + BUILDING_REPAIR_MIN_OIL:
            return False
        if self._all_in(own_b):
            return False
        lim = self.prof["dozer_repair_hp"]
        crews: Dict[int, int] = {}
        for u in w.units_of(self.pid):
            if u.order == "repair_building" and u.fix_id is not None:
                crews[u.fix_id] = crews.get(u.fix_id, 0) + 1
        best, bests = None, 0.0
        for b in own_b:
            if not b.complete or b.hp >= b.max_hp * lim or \
                    crews.get(b.id, 0) >= (2 if b.role == "main_building" else 1):
                continue
            if not w.building_repairable(b, dozer) or self._enemy_armed_near(b.x, b.y, 8 * TILE):
                continue
            if b.defn.water_mode == "sea":
                continue                    # (out in the water: section 61)
            if self._dozer_cut_off(dozer, b.x, b.y):
                continue                    # across the water (section 32)
            score = REPAIR_IMPORTANCE.get(b.role, 1.0) * (1.0 - b.hp / b.max_hp) / (
                1.0 + _dist(b.x, b.y, dozer.x, dozer.y) / (20 * TILE))
            if score > bests:
                best, bests = b, score
        if best is None or not w.cmd_repair_building([dozer.id], best.id):
            return False
        self.building_repairs += 1
        return True

    # -- bridges (section 32) ----------------------------------------------
    def _ground_comp(self, x: float, y: float) -> int:
        """Terrain component at (x, y) (buildings / walls ignored: walls are
        sieged or rammed, water is not; 0: unknown)."""
        w = self.world
        if not hasattr(w, "terrain_comp_at"):
            return 0
        return w.terrain_comp_at(x, y)

    def _ground_reachable(self, units, x: float, y: float) -> bool:
        """Can the ground units of ``units`` reach (x, y) by ground (True
        for an all-air group or when unknown)?  A fallen bridge can cut a
        target off."""
        ground = [u for u in units if not u.is_air]
        if not ground:
            return True
        cx = sum(u.x for u in ground) / len(ground)
        cy = sum(u.y for u in ground) / len(ground)
        a = self._ground_comp(cx, cy)
        b = self._ground_comp(x, y)
        return not a or not b or a == b

    def _home_comp(self) -> int:
        """Terrain component of the HQ exit (0: no HQ / unknown)."""
        hq = self._hq()
        spot = self._exit_tile(hq) if hq is not None else None
        if spot is None:
            return 0
        return self._ground_comp((spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE)

    def _dozer_cut_off(self, dozer, x: float, y: float) -> bool:
        """Is (x, y) across the water from ``dozer`` (a fallen bridge between
        them, section 32; open water on Lakes / Islands maps, section 47)?
        False when the land is not split or unknown."""
        if not self._land_split():
            return False
        a = self._ground_comp(dozer.x, dozer.y)
        b = self._ground_comp(x, y)
        return bool(a and b and a != b)

    # -- land masses (section 47: Lakes / Islands) -------------------------
    def _land_split(self) -> bool:
        """Can water cut ground units off: bridges exist (one may fall) or
        players live on different land (Islands)?  On connected maps
        without bridges every reachability rule is skipped as before."""
        w = self.world
        if getattr(w, "bridges", None):
            return True
        f = getattr(w, "land_split", None)
        return bool(f()) if f is not None else False

    def _pcomp(self, x: float, y: float) -> int:
        """Land mass at (x, y) with every bridge deck counted as land
        (``World.potential_comp_at``; 0: open water / unknown)."""
        f = getattr(self.world, "potential_comp_at", None)
        return f(x, y) if f is not None else 0

    def _island_mode(self) -> bool:
        """Is a living enemy on other land than ours that no bridge can join
        (an Islands map: ground armies cross by transport helicopter only)?
        Cached per tick; always False on land-connected maps."""
        w = self.world
        pf = self._pf()
        key = (getattr(w, "tick", None), id(pf))
        if key == self._island_key:
            return self._island_val
        val = False
        if pf is not None and self._land_split():
            own = self._pcomp(*self._base_centre())
            if own:
                for x, y in self._enemy_starts():
                    c = self._pcomp(x, y)
                    if c and c != own:
                        val = True
                        break
        self._island_key = key
        self._island_val = val
        return val

    # -- ground distances round big water (section 47: Lakes / Islands) ------
    def _dist_field(self, x: float, y: float):
        """Tile distances by ground (terrain only, 8 neighbours) from the tile
        at (x, y), as an ``array('H')`` over the path finder's padded grid
        (``0xFFFF``: unreachable); cached on the terrain components."""
        pf = self._pf()
        m = self.world.map
        tx = min(max(int(x // TILE), 0), m.width - 1)
        ty = min(max(int(y // TILE), 0), m.height - 1)
        key = (tx, ty, pf.tcomp_version, id(pf))
        f = self._dfields.get(key)
        if f is not None:
            return f
        if len(self._dfields) >= 6:
            self._dfields.clear()
        static = pf.static
        start = pf.index(tx, ty)
        if not static[start]:
            for dx, dy in _offsets(3):
                if pf.terrain_passable(tx + dx, ty + dy):
                    start = pf.index(tx + dx, ty + dy)
                    break
        f = array("H", [0xFFFF]) * pf.size
        if static[start]:
            pw = pf.pw
            nb = (1, -1, pw, -pw, pw + 1, pw - 1, -pw + 1, -pw - 1)
            f[start] = 0
            cur = [start]
            d = 0
            while cur:
                d += 1
                if d >= 0xFFFF:
                    break
                nxt = []
                for i in cur:
                    for o in nb:
                        j = i + o
                        if static[j] and f[j] == 0xFFFF:
                            f[j] = d
                            nxt.append(j)
                cur = nxt
        self._dfields[key] = f
        return f

    def _road_fields(self):
        """(field from the main building, field from the focus enemy's start,
        that start's tile) on Lakes / Islands maps; None elsewhere (straight
        lines as before)."""
        if getattr(self.world, "water", "normal") not in ("lakes", "islands") or \
                self._pf() is None:
            return None
        hq = self._hq()
        if hq is None:
            return None
        spot = self._exit_tile(hq) or (int(hq.x // TILE), int(hq.y // TILE))
        own = self._dist_field((spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE)
        ex, ey = self._enemy_base()
        starts = self._enemy_starts()
        if starts:
            ex, ey = min(starts, key=lambda p: (_dist(p[0], p[1], ex, ey), p))
        return own, self._dist_field(ex, ey), (int(ex // TILE), int(ey // TILE))

    def _field_dist(self, f, x: float, y: float) -> float:
        """Ground distance (px) of (x, y) in field ``f`` (0: unknown /
        unreachable - callers keep the straight distance then)."""
        pf = self._pf()
        tx, ty = int(x // TILE), int(y // TILE)
        if not (0 <= tx < pf.width and 0 <= ty < pf.height):
            return 0.0
        v = f[pf.index(tx, ty)]
        if v == 0xFFFF:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                nx, ny = tx + dx, ty + dy
                if 0 <= nx < pf.width and 0 <= ny < pf.height:
                    v = min(v, f[pf.index(nx, ny)])
        return 0.0 if v == 0xFFFF else v * TILE

    def _home_field(self):
        """The main building's ground distance field (Lakes / Islands), else None."""
        roads = self._road_fields()
        return roads[0] if roads is not None else None

    def _road(self, x0: float, y0: float, x1: float, y1: float, f=None) -> float:
        """Distance (px) between two points, at least the straight one: with
        the home field ``f`` (Lakes / Islands, :meth:`_home_field`) the
        difference of the ground distances is a lower bound of the way round
        the water."""
        d = _dist(x0, y0, x1, y1)
        if f is None:
            return d
        a = self._field_dist(f, x0, y0)
        b = self._field_dist(f, x1, y1)
        return max(d, abs(a - b)) if a and b else d

    def _water_rules(self) -> bool:
        """Lakes / Islands features (route backoff, ground distances) apply:
        the map's water level is one of the section 47 ones, or island mode."""
        return getattr(self.world, "water", "normal") in ("lakes", "islands") or \
            self._island_mode()

    def _needs_air(self, x0: float, y0: float, x: float, y: float) -> bool:
        """Does a ground unit at (x0, y0) need a transport helicopter to get
        to (x, y) (different land, no bridge could join them)?"""
        a = self._pcomp(x0, y0)
        b = self._pcomp(x, y)
        return bool(a and b and a != b)

    def _reach_ok(self, x0: float, y0: float, x: float, y: float) -> bool:
        """Can a ground unit at (x0, y0) drive to (x, y)?  Checked only in
        island mode (True otherwise, so other maps play as before)."""
        if not self._island_mode():
            return True
        a = self._ground_comp(x0, y0)
        b = self._ground_comp(x, y)
        return not a or not b or a == b

    def _rebuild_bridge(self, dozer) -> bool:
        """Send an idle bulldozer to rebuild a fallen bridge on the way from
        its own ground component to one it wants: the home side (the HQ
        exit's component) for a cut-off dozer, own buildings / units, the
        wave target, the known enemy base or a free oil field near the base.

        The components form a graph whose edges are the fallen bridges; the
        dozer takes the bridge at its own bank that starts the shortest chain
        of rebuilds to a wanted component (2+ fallen bridges in a row are
        rebuilt one after the other).  Only from spare oil, never into a
        fight, at most 2 crews per bridge.  Returns True if it was sent."""
        w = self.world
        bridges = getattr(w, "bridges", None)
        if not bridges or not any(b["state"] == "destroyed" for b in bridges):
            return False
        if dozer.tanker:
            return False
        oil = w.players[self.pid].oil
        if oil < BUILDING_REPAIR_MIN_OIL:
            return False
        if self.planned is not None and self.planned_essential and \
                oil < data.building_def(self.faction, self.planned).cost + BUILDING_REPAIR_MIN_OIL:
            return False
        hq = self._hq()
        home = self._home_comp()
        start = self._ground_comp(dozer.x, dozer.y)
        if not home or not start:
            return False
        # components we want to get to
        want = set()
        for b in w.buildings_of(self.pid):
            want.add(self._ground_comp(b.x, b.y))
        for u in w.units_of(self.pid):
            if not u.is_air and u.carried_by is None and not u.defn.is_object:
                want.add(self._ground_comp(u.x, u.y))
        if self.wave_target is not None:
            want.add(self._ground_comp(self.wave_target[0], self.wave_target[1]))
        if self.known_buildings:
            want.add(self._ground_comp(*self._enemy_base()))
        hx, hy = hq.x, hq.y
        for f in w.map.land_fields():         # (offshore fields: section 48)
            if f.reserve > 0 and w.field_rig(f.id, self.pid) is None and \
                    _dist((f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE, hx, hy) < 40 * TILE:
                want.add(self._ground_comp((f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE))
        want.discard(0)
        if start == home:
            want.discard(home)
        else:
            want.add(home)                  # cut off: rebuild the way home first
        want.discard(start)
        if not want:
            return False
        # fallen bridges as edges between the components of their two ends
        edges: List[Tuple[dict, int, int]] = []
        adj: Dict[int, List[int]] = {}
        for b in bridges:
            if b["state"] != "destroyed":
                continue
            bd = w.bridge_def(b["id"])
            e0, e1 = [self._ground_comp((ex + 0.5) * TILE, (ey + 0.5) * TILE)
                      for ex, ey in bd.ends]
            if not e0 or not e1 or e0 == e1:
                continue
            edges.append((b, e0, e1))
            adj.setdefault(e0, []).append(e1)
            adj.setdefault(e1, []).append(e0)
        # hops from every component to the nearest wanted one
        hops: Dict[int, int] = {c: 0 for c in want}
        frontier = list(want)
        while frontier:
            nxt = []
            for c in frontier:
                for o in adj.get(c, ()):
                    if o not in hops:
                        hops[o] = hops[c] + 1
                        nxt.append(o)
            frontier = nxt
        crews: Dict[int, int] = {}
        for u in w.units_of(self.pid):
            if u.order == "rebuild_bridge" and u.bridge_id is not None:
                crews[u.bridge_id] = crews.get(u.bridge_id, 0) + 1
        best, bestk = None, None
        for b, e0, e1 in edges:
            if start not in (e0, e1) or crews.get(b["id"], 0) >= 2:
                continue
            far = e1 if e0 == start else e0
            if far not in hops:
                continue
            cx, cy = w.bridge_centre(b["id"])
            if self._enemy_armed_near(cx, cy, 8 * TILE):
                continue
            k = (hops[far], _dist(cx, cy, dozer.x, dozer.y))
            if bestk is None or k < bestk:
                best, bestk = b, k
        if best is None or not w.cmd_rebuild_bridge([dozer.id], best["id"]):
            return False
        self.bridge_rebuilds += 1
        return True

    # -- bulldozer ram (section 13, I2) ------------------------------------
    def _ram_building(self, dozer) -> bool:
        """Send an idle bulldozer to ram (demolish) an enemy wall, site or
        building that nothing armed protects close to our base - with a spare
        bulldozer also next to our oil rigs / refineries (normal / hard AIs).
        Returns True if it was sent."""
        w = self.world
        if not self.prof["siege"] or dozer.defn.ram is None:
            return False
        crews = [u for u in w.units_of(self.pid) if u.defn.ram is not None]
        if any(u.order == "ram" for u in crews if u.id != dozer.id):
            return False                    # one demolition crew at a time
        # (the only bulldozer is needed for building: it takes on walls and
        # construction sites only)
        small = len(crews) < 2
        # around the base core and - with a spare bulldozer - the own oil
        # economy out in the field (enemy rigs / walls next to ours)
        centres = [self._base_centre()]
        if not small:
            centres += [(b.x, b.y) for b in w.buildings_of(self.pid)
                        if b.complete and b.role in ("oil_rig", "refinery")]
        cands = {}
        for cx, cy in centres:
            for e in w.visible_enemies(self.pid, cx, cy, RAM_TILES * TILE):
                cands[e.id] = e
        best, bestd = None, 2.5 * RAM_TILES * TILE
        for e in cands.values():
            if e.kind != "building" or not w.can_ram(dozer, e):
                continue
            if small and not (e.defn.wall or not e.complete):
                continue
            if e.weapons or self._danger_at(e.x, e.y) > 0.0 or \
                    self._enemy_armed_near(e.x, e.y, 8 * TILE):
                continue
            d = _dist(e.x, e.y, dozer.x, dozer.y)
            if d < bestd:
                best, bestd = e, d
        if best is None or not w.cmd_attack([dozer.id], best.id) or dozer.order != "ram":
            return False
        self.rams += 1
        return True

    # -- power ---------------------------------------------------------------
    def _manage_power(self, own_b) -> None:
        """On low power switch idle energy consumers off (science center,
        an unused repair station, the com station); on again once the power
        is back.  Towers and the economy always keep their energy."""
        if not self.prof["manage_power"]:
            return
        w = self.world
        p = w.players[self.pid]
        surplus = p.power_produced - p.power_consumed
        off = [w.get(i) for i in self.switched_off]
        self.switched_off = [b.id for b in off if b is not None and b.alive
                             and b.owner == self.pid and not b.enabled]
        if surplus < 0:
            using = {u.repair_id for u in w.units_of(self.pid) if u.order == "repair"}
            for role in POWER_SAVE_ORDER:
                if role == "repair_station" and self.all_in_t is not None:
                    continue            # (harvesters and bulldozers are sold on its pad)
                for b in own_b:
                    if b.role != role or not b.complete or not b.enabled or \
                            not w.can_disable(b.id) or b.id in using:
                        continue
                    if w.cmd_set_enabled(b.id, False):
                        self.switched_off.append(b.id)
                        surplus -= b.defn.power        # (power < 0: frees energy)
                    if surplus >= 0:
                        return
            return
        # power is back: most important first (the reverse of the save order)
        order = {r: i for i, r in enumerate(POWER_SAVE_ORDER)}
        for bid in sorted(self.switched_off, key=lambda i: -order.get(w.get(i).role, 0)):
            b = w.get(bid)
            need = -b.defn.power
            if surplus >= need and w.cmd_set_enabled(bid, True):
                surplus -= need
                self.switched_off.remove(bid)

    # -- research ------------------------------------------------------------
    def _wanted_upgrades(self) -> List[str]:
        """Upgrade ids worth buying now, best first (by what the AI owns)."""
        w = self.world
        own_u = w.units_of(self.pid)
        roles = Counter(u.role for u in own_u)
        cannons = sum(roles[r] for r in CANNON_ROLES) + sum(
            1 for b in w.buildings_of(self.pid) if b.role in CANNON_ROLES) + roles["corvette"]
        trophies = sum(roles[r] for r in TROPHY_ROLES)
        fields = w.map.oil_fields
        deep = sum(1 for b in w.buildings_of(self.pid)
                   if b.role == "oil_rig" and b.complete and b.field_id is not None
                   and getattr(fields[b.field_id], "deep", False) and not self._rig_spent(b)
                   and fields[b.field_id].reserve > 2000)
        rockets = sum(1 for v in self.seen_units.values() if v[0] in ROCKET_ROLES)
        scored = []
        if deep:
            scored.append((5.0 + deep, "drill_improvement"))
        if cannons >= 2 and data.upgrade_available(self.faction, "cannon_150mm"):
            scored.append((3.0 + 0.4 * cannons, "cannon_150mm"))
        if trophies >= 2 and (rockets or self.artillery or self.siege is not None) and \
                data.upgrade_available(self.faction, "trophy_system"):
            scored.append((2.0 + 0.3 * trophies + 0.2 * min(rockets, 10), "trophy_system"))
        if roles["medic"] >= 1:
            scored.append((1.5 + 0.4 * roles["medic"], "medic_training"))
        if roles["light_heli"] >= 1 and data.upgrade_available(self.faction, "recon_drop"):
            scored.append((1.2 + 0.4 * roles["light_heli"], "recon_drop"))
        if self._special_forces_due(own_u, roles):
            scored.append((3.5, "special_forces"))
        # section 69: the Recon Outpost needs it (artillery to spot for stands)
        if self._outpost_possible() and (self.artillery or roles["corvette"]):
            scored.append((5.6, "recon_drop"))
        # faction update: napalm for an army that sets things on fire
        burners = sum(1 for u in own_u if self._is_flamer(u) or self._is_lobber(u))
        if burners >= 2 and data.upgrade_available(self.faction, "napalm"):
            scored.append((4.0 + 0.6 * burners, "napalm"))
        # artillery / transport update: the Raiders plate the bulldozers that
        # ram (more armour, harder rams, light vehicles too)
        if data.upgrade_available(self.faction, "heavy_armor") and self.prof["siege"]:
            dozers = sum(1 for u in own_u if u.defn.ram is not None)
            if self.rams >= 1:
                scored.append((2.5 + 0.5 * min(self.rams, 6), "heavy_armor"))
            elif dozers >= 2 and self.walls_seen >= 3:
                # enemy walls ahead: plated bulldozers will have work to do
                scored.append((1.5, "heavy_armor"))
        # Scrap Plating also armours the Scrap Crawlers: a crawler army wants it too
        if roles["heavy"] >= 3 and data.upgrade_available(self.faction, "heavy_armor"):
            scored.append((1.6 + 0.2 * min(roles["heavy"], 8), "heavy_armor"))
        # a welded blade on the Raiders' heavy tanks (they brawl up close)
        if roles["heavy"] >= 2 and data.upgrade_available(self.faction, "dozer_blade"):
            scored.append((2.0 + 0.3 * min(roles["heavy"], 8), "dozer_blade"))
        # section 35: hollow-point rockets for the Scrap Crawlers, Uranium Ammunition for a
        # gun army (Raiders), Advanced Artillery Shells for two or more Artillery (Coalition)
        if roles["heavy"] >= 2 and data.upgrade_available(self.faction, "hollow_point"):
            scored.append((2.2 + 0.3 * min(roles["heavy"], 8), "hollow_point"))
        guns = sum(roles[r] for r in ("soldier", "buggy", "patrol_jeep", "heavy", "ifv", "light_tank",
                                      "cannon_truck", "aa_jeep"))
        if guns >= 8 and data.upgrade_available(self.faction, "uranium_ammo"):
            scored.append((1.8 + 0.1 * min(guns, 20), "uranium_ammo"))
        shells = roles["cannon_truck"] + roles["corvette"]
        if shells >= 2 and data.upgrade_available(self.faction, "advanced_shells"):
            scored.append((2.4 + 0.4 * min(shells, 6), "advanced_shells"))
        # section 129: tank rockets for the Hawks once enemy vehicles are about
        if self._tank_hawks(roles["light_heli"]) and roles["light_heli"] >= 2 and \
                data.upgrade_available(self.faction, "tank_destroyer"):
            scored.append((4.4 + 0.2 * min(roles["light_heli"], 6), "tank_destroyer"))
        # section 60: sea mines once two corvettes sail (normal / hard)
        if roles["corvette"] >= 1 and self.prof.get("sea_mines", 0) > 0 and \
                data.upgrade_available(self.faction, "sea_mines"):
            scored.append((4.5, "sea_mines"))
        # section 100: the submarines' deck rocket and the planes' flares
        if roles["u_boat"] >= 1 and data.upgrade_available(self.faction, "deck_rocket"):
            scored.append((3.0 + 0.6 * min(roles["u_boat"], 4), "deck_rocket"))
        planes = roles["gunship"] + roles["bomber"] + (
            roles["light_heli"] // 2 if self.faction == "raiders" else 0)
        if planes >= 1 and data.upgrade_available(self.faction, "flares"):
            scored.append((3.2 + 0.5 * planes, "flares"))
        scored.sort(key=lambda t: -t[0])
        return [uid for _, uid in scored]

    def _special_forces_due(self, own_u=None, roles=None) -> bool:
        """Section 76: Special Force Training (Coalition): normal / hard once the army has 6+
        infantry or a Mortar Team; easy after ``SPECIAL_FORCES_EASY_S`` s when rich."""
        mode = int(self.prof.get("special_forces", 0))
        if mode <= 0 or not data.upgrade_available(self.faction, "special_forces") or \
                "special_forces" in self.world.players[self.pid].upgrades:
            return False
        p = self.world.players[self.pid]
        if mode == 1:
            return self.time >= SPECIAL_FORCES_EASY_S and p.oil > SPARE_OIL
        own_u = self.world.units_of(self.pid) if own_u is None else own_u
        inf = sum(1 for u in own_u if u.alive and u.is_infantry and not u.defn.is_object)
        teams = sum(1 for u in own_u if u.alive and u.role == "mortar_team")
        return inf >= 6 or teams >= 1

    def _launcher_first(self, own_b) -> bool:
        """Research waits: a cruise missile launcher is due and it, or its
        first missile, is not paid for yet (section 88)."""
        due = self.prof["launcher_after"] + self.prof["launcher_wait"]
        return (data.building_available(self.faction, "missile_launcher")
                and due <= self.world.time < due + LAUNCHER_FIRST_TIME
                and self.missiles_bought == 0
                and any(b.role == "science_center" for b in own_b))

    def _manage_research(self, own_b) -> None:
        """Buy upgrades at the science center / barracks from spare oil."""
        w = self.world
        p = w.players[self.pid]
        self.research_save = 0.0
        if self._all_in(own_b):
            return
        labs = [b for b in own_b if b.complete and b.defn.researches]
        # (Sea Mines do not use up the upgrade budget: section 69 - the fleet
        # is often built after the budget is spent)
        counted = sum(1 for u in p.upgrades if u not in ("sea_mines", "special_forces"))
        mines_due = "sea_mines" not in p.upgrades and self.prof.get("sea_mines", 0) > 0 \
            and any(u.role == "corvette" for u in w.units_of(self.pid))
        sf_due = self._special_forces_due()     # (section 77: outside the upgrade budget)
        budget = self.prof["upgrades"]
        # (section 124: the last ones from spare oil)
        spare_only = counted >= budget - self.prof.get("rich_upgrades", 0)
        if spare_only and p.oil < SPARE_OIL:
            budget = counted
        if not labs or (counted >= budget and not mines_due and not sf_due):
            return
        running = sum(1 for b in labs if b.research)
        if running >= self.prof["research_slots"]:
            return
        waits = counted >= LAUNCHER_FIRST_UPGRADES and self._launcher_first(own_b)
        if waits and self.prof.get("tank_hawks", 0.0) <= 0:
            return
        if self.time - self.research_t < self.prof["research_pause"] or \
                self.time - self.threat_t < 10.0:
            return
        reserve = 400.0
        if self.planned is not None and self.planned_essential:
            reserve += data.building_def(self.faction, self.planned).cost
        wanted = self._wanted_upgrades()
        if counted >= budget:
            # (the budget is spent: only the mines / Special Force Training)
            wanted = [u for u in ("sea_mines", "special_forces")
                      if (u == "sea_mines" and mines_due) or (u == "special_forces" and sf_due)]
        elif p.oil > SPARE_OIL:
            # rich: anything left is better than idle oil
            wanted += [u for u in SPARE_UPGRADES if u not in wanted
                       and data.upgrade_available(self.faction, u)]
        if waits:       # (section 129: what pays at once does not wait for the launcher)
            wanted = [u for u in wanted if u in LAUNCHER_NOT_BEFORE]
        for uid in wanted:
            for b in labs:
                if uid not in b.defn.researches or not w.can_research(b.id, uid)[0]:
                    continue
                if not b.enabled:
                    if b.id in self.switched_off:
                        continue            # off for lack of power
                    w.cmd_set_enabled(b.id, True)
                cost = data.upgrade_def(self.faction, uid).cost
                if spare_only and uid not in ("sea_mines", "special_forces"):
                    if p.oil < cost + RICH_RESEARCH_OIL:
                        continue                # (never saved for)
                elif p.oil < cost + reserve:
                    # save up for the best one (the production brain keeps
                    # the oil once a basic army stands)
                    self.research_save = float(cost)
                    return
                if w.cmd_research(b.id, uid):
                    self.research_t = self.time
                    self.researches += 1
                return

    # -- selling ---------------------------------------------------------------
    def _sell_spent_rigs(self, own_b) -> None:
        """Rigs on dry fields are worthless: sell them (80 % back)."""
        if not self.prof["sell_spent"]:
            return
        w = self.world
        for b in own_b:
            if self._rig_spent(b) and w.can_sell(b.id)[0] and w.cmd_sell(b.id):
                self.sold += 1

    def _emergency_sell(self, own_b, dozers) -> None:
        """Broke without a bulldozer, a refinery, a rig or a harvester: the economy
        cannot restart on its own - buy the bulldozer first, else sell the least useful
        building (one every ``EMERGENCY_SELL_PAUSE`` s).  Sets
        ``emergency_need``: the oil production keeps for the restart."""
        w = self.world
        hq = self._hq()
        self.emergency_need = 0
        self.restart = False
        no_harv = self._check_income(own_b)
        if self._all_in(own_b):
            self._sell_out(own_b, dozers)
            return
        if hq is None or self.time < EMERGENCY_SELL_AFTER or (
                self.broke_t is not None and not self._oil_left(own_b)):
            # (no field left: neither a bulldozer nor a refinery brings an income)
            if self.emergency_harv[0] is not None:
                self._release_emergency_harv()
            return
        need = 0
        if not dozers and not any(q.get("role") == "bulldozer" for q in hq.queue):
            need += data.unit_def(self.faction, "bulldozer").cost
        if not any(b.role == "refinery" for b in own_b):
            need += data.building_def(self.faction, "refinery").cost
        # balance pass: harvesters but no oil rig left (none standing, none being
        # built) while a free field waits - broke, the economy cannot restart
        # either.  A planned rig is already kept for by production
        # (``planned_essential``), so it only counts towards the sale
        # threshold, not the reserve
        sale_need = need
        rig_short = False
        no_rig = not self._role_counts(own_b)["oil_rig"]
        free = no_rig and (self._rig_candidate(own_b, expansion=False) is not None
                           or self._rig_candidate(own_b, expansion=True) is not None)
        # nobody to fetch the oil: broke too, once the reserve has not bought a
        # harvester for a while (a new refinery brings its own one)
        lost = no_harv and (free or not no_rig) and \
            self.time - self.broke_t >= EMERGENCY_RIG_GRACE
        fetch = no_harv and any(b.role == "refinery" and b.complete for b in own_b)
        self.restart = lost and fetch
        if self.restart:
            cost = data.unit_def(self.faction, "harvester").cost
            if not any(b.role == "vehicle_factory" for b in own_b):
                cost += data.building_def(self.faction, "vehicle_factory").cost
            need += cost
            sale_need += cost
        if free and (lost or self._spare_harvesters()):
            rig_cost = data.building_def(self.faction, "oil_rig").cost
            rig_short = True
            if self.norig_t is None:
                self.norig_t = self.time
            # (harvesters may still scoop shallow fields: sell only once the
            # reserve has not brought the price together for a while)
            if lost or self.time - self.norig_t >= EMERGENCY_RIG_GRACE:
                sale_need += rig_cost
            if self.planned != "oil_rig" or lost:
                need += rig_cost
        if not rig_short:
            self.norig_t = None
        oil = w.players[self.pid].oil
        if self.emergency_harv[0] is not None and (
                sale_need == 0 or oil >= sale_need or len(self._spare_harvesters()) <=
                EMERGENCY_KEEP_HARVESTERS):
            self._release_emergency_harv()      # the sale is no longer needed
        # production keeps this oil (else the refunds of the sold buildings are
        # spent on the army at once and the base is sold off building by building)
        self.emergency_need = need
        if sale_need == 0:
            return
        need = sale_need
        dozer_cost = data.unit_def(self.faction, "bulldozer").cost
        if not dozers and oil >= dozer_cost and len(hq.queue) < self.prof["queue_depth"] \
                and not any(q.get("role") == "bulldozer" for q in hq.queue):
            # the bulldozer first, even while the base is under attack
            if w.cmd_train(hq.id, "bulldozer"):
                self.emergency_need = need - dozer_cost
                return
        if oil >= need or self.time - self.emergency_t < EMERGENCY_SELL_PAUSE:
            return
        if self._emergency_sell_harvester():
            return
        rank = {r: float(i) for i, r in enumerate(EMERGENCY_SELL_ORDER)}
        if self.last_t is not None and self._sellable_vehicles(self._trainer(own_b)):
            # (after a last stand another may come: its vehicles are sold on that pad)
            rank["repair_station"] = rank["barracks"] - 0.5
        spare = [b for b in own_b if b.role in rank and w.can_sell(b.id)[0]
                 and not (fetch and b.role == "vehicle_factory")]
        if spare:
            b = min(spare, key=lambda b: (rank[b.role], -b.paid))
        else:
            # last resort without a harvester: the refund of the refinery (and of the
            # vehicle factory) pays for a new refinery, which brings one
            own = {b.role: b for b in own_b if b.role in ("refinery", "vehicle_factory")
                   and b.complete and w.can_sell(b.id)[0]}
            b = own.get("refinery") if self.restart and dozers else None
            if b is None:
                return
            cost = data.building_def(self.faction, "refinery").cost
            vf = own.get("vehicle_factory")
            if oil + w.sell_value(b.id) < cost:
                if vf is None or oil + w.sell_value(b.id) + w.sell_value(vf.id) < cost:
                    return
                b = vf
        if w.cmd_sell(b.id):
            self.sold += 1
            self.emergency_t = self.time

    def _check_income(self, own_b) -> bool:
        """Keep ``broke_t`` (since when there is no income at all: no oil rig, or no
        harvester, tanker or sea rig, or nothing delivered for ``LAST_STAND_AFTER`` s although
        there are).  True if it is the harvesters that are missing."""
        w = self.world
        no_harv = not any(u.alive and u.defn.can_harvest and not u.defn.scavenges for u in w.units_of(self.pid)) and \
            not any(q.get("role") == "harvester" for b in own_b for q in b.queue)
        c = self._role_counts(own_b)
        got = w.players[self.pid].stats["oil_harvested"]
        if got > self.earned[0]:
            self.earned = [float(got), self.time]
        # (a tanker without a field to go to earns nothing; one that turns up in a last stand
        # only counts once it has brought a load)
        tanker = any(u.alive and u.tanker for u in w.units_of(self.pid)) and (
            self.last_t is None or (self.earned[1] > self.last_t and
                                    self.time - self.earned[1] < LAST_STAND_TANKER)) and \
            self._oil_left(own_b)
        if c.get("sea_oil_rig") or tanker or (c["oil_rig"] and not no_harv):
            if self.income_t is None:
                self.income_t = self.time
            if self.time - max(self.income_t, self.earned[1]) < LAST_STAND_AFTER:
                self.broke_t = None
                return False
            # (nothing delivered for so long: the way is blocked, the rig has run dry ...)
        else:
            self.income_t = None
        if self.broke_t is None:
            self.broke_t = self.time
        return no_harv

    # -- the last stand (section 109) --------------------------------------------
    def _last_stand(self) -> bool:
        """No income for ``LAST_STAND_AFTER`` s and little oil: the army only gets smaller, so
        everybody attacks and nobody is called back.  Once begun it lasts until there is an
        income again or ``LAST_STAND_OFF_OIL`` (what a sold building brings does not end it)."""
        was = self.last_on
        self.last_on = self.broke_t is not None and \
            self.time - self.broke_t >= LAST_STAND_AFTER and self.world.players[self.pid].oil < (
                LAST_STAND_OFF_OIL if was else LAST_STAND_OIL)
        if not self.last_on:
            self.all_in_t = self.wave_watch = None
        elif not was:
            self.last_t = self.time
        return self.last_on

    def _all_in(self, own_b) -> bool:
        """The last stand of a side that will never have an income again: no field it could use
        is left (or it had one for ``LAST_STAND_NO_HOPE`` s and nothing came of it).  Once begun
        it lasts ``LAST_STAND_HOLD`` s unless the last stand itself ends."""
        if not self._last_stand():
            return False
        if self.time - self.broke_t >= LAST_STAND_NO_HOPE or not self._oil_left(own_b):
            if self.all_in_t is None:
                self.all_in_t = self.time
        elif self.all_in_t is not None and self.time - self.all_in_t >= LAST_STAND_HOLD:
            self.all_in_t = None
        return self.all_in_t is not None

    def _oil_left(self, own_b) -> bool:
        """Can this side still get oil from the ground?  An own rig that holds some, a land
        field that it would claim (nobody else's rig, next to the base or not on the enemy's
        side: never stricter than ``_rig_candidate``), or an offshore field on the home water."""
        w = self.world
        if any(b.role in ("oil_rig", "sea_oil_rig") and w.rig_usable(b, self.pid) for b in own_b):
            return True

        def free(f) -> bool:
            rig = w.field_rig(f.id, self.pid) if f.reserve > 0 else None
            return f.reserve > 0 and (rig is None or rig.owner == self.pid)

        bx, by = self._base_centre()
        foes = self._enemy_bases()
        for f in w.map.land_fields():
            fx, fy = (f.cx + 0.5) * TILE, (f.cy + 0.5) * TILE
            if free(f) and self._reach_ok(bx, by, fx, fy) and _dist(fx, fy, bx, by) <= max(
                    NEAR_FIELD_TILES * TILE,
                    EXPANSION_RATIO_LOW_OIL * max(_dist(fx, fy, x, y) for x, y in foes)):
                return True
        # (the way round the water may count otherwise than the straight line)
        if any(self._rig_candidate(own_b, expansion=e) is not None for e in (False, True)):
            return True
        if not self._sea_ok():
            return False
        sea = [f for f in w.map.sea_fields if free(f)]
        homes = set(self._home_waters()) if sea else ()
        return any(f.id in self.sea_fids or self._field_waters(f) & homes for f in sea)

    def _trainer(self, own_b):
        """The building that trains fighters and is never sold (barracks first; a site only
        with a bulldozer to finish it)."""
        dozer = any(u.alive and u.defn.can_build for u in self.world.units_of(self.pid))
        return min((b for b in own_b if b.role in LAST_STAND_TRAINERS and b.alive
                    and (b.complete or (dozer and b.id not in self.blacklist))),
                   key=lambda b: (not b.complete, LAST_STAND_TRAINERS.index(b.role), b.id),
                   default=None)

    def _ends_games(self, role: str) -> bool:
        """A unit that shoots at buildings and goes with the waves (no medic, sniper, ...)."""
        d = data.unit_def(self.faction, role)
        return not d.can_heal and d.sabotage is None and d.stealth is None and any(
            data.WEAPONS[i].targets_ground and not data.WEAPONS[i].designated_only
            for i in d.weapons)

    def _sell_out(self, own_b, dozers) -> None:
        """Turn harvesters, bulldozers and buildings into oil for fighters, one at a time and
        only when the oil runs out.  One building that trains them stays; without one, sell
        only as much as a new one costs (and the bulldozer for it)."""
        w = self.world
        oil = w.players[self.pid].oil
        keep = self._trainer(own_b)
        limit = LAST_STAND_SELL_BELOW
        if keep is None:
            limit = data.building_def(self.faction, "barracks").cost
            if not dozers:
                if self._hq() is None:
                    return              # (the oil could buy nothing)
                limit += data.unit_def(self.faction, "bulldozer").cost
        elif keep.complete:
            role = self._crossing(own_b)
            if role is not None:            # (without a transport the fighters are no use)
                limit = max(limit, data.unit_def(self.faction, role).cost)
            elif self._stranded(own_b):     # (a heliport, what it needs and a helicopter)
                limit = data.unit_def(self.faction, "light_heli").cost + sum(
                    data.building_def(self.faction, r).cost
                    for r in ("barracks", "heliport", "power_plant"))
                if not dozers:
                    limit += data.unit_def(self.faction, "bulldozer").cost
            if self._unused():
                limit = 1e18                # (what there is buys nothing: go on)
        rest = ("", gunship.PARKED, gunship.REFUEL, gunship.FIELD)
        # (loaded helicopters that wait for the wave to gather, see _arming, do not only stand)
        wait = self.time - max(self.emergency_t, self.all_in_t or 0.0) <= LAST_STAND_ARM_S
        if any(u.order not in ("idle", "rearm") or u.gs_state not in rest
               or (wait and u.role in ARMY_ROLES and u.ammo > 0) for u in self._armed_aircraft()):
            self.air_t = self.time
        if self.emergency_harv[0] is not None:      # (whoever is on the pad is sold at once)
            self._emergency_sell_harvester(all_in=True)
        if oil >= limit or self.time - self.emergency_t < EMERGENCY_SELL_PAUSE:
            return
        cars = self._sellable_vehicles(keep)
        for b in own_b:
            if cars and b.id in self.switched_off and b.role == "repair_station":
                w.cmd_set_enabled(b.id, True)       # (low power: its pad is needed now)
        busy = self.emergency_harv[0] is not None or self._emergency_sell_harvester(all_in=True)
        if self.emergency_t == self.time:
            return
        spare = self._sellable(own_b, keep)
        if any(w.repair_usable(b) for b in own_b) and (busy or any(
                self.pad_tries.get(u.id, (0, 0))[0] < LAST_STAND_PAD_TRIES for u in cars)):
            # (sold on the pad of the repair station: it goes after them, the big gun even later)
            spare = [b for b in spare if b.role not in ("repair_station", "main_building")]
        if spare and w.cmd_sell(min(spare, key=lambda b: (
                LAST_STAND_SELL_ORDER.index(b.role), -b.paid, b.id)).id):
            self.sold += 1
            self.emergency_t = self.time

    def _armed_aircraft(self) -> list:
        return [u for u in self.world.units_of(self.pid) if u.alive and u.is_air
                and (u.defn.ammo or u.defn.bomb_load is not None)]

    def _unused(self) -> bool:
        """All in: has nothing been trained for ``LAST_STAND_UNUSED`` s?"""
        return self.time - max(self.train_t, self.all_in_t or 0.0) > LAST_STAND_UNUSED

    def _sellable(self, own_b, keep) -> list:
        """Buildings the last stand does without; ``keep``: the one that trains fighters."""
        w = self.world
        stay = set()
        if keep is None:
            stay.add("main_building")
        elif not keep.complete:
            stay.update(LAST_STAND_TRAINERS)
        elif self._stranded(own_b):
            stay.update(("main_building", "power_plant", "barracks"))
        last = ()
        island = self._island_mode()
        if island:                      # (the way to the enemy; with a transport it goes last)
            last = ("heliport", "airfield", "harbor")
        elif self._armed_aircraft():    # (they rearm there: it goes last, once they only stand)
            last = ("heliport", "airfield")
        out = [b for b in own_b if b.role in LAST_STAND_SELL_ORDER and b.role not in stay
               and b is not keep and w.can_sell(b.id)[0] and w.sell_value(b.id) > 0]
        rest = [b for b in out if b.role not in last]
        if rest or not last:
            return rest
        if not island:
            return out if self._unused() and self.time - max(
                self.air_t, self.all_in_t or 0.0) > LAST_STAND_IDLE else []
        heli = any(h.heli_mode == "transport" for h in self._lifter_units())
        if not heli and not self._way_over():
            return []
        return [b for b in out if heli or b.role != "harbor"]   # (boats load at the harbor)

    def _sellable_vehicles(self, keep) -> list:
        """Harvesters - and, with ``keep`` standing, bulldozers - that are worth some oil."""
        w = self.world
        build = keep is None or not keep.complete or self._stranded(w.buildings_of(self.pid))
        return [u for u in w.units_of(self.pid) if u.alive and w.unit_sell_value(u.id) > 0 and (
            u.defn.can_harvest or (u.defn.can_build and not build))]

    def _arming(self, nf: int) -> bool:
        """Last stand of a side without any field left: is it still turning what it has into
        fighters (``nf`` of them at home, less than a mass; it has begun, or something was sold,
        less than ``LAST_STAND_ARM_S`` s ago)?"""
        own_b = self.world.buildings_of(self.pid)
        if nf >= LAST_STAND_MASS or not self._all_in(own_b) or \
                self.time - max(self.emergency_t, self.all_in_t) > LAST_STAND_ARM_S:
            return False
        keep = self._trainer(own_b)
        if keep is None or not keep.complete:
            return False
        cost = min(data.unit_def(self.faction, r).cost for r in keep.defn.produces
                   if r in ARMY_ROLES and self._ends_games(r))
        return self.world.players[self.pid].oil >= cost or bool(keep.queue) or \
            bool(self._sellable(own_b, keep))

    def _call_everybody(self, combat) -> None:
        """Last stand: posts, guards, raids and garrisons are given up.  The fortified ones fold
        up (``_undeploy_strays``), all of them are home units again and join the next wave."""
        w = self.world
        self.artillery, self.aa_posts = {}, {}
        self.outpost = self.raid = self.burn = self.counter = None
        self.picket_id = self.scout_id = None
        self.escort, self.retreating = [], []
        j = self.mortar_jeep
        if j is not None and j["state"] != "unload":
            j["state"], j["st"] = "unload", -1e9
        for st in getattr(w, "sites", None) or ():
            b = w.get(st["bid"]) if st["bid"] is not None else None
            if b is not None and b.owner == self.pid and b.passengers:
                w.cmd_evacuate(b.id)
        dug = [u.id for u in combat if self._is_mutant(u) and u.dig_state == "dug"]
        if dug:
            w.cmd_dig(dug, False)

    def _emergency_sell_harvester(self, all_in: bool = False) -> bool:
        """Broke: a spare harvester (at least ``EMERGENCY_KEEP_HARVESTERS`` stay; ``all_in``:
        every one of ``_sellable_vehicles``)
        is worth more as oil than a production building.  It must stand on an
        own repair station pad to be sold: an idle / empty one is sent there
        and sold on arrival.  True while that sale is under way (no building
        is sold meanwhile); a drive that failed is not tried again for
        ``EMERGENCY_HARV_RETRY`` s, so that a building goes instead (``all_in``: only that
        vehicle waits, ``LAST_STAND_PAD_RETRY`` s; one that leaves the pad repaired, or for want
        of oil, turns back)."""
        w = self.world
        keep = 0 if all_in else EMERGENCY_KEEP_HARVESTERS
        harv = self._sellable_vehicles(self._trainer(w.buildings_of(self.pid))) if all_in \
            else self._spare_harvesters()
        uid, t0 = self.emergency_harv
        u = w.get(uid) if uid is not None else None
        if u is not None and u.alive and u.owner == self.pid and (not all_in or u in harv):
            if w.can_sell_unit(u.id)[0] and len(harv) > keep:
                if w.cmd_sell_unit(u.id):
                    self.sold += 1
                    self.emergency_t = self.time
                    self.emergency_harv = (None, 0.0)
                    return True
            if self.time - t0 < EMERGENCY_HARV_WAIT and (u.order == "repair" or (
                    all_in and self._to_pad(u))):
                return True             # still driving to the pad
        if uid is not None:             # (it did not get there in time)
            self._release_emergency_harv()
            if all_in:
                n = self.pad_tries.get(uid, (0, 0))[0]
                self.pad_tries[uid] = [n + 1, self.time + LAST_STAND_PAD_RETRY]
            else:
                self.emergency_harv = (None, self.time + EMERGENCY_HARV_RETRY)
            return False
        if all_in:
            harv = [h for h in harv if self.pad_tries.get(h.id, (0, 0))[1] <= self.time]
        elif self.time < t0:
            return False                # (the last drive failed a moment ago)
        if len(harv) <= keep:
            return False
        if not any(w.repair_usable(b) for b in w.buildings_of(self.pid)):
            return False
        # an idle or empty one first (its cargo would be lost); a refinery's free
        # harvester is worth nothing
        harv = [h for h in harv if w.unit_sell_value(h.id) > 0]
        if not harv:
            return False
        h = min(harv, key=lambda h: (h.order != "idle", h.cargo))
        if w.can_sell_unit(h.id)[0]:
            if w.cmd_sell_unit(h.id):
                self.sold += 1
                self.emergency_t = self.time
                return True
            return False
        if self._to_pad(h):
            self.emergency_harv = (h.id, self.time)
            return True
        return False

    def _to_pad(self, u) -> bool:
        """Send ``u`` to the nearest own repair station, to stay on its pad."""
        w = self.world
        st = min((b for b in w.buildings_of(self.pid) if w.repair_usable(b)),
                 key=lambda b: _dist(b.x, b.y, u.x, u.y), default=None)
        return st is not None and bool(w.cmd_repair([u.id], st.id, park=True))

    def _spare_harvesters(self) -> list:
        """Own harvesters (not bulldozers in tanker mode)."""
        return [u for u in self.world.units_of(self.pid)
                if u.alive and u.defn.can_harvest and not u.tanker and not u.defn.scavenges]

    def _release_emergency_harv(self) -> None:
        """Forget the harvester sent to be sold; if it still drives to / waits
        parked on the repair pad, it is stopped so the harvester manager
        sends it back to work (a parked full-hp unit would stay for good)."""
        uid = self.emergency_harv[0]
        self.emergency_harv = (None, 0.0)
        u = self.world.get(uid) if uid is not None else None
        if u is not None and u.alive and u.owner == self.pid and u.order == "repair":
            self.world.cmd_stop([u.id])

    # -- walls (hard) ----------------------------------------------------------
    def _build_wall(self, dozer, own_b) -> bool:
        """Two short wall lines across the front of the base, a gap between
        them (the enemy is funnelled into the towers).  Never cuts a path."""
        p = self.prof
        w = self.world
        if self.walls >= p["walls"] or self.time < WALL_AFTER or \
                self.time - self.wall_t < WALL_RETRY or self.planned_essential or \
                w.players[self.pid].oil < WALL_MIN_OIL or self.time - self.threat_t < 30.0 \
                or self._all_in(own_b):
            return False
        self.wall_t = self.time
        cells = self._wall_cells(own_b, dozer)
        if len(cells) < 3:
            return False
        if w.cmd_build_wall([dozer.id], cells) <= 0:
            return False
        self.walls += 1
        return True

    def _wall_cells(self, own_b, dozer=None) -> List[Tuple[int, int]]:
        """Valid wall segments in front of the base (empty: none / unsafe)."""
        hq = self._hq()
        if hq is None:
            return []
        w = self.world
        m = w.map
        fx, fy = self._front_dir()
        px, py = -fy, fx
        cx, cy = hq.x + fx * WALL_TILES * TILE, hq.y + fy * WALL_TILES * TILE
        reserved = self._reserved_tiles(own_b)
        grid = w.layout_grid(self.pid)
        cells: List[Tuple[int, int]] = []
        for side in (1.0, -1.0):
            a = (cx + px * side * WALL_GAP * TILE, cy + py * side * WALL_GAP * TILE)
            b = (cx + px * side * (WALL_GAP + WALL_HALF) * TILE,
                 cy + py * side * (WALL_GAP + WALL_HALF) * TILE)
            line = w.wall_line(int(a[0] // TILE), int(a[1] // TILE),
                               int(b[0] // TILE), int(b[1] // TILE), max_len=WALL_HALF)
            for tx, ty, prob in w.wall_plan(self.pid, line, dozer):
                if prob or (tx, ty) in reserved or m.tile(tx, ty) == OIL:
                    continue
                # keep one tile of space to own buildings (lanes, docks)
                if any(m.in_bounds(tx + dx, ty + dy) and grid[(ty + dy) * m.width + tx + dx]
                       for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                    continue
                cells.append((tx, ty))
        if not cells or not self._walls_keep_paths(cells, own_b):
            return []
        return cells

    def _walls_keep_paths(self, cells, own_b) -> bool:
        """Would walls on ``cells`` keep every exit, the staging point and the
        way out of the base reachable?  (flood fill around the main building)"""
        hq = self._hq()
        start = self._exit_tile(hq) if hq is not None else None
        if start is None:
            return False
        w = self.world
        R = WALL_CHECK_TILES
        x0, y0 = hq.tx + 1 - R, hq.ty + 1 - R
        x1, y1 = hq.tx + 1 + R, hq.ty + 1 + R
        targets = set()
        sx, sy = self.staging or self._compute_staging()
        targets.add((int(sx // TILE), int(sy // TILE)))
        for b in own_b:
            if b.defn.produces or b.role in ("refinery", "repair_station"):
                t = self._exit_tile(b)
                if t is not None:
                    targets.add(t)
            elif b.role == "oil_rig":
                t = self._ring_passable(b.tx, b.ty, b.w, b.h)
                if t is not None:
                    targets.add(t)

        def fill(blocked) -> Tuple[set, int]:
            seen = {start}
            todo = [start]
            edge = 0
            while todo:
                x, y = todo.pop()
                if x in (x0, x1) or y in (y0, y1):
                    edge += 1
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if not (x0 <= nx <= x1 and y0 <= ny <= y1) or (nx, ny) in seen or \
                            (nx, ny) in blocked or not w.ground_passable(nx, ny):
                        continue
                    seen.add((nx, ny))
                    todo.append((nx, ny))
            return seen, edge

        before, edge0 = fill(set())
        after, edge1 = fill(set(cells))
        if any(t in before and t not in after for t in targets):
            return False
        return edge1 >= edge0 * 0.8 and (edge1 > 0 or edge0 == 0)

    # -- recon (com station) -------------------------------------------------
    def _recon_spot(self) -> Optional[Tuple[float, float]]:
        """Where a com station recon helps most (None: keep the charge).

        The wave's target while it is still in the fog (see the defences
        before arriving), the best guess while no enemy building is known,
        else the part of the enemy base not seen for the longest time.
        """
        if self.wave and self.wave_target is not None:
            tx, ty = self.wave_target[0], self.wave_target[1]
            units = self._wave_units()
            if units and not self._tile_visible(int(tx // TILE), int(ty // TILE)):
                cx = sum(u.x for u in units) / len(units)
                cy = sum(u.y for u in units) / len(units)
                if _dist(cx, cy, tx, ty) < 30 * TILE:
                    return (tx, ty)
        if not self.known_buildings:
            bx, by = self._base_centre()
            gx, gy = self._search_target(bx, by)
            if not self._tile_visible(int(gx // TILE), int(gy // TILE)):
                return (gx, gy)
            return None
        foe = self._recon_foe()
        if foe is not None:
            return foe
        now = self.time
        old = [v for v in self.known_buildings.values() if now - v[7] >= 90.0
               and not self._tile_visible(int(v[1] // TILE), int(v[2] // TILE))]
        if not old:
            return None
        # the stalest one, preferring the base core (main building first)
        v = min(old, key=lambda v: (v[0] != "main_building", v[7]))
        return (v[1], v[2])

    # -- main building: detector, garrison, engineers, hidden bulldozer ------------
    HQ_DANGER_TILES = 14.0

    def _manage_main_building(self, home, threatened: bool):
        """Use the main building's new features (section 23): the DETECTOR when
        something unseen hurts us, infantry (and engineers once the building is
        damaged) move in when the enemy closes in, a bulldozer hides in it, and
        everybody comes out again when it is quiet.  Returns ``home`` without
        the units sent in."""
        w = self.world
        hqs = [b for b in w.buildings_of(self.pid)
               if b.role == "main_building" and b.alive and b.complete]
        if not hqs:
            return home
        # 1. DETECTOR: hurt by something we cannot see, near a main building
        if self.time - self.threat_t < 6.0 and not self.threats and self.threat_pos is not None:
            for b in hqs:
                dd = b.defn.detector
                if (dd is not None and w.can_detect(b.id)[0]
                        and _dist(b.x, b.y, *self.threat_pos) <= dd.radius_px * 1.4):
                    if w.cmd_detect(b.id):
                        self.detections += 1
                    break
        threats = [t for t in (w.get(i) for i in self.threats) if t is not None and t.alive
                   and w.is_visible_to(t, self.pid) and not t.is_air]
        sent = set()
        for b in hqs:
            close = [t for t in threats
                     if _dist(t.x, t.y, b.x, b.y) < self.HQ_DANGER_TILES * TILE]
            if close:
                self.hq_quiet_t = self.time
                # 2. riflemen move in (the garrison shoots out of it)
                room = b.garrison_room - sum(
                    1 for u in w.units_of(self.pid) if u.order == "garrison")
                inf = [u for u in home if u.is_infantry and u.weapons and not u.defn.is_object
                       and not self._is_support(u) and u.defn.stealth is None
                       and u.order in ("idle", "move", "attack")
                       and _dist(u.x, u.y, b.x, b.y) < 12 * TILE]
                # engineers repair it from the inside once it is damaged
                if b.hp < 0.95 * b.max_hp:
                    inf = [u for u in home if self._is_engineer(u) and u.is_infantry
                           and u.order == "idle"
                           and _dist(u.x, u.y, b.x, b.y) < 16 * TILE][:2] + inf
                inf.sort(key=lambda u: _dist(u.x, u.y, b.x, b.y))
                go = [u.id for u in inf[:max(0, room)]]
                if go:
                    n = w.cmd_garrison(go, -b.id)
                    self.hq_garrisons += n
                    sent.update(go)
                # 3. a bulldozer in danger hides while the main building stands at full health
                # (not while one is already on its way in: the slot is taken)
                if b.dozer_room > 0 and b.hp >= b.max_hp - 1e-6 and not any(
                        u.defn.can_build and u.garrison_site == -b.id
                        for u in w.units_of(self.pid)):
                    for u in w.units_of(self.pid):
                        if (u.defn.can_build and u.carried_by is None
                                and u.order in ("idle", "build", "repair_building", "move")
                                and not u.tanker
                                and _dist(u.x, u.y, b.x, b.y) < 10 * TILE
                                and any(_dist(t.x, t.y, u.x, u.y) < 9 * TILE for t in close)):
                            if w.cmd_garrison([u.id], -b.id):
                                self.dozer_hides += 1
                            break
            elif b.passengers and self.time - self.hq_quiet_t > 12.0 and (
                    b.hp >= 0.98 * b.max_hp or self.time - self.hq_quiet_t > 45.0):
                w.cmd_evacuate(b.id)         # quiet again (and repaired): out they come
        if sent:
            home = [u for u in home if u.id not in sent]
        return home

    def _manage_recon(self) -> None:
        if self.time - self.recon_t < self.prof["recon_pause"] or self._missile_recon:
            return      # (a ready missile waits for the recon to show it a target)
        w = self.world
        st = None
        for b in w.buildings_of(self.pid):
            if b.defn.recon is not None and w.can_recon(b.id)[0]:
                st = b
                break
        if st is None:
            return
        spot = self._recon_spot()
        if spot is not None and w.cmd_recon(st.id, spot[0], spot[1]):
            self.recon_t = self.time
            self.recons += 1

    # -- helicopters: ammunition and scanner boxes ----------------------------
    def _manage_hawks(self, combat) -> None:
        """Empty Hawks go rearming (the simulation does it for idle ones; this
        also catches those the army keeps moving); scanner boxes are dropped
        where the AI needs eyes."""
        w = self.world
        if self._storm_state() != "clear":
            return              # no air orders around a sandstorm (section 27)
        self._switch_hawks(combat)
        for u in combat:
            if u.is_air and u.order == "land" and u.defn.bomb_load is None \
                    and u.rearm_state != "reloading" and not (
                        u.td and u.ammo <= 0 and u.rearm_state != "field"):
                # a Hawk parked on a pad for the sandstorm: back to work
                w.cmd_stop([u.id])
                continue
            if u.ammo_max > 0 and u.ammo <= 0 and u.order not in ("rearm", "land") and \
                    u.carried_by is None and \
                    w.nearest_rearm_pad(self.pid, u.x, u.y, u) is not None:
                w.cmd_rearm([u.id])
        self._manage_scanners(combat)

    def _tank_hawks(self, n: int) -> int:
        """How many of ``n`` Hawks should carry tank rockets (section 129)?  Fewer against
        infantry, on which they are wasted, and aircraft, which only the chin gun hits."""
        share = self.prof.get("tank_hawks", 0.0)
        if share <= 0 or n <= 0:
            return 0
        mix = self._enemy_mix()
        share *= min(1.0, (mix["light"] + mix["armored"]) / TANK_HAWK_VEHICLES) * \
            max(0.0, 1 - 2 * mix["air"])
        return int(share * n + 0.5)

    def _switch_hawks(self, combat) -> None:
        """Section 129: Hawks on (or next to) a heliport pad swap the chin gun for tank
        rockets, or back when no longer needed.  They come there to rearm anyway."""
        if self.prof.get("tank_hawks", 0.0) <= 0:
            return
        w = self.world
        hawks = [u for u in combat if u.role == "light_heli" and u.carried_by is None]
        if not hawks or not w.ability_unlocked(self.pid, "light_heli", "td"):
            return
        want = self._tank_hawks(len(hawks))
        have = sum(1 for u in hawks if u.td)
        on = have < want
        if not on and (have <= want + 1 or self._enemy_mix()["count"] <= 0):
            return              # (a switch costs a reload: not to and fro, nor for not knowing)
        for u in hawks:
            if u.td == on or not w.can_td_mode(u.id, on)[0]:
                continue
            if u.ammo > 0 and not u.landed:
                # it gives up a full load: not in a fight, and not to queue for the pad
                pad = w._switch_pad(u)
                if self.threats or pad is None or not w.pad_open(pad, u):
                    continue
            if w.cmd_td_mode([u.id], on):
                have += 1 if on else -1
                if have == want:
                    return

    def _scanner_spot(self) -> Optional[Tuple[float, float]]:
        """Where a recon scanner box helps: the fogged wave target, the
        guessed enemy base, or the way to a contested rig."""
        if self.wave and self.wave_target is not None:
            tx, ty = self.wave_target[0], self.wave_target[1]
            units = self._wave_units()
            if units and not self._tile_visible(int(tx // TILE), int(ty // TILE)):
                cx = sum(u.x for u in units) / len(units)
                cy = sum(u.y for u in units) / len(units)
                if _dist(cx, cy, tx, ty) < 30 * TILE:
                    return (tx, ty)
        if not self.known_buildings:
            bx, by = self._base_centre()
            return self._search_target(bx, by)
        rig = self._contested_rig()
        if rig is not None:
            ex, ey = self._enemy_base()
            d = _dist(rig.x, rig.y, ex, ey)
            if d > 1.0:
                k = min(1.0, 8 * TILE / d)
                return (rig.x + (ex - rig.x) * k, rig.y + (ey - rig.y) * k)
        return None

    def _manage_scanners(self, combat) -> None:
        if self.time - self.scanner_t < SCANNER_PAUSE:
            return
        hawks = [u for u in combat if u.scanners > 0 and u.carried_by is None
                 and u.order in ("idle", "move", "attack_move") and u.hp > 0.5 * u.max_hp]
        if not hawks:
            return
        spot = self._scanner_spot()
        if spot is None:
            return
        h = min(hawks, key=lambda u: _dist(u.x, u.y, spot[0], spot[1]))
        # drop it short of the spot (the box sees 7 tiles), away from the guns
        d = _dist(h.x, h.y, spot[0], spot[1])
        if d > 5 * TILE:
            k = (d - 4 * TILE) / d
            spot = (h.x + (spot[0] - h.x) * k, h.y + (spot[1] - h.y) * k)
        if self._air_danger(spot[0], spot[1], h.x, h.y) > self.prof["bomb_danger"] * 0.6:
            return
        self.scanner_t = self.time
        if self.world.cmd_drop_scanner([h.id], spot[0], spot[1]):
            self.scanner_drops += 1

    # -- fortified artillery at home -----------------------------------------
    def _undeploy_strays(self, combat, busy) -> None:
        """Fortified units that are neither home artillery nor besieging (a
        finished siege, a loaded save) become mobile again."""
        sg = self.siege
        keep = set(self.artillery) | (set(sg["trucks"]) if sg is not None else set())
        if self.outpost is not None:
            keep.add(self.outpost["jeep"])
        keep.update(self.aa_posts)
        stray = [u.id for u in combat if u.fortify_state in ("deploying", "fortified")
                 and u.id not in keep]
        if stray:
            self.world.cmd_fortify(stray, False)

    def _artillery_spot(self, slot: int) -> Optional[Tuple[float, float]]:
        """Defensive spot of home artillery truck number ``slot``: a little in
        front of the base core, spread sideways, off lanes and away from
        buildings (None: no such spot)."""
        bx, by = self._base_centre()
        fx, fy = self._front_dir()
        px, py = -fy, fx
        s = (1.0, -1.0, 2.0, -2.0)[slot % 4]
        for fwd in (5, 7, 9, 11):
            spot = self._open_spot_near(bx + fx * fwd * TILE + px * s * 3 * TILE,
                                        by + fy * fwd * TILE + py * s * 3 * TILE)
            if spot is not None:
                return spot
        return None

    def _open_spot_near(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        """Tile centre near (x, y) where a fortified truck blocks nobody: open
        ground, two tiles away from buildings, off lanes and the staging way."""
        bx, by = self._base_centre()
        w = self.world
        m = w.map
        reserved = self._reserved_tiles(w.buildings_of(self.pid))
        grid = w.layout_grid(self.pid)
        sx, sy = self.staging or self._compute_staging()
        hq = self._hq()
        et = self._exit_tile(hq) if hq is not None else None
        comp = self._component(*et) if et is not None else 0
        tx0, ty0 = int(x // TILE), int(y // TILE)
        # plateaus (section 45): the highest valid spot (artillery reaches
        # further down from it), then the nearest
        high = self._has_levels()
        best, bestlv = None, -1
        for dx, dy in _offsets(4):
            tx, ty = tx0 + dx, ty0 + dy
            if (tx, ty) in reserved:
                continue
            cx, cy = (tx + 0.5) * TILE, (ty + 0.5) * TILE
            if high and self._level(cx, cy) <= bestlv:
                continue
            # a fortified truck is an obstacle: keep it off the way to the
            # staging point, away from buildings and on open ground (traffic
            # can drive around it)
            if _seg_dist(cx, cy, bx, by, sx, sy) < 2.5 * TILE:
                continue
            if not all(w.ground_passable(tx + ax, ty + ay)
                       for ax in (-1, 0, 1) for ay in (-1, 0, 1)):
                continue
            if any(m.in_bounds(tx + ax, ty + ay) and grid[(ty + ay) * m.width + tx + ax]
                   for ax in range(-2, 3) for ay in range(-2, 3)):
                continue
            if m.tile(tx, ty) == OIL or (comp and self._component(tx, ty) != comp):
                continue
            if self._burning_tile(tx, ty):
                continue
            if not high:
                return (cx, cy)
            if any(m.in_bounds(tx + ax, ty + ay) and m.tile(tx + ax, ty + ay) == _RAMP
                   for ax in range(-2, 3) for ay in range(-2, 3)):
                continue                # (never in the way up or down a ramp)
            best, bestlv = (cx, cy), self._level(cx, cy)
        return best

    def _manage_artillery(self, home, threatened: bool):
        """Keep ``artillery`` cannon trucks fortified at the front of the base
        (1.5x range; with the picket sniper's marks up to 3x).  Returns the
        home units that are still free."""
        w = self.world
        want = self.prof["artillery"]
        if want > len(self.artillery) and not threatened and self.time >= ARTILLERY_AFTER:
            fighters = [u for u in home if self._is_fighter(u)]
            trucks = [u for u in fighters if self._home_gun(u)
                      and u.hp >= 0.6 * u.max_hp and u.order in ("idle", "move", "guard")]
            spot = self._artillery_spot(len(self.artillery)) \
                if trucks and len(fighters) - 1 >= ARTILLERY_MIN_HOME else None
            if spot is not None:
                u = min(trucks, key=lambda u: _dist(u.x, u.y, spot[0], spot[1]))
                self.artillery[u.id] = [spot[0], spot[1]]
                home = [h for h in home if h.id != u.id]
        if self.artillery and self.time - self.artillery_t >= ARTILLERY_MOVE:
            # the front moved (enemy base found): re-position
            self.artillery_t = self.time
            for slot, uid in enumerate(sorted(self.artillery)):
                spot = self._artillery_spot(slot)
                old = self.artillery[uid]
                if spot is not None and _dist(old[0], old[1], spot[0], spot[1]) > 8 * TILE:
                    self.artillery[uid] = [spot[0], spot[1]]
                    w.cmd_fortify([uid], False)
        for uid, spot in self.artillery.items():
            u = w.get(uid)
            if u is None or u.fortify_state:
                continue            # fortified / switching (an undeploy finishes first)
            if u.order in ABILITY_ORDERS:
                continue
            if _dist(u.x, u.y, spot[0], spot[1]) > 1.5 * TILE:
                if u.order == "idle" or not u.moving:
                    w.cmd_move([u.id], *self._unburnt(spot[0], spot[1]))
            elif not u.moving:
                w.cmd_fortify([u.id], True)
        return home

    # -- snipers: picket and artillery marks ---------------------------------
    def _manage_snipers(self, home, combat):
        """A picket sniper hides in front of the base as the artillery's
        spotter; every sniper marks targets for fortified cannon trucks.
        Returns the home units that are still free."""
        w = self.world
        if self.picket_id is None and self.artillery:
            cands = [u for u in home if self._is_sniper(u)]
            if cands:
                sx, sy = self.staging
                p = min(cands, key=lambda u: _dist(u.x, u.y, sx, sy))
                self.picket_id = p.id
                home = [u for u in home if u.id != p.id]
        if self.picket_id is not None:
            p = w.get(self.picket_id)
            sx, sy = self.staging
            fx, fy = self._front_dir()
            gx, gy = self._clear(sx + fx * PICKET_TILES * TILE, sy + fy * PICKET_TILES * TILE)
            if p is not None and p.order not in ABILITY_ORDERS and \
                    _dist(p.x, p.y, gx, gy) > 3 * TILE and (p.order == "idle" or not p.moving):
                w.cmd_move([p.id], gx, gy)
        arty = [u for u in w.units_of(self.pid) if u.marks_artillery or
                (u.defn.naval and u.mark_ready and u.id not in self.fleet_repair)]
        if arty:
            op = self._outpost_unit()
            if op is not None:
                self._mark_for(op, arty)    # (section 69: the Recon Outpost marks too)
            sg = self.siege
            skip = set(sg["snipers"]) if sg is not None else set()
            for s in combat:
                if self._is_sniper(s) and s.id not in skip:
                    self._mark_for(s, arty)
            busy = set(sg["trucks"]) if sg is not None else set()
            self._bombard_marks([a for a in arty if a.id not in busy])
        return home

    @staticmethod
    def _arty_mark_range(a) -> float:
        """Reach (px) of ``a`` into a mark: fortified artillery, or a ship that
        shells marks while it sails (``mark_ready``)."""
        if not a.mark_ready:
            return 0.0
        return max((a.mark_range(wp) for wp in a.weapons if wp.targets_ground), default=0.0)

    # -- section 69: Longbows as anti-air posts ----------------------------------
    def _aa_posts_wanted(self) -> int:
        """Longbows to keep fortified now: all ``aa_posts`` while enemy aircraft
        were seen lately; one once the enemy is known to fly (aircraft seen
        before, an air base known) or from ``aa_after`` on (section 84)."""
        want = int(self.prof.get("aa_posts", 0))
        if want <= 0 or self.time - self.air_seen_t < AA_POST_KEEP:
            return want
        if self.air_seen_t >= 0.0 or self.time >= self.prof.get("aa_after", 1e9) or \
                any(v[0] in AIR_BASES for v in self.known_buildings.values()):
            return 1
        return 0

    def _train_aa_tank(self, combat, reserve, defending, queued, free_producer) -> bool:
        """Train a Longbow for an anti-air post nobody at home can take (before,
        only one that happened to be at home was used).  Saved for while
        aircraft are about.  True: ordered, or the army waits for the oil."""
        if not data.unit_available(self.faction, "rocket_truck") or \
                data.unit_def(self.faction, "rocket_truck").fortify is None:
            return False                # (the Raiders' truck is no post)
        want = self._aa_posts_wanted()
        if len(self.aa_posts) >= want or len(combat) < 4 or \
                self.time - self.aa_train_t < AA_TRAIN_GAP:
            return False
        away = set(self.wave) | set(self.retreating) | set(self.escort)
        away.add(self._aux_vehicle_id())
        have = sum(1 for u in combat if self._is_aa_tank(u) and u.id not in away)
        if have + queued("rocket_truck") >= want:
            return False
        b = free_producer("rocket_truck")
        if b is None:
            return False
        if self.world.players[self.pid].oil - reserve < \
                data.unit_def(self.faction, "rocket_truck").cost:
            return not defending and self.time - self.air_seen_t < AA_POST_KEEP
        if not self.world.cmd_train(b.id, "rocket_truck"):
            return False
        self.aa_train_t = self.time
        return True

    def _manage_aa_posts(self, home):
        """Up to :meth:`_aa_posts_wanted` home Longbows fortify next to the base
        core (fortified they shoot air targets only, 1.5x as far); those no
        longer wanted fold up and rejoin the army.  Returns the home units that
        are still free."""
        w = self.world
        want = self._aa_posts_wanted()
        if len(self.aa_posts) > want:
            extra = list(self.aa_posts)[want:]
            w.cmd_fortify(extra, False)
            for i in extra:
                del self.aa_posts[i]
        if len(self.aa_posts) < want:
            tanks = [u for u in home if self._is_aa_tank(u) and u.hp >= 0.5 * u.max_hp
                     and u.fortify_state == "" and u.order in ("idle", "move", "guard")]
            if tanks:
                bx, by = self._base_centre()
                fx, fy = self._front_dir()
                px, py = -fy, fx
                side = (1.0, -1.0, 2.0, -2.0)[len(self.aa_posts) % 4]
                spot = None
                for fwd in (3, 5, 1):
                    spot = self._open_spot_near(bx + (fx * fwd + px * side * 4) * TILE,
                                                by + (fy * fwd + py * side * 4) * TILE)
                    if spot is not None:
                        break
                if spot is not None:
                    u = min(tanks, key=lambda u: (_dist(u.x, u.y, spot[0], spot[1]), u.id))
                    self.aa_posts[u.id] = [spot[0], spot[1]]
                    home = [h for h in home if h.id != u.id]
        for uid, spot in self.aa_posts.items():
            u = w.get(uid)
            if u is None or u.fortify_state or u.order in ABILITY_ORDERS:
                continue
            if _dist(u.x, u.y, spot[0], spot[1]) > 1.5 * TILE:
                if u.order == "idle" or not u.moving:
                    w.cmd_move([u.id], *self._unburnt(spot[0], spot[1]))
            elif not u.moving:
                w.cmd_fortify([u.id], True)
        return home

    # -- section 69: the Recon Outpost ---------------------------------------------
    def _outpost_possible(self) -> bool:
        """May this AI keep a Recon Outpost (profile, a faction whose Patrol
        Jeep becomes one, the upgrade on offer)?"""
        if int(self.prof.get("outposts", 0)) <= 0:
            return False
        try:
            d = data.unit_def(self.faction, "patrol_jeep")
        except KeyError:
            return False
        op = getattr(d, "outpost", None)
        return op is not None and getattr(d, "available", True) and \
            data.upgrade_available(self.faction, op.upgrade)

    def _outpost_crew_wanted(self) -> int:
        """Snipers still to train for the outpost's crew (0: none)."""
        if self.outpost is not None or not self._outpost_possible() or \
                self.time < OUTPOST_AFTER or self.time < self.outpost_next_t:
            return 0
        op = data.unit_def(self.faction, "patrol_jeep").outpost
        if not self.world.has_upgrade(self.pid, op.upgrade) or not self.artillery:
            return 0
        return op.crew

    def _outpost_unit(self):
        """The fortified, working outpost (None: none)."""
        if self.outpost is None or self.outpost["state"] != "post":
            return None
        j = self.world.get(self.outpost["jeep"])
        return j if j is not None and j.alive and j.outpost_ready else None

    def _outpost_spot(self) -> Optional[Tuple[float, float]]:
        """Where the outpost hides: ``OUTPOST_TILES`` in front of the home
        artillery (the staging point without one), ``OUTPOST_SIDE`` off the
        way - what it marks ahead of it is still in the artillery's reach."""
        if self.artillery:
            sx = sum(v[0] for v in self.artillery.values()) / len(self.artillery)
            sy = sum(v[1] for v in self.artillery.values()) / len(self.artillery)
        else:
            sx, sy = self.staging or self._compute_staging()
        fx, fy = self._front_dir()
        px, py = -fy, fx
        for fwd in (OUTPOST_TILES, OUTPOST_TILES - 2, OUTPOST_TILES + 3):
            for side in (OUTPOST_SIDE, -OUTPOST_SIDE):
                x = sx + (fx * fwd + px * side) * TILE
                y = sy + (fy * fwd + py * side) * TILE
                if not self.world.map.in_bounds(int(x // TILE), int(y // TILE)):
                    continue
                spot = self._open_spot_near(x, y)
                if spot is not None and self._danger_at(*spot) <= 0.0:
                    return spot
        return None

    def _manage_outpost(self, home, combat, threatened: bool):
        """Form and run one Recon Outpost (normal / hard, Coalition, Recon Drop
        researched, home artillery stands): two snipers board a Patrol Jeep, it
        drives to a hidden spot ahead of the staging point and fortifies; from
        there it marks targets for the artillery (:meth:`_manage_snipers`).
        Badly damaged it folds up and drives home.  Returns the home units
        that are still free."""
        w = self.world
        o = self.outpost
        now = self.time
        if o is None:
            if self._outpost_crew_wanted() <= 0 or threatened:
                return home
            op = data.unit_def(self.faction, "patrol_jeep").outpost
            jeeps = [u for u in home if u.defn.outpost is not None
                     and u.hp >= 0.7 * u.max_hp and u.fortify_state == ""]
            manned = [u for u in jeeps if w.outpost_check(u)[0]]
            empty = [u for u in jeeps if not u.passengers]
            snipers = [u for u in home if u.role == op.crew_role and u.id != self.picket_id]
            spot = self._outpost_spot()
            if spot is None:
                self.outpost_next_t = now + 60.0
                return home
            if manned:
                j = min(manned, key=lambda u: u.id)
                self.outpost = {"jeep": j.id, "snipers": [], "state": "move",
                                "spot": list(spot), "t": now}
                return [u for u in home if u.id != j.id]
            if not empty or len(snipers) < op.crew:
                return home
            bx, by = self._base_centre()
            j = min(empty, key=lambda u: (_dist(u.x, u.y, bx, by), u.id))
            crew = sorted(snipers, key=lambda u: (_dist(u.x, u.y, j.x, j.y), u.id))[:op.crew]
            ids = [u.id for u in crew]
            if w.cmd_board(ids, j.id) < op.crew:
                self.outpost_next_t = now + 30.0
                return home
            self.outpost = {"jeep": j.id, "snipers": ids, "state": "board",
                            "spot": list(spot), "t": now}
            gone = set(ids) | {j.id}
            return [u for u in home if u.id not in gone]
        j = w.get(o["jeep"])
        gone = set(o["snipers"]) | {o["jeep"]}
        home = [u for u in home if u.id not in gone]
        if j is None or not j.alive:
            self.outpost = None
            self.outpost_next_t = now + OUTPOST_RETRY
            return home
        st = o["state"]
        if st == "board":
            if w.outpost_check(j)[0]:
                o["state"], o["t"] = "move", now
            elif now - o["t"] > OUTPOST_BOARD_S:
                self.outpost = None             # (they did not get in: try again later)
                self.outpost_next_t = now + 60.0
            elif j.moving and j.order == "move":
                w.cmd_stop([j.id])              # (it waits for its crew)
            return home
        if not w.outpost_check(j)[0]:
            self.outpost = None                 # (the crew got out / was lost)
            self.outpost_next_t = now + OUTPOST_RETRY
            if j.fortify_state in ("deploying", "fortified"):
                w.cmd_fortify([j.id], False)
            return home
        hurt = j.hp < OUTPOST_RETREAT_HP * j.max_hp
        if st in ("move", "post") and hurt:
            o["state"], o["t"] = "back", now
            bx, by = self._base_centre()
            o["spot"] = list(self._snap(bx, by))
            st = "back"
        sx, sy = o["spot"]
        if st == "back":
            if j.fortify_state in ("deploying", "fortified"):
                w.cmd_fortify([j.id], False)
            elif j.fortify_state == "":
                if _dist(j.x, j.y, sx, sy) <= 6 * TILE:
                    self.outpost = None
                    self.outpost_next_t = now + OUTPOST_RETRY
                elif j.order == "idle" or not j.moving:
                    w.cmd_move([j.id], *self._unburnt(sx, sy))
            return home
        if st == "move":
            if j.fortify_state:
                if j.fortify_state == "fortified":
                    o["state"], o["t"] = "post", now
                    self.outposts_formed += 1
                return home
            if _dist(j.x, j.y, sx, sy) > 1.5 * TILE:
                if now - o["t"] > 240.0:
                    self.outpost = None         # (it never got there)
                    self.outpost_next_t = now + OUTPOST_RETRY
                elif j.order == "idle" or not j.moving:
                    w.cmd_move([j.id], *self._unburnt(sx, sy))
            elif not j.moving:
                w.cmd_fortify([j.id], True)
            return home
        # "post": stay hidden; the front moved far (enemy base found) -> re-post
        if j.fortify_state == "" and not j.moving:
            w.cmd_fortify([j.id], True)
        elif j.outpost_ready and now - o["t"] > ARTILLERY_MOVE:
            o["t"] = now
            spot = self._outpost_spot()
            if spot is not None and _dist(spot[0], spot[1], sx, sy) > 10 * TILE:
                o["spot"], o["state"] = list(spot), "move"
                w.cmd_fortify([j.id], False)
        return home

    def _mark_worth(self, m: dict) -> bool:
        """Is mark ``m`` worth shelling: a visible enemy on the ground inside
        it and none of our own units in the shells' reach (the bombardment
        scatters over the whole mark and hurts everybody there)?"""
        w = self.world
        r = m["radius"]
        if not any(not e.is_air for e in w.visible_enemies(self.pid, m["x"], m["y"], r)):
            return False
        reach = r + 1.5 * TILE
        return not any(e.kind == "unit" and e.owner == self.pid and not e.is_air
                       for e in w.entities_in_radius(m["x"], m["y"], reach))

    def _bombard_marks(self, trucks, mark_id=None) -> int:
        """FIRE AT MARK for fortified artillery ``trucks`` standing between a
        worthwhile mark's rings (``mark_id``: only that mark); bombardments
        of marks that hold no enemy any more (or own units) are stopped.
        Returns the number of trucks ordered to fire."""
        w = self.world
        n = 0
        for t in trucks:
            if not t.mark_ready:
                continue
            if t.order == "bombard":
                m = w.mark_by_id(t.mark_id)
                if m is None or not self._mark_worth(m):
                    w.cmd_stop([t.id])
                continue
            if t.order in ABILITY_ORDERS:
                continue
            m = w.mark_for(t.id, mark_id)
            if m is not None and self._mark_worth(m) and w.cmd_fire_at_mark([t.id], m["id"]):
                n += 1
        return n

    def _mark_for(self, sniper, arty) -> bool:
        """Mark the best target in the sniper's sight that a fortified
        artillery can bombard (between the mark's rings; keeps a mark that
        still holds an enemy).  Returns True if a new mark was placed."""
        w = self.world
        m = w.mark_of(sniper.id)
        if m is not None and any(not e.is_air for e in w.visible_enemies(
                self.pid, m["x"], m["y"], m["radius"])):
            return False
        if self.time - self._mark_t.get(sniper.id, -1e9) < MARK_PAUSE:
            return False
        cands = [e for e in w.visible_enemies(self.pid, sniper.x, sniper.y,
                                              self._mark_reach(sniper))
                 if not e.is_air and not (e.kind == "building" and e.defn.wall)]
        if not cands:
            return False
        radius = sniper.defn.mark.radius_px
        inner = w.mark_rings({"pid": self.pid, "x": 0.0, "y": 0.0, "radius": radius})["inner"]
        best, bests = None, 0.7
        for c in cands:
            # (a fortified artillery bombards a mark between its rings: its
            # shells stay out of its dead zone, within its mark reach - section 13)
            if not any(inner + 0.5 * TILE <= _dist(a.x, a.y, c.x, c.y)
                       <= self._arty_mark_range(a) * a.elev_mult_level(self._level(c.x, c.y))
                       for a in arty):
                continue
            val, _pts = self._cluster(cands, c.x, c.y, radius)
            if val > bests:
                best, bests = c, val
        if best is None or not w.can_mark(sniper.id, best.x, best.y)[0]:
            return False
        if not w.cmd_mark(sniper.id, best.x, best.y):
            return False
        self._mark_t[sniper.id] = self.time
        self.marks += 1
        return True

    # -- sieges: fortified cannon trucks + a spotting sniper -----------------
    def _siege_kind(self, units) -> Optional[str]:
        """How ``units`` can besiege a defence: ``"mark"`` (fortified cannon
        trucks + a sniper's marks), ``"lob"`` (catapult trucks outranging it,
        faction update) or None."""
        if not self.prof["siege"]:
            return None
        if any(self._is_artillery_truck(u) for u in units) and \
                any(self._is_sniper(u) for u in units):
            return "mark"
        if any(self._is_lobber(u) for u in units):
            return "lob"
        return None

    def _siege_capable(self, units) -> bool:
        return self._siege_kind(units) is not None

    def _start_siege(self, units, cx: float, cy: float, max_d: float = 30 * TILE) -> bool:
        """The wave meets a defence: its cannon trucks fortify out of the
        defence's reach and shell it inside a sniper's mark (the nearest
        known defence within ``max_d`` px of the wave centre (cx, cy)), or
        its catapult trucks lob barrels at it from beyond its reach."""
        kind = self._siege_kind(units) if self.siege is None else None
        if kind is None:
            return False
        w = self.world
        now = self.time
        best, bestd = None, max_d
        for bid, v in self.known_buildings.items():
            if v[0] not in DEFENSE_VALUE or now - self.siege_failed.get(bid, -1e9) < SIEGE_RETRY:
                continue
            d = _dist(v[1], v[2], cx, cy)
            if d < bestd and self._reach_ok(cx, cy, v[1], v[2]):
                best, bestd = (bid, v[1], v[2]), d
        if best is None:
            return False
        bid, tx, ty = best
        if kind == "lob":
            return self._start_lob_siege(units, bid, tx, ty, bestd, cx, cy)
        trucks = [u for u in units if self._is_artillery_truck(u)]
        snipers = [u for u in units if self._is_sniper(u)]
        wpn = next((wp for wp in trucks[0].weapons if wp.targets_ground), None)
        if wpn is None:
            return False
        reach = wpn.range_px * trucks[0].upgrade_range * trucks[0].defn.fortify.mark_range_mult
        d = max(1.0, bestd)
        dx, dy = (cx - tx) / d, (cy - ty) / d
        spot = None
        if self._has_levels():
            spot = self._siege_spot_elevated(tx, ty, dx, dy, reach)
        else:
            for k in SIEGE_TRUCK_TILES:
                if k * TILE > reach - TILE:
                    break
                px, py = self._snap(tx + dx * k * TILE, ty + dy * k * TILE)
                if _dist(px, py, tx, ty) <= reach - 0.5 * TILE and \
                        self._danger_at(px, py) <= 0.0:
                    spot = (px, py)
                    break
        if spot is None:
            self.siege_failed[bid] = now
            return False
        # the sniper sees the footprint's near edge from just inside its
        # sight (out of the defence's range); it marks a point in between
        v = self.known_buildings[bid]
        half = max(v[5], v[6]) * TILE / 2.0
        sspot = self._siege_sniper_spot(tx, ty, dx, dy, half, snipers[0])
        if sspot is None:
            # (sandstorm: the sniper would have to stand inside a defence's
            # reach to mark it) - not now; tried again when it is over
            return False
        ssx, ssy = sspot
        self.siege = {"target": bid, "x": tx, "y": ty, "spot": [spot[0], spot[1]],
                      "sspot": [ssx, ssy], "trucks": [u.id for u in trucks],
                      "snipers": [u.id for u in snipers[:1]], "t": now, "kind": "mark"}
        self.sieges += 1
        others = [u.id for u in units if u.id not in self.siege["snipers"]]
        self._move(others, spot[0], spot[1])
        self._move(self.siege["snipers"], ssx, ssy)
        self.wave_prog_t = now
        return True

    def _siege_spot_elevated(self, tx: float, ty: float, dx: float, dy: float,
                             reach: float) -> Optional[Tuple[float, float]]:
        """The cannon trucks' siege spot on a map with plateaus (section 45):
        along the ray (dx, dy) from the defence at (tx, ty), each step also
        tries the 8 points 2 tiles around it and takes the highest level
        that has the target within its (high-ground) mark reach ``reach`` and
        is out of every known defence's reach.  The fortified trucks stand
        side by side and do not budge, so a point within 2 tiles of a RAMP
        (they would block the way up or down, cf. ``_open_spot_near``) is
        only taken when no step of the ray has another."""
        m = self.world.map
        tl = self._level(tx, ty)
        top = reach * data.ELEV_RANGE_MULT[-1]
        fallback = None
        for k in SIEGE_TRUCK_TILES:
            if k * TILE > top - TILE:
                break
            bx_, by_ = tx + dx * k * TILE, ty + dy * k * TILE
            best, bestkey = None, None
            for i, (ox, oy) in enumerate(_SIEGE_AROUND):
                px, py = self._snap(bx_ + ox * TILE, by_ + oy * TILE)
                lv = self._level(px, py)
                if _dist(px, py, tx, ty) > reach * data.elev_range_mult(lv, tl) - 0.5 * TILE:
                    continue
                ptx, pty = int(px // TILE), int(py // TILE)
                ramp = any(m.in_bounds(ptx + ax, pty + ay) and m.tile(ptx + ax, pty + ay) == _RAMP
                           for ax in range(-2, 3) for ay in range(-2, 3))
                key = (ramp, -lv, i)
                if (bestkey is None or key < bestkey) and self._danger_at(px, py) <= 0.0:
                    best, bestkey = (px, py), key
            if best is not None:
                if not bestkey[0]:
                    return best
                if fallback is None:
                    fallback = best
        return fallback

    def _start_lob_siege(self, units, bid: int, tx: float, ty: float, bestd: float,
                         cx: float, cy: float) -> bool:
        """Catapult trucks stand beyond the reach of defence ``bid`` (at
        (tx, ty)) but within their own and throw barrels at it; the wave unit
        that sees furthest spots for them (catapults cannot hit what nobody
        sees).  The rest of the wave guards the catapults."""
        now = self.time
        v = self.known_buildings[bid]
        half = max(v[5], v[6]) * TILE / 2.0
        lobbers = [u for u in units if self._is_lobber(u)]
        base = min(u.max_range() for u in lobbers)
        reach = base + half - 0.6 * TILE
        d = max(1.0, bestd)
        dx, dy = (cx - tx) / d, (cy - ty) / d
        spot = None
        if self._has_levels():
            # plateaus (section 45): a spot above the defence reaches further
            top = base * data.ELEV_RANGE_MULT[-1] + half - 0.6 * TILE
            tl = self._level(tx, ty)
            for k in SIEGE_LOB_TILES:
                if k * TILE > top:
                    break
                px, py = self._snap(tx + dx * k * TILE, ty + dy * k * TILE)
                rk = base * data.elev_range_mult(self._level(px, py), tl) + half - 0.6 * TILE
                if _dist(px, py, tx, ty) <= rk and self._danger_at(px, py) <= 0.0:
                    spot = (px, py)
                    break
        else:
            for k in SIEGE_LOB_TILES:
                if k * TILE > reach:
                    break
                px, py = self._snap(tx + dx * k * TILE, ty + dy * k * TILE)
                if _dist(px, py, tx, ty) <= reach and self._danger_at(px, py) <= 0.0:
                    spot = (px, py)
                    break
        # the spotter: the non-lobber that sees furthest (helicopters first),
        # just inside its sight of the footprint's near edge, out of reach
        spotter, sspot = None, None
        cands = sorted((u for u in units if not self._is_lobber(u) and u.weapons),
                       key=lambda u: (-self._sight_px(u), u.id))
        for u in cands + lobbers:
            sd = half + self._sight_px(u) - 0.7 * TILE
            if u.is_air:
                sx_, sy_ = tx + dx * sd, ty + dy * sd
                if self._air_danger(sx_, sy_) > 0.0:
                    continue
            else:
                sx_, sy_ = self._snap(tx + dx * sd, ty + dy * sd)
                if self._danger_at(sx_, sy_) > 0.0 or _dist(sx_, sy_, tx, ty) > sd + TILE:
                    continue
            spotter, sspot = u, (sx_, sy_)
            break
        if spot is None or spotter is None:
            self.siege_failed[bid] = now
            return False
        self.siege = {"target": bid, "x": tx, "y": ty, "spot": [spot[0], spot[1]],
                      "sspot": [sspot[0], sspot[1]], "trucks": [u.id for u in lobbers],
                      "snipers": [spotter.id], "t": now, "kind": "lob"}
        self.sieges += 1
        others = [u.id for u in units if u.id != spotter.id]
        self._move(others, spot[0], spot[1])
        self._move([spotter.id], sspot[0], sspot[1])
        self.wave_prog_t = now
        return True

    def _drive_lob_siege(self, sg: dict, tgt, trucks, spotters, units) -> None:
        """One step of a catapult siege (see :meth:`_start_lob_siege`)."""
        w = self.world
        sx, sy = sg["spot"]
        fx, fy = sx - sg["x"], sy - sg["y"]
        fl = max(1.0, math.hypot(fx, fy))
        px, py = -fy / fl, fx / fl
        seen = w.is_visible_to(tgt, self.pid)
        for k, t in enumerate(trucks):
            if t.order in ABILITY_ORDERS:
                continue
            off = ((k + 1) // 2) * (1 if k % 2 else -1) * 1.3 * TILE
            gx, gy = sx + px * off, sy + py * off
            dt_ = _dist(t.x, t.y, sg["x"], sg["y"])
            if seen and dt_ <= fl + 2.0 * TILE:
                if not (t.order == "attack" and t.target_id == tgt.id):
                    self._attack([t.id], tgt.id)
            elif _dist(t.x, t.y, gx, gy) > 1.5 * TILE:
                goal = getattr(t, "goal", None)
                # (a unit that lost sight of its target walks in toward it)
                walking_in = goal is not None and \
                    _dist(goal[0], goal[1], sg["x"], sg["y"]) < fl - TILE
                if t.order in ("idle", "attack") or not t.moving or walking_in:
                    self._move([t.id], gx, gy)
        for s in spotters:
            ssx, ssy = sg["sspot"]
            if s.order not in ABILITY_ORDERS and _dist(s.x, s.y, ssx, ssy) > 1.5 * TILE and \
                    (s.order in ("idle", "attack") or not s.moving):
                self._move([s.id], ssx, ssy)

    def _sight_px(self, u) -> float:
        """Effective sight (px) of own unit ``u`` (halved in a sandstorm)."""
        f = getattr(self.world, "sight_px_of", None)
        return f(u) if f is not None else u.sight_px

    def _mark_reach(self, sniper) -> float:
        """How far (px) ``sniper`` places an artillery mark (halved in a sandstorm)."""
        f = getattr(self.world, "mark_range_px", None)
        return f(sniper) if f is not None else sniper.sight_px

    def _siege_sniper_spot(self, tx: float, ty: float, dx: float, dy: float, half: float,
                           sniper) -> Optional[Tuple[float, float]]:
        """Where the spotting sniper of a mark siege of the defence at (tx,
        ty) (footprint half size ``half`` px) stands, on the ray (dx, dy)
        from it: ``SIEGE_SNIPER_TILES`` from the footprint edge, nearer when
        its mark reach is shorter (a sandstorm halves it) - such a nearer
        spot only out of every known defence's reach; None if it is not."""
        sd = min(SIEGE_SNIPER_TILES * TILE, self._mark_reach(sniper) - TILE * 0.5)
        ssx, ssy = self._snap(tx + dx * (half + sd), ty + dy * (half + sd))
        if sd < SIEGE_SNIPER_TILES * TILE and self._danger_at(ssx, ssy) > 0.0:
            return None
        return ssx, ssy

    def _siege_sniper_closer(self, sg: dict, tgt, sniper) -> bool:
        """The siege sniper stands at its spot but cannot mark ``tgt`` (a
        sandstorm shrank its mark reach): it steps onto the spot itself, or
        the spot moves in on the same line to where the shorter reach
        covers the target (``sg["sspot"]``; the sniper walks there next).
        False when that spot is inside a known defence's reach (or no
        nearer): the siege cannot go on."""
        ssx, ssy = sg["sspot"]
        if _dist(sniper.x, sniper.y, ssx, ssy) > 0.5 * TILE:
            if not sniper.moving and sniper.order not in ABILITY_ORDERS:
                self.world.cmd_move([sniper.id], *self._unburnt(ssx, ssy))
            return True
        tx, ty = sg["x"], sg["y"]
        d = max(1.0, _dist(ssx, ssy, tx, ty))
        half = max(tgt.w, tgt.h) * TILE / 2.0
        spot = self._siege_sniper_spot(tx, ty, (ssx - tx) / d, (ssy - ty) / d, half, sniper)
        if spot is None or _dist(spot[0], spot[1], tx, ty) > d - 0.25 * TILE:
            return False
        sg["sspot"] = [spot[0], spot[1]]
        return True

    def _siege_mark_point(self, tgt, sniper) -> Tuple[float, float]:
        """Mark centre for shelling ``tgt``: its centre when the sniper sees
        that far (the bombardment scatters over the whole mark, so a centred
        mark puts the most shells on it), else the nearest point the sniper
        can mark that still covers its footprint edge."""
        dx, dy = sniper.x - tgt.x, sniper.y - tgt.y
        d = max(1.0, math.hypot(dx, dy))
        half = max(tgt.w, tgt.h) * TILE / 2.0 if tgt.kind == "building" else 0.0
        reach = self._mark_reach(sniper) - 0.5 * TILE
        k = min(d, max(0.0, d - reach), half + sniper.defn.mark.radius_px * 0.8)
        return tgt.x + dx / d * k, tgt.y + dy / d * k

    def _end_siege(self) -> None:
        sg = self.siege
        if sg is None:
            return
        self.siege = None
        w = self.world
        tgt = w.get(sg["target"])
        if tgt is not None and tgt.alive:
            self.siege_failed[sg["target"]] = self.time
        trucks = [i for i in sg["trucks"] if w.get(i) is not None]
        if trucks and sg.get("kind", "mark") == "mark":
            w.cmd_fortify(trucks, False)

    def _drive_siege(self, units) -> bool:
        """One step of the siege; False once it is over (the wave moves on;
        True also when it ended with the wave called off)."""
        sg = self.siege
        w = self.world
        tgt = w.get(sg["target"])
        alive = {u.id for u in units}
        trucks = [w.get(i) for i in sg["trucks"] if i in alive]
        snipers = [w.get(i) for i in sg["snipers"] if i in alive]
        if (tgt is None or not tgt.alive or sg["target"] not in self.known_buildings
                or not trucks or not snipers or self.time - sg["t"] > SIEGE_TIMEOUT):
            self._end_siege()
            return False
        sx, sy = sg["spot"]
        if sg.get("kind", "mark") == "lob":
            self._drive_lob_siege(sg, tgt, trucks, snipers, units)
            self._guard_siege(sg, units, sx, sy)
            return True
        fx, fy = sx - sg["x"], sy - sg["y"]
        fl = max(1.0, math.hypot(fx, fy))
        px, py = -fy / fl, fx / fl
        for k, t in enumerate(trucks):
            if t.fortify_state in ("deploying", "fortified"):
                continue
            if t.fortify_state == "undeploying":
                w.cmd_fortify([t.id], True)
                continue
            off = ((k + 1) // 2) * (1 if k % 2 else -1) * 1.3 * TILE
            gx, gy = sx + px * off, sy + py * off
            if _dist(t.x, t.y, gx, gy) > 1.5 * TILE:
                if t.order not in ABILITY_ORDERS and (t.order == "idle" or not t.moving):
                    w.cmd_move([t.id], *self._unburnt(gx, gy))
            elif not t.moving:
                w.cmd_fortify([t.id], True)
        ready = any(t.marks_artillery for t in trucks)
        for s in snipers:
            ssx, ssy = sg["sspot"]
            if _dist(s.x, s.y, ssx, ssy) > 1.5 * TILE:
                if s.order not in ABILITY_ORDERS and (s.order == "idle" or not s.moving):
                    w.cmd_move([s.id], *self._unburnt(ssx, ssy))
            elif ready:
                m = w.mark_of(s.id)
                if m is None or not w.in_mark(self.pid, tgt):
                    mx, my = self._siege_mark_point(tgt, s)
                    if w.can_mark(s.id, mx, my)[0]:
                        if w.cmd_mark(s.id, mx, my):
                            self.marks += 1
                            m = w.mark_of(s.id)
                    elif not self._siege_sniper_closer(sg, tgt, s):
                        # a sandstorm cut its mark reach and nowhere nearer
                        # is safe: the siege is over (the trucks pack up) and
                        # the wave, half blind, regroups at home instead of
                        # walking into the defences
                        self._end_siege()
                        self._end_wave(units, self.prof["attack_interval"] * 0.5)
                        return True
                if m is not None:
                    self._bombard_marks(trucks, m["id"])
        self._guard_siege(sg, units, sx, sy)
        return True

    def _guard_siege(self, sg: dict, units, sx: float, sy: float) -> None:
        """The rest of a besieging wave guards the artillery at (sx, sy) and
        fights what comes close."""
        w = self.world
        busy = set(sg["trucks"]) | set(sg["snipers"])
        others = [u for u in units if u.id not in busy]
        enemies = [e for e in w.visible_enemies(self.pid, sx, sy, 10 * TILE)
                   if e.kind == "unit" and e.alive]
        if enemies and others:
            self._wave_fight(others, enemies, sx, sy)
        else:
            stray = [u.id for u in others if u.order == "idle" and not u.moving
                     and _dist(u.x, u.y, sx, sy) > 4 * TILE]
            if stray:
                self._move(stray, sx, sy)
        self.wave_prog_t = self.time        # a siege is progress

    # -- engineers -------------------------------------------------------------
    def _sabotage_target(self, eng, blds, power: float):
        """Best building of ``blds`` (visible enemy buildings) for ``eng``."""
        best, bests = None, 0.0
        for b in blds:
            if b.defn.wall:
                continue
            d = _dist(b.x, b.y, eng.x, eng.y)
            if d > 12 * TILE or self._danger_at(b.x, b.y) > power:
                continue
            score = BOMB_TARGET_VALUE.get(b.role, 3.0) / (1.0 + d / (4 * TILE))
            if score > bests:
                best, bests = b, score
        return best

    def _wave_sabotage(self, units, near) -> None:
        """Engineers of a fighting wave plant charges on the enemy buildings
        it reached (the wave is their escort)."""
        engs = [u for u in units if self._is_engineer(u)
                and u.order not in ("sabotage", "field_repair") and not u.immobile]
        if not engs:
            return
        w = self.world
        blds = [e for e in near if e.kind == "building" and w.is_visible_to(e, self.pid)]
        if not blds:
            return
        taken = {u.sabotage_id for u in units if u.order == "sabotage"}
        power = sum(siege_power(u) for u in units)
        for eng in engs:
            b = self._sabotage_target(eng, [b for b in blds if b.id not in taken], power)
            if b is not None and w.cmd_sabotage([eng.id], b.id):
                taken.add(b.id)
                self.sabotages += 1

    def _home_engineers(self, home) -> None:
        """Idle engineers at home repair damaged vehicles of the home army
        (the simulation only looks within their sight)."""
        w = self.world
        engs = [u for u in home if self._is_engineer(u) and u.order == "idle" and not u.moving]
        if not engs:
            return
        bx, by = self._base_centre()
        fixing = {u.fix_id for u in w.units_of(self.pid) if u.order == "field_repair"}
        for v in w.units_of(self.pid):
            if not engs:
                return
            if v.id in fixing or v.order == "repair" or v.hp >= 0.85 * v.max_hp or \
                    v.defn.naval or not w.field_repairable(v) or \
                    _dist(v.x, v.y, bx, by) > DEFENSE_ZONE_TILES * TILE:
                continue
            e = min(engs, key=lambda e: _dist(e.x, e.y, v.x, v.y))
            if w.cmd_field_repair([e.id], v.id):
                engs.remove(e)
                self.field_repairs += 1

    def _raid_target(self, eng) -> Optional[int]:
        """An exposed enemy building for a sabotage raid (no known defence
        covers it, not the main building), most valuable / nearest first."""
        bx, by = self._base_centre()
        best, bests = None, 0.0
        for bid, v in self.known_buildings.items():
            role = v[0]
            if role == "main_building" or role in DEFENSE_VALUE or role in AIR_DEFENSE_VALUE:
                continue
            if self._danger_at(v[1], v[2]) > 0.0 or self.time - v[7] > 300.0:
                continue
            d = _dist(v[1], v[2], bx, by)
            if d > 50 * TILE or not self._reach_ok(eng.x, eng.y, v[1], v[2]):
                continue
            score = BOMB_TARGET_VALUE.get(role, 3.0) / (1.0 + d / (20 * TILE))
            if score > bests:
                best, bests = bid, score
        return best

    # -- neutral fortified ruins (section 22) ------------------------------------
    def _manage_ruins(self, home, threatened: bool):
        """Hold a few ruins near the base with riflemen (they shoot out of the ruin,
        hard to dislodge): up to ``prof["ruins"]`` ruins, each with ``RUIN_SQUAD``
        units; a held ruin whose garrison fell is manned again.  Returns ``home``
        without the units sent."""
        n_max = self.prof["ruins"]
        w = self.world
        if not n_max or self.time < RUIN_AFTER or threatened or not getattr(w, "sites", None):
            return home
        pid = self.pid
        bx, by = self._base_centre()
        sx, sy = self.staging or self._compute_staging()
        mine = [st for st in w.sites if st["bid"] is not None and st.get("landmark") is None
                and w.get(st["bid"]) is not None and w.get(st["bid"]).owner == pid]
        # the ruins we hold (top them up) first, then a free one near the staging area
        targets = list(mine)
        if len(mine) < n_max:
            W = w.map.width
            free = []
            for st in w.sites:
                if st["bid"] is not None or st["kind"] == "hq" or st.get("landmark") is not None:
                    continue                    # (landmarks: _manage_landmarks)
                cx, cy = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
                if not w.players[pid].explored[(st["ty"] + st["h"] // 2) * W + st["tx"] + st["w"] // 2]:
                    continue
                if _dist(cx, cy, bx, by) > RUIN_RADIUS_TILES * TILE or \
                        self._enemy_armed_near(cx, cy, 10 * TILE) or self._danger_at(cx, cy) > 0.0:
                    continue
                if not self._reach_ok(sx, sy, cx, cy):
                    continue
                free.append((_dist(cx, cy, sx, sy) - 40.0 * w.site_capacity(st), st))
            free.sort(key=lambda t: t[0])
            targets += [st for _, st in free[:1]]
        sent = set()
        for st in targets:
            b = w.get(st["bid"]) if st["bid"] is not None else None
            cap = w.site_capacity(st)
            held = sum(1 for p in b.passengers if p.is_infantry) if b is not None else 0
            pending = sum(1 for e in w.units_of(pid) if e.garrison_site == st["id"])
            want = min(RUIN_SQUAD, cap) - held - pending
            if want <= 0:
                continue
            cx, cy = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
            pool = [u for u in home if u.is_infantry and u.weapons and not u.defn.is_object
                    and not self._is_support(u) and not self._is_sniper(u)
                    and not self._is_mutant(u) and u.id not in sent and u.order == "idle"
                    and not u.moving and _dist(u.x, u.y, cx, cy) < 34 * TILE]
            pool.sort(key=lambda u: _dist(u.x, u.y, cx, cy))
            go = [u.id for u in pool[:want]]
            if len(go) < min(want, 2) and held + pending == 0:
                continue              # not enough riflemen for a fresh ruin
            n = w.cmd_garrison(go, st["id"]) if go else 0
            if n:
                self.ruin_garrisons += n
                sent.update(go)
        return [u for u in home if u.id not in sent] if sent else home

    # -- old-world landmarks and uranium (section 46) ------------------------------
    def _landmark_value(self, st: dict) -> float:
        """How much holding landmark site ``st`` is worth to this AI."""
        kind = st["kind"]
        v = LANDMARK_VALUE.get(kind, 1.0)
        if kind == "military" and int(st.get("loot", 0)) > 0:
            v += LANDMARK_LOOT_VALUE
        elif kind == "airport":
            w = self.world
            air = any(u.is_air for u in w.units_of(self.pid)) or \
                any(w.has_building(self.pid, r) for r in AIR_BASES)
            v = v if air else 0.4
        elif kind == "nuclear" and not self.prof.get("uranium", False):
            v = 0.5
        return v

    def _manage_landmarks(self, home, threatened: bool):
        """Hold the most valuable free landmarks near the base with a rifle
        squad (up to ``prof["landmarks"]``; held ones are topped up) and grab
        an unlooted military base's oil cache with two riflemen (every
        difficulty, at most ``LOOT_GRAB_MAX`` times).  Returns ``home``
        without the units sent."""
        w = self.world
        sites = w.landmark_sites() if hasattr(w, "landmark_sites") else []
        if not sites or threatened or self.time < LANDMARK_AFTER:
            return home
        n_max = int(self.prof.get("landmarks", 0))
        pid = self.pid
        bx, by = self._base_centre()
        sx, sy = self.staging or self._compute_staging()
        W = w.map.width
        mine = [st for st in sites if st["bid"] is not None and w.get(st["bid"]) is not None
                and w.get(st["bid"]).owner == pid]
        free = []
        for st in sites:
            if st["bid"] is not None:
                continue
            cx, cy = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
            if not w.players[pid].explored[(st["ty"] + st["h"] // 2) * W + st["tx"] + st["w"] // 2]:
                continue
            if _dist(cx, cy, bx, by) > LANDMARK_RADIUS_TILES * TILE or \
                    self._enemy_armed_near(cx, cy, 10 * TILE) or self._danger_at(cx, cy) > 0.0:
                continue
            if not self._reach_ok(sx, sy, cx, cy):
                continue                    # (section 47: across the water)
            free.append((-(self._landmark_value(st) * 40.0 * TILE - _dist(cx, cy, sx, sy)),
                         st["id"], st))
        free.sort(key=lambda t: (t[0], t[1]))
        # never at the cost of the next wave: a squad comes only out of the
        # home fighters above the wave size (none while the first wave is
        # due), and all landmark garrisons together stay a minor share
        first_due = self.wave_no == 0 and not self.wave and \
            self.time >= self.next_attack_t - LANDMARK_WAVE_MARGIN
        spare = sum(1 for u in home if self._is_fighter(u)) - self._wave_size()
        held_all = 0
        for st in sites:
            b = w.get(st["bid"]) if st["bid"] is not None else None
            if b is not None and b.owner == pid:
                held_all += sum(1 for p in b.passengers if p.is_infantry)
        lm_ids = {st["id"] for st in sites}
        held_all += sum(1 for e in w.units_of(pid) if e.garrison_site in lm_ids)
        army = sum(1 for u in home if self._is_fighter(u)) + len(self._wave_units()) + held_all
        budget = min(spare, max(LANDMARK_SQUAD_MILITARY,
                                int(army * LANDMARK_ARMY_SHARE)) - held_all)
        if budget <= 0:
            return home
        jobs = [(st, LANDMARK_SQUAD_MILITARY if st["kind"] == "military" else LANDMARK_SQUAD,
                 False) for st in (mine if n_max > 0 else [])]
        if len(mine) < n_max and free:
            st = free[0][2]
            jobs.append((st, LANDMARK_SQUAD_MILITARY if st["kind"] == "military"
                         else LANDMARK_SQUAD, False))
        elif self.prof.get("loot", False) and self.loot_grabs < LOOT_GRAB_MAX:
            loot = [st for _v, _i, st in free if int(st.get("loot", 0)) > 0]
            if loot:
                jobs.append((loot[0], LOOT_GRAB_SQUAD, True))
        sent = set()
        for st, squad, grab in jobs:
            b = w.get(st["bid"]) if st["bid"] is not None else None
            cap = w.site_capacity(st)
            held = sum(1 for p in b.passengers if p.is_infantry) if b is not None else 0
            pending = sum(1 for e in w.units_of(pid) if e.garrison_site == st["id"])
            if grab and pending:
                continue
            fresh = held + pending == 0
            if fresh and first_due:
                continue              # (the first wave is due: no new squad)
            want = min(min(squad, cap) - held - pending, budget)
            if want <= 0:
                continue
            cx, cy = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
            pool = [u for u in home if u.is_infantry and u.weapons and not u.defn.is_object
                    and not self._is_support(u) and not self._is_sniper(u)
                    and not self._is_mutant(u) and u.id not in sent and u.order == "idle"
                    and not u.moving and _dist(u.x, u.y, cx, cy) < 48 * TILE]
            pool.sort(key=lambda u: (_dist(u.x, u.y, cx, cy), u.id))
            go = [u.id for u in pool[:want]]
            if fresh and len(go) < min(min(squad, cap), 2):
                continue              # not enough riflemen for a fresh landmark
            n = w.cmd_garrison(go, st["id"]) if go else 0
            if n:
                budget -= n
                if grab:
                    self.loot_grabs += 1
                else:
                    self.landmark_garrisons += n
                sent.update(go)
        return [u for u in home if u.id not in sent] if sent else home

    def _uranium_source(self, d) -> Optional[Tuple[Optional[int], Optional[int]]]:
        """(site id, crate id) of the nearest uranium this AI may fetch with
        bulldozer ``d``: a known nuclear plant (explored, loads left, free or
        own, near the main building, safe) or a seen crate; None if none."""
        w = self.world
        hq = self._hq()
        if hq is None:
            return None
        pid = self.pid
        W = w.map.width
        now = self.time
        failed = self.uranium_failed
        comp = self._component(*d.tile())
        best, bd = None, 1e18
        for st in w.landmark_sites():
            if st["kind"] != "nuclear" or int(st.get("uranium", 0)) <= 0:
                continue
            if now - failed.get("s%d" % st["id"], -1e9) < URANIUM_RETRY_S:
                continue                    # (a trip there failed lately)
            cx, cy = (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE
            if not w.players[pid].explored[(st["ty"] + st["h"] // 2) * W + st["tx"] + st["w"] // 2]:
                continue
            dist = _dist(cx, cy, hq.x, hq.y)
            if dist > max(URANIUM_SITE_TILES, 0.7 * W) * TILE or \
                    self._enemy_armed_near(cx, cy, 10 * TILE):
                continue
            if self._danger_at(cx, cy) > 0.0 or not w.can_take_uranium(d, st["id"])[0]:
                continue
            if w.site_known(st, pid)["uranium"] <= self._uranium_claims(d, st["id"], None):
                continue                    # (the enemy is taking what is left)
            if dist < bd and self._site_reachable(st, comp):
                best, bd = (st["id"], None), dist
        for c in w.uranium_drops:
            dist = _dist(c["x"], c["y"], hq.x, hq.y)
            if dist > URANIUM_CRATE_TILES * TILE or not w.barrel_seen(c, pid):
                continue
            if now - failed.get("c%d" % c["id"], -1e9) < URANIUM_RETRY_S:
                continue
            if self._enemy_armed_near(c["x"], c["y"], 10 * TILE) or \
                    not w.can_take_uranium(d, None, c["id"])[0] or \
                    self._uranium_claims(d, None, c["id"]) > 0:
                continue
            if dist < bd and (not comp or self._component(int(c["x"] // TILE),
                                                          int(c["y"] // TILE)) == comp):
                best, bd = (None, c["id"]), dist
        return best

    def _uranium_claims(self, d, sid: Optional[int], drop: Optional[int]) -> int:
        """How many visible enemy bulldozers will take a load of nuclear site
        ``sid`` (or crate ``drop``) before own bulldozer ``d`` can: an empty
        enemy dozer at the source that loads longer than ``d`` has (``d`` not
        loading yet: any one loading, or standing there closer than ``d``).
        Only what this AI sees counts (fog)."""
        w = self.world
        if drop is not None:
            c = w.uranium_drop(drop)
            if c is None:
                return 0
            px, py = c["x"], c["y"]
            reach = data.BARREL_PICKUP + 2.0 * TILE

            def gap(x, y):
                return _dist(x, y, px, py)
        else:
            st = w.site(sid) if sid is not None else None
            if st is None:
                return 0
            rect = w.site_rect_px(st)
            px, py = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
            reach = (data.URANIUM_REACH + 1.5) * TILE

            def gap(x, y):
                return point_rect_dist(x, y, *rect)
        mine_t = d.uranium_t if d.order == "take_uranium" else 0.0
        mine_gap = gap(d.x, d.y)
        n = 0
        for e in w.visible_enemies(self.pid, px, py, reach + 8.0 * TILE):
            if e.kind != "unit" or e.role != "bulldozer" or e.uranium or e.tanker or \
                    e.carried_by is not None or gap(e.x, e.y) > reach:
                continue
            et = e.uranium_t if e.order == "take_uranium" and \
                (e.uranium_site, e.uranium_drop) == (sid if drop is None else None, drop) \
                else 0.0
            if mine_t > 0.0:
                if et > mine_t or (et == mine_t and e.id < d.id):
                    n += 1                  # (loading longer: done first; started
                    #   the same tick: the world updates the lower id first -
                    #   never both AIs give up the last load)
            elif et > 0.0 or gap(e.x, e.y) < mine_gap:
                n += 1
        return n

    def _uranium_call_off(self, d, key: str) -> None:
        """Bulldozer ``d`` gives up a uranium trip (lost the race / nothing
        left): the source rests URANIUM_RETRY_S, ``d`` drives home to work."""
        w = self.world
        self.uranium_failed[key] = self.time
        self.uranium_job = None
        hq = self._hq()
        if hq is None or d is None or not d.alive:
            return
        if d.order == "take_uranium":
            w.cmd_stop([d.id])
        if _dist(d.x, d.y, hq.x, hq.y) > 10 * TILE or w.in_radiation(d):
            spot = self._exit_tile(hq)
            x, y = ((spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE) if spot is not None \
                else self._snap(hq.x, hq.y)
            self._move([d.id], x, y)

    def _site_reachable(self, st: dict, comp: int) -> bool:
        """Is a free passable tile next to site ``st`` in ground component
        ``comp`` (0: unknown - assume so)?"""
        if not comp:
            return True
        w = self.world
        m = w.map
        x0, y0, sw, sh = st["tx"], st["ty"], st["w"], st["h"]
        for ty in range(y0 - 1, y0 + sh + 1):
            for tx in range(x0 - 1, x0 + sw + 1):
                if x0 <= tx < x0 + sw and y0 <= ty < y0 + sh:
                    continue
                if not m.in_bounds(tx, ty) or w.building_grid[ty * m.width + tx]:
                    continue
                if self._component(tx, ty) == comp:
                    return True
        return False

    def _manage_uranium(self, dozers, own_b) -> None:
        """Normal / hard: one bulldozer at a time fetches uranium (+200
        energy for good per load) when the base is calm and nothing
        essential waits; a carrier left idle delivers its load."""
        w = self.world
        if not hasattr(w, "uranium_drops"):
            return
        job = self.uranium_job
        if job is not None:
            # the trip under way: a dozer back to idle without a load gave
            # up (cannot reach it, the enemy holds it, nothing left, ...) -
            # that source rests for URANIUM_RETRY_S, the dozer drives home
            d = w.get(job[0])
            key = "s%d" % job[1] if job[1] is not None else "c%d" % job[2]
            if d is None or not d.alive or d.uranium:
                self.uranium_job = None
            elif d.order != "take_uranium" or (d.uranium_site, d.uranium_drop) != \
                    (job[1], job[2]):
                if d.order in ("idle", "guard", "move"):
                    # (refused: idle - or already stepping out of the
                    # plant's radiation, a world move)
                    self._uranium_call_off(d, key)
                self.uranium_job = None
            else:
                # called off before the world refuses it ("No uranium left"):
                # what is left as this AI knows it is visibly being taken
                # by enemy bulldozers that get there / finish loading first
                if job[1] is not None:
                    st = w.site(job[1])
                    left = w.site_known(st, self.pid)["uranium"] if st is not None else 0
                else:
                    left = 1 if w.uranium_drop(job[2]) is not None else 0
                if left <= self._uranium_claims(d, job[1], job[2]):
                    self.uranium_aborts += 1
                    self._uranium_call_off(d, key)
        for d in dozers:
            if d.uranium and d.order in ("idle", "guard") and not d.moving \
                    and d.carried_by is None and w.cmd_deliver_uranium([d.id]):
                self.uranium_loads += 1
        if not self.prof.get("uranium", False) or self.time < URANIUM_AFTER:
            return
        if not w.landmark_sites() and not w.uranium_drops:
            return
        if any(d.order == "take_uranium" or d.uranium for d in dozers):
            return                          # one carrier / loader at a time
        if len(dozers) < 2 or self.time - self.threat_t < URANIUM_SAFE_S:
            return
        if self.planned is not None and self.planned_essential:
            return
        idle = [d for d in dozers if d.order in ("idle", "guard") and not d.moving
                and d.carried_by is None and not d.tanker]
        if not idle:
            return
        hq = self._hq()
        if hq is None:
            return
        idle.sort(key=lambda d: (_dist(d.x, d.y, hq.x, hq.y), d.id))
        d = idle[0]
        src = self._uranium_source(d)
        if src is None:
            return
        if w.cmd_take_uranium([d.id], src[0], src[1]):
            self.uranium_trips += 1
            self.uranium_job = (d.id, src[0], src[1])

    def _escape_radiation(self, combat) -> None:
        """Own ground units hurt by radiation step out of it, also while they
        fight (aircraft and Sand Mutants are immune; garrison walks and
        uranium loaders are left alone)."""
        w = self.world
        if not getattr(w, "_rad_zones", None) and not getattr(w, "uranium_drops", None):
            return
        for u in combat:
            if u.is_air or u.immobile or u.moving or u.order in ABILITY_ORDERS or \
                    u.order in ("garrison", "take_uranium") or u.carried_by is not None or \
                    not w.in_radiation(u):
                continue
            spot = w.radiation_escape(u)
            if spot is not None:
                pf = w.pf
                if pf.fire_tiles and pf.burning(int(spot[0] // TILE), int(spot[1] // TILE)):
                    # (never out of the radiation into a fire - nor onto a
                    # tile back inside it: the unit would stand there)
                    stx, sty = int(spot[0] // TILE), int(spot[1] // TILE)
                    comp = pf.component(*u.tile())
                    spot = None
                    for dx, dy in _offsets(FIRE_AVOID_TILES):
                        nx, ny = stx + dx, sty + dy
                        px, py = (nx + 0.5) * TILE, (ny + 0.5) * TILE
                        if pf.passable(nx, ny) and not pf.burning(nx, ny) and \
                                (not comp or pf.component(nx, ny) == comp) and \
                                w.radiation_at(px, py) <= 0.0:
                            spot = (px, py)
                            break
                    if spot is None:
                        continue
                w.cmd_move([u.id], spot[0], spot[1])
                self.rad_escapes += 1

    # -- Sand Mutants (Raiders, section 21) ---------------------------------------
    def _mutant_picket(self) -> Tuple[float, float]:
        """Ambush point in front of the staging area (a mutant digs in there)."""
        sx, sy = self.staging or self._compute_staging()
        fx, fy = self._front_dir()
        return self._snap(sx + fx * MUTANT_PICKET_TILES * TILE,
                          sy + fy * MUTANT_PICKET_TILES * TILE)

    def _manage_mutants(self, home, threatened: bool):
        """Sand Mutants are not part of the waves: each one
        1. detonates its remote charge when the vehicle is in range and no own unit stands in the
           blast (or the mutant itself is badly hurt),
        2. knife-rushes a group of enemy infantry (``MUTANT_KNIFE_MIN``+) within its knife radius,
        3. sets a remote charge on an enemy ground vehicle that comes close,
        4. sneaks to an exposed enemy building (``_raid_target``) and plants a timed charge,
        5. otherwise waits dug in at the ambush point in front of the base.
        Returns the home units without the mutants."""
        w = self.world
        muts = [u for u in w.units_of(self.pid) if u.alive and self._is_mutant(u)]
        for jid in list(self.mutant_jobs):
            if jid not in {u.id for u in muts}:
                del self.mutant_jobs[jid]
        if not muts:
            return home
        ids = {u.id for u in muts}
        px, py = self._mutant_picket()
        for u in muts:
            if u.order in ("knife", "remote_plant") or u.dig_state in ("digging", "undigging"):
                continue
            rc, kd = u.defn.remote_charge, u.defn.knife
            # 1. the remote charge
            v = w.get(u.remote_id) if u.remote_id is not None else None
            if v is not None and v.alive:
                if _dist(u.x, u.y, v.x, v.y) <= rc.range_px * 0.95:
                    safe = (rc.splash + 0.8) * TILE
                    own_near = any(e.kind == "unit" and e.owner == self.pid and e is not v
                                   and e is not u and not e.is_air
                                   for e in w.entities_in_radius(v.x, v.y, safe))
                    if _dist(u.x, u.y, v.x, v.y) < safe and u.hp >= 0.5 * u.max_hp:
                        # first step out of the blast (the charge works from 13 tiles)
                        d = max(1.0, _dist(u.x, u.y, v.x, v.y))
                        self._move([u.id], *self._snap(v.x + (u.x - v.x) / d * (safe + 2 * TILE),
                                                       v.y + (u.y - v.y) / d * (safe + 2 * TILE)))
                    elif (not own_near or u.hp < 0.5 * u.max_hp) and w.cmd_detonate([u.id]):
                        self.mutant_blasts += 1
                continue
            # 2. knife rush
            if kd is not None and u.knife_cd <= 0.0:
                inf = [e for e in w.visible_enemies(self.pid, u.x, u.y, kd.radius * TILE)
                       if e.kind == "unit" and e.is_infantry and not e.is_air]
                if len(inf) >= MUTANT_KNIFE_MIN and w.cmd_knife([u.id]):
                    self.mutant_knives += 1
                    self.mutant_jobs.pop(u.id, None)
                    continue
            # 3. a remote charge on a passing enemy vehicle
            if rc is not None and u.remote_id is None and \
                    self.time - self.mutant_cmd_t.get(u.id, -1e9) > MUTANT_CHARGE_PAUSE:
                cars = [e for e in w.visible_enemies(self.pid, u.x, u.y, MUTANT_CHARGE_TILES * TILE)
                        if e.kind == "unit" and not e.is_infantry and not e.is_air
                        and not e.defn.is_object and e.carried_by is None
                        # nobody armed guards it (the mutant would be shot on its way)
                        and not any(g.kind == "unit" and g.weapons and g is not e
                                    for g in w.visible_enemies(self.pid, e.x, e.y,
                                                               MUTANT_GUARD_TILES * TILE))]
                if cars:
                    t = max(cars, key=lambda e: e.defn.cost / (1.0 + _dist(u.x, u.y, e.x, e.y) / (6 * TILE)))
                    self.mutant_cmd_t[u.id] = self.time
                    if w.cmd_remote_charge([u.id], t.id):
                        self.mutant_charges += 1
                        self.mutant_jobs.pop(u.id, None)
                        continue
            # 4. a sabotage raid
            job = self.mutant_jobs.get(u.id)
            if job is not None:
                b = w.get(job["target"])
                if (b is None or not b.alive or job["target"] not in self.known_buildings
                        or self.time - job["t"] > RAID_TIMEOUT):
                    del self.mutant_jobs[u.id]
                    job = None
            if job is None and u.order == "idle" and not u.moving and not threatened \
                    and u.hp >= 0.8 * u.max_hp and self.prof["raids"] and self.time > MUTANT_AFTER \
                    and self.time - self.mutant_raid_t > MUTANT_RAID_PAUSE:
                bid = self._raid_target(u)
                if bid is not None:
                    job = self.mutant_jobs[u.id] = {"target": bid, "t": self.time}
                    self.mutant_raid_t = self.time
                    self.mutant_raids += 1
            if job is not None:
                if u.dig_state == "dug":
                    w.cmd_dig([u.id], False)           # climb out first (dug in it crawls)
                    continue
                b = w.get(job["target"])
                if u.order == "sabotage":
                    continue
                if b is None or not b.alive:
                    # the target is gone (destroyed, sold) - drop the raid
                    self.mutant_jobs.pop(u.id, None)
                    continue
                if w.is_visible_to(b, self.pid):
                    w.cmd_sabotage([u.id], b.id)
                elif u.order == "idle" or not u.moving:
                    v = self.known_buildings[job["target"]]
                    self._move([u.id], *self._snap(v[1], v[2]))
                continue
            # 5. wait dug in at the ambush point
            if u.order in ABILITY_ORDERS:
                continue
            if _dist(u.x, u.y, px, py) > 3 * TILE:
                if u.dig_state == "dug":
                    w.cmd_dig([u.id], False)
                elif u.order == "idle" or not u.moving:
                    self._move([u.id], px, py)
            elif u.order == "idle" and u.dig_state == "" and \
                    self.time - self.mutant_dig_t.get(u.id, -1e9) > 20.0:
                self.mutant_dig_t[u.id] = self.time
                w.cmd_dig([u.id], True)
        return [u for u in home if u.id not in ids]

    def _manage_raid(self, home, threatened: bool):
        """Hard AIs send an engineer with a small escort to blow up an exposed
        enemy building (oil rigs, power plants ...).  Returns free home units."""
        if self.raid is not None:
            self._drive_raid()
            return home
        if not self.prof["raids"] or threatened or self.time < 420.0 or \
                self.time - self.raid_t < RAID_PAUSE:
            return home
        engs = [u for u in home if self._is_engineer(u) and u.hp >= 0.8 * u.max_hp
                and u.order == "idle"]
        fighters = [u for u in home if self._is_fighter(u) and not u.is_air
                    and not self._is_sniper(u)]
        if not engs or len(fighters) < 5:
            return home
        eng = engs[0]
        bid = self._raid_target(eng)
        if bid is None:
            return home
        fighters.sort(key=lambda u: -u.defn.speed)
        escort = [u.id for u in fighters[:2]]
        self.raid = {"eng": eng.id, "escort": escort, "target": bid, "t": self.time}
        self.raid_t = self.time
        self._drive_raid()
        busy = set(escort) | {eng.id}
        return [u for u in home if u.id not in busy]

    def _drive_raid(self) -> None:
        r = self.raid
        w = self.world
        eng = w.get(r["eng"])
        tgt = w.get(r["target"])
        escort = [u for u in (w.get(i) for i in r["escort"]) if u is not None and u.alive]
        r["escort"] = [u.id for u in escort]
        if (eng is None or not eng.alive or r["target"] not in self.known_buildings
                or tgt is None or not tgt.alive or self.time - r["t"] > RAID_TIMEOUT):
            self.raid = None
            sx, sy = self.staging or self._compute_staging()
            ids = [u.id for u in escort] + ([eng.id] if eng is not None and eng.alive else [])
            self._move(ids, sx, sy)
            return
        if eng.order == "sabotage":
            gx, gy = eng.x, eng.y
        elif w.is_visible_to(tgt, self.pid):
            if w.cmd_sabotage([eng.id], tgt.id):
                self.sabotages += 1
            gx, gy = eng.x, eng.y
        else:
            v = self.known_buildings[r["target"]]
            gx, gy = self._snap(v[1], v[2])
            if eng.order == "idle" or not eng.moving:
                self._move([eng.id], gx, gy)
        # the escort keeps close and shoots what shows up
        near = [e for e in w.visible_enemies(self.pid, eng.x, eng.y, 8 * TILE)
                if e.kind == "unit"]
        for u in escort:
            if near:
                t = self._best_target(u, near)
                if t is not None and (u.order != "attack" or u.target_id != t.id):
                    self._attack([u.id], t.id)
                    continue
            if _dist(u.x, u.y, eng.x, eng.y) > 3 * TILE and (u.order == "idle" or not u.moving):
                self._move([u.id], eng.x, eng.y)

    # -- flamethrower burn raids (faction update) -----------------------------
    def _burn_target(self) -> Optional[int]:
        """An exposed known enemy oil rig to set on fire (no known defence
        covers it, seen lately, not too far), most productive / nearest first."""
        bx, by = self._base_centre()
        best, bests = None, 0.0
        for bid, v in self.known_buildings.items():
            if v[0] != "oil_rig" or self.time - v[7] > 300.0 or \
                    self._danger_at(v[1], v[2]) > 0.0:
                continue
            d = _dist(v[1], v[2], bx, by)
            if d > 55 * TILE or not self._reach_ok(bx, by, v[1], v[2]):
                continue
            score = 1.0 / (1.0 + d / (20 * TILE))
            if score > bests:
                best, bests = bid, score
        return best

    def _manage_burn(self, home, threatened: bool):
        """Normal / hard Raider AIs send two flamethrowers (with a small
        escort) to set an exposed enemy oil rig on fire: it stops pumping and
        burns down (with napalm).  Returns the home units still free."""
        if self.burn is not None:
            self._drive_burn()
            return home
        if not self.prof["burn_raids"] or threatened or self.time < 360.0 or \
                self.time - self.burn_t < BURN_PAUSE:
            return home
        flamers = [u for u in home if self._is_flamer(u) and u.hp >= 0.7 * u.max_hp
                   and u.order in ("idle", "move", "guard")]
        if len(flamers) < BURN_FLAMERS:
            return home
        bid = self._burn_target()
        if bid is None:
            return home
        v = self.known_buildings[bid]
        flamers.sort(key=lambda u: (_dist(u.x, u.y, v[1], v[2]), u.id))
        team = [u.id for u in flamers[:BURN_FLAMERS]]
        fighters = [u for u in home if self._is_fighter(u) and not u.is_air
                    and u.id not in team and not self._is_flamer(u)
                    and not self._is_lobber(u)]
        n_esc = 2 if self.difficulty == "hard" else 1
        if len(fighters) < n_esc + 3:
            return home                 # keep a home army
        fighters.sort(key=lambda u: (-u.defn.speed, u.id))
        escort = [u.id for u in fighters[:n_esc]]
        self.burn = {"units": team, "escort": escort, "target": bid, "t": self.time}
        self.burn_t = self.time
        self.burn_raids += 1
        self._drive_burn()
        busy = set(team) | set(escort)
        return [u for u in home if u.id not in busy]

    def _drive_burn(self) -> None:
        r = self.burn
        w = self.world
        team = [u for u in (w.get(i) for i in r["units"]) if u is not None and u.alive]
        escort = [u for u in (w.get(i) for i in r["escort"]) if u is not None and u.alive]
        r["units"] = [u.id for u in team]
        r["escort"] = [u.id for u in escort]
        tgt = w.get(r["target"])
        if tgt is not None and tgt.alive and tgt.burning and tgt.hp < 0.5 * tgt.max_hp:
            # burning down anyway: another exposed building close by?
            near = [e for e in w.visible_enemies(self.pid, tgt.x, tgt.y, 10 * TILE)
                    if e.kind == "building" and not e.defn.wall and e.id != tgt.id
                    and self._danger_at(e.x, e.y) <= 0.0]
            if near:
                nxt = min(near, key=lambda e: (not self._ignitable(e),
                                               _dist(e.x, e.y, tgt.x, tgt.y)))
                r["target"], tgt = nxt.id, nxt
        if (not team or r["target"] not in self.known_buildings or tgt is None
                or not tgt.alive or self.time - r["t"] > BURN_TIMEOUT):
            self.burn = None
            sx, sy = self.staging or self._compute_staging()
            self._move([u.id for u in team + escort], sx, sy)
            return
        if w.is_visible_to(tgt, self.pid):
            # (a threatening enemy close to the team is burnt first)
            foes = [e for e in w.visible_enemies(self.pid, team[0].x, team[0].y, 4 * TILE)
                    if e.kind == "unit" and e.weapons and not e.is_air]
            for u in team:
                if u.order in ABILITY_ORDERS:
                    continue
                t = min(foes, key=lambda e: _dist(e.x, e.y, u.x, u.y)) if foes else tgt
                if not (u.order == "attack" and u.target_id == t.id):
                    self._attack([u.id], t.id)
                    if t is tgt and self._ignitable(tgt):
                        self.rig_attacks += 1
            gx, gy = team[0].x, team[0].y
        else:
            v = self.known_buildings[r["target"]]
            gx, gy = self._snap(v[1], v[2])
            lag = [u.id for u in team if u.order == "idle" or not u.moving]
            if lag:
                self._move(lag, gx, gy)
            gx, gy = team[0].x, team[0].y
        # the escort keeps close and shoots what shows up
        near = [e for e in w.visible_enemies(self.pid, gx, gy, 8 * TILE) if e.kind == "unit"]
        for u in escort:
            if near:
                t = self._best_target(u, near)
                if t is not None and (u.order != "attack" or u.target_id != t.id):
                    self._attack([u.id], t.id)
                    continue
            if _dist(u.x, u.y, gx, gy) > 3 * TILE and (u.order == "idle" or not u.moving):
                self._move([u.id], gx, gy)

    # -- cruise missiles (faction update, Coalition) ---------------------------
    def _manage_missiles(self, threatened: bool) -> None:
        """Buy a missile from spare oil once the army stands; fire a ready one
        at the most valuable point the AI can SEE (``can_target_missile`` -
        never at remembered positions).  With nothing worth it in sight the
        com station's recon looks at the best remembered target first; the
        bar for a strike drops while the missile waits."""
        w = self.world
        launchers = [b for b in w.buildings_of(self.pid)
                     if b.defn.missile is not None and b.complete]
        if not launchers:
            self.missile_wait_t = None
            self.launcher_empty_t = None
            self._missile_recon = False
            self.missile_save = 0.0
            return
        p = w.players[self.pid]
        ready = []
        self.missile_save = 0.0
        if any(b.missile_state == "" for b in launchers):
            if self.launcher_empty_t is None:
                self.launcher_empty_t = self.time
        else:
            self.launcher_empty_t = None
        overdue = self.launcher_empty_t is not None and \
            self.time - self.launcher_empty_t >= MISSILE_IDLE_SAVE
        for b in launchers:
            st = b.missile_state
            if st == "ready":
                ready.append(b)
            elif st == "" and not threatened and not self.last_on and self._army_ready():
                need = b.defn.missile.cost + self.prof["missile_reserve"]
                first = self.prof.get("missile_first", False) and self.missiles_bought == 0
                if self.prof["missile_save"] and (
                        first or overdue or self._army_share() >= MISSILE_ARMY_SHARE):
                    self.missile_save = float(need)     # production keeps the oil
                if self.planned is not None and self.planned_essential:
                    need += data.building_def(self.faction, self.planned).cost
                if p.oil >= need and w.can_buy_missile(b.id)[0] and w.cmd_buy_missile(b.id):
                    self.missiles_bought += 1
                    self.missile_save = 0.0
                    if all(x.missile_state for x in launchers):
                        self.launcher_empty_t = None
            elif st == "loading" and not b.enabled and b.id not in self.switched_off:
                w.cmd_set_enabled(b.id, True)   # (loading halts while disabled)
        if not ready:
            self.missile_wait_t = None
            self._missile_recon = False
            self._drop_designations()
            return
        if self.missile_wait_t is None:
            self.missile_wait_t = self.time
        if self.time - self._missile_check_t < MISSILE_CHECK:
            return
        self._missile_check_t = self.time
        self._missile_recon = False
        need = self.prof["missile_min"] * 0.5 ** ((self.time - self.missile_wait_t)
                                                   / MISSILE_PATIENCE)
        b = ready[0]
        if w.designations(self.pid):
            # section 14: a sniper holds a laser on a target - a homing missile
            if not b.enabled:
                w.cmd_set_enabled(b.id, True)
            if w.cmd_launch_at_designation(b.id):
                self.missiles += 1
                self.homing_missiles += 1
                self.missile_wait_t = None
                self._desig_t.clear()
                return
        aim = self._missile_aim(b)
        if aim is None or aim[2] < need:
            if self._designate_for_missile(b, need * DESIGNATE_WORTH):
                return
            self._recon_for_missile(need)
            return
        if not b.enabled:
            w.cmd_set_enabled(b.id, True)       # (launching needs no power)
        if w.cmd_launch_missile(b.id, aim[0], aim[1]):
            self.missiles += 1
            self.missile_wait_t = None

    def _drop_designations(self) -> None:
        """No missile is coming: own designations that waited too long end
        (the sniper would otherwise follow its target forever)."""
        w = self.world
        live = {d["sniper"] for d in w.designations(self.pid)}
        for sid in list(self._desig_t):
            if sid not in live:
                del self._desig_t[sid]
            elif self.time - self._desig_t[sid] > DESIGNATE_PATIENCE:
                w.cmd_clear_designation(sid)
                del self._desig_t[sid]

    def _designate_for_missile(self, launcher, need: float) -> bool:
        """Optional (section 14): no worthy strike point in sight, but an own
        sniper is close to a valuable enemy ground unit - laser-designate it
        (a homing missile follows on the next check).  True if designated."""
        w = self.world
        snipers = [u for u in w.units_of(self.pid)
                   if getattr(u.defn, "can_designate", False) and u.order != "designate"
                   and u.carried_by is None and u.id not in self.retreating]
        if not snipers:
            return False
        wpn = data.WEAPONS[launcher.defn.missile.weapon]
        best = None
        for t in w.visible_enemies(self.pid):
            if t.kind != "unit" or t.is_air or t.defn.is_object or t.carried_by is not None:
                continue
            sn = next((u for u in snipers if w.can_designate(u.id, t.id)[0]), None)
            if sn is None:
                continue
            val = 0.0
            for e in w.entities_in_radius(t.x, t.y, wpn.splash):
                if w.allied(e.owner, self.pid) or not w.is_visible_to(e, self.pid) or (
                        e.kind == "unit" and (e.is_air or e.carried_by is not None)):
                    continue
                if e.owner is None or e.owner < 0:
                    continue
                d = point_rect_dist(t.x, t.y, *e.rect_px()) if e.kind == "building" \
                    else _dist(t.x, t.y, e.x, e.y)
                f = max(0.0, 1.0 - wpn.splash_falloff * d / wpn.splash)
                dmg = wpn.damage * f * data.damage_multiplier(wpn.warhead, e.armor)
                if e is t:
                    # homing: the target does not get away
                    hp = max(1.0, e.hp)
                    val += float(e.defn.cost) * min(1.0, dmg / hp) * (1.5 if dmg >= hp else 1.0)
                else:
                    val += self._missile_worth(e, dmg)
            if val >= need and (best is None or val > best[0]):
                best = (val, sn, t)
        if best is None:
            return False
        _, sn, t = best
        if w.cmd_designate(sn.id, t.id):
            self._desig_t[sn.id] = self.time
            self.designations_made += 1
            self._missile_check_t = self.time - MISSILE_CHECK + 1.0    # launch soon
            return True
        return False

    @staticmethod
    def _missile_worth(e, dmg: float) -> float:
        """Worth of ``dmg`` missile damage on enemy entity ``e`` (oil)."""
        if e.kind == "building":
            if e.defn.wall:
                return 0.0
            base = MISSILE_WORTH.get(e.role, float(e.defn.cost))
            if not e.complete:
                base *= 0.5
        else:
            if e.defn.is_object:
                return 0.0
            base = float(e.defn.cost)
            if e.moving:
                base *= 0.6         # it may be gone when the missile comes down
        hp = max(1.0, e.hp)
        return base * min(1.0, dmg / hp) * (1.5 if dmg >= hp else 1.0)

    def _missile_aim(self, launcher) -> Optional[Tuple[float, float, float]]:
        """(x, y, worth) of the best visible strike point for ``launcher``'s
        missile (centres of visible enemy ground entities), or None."""
        w = self.world
        wpn = data.WEAPONS[launcher.defn.missile.weapon]
        radius = wpn.splash
        best = None
        for c in w.visible_enemies(self.pid):
            if c.kind == "unit" and (c.is_air or c.defn.is_object or c.carried_by is not None):
                continue
            if c.kind == "building" and c.defn.wall:
                continue
            if not w.can_target_missile(self.pid, c.x, c.y):
                continue
            val = 0.0
            for e in w.entities_in_radius(c.x, c.y, radius):
                if w.allied(e.owner, self.pid) or (e.kind == "unit" and (
                        e.is_air or e.carried_by is not None)):
                    continue
                if not w.is_visible_to(e, self.pid):
                    continue        # (no planning with what the AI cannot see)
                if e.kind == "building":
                    d = point_rect_dist(c.x, c.y, *e.rect_px())
                else:
                    d = _dist(c.x, c.y, e.x, e.y)
                f = max(0.0, 1.0 - wpn.splash_falloff * d / radius)
                val += self._missile_worth(
                    e, wpn.damage * f * data.damage_multiplier(wpn.warhead, e.armor))
            if best is None or val > best[2]:
                best = (c.x, c.y, val)
        return best

    def _recon_for_missile(self, need: float) -> None:
        """No worthy target in sight: let the com station look at the best
        remembered enemy building (the missile flies once it is visible)."""
        w = self.world
        st = next((b for b in w.buildings_of(self.pid)
                   if b.defn.recon is not None and w.can_recon(b.id)[0]), None)
        best, bests = None, 0.0
        for v in self.known_buildings.values():
            if self.time - v[7] > 400.0 or \
                    self._tile_visible(int(v[1] // TILE), int(v[2] // TILE)):
                continue
            val = MISSILE_WORTH.get(v[0], 500.0) * 1.5
            if val > bests:
                best, bests = v, val
        if best is None or bests < need:
            return
        self._missile_recon = True
        if st is not None and w.cmd_recon(st.id, best[1], best[2]):
            self.recon_t = self.time
            self.recons += 1

    # -- burning fields (faction update) ---------------------------------------
    def _escape_fire(self, combat) -> None:
        """Own infantry and light / medium vehicles standing in a fire step
        out of it, also while they fight (the simulation only moves idle
        units; heavy armour barely burns, fortified units cannot move).
        Their next target is picked from outside the fire."""
        w = self.world
        if not w.fires:
            return
        for u in combat:
            if u.is_air or u.armor == "heavy" or u.immobile or u.moving or \
                    u.order in ABILITY_ORDERS or u.carried_by is not None or \
                    not u.in_fire(w):
                continue
            spot = w.fire_escape(u)
            if spot is not None:
                w.cmd_move([u.id], spot[0], spot[1])
                self.fire_escapes += 1

    # -- smoke (section 118) -----------------------------------------------------
    def _use_smoke(self, combat) -> None:
        """A damaged tank with two or more armed enemies close by lays its smoke
        (one cloud at a time in the same place)."""
        if not self.prof["dodge"]:
            return
        w = self.world
        for u in combat:
            if (u.defn.smoke is None or u.hp > 0.75 * u.max_hp or not w.can_smoke(u)[0]
                    or any(s["pid"] == self.pid and _dist(s["x"], s["y"], u.x, u.y) < s["radius"]
                           for s in w.smokes)):
                continue
            foes = [e for e in w.visible_enemies(self.pid, u.x, u.y, 8 * TILE) if e.weapons]
            if len(foes) >= 2:
                w.cmd_smoke([u.id])

    # -- crushing --------------------------------------------------------------
    def _dodge_crushers(self) -> None:
        """Own infantry in front of a moving enemy heavy vehicle steps aside
        (it would be run over)."""
        if not self.prof["dodge"] or not self._crushers:
            return
        w = self.world
        for cid in self._crushers:
            c = w.get(cid)
            if c is None or not c.alive or not c.moving or not w.is_visible_to(c, self.pid):
                continue
            hx, hy = math.cos(c.angle), math.sin(c.angle)
            for u in w.entities_in_radius(c.x, c.y, DODGE_TILES * TILE):
                if u.owner != self.pid or u.kind != "unit" or not u.is_infantry or \
                        u.immobile or u.order in ("sabotage", "field_repair"):
                    continue
                rx, ry = u.x - c.x, u.y - c.y
                if rx * hx + ry * hy < -0.5 * TILE:
                    continue            # behind it
                side = 1.0 if rx * -hy + ry * hx >= 0.0 else -1.0
                nx = u.x - hy * side * 2 * TILE + hx * TILE * 0.5
                ny = u.y + hx * side * 2 * TILE + hy * TILE * 0.5
                if w.ground_passable(int(nx // TILE), int(ny // TILE)) and \
                        not self._burning_tile(int(nx // TILE), int(ny // TILE)):
                    w.cmd_move([u.id], nx, ny)

    # ==================================================================
    # persistence
    # ==================================================================
    def to_dict(self) -> dict:
        """JSON-safe snapshot of the AI state."""
        v, internal, gauss = self.rng.getstate()
        return {
            "version": AI_SAVE_VERSION,
            "pid": self.pid,
            "difficulty": self.difficulty,
            "rng": [v, list(internal), gauss],
            "clock": self.clock,
            "slot_t": self.slot_t,
            "slot": self.slot,
            "known_buildings": [[int(k)] + list(v) for k, v in self.known_buildings.items()],
            "seen_units": [[int(k)] + list(v) for k, v in self.seen_units.items()],
            "hp_memory": [[int(k), float(v)] for k, v in self.hp_memory.items()],
            "threats": list(self.threats),
            "threat_pos": list(self.threat_pos) if self.threat_pos else None,
            "threat_t": self.threat_t,
            # (section 99: a loaded game forgot these timers and played on differently)
            "mark_t": [[int(i), t] for i, t in sorted(self._mark_t.items())],
            "replan_t": self._replan_t, "hq_quiet_t": self.hq_quiet_t,
            "crushers": [int(i) for i in self._crushers],
            "dry_threat_t": self.dry_threat_t,
            "med_t": self.med_t,
            "enemy_guess": list(self.enemy_guess),
            "focus_pid": self.focus_pid,
            "finish": {             # section 123 (older saves have none)
                "look": [[int(k), v] for k, v in sorted(self.foe_look.items())],
                "beaten": list(self.beaten), "edge": self.edge,
                "prey": self.prey, "prey_t": self.prey_t,
                "judged_t": self.judged_t, "hunt": _copy_job(self.hunt),
                "hunt_rest": {str(k): list(v) for k, v in sorted(self.hunt_rest.items())},
                "wave_for": self.wave_for},
            "search_done": list(self.search_done),
            "own_rigs": [[int(k), int(v)] for k, v in self.own_rigs.items()],
            "field_lost": [[int(k), float(v)] for k, v in self.field_lost.items()],
            "field_losses": [[int(k), int(v)] for k, v in self.field_losses.items()],
            "claim": list(self.claim) if self.claim is not None else None,
            "claim_wish": self.claim_wish,
            "search_spots": [list(sp) for sp in self.search_spots],
            "site_attempts": [[int(k), int(v)] for k, v in self.site_attempts.items()],
            "blacklist": list(self.blacklist),
            "planned": self.planned,
            "planned_essential": self.planned_essential,
            "no_spot": dict(self.no_spot),
            "next_unit": self.next_unit,
            "staging": list(self.staging) if self.staging else None,
            "defending": self.defending,
            "wave": list(self.wave),
            "wave_size0": self.wave_size0,
            "wave_no": self.wave_no,
            "wave_target": list(self.wave_target) if self.wave_target else None,
            "wave_leg": list(self.wave_leg) if self.wave_leg else None,
            "wave_leg_t": self.wave_leg_t,
            "wave_route": [list(t) for t in self.wave_route] if self.wave_route else None,
            "wave_route_i": self.wave_route_i,
            "wave_best": self.wave_best,
            "wave_prog_t": self.wave_prog_t,
            "wave_direct": self.wave_direct,
            # sneaky approaches (section 24; older saves have none)
            "wave_mode": self.wave_mode,
            "wave_wp": list(self.wave_wp) if self.wave_wp is not None else None,
            "wave_wp_i": self.wave_wp_i,
            "wave_wp_t": self.wave_wp_t,
            "wave_side": self.wave_side,
            "wave_replans": self.wave_replans,
            "flank_next": self.flank_next,
            "bad_sectors": [[int(e[0]), float(e[1])] for e in self.bad_sectors],
            "bad_route_cells": [int(c) for c in self.bad_route_cells],
            "bad_route_until": self.bad_route_until,
            "escort": list(self.escort),
            "next_attack_t": self.next_attack_t,
            "scout_id": self.scout_id,
            "retreating": list(self.retreating),
            "attacks_launched": self.attacks_launched,
            "air_seen_t": self.air_seen_t,
            "bomb_t": self.bomb_t,
            "bomb_wait_t": self.bomb_wait_t,
            "salvo_skips": self.salvo_skips,
            "repair_seen": self.repair_seen,
            "repair_lost_t": self.repair_lost_t,
            "heavy_next_t": self.heavy_next_t,
            "ferry": dict(self.ferry) if self.ferry else None,
            "salvos": self.salvos,
            "bomb_runs": self.bomb_runs,
            "repairs": self.repairs,
            "ferries": self.ferries,
            # feature update 3
            "research_t": self.research_t,
            "recon_t": self.recon_t,
            "scanner_t": self.scanner_t,
            "wall_t": self.wall_t,
            "raid_t": self.raid_t,
            "artillery_t": self.artillery_t,
            "sniper_t": self.sniper_t,
            "engineer_t": self.engineer_t,
            "mutant_t": self.mutant_t,
            "mutant_cmd_t": [[int(k), float(v)] for k, v in self.mutant_cmd_t.items()],
            "switched_off": list(self.switched_off),
            "artillery": [[int(k), float(v[0]), float(v[1])] for k, v in self.artillery.items()],
            "picket_id": self.picket_id,
            "outpost": None if self.outpost is None else {
                "jeep": int(self.outpost["jeep"]),
                "snipers": [int(i) for i in self.outpost["snipers"]],
                "state": self.outpost["state"], "spot": list(self.outpost["spot"]),
                "t": float(self.outpost["t"])},
            "outpost_next_t": self.outpost_next_t,
            "aa_train_t": self.aa_train_t,
            "aa_posts": [[int(k), float(v[0]), float(v[1])] for k, v in self.aa_posts.items()],
            "outposts_formed": self.outposts_formed,
            "siege": _copy_job(self.siege),
            "siege_failed": [[int(k), float(v)] for k, v in self.siege_failed.items()],
            "raid": _copy_job(self.raid),
            # faction update
            "burn": _copy_job(self.burn),
            "burn_t": self.burn_t,
            "missile_wait_t": self.missile_wait_t,
            "launcher_empty_t": self.launcher_empty_t,
            # balance pass (older saves have none)
            "emergency_harv": [self.emergency_harv[0], self.emergency_harv[1]],
            "norig_t": self.norig_t,
            "broke_t": self.broke_t,
            "last_on": self.last_on,
            "emergency_t": self.emergency_t,
            "last_stand": {
                "t": self.last_t, "all_in_t": self.all_in_t, "income_t": self.income_t,
                "train_t": self.train_t, "air_t": self.air_t,
                "pad": [[int(k), *v] for k, v in self.pad_tries.items()],
                "earned": list(self.earned),
                "watch": None if self.wave_watch is None else {
                    **self.wave_watch, "low": [[int(k), v] for k, v in
                                               sorted(self.wave_watch["low"].items())],
                    "seen": [list(p) for p in self.wave_watch["seen"]]},
                "mortar": [[k, *v] for k, v in self.mortar_wait.items()]},
            # (one brain sets these, another reads them)
            "missile_save": self.missile_save, "research_save": self.research_save,
            "emergency_need": self.emergency_need, "restart": self.restart,
            "counters": {k: getattr(self, k) for k in COUNTERS},
            # counter-fire (older saves have none)
            "flash_seen": [[int(k)] + list(v) for k, v in self.flash_seen.items()],
            "counter": _copy_job(self.counter),
            # bulldozer tanker-mode flip-flop guard (older saves have none)
            "tanker_t": [[int(k), float(v)] for k, v in self.tanker_t.items()],
            # uranium trips (section 46; older saves have none)
            "uranium_job": None if self.uranium_job is None else list(self.uranium_job),
            "uranium_failed": [[k, float(v)] for k, v in self.uranium_failed.items()],
            # Lakes / Islands airlifts (section 47; older saves have none)
            "lifters": sorted(int(i) for i in self.lifters),
            "airlift": _copy_airlift(self.airlift),
            "beachhead": [int(i) for i in self.beachhead],
            "beach_pt": list(self.beach_pt) if self.beach_pt is not None else None,
            "beach_evac": self.beach_evac,
            "lift_next_t": self.lift_next_t,
            "lift_lost": [list(e) for e in self.lift_lost],
            "route_fail_t": self._route_fail_t,
            "scout_t": self._scout_t,
            "lift_recon_t": self.lift_recon_t,
            # Islands sealifts (section 54; older saves have none)
            "boats": sorted(int(i) for i in self.boats),
            "boat_next_t": self.boat_next_t,
            "sea_fail_t": self.sea_fail_t,
            # warships (section 60; older saves have none)
            "gunships": {"jobs": [[i, *j] for i, j in sorted(self.gs_jobs.items())],
                         "ids": sorted(self.gs_ids), "next_t": self.gs_next_t,
                         "wait_t": self.gs_wait_t, "tried": [list(t) for t in self.gs_tried],
                         "stats": dict(self.gs_stats)},
            "fire_bombers": {"ids": sorted(self.fb_ids), "next_t": self.fb_next_t,
                             "look_t": self.fb_look_t, "wait_t": self.fb_wait_t,
                             "rest_t": self.fb_rest_t, "backs": self.fb_backs,
                             "goals": {str(k): list(v) for k, v in sorted(self.fb_goals.items())},
                             "stats": dict(self.fb_stats)},
            "field_crews": {"plan": [list(p) for p in self.field_plan], "plan_t": self.field_plan_t,
                            "job": None if self.field_job is None else list(self.field_job),
                            "next_t": self.field_next_t},
            "navy": {
                "on": self.navy_on, "why": self.navy_why,
                "pt": list(self.navy_pt) if self.navy_pt is not None else None,
                "check_t": self.navy_check_t,
                "ships": sorted(int(i) for i in self.warships),
                "next_t": self.warship_next_t,
                "fleet": None if self.fleet is None else {
                    "kind": self.fleet["kind"], "tid": self.fleet["tid"],
                    "spot": None if self.fleet["spot"] is None else list(self.fleet["spot"]),
                    "t": self.fleet["t"], "ships": [int(i) for i in self.fleet["ships"]],
                    "pts": [list(q) for q in self.fleet.get("pts", [])],
                    "i": int(self.fleet.get("i", 0)), "wt": self.fleet.get("wt", 0.0)},
                "sweep_next_t": self.sweep_next_t,
                "fleet_next_t": self.fleet_next_t,
                "repair": [int(i) for i in self.fleet_repair],
                "mine_plan": [list(p) for p in self.mine_plan],
                "mine_h": self.mine_h,
                "mine_job": None if self.mine_job is None else list(self.mine_job),
                # section 62 (older saves have none)
                "convoy": [[int(k), int(v)] for k, v in sorted(self.convoy.items())],
                "convoy_alert_t": self.convoy_alert_t,
                "convoy_hp": [[int(k), float(v)] for k, v in sorted(self.convoy_hp.items())],
                "convoy_tick_t": self.convoy_tick_t,
                "convoy_seen": [[int(k), float(v)] for k, v in sorted(self.convoy_seen.items())],
                # section 71 (older saves have none)
                "aux": {"job": _copy_aux_job(self.aux_job), "air_t": self.aux_air_t,
                        "shore_t": self.aux_shore_t, "next_t": self.aux_next_t,
                        "decks": [[int(k), v] for k, v in sorted(self.aux_decks.items())]},
                "counters": dict(self.navy),
            },
            # Mortar Teams (section 77; older saves have none)
            "mortar": {
                "teams": [[int(k), v["mode"], None if v["ref"] is None else list(v["ref"]),
                           None if v["post"] is None else list(v["post"]),
                           float(v["tgt_t"]), float(v["seat_next"])]
                          for k, v in sorted(self.mortar.items())],
                "seat": None if self.mortar_seat is None else dict(self.mortar_seat),
                "jeep": None if self.mortar_jeep is None else {
                    k: (list(v) if isinstance(v, list) else v)
                    for k, v in self.mortar_jeep.items()},
                "jeep_next_t": self.mortar_jeep_next_t,
                "train_t": self.mortar_train_t,
                "stats": dict(self.mortar_stats),
            },
            # sea oil (section 61; older saves have none)
            "seaoil": {
                "fids": [int(i) for i in self.sea_fids],
                "rigs": [[int(k), int(v[0]), int(v[1])] for k, v in sorted(self.sea_rigs.items())],
                "lost": [[int(k), float(v[0]), int(v[1])] for k, v in sorted(self.sea_lost.items())],
                "tankers": sorted(int(i) for i in self.sea_tankers),
                "crane": self.sea_crane,
                "next_t": self.sea_next_t,
                "wet": self.planned_wet,
                "counters": dict(self.sea),
                # section 63 (older saves have none)
                "routes": [[int(k), {"ref": p["ref"], "sig": p["sig"], "t": p["t"],
                                     "rig_r": [list(q) for q in p["rig_r"]],
                                     "ref_r": [list(q) for q in p["ref_r"]],
                                     "risk": p["risk"], "pause": p["pause"],
                                     "block": list(p["block"])}]
                           for k, p in sorted(self.sea_routes.items())],
                "shore": [[int(k)] + list(v) for k, v in sorted(self.shore.items())],
                "shore_hp": [[int(k), float(v[0]), int(v[1])]
                             for k, v in sorted(self.shore_hp.items())],
            },
        }

    @classmethod
    def from_dict(cls, world, d: dict) -> "AIController":
        """Recreate a controller saved with :meth:`to_dict` for ``world``."""
        pid = int(d.get("pid", 1))
        dif = d.get("difficulty")
        if dif is None:         # (the player's own difficulty, section 26)
            try:
                dif = world.players[pid].difficulty
            except (AttributeError, IndexError, TypeError):
                dif = None
        ai = cls(world, pid, dif or "normal")
        rng = d.get("rng")
        if rng:
            try:
                ai.rng.setstate((rng[0], tuple(rng[1]), rng[2]))
            except (TypeError, ValueError):
                pass

        def tup(v):
            return None if v is None else (float(v[0]), float(v[1]))

        ai.clock = float(d.get("clock", 0.0))
        ai.slot_t = float(d.get("slot_t", 0.0))
        ai.slot = int(d.get("slot", 0)) % len(BRAINS)
        ai.known_buildings = {int(r[0]): list(r[1:]) for r in d.get("known_buildings", [])}
        ai.seen_units = {int(r[0]): list(r[1:]) for r in d.get("seen_units", [])}
        ai.hp_memory = {int(k): float(v) for k, v in d.get("hp_memory", [])}
        ai.threats = [int(i) for i in d.get("threats", [])]
        ai.threat_pos = tup(d.get("threat_pos"))
        ai.threat_t = float(d.get("threat_t", -1e9))
        ai._mark_t = {int(i): float(t) for i, t in d.get("mark_t") or []}     # (old saves: none)
        ai._replan_t = float(d.get("replan_t", -1e9))
        ai.hq_quiet_t = float(d.get("hq_quiet_t", -1e9))
        ai._crushers = _ids(d.get("crushers"))
        ai.dry_threat_t = float(d.get("dry_threat_t", ai.threat_t))
        ai.med_t = float(d.get("med_t", 0.0))
        ai.enemy_guess = tup(d.get("enemy_guess")) or ai.enemy_guess
        fp = d.get("focus_pid")
        ai.focus_pid = fp if isinstance(fp, int) and not isinstance(fp, bool) else None
        _load_finish(ai, d.get("finish"))
        ai.search_done = [int(i) for i in d.get("search_done", [])]
        ai.own_rigs = {int(k): int(v) for k, v in d.get("own_rigs", [])}
        ai.field_lost = {int(k): float(v) for k, v in d.get("field_lost", [])}
        ai.field_losses = {int(k): int(v) for k, v in d.get("field_losses", [])}
        c = d.get("claim")
        ai.claim = [int(c[0]), float(c[1])] if c else None
        ai.claim_wish = d.get("claim_wish")
        ai.search_spots = [[float(sp[0]), float(sp[1]), float(sp[2])]
                           for sp in d.get("search_spots", [])]
        ai.site_attempts = {int(k): int(v) for k, v in d.get("site_attempts", [])}
        ai.blacklist = [int(i) for i in d.get("blacklist", [])]
        ai.planned = d.get("planned")
        ai.planned_essential = bool(d.get("planned_essential", False))
        ai.no_spot = {str(k): float(v) for k, v in d.get("no_spot", {}).items()}
        ai.next_unit = d.get("next_unit")
        ai.staging = tup(d.get("staging"))
        ai.defending = bool(d.get("defending", False))
        ai.wave = [int(i) for i in d.get("wave", [])]
        ai.wave_size0 = int(d.get("wave_size0", 0))
        ai.wave_no = int(d.get("wave_no", 0))
        wt = d.get("wave_target")
        ai.wave_target = None if wt is None else [float(wt[0]), float(wt[1]),
                                                  None if wt[2] is None else int(wt[2])]
        ai.wave_leg = tup(d.get("wave_leg"))
        ai.wave_leg_t = float(d.get("wave_leg_t", 0.0))
        route = d.get("wave_route")
        ai.wave_route = [(int(t[0]), int(t[1])) for t in route] if route else None
        ai.wave_route_i = int(d.get("wave_route_i", 0))
        ai._compute_route_rem()
        if ai.wave_route:
            ai.wave_route_i = min(max(0, ai.wave_route_i), len(ai.wave_route) - 1)
        ai.wave_best = float(d.get("wave_best", 1e9))
        ai.wave_prog_t = float(d.get("wave_prog_t", ai.time))
        ai.wave_direct = bool(d.get("wave_direct", False))
        _load_approach(ai, d)
        ai.escort = [int(i) for i in d.get("escort", [])]
        ai.next_attack_t = float(d.get("next_attack_t", ai.next_attack_t))
        sid = d.get("scout_id")
        ai.scout_id = None if sid is None else int(sid)
        ai.retreating = [int(i) for i in d.get("retreating", [])]
        ai.attacks_launched = int(d.get("attacks_launched", 0))
        # content update (older saves have none of these)
        ai.air_seen_t = float(d.get("air_seen_t", -1e9))
        ai.aa_train_t = float(d.get("aa_train_t", -1e9))
        ai.bomb_t = float(d.get("bomb_t", -1e9))
        bw = d.get("bomb_wait_t")
        ai.bomb_wait_t = None if bw is None else float(bw)
        ai.salvo_skips = int(d.get("salvo_skips", 0))
        ai.repair_seen = bool(d.get("repair_seen", False))
        ai.repair_lost_t = float(d.get("repair_lost_t", -1e9))
        ai.heavy_next_t = float(d.get("heavy_next_t", 0.0))
        ai.ferry = _load_ferry(d.get("ferry"))
        ai.salvos = int(d.get("salvos", 0))
        ai.bomb_runs = int(d.get("bomb_runs", 0))
        ai.repairs = int(d.get("repairs", 0))
        ai.ferries = int(d.get("ferries", 0))
        # feature update 3 (older saves have none of these)
        for k in ("research_t", "recon_t", "scanner_t", "wall_t", "raid_t", "artillery_t",
                  "sniper_t", "engineer_t", "mutant_t"):
            setattr(ai, k, float(d.get(k, -1e9)))
        ai.mutant_cmd_t = _load_times(d.get("mutant_cmd_t"))
        ai.switched_off = [int(i) for i in d.get("switched_off", [])]
        try:
            ai.artillery = {int(r[0]): [float(r[1]), float(r[2])]
                            for r in d.get("artillery", [])}
        except (TypeError, ValueError, IndexError):
            ai.artillery = {}
        pk = d.get("picket_id")
        ai.picket_id = None if pk is None else int(pk)
        ai.outpost = _load_outpost(d.get("outpost"))
        try:
            ai.aa_posts = {int(r[0]): [float(r[1]), float(r[2])]
                           for r in d.get("aa_posts", [])}
        except (TypeError, ValueError, IndexError):
            ai.aa_posts = {}
        v = d.get("outpost_next_t")
        ai.outpost_next_t = float(v) if isinstance(v, (int, float)) and \
            not isinstance(v, bool) else 0.0
        v = d.get("outposts_formed")
        ai.outposts_formed = v if isinstance(v, int) and not isinstance(v, bool) else 0
        ai.siege = _load_siege(d.get("siege"))
        ai.siege_failed = {int(k): float(v) for k, v in d.get("siege_failed", [])}
        ai.raid = _load_raid(d.get("raid"))
        # faction update (older saves have none of these)
        ai.burn = _load_burn(d.get("burn"))
        ai.burn_t = float(d.get("burn_t", -1e9))
        mw = d.get("missile_wait_t")
        ai.missile_wait_t = None if mw is None else float(mw)
        le = d.get("launcher_empty_t")
        ai.launcher_empty_t = None if le is None else float(le)
        # balance pass (older saves have none of these)
        try:
            eh = d.get("emergency_harv") or [None, 0.0]
            ai.emergency_harv = (None if eh[0] is None else int(eh[0]), float(eh[1]))
        except (TypeError, ValueError, IndexError):
            ai.emergency_harv = (None, 0.0)
        nr = d.get("norig_t")
        ai.norig_t = float(nr) if _num(nr) else None
        bt = d.get("broke_t")
        ai.broke_t = float(bt) if _num(bt) else None
        ai.last_on = bool(d.get("last_on", False))
        et = d.get("emergency_t")
        ai.emergency_t = float(et) if _num(et) else -1e9
        _load_last_stand(ai, d.get("last_stand"))
        for k in ("missile_save", "research_save"):
            setattr(ai, k, float(d[k]) if _num(d.get(k)) else 0.0)
        en = d.get("emergency_need")
        ai.emergency_need = en if _num(en) else 0
        ai.restart = bool(d.get("restart", False))
        counters = d.get("counters") or {}
        for k in COUNTERS:
            setattr(ai, k, int(counters.get(k, 0)))
        try:
            ai.flash_seen = {int(r[0]): [float(r[1]), float(r[2]), float(r[3])]
                             for r in d.get("flash_seen", [])}
        except (TypeError, ValueError, IndexError):
            ai.flash_seen = {}
        ai.counter = _load_counter(d.get("counter"))
        try:
            ai.tanker_t = {int(r[0]): float(r[1]) for r in d.get("tanker_t", [])}
        except (TypeError, ValueError, IndexError):
            ai.tanker_t = {}
        try:
            uj = d.get("uranium_job")
            ai.uranium_job = None if uj is None else (
                int(uj[0]), None if uj[1] is None else int(uj[1]),
                None if uj[2] is None else int(uj[2]))
        except (TypeError, ValueError, IndexError):
            ai.uranium_job = None
        try:
            ai.uranium_failed = {str(r[0]): float(r[1]) for r in d.get("uranium_failed", [])}
        except (TypeError, ValueError, IndexError):
            ai.uranium_failed = {}
        _load_islands(ai, d)
        _load_navy(ai, d.get("navy"))
        fc = d.get("field_crews")
        if isinstance(fc, dict):                # (section 132; older saves have none)
            ai.field_plan = [[float(p[0]), float(p[1])] for p in fc.get("plan", [])]
            ai.field_plan_t = float(fc.get("plan_t", -1e9))
            fj = fc.get("job")
            ai.field_job = [int(fj[0]), int(fj[1]), float(fj[2])] if fj else None
            ai.field_next_t = float(fc.get("next_t", 0.0))
        _load_gunships(ai, d.get("gunships"))
        _load_fire_bombers(ai, d.get("fire_bombers"))
        _load_seaoil(ai, d.get("seaoil"))
        _load_mortar(ai, d.get("mortar"))
        return ai


def _load_times(v) -> Dict[int, float]:
    """Saved ``[[uid, time], ...]``; missing or broken: empty."""
    try:
        return {int(r[0]): float(r[1]) for r in v or []}
    except (TypeError, ValueError, IndexError):
        return {}


def _load_finish(ai: "AIController", d) -> None:
    """Finishing off a beaten enemy (section 123); older or broken saves load the defaults."""
    if not isinstance(d, dict):
        return
    try:
        ai.foe_look = {int(r[0]): float(r[1]) for r in d["look"]}
        ai.beaten, ai.edge = [int(o) for o in d["beaten"]], bool(d["edge"])
        ai.prey = None if d["prey"] is None else int(d["prey"])
        ai.prey_t, ai.judged_t = float(d["prey_t"]), float(d["judged_t"])
        ai.hunt_rest = {int(k): [float(v[0]), int(v[1])] for k, v in d["hunt_rest"].items()}
        ai.wave_for = None if d["wave_for"] is None else int(d["wave_for"])
        h = d["hunt"]
        ai.hunt = None if h is None else {
            "foe": int(h["foe"]), "units": [int(i) for i in h["units"]],
            "x": None if h["x"] is None else float(h["x"]),
            "y": None if h["y"] is None else float(h["y"]),
            "t": float(h["t"]), "i": int(h.get("i", -1)), "seen": [int(i) for i in h["seen"]],
            "met": bool(h["met"])}
    except (KeyError, IndexError, TypeError, ValueError):
        ai.foe_look, ai.beaten, ai.edge, ai.prey, ai.hunt = {}, [], False, None, None
        ai.hunt_rest, ai.wave_for = {}, None


def _load_last_stand(ai: "AIController", d) -> None:
    """The last stand (section 109); older or broken saves load the defaults."""
    if not isinstance(d, dict):
        return
    for k, name in (("t", "last_t"), ("all_in_t", "all_in_t"), ("income_t", "income_t")):
        setattr(ai, name, float(d[k]) if _num(d.get(k)) else None)
    for k in ("train_t", "air_t"):
        setattr(ai, k, float(d[k]) if _num(d.get(k)) else -1e9)
    try:
        ai.pad_tries = {int(r[0]): [int(r[1]), float(r[2])] for r in d.get("pad", [])}
    except (IndexError, TypeError, ValueError):
        ai.pad_tries = {}
    try:
        ai.earned = [float(d["earned"][0]), float(d["earned"][1])]
        ai.mortar_wait = {r[0]: [float(v) for v in r[1:4]] for r in d["mortar"]}
        o = d["watch"]
        ai.wave_watch = None if o is None else {
            "no": int(o["no"]), "t": float(o["t"]), "hit": float(o["hit"]),
            "n": int(o["n"]), "kills": int(o["kills"]),
            "low": {int(r[0]): float(r[1]) for r in o["low"]},
            "seen": [[float(p[0]), float(p[1])] for p in o["seen"]]}
    except (KeyError, IndexError, TypeError, ValueError):
        ai.earned, ai.mortar_wait, ai.wave_watch = [0.0, -1e9], {}, None


def _load_mortar(ai: "AIController", m) -> None:
    """Mortar Team state (section 77); older or broken saves load the defaults."""
    if not isinstance(m, dict):
        return

    def pt(v):
        return v is None or (isinstance(v, (list, tuple)) and len(v) == 2
                             and _num(v[0]) and _num(v[1]))

    def iid(v):
        return isinstance(v, int) and not isinstance(v, bool)

    ai.mortar = {}
    for r in m.get("teams", []) if isinstance(m.get("teams"), list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 6 and iid(r[0]) and r[1] in ("", "def", "atk") \
                and pt(r[2]) and pt(r[3]) and _num(r[4]) and _num(r[5]):
            ai.mortar[int(r[0])] = {
                "mode": r[1], "ref": None if r[2] is None else [float(r[2][0]), float(r[2][1])],
                "post": None if r[3] is None else [float(r[3][0]), float(r[3][1])],
                "tgt_t": float(r[4]), "seat_next": float(r[5])}
    s = m.get("seat")
    ai.mortar_seat = {"team": int(s["team"]), "unit": int(s["unit"]), "t": float(s["t"])} \
        if isinstance(s, dict) and iid(s.get("team")) and iid(s.get("unit")) \
        and _num(s.get("t")) else None
    j = m.get("jeep")
    ai.mortar_jeep = None
    if isinstance(j, dict) and iid(j.get("jeep")) and iid(j.get("team")) and \
            j.get("state") in ("board", "post", "back", "repair", "unload") and \
            _num(j.get("t")) and _num(j.get("st", 0.0)) and pt(j.get("spot")) and pt(j.get("ref")):
        ai.mortar_jeep = {
            "jeep": int(j["jeep"]), "team": int(j["team"]), "state": j["state"],
            "t": float(j["t"]), "st": float(j.get("st", 0.0)),
            "spot": None if j.get("spot") is None else [float(j["spot"][0]), float(j["spot"][1])],
            "ref": None if j.get("ref") is None else [float(j["ref"][0]), float(j["ref"][1])]}
    v = m.get("jeep_next_t")
    ai.mortar_jeep_next_t = float(v) if _num(v) else 0.0
    v = m.get("train_t")
    ai.mortar_train_t = float(v) if _num(v) else -1e9
    st = m.get("stats")
    if isinstance(st, dict):
        for k in MORTAR_STATS:
            v = st.get(k)
            ai.mortar_stats[k] = v if iid(v) else 0


def _load_ferry(f) -> Optional[dict]:
    """Validated ferry job from save data (None if missing or malformed)."""
    if not isinstance(f, dict):
        return None
    try:
        return {"heli": int(f["heli"]), "unit": int(f["unit"]),
                "dest": [float(f["dest"][0]), float(f["dest"][1])],
                "state": f.get("state") if f.get("state") in ("land", "carry") else "pickup",
                "t": float(f.get("t", 0.0))}
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _ids(v) -> List[int]:
    """A list of entity ids from save data (anything else: empty)."""
    if not isinstance(v, list):
        return []
    return [int(i) for i in v if isinstance(i, int) and not isinstance(i, bool)]


def _copy_airlift(a: Optional[dict]) -> Optional[dict]:
    """JSON-safe copy of the airlift job."""
    if a is None:
        return None
    return {k: (list(v) if isinstance(v, list) else v) for k, v in a.items()}


def _load_airlift(a) -> Optional[dict]:
    """Validated airlift job from save data (None if missing or malformed)."""
    if not isinstance(a, dict):
        return None

    def opt(v):
        return None if v is None else float(v)

    try:
        lz = [float(a["lz"][0]), float(a["lz"][1])]
        pz = [float(a["pz"][0]), float(a["pz"][1])]
        t = float(a["t"])
        tid = a.get("tid")
        out = {"tid": None if tid is None else int(tid), "lz": lz, "pz": pz,
               "state": a.get("state") if a.get("state") in LIFT_STATES else "lift",
               "t": t, "prog_t": float(a.get("prog_t", t)),
               "first_drop_t": opt(a.get("first_drop_t")), "last_t": float(a.get("last_t", t)),
               "n_there": int(a.get("n_there", 0)), "sent": _ids(a.get("sent", [])),
               "esc_t": opt(a.get("esc_t")), "lz_t": float(a.get("lz_t", t))}
        if a.get("sea"):
            # a sealift (section 54): the landing berth, the pier berth, failed unloads
            out.update({"sea": True, "bz": [float(a["bz"][0]), float(a["bz"][1])],
                        "pb": [float(a["pb"][0]), float(a["pb"][1])],
                        "tries": int(a.get("tries", 0))})
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    extra = out["bz"] + out["pb"] if out.get("sea") else []
    if not all(_num(v) for v in lz + pz + extra + [out["t"], out["prog_t"], out["last_t"]]):
        return None
    return out


def _load_islands(ai: "AIController", d: dict) -> None:
    """Airlift state (section 47) from save data; older or broken saves load
    the defaults (no lifters, no airlift, no beachhead)."""
    ai.lifters = set(_ids(d.get("lifters")))
    ai.airlift = _load_airlift(d.get("airlift"))
    ai.beachhead = _ids(d.get("beachhead"))
    bp = d.get("beach_pt")
    ai.beach_pt = [float(bp[0]), float(bp[1])] if isinstance(bp, (list, tuple)) and \
        len(bp) == 2 and _num(bp[0]) and _num(bp[1]) else None
    ai.beach_evac = bool(d.get("beach_evac", False))
    for k, attr in (("lift_next_t", "lift_next_t"), ("route_fail_t", "_route_fail_t"),
                    ("scout_t", "_scout_t"), ("lift_recon_t", "lift_recon_t")):
        v = d.get(k)
        setattr(ai, attr, float(v) if _num(v) else (0.0 if k == "lift_next_t" else -1e9))
    lost = []
    raw = d.get("lift_lost")
    for e in raw if isinstance(raw, list) else []:
        if isinstance(e, (list, tuple)) and len(e) == 3 and all(_num(x) for x in e):
            lost.append([float(e[0]), float(e[1]), float(e[2])])
    ai.lift_lost = lost[-8:]
    # sealifts (section 54): landing craft, their replacement time, the failed-search pause
    ai.boats = set(_ids(d.get("boats")))
    v = d.get("boat_next_t")
    ai.boat_next_t = float(v) if _num(v) else 0.0
    v = d.get("sea_fail_t")
    ai.sea_fail_t = float(v) if _num(v) else -1e9


def _load_gunships(ai: "AIController", n) -> None:
    """Gunship state (section 84); older or broken saves load the defaults."""
    if not isinstance(n, dict):
        return

    def rows(key, size):
        raw = n.get(key)
        return [r for r in (raw if isinstance(raw, list) else [])
                if isinstance(r, (list, tuple)) and len(r) == size and all(_num(v) for v in r)]

    ai.gs_jobs = {int(r[0]): [int(r[1]), float(r[2]), float(r[3]), float(r[4])]
                  for r in rows("jobs", 5)}
    ai.gs_tried = [[float(v) for v in r] for r in rows("tried", 3)]
    raw = n.get("ids")
    ai.gs_ids = {int(v) for v in raw if _num(v)} if isinstance(raw, list) else set()
    ai.gs_next_t = float(n["next_t"]) if _num(n.get("next_t")) else 0.0
    ai.gs_wait_t = float(n["wait_t"]) if _num(n.get("wait_t")) else None
    st = n.get("stats")
    if isinstance(st, dict):
        for k in GUNSHIP_STATS:
            if _num(st.get(k)):
                ai.gs_stats[k] = st[k]


def _load_fire_bombers(ai: "AIController", n) -> None:
    """Fire Bomber state (section 89); older or broken saves load the defaults."""
    if not isinstance(n, dict):
        return
    raw = n.get("ids")
    ai.fb_ids = {int(v) for v in raw if _num(v)} if isinstance(raw, list) else set()
    ai.fb_next_t = float(n["next_t"]) if _num(n.get("next_t")) else 0.0
    ai.fb_look_t = float(n["look_t"]) if _num(n.get("look_t")) else 0.0
    ai.fb_wait_t = float(n["wait_t"]) if _num(n.get("wait_t")) else None
    ai.fb_rest_t = float(n["rest_t"]) if _num(n.get("rest_t")) else 0.0
    ai.fb_backs = int(n["backs"]) if _num(n.get("backs")) else 0
    raw = n.get("goals")
    if isinstance(raw, dict):
        ai.fb_goals = {int(k): [float(x) for x in v] for k, v in raw.items()
                       if str(k).isdigit() and isinstance(v, (list, tuple)) and len(v) == 3
                       and all(_num(x) for x in v)}
    st = n.get("stats")
    if isinstance(st, dict):
        for k in BOMBER_STATS:
            if _num(st.get(k)):
                ai.fb_stats[k] = int(st[k])


def _load_navy(ai: "AIController", n) -> None:
    """Warship / fleet state (section 60) from save data; older or broken
    saves load the defaults (no navy wanted yet, no fleet job)."""
    if not isinstance(n, dict):
        return
    ai.navy_on = bool(n.get("on", False))
    why = n.get("why")
    ai.navy_why = why if isinstance(why, str) else ""
    pt = n.get("pt")
    ai.navy_pt = [float(pt[0]), float(pt[1])] if isinstance(pt, (list, tuple)) and \
        len(pt) == 2 and _num(pt[0]) and _num(pt[1]) else None
    if ai.navy_on and ai.navy_pt is None:
        ai.navy_on = False
    v = n.get("check_t")
    ai.navy_check_t = float(v) if _num(v) else -1e9
    ai.warships = set(_ids(n.get("ships")))
    v = n.get("next_t")
    ai.warship_next_t = float(v) if _num(v) else 0.0
    v = n.get("fleet_next_t")
    ai.fleet_next_t = float(v) if _num(v) else 0.0
    ai.fleet_repair = _ids(n.get("repair"))
    f = n.get("fleet")
    ai.fleet = None
    v = n.get("sweep_next_t")
    ai.sweep_next_t = float(v) if _num(v) else 0.0
    if isinstance(f, dict) and f.get("kind") == "sweep" and _num(f.get("t")):
        pts = [[float(q[0]), float(q[1])] for q in f.get("pts") or []
               if isinstance(q, (list, tuple)) and len(q) == 2 and _num(q[0]) and _num(q[1])]
        i = f.get("i")
        if pts and isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(pts):
            wt = f.get("wt")
            ai.fleet = {"kind": "sweep", "tid": None, "spot": list(pts[i]),
                        "t": float(f["t"]), "ships": _ids(f.get("ships")), "pts": pts,
                        "i": i, "wt": float(wt) if _num(wt) else float(f["t"])}
    elif isinstance(f, dict) and f.get("kind") in ("raid", "escort") and _num(f.get("t")):
        tid = f.get("tid")
        spot = f.get("spot")
        ok_tid = tid is None or (isinstance(tid, int) and not isinstance(tid, bool))
        ok_spot = spot is None or (isinstance(spot, (list, tuple)) and len(spot) == 2
                                   and _num(spot[0]) and _num(spot[1]))
        if ok_tid and ok_spot and (f["kind"] == "escort" or (tid is not None and spot)):
            ai.fleet = {"kind": f["kind"], "tid": tid,
                        "spot": None if spot is None else [float(spot[0]), float(spot[1])],
                        "t": float(f["t"]), "ships": _ids(f.get("ships"))}
    plan = []
    raw = n.get("mine_plan")
    for p in raw if isinstance(raw, list) else []:
        if isinstance(p, (list, tuple)) and len(p) == 2 and _num(p[0]) and _num(p[1]):
            plan.append([float(p[0]), float(p[1])])
    ai.mine_plan = plan
    mh = n.get("mine_h")
    ai.mine_h = mh if isinstance(mh, int) and not isinstance(mh, bool) else None
    mj = n.get("mine_job")
    ai.mine_job = None
    if isinstance(mj, (list, tuple)) and len(mj) == 3 and isinstance(mj[0], int) and \
            isinstance(mj[1], int) and 0 <= mj[1] < len(plan) and _num(mj[2]):
        ai.mine_job = [int(mj[0]), int(mj[1]), float(mj[2])]

    def ints(v):
        return isinstance(v, int) and not isinstance(v, bool)

    ai.convoy = {}
    raw = n.get("convoy")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 2 and ints(r[0]) and ints(r[1]):
            ai.convoy[int(r[0])] = int(r[1])
    v = n.get("convoy_alert_t")
    ai.convoy_alert_t = float(v) if _num(v) else -1e9
    ai.convoy_hp = {}
    raw = n.get("convoy_hp")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 2 and ints(r[0]) and _num(r[1]):
            ai.convoy_hp[int(r[0])] = float(r[1])
    v = n.get("convoy_tick_t")
    ai.convoy_tick_t = float(v) if _num(v) else -1.0
    ai.convoy_seen = {}
    raw = n.get("convoy_seen")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 2 and _num(r[0]) and _num(r[1]):
            ai.convoy_seen[int(r[0])] = float(r[1])
    _load_aux(ai, n.get("aux"))
    c = n.get("counters")
    if isinstance(c, dict):
        for k in NAVY_COUNTERS:
            if _num(c.get(k)):
                ai.navy[k] = c[k]


def _load_seaoil(ai: "AIController", n) -> None:
    """Sea oil state (section 61) from save data; older or broken saves load
    the defaults (no sea oil plan, no tankers adopted yet)."""
    if not isinstance(n, dict):
        return

    def ints(v):
        return isinstance(v, int) and not isinstance(v, bool)

    raw = n.get("fids")
    ai.sea_fids = [int(i) for i in raw if ints(i)] if isinstance(raw, list) else []
    ai.sea_rigs = {}
    raw = n.get("rigs")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 3 and all(ints(v) for v in r):
            ai.sea_rigs[int(r[0])] = [int(r[1]), 1 if r[2] else 0]
    ai.sea_lost = {}
    raw = n.get("lost")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 3 and ints(r[0]) and _num(r[1]) \
                and ints(r[2]):
            ai.sea_lost[int(r[0])] = [float(r[1]), int(r[2])]
    ai.sea_tankers = set(_ids(n.get("tankers")))
    cr = n.get("crane")
    ai.sea_crane = int(cr) if ints(cr) else None
    v = n.get("next_t")
    ai.sea_next_t = float(v) if _num(v) else 0.0
    ai.planned_wet = n.get("wet") is True
    c = n.get("counters")
    if isinstance(c, dict):
        for k in SEA_COUNTERS:
            if _num(c.get(k)):
                ai.sea[k] = c[k]
    _load_shore(ai, n)


def _load_shore(ai: "AIController", n: dict) -> None:
    """Route plans and remembered shore guns (section 63); older or broken
    entries are left out (a rig is planned again, a gun forgotten)."""

    def ints(v):
        return isinstance(v, int) and not isinstance(v, bool)

    def pts(v):
        if not isinstance(v, list) or not all(
                isinstance(q, (list, tuple)) and len(q) == 2 and _num(q[0]) and _num(q[1])
                for q in v):
            return None
        return [(float(q[0]), float(q[1])) for q in v]

    ai.sea_routes = {}
    raw = n.get("routes")
    for r in raw if isinstance(raw, list) else []:
        if not (isinstance(r, list) and len(r) == 2 and ints(r[0]) and isinstance(r[1], dict)):
            continue
        p = r[1]
        rig_r, ref_r = pts(p.get("rig_r")), pts(p.get("ref_r"))
        blk = p.get("block")
        if not (ints(p.get("ref")) and ints(p.get("sig")) and _num(p.get("t"))
                and rig_r is not None and ref_r is not None and _num(p.get("risk"))
                and isinstance(p.get("pause"), bool) and isinstance(blk, list)
                and all(ints(i) for i in blk)):
            continue
        ai.sea_routes[int(r[0])] = {"ref": int(p["ref"]), "sig": int(p["sig"]),
                                    "t": float(p["t"]), "rig_r": rig_r, "ref_r": ref_r,
                                    "risk": float(p["risk"]), "pause": p["pause"],
                                    "block": [int(i) for i in blk]}
    ai.shore = {}
    raw = n.get("shore")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, list) and len(r) == 7 and ints(r[0]) and all(_num(v) for v in r[1:]):
            ai.shore[int(r[0])] = [float(v) for v in r[1:]]
    ai.shore_hp = {}
    raw = n.get("shore_hp")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, list) and len(r) == 3 and ints(r[0]) and _num(r[1]) and ints(r[2]):
            ai.shore_hp[int(r[0])] = [float(r[1]), int(r[2])]


def _num(v) -> bool:
    """A finite real number (bools, inf and NaN are not)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _load_approach(ai: "AIController", d: dict) -> None:
    """Sneaky-approach state (section 24) from save data; older or broken
    saves load the defaults."""
    mode = d.get("wave_mode", "direct")
    ai.wave_mode = mode if mode in WAVE_MODES else "direct"
    wp = d.get("wave_wp")
    ai.wave_wp = [float(wp[0]), float(wp[1])] if isinstance(wp, (list, tuple)) and \
        len(wp) == 2 and _num(wp[0]) and _num(wp[1]) else None
    wpi = d.get("wave_wp_i", -1)
    ai.wave_wp_i = int(wpi) if _num(wpi) else -1
    if ai.wave_wp is None:
        ai.wave_wp_i = -1
    elif ai.wave_wp_i != -1 and (not ai.wave_route or     # (-1: its route is not planned yet)
                                 not 0 <= ai.wave_wp_i <= len(ai.wave_route) - 1):
        ai.wave_wp_i = -1
        ai.wave_wp = None
    for k, default, cast in (("wave_wp_t", 0.0, float), ("wave_replans", 0, int),
                             ("bad_route_until", 0.0, float)):
        v = d.get(k, default)
        setattr(ai, k, cast(v) if _num(v) else default)
    side = d.get("wave_side", -1)
    ai.wave_side = int(side) if _num(side) and int(side) == side and -1 <= side <= 7 else -1
    ai.flank_next = bool(d.get("flank_next", False))
    bad = []
    raw = d.get("bad_sectors")
    for e in raw if isinstance(raw, list) else []:
        if isinstance(e, (list, tuple)) and len(e) == 2 and _num(e[0]) and \
                int(e[0]) == e[0] and 0 <= e[0] <= 7 and _num(e[1]):
            bad.append([int(e[0]), float(e[1])])
    ai.bad_sectors = bad[-MAX_BAD_SECTORS:]
    raw = d.get("bad_route_cells")
    ai.bad_route_cells = [c for c in (raw if isinstance(raw, list) else [])
                          if isinstance(c, int) and not isinstance(c, bool)][:MAX_BAD_CELLS]


#: statistics counters of feature update 3 (saved under "counters")
COUNTERS = ("building_repairs", "researches", "sabotages", "marks", "recons", "sieges",
            "scanner_drops", "sold", "walls", "field_repairs",
            # faction update
            "missiles_bought", "missiles", "burn_raids", "rig_attacks", "fire_escapes",
            # artillery / transport update
            "rams", "walls_seen", "counter_hunts",
            # main building overhaul (section 23)
            "detections", "hq_garrisons", "dozer_hides", "reservoirs",
            "tanker_modes", "tanker_trips",
            "mutant_raids", "mutant_knives", "mutant_charges", "mutant_blasts",
            "ruin_garrisons",
            # sneaky approaches (section 24)
            "avoid_waves", "flank_waves", "rear_waves", "route_detours",
            "approach_switches", "failed_approaches", "flank_degrades",
            # bridges (section 32)
            "bridge_rebuilds",
            # finishing off a beaten enemy (section 123)
            "hunts",
            # old-world landmarks (section 46)
            "landmark_garrisons", "uranium_trips", "uranium_loads", "rad_escapes",
            "loot_grabs", "uranium_aborts",
            # Lakes / Islands airlifts (section 47)
            "lift_trips", "lift_losses", "lift_stalls", "airlifts", "lift_recons",
            "lift_evacs", "lift_commandos",
            # Islands sealifts (section 54)
            "sealifts", "sea_trips", "sea_stalls", "boat_losses", "harbors")


#: statistics of the Mortar Team code (section 77; saved under "mortar")
MORTAR_STATS = ("trains", "posts", "fortifies", "leaves", "seats", "seat_fails", "jeeps",
                "jeep_retreats", "jeep_repairs", "reverts", "jeep_fails")

#: statistics of the AI's navy (section 60; saved under "navy")
NAVY_COUNTERS = ("warships_built", "warship_losses", "raids", "sweeps", "escorts",
                 "attack_orders",
                 # section 93: last time armed enemy ships were at an own harbor
                 "foe_t",
                 "repairs", "mines_laid", "first_ship_t", "first_fire_t",
                 # section 62: tanker escorts (assignments, escort seconds,
                 # engage orders, alerts, escorted tankers lost, first escort)
                 "convoys", "convoy_s", "convoy_fights", "convoy_alerts",
                 "convoy_losses", "convoy_t",
                 # section 71: corvette modules (vehicles boarded, unloaded,
                 # jobs given up, ships lost with a vehicle aboard, vehicles
                 # trained for a deck, back to Mining, first boarding)
                 "aux_equips", "aux_unloads", "aux_fails", "aux_losses", "aux_trains",
                 "aux_resets", "aux_t")
#: section 61 counters (statistics / tests; ``*_t``: first time, -1 = not yet)
SEA_COUNTERS = ("plan_t", "naval_refs", "tankers", "tanker_t", "tankers_ordered",
                "tanker_losses", "rigs_ordered", "rigs_built", "rig_t", "rig_losses",
                "mode_switches", "hauls", "haul_t",
                # section 63: route plans, plans that leave the plain way, own
                # tankers hit from the shore, hauling paused (rig plans)
                "route_plans", "route_detours", "route_hits", "route_pauses")


def _copy_aux_job(j: Optional[dict]) -> Optional[dict]:
    """JSON-safe copy of the corvette module job (section 71)."""
    if j is None:
        return None
    out = dict(j)
    for k in ("berth", "shore"):
        out[k] = None if j[k] is None else list(j[k])
    return out


def _load_aux(ai: "AIController", a) -> None:
    """Corvette module state (section 71); older or broken saves load the
    defaults (no job, no threat noted)."""
    if not isinstance(a, dict):
        return
    for key, attr, dflt in (("air_t", "aux_air_t", -1e9), ("shore_t", "aux_shore_t", -1e9),
                            ("next_t", "aux_next_t", 0.0)):
        v = a.get(key)
        setattr(ai, attr, float(v) if _num(v) else dflt)
    ai.aux_decks = {}
    raw = a.get("decks")
    for r in raw if isinstance(raw, list) else []:
        if isinstance(r, (list, tuple)) and len(r) == 2 and isinstance(r[0], int) and \
                not isinstance(r[0], bool) and r[1] in data.DECK_WEAPONS:
            ai.aux_decks[int(r[0])] = r[1]
    ai.aux_job = None
    j = a.get("job")
    if not isinstance(j, dict):
        return

    def pt(v):
        return v is None or (isinstance(v, (list, tuple)) and len(v) == 2
                             and _num(v[0]) and _num(v[1]))

    def iid(v):
        return isinstance(v, int) and not isinstance(v, bool)

    if (iid(j.get("ship")) and (j.get("kind") == "" or j.get("kind") in data.DECK_WEAPONS)
            and (j.get("veh") is None or iid(j.get("veh")))
            and j.get("state") in ("dock", "berth", "board", "unload") and _num(j.get("t"))
            and pt(j.get("berth")) and pt(j.get("shore"))):
        ai.aux_job = {
            "ship": int(j["ship"]), "kind": j["kind"], "veh": j["veh"], "state": j["state"],
            "t": float(j["t"]),
            "berth": None if j["berth"] is None else [float(j["berth"][0]), float(j["berth"][1])],
            "shore": None if j["shore"] is None else [float(j["shore"][0]), float(j["shore"][1])],
            "need": 1 if j.get("need") else 0, "trained": 1 if j.get("trained") else 0,
            "unl": 1 if j.get("unl") else 0}


def _copy_job(job: Optional[dict]) -> Optional[dict]:
    """JSON-safe copy of a siege / raid job (lists copied)."""
    if job is None:
        return None
    return {k: (list(v) if isinstance(v, list) else v) for k, v in job.items()}


def _load_outpost(g) -> Optional[dict]:
    """Validated copy of a saved Recon Outpost job (section 69), else None."""
    if not isinstance(g, dict):
        return None
    try:
        jeep = g["jeep"]
        spot = g["spot"]
        if isinstance(jeep, bool) or not isinstance(jeep, int) or \
                g.get("state") not in ("board", "move", "post", "back"):
            return None
        return {"jeep": jeep,
                "snipers": [int(i) for i in g.get("snipers", [])
                            if isinstance(i, int) and not isinstance(i, bool)],
                "state": g["state"], "spot": [float(spot[0]), float(spot[1])],
                "t": float(g["t"])}
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _load_siege(g) -> Optional[dict]:
    """Validated siege job from save data (None if missing or malformed)."""
    if not isinstance(g, dict):
        return None
    try:
        out = {"target": int(g["target"]), "x": float(g["x"]), "y": float(g["y"]),
               "spot": [float(g["spot"][0]), float(g["spot"][1])],
               "sspot": [float(g["sspot"][0]), float(g["sspot"][1])],
               "trucks": [int(i) for i in g["trucks"]],
               "snipers": [int(i) for i in g["snipers"]],
               "t": float(g.get("t", 0.0))}
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if "kind" in g:
        # faction update: "lob" (catapult trucks); older saves: sniper marks
        out["kind"] = "lob" if g["kind"] == "lob" else "mark"
    return out


def _load_raid(r) -> Optional[dict]:
    """Validated sabotage raid from save data (None if missing or malformed)."""
    if not isinstance(r, dict):
        return None
    try:
        return {"eng": int(r["eng"]), "escort": [int(i) for i in r["escort"]],
                "target": int(r["target"]), "t": float(r.get("t", 0.0))}
    except (KeyError, TypeError, ValueError):
        return None


def _load_counter(r) -> Optional[dict]:
    """Validated counter-fire hunt from save data (None if missing or malformed)."""
    if not isinstance(r, dict):
        return None
    try:
        return {"src": int(r["src"]), "x": float(r["x"]), "y": float(r["y"]),
                "units": [int(i) for i in r["units"]], "t": float(r.get("t", 0.0))}
    except (KeyError, TypeError, ValueError):
        return None


def _load_burn(r) -> Optional[dict]:
    """Validated flamethrower burn raid from save data (None if missing or malformed)."""
    if not isinstance(r, dict):
        return None
    try:
        return {"units": [int(i) for i in r["units"]], "escort": [int(i) for i in r["escort"]],
                "target": int(r["target"]), "t": float(r.get("t", 0.0))}
    except (KeyError, TypeError, ValueError):
        return None
