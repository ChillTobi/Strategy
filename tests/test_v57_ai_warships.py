"""The computer player builds and uses warships (ARCHITECTURE.md section 60).

Coalition AIs train Corvettes, Raiders AIs U-Boats at their harbor - on
Islands maps always, elsewhere only once a navy is useful (enemy ships on the
home water, or that water reaches the enemy base).  A small fleet controller
guards the harbor, escorts sealifts, raids targets it can reach from the water,
sails home to be repaired and (Coalition) lays sea mines.

Most tests use the hand-made arenas of ``test_v35_water_ai``: the island arena
(a water band between the lands; player 1 = Rust Raiders on the left, player 0
= Coalition on the right) and a lake version of it (the band does not reach the
map's top and bottom rows, so the land is connected).  The last test plays one
whole Islands game headless, Coalition AI against Raiders AI.
"""
import json
import time as _time

import pytest

from wasteland import data
from wasteland.ai import (AIController, FLEET_MIN_TILES, FLEET_READY_HP, FLEET_REPAIR_HP,
                          MINE_HARBOR_KEEP, NAVY_REACH_TILES, PROFILES)
from wasteland.entities import point_rect_dist
from wasteland.mapgen import DIRT, WATER, GameMap
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

from test_v35_water_ai import BAND, T, arena, connected_arena, know, paint, run

COAL_HARBOR = (BAND + 19, 28)       # pid 0 (Coalition, right land): columns 41..43
RAID_HARBOR = (BAND - 1, 28)        # pid 1 (Raiders, left land): columns 21..23
LAKE_ROWS = (12, 52)                # the lake arena's water rows


def lake(m):
    """The island arena's band, but only over ``LAKE_ROWS``: one land."""
    paint(m, BAND, BAND + 20, "normal")
    W = m.width
    for y in range(m.height):
        if LAKE_ROWS[0] <= y < LAKE_ROWS[1]:
            continue
        for x in range(BAND, BAND + 20):
            m.tiles[y * W + x] = DIRT
    return m


def lake_arena(difficulty="normal", pid=0, shared=False):
    """A connected map with a lake between the bases; the AI is ``pid``.  Without
    ``shared`` the section 84 rule (water near an enemy start) is off."""
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    lake(w.map)
    w.water = "normal"
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    raiders = w.spawn_building(1, "main_building", 6, 40)
    coal = w.spawn_building(0, "main_building", 52, 8)
    for p in w.players:
        p.oil = 20000.0
    ai = AIController(w, pid, difficulty)
    ai.strict = True
    if not shared:
        ai.prof = dict(ai.prof, navy_shared=0.0)
    return w, ai, coal, raiders


def coalition_arena(difficulty="normal", n_ships=2, fog=False):
    """The island arena with the Coalition (player 0) as the AI: a finished
    harbor on its shore and ``n_ships`` corvettes; the Raiders' base is known."""
    w, raider_ai, raiders_hq, hq = arena(difficulty=difficulty, fog=fog)
    w.players[0].oil = 20000.0
    ai = AIController(w, 0, difficulty)
    ai.strict = True
    w.spawn_building(0, "vehicle_factory", 50, 20)
    w.spawn_building(0, "power_plant", 55, 30)
    w.spawn_building(0, "power_plant", 58, 30)
    harbor = w.spawn_building(0, "harbor", *COAL_HARBOR)
    ships = [w.spawn_unit(0, "corvette", harbor.x - (2 + i) * TILE, harbor.y + 3 * TILE)
             for i in range(n_ships)]
    know(ai, raiders_hq)
    return w, ai, harbor, ships, raiders_hq


def unlock(w, pid, uid):
    w.players[pid].upgrades.append(uid)
    for e in w.entities.values():
        if e.owner == pid:
            w.apply_upgrades(e)


# ---------------------------------------------------------------------------
# profiles, when a navy is useful
# ---------------------------------------------------------------------------
def test_profiles_keep_warships_by_difficulty():
    n = [PROFILES[d]["warships"] for d in ("easy", "normal", "hard")]
    assert n[0] <= 1 and n[1] == 3 and 4 <= n[2] <= 5      # (section 69: one more each)
    after = [PROFILES[d]["navy_after"] for d in ("easy", "normal", "hard")]
    assert after[0] > after[1] > after[2] > 0
    assert [PROFILES[d]["navy_reach"] for d in ("easy", "normal", "hard")] == [False, True, True]
    assert PROFILES["easy"]["sea_mines"] == 0 < PROFILES["normal"]["sea_mines"]


def test_no_navy_on_a_map_without_useful_water():
    # no water at all: nothing to look at, nothing changes
    w, ai = connected_arena()
    foe = [b for b in w.buildings_of(0)][0]
    know(ai, foe)
    w.spawn_building(1, "vehicle_factory", 12, 34)
    w.players[1].oil = 50000.0
    run(w, ai, 30)
    assert not ai.navy_on and ai._home_waters() == {}
    assert not ai._navy_wanted() and ai._navy_goal() == {}
    w.time = 5000.0
    ai.no_spot = {r: ai.time for r in data.BUILDING_ROLES if r != "harbor"}
    assert ai._next_build(w.buildings_of(1)) != "harbor"
    assert ai._find_spot("harbor", w.buildings_of(1)) is None
    assert ai._train_warships(0, False, lambda r: 0, lambda r: None) is False
    assert not ai.warships and ai.fleet is None and ai.navy["warships_built"] == 0
    # a lake far from the enemy and no ships on it: no navy either
    w2, ai2, coal, raiders = lake_arena(difficulty="hard", pid=1)
    know(ai2, coal)                  # (52, 8): more than NAVY_REACH_TILES from the lake
    run(w2, ai2, 15)
    assert ai2._home_waters(), "the lake touches the base"
    assert not ai2.navy_on and ai2.navy_why == ""


def test_enemy_ships_on_the_home_water_make_a_navy_useful():
    w, ai, coal, raiders = lake_arena(difficulty="easy", pid=1)
    know(ai, coal)
    run(w, ai, 5)
    assert not ai.navy_on
    # an enemy corvette on the lake (easy reacts to ships too, never to reach alone)
    ship = w.spawn_unit(0, "corvette", T(BAND + 8), T(30))
    run(w, ai, 3)
    assert ai.navy_on and ai.navy_why == "ships"
    x, y = ai.navy_pt
    assert w.map.tile(int(x // TILE), int(y // TILE)) == WATER
    goal = ai._navy_goal()
    assert list(goal) == [w.npf.component(*ship.tile())]
    # ... and a harbor on that water's shore follows (after navy_after)
    w.spawn_building(1, "vehicle_factory", 12, 34)
    w.spawn_building(1, "power_plant", 10, 46)
    w.time = ai.prof["navy_after"] + 200.0
    ai.no_spot = {r: ai.time for r in data.BUILDING_ROLES if r != "harbor"}
    assert ai._next_build(w.buildings_of(1)) == "harbor"
    spot = ai._harbor_spot(w.buildings_of(1))
    assert spot is not None
    tiles = [w.map.tile(x, y) for y in range(spot[1], spot[1] + 3)
             for x in range(spot[0], spot[0] + 3)]
    assert WATER in tiles and any(t != WATER for t in tiles)


def test_water_near_the_enemy_base_makes_a_navy_useful_on_normal_only():
    for dif, expect in (("easy", False), ("normal", True)):
        w, ai, coal, raiders = lake_arena(difficulty=dif, pid=1)
        ref = w.spawn_building(0, "refinery", BAND + 23, 30)     # next to the lake's east shore
        know(ai, coal, ref)
        run(w, ai, 12)
        assert ai.navy_on is expect, dif
        if expect:
            assert ai.navy_why == "reach"
            assert ((ai.navy_pt[0] - ref.x) ** 2 + (ai.navy_pt[1] - ref.y) ** 2) ** 0.5 \
                <= NAVY_REACH_TILES * TILE


def test_a_ship_that_shells_the_base_makes_a_navy_useful():
    w, ai, coal, raiders = lake_arena(difficulty="easy", pid=1)
    ai.fleet_next_t = 1e9
    tower = w.spawn_building(1, "light_tower", BAND - 3, 30)
    ship = w.spawn_unit(0, "corvette", T(BAND + 2), T(30))
    ship.hidden = False
    tower.last_attacker = ship.id
    ai._check_navy([])
    assert ai.navy_on and ai.navy_why == "attacked"


# ---------------------------------------------------------------------------
# training gates
# ---------------------------------------------------------------------------
def test_each_side_trains_its_own_warship_at_the_harbor():
    # Raiders (player 1) on the island arena: U-Boats, after the first landing craft
    w, ai, hq, foe = arena(difficulty="hard")
    w.spawn_building(1, "vehicle_factory", 12, 34)
    w.spawn_building(1, "power_plant", 10, 44)
    w.spawn_building(1, "power_plant", 10, 48)
    harbor = w.spawn_building(1, "harbor", *RAID_HARBOR)
    know(ai, foe)
    w.players[1].oil = 30000.0
    queued = lambda role: sum(1 for q in harbor.queue if q.get("role") == role)  # noqa: E731
    free = lambda role: harbor if len(harbor.queue) < 2 else None                  # noqa: E731
    assert ai._warship_role() == "u_boat"
    assert ai._train_warships(0.0, False, queued, free) is False, "the landing craft first"
    ai.boats.add(w.spawn_unit(1, "landing_craft", harbor.x + 2 * TILE, harbor.y + 3 * TILE).id)
    assert ai._train_warships(0.0, True, queued, free) is False, "never while defending"
    assert ai._train_warships(0.0, False, queued, free) is True
    assert [q["role"] for q in harbor.queue] == ["u_boat"]
    # the Coalition (player 0): corvettes
    ai0 = AIController(w, 0, "hard")
    assert ai0._warship_role() == "corvette"
    assert not data.unit_available("coalition", "u_boat")
    assert not data.unit_available("raiders", "corvette")


def test_warships_are_kept_and_replaced_after_the_gap():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=0)
    w.spawn_building(0, "barracks", 56, 16)
    ai.boats.add(w.spawn_unit(0, "landing_craft", harbor.x - 2 * TILE, harbor.y - 3 * TILE).id)
    ai.prof = dict(ai.prof, boats=1)
    ai.next_attack_t = 1e9
    want = ai.prof["warships"]
    for _ in range(120):
        ai._think_production()
        run(w, ai, 1.0)
        if len(ai.warships) >= want:
            break
    assert len(ai.warships) == want
    assert sum(1 for u in w.units_of(0) if u.role == "corvette") == want
    assert ai.navy["warships_built"] == want and ai.navy["first_ship_t"] > 0
    assert harbor.rally is None
    # a lost one is replaced after warship_gap
    w.kill(w.get(sorted(ai.warships)[0]))
    w.update(SIM_DT)
    ai._sync_warships()
    assert ai.navy["warship_losses"] == 1 and len(ai.warships) == want - 1
    assert ai.warship_next_t == pytest.approx(ai.time + ai.prof["warship_gap"], abs=0.1)
    ai._think_production()
    assert not [q for q in harbor.queue if q["role"] == "corvette"]
    w.time += ai.prof["warship_gap"] + 1.0
    for _ in range(6):
        ai._think_production()
        if [q for q in harbor.queue if q["role"] == "corvette"]:
            break
        run(w, ai, 1.0)
    assert [q for q in harbor.queue if q["role"] == "corvette"]


def test_warships_are_no_army_and_do_not_count_toward_waves():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=3)
    tanks = [w.spawn_unit(0, "heavy", T(50 + i), T(40)) for i in range(4)]
    dozers, harvesters, combat = ai._classify_units()
    ids = {u.id for u in combat}
    assert not ids & {s.id for s in ships}
    assert {u.id for u in tanks} <= ids
    assert ai._army_share() == pytest.approx(len(tanks) / ai.prof["army_cap"])
    ai.next_attack_t = 0.0
    ai._think_military()
    assert not set(ai.wave) & {s.id for s in ships}
    assert all(s.id not in ai.escort for s in ships)


def test_coalition_buys_sea_mines_with_two_corvettes():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=0)
    assert "sea_mines" not in ai._wanted_upgrades()
    # (section 69: from the first corvette on, no longer the second)
    ships.append(w.spawn_unit(0, "corvette", harbor.x - 6 * TILE, harbor.y))
    assert "sea_mines" in ai._wanted_upgrades()
    easy = AIController(w, 0, "easy")
    assert "sea_mines" not in easy._wanted_upgrades()
    raiders = AIController(w, 1, "hard")
    w.spawn_unit(1, "u_boat", T(BAND + 2), T(20))
    assert "sea_mines" not in raiders._wanted_upgrades()


# ---------------------------------------------------------------------------
# the fleet: targets, raids, repairs, mines
# ---------------------------------------------------------------------------
def test_raid_targets_are_reachable_from_the_water():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    near = w.spawn_building(1, "refinery", BAND - 4, 20)      # on the Raiders' shore
    inland = w.spawn_building(1, "power_plant", 4, 52)        # far from any water
    know(ai, near, inland)
    s = ships[0]
    assert ai._firing_spot(s, inland) is None
    spot = ai._firing_spot(s, near)
    assert spot is not None
    tx, ty = int(spot[0] // TILE), int(spot[1] // TILE)
    assert w.map.tile(tx, ty) == WATER and w.npf.passable(tx, ty)
    assert w.npf.component(tx, ty) == w.npf.component(*s.tile())
    d = point_rect_dist(spot[0], spot[1], *near.rect_px())
    assert FLEET_MIN_TILES * TILE <= d <= s.range_vs(near)
    got = ai._fleet_target(ships)
    assert got is not None and got[0] in (near.id, foe_hq.id) and got[0] != inland.id
    tid, x, y = got
    assert ai._firing_spot(s, w.get(tid)) is not None
    # a U-Boat never picks a land building: only ships and buildings in the water
    ub = w.spawn_unit(1, "u_boat", T(BAND + 2), T(40))
    rai = AIController(w, 1, "hard")
    know(rai, harbor, w.get([b.id for b in w.buildings_of(0) if b.role == "vehicle_factory"][0]))
    rai.warships.add(ub.id)
    got = rai._fleet_target([ub])
    assert got is not None and w.get(got[0]).in_water


def test_a_raid_sails_out_and_hits_the_target():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    ref = w.spawn_building(1, "refinery", BAND - 4, 20)
    know(ai, ref)
    ai.next_attack_t = 1e9
    hp0 = ref.hp
    run(w, ai, 90, lambda: ref.hp < hp0 - 200)
    assert ai.navy["raids"] >= 1 and ai.fleet is not None and ai.fleet["kind"] == "raid"
    assert ref.hp < hp0, "the corvettes shelled it"
    assert ai.navy["attack_orders"] >= 1 and ai.navy["first_fire_t"] > 0


def test_damaged_warships_go_home_to_be_repaired_and_come_back():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    ai.fleet_next_t = 1e9               # (no raid: the fleet guards the harbor)
    ai.next_attack_t = 1e9
    far = ships[1]
    far.x, far.y = T(BAND + 4), T(56)
    far.hp = far.max_hp * (FLEET_REPAIR_HP - 0.1)
    run(w, ai, 2)
    assert far.id in ai.fleet_repair and ai.navy["repairs"] == 1
    run(w, ai, 80, lambda: w.at_harbor(far))
    assert w.at_harbor(far)
    run(w, ai, 150, lambda: far.id not in ai.fleet_repair)
    assert far.hp >= FLEET_READY_HP * far.max_hp
    assert far.id not in ai.fleet_repair


def test_mines_are_laid_away_from_the_own_harbor():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    ai.fleet_next_t = 1e9
    ai.next_attack_t = 1e9
    run(w, ai, 3)
    assert not w.mines, "no mines before the upgrade"
    unlock(w, 0, "sea_mines")
    run(w, ai, 120, lambda: len(w.mines) >= ai.prof["sea_mines"])
    assert ai.mine_plan and len(ai.mine_plan) <= ai.prof["sea_mines"]
    for x, y in ai.mine_plan:
        assert ((x - harbor.x) ** 2 + (y - harbor.y) ** 2) ** 0.5 >= MINE_HARBOR_KEEP * TILE
    assert w.mines and ai.navy["mines_laid"] == len(w.mines)
    for mn in w.mines:
        assert mn["owner"] == 0
        assert ((mn["x"] - harbor.x) ** 2 + (mn["y"] - harbor.y) ** 2) ** 0.5 \
            >= (MINE_HARBOR_KEEP - 1) * TILE
        # no mine where the ships wait at the harbor
        for s in ships:
            post = ai._fleet_post(harbor, s)
            assert ((mn["x"] - post[0]) ** 2 + (mn["y"] - post[1]) ** 2) ** 0.5 \
                > data.MINE_BLAST * TILE


def test_the_fleet_engages_enemy_ships_near_the_harbor():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    ai.fleet_next_t = 1e9
    ai.next_attack_t = 1e9
    boat = w.spawn_unit(1, "landing_craft", harbor.x - 8 * TILE, harbor.y + 6 * TILE)
    hp0 = boat.hp
    run(w, ai, 40, lambda: not boat.alive or boat.hp < hp0 - 150)
    assert not boat.alive or boat.hp < hp0


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def test_fleet_state_round_trips_and_old_saves_load():
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    ref = w.spawn_building(1, "refinery", BAND - 4, 20)
    know(ai, ref)
    ai.next_attack_t = 1e9
    run(w, ai, 20, lambda: ai.fleet is not None)
    assert ai.fleet is not None and ai.warships
    ai.navy_on, ai.navy_why, ai.navy_pt = True, "ships", [T(30), T(30)]
    ai.mine_plan = [[T(30), T(20)]]
    ai.mine_job = [ships[0].id, 0, 3.5]
    ai.fleet_repair = [ships[1].id]
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert json.loads(json.dumps(ai2.to_dict())) == d
    assert ai2.fleet == ai.fleet and ai2.warships == ai.warships
    assert ai2.navy == ai.navy and ai2.mine_job == ai.mine_job
    # malformed data loads the defaults
    bad = dict(d, navy=dict(d["navy"], fleet={"kind": "raid", "tid": "x"}, ships="no",
                            pt=[1.0], mine_job=[1, 9, 0.0], next_t=None))
    ai3 = AIController.from_dict(w, bad)
    assert ai3.fleet is None and ai3.warships == set() and not ai3.navy_on
    assert ai3.mine_job is None and ai3.warship_next_t == 0.0
    # an old save without the key
    old = {k: v for k, v in d.items() if k != "navy"}
    ai4 = AIController.from_dict(w, old)
    assert not ai4.navy_on and ai4.fleet is None and ai4.warships == set()
    assert ai4.navy["warships_built"] == 0


def test_a_game_saved_mid_raid_continues_identically(monkeypatch):
    w, ai, harbor, ships, foe_hq = coalition_arena(n_ships=2)
    ref = w.spawn_building(1, "refinery", BAND - 4, 20)
    know(ai, ref)
    ai.next_attack_t = 1e9
    run(w, ai, 60, lambda: ai.fleet is not None and any(s.moving for s in ships))
    assert ai.fleet is not None and ai.fleet["kind"] == "raid"
    wd = json.loads(json.dumps(w.to_dict()))
    ad = json.loads(json.dumps(ai.to_dict()))
    real = GameMap.from_dict
    monkeypatch.setattr(GameMap, "from_dict", staticmethod(lambda md: paint(real(md))))
    w2 = World.from_dict(wd)
    w2.water = "islands"
    ai2 = AIController.from_dict(w2, ad)
    ai2.strict = True
    run(w, ai, 40)
    run(w2, ai2, 40)
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
    assert json.loads(json.dumps(ai2.to_dict())) == json.loads(json.dumps(ai.to_dict()))


# ---------------------------------------------------------------------------
# one whole Islands game (Coalition AI against Raiders AI), headless
# ---------------------------------------------------------------------------
# (on generator 8's map of seed 4 the Raiders are busy with landed enemies from 730 s on
# and launch their second wave just after the 15 minutes)
SEED, SIZE, MINUTES = 3, "small", 15


def test_whole_islands_game_with_corvettes_and_u_boats():
    """Hard against hard on a small Islands map (seed 3, plenty of oil): both
    build a harbor, the Coalition corvettes and the Raiders U-Boats; the
    warships fight; the game neither crashes nor stalls.  Saved in the middle
    of the naval war, a loaded copy plays on exactly as the original did."""
    AIController.strict = True
    w = World(SEED, SIZE, difficulty="hard", fog_of_war=True, water="islands",
              resources="high")
    w.players[0].is_ai = True
    w.players[0].difficulty = "hard"
    assert [p.faction for p in w.players] == ["coalition", "raiders"]
    ais = [AIController(w, 0, "hard"), AIController(w, 1, "hard")]
    marks = {}
    built = {"corvette": 0, "u_boat": 0}
    lost = {"corvette": 0, "u_boat": 0}
    naval_hits = {"by_ship": 0.0}
    snap = {}
    t0 = _time.time()
    for _ in range(int(MINUTES * 60 / SIM_DT)):
        hp = {e.id: e.hp for e in w.entities.values()}
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        now = w.time
        for e in w.drain_events():
            t = e["type"]
            if t == "building_complete" and e.get("role") == "harbor":
                marks.setdefault("harbor%d" % e["pid"], now)
            elif t == "unit_ready" and e.get("role") in built:
                built[e["role"]] += 1
                marks.setdefault(e["role"], now)
            elif t == "destroyed" and e.get("role") in lost:
                lost[e["role"]] += 1
        for ent in w.entities.values():
            a = w.get(getattr(ent, "last_attacker", None))
            if a is not None and a.kind == "unit" and a.role in built and \
                    ent.hp < hp.get(ent.id, ent.hp) - 1e-6:
                naval_hits["by_ship"] += hp[ent.id] - ent.hp
                marks.setdefault("first_hit", now)
        if "save" not in snap and "first_hit" in marks and any(a.warships for a in ais):
            snap["save"] = now
            snap["world"] = json.loads(json.dumps(w.to_dict()))
            snap["ais"] = [json.loads(json.dumps(a.to_dict())) for a in ais]
            snap["end"] = now + 15.0
        if "after" not in snap and "save" in snap and now >= snap["end"]:
            snap["after"] = (json.loads(json.dumps(w.to_dict())),
                             [json.loads(json.dumps(a.to_dict())) for a in ais])
        if w.winner is not None:
            break
    wall = _time.time() - t0
    print(f"whole game: {w.time:.0f} s in {wall:.1f} s; marks={marks}; built={built} "
          f"lost={lost} damage by warships={naval_hits['by_ship']:.0f}; "
          f"navy={[a.navy for a in ais]}; errors={[a.errors for a in ais]}")
    assert all(a.errors == 0 for a in ais)
    assert marks["harbor0"] < marks["corvette"] and marks["harbor1"] < marks["u_boat"]
    assert built["corvette"] >= 1 and built["u_boat"] >= 1
    assert naval_hits["by_ship"] > 0 and marks["first_hit"] > 0, "no naval engagement"
    assert all(a.navy["first_fire_t"] > 0 for a in ais)
    assert all(a.attacks_launched >= 2 for a in ais), "the land war goes on"
    for b in w.entities.values():
        if b.kind == "building" and b.in_water:
            # (or sea oil: the naval refinery, the rig - sections 61, 99)
            assert b.role in ("harbor", "refinery", "sea_oil_rig"), b.role
    assert w.winner is not None or w.time >= MINUTES * 60 - 1
    assert wall < 110.0, f"too slow: {wall:.0f} s"
    # the saved game continues exactly as the original did
    assert "after" in snap, "no save during the naval war"
    w2 = World.from_dict(snap["world"])
    ais2 = [AIController.from_dict(w2, d) for d in snap["ais"]]
    for a in ais2:
        a.strict = True
    while w2.time < snap["end"]:
        for a in ais2:
            a.update(SIM_DT)
        w2.update(SIM_DT)
        w2.drain_events()
    wd, ad = snap["after"]
    assert json.loads(json.dumps(w2.to_dict())) == wd
    assert [json.loads(json.dumps(a.to_dict())) for a in ais2] == ad
