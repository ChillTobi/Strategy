"""section 93: the Coalition AI's navy comes back.

* Enemy warships at the harbor: the first own warship comes before the landing
  craft and is saved for at once - also while the base defends itself against
  nothing but ships.  Only the first one ever, only for ``HARBOR_RAID_KEEP``.
* A shot-up harbor is repaired at once.

Arena: ``coalition_arena`` of ``test_v57_ai_warships`` (the island arena, the
Coalition = player 0 as the AI with a finished harbor).
"""
from wasteland import data
from wasteland.ai import (AIController, BUILDING_REPAIR_MIN_OIL, FLEET_GUARD_TILES, HARBOR_CALM_S,
                          HARBOR_CREWS, HARBOR_RAID_KEEP, HARBOR_URGENT_HP, NAVY_COUNTERS,
                          PROFILES, REPAIR_IMPORTANCE)
from wasteland.settings import SIM_DT, TILE

from test_v57_ai_warships import coalition_arena


def harbor_queue(harbor):
    """``queued`` / ``free_producer`` as ``_think_production`` hands them to the
    ship trainers, for the one harbor."""
    queued = lambda role: sum(1 for q in harbor.queue if q.get("role") == role)     # noqa: E731
    free = lambda role: harbor                                                       # noqa: E731
    return queued, free


def think_threats(w, ai, uid):
    """Play on (3 s at most) until the AI counts unit ``uid`` among its threats."""
    for _ in range(int(3.0 / SIM_DT)):
        ai.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
        if uid in ai.threats:
            break


# ---------------------------------------------------------------------------
# the harbor's ships
# ---------------------------------------------------------------------------
def raided_harbor(difficulty="hard"):
    """``coalition_arena`` without ships, at the profile's ``navy_after``; a
    U-Boat under water next to the harbor (not seen)."""
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty=difficulty, n_ships=0)
    w.time = ai.prof["navy_after"] + 1.0
    queued, free = harbor_queue(harbor)
    sub = w.spawn_unit(1, "u_boat", harbor.x - 6 * TILE, harbor.y + TILE)
    ai._detect_threats([])                  # (the first look: the hp are remembered)
    return w, ai, harbor, queued, free, sub


def shoot(w, ai, target, by, damage=200.0):
    """``by`` hits ``target``; the AI's next look at its property notices it."""
    target.hp -= damage
    target.last_attacker = by.id
    ai._detect_threats([])


def test_only_a_threat_that_is_no_ship_puts_the_first_warship_off():
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="hard", n_ships=0)
    boat = w.spawn_unit(1, "speed_boat", harbor.x - 6 * TILE, harbor.y + TILE)
    assert ai._is_ship(boat) and not ai._is_ship(foe_hq)
    think_threats(w, ai, boat.id)
    assert boat.id in ai.threats and ai.time - ai.threat_t < 1.0    # the army still defends
    assert ai.dry_threat_t < 0                                  # ... against ships only
    d = ai.to_dict()
    assert d["dry_threat_t"] == ai.dry_threat_t
    assert AIController.from_dict(w, d).dry_threat_t == ai.dry_threat_t
    old = dict(d)
    del old["dry_threat_t"]                                     # (a save from before)
    assert AIController.from_dict(w, old).dry_threat_t == ai.threat_t
    # an aircraft and an enemy on the ground do count
    heli = w.spawn_unit(1, "light_heli", harbor.x, harbor.y - 4 * TILE)
    assert not ai._is_ship(heli)
    think_threats(w, ai, heli.id)
    assert heli.id in ai.threats and ai.time - ai.dry_threat_t < 1.0
    w.kill(heli)
    ai.dry_threat_t = -1e9
    tank = w.spawn_unit(1, "buggy", harbor.x + 5 * TILE, harbor.y)
    think_threats(w, ai, tank.id)
    assert tank.id in ai.threats and ai.time - ai.dry_threat_t < 1.0


def test_a_hidden_attacker_counts_as_what_it_is():
    """A camouflaged sniper is no ship, also when a ship threatens the base in
    the same look; a U-Boat under water is one."""
    w, ai, harbor, queued, free, sub = raided_harbor()
    factory = next(b for b in w.buildings_of(0) if b.role == "vehicle_factory")
    assert sub.hidden and ai._is_ship(sub)
    # a torpedo out of the deep: the base defends (the place of the damage is
    # all it knows), against nothing but ships
    shoot(w, ai, harbor, sub)
    assert ai.threat_t == ai.time and not ai.threats
    assert ai.threat_pos == (harbor.x, harbor.y)
    assert ai.dry_threat_t < 0
    # a hidden sniper alone
    sniper = w.spawn_unit(1, "sniper", factory.x + 5 * TILE, factory.y)
    sniper.hidden = True
    w.time += 1.0
    shoot(w, ai, factory, sniper)
    assert ai.threat_t == ai.time and ai.dry_threat_t == ai.time
    # ... and with a ship among the threats in the same look
    boat = w.spawn_unit(1, "speed_boat", harbor.x - 6 * TILE, harbor.y + TILE)
    ai.dry_threat_t = -1e9
    w.time += 1.0
    factory.hp -= 50.0
    factory.last_attacker = sniper.id
    harbor.hp -= 50.0
    harbor.last_attacker = boat.id
    ai._detect_threats([])
    assert ai.threats == [boat.id] and ai.dry_threat_t == ai.time
    # the ship alone leaves it as it was
    t = ai.dry_threat_t
    w.time += 1.0
    shoot(w, ai, harbor, boat)
    assert ai.threats == [boat.id] and ai.threat_t == ai.time and ai.dry_threat_t == t


def test_enemy_ships_at_the_harbor_are_remembered_for_a_while():
    w, ai, harbor, queued, free, sub = raided_harbor()
    assert "foe_t" in NAVY_COUNTERS
    assert ai.navy["foe_t"] < 0 and not ai._harbor_raided()
    late = w.time
    w.time = 5.0                            # (never is not "a moment ago" early in the game)
    assert ai._harbor_foe_age() > 1e6 and not ai._harbor_raided()
    w.time = late
    # a U-Boat under water is not seen ... until it has shot at the harbor
    assert not ai._warship_first(queued)
    shoot(w, ai, harbor, sub)
    assert ai.navy["foe_t"] == ai.time and ai._harbor_raided() and ai._warship_first(queued)
    assert AIController.from_dict(w, ai.to_dict()).navy == ai.navy
    # another enemy's shot is no ship at the harbor
    ai.navy["foe_t"] = -1.0
    tank = w.spawn_unit(1, "buggy", harbor.x + 5 * TILE, harbor.y)
    shoot(w, ai, harbor, tank)
    assert ai.navy["foe_t"] < 0
    w.kill(tank)
    # nor is hp lost to something else after a ship's hit (``last_attacker``
    # outlives the shot): the ship has left, or it is sunk
    x, y = sub.x, sub.y
    sub.x = harbor.x - (FLEET_GUARD_TILES + 1) * TILE
    shoot(w, ai, harbor, sub)
    assert ai.navy["foe_t"] < 0
    sub.x = x
    gone = w.spawn_unit(1, "u_boat", x, y + 2 * TILE)
    gone.alive = False                      # (sunk in this very step: still listed)
    shoot(w, ai, harbor, gone)
    assert ai.navy["foe_t"] < 0
    gone.alive = True
    w.kill(gone)
    shoot(w, ai, harbor, gone)
    assert ai.navy["foe_t"] < 0
    # a landing craft in sight is no warship ...
    craft = w.spawn_unit(1, "landing_craft", harbor.x - 5 * TILE, harbor.y + TILE)
    assert not craft.weapons and craft in w.visible_enemies(0, harbor.x, harbor.y, 8 * TILE)
    ai._detect_threats([])
    assert ai.navy["foe_t"] < 0
    w.kill(craft)
    # ... an armed ship seen near the harbor counts (a site as well)
    harbor.build_progress, harbor.complete = 0.5, False
    boat = w.spawn_unit(1, "speed_boat", harbor.x - (FLEET_GUARD_TILES - 2) * TILE, harbor.y + TILE)
    ai._detect_threats([])
    assert ai.navy["foe_t"] == ai.time
    harbor.complete = True
    w.kill(boat)
    w.kill(sub)
    # ... for HARBOR_RAID_KEEP seconds after the last one
    t = ai.navy["foe_t"]
    w.time = t + HARBOR_RAID_KEEP - 1.0
    ai._detect_threats([])
    assert ai.navy["foe_t"] == t and ai._harbor_raided() and ai._warship_first(queued)
    w.time = t + HARBOR_RAID_KEEP + 1.0
    assert not ai._harbor_raided() and not ai._warship_first(queued)


def test_enemy_warships_at_the_harbor_bring_the_first_warship_first():
    w, ai, harbor, queued, free, sub = raided_harbor()
    ship = data.unit_def("coalition", "corvette").cost
    boat = data.unit_def("coalition", "landing_craft").cost
    assert ai._island_mode() and ai._navy_wanted()
    # no enemy ship: the landing craft come first, as before
    w.players[0].oil = 20000.0
    assert ai._train_warships(0, False, queued, free) is False and not harbor.queue
    # a lost landing craft that cannot be replaced yet no longer blocks the warships
    ai.boat_next_t = ai.time + 100.0
    assert ai._train_warships(0, False, queued, free) is True
    assert queued("corvette") == 1
    harbor.queue.clear()
    ai.boat_next_t = 0.0
    shoot(w, ai, harbor, sub)
    assert ai._warship_first(queued)
    # the landing craft waits, the warship is saved for at once (the army is
    # not ready) ...
    assert not ai._army_ready()
    w.players[0].oil = boat + 100.0
    assert ai._train_boats(0, False, queued, free) is False and not harbor.queue
    assert ai._train_warships(0, False, queued, free) is True and not harbor.queue
    # ... but a building that is being saved for keeps its oil, as always
    w.players[0].oil = ship + 10.0
    assert ai._train_warships(500, False, queued, free) is True and not harbor.queue
    # defending: not against an enemy on the ground or in the air, not with
    # fewer than 4 fighters ...
    hq = ai._hq()
    for i in range(4):
        w.spawn_unit(0, "soldier", hq.x + (3 + i) * TILE, hq.y + 4 * TILE)
    ai.dry_threat_t = ai.time
    assert ai._train_warships(0, True, queued, free) is False and not harbor.queue
    ai.dry_threat_t = -1e9
    w.players[0].oil = ship - 10.0
    assert ai._train_warships(0, True, queued, free) is True and not harbor.queue   # saves up
    fighters = [u for u in w.units_of(0) if u.role == "soldier"]
    w.kill(fighters[0])
    assert ai._train_warships(0, True, queued, free) is False
    w.spawn_unit(0, "soldier", hq.x + 3 * TILE, hq.y + 5 * TILE)
    # ... against nothing but ships it is ordered
    w.players[0].oil = ship + 10.0
    assert ai._train_warships(0, True, queued, free) is True
    assert queued("corvette") == 1
    # with the warship on order the rule is over: none while defending, the
    # landing craft has its turn again
    assert not ai._warship_first(queued)
    w.players[0].oil = 20000.0
    assert ai._train_warships(0, True, queued, free) is False and queued("corvette") == 1
    w.players[0].oil = boat + 10.0
    ai._train_boats(0, False, queued, free)
    assert queued("landing_craft") == 1


def test_the_rule_covers_the_first_warship_only_and_keeps_to_the_profile():
    # a warship has been built before (and lost): its replacement follows the
    # old rules - the landing craft first, never while defending
    w, ai, harbor, queued, free, sub = raided_harbor()
    shoot(w, ai, harbor, sub)
    assert ai._warship_first(queued)
    ai.navy["warships_built"] = 1
    assert ai._harbor_raided() and not ai._warship_first(queued)
    w.players[0].oil = 20000.0
    assert ai._train_warships(0, False, queued, free) is False and not harbor.queue
    assert ai._train_warships(0, True, queued, free) is False and not harbor.queue
    ai._train_boats(0, False, queued, free)
    assert queued("landing_craft") == 1
    # not before the profile's navy_after (easy: 16 minutes)
    for diff in ("easy", "normal", "hard"):
        w, ai, harbor, queued, free, sub = raided_harbor(diff)
        after = PROFILES[diff]["navy_after"]
        w.time = after - 1.0
        shoot(w, ai, harbor, sub)
        assert ai._harbor_raided() and not ai._warship_first(queued)
        w.players[0].oil = 500.0
        assert ai._train_warships(0, False, queued, free) is False
        assert ai._train_warships(0, True, queued, free) is False
        w.time = after + 1.0
        assert ai._warship_first(queued)
        assert ai._train_warships(0, False, queued, free) is True and not harbor.queue


def test_a_shot_up_harbor_is_repaired_at_once():
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="hard", n_ships=0)
    assert REPAIR_IMPORTANCE["harbor"] >= REPAIR_IMPORTANCE["vehicle_factory"]
    near = w.spawn_unit(0, "bulldozer", harbor.x + 4 * TILE, harbor.y)
    far = w.spawn_unit(0, "bulldozer", harbor.x + 10 * TILE, harbor.y - 6 * TILE)
    third = w.spawn_unit(0, "bulldozer", harbor.x + 12 * TILE, harbor.y - 6 * TILE)
    dozers = [near, far, third]
    own_b = w.buildings_of(0)
    # a Science Center is being saved for: the ordinary repair waits ...
    ai.planned, ai.planned_essential = "science_center", True
    w.players[0].oil = 1000.0
    harbor.hp = 0.6 * harbor.max_hp
    assert not ai._repair_building(near, own_b)
    assert ai._rescue_harbor(dozers, list(dozers), own_b) == dozers          # (not urgent)
    harbor.hp = (HARBOR_URGENT_HP - 0.1) * harbor.max_hp
    assert not ai._repair_building(near, own_b)
    # ... the urgent one does not: not without oil, not into a fight, not while
    # enemy ships are at the harbor
    w.players[0].oil = BUILDING_REPAIR_MIN_OIL - 1.0
    assert ai._rescue_harbor(dozers, list(dozers), own_b) == dozers
    w.players[0].oil = 1000.0
    foe = w.spawn_unit(1, "buggy", harbor.x + 2 * TILE, harbor.y + 5 * TILE)
    assert ai._rescue_harbor(dozers, list(dozers), own_b) == dozers
    w.kill(foe)
    w.time = 100.0
    ai.navy["foe_t"] = w.time - HARBOR_CALM_S + 1.0
    assert ai._rescue_harbor(dozers, list(dozers), own_b) == dozers
    ai.navy["foe_t"] = w.time - HARBOR_CALM_S - 1.0
    # a lone bulldozer stays free for the building
    assert ai._rescue_harbor([near], [near], own_b) == [near]
    assert near.order != "repair_building"
    # the nearest idle bulldozers go; one always stays free for the building
    assert HARBOR_CREWS == 2
    assert ai._rescue_harbor(dozers[:2], [near, far], own_b) == [far]
    assert near.order == "repair_building" and near.fix_id == harbor.id
    idle = ai._rescue_harbor(dozers, [far, third], own_b)
    assert idle == [third] and far.order == "repair_building" and far.fix_id == harbor.id
    # the crews are counted: nobody else is sent after them
    assert ai._rescue_harbor(dozers, [third], own_b) == [third]
    assert third.order != "repair_building"
    hp = harbor.hp
    for _ in range(int(20 / SIM_DT)):
        w.update(SIM_DT)
    assert harbor.hp > hp + 100.0


def test_the_economy_brain_rescues_the_harbor_first(monkeypatch):
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="hard", n_ships=0)
    near = w.spawn_unit(0, "bulldozer", harbor.x + 4 * TILE, harbor.y)
    other = w.spawn_unit(0, "bulldozer", harbor.x + 6 * TILE, harbor.y)
    harbor.hp = (HARBOR_URGENT_HP - 0.1) * harbor.max_hp
    w.players[0].oil = 1000.0
    monkeypatch.setattr(ai, "_repair_building", lambda dozer, own_b: False)   # (the ordinary repair waits)
    ai._think_economy()
    assert near.order == "repair_building" and near.fix_id == harbor.id
    assert not (other.order == "repair_building" and other.fix_id == harbor.id)     # (one stays free)
