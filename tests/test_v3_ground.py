"""Feature update 3, part 3: infantry and armour (ARCHITECTURE.md section 10).

Fortified mode of the cannon truck and the heavy tank (3 s switch, no
movement, 1.5x range, bullet resistance, artillery strikes into sniper
marks), the trophy system, the sniper (one-shot rifle, stealth with its
detection rules, visibility integration, MARK), the engineer (field repair,
sabotage), the sidearms of medics and engineers, crushing infantry, and the
save games of all that state.
"""
import json
import math

import pytest

from wasteland import data
from wasteland.entities import FORTIFIED_REASON, Projectile
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena(fog=False, seed=11, size="small"):
    """Empty world (no start entities) whose terrain is flattened to DIRT."""
    w = World(seed, size, fog_of_war=fog, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


def collect(w, seconds, cond=None):
    evs = []
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        evs += w.drain_events()
        if cond is not None and cond():
            break
    return evs


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


def T(t):
    return t * TILE + TILE / 2


def disarm(*units):
    for u in units:
        u.weapons, u.cooldowns = [], []


def keep_alive(w):
    """Far away buildings of both players so that nobody wins by accident."""
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)


def gapx(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fortified(w, role, x, y, pid=0):
    u = w.spawn_unit(pid, role, x, y)
    assert w.cmd_fortify([u.id], True) == 1
    run(w, u.defn.fortify.deploy_time + 0.1)
    assert u.fortified
    return u


# ---------------------------------------------------------------------------
# B1: fortified mode
# ---------------------------------------------------------------------------

def test_fortify_takes_three_seconds_and_the_unit_cannot_move():
    w = arena()
    keep_alive(w)
    truck = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    buggy = w.spawn_unit(0, "buggy", T(10), T(12))
    w.drain_events()
    assert w.cmd_fortify([truck.id, buggy.id], True) == 1     # the buggy cannot fortify
    assert truck.fortify_state == "deploying" and truck.immobile and not truck.fortified
    assert w.drain_events()[0]["state"] == "deploying"
    evs = collect(w, 2.5)
    assert truck.fortify_state == "deploying" and not of(evs, "fortify")
    assert w.ability_state(truck.id)["fortify"]["progress"] == pytest.approx(2.5 / 3, abs=0.02)
    assert "Fortifying" in truck.status_text()
    evs = collect(w, 0.6)
    assert truck.fortified and of(evs, "fortify")[0]["state"] == "fortified"
    assert truck.status_text() == "Fortified"
    # a group move: the fortified truck refuses (one notice), the buggy drives
    pos = (truck.x, truck.y)
    w.cmd_move([truck.id, buggy.id], T(20), T(10))
    ev = of(w.drain_events(), "cannot_move")
    assert len(ev) == 1 and ev[0]["id"] == truck.id and ev[0]["reason"] == FORTIFIED_REASON
    assert buggy.order == "move" and truck.order == "idle"
    w.cmd_smart([truck.id], T(30), T(30))
    w.cmd_attack_move([truck.id], T(30), T(30))
    run(w, 2.0)
    assert (truck.x, truck.y) == pos and not truck.moving
    assert buggy.x > T(15)


def test_deploying_stops_a_moving_unit_and_only_fortify_units_deploy():
    w = arena()
    keep_alive(w)
    tank = w.spawn_unit(0, "heavy", T(10), T(10))
    w.cmd_move([tank.id], T(30), T(10))
    run(w, 1.0)
    assert tank.moving
    w.cmd_fortify([tank.id], True)
    assert not tank.moving and tank.order == "idle" and tank.goal is None
    x = tank.x
    run(w, 1.0)
    assert tank.x == x
    for role in ("buggy", "soldier", "light_heli"):      # (the Coalition Rocket Tank fortifies since v29)
        u = w.spawn_unit(0, role, T(20), T(20))
        assert w.cmd_fortify([u.id], True) == 0 and "fortify" not in w.ability_state(u.id)
    assert w.cmd_fortify([tank.id], True) == 0              # already deploying


def test_undeploying_takes_three_seconds_and_a_switch_can_be_reversed():
    w = arena()
    keep_alive(w)
    tank = fortified(w, "heavy", T(10), T(10))
    assert w.cmd_fortify([tank.id], False) == 1
    assert tank.fortify_state == "undeploying" and tank.immobile
    run(w, 1.0)
    # reversed after 1 s of undeploying: 1 s back to fortified
    assert w.cmd_fortify([tank.id], None) == 1               # toggle
    assert tank.fortify_state == "deploying"
    assert tank.fortify_t == pytest.approx(1.0, abs=0.05)
    run(w, 1.1)
    assert tank.fortified
    w.cmd_fortify([tank.id], False)
    evs = collect(w, 3.1)
    assert tank.fortify_state == "" and not tank.immobile
    assert of(evs, "fortify")[-1]["state"] == "mobile"
    w.cmd_move([tank.id], T(14), T(10))
    assert run_until(w, lambda: tank.x > T(13), 6.0)


def test_fortified_range_is_2_1_times_and_stacks_with_the_150mm_cannon():
    w = arena()
    keep_alive(w)
    truck = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    w_ = truck.weapons[0]
    assert truck.weapon_range(w_) == pytest.approx(w_.range_px)
    w.cmd_fortify([truck.id], True)
    run(w, 3.1)
    # v8 balance tweaks (section 14): the artillery 1.5x -> 2.1x, marks 3x -> 4.5x
    assert truck.weapon_range(w_) == pytest.approx(w_.range_px * 2.1)
    w.complete_research(0, "cannon_150mm")
    assert truck.weapon_range(w_) == pytest.approx(w_.range_px * 2.1 * 1.2)
    assert truck.mark_range(w_) == pytest.approx(w_.range_px * 1.2 * 4.5)


def test_a_fortified_truck_hits_targets_at_its_extended_range_but_never_chases():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(10), T(10))
    rng = truck.weapons[0].range_px                  # 6 tiles
    near = w.spawn_unit(1, "buggy", T(10) + rng * 1.35, T(10))
    disarm(near)
    hp0 = near.hp
    assert run_until(w, lambda: near.hp < hp0, 5.0)  # 8.1 tiles: within 2.1x (v8)
    near.hp = near.max_hp
    near.x = T(10) + rng * 2.4                       # out of reach: dropped, no chase
    run(w, 3.0)
    assert truck.target_id is None and not truck.moving
    assert (truck.x, truck.y) == (T(10), T(10))
    # an explicit attack order on it is refused (it would have to drive)
    w.drain_events()
    w.cmd_attack([truck.id], near.id)
    assert of(w.drain_events(), "cannot_move") and truck.order == "idle"


def test_fortified_units_take_half_damage_from_bullets_only():
    w = arena()
    keep_alive(w)
    mobile = w.spawn_unit(0, "heavy", T(10), T(10))
    dug_in = fortified(w, "heavy", T(10), T(14))
    assert w.warhead_factor("mg", dug_in) == pytest.approx(
        0.5 * data.damage_multiplier("mg", "heavy"))
    assert w.warhead_factor("autocannon", dug_in) == pytest.approx(
        0.5 * data.damage_multiplier("autocannon", "heavy"))
    assert w.warhead_factor("cannon", dug_in) == pytest.approx(
        data.damage_multiplier("cannon", "heavy"))
    assert w.warhead_factor("mg", mobile) == pytest.approx(data.damage_multiplier("mg", "heavy"))
    gun = data.WEAPONS["buggy_mg"]
    for tgt in (mobile, dug_in):
        p = Projectile(tgt.x, tgt.y, 4.0, gun, 1, tgt, tgt.x, tgt.y, 4.0, 100.0, None)
        w.projectile_impact(p, tgt)
    assert dug_in.max_hp - dug_in.hp == pytest.approx((mobile.max_hp - mobile.hp) * 0.5)


def test_fortified_units_cannot_be_lifted_or_sent_to_repair_and_block_placement():
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "main_building", 3, 3)
    truck = fortified(w, "cannon_truck", T(20), T(20))
    heli = w.spawn_unit(0, "heavy_heli", T(22), T(20))
    heli.heli_mode = "transport"
    assert not w.can_lift(heli, truck)
    assert not w.cmd_pickup([heli.id], truck.id)
    st = w.spawn_building(0, "repair_station", 10, 20)
    truck.hp = 100
    assert w.cmd_repair([truck.id], st.id) == 0
    assert w.placement_problem(0, "power_plant", 19, 19) == "Blocked by a fortified unit"
    # stop keeps it fortified
    w.cmd_stop([truck.id])
    assert truck.fortified


# ---------------------------------------------------------------------------
# B1 + B2: artillery strikes into sniper marks
# ---------------------------------------------------------------------------

def test_fortified_cannon_trucks_shell_sniper_marks_from_three_times_their_range():
    # section 13 (artillery rework): marks are bombarded on order only
    # (FIRE AT MARK), no longer automatically
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(10), T(20))
    tank = fortified(w, "heavy", T(10), T(24))       # no mark artillery
    sniper = w.spawn_unit(0, "sniper", T(24), T(20))
    target = w.spawn_building(1, "power_plant", 26, 22)    # ~16 tiles from the truck
    other = w.spawn_unit(1, "buggy", T(22), T(14))         # ~13 tiles, not marked
    disarm(other)
    dist = math.hypot(T(22) - truck.x, T(14) - truck.y)
    assert truck.weapon_range(truck.weapons[0]) < dist < truck.mark_range(truck.weapons[0])
    hp0 = target.hp
    run(w, 4.0)
    assert target.hp == hp0 and other.hp == other.max_hp      # nothing marked yet
    w.drain_events()
    assert w.cmd_mark(sniper.id, target.x, target.y)
    ev = of(w.drain_events(), "mark")[0]
    assert ev["radius"] == pytest.approx(2.5 * TILE)
    assert ev["duration"] == data.MARK_PERMANENT
    assert [m["sniper"] for m in w.marks_of(0)] == [sniper.id] and w.marks_of(1) == []
    assert w.in_mark(0, target) and not w.in_mark(0, other) and not w.in_mark(1, target)
    st = w.ability_state(truck.id)["fortify"]
    assert st["mark_range"] == pytest.approx(truck.mark_range(truck.weapons[0]))
    run(w, 4.0)
    assert target.hp == hp0                 # no automatic strike into the mark
    assert w.cmd_fire_at_mark([truck.id]) == 1
    assert run_until(w, lambda: target.hp < hp0, 6.0)
    assert truck.order == "bombard" and truck.target_id is None
    assert other.hp == other.max_hp                           # outside the mark
    assert w.ability_state(sniper.id)["mark"]["active"]
    # the heavy tank never strikes marks
    assert tank.max_mark_range() == 0.0 and tank.target_id is None
    assert w.cmd_fire_at_mark([tank.id]) == 0
    # undeployed, the truck loses the artillery reach
    w.cmd_fortify([truck.id], False)
    assert truck.max_mark_range() == 0.0
    assert truck.reach_vs(w, target) < dist


def test_marks_need_sight_replace_the_old_one_stay_and_do_not_reveal():
    w = arena()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    run(w, 1.0)
    assert sniper.hidden
    ok, reason = w.can_mark(sniper.id, T(20) + sniper.sight_px + 10, T(20))
    assert not ok and reason == "Out of sight"
    w.drain_events()
    assert not w.cmd_mark(sniper.id, T(20) + sniper.sight_px + 10, T(20))
    assert of(w.drain_events(), "cannot_build")[0]["reason"] == "Out of sight"
    assert w.cmd_mark(sniper.id, T(25), T(20))
    assert w.cmd_mark(sniper.id, T(20), T(26))
    assert len(w.marks) == 1 and w.marks[0]["y"] == T(26)
    run(w, 0.5)
    assert sniper.hidden and sniper.order == "idle"
    assert not w.can_mark(w.spawn_unit(0, "soldier", T(5), T(5)).id, T(5), T(6))[0]
    run(w, 40.0)
    # section 13: a mark no longer expires
    assert len(w.marks_of(0)) == 1
    assert w.ability_state(sniper.id)["mark"]["active"]
    assert w.cmd_clear_mark(sniper.id)
    assert w.marks == [] and not w.ability_state(sniper.id)["mark"]["active"]


# ---------------------------------------------------------------------------
# U5: trophy system
# ---------------------------------------------------------------------------

def rocket_at(w, shooter, target):
    """``shooter`` (disarmed, so it never fires on its own) launches one rocket."""
    w.fire(shooter, data.WEAPONS["rocket_launcher"], target)
    return w.projectiles[-1]


def test_trophy_system_shoots_down_one_rocket_then_reloads():
    w = arena()
    keep_alive(w)
    tank = fortified(w, "heavy", T(20), T(20))
    disarm(tank)
    gunner = w.spawn_unit(1, "rocket_soldier", T(25), T(20))
    disarm(gunner)
    # without the upgrade nothing happens
    rocket_at(w, gunner, tank)
    hp0 = tank.hp
    evs = collect(w, 1.5)
    assert tank.hp < hp0 and not of(evs, "intercept")
    w.complete_research(0, "trophy_system")
    assert w.ability_state(tank.id)["trophy"]["ready"]
    # a salvo of two: the first is shot down, the second hits
    rocket_at(w, gunner, tank)
    rocket_at(w, gunner, tank)
    hp1 = tank.hp
    evs = collect(w, 1.5)
    ic = of(evs, "intercept")
    assert len(ic) == 1 and ic[0]["id"] == tank.id and ic[0]["weapon"] == "rocket_launcher"
    assert math.hypot(ic[0]["x"] - tank.x, ic[0]["y"] - tank.y) <= 1.5 * TILE + tank.radius
    hit = hp1 - tank.hp
    assert hit == pytest.approx(hp0 - hp1, rel=0.01)          # exactly one rocket landed
    assert tank.trophy_cd > 0 and not w.ability_state(tank.id)["trophy"]["ready"]
    run(w, 3.0)
    rocket_at(w, gunner, tank)
    hp2 = tank.hp
    evs = collect(w, 1.5)
    assert of(evs, "intercept") and tank.hp == hp2


def test_trophy_needs_fortified_mode_ignores_bullets_and_covers_neighbours():
    w = arena()
    keep_alive(w)
    w.complete_research(0, "trophy_system")
    mobile = w.spawn_unit(0, "cannon_truck", T(10), T(10))
    disarm(mobile)
    gunner = w.spawn_unit(1, "rocket_soldier", T(15), T(10))
    disarm(gunner)
    rocket_at(w, gunner, mobile)
    evs = collect(w, 1.5)
    assert not of(evs, "intercept") and mobile.hp < mobile.max_hp
    # a fortified truck next to a buggy shoots down the rocket aimed at the buggy
    guard = fortified(w, "cannon_truck", T(20), T(20))
    disarm(guard)
    buggy = w.spawn_unit(0, "buggy", T(21), T(20))
    disarm(buggy)
    gunner.x, gunner.y = T(27), T(20)
    rocket_at(w, gunner, buggy)
    evs = collect(w, 1.5)
    assert of(evs, "intercept") and buggy.hp == buggy.max_hp
    # bullets are never intercepted
    run(w, 3.1)
    mg = w.spawn_unit(1, "buggy", T(24), T(20))
    disarm(mg)
    w.fire(mg, data.WEAPONS["buggy_mg"], guard)
    evs = collect(w, 0.5)
    assert not of(evs, "intercept") and guard.hp < guard.max_hp


# ---------------------------------------------------------------------------
# B2: sniper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", ["coalition", "raiders"])
def test_sniper_one_shots_infantry_from_far_and_ignores_vehicles(faction):
    w = World(11, "small", human_faction=faction, fog_of_war=False, _empty=True)
    for i, t in enumerate(w.map.tiles):
        if t != OIL:
            w.map.tiles[i] = DIRT
    w.refresh_terrain()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(10), T(20))
    buggy = w.spawn_unit(1, "buggy", T(16), T(20))
    disarm(buggy)
    run(w, 4.0)
    assert buggy.hp == buggy.max_hp and sniper.target_id is None   # not worth a shot
    soldier = w.spawn_unit(1, "soldier", T(18), T(20))     # 8 tiles: beyond a rifle
    disarm(soldier)
    assert gapx(sniper, soldier) > data.WEAPONS["rifle"].range_px
    assert run_until(w, lambda: not soldier.alive, 4.0)
    assert sniper.kills == 1
    # sniper vs air: never
    heli = w.spawn_unit(1, "light_heli", T(12), T(20))
    assert not sniper.can_attack(heli)


def test_a_still_sniper_is_hidden_from_the_enemy_but_not_from_its_owner():
    w = arena()          # fog off: stealth works anyway
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    disarm(sniper)
    soldier = w.spawn_unit(1, "soldier", T(24), T(20))     # 4 tiles: in its range
    tower = w.spawn_building(1, "light_tower", 26, 22)
    run(w, 0.2)
    assert sniper.hidden
    assert not w.is_visible_to(sniper, 1) and w.is_visible_to(sniper, 0)
    assert sniper not in w.visible_enemies(1) and soldier in w.visible_enemies(0)
    assert w.visible_enemies(0, soldier.x, soldier.y, TILE) == [soldier]
    assert w.entity_at(sniper.x, sniper.y, visible_to=1) is None
    assert w.entity_at(sniper.x, sniper.y, visible_to=0) is sniper
    assert w.find_target(soldier) is None and w.find_target(tower) is None
    run(w, 4.0)
    assert sniper.hp == sniper.max_hp
    assert soldier.target_id is None and tower.target_id is None
    st = w.ability_state(sniper.id)["stealth"]
    assert st["hidden"] and st["reveal"] == 0.0
    assert sniper.status_text() == "Idle - hidden"
    # an explicit attack order on it does not let anyone shoot
    w.cmd_attack([soldier.id], sniper.id)
    run(w, 1.5)
    assert sniper.hp == sniper.max_hp


def test_a_sniper_with_fog_is_also_missing_from_the_enemy_minimap_data():
    w = arena(fog=True)
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    disarm(sniper, w.spawn_unit(1, "soldier", T(24), T(20)))
    run(w, 1.0)
    assert w.tile_visible(1, 20, 20)                  # the tile is in the enemy's sight
    assert not w.is_visible_to(sniper, 1)
    assert all(e.owner != 0 for e in w.visible_enemies(1))


def test_small_moves_keep_the_sniper_hidden_long_ones_reveal_it():
    w = arena()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    run(w, 1.5)
    assert sniper.hidden
    w.cmd_move([sniper.id], T(21), T(20))           # 1 tile: free movement
    seen = []
    assert run_until(w, lambda: seen.append(sniper.hidden) or not sniper.moving, 5.0)
    assert all(seen) and sniper.hidden
    run(w, 1.5)                                       # settled: new reference point
    w.cmd_move([sniper.id], T(25), T(20))           # 4 tiles: revealed on the way
    assert run_until(w, lambda: not sniper.hidden, 5.0)
    assert math.hypot(sniper.x - T(21), sniper.y - T(20)) > 1.5 * TILE
    assert w.is_visible_to(sniper, 1)
    assert run_until(w, lambda: not sniper.moving, 6.0)
    assert not sniper.hidden                          # still revealed ~2 s after
    assert run_until(w, lambda: sniper.hidden, 2.2)


def test_any_movement_close_to_an_enemy_reveals_the_sniper():
    w = arena()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    disarm(sniper)
    enemy = w.spawn_unit(1, "soldier", T(22), T(20))     # 2 tiles: within 3
    disarm(enemy)
    run(w, 1.5)
    assert sniper.hidden                               # standing still: unseen
    w.cmd_move([sniper.id], T(20), T(20) + 12)        # a few px only
    assert run_until(w, lambda: not sniper.hidden, 1.0)


def test_a_quick_second_shot_reveals_the_sniper_for_three_seconds():
    w = arena()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(10), T(20))
    run(w, 1.0)
    assert sniper.hidden
    victim = w.spawn_unit(1, "medic", T(17), T(20))
    disarm(victim)
    victim.hp = 1000
    victim.max_hp = 1000
    assert run_until(w, lambda: victim.hp < 1000, 4.0)
    assert sniper.hidden                      # the first shot after a rest stays unseen
    assert run_until(w, lambda: not sniper.hidden, 4.0)   # the second one, 3 s later, shows it
    t_shot = w.time
    assert w.is_visible_to(sniper, 1) and sniper.last_fire == pytest.approx(t_shot)
    assert run_until(w, lambda: sniper.hidden, 5.0)
    assert w.time - t_shot == pytest.approx(3.0, abs=0.1)


def test_snipers_do_not_retaliate_against_armour_and_nobody_retaliates_against_them():
    w = arena()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(10), T(20))
    run(w, 1.0)
    buggy = w.spawn_unit(1, "buggy", T(14), T(20))
    disarm(buggy)
    w.fire(buggy, data.WEAPONS["buggy_mg"], sniper)   # shot at by a buggy
    run(w, 1.0)
    assert sniper.alive and sniper.target_id is None and sniper.last_fire < 0
    # a hidden sniper's victim cannot shoot back
    sniper.hp = sniper.max_hp
    run(w, 3.0)
    assert sniper.hidden
    soldier = w.spawn_unit(1, "soldier", T(14), T(22))
    w.damage(soldier, 1.0, 0, sniper.id)
    assert soldier.target_id is None
    sniper.reveal(2.0)
    w.damage(soldier, 1.0, 0, sniper.id)
    assert soldier.target_id == sniper.id


# ---------------------------------------------------------------------------
# B3: engineer
# ---------------------------------------------------------------------------

def test_engineer_field_repair_by_right_click_is_free_and_slower_than_a_station():
    w = arena()
    keep_alive(w)
    eng = w.spawn_unit(0, "engineer", T(10), T(10))
    buggy = w.spawn_unit(0, "cannon_truck", T(14), T(10))
    buggy.hp = 100
    assert w.smart_action([eng.id], buggy.x, buggy.y) == "field_repair"
    oil = w.players[0].oil
    w.cmd_smart([eng.id], buggy.x, buggy.y)
    assert eng.order == "field_repair" and eng.fix_id == buggy.id
    assert run_until(w, lambda: eng.fix_state == "repairing", 6.0)
    assert w.ability_state(eng.id)["field_repair"]["state"] == "repairing"
    assert eng.status_text() == "Repairing vehicle"
    hp0 = buggy.hp
    run(w, 2.0)
    rate = (buggy.hp - hp0) / 2.0
    assert rate == pytest.approx(7.5, abs=0.3)
    st_rate = data.building_def("coalition", "repair_station").repair_rate
    assert rate == pytest.approx(st_rate / 4, abs=0.3)
    assert w.players[0].oil == oil
    buggy.hp = buggy.max_hp - 1
    evs = collect(w, 1.0)
    assert buggy.hp == buggy.max_hp and of(evs, "field_repaired")
    assert eng.order == "idle"
    # infantry / helicopters / enemies are not field-repaired
    heli = w.spawn_unit(0, "light_heli", T(10), T(12))
    heli.hp = 10
    foe = w.spawn_unit(1, "buggy", T(30), T(30))
    foe.hp = 10
    assert w.cmd_field_repair([eng.id], heli.id) == 0
    assert w.cmd_field_repair([eng.id], foe.id) == 0


def test_idle_engineers_repair_damaged_vehicles_nearby_on_their_own():
    w = arena()
    keep_alive(w)
    eng = w.spawn_unit(0, "engineer", T(10), T(10))
    tank = w.spawn_unit(0, "heavy", T(13), T(10))
    tank.hp = tank.max_hp - 30
    assert run_until(w, lambda: tank.hp >= tank.max_hp, 12.0)
    run(w, 0.1)
    assert eng.order == "idle"


def test_engineer_sabotage_destroys_a_building_after_five_seconds():
    w = arena()
    keep_alive(w)
    eng = w.spawn_unit(0, "engineer", T(10), T(10))
    disarm(eng)
    target = w.spawn_building(1, "refinery", 14, 9)
    assert w.smart_action([eng.id], target.x, target.y) == "sabotage"
    w.cmd_smart([eng.id], target.x, target.y)
    assert eng.order == "sabotage"
    evs = collect(w, 10.0, lambda: eng.sabotage_t > 0)
    started = of(evs, "sabotage_started")
    assert started and started[0]["building"] == target.id
    assert w.ability_state(eng.id)["sabotage"]["planting"]
    evs = collect(w, 4.8)
    assert target.alive and "Planting charge" in eng.status_text()
    evs = collect(w, 0.4)
    assert not target.alive
    sab = of(evs, "sabotage")[0]
    assert sab["destroyed"] and sab["role"] == "refinery" and sab["id"] == eng.id
    assert of(evs, "destroyed")[0]["by"] == 0
    assert eng.alive and eng.order == "idle"
    assert w.players[0].stats["buildings_killed"] == 1


def test_sabotage_only_damages_the_main_building_and_is_lost_when_interrupted():
    w = arena()
    keep_alive(w)
    eng = w.spawn_unit(0, "engineer", T(10), T(10))
    disarm(eng)
    hq = w.spawn_building(1, "main_building", 14, 9)
    disarm(hq)
    w.cmd_sabotage([eng.id], hq.id)
    assert run_until(w, lambda: eng.sabotage_t > 3.0, 15.0)
    w.cmd_move([eng.id], T(8), T(10))               # called away: the charge is lost
    assert eng.sabotage_t == 0.0 and eng.sabotage_id is None
    run(w, 3.0)
    assert hq.hp == hq.max_hp
    w.cmd_sabotage([eng.id], hq.id)
    evs = collect(w, 20.0, lambda: of(w._events, "sabotage"))
    evs += w.drain_events()
    sab = of(evs, "sabotage")[0]
    assert not sab["destroyed"] and hq.alive
    assert hq.hp == pytest.approx(hq.max_hp * 0.6, abs=1.0)
    # own buildings / engineers of the owner cannot be sabotaged
    own = w.spawn_building(0, "barracks", 30, 30)
    assert w.cmd_sabotage([eng.id], own.id) == 0


def test_a_mixed_group_splits_sabotage_and_attack_on_right_click():
    w = arena()
    keep_alive(w)
    eng = w.spawn_unit(0, "engineer", T(10), T(10))
    sol = w.spawn_unit(0, "soldier", T(10), T(11))
    tank = w.spawn_unit(0, "heavy", T(10), T(13))
    target = w.spawn_building(1, "barracks", 20, 9)
    assert w.smart_action([sol.id, eng.id], target.x, target.y) == "sabotage"
    assert w.smart_action([sol.id], target.x, target.y) == "attack"
    w.cmd_smart([eng.id, sol.id, tank.id], target.x, target.y)
    assert eng.order == "sabotage" and sol.order == "attack" and tank.order == "attack"
    # engineers in a group on an own damaged vehicle repair it, the rest moves
    truck = w.spawn_unit(0, "harvester", T(10), T(15))
    truck.hp = 300
    w.cmd_smart([eng.id, sol.id], truck.x, truck.y)
    assert eng.order == "field_repair" and sol.order == "move"


def test_sabotage_needs_the_building_to_be_visible():
    w = arena(fog=True)
    keep_alive(w)
    eng = w.spawn_unit(0, "engineer", T(10), T(10))
    hidden = w.spawn_building(1, "barracks", 40, 40)
    run(w, 0.5)
    assert w.cmd_sabotage([eng.id], hidden.id) == 0


# ---------------------------------------------------------------------------
# B4: sidearms
# ---------------------------------------------------------------------------

def test_engineer_and_medic_carry_a_weak_sidearm():
    w = arena()
    keep_alive(w)
    for role in ("engineer", "medic"):
        u = w.spawn_unit(0, role, T(10), T(10 + (role == "medic") * 10))
        assert u.armed and u.weapons[0].id == "sidearm"
        foe = w.spawn_unit(1, "soldier", T(13), u.y)
        disarm(foe)
        hp0 = foe.hp
        assert run_until(w, lambda: foe.hp < hp0, 3.0)
        per_shot = hp0 - foe.hp
        rifle = data.WEAPONS["rifle"].damage
        assert per_shot == pytest.approx(rifle * 0.4, rel=0.05)


# ---------------------------------------------------------------------------
# B5: crushing
# ---------------------------------------------------------------------------

def test_heavy_vehicles_crush_enemy_infantry_but_not_their_own():
    w = arena()
    keep_alive(w)
    tank = w.spawn_unit(0, "heavy", T(10), T(10))
    disarm(tank)
    foe = w.spawn_unit(1, "soldier", T(14), T(10))
    disarm(foe)
    sniper = w.spawn_unit(1, "sniper", T(18), T(10))
    disarm(sniper)
    friend = w.spawn_unit(0, "soldier", T(22), T(10))
    disarm(friend)
    run(w, 1.0)
    assert sniper.hidden
    w.cmd_move([tank.id], T(26), T(10))
    evs = collect(w, 20.0, lambda: not tank.moving)
    crush = of(evs, "crush")
    assert {e["victim"] for e in crush} == {foe.id, sniper.id}
    assert all(e["id"] == tank.id and e["pid"] == 0 for e in crush)
    assert not foe.alive and not sniper.alive and friend.alive
    assert tank.kills == 2


def test_standing_or_light_vehicles_crush_nobody():
    w = arena()
    keep_alive(w)
    tank = w.spawn_unit(0, "heavy", T(10), T(10))
    disarm(tank)
    foe = w.spawn_unit(1, "soldier", T(10) + 5, T(10))
    disarm(foe)
    run(w, 1.0)
    assert foe.alive                                   # it is pushed aside, not crushed
    buggy = w.spawn_unit(0, "buggy", T(10), T(20))
    disarm(buggy)
    foe2 = w.spawn_unit(1, "soldier", T(14), T(20))
    disarm(foe2)
    w.cmd_move([buggy.id], T(20), T(20))
    evs = collect(w, 5.0)
    assert foe2.alive and not of(evs, "crush")
    for role in ("bulldozer", "harvester", "heavy", "cannon_truck", "rocket_truck"):
        assert data.unit_def("raiders", role).crushes


# ---------------------------------------------------------------------------
# save games
# ---------------------------------------------------------------------------

def test_ground_state_survives_save_and_load():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(10), T(10))
    tank = w.spawn_unit(0, "heavy", T(10), T(14))
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    eng = w.spawn_unit(0, "engineer", T(30), T(30))
    disarm(eng)
    target = w.spawn_building(1, "barracks", 33, 29)
    w.cmd_sabotage([eng.id], target.id)
    assert run_until(w, lambda: eng.sabotage_t > 1.0, 10.0)
    w.cmd_fortify([tank.id], True)
    run(w, 1.0)
    assert sniper.hidden
    w.cmd_mark(sniper.id, T(24), T(20))
    truck.trophy_cd = 1.5
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    t2, k2, s2, e2 = (w2.get(i) for i in (truck.id, tank.id, sniper.id, eng.id))
    assert t2.fortified and t2.trophy_cd == 1.5
    assert k2.fortify_state == tank.fortify_state != ""
    assert k2.fortify_t == pytest.approx(tank.fortify_t)
    assert s2.hidden and s2.still_pos == sniper.still_pos and s2.still_t == sniper.still_t
    assert not w2.is_visible_to(s2, 1)
    assert w2.marks == w.marks
    assert e2.order == "sabotage" and e2.sabotage_t == pytest.approx(eng.sabotage_t)
    # the loaded game plays on identically
    run(w, 5.0)
    run(w2, 5.0)
    assert k2.fortified and tank.fortified
    assert not w2.get(target.id) and not w.get(target.id)


def test_old_saves_without_the_ground_fields_load():
    w = arena()
    keep_alive(w)
    tank = w.spawn_unit(0, "heavy", T(10), T(14))
    d = json.loads(json.dumps(w.to_dict()))
    for ed in d["entities"]:
        for k in ("fortify_state", "fortify_t", "trophy_cd", "hidden", "reveal_t",
                  "still_pos", "still_t", "sabotage_id", "sabotage_t"):
            ed.pop(k, None)
    d.pop("marks")
    w2 = World.from_dict(d)
    t2 = w2.get(tank.id)
    assert t2.fortify_state == "" and not t2.hidden and t2.still_t == 0.0
    assert w2.marks == []
    run(w2, 1.0)


def test_ground_state_passes_the_save_file_validation(tmp_path, monkeypatch):
    from wasteland import saveload
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    w = arena()
    keep_alive(w)
    fortified(w, "cannon_truck", T(10), T(10))
    sniper = w.spawn_unit(0, "sniper", T(20), T(20))
    eng = w.spawn_unit(0, "engineer", T(30), T(30))
    disarm(eng)
    w.cmd_sabotage([eng.id], w.spawn_building(1, "barracks", 33, 29).id)
    run(w, 3.0)
    w.cmd_mark(sniper.id, T(22), T(20))
    path = saveload.save_game(str(tmp_path / "ground.sav"), w, [])
    w2, _ais, _meta = saveload.load_game(path)
    assert w2.get(sniper.id).hidden and w2.marks == w.marks
    assert w2.get(eng.id).order == "sabotage"
