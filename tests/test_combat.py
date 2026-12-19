"""Combat scenarios for the simulation (wasteland.world / wasteland.entities)."""
import math

import pytest

from wasteland import data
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


def T(t):
    return t * TILE + TILE / 2


def test_soldiers_shoot_each_other_with_correct_damage():
    w = arena()
    a = w.spawn_unit(0, "soldier", T(20), T(20))
    b = w.spawn_unit(1, "soldier", T(24), T(20))
    hp_b = b.hp
    assert run_until(w, lambda: b.hp < hp_b, 2.0)
    rifle = data.WEAPONS["rifle"]
    assert hp_b - b.hp == pytest.approx(rifle.damage * data.damage_multiplier("mg", "infantry"))
    shots = [e for e in w.drain_events() if e["type"] == "shot"]
    assert shots and {"x", "y", "tx", "ty", "weapon", "owner", "z"} <= set(shots[0])
    assert a.target_id == b.id and b.target_id == a.id


@pytest.mark.parametrize("weapon,armor_role", [
    ("truck_cannon", "heavy"), ("buggy_mg", "cannon_truck"), ("rocket_launcher", "buggy"),
    ("aa_cannon", "soldier"), ("heavy_cannon", "aa_jeep")])
def test_damage_multipliers_applied(weapon, armor_role):
    w = arena()
    shooter = w.spawn_unit(0, "bulldozer", T(10), T(10))  # unarmed: only our shot counts
    target = w.spawn_unit(1, armor_role, T(13), T(10))
    target.weapons, target.cooldowns = [], []
    wd = data.WEAPONS[weapon]
    hp0 = target.hp
    w.fire(shooter, wd, target)
    assert run_until(w, lambda: not w.projectiles, 2.0)
    expected = wd.damage * wd.burst * data.damage_multiplier(wd.warhead, target.armor)
    assert hp0 - target.hp == pytest.approx(expected)


def test_splash_damage_falls_off_and_spares_friends():
    w = arena()
    # unarmed units only, so the single shot is the only source of damage
    # (medics carry a sidearm since feature update 3: disarmed here)
    shooter = w.spawn_unit(0, "bulldozer", T(10), T(10))
    target = w.spawn_unit(1, "harvester", T(14), T(10))
    # just outside the soft-separation distance, inside the 16 px splash
    near = w.spawn_unit(1, "medic", T(14) + 15.4, T(10))
    far = w.spawn_unit(1, "harvester", T(14) + 40, T(10))
    friend = w.spawn_unit(0, "medic", T(14), T(10) - 15.4)
    for u in (near, friend):
        u.weapons, u.cooldowns = [], []
    hp = near.hp
    wd = data.WEAPONS["truck_cannon"]
    w.fire(shooter, wd, target)
    assert run_until(w, lambda: not w.projectiles, 2.0)
    full = wd.damage * data.damage_multiplier("cannon", target.armor)
    assert target.hp == pytest.approx(target.max_hp - full)
    # linear falloff inside the 16 px splash radius
    assert 0 < hp - near.hp < full
    assert far.hp == far.max_hp
    assert friend.hp == friend.max_hp


def test_ground_only_weapons_never_target_aircraft():
    w = arena()
    heli = w.spawn_unit(1, "light_heli", T(20), T(20))
    # (passive: since v8 the Hawk would pick off the soldier first, section 14)
    heli.weapons, heli.cooldowns = [], []
    shooters = [w.spawn_unit(0, r, T(18) + i * 10, T(22)) for i, r in
                enumerate(["soldier", "cannon_truck", "heavy"])]   # (the buggy's MG hits air since PR 26)
    run(w, 3.0)
    assert heli.hp == heli.max_hp
    for s in shooters:
        assert s.target_id is None
    # explicit attack order on an aircraft -> those units just move toward it
    w.cmd_attack([s.id for s in shooters], heli.id)
    assert all(s.order == "move" for s in shooters)


def test_aa_jeep_kills_helicopter_and_also_hits_ground():
    w = arena()
    jeep = w.spawn_unit(0, "aa_jeep", T(20), T(20))
    heli = w.spawn_unit(1, "light_heli", T(24), T(20))
    assert heli.z == data.HELI_ALTITUDE
    assert run_until(w, lambda: not heli.alive, 20.0)
    ev = w.drain_events()
    d = [e for e in ev if e["type"] == "destroyed" and e["id"] == heli.id]
    assert d and d[0]["by"] == 0 and d[0]["kind"] == "unit"
    assert any(e["type"] == "explosion" and e["air"] for e in ev)
    assert w.players[0].stats["units_killed"] == 1
    assert w.players[1].stats["units_lost"] == 1
    buggy = w.spawn_unit(1, "buggy", T(24), T(20))
    assert run_until(w, lambda: buggy.hp < buggy.max_hp, 3.0)


def test_helicopter_attacks_ground_units():
    w = arena()
    heli = w.spawn_unit(0, "light_heli", T(10), T(10))
    sol = w.spawn_unit(1, "soldier", T(25), T(10))
    w.cmd_attack([heli.id], sol.id)
    assert run_until(w, lambda: not sol.alive, 20.0)
    assert heli.z == data.HELI_ALTITUDE


def test_main_building_cannon_shoots_ground_and_air():
    w = arena()
    hq = w.spawn_building(0, "main_building", 20, 20)
    heli = w.spawn_unit(1, "light_heli", hq.x + 6 * TILE, hq.y)
    w.cmd_stop([heli.id])
    assert run_until(w, lambda: heli.hp < heli.max_hp, 3.0)
    w.kill(heli)
    buggy = w.spawn_unit(1, "buggy", hq.x, hq.y + 6 * TILE)
    assert run_until(w, lambda: buggy.hp < buggy.max_hp, 3.0)
    assert hq.target_id == buggy.id


def test_light_tower_fires_without_power():
    # feature update 3: the light tower needs no energy (power 0)
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)            # +40 power
    tower = w.spawn_building(0, "light_tower", 20, 20)    # 0 power
    w.spawn_building(0, "vehicle_factory", 30, 5)         # -40 power
    w.spawn_building(0, "heliport", 40, 5)                # -30 power -> low power
    enemy = w.spawn_unit(1, "soldier", tower.x + 4 * TILE, tower.y)
    w.update(SIM_DT)
    assert w.players[0].power_consumed == 70 and w.players[0].low_power
    assert run_until(w, lambda: enemy.hp < enemy.max_hp, 3.0)


def test_idle_unit_retaliates_and_chases_on_leash():
    w = arena()
    sol = w.spawn_unit(0, "soldier", T(20), T(20))
    rocket = w.spawn_unit(1, "rocket_soldier", T(25) + 10, T(20))  # outranges the rifle
    w.cmd_attack([rocket.id], sol.id)
    assert run_until(w, lambda: sol.hp < sol.max_hp, 5.0)
    w.update(SIM_DT)
    assert sol.target_id == rocket.id
    # the soldier closes in and kills the rocket soldier (weak vs infantry)
    assert run_until(w, lambda: not rocket.alive or not sol.alive, 30.0)
    assert sol.alive and not rocket.alive
    # ...then walks back toward its post
    run(w, 6.0)
    assert math.hypot(sol.x - T(20), sol.y - T(20)) < 2 * TILE


def test_turreted_units_fire_while_moving():
    w = arena()
    buggy = w.spawn_unit(0, "buggy", T(5), T(20))
    sol = w.spawn_unit(1, "soldier", T(15), T(23))
    w.cmd_move([buggy.id], T(30), T(20))
    assert run_until(w, lambda: sol.hp < sol.max_hp, 10.0)
    assert buggy.order == "move"


def test_medic_heals_damaged_infantry():
    w = arena()
    medic = w.spawn_unit(0, "medic", T(10), T(10))
    sol = w.spawn_unit(0, "soldier", T(13), T(10))
    sol.hp = 20
    assert run_until(w, lambda: sol.hp >= sol.max_hp, 15.0)
    assert medic.order in ("idle", "heal")
    # right-click with a medic on damaged infantry -> heal order
    sol.hp = 30
    far = w.spawn_unit(0, "soldier", T(30), T(30))
    far.hp = 10
    w.cmd_smart([medic.id], far.x, far.y)
    assert medic.order == "heal" and medic.heal_id == far.id


def test_fog_of_war_visibility_and_targeting():
    w = arena(fog=True)
    sol = w.spawn_unit(0, "soldier", T(10), T(10))
    tower = w.spawn_building(1, "light_tower", 40, 40)
    run(w, 0.5)
    assert not w.is_visible_to(tower, 0)
    assert w.is_visible_to(sol, 0)
    p0 = w.players[0]
    W = w.map.width
    assert p0.visible[10 * W + 10] == 1 and p0.explored[10 * W + 10] == 1
    assert p0.visible[40 * W + 40] == 0
    # right-click on something we can't see is just a move
    w.cmd_smart([sol.id], tower.x, tower.y)
    assert sol.order == "move"
    run(w, 1.0)
    # explored stays after the unit leaves
    w.kill(sol)
    run(w, 0.5)
    assert p0.visible[10 * W + 10] == 0 and p0.explored[10 * W + 10] == 1


def test_no_fog_everything_visible():
    w = arena(fog=False)
    b = w.spawn_building(1, "barracks", 50, 50)
    run(w, 0.3)
    assert w.is_visible_to(b, 0)
    assert all(v == 1 for v in w.players[0].explored)


def test_smart_right_click_attacks_enemy():
    w = arena()
    tanks = [w.spawn_unit(0, "cannon_truck", T(10) + i * 30, T(10)) for i in range(3)]
    dozer = w.spawn_unit(0, "bulldozer", T(10), T(12))
    enemy = w.spawn_building(1, "barracks", 20, 10)
    w.cmd_smart([t.id for t in tanks] + [dozer.id], enemy.x, enemy.y)
    assert all(t.order == "attack" and t.target_id == enemy.id for t in tanks)
    # section 13 (I2): a bulldozer rams an enemy building it is sent at
    assert dozer.order == "ram" and dozer.target_id == enemy.id
    assert run_until(w, lambda: not enemy.alive, 60.0)
    ev = w.drain_events()
    assert any(e["type"] == "destroyed" and e["kind"] == "building" for e in ev)
    assert any(e["type"] == "explosion" and e["size"] == "large" for e in ev)
    # footprint is free again
    assert w.ground_passable(20, 10) and w.building_grid[10 * w.map.width + 20] == 0


def test_under_attack_event_is_throttled():
    w = arena()
    hq = w.spawn_building(0, "main_building", 20, 20)
    for i in range(3):
        w.spawn_unit(1, "rocket_soldier", hq.x + 7 * TILE, hq.y + i * 12)
    run(w, 6.0)
    alerts = [e for e in w.drain_events() if e["type"] == "under_attack" and e["pid"] == 0]
    assert len(alerts) == 1


def test_victory_when_enemy_has_nothing_left():
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    e1 = w.spawn_unit(1, "soldier", T(40), T(40))
    run(w, 0.2)
    assert w.winner is None
    w.kill(e1, 0)
    w.update(SIM_DT)
    assert w.winner == 0 and w.players[1].defeated
    assert any(e["type"] == "game_over" and e["winner"] == 0 for e in w.drain_events())
    w.update(SIM_DT)
    assert not any(e["type"] == "game_over" for e in w.drain_events())


def test_veterancy_after_kills():
    w = arena()
    buggy = w.spawn_unit(0, "buggy", T(10), T(10))
    for i in range(3):
        s = w.spawn_unit(1, "soldier", T(13), T(10) + i * 8)
        s.hp = 1
    assert run_until(w, lambda: buggy.kills >= 3, 10.0)
    assert buggy.veterancy == 1 and buggy.damage_mult > 1.0
