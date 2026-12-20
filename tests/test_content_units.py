"""Content update: heavy helicopter (transport / bomber) and rocket truck (salvo)."""
import math

import pytest

from salvo_helpers import spawn_screamer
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


def disarm(*units):
    for u in units:
        u.weapons, u.cooldowns = [], []


def events(w, etype):
    return [e for e in w.drain_events() if e["type"] == etype]


# ---------------------------------------------------------------------------
# heavy helicopter: transport
# ---------------------------------------------------------------------------

def test_transport_round_trip():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(5), T(5))
    tank = w.spawn_unit(0, "heavy", T(15), T(10))
    tank.hp = 500.0
    heli.heli_mode = "transport"  # switching needs a heliport (10.1)
    assert w.smart_action([heli.id], tank.x, tank.y) == "pickup"
    w.cmd_smart([heli.id], tank.x, tank.y)
    assert heli.order == "pickup" and heli.carry_target_id == tank.id
    assert run_until(w, lambda: heli.carried is not None, 15)
    # the vehicle left the battlefield but is kept (same object, same id)
    assert heli.carried is tank and heli.carried_id == tank.id and tank.carried_by == heli.id
    assert w.get(tank.id) is None and tank not in w.units_of(0)
    assert w.carrier_of(tank.id) is heli and w.carried_units(0) == [tank]
    assert w.entities_in_radius(heli.x, heli.y, 50) == [heli]
    ev = events(w, "pickup")
    assert ev and ev[0]["id"] == heli.id and ev[0]["unit"] == tank.id and ev[0]["role"] == "heavy"
    assert w.ability_state(heli.id)["heli"]["carrying"] == "heavy"
    # carrying: cannot switch to bomber, cannot bomb
    w.cmd_set_heli_mode([heli.id], "bomber")
    assert heli.heli_mode == "transport"
    assert not w.can_set_heli_mode(heli.id, "bomber")[0]
    assert w.cmd_bomb([heli.id], T(40), T(40)) == 0
    assert heli.status_text() == "Hovering with cargo"     # not "Idle"
    # the carried vehicle cannot be targeted: a rifleman (ground only) right
    # below the helicopter finds nothing to shoot
    rifle = w.spawn_unit(1, "soldier", heli.x + 20, heli.y)
    run(w, 1)
    assert w.find_target(rifle) is None and rifle.target_id is None
    w.kill(rifle)
    # right-click on the ground: a loaded Atlas just flies there (no unload)
    assert w.smart_action([heli.id], T(30), T(30)) == "move"
    w.cmd_smart([heli.id], T(30), T(30))
    assert heli.order == "move" and heli.carried is tank
    # the unload order (UNLOAD button / AI): fly there and set the vehicle down
    w.cmd_unload([heli.id], T(30), T(30))
    assert heli.order == "unload" and heli.status_text() == "Flying to drop zone"
    assert run_until(w, lambda: heli.carried is None, 20)
    assert w.get(tank.id) is tank and tank.carried_by is None and tank.z == 0.0
    assert math.hypot(tank.x - T(30), tank.y - T(30)) < 2
    assert tank.hp == 500.0 and tank.order == "idle"
    assert w.passable_px(tank.x, tank.y)
    ev = events(w, "unload")
    assert ev and ev[0]["unit"] == tank.id
    run(w, 2)
    assert tank.alive and heli.z == pytest.approx(data.HELI_ALTITUDE)


def test_transport_only_lifts_own_ground_vehicles():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(5), T(5))
    w.cmd_set_heli_mode([heli.id], "transport")
    soldier = w.spawn_unit(0, "soldier", T(8), T(5))
    other_heli = w.spawn_unit(0, "light_heli", T(8), T(8))
    enemy = w.spawn_unit(1, "buggy", T(12), T(5))
    disarm(enemy)
    for t in (soldier, other_heli, enemy):
        assert not w.can_lift(heli, t)
        assert not w.cmd_pickup([heli.id], t.id)
    assert w.smart_action([heli.id], soldier.x, soldier.y) == "move"
    # bomber mode cannot lift either
    buggy = w.spawn_unit(0, "buggy", T(10), T(10))
    w.cmd_set_heli_mode([heli.id], "bomber")
    assert not w.cmd_pickup([heli.id], buggy.id)


def test_unload_finds_a_free_passable_spot():
    w = arena()
    m = w.map
    from wasteland.mapgen import WATER
    for y in range(18, 23):
        for x in range(18, 23):
            m.tiles[y * m.width + x] = WATER
    w.refresh_terrain()
    heli = w.spawn_unit(0, "heavy_heli", T(5), T(5))
    heli.heli_mode = "transport"  # switching needs a heliport (10.1)
    buggy = w.spawn_unit(0, "buggy", T(6), T(5))
    assert w.cmd_pickup([heli.id], buggy.id)
    assert run_until(w, lambda: heli.carried is not None, 10)
    blocker = w.spawn_unit(0, "harvester", T(17), T(20))
    w.cmd_unload([heli.id], T(20), T(20))          # middle of the lake
    assert run_until(w, lambda: heli.carried is None, 25)
    assert w.passable_px(buggy.x, buggy.y)
    assert math.hypot(buggy.x - blocker.x, buggy.y - blocker.y) > 12


def test_vehicle_dies_with_its_helicopter():
    w = arena()
    w.spawn_building(1, "power_plant", 40, 40)
    heli = w.spawn_unit(0, "heavy_heli", T(5), T(5))
    heli.heli_mode = "transport"  # switching needs a heliport (10.1)
    buggy = w.spawn_unit(0, "buggy", T(6), T(5))
    w.cmd_pickup([heli.id], buggy.id)
    assert run_until(w, lambda: heli.carried is not None, 10)
    w.drain_events()
    lost = w.players[0].stats["units_lost"]
    w.damage(heli, 10000, 1, None)
    assert not heli.alive and not buggy.alive
    assert w.players[0].stats["units_lost"] == lost + 2
    destroyed = [e for e in w.drain_events() if e["type"] == "destroyed"]
    assert {e["id"] for e in destroyed} == {heli.id, buggy.id}
    assert all(e["by"] == 1 for e in destroyed)


def test_heavy_heli_counts_as_armed_for_victory():
    w = arena()
    w.spawn_unit(0, "heavy_heli", T(5), T(5))
    w.spawn_unit(1, "soldier", T(40), T(40))
    run(w, 0.5)
    assert not w.game_over


# ---------------------------------------------------------------------------
# heavy helicopter: bomber
# ---------------------------------------------------------------------------

def bomber_world():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    pad = w.spawn_building(0, "heliport", 5, 5)
    heli = w.spawn_unit(0, "heavy_heli", T(6), T(6))
    fac = w.spawn_building(1, "vehicle_factory", 30, 10)
    w.spawn_building(1, "power_plant", 40, 40)
    return w, pad, heli, fac


def test_bomb_run_drops_six_bombs_in_a_line_and_damages_the_target():
    w, pad, heli, fac = bomber_world()
    assert heli.heli_mode == "bomber" and heli.bombs == 6
    assert w.smart_action([heli.id], fac.x, fac.y) == "bomb"
    w.cmd_smart([heli.id], fac.x, fac.y)
    assert heli.order == "bomb" and heli.bomb_target_id == fac.id
    assert run_until(w, lambda: heli.bombs == 0, 25)
    run(w, data.BOMB_FALL_TIME + 0.2)
    ev = w.drain_events()
    drops = [e for e in ev if e["type"] == "bomb_drop"]
    assert len(drops) == 6 and [e["index"] for e in drops] == list(range(6))
    pts = [(e["tx"], e["ty"]) for e in drops]
    # evenly spaced on one straight line through the target centre
    sp = data.unit_def("coalition", "heavy_heli").bomb_load.spacing_px
    for a, b in zip(pts, pts[1:]):
        assert math.hypot(b[0] - a[0], b[1] - a[1]) == pytest.approx(sp, abs=0.01)
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    for (x, y) in pts:
        cross = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        assert abs(cross) / math.hypot(x1 - x0, y1 - y0) < 0.01
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    assert math.hypot(cx - fac.x, cy - fac.y) < 2
    explodes = [e for e in ev if e["type"] == "bomb_explode"]
    impacts = [e for e in ev if e["type"] == "impact" and e["warhead"] == "bomb"]
    assert len(explodes) == 6 and len(impacts) == 6
    bomb = data.WEAPONS["heavy_bomb"]
    assert fac.max_hp - fac.hp >= 4 * bomb.damage      # most of the line hits the building
    assert not any(p.alive for p in w.projectiles)


def test_bombs_hit_ground_units_with_splash_but_never_aircraft():
    w, pad, heli, fac = bomber_world()
    target = w.spawn_unit(1, "heavy", T(25), T(25))
    near = w.spawn_unit(1, "cannon_truck", T(25) + 30, T(25))
    air = w.spawn_unit(1, "light_heli", T(25), T(25))
    friend = w.spawn_unit(0, "buggy", T(25), T(25) + 30)
    disarm(target, near, air, friend)
    w.cmd_attack([heli.id], target.id)               # attack on a ground unit = bomb run
    assert heli.order == "bomb"
    assert run_until(w, lambda: heli.bombs == 0, 25)
    run(w, 1.0)
    assert target.hp < target.max_hp and near.hp < near.max_hp
    assert air.hp == air.max_hp and friend.hp == friend.max_hp
    # aircraft cannot be bombed: right-click on one only moves there
    air2 = w.spawn_unit(1, "light_heli", T(40), T(10))
    disarm(air2)
    assert w.cmd_bomb([heli.id], air2.x, air2.y, air2.id) == 0


def test_empty_bomber_returns_reloads_and_cannot_bomb_meanwhile():
    w, pad, heli, fac = bomber_world()
    w.cmd_bomb([heli.id], T(25), T(25))             # ground spot
    assert run_until(w, lambda: heli.bombs == 0, 25)
    assert heli.order == "rearm" and heli.rearm_id == pad.id
    st = w.ability_state(heli.id)["heli"]
    assert st["bombs"] == 0 and st["max_bombs"] == 6 and not st["can_bomb"]
    assert w.cmd_bomb([heli.id], fac.x, fac.y, fac.id) == 0
    assert w.smart_action([heli.id], fac.x, fac.y) != "bomb"
    assert run_until(w, lambda: heli.rearm_state == "reloading", 20)
    assert heli.dock_id == pad.id and pad.docked_id == heli.id
    assert run_until(w, lambda: heli.z <= data.PAD_ALTITUDE + 0.01, 3)
    assert 0.0 <= heli.reload < 1.0
    reload_s = data.unit_def("coalition", "heavy_heli").bomb_load.reload
    t0 = w.time
    assert run_until(w, lambda: heli.bombs == 6, reload_s + 2)
    assert w.time - t0 == pytest.approx(reload_s, abs=0.2)
    ev = [e for e in w.drain_events() if e["type"] == "reloaded"]
    assert ev and ev[0]["id"] == heli.id and ev[0]["ability"] == "bomb"
    assert pad.docked_id is None and heli.reload == 0.0
    run(w, 3)
    assert heli.z == pytest.approx(data.HELI_ALTITUDE)
    assert w.cmd_bomb([heli.id], fac.x, fac.y, fac.id) == 1


def test_bomber_hovers_without_heliport_and_rearms_once_one_exists():
    w, pad, heli, fac = bomber_world()
    heli.bombs = 0
    w.kill(pad)
    w.cmd_rearm([heli.id])
    run(w, 2)
    assert heli.order == "rearm" and heli.rearm_state == "no_pad"
    assert heli.bombs == 0
    assert "No heliport" in heli.status_text()
    pad2 = w.spawn_building(0, "heliport", 12, 12)
    assert run_until(w, lambda: heli.bombs == 6, 30)
    # an idle, empty bomber goes home on its own
    heli.bombs = 2
    heli.clear_orders(w)
    assert run_until(w, lambda: heli.order == "rearm", 1.0)
    assert heli.rearm_id == pad2.id


def test_heliport_destroyed_while_reloading():
    w, pad, heli, fac = bomber_world()
    heli.bombs = 0
    w.cmd_rearm([heli.id])
    assert run_until(w, lambda: heli.rearm_state == "reloading", 10)
    run(w, 3)
    w.kill(pad)
    run(w, 1.5)
    assert heli.order == "rearm" and heli.rearm_state == "no_pad"
    assert heli.reload == 0.0 and heli.dock_id is None
    assert heli.z > data.PAD_ALTITUDE


def test_mode_switch_is_refused_during_a_bomb_run():
    # feature update 3: the mode is switched on a heliport only (10.1)
    w, pad, heli, fac = bomber_world()
    w.cmd_bomb([heli.id], fac.x, fac.y, fac.id)
    run(w, 0.5)
    assert w.cmd_set_heli_mode([heli.id], "transport") == 0
    assert heli.order == "bomb" and heli.heli_mode == "bomber" and heli.bombs == 6


# ---------------------------------------------------------------------------
# rocket truck
# ---------------------------------------------------------------------------

def test_rocket_truck_guided_rockets_hit_air_and_ground():
    w = arena()
    truck = spawn_screamer(w, 0, T(10), T(10))
    heli = w.spawn_unit(1, "light_heli", T(15), T(10))
    disarm(heli)
    assert run_until(w, lambda: heli.hp < heli.max_hp, 4)
    gr = data.WEAPONS["guided_rocket"]
    assert heli.max_hp - heli.hp == pytest.approx(gr.damage * data.damage_multiplier("rocket", "air")
                                                      * data.unit_def("raiders", "rocket_truck").damage_mult)
    w.kill(heli)
    tank = w.spawn_unit(1, "cannon_truck", T(10), T(16))
    disarm(tank)
    assert run_until(w, lambda: tank.hp < tank.max_hp, 5)
    shots = [e for e in w.drain_events() if e["type"] == "shot"]
    assert shots and all(e["weapon"] == "guided_rocket" for e in shots)


def test_salvo_damages_an_area_then_reloads():
    w = arena()
    truck = spawn_screamer(w, 0, T(10), T(10))
    group = [w.spawn_unit(1, "soldier", T(20) + dx * 12, T(10) + dy * 12)
             for dx in range(3) for dy in range(3)]
    disarm(*group)
    assert w.can_salvo(truck.id) == (True, "")
    assert w.cmd_salvo([truck.id], T(20) + 12, T(10) + 12) == 1
    assert truck.order == "salvo" and w.ability_state(truck.id)["salvo"]["ready"] is False
    assert run_until(w, lambda: truck.order != "salvo", 5)
    run(w, 3)
    ev = w.drain_events()
    salvo = [e for e in ev if e["type"] == "salvo"]
    shots = [e for e in ev if e["type"] == "shot" and e["weapon"] == "salvo_rocket"]
    assert len(salvo) == 1 and salvo[0]["count"] == 8 and len(shots) == 8
    sd = data.unit_def("raiders", "rocket_truck").salvo
    for e in shots:      # scattered over the area
        assert math.hypot(e["tx"] - (T(20) + 12), e["ty"] - (T(10) + 12)) <= sd.scatter_px + 1
    assert len({(round(e["tx"]), round(e["ty"])) for e in shots}) > 4
    dead = sum(1 for g in group if not g.alive)
    hurt = sum(1 for g in group if g.alive and g.hp < g.max_hp)
    # (about half of a squad dies on average; this seed's scatter kills fewer)
    assert dead >= 2 and dead + hurt >= 7
    # long reload, shown as a cooldown
    ok, reason = w.can_salvo(truck.id)
    assert not ok and "Reloading" in reason
    st = w.ability_state(truck.id)["salvo"]
    assert 0.0 < st["progress"] < 1.0 and st["cooldown"] > sd.reload - 5
    assert w.cmd_salvo([truck.id], T(20), T(10)) == 0
    assert run_until(w, lambda: truck.salvo_cooldown == 0.0, sd.reload)
    ev = [e for e in w.drain_events() if e["type"] == "reloaded"]
    assert ev and ev[0]["ability"] == "salvo" and ev[0]["id"] == truck.id
    assert w.can_salvo(truck.id)[0]


def test_salvo_is_ground_only():
    w = arena()
    truck = spawn_screamer(w, 0, T(10), T(10))
    disarm(truck)                                   # only the salvo shoots
    heli = w.spawn_unit(1, "light_heli", T(18), T(10))
    tank = w.spawn_unit(1, "heavy", T(18), T(10))
    disarm(heli, tank)
    w.cmd_salvo([truck.id], T(18), T(10))
    assert run_until(w, lambda: truck.order != "salvo", 5)
    run(w, 3)
    assert heli.hp == heli.max_hp and tank.hp < tank.max_hp


def test_salvo_out_of_range_drives_into_range_first():
    w = arena()
    truck = spawn_screamer(w, 0, T(5), T(5))
    sd = truck.defn.salvo
    tx, ty = T(5) + sd.range_px + 8 * TILE, T(5)
    w.cmd_salvo([truck.id], tx, ty)
    run(w, 1)
    assert truck.moving and truck.salvo_left == sd.count
    assert w.ability_state(truck.id)["salvo"]["moving"]
    assert "range" in truck.status_text()
    assert run_until(w, lambda: truck.salvo_left < sd.count, 20)
    assert math.hypot(tx - truck.x, ty - truck.y) <= sd.range_px
    assert truck.salvo_cooldown > 0


def test_interrupted_salvo_is_spent():
    w = arena()
    truck = spawn_screamer(w, 0, T(10), T(10))
    w.cmd_salvo([truck.id], T(18), T(10))
    assert run_until(w, lambda: 0 < truck.salvo_left < 6, 3)
    w.cmd_stop([truck.id])
    assert truck.order == "idle" and truck.salvo_cooldown > 0
    assert not w.can_salvo(truck.id)[0]
