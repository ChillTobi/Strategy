"""Feature update 3, part 2: air and abilities (ARCHITECTURE.md section 10).

Hawk ammunition and air targets, the ATTACK command (attack / attack-move,
bomber semantics of the right-click), heavy helicopter mode switching on the
heliport only, landing (one slot per heliport with a queue), the com station
recon and the recon scanner drop, plus their save games.
"""
import json
import math

import pytest

from wasteland import data
from wasteland.entities import LAND_CLAIM_PX
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import HEIGHT_SCALE, SIM_DT, TILE
from wasteland.world import World


def arena(fog=False, seed=11, size="small"):
    """Empty world (no start entities) whose terrain is flattened to DIRT.  Generator 7: a
    generator 8 map keeps its scenery (dunes, wrecks: slower ground) below the paint."""
    w = World(seed, size, fog_of_war=fog, _empty=True, generator=7)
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


def air_base(w, pid=0, pads=1):
    """Power plant (+100) and ``pads`` heliports in a row (keeps the player alive)."""
    w.spawn_building(pid, "power_plant", 2, 2)
    out = [w.spawn_building(pid, "heliport", 6 + 5 * i, 6) for i in range(pads)]
    w.update(SIM_DT)
    return out


def enemy_alive(w, pid=1):
    """A far away enemy building so that nobody wins by accident."""
    return w.spawn_building(pid, "power_plant", 50, 50)


def land(w, heli, pad, seconds=20):
    """Land ``heli`` on ``pad`` (cmd_land) and wait until it sits there."""
    assert w.cmd_land([heli.id], pad.id) == 1
    assert run_until(w, lambda: heli.landed and heli.z <= heli.target_altitude() + 0.01,
                     seconds)


# ---------------------------------------------------------------------------
# A1: Hawk ammunition and air targets
# ---------------------------------------------------------------------------

def test_hawk_shoots_aircraft():
    w = arena()
    enemy_alive(w)
    hawk = w.spawn_unit(0, "light_heli", T(10), T(10))
    w.spawn_building(0, "power_plant", 2, 2)
    foe = w.spawn_unit(1, "heavy_heli", T(13), T(10))
    assert hawk.can_attack(foe)
    hp0 = foe.hp
    run(w, 3)
    assert foe.hp < hp0                     # the idle Hawk engages aircraft on its own
    assert hawk.target_id == foe.id
    assert hawk.ammo < hawk.ammo_max


def test_every_shot_costs_ammo_and_an_empty_hawk_rearms_and_returns():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    hawk = w.spawn_unit(0, "light_heli", T(30), T(20))
    target = w.spawn_unit(1, "heavy", T(33), T(20))
    disarm(target)
    assert hawk.ammo == hawk.ammo_max == 40
    w.cmd_attack([hawk.id], target.id)
    run(w, 1.0)
    assert 0 < hawk.ammo < 40
    spot = None
    evs = []
    for _ in range(int(20 / SIM_DT)):
        w.update(SIM_DT)
        evs += w.drain_events()
        if hawk.order == "rearm":
            spot = hawk.rearm_return
            break
    assert of(evs, "ammo_empty") and hawk.ammo == 0
    assert spot is not None and math.hypot(spot[0] - T(33), spot[1] - T(20)) < 6 * TILE
    assert hawk.rearm_id == pad.id
    # empty: it does not fire any more
    shots = len(of(collect(w, 1.0), "shot"))
    assert shots == 0
    st = w.ability_state(hawk.id)["ammo"]
    assert st["ammo"] == 0 and st["max"] == 40
    evs = collect(w, 30, lambda: hawk.order != "rearm")
    landed = of(evs, "landed")
    assert landed and landed[0]["pad"] == pad.id
    rel = [e for e in of(evs, "reloaded") if e["id"] == hawk.id]
    assert rel and rel[0]["ability"] == "ammo"
    assert hawk.ammo == 40 and pad.docked_id is None
    # it flies back to where it ran dry
    assert hawk.order == "move" and hawk.goal == pytest.approx(spot)
    assert run_until(w, lambda: hawk.order == "idle" or hawk.target_id is not None, 20)


def test_ammo_reload_takes_its_time_and_is_slower_on_low_power():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    hawk.ammo = 3
    w.cmd_rearm([hawk.id])
    assert hawk.order == "rearm"
    assert run_until(w, lambda: hawk.rearm_state == "reloading"
                     and hawk.z <= data.PAD_ALTITUDE + 0.01, 20)
    t0 = w.time
    assert run_until(w, lambda: hawk.ammo == 40, 10)
    assert w.time - t0 == pytest.approx(data.unit_def("coalition", "light_heli").ammo_reload,
                                        abs=0.2)
    # low power: a third of the speed (section 114)
    hawk.ammo = 0
    w.players[0].oil = 0
    w.spawn_building(0, "com_station", 20, 2)
    w.spawn_building(0, "com_station", 23, 2)
    w.spawn_building(0, "com_station", 26, 2)
    w.update(SIM_DT)
    assert w.players[0].low_power
    hawk.ammo = 0
    w.cmd_land([hawk.id])
    assert run_until(w, lambda: hawk.landed, 20)
    t0 = w.time
    assert run_until(w, lambda: hawk.ammo == 40, 20)
    assert w.time - t0 == pytest.approx(
        data.unit_def("coalition", "light_heli").ammo_reload / data.LOW_POWER_RESUPPLY_FACTOR, abs=0.3)


def test_empty_hawk_without_heliport_hovers_and_waits():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    foe = w.spawn_unit(1, "buggy", T(23), T(20))
    disarm(foe)
    hawk.ammo = 1
    evs = collect(w, 5)
    assert hawk.ammo == 0 and hawk.order == "rearm" and hawk.rearm_state == "no_pad"
    assert hawk.status_text() == "No heliport to rearm"
    n = len(of(collect(w, 2), "shot"))
    assert n == 0
    pad = w.spawn_building(0, "heliport", 25, 25)
    assert run_until(w, lambda: hawk.ammo == 40, 30)
    assert hawk.rearm_return is None or hawk.order == "move"
    assert of(evs, "ammo_empty")


# ---------------------------------------------------------------------------
# A2: attack command, attack-move, bomber semantics
# ---------------------------------------------------------------------------

def test_attack_move_engages_enemies_on_the_way_and_arrives():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    enemy_alive(w)
    sq = [w.spawn_unit(0, "soldier", T(5), T(20 + i)) for i in range(3)]
    foe = w.spawn_unit(1, "soldier", T(18), T(22))
    disarm(foe)
    w.cmd_attack_move([u.id for u in sq], T(32), T(21))
    assert all(u.order == "attack_move" and u.attack_pos is not None for u in sq)
    assert run_until(w, lambda: not foe.alive, 40)
    assert run_until(w, lambda: all(u.order == "idle" for u in sq), 40)
    for u in sq:
        assert math.hypot(u.x - T(32), u.y - T(21)) < 3 * TILE


def test_attack_move_does_not_chase_far_off_the_route():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    enemy_alive(w)
    buggy = w.spawn_unit(0, "buggy", T(5), T(20))
    runner = w.spawn_unit(1, "buggy", T(15), T(24))
    disarm(runner)
    w.cmd_attack_move([buggy.id], T(40), T(20))
    assert run_until(w, lambda: buggy.target_id == runner.id, 10)
    runner.order = "move"
    runner.set_goal(w, T(15), T(50))          # flees far away from the route
    assert run_until(w, lambda: buggy.order == "idle", 60)
    assert math.hypot(buggy.x - T(40), buggy.y - T(20)) < 3 * TILE


def test_plain_move_never_bombs_and_attack_bombs():
    w = arena()
    (pad,) = air_base(w)
    heli = w.spawn_unit(0, "heavy_heli", T(10), T(15))
    fac = w.spawn_building(1, "vehicle_factory", 30, 10)
    # the user's bug: a right-click on ground in bomb mode must just move
    assert w.smart_action([heli.id], T(30), T(25)) == "move"
    w.cmd_smart([heli.id], T(30), T(25))
    assert heli.order == "move"
    evs = collect(w, 8)
    assert not of(evs, "bomb_drop") and heli.bombs == heli.bombs_max
    assert math.hypot(heli.x - T(30), heli.y - T(25)) < 4
    # right-click on an enemy: bomb run (unchanged)
    assert w.smart_action([heli.id], fac.x, fac.y) == "bomb"
    # ATTACK mode on ground: bomb run on the spot
    assert w.attack_action([heli.id], T(20), T(25)) == "bomb"
    assert w.cmd_attack_at([heli.id], T(20), T(25)) == "bomb"
    assert heli.order == "bomb" and heli.bomb_target == pytest.approx((T(20), T(25)))
    assert run_until(w, lambda: heli.bombs == 0, 20)


def test_attack_action_and_cmd_attack_at():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    tank = w.spawn_unit(0, "heavy", T(10), T(10))
    dozer = w.spawn_unit(0, "bulldozer", T(10), T(12))
    foe = w.spawn_unit(1, "buggy", T(20), T(10))
    air = w.spawn_unit(1, "light_heli", T(20), T(20))
    disarm(foe, air)
    assert w.attack_action([dozer.id], T(20), T(10)) == ""       # unarmed only
    assert w.attack_action([tank.id], foe.x, foe.y) == "attack"
    # section 13 (J1): ATTACK on the ground fires at the point (no attack-move)
    assert w.attack_action([tank.id], T(30), T(30)) == "attack_ground"
    ax, ay = air.x, air.y - air.z * HEIGHT_SCALE
    assert w.entity_at(ax, ay, visible_to=0) is air
    assert w.attack_action([tank.id], ax, ay) == ""     # cannot hit aircraft
    assert w.cmd_attack_at([tank.id, dozer.id], foe.x, foe.y) == "attack"
    assert tank.order == "attack" and tank.target_id == foe.id
    assert dozer.order == "idle"                       # cannot attack it: ignores the order
    assert w.cmd_attack_at([tank.id, dozer.id], T(30), T(30)) == "attack_ground"
    assert tank.order == "attack_ground" and dozer.order == "idle"
    assert w.ability_state(tank.id)["attack"]["ground"]
    assert w.ability_state(dozer.id)["attack"]["ram"]   # the blade (I2)
    # a bomber cannot hit aircraft: the ATTACK click on one is refused
    atlas = w.spawn_unit(0, "heavy_heli", T(5), T(5))
    assert w.attack_action([atlas.id], ax, ay) == ""
    assert w.attack_action([atlas.id], foe.x, foe.y) == "bomb"
    assert w.cmd_attack_at([atlas.id], foe.x, foe.y) == "bomb"
    assert atlas.order == "bomb" and atlas.bomb_target_id == foe.id


def test_attack_command_on_a_tower_holds_the_target():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    tower = w.spawn_building(0, "light_tower", 10, 10)
    near = w.spawn_unit(1, "soldier", T(13), T(10))
    other = w.spawn_unit(1, "buggy", T(10), T(14))
    disarm(near, other)
    w.cmd_attack([tower.id], other.id)
    assert tower.target_id == other.id
    run(w, 1.0)
    assert tower.target_id == other.id and other.hp < other.max_hp
    far = w.spawn_unit(1, "buggy", T(40), T(40))
    w.cmd_attack([tower.id], far.id)                  # out of range: ignored
    assert tower.target_id == other.id
    assert w.cmd_attack_at([tower.id], near.x, near.y) == "attack"
    assert tower.target_id == near.id


def test_attack_move_with_unarmed_units_and_fortified_ones():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    dozer = w.spawn_unit(0, "bulldozer", T(10), T(10))
    truck = w.spawn_unit(0, "cannon_truck", T(10), T(12))
    truck.fortify_state = "fortified"
    w.cmd_attack_move([dozer.id, truck.id], T(20), T(10))
    assert dozer.order == "move" and truck.order == "idle"


# ---------------------------------------------------------------------------
# A3: heavy helicopter mode switch only on the heliport, landing
# ---------------------------------------------------------------------------

def test_mode_switch_needs_a_landed_helicopter():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    heli = w.spawn_unit(0, "heavy_heli", T(20), T(20))
    ok, reason = w.can_set_heli_mode(heli.id, "transport")
    assert not ok and reason == "Land on a Heliport to switch mode"
    assert w.cmd_set_heli_mode([heli.id], "transport") == 0
    assert heli.heli_mode == "bomber"
    st = w.ability_state(heli.id)["heli"]
    assert not st["landed"] and not st["can_switch"]
    assert st["switch_reason"] == "Land on a Heliport to switch mode"
    land(w, heli, pad)
    assert heli.order == "land" and heli.rearm_state == "landed"
    assert w.ability_state(heli.id)["heli"]["can_switch"]
    w.drain_events()
    assert w.cmd_set_heli_mode([heli.id], "transport") == 1
    assert heli.heli_mode == "transport" and heli.bombs == 0
    assert of(w.drain_events(), "heli_mode")[0]["mode"] == "transport"
    run(w, 2)
    assert heli.landed                                # stays on the pad
    # back to bomber: the bombs are loaded on the pad (takes the reload time)
    assert w.cmd_set_heli_mode([heli.id], "bomber") == 1
    assert heli.bombs == 0 and heli.rearm_state == "reloading"
    assert "Reloading bombs" in heli.status_text()
    reload_s = data.unit_def("coalition", "heavy_heli").bomb_load.reload
    t0 = w.time
    assert run_until(w, lambda: heli.bombs == heli.bombs_max, reload_s + 2)
    assert w.time - t0 == pytest.approx(reload_s, abs=0.2)
    assert heli.landed and heli.rearm_state == "landed"


def test_no_bomb_mode_while_carrying_and_lift_off_on_orders():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    heli = w.spawn_unit(0, "heavy_heli", T(20), T(20))
    truck = w.spawn_unit(0, "cannon_truck", T(22), T(22))
    land(w, heli, pad)
    w.cmd_set_heli_mode([heli.id], "transport")
    w.cmd_pickup([heli.id], truck.id)
    assert heli.order == "pickup" and not heli.landed and pad.docked_id is None
    assert run_until(w, lambda: heli.carried is truck, 30)
    land(w, heli, pad)
    ok, reason = w.can_set_heli_mode(heli.id, "bomber")
    assert not ok and reason == "Unload the vehicle first"
    assert w.cmd_set_heli_mode([heli.id], "bomber") == 0
    # any order lifts it off the pad
    w.cmd_move([heli.id], T(30), T(30))
    assert pad.docked_id is None and not heli.landed
    run(w, 2)
    assert heli.z > data.PAD_ALTITUDE + 10


def test_right_click_on_own_heliport_lands():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    hawk = w.spawn_unit(0, "light_heli", T(25), T(20))
    tank = w.spawn_unit(0, "heavy", T(25), T(22))
    px, py = pad.pad_point()
    assert w.smart_action([hawk.id], px, py) == "land"
    w.cmd_smart([hawk.id, tank.id], px, py)
    assert hawk.order == "land" and hawk.rearm_id == pad.id
    assert tank.order == "move"
    assert run_until(w, lambda: hawk.rearm_state == "landed", 20)
    assert w.ability_state(hawk.id)["land"]["landed"]
    assert hawk.status_text() == "Landed"


def test_land_without_heliport():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    hawk = w.spawn_unit(0, "light_heli", T(25), T(20))
    w.drain_events()
    assert w.cmd_land([hawk.id]) == 1
    assert hawk.order == "land" and hawk.rearm_state == "no_pad"
    assert of(w.drain_events(), "no_rearm_pad")
    pad = w.spawn_building(0, "heliport", 10, 10)
    assert run_until(w, lambda: hawk.landed, 30)
    assert hawk.dock_id == pad.id
    # units without the ability are ignored
    tank = w.spawn_unit(0, "heavy", T(25), T(25))
    assert w.cmd_land([tank.id]) == 0 and tank.order == "idle"


# ---------------------------------------------------------------------------
# A4: one landing slot per heliport, queue
# ---------------------------------------------------------------------------

def test_one_heli_per_pad_others_queue_and_land_in_order():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    helis = [w.spawn_unit(0, "light_heli", T(30) + i * 40, T(20)) for i in range(3)]
    for h in helis:
        h.ammo = 0                       # all of them need to reload
    w.cmd_rearm([h.id for h in helis])
    assert all(h.order == "rearm" and h.rearm_id == pad.id for h in helis)
    order = []
    max_docked = 0
    for _ in range(int(60 / SIM_DT)):
        w.update(SIM_DT)
        docked = [h for h in helis if h.dock_id == pad.id]
        max_docked = max(max_docked, len(docked))
        for h in docked:
            if h.id not in order:
                order.append(h.id)
        waiting = [h for h in helis if h.rearm_state == "waiting"]
        for h in waiting:
            assert h.id in pad.pad_queue
            # hovering beside the pad, not on it
            if not h.moving:
                px, py = pad.pad_point()
                assert math.hypot(h.x - px, h.y - py) == pytest.approx(
                    data.LAND_HOVER_TILES * TILE, abs=TILE)
        if all(h.ammo == 40 for h in helis) and pad.docked_id is None:
            break
    assert max_docked == 1
    assert len(order) == 3 and all(h.ammo == 40 for h in helis)
    assert pad.pad_queue == []


def test_parked_heli_makes_room_for_a_waiting_one():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    parked = w.spawn_unit(0, "heavy_heli", T(15), T(15))
    land(w, parked, pad)
    assert parked.rearm_state == "landed"
    run(w, 2)
    assert parked.landed                      # nobody waits: it stays
    hawk = w.spawn_unit(0, "light_heli", T(25), T(20))
    hawk.ammo = 0
    w.cmd_rearm([hawk.id])
    assert run_until(w, lambda: hawk.rearm_state in ("waiting", "reloading"), 20)
    assert run_until(w, lambda: hawk.dock_id == pad.id, 10)
    assert not parked.landed and parked.order in ("move", "idle")
    assert run_until(w, lambda: parked.order == "idle", 10)
    px, py = pad.pad_point()
    assert math.hypot(parked.x - px, parked.y - py) > TILE
    assert run_until(w, lambda: hawk.ammo == 40, 10)


def test_landing_queue_spreads_over_several_heliports():
    w = arena()
    enemy_alive(w)
    pads = air_base(w, pads=2)
    helis = [w.spawn_unit(0, "light_heli", T(20) + i * 30, T(30)) for i in range(4)]
    assert w.cmd_land([h.id for h in helis]) == 4
    used = {h.rearm_id for h in helis}
    assert used == {p.id for p in pads}
    assert run_until(w, lambda: sum(h.landed for h in helis) == 2, 20)
    assert {h.dock_id for h in helis if h.landed} == {p.id for p in pads}


def test_heliport_lost_while_helis_wait_or_sit_on_it():
    w = arena()
    enemy_alive(w)
    pad, pad2 = air_base(w, pads=2)
    w.kill(pad2)
    a = w.spawn_unit(0, "light_heli", T(20), T(20))
    b = w.spawn_unit(0, "light_heli", T(22), T(20))
    land(w, a, pad)
    w.cmd_land([b.id], pad.id)
    assert run_until(w, lambda: b.rearm_state == "waiting", 20)
    assert pad.pad_queue == [b.id]
    w.kill(pad)
    run(w, 1.5)
    for h in (a, b):
        assert h.order == "land" and h.rearm_state == "no_pad" and h.dock_id is None
        assert h.z > data.PAD_ALTITUDE
    pos = (b.x, b.y)
    run(w, 2)
    assert math.hypot(b.x - pos[0], b.y - pos[1]) < TILE        # hovers in place
    pad3 = w.spawn_building(0, "heliport", 20, 6)
    assert run_until(w, lambda: a.landed or b.landed, 20)
    assert run_until(w, lambda: pad3.docked_id is not None and pad3.pad_queue, 10)


def test_disabled_or_sold_heliport_releases_its_helicopters():
    w = arena()
    enemy_alive(w)
    pad, pad2 = air_base(w, pads=2)
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    land(w, hawk, pad)
    assert w.cmd_set_enabled(pad.id, False)
    assert run_until(w, lambda: hawk.dock_id == pad2.id and hawk.landed, 20)
    assert w.cmd_sell(pad2.id) > 0
    run(w, 1.5)
    assert hawk.rearm_state == "no_pad" and not hawk.landed


def test_heli_produced_while_the_pad_is_taken_spawns_beside_it():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "barracks", 20, 2)
    (pad,) = air_base(w)
    parked = w.spawn_unit(0, "heavy_heli", T(15), T(15))
    land(w, parked, pad)
    w.players[0].oil = 5000
    assert w.cmd_train(pad.id, "light_heli")
    pad.queue[0]["progress"] = 0.999
    evs = collect(w, 0.5)
    ready = of(evs, "unit_ready")
    assert ready
    new = w.get(ready[0]["id"])
    px, py = pad.pad_point()
    assert math.hypot(new.x - px, new.y - py) > TILE
    assert parked.landed and pad.docked_id == parked.id


# ---------------------------------------------------------------------------
# A12: com station recon
# ---------------------------------------------------------------------------

def test_recon_reveals_an_area_for_ten_seconds_then_recharges():
    w = arena(fog=True)
    w.spawn_building(0, "power_plant", 2, 2)
    st = w.spawn_building(0, "com_station", 5, 2)
    foe = w.spawn_unit(1, "heavy", T(40), T(40))
    disarm(foe)
    run(w, 0.5)
    assert not w.is_visible_to(foe, 0)
    ok, reason = w.can_recon(st.id)
    assert ok and reason == ""
    w.drain_events()
    assert w.cmd_recon(st.id, T(41), T(40))
    ev = of(w.drain_events(), "recon")
    rd = data.building_def("coalition", "com_station").recon
    assert ev and ev[0]["radius"] == pytest.approx(rd.radius_px) and ev[0]["duration"] == 10.0
    assert w.is_visible_to(foe, 0)                       # at once
    assert w.reveals_of(0) and not w.reveals_of(1)
    run(w, 9.0)
    assert w.is_visible_to(foe, 0)
    assert w.players[0].explored[40 * w.map.width + 40]
    run(w, 1.5)
    assert not w.is_visible_to(foe, 0) and w.reveals == []
    ok, reason = w.can_recon(st.id)
    assert not ok and reason.startswith("Recharging")
    a = w.ability_state(st.id)["recon"]
    assert not a["ready"] and a["total"] == 120.0 and 100 < a["cooldown"] < 120
    assert not w.cmd_recon(st.id, T(10), T(10))
    run(w, 110)
    assert w.can_recon(st.id)[0]


def test_recon_needs_a_finished_powered_enabled_station():
    w = arena(fog=True)
    st = w.spawn_building(0, "com_station", 5, 2)
    w.update(SIM_DT)
    assert w.players[0].low_power
    assert w.can_recon(st.id) == (False, "No power")
    w.spawn_building(0, "power_plant", 2, 2)
    w.update(SIM_DT)
    assert w.can_recon(st.id)[0]
    w.cmd_set_enabled(st.id, False)
    assert w.can_recon(st.id) == (False, "Disabled")
    site = w.spawn_building(0, "com_station", 9, 2, complete=False)
    assert w.can_recon(site.id) == (False, "Under construction")
    pp = w.spawn_building(0, "power_plant", 12, 2)
    assert w.can_recon(pp.id)[0] is False and "recon" not in w.ability_state(pp.id)


def test_recon_reveal_lets_units_target_what_they_see():
    w = arena(fog=True)
    w.spawn_building(0, "power_plant", 2, 2)
    st = w.spawn_building(0, "com_station", 5, 2)
    tank = w.spawn_unit(0, "heavy", T(10), T(30))
    foe = w.spawn_unit(1, "heavy", T(40), T(30))
    disarm(foe)
    run(w, 1.0)
    assert not w.is_visible_to(foe, 0)
    assert w.entity_at(foe.x, foe.y, visible_to=0) is None
    assert w.attack_action([tank.id], foe.x, foe.y) == "attack_ground"   # unseen: ground
    w.cmd_recon(st.id, foe.x, foe.y)
    assert w.entity_at(foe.x, foe.y, visible_to=0) is foe
    assert w.cmd_attack_at([tank.id], foe.x, foe.y) == "attack"
    run(w, 5.0)
    assert tank.order == "attack" and tank.x > T(14)      # chasing what it saw


# ---------------------------------------------------------------------------
# U3: recon scanner drop
# ---------------------------------------------------------------------------

def test_scanner_box_needs_the_upgrade_and_reloads_on_landing():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    assert hawk.scanners == 0
    assert w.ability_state(hawk.id)["scanner"] == {"count": 0, "max": 1, "unlocked": False}
    assert w.cmd_drop_scanner([hawk.id], T(30), T(30)) == 0
    w.complete_research(0, "recon_drop")
    assert hawk.scanners == 1
    assert w.ability_state(hawk.id)["scanner"]["unlocked"]
    late = w.spawn_unit(0, "light_heli", T(22), T(20))
    assert late.scanners == 1                           # new Hawks come with a box
    assert w.cmd_drop_scanner([hawk.id], T(30), T(20)) == 1
    assert hawk.order == "drop_scanner"
    evs = collect(w, 10, lambda: hawk.order != "drop_scanner")
    drop = of(evs, "scanner_drop")
    assert drop and hawk.scanners == 0 and hawk.order == "idle"
    box = w.get(drop[0]["scanner"])
    assert box.role == "recon_scanner" and box.owner == 0 and box.z == 0
    assert math.hypot(box.x - T(30), box.y - T(20)) < TILE
    # landing loads a new box
    w.drain_events()
    land(w, hawk, pad)
    assert hawk.scanners == 1
    assert any(e["ability"] == "scanner" for e in of(w.drain_events(), "reloaded"))


def test_scanner_box_reveals_the_fog_and_expires():
    w = arena(fog=True)
    enemy_alive(w)
    air_base(w)
    w.complete_research(0, "recon_drop")
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    foe = w.spawn_unit(1, "heavy", T(45), T(25))
    disarm(foe)
    w.cmd_drop_scanner([hawk.id], T(42), T(25))
    assert run_until(w, lambda: hawk.scanners == 0, 15)
    box = next(u for u in w.units_of(0) if u.role == "recon_scanner")
    w.cmd_move([hawk.id], T(10), T(10))
    run(w, 5)
    assert w.is_visible_to(foe, 0)
    # the box ignores every command and cannot be box-selected
    w.cmd_move([box.id], T(5), T(5))
    assert box.order == "idle" and not box.moving
    assert box not in w.units_in_rect((0, 0, w.map.width * TILE, w.map.height * TILE), 0)
    assert box.status_text().startswith("Scanning")
    assert w.ability_state(box.id)["lifetime"]["total"] == 240.0
    life = data.unit_def("coalition", "recon_scanner").lifetime
    evs = collect(w, life, lambda: not box.alive)
    assert not box.alive and box.id not in w.entities
    ex = of(evs, "expired")
    assert ex and ex[0]["id"] == box.id and not of(evs, "destroyed")
    assert w.players[0].stats["units_lost"] == 0
    run(w, 1.0)
    assert not w.is_visible_to(foe, 0)


def test_scanner_box_is_invisible_to_enemies_and_hawk_still_fights_with_it():
    w = arena()
    enemy_alive(w)
    air_base(w)
    w.complete_research(0, "recon_drop")
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    foe = w.spawn_unit(1, "buggy", T(24), T(20))
    disarm(foe)
    run(w, 2.0)
    assert foe.hp < foe.max_hp and hawk.scanners == 1      # it fights carrying the box
    w.kill(foe)
    w.cmd_drop_scanner([hawk.id], T(35), T(20))
    assert run_until(w, lambda: hawk.scanners == 0, 15)
    box = next(u for u in w.units_of(0) if u.role == "recon_scanner")
    w.cmd_move([hawk.id], T(5), T(5))
    shooter = w.spawn_unit(1, "soldier", box.x + 2 * TILE, box.y)
    run(w, 5.0)
    # enemies never see the box: not visible, not targeted, not damaged
    assert not w.is_visible_to(box, 1) and w.is_visible_to(box, 0)
    assert box.alive and box.hp == box.max_hp and shooter.target_id != box.id
    assert w.entity_at(box.x, box.y, visible_to=1) is None
    # blast damage still reaches it
    w.damage(box, box.max_hp + 1, 1)
    assert not box.alive


def test_hawk_shoots_while_flying_to_drop_the_scanner():
    w = arena()
    enemy_alive(w)
    air_base(w)
    w.complete_research(0, "recon_drop")
    hawk = w.spawn_unit(0, "light_heli", T(10), T(20))
    # (a buggy: since v8 the Hawk does not waste its magazine on heavy
    # armour on its own, section 14)
    foe = w.spawn_unit(1, "buggy", T(25), T(22))
    disarm(foe)
    w.cmd_drop_scanner([hawk.id], T(45), T(20))
    assert run_until(w, lambda: hawk.order != "drop_scanner", 20)
    assert foe.hp < foe.max_hp and hawk.scanners == 0


def test_a_player_with_only_a_scanner_box_left_is_defeated():
    w = arena()
    w.spawn_building(1, "power_plant", 40, 40)
    box = w.spawn_unit(0, "recon_scanner", T(10), T(10))
    run(w, 0.5)
    assert w.game_over and w.winner == 1
    assert not box.armed


# ---------------------------------------------------------------------------
# C2: save games
# ---------------------------------------------------------------------------

def roundtrip(w):
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def test_save_mid_landing_queue_recon_and_scanner():
    w = arena(fog=True)
    enemy_alive(w)
    (pad,) = air_base(w)
    st = w.spawn_building(0, "com_station", 20, 2)
    w.update(SIM_DT)
    w.complete_research(0, "recon_drop")
    helis = [w.spawn_unit(0, "light_heli", T(25) + i * 30, T(20)) for i in range(3)]
    for h in helis:
        h.ammo = 0
    w.cmd_rearm([h.id for h in helis])
    assert run_until(w, lambda: len(pad.pad_queue) == 2 and pad.docked_id is not None, 20)
    w.cmd_recon(st.id, T(45), T(45))
    carrier = w.spawn_unit(0, "light_heli", T(12), T(30))
    w.cmd_drop_scanner([carrier.id], T(14), T(40))
    run(w, 0.5)
    w2 = roundtrip(w)
    p2 = w2.get(pad.id)
    assert p2.pad_queue == pad.pad_queue and p2.docked_id == pad.docked_id
    assert w2.reveals == w.reveals
    assert w2.get(st.id).recon_cd == pytest.approx(st.recon_cd)
    c2 = w2.get(carrier.id)
    assert c2.scanners == 1 and c2.order == "drop_scanner"
    assert c2.scanner_target == pytest.approx((T(14), T(40)))
    h2 = [w2.get(h.id) for h in helis]
    assert all(h.rearm_return is None or isinstance(h.rearm_return, tuple) for h in h2)
    # both worlds play on identically
    for _ in range(int(40 / SIM_DT)):
        w.update(SIM_DT)
        w2.update(SIM_DT)
    for h in helis:
        a, b = h, w2.get(h.id)
        assert (a.x, a.y, a.ammo, a.order) == pytest.approx((b.x, b.y, b.ammo, b.order))
    assert all(w2.get(h.id).ammo == 40 for h in helis)
    box = [u for u in w2.units_of(0) if u.role == "recon_scanner"]
    assert len(box) == 1 and box[0].life_t < 240
    box1 = next(u for u in w.units_of(0) if u.role == "recon_scanner")
    assert box[0].life_t == pytest.approx(box1.life_t)
    assert w2.reveals == [] and w2.get(st.id).recon_cd == pytest.approx(st.recon_cd)


def test_old_save_with_heli_state_loads():
    """A pre-update save: no ammo / queue / scanner fields, a bomber waiting
    for a busy pad (the old "waiting" state) - it joins the queue."""
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    a = w.spawn_unit(0, "heavy_heli", T(15), T(15))
    b = w.spawn_unit(0, "heavy_heli", T(20), T(15))
    a.bombs = b.bombs = 0
    w.cmd_rearm([a.id])
    assert run_until(w, lambda: a.landed, 20)
    w.cmd_rearm([b.id])
    assert run_until(w, lambda: b.rearm_state == "waiting", 20)
    d = json.loads(json.dumps(w.to_dict()))
    for ed in d["entities"]:
        for k in ("ammo", "attack_pos", "rearm_return", "scanners", "scanner_target",
                  "pad_queue", "recon_cd"):
            ed.pop(k, None)
    d.pop("reveals")
    w2 = World.from_dict(d)
    p2 = w2.get(pad.id)
    assert p2.pad_queue == []
    b2 = w2.get(b.id)
    assert b2.scanners == 0 and b2.attack_pos is None
    assert run_until(w2, lambda: p2.pad_queue == [b.id], 2)
    assert run_until(w2, lambda: b2.bombs == b2.bombs_max, 40)


def test_status_texts():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    w.cmd_land([hawk.id])
    assert hawk.status_text() == "Flying to the heliport"
    tank = w.spawn_unit(0, "heavy", T(20), T(25))
    w.cmd_attack_move([tank.id], T(30), T(25))
    assert tank.status_text() == "Attack-move"
    assert LAND_CLAIM_PX >= data.LAND_HOVER_TILES * TILE
