"""Heavy helicopter rework (ARCHITECTURE.md section 13, H1 / H2).

H1: the Atlas switches Bomb <-> Transport on an own heliport even with bombs
still loaded - also when it hovers right next to a free pad (freshly built,
or after lifting off a pad) - regression tests for the reported bug.
H2: the transport carries ONE vehicle or up to 8 infantry; loading and
unloading need a landing on a clear spot; landed it is a ground target;
passengers die with it; save games (also mid-boarding) and old saves.
"""
import json
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL, WATER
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


def roundtrip(w):
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def air_base(w, pid=0, pads=1):
    """Power plant (+100) and ``pads`` heliports in a row (keeps the player alive)."""
    w.spawn_building(pid, "power_plant", 2, 2)
    out = [w.spawn_building(pid, "heliport", 6 + 5 * i, 6) for i in range(pads)]
    w.update(SIM_DT)
    return out


def enemy_alive(w, pid=1):
    """A far away enemy building so that nobody wins by accident."""
    return w.spawn_building(pid, "power_plant", 50, 50)


def transport(w, x, y, pid=0):
    h = w.spawn_unit(pid, "heavy_heli", x, y)
    h.heli_mode = "transport"
    h.bombs = 0
    return h


def squad(w, n, x, y, role="soldier", pid=0):
    return [w.spawn_unit(pid, role, x + (i % 4) * 14, y + (i // 4) * 14) for i in range(n)]


# ---------------------------------------------------------------------------
# H1: mode switch on the heliport (regression)
# ---------------------------------------------------------------------------

def test_h1_a_freshly_built_atlas_beside_its_heliport_switches_with_bombs_loaded():
    """The reported bug: an Atlas produced at the heliport hovers next to the
    pad with a full bomb load and could not switch to transport."""
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    w.players[0].oil = 99999
    assert w.cmd_train(pad.id, "heavy_heli")
    assert run_until(w, lambda: any(u.role == "heavy_heli" for u in w.units_of(0)), 90)
    (h,) = [u for u in w.units_of(0) if u.role == "heavy_heli"]
    run(w, 1.0)
    assert h.heli_mode == "bomber" and h.bombs == h.bombs_max and not h.landed
    assert w.can_set_heli_mode(h.id, "transport") == (True, "")
    st = w.ability_state(h.id)["heli"]
    assert st["can_switch"] and st["switch_reason"] == ""
    assert w.cmd_set_heli_mode([h.id], "transport") == 1
    assert h.heli_mode == "transport" and h.bombs == 0
    assert run_until(w, lambda: h.landed and h.dock_id == pad.id, 15)
    # ... and back: the bombs are loaded on the pad
    assert w.cmd_set_heli_mode([h.id], "bomber") == 1
    assert h.heli_mode == "bomber" and h.bombs == 0 and h.rearm_state == "reloading"
    assert run_until(w, lambda: h.bombs == h.bombs_max, 40)
    assert h.landed and h.order == "land"


def test_h1_landed_with_full_bombs_switches_to_transport_and_back():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    h = w.spawn_unit(0, "heavy_heli", T(20), T(20))
    assert h.bombs == h.bombs_max
    assert w.cmd_land([h.id], pad.id) == 1
    assert run_until(w, lambda: h.landed and h.rearm_state == "landed", 30)
    assert h.bombs == h.bombs_max                       # nothing was dropped
    w.drain_events()
    assert w.cmd_set_heli_mode([h.id], "transport") == 1
    assert of(w.drain_events(), "heli_mode")[0]["mode"] == "transport"
    assert h.bombs == 0 and h.landed
    run(w, 2.0)
    assert h.landed and h.heli_mode == "transport"
    assert w.cmd_set_heli_mode([h.id], "bomber") == 1
    assert run_until(w, lambda: h.bombs == h.bombs_max, 40)


def test_h1_after_rearming_beside_the_pad_it_can_still_switch():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    h = w.spawn_unit(0, "heavy_heli", T(20), T(20))
    target = w.spawn_building(1, "power_plant", 30, 20)
    assert w.cmd_bomb([h.id], target.x, target.y, target.id) == 1
    # bombs dropped, back to the pad, reloaded, lifted off beside it
    assert run_until(w, lambda: h.order == "rearm", 40)
    assert run_until(w, lambda: h.order != "rearm", 90)
    run_until(w, lambda: not h.moving, 20)
    assert not h.landed and h.bombs == h.bombs_max
    px, py = pad.pad_point()
    assert math.hypot(h.x - px, h.y - py) <= 3 * TILE
    assert w.can_set_heli_mode(h.id, "transport") == (True, "")
    assert w.cmd_set_heli_mode([h.id], "transport") == 1
    assert run_until(w, lambda: h.landed, 15) and h.heli_mode == "transport"


def test_h1_far_from_a_pad_or_with_the_pad_taken_the_switch_is_refused():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    h = w.spawn_unit(0, "heavy_heli", T(30), T(30))
    assert w.can_set_heli_mode(h.id, "transport") == (False,
                                                      "Land on a Heliport to switch mode")
    assert w.cmd_set_heli_mode([h.id], "transport") == 0 and h.heli_mode == "bomber"
    # another helicopter sits on the pad: hovering next to it is not enough
    other = w.spawn_unit(0, "light_heli", T(15), T(15))
    assert w.cmd_land([other.id], pad.id) == 1
    assert run_until(w, lambda: other.landed, 20)
    px, py = pad.pad_point()
    h.x, h.y = px, py + 2 * TILE
    assert not w.can_set_heli_mode(h.id, "transport")[0]
    # busy (moving / with an order) helicopters do not switch on the fly
    other2 = w.spawn_unit(0, "heavy_heli", px + 2 * TILE, py)
    w.cmd_move([other2.id], T(40), T(40))
    assert not w.can_set_heli_mode(other2.id, "transport")[0]


def test_h1_passengers_or_a_vehicle_block_the_bomber_mode():
    w = arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    h = transport(w, T(20), T(20))
    land_on = w.cmd_land([h.id], pad.id)
    assert land_on == 1 and run_until(w, lambda: h.landed, 30)
    p = w.spawn_unit(0, "soldier", T(30), T(30))
    w.board(h, p)
    assert w.can_set_heli_mode(h.id, "bomber") == (False, "Unload the passengers first")
    assert w.cmd_set_heli_mode([h.id], "bomber") == 0


# ---------------------------------------------------------------------------
# H2: troop transport and landing
# ---------------------------------------------------------------------------

def test_infantry_board_a_landed_transport_up_to_ten():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    men = squad(w, 11, T(30), T(30)) + [w.spawn_unit(0, "medic", T(29), T(31))]
    assert data.unit_def("coalition", "heavy_heli").troop_capacity == 10
    assert w.cmd_load([h.id], [m.id for m in men]) == 1
    assert h.order == "pickup" and len(h.load_ids) == 10
    boarding = [m for m in men if m.order == "board"]
    assert len(boarding) == 10 and all(m.board_id == h.id for m in boarding)
    # nobody boards before it has landed
    run(w, 0.5)
    assert h.passengers == [] and not h.touchdown
    seen_touchdown = []

    def landed_and_full():
        if h.touchdown:
            seen_touchdown.append(h.z)
        return len(h.passengers) == 10
    assert run_until(w, landed_and_full, 40)
    assert seen_touchdown and min(seen_touchdown) <= data.LANDED_ALTITUDE + 0.5
    for m in boarding:
        assert w.get(m.id) is None and m.carried_by == h.id
        assert w.carrier_of(m.id) is h
    left = [m for m in men if m not in boarding]
    assert all(w.get(m.id) is m for m in left)
    # it takes off again
    assert run_until(w, lambda: h.order == "idle" and h.z >= data.HELI_ALTITUDE - 0.5, 10)
    st = w.ability_state(h.id)["heli"]
    assert st["passengers"] == 10 and st["capacity"] == 10 and len(st["passenger_roles"]) == 10
    assert "Hovering" in h.status_text()


def test_landed_transport_is_a_ground_target():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    tank = w.spawn_unit(1, "heavy", T(10), T(40))
    tank.weapons, tank.cooldowns = tank.weapons, tank.cooldowns
    assert not tank.can_attack(h)                       # flying: ground cannon cannot
    men = squad(w, 2, T(24), T(24))
    w.cmd_load([h.id], [m.id for m in men])
    assert run_until(w, lambda: h.touchdown, 30)
    assert not h.air_layer and tank.can_attack(h)
    run_until(w, lambda: not h.touchdown, 30)
    assert h.air_layer and not tank.can_attack(h)


def test_the_atlas_lands_on_a_clear_spot_never_on_water_or_buildings():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    m = w.map
    # a lake around the soldier's position except one tile
    for ty in range(18, 25):
        for tx in range(28, 35):
            m.tiles[ty * m.width + tx] = WATER
    w.refresh_terrain()
    plant = w.spawn_building(0, "power_plant", 26, 20)
    h = transport(w, T(10), T(10))
    spot = w.landing_spot(T(31), T(21), h)
    tx, ty = int(spot[0] // TILE), int(spot[1] // TILE)
    assert w.pf.passable(tx, ty) and not (28 <= tx <= 34 and 18 <= ty <= 24)
    assert w.building_grid[ty * m.width + tx] == 0
    spot2 = w.landing_spot(plant.x, plant.y, h)
    assert w.building_grid[int(spot2[1] // TILE) * m.width + int(spot2[0] // TILE)] == 0


def test_unload_lands_and_lets_the_passengers_out_around_it():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    men = squad(w, 5, T(22), T(22), role="engineer")
    for p in men:
        w.board(h, p)
    assert len(h.passengers) == 5 and h.cargo_room == 5
    w.drain_events()
    w.cmd_unload([h.id], T(40), T(30))
    assert h.order == "unload" and h.carry_state == "to_drop"
    evs = collect(w, 40, lambda: not h.passengers)
    assert not h.passengers
    assert of(evs, "landed") and of(evs, "unload")
    for p in men:
        assert w.get(p.id) is p and p.carried_by is None and p.order == "idle"
        assert math.hypot(p.x - T(40), p.y - T(30)) < 4 * TILE
    assert len({(round(p.x), round(p.y)) for p in men}) == 5
    assert run_until(w, lambda: h.order == "idle", 10)


def test_vehicle_xor_infantry():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    buggy = w.spawn_unit(0, "buggy", T(25), T(25))
    soldier = w.spawn_unit(0, "soldier", T(26), T(27))
    assert w.can_load(h, buggy) and w.can_load(h, soldier)
    w.board(h, soldier)
    assert not w.can_load(h, buggy) and not w.can_lift(h, buggy)
    assert not w.cmd_pickup([h.id], buggy.id)
    h2 = transport(w, T(20), T(24))
    w.lift(h2, buggy)
    s2 = w.spawn_unit(0, "soldier", T(28), T(27))
    assert not w.can_load(h2, s2) and h2.cargo_room == 0
    assert w.cmd_board([s2.id], h2.id) == 0


def test_cmd_board_and_the_right_click_on_the_transport():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    men = squad(w, 3, T(30), T(25), role="sniper")
    ids = [m.id for m in men]
    assert w.smart_action(ids, h.x, h.y - h.z * 0.5) in ("pickup", "move")
    target = w.entity_at(h.x, h.y - h.z * 0.6, visible_to=0)
    assert target is h
    assert w.smart_action(ids, h.x, h.y - h.z * 0.6) == "pickup"
    w.cmd_smart(ids, h.x, h.y - h.z * 0.6)
    assert all(m.order == "board" and m.board_id == h.id for m in men)
    assert h.order == "pickup" and sorted(h.load_ids) == sorted(ids)
    # more infantry join the landing transport
    late = w.spawn_unit(0, "medic", T(28), T(24))
    assert w.cmd_board([late.id], h.id) == 1
    assert late.id in h.load_ids
    assert run_until(w, lambda: len(h.passengers) == 4, 40)
    # the transport right-clicked on own infantry loads it
    w2 = arena()
    enemy_alive(w2)
    w2.spawn_building(0, "power_plant", 2, 2)
    h2 = transport(w2, T(20), T(20))
    s = w2.spawn_unit(0, "soldier", T(26), T(26))
    assert w2.smart_action([h2.id], s.x, s.y) == "pickup"
    w2.cmd_smart([h2.id], s.x, s.y)
    assert h2.order == "pickup" and s.order == "board"
    assert run_until(w2, lambda: s.carried_by == h2.id, 30)
    # full: refused with a notice
    h3 = transport(w2, T(40), T(20))
    for p in squad(w2, 10, T(44), T(44)):
        w2.board(h3, p)
    extra = w2.spawn_unit(0, "soldier", T(40), T(24))
    w2.drain_events()
    assert w2.cmd_board([extra.id], h3.id) == 0
    assert of(w2.drain_events(), "cannot_move")[0]["reason"] == "No room on board"


def test_vehicle_pickup_needs_a_landing_next_to_it():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    tank = w.spawn_unit(0, "heavy", T(32), T(30))
    assert w.cmd_pickup([h.id], tank.id)
    states = set()
    assert run_until(w, lambda: states.add(h.carry_state) or h.carried is tank, 40)
    assert {"to_unit", "landing", "loading"} <= states
    assert w.get(tank.id) is None
    w.cmd_unload([h.id], T(10), T(30))
    states.clear()
    assert run_until(w, lambda: states.add(h.carry_state) or h.carried is None, 40)
    assert {"to_drop", "landing", "unloading"} <= states
    assert w.get(tank.id) is tank and math.hypot(tank.x - T(10), tank.y - T(30)) < 3 * TILE


def test_passengers_die_with_their_transport():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    men = squad(w, 4, T(22), T(22))
    for p in men:
        w.board(h, p)
    lost0 = w.players[0].stats["units_lost"]
    w.drain_events()
    w.damage(h, 99999, 1, None)
    evs = w.drain_events()
    assert not h.alive and all(not p.alive for p in men)
    assert w.players[0].stats["units_lost"] == lost0 + 5
    assert len(of(evs, "destroyed")) == 5


def test_save_and_load_mid_boarding_and_with_passengers():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    men = squad(w, 6, T(34), T(30))
    w.cmd_load([h.id], [m.id for m in men])
    assert run_until(w, lambda: 0 < len(h.passengers) < 6 or h.touchdown, 40)
    w2 = roundtrip(w)
    h2 = w2.get(h.id)
    assert h2.order == "pickup" and h2.load_ids == h.load_ids
    assert [p.id for p in h2.passengers] == [p.id for p in h.passengers]
    assert all(p.carried_by == h2.id for p in h2.passengers)
    assert run_until(w2, lambda: len(h2.passengers) == 6, 40)
    w3 = roundtrip(w2)
    h3 = w3.get(h.id)
    assert len(h3.passengers) == 6 and w3.carrier_of(men[0].id) is h3
    w3.cmd_unload([h3.id], T(10), T(30))
    assert run_until(w3, lambda: not h3.passengers, 40)
    assert all(w3.get(m.id) is not None for m in men)


def test_old_saves_with_a_hooking_transport_still_work():
    w = arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    h = transport(w, T(20), T(20))
    buggy = w.spawn_unit(0, "buggy", T(26), T(24))
    d = w.to_dict()
    for ed in d["entities"]:
        if ed["id"] == h.id:
            for k in ("passengers", "load_ids", "land_pos", "cargo_t", "board_id",
                      "fire_pos", "mark_id", "ram_t", "attack_force"):
                ed.pop(k, None)
            ed.update(order="pickup", carry_state="hooking", carry_target_id=buggy.id)
    w2 = World.from_dict(json.loads(json.dumps(d)))
    h2 = w2.get(h.id)
    assert h2.carry_state == "to_unit" and h2.passengers == []
    assert run_until(w2, lambda: h2.carried is not None, 40)
