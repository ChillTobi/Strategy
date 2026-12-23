"""Section 97: airfield slots, RELOAD / RETURN HOME, fuel range, landing in the open."""
import json
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, gunship
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World
from tests.test_v3_air import arena, run, run_until, T
from tests.test_v89_bomber_hawk_paradrop import base, fly
from test_content_ui import bank  # noqa: F401
from test_v7_front import make_app  # noqa: F401


def reasons(w):
    return [e.get("reason", "") for e in w.drain_events()
            if e.get("type") in ("cannot_move", "cannot_build")]


def field_plane(w, role="bomber", x=30, y=30):
    """An airfield and a plane standing in the open at about tile (x, y)."""
    af, b = base(w)
    if role != "bomber":
        w.kill(b)
        b = w.spawn_unit(1, role, af.x, af.y)
        gunship.on_spawn(w, b, af)
    w.cmd_land_at([b.id], T(x), T(y))
    assert run_until(w, lambda: b.gs_state == gunship.FIELD, 60)
    return af, b


# -- building planes ----------------------------------------------------------------
def test_a_new_bomber_stays_parked_even_with_a_rally_point():
    w = arena()
    af, _b = base(w)
    w.cmd_set_rally(af.id, T(40), T(40))
    assert w.cmd_train(af.id, "bomber")
    run(w, 2 * data.unit_def("raiders", "bomber").build_time + 10)
    planes = [u for u in w.units_of(1) if u.role == "bomber"]
    assert len(planes) == 2 and all(u.gs_state == gunship.PARKED and not u.gs_go for u in planes)


def test_full_airfield_refuses_more_planes():
    w = arena()
    af, b = base(w, oil=90000)
    w.spawn_building(1, "science_center", 30, 10)
    assert b.defn.gunship.bay == 1
    for _ in range(4):
        assert w.cmd_train(af.id, "bomber")
    w.drain_events()
    oil = w.players[1].oil
    assert not w.cmd_train(af.id, "bomber") and w.players[1].oil == oil
    assert any("Airfield full" in r for r in reasons(w))
    for _ in range(2):
        w.cmd_cancel_train(af.id)
    assert "3 free" in w.apron_problem(af, "gunship")
    w.cmd_cancel_train(af.id)
    assert w.apron_problem(af, "gunship") == ""
    # a plane in the air still owns its spot; a Vulture is never refused
    w.cmd_move([b.id], T(30), T(30))
    run(w, 8)
    assert w.cmd_train(af.id, "gunship") and w.apron_problem(af, "bomber")
    assert w.apron_problem(af, "light_heli") == ""


def test_bombers_leave_the_big_bay_to_a_gunship():
    w = arena()
    af, b = base(w)
    b2 = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b2, af)
    assert {b.gs_slot, b2.gs_slot} == {4, 3}
    w.kill(b)
    b2.gs_slot = 1                                  # in the way of an ordered gunship
    af.queue.append({"role": "gunship", "progress": 0.0, "cost": 0})
    run(w, 8)
    assert b2.gs_slot == 4 and gunship.free_slot(w, af) == 0
    assert math.dist((b2.x, b2.y), gunship.slot_xy(af, 4, 1)) < 1


# -- repair ---------------------------------------------------------------------------
def test_the_vulture_is_repaired_on_the_airfield_for_oil():
    w = arena()
    af, _b = base(w)
    v = w.spawn_unit(1, "light_heli", T(20), T(20))
    v.hp = 0.4 * v.max_hp
    oil = w.players[1].oil
    assert w.cmd_land([v.id]) == 1                  # RETURN HOME
    assert run_until(w, lambda: v.hp >= v.max_hp, 60)
    assert v.landed and v.dock_id == af.id and w.players[1].oil < oil
    # RELOAD waits for the repair, then flies back
    w.cmd_move([v.id], T(24), T(24))
    assert run_until(w, lambda: v.order == "idle", 30)
    v.hp, v.ammo = 0.5 * v.max_hp, 0
    w.cmd_rearm([v.id], back=True)
    assert run_until(w, lambda: v.ammo > 0 and not v.landed and v.order == "idle", 60)
    assert v.hp == v.max_hp and math.dist((v.x, v.y), (T(24), T(24))) < 2 * TILE


# -- reload and return home --------------------------------------------------------------
@pytest.mark.parametrize("role", ["bomber", "gunship"])
def test_reload_comes_back_and_return_home_stays(role):
    w = arena()
    af, b = base(w)
    if role == "gunship":
        w.kill(b)
        b = w.spawn_unit(1, role, af.x, af.y)
        gunship.on_spawn(w, b, af)
    w.cmd_move([b.id], T(35), T(35))
    run(w, 15)
    b.ammo = 1
    w.cmd_rearm([b.id], back=True)
    assert run_until(w, lambda: b.gs_state == gunship.REFUEL, 90)
    assert run_until(w, lambda: b.gs_state == gunship.AIR, 60)
    assert b.ammo == b.ammo_max and b.gs_orbit == pytest.approx((T(35), T(35)))
    run(w, 5)
    w.cmd_land([b.id])
    assert run_until(w, lambda: b.gs_state == gunship.PARKED, 120)
    run(w, 5)
    assert b.gs_state == gunship.PARKED and not b.gs_go


def test_an_empty_bomber_of_a_player_comes_back_to_the_battle_zone():
    w = arena()
    _af, b = base(w)
    w.players[1].is_ai = False
    w.cmd_move([b.id], T(35), T(35))
    run(w, 15)
    b.ammo = b.bombs = 0
    assert run_until(w, lambda: b.gs_state == gunship.REFUEL, 90)
    assert run_until(w, lambda: b.gs_state == gunship.AIR, 60) and b.bombs == b.bombs_max


def test_return_home_during_the_take_off_turns_round():
    w = arena()
    _af, b = base(w)
    w.cmd_move([b.id], T(35), T(35))
    assert run_until(w, lambda: b.gs_state == gunship.ROLL, 20)
    w.cmd_land([b.id])
    assert run_until(w, lambda: b.gs_state == gunship.RETURN, 20)
    assert run_until(w, lambda: b.gs_state == gunship.PARKED, 90)


# -- fuel range ---------------------------------------------------------------------------
def test_orders_stay_inside_the_fuel_range():
    w = arena()
    af, b = base(w)
    far = (T(55), T(55))
    b.gs_fuel = 20.0
    w.cmd_move([b.id], *far)                        # parked: it is refuelled anyway
    assert b.gs_go
    w.cmd_stop([b.id])
    b.gs_state, b.gs_fuel = gunship.AIR, 60.0
    w.cmd_move([b.id], *far)                        # airborne and short: refuel first
    assert b.gs_state == gunship.RETURN and b.gs_back == pytest.approx(far)
    assert gunship.range_check(w, b, T(14), T(14)) == ""


def test_too_far_for_full_tanks_is_refused(monkeypatch):
    w = arena()
    _af, b = base(w)
    from dataclasses import replace
    b.defn = replace(b.defn, gunship=replace(b.defn.gunship, fuel=20.0))
    w.drain_events()
    w.cmd_move([b.id], T(55), T(55))
    assert not b.gs_go and any("Too far" in r for r in reasons(w))
    assert w.cmd_bomber_run([b.id], "guns", T(55), T(55)) == 0
    assert [r for r in reasons(w)] == [gunship.FAR_REASON]


# -- landing in the open --------------------------------------------------------------------
@pytest.mark.parametrize("role", ["bomber", "gunship"])
@pytest.mark.parametrize("x,y", [(30, 30), (45, 12), (12, 45)])
def test_it_lands_in_the_open_and_takes_off_again(role, x, y):
    w = arena()
    af, b = field_plane(w, role, x, y)
    assert math.dist((b.x, b.y), (T(x), T(y))) < 5 * TILE
    assert not b.air_layer and b.z <= data.LANDED_ALTITUDE + 0.1
    fuel, ammo = b.gs_fuel, b.ammo
    run(w, 5)
    assert b.gs_fuel == fuel and b.ammo == ammo and b.gs_state == gunship.FIELD
    w.cmd_land([b.id])
    assert run_until(w, lambda: b.gs_state == gunship.PARKED, 120) and b.hp == b.max_hp


def test_no_landing_without_room():
    w = arena()
    _af, b = base(w)
    for ty in range(20, 44, 2):
        for tx in range(20, 44, 2):
            w.spawn_building(1, "light_tower", tx, ty)
    w.drain_events()
    assert w.cmd_land_at([b.id], T(32), T(32)) == 0
    assert any("No room" in r for r in reasons(w))


def test_a_tanker_brings_fuel_but_no_ammunition():
    w = arena()
    af, b = field_plane(w)
    b.gs_fuel, b.ammo = 1.0, 3
    b.hp = 0.5 * b.max_hp
    w.drain_events()
    w.cmd_land([b.id])
    assert b.gs_state == gunship.FIELD and gunship.DRY_REASON in reasons(w)
    h = w.spawn_unit(1, "harvester", b.x + 6 * TILE, b.y)
    assert w.smart_action([h.id], b.x, b.y) == "move"           # empty: nothing to give
    h.cargo = 500.0
    assert w.smart_action([h.id], b.x, b.y) == "harvest"
    w.cmd_smart([h.id], b.x, b.y)
    assert h.order == "fuel_plane"
    evs = fly(w, 25, {"plane_fuelled"})
    d = b.defn.gunship
    assert b.gs_fuel == pytest.approx(d.fuel) and b.ammo == 3 and b.hp < b.max_hp
    assert h.cargo == pytest.approx(500 - 299.0 / 300.0 * d.refuel_cost, abs=1.0)
    assert len(evs) == 1 and h.order == "idle"
    w.cmd_move([b.id], T(35), T(35))
    assert run_until(w, lambda: b.gs_state == gunship.AIR, 30)


@pytest.mark.parametrize("airfield", [True, False])
def test_out_of_reach_it_sets_down_instead_of_crashing(airfield):
    w = arena()
    af, b = base(w)
    w.cmd_move([b.id], T(50), T(50))
    run(w, 25)
    b.gs_fuel = 14.5 if not airfield else 6.0
    if not airfield:
        w.kill(af)
    run(w, 30)
    assert b.alive and b.gs_state == gunship.FIELD


def test_a_plane_in_the_open_survives_its_airfield_and_a_save():
    w = arena()
    af, b = field_plane(w)
    w.kill(af)
    run(w, 1)
    assert b.alive
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    b2 = w2.get(b.id)
    assert b2.gs_state == gunship.FIELD and b2.gs_strip == b.gs_strip
    assert (b.x, b.y, b.gs_fuel) == (b2.x, b2.y, b2.gs_fuel)
    run(w2, 1)                                      # (its map is generated again: no arena)
    assert b2.alive and b2.gs_state == gunship.FIELD
    w.cmd_move([b.id], T(35), T(35))
    run(w, 12)
    assert b.gs_state == gunship.AIR


def test_the_ai_fetches_a_stranded_plane():
    from wasteland.ai import AIController
    w = arena()
    af, b = field_plane(w)
    b.gs_fuel = 2.0
    ai = AIController(w, 1, "hard")
    h = w.spawn_unit(1, "harvester", b.x + 4 * TILE, b.y)
    h.cargo = 400.0
    ai._rescue_plane(b)
    assert h.order == "fuel_plane"
    run(w, 25)
    assert ai.time > ai.fb_rescue_t
    ai._rescue_plane(b)
    assert run_until(w, lambda: b.gs_state == gunship.PARKED, 90)


# -- buttons --------------------------------------------------------------------------------
def test_plane_buttons(make_app):  # noqa: F811
    app = make_app("raiders")
    game = app.top
    w = game.world
    w.players[game.pid].oil = 50000
    hq = next(b for b in w.buildings_of(game.pid))
    b = w.spawn_unit(game.pid, "bomber", hq.x, hq.y)
    b.z = float(data.HELI_ALTITUDE)
    game.camera.center_on(b.x, b.y)
    game.input.select_ids([b.id])
    app.step(1 / 30)
    assert {"rearm", "home", "land"} <= set(game.hud._abilities(*game.hud._context()))
    app.mouse_pos = game.camera.view_rect.center
    assert game.input.begin_target("land")
    for _ in range(3):
        app.step(1 / 30)                            # (draws the strip under the mouse)
    af = w.spawn_building(game.pid, "airfield", hq.tx + 8, hq.ty + 8)
    for _ in range(5):
        af.queue.append({"role": "bomber", "progress": 0.0, "cost": 0})
    game.input.cancel_target_mode()
    game.input.select_ids([af.id])
    app.step(1 / 30)
    btn = {x.role: x for x in game.hud.buttons if x.kind == "train"}
    assert not btn["bomber"].enabled and not btn["gunship"].enabled
