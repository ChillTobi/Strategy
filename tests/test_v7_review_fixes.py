"""Regression tests for the third review round of the artillery & transport
update: selling free units / loaded transports, the Atlas pickup from inside
a unit blob, the flamethrower's own flame patch, low-power production of
buildings that need no energy, the ENABLE tooltip and the AI's missile and
science-center gates.
"""
import math

import pygame
import pytest

from test_content_ui import bank  # noqa: F401
from test_v4_factions import arena as faction_arena, disarm, keep_alive
from test_v7_front import abil, make_app, select  # noqa: F401
from test_world import T, arena
from wasteland import data
from wasteland.settings import SIM_DT, TILE

RAIDERS, COALITION = 0, 1


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return cond()


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


def base(w, pid, *roles):
    """Main building plus completed ``roles`` in a row next to it."""
    hq = w.spawn_building(pid, "main_building", 4, 4)
    out = [hq]
    x = 9
    for role in roles:
        d = data.building_def(w.players[pid].faction, role)
        out.append(w.spawn_building(pid, role, x, 4))
        x += d.footprint[0] + 1
    w.spawn_building(pid, "power_plant", 4, 9)
    w.spawn_building(pid, "power_plant", 7, 9)
    w.update(SIM_DT)
    return out


# ---------------------------------------------------------------------------
# ECO-1 / QA-1: the refinery's free harvester is not an oil source
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", ["coalition", "raiders"])
def test_refinery_and_free_harvester_sell_loop_gains_no_oil(faction):
    w = arena()
    w.players[0].faction = faction
    hq, st = base(w, 0, "repair_station")
    p = w.players[0]
    dozer = w.spawn_unit(0, "bulldozer", T(12), T(14))
    p.oil = 10000
    for cycle in range(2):
        start = p.oil
        tx, ty = 20 + cycle * 5, 16
        assert w.cmd_build(dozer.id, "refinery", tx, ty)
        ref = w.entities.get(w.layout_grid(0)[ty * w.map.width + tx])
        assert run_until(w, lambda: ref.complete and ref.free_unit_id is not None, 60)
        harv = w.get(ref.free_unit_id)
        assert harv is not None and harv.paid == 0.0
        assert w.unit_sell_value(harv.id) == 0
        # while the free harvester lives, its value stays out of the refund
        expect = max(0, int(round((ref.paid - harv.defn.cost) * data.SELL_RATIO)))
        assert w.sell_value(ref.id) == expect
        assert w.cmd_repair([harv.id], st.id, park=True) == 1
        assert run_until(w, lambda: harv.repair_state == "parked", 40)
        w.cmd_sell_unit(harv.id)
        assert w.get(harv.id) is None
        assert w.sell_value(ref.id) == int(round(ref.paid * data.SELL_RATIO))
        w.cmd_sell(ref.id)
        assert p.oil < start                  # every cycle loses oil
        dozer.order = "idle"


def test_selling_the_refinery_does_not_hand_out_a_cheap_harvester():
    w = arena()
    hq, = base(w, 0)
    p = w.players[0]
    ref = w.spawn_building(0, "refinery", 20, 16, complete=False)
    ref.build_progress = 0.99
    w.complete_building(ref)
    harv = w.get(ref.free_unit_id)
    p.oil = 0
    w.cmd_sell(ref.id)
    # keeping the harvester costs (at least) the harvester's price
    assert harv.alive and p.oil <= ref.defn.cost - harv.defn.cost * data.SELL_RATIO + 1


def test_bought_units_sell_for_80_percent_of_what_was_paid_and_old_saves_load():
    w = arena()
    hq, fac, st = base(w, 0, "vehicle_factory", "repair_station")
    p = w.players[0]
    p.oil = 5000
    assert w.cmd_train(fac.id, "patrol_jeep")      # Coalition: no buggy (section 15)
    paid = fac.queue[0]["cost"]
    evs = []
    assert run_until(w, lambda: bool(of(evs, "unit_ready")) or evs.extend(w.drain_events()),
                     30)
    buggy = w.get(of(evs, "unit_ready")[0]["id"])
    assert buggy.paid == pytest.approx(paid)
    assert w.unit_sell_value(buggy.id) == int(round(paid * data.UNIT_SELL_RATIO))
    # a save from before the field: the list price
    d = buggy.to_dict()
    d.pop("paid")
    old = type(buggy).from_dict(d)
    assert old.paid is None
    w.entities[old.id] = old
    assert w.unit_sell_value(old.id) == int(round(old.defn.cost * data.UNIT_SELL_RATIO))
    # the new fields are saved
    ref = w.spawn_building(0, "refinery", 30, 16, complete=False)
    w.complete_building(ref)
    from wasteland.world import World
    w2 = World.from_dict(w.to_dict())
    assert w2.get(ref.id).free_unit_id == ref.free_unit_id
    assert w2.get(ref.free_unit_id).paid == 0.0


# ---------------------------------------------------------------------------
# ECO-2 / COMBAT-1 / QA-2: a transport with passengers cannot be sold
# ---------------------------------------------------------------------------

def test_atlas_with_passengers_cannot_be_sold_on_the_repair_pad():
    w = arena()
    hq, st = base(w, 0, "repair_station")
    p = w.players[0]
    atlas = w.spawn_unit(0, "heavy_heli", T(20), T(20))
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    troops = [w.spawn_unit(0, "soldier", T(20 + i % 3), T(22 + i // 3)) for i in range(5)]
    for s in troops:
        w.board(atlas, s)
    assert len(atlas.passengers) == 5
    atlas.hp = atlas.max_hp - 200
    assert w.smart_action([atlas.id], *st.pad_point()) == "repair"
    assert w.cmd_repair([atlas.id], st.id, park=True) == 1
    assert run_until(w, lambda: atlas.parked, 40)
    ok, reason = w.can_sell_unit(atlas.id)
    assert not ok and reason == "Unload the passengers first"
    assert w.ability_state(atlas.id)["sell"]["can"] is False
    oil = p.oil
    w.drain_events()
    assert w.cmd_sell_unit(atlas.id) == 0
    assert atlas.alive and w.get(atlas.id) is atlas and len(atlas.passengers) == 5
    assert p.oil == oil
    assert of(w.drain_events(), "cannot_build")[0]["reason"] == "Unload the passengers first"


# ---------------------------------------------------------------------------
# COMBAT-2: pickup of a vehicle inside a unit blob
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("role", ["heavy", "buggy"])
def test_atlas_lifts_a_vehicle_from_the_middle_of_a_unit_blob(role):
    w = arena()
    hq, = base(w, 0)
    n = 7
    cx, cy = 30, 30
    blob = {}
    for j in range(n):
        for i in range(n):
            r = role if (i, j) == (n // 2, n // 2) else "heavy"
            blob[(i, j)] = w.spawn_unit(0, r, T(cx - n // 2 + i), T(cy - n // 2 + j))
    target = blob[(n // 2, n // 2)]
    atlas = w.spawn_unit(0, "heavy_heli", T(cx), T(cy - 12))
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    assert w.cmd_load([atlas.id], [target.id]) == 1
    evs = []

    def done():
        evs.extend(w.drain_events())
        return atlas.carried is target
    assert run_until(w, done, 40)
    # one landing, not a landing loop
    assert len([e for e in of(evs, "landed") if e["id"] == atlas.id]) == 1
    run(w, 3.0)
    assert atlas.order == "idle" and atlas.carried is target


def test_atlas_pickup_relands_when_the_vehicle_drives_away():
    w = arena()
    hq, = base(w, 0)
    buggy = w.spawn_unit(0, "buggy", T(30), T(30))
    atlas = w.spawn_unit(0, "heavy_heli", T(30), T(20))
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    assert w.cmd_load([atlas.id], [buggy.id]) == 1
    assert run_until(w, lambda: atlas.carry_state == "loading", 30)
    # the player drives it far away before it is lifted
    buggy.x, buggy.y = T(40), T(30)
    run(w, 0.5)
    assert atlas.carried is None and atlas.carry_state in ("to_unit", "landing")
    assert run_until(w, lambda: atlas.carried is buggy, 40)


# ---------------------------------------------------------------------------
# FACT-1: a torcher never burns itself
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gap", [0.3, 0.6, 1.0])
def test_torcher_next_to_a_building_does_not_burn_itself(gap):
    w = faction_arena()
    keep_alive(w)
    bar = w.spawn_building(COALITION, "barracks", 20, 10)
    x0 = bar.rect_px()[0]
    fl = w.spawn_unit(RAIDERS, "flamethrower", x0 - gap * TILE, bar.y)
    w.cmd_attack([fl.id], bar.id)
    run(w, 8.0)
    assert fl.alive and fl.hp == fl.max_hp
    assert bar.hp < bar.max_hp - 150


@pytest.mark.parametrize("gap", [0.5, 0.8])
def test_torcher_flaming_an_adjacent_vehicle_does_not_burn_itself(gap):
    w = faction_arena()
    keep_alive(w)
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(10))
    # a buggy: a heavy tank that is nudged would crush the torcher (B5)
    tank = w.spawn_unit(COALITION, "buggy", T(10) + gap * TILE, T(10))
    disarm(tank)
    tank.max_hp = tank.hp = 1e6
    fl.order = tank.order = "guard"     # both hold their ground
    run(w, 6.0)
    assert fl.alive and fl.hp == fl.max_hp
    assert tank.hp < tank.max_hp                        # it was flamed


def test_flame_patches_still_burn_other_units_next_to_the_torcher():
    w = faction_arena()
    keep_alive(w)
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(10))
    sol = w.spawn_unit(COALITION, "soldier", T(10) + 0.5 * TILE, T(10))
    disarm(sol)
    run(w, 3.0)
    assert not sol.alive and fl.alive and fl.hp == fl.max_hp


# ---------------------------------------------------------------------------
# ECO-3: low power does not slow the barracks / main building
# (tests/test_economy.py checks the speeds; here the energy consumers)
# ---------------------------------------------------------------------------

def test_low_power_slows_the_heliport_but_not_the_main_building():
    w = arena()
    hq, heli, sc1, sc2 = base(w, 0, "heliport", "science_center", "science_center")
    for x in (30, 34, 38):
        w.spawn_building(0, "science_center", x, 12)
    w.update(SIM_DT)
    p = w.players[0]
    assert p.low_power
    p.oil = 50000
    w.cmd_train(hq.id, "bulldozer")
    w.cmd_train(heli.id, "light_heli")
    run(w, 1.0)
    bt_hq = data.unit_def(p.faction, "bulldozer").build_time
    bt_he = data.unit_def(p.faction, "light_heli").build_time
    assert hq.queue[0]["progress"] == pytest.approx(1.0 / bt_hq, rel=0.05)
    assert heli.queue[0]["progress"] == pytest.approx(
        data.LOW_POWER_PRODUCTION_FACTOR / bt_he, rel=0.05)


# ---------------------------------------------------------------------------
# ECO-4: the ENABLE tooltip describes switching on
# ---------------------------------------------------------------------------

def test_enable_button_tooltip_says_switch_on(make_app):
    app = make_app()
    g = app.top
    w = g.world
    sc = None
    for ty in range(4, w.map.height - 4):
        for tx in range(4, w.map.width - 4):
            if not w.placement_problem(0, "science_center", tx, ty):
                sc = w.spawn_building(0, "science_center", tx, ty)
                break
        if sc is not None:
            break
    assert sc is not None
    select(app, [sc])
    lines = []
    title = g.hud._ability_tooltip(abil(g, "power"), lines)
    assert title == "Disable" and "off" in lines[0][0]
    assert w.cmd_set_enabled(sc.id, False) and not sc.enabled
    select(app, [sc])
    lines = []
    title = g.hud._ability_tooltip(abil(g, "power"), lines)
    txt = lines[0][0]
    assert title == "Enable" and "on again" in txt and "off" not in txt
    assert str(-sc.defn.power) in txt


# ---------------------------------------------------------------------------
# QA-3: the science center (heavy tanks since K1) is not held back long
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("difficulty", ["normal", "hard"])
def test_ai_saves_for_the_science_center_soon_even_without_a_heavy_heli(difficulty):
    from test_v3_ai import _place, _setup
    from wasteland.ai import PROFILES, SCIENCE_HELI_WAIT
    assert SCIENCE_HELI_WAIT <= 120.0
    w, ai, hq = _setup(difficulty=difficulty)
    for role, (dx, dy) in (("power_plant", (5, 0)), ("power_plant", (5, 4)),
                           ("refinery", (-5, 4)), ("barracks", (6, 8)),
                           ("vehicle_factory", (-7, -6)), ("heliport", (-9, 8))):
        _place(w, 1, role, hq.tx + dx, hq.ty + dy)
    for f in sorted(w.map.oil_fields,
                    key=lambda f: math.hypot(f.cx - hq.tx, f.cy - hq.ty))[:2]:
        w.spawn_building(1, "oil_rig", *ai._rig_spots(f, hq.x, hq.y)[0])
    w.players[1].oil = 0.0
    can_build = w.can_build_role
    w.can_build_role = lambda pid, role: can_build(pid, role) \
        if role == "science_center" else (False, "")
    w.time = PROFILES[difficulty]["science_after"] + SCIENCE_HELI_WAIT + 1.0
    assert not any(u.role == "heavy_heli" for u in w.units_of(1))
    assert ai._next_build(w.buildings_of(1)) == "science_center"
    assert ai.planned_essential              # saved for at once: heavies need it
