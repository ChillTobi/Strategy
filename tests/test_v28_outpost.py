"""Recon Outpost (docs/ARCHITECTURE.md section 34): a Patrol Jeep with two snipers
aboard and the scanner upgrade (Recon Drop) researched."""
import json

import pytest

from wasteland import data
from wasteland.mapgen import DIRT
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena(faction="coalition", seed=11, fog=False):
    w = World(seed, "small", human_faction=faction, fog_of_war=fog, _empty=True)
    for i in range(len(w.map.tiles)):
        w.map.tiles[i] = DIRT
    w.refresh_terrain()
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)
    w.update(SIM_DT)
    return w


def T(t):
    return t * TILE + TILE / 2


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def outpost(w, roles=("sniper", "sniper"), research=True, x=20, y=20):
    j = w.spawn_unit(0, "patrol_jeep", T(x), T(y))
    for r in roles:
        w.board(j, w.spawn_unit(0, r, T(x + 2), T(y)))
    if research:
        w.complete_research(0, "recon_drop")
    run(w, 0.2)
    return j


def fortify(w, j):
    w.cmd_fortify([j.id])
    run(w, data.unit_def("coalition", "patrol_jeep").outpost.deploy_time + 0.5)


def test_needs_two_snipers_and_the_scanner_upgrade():
    w = arena()
    j = outpost(w, roles=("sniper",))
    assert not j.outpost_active and "needs 2 snipers on board (1/2)" in w.outpost_state(j.id)["reason"]
    j2 = outpost(w, research=False, x=30)
    w2 = arena()
    j2 = outpost(w2, research=False)
    assert not j2.outpost_active and "Recon Drop" in w2.outpost_state(j2.id)["reason"] or \
        "Scanner" in w2.outpost_state(j2.id)["reason"] or not j2.outpost_active
    w3 = arena()
    j3 = outpost(w3)
    assert j3.outpost_active and j3.display_name == "Recon Outpost"
    assert j3.troop_cap == 4 and j3.defn.troop_capacity == 2


def test_reverts_when_a_sniper_leaves():
    w = arena()
    j = outpost(w)
    assert j.outpost_active
    w.cmd_unload([j.id], T(24), T(20))
    run(w, 0.3)
    assert not j.outpost_active and j.display_name == "Patrol Jeep"


def test_fortify_takes_four_seconds_and_immobilises():
    w = arena()
    j = outpost(w)
    w.cmd_fortify([j.id])
    run(w, 2.0)
    assert j.fortify_state != "fortified" and not j.outpost_ready
    run(w, 2.3)
    assert j.fortify_state == "fortified" and j.outpost_ready and j.immobile
    w.cmd_fortify([j.id], False)
    run(w, 4.5)
    assert j.fortify_state != "fortified" and not j.outpost_ready


def test_fortified_outpost_is_hidden_until_enemies_are_close():
    w = arena()
    j = outpost(w)
    fortify(w, j)
    run(w, 0.5)
    assert j.hidden and not w.is_visible_to(j, 1)
    far = w.spawn_unit(1, "soldier", j.x + 10 * TILE, j.y)
    far.hold_fire = True
    run(w, 0.3)
    assert not w.is_visible_to(j, 1)
    far.x = j.x + 1.5 * TILE
    run(w, 0.3)
    assert w.is_visible_to(j, 1)


def test_detects_hidden_enemy_units_in_a_small_radius_only():
    w = arena()
    j = outpost(w)
    op = j.defn.outpost
    near = w.spawn_unit(1, "sniper", j.x + (op.detect_radius - 1) * TILE, j.y)
    far = w.spawn_unit(1, "sniper", j.x, j.y + (op.detect_radius + 4) * TILE)
    for e in (near, far):
        e.hold_fire = True
        e.hidden = True
    run(w, 1.0)
    assert near.reveal_t > 0 and w.is_visible_to(near, 0)
    assert far.reveal_t <= 0


def test_marks_only_when_fortified_and_with_a_longer_range():
    w = arena()
    j = outpost(w)
    ok, why = w.can_mark(j.id, T(20), T(30))
    assert not ok and "Fortify" in why
    fortify(w, j)
    assert j.defn.outpost.mark_range_px > w.mark_range_px(w.spawn_unit(0, "sniper", T(5), T(5)))
    ok, _ = w.can_mark(j.id, T(20), T(20 + int(j.defn.outpost.mark_range) - 2))
    assert ok
    ok, _ = w.can_mark(j.id, T(20), T(20 + int(j.defn.outpost.mark_range) + 6))
    assert not ok


def test_blips_show_hidden_enemies_as_markers_only():
    w = arena(fog=True)
    j = outpost(w)
    fortify(w, j)
    e = w.spawn_unit(1, "sniper", j.x + 11 * TILE, j.y)
    e.hold_fire = True
    run(w, 10)
    assert e.hidden and not w.is_visible_to(e, 0)
    assert any(b[2] == e.id for b in w.outpost_blips(0))
    e.x = j.x + 30 * TILE
    run(w, 0.3)
    assert not any(b[2] == e.id for b in w.outpost_blips(0))
    assert w.outpost_blips(1) == []


def test_extra_seats_shoot_only_when_fortified_and_fire_on_sight():
    w = arena()
    j = outpost(w, roles=("sniper", "sniper", "soldier", "soldier"))
    assert j.outpost_active and len(j.passengers) == 4
    extras = w.outpost_extras(j)
    assert len(extras) == 2

    def shots():
        return [p.last_fire for p in extras]

    before = shots()
    foe = w.spawn_unit(1, "soldier", j.x + 3 * TILE, j.y)
    foe.hold_fire = True
    run(w, 3.0)
    assert shots() == before                         # not fortified: nobody fires from inside
    fortify(w, j)
    foe2 = w.spawn_unit(1, "soldier", j.x + 3 * TILE, j.y + TILE)
    foe2.hold_fire = True
    run(w, 4.0)
    assert shots() != before                         # the two extra seats shoot
    mid = shots()
    j.hold_fire = True
    foe3 = w.spawn_unit(1, "soldier", j.x - 3 * TILE, j.y)
    foe3.hold_fire = True
    run(w, 3.0)
    assert shots() == mid


def test_a_third_sniper_counts_as_extra_seat_not_crew():
    w = arena()
    j = outpost(w, roles=("sniper", "sniper", "sniper", "soldier"))
    assert [p.role for p in w.outpost_extras(j)] == ["sniper", "soldier"]


def test_save_load_keeps_the_outpost():
    w = arena()
    j = outpost(w)
    fortify(w, j)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    j2 = w2.get(j.id)
    run(w2, 0.2)
    assert j2.outpost_active and j2.outpost_ready and j2.display_name == "Recon Outpost"
    assert j2.troop_cap == 4


def test_event_and_costs_and_order():
    w = arena()
    w.drain_events()
    outpost(w)
    assert any(e["type"] == "outpost" and e.get("active") for e in w.drain_events())
    assert data.unit_def("coalition", "ifv").cost == 700
    assert data.unit_def("coalition", "cannon_truck").cost == 900
    assert data.unit_def("coalition", "rocket_truck").cost == 1000
    assert "com_station" in data.unit_def("coalition", "cannon_truck").prereqs
    assert "com_station" in data.unit_def("raiders", "rocket_truck").prereqs
    assert data.building_def("coalition", "vehicle_factory").cost == 2000
    p = data.building_def("coalition", "vehicle_factory").produces
    assert p.index("ifv") == p.index("patrol_jeep") + 1
    assert not data.upgrade_available("raiders", "cannon_150mm")
    assert data.upgrade_available("coalition", "cannon_150mm")


def test_a_fortified_outpost_designates_targets_and_keeps_its_spot():
    w = arena()
    j = outpost(w)
    foe = w.spawn_unit(1, "heavy", T(20), T(32))
    foe.weapons, foe.cooldowns = [], []
    ok, why = w.can_designate(j.id, foe.id)
    assert not ok and "Fortify" in why
    assert not w.designator(j)
    fortify(w, j)
    assert w.designator(j)
    # further than a sniper on foot reaches, within the outpost's mark range
    sn = w.spawn_unit(0, "sniper", T(5), T(5))
    assert w.designate_range(j) >= j.defn.outpost.mark_range_px
    assert w.designate_range(j) >= w.designate_range(sn)
    assert w.can_designate(j.id, foe.id)[0]
    assert w.cmd_designate(j.id, foe.id)
    assert w.is_designated(foe.id, 0)
    assert "designate" in w.ability_state(j.id)
    x0, y0 = j.x, j.y
    run(w, 2)
    assert w.is_designated(foe.id, 0) and (j.x, j.y) == (x0, y0)
    # the target drives out of range: the dug-in outpost lets go instead of following
    foe.x = foe.y = T(58)
    run(w, 0.5)
    assert not w.is_designated(foe.id, 0) and (j.x, j.y) == (x0, y0)
    # folded up: no designation
    foe.x, foe.y = T(20), T(32)
    assert w.cmd_designate(j.id, foe.id)
    w.cmd_fortify([j.id], False)   # folded up
    run(w, j.defn.outpost.deploy_time + 0.5)
    assert not w.designator(j) and not w.is_designated(foe.id, 0)



def test_designate_mode_works_with_the_fortified_outpost_selected():
    from wasteland.input import InputController
    w = arena()
    j = outpost(w)
    import types
    ic = object.__new__(InputController)
    ic.game = types.SimpleNamespace(world=w, pid=0)
    ic.own_units = lambda: [j]
    assert ic.target_actors("designate") == []         # mobile: not yet
    fortify(w, j)
    assert ic.target_actors("designate") == [j]
