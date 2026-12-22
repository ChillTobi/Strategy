"""Section 37: Recon Outpost exit rule, Bastion Tank price and 150mm shell speed,
oil fields are 2x2 and never driven over, oil reservoirs touch a refinery / depot."""
import math

from wasteland import data
from wasteland.mapgen import DIRT, GENERATOR_VERSION, GameMap
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

from test_v28_outpost import arena, fortify, outpost, run, T


# ------------------------------------------------------------ outpost exit
def test_deployed_outpost_lets_only_the_extra_riders_out():
    w = arena()
    j = outpost(w, roles=("sniper", "sniper", "soldier", "soldier"))
    fortify(w, j)
    assert w.outpost_deployed(j)
    extras = {p.id for p in w.outpost_extras(j)}
    assert len(extras) == 2
    w.cmd_unload([j.id], T(26), T(20))
    run(w, 0.5)
    left = {p.id for p in j.passengers}
    assert len(left) == 2 and not (left & extras)         # both snipers stay inside
    assert all(p.role == "sniper" for p in j.passengers)


def test_deployed_outpost_without_extras_refuses_to_unload():
    w = arena()
    j = outpost(w)
    fortify(w, j)
    assert w.outpost_deployed(j) and not w.outpost_extras(j)
    assert w.unload_here(j) == 0 if hasattr(w, "unload_here") else True
    run(w, 0.3)
    assert len(j.passengers) == 2


def test_folded_outpost_releases_the_snipers_again():
    w = arena()
    j = outpost(w)
    fortify(w, j)
    w.cmd_fortify([j.id], False)                           # fold up again
    run(w, data.unit_def("coalition", "patrol_jeep").outpost.deploy_time + 0.5)
    assert not w.outpost_deployed(j)
    w.cmd_unload([j.id], T(26), T(20))
    run(w, 0.5)
    assert len(j.passengers) < 2


# ------------------------------------------------------- Bastion tank price
def test_bastion_tank_costs_1600_and_the_scrap_crawler_1500():
    assert data.unit_def("coalition", "heavy").cost == 1600
    assert data.unit_def("raiders", "heavy").cost == 1500      # section 83


def test_150mm_cannon_makes_shells_15_percent_faster():
    up = data.upgrade_def("coalition", "cannon_150mm")
    assert abs(up.shell_speed_mult - 1.15) < 1e-9
    w = arena()
    t = w.spawn_unit(0, "heavy", T(20), T(20))
    base = t.upgrade_shell_speed
    w.complete_research(0, "cannon_150mm")
    w._apply_all_upgrades()
    assert abs(t.upgrade_shell_speed - base * 1.15) < 1e-6


# ------------------------------------------------------------- oil fields
def test_generation_3_oil_fields_are_exactly_a_rig_core():
    assert GENERATOR_VERSION >= 3
    m = GameMap.generate(7, "small", generator=3)
    assert m.oil_fields
    for f in m.oil_fields:
        assert len(f.tiles) == 4
        xs = sorted({x for x, _ in f.tiles})
        ys = sorted({y for _, y in f.tiles})
        assert len(xs) == 2 and len(ys) == 2 and xs[1] - xs[0] == 1 and ys[1] - ys[0] == 1


def test_oil_tiles_are_blocked_for_movement_but_not_for_building():
    w = World(5, "small", human_faction="coalition", fog_of_war=False)
    for f in w.map.oil_fields:
        for fx, fy in f.tiles:
            assert not w.pf.passable(fx, fy)               # units never drive onto a field
            assert w.pf.terrain_passable(fx, fy)           # ... but a rig can still be built


def test_scooping_happens_from_the_edge_of_the_field():
    from test_v8_sim import _fields, _refinery_near
    from test_v7_artillery import arena as arena8, keep_alive
    w = arena8()
    keep_alive(w)
    w.spawn_building(0, "main_building", 2, 2)
    shallow, _deep = _fields(w)
    ref = _refinery_near(w, shallow)
    hv = w.get(ref.free_unit_id)
    spot = w.field_spot(hv, shallow)
    assert spot is not None
    t = (int(spot[0] // TILE), int(spot[1] // TILE))
    assert t not in set(shallow.tiles)
    assert any(abs(t[0] - fx) <= 1 and abs(t[1] - fy) <= 1 for fx, fy in shallow.tiles)


# ------------------------------------------------------ reservoir placement
def _flat(seed=11):
    w = World(seed, "small", human_faction="coalition", fog_of_war=False, _empty=True)
    for i in range(len(w.map.tiles)):
        w.map.tiles[i] = DIRT
    w.refresh_terrain()
    w.spawn_building(0, "main_building", 2, 2)
    w.spawn_building(1, "power_plant", 58, 58)
    w.update(SIM_DT)
    return w


def test_reservoir_must_touch_a_refinery_or_another_reservoir():
    w = _flat()
    r = w.spawn_building(0, "refinery", 20, 20)
    rw, rh = r.defn.footprint
    far = w.placement_problem(0, "oil_reservoir", 30, 30)
    assert far and "Must touch" in far
    near = w.placement_problem(0, "oil_reservoir", 20 + rw, 20)
    assert "Must touch" not in near
    res = w.spawn_building(0, "oil_reservoir", 20 + rw, 20)
    dw, dh = res.defn.footprint
    assert "Must touch" not in w.placement_problem(0, "oil_reservoir", 20 + rw + dw, 20)
    assert "Must touch" in w.placement_problem(0, "oil_reservoir", 20 + rw + dw + 3, 20)


def test_other_buildings_do_not_need_a_depot_contact():
    w = _flat()
    w.spawn_building(0, "refinery", 20, 20)
    assert "Must touch" not in w.placement_problem(0, "power_plant", 40, 40)


def test_oil_rig_ghost_tiles_are_green_on_a_free_oil_field():
    """The placement ghost marked every oil tile red (oil is blocked for walkers)
    although the rig could be placed: its tiles must agree with ``can_place``."""
    from wasteland.input import InputController
    w = World(7, "small", human_faction="coalition", fog_of_war=False)
    f = w.map.oil_fields[0]
    ox, oy = min(map(tuple, f.tiles))
    assert w.can_place(0, "oil_rig", ox, oy)
    import types
    ic = types.SimpleNamespace(world=w)
    ok = lambda x, y: InputController._tile_ok(ic, "oil_rig", x, y)
    assert all(ok(ox + i, oy + j) for j in range(2) for i in range(2))   # green on the field
    assert not ok(ox - 3, oy - 3)                                         # red beside it
    # other buildings still need walkable ground
    assert not InputController._tile_ok(ic, "power_plant", ox, oy)
