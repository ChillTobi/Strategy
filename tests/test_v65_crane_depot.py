"""Section 72: a support ship in Constructor mode (crane) also builds the Main Dock and the
Refinery (from the water next to them) and the Oil Reservoir ("depot", also in the water)."""
import json
import math

import pytest
from test_content_ui import app, bank  # noqa: F401

from tests.test_v63_naval3 import _constructor, _run
from wasteland import data
from wasteland.mapgen import WATER
from wasteland.settings import TILE
from wasteland.world import (CRANE_NEEDED_REASON, CRANE_NO_WATER_REASON, World)

ROLES = ("harbor", "refinery", "oil_reservoir")


def _spots(w, role, builder, near=None, cond=None, limit=1):
    """Placements of ``role`` the crane accepts (nearest to ``near`` first)."""
    near = near or builder.tile()
    c = sorted((math.hypot(x - near[0], y - near[1]), x, y)
               for y in range(2, w.map.height - 4) for x in range(2, w.map.width - 4)
               if (cond is None or cond(x, y)) and w.placement_problem(0, role, x, y,
                                                                       builder=builder) == "")
    assert c, f"no spot for {role}"
    return [(x, y) for _d, x, y in c[:limit]]


def _wet(w, role, x, y):
    fw, fh = data.building_def("coalition", role).footprint
    return [w.map.tile(x + i, y + j) == WATER for j in range(fh) for i in range(fw)]


@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_crane_menu_lists_dock_refinery_and_depot(fac):
    menu = data.construction_menu(fac, naval=True)
    assert menu == ("sea_oil_rig", "harbor", "refinery", "oil_reservoir", "cannon_tower",
                    "sea_wall")
    land = data.construction_menu(fac)
    assert all(r in land for r in ROLES) and "sea_oil_rig" not in land
    d = data.building_def(fac, "oil_reservoir")
    assert d.water_mode == "dual" and d.cost == 300 and d.naval_cost == 0


def test_a_constructor_builds_a_main_dock_on_a_shore():
    w, hb, rig, ref, tk = _constructor()
    x, y = _spots(w, "harbor", tk, cond=lambda x, y: any(_wet(w, "harbor", x, y))
                  and not all(_wet(w, "harbor", x, y)))[0]
    oil0 = w.players[0].oil
    assert w.cmd_build(tk.id, "harbor", x, y)
    assert w.players[0].oil == pytest.approx(oil0 - 3500)
    site = next(b for b in w.buildings_of(0) if b.role == "harbor" and b.id != hb.id)
    assert _run(w, 120, lambda: site.complete)
    assert site.in_water and w.at_harbor(tk)


def test_a_constructor_builds_a_refinery_partly_in_the_water_for_2500():
    w, hb, rig, ref, tk = _constructor()
    x, y = _spots(w, "refinery", tk, cond=lambda x, y: any(_wet(w, "refinery", x, y)))[0]
    assert w.build_cost(0, "refinery", x, y) == 2500
    oil0 = w.players[0].oil
    assert w.cmd_build(tk.id, "refinery", x, y)
    assert w.players[0].oil == pytest.approx(oil0 - 2500)
    site = next(b for b in w.buildings_of(0) if b.role == "refinery" and b.id != ref.id)
    assert _run(w, 120, lambda: site.complete)
    assert site.in_water and site.defn.water_free_unit is None
    # on dry land the ship cannot reach it (no open water next to it)
    dry = next((x, y) for y in range(3, w.map.height - 5) for x in range(3, w.map.width - 5)
               if w.placement_problem(0, "refinery", x, y) == ""
               and not any(w.npf.passable(rx, ry) for rx, ry in w._ring_rect(x, y, 3, 2))
               and not any(_wet(w, "refinery", x, y)))
    assert w.placement_problem(0, "refinery", *dry, builder=tk) == CRANE_NO_WATER_REASON
    dz = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert w.placement_problem(0, "refinery", *dry, builder=dz) == ""
    assert w.build_cost(0, "refinery", *dry) == 2000


def _wet_depot_spot(w, ref, tk):
    return _spots(w, "oil_reservoir", tk, near=(ref.tx, ref.ty),
                  cond=lambda x, y: all(_wet(w, "oil_reservoir", x, y)))[0]


def test_a_depot_in_the_water_touches_the_refinery_and_works_like_on_land():
    w, hb, rig, ref, tk = _constructor()
    x, y = _wet_depot_spot(w, ref, tk)
    assert w._depot_contact(0, x, y, 2, 1)
    dz = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert w.placement_problem(0, "oil_reservoir", x, y, builder=dz) != ""
    assert w.placement_problem(0, "oil_reservoir", x, y) == ""        # (no builder: the tile)
    assert w.build_cost(0, "oil_reservoir", x, y) == 300
    cap0, oil0 = w.oil_capacity(0), w.players[0].oil
    assert w.cmd_build(tk.id, "oil_reservoir", x, y)
    assert w.players[0].oil == pytest.approx(oil0 - 300)
    dep = next(b for b in w.buildings_of(0) if b.role == "oil_reservoir")
    assert dep.in_water and dep.plan and w.npf.passable(x, y)
    assert _run(w, 60, lambda: dep.complete) and not w.npf.passable(x, y)
    assert w.oil_capacity(0) == cap0 + 1000
    # a second one chains onto the first, in the water or on land
    nxt = _spots(w, "oil_reservoir", tk, near=(x, y), cond=lambda a, b: all(_wet(w, "oil_reservoir", a, b))
                 and w._depot_contact(0, a, b, 2, 1) and (a, b) != (x, y))[0]
    assert nxt != (x, y)
    # targetable, repairable, sellable
    assert dep.alive and w.can_sell(dep.id)[0]
    dep.hp = dep.max_hp / 2
    assert w.building_repairable(dep, tk)
    oil1 = w.players[0].oil
    assert w.cmd_sell(dep.id) > 0 and w.players[0].oil > oil1
    assert w.oil_capacity(0) == cap0 and w.npf.passable(x, y)


def test_a_depot_in_the_water_explodes_with_oil():
    w, hb, rig, ref, tk = _constructor()
    x, y = _wet_depot_spot(w, ref, tk)
    dep = w.spawn_building(0, "oil_reservoir", x, y, complete=True)
    w.players[0].oil = w.oil_capacity(0)
    w.drain_events()
    w.damage(dep, dep.max_hp + 10, 1)
    assert not dep.alive
    ev = [e for e in w.drain_events() if e["type"] == "reservoir_burst"]
    assert ev and ev[0]["oil"] > 0
    assert w.npf.passable(x, y)


def test_refusals():
    w, hb, rig, ref, tk = _constructor()
    x, y = _wet_depot_spot(w, ref, tk)
    # in the water but touching no refinery / depot
    far = next((a, b) for b in range(3, w.map.height - 4) for a in range(3, w.map.width - 4)
               if all(_wet(w, "oil_reservoir", a, b)) and not w._depot_contact(0, a, b, 2, 1)
               and w.map.bridge_at(a, b) is None and w.map.bridge_at(a + 1, b) is None
               and w.npf.passable(a, b) and w.npf.passable(a + 1, b))
    assert "Must touch" in w.placement_problem(0, "oil_reservoir", *far, builder=tk)
    w.drain_events()
    assert not w.cmd_build(tk.id, "oil_reservoir", *far)
    # a bulldozer cannot build in the water
    dz = next(u for u in w.units_of(0) if u.role == "bulldozer")
    assert w.placement_problem(0, "oil_reservoir", x, y, builder=dz) != ""
    assert not w.cmd_build(dz.id, "oil_reservoir", x, y)
    # a Tanker-mode ship cannot build at all
    other = w.spawn_unit(0, "oil_tanker", tk.x, tk.y)
    oil0 = w.players[0].oil
    w.drain_events()
    assert not w.cmd_build(other.id, "oil_reservoir", x, y)
    assert [e["reason"] for e in w.drain_events() if e["type"] == "cannot_build"] == [
        CRANE_NEEDED_REASON]
    assert w.players[0].oil == oil0
    # a crane builds nothing without a water mode
    assert w.placement_problem(0, "power_plant", *_spots(w, "power_plant", dz)[0],
                               builder=tk) != ""


def test_unexplored_water_is_refused():
    w, hb, rig, ref, tk = _constructor()
    x, y = _wet_depot_spot(w, ref, tk)
    w.fog_of_war = True
    p = w.players[0]
    W = w.map.width
    for i in range(2):
        p.explored[y * W + x + i] = 0
    assert w.placement_problem(0, "oil_reservoir", x, y, builder=tk) == "Unexplored area"


def test_save_round_trip_while_the_ship_is_under_way_and_after():
    w, hb, rig, ref, tk = _constructor()
    x, y = _wet_depot_spot(w, ref, tk)
    assert w.cmd_build(tk.id, "oil_reservoir", x, y)
    _run(w, 1.5)
    dep = next(b for b in w.buildings_of(0) if b.role == "oil_reservoir")
    assert not dep.complete
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert json.dumps(w2.to_dict(), sort_keys=True) == json.dumps(d, sort_keys=True)
    assert w2.get(dep.id).in_water
    _run(w, 60)
    _run(w2, 60)
    assert w.get(dep.id).complete and w2.get(dep.id).complete
    assert json.dumps(w2.to_dict(), sort_keys=True) == json.dumps(w.to_dict(), sort_keys=True)
    w3 = World.from_dict(json.loads(json.dumps(w2.to_dict())))
    assert w3.get(dep.id).in_water and w3.oil_capacity(0) == w2.oil_capacity(0)


# -- UI: crane menu, tooltip and the ghost in the water ------------------------------------
def _app_with_lake(app):
    """The quickstart game with a 9 x 7 lake carved next to the base, a refinery on its
    shore and a support ship in Constructor mode on it."""
    from wasteland.mapgen import SAND
    g = app.top
    w = g.world
    hq = next(e for e in w.entities.values() if e.kind == "building" and e.owner == 0)
    W = w.map.width
    lx, ly = next((x, y) for x in range(W - 14, 3, -1) for y in range(3, w.map.height - 12)
                  if all(not w.building_grid[(y + j) * W + x + i]
                         for j in range(-1, 10) for i in range(-3, 12)))
    for y in range(ly, ly + 9):
        for x in range(lx, lx + 11):
            w.map.tiles[y * w.map.width + x] = WATER if x > lx + 1 else SAND
    w.refresh_terrain()
    w.players[0].oil = 20000.0
    w.fog_of_war = False
    ref = w.spawn_building(0, "refinery", lx - 1, ly + 3, complete=True)
    tk = w.spawn_unit(0, "oil_tanker", (lx + 6) * TILE, (ly + 4) * TILE)
    tk.tank_mode = "mixed"
    return g, w, ref, tk, (lx, ly)


def test_crane_menu_buttons_tooltip_and_ghost(app):
    from test_v9_front import select
    g, w, ref, tk, (lx, ly) = _app_with_lake(app)
    select(app, [tk])
    assert g.hud._construction_menu() == data.CRANE_MENU_ORDER
    btn = {b.role: b for b in g.hud.buttons}
    assert btn["oil_reservoir"].cost == 300 and btn["cannon_tower"].cost == 1000
    assert btn["harbor"].cost == 3500 and btn["refinery"].cost == 2000
    g.hud.hover_button = btn["oil_reservoir"]
    surf = app.screen if hasattr(app, "screen") else pygame.display.get_surface()
    g.hud.draw_tooltip(surf)
    # the ghost of a depot in the water next to the refinery is valid for the ship only
    inp = g.input
    inp.placement_role = "oil_reservoir"
    rx, ry = ref.tx, ref.ty
    spot = next((x, y) for y in range(ly, ly + 8) for x in range(lx, lx + 10)
                if w.placement_problem(0, "oil_reservoir", x, y, builder=tk) == "")
    inp.placement_tile = spot
    info = inp.placement_info()
    assert info["valid"] and all(ok for _x, _y, ok in info["tiles"])
    dozer = next(u for u in w.units_of(0) if u.role == "bulldozer")
    select(app, [dozer])
    inp.placement_role, inp.placement_tile = "oil_reservoir", spot
    info = inp.placement_info()
    assert not info["valid"] and not any(ok for _x, _y, ok in info["tiles"])
    assert (rx, ry) != spot
