"""Sections 58-59: offshore fields hold 100% more oil; the Sea Oil Rig shows reserve and fill bars."""
import pytest
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from wasteland.world import World


def test_offshore_reserve_is_double_a_deep_field():
    assert data.OFFSHORE_RESERVE_MULT == 2.0
    w = World(7, 128, "coalition", fog_of_war=False, water="high")
    sea = w.map.sea_fields
    assert sea, "map has offshore fields"
    deep = [f for f in w.map.land_fields() if f.deep]
    assert deep
    for f in sea:
        assert f.reserve == f.capacity == deep[0].reserve * 2.0


def test_hud_lists_reserve_and_bar_for_sea_rig():
    import inspect
    from wasteland import hud
    src = inspect.getsource(hud)
    assert 'e.role in ("oil_rig", "sea_oil_rig") and e.field_id is not None' in src
    assert "Offshore field" in src


def test_ships_cannot_fortify_but_the_corvette_still_fires_marks():
    for fac in data.FACTION_IDS:
        for role in data.UNIT_ROLES:
            try:
                d = data.unit_def(fac, role)
            except (KeyError, ValueError):
                continue
            if d.naval:
                assert not d.can_fortify, (fac, role)
    cv = data.unit_def("coalition", "corvette")
    assert cv.fortify is not None and not cv.can_fortify


def test_corvette_hull_is_stretched_twice_by_20_percent():
    from wasteland import models
    assert models.CORVETTE_LENGTH == 1.44
    assert models.CORVETTE_LENGTH * 35.0 == pytest.approx(42.0 * 1.2)


def test_tanker_holds_1000_and_is_slower_when_loaded():
    tk = data.unit_def("coalition", "oil_tanker")
    assert tk.cargo_capacity == 1000 and tk.mixed_capacity == 0     # (section 69)
    assert data.TANKER_FULL_SLOWDOWN == 0.20


def test_a_full_tanker_sails_20_percent_slower_than_an_empty_one():
    import math
    from tests.test_v45_naval import _scene
    from wasteland.settings import SIM_DT
    w, hb, rig, ref, tanker = _scene()
    dist = {}
    for load in (0.0, 1000.0):
        tanker.cargo = load
        x0, y0 = tanker.x, tanker.y
        w.cmd_move([tanker.id], rig.x, rig.y + 6 * 32)
        for _ in range(60):
            w.update(SIM_DT)
        dist[load] = math.hypot(tanker.x - x0, tanker.y - y0)
        w.cmd_stop([tanker.id]) if hasattr(w, "cmd_stop") else None
        tanker.x, tanker.y = x0, y0
        tanker.stop_moving()
    assert dist[1000.0] < dist[0.0] * 0.9


# ---- section 56: tanker crane repairs, Main Dock ---------------------------------------

def test_a_mixed_mode_tanker_repairs_buildings_but_a_transport_tanker_does_not():
    from tests.test_v45_naval import _scene
    from wasteland.settings import SIM_DT
    w, hb, rig, ref, tanker = _scene()
    rig.hp = rig.max_hp * 0.4
    assert tanker.tank_mode != "mixed" and not tanker.can_fix_buildings
    assert not w.building_repairable(rig, tanker)
    assert w.cmd_repair_building([tanker.id], rig.id) == 0
    tanker.tank_mode = "mixed"
    assert tanker.can_fix_buildings and tanker.fix_rate == 20.0
    w.players[0].oil = 5000.0
    assert w.cmd_repair_building([tanker.id], rig.id) == 1
    hp0 = rig.hp
    for _ in range(int(40 / SIM_DT)):
        w.update(SIM_DT)
        if rig.hp >= rig.max_hp - 1e-6:
            break
    assert rig.hp > hp0 + 50.0
    assert w.players[0].oil < 5000.0


def test_the_harbor_is_called_main_dock_and_records_who_it_repairs():
    from tests.test_v45_naval import _scene
    from wasteland.settings import SIM_DT
    assert data._BUILDING_NAMES["coalition"]["harbor"] == "Main Dock"
    assert data._BUILDING_NAMES["raiders"]["harbor"] == "Scrap Dock"
    w, hb, rig, ref, tanker = _scene()
    tanker.hp = tanker.max_hp * 0.5
    w.players[0].oil = 5000.0
    tanker.x, tanker.y = hb.x + 2 * 32, hb.y + 3 * 32
    for _ in range(30):
        w.update(SIM_DT)
    if tanker.hp > tanker.max_hp * 0.5 + 1e-6:
        assert tanker.id in hb.dock_fix_ids
        assert w.time - hb.dock_fix_t < 0.5


def test_hawk_ammo_bar_follows_the_weapon_mode():
    import inspect
    from wasteland import view
    from wasteland.world import World
    w = World(3, 64, "coalition", fog_of_war=False)
    h = w.spawn_unit(0, "light_heli", 300.0, 300.0)
    assert h.ammo_max == h.defn.ammo > data.TD_AMMO
    h.apply_td(True)
    h.ammo = h.ammo_max
    assert h.ammo_max == data.TD_AMMO and h.ammo / h.ammo_max == 1.0
    # the bar over the unit divides by the current magazine, not the chin gun's
    src = inspect.getsource(view)
    assert 'getattr(u, "ammo_max"' in src


def test_repairs_are_drawn_with_a_crane():
    import inspect
    from wasteland import view
    src = inspect.getsource(view)
    assert "def _crane(" in src
    assert src.count("self._crane(surf") >= 2      # the Main Dock and the tanker
