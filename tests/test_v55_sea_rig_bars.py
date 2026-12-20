"""Section 55: offshore fields hold 100% more oil; the Sea Oil Rig shows reserve and fill bars."""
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


def test_corvette_hull_is_20_percent_longer():
    from wasteland import models
    assert models.CORVETTE_LENGTH == 1.2
    assert models.CORVETTE_LENGTH * 35.0 == 42.0


def test_tanker_holds_1000_and_is_slower_when_loaded():
    tk = data.unit_def("coalition", "oil_tanker")
    assert tk.cargo_capacity == 1000 and tk.mixed_capacity == 600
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
