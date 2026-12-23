"""Section 98: a support ship reaches a building in open water to repair it."""
import pytest
from test_content_ui import app, bank  # noqa: F401

from tests.test_v63_naval3 import _constructor, _run
from tests.test_v65_crane_depot import _spots
from wasteland.mapgen import WATER


@pytest.mark.parametrize("role", ["cannon_tower", "oil_reservoir"])
def test_a_support_ship_sails_to_a_building_in_the_water_and_repairs_it(role):
    w, hb, rig, ref, tk = _constructor()
    w.players[0].oil = 20000

    def deep(x, y):                     # water all round: no land tile next to it
        return all(w.map.in_bounds(x + i, y + j) and w.map.tile(x + i, y + j) == WATER
                   for i in range(-1, 3) for j in range(-1, 3))
    spots = _spots(w, role, tk, cond=deep, limit=400)
    x, y = spots[min(len(spots) - 1, 150)]                      # some way off
    b = w.spawn_building(0, role, x, y)
    b.hp = 0.6 * b.max_hp
    w.drain_events()
    assert w.cmd_repair_building([tk.id], b.id) == 1
    seen = []

    def done():
        seen.extend(e for e in w.drain_events() if e.get("type") == "cannot_build")
        return b.hp >= b.max_hp - 1e-6
    assert _run(w, 120, done), (tk.order, tk.x, tk.y, b.x, b.y, seen)
    assert not seen
