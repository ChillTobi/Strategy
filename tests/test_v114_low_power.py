"""Section 114: what stops and what slows down without power."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.settings import SIM_DT
from tests.test_v3_air import arena


def dark(w):
    for y in (2, 6, 10):
        w.spawn_building(0, "science_center", 2, y)
    w.update(SIM_DT)
    assert w.players[0].low_power


def test_factors():
    assert data.LOW_POWER_PRODUCTION_FACTOR == data.LOW_POWER_RESUPPLY_FACTOR == pytest.approx(1 / 3)


@pytest.mark.parametrize("role", ["cannon_tower", "flak_tower"])
def test_towers_cannot_fire(role):
    w = arena()
    t = w.spawn_building(0, role, 30, 30)
    dark(w)
    assert t.defn.needs_power_to_fire and not t.powered


def test_no_com_station_recon_or_minimap():
    w = arena()
    c = w.spawn_building(0, "com_station", 30, 30)
    dark(w)
    assert w.can_recon(c.id) == (False, "No power") and not w.has_radar(0)


def test_a_deep_field_below_half_cannot_be_pumped():
    w = arena()
    field = w.map.oil_fields[0]
    rig = w.spawn_building(0, "oil_rig", *field.rig_spots[0])
    assert rig.field_id == field.id
    for deep, share, lit, pumps in [(True, 0.4, True, True), (True, 0.4, False, False),
                                    (True, 0.6, False, True), (False, 0.4, False, True)]:
        if not lit and not w.players[0].low_power:
            dark(w)
        field.deep, field.reserve, rig.stored_oil = deep, field.capacity * share, 0.0
        w.pump_rig(rig, 1.0)
        assert (rig.stored_oil > 0) == pumps, (deep, share, lit)
