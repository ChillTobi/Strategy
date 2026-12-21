"""The Medic and Advanced Medic Training are Coalition only."""
import json

from wasteland import data
from wasteland.world import World


def _world(faction):
    w = World(5, "small", human_faction=faction, fog_of_war=False)
    w.players[0].oil = 9000
    return w


def test_raiders_cannot_train_or_research_medics():
    w = _world("raiders")
    ok, why = w.can_produce(0, "medic")
    assert not ok
    assert not data.unit_available("raiders", "medic")
    assert not data.upgrade_available("raiders", "medic_training")
    assert "medic" not in data.faction_units("raiders")
    assert "medic_training" not in data.faction_upgrades("raiders")


def test_coalition_keeps_the_medic():
    w = _world("coalition")
    assert data.unit_available("coalition", "medic")
    assert data.upgrade_available("coalition", "medic_training")
    assert "medic" in data.faction_units("coalition")


def test_old_raiders_save_with_a_medic_still_loads():
    w = _world("raiders")
    u = w.spawn_unit(0, "medic", 300.0, 300.0)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert any(x.role == "medic" for x in w2.units_of(0))
    for _ in range(20):
        w2.update(0.05)
