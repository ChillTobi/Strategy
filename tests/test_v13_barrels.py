"""Loose oil barrels: placement, harvester pick-up, explosions, saves."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.mapgen import GameMap
from wasteland.settings import MAP_SIZES, TILE
from wasteland.world import World


def world(seed=11, size="small", fog=False):
    return World(seed, size, fog_of_war=fog)


def run(w, seconds):
    for _ in range(int(round(seconds * 30))):
        w.update(1 / 30)


@pytest.mark.parametrize("size", list(MAP_SIZES))
def test_barrels_are_scattered_fairly(size):
    m = GameMap.generate(7, size)
    n = m.width
    assert len(m.barrels) >= 4 and len(m.barrels) % 2 == 0
    lo, hi = data.BARREL_OIL
    for tx, ty, oil in m.barrels:
        assert lo <= oil <= hi and oil % 10 == 0
        assert m.ground_passable(tx, ty) and m.field_at(tx, ty) is None
        for sx, sy in m.start_positions[:2]:
            assert ((tx - sx - 1.5) ** 2 + (ty - sy - 1.5) ** 2) ** 0.5 >= data.BARREL_KEEP_CLEAR
    # point-mirrored pairs with the same amount
    spots = {(tx, ty): oil for tx, ty, oil in m.barrels}
    for (tx, ty), oil in spots.items():
        assert spots.get((n - 1 - tx, n - 1 - ty)) == oil


def test_barrels_do_not_change_the_rest_of_the_map():
    a = GameMap.generate(7, "medium")
    d = a.to_dict()
    assert len(d["reserves"]) == len(a.oil_fields)
    assert GameMap.generate(7, "medium").barrels == a.barrels      # deterministic


def test_harvester_picks_up_a_barrel_without_a_refinery():
    w = world()
    b = w.barrels[0]
    h = w.spawn_unit(0, "harvester", b["x"] - 5 * TILE, b["y"])
    oil0 = w.players[0].oil
    assert w.smart_action([h.id], b["x"], b["y"]) == "harvest"
    w.cmd_smart([h.id], b["x"], b["y"])
    run(w, 25)
    assert b not in w.barrels
    assert w.players[0].oil == oil0 + b["oil"]
    assert h.cargo == 0                                   # straight to the bank
    ev = [e for e in w.drain_events() if e["type"] == "barrel_collected"]
    assert len(ev) == 1 and ev[0]["oil"] == b["oil"] and ev[0]["pid"] == 0


def test_only_harvesters_pick_up_and_the_fog_hides_unseen_barrels():
    w = world(fog=True)
    b = w.barrels[0]
    s = w.spawn_unit(0, "soldier", b["x"], b["y"])
    run(w, 2)
    assert b in w.barrels                                 # a soldier does not take it
    w.kill(s)
    far = next(x for x in w.barrels if not w.barrel_seen(x, 0))
    h = w.spawn_unit(0, "harvester", far["x"] - 5 * TILE, far["y"])
    assert w.barrel_at(far["x"], far["y"], 0) is None     # unexplored: no right-click target
    assert w.smart_action([h.id], far["x"], far["y"]) == "move"


def test_a_shell_sets_off_the_barrel_and_the_chain_reaction():
    w = world()
    b = w.barrels[0]
    b2 = {"id": 99, "x": b["x"] + 30, "y": b["y"], "oil": 800.0, "hp": data.BARREL_HP,
          "burn": 0.0}
    w.barrels.append(b2)
    near = w.spawn_unit(1, "soldier", b["x"] + 12, b["y"] + 10)
    tank = w.spawn_unit(0, "heavy", b["x"] - 5 * TILE, b["y"])
    w.cmd_attack_ground([tank.id], b["x"], b["y"])
    run(w, 8)
    assert b not in w.barrels and b2 not in w.barrels      # the second went off too
    assert not near.alive
    ev = [e["type"] for e in w.drain_events()]
    assert ev.count("barrel_explode") == 2


def test_bigger_barrels_blow_harder():
    w = world()
    w.barrels.clear()
    for i, oil in enumerate((200.0, 1000.0)):
        x = (20 + 30 * i) * TILE
        w.barrels.append({"id": i + 1, "x": x, "y": 20 * TILE, "oil": oil,
                          "hp": 0.0, "burn": 0.0, "fuse": 0.0})
    w.update(1 / 30)
    ev = {e["oil"]: e["radius"] for e in w.drain_events() if e["type"] == "barrel_explode"}
    assert ev[1000.0] > ev[200.0] > 0


def test_fire_sets_a_barrel_off_after_a_moment():
    w = world()
    b = w.barrels[0]
    w.add_fire(0, b["x"], b["y"], data.FireDef(kind="patch", radius=1.5, duration=10.0,
                                               intensity=1.0))
    run(w, data.BARREL_FIRE_FUSE + 1.0)
    assert b not in w.barrels


def test_harvester_wreck_blast_sets_off_a_barrel():
    w = world()
    b = w.barrels[0]
    h = w.spawn_unit(1, "harvester", b["x"] + 20, b["y"])
    h.cargo = h.defn.cargo_capacity
    w.kill(h)
    run(w, 2)
    assert b not in w.barrels


def test_barrels_are_saved_and_old_saves_have_none():
    w = world()
    w.barrels.pop(0)
    w2 = World.from_dict(w.to_dict())
    assert [b["id"] for b in w2.barrels] == [b["id"] for b in w.barrels]
    assert w2.next_barrel_id == w.next_barrel_id
    d = w.to_dict()
    del d["barrels"], d["next_barrel_id"]
    assert World.from_dict(d).barrels == []
