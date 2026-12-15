"""World.to_dict / World.from_dict round trip and deterministic continuation."""
import json
import math

from wasteland import data
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def find_spot(w, role, pid):
    hq = next(b for b in w.buildings_of(pid) if b.role == "main_building")
    for r in range(1, 20):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) == r and w.can_place(pid, role, hq.tx + dx, hq.ty + dy):
                    return hq.tx + dx, hq.ty + dy
    raise AssertionError


def busy_world():
    """A world with construction, production, harvesting and a fight going on."""
    w = World(21, "small", fog_of_war=True)
    for pid in (0, 1):
        p = w.players[pid]
        p.oil = 20000
        dz = next(u for u in w.units_of(pid) if u.role == "bulldozer")
        # pre-built base so the economy runs quickly
        for role in ("power_plant", "refinery", "barracks"):
            w.spawn_building(pid, role, *find_spot(w, role, pid))
        ref = next(b for b in w.buildings_of(pid) if b.role == "refinery")
        w.complete_building(ref)                       # spawns its harvester
        hq = next(b for b in w.buildings_of(pid) if b.role == "main_building")
        fields = sorted(w.map.oil_fields, key=lambda f: math.hypot(f.cx - hq.tx, f.cy - hq.ty))
        spot = next(s for f in fields for s in f.rig_spots if w.can_place(pid, "oil_rig", *s))
        w.spawn_building(pid, "oil_rig", *spot)
        w.cmd_build(dz.id, "light_tower", *find_spot(w, "light_tower", pid))
        bar = next(b for b in w.buildings_of(pid) if b.role == "barracks")
        for role in ("soldier", "rocket_soldier", "medic", "soldier"):
            w.cmd_train(bar.id, role)
        w.cmd_set_rally(bar.id, bar.x + 3 * TILE, bar.y + 3 * TILE)
    # a skirmish in the middle of the map
    mid = w.map.width * TILE / 2
    for i in range(6):
        w.spawn_unit(0, ("buggy", "aa_jeep", "cannon_truck")[i % 3], mid - 5 * TILE, mid + i * 20)
        w.spawn_unit(1, ("soldier", "light_heli", "rocket_soldier")[i % 3], mid + 5 * TILE,
                     mid + i * 20)
    for pid in (0, 1):
        ids = [u.id for u in w.units_of(pid) if abs(u.x - mid) < 8 * TILE]
        w.cmd_move(ids, mid, mid)
    return w


def snapshot(w):
    ents = sorted((e.id, e.role, round(e.x, 6), round(e.y, 6), round(e.hp, 6),
                   getattr(e, "order", ""), round(getattr(e, "cargo", 0.0), 6),
                   round(getattr(e, "build_progress", 0.0), 6))
                  for e in w.entities.values())
    return {"ents": ents, "oil": [round(p.oil, 6) for p in w.players],
            "proj": len(w.projectiles), "tick": w.tick,
            "visible": [bytes(p.visible) for p in w.players],
            "reserves": [round(f.reserve, 6) for f in w.map.oil_fields],
            "rng": w.rng.random()}


def test_to_dict_is_json_serialisable():
    w = busy_world()
    run(w, 3.0)
    d = w.to_dict()
    s = json.dumps(d)
    assert len(s) > 1000
    d2 = json.loads(s)
    assert d2["tick"] == w.tick and len(d2["entities"]) == len(w.entities)


def test_round_trip_restores_state():
    w = busy_world()
    run(w, 4.0)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.time == w.time and w2.tick == w.tick and w2.next_id == w.next_id
    assert w2.building_grid == w.building_grid
    assert bytes(w2.players[0].explored) == bytes(w.players[0].explored)
    for e in w.entities.values():
        e2 = w2.get(e.id)
        assert e2 is not None and type(e2) is type(e)
        assert (e2.x, e2.y, e2.hp, e2.role, e2.owner) == (e.x, e.y, e.hp, e.role, e.owner)
        if e.kind == "building":
            assert e2.queue == e.queue and e2.rally == e.rally and e2.complete == e.complete
        else:
            assert e2.path == e.path and e2.order == e.order and e2.goal == e.goal
    assert [p.reserve for p in w2.map.oil_fields] == [p.reserve for p in w.map.oil_fields]


def test_restored_world_continues_identically():
    w = busy_world()
    run(w, 6.0)
    assert w.projectiles or any(e.kind == "unit" and e.moving for e in w.entities.values())
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    run(w, 25.0)
    run(w2, 25.0)
    a, b = snapshot(w), snapshot(w2)
    assert a == b
    # and something actually happened in the meantime
    assert any(e["type"] for e in w.drain_events())


def test_save_after_game_over_keeps_winner():
    w = World(4, "small")
    for e in list(w.entities.values()):
        if e.owner == 1:
            w.kill(e, 0)
    w.update(SIM_DT)
    assert w.winner == 0
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.winner == 0 and w2.players[1].defeated
    w2.update(SIM_DT)
    assert not any(e["type"] == "game_over" for e in w2.drain_events())
