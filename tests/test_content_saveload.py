"""Content update: save / load of the new state, and loading older saves."""
import json

from salvo_helpers import spawn_screamer
from wasteland import data, saveload
from wasteland.entities import Building, Projectile, Unit
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def flatten(w):
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()


def arena(seed=11):
    w = World(seed, "small", fog_of_war=False, _empty=True)
    flatten(w)
    w.update(SIM_DT)
    return w


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


def T(t):
    return t * TILE + TILE / 2


def dump(w):
    return json.dumps(w.to_dict(), sort_keys=True)


def busy_content_world():
    """Every new action in progress at once."""
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    w.spawn_building(0, "power_plant", 2, 5)
    pad = w.spawn_building(0, "heliport", 5, 5)
    st = w.spawn_building(0, "repair_station", 10, 20)
    w.spawn_building(0, "com_station", 2, 9)
    w.spawn_building(1, "power_plant", 40, 40)
    fac = w.spawn_building(1, "vehicle_factory", 30, 10)
    # transport: lifted and on the way to the drop zone
    lifter = w.spawn_unit(0, "heavy_heli", T(6), T(12))
    lifter.heli_mode = "transport"  # switching needs a heliport (10.1)
    lifter.bombs = 0                # as the mode switch does: a transport carries no bombs
    buggy = w.spawn_unit(0, "buggy", T(12), T(12))
    buggy.hp = 99.0
    w.cmd_pickup([lifter.id], buggy.id)
    assert run_until(w, lambda: lifter.carried is not None, 10)
    w.cmd_unload([lifter.id], T(35), T(35))
    # bomber on its run, rocket truck firing, tank on the repair pad,
    # an empty bomber reloading
    bomber = w.spawn_unit(0, "heavy_heli", T(8), T(8))
    w.cmd_bomb([bomber.id], fac.x, fac.y, fac.id)
    truck = spawn_screamer(w, 0, T(18), T(10))
    tank = w.spawn_unit(0, "heavy", T(13), T(25))
    tank.hp = 200.0
    w.cmd_repair([tank.id], st.id)
    empty = w.spawn_unit(0, "heavy_heli", T(7), T(6))
    empty.bombs = 0
    w.cmd_rearm([empty.id])
    assert run_until(w, lambda: bomber.bombs < 6, 20)
    w.cmd_salvo([truck.id], T(29), T(10))
    assert run_until(w, lambda: 0 < truck.salvo_left < 8, 3)
    assert any(p.kind == "bomb" for p in w.projectiles)
    assert tank.repair_state == "repairing" and empty.rearm_state == "reloading"
    assert lifter.order == "unload" and bomber.bomb_phase == "run"
    return w, dict(lifter=lifter, buggy=buggy, bomber=bomber, truck=truck, tank=tank,
                   empty=empty, pad=pad, st=st, fac=fac)


def test_round_trip_mid_action_is_exact_and_continues_identically():
    w, ent = busy_content_world()
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    flatten(w2)                      # the arena terrain is not part of the save
    assert dump(w2) == dump(w)
    lifter2 = w2.get(ent["lifter"].id)
    assert lifter2.carried is not None and lifter2.carried.id == ent["buggy"].id
    assert lifter2.carried.carried_by == lifter2.id and lifter2.carried.hp == 99.0
    assert w2.get(ent["buggy"].id) is None
    assert w2.get(ent["pad"].id).docked_id == ent["empty"].id
    assert w2.get(ent["st"].id).docked_id == ent["tank"].id
    assert w2.has_radar(0)
    assert not w2.ground_passable(10, 20) and w2.ground_passable(11, 22)
    for _ in range(int(8 / SIM_DT)):
        w.update(SIM_DT)
        w2.update(SIM_DT)
    assert dump(w2) == dump(w)
    assert w2.get(ent["buggy"].id) is not None     # set down meanwhile
    assert w2.get(ent["tank"].id).hp > 200.0


def test_save_file_round_trip_with_carried_vehicle(tmp_path):
    w, ent = busy_content_world()
    path = saveload.save_game(str(tmp_path / "content.sav"), w, None, {"name": "content"})
    w2, _ai, meta = saveload.load_game(path)
    assert meta["name"] == "content"
    assert w2.get(ent["lifter"].id).carried_id == ent["buggy"].id
    assert w2.get(ent["truck"].id).salvo_cooldown > 0


def strip_new_fields(d):
    """Turn a current save dict into one written before the content update."""
    new_unit = set(Unit._FIELDS) - {
        "order", "path", "moving", "anim", "cargo", "harvest_state", "goal", "path_pending",
        "move_queue", "guard_pos", "stuck_t", "repaths", "last_pos", "chase_t", "chase_pos",
        "lost_t", "build_id", "heal_id", "rig_id", "refinery_id", "dock_id", "wait_t",
        "idle_t", "delivered", "healing", "tries"}
    assert "heli_mode" in new_unit and "salvo_cooldown" in new_unit
    for e in d["entities"]:
        if e["kind"] == "unit":
            for k in new_unit | {"carried"}:
                e.pop(k, None)
        else:
            e.pop("scan_t", None)
    for p in d["projectiles"]:
        p.pop("fall_t", None)
        p.pop("fall_time", None)
    for p in d["players"]:
        p.pop("had_radar", None)
    return d


def test_old_saves_without_the_new_fields_load_and_run():
    w = World(21, "small", fog_of_war=True)
    for pid in (0, 1):
        w.players[pid].oil = 20000
    run(w, 5)
    # an old-style fight with projectiles in flight
    hq = [b for b in w.buildings_of(0) if b.role == "main_building"][0]
    a = w.spawn_unit(0, "cannon_truck", hq.x, hq.y + 3 * TILE)
    w.spawn_unit(1, "cannon_truck", hq.x + 4 * TILE, hq.y + 3 * TILE)
    assert run_until(w, lambda: bool(w.projectiles), 5)
    d = strip_new_fields(json.loads(json.dumps(w.to_dict())))
    w2 = World.from_dict(d)
    u = w2.get(a.id)
    assert u.heli_mode == "" and u.salvo_cooldown == 0.0 and u.carried is None
    assert u.repair_state == "" and u.bombs == 0
    assert all(p.fall_time == 0.0 for p in w2.projectiles)
    assert not w2.players[0].had_radar
    run(w2, 10)
    assert w2.time > w.time


def test_old_save_heavy_heli_defaults():
    """A unit dict without the new fields gets the defaults of its role."""
    w = arena()
    h = w.spawn_unit(0, "heavy_heli", T(5), T(5))
    t = spawn_screamer(w, 0, T(8), T(5))
    st = w.spawn_building(0, "repair_station", 10, 10)
    d = strip_new_fields(json.loads(json.dumps(w.to_dict())))
    w2 = World.from_dict(d)
    h2, t2 = w2.get(h.id), w2.get(t.id)
    assert h2.heli_mode == "bomber" and h2.bombs == 6 and h2.reload == 0.0
    assert t2.salvo_ready and w2.can_salvo(t2.id)[0]
    assert isinstance(w2.get(st.id), Building) and w2.get(st.id).scan_t >= 0.0
    assert w2.ground_passable(11, 12) and not w2.ground_passable(11, 10)


def test_projectile_from_old_dict_defaults():
    w = arena()
    shooter = w.spawn_unit(0, "medic", T(5), T(5))
    target = w.spawn_unit(1, "buggy", T(8), T(5))
    w.fire(shooter, data.WEAPONS["truck_cannon"], target)
    pd = w.projectiles[0].to_dict()
    pd.pop("fall_t")
    pd.pop("fall_time")
    p = Projectile.from_dict(pd)
    assert p.fall_t == 0.0 and p.fall_time == 0.0 and p.kind == "shell"
