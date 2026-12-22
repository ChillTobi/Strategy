"""Content update: new data, towers, com station radar and the repair station."""
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

NEW_UNITS = ("rocket_truck", "heavy_heli")
NEW_BUILDINGS = ("com_station", "repair_station", "cannon_tower", "flak_tower")


def arena(fog=False, seed=11, size="small"):
    """Empty world (no start entities) whose terrain is flattened to DIRT."""
    w = World(seed, size, fog_of_war=fog, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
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


def disarm(*units):
    for u in units:
        u.weapons, u.cooldowns = [], []


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_new_roles_have_faction_names_and_stats(faction):
    other = data.other_faction(faction)
    for role in NEW_UNITS:
        d = data.unit_def(faction, role)
        if not d.available:
            assert (faction, role) == ("raiders", "heavy_heli")     # section 89
            continue
        assert d.name and d.name != data.unit_def(other, role).name
        assert d.cost > 0 and d.hp > 0 and d.build_time > 0 and d.description
        assert all(r in data.BUILDING_ROLES for r in d.produced_at + d.prereqs)
        assert role in data.building_def(faction, d.produced_at[0]).produces
    for role in NEW_BUILDINGS:
        d = data.building_def(faction, role)
        assert d.name and d.name != data.building_def(other, role).name
        assert d.buildable and d.cost > 0 and d.power < 0 and d.description
        assert role in data.CONSTRUCTION_MENU
        assert all(r in data.BUILDING_ROLES for r in d.prereqs)
    # raiders keep their usual discount
    c, r = data.unit_def("coalition", "rocket_truck"), data.unit_def("raiders", "rocket_truck")
    assert r.cost < c.cost and r.hp < c.hp and r.speed > c.speed


def test_new_data_fields_and_weapons():
    rt = data.unit_def("raiders", "rocket_truck")             # (the Screamer Truck keeps the salvo)
    assert not data.unit_def("coalition", "rocket_truck").can_salvo
    hh = data.unit_def("coalition", "heavy_heli")
    assert rt.can_salvo and rt.abilities == ("salvo",) and rt.prereqs == ("com_station",)
    assert rt.salvo.count == 8 and 25 <= rt.salvo.reload <= 30
    assert hh.can_bomb and hh.can_transport and hh.flying and not hh.weapons
    assert hh.bomb_load.count == 6
    gr = data.WEAPONS["guided_rocket"]
    assert gr.targets_air and gr.targets_ground
    salvo = data.WEAPONS[rt.salvo.weapon]
    bomb = data.WEAPONS[hh.bomb_load.weapon]
    for w in (salvo, bomb):
        assert w.splash > 0 and data.damage_multiplier(w.warhead, "air") == 0
    assert bomb.projectile == "bomb"
    ct = data.WEAPONS["tower_cannon"]
    ft = data.WEAPONS["tower_flak"]
    assert ct.targets_ground and not ct.targets_air
    assert ft.targets_air and not ft.targets_ground
    assert data.building_def("coalition", "com_station").provides_radar
    rs = data.building_def("coalition", "repair_station")
    assert rs.repair_rate > 0 and "vehicle" in rs.repairs and "infantry" not in rs.repairs
    assert data.building_def("coalition", "heliport").rearms_aircraft
    assert data.unit_def("coalition", "heavy").carryable
    assert not data.unit_def("coalition", "soldier").carryable
    assert not data.unit_def("coalition", "light_heli").carryable


# ---------------------------------------------------------------------------
# prerequisites / placement
# ---------------------------------------------------------------------------

def test_construction_prerequisites():
    w = arena()
    w.spawn_building(0, "main_building", 3, 3)
    dz = w.spawn_unit(0, "bulldozer", T(4), T(8))
    w.players[0].oil = 50000
    for role, pre in (("com_station", "barracks"), ("cannon_tower", "vehicle_factory"),
                      ("repair_station", "vehicle_factory"), ("flak_tower", "com_station")):
        ok, reason = w.can_build_role(0, role)
        assert not ok and data.building_def("coalition", pre).name in reason
        assert not w.cmd_build(dz.id, role, 20, 20)
    w.spawn_building(0, "barracks", 10, 3)
    assert w.can_build_role(0, "com_station")[0]
    assert not w.can_build_role(0, "flak_tower")[0]
    w.spawn_building(0, "vehicle_factory", 14, 3)
    assert w.can_build_role(0, "cannon_tower")[0]
    assert w.can_build_role(0, "repair_station")[0]
    ok, reason = w.can_produce(0, "rocket_truck")
    assert not ok and "Com Station" in reason
    # an unfinished com station does not unlock anything yet
    assert w.cmd_build(dz.id, "com_station", 20, 20)
    assert not w.can_build_role(0, "flak_tower")[0]
    w.complete_building(w.get(w.building_grid[20 * w.map.width + 20]))
    assert w.can_build_role(0, "flak_tower")[0]
    assert w.can_produce(0, "rocket_truck")[0]
    assert w.cmd_build(dz.id, "flak_tower", 24, 20)
    assert w.can_place(0, "repair_station", 28, 20)


def test_heavy_heli_is_built_at_the_heliport():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    hp = w.spawn_building(0, "heliport", 10, 10)
    w.players[0].oil = 5000
    assert w.cmd_train(hp.id, "heavy_heli")
    assert run_until(w, lambda: any(u.role == "heavy_heli" for u in w.units_of(0)), 40)
    h = next(u for u in w.units_of(0) if u.role == "heavy_heli")
    assert h.heli_mode == "bomber" and h.bombs == 6 and h.carried is None


# ---------------------------------------------------------------------------
# towers
# ---------------------------------------------------------------------------

def test_cannon_tower_hits_ground_and_ignores_air():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    tower = w.spawn_building(0, "cannon_tower", 20, 20)
    heli = w.spawn_unit(1, "light_heli", T(20), T(23))
    disarm(heli)
    run(w, 3)
    assert heli.hp == heli.max_hp and tower.target_id is None
    tank = w.spawn_unit(1, "cannon_truck", T(22), T(24))
    disarm(tank)
    assert run_until(w, lambda: tank.hp < tank.max_hp, 4)
    wd = data.WEAPONS["tower_cannon"]
    assert tank.max_hp - tank.hp == pytest.approx(
        wd.damage * data.damage_multiplier("cannon", "medium"))
    assert heli.hp == heli.max_hp


@pytest.mark.parametrize("role", ["cannon_tower", "flak_tower"])
def test_tower_shots_leave_the_barrel(role):
    """Projectiles start where the sprite's gun (and the muzzle flash) is."""
    from wasteland.effects import _MUZZLE
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    tower = w.spawn_building(0, role, 20, 20)
    target = w.spawn_unit(1, "light_heli" if role == "flak_tower" else "cannon_truck",
                          T(26), T(20))
    disarm(target)
    assert run_until(w, lambda: w.projectiles, 4)
    p = w.projectiles[0]
    fwd, height, _r = _MUZZLE[tower.weapons[0].id]
    assert p.sz == pytest.approx(height, abs=1.0)
    assert math.hypot(p.sx - tower.x, p.sy - tower.y) == pytest.approx(fwd, abs=6.0)


def test_flak_tower_hits_air_and_ignores_ground():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    tower = w.spawn_building(0, "flak_tower", 20, 20)
    tank = w.spawn_unit(1, "cannon_truck", T(20), T(23))
    disarm(tank)
    run(w, 3)
    assert tank.hp == tank.max_hp and tower.target_id is None
    heli = w.spawn_unit(1, "heavy_heli", T(22), T(25))
    assert run_until(w, lambda: heli.hp < heli.max_hp, 4)
    assert tower.target_id == heli.id
    run(w, 4)
    assert heli.hp < heli.max_hp * 0.6         # flak shreds even the heavy helicopter
    assert tank.hp == tank.max_hp


@pytest.mark.parametrize("role", ["cannon_tower", "flak_tower"])
def test_new_towers_need_power(role):
    w = arena()
    w.spawn_building(0, "barracks", 2, 2)           # consumes power, nothing produces it
    tower = w.spawn_building(0, role, 20, 20)
    enemy = w.spawn_unit(1, "buggy" if role == "cannon_tower" else "light_heli",
                         T(20), T(23))
    disarm(enemy)
    run(w, 3)
    assert enemy.hp == enemy.max_hp
    assert tower.status_text() == "Offline - low power"
    w.spawn_building(0, "power_plant", 5, 5)
    assert run_until(w, lambda: enemy.hp < enemy.max_hp, 4)


# ---------------------------------------------------------------------------
# com station radar
# ---------------------------------------------------------------------------

def test_radar_needs_a_completed_powered_com_station():
    w = arena()
    w.spawn_building(0, "main_building", 3, 3)      # +40 power
    assert not w.has_radar(0)
    cs = w.spawn_building(0, "com_station", 20, 20, complete=False)
    w.update(SIM_DT)
    assert not w.has_radar(0)
    w.complete_building(cs)                          # -40: exactly enough power
    w.drain_events()
    w.update(SIM_DT)
    assert w.has_radar(0) and cs.radar_active and cs.status_text() == "Radar online"
    assert not w.has_radar(1)
    # low power switches the radar off (and back on with more power)
    w.spawn_building(0, "heliport", 10, 10)
    w.update(SIM_DT)
    assert not w.has_radar(0) and not cs.radar_active
    ev = [e for e in w.drain_events() if e["type"] == "radar"]
    assert ev == [{"type": "radar", "pid": 0, "online": False}]
    w.spawn_building(0, "power_plant", 14, 10)
    w.update(SIM_DT)
    assert w.has_radar(0)
    assert [e for e in w.drain_events() if e["type"] == "radar"][0]["online"] is True
    w.kill(cs)
    w.update(SIM_DT)
    assert not w.has_radar(0)


# ---------------------------------------------------------------------------
# repair station
# ---------------------------------------------------------------------------

def repair_world():
    w = arena()
    w.spawn_building(0, "power_plant", 2, 2)
    w.spawn_building(0, "power_plant", 4, 2)
    st = w.spawn_building(0, "repair_station", 10, 10)
    return w, st


def test_repair_station_pad_is_drivable_and_footprint_is_owned():
    w, st = repair_world()
    W = w.map.width
    for (x, y) in st.tiles():
        assert w.building_grid[y * W + x] == st.id
    assert not w.ground_passable(10, 10) and not w.ground_passable(12, 10)
    for dx in range(3):
        for dy in (1, 2):
            assert w.ground_passable(10 + dx, 10 + dy)
    assert st.pad_point() == (11.5 * TILE, 12 * TILE)
    assert not w.can_place(0, "power_plant", 10, 11)
    w.kill(st)
    assert all(w.ground_passable(x, y) for (x, y) in st.tiles())


def test_repair_heals_vehicles_and_helicopters_costs_oil_and_units_return():
    w, st = repair_world()
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    heli = w.spawn_unit(0, "light_heli", T(22), T(16))
    soldier = w.spawn_unit(0, "soldier", T(19), T(20))
    tank.hp, heli.hp, soldier.hp = 300.0, 100.0, 20.0
    oil0 = w.players[0].oil
    w.cmd_smart([tank.id, heli.id, soldier.id], *st.pad_point())
    assert tank.order == "repair" and heli.order == "repair"
    assert soldier.order == "move"                   # infantry is not accepted
    assert w.smart_action([tank.id], *st.pad_point()) == "repair"
    assert run_until(w, lambda: tank.hp >= tank.max_hp and heli.hp >= heli.max_hp, 60)
    spent = oil0 - w.players[0].oil
    rate = data.building_def("coalition", "repair_station").repair_cost
    expected = sum((u.max_hp - hp0) * u.defn.cost / u.max_hp * rate
                   for u, hp0 in ((tank, 300.0), (heli, 100.0)))
    assert spent == pytest.approx(expected, rel=1e-6)
    assert soldier.hp == 20.0
    run(w, 10)
    # both went back to where they were sent from
    assert math.hypot(tank.x - T(20), tank.y - T(20)) < TILE
    assert math.hypot(heli.x - T(22), heli.y - T(16)) < TILE
    assert tank.order == "idle" and heli.order == "idle"
    assert st.docked_id is None
    types = [e["type"] for e in w.drain_events()]
    assert types.count("repair_started") == 2 and types.count("repair_finished") == 2


def test_repair_one_at_a_time_and_queue():
    w, st = repair_world()
    a = w.spawn_unit(0, "cannon_truck", T(16), T(18))
    b = w.spawn_unit(0, "cannon_truck", T(18), T(18))
    a.hp = b.hp = 100.0
    w.cmd_repair([a.id, b.id], st.id)
    assert run_until(w, lambda: st.docked_id is not None and (
        a.repair_state == "repairing" or b.repair_state == "repairing"), 20)
    first, second = (a, b) if a.repair_state == "repairing" else (b, a)
    assert second.repair_state in ("waiting", "to_station")
    hp_second = second.hp
    run(w, 2)
    assert second.hp == hp_second                     # waits for its turn
    assert run_until(w, lambda: first.hp >= first.max_hp, 30)
    assert run_until(w, lambda: second.hp >= second.max_hp, 40)


def test_repair_stops_without_oil_and_low_power_slows_it():
    w, st = repair_world()
    tank = w.spawn_unit(0, "heavy", T(16), T(18))
    tank.hp = 200.0
    w.players[0].oil = 0.0
    w.cmd_repair([tank.id], st.id)
    assert run_until(w, lambda: tank.repair_state == "no_oil", 20)
    hp = tank.hp
    run(w, 2)
    assert tank.hp == hp and tank.order == "repair"
    assert "no oil" in tank.status_text()
    assert any(e["type"] == "insufficient_oil" for e in w.drain_events())
    w.players[0].oil = 5000.0
    run(w, 1)
    full_rate = tank.hp - hp
    assert full_rate == pytest.approx(30.0 * 1.0, abs=2.0)
    for b in w.buildings_of(0):
        if b.role == "power_plant":
            w.kill(b)                                 # nothing produces power any more
    w.update(SIM_DT)
    assert w.players[0].low_power
    hp = tank.hp
    run(w, 1)
    assert tank.hp - hp == pytest.approx(full_rate * data.LOW_POWER_REPAIR_FACTOR, abs=1.5)


def test_repair_rejects_infantry_and_enemies_and_handles_station_loss():
    w, st = repair_world()
    soldier = w.spawn_unit(0, "soldier", T(16), T(18))
    soldier.hp = 10.0
    assert w.cmd_repair([soldier.id], st.id) == 0 and soldier.order == "idle"
    enemy = w.spawn_unit(1, "buggy", T(30), T(30))
    enemy.hp = 50.0
    disarm(enemy)
    assert w.cmd_repair([enemy.id], st.id) == 0
    full = w.spawn_unit(0, "buggy", T(16), T(20))
    assert w.cmd_repair([full.id], st.id) == 0       # nothing to repair
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    tank.hp = 100.0
    w.cmd_repair([tank.id], st.id)
    run(w, 1)
    w.kill(st)
    run(w, 0.5)
    assert tank.order == "idle" and tank.dock_id is None


def test_idle_damaged_vehicle_parked_on_the_pad_gets_repaired_and_leaves_it():
    w, st = repair_world()
    px, py = st.pad_point()
    tank = w.spawn_unit(0, "cannon_truck", px, py)
    tank.hp = 200.0
    assert run_until(w, lambda: tank.order == "repair", 2)
    assert run_until(w, lambda: tank.hp >= tank.max_hp, 20)
    run(w, 4)
    # it drove off the pad so the next one can use it
    assert not st.contains_px(tank.x, tank.y)
