"""Regression tests for the second content review (NEW-* / QA-* findings):
bomber orders in mixed groups, bombers without a heliport, rocket trucks
defending themselves on the way to a salvo, failed set-downs, right-clicks on
an occupied repair pad, carried vehicles' timers, bomb lines at the map edge,
repair queues at 0 oil, the AI's use of the new content and the cargo marks.
"""
import math

import pygame
import pytest

from salvo_helpers import spawn_screamer
from wasteland import data
from wasteland.ai import (BOMB_PATIENCE, EASY_SALVO_SKIPS, PROFILES, REPAIR_GIVE_UP_OIL,
                          AIController)
from wasteland.entities import REPAIR_NO_OIL_PATIENCE
from wasteland.mapgen import WATER
from wasteland.settings import SIM_DT, TILE
from wasteland.view import _BOMB, _CARGO, WorldRenderer

from test_content_ai import _open_spot, _place, _setup
from test_content_gfx import StubTerrain, _count, camera, make_world
from test_content_units import T, arena, disarm, run, run_until


def collect(w, seconds, cond=None):
    """Run the world, returning every event (and stopping early on ``cond``)."""
    out = []
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        out.extend(w.drain_events())
        if cond is not None and cond():
            break
    return out


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


# ---------------------------------------------------------------------------
# NEW-1 / QA-1: a loaded bomber in a mixed group moves with it
# ---------------------------------------------------------------------------

def test_mixed_group_with_a_bomber_moves_instead_of_bombing_the_ground():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(10), T(10))
    tanks = [w.spawn_unit(0, "heavy", T(12) + i * 30, T(12)) for i in range(3)]
    soldier = w.spawn_unit(0, "soldier", T(14), T(14))
    ids = [heli.id, soldier.id] + [t.id for t in tanks]
    assert heli.heli_mode == "bomber" and heli.bombs == 6
    assert w.smart_action(ids, T(30), T(25)) == "move"
    w.cmd_smart(ids, T(30), T(25))
    assert heli.order == "move" and all(t.order == "move" for t in tanks)
    evs = collect(w, 25)
    assert not of(evs, "bomb_drop") and heli.bombs == 6
    # feature update 3: a right-click on ground never bombs, not even for a
    # group of nothing but bombers (the ATTACK command bombs a spot)
    assert w.smart_action([heli.id], T(10), T(25)) == "move"
    # a mixed group on an enemy: the bomber bombs it, the tanks attack it
    plant = w.spawn_building(1, "power_plant", 40, 10)
    assert w.smart_action(ids, plant.x, plant.y) == "bomb"
    w.cmd_smart(ids, plant.x, plant.y)
    assert heli.order == "bomb" and all(t.order == "attack" for t in tanks)


# ---------------------------------------------------------------------------
# NEW-2 / QA-8: a bomber with no heliport left flies back and says why
# ---------------------------------------------------------------------------

def test_bomber_without_heliport_flies_back_and_reports_no_pad():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(6), T(6))
    target = w.spawn_building(1, "refinery", 30, 30)
    assert w.cmd_bomb([heli.id], target.x, target.y, target.id) == 1
    evs = collect(w, 40, lambda: heli.bombs == 0)
    assert heli.bombs == 0 and len(of(evs, "bomb_drop")) == 6
    assert heli.order == "rearm" and heli.rearm_state == "no_pad"
    evs += collect(w, 30)
    assert of(evs, "no_rearm_pad")
    assert heli.order == "rearm" and heli.status_text() == "No heliport to rearm"
    assert w.ability_state(heli.id)["heli"]["rearm_state"] == "no_pad"
    # back where the run was ordered from, far from the bombed target
    assert math.hypot(heli.x - T(6), heli.y - T(6)) < 2 * TILE
    assert math.hypot(heli.x - target.x, heli.y - target.y) > 15 * TILE
    # a new heliport: it goes there to reload on its own
    pad = w.spawn_building(0, "heliport", 12, 4)
    assert run_until(w, lambda: heli.bombs == 6, 60)
    assert heli.rearm_id is None or heli.rearm_id == pad.id


def test_empty_idle_bomber_without_heliport_waits_in_no_pad_state():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(6), T(6))
    heli.bombs = 0
    run(w, 2)
    assert heli.order == "rearm" and heli.rearm_state == "no_pad"
    assert heli.status_text() == "No heliport to rearm"


# ---------------------------------------------------------------------------
# NEW-3: a rocket truck driving into salvo range keeps shooting
# ---------------------------------------------------------------------------

def test_rocket_truck_fires_guided_rockets_while_moving_into_salvo_range():
    w = arena()
    truck = spawn_screamer(w, 0, T(4), T(10))
    raider = w.spawn_unit(1, "light_heli", T(8), T(10))
    disarm(raider)
    assert w.cmd_salvo([truck.id], T(45), T(10)) == 1
    evs = collect(w, 6)
    assert truck.order == "salvo" and truck.salvo_left == truck.defn.salvo.count
    guided = [e for e in of(evs, "shot") if e["weapon"] == "guided_rocket"]
    assert guided, "no guided rockets on the way"
    # while the salvo is launched the launcher is busy
    w.kill(raider)
    assert run_until(w, lambda: truck.salvo_left < truck.defn.salvo.count, 40)
    assert truck.salvo_launching()


# ---------------------------------------------------------------------------
# NEW-5: no free spot to set a vehicle down
# ---------------------------------------------------------------------------

def _lake(w, x0, y0, x1, y1):
    m = w.map
    for y in range(y0, y1):
        for x in range(x0, x1):
            m.tiles[y * m.width + x] = WATER
    w.refresh_terrain()


def test_unload_without_a_free_spot_is_refused_with_an_event():
    w = arena(size="medium")
    _lake(w, 20, 20, 60, 60)
    heli = w.spawn_unit(0, "heavy_heli", T(10), T(10))
    tank = w.spawn_unit(0, "heavy", T(10), T(12))
    w.cmd_set_heli_mode([heli.id], "transport")
    w.lift(heli, tank)
    w.drain_events()
    # the cursor does not promise a set-down in the middle of the lake
    assert w.smart_action([heli.id], T(40), T(40)) == "move"
    w.cmd_unload([heli.id], T(40), T(40))
    evs = w.drain_events()
    assert of(evs, "unload_failed") and heli.order != "unload"
    assert heli.carried is tank
    # the right-click just flies there with the vehicle
    w.cmd_smart([heli.id], T(40), T(40))
    assert heli.order == "move" and heli.carried is tank


def test_drop_zone_filled_up_on_the_way_gives_up_with_an_event():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(10), T(10))
    tank = w.spawn_unit(0, "heavy", T(10), T(12))
    w.cmd_set_heli_mode([heli.id], "transport")
    w.lift(heli, tank)
    w.cmd_unload([heli.id], T(30), T(10))
    assert heli.order == "unload"
    # the whole area gets crowded / blocked before it arrives
    _lake(w, 15, 0, 45, 25)        # (the order stands: no spot when it gets there)
    evs = collect(w, 40, lambda: heli.order != "unload")
    assert heli.order != "unload" and heli.carried is tank
    assert of(evs, "unload_failed")


# ---------------------------------------------------------------------------
# NEW-6 / NEW-7: right-clicks on a repair station
# ---------------------------------------------------------------------------

def _station(w, tx=20, ty=20):
    w.spawn_building(0, "power_plant", tx - 6, ty)
    return w.spawn_building(0, "repair_station", tx, ty)


def test_right_click_on_a_unit_being_repaired_counts_as_the_station():
    w = arena()
    st = _station(w)
    w.players[0].oil = 50000
    heavy = w.spawn_unit(0, "heavy", T(16), T(26))
    heavy.hp = 100
    w.cmd_repair([heavy.id], st.id)
    assert run_until(w, lambda: heavy.repair_state == "repairing", 30)
    buggy = w.spawn_unit(0, "buggy", T(14), T(28))
    buggy.hp = 50
    px, py = st.pad_point()
    assert w.entity_at(px, py, visible_to=0) is heavy
    assert w.smart_action([buggy.id], px, py) == "repair"
    w.cmd_smart([buggy.id], px, py)
    assert buggy.order == "repair" and buggy.repair_id == st.id


def test_undamaged_units_of_a_repair_click_stay_off_the_pad():
    w = arena()
    st = _station(w)
    w.players[0].oil = 50000
    hurt = [w.spawn_unit(0, "cannon_truck", T(12) + i * 30, T(30)) for i in range(2)]
    fine = [w.spawn_unit(0, "cannon_truck", T(12) + i * 30, T(32)) for i in range(3)]
    for u in hurt:
        u.hp = u.max_hp * 0.6
    ids = [u.id for u in hurt + fine]
    w.cmd_smart(ids, *st.pad_point())
    assert all(u.order == "repair" for u in hurt)
    assert all(u.order == "move" for u in fine)
    pad = {(st.tx + dx, st.ty + dy) for dx, dy in st.defn.pad_tiles}
    run(w, 15)
    for u in fine:
        assert (int(u.x // TILE), int(u.y // TILE)) not in pad
        assert math.hypot(u.x - st.x, u.y - st.y) < 5 * TILE
    assert run_until(w, lambda: all(u.hp >= u.max_hp - 1e-6 for u in hurt), 60)


# ---------------------------------------------------------------------------
# NEW-9: carried vehicles' timers and bomb lines at the map edge
# ---------------------------------------------------------------------------

def test_carried_rocket_truck_keeps_reloading_its_salvo():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(10), T(10))
    truck = spawn_screamer(w, 0, T(10), T(12))
    truck.salvo_cooldown = 10.0
    truck.cooldowns = [2.0]
    w.cmd_set_heli_mode([heli.id], "transport")
    w.lift(heli, truck)
    evs = collect(w, 12)
    assert heli.carried is truck
    assert truck.salvo_cooldown == 0.0 and truck.cooldowns == [0.0]
    assert any(e.get("ability") == "salvo" for e in of(evs, "reloaded"))


@pytest.mark.parametrize("corner", ["top_left", "bottom_right"])
def test_bomb_line_at_the_map_edge_drops_six_separate_bombs(corner):
    w = arena()
    m = w.map
    W, H = m.width * TILE, m.height * TILE
    if corner == "top_left":
        heli = w.spawn_unit(0, "heavy_heli", T(16), T(16))
        tx, ty = T(1), T(1)
    else:
        heli = w.spawn_unit(0, "heavy_heli", W - T(16), H - T(16))
        tx, ty = W - TILE / 2, H - TILE / 2
    assert w.cmd_bomb([heli.id], tx, ty) == 1
    evs = collect(w, 40, lambda: heli.bombs == 0)
    drops = [(round(e["tx"]), round(e["ty"])) for e in of(evs, "bomb_drop")]
    assert len(drops) == 6 and len(set(drops)) == 6
    for x, y in drops:
        assert 0 <= x <= W and 0 <= y <= H
    # evenly spaced along one line
    gaps = [math.hypot(drops[i + 1][0] - drops[i][0], drops[i + 1][1] - drops[i][1])
            for i in range(5)]
    sp = heli.defn.bomb_load.spacing_px
    assert all(abs(g - sp) < 2.0 for g in gaps)


# ---------------------------------------------------------------------------
# QA-2: repair queues at 0 oil
# ---------------------------------------------------------------------------

def test_repair_queue_gives_up_when_there_is_no_oil():
    w = arena()
    st = _station(w)
    units = [w.spawn_unit(0, r, T(14) + i * 30, T(30))
             for i, r in enumerate(("heavy", "heavy", "heavy_heli"))]
    for u in units:
        u.hp = u.max_hp * 0.3
    w.players[0].oil = 0.0
    assert w.cmd_repair([u.id for u in units], st.id) == 3
    evs = collect(w, REPAIR_NO_OIL_PATIENCE + 15, lambda: all(u.order != "repair" for u in units))
    assert all(u.order != "repair" for u in units)
    assert len(of(evs, "repair_aborted")) == 3
    # an aborted unit is not picked up again from the pad while broke
    run(w, 5)
    assert all(u.order != "repair" for u in units)


def test_repair_resumes_when_oil_arrives_in_time():
    w = arena()
    st = _station(w)
    tank = w.spawn_unit(0, "heavy", T(16), T(26))
    tank.hp = tank.max_hp * 0.5
    w.players[0].oil = 0.0
    w.cmd_repair([tank.id], st.id)
    assert run_until(w, lambda: tank.repair_state == "no_oil", 30)
    run(w, REPAIR_NO_OIL_PATIENCE * 0.5)
    w.players[0].oil = 5000.0
    assert run_until(w, lambda: tank.hp >= tank.max_hp - 1e-6, 40)


def test_ai_calls_off_repairs_when_broke():
    w, ai, hq = _setup()
    _place(w, 1, "power_plant", hq.tx + 5, hq.ty)
    st = _place(w, 1, "repair_station", hq.tx - 6, hq.ty + 2)
    x, y = _open_spot(w, hq.x, hq.y + 5 * TILE)
    units = [w.spawn_unit(1, r, x + i * 30, y) for i, r in enumerate(("heavy", "heavy",
                                                                       "cannon_truck"))]
    for u in units:
        u.hp = u.max_hp * 0.3
    assert w.cmd_repair([u.id for u in units], st.id) == 3
    run(w, 1)
    w.players[1].oil = REPAIR_GIVE_UP_OIL * 0.5
    for _ in range(int(4 / SIM_DT)):              # well before the sim's own patience
        ai.update(SIM_DT)
        w.update(SIM_DT)
        w.players[1].oil = 0.0
    assert all(u.order != "repair" for u in units)


def test_ai_pulls_queued_repairs_out_to_defend_the_base():
    w, ai, hq = _setup()
    _place(w, 1, "power_plant", hq.tx + 5, hq.ty)
    st = _place(w, 1, "repair_station", hq.tx - 6, hq.ty + 2)
    x, y = _open_spot(w, hq.x, hq.y + 5 * TILE)
    units = [w.spawn_unit(1, "cannon_truck", x + i * 30, y) for i in range(3)]
    for u in units:
        u.hp = u.max_hp * 0.3
    w.players[1].oil = 50000
    w.cmd_repair([u.id for u in units], st.id)
    assert run_until(w, lambda: any(u.repair_state == "repairing" for u in units), 40)
    on_pad = next(u for u in units if u.repair_state == "repairing")
    queued, wreck = [u for u in units if u is not on_pad]
    assert queued.repair_state in ("waiting", "to_station")
    queued.hp = queued.max_hp * 0.6
    wreck.hp = wreck.max_hp * 0.2
    ai._release_repairs(threatened=True)
    assert on_pad.order == "repair"           # a paid repair on the pad goes on
    assert queued.order == "move"             # healthy enough to fight
    assert wreck.order == "repair"            # too weak: stays in the queue
    ai._release_repairs(threatened=False)
    assert wreck.order == "repair"


# ---------------------------------------------------------------------------
# NEW-4 / QA-7: the AI uses its new content, and the repair station sensibly
# ---------------------------------------------------------------------------

def test_every_difficulty_builds_a_cannon_tower():
    for name, p in PROFILES.items():
        assert p["cannon_towers"] >= 1, name
        assert p["cannon_after"] <= 900.0, name


def test_easy_ai_lets_only_a_few_salvo_chances_pass():
    w, ai, hq = _setup(difficulty="easy")
    ai.rng.random = lambda: 0.0                  # always "too slow to react"
    x, y = _open_spot(w, hq.x, hq.y + 4 * TILE)
    truck = w.spawn_unit(1, "rocket_truck", x, y)
    ex, ey = _open_spot(w, x + 8 * TILE, y)
    for i in range(4):
        w.spawn_unit(0, "cannon_truck", ex + (i % 2) * 20, ey + (i // 2) * 20)
    for _ in range(EASY_SALVO_SKIPS):
        ai._manage_salvos([truck])
        assert truck.order != "salvo"
    ai._manage_salvos([truck])
    assert truck.order == "salvo" and ai.salvos == 1 and ai.salvo_skips == 0


def test_bombers_accept_more_air_defence_after_waiting_long():
    w, ai, hq = _setup(difficulty="easy")
    heli = w.spawn_unit(1, "heavy_heli", hq.x, hq.y)
    ai.known_buildings = {9999: ["refinery", hq.x + 20 * TILE, hq.y, 0, 0, 3, 3, 0.0]}
    ai._air_danger = lambda *a, **k: PROFILES["easy"]["bomb_danger"] * 1.6
    assert ai._bomb_target(heli) is None
    ai.bomb_wait_t = ai.time - BOMB_PATIENCE
    assert ai._bomb_target(heli) is not None
    # the waiting clock starts when ready bombers find nothing
    ai.bomb_wait_t = None
    ai.bomb_t = -1e9
    ai._manage_bombers(threatened=False)
    assert ai.bomb_wait_t is not None and heli.order != "bomb"
    w.time += BOMB_PATIENCE
    ai._manage_bombers(threatened=False)
    assert heli.order == "bomb" and ai.bomb_wait_t is None


def test_lost_repair_station_is_not_rebuilt_right_away():
    w, ai, hq = _setup(difficulty="easy")
    _place(w, 1, "vehicle_factory", hq.tx + 6, hq.ty)
    w.time = PROFILES["easy"]["repair_after"] + 10
    own = w.buildings_of(1)
    c = ai._role_counts(own)
    assert ai._repair_station_wanted(c)
    st = _place(w, 1, "repair_station", hq.tx - 6, hq.ty + 2)
    assert not ai._repair_station_wanted(ai._role_counts(w.buildings_of(1)))
    w.kill(st)
    w.time += 30
    assert not ai._repair_station_wanted(ai._role_counts(w.buildings_of(1)))
    w.time += PROFILES["easy"]["repair_rebuild"]
    assert ai._repair_station_wanted(ai._role_counts(w.buildings_of(1)))
    # a save keeps the delay
    ai2 = AIController.from_dict(w, ai.to_dict())
    assert ai2.repair_lost_t == ai.repair_lost_t


def test_repair_station_is_placed_away_from_the_enemy():
    w, ai, hq = _setup()
    fx, fy = ai._front_dir()
    ax, ay, _r = ai._anchor("repair_station", w.buildings_of(1))
    assert (ax - hq.x) * fx + (ay - hq.y) * fy < 0


# ---------------------------------------------------------------------------
# QA-4: rocket truck balance
# ---------------------------------------------------------------------------

def test_salvo_kills_about_half_of_a_static_squad():
    kills = []
    for seed in range(6):
        w = arena(seed=11)
        w.rng.seed(seed)
        truck = spawn_screamer(w, 0, T(8), T(15))
        squad = [w.spawn_unit(1, "soldier", T(19) + (i % 4) * 20, T(14) + (i // 4) * 20)
                 for i in range(12)]
        disarm(*squad)
        cx = sum(s.x for s in squad) / 12
        cy = sum(s.y for s in squad) / 12
        w.cmd_salvo([truck.id], cx, cy)
        run(w, 6)
        kills.append(sum(not s.alive for s in squad))
    mean = sum(kills) / len(kills)
    assert 0.3 * 12 <= mean <= 0.7 * 12, kills


def test_rocket_truck_holds_its_own_against_light_units():
    d = data.unit_def("coalition", "rocket_truck")
    assert d.armor == "medium"
    w = data.WEAPONS["guided_rocket"]
    assert w.damage / w.cooldown >= 25.0
    assert data.WEAPONS["salvo_rocket"].projectile_speed >= 400


def test_ai_leads_a_salvo_at_moving_units():
    w, ai, hq = _setup()
    x, y = _open_spot(w, hq.x, hq.y + 4 * TILE)
    truck = w.spawn_unit(1, "rocket_truck", x, y)
    group = [w.spawn_unit(0, "buggy", x + 9 * TILE + i * 16, y) for i in range(3)]
    for g in group:
        g.moving, g.angle = True, math.pi / 2          # driving south
    ax, ay = ai._salvo_aim(truck, group)
    cx = sum(g.x for g in group) / 3
    cy = sum(g.y for g in group) / 3
    assert abs(ax - cx) < 1.0 and TILE < ay - cy <= 3 * TILE + 1
    for g in group:
        g.moving = False
    assert ai._salvo_aim(truck, group) == pytest.approx((cx, cy))


# ---------------------------------------------------------------------------
# QA-5: the carried vehicle is visible, transports show a cargo mark
# ---------------------------------------------------------------------------

def test_carrying_heli_flies_higher_so_the_vehicle_shows():
    w = arena()
    heli = w.spawn_unit(0, "heavy_heli", T(10), T(10))
    tank = w.spawn_unit(0, "heavy", T(10), T(12))
    w.cmd_set_heli_mode([heli.id], "transport")
    w.lift(heli, tank)
    run(w, 3)
    assert heli.z == pytest.approx(data.CARRY_ALTITUDE)
    assert heli.z - data.CARRY_HANG_Z > 0          # the vehicle hangs clear of the ground
    assert data.CARRY_HANG_Z * 0.75 >= 30          # ... well below the heli on screen


@pytest.fixture(scope="module")
def gfx_bank():
    pygame.init()
    pygame.display.set_mode((64, 64))
    from wasteland.sprites import SpriteBank
    return SpriteBank()


def test_transport_shows_a_cargo_mark_not_bomb_pips(gfx_bank):
    world = make_world()
    empty = world.add_unit(0, "coalition", "heavy_heli", 150, 250, z=48)
    loaded = world.add_unit(0, "coalition", "heavy_heli", 400, 250, z=data.CARRY_ALTITUDE)
    for h in (empty, loaded):
        h.heli_mode, h.bombs, h.reload, h.carried = "transport", 6, 0.0, None

    def near(col):
        return lambda c: abs(c.r - col[0]) < 8 and abs(c.g - col[1]) < 8 and abs(c.b - col[2]) < 8
    screen = pygame.Surface((640, 480))
    WorldRenderer(world, gfx_bank, StubTerrain(), None).draw(screen, camera(), 0,
                                                             {empty.id, loaded.id})
    assert _count(screen, pygame.Rect(90, 140, 120, 160), near(_BOMB)) == 0
    # the empty one: an outline only; then with a vehicle on the hook: a filled crate
    filled_empty = _count(screen, pygame.Rect(90, 140, 120, 160), near(_CARGO))
    from test_content_gfx import FakeUnit
    loaded.carried = FakeUnit(999, 0, "coalition", "heavy", loaded.x, loaded.y)
    screen = pygame.Surface((640, 480))
    WorldRenderer(world, gfx_bank, StubTerrain(), None).draw(screen, camera(), 0,
                                                             {empty.id, loaded.id})
    assert _count(screen, pygame.Rect(340, 120, 120, 180), near(_CARGO)) >= 30
    assert filled_empty < 10
    # bomber mode keeps its bomb pips
    empty.heli_mode = "bomber"
    screen = pygame.Surface((640, 480))
    WorldRenderer(world, gfx_bank, StubTerrain(), None).draw(screen, camera(), 0, {empty.id})
    assert _count(screen, pygame.Rect(90, 140, 120, 160), near(_BOMB)) >= 4
