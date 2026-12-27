"""Regression tests for simulation fixes: construction rules, placement,
production refunds, victory, building hit-testing, path budget, head-on
traffic and faction / unit balance."""
import json
import math

import pygame
import pytest

from wasteland import data
from wasteland.entities import BUILD_REACH_PX, point_rect_dist
from wasteland.mapgen import MOUNTAIN
from wasteland.pathfinding import PathFinder, PathSearch
from wasteland.settings import SIM_DT, TILE
from wasteland.world import BUILDING_RISE, PATH_BUDGET, World

from test_world import T, arena, run, run_until, set_tiles


def site_at(w, tx, ty):
    return w.get(w.layout_grid(0)[ty * w.map.width + tx])


def events(w, etype):
    return [e for e in w.drain_events() if e["type"] == etype]


# ---------------------------------------------------------------------------
# REQ-2: the main building is required for all construction
# ---------------------------------------------------------------------------

def test_construction_stops_without_main_building():
    w = arena()
    hq = w.spawn_building(0, "main_building", 5, 5)
    w.spawn_building(1, "main_building", 50, 50)
    d = w.spawn_unit(0, "bulldozer", T(12), T(12))
    assert w.cmd_build(d.id, "power_plant", 14, 12)
    site = site_at(w, 14, 12)
    assert run_until(w, lambda: site.build_progress > 0.2, 15)
    w.kill(hq)
    w.drain_events()
    prog = site.build_progress
    run(w, 20)
    assert not site.complete and site.build_progress == pytest.approx(prog)
    assert d.order == "idle" and d.build_id is None
    # a right-click on the site explains why nothing happens
    w.drain_events()
    w.cmd_resume_build([d.id], site.id)
    ev = events(w, "cannot_build")
    assert ev and "Command Center" in ev[0]["reason"]
    assert d.order == "idle"
    # no progress through advance_construction either
    w.advance_construction(site, 1.0)
    assert site.build_progress == pytest.approx(prog)


# ---------------------------------------------------------------------------
# SIM-1: bulldozers in a crowd keep building
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("role", ["cannon_truck", "soldier"])
def test_bulldozer_finishes_site_next_to_parked_army(role):
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    w.players[0].oil = 99999
    for i in range(-2, 3):
        for j in range(-1, 1):
            w.spawn_unit(0, role, T(20) + i * 26, T(20) + j * 26)
    run(w, 3)
    d = w.spawn_unit(0, "bulldozer", T(20), T(8))
    assert w.cmd_build(d.id, "power_plant", 19, 21)
    site = site_at(w, 19, 21)
    assert run_until(w, lambda: site.complete, 40), (d.order, d.tries, site.build_progress)


def test_bulldozer_tries_reset_in_reach_and_give_up_is_reported():
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    w.players[0].oil = 99999
    d = w.spawn_unit(0, "bulldozer", T(12), T(20))
    assert w.cmd_build(d.id, "power_plant", 20, 20)
    site = site_at(w, 20, 20)
    assert run_until(w, lambda: site.build_progress > 0.05, 20)
    assert d.tries == 0
    # wall the site in: the bulldozer must give up and say so
    d.clear_orders(w)
    d.x, d.y = T(10), T(20)
    ring = [(x, y) for x in range(17, 25) for y in range(17, 25)
            if not (19 <= x <= 22 and 19 <= y <= 22)]
    set_tiles(w, ring, MOUNTAIN)
    w.drain_events()
    w.cmd_resume_build([d.id], site.id)
    assert run_until(w, lambda: d.order == "idle", 60)
    reasons = [e["reason"] for e in events(w, "cannot_build")]
    assert "Construction site unreachable" in reasons


def test_working_bulldozer_is_not_pushed_off_the_site():
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    d = w.spawn_unit(0, "bulldozer", T(15), T(23))
    assert w.cmd_build(d.id, "barracks", 15, 20)
    site = site_at(w, 15, 20)
    assert run_until(w, lambda: site.build_progress > 0.02, 20)
    # idle units dumped right on top of the working dozer
    for k in range(4):
        w.spawn_unit(0, "cannon_truck", d.x + (k - 1.5) * 4, d.y + 3)
    run(w, 3)
    assert point_rect_dist(d.x, d.y, *site.rect_px()) <= BUILD_REACH_PX
    assert d.order == "build"


# ---------------------------------------------------------------------------
# SIM-2: placement must be reachable by the bulldozer
# ---------------------------------------------------------------------------

def test_cannot_place_where_the_bulldozer_cannot_drive():
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    d = w.spawn_unit(0, "bulldozer", T(10), T(20))
    # a mountain pocket around (30..31, 20..21)
    ring = [(x, y) for x in range(28, 34) for y in range(18, 24)
            if not (29 <= x <= 32 and 19 <= y <= 22)]
    set_tiles(w, ring, MOUNTAIN)
    assert w.placement_problem(0, "power_plant", 30, 20) == "Bulldozer cannot reach this place"
    assert not w.can_place(0, "power_plant", 30, 20)
    oil = w.players[0].oil
    assert not w.cmd_build(d.id, "power_plant", 30, 20)
    assert w.players[0].oil == oil and site_at(w, 30, 20) is None
    # a bulldozer inside the pocket can build there
    d2 = w.spawn_unit(0, "bulldozer", T(29), T(19))
    assert w.can_place(0, "power_plant", 30, 20, builder=d2)
    assert not w.can_place(0, "power_plant", 30, 20, builder=d)
    assert w.can_place(0, "power_plant", 30, 20)    # some bulldozer can reach it


# ---------------------------------------------------------------------------
# SIM-3: destroying a producer refunds its prepaid queue
# ---------------------------------------------------------------------------

def test_destroyed_factory_refunds_queue():
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    w.spawn_building(0, "power_plant", 9, 5)
    w.spawn_building(0, "barracks", 12, 5)
    fac = w.spawn_building(0, "vehicle_factory", 20, 20)
    w.spawn_building(0, "science_center", 26, 20)      # heavy tank prerequisite (K1)
    p = w.players[0]
    p.oil = 10000
    for _ in range(5):
        assert w.cmd_train(fac.id, "heavy")
    assert p.oil == 2000                                 # (Bastion Tank: 1600 each)
    run(w, 2)
    prog = fac.queue[0]["progress"]
    assert 0 < prog < 1
    w.drain_events()
    w.kill(fac, 1)
    expected = 2000 + 4 * 1600 + 1600 * (1 - prog)
    assert p.oil == pytest.approx(expected)
    ev = events(w, "production_refund")
    assert ev and ev[0]["amount"] == pytest.approx(expected - 2000, abs=0.1)


# ---------------------------------------------------------------------------
# SIM-4: no placement in unexplored land, no leaks of hidden buildings
# ---------------------------------------------------------------------------

def test_no_placement_in_fog():
    w = World(3, "small", fog_of_war=True)
    p0 = w.players[0]
    W = w.map.width
    ehq = next(b for b in w.buildings_of(1) if b.role == "main_building")
    assert not p0.explored[ehq.ty * W + ehq.tx]
    # the hidden enemy HQ is not reported as a building
    assert w.placement_problem(0, "light_tower", ehq.tx + 1, ehq.ty + 1) == "Unexplored area"
    # explored but not currently visible: generic reason only
    for (x, y) in ehq.tiles():
        p0.explored[y * W + x] = 1
    assert w.placement_problem(0, "light_tower", ehq.tx + 1, ehq.ty + 1) == "Cannot build here"
    # the AI plans with the full map: unexplored land does not stop it
    hq0 = next(b for b in w.buildings_of(0) if b.role == "main_building")
    assert w.placement_problem(1, "light_tower", hq0.tx - 3, hq0.ty) != "Unexplored area"


def test_fresh_site_reveals_nothing():
    w = arena(fog=True)
    w.spawn_building(0, "main_building", 5, 5)
    w.spawn_building(1, "main_building", 50, 50)
    d = w.spawn_unit(0, "bulldozer", T(9), T(9))
    enemy = w.spawn_unit(1, "soldier", T(41), T(41))
    W = w.map.width
    for y in range(36, 46):
        for x in range(36, 46):
            w.players[0].explored[y * W + x] = 1
    run(w, 0.5)
    assert w.cmd_build(d.id, "power_plant", 40, 40)
    d.clear_orders(w)       # the dozer stays at home
    run(w, 1.0)
    assert not w.is_visible_to(enemy, 0)


# ---------------------------------------------------------------------------
# SIM-5: placing a site does not command enemies / overwrite move orders
# ---------------------------------------------------------------------------

def test_placement_blocked_by_visible_enemy_and_enemy_untouched():
    w = arena()
    w.spawn_building(0, "main_building", 10, 10)
    w.spawn_building(1, "main_building", 40, 40)
    w.players[0].oil = 99999
    d = w.spawn_unit(0, "bulldozer", T(15), T(20))
    e = w.spawn_unit(1, "cannon_truck", T(20), T(20))
    assert w.placement_problem(0, "barracks", 20, 20) == "Blocked by enemy units"
    assert not w.cmd_build(d.id, "barracks", 20, 20)
    assert e.order == "idle" and e.goal is None


def test_site_on_path_keeps_move_order():
    w = arena()
    w.spawn_building(0, "main_building", 5, 5)
    w.players[0].oil = 9999
    d = w.spawn_unit(0, "bulldozer", T(10), T(30))
    t = w.spawn_unit(0, "cannon_truck", T(15), T(20))
    w.cmd_move([t.id], T(40), T(20))
    assert run_until(w, lambda: t.tile()[0] == 20, 20)
    assert w.cmd_build(d.id, "power_plant", 20, 20)
    assert t.order == "move" and t.goal == (T(40), T(20))
    assert run_until(w, lambda: t.order == "idle", 30)
    assert math.hypot(t.x - T(40), t.y - T(20)) <= TILE + 1   # (an oil field there is not driven on)


# ---------------------------------------------------------------------------
# SIM-6: mutual annihilation is a draw
# ---------------------------------------------------------------------------

def test_mutual_annihilation_ends_in_a_draw():
    w = arena()
    a = w.spawn_unit(0, "soldier", T(20), T(20))
    b = w.spawn_unit(1, "soldier", T(23), T(20))
    w.update(SIM_DT)
    w.drain_events()
    w.kill(a, 1)
    w.kill(b, 0)
    run(w, 2)
    over = events(w, "game_over")
    assert len(over) == 1 and over[0]["winner"] is None
    assert w.game_over and w.winner is None
    assert all(p.defeated for p in w.players)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.game_over and w2.winner is None
    run(w2, 1)
    assert not events(w2, "game_over")


def test_empty_sandbox_world_never_ends():
    w = arena()
    run(w, 1)
    assert not w.game_over and not events(w, "game_over")


# ---------------------------------------------------------------------------
# UI-1: the visible tall part of a building is clickable
# ---------------------------------------------------------------------------

def test_entity_at_hits_the_raised_part_of_buildings():
    w = arena()
    tower = w.spawn_building(0, "light_tower", 20, 20)
    x = T(20)
    top = 20 * TILE
    rise = BUILDING_RISE[("coalition", "light_tower")][0]
    for dy in (-rise + 2, -12, -2, 4, 16):
        assert w.entity_at(x, top + dy) is tower, dy
    assert w.entity_at(x, top - rise - 4) is None
    # a building further south covers the one behind it
    fac = w.spawn_building(0, "vehicle_factory", 19, 21)
    assert w.entity_at(x, 21 * TILE + 4) is fac
    # enemy buildings hidden in the fog are not hit
    w2 = arena(fog=True)
    e = w2.spawn_building(1, "light_tower", 20, 20)
    w2.spawn_building(0, "main_building", 50, 50)
    run(w2, 0.5)
    assert w2.entity_at(x, top - 10, visible_to=0) is None
    assert w2.entity_at(x, top - 10) is e


def test_building_rise_table_matches_sprites():
    from wasteland.sprites import SpriteBank
    pygame.init()
    if pygame.display.get_surface() is None:
        pygame.display.set_mode((1, 1))
    bank = SpriteBank()
    for f in data.FACTION_IDS:
        for role in data.BUILDING_ROLES:
            for state, k in (("complete", 0), ("construct", 1)):
                surf, (_ax, ay) = bank.building(f, role, state)
                rect = surf.get_bounding_rect(min_alpha=41)
                sprite_rise = -(ay + rect.top)
                table = BUILDING_RISE[(f, role)][k]
                assert abs(table - sprite_rise) <= 8, (f, role, state, table, sprite_rise)


# ---------------------------------------------------------------------------
# ROB-6: path requests never blow the per-tick budget
# ---------------------------------------------------------------------------

def test_sliced_search_equals_find_path():
    # (generator 7: this map has obstacles between the bases, so that the search takes long;
    # the generator 8 map of the seed has an almost straight way)
    w = World(33, "large", _empty=True, generator=7)
    pf = w.pf
    m = w.map
    a = m.start_positions[0]
    b = m.start_positions[1]
    x0, y0 = T(a[0]) + 5, T(a[1] + 4)
    x1, y1 = T(b[0]), T(b[1] + 4)
    full = pf.find_path(x0, y0, x1, y1, clearance=12)
    s = pf.start_search(x0, y0, x1, y1, clearance=12)
    slices = 0
    while not s.run(200):
        slices += 1
        pf.find_path(x0, y0, x0 + 64, y0)       # other searches in between are fine
    assert slices > 2
    assert s.path() == full


def test_path_budget_per_tick():
    w = World(33, "large", fog_of_war=False)
    hq0 = next(b for b in w.buildings_of(0) if b.role == "main_building")
    hq1 = next(b for b in w.buildings_of(1) if b.role == "main_building")
    ids = []
    for k in range(40):
        x, y = hq0.x + (k % 8 - 4) * 20, hq0.y + 3 * TILE + (k // 8) * 20
        if w.passable_px(x, y):
            ids.append(w.spawn_unit(0, "cannon_truck", x, y).id)
    for k in range(6):          # scattered: no path sharing
        tx, ty = hq0.tx - 8 + 3 * k, hq0.ty + 8
        near = w.pf.nearest_passable(tx, ty)
        ids.append(w.spawn_unit(0, "buggy", T(near[0]), T(near[1])).id)
    w.update(SIM_DT)
    spent = []
    orig_run = PathSearch.run

    def counting_run(self, budget):
        before = self.expansions
        done = orig_run(self, budget)
        spent[-1] += self.expansions - before
        return done

    PathSearch.run = counting_run
    try:
        w.cmd_move(ids, hq1.x, hq1.y + 4 * TILE)
        for _ in range(90):
            spent.append(0)
            w.update(SIM_DT)
    finally:
        PathSearch.run = orig_run
    assert max(spent) <= PATH_BUDGET
    for i in ids:
        u = w.get(i)
        assert not u.path_pending and (u.path or u.goal is None), i


def test_suspended_search_survives_save_load():
    w = World(33, "large", fog_of_war=False)
    hq0 = next(b for b in w.buildings_of(0) if b.role == "main_building")
    hq1 = next(b for b in w.buildings_of(1) if b.role == "main_building")
    u = w.spawn_unit(0, "cannon_truck", hq0.x, hq0.y + 3 * TILE)
    w.update(SIM_DT)
    import wasteland.world as world_mod
    old = world_mod.PATH_BUDGET
    world_mod.PATH_BUDGET = 50
    try:
        w.cmd_move([u.id], hq1.x, hq1.y + 4 * TILE)
        w.update(SIM_DT)
        assert u.path_pending and w._active_search is not None
        w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    finally:
        world_mod.PATH_BUDGET = old
    u2 = w2.get(u.id)
    assert u2.path_pending and u.id in w2.path_queue
    run(w2, 2)
    assert not u2.path_pending and u2.path


# ---------------------------------------------------------------------------
# PLAY-1: units meeting head-on pass each other
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("role", ["harvester", "cannon_truck", "soldier"])
def test_head_on_units_pass_each_other(role):
    w = arena()
    a = w.spawn_unit(0, role, T(10), T(10))
    b = w.spawn_unit(0, role, T(20), T(10))
    w.cmd_move([a.id], T(25), T(10))
    w.cmd_move([b.id], T(5), T(10))
    ok = run_until(w, lambda: abs(a.x - T(25)) < TILE and abs(b.x - T(5)) < TILE, 20)
    assert ok, ((a.x / TILE, a.y / TILE), (b.x / TILE, b.y / TILE), a.order, b.order)


def test_two_harvesters_on_one_row_keep_the_economy_running():
    w = arena()
    w.spawn_building(0, "main_building", 3, 3)
    rig = None
    for f in w.map.oil_fields:
        for (tx, ty) in f.tiles:
            if w.can_place(0, "oil_rig", tx, ty):
                rig = w.spawn_building(0, "oil_rig", tx, ty)
                break
        if rig:
            break
    rx, ry = rig.dock
    ref = None
    for dx in (14, -14, 10, -10):
        tx = int(rx // TILE) + dx - 1
        ty = int(ry // TILE) - 1
        if w.can_place(0, "refinery", tx, ty):
            ref = w.spawn_building(0, "refinery", tx, ty)
            break
    assert ref is not None
    rig.stored_oil = 1500
    h1 = w.spawn_unit(0, "harvester", ref.dock[0], ref.dock[1])
    h2 = w.spawn_unit(0, "harvester", rx, ry)
    h2.cargo = 500
    w.cmd_harvest([h1.id], rig.id)
    h2.harvest_rig(w, rig)
    oil0 = w.players[0].oil
    run(w, 40)
    assert w.players[0].oil >= oil0 + 900


# ---------------------------------------------------------------------------
# PLAY-4 / PLAY-6 / PLAY-8: balance invariants
# ---------------------------------------------------------------------------

def test_faction_tradeoffs_and_economy_prices():
    for role in ("soldier", "cannon_truck", "heavy"):
        c = data.unit_def("coalition", role)
        r = data.unit_def("raiders", role)
        assert r.cost < c.cost and r.hp < c.hp and r.speed > c.speed
        assert r.damage_mult < c.damage_mult == 1.0
    assert data.unit_def("raiders", "harvester").cost == data.unit_def("coalition", "harvester").cost
    for role in ("oil_rig", "refinery"):
        assert data.building_def("raiders", role).cost == data.building_def("coalition", role).cost


def test_unit_roles_counter_as_described():
    flak, mg = data.WEAPONS["aa_cannon"], data.WEAPONS["buggy_mg"]
    dps = lambda w, armor: w.damage / w.cooldown * data.damage_multiplier(w.warhead, armor)
    # the MG buggy is the anti-infantry vehicle, the AA jeep is anti-air first
    assert dps(mg, "infantry") > dps(flak, "infantry")
    assert dps(mg, "light") >= dps(flak, "light")
    assert dps(flak, "air") > 2.5 * dps(flak, "light")
    tower = data.WEAPONS["tower_mg"]
    assert tower.targets_ground and not tower.targets_air   # ground only (user rule)


def _equal_cost_fight(role, n_c, n_r, swap):
    w = arena()
    w.players[0].faction, w.players[1].faction = ("raiders", "coalition") if swap else \
        ("coalition", "raiders")
    pc, pr = (1, 0) if swap else (0, 1)
    side = {pc: -1, pr: 1}
    for pid, n in ((pc, n_c), (pr, n_r)):
        for k in range(n):
            w.spawn_unit(pid, role, T(32) + side[pid] * 7 * TILE + (k % 4) * 26,
                         T(30) + (k // 4) * 26)
    for _ in range(int(150 / SIM_DT)):
        if w.tick % 20 == 0:
            for pid in (0, 1):
                foes = w.units_of(1 - pid)
                for u in w.units_of(pid):
                    tg = w.get(u.target_id)
                    if foes and (u.order != "attack" or tg is None):
                        e = min(foes, key=lambda e: math.hypot(e.x - u.x, e.y - u.y))
                        w.cmd_attack([u.id], e.id)
        w.update(SIM_DT)
        if not w.units_of(0) or not w.units_of(1):
            break
    val = lambda pid: sum(data.unit_def(w.players[pid].faction, u.role).cost * u.hp / u.max_hp
                          for u in w.units_of(pid))
    cost_c = n_c * data.unit_def("coalition", role).cost
    cost_r = n_r * data.unit_def("raiders", role).cost
    return val(pc) / cost_c - val(pr) / cost_r


def test_equal_cost_cannon_trucks_trade_evenly():
    # 10 x 700 = 7000 vs 11 x 630 = 6930 oil
    res = [_equal_cost_fight("cannon_truck", 10, 11, swap) for swap in (False, True)]
    assert abs(sum(res) / 2) < 0.25, res


@pytest.mark.parametrize("blade", [False, True])
@pytest.mark.parametrize("own", [False, True])
def test_a_bulldozer_cannot_shove_a_heavy_tank(blade, own):
    """Heavy armour (the Bastion Tank) stands its ground against a bulldozer, with or
    without the blade upgrade, and a dozer ram does it no harm."""
    w = arena()
    if blade:
        w.players[0].upgrades += ["heavy_armor", "dozer_blade"]
        w._apply_all_upgrades()
    w.players[1].faction = "coalition"          # the Bastion Tank (the Raiders' "heavy" is medium armour)
    tank = w.spawn_unit(0 if own else 1, "heavy", T(20), T(20))
    assert tank.armor == "heavy"
    d = w.spawn_unit(0, "bulldozer", T(14), T(20))
    tank.weapons, tank.cooldowns = [], []      # (an enemy tank would drive at the dozer)
    x0, y0, hp = tank.x, tank.y, tank.hp
    for _ in range(4):
        w.cmd_move([d.id], T(26), T(20))
        run(w, 2)
    assert math.hypot(tank.x - x0, tank.y - y0) < 1.0
    if not own:
        assert not w.can_ram(d, tank, force=True)
        w.cmd_attack([d.id], tank.id)
        run(w, 4)
    assert tank.hp == hp


def test_a_bulldozer_still_shoves_a_light_vehicle():
    w = arena()
    jeep = w.spawn_unit(0, "buggy", T(20), T(20))
    d = w.spawn_unit(0, "bulldozer", T(14), T(20))
    x0 = jeep.x
    for _ in range(4):
        w.cmd_move([d.id], T(26), T(20))
        run(w, 2)
    assert abs(jeep.x - x0) + abs(jeep.y - T(20)) > 1.0
