"""Sand Mutant (Rust Raiders): dig-in, stealth, timed / remote charges, knife rush."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import math

from wasteland import data
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, T


def mutant(w, tx=20, ty=20, pid=1):
    return w.spawn_unit(pid, "sand_mutant", T(tx), T(ty))


def test_definition_matches_the_brief():
    d = data.unit_def("raiders", "sand_mutant")
    assert d.available and not data.unit_def("coalition", "sand_mutant").available
    assert d.cost == 1000 and d.build_time == 60 and "science_center" in d.prereqs
    # double the soldier's rifle (same faction multiplier) and +10 % range
    sol = data.WEAPONS["rifle"]
    mr = data.WEAPONS["mutant_rifle"]
    assert abs(mr.damage - 2 * sol.damage) < 1e-6 and abs(mr.range - 1.1 * sol.range) < 1e-6
    # more free movement than the sniper, a sniper needs exactly 3 shots
    assert d.stealth.free_move > data.unit_def("coalition", "sniper").stealth.free_move
    shot = data.WEAPONS["sniper_rifle"].damage
    assert 2 * shot < d.hp <= 3 * shot
    assert "sand_mutant" in data.building_def("raiders", "barracks").produces
    assert "sand_mutant" not in data.building_def("coalition", "barracks").produces


def test_dig_in_crawls_hidden_and_regenerates():
    w = arena()
    enemy_alive(w)
    m = mutant(w)
    assert w.cmd_dig([m.id], True) == 1
    run(w, 2.0)
    assert m.is_dug
    x0 = m.x
    w.cmd_move([m.id], T(30), T(20))
    run(w, 3.0)
    moved = m.x - x0
    free = m.defn.speed * 3.0
    assert 0 < moved < 0.2 * free               # extremely slow
    assert m.hidden                             # crawling gives nothing away
    w.cmd_move([m.id], m.x, m.y)
    m.hp = 50.0
    run(w, 3.0)
    assert m.hp > 60.0                          # self-regeneration
    assert w.cmd_dig([m.id], False) == 1
    run(w, 2.0)
    assert not m.is_dug


def test_cannot_dig_into_rock():
    from wasteland.mapgen import ROCK
    w = arena()
    enemy_alive(w)
    m = mutant(w)
    w.map.tiles[int(m.y // TILE) * w.map.width + int(m.x // TILE)] = ROCK
    assert w.cmd_dig([m.id], True) == 0 and not m.is_dug


def test_three_sniper_shots_kill_a_mutant():
    w = arena()
    enemy_alive(w)
    m = mutant(w)
    sn = w.spawn_unit(0, "sniper", T(24), T(20))
    shot = data.WEAPONS["sniper_rifle"].damage
    for i in range(3):
        assert m.alive
        w.damage(m, shot, 0, sn.id)
    assert not m.alive


def test_timed_charge_destroys_a_building_after_three_seconds():
    w = arena()
    enemy_alive(w)
    pp = w.spawn_building(0, "power_plant", 30, 20)
    pp.complete = True
    m = mutant(w, 26, 21)
    assert w.cmd_sabotage([m.id], pp.id) == 1
    for _ in range(600):
        w.update(1 / 30)
        if w.charges:
            break
    assert w.charges and pp.alive
    t0 = w.time
    run(w, 2.5)
    assert pp.alive                              # the fuse is still burning
    assert w.charges_of(1) and not w.charges_of(0)
    run(w, 1.0)
    assert not pp.alive and abs(w.time - t0 - 3.0) < 1.0
    assert m.reveal_t > 0 and not m.hidden       # the blast uncovers it


def test_dug_in_planter_is_uncovered_only_briefly_and_main_building_survives():
    w = arena()
    enemy_alive(w)
    hq = w.spawn_building(0, "main_building", 30, 20)
    hq.complete = True
    m = mutant(w, 28, 20)
    sd = m.defn.sabotage
    m.dig_state = "dug"
    w.plant_charge(m, hq)
    run(w, 3.2)
    assert hq.alive and hq.hp <= hq.max_hp * (1 - sd.resistant_damage) + 1.0
    assert m.reveal_t <= sd.blast_reveal_dug + 0.1 < sd.blast_reveal


def test_defence_buildings_see_a_hidden_mutant_when_really_close():
    w = arena()
    enemy_alive(w)
    lt = w.spawn_building(0, "light_tower", 10, 10)
    lt.complete = True
    m = w.spawn_unit(1, "sand_mutant", lt.x + 2.2 * TILE, lt.y)
    m.hidden = True
    assert w.is_visible_to(m, 0)
    m.x = lt.x + 6 * TILE
    assert not w.is_visible_to(m, 0)
    farm = w.spawn_building(0, "barracks", 40, 40)       # unarmed buildings never see it
    farm.complete = True
    m.x, m.y = farm.x + 1.2 * TILE, farm.y
    assert not w.is_visible_to(m, 0)


def test_knife_rush_kills_five_soldiers_then_recharges_for_30s():
    w = arena()
    enemy_alive(w)
    k = mutant(w)
    k.fire_on_sight = False                       # only the knife
    sol = [w.spawn_unit(0, "soldier", T(22 + i % 3), T(18 + i)) for i in range(7)]
    for s in sol:
        s.hold_fire = True
    assert w.cmd_knife([k.id]) == 1
    run(w, 5.0)
    assert sum(not s.alive for s in sol) == 5
    assert k.knife_cd > 20.0 and w.cmd_knife([k.id]) == 0
    run(w, 31.0)
    assert k.knife_cd == 0.0


def test_remote_charge_on_any_vehicle_with_range_ring_and_detonation():
    w = arena()
    enemy_alive(w)
    r = mutant(w)
    tank = w.spawn_unit(0, "heavy", T(25), T(20))
    own = w.spawn_unit(1, "buggy", T(22), T(24))
    tank.hold_fire = True                        # keep the test about the charge
    assert w.cmd_remote_charge([r.id], tank.id) == 1
    run(w, 6.0)
    assert r.remote_id == tank.id
    ring = w.remote_charges_of(1)
    assert len(ring) == 1 and abs(ring[0]["range"] - data.WEAPONS["sniper_rifle"].range * TILE) < 1
    assert not w.remote_charges_of(0)             # the enemy does not see it
    # only one at a time: rigging another vehicle moves the charge, own vehicles allowed
    assert w.cmd_remote_charge([r.id], own.id) == 1
    run(w, 6.0)
    assert r.remote_id == own.id
    # out of range: nothing happens
    far = w.spawn_unit(1, "sand_mutant", T(5), T(5))
    far.remote_id = tank.id
    assert w.cmd_detonate([far.id]) == 0 and far.remote_id == tank.id
    hp0 = own.hp
    assert w.cmd_detonate([r.id]) == 1
    assert own.hp < hp0 and r.remote_id is None


def test_right_click_on_an_enemy_vehicle_sets_the_remote_charge():
    w = arena()
    enemy_alive(w)
    r = mutant(w)
    tank = w.spawn_unit(0, "heavy", T(24), T(20))
    assert w.smart_action([r.id], tank.x, tank.y) == "sabotage"
    w.cmd_smart([r.id], tank.x, tank.y)
    assert r.order == "remote_plant"
    # buildings still get the timed charge
    pp = w.spawn_building(0, "power_plant", 30, 30)
    pp.complete = True
    assert w.smart_action([r.id], pp.x, pp.y) == "sabotage"


def test_charges_and_dig_state_are_saved():
    from wasteland.world import World
    w = arena()
    enemy_alive(w)
    pp = w.spawn_building(0, "power_plant", 30, 20)
    pp.complete = True
    m = mutant(w, 26, 20)
    m.dig_state = "dug"
    w.plant_charge(m, pp)
    w2 = World.from_dict(w.to_dict())
    assert len(w2.charges) == 1 and w2.get(m.id).dig_state == "dug"


# --- sidebar / controls ---------------------------------------------------------
from tests.test_v7_front import abil, make_app, select      # noqa: E402,F401
from tests.test_content_ui import bank                      # noqa: E402,F401


def _raider_game(make_app):
    app = make_app("raiders")
    g = app.top
    w = g.world
    return app, g, w


def test_sidebar_offers_dig_knife_remote_and_detonate(make_app):
    app, g, w = _raider_game(make_app)
    hq = next(b for b in w.buildings_of(0) if b.role == "main_building")
    m = w.spawn_unit(0, "sand_mutant", hq.x + 6 * TILE, hq.y + 6 * TILE)
    select(app, [m])
    roles = {b.role for b in g.hud.ability_buttons}
    assert {"dig", "knife", "remote", "detonate", "sabotage", "fire_on_sight"} <= roles
    assert abil(g, "detonate").enabled is False         # nothing rigged yet
    assert abil(g, "dig").name == "DIG IN"
    g.hud._click_ability(abil(g, "dig"), 1)
    for _ in range(60):
        app.step(1 / 30)
    assert m.is_dug and abil(g, "dig").name == "CLIMB OUT"


def test_remote_target_mode_and_hotkeys(make_app):
    from wasteland.hud import ABILITY_KEYS
    import pygame
    assert ABILITY_KEYS["dig"] == pygame.K_i and ABILITY_KEYS["knife"] == pygame.K_y
    assert ABILITY_KEYS["detonate"] == pygame.K_h and ABILITY_KEYS["remote"] == pygame.K_z
    app, g, w = _raider_game(make_app)
    hq = next(b for b in w.buildings_of(0) if b.role == "main_building")
    m = w.spawn_unit(0, "sand_mutant", hq.x + 6 * TILE, hq.y + 6 * TILE)
    veh = w.spawn_unit(0, "buggy", hq.x + 8 * TILE, hq.y + 6 * TILE)   # an own vehicle
    select(app, [m])
    g.hud._click_ability(abil(g, "remote"), 1)
    assert g.input.target_mode == "remote"
    assert g.input.remote_target(veh.x, veh.y) is veh
    assert g.input.remote_target(m.x, m.y) is None        # infantry: no
    assert g.input._target_remote(veh.x, veh.y)
    assert m.order == "remote_plant" and m.remote_target == veh.id


# --- neutral fortified ruins (section 22) --------------------------------------------
def _site_world():
    from wasteland.world import World
    w = World(11, "small", "coalition")
    return w, w.sites[0]


def test_sites_exist_with_capacities_five_eight_twelve():
    from wasteland.world import World
    assert [data.building_def("coalition", "garrison_" + k).garrison
            for k in ("low", "mid", "high")] == [5, 8, 12]
    w = World(2, "large", "coalition")      # (seed 11: no 3x2 ruin on generator 8's map)
    kinds = {s["kind"] for s in w.sites}
    assert {"low", "mid", "high"} <= kinds
    hq = [b for b in w.buildings_of(0) if b.role == "main_building"][0]
    for s in w.sites:                      # never next to a start
        assert math.hypot((s["tx"] + 1) * TILE - hq.x, (s["ty"] + 1) * TILE - hq.y) > 10 * TILE
    # deterministic per seed
    assert [dict(s) for s in World(2, "large", "coalition").sites] == [dict(s) for s in w.sites]


def test_infantry_move_in_shoot_out_and_get_out_again():
    w, st = _site_world()
    cx, cy = (st["tx"] + 1) * TILE, (st["ty"] + 1) * TILE
    men = [w.spawn_unit(0, "soldier", cx - 6 * TILE + i * TILE, cy + 4 * TILE) for i in range(3)]
    sn = w.spawn_unit(0, "sniper", cx - 5 * TILE, cy + 5 * TILE)
    ids = [u.id for u in men] + [sn.id]
    assert w.smart_action(ids, cx, cy) == "pickup"        # the boarding cursor
    w.cmd_smart(ids, cx, cy)
    run(w, 14.0)
    b = w.get(st["bid"])
    assert b is not None and b.owner == 0 and len(b.passengers) == 4
    assert all(u.id not in w.entities for u in men + [sn])
    foe = w.spawn_unit(1, "soldier", b.x + 4 * TILE, b.y)
    run(w, 8.0)
    assert not foe.alive                                  # the garrison shot it
    assert w.cmd_evacuate(b.id) == 4
    assert st["bid"] is None and w.get(b.id) is None
    assert all(u.id in w.entities for u in men + [sn])


def test_full_ruin_refuses_and_enemy_ruin_cannot_be_entered():
    w, st = _site_world()
    cx, cy = (st["tx"] + 1) * TILE, (st["ty"] + 1) * TILE
    crowd = [w.spawn_unit(0, "soldier", cx - 5 * TILE, cy + (i % 4) * TILE) for i in range(7)]
    assert w.cmd_garrison([u.id for u in crowd], st["id"]) == 5      # capacity 5
    run(w, 20.0)
    b = w.get(st["bid"])
    assert len(b.passengers) == 5
    enemy = w.spawn_unit(1, "soldier", cx + 5 * TILE, cy)
    assert w.cmd_garrison([enemy.id], st["id"]) == 0


def test_destroyed_garrison_building_releases_hurt_occupants_and_the_ruin():
    w, st = _site_world()
    cx, cy = (st["tx"] + 1) * TILE, (st["ty"] + 1) * TILE
    men = [w.spawn_unit(0, "soldier", cx - 4 * TILE, cy + i * TILE) for i in range(3)]
    w.cmd_garrison([u.id for u in men], st["id"])
    run(w, 14.0)
    b = w.get(st["bid"])
    assert len(b.passengers) == 3
    w.kill(b, 1, None)
    assert st["bid"] is None
    assert all(u.id in w.entities and u.alive and u.hp < u.max_hp for u in men)


def test_garrison_is_saved_and_loaded():
    from wasteland.world import World
    w, st = _site_world()
    cx, cy = (st["tx"] + 1) * TILE, (st["ty"] + 1) * TILE
    men = [w.spawn_unit(0, "soldier", cx - 4 * TILE, cy + i * TILE) for i in range(2)]
    w.cmd_garrison([u.id for u in men], st["id"])
    run(w, 12.0)
    w2 = World.from_dict(w.to_dict())
    b2 = w2.get(st["bid"])
    assert b2 is not None and len(b2.passengers) == 2 and b2.passengers[0].carried_by == b2.id
    assert w2.site(st["id"])["bid"] == b2.id
