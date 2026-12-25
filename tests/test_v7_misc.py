"""Harvester fireball, bulldozer ram, force attack and the Raiders' heavy
armor (ARCHITECTURE.md section 13: I1, I2, J1, K3).
"""
import json
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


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


def raiders_arena():
    """Arena where player 0 plays the Rust Raiders (player 1 the Coalition)."""
    w = World(11, "small", human_faction="raiders", fog_of_war=False, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    assert w.players[0].faction == "raiders"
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


def collect(w, seconds, cond=None):
    evs = []
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        evs += w.drain_events()
        if cond is not None and cond():
            break
    return evs


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


def T(t):
    return t * TILE + TILE / 2


def disarm(*units):
    for u in units:
        u.weapons, u.cooldowns = [], []


def keep_alive(w):
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)


def roundtrip(w):
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def loaded_harvester(w, pid, x, y, load=1.0):
    h = w.spawn_unit(pid, "harvester", x, y)
    disarm(h)
    h.cargo = h.defn.cargo_capacity * load
    return h


# ---------------------------------------------------------------------------
# I1: a loaded harvester explodes
# ---------------------------------------------------------------------------

def test_a_full_harvester_explodes_hurting_everyone_around_and_leaves_a_fire():
    w = arena()
    keep_alive(w)
    h = loaded_harvester(w, 1, T(20), T(20))
    own = w.spawn_unit(1, "buggy", T(21), T(20))           # the harvester's own side
    foe = w.spawn_unit(0, "buggy", T(20), T(21))
    far = w.spawn_unit(0, "buggy", T(24), T(20))           # 4 tiles: outside
    plant = w.spawn_building(0, "power_plant", 18, 22)
    disarm(own, foe, far)
    hp_plant = plant.hp
    w.drain_events()
    w.damage(h, 99999, 0, None)
    evs = w.drain_events()
    assert not h.alive
    assert own.hp < own.max_hp and foe.hp < foe.max_hp
    assert far.hp == far.max_hp and plant.hp < hp_plant
    blast = [e for e in of(evs, "explosion") if e.get("blast")]
    assert len(blast) == 1 and blast[0]["radius"] == pytest.approx(2.5 * TILE)
    fire = [f for f in w.fires if f["kind"] == "blast"]
    assert len(fire) == 1 and fire[0]["duration"] == pytest.approx(5.0)
    assert of(evs, "ignite")
    # the centre takes ~250 damage
    d = data.HARVESTER_BLAST
    expect = d.damage * (1 - math.hypot(foe.x - h.x, foe.y - h.y) / d.radius_px)
    assert foe.max_hp - foe.hp == pytest.approx(
        expect * data.damage_multiplier(d.warhead, foe.armor), rel=0.15)
    run(w, 6.0)
    assert [f for f in w.fires if f["kind"] == "blast"] == []


def test_an_empty_harvester_just_dies_and_a_partial_load_makes_a_smaller_blast():
    w = arena()
    keep_alive(w)
    empty = loaded_harvester(w, 1, T(20), T(20), load=0.0)
    near = w.spawn_unit(0, "buggy", T(21), T(20))
    disarm(near)
    w.drain_events()
    w.damage(empty, 99999, 0, None)
    evs = w.drain_events()
    assert near.hp == near.max_hp and w.fires == []
    assert not [e for e in of(evs, "explosion") if e.get("blast")]
    half = loaded_harvester(w, 1, T(30), T(20), load=0.5)
    n2 = w.spawn_unit(0, "buggy", T(31), T(20))
    disarm(n2)
    w.damage(half, 99999, 0, None)
    (ev,) = [e for e in of(w.drain_events(), "explosion") if e.get("blast")]
    assert ev["radius"] == pytest.approx(1.25 * TILE)
    full_damage = data.HARVESTER_BLAST.damage * (1 - TILE / data.HARVESTER_BLAST.radius_px)
    assert 0 < n2.max_hp - n2.hp < full_damage


def test_harvester_explosions_chain_and_credit_the_killer():
    w = arena()
    keep_alive(w)
    a = loaded_harvester(w, 1, T(20), T(20))
    b = loaded_harvester(w, 1, T(21), T(20))
    a.hp = b.hp = 50.0
    kills0 = w.players[0].stats["units_killed"]
    w.damage(a, 99999, 0, None)
    assert not a.alive and not b.alive                       # chain reaction
    assert w.players[0].stats["units_killed"] == kills0 + 2


def test_a_harvester_dying_with_its_atlas_does_not_explode():
    w = arena()
    keep_alive(w)
    heli = w.spawn_unit(1, "heavy_heli", T(20), T(20))
    heli.heli_mode, heli.bombs = "transport", 0
    h = loaded_harvester(w, 1, T(21), T(21))
    w.lift(heli, h)
    below = w.spawn_unit(0, "buggy", T(20), T(20))
    disarm(below)
    w.drain_events()
    w.damage(heli, 99999, 0, None)
    assert not h.alive and below.hp == below.max_hp
    assert not [e for e in of(w.drain_events(), "explosion") if e.get("blast")]


# ---------------------------------------------------------------------------
# I2: bulldozer ram
# ---------------------------------------------------------------------------

def test_bulldozers_ram_enemy_buildings_on_order():
    w = arena()
    keep_alive(w)
    dozer = w.spawn_unit(0, "bulldozer", T(20), T(20))
    plant = w.spawn_building(1, "power_plant", 26, 19)
    wall = w.spawn_building(1, "concrete_wall", 20, 26)
    assert w.can_ram(dozer, plant) and w.can_ram(dozer, wall)
    assert w.smart_action([dozer.id], plant.x, plant.y) == "attack"
    w.cmd_smart([dozer.id], plant.x, plant.y)
    assert dozer.order == "ram" and dozer.target_id == plant.id
    hp0 = plant.hp
    evs = collect(w, 12.0)
    rams = [e for e in of(evs, "impact") if e.get("ram")]
    assert rams and all(e["warhead"] == "ram" for e in rams)
    dps = data.unit_def("coalition", "bulldozer").ram.dps
    assert 0 < hp0 - plant.hp <= dps * 12.0 * data.damage_multiplier("ram", plant.armor)
    # the ATTACK command does the same, also on a wall
    assert w.attack_action([dozer.id], wall.x, wall.y) == "ram"
    assert w.cmd_attack_at([dozer.id], wall.x, wall.y) == "ram"
    assert dozer.order == "ram" and dozer.target_id == wall.id
    assert run_until(w, lambda: not wall.alive, 60.0)
    assert run_until(w, lambda: dozer.order == "idle", 2.0)


def test_the_ram_never_hits_units_nor_auto_engages():
    w = arena()
    keep_alive(w)
    dozer = w.spawn_unit(0, "bulldozer", T(20), T(20))
    buggy = w.spawn_unit(1, "buggy", T(22), T(20))
    soldier = w.spawn_unit(1, "soldier", T(20), T(22))
    heli = w.spawn_unit(1, "light_heli", T(19), T(20))
    plant = w.spawn_building(1, "power_plant", 21, 21)    # right next to it
    disarm(buggy, soldier, heli)
    for t in (buggy, soldier, heli):
        assert not w.can_ram(dozer, t)
        assert w.attack_action([dozer.id], t.x, t.y - t.z * 0.6) == ""
    w.drain_events()
    assert w.cmd_attack([dozer.id], buggy.id, force=True) == 0
    assert of(w.drain_events(), "cannot_move")
    hp0 = plant.hp
    run(w, 4.0)
    assert plant.hp == hp0 and dozer.order == "idle"       # never on its own
    # own buildings only under force attack
    own = w.spawn_building(0, "power_plant", 15, 19)
    assert not w.can_ram(dozer, own) and w.can_ram(dozer, own, force=True)
    assert w.cmd_attack_at([dozer.id], own.x, own.y) == "ram"
    hp1 = own.hp
    assert run_until(w, lambda: own.hp < hp1, 10.0)
    st = w.ability_state(dozer.id)["dozer"]
    assert st["ram"] == own.id and not st["plated"] and not st["ram_light"]
    w2 = roundtrip(w)
    d2 = w2.get(dozer.id)
    assert d2.order == "ram" and d2.attack_force


# ---------------------------------------------------------------------------
# J1: force attack
# ---------------------------------------------------------------------------

def test_attack_on_an_own_unit_is_friendly_fire():
    w = arena()
    keep_alive(w)
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    buggy = w.spawn_unit(0, "buggy", T(30), T(20))          # out of range
    assert w.attack_action([tank.id], buggy.x, buggy.y) == "force_attack"
    assert w.smart_action([tank.id], buggy.x, buggy.y) != "attack"   # right-click stays smart
    assert w.cmd_attack_at([tank.id], buggy.x, buggy.y) == "force_attack"
    assert tank.order == "attack" and tank.attack_force
    assert run_until(w, lambda: not buggy.alive, 20.0)
    assert math.hypot(tank.x - T(20), tank.y - T(20)) > TILE   # it closed in
    assert w.players[1].stats["units_killed"] == 0
    # the unit itself is not a target of its own attack
    assert w.cmd_attack([tank.id], tank.id, force=True) == 0


def test_attack_on_the_ground_moves_into_range_and_keeps_firing_there():
    w = arena()
    keep_alive(w)
    # (the Artillery: the Bastion Tank's shell has no blast any more, section 111)
    tank = w.spawn_unit(0, "cannon_truck", T(10), T(20))
    own = w.spawn_unit(0, "buggy", T(30), T(20))
    foe = w.spawn_unit(1, "buggy", T(30), T(21))
    disarm(own, foe)
    x, y = T(30), T(20) + TILE / 2
    own.x, own.y = x + 6, y                                 # standing on the point
    assert w.attack_action([tank.id], T(30), T(30)) == "attack_ground"
    assert w.cmd_attack_at([tank.id], T(30), T(30)) == "attack_ground"
    assert tank.order == "attack_ground" and tank.fire_pos == (T(30), T(30))
    w.cmd_attack_ground([tank.id], x, y)
    st = w.ability_state(tank.id)["attack"]
    assert st["order"] == "attack_ground" and st["point"] == (x, y) and st["ground"]
    evs = collect(w, 20.0)
    shots = [s for s in of(evs, "shot") if s.get("ground")]
    assert len(shots) >= 3
    assert all(s["tx"] == x and s["ty"] == y for s in shots)
    assert math.hypot(tank.x - x, tank.y - y) <= tank.ground_range() + 1
    assert own.hp < own.max_hp and foe.hp < foe.max_hp     # the splash hurts both
    assert tank.order == "attack_ground"
    w.cmd_stop([tank.id])
    assert tank.order == "idle" and tank.fire_pos is None


def test_units_without_a_ground_weapon_refuse_and_bombers_bomb_the_point():
    w = arena()
    keep_alive(w)
    aa = w.spawn_unit(0, "aa_jeep", T(10), T(20))
    aa.weapons, aa.cooldowns = [data.WEAPONS["tower_flak"]], [0.0]   # anti-air only
    medic = w.spawn_unit(0, "medic", T(12), T(20))
    assert aa.ground_range() == 0.0
    assert w.attack_action([aa.id], T(20), T(20)) == ""
    w.drain_events()
    assert w.cmd_attack_at([aa.id], T(20), T(20)) == ""
    assert of(w.drain_events(), "cannot_move")[0]["reason"] == "Cannot attack that"
    assert aa.order == "idle"
    # in a group the others still go; the jeep is named in the notice
    assert w.cmd_attack_ground([aa.id, medic.id], T(20), T(20)) == 1
    assert medic.order == "attack_ground" and aa.order == "idle"
    bomber = w.spawn_unit(0, "heavy_heli", T(10), T(30))
    assert w.attack_action([bomber.id], T(30), T(30)) == "bomb"
    assert w.cmd_attack_at([bomber.id], T(30), T(30)) == "bomb"
    assert bomber.order == "bomb"


def test_attack_mode_on_the_ground_is_no_longer_attack_move():
    w = arena()
    keep_alive(w)
    soldier = w.spawn_unit(0, "soldier", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(14), T(24))
    disarm(foe)
    w.cmd_attack_at([soldier.id], T(30), T(20))
    assert soldier.order == "attack_ground"
    run(w, 2.0)
    assert soldier.order == "attack_ground"               # it does not hunt on the way
    # attack-move itself still exists for scripts / the AI
    w.cmd_attack_move([soldier.id], T(30), T(20))
    assert soldier.order == "attack_move"


def test_towers_force_attack_in_range():
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "power_plant", 10, 10)
    tower = w.spawn_building(0, "cannon_tower", 20, 20)
    own = w.spawn_unit(0, "buggy", tower.x + 3 * TILE, tower.y)
    disarm(own)
    assert w.attack_action([tower.id], own.x, own.y) == "force_attack"
    assert w.cmd_attack_at([tower.id], own.x, own.y) == "force_attack"
    assert tower.target_id == own.id
    assert run_until(w, lambda: own.hp < own.max_hp, 8.0)


# ---------------------------------------------------------------------------
# K3: the Raiders' heavy armor for bulldozers
# ---------------------------------------------------------------------------

def test_heavy_armor_is_a_raiders_only_science_center_upgrade():
    up = data.upgrade_def("raiders", "heavy_armor")
    assert up.name == "Scrap Plating" and up.roles == ("bulldozer", "heavy")
    assert up.armor_mult == pytest.approx(0.6) and up.ram_mult == pytest.approx(1.5)
    assert "ram_light" in up.unlocks
    assert data.upgrade_available("raiders", "heavy_armor")
    assert not data.upgrade_available("coalition", "heavy_armor")
    assert "heavy_armor" in data.building_def("raiders", "science_center").researches
    w = arena()
    keep_alive(w)
    sc = w.spawn_building(0, "science_center", 20, 20)
    ok, reason = w.can_research(sc.id, "heavy_armor")
    assert not ok


def test_heavy_armor_plates_the_bulldozers_and_lets_them_ram_light_vehicles():
    w = raiders_arena()
    keep_alive(w)
    old = w.spawn_unit(0, "bulldozer", T(20), T(20))
    buggy = w.spawn_unit(1, "buggy", T(24), T(20))
    tank = w.spawn_unit(1, "heavy", T(20), T(26))
    plant = w.spawn_building(1, "power_plant", 30, 30)
    disarm(buggy, tank)
    assert not w.can_ram(old, buggy) and not old.plated
    sc = w.spawn_building(0, "science_center", 10, 10)
    w.spawn_building(0, "power_plant", 14, 10)
    assert w.can_research(sc.id, "heavy_armor") == (True, "")
    w.complete_research(0, "heavy_armor")
    new = w.spawn_unit(0, "bulldozer", T(20), T(22))
    for d in (old, new):
        assert d.plated and d.upgrade_armor == pytest.approx(0.6)
        assert d.upgrade_ram == pytest.approx(1.5)
        assert w.ability_state(d.id)["dozer"]["plated"]
        assert w.ability_state(d.id)["dozer"]["ram_light"]
    # less damage taken
    hp0 = old.hp
    w.damage(old, 100.0, 1, None)
    assert hp0 - old.hp == pytest.approx(60.0)
    # rams light vehicles on order (not heavy ones, never by itself)
    assert w.can_ram(old, buggy) and not w.can_ram(old, tank)
    run(w, 3.0)
    assert buggy.hp == buggy.max_hp
    assert w.smart_action([old.id], buggy.x, buggy.y) == "attack"
    w.cmd_smart([old.id], buggy.x, buggy.y)
    assert old.order == "ram"
    assert run_until(w, lambda: buggy.hp < buggy.max_hp, 10.0)
    # +50 % against buildings
    w.cmd_attack([new.id], plant.id)
    assert new.order == "ram"
    hp1 = plant.hp
    evs = collect(w, 20.0)
    assert plant.hp < hp1
    w2 = roundtrip(w)
    assert w2.get(new.id).plated and w2.get(new.id).upgrade_ram == pytest.approx(1.5)


def test_scrap_plating_armours_the_scrap_crawler_too():
    w = raiders_arena()
    keep_alive(w)
    crawler = w.spawn_unit(0, "heavy", T(20), T(20))
    dozer = w.spawn_unit(0, "bulldozer", T(24), T(20))
    assert crawler.armor == "medium"
    for u in (crawler, dozer):
        assert u.upgrade_armor == 1.0
    w.complete_research(0, "heavy_armor")
    assert dozer.upgrade_armor == pytest.approx(0.6)
    assert crawler.upgrade_armor == pytest.approx(0.9)      # only 10 % for the tank
    hp = crawler.hp
    w.damage(crawler, 100.0, 1, None)
    assert hp - crawler.hp == pytest.approx(90.0)
    # no ram bonus / blade for the tank, and the crawler keeps its own look (its blade is a separate upgrade)
    assert not crawler.plated
    w.complete_research(0, "dozer_blade")
    assert crawler.plated
