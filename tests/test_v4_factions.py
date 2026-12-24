"""Faction update (ARCHITECTURE.md section 11): asymmetric factions.

The Rust Raiders lose the sniper and get the flamethrower (flame patches,
burning oil rigs), the catapult truck (lobbed burning barrels with a minimum
range) and the Napalm upgrade; burning fields hurt everyone on the ground
(per armour class, heavy armour is slowed) and ground units path around
them.  The Iron Coalition gets the cruise missile launcher (buy, 5 min load,
launch at any visible point, blast that destroys a power plant / heliport /
repair station but not the main building, cannot be intercepted).  Plus
save games of all the new state and old saves without it.
"""
import json
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, MOUNTAIN, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import FIRE_EVERY, World

RAIDERS, COALITION = 0, 1


def arena(fog=False, seed=11, size="small", faction="raiders"):
    """Empty world whose terrain is flattened to DIRT (oil fields kept).

    Player 0 plays ``faction``, player 1 the other one.  Generator 7: its oil fields
    (which block the way) lie off the lanes the tests drive along; generator 8 puts two
    of them right there and keeps its scenery (slower ground) below the paint.
    """
    w = World(seed, size, human_faction=faction, fog_of_war=fog, _empty=True, generator=7)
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


def hold(*units):
    """Keep units where they are in a fire (only idle units step out of one)."""
    for u in units:
        u.order = "guard"


def keep_alive(w):
    """Far away buildings of both players so that nobody wins by accident."""
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)


def free_rig(w, pid):
    """A completed oil rig of ``pid`` on the first oil field with a 2x2 of oil."""
    m = w.map
    for f in m.oil_fields:
        tiles = set(f.tiles)
        for (x, y) in sorted(tiles):
            if {(x + 1, y), (x, y + 1), (x + 1, y + 1)} <= tiles:
                return w.spawn_building(pid, "oil_rig", x, y)
    raise AssertionError("no 2x2 oil spot")


# ---------------------------------------------------------------------------
# data: asymmetric factions
# ---------------------------------------------------------------------------

def test_availability_is_per_faction():
    assert not data.unit_available("raiders", "sniper")
    assert data.unit_available("coalition", "sniper")
    for role in ("flamethrower", "catapult_truck"):
        assert data.unit_available("raiders", role)
        assert not data.unit_available("coalition", role)
    assert data.building_available("coalition", "missile_launcher")
    assert not data.building_available("raiders", "missile_launcher")
    assert data.upgrade_available("raiders", "napalm")
    assert not data.upgrade_available("coalition", "napalm")
    # shared content stays shared
    for role in ("soldier", "engineer", "heavy"):
        assert data.unit_available("raiders", role) and data.unit_available("coalition", role)
    # v8 (section 14): the artillery and the Trophy System are Coalition only
    assert data.unit_available("coalition", "cannon_truck")
    assert not data.unit_available("raiders", "cannon_truck")
    assert data.upgrade_available("coalition", "trophy_system")
    assert not data.upgrade_available("raiders", "trophy_system")
    assert data.upgrade_available("coalition", "cannon_150mm")
    assert not data.upgrade_available("raiders", "cannon_150mm")     # (no 150mm for the Raiders)
    assert data.upgrade_available("coalition", "recon_drop")
    assert not data.upgrade_available("raiders", "recon_drop")
    for uid in ("drill_improvement",):
        assert data.upgrade_available("raiders", uid) and data.upgrade_available("coalition", uid)
    # the Medic and Medic Training are Coalition only
    assert data.unit_available("coalition", "medic") and not data.unit_available("raiders", "medic")
    assert data.upgrade_available("coalition", "medic_training")
    assert not data.upgrade_available("raiders", "medic_training")
    assert data.faction_upgrades("coalition") == tuple(
        u for u in data.UPGRADE_IDS
        if u not in ("napalm", "heavy_armor", "dozer_blade", "hollow_point", "uranium_ammo",
                     "deck_rocket", "flares"))
    # the lists the HUD shows only name what the faction has
    assert "sniper" not in data.building_def("raiders", "barracks").produces
    assert "sniper" in data.building_def("coalition", "barracks").produces
    assert "napalm" in data.building_def("raiders", "science_center").researches
    assert "napalm" not in data.building_def("coalition", "science_center").researches
    assert "sniper" not in data.faction_units("raiders")
    assert "sniper" in data.faction_units("coalition")
    assert data.LEGACY_UNIT_ROLES["raiders"] == ("sniper", "cannon_truck")     # (v8)
    for f in data.FACTION_IDS:
        assert set(data.construction_menu(f)) <= set(data.CONSTRUCTION_MENU)
        assert all(data.building_available(f, r) for r in data.construction_menu(f))
        for b in data.BUILDINGS.values():
            if b.faction == f:
                assert all(data.unit_available(f, r) for r in b.produces)
                assert all(data.upgrade_available(f, u) for u in b.researches)


def test_new_content_is_fully_defined():
    for f in data.FACTION_IDS:
        other = data.other_faction(f)
        for role in ("flamethrower", "catapult_truck"):
            d = data.unit_def(f, role)
            assert d.name and d.name != data.unit_def(other, role).name and d.description
            assert all(w in data.WEAPONS for w in d.weapons)
            assert role in data.ALL_UNIT_ROLES
        d = data.building_def(f, "missile_launcher")
        assert d.name and d.name != data.building_def(other, "missile_launcher").name
        assert d.prereqs == ("science_center",) and d.power < 0 and d.can_disable
        assert d.missile is not None and "missile" in d.abilities
        assert "{" not in d.description
        assert data.upgrade_def(f, "napalm").name == "Napalm"
    assert data.unit_def("raiders", "flamethrower").name == "Torcher"
    assert data.unit_def("raiders", "catapult_truck").name == "Barrel Slinger"
    assert data.building_def("coalition", "missile_launcher").name == "Cruise Missile Launcher"
    # models follow (GFX): until then the roles stay out of the renderer lists
    assert set(data.PENDING_MODEL_ROLES) <= {"flamethrower", "catapult_truck",
                                             "missile_launcher"}


def test_balance_numbers_of_the_request():
    fl = data.WEAPONS["flamethrower"]
    assert fl.range == 2.5 and not fl.targets_air and fl.fire is data.FLAME_PATCH
    assert fl.ignites
    # devastating vs infantry and buildings, weak vs vehicles
    assert data.damage_multiplier("flame", "infantry") == 1.0
    assert data.damage_multiplier("flame", "building") >= 0.9
    assert data.damage_multiplier("flame", "heavy") <= 0.15
    dps = fl.damage / fl.cooldown
    rifle = data.WEAPONS["rifle"]
    assert dps > 3 * rifle.damage / rifle.cooldown
    bar = data.WEAPONS["fire_barrel"]
    assert bar.projectile == "barrel" and not bar.homing and bar.arc > 0
    assert bar.min_range > 0 and bar.range >= 10 and bar.cooldown >= 5
    assert not bar.targets_air and bar.splash == 1.5 * TILE
    assert data.BARREL_FIRE.radius == 2.0 and data.BARREL_FIRE.duration == 8.0
    assert data.RIG_FIRE.duration == 8.0
    nap = data.upgrade_def("raiders", "napalm")
    assert nap.fire_damage_mult == 1.4 and nap.fire_duration_mult == 1.5
    md = data.building_def("coalition", "missile_launcher").missile
    assert md.cost == 3500 and md.load_time == 300.0
    cm = data.WEAPONS[md.weapon]
    assert cm.projectile == "missile" and cm.splash == 2.5 * TILE
    for f in data.FACTION_IDS:
        for role in ("power_plant", "heliport", "repair_station"):
            assert cm.damage >= data.building_def(f, role).hp
        assert cm.damage < data.building_def(f, "main_building").hp
    # fire hurts per armour class: infantry > light > medium > heavy, air never
    fd = data.FIRE_DPS
    assert fd["infantry"] > fd["light"] > fd["medium"] > fd["heavy"] > 0
    assert fd["building"] > 0 and fd["air"] == 0
    assert data.FIRE_SLOW["heavy"] == 0.5


# ---------------------------------------------------------------------------
# D1: no Raider snipers; faction-only content is refused for the other side
# ---------------------------------------------------------------------------

def test_raiders_cannot_train_snipers():
    w = arena()
    keep_alive(w)
    rb = w.spawn_building(RAIDERS, "barracks", 10, 10)
    cb = w.spawn_building(COALITION, "barracks", 20, 10)
    ok, reason = w.can_produce(RAIDERS, "sniper")
    assert not ok and reason == "Not available to the Rust Raiders"
    oil = w.players[RAIDERS].oil
    assert not w.cmd_train(rb.id, "sniper")
    assert w.players[RAIDERS].oil == oil and not rb.queue
    w.spawn_building(COALITION, "com_station", 30, 10)     # the sniper needs a Com Station
    assert w.can_produce(COALITION, "sniper") == (True, "")
    assert w.cmd_train(cb.id, "sniper")


def test_each_side_is_refused_the_other_sides_content():
    w = arena()
    keep_alive(w)
    for pid in (RAIDERS, COALITION):
        w.spawn_building(pid, "main_building", 4 + 20 * pid, 4)
        w.spawn_building(pid, "barracks", 4 + 20 * pid, 9)
        w.spawn_building(pid, "vehicle_factory", 8 + 20 * pid, 9)
    csc = w.spawn_building(COALITION, "science_center", 30, 14)
    rsc = w.spawn_building(RAIDERS, "science_center", 10, 14)
    for role in ("flamethrower", "catapult_truck"):
        ok, reason = w.can_produce(RAIDERS, role)
        # (trained from the barracks / factory once GFX has the models)
        assert ok or role in data.PENDING_MODEL_ROLES
        assert "Not available" not in reason
        ok, reason = w.can_produce(COALITION, role)
        assert not ok and reason == "Not available to the Iron Coalition"
    assert w.can_build_role(COALITION, "missile_launcher") == (True, "")
    ok, reason = w.can_build_role(RAIDERS, "missile_launcher")
    assert not ok and reason == "Not available to the Rust Raiders"
    dozer = w.spawn_unit(RAIDERS, "bulldozer", T(16), T(20))
    w.players[RAIDERS].oil = 10000
    assert not w.cmd_build(dozer.id, "missile_launcher", 16, 22)
    assert w.can_research(rsc.id, "napalm") == (True, "")
    ok, reason = w.can_research(csc.id, "napalm")
    assert not ok and reason == "Not available to the Iron Coalition"
    w.players[COALITION].oil = 10000
    assert not w.cmd_research(csc.id, "napalm")
    opts = [o["id"] for o in w.research_state(csc.id)["options"]]
    assert "napalm" not in opts
    assert "napalm" in [o["id"] for o in w.research_state(rsc.id)["options"]]
    # the launcher needs a science center
    w2 = arena(faction="coalition")
    w2.spawn_building(0, "main_building", 4, 4)
    ok, reason = w2.can_build_role(0, "missile_launcher")
    assert not ok and reason == "Requires Science Center"


def test_legacy_raider_snipers_from_old_saves_still_work():
    w = arena()
    keep_alive(w)
    sn = w.spawn_unit(RAIDERS, "sniper", T(10), T(10))
    run(w, 1.5)
    assert sn.hidden
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    sn2 = w2.get(sn.id)
    assert sn2.role == "sniper" and sn2.faction == "raiders" and sn2.hidden
    enemy = w2.spawn_unit(COALITION, "soldier", T(16), T(10))
    run(w2, 4.0)
    assert not enemy.alive        # the old rifle still works
    assert w2.cmd_mark(sn2.id, T(12), T(12))


# ---------------------------------------------------------------------------
# D2: flamethrower
# ---------------------------------------------------------------------------

def test_flamethrower_burns_infantry_and_buildings_but_not_armour():
    w = arena()
    keep_alive(w)
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(10))
    sol = w.spawn_unit(COALITION, "soldier", T(12), T(10))
    disarm(sol)
    run(w, 2.5)
    assert not sol.alive                               # dead in about 2 s
    fl2 = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(20))
    pp = w.spawn_building(COALITION, "power_plant", 12, 19)
    hv = w.spawn_unit(COALITION, "heavy", T(10), T(30))
    disarm(hv)
    fl3 = w.spawn_unit(RAIDERS, "flamethrower", T(12), T(30))
    run(w, 6.0)
    assert fl2.alive and fl3.alive
    lost_pp = pp.max_hp - pp.hp
    lost_hv = hv.max_hp - hv.hp
    assert lost_pp > 150                               # ~35 dps on a building
    assert lost_hv < lost_pp / 3                       # weak vs heavy armour


def test_flamethrower_cannot_hit_aircraft():
    w = arena()
    keep_alive(w)
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(10))
    heli = w.spawn_unit(COALITION, "light_heli", T(11), T(10))
    disarm(heli)
    assert not fl.can_attack(heli)
    run(w, 2.0)
    assert heli.hp == heli.max_hp


def test_flames_leave_short_burning_patches():
    w = arena()
    keep_alive(w)
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(10))
    tank = w.spawn_unit(COALITION, "heavy", T(12), T(10))
    disarm(tank)
    tank.max_hp = tank.hp = 1e6
    evs = collect(w, 1.5)
    patches = [f for f in w.fires if f["kind"] == "patch"]
    assert patches and of(evs, "ignite")
    # a stream on the same spot refreshes one patch instead of piling them up
    assert len(patches) <= 2
    f = patches[0]
    assert f["pid"] == RAIDERS and f["radius"] == data.FLAME_PATCH.radius_px
    assert f["duration"] == pytest.approx(data.FLAME_PATCH.duration)
    disarm(fl)
    run(w, data.FLAME_PATCH.duration + 0.2)
    assert not w.fires and w.pf.fire_tiles == 0


def test_flame_on_a_building_burns_at_its_edge():
    w = arena()
    keep_alive(w)
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(10))
    fac = w.spawn_building(COALITION, "vehicle_factory", 12, 9)
    run(w, 1.0)
    f = next(f for f in w.fires if f["kind"] == "patch")
    x0, y0, x1, y1 = fac.rect_px()
    assert f["x"] - x0 < TILE / 2            # on the west edge, facing the torcher


def test_flamethrower_sets_an_enemy_oil_rig_on_fire():
    w = arena(faction="raiders")
    keep_alive(w)
    rig = free_rig(w, COALITION)
    rig.stored_oil = 0.0
    fl = w.spawn_unit(RAIDERS, "flamethrower", rig.x - 3 * TILE, rig.y)
    w.cmd_attack([fl.id], rig.id)
    evs = collect(w, 6.0, cond=lambda: rig.burning)
    assert rig.burning
    burning = of(evs, "rig_burning")
    assert burning and burning[0]["id"] == rig.id and burning[0]["by"] == RAIDERS
    assert burning[0]["pid"] == COALITION
    rig_fire = [f for f in w.fires if f.get("source") == rig.id]
    assert len(rig_fire) == 1 and rig_fire[0]["kind"] == "rig"
    assert "burning" in w.ability_state(rig.id)
    assert rig.status_text().startswith("On fire")
    disarm(fl)
    fl.order = "idle"
    fl.target_id = None
    hp0 = rig.hp
    reserve = w.map.oil_fields[rig.field_id].reserve
    evs = collect(w, data.RIG_FIRE.duration + 0.5)
    # no pumping while burning, heavy damage over time, then it goes out
    assert w.map.oil_fields[rig.field_id].reserve == pytest.approx(reserve, abs=25.0)
    assert hp0 - rig.hp > 250
    assert not rig.burning and of(evs, "rig_extinguished")
    assert not [f for f in w.fires if f.get("source") == rig.id]
    run(w, 1.0)
    assert w.map.oil_fields[rig.field_id].reserve < reserve     # pumping again


def test_burning_rig_is_a_fire_for_its_neighbours():
    w = arena()
    keep_alive(w)
    rig = free_rig(w, COALITION)
    sol = w.spawn_unit(COALITION, "soldier", rig.x + 1.4 * TILE, rig.y)
    disarm(sol)
    hold(sol)
    assert w.ignite_rig(rig, RAIDERS)
    run(w, 1.0)
    assert sol.hp < sol.max_hp
    assert w.is_burning(rig.x + 1.4 * TILE, rig.y)


# ---------------------------------------------------------------------------
# D3: catapult truck
# ---------------------------------------------------------------------------

def test_catapult_lobs_a_burning_barrel_beyond_its_minimum_range():
    w = arena()
    keep_alive(w)
    cat = w.spawn_unit(RAIDERS, "catapult_truck", T(10), T(10))
    near = w.spawn_unit(COALITION, "soldier", T(12), T(10))      # inside the minimum range
    disarm(near)
    assert w.find_target(cat) is None
    assert cat.min_range_vs(near) == 3 * TILE
    w.kill(near)
    far = w.spawn_unit(COALITION, "cannon_truck", T(19), T(10))
    disarm(far)
    assert w.find_target(cat) is far
    evs = collect(w, 1.5, cond=lambda: any(p.kind == "barrel" for p in w.projectiles))
    barrel = next(p for p in w.projectiles if p.kind == "barrel")
    assert barrel.target_id is None and not barrel.air          # lobbed, not homing
    assert (barrel.tx, barrel.ty) == (far.x, far.y)
    zmax = 0.0
    while barrel.alive:
        w.update(SIM_DT)
        zmax = max(zmax, barrel.z)
        evs += w.drain_events()
    assert zmax > 60                                            # a visible arc
    imp = of(evs, "barrel_impact")
    assert imp and imp[0]["radius"] == 48 and imp[0]["fire_radius"] == 2 * TILE
    field = next(f for f in w.fires if f["kind"] == "barrel")
    assert field["duration"] == pytest.approx(8.0)
    assert math.hypot(field["x"] - far.x, field["y"] - far.y) < 2
    assert far.hp < far.max_hp


def test_catapult_backs_off_from_a_target_too_close():
    w = arena()
    keep_alive(w)
    cat = w.spawn_unit(RAIDERS, "catapult_truck", T(20), T(20))
    tgt = w.spawn_unit(COALITION, "heavy", T(21), T(20))
    disarm(tgt)
    w.cmd_attack([cat.id], tgt.id)
    run(w, 8.0)
    assert math.hypot(cat.x - tgt.x, cat.y - tgt.y) > 3 * TILE
    assert tgt.hp < tgt.max_hp                                   # then it fired


def test_catapult_shoots_ground_only():
    w = arena()
    cat = w.spawn_unit(RAIDERS, "catapult_truck", T(10), T(10))
    heli = w.spawn_unit(COALITION, "light_heli", T(16), T(10))
    assert not cat.can_attack(heli)


# ---------------------------------------------------------------------------
# D4: burning fields
# ---------------------------------------------------------------------------

def test_fire_hurts_everyone_by_armour_class_but_not_aircraft():
    w = arena()
    keep_alive(w)
    units = {}
    for i, role in enumerate(("soldier", "buggy", "cannon_truck", "heavy", "light_heli")):
        for pid in (RAIDERS, COALITION):
            u = w.spawn_unit(pid, role, T(20) + (i - 2) * 9, T(20) + (pid - 0.5) * 10)
            disarm(u)
            hold(u)
            u.max_hp = u.hp = 10000.0
            units[(pid, role)] = u
    wall = w.spawn_building(RAIDERS, "concrete_wall", 20, 21)
    w.add_fire(RAIDERS, T(20), T(20), data.BARREL_FIRE)
    run(w, 2.0)
    lost = {k: u.max_hp - u.hp for k, u in units.items()}
    for pid in (RAIDERS, COALITION):          # own units burn as well
        assert lost[(pid, "soldier")] > lost[(pid, "buggy")] > lost[(pid, "cannon_truck")] > 0
        assert lost[(pid, "cannon_truck")] >= lost[(pid, "heavy")] > 0
    # the Coalition's Bastion heavy tank stays heavy armour; the Scrap Crawler is medium
    assert lost[(COALITION, "cannon_truck")] > lost[(COALITION, "heavy")]
    for pid in (RAIDERS, COALITION):
        assert lost[(pid, "light_heli")] == 0
        assert lost[(pid, "soldier")] == pytest.approx(
            data.FIRE_DPS["infantry"] * 2.0, rel=0.25)
    assert wall.hp < wall.max_hp


def test_fire_kills_are_credited_to_the_fire_starter():
    w = arena()
    keep_alive(w)
    sol = w.spawn_unit(COALITION, "soldier", T(20), T(20))
    own = w.spawn_unit(RAIDERS, "soldier", T(20.5), T(20))
    disarm(sol, own)
    hold(sol, own)
    w.add_fire(RAIDERS, T(20), T(20), data.BARREL_FIRE)
    evs = collect(w, 3.0)
    dest = {e["id"]: e for e in of(evs, "destroyed")}
    assert dest[sol.id]["by"] == RAIDERS and dest[own.id]["by"] is None
    assert w.players[RAIDERS].stats["units_killed"] == 1


def test_overlapping_fields_do_not_stack_beyond_the_cap():
    w = arena()
    keep_alive(w)
    a = w.spawn_unit(COALITION, "soldier", T(10), T(10))
    b = w.spawn_unit(COALITION, "soldier", T(30), T(10))
    for u in (a, b):
        disarm(u)
        hold(u)
        u.max_hp = u.hp = 10000.0
    w.add_fire(RAIDERS, T(10), T(10), data.BARREL_FIRE)
    for _ in range(5):
        w.add_fire(RAIDERS, T(30), T(10), data.BARREL_FIRE)
    assert w.fire_at(T(30), T(10)) == data.FIRE_STACK_CAP
    run(w, 1.0)
    la, lb = a.max_hp - a.hp, b.max_hp - b.hp
    assert lb == pytest.approx(la * data.FIRE_STACK_CAP, rel=0.05)


def test_heavy_armour_is_slowed_in_fire():
    w = arena()
    keep_alive(w)
    hv = w.spawn_unit(COALITION, "heavy", T(10), T(10), angle=0.0)
    ref = w.spawn_unit(COALITION, "heavy", T(10), T(30), angle=0.0)
    bug = w.spawn_unit(COALITION, "buggy", T(10), T(40), angle=0.0)
    bref = w.spawn_unit(COALITION, "buggy", T(10), T(50), angle=0.0)
    for u in (hv, ref, bug, bref):
        disarm(u)
        u.max_hp = u.hp = 1e6
    for x in range(8, 40, 3):
        w.add_fire(RAIDERS, T(x), T(10), data.BARREL_FIRE)
        w.add_fire(RAIDERS, T(x), T(40), data.BARREL_FIRE)
    for u in (hv, ref, bug, bref):
        u.order = "move"
        u.goal = (T(45), u.y)
        u.path = [(T(45), u.y)]
        u.moving = True
    run(w, 3.0)
    assert hv.in_fire(w) and not ref.in_fire(w)
    hv_d, ref_d = hv.x - T(10), ref.x - T(10)
    assert hv_d == pytest.approx(ref_d * 0.5, rel=0.15)
    assert bug.x - T(10) == pytest.approx(bref.x - T(10), rel=0.05)   # only heavy armour


def test_fields_fade_and_expire():
    w = arena()
    f = w.add_fire(RAIDERS, T(10), T(10), data.BARREL_FIRE)
    assert w.fire_strength(f) == pytest.approx(1.0)
    assert w.pf.fire_tiles > 0 and w.pf.burning(10, 10)
    run(w, 4.0)
    assert w.fire_strength(f) == pytest.approx(0.5, abs=0.02)
    run(w, 4.2)
    assert not w.fires and w.pf.fire_tiles == 0 and not w.is_burning(T(10), T(10))


def test_field_count_is_capped():
    w = arena()
    for i in range(data.FIRE_MAX_FIELDS + 20):
        w.add_fire(RAIDERS, T(5 + (i % 40)), T(5 + 2 * (i // 40)), data.FLAME_PATCH)
    assert len(w.fires) == data.FIRE_MAX_FIELDS
    assert sum(len(c) for c in w._fire_cells.values()) == sum(w.pf.fire)


# ---------------------------------------------------------------------------
# D5: fire avoidance
# ---------------------------------------------------------------------------

def _burning_tiles_on(w, path, start):
    px, py = start
    hit = []
    for wx, wy in path:
        n = max(1, int(math.hypot(wx - px, wy - py) / 4))
        for i in range(n + 1):
            x, y = px + (wx - px) * i / n, py + (wy - py) * i / n
            if w.pf.burning(int(x // TILE), int(y // TILE)):
                hit.append((int(x // TILE), int(y // TILE)))
        px, py = wx, wy
    return hit


def test_paths_go_around_a_burning_field():
    w = arena()
    w.add_fire(RAIDERS, T(20), T(20), data.BARREL_FIRE)
    path = w.pf.find_path(T(14), T(20), T(26), T(20))
    assert path[-1] == (T(26), T(20))
    assert not _burning_tiles_on(w, path, (T(14), T(20)))
    # a unit ordered across walks around it and is not burnt
    u = w.spawn_unit(COALITION, "soldier", T(14), T(20))
    w.cmd_move([u.id], T(26), T(20))
    run(w, 14.0)
    assert math.hypot(u.x - T(26), u.y - T(20)) < 12
    assert u.hp == u.max_hp


def test_fire_never_traps_a_unit():
    w = arena()
    m = w.map
    # a one-tile corridor through a mountain ridge, burning in the middle
    for y in range(m.height):
        if y != 20:
            m.tiles[y * m.width + 20] = MOUNTAIN
    w.refresh_terrain()
    w.add_fire(RAIDERS, T(20), T(20), data.BARREL_FIRE)
    path = w.pf.find_path(T(15), T(20), T(25), T(20))
    assert path and path[-1] == (T(25), T(20))
    assert _burning_tiles_on(w, path, (T(15), T(20)))     # through the fire: the only way
    u = w.spawn_unit(COALITION, "heavy", T(15), T(20))
    w.cmd_move([u.id], T(25), T(20))
    run(w, 12.0)
    assert math.hypot(u.x - T(25), u.y - T(20)) < 16


def test_a_new_field_on_the_way_triggers_a_repath():
    w = arena()
    u = w.spawn_unit(COALITION, "cannon_truck", T(10), T(20))
    w.cmd_move([u.id], T(34), T(20))
    run(w, 0.3)
    assert u.path and not u.path_pending
    assert w.pf.burning(22, 20) is False
    w.add_fire(RAIDERS, T(22), T(20), data.BARREL_FIRE)
    assert u.path_pending                       # re-path requested at once
    run(w, 0.2)
    assert not _burning_tiles_on(w, u.path, (u.x, u.y))
    # short flame patches do not re-path anybody (no A* storms)
    v = w.spawn_unit(COALITION, "cannon_truck", T(10), T(30))
    w.cmd_move([v.id], T(34), T(30))
    run(w, 0.3)
    w.add_fire(RAIDERS, T(22), T(30), data.FLAME_PATCH)
    assert not v.path_pending
    # nor units that go into the fire anyway
    z = w.spawn_unit(COALITION, "soldier", T(10), T(40))
    w.cmd_move([z.id], T(30), T(40))
    run(w, 0.3)
    w.add_fire(RAIDERS, T(30), T(40), data.BARREL_FIRE)
    assert not z.path_pending


def test_idle_units_step_out_of_a_fire():
    w = arena()
    keep_alive(w)
    sol = w.spawn_unit(COALITION, "soldier", T(21.2), T(20))
    hv = w.spawn_unit(COALITION, "heavy", T(20), T(20))
    w.add_fire(RAIDERS, T(20), T(20), data.BARREL_FIRE)
    run(w, 4.0)
    for u in (sol, hv):
        assert u.alive and not w.is_burning(u.x, u.y), u.role
        assert u.order == "idle"


def test_fortified_units_stay_in_the_fire():
    w = arena()
    keep_alive(w)
    hv = w.spawn_unit(COALITION, "heavy", T(20), T(20))
    hv.fortify_state = "fortified"
    w.add_fire(RAIDERS, T(20), T(20), data.BARREL_FIRE)
    run(w, 1.0)
    assert (hv.x, hv.y) == (T(20), T(20)) and hv.hp < hv.max_hp


# ---------------------------------------------------------------------------
# D6: napalm
# ---------------------------------------------------------------------------

def test_napalm_makes_fires_hotter_and_longer():
    w = arena()
    keep_alive(w)
    plain = w.add_fire(RAIDERS, T(10), T(10), data.BARREL_FIRE)
    w.complete_research(RAIDERS, "napalm")
    hot = w.add_fire(RAIDERS, T(30), T(10), data.BARREL_FIRE)
    assert hot["duration"] == pytest.approx(plain["duration"] * 1.5)
    assert hot["intensity"] == pytest.approx(plain["intensity"] * 1.4)
    a = w.spawn_unit(COALITION, "heavy", T(10), T(10))
    b = w.spawn_unit(COALITION, "heavy", T(30), T(10))
    for u in (a, b):
        disarm(u)
        u.fortify_state = "fortified"
    run(w, 1.0)
    assert (b.max_hp - b.hp) == pytest.approx((a.max_hp - a.hp) * 1.4, rel=0.05)
    # the flamethrower's patches too
    fl = w.spawn_unit(RAIDERS, "flamethrower", T(10), T(40))
    t = w.spawn_unit(COALITION, "heavy", T(12), T(40))
    disarm(t)
    run(w, 1.0)
    patch = next(f for f in w.fires if f["kind"] == "patch")
    assert patch["duration"] == pytest.approx(data.FLAME_PATCH.duration * 1.5)
    assert fl.alive


def test_napalm_burns_a_rig_down():
    w = arena()
    keep_alive(w)
    rig = free_rig(w, COALITION)
    w.ignite_rig(rig, RAIDERS)
    run(w, data.RIG_FIRE.duration + 0.5)
    assert rig.alive and not rig.burning                       # 320 of 600 hp
    w2 = arena()
    keep_alive(w2)
    w2.complete_research(RAIDERS, "napalm")
    rig2 = free_rig(w2, COALITION)
    w2.ignite_rig(rig2, RAIDERS)
    assert rig2.burn_t == pytest.approx(data.RIG_FIRE.duration * 1.5)
    evs = collect(w2, data.RIG_FIRE.duration * 1.5 + 0.5)
    assert not rig2.alive
    d = [e for e in of(evs, "destroyed") if e["id"] == rig2.id]
    assert d and d[0]["by"] == RAIDERS


# ---------------------------------------------------------------------------
# D7: cruise missile launcher
# ---------------------------------------------------------------------------

def missile_base(fog=False):
    """Coalition (player 0) with a powered launcher, Raiders as player 1."""
    w = arena(fog=fog, faction="coalition")
    w.spawn_building(0, "power_plant", 2, 2)
    w.spawn_building(1, "power_plant", 58, 58)
    lau = w.spawn_building(0, "missile_launcher", 5, 2)
    w.players[0].oil = 10000.0
    w.update(SIM_DT)
    return w, lau


def load(w, lau):
    assert w.cmd_buy_missile(lau.id)
    lau.missile_progress = 0.999
    run(w, 1.0)
    assert lau.missile_state == "ready"


def test_buying_and_loading_a_missile():
    w, lau = missile_base()
    assert w.can_launch_missile(lau.id) == (False, "Buy a missile first")
    evs = []
    assert w.cmd_buy_missile(lau.id)
    evs += w.drain_events()
    assert w.players[0].oil == 6500.0 and of(evs, "missile_bought")[0]["cost"] == 3500
    assert lau.missile_state == "loading"
    assert w.can_buy_missile(lau.id) == (False, "Loading 0%")
    assert not w.cmd_buy_missile(lau.id)                   # one missile at a time
    run(w, 60.0)
    st = w.missile_state(lau.id)
    assert st["progress"] == pytest.approx(0.2, abs=0.01)
    assert st["left"] == pytest.approx(240.0, abs=2.0) and not st["halted"]
    assert w.ability_state(lau.id)["missile"]["loading"]
    # paused while disabled ...
    assert w.cmd_set_enabled(lau.id, False)
    run(w, 30.0)
    assert lau.missile_progress == pytest.approx(0.2, abs=0.01)
    assert w.missile_state(lau.id)["halted"]
    assert w.can_launch_missile(lau.id)[1] == "Disabled"
    w.cmd_set_enabled(lau.id, True)
    # ... and while the base is low on power
    w.spawn_building(0, "science_center", 10, 10)
    w.spawn_building(0, "science_center", 14, 10)
    run(w, 30.0)
    assert w.players[0].low_power
    # low power slows the loading to half speed instead of pausing it (0.2 + 30 s x 0.5 / 300 s)
    assert lau.missile_progress == pytest.approx(0.25, abs=0.01)
    for b in w.buildings_of(0):
        if b.role == "science_center":
            w.cmd_sell(b.id)
    evs = collect(w, 240.5)
    assert lau.missile_state == "ready" and of(evs, "missile_ready")
    assert w.can_launch_missile(lau.id) == (True, "")
    assert w.can_buy_missile(lau.id) == (False, "Missile ready")
    assert lau.status_text() == "Missile ready"


def test_missile_purchase_needs_oil_and_cancel_refunds():
    w, lau = missile_base()
    w.players[0].oil = 3499.0
    ok, reason = w.can_buy_missile(lau.id)
    assert not ok and reason == "Needs 3500 oil"
    assert not w.cmd_buy_missile(lau.id)
    assert of(w.drain_events(), "insufficient_oil")
    w.players[0].oil = 3500.0
    assert w.cmd_buy_missile(lau.id)
    run(w, 10.0)
    assert w.cmd_cancel_missile(lau.id) == 3500
    assert w.players[0].oil == 3500.0 and lau.missile_state == ""
    # selling refunds a bought missile in full, destruction only the unloaded part
    assert w.cmd_buy_missile(lau.id)
    oil = w.players[0].oil
    value = w.sell_value(lau.id)
    w.cmd_sell(lau.id)
    assert w.players[0].oil == pytest.approx(oil + value + 3500)
    w2, lau2 = missile_base()
    w2.cmd_buy_missile(lau2.id)
    lau2.missile_progress = 0.25
    oil = w2.players[0].oil
    w2.kill(lau2)
    assert w2.players[0].oil == pytest.approx(oil + 2625)


def test_launch_only_at_a_visible_point():
    w, lau = missile_base(fog=True)
    load(w, lau)
    scout = w.spawn_unit(0, "buggy", T(40), T(40))
    run(w, 0.5)
    assert w.can_target_missile(0, T(41), T(40))
    assert not w.can_target_missile(0, T(20), T(55))        # fogged
    assert not w.can_target_missile(0, -5.0, T(5))           # off the map
    assert not w.cmd_launch_missile(lau.id, T(20), T(55))
    ev = of(w.drain_events(), "cannot_build")
    assert ev and ev[0]["reason"] == "Target not visible"
    assert lau.missile_state == "ready"
    # explored but no longer seen does not count either
    w.kill(scout)
    run(w, 0.5)
    assert w.players[0].explored[40 * w.map.width + 41]
    assert not w.can_target_missile(0, T(41), T(40))
    # a recon reveal makes a spot visible
    w.spawn_building(0, "com_station", 8, 6)
    run(w, 0.2)
    com = next(b for b in w.buildings_of(0) if b.role == "com_station")
    assert w.cmd_recon(com.id, T(41), T(40))
    assert w.can_target_missile(0, T(41), T(40))
    assert w.cmd_launch_missile(lau.id, T(41), T(40))


def test_missile_flight_warning_and_blast():
    w, lau = missile_base()
    w.players[0].oil = 50000.0
    keep = w.spawn_building(1, "barracks", 50, 50)
    targets = {role: w.spawn_building(1, role, tx, 30) for role, tx in
               (("power_plant", 30), ("heliport", 38), ("repair_station", 46))}
    hq = w.spawn_building(1, "main_building", 30, 40)
    tank = w.spawn_unit(1, "heavy", T(40), T(46))
    tank.hold_fire = True        # (an idle tank would drive off to help the buildings hit before)
    for b in list(targets.values()) + [hq]:
        assert b.hp == b.max_hp
    shots = [(b, b.x, b.y) for b in targets.values()] + [(hq, hq.x, hq.y), (tank, tank.x,
                                                                             tank.y)]
    for b, x, y in shots:
        load(w, lau)
        w.drain_events()
        assert w.cmd_launch_missile(lau.id, x, y)
        evs = w.drain_events()
        launch = of(evs, "missile_launched")[0]
        assert launch["pid"] == 0 and (launch["tx"], launch["ty"]) == (x, y)
        warn = of(evs, "missile_warning")
        assert len(warn) == 1 and warn[0]["pid"] == 1 and warn[0]["by"] == 0
        m = w.missiles_in_flight(0)
        assert len(m) == 1 and m[0].kind == "missile" and lau.missile_state == ""
        evs = collect(w, 3.0, cond=lambda: not w.missiles_in_flight())
        assert not w.missiles_in_flight()
        assert launch["eta"] < 3.0                       # fast: a few seconds at most
        assert of(evs, "missile_impact")
    for role, b in targets.items():
        assert not b.alive, role                         # one hit each
    assert hq.alive and hq.hp == pytest.approx(hq.max_hp - 1300, abs=1)
    assert not tank.alive or tank.hp < 0.2 * tank.max_hp
    assert keep.alive


def test_missiles_cannot_be_intercepted():
    w, lau = missile_base()
    keep_alive(w)
    w.complete_research(1, "trophy_system")
    guard = w.spawn_unit(1, "heavy", T(30), T(30))
    guard.fortify_state = "fortified"
    pp = w.spawn_building(1, "power_plant", 31, 30)
    load(w, lau)
    w.cmd_launch_missile(lau.id, pp.x, pp.y)
    evs = collect(w, 3.0)
    assert not of(evs, "intercept") and not pp.alive


# ---------------------------------------------------------------------------
# save games
# ---------------------------------------------------------------------------

def test_fire_and_missile_state_survive_a_save():
    w, lau = missile_base()
    keep_alive(w)
    rig = free_rig(w, 1)
    w.ignite_rig(rig, 0)
    w.add_fire(1, T(20), T(20), data.BARREL_FIRE)
    hv = w.spawn_unit(0, "heavy", T(20), T(20))
    w.cmd_buy_missile(lau.id)
    run(w, 1.0)
    lau2 = w.spawn_building(0, "missile_launcher", 5, 6)
    load(w, lau2)
    w.cmd_launch_missile(lau2.id, T(40), T(40))
    w.update(SIM_DT)
    assert hv.in_fire(w)
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert w2.fires == w.fires and w2.next_fire_id == w.next_fire_id
    assert w2.pf.fire_tiles == w.pf.fire_tiles and bytes(w2.pf.fire) == bytes(w.pf.fire)
    r2 = w2.get(rig.id)
    assert r2.burning and r2.burn_t == rig.burn_t and r2.burn_by == 0
    l2 = w2.get(lau.id)
    assert l2.missile_state == "loading" and l2.missile_progress == lau.missile_progress
    assert l2.missile_paid == 3500
    assert len(w2.missiles_in_flight(0)) == 1
    assert w2.get(hv.id).fire_t == hv.fire_t
    # both continue alike (the arena's flattened terrain is not saved, so
    # only what does not depend on the terrain is compared)
    for _ in range(90):
        w.update(SIM_DT)
        w2.update(SIM_DT)
    assert w2.fires == w.fires and w2.get(rig.id).hp == pytest.approx(rig.hp)
    assert w2.get(lau.id).missile_progress == pytest.approx(lau.missile_progress)


def test_old_saves_without_the_new_fields_load():
    w, lau = missile_base()
    keep_alive(w)
    sn = w.spawn_unit(1, "sniper", T(30), T(30))          # a Raiders sniper (legacy)
    d = json.loads(json.dumps(w.to_dict()))
    d.pop("fires")
    d.pop("next_fire_id")
    for e in d["entities"]:
        for k in ("fire_t", "burn_t", "burn_by", "missile_state", "missile_progress",
                  "missile_paid"):
            e.pop(k, None)
    w2 = World.from_dict(d)
    assert w2.fires == [] and w2.next_fire_id == 1 and w2.pf.fire_tiles == 0
    l2 = w2.get(lau.id)
    assert l2.missile_state == "" and l2.missile_paid == 0.0 and not l2.burning
    assert w2.get(sn.id).role == "sniper"
    run(w2, 2.0)
    assert w2.cmd_buy_missile(lau.id)


def test_fire_events_carry_their_fields():
    w = arena()
    keep_alive(w)
    rig = free_rig(w, COALITION)
    w.add_fire(RAIDERS, T(10), T(10), data.BARREL_FIRE)
    w.ignite_rig(rig, RAIDERS)
    evs = w.drain_events()
    ig = of(evs, "ignite")
    assert {e["kind"] for e in ig} == {"barrel", "rig"}
    for e in ig:
        assert set(e) >= {"pid", "id", "x", "y", "radius", "duration", "kind"}
    rb = of(evs, "rig_burning")[0]
    assert set(rb) >= {"pid", "id", "x", "y", "by", "duration"}
    assert FIRE_EVERY * SIM_DT < 0.3
