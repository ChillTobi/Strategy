"""Old-world landmarks in the simulation (ARCHITECTURE.md section 45): garrison
sites with holder bonuses, radiation, uranium loads and crates, the rail
boost, save / load and the AI (landmarks, uranium, radiation avoidance)."""
import json
import math

import pytest

from wasteland import data
from wasteland.ai import AIController, COUNTERS
from wasteland.mapgen import BRIDGE, DIRT, OIL, RUIN, WATER, Bridge, Landmark
from wasteland.settings import SIM_DT, TILE
from wasteland.world import RADIATION_BUILD_REASON, URANIUM_CRATE_BUILD_REASON, World

AIController.strict = True

#: core top-left of each landmark in the arena (small map, 64 x 64)
SPOTS = {"nuclear": (30, 30), "military": (8, 8), "hospital": (8, 44), "station": (46, 8),
         "airport": (46, 44)}
RAIL_ROW = 20
NUC_R = 5.0                     # radiation radius (tiles) of the arena plant


def T(n):
    return (n + 0.5) * TILE


def lm_arena(fog=False):
    """A flat 64 x 64 dirt map with one landmark of every kind (the map's
    Landmark objects, sites made by the world like on a generator 4 map) and
    a railway along row ``RAIL_ROW``."""
    w = World(11, "small", fog_of_war=fog, _empty=True, generator=1)
    m = w.map
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    m.landmarks = []
    for lid, kind in enumerate(data.LANDMARK_KINDS):
        tx, ty = SPOTS[kind]
        fw, fh = data.LANDMARK_FOOTPRINT[kind]
        for y in range(ty, ty + fh):
            for x in range(tx, tx + fw):
                m.tiles[y * W + x] = RUIN
        spots = {"uranium": (tx + fw + 1, ty + 1)} if kind == "nuclear" else {}
        m.landmarks.append(Landmark(lid, kind, tx - 1, ty - 1, fw + 2, fh + 2, (tx, ty, fw, fh),
                                    spots=spots, radius=NUC_R if kind == "nuclear" else 0.0,
                                    uranium=data.URANIUM_PER_SITE if kind == "nuclear" else 0))
    for x in range(W):
        m.rail[RAIL_ROW * W + x] = 1
    w.refresh_terrain()
    w.sites = []
    w._make_landmark_sites()
    w._index_landmarks()
    # far-away towers keep both sides in the game
    w.spawn_building(0, "light_tower", 1, 62)
    w.spawn_building(1, "light_tower", 62, 1)
    w.update(SIM_DT)
    w.drain_events()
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


def site(w, kind):
    return next(st for st in w.sites if st.get("landmark") is not None and st["kind"] == kind)


def centre(st):
    return (st["tx"] + st["w"] / 2.0) * TILE, (st["ty"] + st["h"] / 2.0) * TILE


def take(w, pid, kind, n=1, role="soldier"):
    """``n`` infantry of ``pid`` occupy the landmark ``kind``; returns its building."""
    st = site(w, kind)
    for _ in range(n):
        x, y = w.site_spot(st, w.spawn_unit(pid, role, 0.0, 0.0)) or (0, 0)
        u = w.spawn_unit(pid, role, x, y)
        assert w.enter_site(u, st)
    for e in [e for e in w.entities.values() if e.kind == "unit" and e.x == 0.0 == e.y]:
        w.entities.pop(e.id)
    w._buckets_dirty = True
    return w.get(st["bid"])


def base(w, pid=0, hq=(4, 28), plant=(12, 36)):
    hqb = w.spawn_building(pid, "main_building", *hq)
    pp = w.spawn_building(pid, "power_plant", *plant)
    return hqb, pp


# ---------------------------------------------------------------------------
# sites, data
# ---------------------------------------------------------------------------
def test_landmark_roles_and_names():
    for kind in data.LANDMARK_KINDS:
        for f in data.FACTION_IDS:
            d = data.building_def(f, "garrison_" + kind)
            assert d.footprint == data.LANDMARK_FOOTPRINT[kind]
            assert d.cost == 0 and not d.sellable and not d.counts_for_victory
            assert not d.buildable and d.garrison > 0 and d.description
        names = {data.building_def(f, "garrison_" + kind).name for f in data.FACTION_IDS}
        assert len(names) == 1
    assert data.building_def("coalition", "garrison_military").weapons == ("base_mg",)
    assert data.building_def("coalition", "garrison_military").garrison == 12
    assert data.building_def("raiders", "garrison_station").garrison == 10
    assert data.building_def("coalition", "garrison_airport").rearms_aircraft
    bm, tm = data.WEAPONS["base_mg"], data.WEAPONS["tower_mg"]
    assert not bm.turret and (bm.damage, bm.range, bm.cooldown) == (tm.damage, tm.range,
                                                                   tm.cooldown)
    assert "radiation" in data.unit_def("raiders", "sand_mutant").immune_warheads
    assert data.unit_def("raiders", "flamethrower").immune_warheads == ("flame",)


def test_generator_3_worlds_get_one_site_per_landmark():
    w = World(5, "medium", generator=4)
    lms = w.map.landmarks
    assert lms
    sites = w.landmark_sites()
    assert len(sites) == len(lms)
    for lm, st in zip(lms, sites):
        assert st["landmark"] == lm.id and st["kind"] == lm.kind
        assert (st["tx"], st["ty"], st["w"], st["h"]) == tuple(lm.site)
        assert st["bid"] is None
        assert st.get("uranium") == (data.URANIUM_PER_SITE if lm.kind == "nuclear" else None)
        assert st.get("loot") == (data.MILITARY_LOOT if lm.kind == "military" else None)
    nuc = [lm for lm in lms if lm.kind == "nuclear"]
    assert len(w.radiation_zones()) == len(nuc)
    assert w.pf.base_tiles > 0


def test_ruin_sites_keep_their_random_stream(monkeypatch):
    with_lm = World(5, "medium", generator=4)
    monkeypatch.setattr(World, "_make_landmark_sites", lambda self: None)
    without = World(5, "medium", generator=4)
    ruins = [s for s in with_lm.sites if s.get("landmark") is None]
    assert ruins == without.sites
    assert with_lm.sites[:len(ruins)] == ruins           # appended after the ruins


@pytest.mark.parametrize("gen", [1, 2])
def test_generator_1_and_2_have_no_landmarks(gen):
    w = World(7, "small", generator=gen)
    assert w.landmark_sites() == [] and w.radiation_zones() == []
    assert w.pf.base_tiles == 0 and w._lm_sites == [] and w.uranium_drops == []
    d = w.to_dict()
    assert all("landmark" not in s for s in d["sites"])
    run(w, 1.0)


# ---------------------------------------------------------------------------
# capture and bonuses
# ---------------------------------------------------------------------------
def test_capture_military_base_loot_once_evacuate_and_recapture():
    w = lm_arena()
    oil0 = w.players[0].oil
    st = site(w, "military")
    b = take(w, 0, "military")
    evs = w.drain_events()
    taken = [e for e in evs if e["type"] == "garrison_taken"]
    assert taken and taken[0]["landmark"] == "military" and taken[0]["role"] == "garrison_military"
    loot = [e for e in evs if e["type"] == "loot_cache"]
    assert len(loot) == 1 and loot[0]["oil"] == data.MILITARY_LOOT and loot[0]["pid"] == 0
    assert w.players[0].oil == pytest.approx(oil0 + data.MILITARY_LOOT)
    assert w.players[0].stats["loot_oil"] == data.MILITARY_LOOT
    assert w.players[0].stats["landmarks_taken"] == 1
    assert st["loot"] == 0 and b.role == "garrison_military" and b.max_hp >= 2700
    assert w.landmark_info(b.id)["holder"] == 0 == w.landmark_info(st["id"])["holder"]
    assert w.ability_state(b.id)["landmark"]["kind"] == "military"
    assert w.cmd_evacuate(b.id) == 1
    assert st["bid"] is None and w.get(b.id) is None
    oil1 = w.players[1].oil
    take(w, 1, "military")
    assert not [e for e in w.drain_events() if e["type"] == "loot_cache"]
    assert w.players[1].oil == oil1


def test_the_military_base_fires_its_own_gun():
    w = lm_arena()
    b = take(w, 0, "military")
    x, y = centre(site(w, "military"))
    enemy = w.spawn_unit(1, "heavy", x + 5 * TILE, y)
    evs = collect(w, 3.0)
    shots = [e for e in evs if e["type"] == "shot" and e.get("weapon") == "base_mg"]
    assert shots and enemy.hp < enemy.max_hp and b.target_id == enemy.id


def test_hospital_heals_own_infantry_nearby_and_inside_only():
    w = lm_arena()
    b = take(w, 0, "hospital")
    inside = b.passengers[0]
    inside.hp = 20.0
    x, y = centre(site(w, "hospital"))
    own = w.spawn_unit(0, "soldier", x, y + 3 * TILE)
    far = w.spawn_unit(0, "soldier", x + 16 * TILE, y)
    foe = w.spawn_unit(1, "soldier", x - 7 * TILE, y)    # (out of the garrison's range)
    car = w.spawn_unit(0, "buggy", x + 3 * TILE, y + 3 * TILE)
    for u in (own, far, foe, car):
        u.hp = 20.0
    evs = collect(w, 2.0)
    assert own.hp == pytest.approx(20.0 + data.HOSPITAL_HEAL * 2.0, abs=0.6)
    assert inside.hp == pytest.approx(20.0 + data.HOSPITAL_HEAL_INSIDE * 2.0, abs=1.0)
    assert far.hp == 20.0 and foe.hp == 20.0 and car.hp == 20.0
    heal = [e for e in evs if e["type"] == "hospital_heal"]
    assert heal and own.id in heal[0]["targets"] and heal[0]["pid"] == 0


def test_airport_rearms_and_repairs_own_helicopters_until_left():
    w = lm_arena()
    b = take(w, 0, "airport")
    assert w.rearm_pad_usable(b, 0) and not w.rearm_pad_usable(b, 1)
    x, y = centre(site(w, "airport"))
    h = w.spawn_unit(0, "light_heli", x - 6 * TILE, y - 6 * TILE)
    h.hp = h.max_hp * 0.5
    h.ammo = 0
    assert w.cmd_land([h.id], b.id)
    evs = collect(w, 40.0, lambda: h.hp >= h.max_hp)
    assert h.dock_id == b.id and h.ammo == h.ammo_max
    assert h.hp == h.max_hp
    assert any(e["type"] == "repair_finished" and e.get("airport") for e in evs)
    assert w.cmd_evacuate(b.id) == 1
    assert not w.rearm_pad_usable(w.get(b.id), 0)


def test_airport_repair_keeps_a_rearming_helicopter_on_the_pad():
    w = lm_arena()
    b = take(w, 0, "airport")
    x, y = centre(site(w, "airport"))
    h = w.spawn_unit(0, "light_heli", x - 4 * TILE, y)
    h.hp = h.max_hp * 0.6
    h.ammo = 0
    w.auto_rearm(h)
    collect(w, 60.0, lambda: h.dock_id is None and h.hp >= h.max_hp)
    assert h.hp == h.max_hp and h.ammo == h.ammo_max


def test_station_holder_drives_faster_on_rails():
    w = lm_arena()
    x0 = T(10)
    y = T(RAIL_ROW)
    assert w.speed_mult_at(x0, y, 0) == w.speed_mult_at(x0, y, 1) == pytest.approx(1.2)
    take(w, 0, "station")
    run(w, SIM_DT)                  # (the boost is updated once per tick)
    assert w.rail_boost(0) and not w.rail_boost(1)
    assert w.speed_mult_at(x0, y, 0) == pytest.approx(1.2 * data.RAIL_HOLDER_MULT)
    assert w.speed_mult_at(x0, y, 1) == pytest.approx(1.2)
    assert w.speed_mult_at(x0, T(RAIL_ROW + 2), 0) == pytest.approx(1.0)
    own = w.spawn_unit(0, "buggy", x0, y)
    foe = w.spawn_unit(1, "buggy", x0 + 5 * TILE, y)      # (ahead: no collision)
    for u in (own, foe):
        u.angle = 0.0
        u.hold_fire = True
        # (short of the arena's oil field on the railway at x 39..42: ground units
        # drive round oil fields since section 37)
        w.cmd_move([u.id], T(36), y)
    run(w, 2.0)
    ratio = (own.x - x0) / (foe.x - x0 - 5 * TILE) * foe.defn.speed / own.defn.speed
    assert ratio == pytest.approx(data.RAIL_HOLDER_MULT, rel=0.03)


# ---------------------------------------------------------------------------
# radiation
# ---------------------------------------------------------------------------
def test_radiation_queries_and_zone():
    w = lm_arena()
    z = w.radiation_zones()
    assert len(z) == 1
    cx, cy = centre(site(w, "nuclear"))
    assert (z[0]["x"], z[0]["y"]) == (cx, cy)
    assert z[0]["radius"] == NUC_R * TILE and z[0]["core"] == NUC_R * TILE * data.RAD_CORE
    assert w.radiation_at(cx, cy) == 1.0
    assert 0.0 < w.radiation_at(cx + 4 * TILE, cy) < 1.0
    assert w.radiation_at(cx + 6 * TILE, cy) == 0.0
    assert w.landmark_info(site(w, "nuclear")["id"])["radius_px"] == NUC_R * TILE


def test_radiation_hurts_ground_units_not_aircraft_mutants_or_the_garrison():
    w = lm_arena()
    take(w, 0, "nuclear")
    gar = site(w, "nuclear")
    passenger = w.get(gar["bid"]).passengers[0]
    passenger.weapons = []                  # (it would shoot the enemy units)
    cx, cy = centre(gar)
    own = w.spawn_unit(0, "soldier", cx + 2 * TILE, cy)
    foe = w.spawn_unit(1, "soldier", cx - 2 * TILE, cy)
    dozer = w.spawn_unit(0, "bulldozer", cx, cy + 2.2 * TILE)
    heli = w.spawn_unit(0, "light_heli", cx, cy)
    mutant = w.spawn_unit(1, "sand_mutant", cx, cy - 2 * TILE)
    for u in (own, foe, dozer, mutant, heli):
        u.order = "guard"          # not idle: they stay in the zone
        u.hold_fire = True         # (no fight between them)
    evs = collect(w, 1.0)
    assert own.hp < own.max_hp and foe.hp < foe.max_hp and dozer.hp < dozer.max_hp
    assert own.max_hp - own.hp == pytest.approx(data.RAD_DPS["infantry"], rel=0.35)
    assert heli.hp == heli.max_hp and mutant.hp == mutant.max_hp
    assert passenger.hp == passenger.max_hp
    assert w.in_radiation(own) and not w.in_radiation(heli)
    warn = [e for e in evs if e["type"] == "radiation"]
    assert {e["pid"] for e in warn} == {0, 1}
    # throttled: no second warning soon after
    assert not [e for e in collect(w, 2.0) if e["type"] == "radiation"]


def test_idle_units_step_out_of_the_radiation():
    w = lm_arena()
    cx, cy = centre(site(w, "nuclear"))
    u = w.spawn_unit(0, "soldier", cx + 2 * TILE, cy + TILE)
    run(w, 8.0)
    assert w.radiation_at(u.x, u.y) == 0.0
    assert u.alive and u.hp > 0.5 * u.max_hp


def test_nothing_can_be_built_in_the_zone():
    w = lm_arena()
    base(w)
    st = site(w, "nuclear")
    assert w.placement_problem(0, "power_plant", st["tx"] + 4, st["ty"]) == RADIATION_BUILD_REASON
    assert w.placement_problem(0, "power_plant", st["tx"] + 8, st["ty"]) != RADIATION_BUILD_REASON
    dz = w.spawn_unit(0, "bulldozer", T(st["tx"] + 9), T(st["ty"] + 4))
    assert not w.cmd_build(dz.id, "light_tower", st["tx"] + 4, st["ty"] + 1)
    assert any(e.get("reason") == RADIATION_BUILD_REASON for e in w.drain_events())


def test_paths_detour_around_the_zone_and_fires_do_not_erase_it():
    w = lm_arena()
    pf = w.pf
    st = site(w, "nuclear")
    cx, cy = centre(st)
    y = cy
    path = pf.find_path(T(18), y, T(44), y)

    def closest(pts):
        out = 1e9
        prev = (T(18), y)
        for p in pts:
            for k in range(21):
                x = prev[0] + (p[0] - prev[0]) * k / 20.0
                yy = prev[1] + (p[1] - prev[1]) * k / 20.0
                out = min(out, math.hypot(x - cx, yy - cy))
            prev = p
        return out

    assert closest(path) >= (NUC_R - 1.2) * TILE
    i = pf.index(int(cx // TILE) + 2, int(cy // TILE) + 3)
    assert pf.base[i] > 0
    tx, ty = int(cx // TILE) + 2, int(cy // TILE) + 3
    pf.add_fire(tx, ty, 1)
    assert pf.extra[i] == pytest.approx(pf.base[i] + pf.fire_cost)
    pf.add_fire(tx, ty, -1)
    assert pf.extra[i] == pf.base[i] > 0
    pf.add_fire(tx, ty, 1)
    pf.clear_fire()
    assert pf.extra[i] == pf.base[i]
    pf.clear_static_cost()
    assert closest(pf.find_path(T(18), y, T(44), y)) < (NUC_R - 1.5) * TILE


# ---------------------------------------------------------------------------
# uranium
# ---------------------------------------------------------------------------
def test_uranium_load_deliver_and_stack():
    w = lm_arena()
    hq, pp = base(w)
    run(w, SIM_DT)
    st = site(w, "nuclear")
    cx, cy = centre(st)
    dz = w.spawn_unit(0, "bulldozer", cx + 4 * TILE, cy + 3 * TILE)
    assert w.cmd_take_uranium([dz.id], st["id"]) == 1
    assert dz.order == "take_uranium" and dz.status_text() == "Driving to the uranium"
    evs = collect(w, 30.0, lambda: dz.uranium_t > 0.0)
    assert [e for e in evs if e["type"] == "uranium_loading"]
    t0 = w.time
    assert dz.status_text().startswith("Loading uranium")
    assert w.ability_state(dz.id)["uranium"]["loading"] is not None
    evs = collect(w, 12.0, lambda: dz.uranium == 1)
    assert dz.uranium == 1 and st["uranium"] == data.URANIUM_PER_SITE - 1
    assert w.time - t0 == pytest.approx(data.URANIUM_LOAD_TIME - SIM_DT, abs=2 * SIM_DT)
    loaded = [e for e in evs if e["type"] == "uranium_loaded"]
    assert loaded and loaded[0]["left"] == data.URANIUM_PER_SITE - 1
    assert dz.order == "deliver_uranium" and dz.uranium_bid in (hq.id, pp.id)
    assert w.ability_state(dz.id)["uranium"]["carrying"]
    evs = collect(w, 60.0, lambda: dz.uranium == 0)
    dl = [e for e in evs if e["type"] == "uranium_delivered"]
    assert dl and dl[0]["energy"] == data.URANIUM_ENERGY and dl[0]["total"] == 200
    p = w.players[0]
    assert p.energy_bonus == 200 and p.uranium_loads == 1 and p.stats["uranium_delivered"] == 1
    run(w, SIM_DT)
    assert p.power_produced == 40 + 100 + 200
    # a second load stacks
    assert w.cmd_take_uranium([dz.id], st["id"]) == 1
    collect(w, 120.0, lambda: p.uranium_loads == 2)
    assert p.energy_bonus == 400 and st["uranium"] == data.URANIUM_PER_SITE - 2
    # the bonus is permanent: it stays without any power plant
    w.kill(pp)
    run(w, SIM_DT)
    assert p.power_produced == 40 + 400
    p.defeated = True
    run(w, SIM_DT)
    assert p.power_produced == 40


def test_uranium_refusals():
    w = lm_arena()
    base(w)
    st = site(w, "nuclear")
    cx, cy = centre(st)
    dz = w.spawn_unit(0, "bulldozer", cx + 5 * TILE, cy)
    sol = w.spawn_unit(0, "soldier", cx + 5 * TILE, cy + TILE)
    assert w.can_take_uranium(sol, st["id"])[0] is False
    assert w.can_take_uranium(dz, site(w, "military")["id"]) == (False, "No uranium here")
    assert w.can_take_uranium(dz, st["id"]) == (True, "")
    w.apply_tanker(dz, True)
    assert w.can_take_uranium(dz, st["id"]) == (False, "Switch to build mode first")
    assert w.cmd_take_uranium([dz.id], st["id"]) == 0
    assert any(e["type"] == "cannot_build" for e in w.drain_events())
    w.apply_tanker(dz, False)
    dz.uranium = 1
    assert w.can_take_uranium(dz, st["id"]) == (False, "Already carrying uranium")
    assert w.can_set_tanker(dz.id, True) == (False, "Deliver the uranium first")
    dz.uranium = 0
    # own-held is fine, enemy-held is refused
    take(w, 0, "nuclear")
    assert w.can_take_uranium(dz, st["id"])[0]
    w.cmd_evacuate(st["bid"])
    take(w, 1, "nuclear")
    assert w.can_take_uranium(dz, st["id"]) == (False, "The enemy holds it - destroy it first")
    w.cmd_evacuate(st["bid"])
    st["uranium"] = 0
    assert w.can_take_uranium(dz, st["id"]) == (False, "No uranium left")
    st["uranium"] = 1
    other = w.spawn_unit(0, "bulldozer", cx + 5 * TILE, cy + 2 * TILE)
    assert w.cmd_take_uranium([dz.id], st["id"]) == 1
    assert w.can_take_uranium(other, st["id"]) == (False, "No uranium left")


def test_only_the_nearest_dozer_goes_the_others_follow():
    w = lm_arena()
    base(w)
    st = site(w, "nuclear")
    cx, cy = centre(st)
    near = w.spawn_unit(0, "bulldozer", cx + 6 * TILE, cy)
    far = w.spawn_unit(0, "bulldozer", cx + 12 * TILE, cy)
    assert w.cmd_take_uranium([far.id, near.id], st["id"]) == 1
    assert near.order == "take_uranium" and far.order == "move"


def test_the_others_wait_next_to_the_zone_not_in_its_core():
    w = lm_arena()
    base(w)
    st = site(w, "nuclear")
    cx, cy = centre(st)
    ds = [w.spawn_unit(0, "bulldozer", T(14 + i), T(30)) for i in range(3)]
    w.cmd_smart([d.id for d in ds], cx, cy)
    loader = next(d for d in ds if d.order == "take_uranium")
    others = [d for d in ds if d is not loader]
    assert len(others) == 2 and all(d.order == "move" for d in others)
    worst = 0.0
    for _ in range(int(25.0 / SIM_DT)):
        w.update(SIM_DT)
        worst = max([worst] + [w.radiation_at(d.x, d.y, False) for d in others])
    assert worst < 0.25
    assert all(d.hp == d.max_hp for d in others)


def test_enemy_orders_do_not_reserve_the_uranium():
    """The reservation of a crate / the plant's stock counts only the own
    dozers: an enemy merely ordered there from across the map (perhaps
    under the fog) neither blocks a dozer nor reveals its intent.  The
    first to finish loading wins, the other is refused then."""
    w = lm_arena()
    a = w.spawn_unit(0, "bulldozer", T(20), T(50))
    a.uranium = 1
    w.kill(a)
    c = w.uranium_drops[0]
    far = w.spawn_unit(1, "bulldozer", T(60), T(2))
    assert w.cmd_take_uranium([far.id], drop_id=c["id"]) == 1
    near = w.spawn_unit(0, "bulldozer", T(21), T(50))
    assert w.can_take_uranium(near, drop=c["id"]) == (True, "")
    w.cmd_smart([near.id], c["x"], c["y"])
    assert near.order == "take_uranium" and near.uranium_drop == c["id"]
    w.drain_events()
    evs = collect(w, 10.0, lambda: near.uranium == 1)
    assert near.uranium == 1 and not w.uranium_drops
    run(w, SIM_DT)
    assert far.uranium == 0 and far.order != "take_uranium"
    # the plant: 3 enemy orders do not empty it for everyone else
    st = site(w, "nuclear")
    cx, cy = centre(st)
    enemies = [w.spawn_unit(1, "bulldozer", T(60), T(4 + 2 * i)) for i in range(3)]
    for e in enemies:
        assert w.cmd_take_uranium([e.id], st["id"]) == 1
    own = w.spawn_unit(0, "bulldozer", cx + 5 * TILE, cy)
    assert w.can_take_uranium(own, st["id"]) == (True, "")
    # (a finished load with nothing left gives nothing)
    st["uranium"] = 0
    own.order, own.uranium_site, own.uranium_drop = "take_uranium", st["id"], None
    w.load_uranium(own)
    assert own.uranium == 0 and st["uranium"] == 0


def test_a_loaded_dozer_is_slower():
    w = lm_arena()
    a = w.spawn_unit(0, "bulldozer", T(10), T(40))
    b = w.spawn_unit(0, "bulldozer", T(10), T(42))
    b.uranium = 1
    for u in (a, b):
        u.angle = 0.0
    w.cmd_move([a.id], T(40), T(40))
    w.cmd_move([b.id], T(40), T(42))
    run(w, 3.0)
    assert (b.x - T(10)) / (a.x - T(10)) == pytest.approx(data.URANIUM_SPEED_MULT, rel=0.05)
    assert b.status_text() != "Idle - carrying uranium"
    run(w, 30.0)
    assert b.status_text() == "Idle - carrying uranium"


def test_a_lost_carrier_drops_a_crate_another_dozer_picks_up():
    w = lm_arena()
    hq, pp = base(w)
    a = w.spawn_unit(0, "bulldozer", T(20), T(40))
    a.uranium = 1
    w.kill(a)
    evs = w.drain_events()
    drop = [e for e in evs if e["type"] == "uranium_dropped"]
    assert drop and len(w.uranium_drops) == 1
    c = w.uranium_drops[0]
    assert (c["x"], c["y"]) == (T(20), T(40)) and drop[0]["drop"] == c["id"]
    assert w.uranium_at(c["x"] + 5, c["y"], 0) is c
    # the crate radiates (half strength, small radius)
    assert 0.0 < w.radiation_at(c["x"], c["y"]) <= 0.5
    sol = w.spawn_unit(1, "soldier", c["x"] + 24, c["y"])
    sol.order = "guard"
    run(w, 1.0)
    assert sol.hp < sol.max_hp
    sol.x = T(50)                   # (out of the way of the click below)
    w._buckets_dirty = True
    # any bulldozer picks it up (enemy too), in URANIUM_PICKUP_TIME s
    b = w.spawn_unit(0, "bulldozer", T(26), T(40))
    assert w.smart_action([b.id], c["x"], c["y"]) == "collect"
    w.cmd_smart([b.id], c["x"], c["y"])
    assert b.order == "take_uranium" and b.uranium_drop == c["id"]
    evs = collect(w, 20.0, lambda: b.uranium == 1)
    assert b.uranium == 1 and not w.uranium_drops
    t_load = [e for e in evs if e["type"] == "uranium_loading"]
    assert t_load


def test_nothing_is_built_over_a_uranium_crate():
    w = lm_arena(fog=True)
    base(w)
    a = w.spawn_unit(0, "bulldozer", T(20) + 5, T(50) + 5)
    a.uranium = 1
    w.kill(a)
    c = w.uranium_drops[0]
    dz = w.spawn_unit(0, "bulldozer", T(24), T(50))
    run(w, 1.0)
    assert w.tile_visible(0, 20, 50)
    assert w.placement_problem(0, "vehicle_factory", 19, 49) == URANIUM_CRATE_BUILD_REASON
    assert w.placement_problem(0, "vehicle_factory", 21, 51) == URANIUM_CRATE_BUILD_REASON
    assert w.placement_problem(0, "vehicle_factory", 22, 49) == ""
    # (a human enemy who does not see it now is not told why)
    p1 = w.players[1]
    p1.is_ai = False
    p1.explored[:] = b"\x01" * len(p1.explored)
    assert not w.tile_visible(1, 20, 50)
    assert w.placement_problem(1, "vehicle_factory", 19, 49) == "Cannot build here"
    assert w.cmd_take_uranium([dz.id], drop_id=c["id"]) == 1
    collect(w, 10.0, lambda: dz.uranium == 1)
    assert dz.uranium == 1 and not w.uranium_drops
    assert w.placement_problem(0, "vehicle_factory", 19, 49) == ""


def test_a_carrier_over_water_loses_the_load_and_crates_sink_with_bridges():
    w = lm_arena()
    m = w.map
    m.tiles[40 * m.width + 20] = WATER
    w.refresh_terrain()
    a = w.spawn_unit(0, "bulldozer", T(20), T(40))
    a.uranium = 1
    w.kill(a)
    evs = w.drain_events()
    assert [e for e in evs if e["type"] == "uranium_lost"] and not w.uranium_drops


def bridge_arena():
    w = World(11, "small", fog_of_war=False, _empty=True, generator=1)
    m = w.map
    W = m.width
    for i, t in enumerate(m.tiles):
        m.tiles[i] = DIRT if t != OIL else OIL
    river, rows = (22, 23, 24, 25), (29, 30, 31)
    for y in range(m.height):
        for x in river:
            m.tiles[y * W + x] = WATER
    tiles = [(x, y) for x in river for y in rows]
    for x, y in tiles:
        m.tiles[y * W + x] = BRIDGE
    m.bridges = [Bridge(0, tiles, True, 2, ((21, 29), (26, 29)), "river")]
    m.index_bridges()
    w.reset_bridges()
    w.update(SIM_DT)
    w.drain_events()
    return w


def test_crates_on_a_bridge_deck_sink_with_it():
    w = bridge_arena()
    a = w.spawn_unit(0, "bulldozer", T(23), T(30))
    a.uranium = 1
    w.kill(a)
    assert len(w.uranium_drops) == 1
    w.drain_events()
    b = w.bridges[0]
    b["hp"] = 0.0
    w._collapse_bridge(b)
    assert not w.uranium_drops
    assert any(e["type"] == "uranium_lost" for e in w.drain_events())


def test_smart_right_click_takes_and_delivers():
    w = lm_arena()
    hq, pp = base(w)
    run(w, SIM_DT)
    st = site(w, "nuclear")
    cx, cy = centre(st)
    dz = w.spawn_unit(0, "bulldozer", cx + 5 * TILE, cy)
    inf = w.spawn_unit(0, "soldier", cx + 5 * TILE, cy + TILE)
    assert w.smart_action([dz.id], cx, cy) == "collect"
    assert w.smart_action([inf.id], cx, cy) == "pickup"          # garrison
    w.cmd_smart([dz.id, inf.id], cx, cy)
    assert dz.order == "take_uranium" and dz.uranium_site == st["id"]
    assert inf.order == "garrison"
    # an own held plant: the bulldozer still loads there
    w.cmd_stop([dz.id])
    take(w, 0, "nuclear")
    b = w.get(st["bid"])
    assert w.smart_action([dz.id], b.x, b.y) == "collect"
    # a carrier on an own power plant / main building delivers
    dz.uranium = 1
    w.cmd_stop([dz.id])
    assert w.smart_action([dz.id], pp.x, pp.y) == "unload"
    w.cmd_smart([dz.id], pp.x, pp.y)
    assert dz.order == "deliver_uranium" and dz.uranium_bid == pp.id
    assert w.cmd_deliver_uranium([inf.id]) == 0
    # a carrier hiding in its main building delivers at once
    dz.clear_orders(w)
    dz.x, dz.y = hq.x, hq.y + 2 * TILE
    st_hq = w.site_of_building(hq.id)
    assert w.enter_site(dz, st_hq)
    assert dz.uranium == 0 and w.players[0].energy_bonus == 200


def test_delivery_retargets_and_gives_up_without_a_building():
    w = lm_arena()
    hq, pp = base(w)
    dz = w.spawn_unit(0, "bulldozer", T(30), T(50))
    dz.uranium = 1
    assert w.cmd_deliver_uranium([dz.id], pp.id) == 1
    w.kill(pp)
    run(w, 0.5)
    assert dz.order == "deliver_uranium" and dz.uranium_bid == hq.id
    w.kill(hq)
    evs = collect(w, 0.5)
    assert dz.order == "idle" and dz.uranium == 1
    assert any(e.get("reason") == "Needs a main building or power plant" for e in evs)


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def gen3_world():
    w = World(5, "medium", fog_of_war=False, generator=4)
    return w


def test_landmark_state_round_trips_through_save_and_load():
    w = gen3_world()
    nuc = site(w, "nuclear")
    mil = site(w, "military")
    nuc["uranium"] = 2
    take(w, 0, "military")
    cx, cy = centre(nuc)
    dz = w.spawn_unit(0, "bulldozer", cx, cy + 4 * TILE)
    dz.x, dz.y = w.site_spot(nuc, dz)
    w.cmd_take_uranium([dz.id], nuc["id"])
    run(w, 3.0)
    car = w.spawn_unit(0, "bulldozer", cx + 12 * TILE, cy + 12 * TILE)
    car.uranium = 1
    w.kill(car)
    w.players[0].energy_bonus = 200
    w.players[0].uranium_loads = 1
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert [s for s in w2.sites] == [s for s in w.sites]
    assert site(w2, "nuclear")["uranium"] == 2 and site(w2, "military")["loot"] == 0
    assert w2.uranium_drops == w.uranium_drops and w2.next_drop_id == w.next_drop_id
    u2 = w2.get(dz.id)
    for k in ("uranium", "uranium_site", "uranium_drop", "uranium_t", "uranium_bid", "order"):
        assert getattr(u2, k) == getattr(dz, k), k
    assert w2.players[0].energy_bonus == 200 and w2.players[0].uranium_loads == 1
    assert w2.radiation_zones() == w.radiation_zones() and w2.pf.base == w.pf.base
    assert mil["bid"] is not None and w2.get(mil["bid"]).role == "garrison_military"
    # and both run on identically
    run(w, 6.0)
    run(w2, 6.0)
    a = json.dumps(w.to_dict(), sort_keys=True)
    b = json.dumps(w2.to_dict(), sort_keys=True)
    assert a == b
    assert w.get(dz.id).uranium == 1 or w.get(dz.id).uranium_t > 3.0


def test_old_saves_load_with_defaults():
    w = gen3_world()
    d = json.loads(json.dumps(w.to_dict()))
    for k in ("uranium_drops", "next_drop_id"):
        d.pop(k)
    for p in d["players"]:
        p.pop("energy_bonus")
        p.pop("uranium_loads")
    for e in d["entities"]:
        for k in ("uranium", "uranium_site", "uranium_drop", "uranium_t", "uranium_bid",
                  "rad_t"):
            e.pop(k, None)
    d["sites"] = [s for s in d["sites"] if s.get("landmark") is None]
    w2 = World.from_dict(d)
    assert w2.uranium_drops == [] and w2.next_drop_id == 1
    assert w2.players[0].energy_bonus == 0
    assert len(w2.landmark_sites()) == len(w.landmark_sites())     # added back
    run(w2, 0.5)


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------
def test_ai_power_balance_counts_the_uranium_bonus():
    w = gen3_world()
    ai = AIController(w, 1, "normal")
    own = w.buildings_of(1)
    b0 = ai._power_balance(own)
    w.players[1].energy_bonus = 400
    assert ai._power_balance(own) == b0 + 400
    for k in ("landmark_garrisons", "uranium_trips", "uranium_loads", "rad_escapes",
              "loot_grabs"):
        assert k in COUNTERS


def test_ai_destinations_are_pushed_out_of_the_zone():
    w = lm_arena()
    base(w, 1)
    ai = AIController(w, 1, "hard")
    cx, cy = centre(site(w, "nuclear"))
    for (x, y) in ((cx, cy), (cx + 2 * TILE, cy), (cx, cy - 3 * TILE)):
        nx, ny = ai._snap(x, y)
        assert w.radiation_at(nx, ny, False) == 0.0
        assert w.pf.passable(int(nx // TILE), int(ny // TILE))
    assert ai._unburnt(T(5), T(50)) == (T(5), T(50))


def test_easy_ai_grabs_a_loot_cache_and_hard_holds_landmarks():
    for dif, n_land in (("easy", 0), ("hard", 2)):
        w = lm_arena()
        base(w, 1, hq=(14, 10), plant=(20, 14))
        for p in w.players:
            p.explored[:] = b"\x01" * len(p.explored)
        ai = AIController(w, 1, dif)
        # (12 riflemen, the first wave not due yet: a landmark squad only
        # comes out of the fighters above the next wave's size, section 45)
        sol = [w.spawn_unit(1, "soldier", T(16 + i % 4), T(16 + i // 4)) for i in range(12)]
        w.time = 400.0
        ai.next_attack_t = w.time + 300.0
        home = ai._manage_landmarks(list(sol), False)
        mil = site(w, "military")
        sent = [u for u in sol if u.garrison_site is not None]
        if dif == "easy":
            assert ai.loot_grabs == 1 and ai.landmark_garrisons == 0
            assert len(sent) == 2 and all(u.garrison_site == mil["id"] for u in sent)
        else:
            assert ai.landmark_garrisons == 6 and len(sent) == 6
            assert all(u.garrison_site == mil["id"] for u in sent)
        assert len(home) == len(sol) - len(sent)
        assert ai.prof["landmarks"] == n_land


def test_normal_ai_fetches_uranium_when_safe():
    w = lm_arena()
    hq, _pp = base(w, 1, hq=(40, 28), plant=(46, 36))
    for p in w.players:
        p.explored[:] = b"\x01" * len(p.explored)
    ai = AIController(w, 1, "normal")
    d1 = w.spawn_unit(1, "bulldozer", T(41), T(32))
    d2 = w.spawn_unit(1, "bulldozer", T(42), T(32))
    w.time = 400.0
    ai.planned = None
    ai._manage_uranium([d1, d2], w.buildings_of(1))
    assert ai.uranium_trips == 1
    assert [d.order for d in (d1, d2)].count("take_uranium") == 1
    ai._manage_uranium([d1, d2], w.buildings_of(1))
    assert ai.uranium_trips == 1                     # one at a time
    easy = AIController(w, 1, "easy")
    d1.clear_orders(w)
    d2.clear_orders(w)
    easy._manage_uranium([d1, d2], w.buildings_of(1))
    assert easy.uranium_trips == 0


def _uranium_ai(water=False):
    w = lm_arena()
    if water:                       # the plant (and a crate by it) cut off by a channel
        m = w.map
        for y in range(m.height):
            for x in (38, 39):
                m.tiles[y * m.width + x] = WATER
        w.refresh_terrain()
    hq, _pp = base(w, 1, hq=(48, 28), plant=(54, 36))
    for p in w.players:
        p.explored[:] = b"\x01" * len(p.explored)
    ai = AIController(w, 1, "normal")
    d1 = w.spawn_unit(1, "bulldozer", T(50), T(33))
    d2 = w.spawn_unit(1, "bulldozer", T(51), T(33))
    w.time = 400.0
    ai.threat_t = -1e9
    return w, ai, [d1, d2]


def test_ai_does_not_send_dozers_to_uranium_it_cannot_reach():
    w, ai, dz = _uranium_ai(water=True)
    a = w.spawn_unit(0, "bulldozer", T(34), T(40))
    a.uranium = 1
    w.kill(a)                       # (a crate on the far side too)
    assert w.uranium_drops
    w.drain_events()
    for i in range(int(60.0 / SIM_DT)):
        if i % 10 == 0:
            ai.planned = None
            ai._manage_uranium(dz, w.buildings_of(1))
        w.update(SIM_DT)
    assert ai.uranium_trips == 0
    assert not [e for e in w.drain_events() if e["type"] == "cannot_move"]


def test_ai_rests_a_uranium_source_after_a_failed_trip():
    w, ai, dz = _uranium_ai()
    ai.planned = None
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 1
    d = next(u for u in dz if u.order == "take_uranium")
    sid = d.uranium_site
    assert ai.uranium_job == (d.id, sid, None)
    # the trip gives up ("Cannot reach it")
    d.uranium_site = None
    d.become_idle()
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 1 and ai.uranium_failed == {"s%d" % sid: w.time}
    # (saved)
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert ai2.uranium_failed == ai.uranium_failed and ai2.uranium_job is None
    for _ in range(3):
        ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 1
    from wasteland.ai import URANIUM_RETRY_S
    w.time += URANIUM_RETRY_S + 1.0
    ai._manage_uranium(dz, w.buildings_of(1))
    assert ai.uranium_trips == 2
    ai3 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert ai3.uranium_job == ai.uranium_job is not None


class LmDuel:
    """Two AIs on a generator 4 map; every AI ground move into a radiation
    core is recorded."""

    def __init__(self, seed, size, d0, d1):
        self.world = w = World(seed, size, difficulty=d1, generator=4)
        w.players[0].is_ai = True
        self.ais = [AIController(w, 0, d0), AIController(w, 1, d1)]
        self.events = []
        self.into_core = []
        cmd_move = w.cmd_move

        def watched(ids, x, y, *a, **k):
            ground = [i for i in ids if w.get(i) is not None and not w.get(i).is_air]
            for z in w.radiation_zones():
                if ground and math.hypot(x - z["x"], y - z["y"]) <= z["core"]:
                    self.into_core.append((round(w.time, 1), ground, x, y))
            return cmd_move(ids, x, y, *a, **k)

        w.cmd_move = watched

    def run(self, minutes):
        w = self.world
        for _ in range(int(round(minutes * 60 / SIM_DT))):
            for ai in self.ais:
                ai.update(SIM_DT)
            w.update(SIM_DT)
            self.events += [e for e in w.drain_events()
                            if e["type"] in ("garrison_taken", "loot_cache", "uranium_loaded",
                                             "uranium_delivered", "radiation")]
            if w.winner is not None:
                break
        return self


@pytest.fixture(scope="module")
def lm_duel():
    return LmDuel(5, "medium", "normal", "hard").run(15)


def test_ai_duel_takes_landmarks_loot_and_uranium(lm_duel):
    w = lm_duel.world
    ev = lm_duel.events
    assert any(e["type"] == "garrison_taken" and e.get("landmark") for e in ev)
    assert any(e["type"] == "loot_cache" for e in ev)
    assert sum(p.uranium_loads for p in w.players) >= 1
    assert any(e["type"] == "uranium_delivered" for e in ev)
    assert sum(ai.uranium_trips for ai in lm_duel.ais) >= 1
    assert sum(ai.landmark_garrisons for ai in lm_duel.ais) > 0


def test_ai_never_parks_ground_units_in_a_radiation_core(lm_duel):
    assert lm_duel.into_core == []


def test_garrison_scan_timer_survives_a_save():
    """A garrison's target-scan timer is saved: without it a reloaded game
    fired its landmark garrison a tick late and drifted from the original."""
    w = World(5, "medium", generator=4)
    b = w.buildings_of(0)[0]
    b.garrison_t = 0.2
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.get(b.id).garrison_t == pytest.approx(0.2)
