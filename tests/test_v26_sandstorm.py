"""Weather: the sandstorm (ARCHITECTURE.md section 27).

Schedule and events, radar jammed, recon blind, sight halved (not the Sand
Mutant), marks short and imprecise, cruise missiles scattered, aircraft
forced down (crash / heavy damage / safe) and grounded until the storm is
over, production held, save / load in the middle of a storm, AI games.
"""
import json
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.weather import STORM_GROUNDED_REASON, storm_times
from wasteland.world import World
from tests.test_v3_air import T, air_base, collect, enemy_alive, of, run, run_until


def storm_arena(fog=False, seed=11, size="small", faction="coalition"):
    """Empty sandstorm world (flattened to DIRT), like test_v3_air.arena."""
    w = World(seed, size, human_faction=faction, fog_of_war=fog, _empty=True,
              weather="sandstorm")
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def start_storm(w, ticks=1):
    """Let the next storm hit now (its schedule moved to the present)."""
    w.storm_start = w.time + SIM_DT * 0.5
    w.storm_end = w.storm_start + data.STORM_DURATION
    w.storm_warned = True
    evs = []
    for _ in range(ticks):
        w.update(SIM_DT)
        evs += w.drain_events()
    assert w.storm_active
    return evs


def end_storm(w):
    w.storm_end = w.time + SIM_DT * 0.5
    w.update(SIM_DT)
    assert not w.storm_active
    return w.drain_events()


def force_rolls(monkeypatch, outcome, frac=0.5):
    monkeypatch.setattr(World, "storm_landing_outcome",
                        lambda self, u: (outcome, frac if outcome != "safe" else 0.0))


# ---------------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------------
def test_schedule_is_deterministic_and_within_the_bounds():
    a = storm_times(1234, 5)
    assert a == storm_times(1234, 5)
    assert a != storm_times(1235, 5)
    lo, hi = data.STORM_FIRST
    assert lo <= a[0][0] <= hi
    for (s0, e0), (s1, e1) in zip(a, a[1:]):
        assert e0 - s0 == pytest.approx(data.STORM_DURATION)
        ilo, ihi = data.STORM_INTERVAL
        assert ilo <= s1 - e0 <= ihi
    w = World(1234, "small", weather="sandstorm", _empty=True)
    assert w.storm_start == pytest.approx(a[0][0])
    assert w.storm_info()["state"] == "clear" and not w.storm_active


def test_clear_weather_never_storms_and_keeps_the_rng():
    w1 = World(77, "small", _empty=True)
    w2 = World(77, "small", _empty=True, weather="clear")
    w3 = World(77, "small", _empty=True, weather="sandstorm")
    assert w1.rng.getstate() == w2.rng.getstate() == w3.rng.getstate()
    assert w1.storm_info()["state"] == "clear" and w1.storm_info()["start"] is None
    w1.time = 5000.0
    w1.update(SIM_DT)
    assert not w1.storm_active and w1.storm_level() == 0.0
    d = w1.to_dict()
    assert d["weather"] == "clear"


def test_clear_weather_simulation_is_unchanged_by_the_weather_code():
    """A clear game consumes the world rng exactly like before (no storm rolls)."""
    a = World(5, "small")
    b = World(5, "small")
    for _ in range(300):
        a.update(SIM_DT)
        b.update(SIM_DT)
    assert a.rng.getstate() == b.rng.getstate()
    assert [(e.id, e.x, e.y) for e in a.entities.values()] == \
        [(e.id, e.x, e.y) for e in b.entities.values()]


def test_warning_start_and_end_events():
    w = storm_arena()
    enemy_alive(w)
    w.storm_start = w.time + data.STORM_WARNING + 1.0
    w.storm_end = w.storm_start + data.STORM_DURATION
    evs = collect(w, 2.0)
    warn = of(evs, "storm_warning")
    assert len(warn) == 1 and warn[0]["eta"] == pytest.approx(data.STORM_WARNING, abs=0.1)
    assert "pid" not in warn[0]
    assert w.storm_info()["state"] == "warning" and w.storm_info()["eta"] > 0
    evs = collect(w, data.STORM_WARNING)
    st = of(evs, "storm_start")
    assert len(st) == 1 and st[0]["duration"] == data.STORM_DURATION
    info = w.storm_info()
    assert info["state"] == "storm" and 0 < info["remaining"] <= data.STORM_DURATION
    first = w.storm_k
    evs = collect(w, data.STORM_DURATION + 0.5)
    assert len(of(evs, "storm_end")) == 1
    assert not w.storm_active and w.storm_k == first + 1
    lo, hi = data.STORM_INTERVAL
    assert lo <= w.storm_start - w.time <= hi + 1.0


def test_storm_level_ramps_for_the_visuals():
    w = storm_arena()
    enemy_alive(w)
    start_storm(w)
    assert 0.0 < w.storm_level() < 1.0
    run(w, data.STORM_RAMP + 0.5)
    assert w.storm_level() == pytest.approx(1.0)
    w.storm_end = w.time + data.STORM_RAMP / 2
    w.update(SIM_DT)
    assert w.storm_level() < 1.0


# ---------------------------------------------------------------------------
# radar, recon
# ---------------------------------------------------------------------------
def test_radar_goes_off_and_comes_back_with_a_storm_reason():
    w = storm_arena()
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    com = w.spawn_building(0, "com_station", 6, 2)
    w.update(SIM_DT)
    w.drain_events()
    assert w.has_radar(0)
    evs = start_storm(w)
    radar = [e for e in of(evs, "radar") if e["pid"] == 0]
    assert len(radar) == 1 and radar[0]["online"] is False
    assert radar[0]["reason"] == "sandstorm"
    assert not w.has_radar(0) and com.jammed and "sandstorm" in com.status_text().lower()
    radar = [e for e in of(end_storm(w), "radar") if e["pid"] == 0]
    assert len(radar) == 1 and radar[0]["online"] is True and radar[0]["reason"] == "sandstorm"
    assert w.has_radar(0) and not com.jammed


def test_recon_is_refused_and_running_scans_are_suspended():
    w = storm_arena(fog=True)
    enemy_alive(w)
    w.spawn_building(0, "power_plant", 2, 2)
    com = w.spawn_building(0, "com_station", 6, 2)
    w.update(SIM_DT)
    spot = (T(40), T(40))
    assert w.cmd_recon(com.id, *spot)
    w._update_fog()
    assert w.tile_visible(0, 40, 40)
    assert w.reveals_of(0)
    start_storm(w)
    w._update_fog()
    assert not w.tile_visible(0, 40, 40)           # the scan sees nothing in the storm
    assert w.reveals_of(0) == []                    # and is not drawn
    com.recon_cd = 0.0
    assert w.can_recon(com.id) == (False, "Sandstorm")
    w.drain_events()
    assert not w.cmd_recon(com.id, *spot)
    assert of(w.drain_events(), "cannot_build")[0]["reason"] == "Sandstorm"


def test_scanner_boxes_see_nothing_and_cannot_be_dropped():
    w = storm_arena(fog=True)
    enemy_alive(w)
    air_base(w)
    box = w.spawn_unit(0, "recon_scanner", T(40), T(40))
    w._update_fog()
    assert w.tile_visible(0, 40, 40)
    hawk = w.spawn_unit(0, "light_heli", T(10), T(10))
    hawk.scanners = 1
    start_storm(w)
    w._update_fog()
    assert box.alive and not w.tile_visible(0, 40, 40)
    w.drain_events()
    assert w.cmd_drop_scanner([hawk.id], T(20), T(20)) == 0
    assert any(e["reason"] in ("Sandstorm", STORM_GROUNDED_REASON)
               for e in of(w.drain_events(), "cannot_move"))


def test_muzzle_flash_reveals_and_the_detector_still_work():
    w = storm_arena(fog=True)
    enemy_alive(w)
    hq = w.spawn_building(0, "main_building", 4, 4)
    w.update(SIM_DT)
    start_storm(w)
    assert w.can_detect(hq.id)[0]
    w.reveals.append({"pid": 0, "x": T(40), "y": T(40), "radius": TILE, "until": w.time + 3,
                      "kind": "flash", "src": 999})
    w._update_fog()
    assert w.tile_visible(0, 40, 40)


# ---------------------------------------------------------------------------
# sight
# ---------------------------------------------------------------------------
def _fog_radius(w, pid, cx, cy):
    """Largest visible distance (tiles) along +x from (cx, cy)."""
    r = 0
    while w.tile_visible(pid, cx + r + 1, cy):
        r += 1
    return r


def test_sight_is_halved_but_not_for_the_sand_mutant():
    w = storm_arena(fog=True, faction="raiders")
    enemy_alive(w)
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    mutant = w.spawn_unit(0, "sand_mutant", T(20), T(60))
    w._update_fog()
    r_tank = _fog_radius(w, 0, 20, 20)
    r_mut = _fog_radius(w, 0, 20, 60)
    assert r_tank >= 5
    start_storm(w)
    w._update_fog()
    assert w.sight_tiles_of(tank) == pytest.approx(tank.sight_tiles * data.STORM_SIGHT_MULT)
    assert w.sight_tiles_of(mutant) == pytest.approx(mutant.sight_tiles)
    assert _fog_radius(w, 0, 20, 20) == pytest.approx(r_tank * 0.5, abs=1)
    assert _fog_radius(w, 0, 20, 60) == r_mut
    end_storm(w)
    w._update_fog()
    assert _fog_radius(w, 0, 20, 20) == r_tank


def test_buildings_see_half_as_far_in_the_storm():
    w = storm_arena(fog=True)
    enemy_alive(w)
    b = w.spawn_building(0, "power_plant", 20, 20)
    w._update_fog()
    full = _fog_radius(w, 0, int(b.x // TILE), int(b.y // TILE))
    start_storm(w)
    w._update_fog()
    assert _fog_radius(w, 0, int(b.x // TILE), int(b.y // TILE)) < full


# ---------------------------------------------------------------------------
# marks and missiles
# ---------------------------------------------------------------------------
def test_designation_and_mark_range_are_halved():
    w = storm_arena()
    enemy_alive(w)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    full = w.designate_range(sn)
    mark = w.mark_range_px(sn)
    assert mark == pytest.approx(sn.sight_px)
    start_storm(w)
    assert w.designate_range(sn) == pytest.approx(full * data.STORM_MARK_RANGE_MULT)
    # the mark range is half the NORMAL sight (not half of the halved sight)
    assert w.mark_range_px(sn) == pytest.approx(sn.sight_px * data.STORM_MARK_RANGE_MULT)
    assert w.ability_state(sn.id)["mark"]["range"] == pytest.approx(w.mark_range_px(sn))
    far = sn.sight_px * 0.75
    assert w.can_mark(sn.id, sn.x + far, sn.y) == (False, "Out of sight")
    assert w.can_mark(sn.id, sn.x + sn.sight_px * 0.45, sn.y)[0]
    foe = w.spawn_unit(1, "soldier", sn.x + full * 0.8, sn.y)
    assert w.can_designate(sn.id, foe.id)[0] is False
    end_storm(w)
    assert w.can_designate(sn.id, foe.id)[0] is True


def test_artillery_into_a_mark_spreads_twice_as_far():
    def spread(storm):
        w = storm_arena()
        enemy_alive(w)
        truck = w.spawn_unit(0, "cannon_truck", T(10), T(10))
        truck.fortify_state = "fortified"
        if storm:
            start_storm(w)
        wpn = next(x for x in truck.weapons if x.targets_ground)
        mark = {"id": 1, "pid": 0, "sniper": 0, "x": T(25), "y": T(10),
                "radius": 2.5 * TILE, "placed": 0.0, "until": 1e9}
        out = 0.0
        for _ in range(200):
            w.projectiles.clear()
            w.fire_at_point(truck, wpn, mark["x"], mark["y"], mark)
            p = w.projectiles[0]
            out = max(out, math.hypot(p.tx - mark["x"], p.ty - mark["y"]))
        return out
    calm, storm = spread(False), spread(True)
    assert storm > calm * 1.5


def _missile_world(storm):
    from tests.test_v4_factions import missile_base
    w, lau = missile_base()
    w.weather = "sandstorm"
    w._init_weather()
    if storm:
        start_storm(w)
    w.players[0].visible[:] = bytearray([1] * len(w.players[0].visible))
    w.players[0].oil = 20000.0
    assert w.cmd_buy_missile(lau.id)
    lau.missile_state, lau.missile_progress = "ready", 1.0
    return w, lau


def test_missile_scatter_is_deterministic_and_within_the_bound():
    w, lau = _missile_world(storm=True)
    tx, ty = T(30), T(30)
    assert w.cmd_launch_missile(lau.id, tx, ty)
    p = w.missiles_in_flight(0)[0]
    bound = data.STORM_MISSILE_SCATTER * p.weapon.splash
    miss = math.hypot(p.tx - tx, p.ty - ty)
    assert p.scatter == pytest.approx(bound) and 0.0 < miss <= bound + 1e-6
    mark = w.missile_marks(0)[0]
    assert (mark["x"], mark["y"]) == pytest.approx((tx, ty))      # the AIMED point
    assert mark["radius"] == pytest.approx(p.weapon.splash + bound)
    # the same launch in the same game state misses the same way
    w2, lau2 = _missile_world(storm=True)
    assert w2.cmd_launch_missile(lau2.id, tx, ty)
    p2 = w2.missiles_in_flight(0)[0]
    assert (p2.tx, p2.ty) == pytest.approx((p.tx, p.ty))
    # saved with the projectile
    from wasteland.entities import Projectile
    p3 = Projectile.from_dict(json.loads(json.dumps(p.to_dict())))
    assert (p3.aim_dx, p3.aim_dy, p3.scatter) == (p.aim_dx, p.aim_dy, p.scatter)


def test_missile_in_clear_weather_hits_the_aimed_point():
    w, lau = _missile_world(storm=False)
    assert w.cmd_launch_missile(lau.id, T(30), T(30))
    p = w.missiles_in_flight(0)[0]
    assert (p.tx, p.ty) == (T(30), T(30)) and p.scatter == 0.0
    assert w.missile_marks(0)[0]["radius"] == p.weapon.splash


def test_homing_missile_misses_its_designated_target_in_the_storm():
    w, lau = _missile_world(storm=True)
    sn = w.spawn_unit(0, "sniper", T(20), T(20))
    foe = w.spawn_unit(1, "heavy", T(24), T(20))
    assert w.cmd_designate(sn.id, foe.id)
    w.update(SIM_DT)
    assert w.cmd_launch_missile(lau.id, foe.x, foe.y, target_id=foe.id)
    p = w.missiles_in_flight(0)[0]
    assert p.track_id == foe.id and p.scatter > 0
    w.update(SIM_DT)
    assert math.hypot(p.tx - foe.x, p.ty - foe.y) == pytest.approx(
        math.hypot(p.aim_dx, p.aim_dy), abs=1e-6)


# ---------------------------------------------------------------------------
# aircraft
# ---------------------------------------------------------------------------
def _airborne(w, role="light_heli", x=20, y=20, pid=0):
    u = w.spawn_unit(pid, role, T(x), T(y))
    assert u.z == data.HELI_ALTITUDE and u.air_layer
    return u


@pytest.mark.parametrize("outcome", ["crash", "damage", "safe"])
def test_airborne_helicopter_is_forced_down(monkeypatch, outcome):
    force_rolls(monkeypatch, outcome, 0.5)
    w = storm_arena()
    enemy_alive(w)
    air_base(w)
    heli = _airborne(w)
    heli.order = "move"
    heli.set_goal(w, T(40), T(40))
    hp0 = heli.hp
    evs = start_storm(w)
    assert heli.storm_grounded and heli.storm_spot is not None
    evs += collect(w, 4.0)
    if outcome == "crash":
        assert not heli.alive
        c = of(evs, "storm_crash")
        assert len(c) == 1 and c[0]["id"] == heli.id and c[0]["pid"] == 0
        assert of(evs, "destroyed")
        return
    assert heli.alive and heli.storm_spot is None
    assert heli.z == pytest.approx(data.LANDED_ALTITUDE)
    assert not heli.air_layer                    # a ground target now
    assert math.hypot(heli.x - T(20), heli.y - T(20)) < 3 * TILE
    if outcome == "damage":
        d = of(evs, "storm_damage")
        assert len(d) == 1 and heli.hp == pytest.approx(hp0 - heli.max_hp * 0.5)
    else:
        assert not of(evs, "storm_damage") and heli.hp == hp0
    assert of(evs, "landed")


def test_heavy_damage_never_kills():
    w = storm_arena()
    enemy_alive(w)
    heli = _airborne(w)
    heli.hp = 5.0
    heli.storm_grounded = True
    import wasteland.weather as wm
    orig = wm.StormMixin.storm_landing_outcome
    try:
        wm.StormMixin.storm_landing_outcome = lambda self, u: ("damage", 0.65)
        w.storm_on = True
        w.storm_touchdown(heli)
    finally:
        wm.StormMixin.storm_landing_outcome = orig
    assert heli.alive and heli.hp == pytest.approx(1.0)


def test_rolls_are_deterministic_and_mixed():
    w = storm_arena()
    outs = [w.storm_landing_outcome(type("U", (), {"id": i})())[0] for i in range(300)]
    assert outs == [w.storm_landing_outcome(type("U", (), {"id": i})())[0] for i in range(300)]
    n = len(outs)
    assert 0.07 < outs.count("crash") / n < 0.25
    assert 0.33 < outs.count("damage") / n < 0.57
    assert outs.count("safe") > 0


def test_crash_lets_the_passengers_bail_out_hurt(monkeypatch):
    force_rolls(monkeypatch, "crash")
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    riders = [w.spawn_unit(0, "soldier", T(30), T(30)) for _ in range(3)]
    for r in riders:
        w.board(atlas, r)
    assert len(atlas.passengers) == 3
    hp = [r.hp for r in riders]
    start_storm(w)
    collect(w, 4.0)
    assert not atlas.alive
    for r, h in zip(riders, hp):
        assert r.alive and r.carried_by is None and r.id in w.entities and r.hp < h


def test_sling_vehicle_is_set_down_damaged_in_a_crash(monkeypatch):
    force_rolls(monkeypatch, "crash", 0.4)
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    tank = w.spawn_unit(0, "buggy", T(30), T(30))
    w.lift(atlas, tank)
    start_storm(w)
    collect(w, 5.0)
    assert not atlas.alive
    assert tank.alive and tank.carried_by is None and tank.id in w.entities
    assert tank.hp == pytest.approx(tank.max_hp * 0.6)


def test_no_landing_spot_means_a_crash():
    w = storm_arena()
    enemy_alive(w)
    m = w.map
    from wasteland.mapgen import WATER
    for i in range(len(m.tiles)):
        m.tiles[i] = WATER
    w.refresh_terrain()
    heli = _airborne(w)
    evs = start_storm(w)
    assert not heli.alive
    assert of(evs, "storm_crash") and of(evs, "storm_crash")[0]["landed"] is False


def test_pad_landed_helicopter_is_untouched(monkeypatch):
    force_rolls(monkeypatch, "crash")
    w = storm_arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    heli = _airborne(w, x=8, y=8)
    assert w.cmd_land([heli.id], pad.id)
    assert run_until(w, lambda: heli.landed and heli.z <= data.PAD_ALTITUDE + 0.5, 30.0)
    hp = heli.hp
    evs = start_storm(w)
    evs += collect(w, 3.0)
    assert heli.alive and heli.hp == hp and heli.landed and heli.storm_grounded
    assert not of(evs, "storm_crash") and not of(evs, "storm_damage")
    # a stop does not lift it off
    w.cmd_stop([heli.id])
    run(w, 2.0)
    assert heli.z <= data.LANDED_ALTITUDE + 0.01


def test_rearming_helicopter_stays_on_the_pad_until_the_storm_ends():
    w = storm_arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    heli = _airborne(w, x=8, y=8)
    heli.ammo = 0
    assert w.start_rearm(heli, back=(T(30), T(30)))
    assert run_until(w, lambda: heli.landed, 30.0)
    start_storm(w)
    run(w, 20.0)
    assert heli.ammo == heli.ammo_max                # reloaded
    assert heli.landed and heli.dock_id == pad.id    # but still on the pad
    end_storm(w)
    run(w, 3.0)
    assert not heli.landed and heli.z > data.PAD_ALTITUDE + 5     # off it goes


def test_commands_are_refused_while_grounded(monkeypatch):
    force_rolls(monkeypatch, "safe")
    w = storm_arena()
    enemy_alive(w)
    air_base(w)
    heli = _airborne(w)
    tank = w.spawn_unit(0, "buggy", T(25), T(25))
    start_storm(w)
    collect(w, 4.0)
    assert heli.storm_down
    pos = (heli.x, heli.y)
    w.drain_events()
    w.cmd_move([heli.id, tank.id], T(40), T(40))
    evs = w.drain_events()
    cm = [e for e in of(evs, "cannot_move") if e["reason"] == STORM_GROUNDED_REASON]
    assert len(cm) == 1 and cm[0]["ids"] == [heli.id]
    assert tank.order == "move"                     # ground units go
    for cmd in (lambda: w.cmd_attack_move([heli.id], T(40), T(40)),
                lambda: w.cmd_patrol([heli.id], [(T(40), T(40))]),
                lambda: w.cmd_smart([heli.id], T(40), T(40)),
                lambda: w.cmd_rearm([heli.id]),
                lambda: w.cmd_land([heli.id]),
                lambda: w.cmd_attack_at([heli.id], T(40), T(40))):
        cmd()
        evs = w.drain_events()
        assert len([e for e in of(evs, "cannot_move")
                    if e["reason"] == STORM_GROUNDED_REASON]) == 1
    w.cmd_stop([heli.id])
    run(w, 3.0)
    assert (heli.x, heli.y) == pos and heli.z == pytest.approx(data.LANDED_ALTITUDE)
    assert "sandstorm" in heli.status_text().lower()
    # it does not shoot either
    foe = w.spawn_unit(1, "buggy", heli.x + TILE * 2, heli.y)
    hp = foe.hp
    run(w, 3.0)
    assert foe.hp == hp
    # after the storm it flies again
    end_storm(w)
    run(w, 2.0)
    assert not heli.storm_grounded and heli.z > data.LANDED_ALTITUDE + 10
    w.drain_events()
    w.cmd_move([heli.id], T(40), T(40))
    assert heli.order == "move"
    assert not of(w.drain_events(), "cannot_move")


def test_grounded_aircraft_is_a_ground_target(monkeypatch):
    force_rolls(monkeypatch, "safe")
    w = storm_arena()
    enemy_alive(w)
    heli = _airborne(w)
    tank = w.spawn_unit(1, "heavy", heli.x + 3 * TILE, heli.y)
    assert not tank.can_attack(heli)
    start_storm(w)
    collect(w, 4.0)
    assert not heli.air_layer and tank.can_attack(heli)


def test_aircraft_production_waits_for_the_storm():
    w = storm_arena()
    enemy_alive(w)
    (pad,) = air_base(w)
    w.players[0].oil = 50000.0
    start_storm(w)
    assert w.cmd_train(pad.id, "light_heli")
    pad.queue[0]["progress"] = 0.999
    evs = collect(w, 2.0)
    assert not of(evs, "unit_ready") and pad.queue
    assert "storm" in pad.status_text().lower()
    evs = end_storm(w) + collect(w, 1.0)
    assert of(evs, "unit_ready")
    assert not pad.queue


def test_grounded_transport_unloads_on_the_spot(monkeypatch):
    force_rolls(monkeypatch, "safe")
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    r = w.spawn_unit(0, "soldier", T(30), T(30))
    w.board(atlas, r)
    start_storm(w)
    collect(w, 5.0)
    assert atlas.storm_down
    w.drain_events()
    w.cmd_unload_here([atlas.id])
    assert not of(w.drain_events(), "cannot_move")
    assert not atlas.passengers and r.id in w.entities


def _storm_events(evs):
    return [e["type"] for e in evs if e["type"] in ("storm_landing", "storm_crash",
                                                    "storm_damage")]


def test_aircraft_at_ground_height_counts_as_landed(monkeypatch):
    """Review fix: an aircraft still (or already) at ground / pad height -
    just lifting off after unloading or after its reload, or about to touch
    down - is grounded where it is without a landing roll."""
    force_rolls(monkeypatch, "crash")
    # an Atlas the very tick after it took off from unloading its infantry
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    r = w.spawn_unit(0, "soldier", T(30), T(30))
    w.board(atlas, r)
    w.cmd_unload([atlas.id], T(24), T(20))
    assert run_until(w, lambda: atlas.carry_state == "unloading", 30.0)
    assert run_until(w, lambda: atlas.carry_state != "unloading", 30.0)
    assert atlas.z <= data.LANDED_ALTITUDE + 0.5 and not atlas.touchdown
    evs = start_storm(w) + collect(w, 4.0)
    assert atlas.alive and atlas.storm_grounded and atlas.storm_down
    assert not _storm_events(evs)
    assert atlas.z == pytest.approx(data.LANDED_ALTITUDE)
    # a Hawk that just left the pad after reloading (dock released, z = pad)
    w = storm_arena()
    enemy_alive(w)
    air_base(w)
    hawk = _airborne(w, x=8, y=8)
    hawk.ammo = 0
    assert w.start_rearm(hawk, back=(T(30), T(30)))
    assert run_until(w, lambda: hawk.landed, 30.0)
    assert run_until(w, lambda: not hawk.landed, 30.0)
    assert hawk.dock_id is None and hawk.z <= data.PAD_ALTITUDE + 0.5
    evs = start_storm(w) + collect(w, 4.0)
    assert hawk.alive and hawk.storm_grounded and hawk.storm_spot is None
    assert not _storm_events(evs)
    end_storm(w)
    run(w, 3.0)
    assert not hawk.storm_grounded and hawk.z > data.PAD_ALTITUDE + 5    # lifts off after it
    # an Atlas sinking onto its unloading spot, 1 px above the ground: it
    # finishes touching down and lets its passengers out where it is
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    r = w.spawn_unit(0, "soldier", T(30), T(30))
    w.board(atlas, r)
    w.cmd_unload([atlas.id], T(24), T(20))
    assert run_until(w, lambda: atlas.carry_state == "landing"
                     and atlas.z <= data.LANDED_ALTITUDE + 1.0, 30.0)
    pos = (atlas.x, atlas.y)
    evs = start_storm(w) + collect(w, 5.0)
    assert atlas.alive and atlas.storm_grounded and not _storm_events(evs)
    assert (atlas.x, atlas.y) == pos and not atlas.passengers and r.id in w.entities
    # still in the air (a few px higher): forced down with a roll as before
    w = storm_arena()
    enemy_alive(w)
    heli = _airborne(w)
    heli.z = data.LANDED_ALTITUDE + 4.0
    evs = start_storm(w) + collect(w, 4.0)
    assert not heli.alive and "storm_crash" in _storm_events(evs)


@pytest.mark.parametrize("outcome", ["safe", "damage"])
def test_sling_vehicle_is_set_down_beside_the_grounded_atlas(monkeypatch, outcome):
    """Review fix: after a forced landing the vehicle stands next to the
    grounded Atlas, not under it."""
    force_rolls(monkeypatch, outcome, 0.5)
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    tank = w.spawn_unit(0, "heavy", T(30), T(30))
    w.lift(atlas, tank)
    atlas.z = data.CARRY_ALTITUDE
    evs = start_storm(w) + collect(w, 8.0)
    assert atlas.alive and atlas.storm_down and atlas.carried is None
    assert tank.alive and tank.id in w.entities and tank.carried_by is None
    assert math.hypot(tank.x - atlas.x, tank.y - atlas.y) >= atlas.radius + tank.radius
    assert math.hypot(tank.x - atlas.x, tank.y - atlas.y) <= 2 * TILE
    assert w.pf.passable(int(tank.x // TILE), int(tank.y // TILE))
    assert of(evs, "unload") and of(evs, "landed")


def test_sling_vehicle_unloaded_by_a_grounded_atlas_stands_beside_it(monkeypatch):
    """A transport touched down with a vehicle when the storm hits finishes
    unloading - and, staying on the ground, sets the vehicle down beside it."""
    force_rolls(monkeypatch, "crash")
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    atlas.heli_mode = "transport"
    atlas.bombs = 0
    tank = w.spawn_unit(0, "heavy", T(30), T(30))
    w.lift(atlas, tank)
    w.cmd_unload([atlas.id], T(24), T(20))
    assert run_until(w, lambda: atlas.carry_state == "unloading", 30.0)
    evs = start_storm(w) + collect(w, 6.0)
    assert atlas.alive and not _storm_events(evs)
    assert atlas.carried is None and tank.id in w.entities and atlas.storm_down
    assert math.hypot(tank.x - atlas.x, tank.y - atlas.y) >= atlas.radius + tank.radius
    # no room beside it (crowded ground): the vehicle stays on the sling
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    tank = w.spawn_unit(0, "heavy", T(30), T(30))
    w.lift(atlas, tank)
    _crowd(w, 20, 20)
    assert not w.storm_set_down(atlas)
    assert atlas.carried is tank and tank.id not in w.entities


def _crowd(w, cx, cy, r=3):
    """Own tanks on every tile around (cx, cy) up to ``r`` tiles out."""
    for ox in range(-r, r + 1):
        for oy in range(-r, r + 1):
            if (ox, oy) != (0, 0):
                w.spawn_unit(0, "heavy", T(cx + ox), T(cy + oy))


def test_forced_landing_with_a_vehicle_moves_on_when_its_spot_fills_up(monkeypatch):
    """The ground around the chosen spot fills up before touchdown: the Atlas
    flies on to a spot with room for both (one roll), the vehicle beside it."""
    force_rolls(monkeypatch, "safe")
    w = storm_arena()
    enemy_alive(w)
    atlas = _airborne(w, "heavy_heli")
    tank = w.spawn_unit(0, "heavy", T(30), T(30))
    w.lift(atlas, tank)
    atlas.z = data.CARRY_ALTITUDE
    evs = start_storm(w)
    sx, sy = atlas.storm_spot
    _crowd(w, int(sx // TILE), int(sy // TILE))
    evs += collect(w, 12.0)
    assert atlas.alive and atlas.storm_down and atlas.carried is None
    assert math.hypot(atlas.x - sx, atlas.y - sy) > 3 * TILE
    assert math.hypot(tank.x - atlas.x, tank.y - atlas.y) >= atlas.radius + tank.radius
    assert len(of(evs, "landed")) == 1 and len(of(evs, "storm_landing")) == 1


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------
def test_save_and_load_in_the_middle_of_a_storm(monkeypatch):
    force_rolls(monkeypatch, "safe")
    w = storm_arena()
    enemy_alive(w)
    air_base(w)
    heli = _airborne(w)
    start_storm(w)
    run(w, 0.5)                     # still coming down
    assert heli.storm_spot is not None
    d = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(d)
    assert w2.weather == "sandstorm" and w2.storm_active
    assert (w2.storm_start, w2.storm_end, w2.storm_k, w2.storm_warned) == \
        (w.storm_start, w.storm_end, w.storm_k, w.storm_warned)
    h2 = w2.get(heli.id)
    assert h2.storm_grounded and h2.storm_spot == heli.storm_spot
    for ww in (w, w2):
        run(ww, 4.0)
    assert (h2.x, h2.y, h2.z, h2.hp) == pytest.approx((heli.x, heli.y, heli.z, heli.hp))
    # both end the storm at the same time and schedule the same next one
    for ww in (w, w2):
        run(ww, data.STORM_DURATION)
    assert not w2.storm_active and w2.storm_start == pytest.approx(w.storm_start)
    assert not w2.get(heli.id).storm_grounded


def test_old_saves_load_with_clear_weather():
    w = World(3, "small")
    d = json.loads(json.dumps(w.to_dict()))
    del d["weather"], d["storm"]
    for e in d["entities"]:
        e.pop("storm_grounded", None)
        e.pop("storm_spot", None)
    w2 = World.from_dict(d)
    assert w2.weather == "clear" and not w2.storm_active
    run(w2, 1.0)


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------
def _ai_storm_game(seed=21):
    from wasteland.ai import AIController
    w = World(seed, "small", human_faction="raiders", weather="sandstorm")
    w.players[0].is_ai = True
    ais = [AIController(w, 1, "hard"), AIController(w, 0, "hard")]
    for a in ais:
        a.strict = True
    # each side gets a powered heliport and two helicopters in the air
    helis = []
    for p in w.players:
        hq = next(b for b in w.buildings_of(p.id) if b.role == "main_building")
        tx, ty = hq.tx, hq.ty
        dx = 6 if tx < w.map.width // 2 else -8
        w.spawn_building(p.id, "power_plant", tx + dx, ty + 5)
        w.spawn_building(p.id, "heliport", tx + dx, ty)
        for k in range(2):
            helis.append(w.spawn_unit(p.id, "light_heli", hq.x + 3 * TILE, hq.y + k * 2 * TILE))
    w.storm_start = 60.0
    w.storm_end = w.storm_start + data.STORM_DURATION
    return w, ais, helis


def test_ai_lands_its_aircraft_before_the_storm_and_does_not_spam_refusals():
    w, ais, helis = _ai_storm_game()
    refused = 0
    storms = ends = 0
    landed_at_start = None
    for _ in range(int((w.storm_end + 30.0) / SIM_DT)):
        w.update(SIM_DT)
        for a in ais:
            a.update(SIM_DT)
        for e in w.drain_events():
            if e["type"] == "cannot_move" and e.get("reason") == STORM_GROUNDED_REASON:
                refused += 1
            elif e["type"] == "storm_start":
                storms += 1
                landed_at_start = [h for h in helis if h.alive and (h.landed or h.order == "land")]
            elif e["type"] == "storm_end":
                ends += 1
    assert storms == 1 and ends == 1
    assert refused == 0
    assert landed_at_start            # the AIs called their helicopters in
    assert all(a.errors == 0 for a in ais)
    # after the storm the Hawks are back in the air
    run(w, 5.0)
    for a in ais:
        for _ in range(int(10 / SIM_DT)):
            a.update(SIM_DT)
            w.update(SIM_DT)
    assert not any(h.storm_grounded for h in helis if h.alive)
    assert not any(h.alive and h.order == "land" and h.landed for h in helis)


def _storm_siege(monkeypatch=None):
    """A hard AI wave (2 cannon trucks + a sniper + escort) besieging a
    cannon tower, like test_v3_ai._siege_arena, in a sandstorm game whose
    storm is moved away until the siege has started."""
    from wasteland.ai import AIController
    w = storm_arena()
    w.storm_start = w.storm_end = 1e9
    ai = AIController(w, 1, "hard")
    w.spawn_building(1, "main_building", 8, 29)
    w.spawn_building(0, "main_building", 54, 29)
    ct = w.spawn_building(0, "cannon_tower", 47, 30)
    for y in (26, 34):
        w.spawn_building(0, "light_tower", 47, y)
    units = [w.spawn_unit(1, "cannon_truck", T(28), T(29 + i)) for i in range(2)]
    units.append(w.spawn_unit(1, "sniper", T(27), T(31)))
    units += [w.spawn_unit(1, "soldier", T(26), T(28 + i)) for i in range(4)]
    ai._think_intel()
    ai.wave = [u.id for u in units]
    ai.wave_size0 = len(units)
    ai.wave_no = ai.attacks_launched = 1
    ai._reset_wave_nav()
    ai.next_attack_t = 1e9
    ai.wave_target = [ct.x, ct.y, ct.id]
    events = []

    def step(seconds, until):
        for _ in range(int(round(seconds / SIM_DT))):
            w.update(SIM_DT)
            ai.update(SIM_DT)
            events.extend(w.drain_events())
            if until():
                return True
        return False
    # planned in clear weather (sniper spot from its full mark reach)
    assert step(30.0, lambda: ai.siege is not None)
    assert ai.marks == 0
    start_storm(w)
    return w, ai, units, ct, events, step


def _refusals(events, pid=1):
    return [e for e in events if e["type"] in ("cannot_build", "cannot_move")
            and e.get("pid") == pid]


def test_ai_siege_ends_cleanly_when_the_storm_cuts_the_mark_reach():
    """Review fix: the sniper's clear-weather spot is too far to mark in the
    storm and every nearer spot is inside the towers' reach: the siege is
    given up (trucks pack up) instead of idling through the storm, the wave
    regroups at home (not into the towers), and no mark is ever refused."""
    w, ai, units, ct, events, step = _storm_siege()
    target = ai.siege["target"]
    assert step(40.0, lambda: ai.siege is None)
    assert target in ai.siege_failed and ai.marks == 0
    assert all(t.fortify_state in ("", "undeploying") for t in units[:2])
    assert not ai.wave
    assert not _refusals(events)
    # no new siege while the storm rages; nobody walked into the towers
    step(15.0, lambda: False)
    assert ai.siege is None and not _refusals(events)
    assert all(u.alive for u in units)
    assert all(math.hypot(u.x - ct.x, u.y - ct.y) > 10 * TILE for u in units)


def test_ai_siege_sniper_moves_in_when_the_storm_cuts_its_mark_reach(monkeypatch):
    """Review fix: with a nearer spot out of every defence's reach the
    sniper walks in on its line and marks from there."""
    w, ai, units, ct, events, step = _storm_siege()
    monkeypatch.setattr(ai, "_danger_at", lambda x, y: 0.0)
    sspot0 = list(ai.siege["sspot"])
    sniper = units[2]
    assert step(40.0, lambda: ai.marks >= 1)
    assert ai.siege is not None
    d0 = math.hypot(sspot0[0] - ct.x, sspot0[1] - ct.y)
    d1 = math.hypot(ai.siege["sspot"][0] - ct.x, ai.siege["sspot"][1] - ct.y)
    assert d1 < d0 - TILE
    m = w.mark_of(sniper.id)
    assert m is not None and math.hypot(m["x"] - sniper.x, m["y"] - sniper.y) \
        <= w.mark_range_px(sniper)
    assert not _refusals(events)


# ---------------------------------------------------------------------------
# rendering: storm overlay, HUD banner, jammed minimap (smoke test)
# ---------------------------------------------------------------------------

def test_storm_overlay_hud_and_minimap_render(tmp_path, monkeypatch):
    import pygame
    from wasteland import stormfx
    from wasteland.app import App, GameScene
    from wasteland.settings import UserSettings
    from wasteland.sprites import SpriteBank

    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.init()
    pygame.display.set_mode((1280, 720))
    bank = SpriteBank()
    bank._app_warm = True
    pygame.event.clear()
    a = App(["--quickstart", "coalition", "--seed", "11", "--map-size", "small", "--no-sound",
             "--windowed"], settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    assert isinstance(a.top, GameScene)
    w = a.top.world
    w.weather = "sandstorm"
    w._init_weather()
    w.storm_start = w.time + 0.5
    w.storm_end = w.storm_start + data.STORM_DURATION
    for _ in range(int(2.5 * 30)):
        a.step(1 / 30)
    assert w.storm_on and w.storm_level() > 0.5
    info = a.top.hud.storm_info()
    assert info and info["state"] == "storm"
    # the overlay really tints the battlefield
    surf = pygame.Surface((320, 200))
    surf.fill((0, 0, 0))
    stormfx.draw_storm(surf, surf.get_rect(), 1.0, 3.0, 10.0, 20.0)
    assert surf.get_at((160, 100))[:3] != (0, 0, 0)
    blank = pygame.Surface((32, 32))
    blank.fill((0, 0, 0))
    stormfx.draw_storm(blank, blank.get_rect(), 0.0, 3.0)
    assert blank.get_at((16, 16))[:3] == (0, 0, 0)
    pygame.event.clear()


# ---------------------------------------------------------------------------
# weapon range: the dust limits how far anyone shoots, like how far they see
# ---------------------------------------------------------------------------
def _ground_reach(u):
    return max(u.weapon_range(w) for w in u.weapons if w.targets_ground)


def test_weapon_range_is_halved_in_the_storm_but_not_for_the_sand_mutant():
    w = storm_arena(faction="raiders")
    enemy_alive(w)
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    mutant = w.spawn_unit(0, "sand_mutant", T(20), T(60))
    tower = w.spawn_building(0, "light_tower", 40, 20)
    full = {e.id: (_ground_reach(e), e.max_range(), e.sight_tiles) for e in (tank, mutant, tower)}
    start_storm(w)
    for e in (tank, tower):
        r, mx, sight = full[e.id]
        assert _ground_reach(e) == pytest.approx(r * data.STORM_RANGE_MULT)
        assert e.max_range() == pytest.approx(mx * data.STORM_RANGE_MULT)
        # sight is halved once (by the weather), not again through the shorter range
        assert e.sight_tiles == pytest.approx(sight)
        assert w.sight_tiles_of(e) == pytest.approx(sight * data.STORM_SIGHT_MULT)
    assert _ground_reach(mutant) == pytest.approx(full[mutant.id][0])
    end_storm(w)
    for e in (tank, mutant, tower):
        assert _ground_reach(e) == pytest.approx(full[e.id][0])


def test_a_target_out_of_storm_range_is_not_shot():
    w = storm_arena()
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    reach = _ground_reach(tank)
    # a foe at 75 % of the clear-weather reach: hit in clear weather, out of reach in the storm
    d = reach * 0.75
    foe = w.spawn_unit(1, "heavy", tank.x + d, tank.y)
    assert tank.range_vs(foe) >= d
    start_storm(w)
    assert tank.range_vs(foe) < d
    hp = foe.hp
    tank.hold_position = True if hasattr(tank, "hold_position") else None
    for _ in range(int(4 / SIM_DT)):
        tank.x, tank.y = T(20), T(20)        # pin it: it may not close in
        foe.x, foe.y = T(20) + d, T(20)
        w.update(SIM_DT)
    assert foe.hp == hp
    end_storm(w)
    for _ in range(int(6 / SIM_DT)):
        tank.x, tank.y = T(20), T(20)
        foe.x, foe.y = T(20) + d, T(20)
        w.update(SIM_DT)
    assert foe.hp < hp


def test_storm_range_survives_save_and_load():
    w = storm_arena()
    tank = w.spawn_unit(0, "heavy", T(20), T(20))
    r = _ground_reach(tank)
    start_storm(w)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    t2 = w2.entities[tank.id]
    assert w2.storm_active and _ground_reach(t2) == pytest.approx(r * data.STORM_RANGE_MULT)
    end_storm(w2)
    assert _ground_reach(t2) == pytest.approx(r)
