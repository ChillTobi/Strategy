"""Fire Bomber, heat-seeking missiles, paratroopers, heliport changes (section 89)."""
import json
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, gunship
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World
from tests.test_v3_air import arena, run, run_until, T
from test_content_ui import bank  # noqa: F401
from test_v7_front import make_app  # noqa: F401


def base(w, tx=10, ty=10, oil=5000):
    """A Raiders airfield with a parked Fire Bomber (+ a far building of the enemy)."""
    w.spawn_building(0, "power_plant", 52, 52)
    w.spawn_building(1, "power_plant", 54, 2)       # (section 114: no repair on low power)
    af = w.spawn_building(1, "airfield", tx, ty)
    w.players[1].oil = oil
    b = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b, af)
    return af, b


def events(w, kind):
    return [e for e in w.drain_events() if e.get("type") == kind]


def fly(w, seconds, kinds):
    """Run ``seconds`` and collect the events of ``kinds`` (tick by tick)."""
    out = []
    for _ in range(int(seconds / SIM_DT)):
        w.update(SIM_DT)
        out += [e for e in w.drain_events() if e.get("type") in kinds]
    return out


# -- definitions -----------------------------------------------------------------
def test_prices_and_who_builds_what():
    assert data.building_def("coalition", "heliport").cost == 500
    assert not data.building_def("raiders", "heliport").available
    assert not data.unit_def("raiders", "heavy_heli").available
    assert data.unit_def("coalition", "heavy_heli").available
    assert "heliport" not in data.construction_menu("raiders")
    assert data.unit_def("raiders", "light_heli").produced_at == ("airfield",)
    b, g = data.unit_def("raiders", "bomber"), data.unit_def("raiders", "gunship")
    assert b.available and not data.unit_def("coalition", "bomber").available
    assert b.cost == 2000 and b.produced_at == ("airfield",)
    assert b.gunship.fuel == 300.0 and b.gunship.refuel_cost == 200
    assert b.speed == pytest.approx(1.3 * g.speed, rel=0.02)
    assert b.bomber.barrels == 8
    ap = data.DAMAGE_TABLE["ap"]
    assert ap["heavy"] >= 0.9 and ap["building"] < 0.5
    fb = data.DAMAGE_TABLE["firebomb"]
    assert fb["building"] < 0.5 * data.DAMAGE_TABLE["fire"]["building"]
    assert "bomber" in data.upgrade_def("raiders", "napalm").roles


def test_the_airfield_builds_a_bomber_and_bays_fit_beside_a_gunship():
    w = arena()
    af, b = base(w)
    assert w.can_produce(1, "bomber")[0] or "equire" in w.can_produce(1, "bomber")[1]
    assert b.gs_slot == 4 and gunship.free_slot(w, af) == 0     # one spot, at the far end
    g = w.spawn_unit(1, "gunship", af.x, af.y)
    gunship.on_spawn(w, g, af)
    assert g.gs_slot == 0 and gunship.room(w, af, b.defn)
    b2 = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b2, af)
    assert b2.gs_slot == 3 and not gunship.room(w, af, b.defn)
    assert not w.cmd_train(af.id, "bomber")                 # (section 97)
    af.queue.append({"role": "bomber", "progress": 0.0, "cost": 2000})
    run(w, 3 * b.defn.build_time + 3)                       # (low power: 3x, section 114)
    assert af.queue and af.queue[0].get("wait") == "room"
    w.cmd_move([g.id], T(40), T(40))
    run(w, 5)
    assert len([u for u in w.units_of(1) if u.role == "bomber"]) == 3


# -- runs ------------------------------------------------------------------------
@pytest.mark.parametrize("ang", [k * math.pi / 4 for k in range(8)])
@pytest.mark.parametrize("kind", ["guns", "barrels"])
def test_a_run_follows_the_line_from_every_side(ang, kind):
    w = arena()
    af, b = base(w)
    cx, cy = T(32), T(30)
    assert w.cmd_bomber_run([b.id], kind, cx, cy, ang) == 1
    ev = fly(w, 70, ("shot", "bomb_drop"))
    hits = [(e["tx"], e["ty"]) for e in ev]
    assert len(hits) == (60 if kind == "guns" else 8)
    c, s = math.cos(ang), math.sin(ang)
    al = [(x - cx) * c + (y - cy) * s for x, y in hits]
    off = [abs(-(x - cx) * s + (y - cy) * c) for x, y in hits]
    assert max(off) <= b.defn.bomber.gun_gap + 0.1
    half = b.defn.bomber.length_px(kind) / 2
    assert all(q > p - 0.01 for p, q in zip(al, al[1:])) and al[0] == pytest.approx(-half, abs=1) and abs(al[-1] - half) < 12
    assert (b.ammo, b.bombs) == ((0, 8) if kind == "guns" else (60, 0))
    assert b.gs_state == gunship.AIR and not b.gs_run       # the other load is still there


def test_the_plane_stays_near_its_line_and_all_loads_spent_means_home():
    w = arena()
    af, b = base(w)
    w.cmd_bomber_run([b.id], "guns", T(30), T(30), 0.0)
    assert run_until(w, lambda: b.gs_run_phase == "attack", 60)
    assert abs(b.y - T(30)) < TILE and abs(b.angle) < 0.3
    assert run_until(w, lambda: b.ammo == 0, 10)
    assert w.cmd_bomber_run([b.id], "guns", T(30), T(30), 0.0) == 0     # one load only
    assert w.cmd_bomber_run([b.id], "barrels", T(30), T(30), 1.0) == 1
    assert run_until(w, lambda: b.gs_state == gunship.PARKED, 90)
    assert (b.ammo, b.bombs) == (60, 8) and b.gs_fuel == 300.0
    assert w.players[1].oil <= 5000 - 200
    run(w, 5)
    assert b.gs_state == gunship.PARKED                     # it waits for its next run


def test_guns_go_through_armour_and_barrels_burn_units_more_than_buildings():
    w = arena()
    af, b = base(w)
    tank = w.spawn_unit(0, "heavy", T(30), T(30))
    tank.max_hp = tank.hp = 5000
    tank.hold_fire = True
    w.cmd_attack([b.id], tank.id)                           # the plain attack order
    assert b.gs_run == "guns"
    assert run_until(w, lambda: b.ammo == 0, 60)
    run(w, 1)
    gun = 5000 - tank.hp
    assert gun > 150, gun
    pp = w.spawn_building(0, "power_plant", 36, 36)
    jeep = w.spawn_unit(0, "patrol_jeep", T(24), T(40))
    jeep.max_hp = jeep.hp = 3000
    h0 = pp.hp
    w.cmd_bomber_run([b.id], "barrels", T(24), T(40), 0.0)
    assert run_until(w, lambda: b.bombs == 0, 60)
    run(w, 1)
    assert jeep.hp < 3000 and len(w.fires) >= 6
    assert pp.hp == h0


def test_napalm_makes_the_barrels_burn_longer():
    left = []
    for up in (False, True):
        w = arena()
        af, b = base(w)
        if up:
            w.players[1].upgrades.add("napalm") if isinstance(w.players[1].upgrades, set) \
                else w.players[1].upgrades.append("napalm")
        w.cmd_bomber_run([b.id], "barrels", T(30), T(30), 0.0)
        assert run_until(w, lambda: len(w.fires) > 0, 60)
        f = w.fires[0]
        left.append((f["until"] - w.time, f["intensity"]))
    assert left[1][0] > 1.3 * left[0][0] and left[1][1] > 1.2 * left[0][1]


def test_a_save_in_the_middle_of_a_run_goes_on_the_same():
    w = arena()
    af, b = base(w)
    w.cmd_bomber_run([b.id], "guns", T(30), T(30), 2.0)
    assert run_until(w, lambda: 0 < b.gs_run_i < 20, 60)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    for _ in range(300):
        w.update(SIM_DT)
        w2.update(SIM_DT)
    b2 = w2.get(b.id)
    assert (b2.x, b2.y, b2.ammo, b2.gs_run) == (b.x, b.y, b.ammo, b.gs_run)


def test_several_bombers_fly_side_by_side():
    w = arena()
    af, b = base(w)
    b2 = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b2, af)
    assert w.cmd_bomber_run([b.id, b2.id], "guns", T(30), T(30), 0.0) == 2
    assert abs(b.gs_run_pos[1] - b2.gs_run_pos[1]) == pytest.approx(2 * TILE)


def test_a_raiders_heliport_of_an_old_save_still_loads():
    w = arena()
    hp = w.spawn_building(1, "heliport", 20, 20)
    h = w.spawn_unit(1, "heavy_heli", T(25), T(25))
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.get(hp.id) is not None and w2.get(h.id).role == "heavy_heli"


# -- Hawk missiles -----------------------------------------------------------------
def hawk(w):
    pad = w.spawn_building(0, "heliport", 10, 10)
    w.players[0].oil = 5000
    return pad, w.spawn_unit(0, "light_heli", T(20), T(20))


def test_hawk_fires_four_missiles_at_aircraft_then_only_the_gun():
    w = arena()
    pad, h = hawk(w)
    foe = w.spawn_unit(1, "light_heli", T(28), T(20))
    foe.max_hp = foe.hp = 9000
    foe.weapons = []
    w.cmd_attack([h.id], foe.id)
    ev = fly(w, 12, ("shot",))
    rockets = [e for e in ev if e["weapon"] == "aa_missile"]
    assert len(rockets) == 4 and h.missiles == 0
    assert any(e["weapon"] == "hawk_cannon" for e in ev)        # it closed in for the gun
    m = data.WEAPONS["aa_missile"]
    assert m.targets_air and not m.targets_ground


def test_missiles_ignore_designation_and_the_ground():
    w = arena()
    _pad, h = hawk(w)
    foe = w.spawn_unit(1, "light_heli", T(26), T(20))
    r0 = h.weapon_reach(w, data.WEAPONS["aa_missile"], foe)
    sn = w.spawn_unit(0, "sniper", T(22), T(22))
    w.update(SIM_DT)
    assert w.cmd_designate(sn.id, foe.id)
    run(w, 0.3)
    assert w.is_designated(foe.id, 0)
    assert not h.td_designated(w, foe)
    assert h.weapon_reach(w, data.WEAPONS["aa_missile"], foe) == pytest.approx(r0)
    buggy = w.spawn_unit(1, "buggy", T(26), T(24))
    assert not h.weapon_hits(data.WEAPONS["aa_missile"], buggy)


def test_no_missiles_in_tank_destroyer_mode_and_reload_on_the_pad():
    w = arena()
    pad, h = hawk(w)
    h.missiles = 1
    assert h.needs_rearm(w)
    w.cmd_land([h.id], pad.id)
    assert run_until(w, lambda: h.landed and h.rearm_state == "landed", 30)
    assert h.missiles == 4
    ups = w.players[0].upgrades
    ups.add("tank_destroyer") if isinstance(ups, set) else ups.append("tank_destroyer")
    assert w.cmd_td_mode([h.id], True) == 1
    assert [x.id for x in h.weapons] == ["td_rocket"] and h.missiles == 0 == h.missiles_max
    run(w, 40)                                              # (low power: 3x)
    assert h.missiles == 0 and h.ammo == data.TD_AMMO
    assert w.cmd_td_mode([h.id], False) == 1
    run(w, 40)
    assert h.missiles == 4 and "aa_missile" in [x.id for x in h.weapons]


def test_old_hawk_saves_get_the_missiles():
    w = arena()
    _pad, h = hawk(w)
    d = json.loads(json.dumps(w.to_dict()))
    for e in d["entities"]:
        if e.get("id") == h.id:
            e.pop("missiles")
            e["cooldowns"] = [0.0]
    w2 = World.from_dict(d)
    h2 = w2.get(h.id)
    assert h2.missiles == 4 and len(h2.cooldowns) == 2
    run(w2, 1)


# -- paratroopers ---------------------------------------------------------------------
def loaded_atlas(w, n=8):
    a = w.spawn_unit(0, "heavy_heli", T(12), T(20))
    a.heli_mode = "transport"
    a.bombs = 0
    men = [w.spawn_unit(0, "soldier", T(12), T(22 + k % 2)) for k in range(n)]
    for m in men:
        w.entities.pop(m.id)
        m.carried_by = a.id
        a.passengers.append(m)
    w._buckets_dirty = True
    return a, men


def test_paradrop_in_a_fly_by():
    w = arena()
    a, men = loaded_atlas(w)
    start = (a.x, a.y)
    assert w.cmd_paradrop([a.id], T(32), T(20)) == 1
    low = [a.z]
    assert run_until(w, lambda: (low.append(a.z), not a.passengers)[1], 30)
    assert min(low) == data.HELI_ALTITUDE                   # it never came down
    last = men[-1]
    assert last.chute_t > 0 and last.z > 0
    w.cmd_move([last.id], T(32), T(28))
    p = (last.x, last.y)
    run(w, 1.0)
    assert (last.x, last.y) == p                            # still in the air
    run(w, data.CHUTE_TIME)
    assert all(m.chute_t == 0 and m.z == 0 and m.id in w.entities for m in men)
    assert max(abs(m.x - T(32)) for m in men[:-1]) < 6 * TILE
    run(w, 12)
    assert last.y > p[1] + 2 * TILE                         # the order is carried out below
    assert math.hypot(a.x - start[0], a.y - start[1]) < TILE


def test_a_vehicle_cannot_be_dropped():
    w = arena()
    a = w.spawn_unit(0, "heavy_heli", T(12), T(20))
    a.heli_mode = "transport"
    j = w.spawn_unit(0, "patrol_jeep", T(14), T(20))
    w.lift(a, j)
    w.drain_events()
    assert w.cmd_paradrop([a.id], T(32), T(20)) == 0
    assert any("vehicle" in e.get("reason", "") for e in events(w, "cannot_move"))
    assert a.carried is j


def test_paradrop_save_and_load():
    w = arena()
    a, men = loaded_atlas(w)
    w.cmd_paradrop([a.id], T(32), T(20))
    assert run_until(w, lambda: 2 < len(a.passengers) < 6, 30)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    for _ in range(200):
        w.update(SIM_DT)
        w2.update(SIM_DT)
    for m in men:
        m2 = w2.get(m.id)
        assert (m2.x, m2.y, m2.z, m2.chute_t) == (w.get(m.id).x, w.get(m.id).y,
                                                  w.get(m.id).z, w.get(m.id).chute_t)


# -- the computer player ------------------------------------------------------------------
def ai_world(diff="normal"):
    from test_v80_ai_gunship_navy import raider_ai
    w, ai, hq = raider_ai(diff)
    af = w.spawn_building(1, "airfield", hq.tx - 1, hq.ty + 14)
    w.time = 2000.0
    return w, ai, hq, af


def test_ai_runs_over_a_group_with_the_right_load():
    w, ai, _mb, af = ai_world()
    b = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b, af)
    fx, fy = w.map.width * TILE / 2, w.map.height * TILE / 2
    eye = w.spawn_unit(1, "buggy", fx - 5 * TILE, fy)
    eye.weapons = []                                        # it only looks
    men = [w.spawn_unit(0, "soldier", fx, fy + k * TILE) for k in range(6)]
    for m in men:
        m.hold_fire = True
        m.weapons = []
    w.update(SIM_DT)
    ai.fb_look_t = 0.0
    got = ai._fire_bomber_target(b, False)
    assert got is not None and got[3] == "barrels"
    assert abs(math.sin(got[2])) > 0.99                     # along the column
    ai._manage_fire_bombers(False)
    assert b.gs_run == "barrels" and ai.fb_stats["barrel_runs"] == 1
    assert run_until(w, lambda: b.bombs == 0, 60)
    run(w, 6)
    assert sum(1 for m in men if m.alive) <= 2
    for m in men:
        if m.alive:
            w.kill(m)
    for k in range(3):
        t = w.spawn_unit(0, "heavy", fx + 2 * k * TILE, fy)
        t.weapons = []
    w.update(SIM_DT)
    assert ai._fire_bomber_target(b, False)[3] == "guns"
    from wasteland.ai import AIController
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert ai2.fb_stats == ai.fb_stats and ai2.fb_ids == ai.fb_ids


def flying_bomber(foes, defenders=()):
    """An AI Fire Bomber in the air near its base and enemies in sight at the map's centre."""
    w, ai, _mb, af = ai_world()
    b = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b, af)
    fx, fy = w.map.width * TILE / 2, w.map.height * TILE / 2
    eye = w.spawn_unit(1, "buggy", fx - 5 * TILE, fy)
    eye.weapons = []
    out = [w.spawn_unit(0, r, fx, fy + k * TILE) for k, r in enumerate(foes)]
    out += [w.spawn_unit(0, r, fx + TILE, fy + k * TILE) for k, r in enumerate(defenders)]
    for m in out:
        m.hold_fire = True
    w.update(SIM_DT)
    ai._think_intel()
    return w, ai, b, out


def test_ai_bomber_risk_follows_the_defenders_weapons():
    w, ai, b, _ = flying_bomber(["soldier"] * 5)
    x, y = w.map.width * TILE / 2, w.map.height * TILE / 2
    calm = ai._plane_risk(b, x, y, ai._air_guns(b))
    assert ai._fire_bomber_target(b, False) is not None
    w, ai, b, _ = flying_bomber(["soldier"] * 5, ["rocket_soldier"] * 8)
    assert ai._plane_risk(b, x, y, ai._air_guns(b)) > calm + 0.3
    assert ai._fire_bomber_target(b, False) is None         # it would not come back


def test_ai_bomber_accepts_more_risk_the_longer_it_waits():
    from wasteland import ai as rules
    w, ai, b, _ = flying_bomber([])
    ai.fb_wait_t = None
    calm = ai._bomber_limit()
    ai.fb_wait_t = ai.time - 2 * rules.BOMB_PATIENCE
    assert ai._bomber_limit() == pytest.approx(calm * (1.0 + rules.BOMBER_PATIENCE))


def test_ai_bomber_does_not_fly_out_for_a_single_soldier_or_truck():
    w, ai, b, _ = flying_bomber(["cannon_truck"])
    assert ai._fire_bomber_target(b, False) is None
    w, ai, b, _ = flying_bomber(["cannon_truck"] * 2)
    assert ai._fire_bomber_target(b, False) is not None


def test_ai_bomber_leads_a_moving_group():
    w, ai, b, men = flying_bomber(["soldier"] * 5)
    x0, y0 = ai._fire_bomber_target(b, False)[:2]
    for m in men:
        m.moving, m.angle = True, 0.0
    x1, y1 = ai._fire_bomber_target(b, False)[:2]
    assert x1 > x0 + TILE and abs(y1 - y0) < 1.0


def test_ai_bomber_aims_anew_but_never_behind_itself():
    w, ai, b, men = flying_bomber(["soldier"] * 5)
    x, y = ai._fire_bomber_target(b, False)[:2]
    b.gs_state = gunship.AIR
    b.x, b.y = x - 20 * TILE, y
    b.angle = 0.0
    assert w.cmd_bomber_run([b.id], "barrels", x - 5 * TILE, y, 0.0)
    ai._reaim_bomber(b, False)
    assert math.hypot(b.gs_run_pos[0] - x, b.gs_run_pos[1] - y) < TILE
    b.angle = math.pi                       # the group is behind it: no turn among the enemies
    assert w.cmd_bomber_run([b.id], "barrels", x - 5 * TILE, y, 0.0)
    ai._reaim_bomber(b, False)
    assert abs(b.gs_run_pos[0] - (x - 5 * TILE)) < 1.0


def test_ai_wants_no_heliport_but_an_airfield_and_a_bomber():
    w, ai, _mb, af = ai_world("hard")
    from collections import Counter
    c = Counter(com_station=1, vehicle_factory=1)
    assert ai._airfield_due(c)
    c["airfield"] = 1
    assert not ai._airfield_due(c)
    assert ai._plane_fits("bomber", lambda r: 0)
    b = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b, af)
    g = w.spawn_unit(1, "gunship", af.x, af.y)
    gunship.on_spawn(w, g, af)
    assert ai._plane_fits("bomber", lambda r: 0)            # (one spot each)
    b = w.spawn_unit(1, "bomber", af.x, af.y)
    gunship.on_spawn(w, b, af)
    assert not ai._plane_fits("bomber", lambda r: 0) and not ai._plane_fits("gunship", lambda r: 0)


# -- controls -------------------------------------------------------------------------------
def test_press_turn_release_orders_the_line(make_app):
    import pygame
    app = make_app("raiders")
    game = app.top
    w, inp, cam = game.world, game.input, game.camera
    pid = game.pid
    b = w.spawn_unit(pid, "bomber", 40 * TILE, 40 * TILE)
    b.gs_state = gunship.AIR
    b.z = 48.0
    b.gs_fuel = 300.0
    cam.center_on(b.x, b.y)
    inp.select_ids([b.id])
    roles = game.hud._abilities(*game.hud._context())
    assert "gun_run" in roles and "barrels" in roles
    assert "auto_attack" not in roles and "land" in roles
    assert inp.begin_target("barrels")
    vr = cam.view_rect
    c = (vr.centerx + 40, vr.centery)
    wx, wy = cam.screen_to_ground(*c)
    ev = pygame.event.Event
    app.mouse_pos = c
    assert inp.handle_event(ev(pygame.MOUSEBUTTONDOWN, button=1, pos=c))
    assert not b.gs_run and inp.pointer_busy()
    to = (c[0], c[1] + 90)                                  # turned: flying down the screen
    app.mouse_pos = to
    inp.handle_event(ev(pygame.MOUSEMOTION, pos=to, rel=(0, 90), buttons=(1, 0, 0)))
    surf = pygame.Surface(app.screen.get_size())
    inp.draw_overlay(surf)
    assert inp.handle_event(ev(pygame.MOUSEBUTTONUP, button=1, pos=to))
    assert b.gs_run == "barrels" and b.gs_run_dir == pytest.approx(math.pi / 2, abs=0.05)
    assert math.hypot(b.gs_run_pos[0] - wx, b.gs_run_pos[1] - wy) < 2
    assert inp.target_mode is None and inp.run_start is None
    # right-click while the line is being set: nothing is ordered
    b.gs_run = ""
    assert inp.begin_target("gun_run")
    app.mouse_pos = c
    inp.handle_event(ev(pygame.MOUSEBUTTONDOWN, button=1, pos=c))
    inp.handle_event(ev(pygame.MOUSEBUTTONDOWN, button=3, pos=c))
    inp.handle_event(ev(pygame.MOUSEBUTTONUP, button=1, pos=c))
    assert not b.gs_run and inp.target_mode is None
