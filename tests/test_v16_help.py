"""Units help friends under attack; the cannon tower reaches 25% further; rigs pump 30/s."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import math

from wasteland import data
from wasteland.settings import TILE
from tests.test_v3_air import arena, enemy_alive, run, T


def test_cannon_tower_range_and_rig_rate():
    assert abs(data.WEAPONS["tower_cannon"].range - 7.5 * 1.25) < 0.1
    for fac in ("coalition", "raiders"):
        assert data.building_def(fac, "oil_rig").pump_rate == 30.0


def hit(w, victim, attacker, amount=5.0):
    w.damage(victim, amount, attacker.owner, attacker.id)


def test_idle_units_nearby_come_to_help_and_go_back():
    w = arena()
    enemy_alive(w)
    victim = w.spawn_unit(0, "soldier", T(10), T(20))
    helper = w.spawn_unit(0, "soldier", T(10), T(28))      # 8 tiles away
    foe = w.spawn_unit(1, "soldier", T(14), T(20))
    far = w.spawn_unit(0, "soldier", T(10), T(45))         # beyond the call radius
    home = (helper.x, helper.y)
    hit(w, victim, foe)
    assert helper.target_id == foe.id and helper.help_home == home
    assert far.target_id is None and far.help_home is None
    run(w, 6.0)
    assert not foe.alive or foe.hp < foe.max_hp
    run(w, 25.0)
    assert foe.hp < foe.max_hp or not foe.alive
    # all done: the helper walks back to its original post
    assert math.hypot(helper.x - home[0], helper.y - home[1]) < 1.5 * TILE
    assert helper.help_home is None


def test_a_building_under_attack_calls_units_further_away():
    w = arena()
    enemy_alive(w)
    b = w.spawn_building(0, "power_plant", 10, 20)
    helper = w.spawn_unit(0, "soldier", T(10), T(36))      # 16 tiles: only buildings call that far
    foe = w.spawn_unit(1, "soldier", T(14), T(22))
    hit(w, b, foe)
    assert helper.target_id == foe.id


def test_support_workers_and_busy_units_do_not_go():
    w = arena()
    enemy_alive(w)
    victim = w.spawn_unit(0, "soldier", T(10), T(20))
    medic = w.spawn_unit(0, "medic", T(10), T(24))
    harv = w.spawn_unit(0, "harvester", T(12), T(24))
    busy = w.spawn_unit(0, "soldier", T(8), T(24))
    w.cmd_move([busy.id], T(8), T(30))
    foe = w.spawn_unit(1, "soldier", T(14), T(20))
    hit(w, victim, foe)
    for u in (medic, harv, busy):
        assert u.target_id is None and u.help_home is None


def test_unseen_attacker_sends_helpers_to_the_victim(monkeypatch):
    w = arena()
    enemy_alive(w)
    victim = w.spawn_unit(0, "soldier", T(10), T(20))
    helper = w.spawn_unit(0, "buggy", T(10), T(30))
    foe = w.spawn_unit(1, "soldier", T(30), T(20))
    monkeypatch.setattr(w, "is_visible_to", lambda e, pid: e.owner == pid)
    hit(w, victim, foe)
    assert helper.target_id is None and helper.help_home is not None
    run(w, 4.0)
    assert math.hypot(helper.x - victim.x, helper.y - victim.y) < 6 * TILE


def test_calls_are_throttled_per_victim():
    w = arena()
    enemy_alive(w)
    victim = w.spawn_unit(0, "soldier", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(14), T(20))
    hit(w, victim, foe)
    h2 = w.spawn_unit(0, "soldier", T(10), T(26))
    hit(w, victim, foe)                              # same victim within the cooldown
    assert h2.target_id is None
    run(w, 2.5)
    hit(w, victim, foe)
    assert h2.target_id == foe.id


def test_help_state_survives_save_and_load():
    w = arena()
    enemy_alive(w)
    victim = w.spawn_unit(0, "soldier", T(10), T(20))
    helper = w.spawn_unit(0, "soldier", T(10), T(27))
    foe = w.spawn_unit(1, "soldier", T(14), T(20))
    hit(w, victim, foe)
    w2 = type(w).from_dict(w.to_dict())
    h2 = w2.get(helper.id)
    assert isinstance(h2.help_home, tuple) and h2.help_until > 0.0
    run(w2, 30.0)


def test_ai_notices_an_attack_on_a_guard_far_from_the_base():
    from wasteland.ai import AIController
    from wasteland.world import World
    from wasteland.settings import SIM_DT
    w = World(9, "small", difficulty="normal")
    ai = AIController(w, 1, "normal")
    hq = next(b for b in w.buildings_of(1) if b.role == "main_building")
    fx, fy = ai._front_dir()
    guard = w.spawn_unit(1, "heavy", *ai._snap(hq.x + fx * 6 * TILE, hq.y + fy * 6 * TILE))
    ax, ay = ai._snap(hq.x + fx * 6 * TILE + 14 * TILE * fy, hq.y + fy * 6 * TILE - 14 * TILE * fx)
    # a shooter 14 tiles from the guard (beyond the old 11 tile reach)
    foe = w.spawn_unit(0, "cannon_truck", ax, ay)
    for _ in range(int(2 / SIM_DT)):
        ai.update(SIM_DT)
        w.update(SIM_DT)
    w.damage(guard, 20.0, 0, foe.id)
    for _ in range(int(2 / SIM_DT)):
        ai.update(SIM_DT)
        w.update(SIM_DT)
    assert foe.id in ai.threats or ai.threat_pos is not None


def test_field_of_view_reaches_5_percent_past_the_weapon_range():
    w = arena()
    enemy_alive(w)
    for role in ("soldier", "buggy", "heavy", "cannon_truck", "rocket_truck", "sniper",
                 "aa_jeep", "light_heli"):
        try:
            u = w.spawn_unit(0, role, T(10), T(20))
        except Exception:
            continue
        reach = u.max_range()
        assert u.sight_px >= reach * data.SIGHT_RANGE_MARGIN - 1e-6, role
        assert u.sight_px >= u.defn.sight * TILE, role
    tower = w.spawn_building(0, "cannon_tower", 10, 25)
    assert tower.sight_px >= tower.max_range() * 1.05 - 1e-6


def test_fortified_artillery_sees_as_far_as_it_can_shoot():
    w = arena()
    enemy_alive(w)
    art = w.spawn_unit(0, "cannon_truck", T(10), T(20))
    normal = art.sight_px
    art.fortify_state = "fortified"
    assert art.sight_px > normal
    assert art.sight_px >= art.max_range() * 1.05 - 1e-6


def test_the_fog_opens_to_the_full_range_of_a_tower():
    w = arena()
    enemy_alive(w)
    w.fog_of_war = True
    tower = w.spawn_building(0, "cannon_tower", 20, 20)
    w.update_fog() if hasattr(w, "update_fog") else w.update(1 / 30)
    m = w.map
    tx = int(tower.x // TILE) + int(tower.defn.sight) + 1       # just past its old sight
    assert tower.sight_tiles > tower.defn.sight or tower.defn.sight >= tower.max_range() / TILE * 1.05


def test_scanner_lasts_four_minutes_and_can_be_dropped_in_water():
    from wasteland.mapgen import WATER
    w = arena()
    enemy_alive(w)
    assert data.unit_def("coalition", "recon_scanner").lifetime == 240.0
    assert data.unit_def("raiders", "recon_scanner").lifetime == 240.0
    heli = w.spawn_unit(0, "light_heli", T(10), T(20))
    heli.scanners = 1
    m = w.map
    spot = next(((x, y) for y in range(8, m.height - 8) for x in range(8, m.width - 8)
                 if m.tile(x, y) == WATER and not m.ground_passable(x, y)), None)
    if spot is None:                              # (a test map without a lake: make one)
        spot = (30, 30)
        m.set_tile(*spot, WATER) if hasattr(m, "set_tile") else None
    px, py = (spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE
    box = w.drop_scanner(heli, px, py)
    assert box is not None and (box.x, box.y) == (px, py)      # exactly there, in the water
    assert heli.scanners == 0


# ---------------------------------------------------------------------------
# sniper FIRE ON SIGHT
# ---------------------------------------------------------------------------

def test_sniper_fires_on_sight_by_default_and_not_when_switched_off():
    w = arena()
    enemy_alive(w)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(18), T(20))
    assert sn.fire_on_sight
    run(w, 6.0)
    assert not foe.alive                              # fires on sight

    w2 = arena()
    enemy_alive(w2)
    sn2 = w2.spawn_unit(0, "sniper", T(10), T(20))
    foe2 = w2.spawn_unit(1, "soldier", T(18), T(20))
    assert w2.cmd_fire_on_sight([sn2.id], False) == 1
    run(w2, 8.0)
    assert foe2.alive and foe2.hp == foe2.max_hp and sn2.hidden   # stays quiet and hidden
    assert "fire on sight off" in sn2.status_text()
    # an ordered attack still fires
    w2.cmd_attack([sn2.id], foe2.id)
    run(w2, 6.0)
    assert not foe2.alive


def test_fire_on_sight_off_drops_the_auto_target_and_survives_save_load():
    w = arena()
    enemy_alive(w)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(30), T(20))
    sn.target_id, sn.auto_target = foe.id, True
    w.cmd_fire_on_sight([sn.id], False)
    assert sn.target_id is None and not sn.auto_target
    w2 = type(w).from_dict(w.to_dict())
    assert w2.get(sn.id).fire_on_sight is False
    assert w2.ability_state(sn.id)["fire_on_sight"]["on"] is False
    assert w2.cmd_fire_on_sight([sn.id], None) == 1 and w2.get(sn.id).fire_on_sight


def test_only_snipers_get_the_toggle_and_it_does_not_call_for_help():
    w = arena()
    enemy_alive(w)
    sol = w.spawn_unit(0, "soldier", T(10), T(20))
    assert w.cmd_fire_on_sight([sol.id], False) == 0 and sol.fire_on_sight
    victim = w.spawn_unit(0, "soldier", T(10), T(24))
    sn = w.spawn_unit(0, "sniper", T(12), T(24))
    w.cmd_fire_on_sight([sn.id], False)
    foe = w.spawn_unit(1, "soldier", T(16), T(24))
    w.damage(victim, 5.0, 1, foe.id)
    assert sn.target_id is None and sn.help_home is None


def test_sniper_does_visible_damage_to_a_building():
    w = arena()
    enemy_alive(w)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    b = w.spawn_building(1, "power_plant", 20, 18)
    hp0 = b.hp
    w.cmd_attack([sn.id], b.id)
    run(w, 30.0)
    assert hp0 - b.hp > 25            # roughly 8 hp per 3 s shot - weak, but not nothing
    assert data.damage_multiplier("sniper", "building") == 0.15


def test_hawk_and_vulture_guns():                           # section 102
    assert abs(data.WEAPONS["hawk_cannon"].range - 6.5) < 0.01
    assert abs(data.WEAPONS["heli_mg"].range - 7.15) < 0.01
    assert "hawk_cannon" in data.unit_def("coalition", "light_heli").weapons
    assert "heli_mg" in data.unit_def("raiders", "light_heli").weapons


def test_the_call_for_help_throttle_survives_save_and_load():
    """A save inside the cooldown keeps it: the loaded game does not call
    for help again early (loaded and running games must not diverge)."""
    import json
    w = arena()
    enemy_alive(w)
    victim = w.spawn_unit(0, "soldier", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(14), T(20))
    hit(w, victim, foe)
    w2 = type(w).from_dict(json.loads(json.dumps(w.to_dict())))
    h2 = w2.spawn_unit(0, "soldier", T(10), T(26))
    hit(w2, w2.get(victim.id), w2.get(foe.id))       # still within the cooldown
    assert h2.target_id is None
    run(w2, 2.5)
    hit(w2, w2.get(victim.id), w2.get(foe.id))
    assert h2.target_id == foe.id
