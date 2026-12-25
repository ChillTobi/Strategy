"""Artillery vs mountains, the Raiders' dozer blade, the Hawk tank destroyer mode."""
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from tests.test_v3_air import T, arena, run
from tests.test_world import set_tiles
from wasteland import data
from wasteland.mapgen import MOUNTAIN
from wasteland.settings import TILE


# -- artillery cannot fire over mountains -------------------------------------------------

def _ridge(w, tx=24):
    set_tiles(w, [(tx, y) for y in range(10, 40)], MOUNTAIN)


def test_lobbed_weapons_are_blocked_by_a_mountain_but_not_a_marked_target():
    w = arena()
    _ridge(w)
    gun = w.spawn_unit(0, "cannon_truck", T(20), T(25))
    lob = [x for x in gun.weapons if x.indirect][0]
    assert w.line_blocked(gun, lob, T(27), T(25), None, marked=False) is True
    assert w.line_blocked(gun, lob, T(27), T(25), None, marked=True) is False
    # no mountain in between: clear
    assert w.line_blocked(gun, lob, T(22), T(25), None, marked=False) is False


def test_artillery_behind_a_ridge_does_not_pick_a_target_over_it():
    w = arena()
    _ridge(w)
    gun = w.spawn_unit(0, "cannon_truck", T(21), T(25))
    foe = w.spawn_unit(1, "heavy", T(26), T(25))
    foe.hold_fire = True
    hp = foe.hp
    run(w, 8)
    assert foe.hp == hp                      # the ridge is in the way
    assert w.find_target(gun) is None


def test_artillery_hits_the_same_target_without_the_ridge():
    w = arena()
    gun = w.spawn_unit(0, "cannon_truck", T(21), T(25))
    foe = w.spawn_unit(1, "heavy", T(26), T(25))
    foe.hold_fire = True
    hp = foe.hp
    run(w, 8)
    assert foe.hp < hp


def test_direct_fire_is_not_affected_by_mountains_rule():
    # (direct fire only has the wall rule: a mountain is not a wall)
    w = arena()
    gun = w.spawn_unit(0, "heavy", T(24), T(25))
    direct = gun.weapons[0]
    assert not direct.indirect
    _ridge(w, 26)
    assert w.line_blocked(gun, direct, T(30), T(25), None) is False


# -- Raiders: dozer blade -----------------------------------------------------------------

def _blade_world():
    w = arena()
    w.players[1].upgrades.append("dozer_blade")
    w._apply_all_upgrades()
    return w


def test_dozer_blade_is_raiders_only_and_researched_at_the_science_center():
    assert data.upgrade_def("raiders", "dozer_blade").available is True
    assert data.upgrade_def("coalition", "dozer_blade").available is False
    assert "dozer_blade" in data.building_def("raiders", "science_center").researches
    assert data.upgrade_def("raiders", "dozer_blade").roles == ("heavy",)


def test_front_shots_do_60_percent_less_damage_with_the_blade():
    w = _blade_world()
    crawler = w.spawn_unit(1, "heavy", T(30), T(30))
    crawler.angle = 0.0                                   # facing east
    front = w.spawn_unit(0, "soldier", T(34), T(30))    # east: in front
    back = w.spawn_unit(0, "soldier", T(26), T(30))     # west: behind
    hp = crawler.hp
    w.damage(crawler, 100.0, 0, front.id)
    assert abs((hp - crawler.hp) - 100.0 * 0.4 * crawler.upgrade_armor) < 1e-6
    hp = crawler.hp
    w.damage(crawler, 100.0, 0, back.id)
    assert abs((hp - crawler.hp) - 100.0 * crawler.upgrade_armor) < 1e-6
    assert crawler.plated


def test_no_blade_no_protection():
    w = arena()
    crawler = w.spawn_unit(1, "heavy", T(30), T(30))
    crawler.angle = 0.0
    front = w.spawn_unit(0, "soldier", T(34), T(30))
    hp = crawler.hp
    w.damage(crawler, 100.0, 0, front.id)
    assert abs((hp - crawler.hp) - 100.0) < 1e-6
    assert not crawler.plated


# -- Hawk tank destroyer -------------------------------------------------------------------

def _hawk_on_pad(upgrade=True):
    w = arena()
    if upgrade:
        w.players[0].upgrades.append("tank_destroyer")
        w._apply_all_upgrades()
    hp = w.spawn_building(0, "heliport", 20, 20)
    hp.complete = True
    h = w.spawn_unit(0, "light_heli", T(22), T(22))
    w.cmd_land([h.id], hp.id)
    run(w, 12)
    return w, hp, h


def test_the_heliport_researches_the_tank_destroyer_kit():
    assert "tank_destroyer" in data.building_def("coalition", "heliport").researches
    assert data.upgrade_def("coalition", "tank_destroyer").unlocks == ("td",)


def test_the_tank_destroyer_kit_is_hawk_only_not_the_vulture():
    assert data.upgrade_available("coalition", "tank_destroyer")
    assert not data.upgrade_available("raiders", "tank_destroyer")
    assert "tank_destroyer" not in data.building_def("raiders", "heliport").researches
    assert "tank_destroyer" in data.building_def("coalition", "heliport").researches
    w = arena()
    w.players[1].upgrades.append("tank_destroyer")      # even a forced upgrade does nothing
    w._apply_all_upgrades()
    v = w.spawn_unit(1, "light_heli", T(20), T(20))
    ok, reason = w.can_td_mode(v.id, True)
    assert not ok and "Raiders" in reason


def test_switching_needs_the_upgrade_and_a_pad():
    w, hp, h = _hawk_on_pad(upgrade=False)
    ok, reason = w.can_td_mode(h.id, True)
    assert not ok and "first" in reason
    w2, hp2, h2 = _hawk_on_pad(upgrade=True)
    assert w2.can_td_mode(h2.id, True)[0]
    # airborne and far from a pad: refused
    h3 = w2.spawn_unit(0, "light_heli", T(50), T(50))
    assert not w2.can_td_mode(h3.id, True)[0]


def test_tank_destroyer_mode_swaps_the_gun_for_ten_ground_rockets():
    w, hp, h = _hawk_on_pad()
    assert h.ammo == h.ammo_max == 40
    assert w.cmd_td_mode([h.id], True) == 1
    assert h.td and [x.id for x in h.weapons] == ["td_rocket"]
    assert not any(x.targets_air for x in h.weapons)
    assert h.ammo_max == data.TD_AMMO == 10
    assert h.scanner_max(w) == 0                       # no recon drop in this mode
    run(w, 25)
    assert h.ammo == 10                                # reloaded on the pad
    # and back to the chin gun
    assert w.cmd_td_mode([h.id], False) == 1
    assert not h.td and h.weapons[0].id == "hawk_cannon"
    run(w, 25)
    assert h.ammo == h.ammo_max == 40


def test_tank_destroyer_does_not_shoot_aircraft():
    w, hp, h = _hawk_on_pad()
    w.cmd_td_mode([h.id], True)
    run(w, 25)
    foe = w.spawn_unit(1, "light_heli", h.x + 3 * TILE, h.y)
    assert not h.can_attack(foe)


def test_designated_targets_take_more_and_are_reached_from_further():
    w, hp, h = _hawk_on_pad()
    w.cmd_td_mode([h.id], True)
    run(w, 25)
    foe = w.spawn_unit(1, "heavy", h.x + 12 * TILE, h.y)
    sn = w.spawn_unit(0, "sniper", foe.x - 6 * TILE, foe.y)
    base = h.reach_vs(w, foe)
    assert abs(base - h.weapons[0].range_px) < 1.0
    assert w.cmd_designate(sn.id, foe.id)
    assert h.td_designated(w, foe)
    assert abs(h.reach_vs(w, foe) - 1.5 * base) < 1.0
    n = len(w.projectiles)
    w.fire(h, h.weapons[0], foe)
    p = w.projectiles[n]
    assert abs(p.damage - h.weapons[0].damage * 1.2) < 1e-6


def test_td_mode_is_saved_and_loaded():
    w, hp, h = _hawk_on_pad()
    w.cmd_td_mode([h.id], True)
    run(w, 25)
    d = h.to_dict()
    from wasteland.entities import Unit
    u = Unit.from_dict(d)
    assert u.td and [x.id for x in u.weapons] == ["td_rocket"] and u.ammo_max == 10


def test_the_info_panel_and_the_model_show_the_rockets_not_the_chin_gun():
    from wasteland import hud, models
    from wasteland.view import WorldRenderer
    w, hp, h = _hawk_on_pad()
    d = h.defn
    assert "Auto Cannon" in hud.weapon_text(d, tuple(x.id for x in h.weapons))
    assert w.cmd_td_mode([h.id], True) == 1
    text = hud.weapon_text(d, tuple(x.id for x in h.weapons))
    assert "Tank Rocket" in text and "Auto Cannon" not in text
    assert hud.weapon_text(d) == hud.weapon_text(d, d.weapons)     # the build-menu text is unchanged
    # the model: the chin gun comes off, rocket pods go on
    um = models.unit_model("coalition", "light_heli")
    assert "td" in um.variants
    view = WorldRenderer.__new__(WorldRenderer)      # (no screen needed for this)
    view.world, view.anim_time = w, 0.0
    assert view._body_variant(h) == "td"
    w.cmd_td_mode([h.id], False)
    assert view._body_variant(h) == ""
