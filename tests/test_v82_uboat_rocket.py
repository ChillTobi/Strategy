"""Section 82: the larger U-Boat, its deck rocket and sounds; the gunship's home base."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data, gunship, models, sound
from wasteland.settings import SIM_DT, TILE
from tests.test_v3_air import arena, run, run_until
from tests.test_v51_corvette_uboat_mines import _sea, _ship, _world


def _surfaced(w, sub):
    w.complete_research(sub.owner, "deck_rocket")       # (section 100)
    w.cmd_dive([sub.id])
    for _ in range(int(3 / SIM_DT)):
        w.update(SIM_DT)
    assert sub.sub_state == "surf"


def test_the_uboat_is_30_percent_larger_and_carries_a_deck_rocket():
    ub = data.unit_def("raiders", "u_boat")
    assert ub.radius == 21 and models.U_BOAT_SCALE == 1.3
    assert tuple(ub.weapons) == ("torpedo", "sub_rocket")
    r = data.WEAPONS["sub_rocket"]
    art = data.WEAPONS["truck_cannon"]
    assert r.targets_ground and r.targets_air and r.surface_only and r.boost > 0
    assert r.range >= art.range and abs(r.range - data.WEAPONS["gunship_cannon"].range) < 1e-6


def test_the_rocket_is_only_fired_on_the_surface_at_ground_and_air():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    tank = w.spawn_unit(1, "heavy", sub.x + 9 * TILE, sub.y)
    heli = w.spawn_unit(1, "light_heli", sub.x - 8 * TILE, sub.y - 3 * TILE)
    for e in (tank, heli):
        e.hold_fire = True
    assert not sub.can_attack(tank) and not sub.can_attack(heli)      # submerged
    assert w.find_target(sub) is None
    _surfaced(w, sub)
    assert sub.can_attack(tank) and sub.can_attack(heli)
    hp = tank.hp
    climbs = set()
    top = 0.0
    for _ in range(int(25 / SIM_DT)):
        w.update(SIM_DT)
        for p in w.projectiles:
            if p.weapon_id == "sub_rocket":
                top = max(top, p.z)
                if p.boost_t > 0:
                    climbs.add((round(p.x), round(p.y), p.shooter_id))
    assert top > 80                         # it climbs high before it turns
    assert len({c[:2] for c in climbs}) <= 3     # ... straight up: no sideways move meanwhile
    assert not heli.alive or heli.hp < heli.max_hp
    assert tank.hp < hp


def test_a_rocket_in_its_climb_survives_a_save():
    w = _world("raiders")
    a, = _sea(w, 1)
    sub = _ship(w, "u_boat", 0, *a)
    tank = w.spawn_unit(1, "heavy", sub.x + 9 * TILE, sub.y)
    tank.hold_fire = True
    _surfaced(w, sub)
    assert run_until(w, lambda: any(p.boost_t > 0 for p in w.projectiles), 20)
    from wasteland.world import World
    w2 = World.from_dict(w.to_dict())
    assert any(p.boost_t > 0 for p in w2.projectiles)


def test_the_uboat_has_its_own_sounds():
    ub = data.unit_def("raiders", "u_boat")
    assert sound._loop_of(ub, "u_boat") == sound.SUB_LOOP != sound.SHIP_LOOP
    # section 83.4: the Corvette keeps its diesel; the tanker mixes diesel and water
    assert sound._loop_of(data.unit_def("coalition", "corvette"), "corvette") == sound.SHIP_LOOP
    assert data.unit_def("coalition", "corvette").armor == "heavy"
    assert sound._loop_of(data.unit_def("coalition", "oil_tanker"), "oil_tanker") == \
        sound.TANKER_LOOP
    recipes = sound.recipes() if hasattr(sound, "recipes") else sound._recipes()
    for name in (sound.SUB_LOOP, "sub_ping", "sub_dive", "sub_surface"):
        assert name in recipes
    assert sound.SUB_LOOP not in sound._REV_OF_LOOP        # no ship's horn


def test_a_gunship_keeps_the_airfield_it_was_built_at():
    w = arena()
    w.spawn_building(0, "power_plant", 50, 50)
    home = w.spawn_building(1, "airfield", 10, 10)
    other = w.spawn_building(1, "airfield", 30, 10)
    w.players[1].oil = 9000
    g = w.spawn_unit(1, "gunship", home.x, home.y)
    gunship.on_spawn(w, g, home)
    w.cmd_move([g.id], other.x, other.y + 6 * TILE)       # circles right next to the other one
    assert run_until(w, lambda: g.gs_state == gunship.AIR, 30)
    run(w, 6)
    w.cmd_land([g.id]) if hasattr(w, "cmd_land") else gunship.cmd_land(w, g)
    assert g.gs_home == home.id
    run(w, 2)
    assert g.gs_home == home.id and g.gs_state != gunship.AIR
    # its home is destroyed while it is in the air: now it takes the other airfield
    w.kill(home)
    run(w, 1)
    assert g.alive and g.gs_home == other.id
