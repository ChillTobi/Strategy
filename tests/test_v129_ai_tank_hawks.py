"""The Coalition AI (normal, hard) arms its Hawks with tank rockets (docs/ARCHITECTURE.md section 129)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from wasteland.ai import PROFILES, AIController
from wasteland.settings import SIM_DT, TILE

from test_v3_air import arena, run


def base(diff="hard", hawks=3, kit=True, pid=0):
    """A base with a heliport and ``hawks`` Hawks far from it; its AI."""
    w = arena()
    w.spawn_building(pid, "main_building", 6, 6)
    w.spawn_building(pid, "power_plant", 12, 6)
    w.spawn_building(pid, "science_center", 6, 12)
    pad = w.spawn_building(pid, "heliport" if pid == 0 else "airfield", 14, 14)
    if kit:
        w.players[pid].upgrades.append("tank_destroyer")
        w._apply_all_upgrades()
    birds = [w.spawn_unit(pid, "light_heli", (26 + 2 * i) * TILE, 26 * TILE) for i in range(hawks)]
    ai = AIController(w, pid, diff)
    ai.strict = True
    w.players[pid].oil = 20000.0
    return w, ai, pad, birds


def seen(ai, **roles):
    """The AI remembers these enemy units."""
    n = 9000
    ai.seen_units.clear()
    for role, count in roles.items():
        for _ in range(count):
            n += 1
            ai.seen_units[n] = [role, ai.world.time, 40 * TILE, 40 * TILE, "raiders", 1]


# -- how many ------------------------------------------------------------------------------
def test_tank_rockets_only_where_there_are_vehicles_to_shoot_at():
    w, ai, _pad, _b = base()
    assert ai._tank_hawks(6) == 0                       # (nothing seen yet)
    seen(ai, soldier=8)
    assert ai._tank_hawks(6) == 0                       # wasted on infantry
    seen(ai, heavy=5, soldier=3)
    assert ai._tank_hawks(6) == 4                       # two thirds: the rest keeps the chin gun
    few = ai._tank_hawks(6)
    seen(ai, heavy=5, soldier=3, light_heli=3)
    assert ai._tank_hawks(6) < few                      # somebody has to shoot at aircraft
    seen(ai, heavy=4, light_heli=4)
    assert ai._tank_hawks(6) == 0


@pytest.mark.parametrize("diff,share", [("easy", 0), ("normal", 3), ("hard", 4)])
def test_easy_plays_as_before_and_normal_arms_fewer(diff, share):
    assert bool(PROFILES[diff]["tank_hawks"]) == bool(share)
    w, ai, pad, birds = base(diff)
    seen(ai, heavy=8)
    assert ai._tank_hawks(6) == share
    w.players[0].upgrades.clear()
    assert ("tank_destroyer" in ai._wanted_upgrades()) == bool(share)


# -- the kit -------------------------------------------------------------------------------
def test_the_kit_is_wanted_with_two_hawks_and_enemy_vehicles():
    w, ai, _pad, birds = base(kit=False)
    assert "tank_destroyer" not in ai._wanted_upgrades()
    seen(ai, heavy=6)
    assert "tank_destroyer" in ai._wanted_upgrades()
    for b in birds[1:]:
        w.damage(b, 1e6)
    assert "tank_destroyer" not in ai._wanted_upgrades()


def test_the_raiders_never_want_it():
    w, ai, _pad, _b = base(kit=False, pid=1)
    ai.seen_units[9001] = ["heavy", w.time, 0.0, 0.0, "coalition", 0]
    assert ai.faction == "raiders" and "tank_destroyer" not in ai._wanted_upgrades()


def test_the_kit_does_not_wait_for_the_cruise_missile():
    w, ai, pad, _b = base(kit=False)
    w.players[0].upgrades.append("recon_drop")
    w.time = PROFILES["hard"]["launcher_after"] + PROFILES["hard"]["launcher_wait"] + 5.0
    own = w.buildings_of(0)
    assert ai._launcher_first(own)
    ai._manage_research(own)
    assert not any(b.research for b in own)             # (dearer upgrades wait as before)
    seen(ai, heavy=6)
    ai._manage_research(own)
    assert pad.research and [b.id for b in own if b.research] == [pad.id]


# -- the switch ----------------------------------------------------------------------------
def think(w, ai, seconds):
    for i in range(int(seconds / SIM_DT)):
        if i % 15 == 0:
            ai._manage_hawks([u for u in w.units_of(0) if u.alive])
        w.update(SIM_DT)


def test_a_hawk_that_comes_to_rearm_leaves_with_tank_rockets():
    w, ai, pad, birds = base(hawks=1)
    seen(ai, heavy=6)
    h = birds[0]
    think(w, ai, 3)
    assert not h.td and h.order == "idle"               # (it is not called home for that)
    h.ammo = 0
    think(w, ai, 45)
    assert h.td and h.ammo == data.TD_AMMO and h.order == "idle"
    foe = w.spawn_unit(1, "heavy", h.x + 3 * TILE, h.y)
    assert ai._best_target(h, [foe]) is foe
    bird = w.spawn_unit(1, "light_heli", h.x + 2 * TILE, h.y)
    assert ai._best_target(h, [bird]) is None           # (the rockets do not hit aircraft)


def test_they_change_back_when_the_enemy_flies_and_not_to_and_fro():
    w, ai, pad, birds = base(hawks=3)
    seen(ai, heavy=6)
    for h in birds:
        h.apply_td(True)
        h.ammo = 0
    think(w, ai, 90)
    assert sum(h.td for h in birds) == 3                # one more than wanted (2) may stay
    seen(ai, light_heli=6)
    for h in birds:
        h.ammo = 0
    think(w, ai, 120)
    assert sum(h.td for h in birds) <= 1
    assert all(h.ammo > 0 for h in birds)


def test_forgetting_the_enemy_is_no_reason_to_change_back():
    w, ai, pad, birds = base(hawks=4)
    px, py = pad.pad_point()
    for i, h in enumerate(birds):
        h.x, h.y = px + (i - 1.5) * TILE, py + 1.5 * TILE
        h.apply_td(True)
        h.ammo = data.TD_AMMO
    ai.seen_units.clear()                               # (a sandstorm: nobody in sight for 150 s)
    think(w, ai, 5)
    assert all(h.td and h.ammo == data.TD_AMMO for h in birds)


def test_full_hawks_change_one_after_the_other_and_not_in_a_fight():
    w, ai, pad, birds = base(hawks=4)
    px, py = pad.pad_point()
    for i, h in enumerate(birds):
        h.x, h.y = px + (i - 1.5) * TILE, py + 1.5 * TILE
    seen(ai, heavy=6)
    foe = w.spawn_unit(1, "heavy", 60 * TILE, 60 * TILE)
    ai.threats = [foe.id]
    think(w, ai, 3)
    assert not any(h.td for h in birds)
    ai.threats = []
    worst = 0
    for _ in range(int(80 / SIM_DT)):
        if _ % 15 == 0:
            ai._manage_hawks(list(birds))
        w.update(SIM_DT)
        worst = max(worst, sum(h.ammo <= 0 for h in birds))
    assert worst == 1 and sum(h.td for h in birds) == 3


def test_an_empty_hawk_in_the_open_goes_to_rearm():
    w, ai, pad, birds = base(hawks=1)
    seen(ai, heavy=6)
    h = birds[0]
    h.apply_td(True)
    h.ammo = 0
    w.cmd_land_at([h.id], h.x, h.y)
    run(w, 10)
    assert h.order == "land" and h.rearm_state == "field"
    think(w, ai, 60)
    assert h.ammo == data.TD_AMMO


def test_tank_rockets_do_not_fly_at_aircraft_over_the_base():
    w, ai, pad, birds = base(hawks=2)
    birds[0].apply_td(True)
    birds[0].ammo = data.TD_AMMO
    hq = w.buildings_of(0)[0]
    foe = w.spawn_unit(1, "light_heli", hq.x + 4 * TILE, hq.y)
    ai.staging = (hq.x, hq.y)
    ai.threats, ai.threat_pos = [foe.id], (foe.x, foe.y)
    ai._defend(list(birds))
    assert birds[0].order == "idle" and birds[1].order == "attack"
    tank = w.spawn_unit(1, "heavy", hq.x + 5 * TILE, hq.y)
    ai.threats.append(tank.id)
    ai._defend(list(birds))
    assert birds[0].order == "attack" and birds[0].target_id == tank.id


def test_mortar_posts_are_out_of_the_nuclear_plants_zone():
    from wasteland.world import World
    w = World(3, "medium", difficulty="hard")
    ai = AIController(w, 1, "hard")
    _sid, cx, cy, r, _core = w._rad_zones[0]
    bx, by = ai._base_centre()
    found = 0
    for dx in range(-12, 13, 3):
        for dy in range(-12, 13, 3):
            post = ai._mortar_post("atk", (cx + dx * TILE, cy + dy * TILE))
            if post is not None:
                found += 1
                assert w.radiation_at(post[0], post[1], False) == 0
    assert found > 20


# -- the second harvester before the first attack ------------------------------------------
def opening(diff, harvesters=1, factory=True):
    """Shortly before the first attack: too small an army, harvesters missing."""
    w = arena()
    for i, role in enumerate(("main_building", "power_plant", "refinery", "barracks")):
        w.spawn_building(0, role, 6 + 5 * i, 6)
    if factory:
        w.spawn_building(0, "vehicle_factory", 6, 14)
    w.spawn_unit(0, "bulldozer", 20 * TILE, 20 * TILE)
    for i in range(harvesters):
        w.spawn_unit(0, "harvester", (22 + 2 * i) * TILE, 20 * TILE)
    ai = AIController(w, 0, diff)
    ai.strict = True
    ai._wanted_harvesters = lambda: 4
    ai._military_urgent = lambda: True
    w.update(SIM_DT)
    return w, ai


def orders(w):
    return [q["role"] for b in w.buildings_of(0) for q in b.queue]


@pytest.mark.parametrize("diff,saves", [("easy", False), ("normal", True), ("hard", True)])
def test_the_second_harvester_is_saved_for_before_the_first_attack(diff, saves):
    w, ai = opening(diff)
    price = data.unit_def("coalition", "harvester").cost
    w.players[0].oil = price - 1.0
    ai._think_production()
    assert bool(orders(w)) == (not saves), orders(w)
    assert ai._harvester_first(w.buildings_of(0)) == saves
    w.players[0].oil = float(price)                     # with the oil in hand all buy it at once
    ai._think_production()
    assert "harvester" in orders(w), orders(w)
    assert not ai._harvester_first(w.buildings_of(0))   # one is on the way


def test_nothing_waits_for_a_harvester_with_two_or_in_a_fight_or_without_a_factory():
    w, ai = opening("hard", harvesters=2)
    w.players[0].oil = 400.0
    assert not ai._harvester_first(w.buildings_of(0))
    ai._think_production()
    assert orders(w) and "harvester" not in orders(w)
    w, ai = opening("hard")
    ai.threat_t = ai.time
    assert not ai._harvester_first(w.buildings_of(0))
    w, ai = opening("hard", factory=False)
    assert not ai._harvester_first(w.buildings_of(0))
