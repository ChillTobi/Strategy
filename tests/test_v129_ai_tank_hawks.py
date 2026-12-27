"""The hard Coalition AI arms its Hawks with tank rockets (docs/ARCHITECTURE.md section 129)."""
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


@pytest.mark.parametrize("diff", ["easy", "normal"])
def test_easy_and_normal_play_as_before(diff):
    assert not PROFILES[diff]["tank_hawks"]
    w, ai, pad, birds = base(diff)
    seen(ai, heavy=8)
    assert ai._tank_hawks(6) == 0
    w.players[0].upgrades.clear()
    assert "tank_destroyer" not in ai._wanted_upgrades()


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
    w.players[0].upgrades.append("drill_improvement")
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
