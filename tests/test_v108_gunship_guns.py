"""Section 108: the Gunship's cannon and gatling pick their own targets."""
import json
import os
from collections import Counter

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, gunship
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World
from tests.test_v3_air import arena, T
from tests.test_v71_airfield_gunship import field


def battle(foes, attack=None):
    w = arena()
    _af, g = field(w)
    out = {}
    for i, role in enumerate(foes):
        x, y = 20 + 3 * (i % 3), 20 + 3 * (i // 3)
        if role in ("power_plant", "barracks"):
            e = w.spawn_building(0, role, x, y)
        else:
            e = w.spawn_unit(0, role, T(x), T(y))
            e.weapons, e.cooldowns = [], []
        e.hp = e.max_hp = 10 ** 6
        out[role] = e
    g.gs_state, g.x, g.y, g.z = gunship.AIR, T(26), T(20), float(data.HELI_ALTITUDE)
    if attack:
        w.cmd_attack([g.id], out[attack].id)
    else:
        w.cmd_move([g.id], T(21), T(21))
    return w, g, out


def shots(w, g, out, secs=2.8):
    """(weapon, role) -> number of shots, by the target each gun is on (2.8 s: then the
    circle carries the first target out of reach)."""
    n = Counter()
    role = {e.id: r for r, e in out.items()}
    for _ in range(int(0.2 / SIM_DT)):      # (the guns look for targets every few ticks)
        w.update(SIM_DT)
    w.drain_events()
    for _ in range(int(secs / SIM_DT)):
        w.update(SIM_DT)
        ids = dict(zip((x.id for x in g.weapons), g.gs_guns))
        for e in w.drain_events():
            if e.get("type") == "shot" and e.get("id") == g.id:
                n[e["weapon"], role.get(ids.get(e["weapon"]))] += 1
    return n


@pytest.mark.parametrize("big", ["heavy", "ifv", "power_plant"])
@pytest.mark.parametrize("small", ["soldier", "patrol_jeep"])
def test_cannon_on_the_big_target_gatling_on_the_small_one(big, small):
    w, g, out = battle([big, small])
    n = shots(w, g, out)
    assert set(n) == {("gunship_cannon", big), ("gunship_gatling", small)}, n


def test_both_guns_share_the_only_target():
    for role in ("soldier", "heavy"):
        w, g, out = battle([role])
        n = shots(w, g, out)
        assert set(n) == {("gunship_cannon", role), ("gunship_gatling", role)}


def test_an_ordered_target_is_shot_by_the_gun_made_for_it():
    w, g, out = battle(["heavy", "power_plant", "soldier"], attack="heavy")
    assert set(shots(w, g, out)) == {("gunship_cannon", "heavy"), ("gunship_gatling", "soldier")}


def test_ships_are_for_the_cannon():
    ship = type("E", (), {"kind": "unit", "defn": data.unit_def("coalition", "corvette")})()
    assert gunship._cannon_target(ship)


def test_30_percent_of_the_shells_at_infantry_fly_wide():
    w, g, out = battle(["soldier", "heavy"])
    cannon = data.WEAPONS["gunship_cannon"]
    for role, lo, hi in (("soldier", 0.25, 0.35), ("heavy", 0.0, 0.0)):
        e, wide = out[role], 0
        for _ in range(3000):
            w.projectiles.clear()
            w.fire(g, cannon, e)
            p = w.projectiles[-1]
            wide += abs(p.tx - e.x) + abs(p.ty - e.y) > TILE
        assert lo <= wide / 3000 <= hi


def test_a_save_in_the_fight_plays_on_the_same():
    w, g, out = battle(["heavy", "soldier"])
    shots(w, g, out, 3.0)
    assert len(g.gs_guns) == 2
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.get(g.id).gs_guns == g.gs_guns
