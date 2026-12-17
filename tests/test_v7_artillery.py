"""Artillery rework (ARCHITECTURE.md section 13, G1-G5, K1, K2).

The Coalition "Cannon Truck" is now the "Artillery" and needs a Com Station;
sniper marks stay until replaced / cleared / the sniper dies; range rings
around a mark; the fortified artillery's minimum range (dead zone); FIRE AT
MARK bombardment (imprecise, hits everyone, until stopped); the heavy tank
needs a Science Center; the sniper's longer range.  Save games of all that.
"""
import json
import math

import pytest

from wasteland import data
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import FORTIFY_FIRST_REASON, MARK_RANGE_REASON, MIN_RANGE_REASON, World


def arena(fog=False, seed=11, size="small", factions=None):
    """Empty world (no start entities) whose terrain is flattened to DIRT."""
    w = World(seed, size, fog_of_war=fog, _empty=True)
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


def run_until(w, cond, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        if cond():
            return True
    return False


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


def keep_alive(w):
    """Far away buildings of both players so that nobody wins by accident."""
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)


def fortified(w, role, x, y, pid=0):
    u = w.spawn_unit(pid, role, x, y)
    assert w.cmd_fortify([u.id], True) == 1
    run(w, u.defn.fortify.deploy_time + 0.1)
    assert u.fortified
    return u


def roundtrip(w):
    return World.from_dict(json.loads(json.dumps(w.to_dict())))


def marked(w, sniper_xy=(T(30), T(20)), at=(T(40), T(20))):
    """A Coalition sniper with a mark at ``at``; returns (sniper, mark)."""
    sniper = w.spawn_unit(0, "sniper", *sniper_xy)
    disarm(sniper)
    assert w.cmd_mark(sniper.id, *at)
    return sniper, w.mark_of(sniper.id)


# ---------------------------------------------------------------------------
# G1: the Artillery (cannon truck) and its Com Station prerequisite
# ---------------------------------------------------------------------------

def test_the_coalition_cannon_truck_is_called_artillery_and_needs_a_com_station():
    assert data.unit_def("coalition", "cannon_truck").name == "Artillery"
    assert data.unit_def("raiders", "cannon_truck").name == "Boomstick Truck"
    for faction in data.FACTIONS:
        d = data.unit_def(faction, "cannon_truck")
        assert "com_station" in d.prereqs
        assert "rtillery" in d.description
        for up in ("cannon_150mm", "trophy_system"):
            text = data.upgrade_def(faction, up).description
            assert "cannon truck" not in text.lower()
            # v8 (R7 / R8): only the Coalition has the artillery and the trophy
            # system, the Raiders' texts must not promise them
            assert ("artillery" in text.lower()) == (faction == "coalition")
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "vehicle_factory", 10, 10)
    ok, reason = w.can_produce(0, "cannon_truck")
    assert not ok and reason == "Requires " + data.building_def("coalition", "com_station").name
    w.spawn_building(0, "com_station", 20, 10)
    assert w.can_produce(0, "cannon_truck") == (True, "")


# ---------------------------------------------------------------------------
# K1 / K2: heavy tank needs a Science Center, longer sniper range
# ---------------------------------------------------------------------------

def test_the_heavy_tank_requires_a_science_center():
    w = arena()
    keep_alive(w)
    w.spawn_building(0, "vehicle_factory", 10, 10)
    for faction in data.FACTIONS:
        d = data.unit_def(faction, "heavy")
        assert "science_center" in d.prereqs
        assert data.building_def(faction, "science_center").name in d.description \
            or "{science_center}" in d.description
    ok, reason = w.can_produce(0, "heavy")
    assert not ok
    assert reason == "Requires " + data.building_def("coalition", "science_center").name
    w.spawn_building(0, "science_center", 20, 10)
    assert w.can_produce(0, "heavy") == (True, "")


def test_the_sniper_range_is_one_and_a_half_times_longer_and_its_sight_covers_it():
    rifle = data.WEAPONS["sniper_rifle"]
    assert rifle.range == pytest.approx(13.5)              # was 9 tiles
    d = data.unit_def("coalition", "sniper")
    assert d.sight >= rifle.range
    w = arena()
    keep_alive(w)
    sniper = w.spawn_unit(0, "sniper", T(10), T(20))
    foe = w.spawn_unit(1, "soldier", T(10) + 13 * TILE, T(20))
    disarm(foe)
    assert run_until(w, lambda: not foe.alive, 8.0)       # hit at 13 tiles
    # MARK reaches as far as the sniper sees
    assert w.can_mark(sniper.id, sniper.x + sniper.sight_px - 2, sniper.y)[0]
    assert not w.can_mark(sniper.id, sniper.x + sniper.sight_px + 2, sniper.y)[0]


# ---------------------------------------------------------------------------
# G2: marks stay
# ---------------------------------------------------------------------------

def test_a_mark_stays_until_replaced_cleared_or_its_sniper_dies():
    w = arena()
    keep_alive(w)
    sniper, m = marked(w)
    first = m["id"]
    assert m["placed"] == pytest.approx(w.time) and w.mark_by_id(first) is m
    run(w, 120.0)
    assert w.mark_by_id(first) is m and w.marks_of(0) == [m]
    st = w.ability_state(sniper.id)["mark"]
    assert st["active"] and st["permanent"] and st["id"] == first
    assert st["rings"] == w.mark_rings(m)
    # a new mark replaces it (new id)
    assert w.cmd_mark(sniper.id, T(38), T(24))
    assert w.mark_by_id(first) is None and len(w.marks) == 1
    second = w.mark_of(sniper.id)["id"]
    assert second != first
    # CLEAR MARK
    assert w.cmd_clear_mark(sniper.id) and w.marks == []
    assert not w.cmd_clear_mark(sniper.id)
    # the sniper's death takes its mark with it
    assert w.cmd_mark(sniper.id, T(38), T(24))
    w.damage(sniper, 9999, 1, None)
    assert not sniper.alive and w.marks == []


def test_marks_are_saved_and_old_saves_marks_become_permanent():
    w = arena()
    keep_alive(w)
    sniper, m = marked(w)
    w2 = roundtrip(w)
    m2 = w2.mark_of(sniper.id)
    assert m2 == m and w2.next_mark_id == w.next_mark_id
    # a save from before the rework: no ids, 30 s marks, no next_mark_id
    d = w.to_dict()
    d.pop("next_mark_id")
    d["marks"] = [{"pid": 0, "sniper": sniper.id, "x": T(40), "y": T(20),
                   "radius": 80.0, "until": w.time + 12.0}]
    w3 = World.from_dict(json.loads(json.dumps(d)))
    (m3,) = w3.marks
    assert m3["id"] >= 1 and w3.next_mark_id > m3["id"]
    assert m3["placed"] == pytest.approx(w.time - 18.0)
    run(w3, 30.0)
    assert w3.mark_of(sniper.id) is m3


# ---------------------------------------------------------------------------
# G3: range rings
# ---------------------------------------------------------------------------

def test_mark_rings_are_the_fortified_minimum_range_and_four_and_a_half_times_the_range():
    w = arena()
    keep_alive(w)
    _sniper, m = marked(w)
    d = data.unit_def("coalition", "cannon_truck")
    rng = data.WEAPONS[d.weapons[0]].range_px
    rings = w.mark_rings(m)
    f = d.fortify
    assert f.min_range_px == pytest.approx(4 * TILE)
    assert rings["outer"] == pytest.approx(rng * f.mark_range_mult)
    # v8 balance tweaks (R2): 3x -> 4.5x the normal range
    assert rings["outer"] == pytest.approx(4.5 * rng)
    # the inner ring keeps the scattered shells out of the dead zone (COMBAT-5);
    # it stays where it was before R2 (computed for the old 3x reach)
    r = m["radius"]
    ref = 3 * rng
    assert rings["inner"] == pytest.approx(
        (f.min_range_px + r) / (1.0 - r * f.mark_scatter / ref))
    assert rings["inner"] - r * (1 + f.mark_scatter * rings["inner"] / ref) \
        == pytest.approx(f.min_range_px)
    w.complete_research(0, "cannon_150mm")
    up = data.upgrade_def("coalition", "cannon_150mm")
    assert w.mark_rings(m)["outer"] == pytest.approx(4.5 * rng * up.range_mult)
    truck = w.spawn_unit(0, "cannon_truck", T(20), T(20))
    st = w.ability_state(truck.id)["bombard"]
    assert st["inner"] == pytest.approx(w.mark_rings(m)["inner"])
    assert st["outer"] == pytest.approx(4.5 * rng * up.range_mult)
    assert st["marks"] == 1 and not st["can"] and st["reason"] == FORTIFY_FIRST_REASON


# ---------------------------------------------------------------------------
# G4: the fortified artillery's dead zone
# ---------------------------------------------------------------------------

def test_fortified_artillery_cannot_hit_anything_inside_its_minimum_range():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(20), T(20))
    assert truck.has_min_range
    close = w.spawn_unit(1, "buggy", T(23), T(20))          # 3 tiles: dead zone
    disarm(close)
    run(w, 4.0)
    assert close.hp == close.max_hp and truck.target_id is None
    assert w.find_target(truck) is None
    w.drain_events()
    assert w.cmd_attack([truck.id], close.id) == 0
    assert of(w.drain_events(), "cannot_move")[0]["reason"] == MIN_RANGE_REASON
    assert w.cmd_attack_ground([truck.id], T(22), T(21)) == 0
    # outside the dead zone but within 1.5x range: it fires on its own
    far = w.spawn_unit(1, "buggy", T(27), T(20))
    disarm(far)
    assert run_until(w, lambda: far.hp < far.max_hp, 6.0)
    assert close.hp == close.max_hp
    # mobile again: no minimum range, it shoots the close one
    w.cmd_fortify([truck.id], False)
    run(w, truck.defn.fortify.deploy_time + 0.1)
    assert not truck.has_min_range
    w.cmd_attack([truck.id], close.id)
    assert run_until(w, lambda: close.hp < close.max_hp, 6.0)


def test_the_fortified_heavy_tank_keeps_no_minimum_range():
    w = arena()
    keep_alive(w)
    tank = fortified(w, "heavy", T(20), T(20))
    assert not tank.has_min_range and tank.ground_min_range() == 0.0
    foe = w.spawn_unit(1, "buggy", T(22), T(20))
    disarm(foe)
    assert run_until(w, lambda: foe.hp < foe.max_hp, 5.0)


# ---------------------------------------------------------------------------
# G5: FIRE AT MARK
# ---------------------------------------------------------------------------

def test_fire_at_mark_refusals_name_the_reason():
    w = arena()
    keep_alive(w)
    truck = w.spawn_unit(0, "cannon_truck", T(24), T(20))
    buggy = w.spawn_unit(0, "buggy", T(24), T(22))
    assert w.artillery_can_fire_at_mark(truck.id) == (False, "No mark")
    assert w.artillery_can_fire_at_mark(buggy.id) == (False, "Not artillery")
    sniper, m = marked(w)                                 # mark 16 tiles east
    assert w.artillery_can_fire_at_mark(truck.id) == (False, FORTIFY_FIRST_REASON)
    w.drain_events()
    assert w.cmd_fire_at_mark([truck.id, buggy.id]) == 0
    assert of(w.drain_events(), "cannot_move")[0]["reason"] == FORTIFY_FIRST_REASON
    w.cmd_fortify([truck.id], True)
    run(w, 3.2)
    assert w.artillery_can_fire_at_mark(truck.id, m["id"]) == (True, "")
    assert w.mark_for(truck.id) is m
    # too far (beyond the outer ring) and too close (inside the inner ring)
    far = fortified(w, "cannon_truck", T(40) - 28 * TILE, T(30))
    near = fortified(w, "cannon_truck", T(40) - 3 * TILE, T(21))
    for u in (far, near):
        assert w.artillery_can_fire_at_mark(u.id) == (False, MARK_RANGE_REASON)
    w.drain_events()
    assert w.cmd_fire_at_mark([far.id, near.id]) == 0
    assert of(w.drain_events(), "cannot_move")[0]["reason"] == MARK_RANGE_REASON
    # an enemy's mark is not ours to use
    assert w.artillery_can_fire_at_mark(truck.id, 999) == (False, "No mark")


def test_bombardment_lands_imprecisely_inside_the_mark_and_hits_everyone_there():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(26), T(20))     # 14 tiles from the mark
    sniper, m = marked(w)
    foe = w.spawn_unit(1, "heavy", T(40), T(20))
    own = w.spawn_unit(0, "heavy", T(41), T(21))
    disarm(foe, own)
    # the old rule is gone: nothing is shelled without an order
    run(w, 5.0)
    assert foe.hp == foe.max_hp and truck.order == "idle"
    assert w.cmd_fire_at_mark([truck.id]) == 1
    assert truck.order == "bombard" and truck.mark_id == m["id"]
    assert w.ability_state(truck.id)["bombard"]["mark"] == m["id"]
    evs = collect(w, 30.0)
    shots = of(evs, "shot")
    assert len(shots) >= 10
    spread = m["radius"] * (1.0 + truck.defn.fortify.mark_scatter)
    spots = {(round(s["tx"]), round(s["ty"])) for s in shots}
    assert len(spots) >= len(shots) - 1                    # never the same point twice
    for s in shots:
        assert math.hypot(s["tx"] - m["x"], s["ty"] - m["y"]) <= spread + 1e-6
    assert foe.hp < foe.max_hp and own.hp < own.max_hp     # friendly fire included
    assert truck.order == "bombard"                        # keeps going


@pytest.mark.parametrize("how", ["stop", "undeploy", "clear", "sniper_dies", "new_mark"])
def test_bombardment_ends_on_stop_undeploy_or_when_the_mark_is_gone(how):
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(26), T(20))
    sniper, m = marked(w)
    assert w.cmd_fire_at_mark([truck.id], m["id"]) == 1
    run(w, 1.0)
    if how == "stop":
        w.cmd_stop([truck.id])
    elif how == "undeploy":
        w.cmd_fortify([truck.id], False)
    elif how == "clear":
        w.cmd_clear_mark(sniper.id)
    elif how == "sniper_dies":
        w.damage(sniper, 9999, 1, None)
    else:
        w.cmd_mark(sniper.id, T(38), T(24))
    run(w, 1.0)
    assert truck.order != "bombard" and truck.mark_id is None
    w.drain_events()
    n = len(w.projectiles)
    evs = collect(w, 6.0)
    assert not [s for s in of(evs, "shot") if s.get("mark") is not None]
    assert len(w.projectiles) <= n


def test_attack_or_right_click_inside_a_mark_bombards_it():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(26), T(20))
    mobile = w.spawn_unit(0, "cannon_truck", T(26), T(24))
    sniper, m = marked(w)
    foe = w.spawn_unit(1, "buggy", T(41), T(20))
    disarm(foe)
    # ATTACK into the mark (on an enemy there or on the ground)
    assert w.attack_action([truck.id], T(40), T(21)) == "bombard"
    assert w.cmd_attack_at([truck.id, mobile.id], foe.x, foe.y) == "bombard"
    assert truck.order == "bombard" and truck.mark_id == m["id"]
    assert mobile.order == "attack" and mobile.target_id == foe.id   # mobile: direct fire
    w.cmd_stop([truck.id])
    # right-click into the mark
    assert w.smart_action([truck.id], T(39), T(20)) == "attack"
    w.cmd_smart([truck.id], T(39), T(20))
    assert truck.order == "bombard" and truck.mark_id == m["id"]
    # outside every mark the fortified artillery attacks normally / refuses
    w.cmd_stop([truck.id])
    assert w.attack_action([truck.id], T(30), T(28)) == "attack_ground"


def test_bombardment_survives_a_save_game():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(26), T(20))
    sniper, m = marked(w)
    w.cmd_fire_at_mark([truck.id])
    run(w, 0.5)
    w2 = roundtrip(w)
    t2 = w2.get(truck.id)
    assert t2.order == "bombard" and t2.mark_id == m["id"]
    evs = collect(w2, 10.0)
    assert [s for s in of(evs, "shot") if s.get("mark") == m["id"]]


def test_old_projectiles_load_without_the_new_fields():
    w = arena()
    keep_alive(w)
    truck = fortified(w, "cannon_truck", T(26), T(20))
    w.fire_at_point(truck, truck.weapons[0], T(36), T(20))
    p = w.projectiles[-1]
    assert p.force and p.splash is None
    d = w.to_dict()
    for pd in d["projectiles"]:
        pd.pop("force", None)
        pd.pop("splash", None)
    w2 = World.from_dict(json.loads(json.dumps(d)))
    assert not w2.projectiles[-1].force and w2.projectiles[-1].splash is None
