"""Section 39: Raiders' flame Lamp Tower, Flame Tank (constant stream, 1 s of fire), Vulture speed."""
from wasteland import data
from wasteland.mapgen import DIRT
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def arena():
    w = World(11, "small", human_faction="raiders", fog_of_war=False, _empty=True)
    for i in range(len(w.map.tiles)):
        w.map.tiles[i] = DIRT
    w.refresh_terrain()
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)
    w.update(SIM_DT)
    return w


def T(t):
    return t * TILE + TILE / 2


def run(w, s):
    for _ in range(int(round(s / SIM_DT))):
        w.update(SIM_DT)


def test_raiders_lamp_tower_has_a_shorter_flame_instead_of_the_mg():
    lt = data.building_def("raiders", "light_tower")
    assert [x for x in lt.weapons] == ["tower_flame"] or [getattr(x, "id", x) for x in lt.weapons] == ["tower_flame"]
    cl = data.building_def("coalition", "light_tower")
    assert [getattr(x, "id", x) for x in cl.weapons] == ["tower_mg"]
    fl, mg = data.WEAPONS["tower_flame"], data.WEAPONS["tower_mg"]
    assert fl.range < mg.range and fl.stream == 2.0
    # hotter against infantry and light vehicles during the stream
    for armor in ("infantry", "light"):
        assert (fl.damage * data.damage_multiplier(fl.warhead, armor) / fl.cooldown
                > mg.damage * data.damage_multiplier(mg.warhead, armor) / mg.cooldown)


def test_flame_tank_stats():
    d = data.unit_def("raiders", "flame_tank")
    assert d.available and d.cost == 1200 and d.armor == "medium"    # sections 83, 101
    assert "science_center" in d.prereqs and "vehicle_factory" in d.produced_at
    assert not data.unit_def("coalition", "flame_tank").available
    wp = data.WEAPONS["tank_flame"]
    assert wp.stream == 3.0 and wp.fire.duration == 1.0
    assert "flame_tank" in data.upgrade_def("raiders", "napalm").roles


def _fire_times(w, shooter, foe, seconds):
    times = []
    last = shooter.last_fire
    for _ in range(int(seconds / SIM_DT)):
        w.update(SIM_DT)
        if shooter.last_fire != last:
            last = shooter.last_fire
            times.append(w.time)
    return times


def test_flame_tank_fires_a_constant_three_second_stream_then_rests():
    w = arena()
    t = w.spawn_unit(0, "flame_tank", T(20), T(20))
    foe = w.spawn_unit(1, "heavy", T(23), T(20))
    foe.hold_fire = True
    foe.hp = foe.max_hp = 100000
    times = _fire_times(w, t, foe, 9.0)
    assert len(times) > 10
    first = times[0]
    stream = [x for x in times if x - first < 3.2]
    gaps = [b - a for a, b in zip(stream, stream[1:])]
    assert max(gaps) < 0.4                       # constant: no pause inside the stream
    assert 2.8 <= stream[-1] - first <= 3.3
    after = [x for x in times if x - first > 3.3]
    assert after and after[0] - stream[-1] > 3.0  # then it rests


def test_lamp_flamer_streams_two_seconds():
    w = arena()
    tw = w.spawn_building(0, "light_tower", 20, 20)
    foe = w.spawn_unit(1, "soldier", tw.x + 3 * TILE, tw.y)
    foe.hold_fire = True
    foe.hp = foe.max_hp = 100000
    times = _fire_times(w, tw, foe, 6.0)
    assert len(times) > 5
    stream = [x for x in times if x - times[0] < 2.2]
    assert 1.7 <= stream[-1] - times[0] <= 2.2


def test_flame_tank_hurts_infantry_and_sets_a_one_second_fire():
    w = arena()
    t = w.spawn_unit(0, "flame_tank", T(20), T(20))
    foe = w.spawn_unit(1, "soldier", T(23), T(20))
    foe.hold_fire = True
    hp0 = foe.hp
    run(w, 3.0)
    assert foe.hp < hp0 * 0.5 or not foe.alive


def test_vulture_is_32_percent_faster_than_the_hawk():
    hawk = data.unit_def("coalition", "light_heli").speed
    vult = data.unit_def("raiders", "light_heli").speed
    assert abs(vult / hawk - 1.32) < 0.01          # section 102: 20 % on top of 10 %
