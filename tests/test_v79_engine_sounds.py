"""Section 79: tonal buggy engine, helicopter rotors with tail rotor and turbine, and the
gunship's propeller drone."""
import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data, gunship, sound
from tests.test_v6_sound import FakeWorld, mixer, sbank, starts, unit  # noqa: F401


def render(name):
    return sound._recipes()[name][0](random.Random(5))


def test_new_loops_are_seamless_and_clean():
    for name in ("loop_light", "rotor_light", "rotor_heavy", sound.PROP_LOOP):
        x = render(name)
        steps = sorted(abs(b - a) for a, b in zip(x, x[1:]))
        assert abs(x[0] - x[-1]) < 4.0 * steps[len(steps) // 2] + 0.02, name
        assert 0.5 < max(map(abs, x)) <= sound.PEAK + 1e-6, name


def test_the_gunship_has_a_propeller_drone_not_a_rotor():
    d = data.unit_def("raiders", "gunship")
    assert sound._loop_of(d, "gunship") == sound.PROP_LOOP
    assert sound.PROP_LOOP in sound.LOOP_NAMES and sound.PROP_LOOP not in sound.BURST_LOOPS
    assert sound.PROP_LOOP in sound._LOOP_GAIN
    # every propeller note is a whole number of cycles of the loop
    assert all(abs(f * 2.0 - round(f * 2.0)) < 1e-9 for f in sound._PROP_HZ)
    assert "prop_runup" in sound.sound_names() and "prop_runup" in sound._GAIN


def test_the_propeller_bed_follows_the_flying_gunship(mixer):
    sm, clock, _ = mixer
    plane = unit(1, "gunship", 800, 450, faction="raiders", z=40.0, gs_state=gunship.PARKED)
    w = FakeWorld(plane)

    def run(n):
        for _ in range(n):
            clock.t += 1 / 30
            sm.update_world(w, 0, 1 / 30)
    run(30)
    assert sm.loop_volume(sound.PROP_LOOP) == 0.0           # parked: silent
    plane.gs_state = gunship.AIR
    run(int(30 * (sound.ROTOR_BURST + 2.0)))
    assert sm.loop_volume(sound.PROP_LOOP) > 0.15            # it drones on, no 2 s burst
    assert sm.loop_volume("rotor_light") == 0.0
    plane.gs_state = gunship.TAXI_IN
    run(60)
    assert 0.0 < sm.loop_volume(sound.PROP_LOOP) < 0.3       # throttled back to the apron
    plane.gs_state = gunship.PARKED
    run(60)
    assert sm.loop_volume(sound.PROP_LOOP) == 0.0
    sm.handle({"type": "gunship_taxi", "x": 800, "y": 450})
    assert "prop_runup" in [r[3] for r in starts(sm)]


def test_buggy_rev_runs_up_and_settles():
    x = render("rev_light")
    assert 0.6 < len(x) / sound.RATE < 1.3 and abs(x[-1]) < 0.02


def test_a_real_flight_is_heard_from_the_taxi_to_the_circle(mixer):
    from tests.test_v3_air import arena
    from tests.test_v71_airfield_gunship import field
    from wasteland.settings import SIM_DT
    sm, clock, _ = mixer
    w = arena()
    af, g = field(w)
    sm.listener.center = (int(af.x), int(af.y))
    w.cmd_move([g.id], af.x + 300, af.y + 200)
    level = {}
    for _ in range(int(40 / SIM_DT)):
        w.update(SIM_DT)
        clock.t += SIM_DT
        for ev in w.drain_events():
            sm.handle(ev)
        sm.update_world(w, 1, SIM_DT)
        level.setdefault(g.gs_state, []).append(sm.loop_volume(sound.PROP_LOOP))
    assert {gunship.TAXI_OUT, gunship.ROLL, gunship.AIR} <= set(level)
    assert min(level[gunship.ROLL]) > 0.1 and min(level[gunship.AIR]) > 0.3
    played = [r[3] for r in starts(sm)]
    assert played.count("prop_runup") == 1 and played.count("prop_takeoff") == 1
