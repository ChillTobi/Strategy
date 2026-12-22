"""Ship sounds: the naval update (section 45) gave the oil tanker no voice of
its own. Ships now have a diesel / hull-wash engine burst, a horn when ordered
to move, splashes for hits in open water and a sinking sound."""
from test_v6_sound import FakeWorld, mixer, sbank, starts, unit  # noqa: F401
from wasteland import data, sound
from wasteland.mapgen import BRIDGE, WATER
from wasteland.settings import TILE
from wasteland.world import World


SHIP_SOUNDS = ("ship_horn", "splash", "ship_sink", sound.SHIP_LOOP)


def test_ship_sounds_are_in_the_bank(sbank):
    for name in SHIP_SOUNDS:
        assert name in sbank.pcm, name
    assert sound.SHIP_LOOP in sound.LOOP_NAMES and sound.SHIP_LOOP in sound.BURST_LOOPS
    # every ship of every faction has the ship engine
    ships = [d for d in data.UNITS.values() if d.naval]
    assert ships
    for d in ships:           # (the U-Boat has its own water bed since section 82)
        want = sound.SUB_LOOP if d.submarine or d.role == "corvette" else \
            sound.TANKER_LOOP if d.role == "oil_tanker" else \
            sound.SPEEDBOAT_LOOP if d.role == "speed_boat" else sound.SHIP_LOOP
        assert sound._loop_of(d, d.role) == want
    # the horn and the sinking ship are low and dark, the splash bright
    rate = sound.RATE

    def zc(v):
        v = v[:int(0.4 * rate)]
        return sum(1 for a, b in zip(v, v[1:]) if (a < 0) != (b < 0)) / (len(v) / rate)
    horn, splash = sbank.pcm["ship_horn"][0], sbank.pcm["splash"][0]
    assert zc(splash) > 2.0 * zc(horn)
    assert len(sbank.pcm["ship_sink"][0]) > 2 * len(splash)


def test_a_ship_sent_off_is_heard_and_answers_with_its_horn(mixer):
    sm, clock, _ = mixer
    ship = unit(1, "oil_tanker", 800, 450)
    buggy = unit(2, "buggy", 820, 450)
    w = FakeWorld(ship, buggy)

    def run(n):
        for _ in range(n):
            clock.t += 1 / 30
            sm.update_world(w, 0, 1 / 30)
    run(10)
    assert sm.loop_volume(sound.TANKER_LOOP) == 0.0
    ship.goal = (2000.0, 450.0)
    run(20)
    assert sm.loop_volume(sound.TANKER_LOOP) > 0.0
    assert sm.loop_volume("loop_dozer") == 0.0          # (it used the bulldozer's engine)
    # ordering it: the horn, also when a vehicle is ordered along with it
    sel = {1, 2}
    before = sm.order_snapshot(w, sel, 0)
    clock.t += 1.0
    ship.goal = buggy.goal = (100.0, 100.0)
    assert sm.acknowledge(w, before, sel, 0) == "move"
    assert starts(sm)[-1][3] == "ship_horn"


def test_hits_in_water_splash_and_ships_sink(mixer):
    sm, clock, _ = mixer
    sm.handle({"type": "impact", "x": 300, "y": 300, "z": 0, "warhead": "cannon",
               "water": True})
    names = [r[3] for r in starts(sm)]
    assert "splash" in names and "impact" not in names
    clock.t += 1.0
    sm.handle({"type": "impact", "x": 300, "y": 300, "z": 0, "warhead": "rocket",
               "water": True})
    names = [r[3] for r in starts(sm)]
    assert names.count("splash") == 2 and "rocket_hit" in names     # the blast stays
    clock.t += 1.0
    sm.handle({"type": "impact", "x": 300, "y": 300, "z": 0, "warhead": "cannon"})
    assert [r[3] for r in starts(sm)][-1] == "impact"                # dry land: as before
    sm.handle({"type": "destroyed", "kind": "unit", "role": "oil_tanker", "x": 400, "y": 300})
    for _ in range(20):
        clock.t += 1 / 30
        sm.update()
    assert "ship_sink" in [r[3] for r in starts(sm)]


def test_the_world_flags_impacts_in_open_water():
    w = World(1, "large", "coalition", fog_of_war=False, water="high")
    m = w.map
    wet = next((tx, ty) for ty in range(m.height) for tx in range(m.width)
               if m.tile(tx, ty) == WATER)
    dry = next((tx, ty) for ty in range(m.height) for tx in range(m.width)
               if m.tile(tx, ty) not in (WATER, BRIDGE))
    assert w.open_water_at((wet[0] + 0.5) * TILE, (wet[1] + 0.5) * TILE)
    assert not w.open_water_at((dry[0] + 0.5) * TILE, (dry[1] + 0.5) * TILE)
    assert not w.open_water_at(-5.0, -5.0)
    assert not w.open_water_at(m.width * TILE + 5.0, 10.0)
