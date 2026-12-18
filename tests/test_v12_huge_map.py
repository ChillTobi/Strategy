"""The huge (160x160) map size."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland.mapgen import GameMap
from wasteland.settings import MAP_SIZES, TILE, UserSettings
from wasteland.world import World


def test_huge_is_a_160_map_with_more_content():
    assert MAP_SIZES["huge"] == 160
    huge, large = GameMap.generate(11, "huge"), GameMap.generate(11, "large")
    assert (huge.width, huge.height) == (160, 160)
    assert len(huge.oil_fields) > len(large.oil_fields) - 1 and len(huge.oil_fields) >= 8
    assert len(huge.ruins) > len(large.ruins)


def test_existing_sizes_are_unchanged():
    # the generator's random stream does not depend on the new size
    for name in ("small", "medium", "large"):
        a, b = GameMap.generate(3, name), GameMap.generate(3, MAP_SIZES[name])
        assert a.to_dict() == b.to_dict()
    assert len(GameMap.generate(3, "small").oil_fields) == 6


def test_huge_world_saves_and_loads():
    w = World(4, "huge")
    assert w.map_size == "huge" and w.map.width == 160
    w2 = World.from_dict(w.to_dict())
    assert w2.map_size == "huge" and w2.map.width == 160


def test_a_unit_can_cross_the_huge_map():
    w = World(11, "huge")
    d = next(u for u in w.units_of(0) if u.role == "bulldozer")
    far = (w.map.width - 10) * TILE
    w.cmd_move([d.id], far, far)
    for _ in range(30 * 150):
        w.update(1 / 30)
        if abs(d.x - far) < 4 * TILE and abs(d.y - far) < 4 * TILE:
            break
    assert abs(d.x - far) < 4 * TILE and abs(d.y - far) < 4 * TILE


def test_settings_accept_the_size():
    s = UserSettings()
    s.apply({"map_size": "huge"})
    assert s.map_size == "huge"
