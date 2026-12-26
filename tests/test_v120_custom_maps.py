"""Hand-made maps in the game (docs/ARCHITECTURE.md section 120)."""
import json
import random
import time

import pygame
import pytest

from wasteland import custommap as cm
from wasteland import multiplayer as mp
from wasteland import net, saveload
from wasteland.app import App, parse_args, sanitize_players
from wasteland.mapgen import (BRIDGE, CLIFF, DIRT, MOUNTAIN, OIL, RAMP, RAMP_N, RUIN, SAND, WATER,
                              GameMap)
from wasteland.settings import SIM_DT
from wasteland.world import World


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    return tmp_path


def generated(seed=3, size="medium", players=4, **kw):
    return GameMap.generate(seed, size, players, generator=8, variant=0, **kw)


def small(name="Test"):
    """A small flat duel map with a lake, a bridge, a plateau and three oil fields."""
    s = cm.MapSource(64, name, seed=7)
    s.starts = [(8, 30), (53, 30)]
    s.oil = [(14, 24, "normal", 0), (48, 24, "normal", 1), (31, 50, "rich", 0)]
    for x, y in cm.tiles_of((28, 0, 6, 20)):
        s.ground[y * 64 + x] = WATER
    s.bridges = [s.find_bridge(30, 10)]
    for x, y in cm.tiles_of((28, 28, 9, 9)):
        s.levels[y * 64 + x] = 1
    s.ramps[36 * 64 + 32] = RAMP_N
    s.tidy()
    return s


def opts(d, n=2, **kw):
    return App.new_game_options(dict({"faction": "coalition", "seed": 5, "custom_map": d,
                                      "players": [{"faction": "coalition"}] + [
                                          {"faction": "raiders", "ai": True, "difficulty": "hard"}
                                          for _ in range(n - 1)]}, **kw))


def world(d, **kw):
    o = opts(d, **kw)
    m = cm.MapSource.from_dict(o["custom_map"]).build()
    return World(o["seed"], o["map_size"], _map=m, players=o["players"], map_players=o["map_players"])


# -- source and finished map -----------------------------------------------------

@pytest.mark.parametrize("kw", [{}, {"water": "high"}, {"water": "lakes", "map_type": "mountain"},
                                {"water": "islands"}, {"map_type": "city"}, {"map_type": "canyon"}])
def test_a_generated_map_survives_the_way_through_a_file(kw, tmp_path):
    m = generated(**kw)
    s = cm.MapSource.from_map(m)
    path = str(tmp_path / "a.json")
    s.save(path)
    s2 = cm.MapSource.load(path)
    s2.name = s.name                            # (an unnamed map is called like its file)
    assert s2.state() == s.state()
    b = s2.build()
    other = [(p, q) for p, q in zip(m.tiles, b.tiles) if p != q]
    # (hills and water at the corner of a pool or a compound)
    assert all(p in (MOUNTAIN, WATER) for p, _q in other) and len(other) < 25
    for k in ("levels", "ramps", "scenery", "shallow", "rail", "start_positions", "num_players"):
        assert getattr(b, k) == getattr(m, k), k
    assert [(f.tiles, f.rich, f.offshore, f.reserve) for f in b.oil_fields] == [
        (f.tiles, f.rich, f.offshore, f.reserve) for f in m.oil_fields]
    assert [(lm.kind, lm.site, lm.blocks, lm.pads, lm.spots) for lm in b.landmarks] == [
        (lm.kind, lm.site, lm.blocks, lm.pads, lm.spots) for lm in m.landmarks]
    assert len(b.ruins) == len(m.ruins) and len(b.bridges) == len(m.bridges)
    assert (b.water == "islands") == (m.water == "islands")


def test_build_is_the_same_everywhere_and_resources_only_change_the_oil():
    d = small().to_dict()
    a, b, rich = (cm.MapSource.from_dict(d).build(r) for r in ("mid", "mid", "high"))
    assert (a.tiles, a.heights) == (b.tiles, b.heights) and a.tiles == rich.tiles
    assert rich.oil_fields[0].reserve > a.oil_fields[0].reserve


def test_the_small_map():
    m = small().build()
    assert m.tile(30, 10) == BRIDGE and m.bridges[0].width == 2 and m.bridges[0].span == 6
    assert m.tile(28, 28) == CLIFF and m.tile(32, 36) == RAMP and m.level_at(32, 32) == 1
    assert m.ground_passable(32, 36) and not m.ground_passable(31, 36)
    assert m.field_at(31, 50).rich and m.tile(31, 50) == OIL
    assert not [t for k, t, _p in cm.check(m) if k == "error"]


def test_tidy_drops_what_cannot_stand():
    s = small()
    s.starts.append((9, 31))                    # on the first one
    s.starts.append((1, 60))                    # at the border
    s.oil.append((30, 5, "normal", 0))          # on the bridge's lake: the pool clears its ring
    s.oil.append((40, 50, "sea", 0))            # no water
    s.ruins += [(45, 50, 2, 2, 40, 1, 50), (46, 51, 3, 3, 40, 1, 50), (32, 32, 2, 2, 40, 1, 50)]
    s.barrels += [(30, 3, 200), (50, 45, 200)]
    s.bridges.append((40, 40, 4, 1, 1, 0))
    s.barrels.append((60, 64, 200))             # off the map
    s.ramps[30 * 64 + 30] = RAMP_N              # in the middle of the plateau
    s.rails = [[(3, 60), (4, 60), (5, 60), (9, 60), (10, 60)], [(28, 18), (28, 19)]]
    s.tidy()
    assert len(s.starts) == 2 and len(s.bridges) == 1 and not s.ramps[30 * 64 + 30]
    assert [o[2] for o in s.oil] == ["normal", "normal", "rich", "normal"]
    assert [r[:2] for r in s.ruins] == [(45, 50)] and s.barrels == [(50, 45, 200)]
    assert s.rails == [[(3, 60), (4, 60), (5, 60)], [(9, 60), (10, 60)]]
    before = s.state()
    s.tidy()
    assert s.state() == before


@pytest.mark.parametrize("change, says", [
    (lambda d: d.pop("ground"), "not a map file"),
    (lambda d: d.update(format=99), "newer version"),
    (lambda d: d.update(size=65), "size"),
    (lambda d: d.update(ground=d["ground"][:-1]), "64 rows"),
    (lambda d: d["ground"].__setitem__(0, "x" * 64), "there is no 'x'"),
    (lambda d: d["levels"].__setitem__(0, "9" * 64), "levels"),
    (lambda d: d.update(starts=[[1]]), "starts"),
    (lambda d: d.update(starts=[[True, 2]]), "starts"),
    (lambda d: d.update(oil=[[5, 5, "gold", 0]]), "gold"),
    (lambda d: d.update(oil=[[5000, 5, "rich", 0]]), "5000"),
    (lambda d: d.update(landmarks=[["castle", 5, 5, 0, 64, 1]]), "castle"),
    (lambda d: d.update(ruins=[[5, 5, 99, 1, 40, 1, 1]]), "ruins"),
    (lambda d: d.update(rails=[5]), "rails"),
    (lambda d: d.update(map_type="moon"), "map_type"),
])
def test_bad_maps_are_refused(change, says):
    d = json.loads(json.dumps(small().to_dict()))
    change(d)
    with pytest.raises(cm.MapError, match=says):
        cm.MapSource.from_dict(d)


def test_damaged_maps_never_break_anything_else():
    """Whatever stands in a map: it is refused with a MapError or gives a map."""
    rng = random.Random(1)
    base = json.dumps(cm.MapSource.from_map(generated(size="small", players=2, water="high")).to_dict())
    junk = (None, True, -1, 10 ** 9, 1.5, "x", [], {}, [[]], [[1, 2]], [None])
    built = 0
    for _ in range(150):
        d = json.loads(base)
        k = rng.choice(list(d))
        if isinstance(d[k], list) and d[k] and rng.random() < 0.8:
            i = rng.randrange(len(d[k]))
            if isinstance(d[k][i], list) and d[k][i] and rng.random() < 0.8:
                d[k][i][rng.randrange(len(d[k][i]))] = rng.choice(junk + (0, 3, 30, 60))
            else:
                d[k][i] = rng.choice(junk)
        else:
            d[k] = rng.choice(junk)
        try:
            cm.MapSource.from_dict(d).build()
            built += 1
        except cm.MapError:
            pass
    assert built


def test_check_finds_problems():
    s = small()
    texts = [t for _k, t, _p in cm.check(s.build())]
    assert not any("No way" in t for t in texts)
    for y in range(64):                         # a river without a bridge
        for x in range(40, 43):
            s.ground[y * 64 + x] = WATER
    s.oil = [(14, 24, "normal", 0)]
    s.tidy()
    m = s.build()
    texts = [t for _k, t, _p in cm.check(m)]
    assert m.water == "islands"
    assert any("No way on land from start 1 to start 2" in t for t in texts)
    assert any("Start 2 has no oil field" in t for t in texts)
    s.starts = s.starts[:1]
    assert cm.check(s.build())[0][:2] == ("error", "The map needs at least two starts.")
    s.starts = []
    assert cm.check(s.build())[0][0] == "error"


# -- playing ------------------------------------------------------------------------

def test_a_game_on_an_own_map_with_a_computer_player_can_be_saved(home):
    from wasteland.ai import AIController
    w = world(small().to_dict())
    assert w.map_size == "small" and w.map.start_positions == [(8, 30), (53, 30)]
    ai = AIController(w, 1, "hard")
    for _ in range(int(150 / SIM_DT)):
        w.update(SIM_DT)
        ai.update(SIM_DT)
        w.drain_events()
    roles = {e.role for e in w.entities.values() if e.owner == 1}
    assert {"main_building", "oil_rig"} <= roles
    w.map.oil_fields[0].reserve -= 100
    saveload.save_game("quick", w, [ai], {})
    w2, ais, _meta = saveload.load_game("quick")
    assert w2.map.tiles == w.map.tiles and w2.map.custom == w.map.custom and len(ais) == 1
    assert w2.map.oil_fields[0].reserve == w.map.oil_fields[0].reserve
    assert len(w2.entities) == len(w.entities)
    for _ in range(60):
        w2.update(SIM_DT)


def test_older_versions_refuse_a_save_on_an_own_map():
    from wasteland.mapgen import GENERATOR_VERSION
    assert small().build().to_dict()["generator"] > GENERATOR_VERSION


def test_a_save_with_a_damaged_map_is_refused(home):
    w = world(small().to_dict())
    d = w.map.to_dict()
    d["custom"] = dict(d["custom"], ground=[])
    with pytest.raises(saveload.SaveError, match="damaged"):
        saveload._check_generator(d)
    d["custom"]["format"] = 9
    with pytest.raises(saveload.SaveError, match="newer version"):
        saveload._check_generator(d)


def test_starts_without_a_player_stay_empty():
    s = cm.MapSource.from_map(generated())
    d = s.to_dict()
    o = App.new_game_options({"seed": 1, "custom_map": d, "players": [
        {"faction": "coalition"}, {"none": True}, {"faction": "raiders", "ai": True}, {"none": True}]})
    assert o["map_players"] == 4 and [p.get("start") for p in o["players"]] == [0, 2]
    w = world(d, n=2)
    assert len(w.players) == 2 and len(w.map.start_positions) == 4


def test_a_bad_map_in_the_options_falls_back(capsys):
    o = App.new_game_options({"seed": 1, "custom_map": {"ground": 1}})
    assert "custom_map" not in o and o["map_size"] == "medium"
    assert parse_args(["--map", "a.json"]).map == "a.json"
    assert len(sanitize_players(None, "small")) == 2


# -- menus ----------------------------------------------------------------------------

def make_app(res=(1280, 720)):
    from tests.test_v109_ui_rich import make_app as make
    return make(res)


def save_map(name="Twin Lakes"):
    s = small(name)
    s.save(cm.file_for(name))
    return s


def test_available_lists_playable_maps_only(home):
    save_map()
    empty = cm.MapSource(64, "Unfinished")
    empty.save(cm.file_for("Unfinished"))
    (home / "maps" / "broken.json").write_text("{", encoding="utf-8")
    assert [d["name"] for d in cm.available()] == ["Twin Lakes"]
    assert cm.file_for("a/b: c?").endswith("a_b_ c.json") and cm.file_for("con").endswith("con_.json")


@pytest.mark.parametrize("res", [(1024, 600), (1280, 720)])
def test_new_game_on_an_own_map(home, res):
    from wasteland.menus import NewGameScene
    save_map()
    app = make_app(res)
    sc = NewGameScene(app)
    app.push(sc)
    assert sc.type_seg.options[-1][0] == ("own", "Twin Lakes")
    sc.type_seg.select(("own", "Twin Lakes"))
    assert (sc.map_size, sc.num_players, sc.max_players) == ("small", 2, 2)
    assert not sc.size_seg.visible and not sc.water_dd.visible
    for _ in range(100):
        app.step(1 / 60)
        if sc.preview_state()[0] == "ready":
            break
        time.sleep(0.01)
    assert sc.preview_state()[1].custom["name"] == "Twin Lakes"
    o = App.new_game_options(sc.options())
    assert o["custom_map"]["name"] == "Twin Lakes" and o["map_players"] == 2
    sc.type_seg.select("open")                  # back to a generated map
    assert sc.custom is None and sc.size_seg.visible and "custom_map" not in sc.options()
    sc.type_seg.select(("own", "Twin Lakes"))
    sc.start()
    assert app.settings.custom_map == "Twin Lakes"
    loading = app.top
    assert loading._new_map(loading.new_game).custom["name"] == "Twin Lakes"
    assert NewGameScene(app).custom["name"] == "Twin Lakes"


def test_a_long_list_scrolls(home):
    from wasteland.ui_widgets import Dropdown
    pygame.display.set_mode((1024, 600))
    got = []
    dd = Dropdown((10, 300, 300, 32), "x", [(i, str(i)) for i in range(40)], 0, got.append)

    def ev(kind, **kw):
        return dd.handle_event(pygame.event.Event(kind, **kw))
    ev(pygame.MOUSEBUTTONDOWN, button=1, pos=dd.box.center)
    lr = dd._list_rect()
    assert dd.open and 0 <= lr.top and lr.bottom <= 600 and dd.scroll == 0
    for _ in range(50):
        ev(pygame.MOUSEBUTTONDOWN, button=5, pos=lr.center)
    assert dd.scroll == 40 - dd._rows()
    dd.draw_popup(pygame.display.get_surface())
    ev(pygame.MOUSEBUTTONDOWN, button=1, pos=(lr.x + 20, lr.bottom - 6))
    assert got == [39]
    ev(pygame.MOUSEBUTTONDOWN, button=1, pos=dd.box.center)
    assert dd.scroll == 40 - dd._rows()         # (opens at the chosen one)
    for _ in range(45):
        ev(pygame.KEYDOWN, key=pygame.K_UP)
    assert dd.hover_row == 0 and dd.scroll == 0


# -- multiplayer ------------------------------------------------------------------------

def test_the_host_sends_its_map_to_the_guests(home):
    save_map()
    big = cm.MapSource.from_map(generated())
    big.name = "Four"
    big.save(cm.file_for("Four"))
    app, guest = make_app(), make_app((1024, 600))
    h = net.HostSession("Game", "Host", port=0, discovery_port=47993)
    c = net.ClientSession("127.0.0.1", h.port, "Guest")
    try:
        app.push(mp.LobbyScene(app, h))
        guest.push(mp.LobbyScene(guest, c))
        lobby, view = app.top, guest.top

        def run(n=60):
            for _ in range(n):
                app.step(1 / 60)
                guest.step(1 / 60)
                time.sleep(0.002)
        lobby._set_map_type(("own", "Four"))
        run()
        assert c.custom_map == h.custom_map and c.custom_map["name"] == "Four"
        assert len(c.lobby["slots"]) == 4 and view.map_key() == lobby.map_key()
        assert view.preview_state()[0] == "ready"
        slot = c.my_slot
        h.set_slot(3 if slot != 3 else 2, "ai", "easy")
        run(20)
        assert view.colors() == lobby.colors() and view.colors().count(None) == 1
        assert h.start()
        a = mp.game_options(h.start_info, h.custom_map)
        assert a["map_players"] == 4 and [p["start"] for p in a["players"]] == [0, 1, 3]
        for _ in range(40):
            h.pump()
            c.pump()
            time.sleep(0.002)
        b = mp.game_options(c.start_info or view.session.start_info, c.custom_map)
        assert a == b
    finally:
        c.close()
        h.close()


def test_lobby_leaves_an_own_map_and_keeps_everybody_seated(home):
    h = net.HostSession("Game", "Host", port=0, discovery_port=47993)
    try:
        d = small().to_dict()
        h.set_option("map_size", "large")
        for i in (3, 5):                        # two people on high slots
            h.lobby["slots"][i].update(kind="human", name=f"P{i}", cid=i)
        assert not h.set_custom_map(d) and "custom_map" not in h.lobby["options"]
        h.lobby["slots"][3].update(kind="open", name="", cid=None)
        assert h.set_custom_map(d)
        assert [s["name"] for s in h.lobby["slots"]] == ["Host", "P5"]
        h.set_option("map_type", "open")
        assert h.custom_map is None and "custom_map" not in h.lobby["options"]
    finally:
        h.close()


def test_a_guest_refuses_a_broken_map(home):
    h = net.HostSession("Game", "Host", port=0, discovery_port=47993)
    h.custom_map = {"ground": 5}
    c = net.ClientSession("127.0.0.1", h.port, "Guest")
    try:
        for _ in range(60):
            h.pump()
            c.pump()
            time.sleep(0.003)
        assert c.closed and "map cannot be used" in c.error
    finally:
        c.close()
        h.close()


def test_plain_ground():
    m = cm.MapSource(64, fill=DIRT).build()
    assert set(m.tiles) == {DIRT} and SAND not in m.tiles and RUIN not in m.tiles
