"""New Game: an AI set to None leaves its start empty, the map keeps its size (section 115)."""
import json

import pytest

from wasteland import data
from wasteland.app import App, sanitize_players
from wasteland.mapgen import GameMap
from wasteland.menus import LAST_AI_NOTE, NO_AI, slot_colors
from wasteland.preview import make_key
from wasteland.settings import TILE, UserSettings
from wasteland.world import World

from test_v27_new_game import bank, click, home, make_app, open_ng     # noqa: F401

AI = {"faction": "raiders", "ai": True, "difficulty": "hard"}
NONE = {"none": True}


def options(players, **kw):
    return App.new_game_options(dict({"map_size": "medium", "seed": 77, "players": players}, **kw))


def world(o):
    return World(o["seed"], o["map_size"], players=o["players"], map_players=o["map_players"])


def test_options_keep_the_map_size_and_the_starts():
    o = options([{"faction": "coalition"}, NONE, AI, NONE])
    assert o["map_players"] == 4
    assert [p["start"] for p in o["players"]] == [0, 2]
    assert [p["ai"] for p in o["players"]] == [False, True] and o["difficulty"] == "hard"
    full = options([{"faction": "coalition"}, AI, AI])
    assert full["map_players"] == 3 and not any("start" in p for p in full["players"])
    # everything None: one computer player stays
    assert len(sanitize_players([{}, NONE, NONE], "medium")) == 2


def test_random_factions_do_not_move_with_the_empty_slots():
    rnd = {"faction": "random", "ai": True}
    for seed in range(20):
        full = options([{"faction": "random"}, rnd, rnd, rnd], seed=seed)["players"]
        part = options([{"faction": "random"}, NONE, rnd, rnd], seed=seed)["players"]
        assert [p["faction"] for p in part] == [full[i]["faction"] for i in (0, 2, 3)]


@pytest.fixture(scope="module")
def game():
    return world(options([{"faction": "coalition"}, NONE, NONE, AI]))


def test_world_leaves_the_start_empty(game):
    m = GameMap.generate(77, "medium", num_players=4, generator=game.map.generator)
    assert game.map.num_players == 4 and bytes(game.map.tiles) == bytes(m.tiles)
    assert sorted(game.map.start_positions) == sorted(m.start_positions)
    homes = {(b.tx, b.ty): b.owner for b in game.entities.values()
             if b.kind == "building" and b.role == "main_building"}
    assert homes == {tuple(m.start_positions[0]): 0, tuple(m.start_positions[3]): 1}
    assert game.players[1].label == "AI 4 (Hard)"           # as the menu called it


def test_ai_looks_for_the_player_at_the_taken_start(game):
    from wasteland.ai import AIController
    sx, sy = game.map.start_positions[0]
    assert AIController(game, 1, "hard")._initial_enemy_guess() == \
        ((sx + 1.5) * TILE, (sy + 1.5) * TILE)


def test_save_keeps_the_seats(game):
    w = World.from_dict(json.loads(json.dumps(game.to_dict())))
    assert w.map.start_positions == game.map.start_positions
    assert w.map.num_players == 4 and w.players[1].label == "AI 4 (Hard)"
    assert "seats" not in GameMap.generate(1, "small").to_dict()


def test_seat_rejects_bad_seats_and_can_be_repeated():
    m = GameMap.generate(3, "medium", num_players=4)
    first = list(m.start_positions)
    for bad in ([0, 0], [0, 4], [-1, 1]):
        with pytest.raises(ValueError):
            m.seat(bad)
    m.seat([0, 3])
    m.seat([0, 2])
    assert m.start_positions == [first[i] for i in (0, 2, 1, 3)]
    m.seat([0, 1])
    assert m.start_positions == first and m.seats == []


def test_colours_skip_empty_slots():
    cols = slot_colors(["coalition", None, "raiders"], 5)
    assert cols[1] is None
    assert [cols[0], cols[2]] == [tuple(c) for c in
                                  data.assign_player_colors(["coalition", "raiders"])]


@pytest.mark.parametrize("res", [(1024, 600), (1280, 720)])
def test_menu_none_keeps_the_map(bank, home, res):             # noqa: F811
    app = make_app(bank, res)
    ng = open_ng(app)
    ng._set_size("medium")
    assert NO_AI not in [v for v, _ in ng.diff_segs[1].options]          # a duel needs its AI
    ng._set_players(3)
    key = ng.map_key()
    seg = ng.diff_segs[1]
    assert seg.options[-1] == (NO_AI, "None")
    click(app, seg._cells()[-1].center)
    assert ng.empty(1) and seg.value == NO_AI and not ng.faction_dds[1].visible
    assert ng.map_key() == key == make_key(ng.seed(), "medium", 3)
    assert ng.colors()[1] is None and ng.ai_rows() == [2]
    # the last AI stays, and the screen says why
    click(app, ng.diff_segs[2]._cells()[-1].center)
    assert not ng.empty(2) and ng.diff_segs[2].value != NO_AI and ng._note[0] == LAST_AI_NOTE
    assert [p.get("start") for p in App.new_game_options(ng.options())["players"]] == [0, 2]
    app.step(1 / 60)
    # a difficulty brings the AI back; so does a player count without any other AI
    click(app, seg._cells()[2].center)
    assert not ng.empty(1) and ng.slots[1]["difficulty"] == "hard"
    ng._set_slot_diff(1, NO_AI)
    ng._set_players(2)
    assert not ng.empty(1)


def test_none_is_remembered(bank, home):                       # noqa: F811
    app = make_app(bank)
    ng = open_ng(app)
    ng._set_size("medium")
    ng._set_players(4)
    ng._set_slot_diff(2, NO_AI)
    app.start_new_game = lambda o: None
    ng.start()
    ng2 = open_ng(make_app(bank, settings=UserSettings.load()))
    assert ng2.ai_rows() == [1, 3]
