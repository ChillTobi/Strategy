"""Free-for-all with up to 6 players (ARCHITECTURE.md section 26): player
slots, colours, per-AI difficulty, elimination events, the human's defeat
while AIs fight on, saves (new and old), New Game option validation, the
N-player AI and the per-player sprite colours."""
import math
import time

import pygame
import pytest

from wasteland import data, saveload
from wasteland.ai import AIController
from wasteland.app import (App, GameScene, LoadingScene, extra_colors, parse_args,
                           sanitize_players)
from wasteland.mapgen import GameMap
from wasteland.menus import GameOverScene
from wasteland.settings import MAP_SIZES, SIM_DT, TILE, UserSettings, max_players
from wasteland.world import World, resolve_faction

AIController.strict = True


def slots(n, factions=None, diffs=None):
    """Slot list: the human (coalition) plus n-1 AIs."""
    factions = factions or (["coalition"] + ["raiders", "coalition"] * 3)[:n]
    diffs = diffs or ["easy", "normal", "hard", "normal", "easy"]
    out = [{"faction": factions[0], "ai": False}]
    for i in range(1, n):
        out.append({"faction": factions[i], "ai": True, "difficulty": diffs[(i - 1) % len(diffs)]})
    return out


def hq(world, pid):
    return next((b for b in world.buildings_of(pid) if b.role == "main_building"), None)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    yield


# ---------------------------------------------------------------------------
# world setup
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,size", [(3, "medium"), (4, "large"), (6, "giant")])
def test_n_player_worlds_start_every_side(n, size):
    w = World(7, size, players=slots(n))
    assert w.map.num_players >= n and len(w.map.start_positions) >= n
    assert [p.id for p in w.players] == list(range(n))
    assert not w.players[0].is_ai and all(p.is_ai for p in w.players[1:])
    assert w.players[0].difficulty is None
    # distinct colours, the human keeps its faction's
    cols = [p.color for p in w.players]
    assert len(set(cols)) == n
    assert cols[0] == tuple(data.FACTIONS["coalition"].color)
    assert all(c in data.PLAYER_COLORS for c in cols)
    assert len(w.under_attack_t) == n
    for p in w.players:
        b = hq(w, p.id)
        assert b is not None
        assert (b.tx, b.ty) == tuple(w.map.start_positions[p.id])
        units = sorted(u.role for u in w.units_of(p.id))
        assert units == sorted(data.start_units(p.faction))
        # fog per player: the own base is visible, the other bases are not
        W = w.map.width
        assert p.visible[int(b.y // TILE) * W + int(b.x // TILE)]
        for q in w.players:
            if q.id != p.id:
                o = hq(w, q.id)
                assert not p.visible[int(o.y // TILE) * W + int(o.x // TILE)]
                assert not p.explored[int(o.y // TILE) * W + int(o.x // TILE)]


def test_player_labels_and_summary_difficulty():
    w = World(3, "large", players=slots(4, diffs=["easy", "hard", "normal"]), _empty=True)
    assert [p.label for p in w.players] == ["You", "AI 2 (Easy)", "AI 3 (Hard)", "AI 4 (Normal)"]
    assert [p.number for p in w.players] == [1, 2, 3, 4]
    assert w.difficulty == "hard"          # legacy summary: the hardest AI
    assert w.human_faction == "coalition"
    # the classic duel still works without a slot list
    d = World(3, "small", "raiders", "easy", _empty=True)
    assert [(p.faction, p.is_ai, p.difficulty) for p in d.players] == \
        [("raiders", False, None), ("coalition", True, "easy")]
    assert d.difficulty == "easy" and d.players[1].label == "AI 2 (Easy)"


def test_slot_validation():
    with pytest.raises(ValueError):
        World(1, "medium", players=[{"faction": "coalition", "ai": True},
                                    {"faction": "raiders", "ai": True}], _empty=True)
    with pytest.raises(ValueError):
        World(1, "giant", players=slots(6) + [{"faction": "raiders", "ai": True}], _empty=True)
    # "random" factions are drawn from the seed (reproducible), bad difficulties -> normal
    raw = [{"faction": "random", "ai": False},
           {"faction": "random", "ai": True, "difficulty": "insane"},
           {"faction": "nope", "ai": True}]
    a = World.player_slots(raw, seed=5)
    assert a == World.player_slots(raw, seed=5)
    assert all(s["faction"] in data.FACTIONS for s in a)
    assert a[1]["difficulty"] == "normal" and a[2]["difficulty"] == "normal"
    assert a[0]["difficulty"] is None
    # a reused map needs a start for every player
    m = GameMap.generate(4, 96, num_players=2)
    with pytest.raises(ValueError):
        World(4, "medium", players=slots(3), _map=m, _empty=True)


def test_two_raider_ais_get_different_colours():
    w = World(9, "large", players=slots(5, factions=["raiders"] * 5), _empty=True)
    cols = [p.color for p in w.players]
    assert cols[0] == tuple(data.FACTIONS["raiders"].color)
    assert len(set(cols)) == 5
    assert cols == data.assign_player_colors(["raiders"] * 5)


def test_income_per_difficulty():
    w = World(2, "large", players=slots(4, diffs=["easy", "normal", "hard"]))
    for p in w.players:
        p.oil = 0.0
    assert w.income_mult(0) == 1.0
    assert w.deliver_oil(0, 100) == pytest.approx(100)
    assert w.deliver_oil(1, 100) == pytest.approx(100 * data.AI_INCOME_MULT["easy"])
    assert w.deliver_oil(2, 100) == pytest.approx(100 * data.AI_INCOME_MULT["normal"])
    assert w.deliver_oil(3, 100) == pytest.approx(100 * data.AI_INCOME_MULT["hard"])
    # the legacy setter changes every AI at once (what it meant in a duel)
    w.difficulty = "easy"
    assert {p.difficulty for p in w.players[1:]} == {"easy"} and w.players[0].difficulty is None


def test_harvester_unload_uses_the_owners_income_multiplier():
    w = World(2, "large", players=slots(3, diffs=["hard", "easy"]))
    pid = 2
    w.players[pid].oil = 0.0
    sx, sy = w.map.start_positions[pid]
    spot = next((sx + dx, sy + dy) for dy in range(-9, 10) for dx in range(-9, 10)
                if not w.placement_problem(pid, "refinery", sx + dx, sy + dy))
    ref = w.spawn_building(pid, "refinery", spot[0], spot[1], complete=True)
    hv = next((u for u in w.units_of(pid) if u.role == "harvester"), None) or \
        w.spawn_unit(pid, "harvester", ref.x, ref.y + 3 * TILE)
    calls = []
    real = w.income_mult
    w.income_mult = lambda p: (calls.append(p), real(p))[1]
    hv.cargo = 100.0
    hv.dock_id = ref.id
    before = w.players[pid].oil
    hv._unload(w, ref, 0.5)
    assert pid in calls
    got = w.players[pid].oil - before
    assert got == pytest.approx(min(100.0, data.HARVEST_UNLOAD_RATE * 0.5)
                                * data.AI_INCOME_MULT["easy"])


# ---------------------------------------------------------------------------
# free-for-all rules
# ---------------------------------------------------------------------------

def test_two_ais_fight_each_other():
    w = World(5, "large", players=slots(3, factions=["coalition", "raiders", "raiders"]),
              _empty=True)
    # an open spot in the middle of the map
    cx, cy = w.map.width // 2, w.map.height // 2
    spot = next((x, y) for r in range(0, 30) for y in range(cy - r, cy + r + 1)
                for x in range(cx - r, cx + r + 1)
                if all(w.map.ground_passable(x + dx, y) for dx in range(-3, 4)))
    x, y = (spot[0] + 0.5) * TILE, (spot[1] + 0.5) * TILE
    a = w.spawn_unit(1, "heavy", x - 2 * TILE, y)
    b = w.spawn_unit(2, "heavy", x + 2 * TILE, y)
    w._update_fog()
    assert b in w.visible_enemies(1) and a in w.visible_enemies(2)
    hp = (a.hp, b.hp)
    for _ in range(int(8 / SIM_DT)):
        w.update(SIM_DT)
    assert a.hp < hp[0] or not a.alive
    assert b.hp < hp[1] or not b.alive


def test_elimination_events_and_last_one_standing():
    w = World(6, "large", players=slots(3))
    w.drain_events()
    for e in list(w.entities.values()):
        if e.owner == 2:
            w.kill(e)
    for _ in range(3):
        w.update(SIM_DT)
    ev = w.drain_events()
    assert [e["pid"] for e in ev if e["type"] == "player_defeated"] == [2]
    assert not any(e["type"] == "game_over" for e in ev)
    assert w.players[2].defeated and not w.game_over
    for e in list(w.entities.values()):
        if e.owner == 1:
            w.kill(e)
    for _ in range(3):
        w.update(SIM_DT)
    ev = w.drain_events()
    types = [e["type"] for e in ev if e["type"] in ("player_defeated", "game_over")]
    assert types == ["player_defeated", "game_over"]
    assert w.game_over and w.winner == 0


def test_under_attack_events_for_every_player():
    w = World(6, "large", players=slots(4))
    w.drain_events()
    b = hq(w, 3)
    w.damage(b, 5.0, 1)
    ev = [e for e in w.drain_events() if e["type"] == "under_attack"]
    assert ev and ev[0]["pid"] == 3


# ---------------------------------------------------------------------------
# saves
# ---------------------------------------------------------------------------

def test_save_load_round_trip_six_players():
    w = World(21, "large", players=slots(6, diffs=["hard", "easy", "normal", "hard", "easy"]),
              map_type="mountain")
    ais = [AIController(w, p.id, p.difficulty) for p in w.players if p.is_ai]
    for _ in range(60):
        for ai in ais:
            ai.update(SIM_DT)
        w.update(SIM_DT)
    w.under_attack_t[5] = 12.5
    path = saveload.save_game(3, w, ais, {"human_pid": 0})
    meta = saveload.read_meta(path)
    assert meta["players"] == 6 and meta["map_type"] == "mountain"
    assert meta["weather"] == w.weather and meta["difficulty"] == "hard"
    w2, ais2, meta2 = saveload.load_game(3)
    assert w2.map_type == "mountain" and w2.map.num_players == 6
    assert [p.difficulty for p in w2.players] == [p.difficulty for p in w.players]
    assert [p.color for p in w2.players] == [p.color for p in w.players]
    assert [p.label for p in w2.players] == [p.label for p in w.players]
    assert [p.faction for p in w2.players] == [p.faction for p in w.players]
    assert w2.under_attack_t == w.under_attack_t
    assert sorted((a.pid, a.difficulty) for a in ais2) == \
        sorted((a.pid, a.difficulty) for a in ais)
    assert w2.map.tiles == w.map.tiles
    # and it keeps running
    for _ in range(30):
        for ai in ais2:
            ai.update(SIM_DT)
        w2.update(SIM_DT)


def test_old_two_player_save_without_the_new_keys():
    w = World(33, "small", "raiders", "hard")
    for _ in range(10):
        w.update(SIM_DT)
    d = w.to_dict()
    for pd in d["players"]:
        pd.pop("difficulty")
        pd.pop("color")
    d.pop("map_type")
    d["map"].pop("map_type", None)
    d["under_attack_t"] = [-1e9, -1e9]
    w2 = World.from_dict(d)
    assert w2.map_type == "mixed"
    assert w2.players[1].difficulty == "hard" and w2.players[0].difficulty is None
    assert [p.color for p in w2.players] == [tuple(data.FACTIONS["raiders"].color),
                                             tuple(data.FACTIONS["coalition"].color)]
    assert w2.income_mult(1) == data.AI_INCOME_MULT["hard"]
    # an AI state without a difficulty takes its player's
    ai = AIController(w2, 1, "hard").to_dict()
    ai.pop("difficulty")
    assert AIController.from_dict(w2, ai).difficulty == "hard"


def test_old_save_colours_and_padding_for_more_players():
    w = World(8, "large", players=slots(4, factions=["raiders"] * 4))
    d = w.to_dict()
    for pd in d["players"]:
        pd.pop("color")
        pd.pop("difficulty")
    d["under_attack_t"] = [-1e9, -1e9]
    w2 = World.from_dict(d)
    assert [p.color for p in w2.players] == data.assign_player_colors(["raiders"] * 4)
    assert len(w2.under_attack_t) == 4
    assert all(p.difficulty == w.difficulty for p in w2.players[1:])


def test_missing_ai_controller_is_created_on_load():
    w = World(12, "large", players=slots(3, diffs=["easy", "hard"]))
    ais = [AIController(w, 1, "easy")]            # pid 2's AI was not saved
    saveload.save_game(5, w, ais)
    w2, ais2, _ = saveload.load_game(5)
    assert sorted((a.pid, a.difficulty) for a in ais2) == [(1, "easy"), (2, "hard")]


def test_validate_world_rejects_a_map_with_too_few_starts():
    w = World(12, "large", players=slots(3), _empty=True)
    w.map.num_players = 2
    with pytest.raises(saveload.SaveError):
        saveload.validate_world(w)


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------

def test_ai_guesses_the_nearest_other_start_and_focuses_one_enemy():
    w = World(14, "giant", players=slots(6), _empty=True)
    ai = AIController(w, 3, "normal")
    sx, sy = ai._start_centre()
    others = [((x + 1.5) * TILE, (y + 1.5) * TILE)
              for i, (x, y) in enumerate(w.map.start_positions[:6]) if i != 3]
    near = min(others, key=lambda p: math.hypot(p[0] - sx, p[1] - sy))
    assert ai.enemy_guess == pytest.approx(near)
    # known buildings of two enemies: aim at the closer base, not between them
    far = max(others, key=lambda p: math.hypot(p[0] - sx, p[1] - sy))
    ai.known_buildings = {
        101: ["main_building", far[0], far[1], 0, 0, 3, 3, 0.0, 5],
        102: ["power_plant", near[0], near[1], 0, 0, 2, 2, 0.0, 4],
        103: ["refinery", near[0] + 64, near[1], 0, 0, 3, 3, 0.0],     # old 8-field entry
    }
    bx, by = ai._enemy_base()
    assert math.hypot(bx - near[0], by - near[1]) < 4 * TILE
    assert ai.focus_pid in (4, None)
    # the state is saved
    d = ai.to_dict()
    ai2 = AIController.from_dict(w, d)
    assert ai2.focus_pid == ai.focus_pid
    assert ai2.known_buildings[101][8] == 5


def test_ai_intel_records_owner_and_faction():
    w = World(15, "large", players=slots(3, factions=["coalition", "raiders", "coalition"]),
              fog_of_war=False)
    ai = AIController(w, 1, "normal")
    ai._think_intel()
    hq2 = hq(w, 2)
    assert ai.known_buildings[hq2.id][8] == 2
    jeep = next(u for u in w.units_of(2) if u.role == "patrol_jeep")
    assert ai.seen_units[jeep.id][4] == "coalition"
    # the raider AI decodes a coalition unit with the coalition's definitions
    mix = ai._enemy_mix()
    assert mix["count"] >= 1


def test_ai_smoke_run_with_five_ais():
    w = World(16, "large", players=slots(6))
    ais = [AIController(w, p.id, p.difficulty) for p in w.players if p.is_ai]
    assert len(ais) == 5
    t0 = time.perf_counter()
    ticks = int(90 / SIM_DT)
    for _ in range(ticks):
        for ai in ais:
            ai.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
    ms = (time.perf_counter() - t0) * 1000 / ticks
    assert ms < 25.0, f"{ms:.2f} ms per tick"
    # every AI got its economy going
    for p in w.players[1:]:
        assert len(w.buildings_of(p.id)) > 1


# ---------------------------------------------------------------------------
# app: options, loading, defeat flow, result screen
# ---------------------------------------------------------------------------

def test_new_game_options_validation():
    opts = App.new_game_options({"faction": "raiders", "difficulty": "hard", "map_size": "small",
                                 "seed": 1})
    assert [(p["faction"], p["ai"], p["difficulty"]) for p in opts["players"]] == \
        [("raiders", False, None), ("coalition", True, "hard")]
    assert opts["map_type"] == "mixed" and opts["weather"] == "clear"
    # a small map is a duel: extra slots are dropped
    opts = App.new_game_options({"map_size": "small", "players": slots(6)})
    assert len(opts["players"]) == 2
    # slot 0 is always the human, random / bad values are resolved
    raw = [{"faction": "random", "ai": True},
           {"faction": "random", "ai": True, "difficulty": "hard"},
           {"faction": "bogus", "ai": False, "difficulty": "silly"}]
    opts = App.new_game_options({"map_size": "giant", "players": raw, "map_type": "swamp",
                                 "weather": "rain", "difficulty": "x"})
    ps = opts["players"]
    assert len(ps) == 3 and not ps[0]["ai"] and ps[1]["ai"] and ps[2]["ai"]
    assert all(p["faction"] in data.FACTIONS for p in ps)
    assert ps[2]["difficulty"] == "normal" and ps[0]["difficulty"] is None
    assert opts["map_type"] == "mixed" and opts["weather"] == "clear"
    assert opts["faction"] == ps[0]["faction"] and opts["difficulty"] == "hard"
    # a lone slot gets an opponent
    assert len(sanitize_players([{"faction": "coalition"}], "medium")) == 2
    for size in MAP_SIZES:
        assert len(sanitize_players(slots(6), size)) == max_players(size)


def test_random_factions_have_one_seed_keyed_resolver():
    """"random" is resolved the same way by the New Game options, by
    World.player_slots and by the New Game screen (menus.slot_factions):
    keyed by the seed and the slot, independent of the other slots."""
    from wasteland.menus import slot_colors, slot_factions
    raw = [{"faction": "random", "ai": False},
           {"faction": "random", "ai": True, "difficulty": "hard"},
           {"faction": "raiders", "ai": True},
           {"faction": "random", "ai": True}]
    seen = set()
    for seed in range(1, 40):
        o = App.new_game_options({"map_size": "large", "seed": seed, "players": raw})
        got = [p["faction"] for p in o["players"]]
        assert got == [p["faction"] for p in World.player_slots(raw, seed=seed)]
        assert got == slot_factions([p["faction"] for p in raw], seed)
        assert got == [resolve_faction(p["faction"], seed, i) for i, p in enumerate(raw)]
        assert got[2] == "raiders" and o["faction"] == got[0]
        assert App.new_game_options({"map_size": "large", "seed": seed, "players": raw}) == o
        seen.add(tuple(got))
    assert len(seen) > 4                         # it really is random per seed
    # a legacy duel with a random human: slot 0 resolved by the same draw
    for seed in (3, 4, 5, 6):
        o = App.new_game_options({"faction": "random", "seed": seed})
        assert o["faction"] == resolve_faction("random", seed, 0)
        assert o["players"][1]["faction"] == data.other_faction(o["faction"])
    # a missing / bad seed is drawn once, so the options stay self-consistent
    o = App.new_game_options({"faction": "random", "seed": "x"})
    assert isinstance(o["seed"], int) and o["faction"] == resolve_faction("random", o["seed"], 0)
    # the slot colours the New Game screen shows are the in-game Player.color
    # (a random slot before a fixed one used to shift the fixed one's colour)
    m = GameMap.generate(4, 96, num_players=4)
    for facs in (["coalition", "random", "raiders", "raiders"],
                 ["coalition", "raiders", "random", "raiders"],
                 ["random", "coalition", "coalition", "random"]):
        players = [{"faction": f, "ai": i > 0, "difficulty": "normal"}
                   for i, f in enumerate(facs)]
        for seed in (1, 2, 3, 8, 13):
            o = App.new_game_options({"map_size": "medium", "seed": seed, "players": players})
            w = World(o["seed"], "medium", players=o["players"], _map=m, _empty=True)
            assert slot_colors(facs, seed) == [p.color for p in w.players]
            w2 = World(seed, "medium", players=players, _map=m, _empty=True)
            assert [p.color for p in w2.players] == [p.color for p in w.players]


def test_storm_banner_never_covers_the_messages(bank, monkeypatch):
    """The storm banner (top centre) and the message stack (top left) do not
    overlap at any supported window size, in the warning and in the storm,
    with the longest storm message on the first row."""
    from wasteland.hud import Sidebar
    for res in ((1024, 600), (1280, 720), (1920, 1080)):
        pygame.event.clear()
        a = App(["--windowed", "--no-sound"], settings=UserSettings(resolution=res),
                sprites=bank)
        a.force_mouse_focus = False
        a.step(1 / 60)
        assert a.screen.get_size() == res
        a.start_new_game({"map_size": "small", "seed": 3, "weather": "sandstorm"})
        g = run_until(a, GameScene)
        hud = g.hud
        vr = g.camera.view_rect
        assert hud.storm_banner(vr) is None             # clear sky: the old corner
        assert hud.notifications_pos(vr) == (vr.x + 12, vr.y + 10)
        for state in ({"state": "warning", "eta": 29.0, "remaining": 0.0},
                      {"state": "storm", "eta": None, "remaining": 118.0}):
            monkeypatch.setattr(Sidebar, "storm_info", lambda self, st=state: dict(st))
            hud.notifications.items.clear()
            hud._storm_event({"type": "storm_warning", "eta": 30})
            hud._storm_event({"type": "storm_start"})
            for k in range(4):
                hud.notify(f"Unit lost {k}", "bad")
            band = hud.storm_banner(vr)[0]
            plates = hud.notifications.rects(*hud.notifications_pos(vr))
            assert len(plates) == 6
            for r in plates:
                assert not r.colliderect(band), (res, state["state"], r, band)
                assert vr.contains(r)
            for t in (0.0, 0.5):                        # both phases of the warning flash
                hud.time = t
                assert hud.notifications_pos(vr)[1] == band.bottom + 6
                a.draw()
        monkeypatch.undo()
        pygame.event.clear()


def test_command_line_options():
    a = parse_args(["--quickstart", "raiders", "--players", "4", "--map-type", "mountain",
                    "--weather", "sandstorm", "--map-size", "large"])
    assert a.players == 4 and a.map_type == "mountain" and a.weather == "sandstorm"
    assert parse_args([]).players is None


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1024, 600))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


def run_until(app, cls, limit=600, dt=1 / 30):
    for _ in range(limit):
        if isinstance(app.top, cls):
            return app.top
        app.step(dt)
    raise AssertionError(f"{cls.__name__} did not appear (top={type(app.top).__name__})")


@pytest.fixture()
def app(bank):
    pygame.event.clear()
    a = App(["--windowed", "--no-sound"], settings=UserSettings(resolution=(1024, 600)),
            sprites=bank)
    a.force_mouse_focus = False
    a.step(1 / 60)
    yield a
    pygame.event.clear()


def test_three_player_game_and_the_humans_defeat(app, bank):
    warmed = []
    real = bank.warm_colors
    bank.warm_colors = lambda pairs, progress_cb=None: (warmed.append(list(pairs)),
                                                       real(pairs, progress_cb))
    try:
        app.start_new_game({"map_size": "medium", "seed": 77, "fog_of_war": True,
                            "players": [{"faction": "raiders", "ai": False},
                                        {"faction": "raiders", "ai": True, "difficulty": "hard"},
                                        {"faction": "coalition", "ai": True,
                                         "difficulty": "easy"}]})
        assert isinstance(app.top, LoadingScene)
        g = run_until(app, GameScene)
    finally:
        del bank.warm_colors
    w = g.world
    assert len(w.players) == 3 and g.pid == 0
    assert sorted((a.pid, a.difficulty) for a in g.ais) == [(1, "hard"), (2, "easy")]
    # player 1 (a second Raiders side) is not red: its trim was pre-rendered
    assert w.players[1].color != tuple(data.FACTIONS["raiders"].color)
    assert warmed and ("raiders", w.players[1].color) in warmed[0]
    assert extra_colors(w) == [("raiders", w.players[1].color)]
    assert w.players[2].color == tuple(data.FACTIONS["coalition"].color)
    assert g.renderer._pcolors == {1: w.players[1].color}
    meta = g.save_meta()
    assert meta["players"] == 3 and meta["difficulty"] == "hard"
    for _ in range(10):
        app.step(1 / 30)                   # draws the coloured sprites
    # the human is wiped out while both AIs still stand
    for e in list(w.entities.values()):
        if e.owner == 0:
            w.kill(e)
    go = run_until(app, GameOverScene)
    assert not go.victory and not go.is_draw and go.title == "Defeat"
    assert not w.game_over and w.players[0].defeated
    ok, msg = app.save_current_game(2)
    assert not ok and "defeated" in msg
    app.draw()
    cols = GameOverScene.column_order(w, 0)
    assert [p.id for p in cols] == [0, 1, 2]
    assert GameOverScene.player_status(w, w.players[0])[0] == "DEFEATED"
    assert GameOverScene.player_status(w, w.players[1])[0] == "FIGHTING ON"
    # a six player result screen fits the minimum window
    g.world = World(3, "large", players=slots(6), _empty=True)
    g.world.winner = 3
    g.world.game_over = True
    go6 = GameOverScene(app, False)
    r = go6.window_rect()
    assert r.w <= 1024 - 40 and r.w >= 900
    app.push(go6)
    app.draw()
    assert GameOverScene.player_status(g.world, g.world.players[3])[0] == "WINNER"


def test_an_ai_elimination_is_announced(app):
    app.start_new_game({"map_size": "medium", "seed": 5,
                        "players": slots(3, diffs=["normal", "normal"])})
    g = run_until(app, GameScene)
    msgs = []
    g.notify = lambda m, kind="info": msgs.append(m)
    for e in list(g.world.entities.values()):
        if e.owner == 2:
            g.world.kill(e)
    for _ in range(5):
        app.step(1 / 30)
    assert any("AI 3 (Normal) has been eliminated" in m for m in msgs)
    assert not any(isinstance(s, GameOverScene) for s in app.scenes)


# ---------------------------------------------------------------------------
# sprites
# ---------------------------------------------------------------------------

def test_sprite_keys_only_change_for_extra_colours(bank):
    green = data.PLAYER_COLORS[2]
    default = bank.building("raiders", "power_plant", "complete")
    same = bank.building("raiders", "power_plant", "complete",
                         color=data.FACTIONS["raiders"].color)
    assert same is default
    other = bank.building("raiders", "power_plant", "complete", color=green)
    assert other is not default
    assert ("b", "raiders", "power_plant", "complete") in bank._building_sprites
    assert ("b", "raiders", "power_plant", "complete", green) in bank._building_sprites
    body = bank.unit_body("raiders", "buggy", 0.0, color=green)
    assert body is not bank.unit_body("raiders", "buggy", 0.0)
    assert ("body", "raiders", "buggy", 0, green) in bank._unit_sprites
    t0 = time.perf_counter()
    bank.warm_colors([("coalition", data.PLAYER_COLORS[0])])     # its own colour: nothing
    assert time.perf_counter() - t0 < 0.05
