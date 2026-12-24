"""New Game screen (ARCHITECTURE section 28): player slot table, map options,
live map preview, persisted setup and the start of a free-for-all game."""
import itertools

import pygame
import pytest

from wasteland import data
from wasteland.app import App, GameScene, LoadingScene
from wasteland.menus import (RANDOM_SLOT_COLOR, WEATHER_TIP, MainMenuScene, NewGameScene,
                             slot_colors)
from wasteland.preview import PreviewCache
from wasteland.settings import UserSettings
from wasteland.ui_widgets import Dropdown, Segmented


def post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def click(app, pos, button=1):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)
    post(pygame.MOUSEBUTTONUP, pos=pos, button=button)
    app.step(1 / 60)


def key(app, k, uni=""):
    post(pygame.KEYDOWN, key=k, mod=0, unicode=uni, scancode=0)
    post(pygame.KEYUP, key=k, mod=0, unicode=uni, scancode=0)
    app.step(1 / 60)


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


def make_app(bank, res=(1280, 720), settings=None):
    s = settings or UserSettings()
    s.resolution = list(res)
    pygame.event.clear()
    a = App(["--windowed", "--no-sound"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    a.step(1 / 60)
    return a


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    yield tmp_path
    pygame.event.clear()


def open_ng(app) -> NewGameScene:
    app.open_new_game()
    ng = app.top
    assert isinstance(ng, NewGameScene)
    return ng


def visible_rects(ng):
    return [(w, w.rect) for w in ng.ui.widgets if w.visible]


@pytest.mark.parametrize("res", [(1024, 600), (1280, 720), (1920, 1080)])
@pytest.mark.parametrize("size,players", [("giant", 6), ("small", 2), ("medium", 3)])
def test_layout_fits_the_window_without_overlaps(bank, home, res, size, players):
    app = make_app(bank, res)
    assert app.screen.get_size() == res
    ng = open_ng(app)
    ng._set_size(size)
    ng._set_players(players)
    win = ng.window_rect()
    assert app.screen.get_rect().contains(win)
    c = ng.content_rect()
    rects = visible_rects(ng)
    for w, r in rects:
        assert c.contains(r), (type(w).__name__, getattr(w, "label", ""), r, c)
    for (w1, r1), (w2, r2) in itertools.combinations(rects, 2):
        assert not r1.colliderect(r2), (getattr(w1, "label", ""), r1, getattr(w2, "label", ""), r2)
    # the preview, its caption and the faction box are clear of every widget
    for name in ("preview", "caption", "water_cap", "info"):
        area = ng.L[name]
        assert c.contains(area), name
        assert area.h > 0
        for w, r in rects:
            assert not r.colliderect(area), (name, getattr(w, "label", ""))
    assert ng.L["preview"].w >= 250 and ng.L["info"].h >= 100
    # the segmented option labels fit their cells
    from wasteland.ui_widgets import font
    for w, _ in rects:
        if isinstance(w, Segmented):
            for cell, (_, lab) in zip(w._cells(), w.options):
                assert font(16, True).size(lab)[0] <= cell.w, (lab, cell)
    # section 47: the Water Dropdown's labels fit its box, its list stays on
    # screen; the two caption lines do not overlap
    dd = ng.water_dd
    for _, lab in dd.options:
        assert font(16).size(lab)[0] <= dd.box.w - 34, lab
    assert app.screen.get_rect().contains(dd._list_rect())
    assert not ng.L["caption"].colliderect(ng.L["water_cap"])
    assert not ng.L["water_cap"].colliderect(ng.L["info"])
    # the old bug: BACK over the fog toggle at 1024x600
    back = next(w for w in ng.ui.widgets if getattr(w, "label", "") == "BACK")
    assert not back.rect.colliderect(ng.fog_toggle.rect)
    app.draw()


def test_player_count_follows_the_map_size(bank, home):
    app = make_app(bank)
    ng = open_ng(app)
    ng._set_size("giant")
    ng._set_players(6)
    assert ng.num_players == 6 and all(dd.visible for dd in ng.faction_dds)
    assert [v for v, _ in ng.np_seg.options] == [2, 3, 4, 5, 6]
    ng._set_size("small")
    assert ng.num_players == 2
    assert [v for v, _ in ng.np_seg.options] == [2] and ng.np_seg.value == 2
    assert [dd.visible for dd in ng.faction_dds] == [True, True, False, False, False, False]
    assert ng.diff_segs[0] is None and not ng.diff_segs[2].visible
    assert len(ng.options()["players"]) == 2
    ng._set_size("medium")
    assert ng.num_players == 2                     # clamps, never grows by itself
    ng._set_players(6)
    assert ng.num_players == 4                     # medium holds 4
    ng._set_size("large")
    assert ng.num_players == 4
    # clicking the size cell does the same through the widgets
    ng._set_players(6)
    click(app, ng.size_seg._cells()[0].center)
    assert ng.map_size == "small" and ng.num_players == 2


def test_slots_build_the_options(bank, home):
    app = make_app(bank)
    ng = open_ng(app)
    click(app, ng.size_seg._cells()[4].center)               # Giant
    click(app, ng.np_seg._cells()[2].center)                 # 4 players
    assert ng.map_size == "giant" and ng.num_players == 4
    dd = ng.type_seg                                         # (section 102: a Dropdown)
    click(app, dd.box.center)
    lr = dd._list_rect()
    row = [v for v, _ in dd.options].index("mountain")
    assert dd.open and app.screen.get_rect().contains(lr)
    click(app, (lr.centerx, lr.y + 2 + row * Dropdown.ROW_H + Dropdown.ROW_H // 2))
    assert not dd.open and dd.value == ng.map_type == "mountain"
    click(app, ng.weather_seg._cells()[1].center)            # Sandstorms
    ng._set_faction(0, "raiders")
    ng._set_faction(1, "raiders")
    ng._set_faction(2, "coalition")
    ng._set_faction(3, "random")
    click(app, ng.diff_segs[1]._cells()[0].center)           # AI 2: easy
    click(app, ng.diff_segs[2]._cells()[2].center)           # AI 3: hard
    click(app, ng.diff_segs[3]._cells()[1].center)           # AI 4: normal
    ng.seed_input.value = ng.seed_text = "777"
    o = ng.options()
    assert o["players"] == [
        {"faction": "raiders", "ai": False, "difficulty": None},
        {"faction": "raiders", "ai": True, "difficulty": "easy"},
        {"faction": "coalition", "ai": True, "difficulty": "hard"},
        {"faction": "random", "ai": True, "difficulty": "normal"}]
    assert o["faction"] == "raiders" and o["difficulty"] == "hard"
    assert (o["map_size"], o["map_type"], o["weather"], o["seed"]) == \
        ("giant", "mountain", "sandstorm", 777)
    assert o["resources"] == "mid" and o["fog_of_war"] is True
    # hidden slots keep their choices but are not part of the game
    ng._set_players(2)
    assert len(ng.options()["players"]) == 2 and ng.difficulty == "easy"
    ng._set_players(4)
    assert ng.options()["players"][2]["faction"] == "coalition"
    # the legacy setter: one difficulty for every AI
    ng.difficulty = "hard"
    assert {p["difficulty"] for p in ng.options()["players"][1:]} == {"hard"}
    assert all(seg.value == "hard" for seg in ng.diff_segs[1:])
    # the validated options of the app keep the slots
    v = App.new_game_options(ng.options())
    assert [p["faction"] for p in v["players"][:3]] == ["raiders", "raiders", "coalition"]
    assert v["players"][3]["faction"] in data.FACTIONS


def test_opponent_follows_the_human_faction_until_chosen(bank, home):
    app = make_app(bank)
    ng = open_ng(app)
    assert ng.factions() == ["coalition", "raiders"]
    key(app, pygame.K_RIGHT)                       # Left / Right cycle your faction
    assert ng.faction == "raiders" and ng.slots[1]["faction"] == "coalition"
    assert ng.faction_dds[0].value == "raiders" and ng.faction_dds[1].value == "coalition"
    key(app, pygame.K_RIGHT)
    assert ng.faction == "random"
    key(app, pygame.K_LEFT)
    key(app, pygame.K_LEFT)
    assert ng.faction == "coalition" and ng.slots[1]["faction"] == "raiders"
    ng._set_faction(1, "coalition")                # the player picks the opponent: it stays
    ng._set_faction(0, "raiders")
    assert ng.slots[1]["faction"] == "coalition"


def test_random_factions_colours_and_resolution(bank, home):
    assert slot_colors(["coalition", "raiders"]) == \
        [tuple(c) for c in data.assign_player_colors(["coalition", "raiders"])]
    # without a seed a random slot is grey and the others a best guess
    cols = slot_colors(["raiders", "random", "coalition", "raiders"])
    assert cols[1] == RANDOM_SLOT_COLOR
    assert cols[0] == tuple(data.FACTIONS["raiders"].color)
    assert cols[2] == tuple(data.FACTIONS["coalition"].color)
    assert cols[3] not in (cols[0], cols[2], RANDOM_SLOT_COLOR)
    # with a seed every slot gets the colour of its resolved faction's slot
    for seed in range(1, 30):
        facs = ["coalition", "random", "raiders", "raiders"]
        o = App.new_game_options({"seed": seed, "map_size": "large", "players": [
            {"faction": f, "ai": i > 0} for i, f in enumerate(facs)]})
        real = [tuple(c) for c in data.assign_player_colors(
            [p["faction"] for p in o["players"]])]
        assert slot_colors(facs, seed) == real
        hidden = slot_colors(facs, seed, reveal=False)
        assert hidden[1] == RANDOM_SLOT_COLOR and hidden[2:] == real[2:]
        assert real[3] == data.PLAYER_COLORS[3]    # always gold (it used to show green)
    app = make_app(bank)
    ng = open_ng(app)
    ng._set_size("large")
    ng._set_players(3)
    ng._set_faction(0, "random")
    ng._set_faction(2, "random")
    # a fixed seed: the real colours; an empty seed field: grey "?" slots
    assert RANDOM_SLOT_COLOR not in ng.colors()
    ng._set_seed("")
    assert ng.colors()[0] == RANDOM_SLOT_COLOR and ng.colors()[2] == RANDOM_SLOT_COLOR
    o = ng.options()
    assert o["seed"] == ng.blank_seed == ng.options()["seed"]
    assert ng.colors()[1] == slot_colors(ng.factions(), o["seed"])[1]
    assert o["faction"] == "random" and o["players"][0]["faction"] == "random"
    v = App.new_game_options(o)
    assert all(p["faction"] in data.FACTIONS for p in v["players"])
    assert v["faction"] == v["players"][0]["faction"]
    app.draw()                                     # the "?" swatches and the info box


def test_slot_swatches_and_markers_are_the_in_game_colours(bank, home, monkeypatch):
    """Every swatch and preview start marker of the New Game screen shows the
    Player.color the slot really gets, also for fixed slots after a "Random"
    one (it used to leave the random slot out of the colour assignment)."""
    from wasteland import preview
    marks = {}
    real_marker = preview.draw_start_marker
    monkeypatch.setattr(preview, "draw_start_marker", lambda surf, pos, r, col, n: (
        marks.__setitem__(n, tuple(col)), real_marker(surf, pos, r, col, n)))
    shown = []
    real_surface = preview.PreviewCache.surface
    monkeypatch.setattr(preview.PreviewCache, "surface",
                        lambda self, key, size, colors=None, n=None: (
                            shown.append([tuple(c) for c in colors]),
                            real_surface(self, key, size, colors, n))[1])
    facs = ["coalition", "random", "raiders", "raiders"]
    # a seed where Random draws Raiders (the worst case: two colours move)
    seed = next(s for s in range(1, 99)
                if App.new_game_options({"seed": s, "players": [
                    {"faction": f, "ai": i > 0} for i, f in enumerate(facs)]}
                )["players"][1]["faction"] == "raiders")
    app = make_app(bank, (1024, 600))
    ng = open_ng(app)
    ng._set_size("medium")
    ng._set_players(4)
    for i, f in enumerate(facs):
        ng._set_faction(i, f)
    ng.seed_input.value = ng.seed_text = str(seed)
    ng._map_changed()
    ng._request_now()
    assert ng.cache.wait(ng._key, 20) is not None
    marks.clear()
    shown.clear()
    app.draw()
    assert ng.preview_state()[0] == "ready" and shown
    swatches = [marks[n] for n in range(1, 5)]
    key(app, pygame.K_RETURN)
    for _ in range(600):
        if isinstance(app.top, GameScene):
            break
        app.step(1 / 30)
    w = app.top.world
    game = [p.color for p in w.players]
    assert [p.faction for p in w.players] == ["coalition", "raiders", "raiders", "raiders"]
    assert swatches == game and shown[-1] == game
    assert game[2] != tuple(data.FACTIONS["raiders"].color)


def test_weather_tip_states_the_real_storm_schedule():
    def mins(sec):
        return f"{round(sec / 60, 1):g}"
    f0, f1 = data.STORM_FIRST
    i0, i1 = (v + data.STORM_DURATION for v in data.STORM_INTERVAL)
    assert f"first storm hits after {mins(f0)}-{mins(f1)} minutes" in WEATHER_TIP
    assert f"every {mins(i0)}-{mins(i1)} minutes" in WEATHER_TIP
    assert f"lasts {mins(data.STORM_DURATION)} minutes" in WEATHER_TIP
    # today's numbers, as the player reads them
    assert "after 7-11 minutes" in WEATHER_TIP and "every 11-17 minutes" in WEATHER_TIP
    assert "10-15" not in WEATHER_TIP


def test_preview_is_debounced_generated_and_drawn(bank, home):
    app = make_app(bank, (1024, 600))
    ng = open_ng(app)
    assert ng._key == ng.map_key() and ng._key is not None   # asked for at once
    assert ng.cache.wait(ng._key, 20) is not None
    app.step(1 / 60)
    app.draw()
    assert ng.preview_state()[0] == "ready"
    shown = ng._shown
    assert shown is not None and shown.get_size() == ng.L["preview"].inflate(-8, -8).size
    # a seed change waits for the debounce before the cache is asked
    old = ng._key
    ng._set_seed("4242")
    assert ng.preview_state()[0] == "pending" and ng._key == old
    ng.update(0.1)
    assert ng._key == old                          # still typing
    ng.update(0.2)
    assert ng._key == ng.map_key() != old
    assert ng._key[0] == 4242
    app.draw()                                     # "Generating..." over the old picture
    assert ng.cache.wait(ng._key, 20) is not None
    app.draw()
    assert ng.preview_state()[0] == "ready" and ng._shown is not shown
    # a faction change recolours the markers without a new map
    n = ng.cache.generated
    ng._set_faction(1, "coalition")
    app.draw()
    assert ng.cache.generated == n and ng.preview_state()[0] == "ready"
    # the player count and map type change the map
    ng._set_size("large")
    ng._set_players(5)
    ng._set_map_type("open")
    ng.update(0.3)
    assert ng._key == (4242, 128, 5, "mid", "open")
    m = ng.cache.wait(ng._key, 20)
    assert m is not None and len(m.start_positions) >= 5
    # no seed: nothing to preview (the game draws a random one)
    ng._set_seed("")
    ng.update(0.3)
    assert ng.preview_state() == ("none", None)
    app.draw()


def test_preview_error_is_shown_not_raised(bank, home):
    app = make_app(bank)

    def boom(k):
        raise RuntimeError("no map today")

    app.preview_cache = PreviewCache(generate=boom)
    ng = open_ng(app)
    ng.cache.wait(ng._key, 10)
    app.step(1 / 60)
    state, err = ng.preview_state()
    assert state == "error" and "no map today" in err
    app.draw()


def test_dropdown_popup_wins_over_the_widgets_below(bank, home):
    app = make_app(bank, (1024, 600))
    ng = open_ng(app)
    ng._set_size("giant")
    ng._set_players(6)
    dd = ng.faction_dds[5]                         # last row: its list covers the map size row
    click(app, dd.box.center)
    assert dd.open
    lr = dd._list_rect()
    assert lr.bottom <= app.screen.get_height()
    row = pygame.Rect(lr.x, lr.y + 2 + 2 * Dropdown.ROW_H, lr.w, Dropdown.ROW_H)
    under = [w for w in ng.ui.widgets if w is not dd and w.visible and w.rect.colliderect(row)]
    assert under                                   # the popup really covers something
    size, seed = ng.map_size, ng.seed_text
    click(app, (row.x + 10, row.centery))
    assert ng.slots[5]["faction"] == "random" and not dd.open
    assert ng.map_size == size and ng.seed_text == seed
    # Escape closes an open list first, then leaves the screen
    click(app, dd.box.center)
    key(app, pygame.K_ESCAPE)
    assert not dd.open and app.top is ng
    key(app, pygame.K_ESCAPE)
    assert isinstance(app.top, MainMenuScene)


def test_setup_is_saved_and_restored(bank, home):
    app = make_app(bank)
    ng = open_ng(app)
    ng._set_size("huge")
    ng._set_players(5)
    ng._set_map_type("mountain")
    ng._set_weather("sandstorm")
    ng._set_resources("high")
    ng._set_fog(False)
    ng._set_faction(0, "raiders")
    ng._set_faction(1, "raiders")
    ng._set_faction(3, "coalition")
    ng._set_slot_diff(2, "hard")
    ng._set_slot_diff(4, "easy")
    started = []
    app.start_new_game = started.append
    ng.start()
    assert started and len(started[0]["players"]) == 5
    s = UserSettings.load()                        # from settings.json
    assert (s.map_size, s.num_players, s.map_type, s.weather, s.resources, s.fog_of_war) == \
        ("huge", 5, "mountain", "sandstorm", "high", False)
    assert s.difficulty == "hard" and len(s.ai_slots) == 5
    assert s.ai_slots[0] == {"faction": "raiders", "difficulty": "normal"}
    assert s.ai_slots[3] == {"faction": "random", "difficulty": "easy"}
    app2 = make_app(bank, settings=s)
    app2.last_faction = "raiders"
    ng2 = open_ng(app2)
    assert (ng2.map_size, ng2.num_players, ng2.map_type, ng2.weather, ng2.resources, ng2.fog) == \
        ("huge", 5, "mountain", "sandstorm", "high", False)
    assert ng2.factions() == ["raiders", "raiders", "random", "coalition", "random"]
    assert [sl["difficulty"] for sl in ng2.slots[1:5]] == ["normal", "hard", "normal", "easy"]
    assert ng2.size_seg.value == "huge" and ng2.weather_seg.value == "sandstorm"
    assert not ng2.fog_toggle.value and ng2.np_seg.value == 5
    assert ng2.options()["players"] == started[0]["players"]


def test_old_settings_without_slots_give_the_classic_duel(bank, home):
    s = UserSettings()
    s.difficulty = "easy"
    s.num_players = 6                              # but a small map
    s.map_size = "small"
    app = make_app(bank, settings=s)
    ng = open_ng(app)
    assert ng.num_players == 2
    assert ng.players() == [{"faction": "coalition", "ai": False, "difficulty": None},
                            {"faction": "raiders", "ai": True, "difficulty": "easy"}]


def test_enter_starts_a_four_player_game(bank, home):
    app = make_app(bank, (1024, 600))
    ng = open_ng(app)
    ng._set_size("medium")
    ng._set_players(4)
    ng._set_map_type("open")
    ng._set_weather("sandstorm")
    ng._set_faction(2, "coalition")
    ng._set_faction(3, "random")
    ng._set_slot_diff(1, "easy")
    ng._set_slot_diff(2, "hard")
    ng._set_slot_diff(3, "normal")
    ng.seed_input.value = ng.seed_text = "31337"
    key(app, pygame.K_RETURN)
    assert isinstance(app.top, LoadingScene)
    o = app.top.new_game
    assert o["map_type"] == "open" and o["weather"] == "sandstorm" and o["seed"] == 31337
    for _ in range(600):
        if isinstance(app.top, GameScene):
            break
        app.step(1 / 30)
    g = app.top
    assert isinstance(g, GameScene)
    w = g.world
    assert len(w.players) == 4 and w.map.width == 96
    assert w.map_type == "open" and w.weather == "sandstorm"
    assert [p.is_ai for p in w.players] == [False, True, True, True]
    assert [p.faction for p in w.players[:3]] == ["coalition", "raiders", "coalition"]
    assert w.players[3].faction in data.FACTIONS
    assert [a.pid for a in g.ais] == [1, 2, 3]
    assert [a.difficulty for a in g.ais] == ["easy", "hard", "normal"]
    assert [p.difficulty for p in w.players] == [None, "easy", "hard", "normal"]
    assert len({p.color for p in w.players}) == 4
    s = UserSettings.load()
    assert s.num_players == 4 and s.map_type == "open" and s.weather == "sandstorm"
