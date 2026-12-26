"""Section 109: map themes in the menus, the preview thread, rich oil fields, the AI."""
import threading
import time

import pygame
import pytest

from wasteland import app as app_mod
from wasteland import data, hud, net, preview, saveload
from wasteland import multiplayer as mp
from wasteland.ai import RICH_EXTRA_RIGS, AIController
from wasteland.app import App, GameScene, LoadingScene
from wasteland.custommap import shipped
from wasteland.mapgen import (GENERATOR_VERSION, SCENERY_DUNE, SCENERY_FOREST, SCENERY_WRECKS, GameMap,
                              GenerationCancelled)
from wasteland.menus import MAP_TYPE_TIP, MAP_TYPE_TIPS, RICH_TIP, SLOW_GROUND_TIP, TIPS
from wasteland.settings import MAP_TYPE_NAMES, MAP_TYPES, TILE, UserSettings
from wasteland.ui_widgets import Dropdown, font, wrap_text
from wasteland.world import World


class _Bank:                       # the menus need no models
    _app_warm = True


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    yield tmp_path
    pygame.event.clear()


def make_app(res=(1280, 720), **kw):
    s = UserSettings(**kw)
    s.resolution = list(res)
    pygame.init()
    pygame.event.clear()
    a = App(["--windowed", "--no-sound"], settings=s, sprites=_Bank())
    a.force_mouse_focus = False
    a.step(1 / 60)
    return a


def click(app, pos):
    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        pygame.event.post(pygame.event.Event(kind, button=1, pos=(int(pos[0]), int(pos[1]))))
        app.step(1 / 60)


def pick(app, dd, value):
    """Choose ``value`` in a dropdown with the mouse."""
    click(app, dd.box.center)
    assert dd.open
    lr = dd._list_rect()
    assert app.screen.get_rect().contains(lr) and not lr.colliderect(dd.box)
    i = [v for v, _ in dd.options].index(value)
    click(app, (lr.centerx, lr.y + 2 + dd.ROW_H * i + dd.ROW_H // 2))
    assert not dd.open


# ---------------------------------------------------------------------------
# menus
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("res", [(1024, 600), (1280, 720), (1920, 1080)])
def test_new_game_offers_every_map_type(home, res):
    app = make_app(res)
    app.open_new_game()
    ng = app.top
    dd = ng.type_seg
    assert isinstance(dd, Dropdown) and [v for v, _ in dd.options] == \
        list(MAP_TYPES) + [("own", d["name"]) for d in shipped()]     # (section 121)
    for _, lab in dd.options:
        assert font(16).size(lab)[0] <= dd.box.w - 34, lab
    for t in MAP_TYPES:
        pick(app, dd, t)
        assert ng.map_type == t == ng.options()["map_type"] and ng.map_key()[4] == t
        assert MAP_TYPE_NAMES[t] in preview.caption("medium", t, 2)
        assert f"{MAP_TYPE_NAMES[t]}: " in MAP_TYPE_TIP
    assert len(wrap_text(MAP_TYPE_TIP, 340, 14)) == len(MAP_TYPES)      # one line each
    # remembered for the next time
    pick(app, dd, "crater")
    app.start_new_game = lambda o: None
    ng.start()
    app.open_new_game()
    assert app.top.map_type == "crater" and UserSettings.load().map_type == "crater"


@pytest.mark.parametrize("res", [(1024, 600), (1280, 720)])
def test_lobby_offers_every_map_type(home, res):
    app = make_app(res)
    h = net.HostSession("Game", "Host", port=0, discovery_port=47993)
    c = net.ClientSession("127.0.0.1", h.port, "Guest")
    guest = make_app(res)
    try:
        app.push(mp.LobbyScene(app, h))
        guest.push(mp.LobbyScene(guest, c))
        for t in ("canyon", "crater", "city", "riverbed"):
            pick(app, next(w for w in app.top.ui.widgets if w.label == "Map type"), t)
            assert h.lobby["options"]["map_type"] == t and app.top.map_key()[4] == t
        for _ in range(60):
            app.step(1 / 60)
            guest.step(1 / 60)
            time.sleep(0.003)
        w = next(w for w in guest.top.readonly if w.label == "Map type")
        assert w.current_label() == "Dry riverbed"
        assert mp.game_options({"options": c.lobby["options"]})["map_type"] == "riverbed"
        h.set_option("map_type", "swamp")
        assert h.lobby["options"]["map_type"] == "riverbed"
    finally:
        c.close()
        h.close()


def test_another_version_cannot_join(monkeypatch):
    # every computer generates the map itself: raise net.PROTO with the generator
    # (3: hand-made maps travel whole, section 120)
    assert (GENERATOR_VERSION, net.PROTO) == (8, 3)
    h = net.HostSession("Game", "Host", port=0, discovery_port=47993)
    try:
        monkeypatch.setattr(net, "PROTO", 1)
        c = net.ClientSession("127.0.0.1", h.port, "Old")
        monkeypatch.undo()
        for _ in range(40):
            h.pump()
            c.pump()
            time.sleep(0.003)
        assert c.closed and "different version" in c.error
        assert not any(s["name"] == "Old" for s in h.lobby["slots"])
    finally:
        h.close()


# ---------------------------------------------------------------------------
# preview thread
# ---------------------------------------------------------------------------

def test_quick_changes_drop_the_stale_maps(home):
    go = threading.Event()
    made = []

    def slow(key):
        go.wait(20)
        made.append(key)
        return GameMap.generate(key[0], 64, 2)

    app = make_app()
    app.preview_cache = preview.PreviewCache(generate=slow)
    app.open_new_game()
    ng = app.top
    first = ng.map_key()
    for seed in range(100, 110):
        ng._set_seed(str(seed))
        for _ in range(20):
            app.step(1 / 60)
        assert ng.preview_state()[0] == "pending"        # and the screen goes on drawing
    go.set()
    assert app.preview_cache.wait(ng.map_key(), 20) is not None
    assert made == [first, ng.map_key()]                 # only the running and the last one


def test_take_hands_the_map_over():
    c = preview.PreviewCache()
    k = c.request(5, 64, 2)
    m = c.wait(k, 20)
    assert c.take(k) is m and c.get(k) is None and c.take(k) is None
    gate = threading.Event()
    c = preview.PreviewCache(generate=lambda key: gate.wait(20) and "map")
    c.request(5, 64, 2)
    assert c.take(k, 0.01) is None and c.pending(k)
    gate.set()
    assert c.take(k, 20) == "map" and not c.pending(k)


def _load(app, frames=400):
    """Step until the loading screen has built its world; returns it."""
    built = []
    real = World.__init__

    def init(self, *a, **kw):
        real(self, *a, **kw)
        built.append((self, kw.get("_map")))
    World.__init__ = init
    try:
        for _ in range(frames):
            app.step(1 / 60)
            if built:
                return built[0]
    finally:
        World.__init__ = real
    raise AssertionError("no world")


@pytest.mark.parametrize("when", ["ready", "pending", "failed", "none"])
def test_a_game_starts_on_the_previewed_map(home, when):
    app = make_app(num_players=2, map_size="small", map_type="canyon")
    gen = [0]

    def generate(key):
        gen[0] += 1
        if when == "failed":
            raise RuntimeError("no")
        if when == "pending":
            time.sleep(0.4)
        return preview._generate(key)
    app.preview_cache = preview.PreviewCache(generate=generate)
    if when == "none":
        app.start_new_game({"map_size": "small", "map_type": "canyon", "seed": 4711})
    else:
        app.open_new_game()
        ng = app.top
        ng._set_seed("4711")
        ng._request_now()
        if when != "pending":
            app.preview_cache.wait(ng.map_key(), 20)
        ng.start()
    w, m = _load(app)
    assert (w.map is m) == (when != "failed")
    ref = World(4711, "small", map_type="canyon")
    assert w.map.to_dict() == ref.map.to_dict() and w.map.tiles == ref.map.tiles
    assert w.map_type == "canyon" and w.water == ref.water
    key = preview.make_key(4711, "small", 2, "mid", "canyon")
    assert app.preview_cache.get(key) is None            # never shared with the preview


class _Candidates:
    """Stands in for ``GameMap.generate``: candidates that take until ``go`` is set."""

    def __init__(self, n=5):
        self.n, self.go, self.began = n, threading.Event(), threading.Event()
        self.built, self.cancelled = [], []

    def generate(self, seed, *a, cancelled=None, **kw):
        for _ in range(self.n):
            if cancelled is not None and cancelled():
                self.cancelled.append(seed)
                raise GenerationCancelled
            self.built.append(seed)
            self.began.set()
            self.go.wait(20)
        return f"map {seed}"


@pytest.fixture()
def slow_maps(monkeypatch):
    c = _Candidates()
    monkeypatch.setattr(preview, "GameMap", c)
    yield c
    c.go.set()


def _idle(cache):
    end = time.time() + 20
    while cache.busy() and time.time() < end:
        time.sleep(0.002)
    assert not cache.busy()


def test_a_new_request_cancels_the_running_generation(slow_maps):
    c = preview.PreviewCache()
    a = c.request(1, 64, 2)
    slow_maps.began.wait(20)
    b = c.request(2, 64, 2)
    slow_maps.go.set()
    assert c.wait(b, 20) == "map 2"
    assert slow_maps.built == [1] + [2] * 5 and slow_maps.cancelled == [1]
    assert c.get(a) is None and c.error(a) is None and not c.busy() and c.generated == 1
    # wanted again: simply generated again
    assert c.wait(c.request(1, 64, 2), 20) == "map 1"


def test_a_cached_wish_or_a_closed_screen_cancels_it_too(slow_maps):
    c = preview.PreviewCache()
    slow_maps.go.set()
    a = c.request(1, 64, 2)
    assert c.wait(a, 20) == "map 1"
    for leave in (lambda k: c.request(1, 64, 2), c.release):
        slow_maps.built.clear()
        slow_maps.began.clear()
        slow_maps.go.clear()
        b = c.request(2, 64, 2)
        slow_maps.began.wait(20)
        c.release(a)                                     # (not the wanted one: no effect)
        leave(b)
        slow_maps.go.set()
        _idle(c)
        assert slow_maps.built == [2] and c.get(b) is None and c.error(b) is None
    assert c.get(a) == "map 1"


def test_going_back_to_the_running_map_does_not_cancel_it(slow_maps):
    c = preview.PreviewCache()
    a = c.request(1, 64, 2)
    slow_maps.began.wait(20)
    b = c.request(2, 64, 2)
    c.request(1, 64, 2)
    slow_maps.go.set()
    assert c.wait(a, 20) == "map 1" and slow_maps.built == [1] * 5
    assert c.get(b) is None and not slow_maps.cancelled


def test_a_map_wanted_again_after_its_cancellation_is_generated():
    c = preview.PreviewCache()
    calls = []

    def generate(key):
        calls.append(key)
        if len(calls) == 1:
            raise GenerationCancelled             # (seen while nobody wanted it)
        return "map"
    c._generate = generate
    k = c.request(1, 64, 2)
    assert c.wait(k, 20) == "map" and len(calls) == 2 and c.error(k) is None


def test_the_generator_can_be_cancelled():
    asked = []

    def stop():
        asked.append(1)
        return len(asked) > 1
    with pytest.raises(GenerationCancelled):
        GameMap.generate(880011, 96, 4, generator=8, cancelled=stop)
    assert len(asked) == 2


@pytest.mark.parametrize("leave", ["back", "start"])
def test_leaving_the_screen_cancels_but_starting_does_not(home, slow_maps, leave):
    app = make_app(num_players=2, map_size="small")
    app.open_new_game()
    ng = app.top
    slow_maps.began.wait(20)
    if leave == "back":
        ng.back()
        slow_maps.go.set()
        _idle(app.preview_cache)
        assert len(slow_maps.built) == 1 and len(slow_maps.cancelled) == 1
        app.open_new_game()                              # back again: a new request
        assert app.preview_cache.wait(app.top.map_key(), 20)
    else:
        key = ng.map_key()
        ng.start()
        assert isinstance(app.top, LoadingScene)
        slow_maps.go.set()
        assert app.preview_cache.wait(key, 20) and not slow_maps.cancelled
        assert len(slow_maps.built) == slow_maps.n


@pytest.mark.parametrize("screen", ["new game", "lobby"])
def test_a_screen_waiting_for_its_map_draws_less_often(home, slow_maps, monkeypatch, screen):
    monkeypatch.setattr(app_mod, "QUIET_FPS", 0.001)     # (by the clock: never)
    app = make_app()
    session = None
    if screen == "lobby":
        session = net.HostSession("Game", "Host", port=0, discovery_port=47993)
        app.push(mp.LobbyScene(app, session))
        for _ in range(30):
            app.step(1 / 60)
    else:
        app.open_new_game()
        app.step(1 / 60)
    try:
        slow_maps.began.wait(20)
        drawn = []
        real = app.draw
        app.draw = lambda: (drawn.append(1), real())
        assert app.top.quiet
        pygame.event.clear()
        app._rate = 0.001
        for _ in range(5):
            app.step()
        assert not drawn
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F5, mod=0, unicode=""))
        app.step()
        assert len(drawn) == 1                           # input: at once
        app.step()
        assert len(drawn) == 1
        app.step(1 / 60)                                 # (a given time step always draws)
        assert len(drawn) == 2
    finally:
        if session is not None:
            session.close()


def test_the_backdrop_is_painted_once_while_it_stands_still(home):
    app = make_app()
    bd = app.backdrop
    paints = []
    real = bd._paint
    bd._paint = lambda surf: (paints.append(1), real(surf))
    bd.update(0.1, app.screen.get_size())
    pics = []
    for _ in range(4):
        app.screen.fill((9, 9, 9))
        bd.draw(app.screen)
        pics.append(pygame.image.tobytes(app.screen, "RGB"))
    assert len(paints) == 2 and len(set(pics)) == 1
    bd.update(0.1, app.screen.get_size())
    bd.draw(app.screen)
    assert len(paints) == 3


def test_the_loading_screen_says_what_it_waits_for(home, slow_maps):
    app = make_app(num_players=2, map_size="small")
    app.start_new_game({"map_size": "small", "seed": 4711})
    seen = []
    real = app.refresh

    def refresh():
        seen.append((app.top.stage, app.top.progress))
        if len(seen) == 12:
            app.running = False
        real()
    app.refresh = refresh
    for _ in range(3):
        app.step(1 / 60)
    assert {s for s, _ in seen} == {"Looking for a fair map"}
    vals = [p for _, p in seen]
    assert vals == sorted(vals) and vals[0] < vals[-1] <= app_mod.MAP_SHARE
    assert vals[-1] > 0.05 and app_mod.MAP_SHARE >= 0.2


# ---------------------------------------------------------------------------
# drop-down lists and tooltips
# ---------------------------------------------------------------------------

def key(app, k):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode=""))
    pygame.event.post(pygame.event.Event(pygame.KEYUP, key=k, mod=0))
    app.step(1 / 60)


def point(app, pos):
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=pos, rel=(0, 0),
                                         buttons=(0, 0, 0)))
    app.step(1 / 60)


@pytest.fixture(params=["new game", "lobby"])
def screen(request, home, monkeypatch):
    """(app, scene, map type drop-down) of both screens, at both small window sizes."""
    monkeypatch.setattr(preview, "GameMap", _Candidates(0))
    monkeypatch.setattr(preview, "render_preview", lambda m, px, *a: pygame.Surface((px, px)))
    session = None

    def make(res):
        nonlocal session
        app = make_app(res)
        if request.param == "lobby":
            session = net.HostSession("Game", "Host", port=0, discovery_port=47993)
            app.push(mp.LobbyScene(app, session))
        else:
            app.open_new_game()
        app.step(1 / 60)
        return app, app.top, next(w for w in app.top.ui.widgets
                                  if getattr(w, "label", "") == "Map type")
    yield make
    if session is not None:
        session.close()


@pytest.mark.parametrize("res", [(1024, 600), (1280, 720), (1920, 1080)])
def test_no_tooltip_covers_its_widget(screen, res):
    app, scene, dd = screen(res)
    window = app.screen.get_rect()
    tips = 0
    for w in scene.ui.widgets:
        if not (w.visible and w.tooltip):
            continue
        for pos in (w.rect.center, (w.rect.x + 1, w.rect.y + 1),
                    (w.rect.right - 2, w.rect.bottom - 2)):
            point(app, pos)
            r = scene.ui.draw_tooltip(app.screen, app.mouse_pos)
            assert r and window.contains(r) and not r.colliderect(w.rect), (w.tooltip[:20], r)
        tips += 1
    assert tips >= 4
    # the open list: the highlighted row's own line beside it
    click(app, dd.box.center)
    assert dd.open and scene.ui.draw_tooltip(app.screen, app.mouse_pos) is None
    lr = dd._list_rect()
    for i, t in enumerate(MAP_TYPES):
        point(app, (lr.centerx, lr.y + 2 + dd.ROW_H * i + dd.ROW_H // 2))
        assert dd.row_tip()[0].lower() == MAP_TYPE_TIPS[t].lower()
        r = scene.ui.draw_tooltip(app.screen, app.mouse_pos)
        assert window.contains(r) and not r.colliderect(lr) and not r.colliderect(dd.box)
        assert r.h < 40                                  # one line


def test_the_open_list_takes_the_keys(screen, monkeypatch):
    app, scene, dd = screen((1280, 720))
    chosen = []
    dd.on_change = chosen.append
    monkeypatch.setattr(app, "start_new_game", lambda o: pytest.fail("started"))
    dd.value = "mixed"
    i = MAP_TYPES.index("mixed")
    click(app, dd.box.center)
    key(app, pygame.K_DOWN)
    key(app, pygame.K_DOWN)
    assert dd.hover_row == i + 2
    key(app, pygame.K_UP)
    assert dd.hover_row == i + 1 and dd.open and not chosen
    key(app, pygame.K_RETURN)
    assert not dd.open and chosen == [MAP_TYPES[i + 1]] and app.top is scene
    if hasattr(scene, "chat_input"):
        assert not scene.chat_input.focused              # (Enter did not go to the chat)
    click(app, dd.box.center)
    for _ in range(20):
        key(app, pygame.K_DOWN)
    assert dd.hover_row == len(MAP_TYPES) + len(shipped()) - 1
    key(app, pygame.K_x)                                 # no hotkey behind the list either
    assert dd.open
    key(app, pygame.K_ESCAPE)
    assert not dd.open and app.top is scene and len(chosen) == 1
    # Enter without a highlighted row closes the list and changes nothing
    click(app, dd.box.center)
    key(app, pygame.K_RETURN)
    assert not dd.open and len(chosen) == 1 and app.top is scene
    key(app, pygame.K_ESCAPE)                            # the list is closed: Escape leaves
    assert app.top is not scene


def test_the_crater_line_promises_nothing():
    assert "usually" in MAP_TYPE_TIPS["crater"]
    m = GameMap.generate(5, "small", 2, map_type="crater", water="islands", generator=8)
    assert not any(f.rich for f in m.oil_fields)         # (this is why)


# ---------------------------------------------------------------------------
# saves
# ---------------------------------------------------------------------------

def test_saves_keep_the_variant_and_refuse_nonsense(home, monkeypatch):
    w = World(3, "small")
    w.map.variant = 2
    p = saveload.save_game("a", w)
    asked = []
    real = GameMap.generate.__func__

    def generate(cls, *a, **kw):
        asked.append(kw.get("variant"))
        return real(cls, *a, **kw)
    monkeypatch.setattr(GameMap, "generate", classmethod(generate))
    saveload.load_game("a")
    assert asked == [2]                                   # exactly this map, no comparing
    doc = saveload._read_doc(p)
    for bad in (-1, 10 ** 6, "x", 1.5, True, None):
        doc["world"]["map"]["variant"] = bad
        with pytest.raises(saveload.SaveError):
            saveload._check_version(doc)
    doc["world"]["map"].pop("variant")                    # (generator 7 and older: none)
    saveload._check_version(doc)
    doc["world"]["map"]["map_type"] = "swamp"
    with pytest.raises(saveload.SaveError):
        saveload._check_version(doc)


# ---------------------------------------------------------------------------
# rich oil fields
# ---------------------------------------------------------------------------

def _world(**kw):
    w = World(77, "medium", fog_of_war=False, generator=7, **kw)
    for f in w.map.all_fields:
        f.rich = False
    return w


def test_a_rig_pumps_a_rich_field_faster():
    w = _world()
    for deep in (False, True):
        f = next(f for f in w.map.land_fields() if f.deep == deep)
        rig = w.spawn_building(0, "oil_rig", *f.rig_spots[0])
        base = rig.defn.pump_rate
        assert w.pump_rate(rig) == base
        f.rich = True
        assert w.pump_rate(rig) == base * data.RICH_FIELD_PUMP_MULT
        assert w.field_info(f.id)["rich"] is True
        left = f.reserve
        w.pump_rig(rig, 1.0)
        assert left - f.reserve == pytest.approx(base * data.RICH_FIELD_PUMP_MULT)
        if deep:
            w.players[0].upgrades.append("drill_improvement")
            w._apply_all_upgrades()
            assert w.pump_rate(rig) == pytest.approx(
                base * data.RICH_FIELD_PUMP_MULT * w.upgrade_factor(0, "oil_rig", "pump_mult"))
            assert w.pump_rate(rig) > base * data.RICH_FIELD_PUMP_MULT


def test_preview_marks_rich_fields():
    m = _world().map
    f = m.land_fields()[0]
    x = int((sum(t[0] for t in f.tiles) / len(f.tiles) + 0.5) * 400 / m.width)
    y = int((sum(t[1] for t in f.tiles) / len(f.tiles) + 0.5) * 400 / m.width)
    assert preview.render_preview(m, 400).get_at((x, y))[:3] == preview.OIL_DOT
    f.rich = True
    assert preview.render_preview(m, 400).get_at((x, y))[:3] == preview.RICH_OIL


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------

def _field_of(ai, spot):
    return ai.world.map.field_at(*spot) if spot else None


def test_the_ai_prefers_a_rich_field_but_not_a_far_or_dangerous_one():
    w = _world(difficulty="hard")
    ai = AIController(w, 1, "hard")
    bx, by = ai._base_centre()
    # equal, free fields at chosen distances (tiles towards the map centre)
    fields = w.map.land_fields()

    def put(f, d):
        k = d * TILE / (((48 * TILE - bx) ** 2 + (48 * TILE - by) ** 2) ** 0.5)
        f.cx = (bx + (48 * TILE - bx) * k) / TILE - 0.5
        f.cy = (by + (48 * TILE - by) * k) / TILE - 0.5
        f.reserve = 30000.0
    for f in fields:
        f.reserve = 0.0
    near, rich = fields[0], fields[1]
    ai._rig_spots = lambda f, x, y: [(int(f.id), 0)]
    ai._pf = lambda: None
    put(near, 8)
    put(rich, 14)
    assert ai._rig_candidate_uncached(False)[0] == near.id
    rich.rich = True
    assert ai._rig_candidate_uncached(False)[0] == rich.id           # 6 tiles further: worth it
    put(near, 2)
    put(rich, 16.5)
    assert ai._rig_candidate_uncached(False)[0] == near.id
    ai.known_buildings[999] = (
        "light_tower", (rich.cx + 0.5) * TILE, (rich.cy + 0.5) * TILE) + (0,) * 8
    near.reserve = 0.0
    assert ai._rig_candidate_uncached(False) is None                 # an enemy tower next to it


def test_a_rich_middle_field_is_claimed_early_only_with_an_army(monkeypatch):
    w = _world(difficulty="hard")
    ai = AIController(w, 1, "hard")
    ex, ey = ai._enemy_base()
    bx, by = ai._base_centre()
    f = w.map.land_fields()[0]
    for g in w.map.land_fields():
        g.reserve = 0.0
    f.reserve = 30000.0
    f.cx, f.cy = (bx + ex) / 2 / TILE - 0.5, (by + ey) / 2 / TILE - 0.5
    ai._rig_spots = lambda f, x, y: [(int(f.id), 0)]
    ai._pf = lambda: None
    w.time = 500.0
    monkeypatch.setattr(ai, "_oil_running_low", lambda: False)
    army = [False]
    ai._army_ready = lambda: army[0]
    assert ai._rig_candidate_uncached(True) is None
    army[0] = True
    assert ai._rig_candidate_uncached(True) is None                  # a plain contested field
    f.rich = True
    assert ai._rig_candidate_uncached(True)[0] == f.id
    army[0] = False
    assert ai._rig_candidate_uncached(True) is None


@pytest.mark.parametrize("diff", ["easy", "normal", "hard"])
def test_more_rigs_only_on_maps_with_rich_fields(diff):
    w = _world(difficulty=diff)
    ai = AIController(w, 1, diff)
    assert ai._max_rigs() == ai.prof["max_rigs"]
    w.map.land_fields()[0].rich = True
    assert ai._max_rigs() == ai.prof["max_rigs"] + RICH_EXTRA_RIGS[diff]


# ---------------------------------------------------------------------------
# sidebar and hover plates in the game
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


def _game(bank, res):
    s = UserSettings()
    s.resolution = list(res)
    pygame.event.clear()
    app = App(["--windowed", "--no-sound", "--quickstart", "coalition", "--seed", "21",
               "--map-size", "small"], settings=s, sprites=bank)
    app.force_mouse_focus = False
    for _ in range(600):
        if isinstance(app.top, GameScene):
            break
        app.step(1 / 30)
    return app, app.top


@pytest.mark.parametrize("res", [(1024, 600), (1280, 720)])
def test_the_rig_panel_shows_rich_and_deep_and_the_output(home, bank, res, monkeypatch):
    app, g = _game(bank, res)
    w = g.world
    f = w.map.land_fields()[0]
    rig = w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    base = rig.defn.pump_rate
    g.input.select_ids([rig.id])
    app.mouse_pos = (200, 200)
    drawn = []
    real = hud.blit_text
    monkeypatch.setattr(hud, "blit_text", lambda s, t, *a, **k: (drawn.append(t),
                                                                real(s, t, *a, **k))[1])
    for rich, deep, line in ((True, True, "Rich deep field: +50% pumping"),
                             (True, False, "Rich oil field: +50% pumping"),
                             (False, True, "Deep field")):
        f.rich, f.deep = rich, deep
        drawn.clear()
        app.step(1 / 60)
        assert line in drawn
        assert any(f"Pumps {base * (1.5 if rich else 1.0):g} oil/s" in t for t in drawn), drawn
        assert any(t.startswith("Field reserve") for t in drawn)
        assert sum("eep field" in t for t in drawn) == deep


def test_a_plate_explains_slow_ground(home, bank, monkeypatch):
    app, g = _game(bank, (1280, 720))
    w, m, inp = g.world, g.world.map, g.input
    p = w.players[0]
    e = next(b for b in w.entities.values() if b.owner == 0 and b.role == "main_building")
    # a free, plain tile next to the base
    x, y = next((x, y) for r in range(4, 14) for x in range(e.tx - r, e.tx + r)
                for y in range(e.ty - r, e.ty + r)
                if m.in_bounds(x, y) and p.explored[y * m.width + x] and m.buildable(x, y)
                and m.speed_mult(x, y) < 1.0 and not m.rail[y * m.width + x]
                and w.entity_at((x + .5) * TILE, (y + .5) * TILE) is None)
    i = y * m.width + x
    g.camera.center_on((x + 0.5) * TILE, (y + 0.5) * TILE)
    app.step(1 / 60)
    pos = g.camera.world_to_screen((x + 0.5) * TILE, (y + 0.5) * TILE)
    plates = []
    monkeypatch.setattr(inp, "_plate", lambda s, at, lines, **k: plates.append(lines[0][0]))

    def hover(t):
        point(app, (pos[0] + 200, pos[1]))
        point(app, pos)
        plates.clear()
        inp._hover_still = t
        inp.draw_overlay(app.screen)
        return plates
    for kind, line in ((SCENERY_DUNE, "Dunes: ground units 20% slower"),
                       (SCENERY_FOREST, "Dead forest: ground units 25% slower"),
                       (SCENERY_WRECKS, "Wreck field: ground units 30% slower")):
        m.scenery[i] = kind
        assert hover(0.6) == [line]
        assert inp.hover_id is None and hover(0.2) == []     # the delay of every plate
    p.explored[i] = 0
    assert hover(0.6) == []
    p.explored[i] = 1
    # the other plates go first
    for name in ("_draw_barrel_label", "_draw_bridge_label", "_draw_landmark_label",
                 "_draw_fire_label", "_draw_field_label"):
        with monkeypatch.context() as mp_:
            mp_.setattr(inp, name, lambda s: True)
            assert hover(0.6) == []
    with monkeypatch.context() as mp_:                       # an enemy building seen before
        class _Seen:
            tx, ty, w, h = x - 1, y - 1, 2, 2
        assert len(hover(0.6)) == 1
        plates.clear()
        mp_.setattr(g.renderer, "remembered_buildings", lambda pid: [_Seen])
        inp.draw_overlay(app.screen)
        assert plates == []
    m.scenery[i] = 0
    assert hover(0.6) == []


def test_tips_about_the_new_ground_fit_the_loading_screen():
    assert RICH_TIP in TIPS and SLOW_GROUND_TIP in TIPS
    assert "50%" in RICH_TIP and "slow" in SLOW_GROUND_TIP
    for t in (RICH_TIP, SLOW_GROUND_TIP):
        assert font(15).size("TIP: " + t)[0] + 40 <= 1024
