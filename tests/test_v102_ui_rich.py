"""Section 102: map themes in the menus, the preview thread, rich oil fields, the AI."""
import threading
import time

import pygame
import pytest

from wasteland import data, net, preview, saveload
from wasteland import multiplayer as mp
from wasteland.ai import RICH_EXTRA_RIGS, AIController
from wasteland.app import App
from wasteland.mapgen import GENERATOR_VERSION, GameMap
from wasteland.menus import MAP_TYPE_TIP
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
    assert isinstance(dd, Dropdown) and [v for v, _ in dd.options] == list(MAP_TYPES)
    for _, lab in dd.options:
        assert font(16).size(lab)[0] <= dd.box.w - 34, lab
    for t in MAP_TYPES:
        pick(app, dd, t)
        assert ng.map_type == t == ng.options()["map_type"] and ng.map_key()[4] == t
        assert MAP_TYPE_NAMES[t] in preview.caption("medium", t, 2)
        assert f"{MAP_TYPE_NAMES[t]}: " in MAP_TYPE_TIP
    assert len(wrap_text(MAP_TYPE_TIP, 310, 14)) == len(MAP_TYPES)      # one line each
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
    assert (GENERATOR_VERSION, net.PROTO) == (8, 2)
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
