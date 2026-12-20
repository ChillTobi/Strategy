"""Water layouts, Lakes and Islands: the UI side (ARCHITECTURE.md section 41).

New Game screen (Water Dropdown, the second preview caption line with the
layout the seed picked, the status summary), the preview texts, the CLI /
settings, save and load (no new keys, the newer-generator guard) and the
in-game help: the new-game hint, the transport helicopter tooltip on
Islands, the "No land route" notice, the unload refusal over open water,
the storm warning for aircraft over open water and Alt + right-click
UNLOAD AT.
"""
import gzip
import itertools
import json
import os

import pygame
import pytest

from wasteland import data, saveload
from wasteland.entities import NO_LAND_ROUTE_REASON
from wasteland.mapgen import GENERATOR_VERSION, WATER, WATER_LAYOUTS
from wasteland.settings import TILE, WATER_LEVELS, WATER_SUMMARY, UserSettings
from wasteland.ui_widgets import Dropdown, font
from wasteland.world import World


def post(t, **kw):
    pygame.event.post(pygame.event.Event(t, **kw))


def click(app, pos, button=1):
    post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    post(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)
    post(pygame.MOUSEBUTTONUP, pos=pos, button=button)
    app.step(1 / 60)


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    yield tmp_path
    if pygame.display.get_init():
        pygame.event.clear()


def make_app(bank, res=(1280, 720)):
    from wasteland.app import App
    s = UserSettings()
    s.resolution = list(res)
    pygame.event.clear()
    a = App(["--windowed", "--no-sound"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    a.step(1 / 60)
    return a


def open_ng(app):
    from wasteland.menus import NewGameScene
    app.open_new_game()
    ng = app.top
    assert isinstance(ng, NewGameScene)
    return ng


class Texts:
    """Records every text ``menus.blit_text`` draws: (text, size, colour)."""

    def __init__(self, monkeypatch):
        import wasteland.menus as menus
        self.items = []
        real = menus.blit_text

        def rec(surf, txt, pos, size=16, color=None, *a, **kw):
            self.items.append((str(txt), size, tuple(color) if color is not None else None))
            return real(surf, txt, pos, size, color, *a, **kw)
        monkeypatch.setattr(menus, "blit_text", rec)

    def texts(self):
        return [t for t, _, _ in self.items]


# ---------------------------------------------------------------------------
# New Game screen
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("res", [(1024, 600), (1280, 720), (1920, 1080)])
def test_water_dropdown_lists_four_levels_and_fits(bank, home, res):
    app = make_app(bank, res)
    ng = open_ng(app)
    dd = ng.water_dd
    assert isinstance(dd, Dropdown)
    assert [v for v, _ in dd.options] == list(WATER_LEVELS) == \
        ["normal", "high", "lakes", "islands"]
    c = ng.content_rect()
    assert c.contains(dd.rect)
    for _, lab in dd.options:
        assert font(16).size(lab)[0] <= dd.box.w - 34, lab
    rects = [w.rect for w in ng.ui.widgets if w.visible]
    for r1, r2 in itertools.combinations(rects, 2):
        assert not r1.colliderect(r2)
    # the open list stays on screen; a click on "Islands" selects it and
    # does not reach the Weather segment under the list
    click(app, dd.box.center)
    assert dd.open
    lr = dd._list_rect()
    assert app.screen.get_rect().contains(lr)
    row = pygame.Rect(lr.x, lr.y + 2 + 3 * Dropdown.ROW_H, lr.w, Dropdown.ROW_H)
    weather = ng.weather_seg
    weather_before = ng.weather
    click(app, (row.x + 10, row.centery))
    assert not dd.open
    assert ng.water == "islands" and dd.value == "islands"
    assert ng.weather == weather_before and weather.value == weather_before
    assert ng.map_key()[-1] == "islands"
    app.draw()


def test_water_caption_names_the_layout(bank, home, monkeypatch):
    from wasteland.preview import WATER_CAPTION, water_caption
    from wasteland.ui_widgets import Theme
    # every layout id has a text that fits the smallest caption (264 px)
    for level, layouts in WATER_LAYOUTS.items():
        for lay in layouts:
            txt = water_caption(level, lay)
            assert txt and txt != water_caption(level, ""), (level, lay)
            assert font(14).size(txt)[0] <= 264, txt
    assert water_caption("high", "radial") == "High water: rivers across the map"
    assert water_caption("high", "ring") == "High water: river ring, central island"
    assert water_caption("lakes", "great") == "Lakes: one great lake and rivers"   # (section 42)
    assert {water_caption("islands", lay) for lay in WATER_LAYOUTS["islands"]} == \
        {"Islands: one island per player"}
    assert water_caption("high", "") == "High water"
    assert water_caption("high", "spiral") == "High water"      # unknown id: the level
    assert water_caption("lakes", "") == "Lakes" and water_caption("islands", "") == "Islands"
    assert water_caption("normal", "") == "" and water_caption("lava", "ring") == ""
    # the screen: ready map -> layout text in water blue; pending -> level, dimmed
    app = make_app(bank, (1024, 600))
    ng = open_ng(app)
    assert ng.L["water_cap"].w >= 264 - 1 and ng.L["preview"].w >= 250

    class Stub:
        water = "high"
        water_layout = "radial"
    ng._set_water("high")
    monkeypatch.setattr(ng, "preview_state", lambda: ("ready", Stub()))
    monkeypatch.setattr(ng.cache, "surface", lambda *a, **k: None)
    rec = Texts(monkeypatch)
    app.draw()
    assert ("High water: rivers across the map", 14, WATER_CAPTION) in rec.items
    monkeypatch.setattr(ng, "preview_state", lambda: ("pending", None))
    rec.items.clear()
    app.draw()
    assert ("High water", 14, tuple(Theme.TEXT_DIM)) in rec.items
    ng._set_water("normal")
    rec.items.clear()
    app.draw()
    assert not [t for t in rec.texts() if t.startswith(("High water", "Lakes", "Islands"))]


def test_caption_line_one_fits_at_minimum_resolution(bank, home, monkeypatch):
    from wasteland.preview import caption
    app = make_app(bank, (1024, 600))
    ng = open_ng(app)
    ng._set_size("large")
    ng._set_map_type("open")
    ng._set_players(6)
    longest = caption("large", "open", 6)
    cap = ng.L["caption"]
    assert font(14).size(longest)[0] > cap.w            # (the 13 px fallback is needed)
    assert font(13).size(longest)[0] <= cap.w
    rec = Texts(monkeypatch)
    app.draw()
    assert (longest, 13, None) in [(t, s, None) for t, s, _ in rec.items]


def test_status_summary_per_water_level(bank, home, monkeypatch):
    app = make_app(bank)
    ng = open_ng(app)
    rec = Texts(monkeypatch)
    for level in WATER_LEVELS:
        ng._set_water(level)
        rec.items.clear()
        app.draw()
        status = [t for t in rec.texts() if t.startswith("You against")]
        assert len(status) == 1
        if level == "normal":
            assert not any(s in status[0] for s in WATER_SUMMARY.values())
        else:
            assert WATER_SUMMARY[level] in status[0]
    assert WATER_SUMMARY["lakes"] == "great lakes and rivers"        # (section 42)
    assert WATER_SUMMARY["islands"] == "islands - airlift only"


# ---------------------------------------------------------------------------
# world, save and load
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["lakes", "islands"])
def test_lakes_and_islands_reach_world_save_and_reload(home, level):
    w = World(7, "small", water=level)
    assert w.water == level and w.map.water == level
    assert w.map.generator == GENERATOR_VERSION
    assert w.map.water_layout in WATER_LAYOUTS[level]
    path = saveload.save_game("w35", w, [], {"name": "w35"})
    meta = saveload.read_meta(path)
    assert meta["water"] == level and meta["compatible"]
    w2, _, _ = saveload.load_game(path)
    assert w2.water == level and w2.map.tiles == w.map.tiles
    assert w2.map.water_layout == w.map.water_layout
    assert (w2.map.island_of is None) == (level != "islands")
    if level == "islands":
        assert list(w2.map.island_of) == list(w.map.island_of)
    # the layout and the island labels are derived, never saved
    doc = w.to_dict()["map"]
    assert "water_layout" not in doc and "island_of" not in doc and "islands" not in doc


def _patch_save(path, fn):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        doc = json.load(fh)
    fn(doc["world"]["map"])
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(doc, fh)


def test_save_from_a_newer_generator_is_refused(home):
    w = World(3, "small")
    for slot, patch in ((1, lambda m: m.__setitem__("generator", GENERATOR_VERSION + 1)),
                        (2, lambda m: m.__setitem__("water", "ocean"))):
        path = saveload.save_game(slot, w, [], {"name": f"s{slot}"})
        saveload.load_game(path)                       # fine before the patch
        _patch_save(path, patch)
        with pytest.raises(saveload.SaveError, match="needs a newer version"):
            saveload.load_game(path)
        assert saveload.read_meta(path)["compatible"] is False
    listed = {e["slot"]: e["compatible"] for e in saveload.list_saves()}
    assert listed[1] is False and listed[2] is False
    # an untouched save of today's generator still loads
    path = saveload.save_game(3, w, [], {"name": "ok"})
    assert saveload.read_meta(path)["compatible"]
    saveload.load_game(path)


# ---------------------------------------------------------------------------
# in game (one Islands quickstart, small 2p split)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def isl(bank, tmp_path_factory):
    from wasteland.app import App, GameScene
    old = os.environ.get("WASTELAND_HOME")
    os.environ["WASTELAND_HOME"] = str(tmp_path_factory.mktemp("home"))
    pygame.event.clear()
    s = UserSettings()
    s.resolution = [1280, 720]
    a = App(["--quickstart", "coalition", "--seed", "7", "--map-size", "small", "--water",
             "islands", "--no-sound", "--windowed"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    assert isinstance(a.top, GameScene)
    assert a.top.world.water == "islands"
    yield a
    pygame.event.clear()
    if old is None:
        os.environ.pop("WASTELAND_HOME", None)
    else:
        os.environ["WASTELAND_HOME"] = old


def _texts(g):
    return g.hud.notifications.texts()


def _hq(w, pid=0):
    return next(e for e in w.entities.values()
                if e.owner == pid and e.kind == "building" and e.role == "main_building")


def _land_on_island(w, iid, near):
    """Centre (px) of a passable tile of island ``iid`` nearest ``near``."""
    m = w.map
    nx, ny = int(near[0] // TILE), int(near[1] // TILE)
    best = None
    for ty in range(m.height):
        for tx in range(m.width):
            if m.island_at(tx, ty) == iid and w.ground_passable(tx, ty) \
                    and not w.building_grid[ty * m.width + tx]:
                d = (tx - nx) ** 2 + (ty - ny) ** 2
                if best is None or d < best[0]:
                    best = (d, tx, ty)
    assert best is not None
    return (best[1] + 0.5) * TILE, (best[2] + 0.5) * TILE


def _water_spot(w, near, min_land=14):
    """Centre (px) of a WATER tile with no land within ``min_land`` tiles."""
    m = w.map
    nx, ny = int(near[0] // TILE), int(near[1] // TILE)
    land = [(tx, ty) for ty in range(m.height) for tx in range(m.width)
            if m.tile(tx, ty) != WATER]
    best = None
    for ty in range(m.height):
        for tx in range(m.width):
            if m.tile(tx, ty) != WATER:
                continue
            d = (tx - nx) ** 2 + (ty - ny) ** 2
            if best is not None and d >= best[0]:
                continue
            if all(max(abs(lx - tx), abs(ly - ty)) > min_land for lx, ly in land):
                best = (d, tx, ty)
    if best is None:
        return None
    return (best[1] + 0.5) * TILE, (best[2] + 0.5) * TILE


def test_new_game_hint_on_islands_and_lakes(isl):
    from wasteland.menus import WATER_HINTS
    from wasteland.app import GameScene
    assert set(WATER_HINTS) == {"lakes", "islands"}
    assert "transport helicopter" in WATER_HINTS["islands"]
    g = isl.top
    assert WATER_HINTS["islands"] in _texts(g)
    assert WATER_HINTS["lakes"] not in _texts(g)
    # not for a loaded game ("Game loaded" instead)
    ok, msg = isl.save_current_game("hint")
    assert ok, msg
    assert isl.load_saved_game("hint")
    for _ in range(400):
        if isinstance(isl.top, GameScene) and isl.top is not g:
            break
        isl.step(1 / 30)
    g2 = isl.top
    assert isinstance(g2, GameScene) and g2 is not g
    assert "Game loaded" in _texts(g2)
    assert WATER_HINTS["islands"] not in _texts(g2)
    assert g2.world.water == "islands"


def test_transport_tooltip_mentions_islands(isl, monkeypatch):
    import wasteland.hud as hud_mod
    g = isl.top
    hud = g.hud
    w = g.world
    fac = w.players[g.pid].faction
    heli = data.unit_def(fac, "heavy_heli")
    assert heli.can_transport
    assert hud.water_train_line(heli) == hud_mod.ISLANDS_TRANSPORT_LINE
    assert "comes out in transport mode" in hud_mod.ISLANDS_TRANSPORT_LINE
    assert hud.water_train_line(data.unit_def(fac, "bulldozer")) == ""
    # the tooltip draws it
    seen = []
    monkeypatch.setattr(hud_mod, "draw_tooltip",
                        lambda surf, pos, lines, *a, **k: seen.append([t for t, _ in lines]))
    b = hud_mod.ActionButton(pygame.Rect(hud.rect.x + 4, hud.rect.y + 300, 40, 40), "train",
                             "heavy_heli", fac, 0)
    hud.hover_button = b
    hud.draw_tooltip(isl.screen)
    assert hud_mod.ISLANDS_TRANSPORT_LINE in seen[-1]
    # other water levels: no such line
    monkeypatch.setattr(w, "water", "lakes")
    hud.draw_tooltip(isl.screen)
    assert hud_mod.ISLANDS_TRANSPORT_LINE not in seen[-1]
    hud.hover_button = None


def test_no_land_route_notice(isl):
    g = isl.top
    w = g.world
    hq = _hq(w)
    dozer = w.spawn_unit(0, "bulldozer", hq.x, hq.y + 3 * TILE)
    m = w.map
    mine = m.island_at(int(hq.x // TILE), int(hq.y // TILE))
    other = next(i.id for i in m.islands if i.id != mine)
    gx, gy = _land_on_island(w, other, (hq.x, hq.y))
    g.process_world_events()
    before = _texts(g).count(NO_LAND_ROUTE_REASON)
    g.input.select_ids([dozer.id])
    g.input.command_at(gx, gy)
    g.process_world_events()
    assert _texts(g).count(NO_LAND_ROUTE_REASON) == before + 1
    # own island: no notice
    ox, oy = _land_on_island(w, mine, (hq.x + 6 * TILE, hq.y + 6 * TILE))
    g.input.command_at(ox, oy)
    g.process_world_events()
    assert _texts(g).count(NO_LAND_ROUTE_REASON) == before + 1


def test_unload_refusal_and_storm_warning_over_open_water(isl):
    g = isl.top
    w = g.world
    hud = g.hud
    hud.handle_world_event({"type": "unload_failed", "pid": g.pid, "id": 1, "x": 0, "y": 0,
                            "reason": "no_land"})
    assert "No land within reach - fly closer to the shore" in _texts(g)
    hud.handle_world_event({"type": "unload_failed", "pid": g.pid, "id": 1, "x": 0, "y": 0,
                            "reason": "no_room"})
    assert "No room to set down" in _texts(g)
    # the storm warning counts the player's aircraft in the air over water
    hq = _hq(w)
    spot = _water_spot(w, (hq.x, hq.y), min_land=3)
    assert spot is not None
    assert hud.aircraft_over_water() == 0
    h1 = w.spawn_unit(0, "heavy_heli", *spot)
    h2 = w.spawn_unit(0, "heavy_heli", *spot)
    w.spawn_unit(0, "heavy_heli", hq.x, hq.y + 4 * TILE)        # over land: not counted
    enemy = w.spawn_unit(1, "heavy_heli", *spot)                # not the player's
    assert h1.z > 1 and h2.z > 1
    assert hud.aircraft_over_water() == 2
    hud.handle_world_event({"type": "storm_warning", "eta": 30.0})
    assert "Sandstorm coming - 2 aircraft over open water: land them" in _texts(g)
    for e in (h1, h2, enemy):
        e.hp = 0
        e.alive = False
    assert hud.aircraft_over_water() == 0


def test_alt_right_click_unloads_at_a_spot(isl):
    g = isl.top
    w = g.world
    app = isl
    hq = _hq(w)
    h = w.spawn_unit(0, "heavy_heli", hq.x + 2 * TILE, hq.y + 5 * TILE)
    h.heli_mode = "transport"
    h.bombs = 0
    v = w.spawn_unit(0, "patrol_jeep", hq.x - 3 * TILE, hq.y + 5 * TILE)
    w.lift(h, v)
    assert h.has_cargo
    p = w.players[0]
    for i in range(len(p.explored)):
        p.explored[i] = 1
    mine = w.map.island_at(int(hq.x // TILE), int(hq.y // TILE))
    lx, ly = _land_on_island(w, mine, (hq.x + 8 * TILE, hq.y + 8 * TILE))
    wx, wy = _water_spot(w, (hq.x, hq.y), min_land=3)
    g.input.select_ids([h.id])
    # without Alt: the usual right-click kinds
    assert g.input.unload_at_kind(lx, ly) == ""
    app.keys_down.add(pygame.K_LALT)
    try:
        assert g.input.unload_at_kind(lx, ly) == "unload"
        assert g.input.unload_at_kind(wx, wy) == "invalid"
        g.camera.center_on(lx, ly)
        app.step(1 / 60)
        pos = g.camera.world_to_screen(lx, ly, 0.0)
        pos = (int(pos[0]), int(pos[1]))
        assert g.cursor_kind(pos) == "unload"
        # open water: nothing is ordered
        assert g.input.command_at(wx, wy)
        assert h.order != "unload"
        # land: fly there and set down
        click(app, pos, button=3)
        assert h.order == "unload" and h.unload_pos is not None
        ux, uy = h.unload_pos
        assert abs(ux - lx) <= 4 * TILE and abs(uy - ly) <= 4 * TILE
        # a mixed selection (a ground unit too): Alt does nothing special
        tank = w.spawn_unit(0, "bulldozer", hq.x, hq.y + 3 * TILE)
        g.input.select_ids([h.id, tank.id])
        assert g.input.unload_at_kind(lx, ly) == ""
    finally:
        app.keys_down.discard(pygame.K_LALT)
    # documented in the UNLOAD ability tooltip
    import wasteland.hud as hud_mod
    lines = []
    b = hud_mod.ActionButton(pygame.Rect(0, 0, 40, 40), "ability", "unload",
                             w.players[0].faction, 0)
    g.input.select_ids([h.id])
    g.hud._ability_tooltip(b, lines)
    assert any("Alt+right-click" in t for t, _ in lines)


# ---------------------------------------------------------------------------
# docs
# ---------------------------------------------------------------------------

def test_water_docs_section():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    with open(os.path.join(root, "docs", "ARCHITECTURE.md"), encoding="utf-8") as f:
        doc = f.read()
    assert "## 41. Water layouts, Lakes and Islands" in doc
    sec = doc[doc.index("## 41."):]
    for level in WATER_LEVELS:
        assert level in sec
    for layouts in WATER_LAYOUTS.values():
        for lay in layouts:
            assert lay in sec, lay
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    assert "--water {normal,high,lakes,islands}" in readme
    assert "Islands" in readme and "Lakes" in readme
