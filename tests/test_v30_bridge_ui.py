"""Water level and bridges: graphics and UI (ARCHITECTURE.md section 32).

Terrain (a deck is drawn as water, never baked into chunks), the bridge
model / sprites, the view (deck sprites, last-seen looks under the fog, hp
bars), effects, sounds, input (cursors, orders, hover plate), the HUD
(minimap, notifications), the New Game screen, the preview, the app options
/ CLI and the save meta.
"""
import pygame
import pytest

from wasteland import data, models
from wasteland.mapgen import BRIDGE, GENERATOR_VERSION, WATER, GameMap
from wasteland.settings import MAP_TYPES, TILE, UserSettings
from wasteland.world import World


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture(scope="module")
def high_world():
    """A real high-water game (seed 5, small, generator 7: 12 bridges).  Generator 8 builds
    another map for this seed; the ``game`` fixture plays on the newest generator."""
    w = World(5, "small", fog_of_war=True, water="high", generator=7)
    assert w.water == "high" and w.map.generator == 7
    # (generator 4 picks a water layout per seed: seed 5 small 2p is the
    # ring network the bridge tests index, see test_v35_water_layouts_map)
    assert w.map.water_layout == "ring"
    assert len(w.map.bridges) >= 4
    return w


def _state(w, bid, state, ratio=1.0, progress=0.0):
    """Put bridge ``bid`` of ``w`` into a state (sim helpers only)."""
    b = w.bridges[bid]
    if state == "destroyed":
        if b["state"] != "destroyed":
            b["hp"] = 0.0
            b["state"] = "collapsing"
            w._collapse_bridge(b)
        b["progress"] = progress
    elif state == "intact":
        if b["state"] == "destroyed":
            w._restore_bridge(b)
        b["hp"] = b["max_hp"] * ratio
    else:
        b["state"] = state
        b["hp"] = 0.0
        b["t"] = 5.0
    w.drain_events()
    return b


# ---------------------------------------------------------------------------
# terrain
# ---------------------------------------------------------------------------

def test_terrain_draws_a_deck_exactly_like_water(bank, high_world):
    from wasteland.terrain import MINIMAP_COLORS, TerrainRenderer
    m = high_world.map
    tr = TerrainRenderer(m)
    deck = [i for i, t in enumerate(m.tiles) if t == BRIDGE]
    assert deck
    wet = GameMap.from_dict(m.to_dict())
    for i in deck:
        wet.tiles[i] = WATER
    tw = TerrainRenderer(wet)
    assert tr._water_depth == tw._water_depth
    assert all(tr._water_depth[i] > 0 for i in deck)
    assert tr._shade_mult == tw._shade_mult
    assert tr._decals == tw._decals
    assert MINIMAP_COLORS[BRIDGE] == MINIMAP_COLORS[WATER]
    assert pygame.image.tobytes(tr.minimap_base(128), "RGB") == \
        pygame.image.tobytes(tw.minimap_base(128), "RGB")
    bd = m.bridges[0]
    tx, ty, _, _ = bd.rect_tiles()
    cx, cy = (tx * TILE) // 512, (ty * TILE) // 512
    a = pygame.image.tobytes(tr._chunk(cx, cy), "RGB")
    b = pygame.image.tobytes(tw._chunk(cx, cy), "RGB")
    assert a == b


def test_collapse_and_rebuild_never_touch_cached_terrain(bank, high_world):
    from wasteland.terrain import TerrainRenderer
    w = high_world
    tr = TerrainRenderer(w.map)
    mm = tr.minimap_base(100)
    bd = w.map.bridges[1]
    tx, ty, _, _ = bd.rect_tiles()
    chunk = tr._chunk((tx * TILE) // 512, (ty * TILE) // 512)
    stale = set(getattr(tr, "_stale", ()) or ())
    _state(w, bd.id, "destroyed")
    assert w.map.tile(*bd.tiles[0]) == WATER
    _state(w, bd.id, "intact")
    assert w.map.tile(*bd.tiles[0]) == BRIDGE
    assert tr.minimap_base(100) is mm
    assert tr._chunk((tx * TILE) // 512, (ty * TILE) // 512) is chunk
    assert set(getattr(tr, "_stale", ()) or ()) == stale


# ---------------------------------------------------------------------------
# model and sprites
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("width", [1, 2])
def test_bridge_model_states_fit_their_box(horizontal, width):
    n = 4
    for st in models.BRIDGE_STATES:
        m = models.bridge_model(n, width, st, 3, horizontal)
        assert m.parts, st
        assert models.bridge_model(n, width, st, 3, horizontal) is m          # cached
        xs = [v[0] for p in m.parts for v in p.verts]
        ys = [v[1] for p in m.parts for v in p.verts]
        zs = [v[2] for p in m.parts for v in p.verts]
        long_, across = (n + 2) * TILE, width * TILE
        bw, bh = (long_, across) if horizontal else (across, long_)
        slack = 12          # rubble and foam collars may spill a little
        assert -slack <= min(xs) and max(xs) <= bw + slack, st
        assert -slack <= min(ys) and max(ys) <= bh + slack, st
        assert max(zs) <= 5.0 and min(zs) >= models.BRIDGE_WATER_Z - 4.0, st
    # a fallen deck has no deck over the middle of the water
    mid = (n + 2) * TILE / 2.0
    intact = models.bridge_model(n, width, "intact", 0, True)
    down = models.bridge_model(n, width, "destroyed", 0, True)

    def top_at_mid(mdl):
        return max((max(v[2] for v in p.verts) for p in mdl.parts
                    if min(v[0] for v in p.verts) <= mid <= max(v[0] for v in p.verts)),
                   default=-99)
    assert top_at_mid(intact) >= 0.0
    assert top_at_mid(down) < -3.0
    assert models.bridge_model(n, width, "bogus", 0, True) is intact


def test_sprite_bank_bridges_are_cached_and_warmed(bank, high_world):
    bd = high_world.map.bridges[0]
    s1 = bank.bridge(bd.span, bd.width, "intact", bd.id, bd.horizontal)
    # four worn looks per size (section 55): the variant counts modulo 4
    assert bank.bridge(bd.span, bd.width, "intact", bd.id + 4, bd.horizontal) is s1
    assert bank.bridge(bd.span, bd.width, "intact", bd.id + 1, bd.horizontal) is not s1
    sh = bank.bridge_shadow(bd.span, bd.width, "intact", bd.id, bd.horizontal)
    assert s1[0].get_width() > 0 and sh[0].get_width() > 0
    d0 = bank.bridge(bd.span, bd.width, "destroyed", 0, bd.horizontal)
    d1 = bank.bridge(bd.span, bd.width, "destroyed", 1, bd.horizontal)
    assert d0 is not d1                             # two fallen looks
    n = bank.warm_bridges(high_world.map.bridges)
    assert 2 <= n <= 4 * len(high_world.map.bridges)
    from wasteland.sprites import bridge_origin
    for b in high_world.map.bridges:
        tx, ty, _, _ = b.rect_tiles()
        ox, oy = bridge_origin(b)
        assert (ox, oy) == (((tx - 1) * TILE, ty * TILE) if b.horizontal
                            else (tx * TILE, (ty - 1) * TILE))


# ---------------------------------------------------------------------------
# view
# ---------------------------------------------------------------------------

class _Cam:
    def __init__(self, x, y, w=640, h=400):
        self.x, self.y = x, y
        self.view_rect = pygame.Rect(0, 0, w, h)


def _renderer(bank, w):
    from wasteland.effects import Effects
    from wasteland.terrain import TerrainRenderer
    from wasteland.view import WorldRenderer
    fx = Effects(1, bank)
    return WorldRenderer(w, bank, TerrainRenderer(w.map), fx), fx


def _see(w, pid, bd, on=True):
    """Explore the deck of ``bd`` for ``pid`` and make it visible (or not)."""
    p = w.players[pid]
    W = w.map.width
    for x, y in bd.tiles:
        p.explored[y * W + x] = 1
        p.visible[y * W + x] = 1 if on else 0
    w._remember_bridges()           # what the fog pass does after a visibility update


def test_view_draws_every_bridge_state(bank):
    w = World(5, "small", fog_of_war=False, water="high", generator=7)
    ren, fx = _renderer(bank, w)
    bd = w.map.bridges[2]
    cx, cy = bd.centre_px()
    cam = _Cam(cx - 320, cy - 200)
    surf = pygame.Surface((640, 400))
    plain = pygame.Surface((640, 400))
    ren.terrain.draw(plain, cam.x, cam.y, cam.view_rect)
    seen = []
    for st, kw in (("intact", {}), ("intact", {"ratio": 0.3}), ("collapsing", {}),
                   ("destroyed", {}), ("destroyed", {"progress": 0.55})):
        _state(w, bd.id, st, **kw)
        look = ren.bridge_looks(0)[bd.id]
        seen.append(look[0])
        ren.mouse_world = (cx, cy)
        ren.draw(surf, cam, 0)
        # the deck sprite changes the picture at the bridge centre
        sx, sy = int(cx - cam.x), int(cy - cam.y)
        if st == "intact":
            assert surf.get_at((sx, sy)) != plain.get_at((sx, sy))
    assert seen == ["intact", "damaged", "damaged", "destroyed", "rebuild2"]
    _state(w, bd.id, "intact")


def test_view_remembers_the_last_seen_look_under_the_fog(bank, high_world):
    w = high_world
    ren, _ = _renderer(bank, w)
    bd = w.map.bridges[3]
    unseen = w.map.bridges[4]
    for b in (bd, unseen):
        for x, y in b.tiles:
            w.players[0].explored[y * w.map.width + x] = 0
            w.players[0].visible[y * w.map.width + x] = 0
    assert unseen.id not in ren.bridge_looks(0)          # never explored: not drawn
    _see(w, 0, bd, True)
    w.time += 1.0
    assert ren.bridge_looks(0)[bd.id][0] == "intact"
    _see(w, 0, bd, False)                                # out of sight
    _state(w, bd.id, "destroyed")
    w.time += 1.0
    assert ren.bridge_looks(0)[bd.id][0] == "intact"     # the fall does not leak
    assert ren.bridge_looks(0)[bd.id][3] == "intact"
    surf = pygame.Surface((640, 400))
    cx, cy = bd.centre_px()
    ren.draw(surf, _Cam(cx - 320, cy - 200), 0)
    _see(w, 0, bd, True)                                 # eyes on it again
    w.time += 1.0
    assert ren.bridge_looks(0)[bd.id][0] == "destroyed"
    # a new world forgets the memory
    ren.set_world(w)
    assert ren._bridge_mem == {}
    _state(w, bd.id, "intact")


def test_view_without_bridges_or_fake_banks_is_safe(bank):
    from wasteland.view import WorldRenderer
    w = World(3, "small", fog_of_war=False)            # generator 2 normal (maybe no bridges)
    ren, _ = _renderer(bank, w)
    surf = pygame.Surface((320, 200))
    ren.draw(surf, _Cam(0, 0, 320, 200), 0)
    w1 = World(3, "small", fog_of_war=False, generator=1)
    assert w1.bridges == [] and w1.map.bridges == []
    ren.set_world(w1)
    ren.draw(surf, _Cam(0, 0, 320, 200), 0)
    assert ren.bridge_looks(0) == {}
    assert WorldRenderer.bridge_look_of({"state": "intact", "hp": 10, "max_hp": 100})[0] \
        == "damaged"


# ---------------------------------------------------------------------------
# effects and sound
# ---------------------------------------------------------------------------

def test_effects_collapse_splashes_and_wet_ground(bank):
    from wasteland.effects import Effects
    w = World(5, "small", fog_of_war=False, water="high", generator=7)
    fx = Effects(1, bank)
    fx.world = w
    bd = w.map.bridges[0]
    x0, y0, x1, y1 = w._bridge_box(bd.id)
    cx, cy = bd.centre_px()
    # standing deck: a scorch like on a road
    fx.add_scorch(cx, cy, 24)
    assert len(fx.decals) == 1
    _state(w, bd.id, "destroyed")
    fx.handle({"type": "bridge_destroyed", "id": bd.id, "x": cx, "y": cy, "x0": x0, "y0": y0,
               "x1": x1, "y1": y1, "horizontal": bd.horizontal, "by": 1, "killed": 0})
    assert fx.decals == []                     # it went down with the deck
    assert fx.shakes and fx.sinkers and len(fx.sinkers[-1]) == 7
    n = len(fx.particles)
    assert n > 20
    # open water: splashes instead of scorch marks, wrecks and fires
    fx.add_scorch(cx, cy, 24)
    fx.add_wreck("coalition", "heavy", cx, cy, 0.0)
    fx.add_fire(cx, cy, 5.0)
    assert fx.decals == [] and fx.fires == []
    assert len(fx.particles) > n
    fx.handle({"type": "impact", "x": cx, "y": cy, "warhead": "mg"})
    fx.handle({"type": "bridge_damaged", "id": bd.id, "x": cx, "y": cy, "hp": 10,
               "max_hp": 100, "by": 0})
    fx.handle({"type": "bridge_rebuilt", "id": bd.id, "x": cx, "y": cy, "by": 0})
    fx.handle({"type": "bridge_repaired", "id": 999, "x": cx, "y": cy, "by": 0})
    fx.handle({"type": "bridge_destroyed", "id": 999, "x": cx, "y": cy})   # odd: no crash
    fx.handle({"type": "bridge_destroyed"})
    fx.handle({"type": None})
    surf = pygame.Surface((400, 300))
    for _ in range(30):
        fx.update(1 / 30)
        fx.draw(surf, cx - 200, cy - 150, surf.get_rect())
    # dry land still scorches
    land = next((x, y) for y in range(w.map.height) for x in range(w.map.width)
                if w.map.tile(x, y) not in (WATER, BRIDGE))
    fx.add_scorch((land[0] + 0.5) * TILE, (land[1] + 0.5) * TILE, 24)
    assert len(fx.decals) == 1
    _state(w, bd.id, "intact")


def test_sounds_for_bridge_events():
    from wasteland import sound
    sm = sound.SoundManager.__new__(sound.SoundManager)
    sm.enabled = True
    played, sched = [], []
    sm.play = lambda name, vol=1.0, x=None, y=None: played.append(name) or True
    sm.schedule = lambda delay, name, *a, **k: sched.append(name)
    sm.handle({"type": "bridge_destroyed", "id": 0, "x": 10.0, "y": 10.0})
    assert played == ["explosion_large"] and sched == ["collapse"]
    sm.handle({"type": "bridge_damaged", "id": 0, "x": 1.0, "y": 1.0, "hp": 50.0})
    sm.handle({"type": "bridge_damaged", "id": 0, "x": 1.0, "y": 1.0, "hp": 0.0})
    sm.handle({"type": "bridge_rebuilt", "id": 0, "x": 1.0, "y": 1.0})
    sm.handle({"type": "bridge_repaired", "id": 0, "x": 1.0, "y": 1.0})
    assert played == ["explosion_large", "crumble", "repaired", "repaired"]
    names = set(sound.sound_names())
    assert set(played) | set(sched) <= names


# ---------------------------------------------------------------------------
# the game: input, hover plate, HUD
# ---------------------------------------------------------------------------

def _ring_seed():
    """The first seed whose new small high-water game (the newest generator, the fairest of
    its candidate maps) has the ring network with the bridges indexed below."""
    for seed in range(5, 60):
        m = GameMap.generate(seed, "small", 2, water="high", generator=GENERATOR_VERSION)
        if m.water_layout == "ring" and len(m.bridges) >= 10:
            return seed
    raise AssertionError("no ring network with ten bridges")


@pytest.fixture(scope="module")
def game(bank, tmp_path_factory):
    import os
    from wasteland.app import App, GameScene
    old = os.environ.get("WASTELAND_HOME")
    os.environ["WASTELAND_HOME"] = str(tmp_path_factory.mktemp("home"))
    pygame.event.clear()
    s = UserSettings()
    s.resolution = [1280, 720]
    a = App(["--quickstart", "coalition", "--seed", str(_ring_seed()), "--map-size", "small",
             "--water", "high", "--no-sound", "--windowed"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    assert isinstance(a.top, GameScene)
    assert a.top.world.map.water_layout == "ring"     # (the bridges indexed below)
    yield a
    pygame.event.clear()
    if old is None:
        os.environ.pop("WASTELAND_HOME", None)
    else:
        os.environ["WASTELAND_HOME"] = old


def _focus(a, bd, dx=0.0):
    """Camera on bridge ``bd`` (explored by the player), the mouse on its
    deck (``dx`` px along it)."""
    g = a.top
    _see(g.world, 0, bd, True)
    cx, cy = bd.centre_px()
    if bd.horizontal:
        cx += dx
    else:
        cy += dx
    g.camera.center_on(cx, cy)
    a.mouse_pos = tuple(int(v) for v in g.camera.world_to_screen(cx, cy))
    return cx, cy


def _clear_units(w):
    for e in list(w.entities.values()):
        if e.kind == "unit" and e.owner == 0 and getattr(e, "_test", False):
            e.alive = False
            w.entities.pop(e.id, None)


def _spawn(w, role, x, y):
    u = w.spawn_unit(0, role, x, y)
    u._test = True
    return u


def test_game_options_reach_the_world_and_the_save_meta(game):
    from wasteland import saveload
    g = game.top
    w = g.world
    assert w.water == "high" and w.map.generator == GENERATOR_VERSION and w.bridges
    assert g.save_meta()["water"] == "high"
    meta = saveload.build_meta(w, {})
    assert meta["water"] == "high"
    assert saveload.build_meta(w, {"water": "normal"})["water"] == "normal"

    class Old:
        players = []
    assert saveload.build_meta(Old(), {})["water"] == "normal"


def test_attack_mode_on_a_bridge(game):
    a = game
    g = a.top
    w = g.world
    inp = g.input
    bd = w.map.bridges[5]
    cx, cy = _focus(a, bd)
    tank = _spawn(w, "heavy", cx - 4 * TILE if bd.horizontal else cx,
                  cy if bd.horizontal else cy - 4 * TILE)
    for _ in range(4):
        a.step(1 / 30)
    inp.selection = {tank.id}
    assert w.bridge_at(cx, cy, 0) is not None
    assert inp.attack_action(cx, cy) == "attack_bridge"
    inp.target_mode = "attack"
    assert inp.target_cursor(cx, cy) == "force_attack"
    a.draw()                                          # preview "ATTACK BRIDGE"
    inp.markers.clear()
    assert inp._target_attack(cx + 3, cy + 3)
    mx, my, kind, _ = inp.markers[-1]
    assert (mx, my) == w.bridge_centre(bd.id) and kind == "force_attack"
    assert tank.order == "attack_ground" and tank.fire_bridge == bd.id
    inp.cancel_target_mode()
    _clear_units(w)


def test_bulldozer_cursor_orders_and_repair_mode_on_bridges(game):
    a = game
    g = a.top
    w = g.world
    inp = g.input
    bd = w.map.bridges[6]
    cx, cy = _focus(a, bd)
    end = bd.ends[0]
    dz = _spawn(w, "bulldozer", (end[0] + 0.5) * TILE, (end[1] + 0.5) * TILE)
    for _ in range(4):
        a.step(1 / 30)
    inp.selection = {dz.id}
    b = w.bridges[bd.id]
    assert inp._command_kind(None, cx, cy) == "move"           # intact: just cross it
    b["hp"] = b["max_hp"] * 0.5
    assert inp._command_kind(None, cx, cy) == "repair_building"
    inp.target_mode = "repair"
    assert inp.repair_cursor(cx, cy) == "repair_building"
    assert inp._repair_plan(None, cx, cy)[0] == "repair_bridge"
    a.draw()                                          # preview "REPAIR BRIDGE"
    inp.cancel_target_mode()
    _state(w, bd.id, "destroyed")
    for _ in range(2):
        a.step(1 / 30)
    assert inp._command_kind(None, cx, cy) == "build"
    inp.target_mode = "repair"
    assert inp.repair_cursor(cx, cy) == "build"
    assert inp._bridge_cost_text(b).startswith("rebuild: ")
    inp.markers.clear()
    assert inp._target_repair(cx, cy)
    assert dz.order == "rebuild_bridge" and dz.bridge_id == bd.id
    assert inp.markers[-1][:3] == [*w.bridge_centre(bd.id), "build"]
    inp.cancel_target_mode()
    dz.clear_orders(w)
    dz.order = "idle"
    inp.markers.clear()
    assert inp.command_at(cx, cy)                     # right-click
    assert dz.order == "rebuild_bridge"
    assert inp.markers[-1][:3] == [*w.bridge_centre(bd.id), "build"]
    # an engineer-only selection cannot work on bridges
    inp.selection = set()
    assert inp._repair_plan(None, cx, cy) == ("", [])
    _state(w, bd.id, "intact")
    _clear_units(w)


def test_hover_plate_and_hp_bar(game):
    a = game
    g = a.top
    w = g.world
    inp = g.input
    bd = w.map.bridges[7]
    cx, cy = _focus(a, bd)
    _spawn(w, "bulldozer", (bd.ends[0][0] + 0.5) * TILE, (bd.ends[0][1] + 0.5) * TILE)
    for _ in range(4):
        a.step(1 / 30)
    inp.selection = set()
    surf = a.screen
    b = w.bridges[bd.id]
    b["hp"] = b["max_hp"] * 0.4
    assert inp._draw_bridge_label(surf)
    texts = []
    orig = inp._plate
    inp._plate = lambda s, pos, lines, below=18: texts.extend(t for t, *_ in lines)
    try:
        inp._draw_bridge_label(surf)
        assert texts[0].startswith("Bridge ") and any("Explosives" in t for t in texts)
        assert any("repair" in t for t in texts)
        texts.clear()
        _state(w, bd.id, "destroyed", progress=0.3)
        for _ in range(2):
            a.step(1 / 30)
        inp._draw_bridge_label(surf)
        assert texts[0].startswith("Destroyed bridge") and "30%" in texts[0]
        assert any("rebuild" in t for t in texts)
        assert not any("Explosives" in t for t in texts)
    finally:
        inp._plate = orig
    # the hover plate is part of the normal overlay; draw a few frames
    inp._hover_still = 1.0
    for _ in range(3):
        a.step(1 / 30)
        a.draw()
    # no bridge under the mouse: no plate
    a.mouse_pos = (5, 5)
    assert not inp._draw_bridge_label(surf)
    _state(w, bd.id, "intact")
    _clear_units(w)


def test_cursors_orders_and_texts_use_the_last_seen_bridge_under_the_fog(game):
    """A bridge damaged, felled or rebuilt out of sight: the hover plate,
    the cursors, the attack preview and the orders all go by what the
    player last saw (World.bridge_known), never by the live deck."""
    a = game
    g = a.top
    w = g.world
    inp = g.input
    bd = w.map.bridges[9]
    cx, cy = _focus(a, bd)
    tank = _spawn(w, "heavy", cx - 4 * TILE if bd.horizontal else cx,
                  cy if bd.horizontal else cy - 4 * TILE)
    dz = _spawn(w, "bulldozer", (bd.ends[0][0] + 0.5) * TILE, (bd.ends[0][1] + 0.5) * TILE)
    b = w.bridges[bd.id]
    texts = []
    orig = inp._plate
    inp._plate = lambda s, pos, lines, below=18: texts.extend(t for t, *_ in lines)
    try:
        assert w.bridge_at(cx, cy, 0) is b                   # in sight: the live deck
        _see(w, 0, bd, False)                                # out of sight (no step:
        b["hp"] = b["max_hp"] * 0.5                          # the units would see it)
        known = w.bridge_at(cx, cy, 0)
        assert known is not b and known["hp"] == b["max_hp"]
        assert g.renderer.bridge_looks(0)[bd.id][:2] == ("intact", 1.0)
        inp.selection = set()
        inp._draw_bridge_label(a.screen)
        assert texts[0] == f"Bridge  {int(b['max_hp'])}/{int(b['max_hp'])}"
        assert not any("repair" in t for t in texts)
        inp.selection = {dz.id}
        assert inp._command_kind(None, cx, cy) == "move"
        inp.target_mode = "repair"
        assert inp.repair_cursor(cx, cy) == "invalid"
        inp.cancel_target_mode()
        # the deck falls in the fog: still a standing bridge for the player
        _state(w, bd.id, "destroyed")
        _see(w, 0, bd, False)
        assert inp._command_kind(None, cx, cy) == "move"     # not "build" / "invalid"
        inp.selection = {tank.id}
        assert inp.attack_action(cx, cy) == "attack_bridge"
        inp.target_mode = "attack"
        assert inp.target_cursor(cx, cy) == "force_attack"
        a.draw()                                             # preview: last-seen hp
        inp.cancel_target_mode()
        texts.clear()
        inp._draw_bridge_label(a.screen)
        assert texts[0].startswith("Bridge ") and any("Explosives" in t for t in texts)
        # ordered at it: plain ground fire (no instant idle that would tell)
        assert w.cmd_attack_ground([tank.id], cx, cy) == 1
        assert tank.order == "attack_ground" and tank.fire_bridge is None
        tank.clear_orders(w)
        tank.order = "idle"
        # seen again: the truth
        _see(w, 0, bd, True)
        assert w.bridge_at(cx, cy, 0)["state"] == "destroyed"
        inp.selection = {dz.id}
        assert inp._command_kind(None, cx, cy) == "build"
        # rebuilt in the fog: still the fallen bridge for the player
        _see(w, 0, bd, False)
        _state(w, bd.id, "intact")
        _see(w, 0, bd, False)
        assert w.bridge_at(cx, cy, 0)["state"] == "destroyed"
        assert inp._command_kind(None, cx, cy) == "build"
        inp.selection = {tank.id}
        assert inp.attack_action(cx, cy) == "attack_ground"
        texts.clear()
        inp._draw_bridge_label(a.screen)
        assert texts[0].startswith("Destroyed bridge")
        # the dozer ordered to rebuild what stands again just drives there
        inp.selection = {dz.id}
        assert inp.command_at(cx, cy)
        assert dz.order == "move" and dz.bridge_id is None
        dz.clear_orders(w)
        dz.order = "idle"
        inp.target_mode = "repair"
        assert inp._target_repair(cx, cy) and dz.order == "move"
        inp.cancel_target_mode()
    finally:
        inp._plate = orig
        _see(w, 0, bd, True)
        _state(w, bd.id, "intact")
        w.bridge_known(b, 0)
        inp.selection = set()
        _clear_units(w)


def test_save_and_load_keep_the_last_seen_bridge_state(bank):
    """The per-player bridge memory is saved: a load (or a new renderer)
    does not reveal a bridge that fell or was rebuilt in the fog; old saves
    without it show unseen decks as generated."""
    import json
    w = World(5, "small", fog_of_war=True, water="high", generator=7)
    ren, _ = _renderer(bank, w)
    fell, rebuilt = w.map.bridges[3], w.map.bridges[4]
    _state(w, rebuilt.id, "destroyed")
    for bd in (fell, rebuilt):
        _see(w, 0, bd, True)
        ren.bridge_looks(0)
        _see(w, 0, bd, False)
    _state(w, fell.id, "destroyed")
    _state(w, rebuilt.id, "intact")
    looks = ren.bridge_looks(0)
    assert looks[fell.id][0] == "intact" and looks[rebuilt.id][0] == "destroyed"
    d = json.loads(json.dumps(w.to_dict()))
    assert d["bridge_memory"][0]
    w2 = World.from_dict(d)
    assert w2.bridges[fell.id]["state"] == "destroyed"
    assert w2.bridges[rebuilt.id]["state"] == "intact"
    ren2, _ = _renderer(bank, w2)
    looks = ren2.bridge_looks(0)
    assert looks[fell.id][0] == "intact" and looks[rebuilt.id][0] == "destroyed"
    assert w2.bridge_at(*fell.centre_px(), 0)["state"] == "intact"
    ren.set_world(w2)                                   # same renderer, loaded world
    assert ren.bridge_looks(0)[fell.id][0] == "intact"
    # a fog pass while the player sees the deck refreshes the memory
    _see(w2, 0, fell, True)
    w2._remember_bridges()
    _see(w2, 0, fell, False)
    assert ren2.bridge_looks(0)[fell.id][0] == "destroyed"
    # an old save (no memory): an unseen deck looks as generated (standing)
    d.pop("bridge_memory")
    w3 = World.from_dict(d)
    ren3, _ = _renderer(bank, w3)
    assert ren3.bridge_looks(0)[fell.id][0] == "intact"
    # fog off: always the live state
    w4 = World.from_dict({**d, "fog_of_war": False})
    assert w4.bridge_at(*fell.centre_px(), 0)["state"] == "destroyed"


def test_hud_minimap_and_notifications(game):
    a = game
    g = a.top
    w = g.world
    hud = g.hud
    bd = w.map.bridges[8]
    for x, y in bd.tiles:
        w.players[0].explored[y * w.map.width + x] = 1
    surf = pygame.Surface((300, 300))
    surf.fill((0, 0, 0))
    hud._draw_minimap_bridges(surf, 0.0, 0.0, 300 / (w.map.width * TILE))
    cx, cy = bd.centre_px()
    k = 300 / (w.map.width * TILE)
    # (section 48: a high bridge is drawn a little brighter)
    assert surf.get_at((int(cx * k), int(cy * k)))[:3] == (
        hud.MM_BRIDGE_HIGH if bd.high else hud.MM_BRIDGE)
    # destroyed (seen): only the stubs, the middle stays empty
    _see(w, 0, bd, True)
    _state(w, bd.id, "destroyed")
    w.time += 1.0
    surf.fill((0, 0, 0))
    hud._draw_minimap_bridges(surf, 0.0, 0.0, k)
    assert surf.get_at((int(cx * k), int(cy * k)))[:3] == (0, 0, 0)
    # notifications: caused by the player, or seen
    msgs = []
    orig = hud.notify
    hud.notify = lambda m, kind="info": msgs.append((m, kind))
    try:
        hud.handle_world_event({"type": "bridge_destroyed", "id": bd.id, "x": cx, "y": cy,
                                "by": 0, "killed": 2})
        assert msgs[-1] == ("Bridge destroyed - 2 units went down with it", "good")
        hud.handle_world_event({"type": "bridge_destroyed", "id": bd.id, "x": cx, "y": cy,
                                "by": 1, "killed": 0})
        assert msgs[-1] == ("A bridge was destroyed", "warn")
        n = len(msgs)
        _see(w, 0, bd, False)
        hud.handle_world_event({"type": "bridge_destroyed", "id": bd.id, "x": cx, "y": cy,
                                "by": 1, "killed": 0})
        hud.handle_world_event({"type": "bridge_rebuilt", "id": bd.id, "x": cx, "y": cy,
                                "by": 1})
        assert len(msgs) == n                          # unseen, not ours: silent
        hud.handle_world_event({"type": "bridge_rebuilt", "id": bd.id, "x": cx, "y": cy,
                                "by": 0})
        hud.handle_world_event({"type": "bridge_repaired", "id": bd.id, "x": cx, "y": cy,
                                "by": 0})
        assert msgs[-2:] == [("Bridge rebuilt", "good"), ("Bridge repaired", "good")]
    finally:
        hud.notify = orig
    _state(w, bd.id, "intact")
    hud.radar_online = lambda: True
    a.draw()
    del hud.radar_online


def test_world_events_flow_through_the_game_scene(game):
    a = game
    g = a.top
    w = g.world
    bd = w.map.bridges[9]
    b = w.bridges[bd.id]
    w._hurt_bridge(b, b["hp"] + 1.0, 0)
    for _ in range(40):
        a.step(1 / 30)
    assert b["state"] == "destroyed"
    a.draw()
    w._restore_bridge(b, 0)
    for _ in range(3):
        a.step(1 / 30)
    a.draw()
    assert w.map.tile(*bd.tiles[0]) == BRIDGE


# ---------------------------------------------------------------------------
# New Game screen, preview, app options
# ---------------------------------------------------------------------------

def _ng_app(bank, res, tmp_path, monkeypatch):
    from wasteland.app import App
    from wasteland.menus import NewGameScene
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    s = UserSettings()
    s.resolution = list(res)
    pygame.event.clear()
    a = App(["--windowed", "--no-sound"], settings=s, sprites=bank)
    a.force_mouse_focus = False
    a.step(1 / 60)
    a.open_new_game()
    ng = a.top
    assert isinstance(ng, NewGameScene)
    return a, ng


@pytest.mark.parametrize("res", [(1024, 600), (1920, 1080)])
def test_new_game_water_option(bank, tmp_path, monkeypatch, res):
    from wasteland.custommap import shipped
    from wasteland.menus import WATER_TIP
    from wasteland.ui_widgets import Dropdown, font
    a, ng = _ng_app(bank, res, tmp_path, monkeypatch)
    dd = ng.water_dd
    # section 47: four levels in a Dropdown (a four-cell segment does not fit)
    assert isinstance(dd, Dropdown)
    assert dd.value == "normal"
    assert [v for v, _ in dd.options] == ["normal", "high", "lakes", "islands"]
    assert [lab for _, lab in dd.options] == ["Normal", "High", "Lakes", "Islands"]
    assert dd.tooltip == WATER_TIP
    # shares the map type row, no overlaps, labels fit the box
    assert dd.rect.y == ng.type_seg.rect.y
    assert not dd.rect.colliderect(ng.type_seg.rect)
    assert ng.content_rect().contains(dd.rect)
    for w2 in ng.ui.widgets:
        if w2 is not dd and w2.visible:
            assert not dd.rect.colliderect(w2.rect), getattr(w2, "label", "")
    # section 109: seven map types, a Dropdown as well; section 121: and the hand-made maps
    mt = ng.type_seg
    assert isinstance(mt, Dropdown) and [v for v, _ in mt.options] == \
        list(MAP_TYPES) + [("own", d["name"]) for d in shipped()]
    assert ng.content_rect().contains(mt.rect)
    for d in (dd, mt):
        for _, lab in d.options:
            assert font(16).size(lab)[0] <= d.box.w - 34, lab
    key0 = ng.map_key()
    assert len(key0) == 5
    for level in ("high", "lakes", "islands"):
        ng._set_water(level)
        assert ng.water == level and dd.value == level
        assert ng.map_key() == key0 + (level,)
        assert ng._want == ng.map_key()           # the preview is asked for again
        assert ng.options()["water"] == level
    ng._set_water("lava")
    assert ng.water == "islands"
    a.draw()
    # START stores it in the settings
    started = []
    a.start_new_game = lambda o: started.append(o)
    ng.start()
    assert started[0]["water"] == "islands" and a.settings.water == "islands"
    pygame.event.clear()


def test_preview_keys_generation_and_bridges():
    from wasteland.preview import (BRIDGE_DECK, BRIDGE_DECK_HIGH, PreviewCache, _generate,
                                   key_water, make_key, render_preview)
    assert make_key(5, "small", 2) == (5, 64, 2, "mid", "mixed")
    assert make_key(5, "small", 2, water="normal") == (5, 64, 2, "mid", "mixed")
    assert make_key(5, "small", 2, "mid", "mixed", "high") == (5, 64, 2, "mid", "mixed", "high")
    assert make_key(5, "small", 2, water="flood") == (5, 64, 2, "mid", "mixed")
    assert key_water(make_key(5, "small", 2)) == "normal"
    hk = make_key(5, "small", 2, water="high")
    assert key_water(hk) == "high"
    m = _generate(hk)
    assert m.generator == GENERATOR_VERSION and m.water == "high" and m.bridges
    ref = GameMap.generate(5, "small", 2, water="high", generator=GENERATOR_VERSION)
    assert m.tiles == ref.tiles
    assert _generate(make_key(5, "small", 2)).generator == GENERATOR_VERSION
    # the decks show as light lines over the water
    s = render_preview(m, m.width * 4, num_players=0)
    bd = m.bridges[0]
    cx, cy = bd.centre_px()
    c = s.get_at((int(cx / TILE * 4), int(cy / TILE * 4)))[:3]
    # (section 48: a high bridge is drawn a little brighter)
    assert c == (BRIDGE_DECK_HIGH if bd.high else BRIDGE_DECK)
    cache = PreviewCache()
    k = cache.request(5, "small", 2, "mid", "mixed", "high")
    assert k == hk and cache.wait(k, 20) is not None
    # section 47: lakes / islands keys, the layout the seed picked
    from wasteland.mapgen import WATER_LAYOUTS
    for level in ("lakes", "islands"):
        lk = make_key(5, "small", 2, water=level)
        assert lk[5] == level and key_water(lk) == level
        lm = _generate(lk)
        assert lm.water == level and lm.water_layout in WATER_LAYOUTS[level]
    assert m.water_layout in WATER_LAYOUTS["high"]


def test_app_water_options_and_cli():
    from wasteland.app import App, parse_args
    assert parse_args(["--water", "high"]).water == "high"
    assert parse_args([]).water is None
    with pytest.raises(SystemExit):
        parse_args(["--water", "flood"])
    o = App.new_game_options({"faction": "coalition", "seed": 3, "water": "high"})
    assert o["water"] == "high"
    for level in ("lakes", "islands"):
        assert parse_args(["--water", level]).water == level
        assert App.new_game_options({"seed": 3, "water": level})["water"] == level
    for bad in ("flood", "ocean", None, 3):
        assert App.new_game_options({"seed": 3, "water": bad})["water"] == "normal"
    assert App.new_game_options({"seed": 3})["water"] == "normal"


def test_settings_keep_the_water_level(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    s = UserSettings()
    assert s.water == "normal"
    s.water = "high"
    s.save()
    assert UserSettings.load().water == "high"
    s.water = "islands"
    s.save()
    assert UserSettings.load().water == "islands"
    s.water = "lava"                              # a newer build's level: back to normal
    s.save()
    assert UserSettings.load().water == "normal"


def test_bridge_data_is_documented():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(os.path.dirname(here), "docs", "ARCHITECTURE.md")) as f:
        doc = f.read()
    assert "## 32. Water level and bridges" in doc
    for ev in ("bridge_damaged", "bridge_destroyed", "bridge_rebuilt", "bridge_repaired"):
        assert ev in doc
    assert data.BRIDGE_HP_PER_TILE > 0
