"""Naval look: ships, harbor, sea oil rig and the water round them
(ARCHITECTURE.md section 57).

Render only: every naval model and variant renders for both factions; the
ship water sprites (foam line, hull shade, bow wave and wake, the submerged
U-Boat) are deterministic and the wake only shows while a ship moves; the
waterfront decals of buildings in the water and the refinery jetty; the view
never changes the simulation.
"""
import json
import math

import pygame
import pytest

from wasteland import data, models
from wasteland.mapgen import SAND, WATER, GameMap
from wasteland.render3d import Model
from wasteland.settings import TILE

SHIPS = ("oil_tanker", "corvette", "u_boat", "landing_craft")


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


def _bytes(s):
    return pygame.image.tobytes(s, "RGBA")


# -- models -------------------------------------------------------------------
@pytest.mark.parametrize("fac", data.FACTION_IDS)
@pytest.mark.parametrize("role", SHIPS)
def test_every_ship_model_and_variant_renders(bank, fac, role):
    um = models.unit_model(fac, role)
    r = data.unit_def(fac, role).radius
    # the water line outline: convex enough, around the origin, within reach
    wl = um.waterline
    assert wl and len(wl) >= 5
    xs = [p[0] for p in wl]
    ys = [p[1] for p in wl]
    assert min(xs) < 0 < max(xs) and min(ys) < 0 < max(ys)
    assert max(max(map(abs, xs)), max(map(abs, ys))) <= r * 2.0
    # the hull sits in the water: something at the water line, nothing below
    b = um.body.bounds()
    assert abs(b[2]) < 0.01
    assert len(um.body) > 40                            # detailed (was ~10-25)
    for a in (0.0, 1.3, 3.9):
        s, _ = bank.unit_body(fac, role, a)
        assert s.get_width() > 10 and s.get_height() > 10
        assert bank.unit_shadow(fac, role, a)[0].get_width() > 10
        if um.turret is not None:
            assert bank.unit_turret(fac, role, a) is not None
    for name in um.variants:
        assert _bytes(bank.unit_body(fac, role, 0.6, 0, name)[0]) != \
            _bytes(bank.unit_body(fac, role, 0.6)[0])
    for name in um.extras:
        assert _bytes(bank.unit_body(fac, role, 0.6, 0, "+" + name)[0]) != \
            _bytes(bank.unit_body(fac, role, 0.6)[0])


def test_factions_differ_and_the_uboat_has_a_submerged_look():
    for role in ("oil_tanker", "landing_craft"):
        a, b = models.unit_model("coalition", role), models.unit_model("raiders", role)
        assert {p.color for p in a.body.parts} != {p.color for p in b.body.parts}
        assert len(a.body) != len(b.body)       # Raiders: patch plates, tyres, scrap
    ub = models.unit_model("raiders", "u_boat")
    sub = ub.variants["sub"]
    assert "sub" in ub.lazy_variants
    # only the periscope and snorkel stand out of the water
    assert len(sub) < 10 and sub.bounds()[5] < ub.body.bounds()[5] * 0.5
    assert any(p.team for p in sub.parts)
    # the corvette's gun sits on the forecastle deck, not inside the hull
    cv = models.unit_model("coalition", "corvette")
    assert cv.turret.bounds()[2] > 4.0
    assert cv.muzzle[1] > 5.0


@pytest.mark.parametrize("fac", data.FACTION_IDS)
def test_naval_buildings(fac):
    rig = models.building_model(fac, "sea_oil_rig")
    foam = [p for p in rig.complete.parts if p.tag == "foam"]
    assert len(foam) >= len(models.SEA_RIG_LEGS)
    for p in foam:                     # flat, under everything, no shadow, kept when damaged
        assert p.emissive and p.layer < 0 and p.bounds()[5] < 0.1
    assert len([p for p in rig.damaged.parts if p.tag == "foam"]) == len(foam)
    assert rig.emitters and rig.emitters[0][3] == "flame"
    hb = models.building_model(fac, "harbor")
    assert hb.turret is not None and hb.turret_mount == (76.0, 24.0)
    assert len(hb.complete) > 120
    # the damaged warehouse roof gets a couple of holes, not one per ridge
    roofs = [p for p in hb.complete.parts if p.tag == "roof"]
    assert 1 <= len(roofs) <= 3


# -- ship water ------------------------------------------------------------------
def test_ship_water_sprites_are_deterministic_and_cached(bank):
    from wasteland.sprites import SHIP_WATER_MODES, SpriteBank, ship_water_sprite
    um = models.unit_model("coalition", "oil_tanker")
    a = ship_water_sprite(um.waterline, 0.7, "moving", 2)
    b = ship_water_sprite(um.waterline, 0.7, "moving", 2)
    assert a[1] == b[1] and _bytes(a[0]) == _bytes(b[0])
    other = SpriteBank()
    for mode in SHIP_WATER_MODES:
        s1 = bank.ship_water("raiders", "u_boat", 1.1, mode, 1)
        s2 = other.ship_water("raiders", "u_boat", 1.1, mode, 1)
        assert s1[1] == s2[1] and _bytes(s1[0]) == _bytes(s2[0]), mode
        assert bank.ship_water("raiders", "u_boat", 1.1, mode, 1)[0] is s1[0]   # cached
    # land units have no water line
    assert bank.ship_water("coalition", "heavy", 0.0) is None
    # phases wrap, unknown modes fall back to "idle"
    assert bank.ship_water("coalition", "corvette", 0.3, "idle", 5)[0] is \
        bank.ship_water("coalition", "corvette", 0.3, "idle", 1)[0]
    assert bank.ship_water("coalition", "corvette", 0.3, "bogus", 0)[0] is \
        bank.ship_water("coalition", "corvette", 0.3, "idle", 0)[0]


def _foam_px(s):
    w, h = s.get_size()
    return sum(1 for y in range(h) for x in range(w)
               if s.get_at((x, y))[3] > 90 and s.get_at((x, y))[0] > 180)


def test_the_wake_trails_behind_only_when_moving(bank):
    um = models.unit_model("coalition", "landing_craft")
    for yaw in (0.0, 2.2):
        idle, (iax, iay) = bank.ship_water("coalition", "landing_craft", yaw, "idle", 0)
        mov, (max_, may) = bank.ship_water("coalition", "landing_craft", yaw, "moving", 0)
        assert mov.get_width() * mov.get_height() > 2 * idle.get_width() * idle.get_height()
        assert _foam_px(mov) > 2 * _foam_px(idle)
        # the white water lies astern: its centre is behind the hull
        w, h = mov.get_size()
        sx = sy = n = 0
        for y in range(h):
            for x in range(w):
                c = mov.get_at((x, y))
                if c[3] > 90 and c[0] > 180:
                    sx += x + max_
                    sy += y + may
                    n += 1
        cx, cy = sx / n, sy / n
        fwd = cx * math.cos(yaw) + cy * math.sin(yaw)
        assert fwd < -4.0, (yaw, fwd)
    assert um.waterline


# -- view ---------------------------------------------------------------------------
class _Cam:
    def __init__(self, x, y, w=640, h=400):
        self.x, self.y = x, y
        self.view_rect = pygame.Rect(0, 0, w, h)


def _renderer(bank, w):
    from wasteland.effects import Effects
    from wasteland.terrain import TerrainRenderer
    from wasteland.view import WorldRenderer
    return WorldRenderer(w, bank, TerrainRenderer(w.map), Effects(1, bank))


def _hash(w):
    return json.dumps(w.to_dict(), sort_keys=True, default=str)


@pytest.fixture(scope="module")
def scene():
    from test_v45_naval import _scene
    w, hb, rig, ref, tanker = _scene("raiders")
    w.drain_events()
    return w, hb, rig, ref, tanker


def test_view_draws_ship_water_by_state_without_touching_the_world(bank, scene):
    w, hb, rig, ref, tanker = scene
    ren = _renderer(bank, w)
    ub = w.spawn_unit(0, "u_boat", tanker.x, tanker.y)
    try:
        calls = []
        real = bank.ship_water

        def spy(fac, role, angle, mode="idle", phase=0):
            calls.append((role, mode))
            return real(fac, role, angle, mode, phase)
        bank.ship_water = spy
        surf = pygame.Surface((640, 400))
        cam = _Cam(tanker.x - 320, tanker.y - 200)
        before = _hash(w)
        for moving, sub in ((False, "surf"), (True, "surf"), (False, "sub"), (True, "sub")):
            tanker.moving = ub.moving = moving
            ub.sub_state, ub.hidden = sub, sub == "sub"
            calls.clear()
            for _ in range(4):
                ren.draw(surf, cam, 0)
            modes = {r: m for r, m in calls}
            assert modes["oil_tanker"] == ("moving" if moving else "idle")
            want = ("sub_" if sub == "sub" else "") + ("moving" if moving else "idle")
            assert modes["u_boat"] == want.replace("sub_idle", "sub")
            assert ren._body_variant(ub) == ("sub" if sub == "sub" else "")
        tanker.moving = ub.moving = False
        ub.sub_state, ub.hidden = "sub", True
        assert _hash(w) == before
    finally:
        bank.__dict__.pop("ship_water", None)
        w.kill(ub)
        w.drain_events()


def test_view_waterfronts_are_cached_and_drawn_for_buildings_in_the_water(bank, scene):
    w, hb, rig, ref, tanker = scene
    ren = _renderer(bank, w)
    surf = pygame.Surface((640, 400))
    before = _hash(w)
    for b in (hb, rig, ref):
        ren.draw(surf, _Cam(b.x - 320, b.y - 200), 0)
    assert _hash(w) == before
    keys = {k[0]: v for k, v in ren._waterfronts.items()}
    for b in (hb, rig, ref):
        assert keys.get(b.id) is not None, b.role
    dec = keys[hb.id]
    ren.draw(surf, _Cam(hb.x - 320, hb.y - 200), 0)
    assert {k[0]: v for k, v in ren._waterfronts.items()}[hb.id] is dec
    ren.set_world(w)
    assert ren._waterfronts == {}


def _shore_map():
    m = GameMap(20, 16, seed=5)
    for y in range(16):
        for x in range(20):
            m.tiles[y * 20 + x] = WATER if x >= 10 else SAND
    return m


def test_waterfront_decal():
    from wasteland.sprites import HARBOR_PIER, WATERFRONT_PAD, waterfront_decal
    m = _shore_map()
    assert waterfront_decal(m, 2, 2, 3, 3, "harbor", 1) is None        # all on land
    s, (px, py) = waterfront_decal(m, 9, 4, 3, 3, "harbor", 1)
    assert (px, py) == (9 * TILE - HARBOR_PIER, 4 * TILE - HARBOR_PIER)
    assert s.get_size() == (3 * TILE + 2 * HARBOR_PIER, 3 * TILE + 2 * HARBOR_PIER)
    s2, _ = waterfront_decal(m, 9, 4, 3, 3, "harbor", 1)
    assert _bytes(s) == _bytes(s2)                                    # deterministic
    # foam on the water side (east), sand spilling on the land side (west)
    pad = HARBOR_PIER
    east = [s.get_at((pad + 3 * TILE + 3, pad + y)) for y in range(4, 3 * TILE - 4)]
    west = [s.get_at((pad - 3, pad + y)) for y in range(4, 3 * TILE - 4)]
    assert max(c[3] for c in east) > 60 and max(c[0] for c in east) > 150
    assert sum(1 for c in west if c[3] > 30 and c[0] > c[2] + 30) > 10
    rs, _ = waterfront_decal(m, 14, 4, 2, 2, "sea_oil_rig", 3)
    assert rs.get_size() == (2 * TILE + 2 * WATERFRONT_PAD,) * 2


def test_jetty_tiles(bank):
    from wasteland.sprites import jetty_tile
    a, b = jetty_tile(1, True), jetty_tile(1, True)
    assert _bytes(a) == _bytes(b) and a.get_size() == (TILE, TILE)
    assert _bytes(jetty_tile(1, False)) != _bytes(a)
    assert bank.jetty(4, True) is bank.jetty(1, True)


def test_sub_casts_no_shadow_and_ships_warm_lazily():
    from wasteland.sprites import SpriteBank
    from wasteland.view import WorldRenderer

    class U:
        pass
    u = U()
    u.defn = data.unit_def("raiders", "u_boat")
    u.sub_state = "sub"
    assert WorldRenderer._submerged(u)
    u.sub_state = "surf"
    assert not WorldRenderer._submerged(u)
    u.defn = data.unit_def("coalition", "corvette")
    u.sub_state = "sub"
    assert not WorldRenderer._submerged(u)
    assert SpriteBank.SHIP_WARM_STEP >= 1
    assert isinstance(models.unit_model("raiders", "u_boat").variants["sub"], Model)


def test_sea_mine_sprite_is_cached(bank):
    m = models.sea_mine_model()
    assert m.bounds()[2] >= -0.01 and len(m) > 8
    s, (ax, ay) = bank.sea_mine()
    assert bank.sea_mine()[0] is s and s.get_width() >= 8 and ay < 0
