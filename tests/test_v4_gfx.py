"""Graphics of the faction update (ARCHITECTURE.md section 11): the Raiders'
flame trooper and catapult truck, the Coalition's cruise missile launcher,
burning fields / burning oil rigs, flame streams, barrels and missiles in
flight, the missile launch and blast (with screen shake) and the napalm
variant of every fire.

The view tests run against the real World (``world.fires``,
``fire_strength``, ``tile_visible``, ``missile_state``, ...) with a flat stub
terrain so that changed pixels can be counted.
"""
import math
import time
from types import SimpleNamespace

import pygame
import pytest

from wasteland import data, models
from wasteland.effects import Effects
from wasteland.entities import Projectile
from wasteland.mapgen import DIRT, OIL, OilField
from wasteland.settings import HEIGHT_SCALE, SIM_DT, TILE
from wasteland.sprites import SpriteBank
from wasteland.view import WorldRenderer

BG = (168, 148, 108)
K = HEIGHT_SCALE
RAIDERS, COALITION = 0, 1


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


@pytest.fixture(scope="module")
def bank():
    return SpriteBank()


class StubTerrain:
    def draw(self, surf, cam_x, cam_y, view_rect):
        surf.fill(BG, view_rect)


class SpyBank:
    """Forwards to a real SpriteBank and records (method, args, kwargs) calls."""

    def __init__(self, real):
        self._real, self.calls = real, []

    def __getattr__(self, name):
        fn = getattr(self._real, name)
        if not callable(fn):
            return fn

        def wrapped(*a, **k):
            self.calls.append((name, a, k))
            return fn(*a, **k)
        return wrapped


def camera(w=640, h=480):
    return SimpleNamespace(x=0.0, y=0.0, view_rect=pygame.Rect(0, 0, w, h))


def _count(surf, rect, pred):
    rect = pygame.Rect(rect).clip(surf.get_rect())
    sub = surf.subsurface(rect)
    return sum(1 for y in range(rect.h) for x in range(rect.w) if pred(sub.get_at((x, y))))


def _changed(surf, rect, bg=BG):
    return _count(surf, rect, lambda c: tuple(c)[:3] != bg)


def _fiery(c):
    return c.r > 200 and c.g > 70 and c.b < 120 and c.r > c.b + 100


def _arena(fog=False):
    """Raiders (pid 0) vs Coalition (pid 1) on flat dirt, nobody's base."""
    from wasteland.world import World
    w = World(11, "small", "raiders", fog_of_war=fog, _empty=True)
    m = w.map
    for i in range(len(m.tiles)):
        m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    assert w.players[RAIDERS].faction == "raiders"
    assert w.players[COALITION].faction == "coalition"
    for p in w.players:
        p.oil = 50000
    return w


def _oil_field(w, x0, y0):
    m = w.map
    tiles = [(x, y) for x in range(x0, x0 + 3) for y in range(y0, y0 + 3)]
    for x, y in tiles:
        m.tiles[y * m.width + x] = OIL
    m.oil_fields = list(m.oil_fields) + [OilField(len(m.oil_fields), x0 + 1, y0 + 1, tiles)]
    w.refresh_terrain()


def _T(t):
    return t * TILE + TILE / 2


def _draw(w, bank, pid=0, selection=(), fx=None, size=(640, 480), wr=None):
    wr = wr or WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface(size)
    wr.draw(screen, camera(*size), pid, set(selection))
    return screen, wr


def _run(w, fx, secs):
    for _ in range(int(round(secs / SIM_DT))):
        w.update(SIM_DT)
        for ev in w.drain_events():
            fx.handle(ev)
        fx.update(SIM_DT)


# ---------------------------------------------------------------------------
# data: every role has its models now
# ---------------------------------------------------------------------------

def test_faction_update_roles_are_rendered_and_produced():
    assert data.PENDING_MODEL_ROLES == ()
    for role in ("flamethrower", "catapult_truck"):
        assert role in data.UNIT_ROLES
        assert role in data.faction_units("raiders")
        assert role not in data.faction_units("coalition")
    assert "flamethrower" in data.building_def("raiders", "barracks").produces
    assert "catapult_truck" in data.building_def("raiders", "vehicle_factory").produces
    assert "flamethrower" not in data.building_def("coalition", "barracks").produces
    assert "missile_launcher" in data.construction_menu("coalition")
    assert "missile_launcher" not in data.construction_menu("raiders")
    # the Raiders' sniper is gone from their barracks but stays renderable
    assert "sniper" not in data.building_def("raiders", "barracks").produces
    assert models.unit_model("raiders", "sniper").walk


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_flame_trooper_has_fuel_tanks_and_a_nozzle(faction):
    um = models.unit_model(faction, "flamethrower")
    soldier = models.unit_model(faction, "soldier")
    assert len(um.walk) == 2 and len(um.body) > len(soldier.body)
    x0, y0, z0, x1, y1, z1 = um.body.bounds()
    k = models._INFANTRY_SCALE
    assert x0 < -4.0 * k                       # fuel tanks on the back
    assert x1 > 6.5 * k                        # flared nozzle ahead
    # the glowing pilot light at the nozzle
    lit = [p for p in um.body.parts if p.emissive]
    assert lit and all(p.bounds()[0] > 6.0 * k for p in lit)
    assert any(p.team for p in um.body.parts)
    assert um.muzzle[0] > 6.0 * k


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_catapult_truck_arm_poses(faction):
    um = models.unit_model(faction, "catapult_truck")
    assert um.turret is not None and um.turret_mount[0] < 0       # turntable at the back
    assert set(um.turret_variants) == {"empty", "fired", "return", "icon"}
    # every pose renders on demand (only seen right after a throw)
    assert set(um.lazy_variants) == set(um.turret_variants)

    def lit(m):
        return sum(1 for p in m.parts if p.emissive)
    # a lit barrel sits in the cup only when cocked and loaded (+ the icon)
    assert lit(um.turret) >= 1 and lit(um.turret_variants["icon"]) >= 1
    for pose in ("empty", "fired", "return"):
        assert lit(um.turret_variants[pose]) == 0
    # the arm swings up and over: the cup is highest right after the throw
    top = {k: v.bounds()[5] for k, v in um.turret_variants.items()}
    assert top["fired"] > top["return"] > top["empty"]
    # cocked, the cup lies behind the axle; thrown, it is ahead / above it
    assert um.turret.bounds()[0] < models.CATAPULT_AXLE[0] - 8.0
    assert um.turret_variants["fired"].bounds()[0] > um.turret.bounds()[0] + 5.0
    r = data.unit_def(faction, "catapult_truck").radius
    x0, y0, z0, x1, y1, z1 = um.body.bounds()
    assert max(abs(x0), abs(x1), abs(y0), abs(y1)) <= r * 2.0
    assert any(p.team for p in um.body.parts)


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_missile_launcher_erector_stages(faction):
    bm = models.building_model(faction, "missile_launcher")
    w, h = data.building_def(faction, "missile_launcher").footprint
    x0, y0, z0, x1, y1, z1 = bm.complete.bounds()
    assert x0 >= -0.5 and y0 >= -0.5 and x1 <= w * TILE + 0.5 and y1 <= h * TILE + 0.5
    assert set(bm.overlays) == set(models.LAUNCHER_STAGES)
    assert len(bm.construct) and len(bm.damaged)
    assert any(p.team for p in bm.complete.parts)
    # no missile on the idle erector; the loading stages raise it step by step
    assert len(bm.overlays["idle"]) < len(bm.overlays["load0"])
    tops = [bm.overlays[s].bounds()[5] for s in ("load0", "load1", "load2", "load3",
                                                   "load4", "ready")]
    assert all(b > a for a, b in zip(tops, tops[1:]))
    assert tops[0] < 14 and tops[-1] > 35                   # lying flat .. upright
    for m in bm.overlays.values():                          # inside the footprint
        ox0, oy0, _, ox1, oy1, _ = m.bounds()
        assert ox0 >= -0.5 and oy0 >= -0.5 and ox1 <= w * TILE + 0.5 and oy1 <= h * TILE + 0.5
    # warning lights only once it is ready
    assert any(p.emissive for p in bm.overlays["ready"].parts)
    assert not any(p.emissive for p in bm.overlays["load4"].parts)


def test_launcher_stage_follows_the_missile_state():
    st = models.launcher_stage
    assert st("", 0.0) == "idle" and st("", 0.7) == "idle"
    assert st("loading", 0.0) == "load0" and st("loading", 0.5) == "load2"
    assert st("loading", 0.99) == "load4" and st("loading", 1.0) == "load4"
    assert st("ready", 1.0) == "ready"


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_oil_rigs_have_fire_points_on_the_derrick(faction):
    bm = models.building_model(faction, "oil_rig")
    w, h = bm.footprint
    assert len(bm.fire_points) >= 3
    for x, y, z in bm.fire_points:
        assert 0 <= x <= w * TILE and 0 <= y <= h * TILE and 0 <= z <= bm.height
    assert models.building_model(faction, "power_plant").fire_points == []


# ---------------------------------------------------------------------------
# sprites
# ---------------------------------------------------------------------------

def test_turret_variants_are_cached_and_distinct(bank):
    base = bank.unit_turret("raiders", "catapult_truck", 0.5)
    fired = bank.unit_turret("raiders", "catapult_truck", 0.5, variant="fired")
    assert fired[0] is not base[0]
    assert bank.unit_turret("raiders", "catapult_truck", 0.5, variant="fired")[0] is fired[0]
    # thrown, the arm stands upright: a narrower picture than the cocked arm
    assert fired[0].get_bounding_rect().w < base[0].get_bounding_rect().w
    # unknown variants / units without poses give the normal turret
    assert bank.unit_turret("raiders", "catapult_truck", 0.5, variant="nope")[0] is base[0]
    t = bank.unit_turret("coalition", "buggy", 0.5)
    assert bank.unit_turret("coalition", "buggy", 0.5, variant="fired")[0] is t[0]
    # with the hull angle the mount offset is applied like for the normal turret
    a = bank.unit_turret("raiders", "catapult_truck", 0.0, 0.0, variant="empty")
    b = bank.unit_turret("raiders", "catapult_truck", 0.0, variant="empty")
    assert a[1][0] - b[1][0] == round(models.unit_model("raiders", "catapult_truck")
                                      .turret_mount[0])


def test_building_overlays_and_their_shadows(bank):
    assert bank.building_overlay("coalition", "power_plant", "ready") is None
    assert bank.building_overlay_shadow("coalition", "power_plant", "ready") is None
    assert bank.building_overlay("coalition", "missile_launcher", "nope") is None
    lying, _ = bank.building_overlay("coalition", "missile_launcher", "load0")
    up, _ = bank.building_overlay("coalition", "missile_launcher", "ready")
    assert up.get_height() > lying.get_height() + 15          # the missile stands up
    assert bank.building_overlay("coalition", "missile_launcher", "ready")[0] is up
    sh, _ = bank.building_overlay_shadow("coalition", "missile_launcher", "ready")
    assert sh.get_width() > 10
    assert bank.building_fire_points("raiders", "oil_rig")


def test_new_icons(bank):
    for f, role in (("raiders", "flamethrower"), ("raiders", "catapult_truck"),
                    ("coalition", "missile_launcher")):
        ic = bank.icon(f, role)
        assert ic.get_size() == (96, 64)
        cols = {tuple(ic.get_at((x, y)))[:3] for x in range(8, 88, 4) for y in range(8, 56, 4)}
        assert len(cols) > 30


def test_warmup_renders_only_what_each_faction_fields():
    b = SpriteBank()
    t = time.perf_counter()
    b.warmup(["coalition"])
    elapsed = time.perf_counter() - t
    assert elapsed < 4.0, elapsed
    cache = b._unit_sprites
    assert ("body", "coalition", "flamethrower", 0) not in cache
    assert ("body", "coalition", "catapult_truck", 0) not in cache
    assert all(cache[("body", "coalition", "sniper", 0)])
    assert ("o", "coalition", "missile_launcher", "ready") in b._building_sprites
    b.warmup(["raiders"])
    walk = cache[("body", "raiders", "flamethrower", 1)]      # every 2nd heading (section 104)
    assert all(walk[::2]) and not any(walk[1::2])
    assert all(cache[("body", "raiders", "flamethrower", 0)])
    guns = cache[("turret", "raiders", "catapult_truck")]     # every 4th heading (section 105)
    assert all(guns[::4]) and not any(guns[1::4])
    assert all(cache[("body", "raiders", "sniper", 0)])          # legacy units of old saves
    assert ("turret", "raiders", "catapult_truck", "fired") not in cache   # lazy poses
    assert ("b", "raiders", "missile_launcher", "complete") not in b._building_sprites
    # the other side's content still renders on demand
    assert b.unit_body("coalition", "flamethrower", 1.0)[0].get_width() > 4
    assert b.building("raiders", "missile_launcher")[0].get_width() > 30


# ---------------------------------------------------------------------------
# view: burning fields and burning rigs
# ---------------------------------------------------------------------------

def test_burning_field_is_drawn_and_fades_out(bank):
    w = _arena()
    fx = Effects(seed=1, sprites=bank)
    f = w.add_fire(RAIDERS, _T(8), _T(7), data.BARREL_FIRE)
    box = pygame.Rect(_T(8) - 70, _T(7) - 90, 140, 160)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    w.time += 1.0                                           # fully flared up
    fresh, _ = _draw(w, bank, wr=wr)
    n_fresh = _count(fresh, box, _fiery)
    assert n_fresh > 150
    assert _changed(fresh, box) > 4000                     # glowing, charred bed
    # nearly burnt out: fewer, smaller flames
    w.time = f["until"] - 0.08 * f["duration"]
    assert w.fire_strength(f) < 0.1
    late, _ = _draw(w, bank, wr=wr)
    assert 0 < _count(late, box, _fiery) < n_fresh * 0.5
    # gone with the field
    w.fires.clear()
    gone, _ = _draw(w, bank, wr=wr)
    assert _count(gone, box, _fiery) == 0


def test_patch_is_small_and_barrel_field_big(bank):
    w = _arena()
    fx = Effects(seed=1, sprites=bank)
    w.add_fire(RAIDERS, _T(4), _T(7), data.FLAME_PATCH)
    w.add_fire(RAIDERS, _T(14), _T(7), data.BARREL_FIRE)
    w.time += 1.0
    s, _ = _draw(w, bank, fx=fx)
    small = _count(s, pygame.Rect(_T(4) - 60, _T(7) - 80, 120, 140), _fiery)
    big = _count(s, pygame.Rect(_T(14) - 60, _T(7) - 80, 120, 140), _fiery)
    assert 0 < small < big * 0.5


def test_napalm_fields_burn_hotter(bank):
    w = _arena()
    plain = w.add_fire(RAIDERS, _T(5), _T(7), data.BARREL_FIRE)
    w.complete_research(RAIDERS, "napalm")
    hot = w.add_fire(RAIDERS, _T(14), _T(7), data.BARREL_FIRE)
    assert not WorldRenderer._fire_hot(plain) and WorldRenderer._fire_hot(hot)
    w.time += 1.0
    s, _ = _draw(w, bank, fx=Effects(seed=1, sprites=bank))

    def yellow(c):
        return c.r > 240 and c.g > 200
    n_plain = _count(s, pygame.Rect(_T(5) - 70, _T(7) - 90, 140, 160), yellow)
    n_hot = _count(s, pygame.Rect(_T(14) - 70, _T(7) - 90, 140, 160), yellow)
    assert n_hot > n_plain * 1.3


def test_fires_under_the_fog_are_hidden(bank):
    w = _arena(fog=True)
    w.add_fire(COALITION, _T(14), _T(8), data.BARREL_FIRE)
    w.time += 1.0
    box = pygame.Rect(_T(14) - 70, _T(8) - 90, 140, 160)
    fx = Effects(seed=1, sprites=bank)
    blind, _ = _draw(w, bank, pid=RAIDERS, fx=fx)
    assert _count(blind, box, _fiery) == 0
    w.spawn_unit(RAIDERS, "buggy", _T(12), _T(8))
    w.update(SIM_DT)
    w._update_fog()
    w.time += 1.0
    seen, _ = _draw(w, bank, pid=RAIDERS, fx=fx)
    assert _count(seen, box, _fiery) > 100


def test_burning_rig_has_big_flames_and_a_smoke_column(bank):
    w = _arena()
    _oil_field(w, 6, 6)
    rig = w.spawn_building(COALITION, "oil_rig", 6, 6)
    fx = Effects(seed=1, sprites=bank)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    box = pygame.Rect(6 * TILE, 6 * TILE - 40, 2 * TILE, 2 * TILE + 40)
    cold, _ = _draw(w, bank, wr=wr)
    assert _count(cold, box, _fiery) < 20
    assert w.ignite_rig(rig, RAIDERS) and rig.burning
    screen = pygame.Surface((640, 480))
    for _ in range(int(1.5 / SIM_DT)):
        w.update(SIM_DT)
        for ev in w.drain_events():
            fx.handle(ev)
        fx.update(SIM_DT)
        wr.draw(screen, camera(), 0, set())
    assert _count(screen, box, _fiery) > 150
    column = [p for p in fx.particles
              if p.kind == "puff" and p.color.startswith("smoke") and p.z > 30
              and abs(p.x - rig.x) < 60]
    assert len(column) >= 5


def test_units_in_fire_lick_flames(bank):
    w = _arena()
    fx = Effects(seed=1, sprites=bank)
    sol = w.spawn_unit(COALITION, "soldier", _T(8), _T(8))
    w.add_fire(RAIDERS, _T(8), _T(8), data.BARREL_FIRE)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface((640, 480))
    n = 0
    for _ in range(int(1.0 / SIM_DT)):
        w.update(SIM_DT)
        w.drain_events()
        fx.update(SIM_DT)
        wr.draw(screen, camera(), 0, set())
        n = max(n, sum(1 for p in fx.particles if p.kind == "flame"
                       and abs(p.x - sol.x) < 8 and abs(p.y - sol.y) < 8))
    assert sol.fire_t > 0.0 and n >= 1


# ---------------------------------------------------------------------------
# view: catapult arm, launcher erector, projectiles, shake
# ---------------------------------------------------------------------------

def test_catapult_arm_pose_follows_the_reload(bank):
    w = _arena()
    cat = w.spawn_unit(RAIDERS, "catapult_truck", _T(6), _T(6))
    wr = WorldRenderer(w, bank, StubTerrain(), None)
    cd = data.WEAPONS["fire_barrel"].cooldown
    for left, pose in ((0.0, ""), (cd - 0.1, "fired"), (cd - 0.6, "return"),
                       (cd - 2.0, "empty"), (0.5, "")):
        cat.cooldowns[0] = left
        assert wr._turret_variant(cat) == pose, (left, pose)
    soldier = w.spawn_unit(RAIDERS, "flamethrower", _T(3), _T(3))
    assert wr._turret_variant(soldier) == ""
    spy = SpyBank(bank)
    cat.cooldowns[0] = cd - 0.1
    WorldRenderer(w, spy, StubTerrain(), None).draw(pygame.Surface((640, 480)), camera(), 0,
                                                    set())
    calls = [k for n, a, k in spy.calls if n == "unit_turret" and a[1] == "catapult_truck"]
    assert calls and calls[0].get("variant") == "fired"


def test_launcher_erector_rises_with_the_load(bank):
    w = _arena()
    w.spawn_building(COALITION, "power_plant", 1, 1)
    lau = w.spawn_building(COALITION, "missile_launcher", 6, 6)
    spy = SpyBank(bank)
    wr = WorldRenderer(w, spy, StubTerrain(), None)

    def stage():
        spy.calls.clear()
        wr.draw(pygame.Surface((640, 480)), camera(), COALITION, set())
        st = [a[2] for n, a, k in spy.calls if n == "building_overlay"]
        assert st
        return st[0]
    assert stage() == "idle"
    lau.missile_state, lau.missile_progress = "loading", 0.45
    assert stage() == "load2"
    lau.missile_state, lau.missile_progress = "ready", 1.0
    assert stage() == "ready"
    # the upright missile reaches high above the pad
    up, _ = _draw(w, bank, pid=COALITION)
    lau.missile_state, lau.missile_progress = "", 0.0
    flat, _ = _draw(w, bank, pid=COALITION)
    top = pygame.Rect(6 * TILE, 6 * TILE, 3 * TILE, 30)
    diff = sum(1 for x in range(top.x, top.right) for y in range(top.y, top.bottom)
               if up.get_at((x, y)) != flat.get_at((x, y)))
    assert diff > 80
    # a site under construction has no erector overlay
    site = w.spawn_building(COALITION, "missile_launcher", 12, 6, complete=False)
    assert wr._overlay_stage(site) == ""
    # just launched: the empty erector stays up for a moment, then lies flat (section 110)
    assert wr._overlay_stage(lau) == "fired"
    wr.anim_time += 6.0
    assert wr._overlay_stage(lau) == "idle"


def _proj(w, wid, x, y, tx, ty, z=10.0, owner=RAIDERS):
    wd = data.WEAPONS[wid]
    p = Projectile(x, y, z, wd, owner, None, tx, ty, 0.0, wd.damage, None)
    w.projectiles.append(p)
    return p


def test_barrels_missiles_and_flames_in_flight_are_drawn(bank):
    w = _arena()
    fx = Effects(seed=1, sprites=bank)
    bar = _proj(w, "fire_barrel", _T(3), _T(4), _T(12), _T(4), z=40.0)
    mis = _proj(w, "cruise_missile", _T(3), _T(10), _T(18), _T(10), z=60.0, owner=COALITION)
    fl = _proj(w, "flamethrower", _T(14), _T(4), _T(17), _T(4), z=8.0)
    s, _ = _draw(w, bank, fx=fx)
    for p in (bar, mis, fl):
        sx, sy = p.x, p.y - p.z * K
        assert _changed(s, pygame.Rect(sx - 10, sy - 12, 20, 22)) > 15, p.kind
    # the barrel's shadow lies on the ground below it
    assert _changed(s, pygame.Rect(bar.x - 6, bar.y - 3, 12, 6)) > 4
    # trails: fire + smoke behind the barrel, a long exhaust trail behind the missile
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface((640, 480))
    for _ in range(12):
        for p in (bar, mis):
            p.update(w, SIM_DT)
        wr.draw(screen, camera(), 0, set())
        fx.update(SIM_DT)
    trail = [p for p in fx.particles if p.kind == "puff" and p.color == "steam"
             and abs(p.y - mis.y) < 40]
    fire = [p for p in fx.particles if p.kind == "flame" and abs(p.y - bar.y) < 40]
    assert len(trail) >= 10 and len(fire) >= 3


def test_screen_shakes_near_a_missile_blast(bank):
    fx = Effects(seed=1, sprites=bank)
    assert fx.shake_offset(0.0, 0.0) == (0, 0)
    fx.missile_blast(300.0, 200.0, 80.0)
    fx.update(0.02)
    near = [fx.shake_offset(300.0, 200.0) for _ in range(1)]
    offs = set()
    for _ in range(8):
        fx.update(0.01)
        offs.add(fx.shake_offset(320.0, 240.0))
    assert len(offs) > 2 and max(abs(dx) + abs(dy) for dx, dy in offs) >= 3
    assert near
    assert fx.shake_offset(300.0 + fx.SHAKE_FAR + 10, 200.0) == (0, 0)
    for _ in range(int(2.0 / SIM_DT)):
        fx.update(SIM_DT)
    assert fx.shake_offset(300.0, 200.0) == (0, 0) and not fx.shakes
    # the view moves the whole picture while it shakes
    w = _arena()
    w.spawn_building(COALITION, "power_plant", 4, 4)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    still, _ = _draw(w, bank, pid=COALITION, wr=wr)
    fx.shake(_T(5), _T(5), 9.0, 2.0)
    fx.update(0.05)
    shaken, _ = _draw(w, bank, pid=COALITION, wr=wr)
    box = pygame.Rect(3 * TILE, 3 * TILE, 4 * TILE, 4 * TILE)
    diff = _count(shaken, box, lambda c: True) and sum(
        1 for x in range(box.x, box.right, 2) for y in range(box.y, box.bottom, 2)
        if shaken.get_at((x, y)) != still.get_at((x, y)))
    assert diff > 50


# ---------------------------------------------------------------------------
# effects
# ---------------------------------------------------------------------------

def test_effects_handle_faction_update_events_without_entities(bank):
    fx = Effects(seed=2, sprites=bank)
    evs = [
        {"type": "ignite", "pid": 0, "id": 1, "x": 100.0, "y": 100.0, "radius": 64.0,
         "duration": 8.0, "kind": "barrel"},
        {"type": "ignite", "pid": 0, "id": 2, "x": 10.0, "y": 10.0, "radius": 24.0,
         "duration": 2.5, "kind": "patch"},
        {"type": "rig_burning", "pid": 1, "id": 5, "x": 150.0, "y": 90.0, "by": 0,
         "duration": 8.0},
        {"type": "rig_extinguished", "pid": 1, "id": 5, "x": 150.0, "y": 90.0},
        {"type": "barrel_impact", "pid": 0, "id": 3, "x": 60.0, "y": 60.0, "radius": 48.0,
         "fire_radius": 64.0},
        {"type": "impact", "x": 60.0, "y": 60.0, "warhead": "fire", "splash": 48},
        {"type": "impact", "x": 70.0, "y": 60.0, "warhead": "flame"},
        {"type": "missile_bought", "pid": 1, "id": 9, "cost": 3000},
        {"type": "missile_cancelled", "pid": 1, "id": 9, "amount": 3000},
        {"type": "missile_ready", "pid": 1, "id": 9, "x": 40.0, "y": 40.0},
        {"type": "missile_launched", "pid": 1, "id": 9, "x": 40.0, "y": 40.0,
         "tx": 300.0, "ty": 200.0, "eta": 0.4},
        {"type": "missile_warning", "pid": 0, "by": 1, "id": 9, "eta": 0.4},
        {"type": "missile_impact", "pid": 1, "id": 9, "x": 300.0, "y": 200.0,
         "radius": 80.0},
        {"type": "impact", "x": 300.0, "y": 200.0, "warhead": "missile", "splash": 80},
        {"type": "shot", "x": 20.0, "y": 20.0, "tx": 80.0, "ty": 20.0,
         "weapon": "flamethrower", "owner": 0},
        {"type": "shot", "x": 20.0, "y": 50.0, "tx": 300.0, "ty": 50.0,
         "weapon": "fire_barrel", "owner": 0},
        {"type": "barrel_impact"},                    # malformed: ignored
        {"type": "missile_impact", "x": "nope"},
        {"type": "ignite"},
    ]
    n0 = len(fx.particles)
    for ev in evs:
        fx.handle(ev)
    assert len(fx.particles) > n0 + 80
    assert len(fx.decals) >= 2                     # barrel + missile scorch marks
    assert fx.shakes
    screen = pygame.Surface((400, 300))
    for _ in range(int(2.0 / SIM_DT)):
        fx.update(SIM_DT)
        fx.draw_decals(screen, 0, 0, screen.get_rect())
        fx.draw(screen, 0, 0, screen.get_rect())
    fx.clear()
    assert not fx.particles and not fx.shakes


def test_missile_blast_dwarfs_a_bomb(bank):
    def size(fn):
        fx = Effects(seed=3, sprites=bank)
        fn(fx)
        fx.update(0.3)
        s = pygame.Surface((600, 500))
        s.fill(BG)
        fx.draw(s, 0, 0, s.get_rect())
        return len(fx.particles), _changed(s, s.get_rect())
    bomb = size(lambda fx: fx.bomb_blast(300.0, 300.0))
    missile = size(lambda fx: fx.missile_blast(300.0, 300.0, 80.0))
    assert missile[0] > bomb[0] * 2 and missile[1] > bomb[1] * 1.5


def test_flame_shot_streams_fire_and_the_throw_has_no_muzzle_flash(bank):
    fx = Effects(seed=1, sprites=bank)
    fx.handle({"type": "shot", "x": 100.0, "y": 100.0, "tx": 170.0, "ty": 100.0,
               "weapon": "flamethrower", "owner": 0})
    flames = [p for p in fx.particles if p.kind == "flame"]
    assert len(flames) >= 5 and all(p.vx > 100 for p in flames)   # racing to the target
    fx2 = Effects(seed=1, sprites=bank)
    fx2.handle({"type": "shot", "x": 100.0, "y": 100.0, "tx": 400.0, "ty": 100.0,
                "weapon": "fire_barrel", "owner": 0})
    assert not [p for p in fx2.particles if p.kind == "streak"]
    assert [p for p in fx2.particles if p.color == "dust"]


def test_napalm_effects_use_the_hot_palette(bank):
    w = _arena()
    fx = Effects(seed=1, sprites=bank)
    fx.world = w
    fx.handle({"type": "barrel_impact", "pid": RAIDERS, "x": 60.0, "y": 60.0, "radius": 48.0})
    assert not [p for p in fx.particles if p.color == "napalm_y"]
    w.complete_research(RAIDERS, "napalm")
    fx.handle({"type": "barrel_impact", "pid": RAIDERS, "x": 60.0, "y": 60.0, "radius": 48.0})
    assert [p for p in fx.particles if p.color == "napalm_y"]
    # the flame tongues and beds have their own hotter images
    assert fx.flame_tongue(16, 2, True) is not fx.flame_tongue(16, 2, False)
    assert fx.flame_tongue(16, 2, True) is fx.flame_tongue(16, 2, True)
    assert fx.fire_bed(64, True, 4).get_at((64, 64)) != fx.fire_bed(64, False, 4).get_at((64, 64))


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------

def test_real_world_fire_and_missile_scene_renders_fast(bank):
    """Flamethrowers and catapult trucks attack a Coalition base, a rig
    burns, ~10 barrel fields are alive, a cruise missile flies and lands:
    events are consumed by Effects and every frame is drawn."""
    w = _arena()
    _oil_field(w, 2, 12)
    w.spawn_building(COALITION, "power_plant", 14, 1)
    w.spawn_building(COALITION, "science_center", 17, 1)
    lau = w.spawn_building(COALITION, "missile_launcher", 14, 5)
    bar = w.spawn_building(COALITION, "barracks", 10, 8)
    rig = w.spawn_building(COALITION, "oil_rig", 2, 12)
    sols = [w.spawn_unit(COALITION, "soldier", _T(8 + i), _T(4)) for i in range(3)]
    fl = [w.spawn_unit(RAIDERS, "flamethrower", _T(5), _T(3 + i)) for i in range(2)]
    w.cmd_attack([fl[0].id], sols[0].id)
    w.cmd_attack([fl[1].id], rig.id)
    cats = [w.spawn_unit(RAIDERS, "catapult_truck", _T(2), _T(6 + 2 * i)) for i in range(2)]
    w.cmd_attack([c.id for c in cats], bar.id)
    w.complete_research(RAIDERS, "napalm")
    for i in range(10):
        w.add_fire(RAIDERS, _T(3 + 2 * i), _T(16 + i % 2), data.BARREL_FIRE)
    fx = Effects(seed=1, sprites=bank)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    cam = camera(720, 600)
    screen = pygame.Surface((720, 600))
    seen = set()
    times = []
    launched = False
    for i in range(int(8 / SIM_DT)):
        if i == 60 and not launched:
            lau.missile_state, lau.missile_progress = "ready", 1.0
            launched = w.cmd_launch_missile(lau.id, _T(4), _T(9))
            assert launched
        w.update(SIM_DT)
        for ev in w.drain_events():
            seen.add(ev["type"])
            fx.handle(ev)
        fx.update(SIM_DT)
        if i % 2 == 0:
            t0 = time.perf_counter()
            wr.draw(screen, cam, RAIDERS, {cats[0].id})
            times.append(time.perf_counter() - t0)
    assert {"barrel_impact", "ignite", "missile_launched", "missile_impact"} <= seen
    assert "shot" in seen
    times.sort()
    p95 = times[int(len(times) * 0.95)]
    # generous bound (pure drawing incl. effects); catches pathological costs
    assert p95 < 0.05, p95
    assert len(fx.particles) <= fx.MAX_PARTICLES
