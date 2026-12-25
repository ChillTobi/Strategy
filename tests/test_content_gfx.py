"""Graphics of the content update: cannon / flak tower, com station, repair
station, heavy helicopter and rocket truck (models, sprites, view, effects).

The generic model / sprite checks (footprint, radius, team colour, turret
presence) for every role live in test_sprites.py; this module covers what is
specific to the new content, using small duck-typed fakes for the renderer
and one end-to-end run with the real World.
"""
import math
import time
from types import SimpleNamespace

import pygame
import pytest

from salvo_helpers import spawn_screamer
from wasteland import data, models
from wasteland.effects import Effects
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.sprites import SpriteBank
from wasteland.view import _BOMB, _SALVO, WorldRenderer

NEW_UNITS = ("heavy_heli", "rocket_truck")
NEW_BUILDINGS = ("cannon_tower", "flak_tower", "com_station", "repair_station")
BG = (168, 148, 108)


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


@pytest.fixture(scope="module")
def bank():
    return SpriteBank()


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_heavy_heli_rotors_hook_and_empty_racks(faction):
    um = models.unit_model(faction, "heavy_heli")
    r = data.unit_def(faction, "heavy_heli").radius
    rotors = um.rotors
    assert rotors[0] == um.rotor
    # Coalition: tandem rotors turning against each other; Raiders: one big rotor
    assert len(rotors) == (2 if faction == "coalition" else 1)
    if len(rotors) == 2:
        assert rotors[0][4] * rotors[1][4] < 0
        assert rotors[1][2] > rotors[0][2]              # the rear rotor sits higher
    for rx, ry, rz, radius, blades in rotors:
        assert radius >= 14 and abs(blades) >= 3
        assert abs(rx) + radius <= r * 2.2
    # the bomb racks are bare when the load is dropped
    empty = um.variants["empty"]
    assert len(empty) < len(um.body)
    assert empty.bounds()[5] == pytest.approx(um.body.bounds()[5])
    # the cargo hook hangs below the belly, near the centre
    hx, hy, hz = um.hook
    assert abs(hx) < 6 and abs(hy) < 2 and 0 <= hz < 6
    assert um.turret is None


@pytest.mark.parametrize("faction", ["raiders"])
def test_rocket_truck_launcher_turret(faction):
    um = models.unit_model(faction, "rocket_truck")
    assert um.turret is not None and len(um.turret) >= 8     # 8 tubes + box / frame
    assert any(p.team for p in um.turret.parts) or any(p.team for p in um.body.parts)
    mx, my = um.turret_mount
    assert mx < 0 and abs(my) < 1                            # launcher on the truck bed
    # the launcher sits above the cab-level body
    assert um.turret.bounds()[5] > um.body.bounds()[5] * 0.8
    assert um.rotors == [] and um.variants == {}


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_new_building_parts(faction):
    for role in ("cannon_tower", "flak_tower"):
        bm = models.building_model(faction, role)
        assert bm.turret is not None and bm.spinner is None and not bm.tool_points
        # the turret sits on top of the tower
        assert bm.turret.bounds()[2] >= -0.01
        assert bm.turret_mount == pytest.approx((TILE / 2, TILE / 2), abs=4)
    com = models.building_model(faction, "com_station")
    assert com.turret is None and com.spinner is not None
    w, h = com.footprint
    sx, sy = com.spinner_mount
    assert 0 <= sx <= w * TILE and 0 <= sy <= h * TILE
    # a tall antenna mast
    assert com.complete.bounds()[5] > 40
    rep = models.building_model(faction, "repair_station")
    assert rep.turret is None and rep.spinner is None
    bdef = data.building_def(faction, "repair_station")
    px, py = bdef.pad_offset
    assert len(rep.tool_points) == 2
    for tx, ty, tz in rep.tool_points:
        # rig tips reach towards the pad from its two sides, at vehicle height
        assert abs(ty - py) <= TILE and 3 <= tz <= 30
        assert 0 <= tx <= rep.footprint[0] * TILE
    xs = sorted(t[0] for t in rep.tool_points)
    assert xs[0] < px < xs[1]
    for role in ("cannon_tower", "flak_tower", "com_station"):
        assert not models.building_model(faction, role).tool_points


def test_new_models_differ_between_factions():
    for role in NEW_UNITS:
        a, b = models.unit_model("coalition", role), models.unit_model("raiders", role)
        assert len(a.body) != len(b.body) or a.body.bounds() != b.body.bounds()
    for role in NEW_BUILDINGS:
        a, b = models.building_model("coalition", role), models.building_model("raiders", role)
        assert len(a.complete) != len(b.complete) or a.complete.bounds() != b.complete.bounds()


def test_old_roles_keep_their_simple_models():
    um = models.unit_model("coalition", "light_heli")
    assert um.rotors == [um.rotor] and set(um.variants) == {"td"} and um.extra_rotors == []
    bm = models.building_model("raiders", "light_tower")
    assert bm.spinner is None and bm.tool_points == []


# ---------------------------------------------------------------------------
# sprites
# ---------------------------------------------------------------------------

def test_unit_body_variant_is_cached_and_different(bank):
    full, fa = bank.unit_body("coalition", "heavy_heli", 0.7)
    empty, ea = bank.unit_body("coalition", "heavy_heli", 0.7, 0, "empty")
    assert empty is not full
    assert bank.unit_body("coalition", "heavy_heli", 0.7, 0, "empty")[0] is empty
    assert bank.unit_body("coalition", "heavy_heli", 0.7)[0] is full
    # fewer (bomb) pixels on the empty helicopter
    def opaque(s):
        return sum(1 for y in range(s.get_height()) for x in range(s.get_width())
                   if s.get_at((x, y)).a > 128)
    assert opaque(empty) < opaque(full)
    # an unknown variant falls back to the normal body
    assert bank.unit_body("coalition", "heavy_heli", 0.7, 0, "bogus")[0] is full
    assert bank.unit_body("coalition", "buggy", 0.7, 0, "empty")[0] is \
        bank.unit_body("coalition", "buggy", 0.7)[0]


def test_rotors_main_and_tandem(bank):
    assert bank.rotors("coalition", "buggy", 0.0, 0.0) == []
    assert len(bank.rotors("raiders", "light_heli", 0.0, 0.0)) == 1
    assert len(bank.rotors("raiders", "heavy_heli", 0.0, 0.0)) == 1
    pairs = [bank.rotors("coalition", "heavy_heli", 0.0, ph) for ph in (0.0, 0.11, 0.37)]
    assert all(len(p) == 2 for p in pairs)
    front, rear = pairs[0]
    # hubs at the two ends of the fuselage (the model faces +x)
    assert front[1][0] > rear[1][0] + 20
    # counter-rotating: the two discs do not show the same frame all the time
    assert any(a[0] is not b[0] for a, b in pairs)
    # the legacy single-rotor accessor gives the main rotor
    main = bank.rotor("coalition", "heavy_heli", 0.0, 0.0)
    assert main[1] == front[1]


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_heavy_heli_shadow_covers_its_rotor_discs(bank, faction):
    um = models.unit_model(faction, "heavy_heli")
    span = max(r[0] + r[3] for r in um.rotors) - min(r[0] - r[3] for r in um.rotors)
    sh, _ = bank.unit_shadow(faction, "heavy_heli", 0.0)
    rect = sh.get_bounding_rect(min_alpha=1)
    assert rect.w >= span - 4
    alphas = [sh.get_at((x, y)).a for y in range(sh.get_height()) for x in range(sh.get_width())]
    assert max(alphas) >= 100
    # the soft, lighter disc shadow is much bigger than the fuselage's
    assert sum(1 for a in alphas if 20 <= a <= 60) > um.rotor[3] ** 2


def test_overlapping_rotor_discs_do_not_darken_each_other(bank):
    body = (pygame.Surface((2, 2), pygame.SRCALPHA), (0, 0))
    sh, _ = bank._rotor_shadow(body, [(8, 0, 0, 14, 3), (-8, 0, 0, 14, -3)], 0.0)
    alphas = [sh.get_at((x, y)).a for y in range(sh.get_height()) for x in range(sh.get_width())]
    assert max(alphas) <= SpriteBank.ROTOR_SHADOW_ALPHA + 2
    # a single hub tuple is accepted too
    one, _ = bank._rotor_shadow(body, (0, 0, 0, 14, 3), 0.0)
    assert one.get_width() >= 28


def test_building_turrets_spinner_and_tool_points(bank):
    for f in data.FACTION_IDS:
        for role in ("cannon_tower", "flak_tower"):
            t = bank.building_turret(f, role, 1.0)
            assert t is not None and t[0].get_width() > 8
        assert bank.building_turret(f, "com_station", 1.0) is None
        s0 = bank.building_spinner(f, "com_station", 0.0)
        s1 = bank.building_spinner(f, "com_station", 1.6)
        assert s0 is not None and s0[0] is not s1[0]
        assert bank.building_spinner(f, "com_station", 0.0)[0] is s0[0]
        assert bank.building_spinner(f, "cannon_tower", 0.0) is None
        assert bank.building_spinner(f, "barracks", 0.0) is None
        # the spinner hangs at the top of the mast: well above the footprint centre
        assert s0[1][1] < -30
        assert len(bank.building_tool_points(f, "repair_station")) == 2
        assert bank.building_tool_points(f, "heliport") == []


def test_unit_top_and_hook_offset(bank):
    top = bank.unit_top("coalition", "heavy")
    assert 6 < top < 30 and bank.unit_top("coalition", "heavy") == top
    hx, hy, hz = bank.hook_offset("raiders", "heavy_heli", 0.0)
    h2 = bank.hook_offset("raiders", "heavy_heli", math.pi / 2)
    assert (round(h2[0], 3), round(h2[1], 3)) == (round(-hy, 3), round(hx, 3))
    assert h2[2] == hz


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_new_building_states_and_icons(bank, faction):
    for role in NEW_BUILDINGS:
        sites = {st: bank.building(faction, role, st)[0] for st in ("complete", "construct",
                                                                    "damaged")}
        assert len({id(s) for s in sites.values()}) == 3
        bw, bh = data.building_def(faction, role).footprint
        assert sites["complete"].get_width() >= bw * TILE - 8
        ic = bank.icon(faction, role)
        assert ic.get_size() == (96, 64)
        assert bank.building_shadow(faction, role)[0].get_width() > 0
    for role in NEW_UNITS:
        assert bank.icon(faction, role).get_size() == (96, 64)
        w, _ = bank.wreck(faction, role, 1.0)
        assert w.get_width() > 10
    # the icon is not just the background: the model shows up in the middle
    ic = bank.icon(faction, "com_station")
    assert len({tuple(ic.get_at((x, 32)))[:3] for x in range(20, 76, 2)}) > 6


def test_warmup_with_new_content_stays_fast():
    b = SpriteBank()
    t = time.perf_counter()
    b.warmup()
    elapsed = time.perf_counter() - t
    assert elapsed < 6.0, elapsed
    # the new variants / rotors / spinners are cached by the warmup
    def cached():
        return (sum(1 for lst in b._unit_sprites.values() for s in lst if s is not None),
                len(b._rotors))
    n = cached()
    b.unit_body("coalition", "heavy_heli", 1.5708, 0, "empty")     # aircraft too (s. 106)
    b.rotors("coalition", "heavy_heli", 1.0, 0.3)
    b.rotors("raiders", "light_heli", 1.0, 0.3)
    b.building_spinner("coalition", "com_station", 2.0)
    b.building_spinner("raiders", "com_station", 2.0)
    b.unit_turret("coalition", "rocket_truck", 1.5708)       # vehicles: every 4th heading (s. 105)
    b.building_turret("raiders", "flak_tower", 2.0)
    assert cached() == n


# ---------------------------------------------------------------------------
# view (duck-typed fakes)
# ---------------------------------------------------------------------------

class FakeUnit:
    kind = "unit"

    def __init__(self, eid, owner, faction, role, x, y, angle=0.0, z=0.0):
        self.id, self.owner, self.faction, self.role = eid, owner, faction, role
        self.defn = data.unit_def(faction, role)
        self.x, self.y, self.z = x, y, z
        self.angle = self.turret_angle = angle
        self.max_hp = self.hp = self.defn.hp
        self.alive, self.moving = True, False
        self.anim, self.cargo = 0.0, 0.0
        self.order, self.harvest_state, self.target_id, self.last_fire = "idle", "", None, -9.0

    @property
    def selected_radius(self):
        return self.defn.radius


class FakeBuilding:
    kind = "building"

    def __init__(self, eid, owner, faction, role, tx, ty):
        self.id, self.owner, self.faction, self.role = eid, owner, faction, role
        self.defn = data.building_def(faction, role)
        self.w, self.h = self.defn.footprint
        self.tx, self.ty = tx, ty
        self.x, self.y, self.z = (tx + self.w / 2) * TILE, (ty + self.h / 2) * TILE, 0.0
        self.angle, self.turret_angle = 0.0, 1.0
        self.max_hp = self.hp = self.defn.hp
        self.alive, self.complete, self.build_progress = True, True, 1.0
        self.queue, self.rally, self.powered, self.stored_oil = [], None, True, 0.0
        self.target_id, self.last_fire, self.docked_id = None, -9.0, None

    @property
    def selected_radius(self):
        return max(self.w, self.h) * TILE / 2


class StubTerrain:
    def draw(self, surf, cam_x, cam_y, view_rect):
        surf.fill(BG, view_rect)


def make_world(w=40, h=30):
    players = [SimpleNamespace(id=i, faction=f, visible=bytearray([1]) * (w * h),
                               explored=bytearray([1]) * (w * h))
               for i, f in enumerate(("coalition", "raiders"))]
    world = SimpleNamespace(entities={}, projectiles=[], players=players,
                            map=SimpleNamespace(width=w, height=h), time=5.0)
    nid = iter(range(1, 10_000))

    def add(e):
        world.entities[e.id] = e
        return e

    world.add_unit = lambda *a, **k: add(FakeUnit(next(nid), *a, **k))
    world.add_building = lambda *a, **k: add(FakeBuilding(next(nid), *a, **k))
    return world


def camera(w=640, h=480):
    return SimpleNamespace(x=0.0, y=0.0, view_rect=pygame.Rect(0, 0, w, h))


def _changed(surf, rect, bg=BG):
    sub = surf.subsurface(rect)
    return sum(1 for y in range(rect.h) for x in range(rect.w)
               if tuple(sub.get_at((x, y)))[:3] != bg)


def _count(surf, rect, pred):
    sub = surf.subsurface(rect)
    return sum(1 for y in range(rect.h) for x in range(rect.w) if pred(sub.get_at((x, y))))


class SpyBank:
    """Forwards to a real SpriteBank and records (method, args) calls."""

    def __init__(self, real):
        self._real, self.calls = real, []

    def __getattr__(self, name):
        fn = getattr(self._real, name)
        if not callable(fn):
            return fn

        def wrapped(*a, **k):
            self.calls.append((name, a))
            return fn(*a, **k)
        return wrapped


def test_pad_building_sorts_behind_units_parked_on_it():
    world = make_world()
    rep = world.add_building(0, "coalition", "repair_station", 4, 4)
    rax = world.add_building(0, "coalition", "barracks", 10, 4)
    px, py = rep.defn.pad_offset
    parked_y = rep.ty * TILE + py
    assert WorldRenderer._sort_y(rep) < parked_y - TILE * 0.4
    # buildings without a pad still sort by their south edge
    assert WorldRenderer._sort_y(rax) == pytest.approx((rax.ty + rax.h) * TILE, abs=1)


def test_carried_vehicle_hangs_under_the_helicopter(bank):
    def run(carry):
        world = make_world()
        heli = world.add_unit(0, "coalition", "heavy_heli", 300, 300, angle=0.0,
                              z=data.CARRY_ALTITUDE)
        heli.carried = None
        if carry:
            # the carried vehicle is not in world.entities: only the heli draws it
            heli.carried = FakeUnit(999, 0, "coalition", "heavy", heli.x, heli.y, z=28)
        spy = SpyBank(bank)
        screen = pygame.Surface((640, 480))
        WorldRenderer(world, spy, StubTerrain(), None).draw(screen, camera(), 0, set())
        return screen, spy
    plain, _ = run(False)
    loaded, spy = run(True)
    roles = [a[1] for n, a in spy.calls if n == "unit_body"]
    assert roles.count("heavy") == 1
    shadows = [a[1] for n, a in spy.calls if n == "unit_shadow"]
    assert "heavy" in shadows
    assert any(n == "hook_offset" for n, _ in spy.calls)
    # the vehicle is drawn between the heli and the ground, not at ground level
    hang_y = 300 - (data.CARRY_ALTITUDE - data.CARRY_HANG_Z) * 0.75
    win = pygame.Rect(285, int(hang_y) - 6, 30, 14)
    diff = sum(1 for y in range(win.top, win.bottom) for x in range(win.left, win.right)
               if plain.get_at((x, y)) != loaded.get_at((x, y)))
    assert diff > 40
    ground = pygame.Rect(285, 296, 30, 10)
    gdiff = sum(1 for y in range(ground.top, ground.bottom)
                for x in range(ground.left, ground.right)
                if plain.get_at((x, y)) != loaded.get_at((x, y)))
    assert gdiff < diff


def test_empty_bomber_uses_bare_racks_and_tandem_rotors(bank):
    world = make_world()
    full = world.add_unit(0, "coalition", "heavy_heli", 200, 200, z=48)
    empty = world.add_unit(0, "coalition", "heavy_heli", 400, 200, z=48)
    full.bombs, empty.bombs = 6, 0
    spy = SpyBank(bank)
    WorldRenderer(world, spy, StubTerrain(), None).draw(pygame.Surface((640, 480)),
                                                        camera(), 0, set())
    bodies = [a for n, a in spy.calls if n == "unit_body" and a[1] == "heavy_heli"]
    assert sum(1 for a in bodies if len(a) > 4 and a[4] == "empty") == 1
    assert any(n == "rotors" for n, _ in spy.calls)


def test_bombs_and_salvo_rockets_are_drawn(bank):
    world = make_world()
    world.projectiles = [
        SimpleNamespace(x=150, y=200, z=30, angle=0.3, kind="bomb", owner=0, alive=True,
                        weapon_id="heavy_bomb", fall_t=0.2, fall_time=0.8),
        SimpleNamespace(x=350, y=200, z=40, angle=0.3, kind="rocket", owner=0, alive=True,
                        weapon_id="salvo_rocket"),
        SimpleNamespace(x=500, y=200, z=40, angle=0.3, kind="rocket", owner=0, alive=True,
                        weapon_id="guided_rocket"),
    ]
    fx = Effects(seed=3, sprites=bank)
    screen = pygame.Surface((640, 480))
    WorldRenderer(world, bank, StubTerrain(), fx).draw(screen, camera(), 0, set())
    bomb = _changed(screen, pygame.Rect(135, 170, 40, 50))
    salvo = _changed(screen, pygame.Rect(325, 150, 50, 70))
    guided = _changed(screen, pygame.Rect(475, 150, 50, 70))
    assert bomb > 12
    assert salvo > guided > 6
    # the falling bomb is dark (not a glowing shell)
    assert _count(screen, pygame.Rect(140, 172, 20, 16), lambda c: sum(c[:3]) < 160) >= 4


def test_salvo_rockets_leave_smoke_trails(bank):
    fx = Effects(seed=1, sprites=bank)
    p = SimpleNamespace(x=100.0, y=100.0, z=20.0, angle=0.0, kind="rocket", owner=0,
                        alive=True, weapon_id="salvo_rocket")
    q = SimpleNamespace(x=300.0, y=100.0, z=20.0, angle=0.0, kind="rocket", owner=0,
                        alive=True, weapon_id="guided_rocket")
    for _ in range(12):
        p.x += 10
        q.x += 10
        fx.track_projectiles([p, q])
        fx.update(1 / 30)
    near_p = [t for t in fx.particles if t.kind == "puff" and t.x < 250]
    near_q = [t for t in fx.particles if t.kind == "puff" and t.x >= 250]
    assert len(near_p) >= 8
    assert sum(t.size for t in near_p) > sum(t.size for t in near_q)


def test_repair_arcs_only_while_repairing(bank):
    def run(recent):
        world = make_world()
        rep = world.add_building(0, "raiders", "repair_station", 4, 4)
        px, py = rep.defn.pad_offset
        u = world.add_unit(0, "raiders", "heavy", rep.tx * TILE + px, rep.ty * TILE + py)
        u.hp = u.max_hp * 0.5
        rep.docked_id = u.id
        rep.last_fire = world.time - (0.05 if recent else 2.0)
        fx = Effects(seed=2, sprites=bank)
        wr = WorldRenderer(world, bank, StubTerrain(), fx)
        screen = pygame.Surface((640, 480))
        blue = 0
        for _ in range(6):
            wr.draw(screen, camera(), 0, set())
            box = pygame.Rect(rep.tx * TILE - 8, rep.ty * TILE - 30, rep.w * TILE + 16,
                              rep.h * TILE + 30)
            blue += _count(screen, box, lambda c: c.b > 200 and c.b > c.r + 40)
            world.time += 0.05
            rep.last_fire = world.time - (0.05 if recent else 2.0)
            fx.update(0.05)
        return blue, fx
    burning, fx = run(True)
    idle, fx_idle = run(False)
    assert burning > 20 and idle == 0
    assert any(p.kind == "spark" or p.color in ("weld", "spark") for p in fx.particles)


def test_com_station_spinner_turns_only_with_power(bank):
    world = make_world()
    com = world.add_building(0, "coalition", "com_station", 4, 4)
    spy = SpyBank(bank)
    wr = WorldRenderer(world, spy, StubTerrain(), None)
    screen = pygame.Surface((640, 480))
    wr.draw(screen, camera(), 0, set())
    assert any(n == "building_spinner" for n, _ in spy.calls)
    a0 = wr._spinner_angle(com)
    wr.anim_time += 1.0
    assert wr._spinner_angle(com) != pytest.approx(a0)
    com.powered = False
    a1 = wr._spinner_angle(com)
    wr.anim_time += 1.0
    assert wr._spinner_angle(com) == pytest.approx(a1)


def test_ability_marks_for_bombs_and_salvo(bank):
    world = make_world()
    heli = world.add_unit(0, "coalition", "heavy_heli", 150, 250, z=48)
    heli.bombs, heli.reload = 4, 0.0
    truck = world.add_unit(0, "raiders", "rocket_truck", 400, 300)
    truck.salvo_cooldown = 10.0
    reloading = world.add_unit(0, "raiders", "heavy_heli", 550, 250, z=48)
    reloading.bombs, reloading.reload = 0, 0.5
    screen = pygame.Surface((640, 480))
    wr = WorldRenderer(world, bank, StubTerrain(), None)
    wr.draw(screen, camera(), 0, {heli.id, truck.id, reloading.id})

    def near(col):
        return lambda c: abs(c.r - col[0]) < 8 and abs(c.g - col[1]) < 8 and abs(c.b - col[2]) < 8
    assert _count(screen, pygame.Rect(110, 200, 80, 80), near(_BOMB)) >= 4
    assert _count(screen, pygame.Rect(370, 280, 60, 50), near(_SALVO)) >= 3
    assert _count(screen, pygame.Rect(510, 200, 80, 80), near(_BOMB)) >= 3
    # nothing for enemy units
    truck.owner = 1
    screen2 = pygame.Surface((640, 480))
    wr.draw(screen2, camera(), 0, {truck.id})
    assert _count(screen2, pygame.Rect(370, 280, 60, 50), near(_SALVO)) == 0


# ---------------------------------------------------------------------------
# effects
# ---------------------------------------------------------------------------

def _fx(bank=None):
    fx = Effects(seed=5, sprites=bank)
    fx.pid_factions = {0: "coalition", 1: "raiders"}
    return fx


def test_new_events_make_effects():
    events = [
        {"type": "salvo", "pid": 0, "id": 1, "x": 100, "y": 100, "tx": 300, "ty": 100,
         "count": 8, "radius": 50},
        {"type": "bomb_drop", "pid": 0, "id": 2, "x": 100, "y": 100, "z": 48, "tx": 100,
         "ty": 100, "index": 0, "count": 6},
        {"type": "pickup", "pid": 0, "id": 2, "unit": 3, "role": "heavy", "x": 50, "y": 50},
        {"type": "unload", "pid": 0, "id": 2, "unit": 3, "role": "heavy", "x": 50, "y": 50},
        {"type": "repair_started", "pid": 0, "id": 3, "station": 4, "x": 80, "y": 80},
        {"type": "repair_finished", "pid": 0, "id": 3, "station": 4, "x": 80, "y": 80},
        {"type": "reloaded", "pid": 0, "id": 2, "ability": "bomb", "x": 10, "y": 10},
    ]
    for ev in events:
        fx = _fx()
        fx.handle(ev)
        assert fx.particles, ev["type"]
    # sound-only / unrelated events are ignored, malformed ones never raise
    fx = _fx()
    for ev in ({"type": "bomb_explode", "pid": 0, "x": 1, "y": 2, "radius": 40},
               {"type": "reloaded", "pid": 0, "id": 9, "ability": "salvo", "x": 1, "y": 1},
               {"type": "radar", "pid": 0, "online": True},
               {"type": "salvo", "x": 1}, {"type": "bomb_drop"}, {"type": "pickup", "x": None},
               {"type": "repair_started", "x": "a", "y": 1}):
        fx.handle(ev)


def test_bomb_and_he_impacts_are_big():
    def blast(wh):
        fx = _fx()
        fx.handle({"type": "impact", "x": 200, "y": 200, "z": 0, "warhead": wh})
        return fx
    bomb, he, cannon = blast("bomb"), blast("he"), blast("cannon")
    assert len(bomb.particles) > len(he.particles) > len(cannon.particles) // 2
    assert len(bomb.particles) > len(cannon.particles)
    assert bomb.decals and he.decals                    # scorch marks
    biggest = max(p.size for p in bomb.particles)
    assert biggest > max(p.size for p in cannon.particles)
    # a line of six bombs stays within the particle budget and draws
    fx = _fx()
    for i in range(6):
        fx.handle({"type": "impact", "x": 100 + i * 24, "y": 200, "z": 0, "warhead": "bomb"})
    assert len(fx.particles) <= Effects.MAX_PARTICLES
    surf = pygame.Surface((640, 480))
    surf.fill(BG)
    for _ in range(5):
        fx.update(1 / 30)
    fx.draw_decals(surf, 0, 0, surf.get_rect())
    fx.draw(surf, 0, 0, surf.get_rect())
    assert _changed(surf, pygame.Rect(90, 150, 150, 80)) > 2000


def test_new_weapon_shots():
    for weapon, n in (("tower_cannon", 1), ("tower_flak", 1), ("guided_rocket", 1),
                      ("salvo_rocket", 3)):
        fx = _fx()
        fx.handle({"type": "shot", "pid": 0, "id": 1, "weapon": weapon, "x": 100, "y": 100,
                   "tx": 200, "ty": 120, "tz": 0})
        assert len(fx.particles) >= n, weapon


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_downed_heavy_heli_and_its_cargo_leave_wrecks(bank, faction):
    pid = 0 if faction == "coalition" else 1
    spy = SpyBank(bank)
    fx = Effects(seed=4, sprites=spy)
    fx.pid_factions = {0: "coalition", 1: "raiders"}
    fx.handle({"type": "destroyed", "pid": pid, "id": 1, "kind": "unit", "role": "heavy_heli",
               "x": 200, "y": 200, "z": 48})
    fx.handle({"type": "destroyed", "pid": pid, "id": 2, "kind": "unit", "role": "heavy",
               "x": 200, "y": 200, "z": 28})
    fallers = [p for p in fx.particles if p.kind == "faller"]
    assert sorted(p.tag for p in fallers) == ["heavy", "heavy_heli"]
    assert all(p.size >= 3.0 for p in fallers)
    for _ in range(90):
        fx.update(1 / 30)
    assert not [p for p in fx.particles if p.kind == "faller"]
    wrecks = sorted(a[1] for n, a in spy.calls if n == "wreck")
    assert wrecks == ["heavy", "heavy_heli"]
    assert len(fx.decals) >= 2


# ---------------------------------------------------------------------------
# end to end with the real simulation
# ---------------------------------------------------------------------------

def _arena():
    from wasteland.world import World
    w = World(11, "small", fog_of_war=False, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def _T(t):
    return t * TILE + TILE / 2


def test_real_world_content_renders(bank):
    """Transport, bomb run, salvo and repair with the real World, drawn
    every few ticks with Effects consuming the events."""
    w = _arena()
    w.players[0].oil = w.players[1].oil = 5000
    w.spawn_building(0, "power_plant", 2, 2)
    w.spawn_building(0, "com_station", 2, 6)
    rep = w.spawn_building(0, "repair_station", 6, 2)
    w.spawn_building(0, "cannon_tower", 10, 2)
    w.spawn_building(0, "flak_tower", 11, 2)
    w.spawn_building(0, "heliport", 2, 10)
    damaged = w.spawn_unit(0, "buggy", _T(8), _T(9))
    damaged.hp = damaged.max_hp * 0.3
    for y in (1, 4, 7):
        w.spawn_building(0, "power_plant", 28, y)    # (no repair without power)
    w.cmd_repair([damaged.id], rep.id)
    lifter = w.spawn_unit(0, "heavy_heli", _T(4), _T(14))
    cargo = w.spawn_unit(0, "heavy", _T(8), _T(14))
    lifter.heli_mode = "transport"  # switching needs a heliport (10.1)
    assert w.cmd_pickup([lifter.id], cargo.id)
    bomber = w.spawn_unit(0, "heavy_heli", _T(4), _T(18))
    w.cmd_set_heli_mode([bomber.id], "bomber")
    target = w.spawn_building(1, "barracks", 14, 18)
    assert w.cmd_bomb([bomber.id], target.x, target.y, target.id)
    truck = spawn_screamer(w, 0, _T(4), _T(22))
    assert w.cmd_salvo([truck.id], _T(14), _T(22)) == 1

    fx = Effects(seed=1)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    cam = SimpleNamespace(x=0.0, y=0.0, view_rect=pygame.Rect(0, 0, 720, 800))
    screen = pygame.Surface((720, 800))
    seen = set()
    carried_frames = bombs_seen = arcs = 0
    t0 = time.perf_counter()
    frames = 0
    for i in range(int(14 / SIM_DT)):
        w.update(SIM_DT)
        for ev in w.drain_events():
            seen.add(ev["type"])
            fx.handle(ev)
        fx.update(SIM_DT)
        if i % 3 == 0:
            wr.draw(screen, cam, 0, {bomber.id, truck.id})
            frames += 1
            carried_frames += lifter.alive and getattr(lifter, "carried", None) is not None
            bombs_seen += any(p.kind == "bomb" for p in w.projectiles)
            arcs += rep.docked_id is not None and w.time - rep.last_fire <= wr.REPAIR_FLASH
    per_frame = (time.perf_counter() - t0) / frames
    assert {"pickup", "salvo", "bomb_drop", "repair_started"} <= seen
    assert carried_frames > 5 and bombs_seen > 0 and arcs > 0
    assert fx.decals                                     # scorch marks of the blasts
    # generous bound (sim + draw + effects); catches pathological per-frame costs
    assert per_frame < 0.25, per_frame
