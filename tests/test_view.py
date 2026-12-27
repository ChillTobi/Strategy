"""Tests for WorldRenderer (wasteland.view) and Effects (wasteland.effects).

The simulation modules are developed in parallel, so the renderer is tested
against a small duck-typed fake world and a stub terrain renderer.
"""
import math
from types import SimpleNamespace

import pygame
import pytest

from wasteland import data
from wasteland.effects import Effects
from wasteland.settings import TILE
from wasteland.sprites import SpriteBank
from wasteland.view import WorldRenderer

SIDEBAR = (9, 99, 199)


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


@pytest.fixture(scope="module")
def bank():
    return SpriteBank()


# ---------------------------------------------------------------------------
# fake world
# ---------------------------------------------------------------------------

class FakeUnit:
    kind = "unit"

    def __init__(self, eid, owner, faction, role, x, y, angle=0.0, z=0.0):
        self.id, self.owner, self.faction, self.role = eid, owner, faction, role
        self.defn = data.unit_def(faction, role)
        self.x, self.y, self.z = x, y, z
        self.angle = self.turret_angle = angle
        self.max_hp = self.hp = self.defn.hp
        self.alive = True
        self.moving = False
        self.anim = 0.0
        self.cargo = 0.0
        self.order, self.harvest_state, self.target_id, self.last_fire = "idle", "", None, -9.0

    @property
    def selected_radius(self):
        return self.defn.radius


class FakeBuilding:
    kind = "building"
    plan = False
    weapons = ()

    def __init__(self, eid, owner, faction, role, tx, ty, complete=True, progress=1.0):
        self.id, self.owner, self.faction, self.role = eid, owner, faction, role
        self.defn = data.building_def(faction, role)
        self.w, self.h = self.defn.footprint
        self.tx, self.ty = tx, ty
        self.x, self.y, self.z = (tx + self.w / 2) * TILE, (ty + self.h / 2) * TILE, 0.0
        self.angle, self.turret_angle = 0.0, 1.0
        self.max_hp = self.hp = self.defn.hp
        self.alive = True
        self.complete, self.build_progress = complete, progress
        self.queue, self.rally, self.powered, self.stored_oil = [], None, True, 0.0
        self.target_id, self.last_fire = None, -9.0

    @property
    def selected_radius(self):
        return max(self.w, self.h) * TILE / 2


class StubTerrain:
    def __init__(self):
        self.calls = []

    def draw(self, surf, cam_x, cam_y, view_rect):
        self.calls.append("draw")
        surf.fill((168, 148, 108), view_rect)

    def draw_ruins(self, surf, cam_x, cam_y, view_rect):
        self.calls.append("ruins")

    def draw_fog(self, surf, cam_x, cam_y, view_rect, player):
        self.calls.append("fog")


def make_world(visible_fn=None, w=40, h=30):
    players = [SimpleNamespace(id=i, faction=f, visible=bytearray([1]) * (w * h),
                               explored=bytearray([1]) * (w * h))
               for i, f in enumerate(("coalition", "raiders"))]
    world = SimpleNamespace(entities={}, projectiles=[], players=players,
                            map=SimpleNamespace(width=w, height=h), time=0.0)
    if visible_fn is not None:
        world.is_visible_to = visible_fn
    nid = iter(range(1, 10_000))

    def add(e):
        world.entities[e.id] = e
        return e

    world.add_unit = lambda *a, **k: add(FakeUnit(next(nid), *a, **k))
    world.add_building = lambda *a, **k: add(FakeBuilding(next(nid), *a, **k))
    return world


def populate(world):
    """Several units and buildings of each faction, a heli, a site, projectiles."""
    ents = {}
    ents["hq"] = world.add_building(0, "coalition", "main_building", 2, 2)
    ents["pp"] = world.add_building(0, "coalition", "power_plant", 6, 2)
    ents["site"] = world.add_building(0, "coalition", "vehicle_factory", 2, 6, complete=False,
                                      progress=0.6)
    ents["rax"] = world.add_building(0, "coalition", "barracks", 6, 6)
    ents["rax"].rally = (12 * TILE, 12 * TILE)
    ents["rax"].hp = ents["rax"].max_hp * 0.3
    ents["rtower"] = world.add_building(1, "raiders", "light_tower", 16, 4)
    ents["rref"] = world.add_building(1, "raiders", "refinery", 18, 6)
    for i, role in enumerate(("buggy", "cannon_truck", "aa_jeep", "heavy", "harvester",
                              "soldier", "medic")):
        u = world.add_unit(0, "coalition", role, (3 + i * 1.5) * TILE, 11 * TILE, angle=0.3 * i)
        u.moving = i % 2 == 0
        ents["c_" + role] = u
    ents["c_harvester"].cargo = 250
    for i, role in enumerate(("buggy", "heavy", "rocket_soldier", "bulldozer")):
        u = world.add_unit(1, "raiders", role, (14 + i * 1.6) * TILE, 13 * TILE, angle=math.pi)
        u.hp = u.max_hp * 0.4
        ents["r_" + role] = u
    ents["heli"] = world.add_unit(0, "coalition", "light_heli", 10 * TILE, 5 * TILE, z=48)
    ents["rheli"] = world.add_unit(1, "raiders", "light_heli", 15 * TILE, 9 * TILE, z=48)
    world.projectiles = [
        SimpleNamespace(x=9 * TILE, y=12 * TILE, z=6, angle=0.0, kind=k, owner=0, alive=True)
        for k in ("rocket", "shell", "flak", "bullet")]
    return ents


def camera(w=640, h=480):
    return SimpleNamespace(x=0.0, y=0.0, view_rect=pygame.Rect(0, 0, w, h))


def _changed(surf, rect, bg=(168, 148, 108)):
    sub = surf.subsurface(rect)
    n = 0
    for y in range(0, rect.h, 2):
        for x in range(0, rect.w, 2):
            if tuple(sub.get_at((x, y)))[:3] != bg:
                n += 1
    return n


# ---------------------------------------------------------------------------
# WorldRenderer
# ---------------------------------------------------------------------------

def test_full_scene_draws_and_respects_clip(bank):
    world = make_world()
    ents = populate(world)
    terrain = StubTerrain()
    fx = Effects(seed=1)
    wr = WorldRenderer(world, bank, terrain, fx)
    assert fx.sprites is bank and fx.world is world and fx.pid_factions[1] == "raiders"
    screen = pygame.Surface((900, 480))
    screen.fill(SIDEBAR)
    cam = camera()
    sel = {ents["c_buggy"].id, ents["heli"].id, ents["rax"].id, ents["r_heavy"].id}
    placement = {"faction": "coalition", "role": "refinery", "tx": 12, "ty": 1, "valid": False}
    for _ in range(3):
        wr.draw(screen, cam, 0, sel, hover_id=ents["rtower"].id, placement=placement,
                drag_rect=pygame.Rect(100, 300, 80, 40))
        fx.update(1 / 30)
    assert terrain.calls[:3] == ["draw", "ruins", "fog"]
    # the sidebar area outside the view rect is untouched
    for y in range(0, 480, 16):
        assert tuple(screen.get_at((700, y)))[:3] == SIDEBAR
    # buildings and units produce visible pixels
    assert _changed(screen, pygame.Rect(64, 40, 96, 96)) > 200       # main building
    assert _changed(screen, pygame.Rect(80, 330, 260, 40)) > 100     # coalition units
    # placement ghost tinted red where the refinery would go
    c = screen.get_at((12 * TILE + 3, 1 * TILE + 60))
    assert c.r > c.g
    # ambient emitters + moving-vehicle dust created particles
    assert fx.particles


def test_enemies_hidden_when_not_visible(bank):
    def run(visible):
        world = make_world(visible_fn=lambda e, pid: visible or e.owner == pid)
        ents = populate(world)
        screen = pygame.Surface((640, 480))
        WorldRenderer(world, bank, StubTerrain(), None).draw(screen, camera(), 0, set())
        r = ents["r_heavy"]
        return _changed(screen, pygame.Rect(int(r.x) - 16, int(r.y) - 20, 32, 32))

    assert run(True) > 20
    assert run(False) == 0


def test_visibility_fallback_uses_player_visible_tiles(bank):
    world = make_world()
    ents = populate(world)
    vis = world.players[0].visible
    r = ents["r_heavy"]
    vis[int(r.y // TILE) * world.map.width + int(r.x // TILE)] = 0
    wr = WorldRenderer(world, bank, StubTerrain(), None)
    assert not wr._visible(r, 0)
    assert wr._visible(ents["r_buggy"], 0)
    assert wr._visible(ents["c_buggy"], 0)


def test_culling_skips_offscreen_entities(bank):
    world = make_world(w=400, h=400)
    far = world.add_unit(1, "raiders", "heavy", 380 * TILE, 380 * TILE)
    calls = []

    class SpyBank:
        def __getattr__(self, name):
            fn = getattr(bank, name)

            def wrapped(*a, **k):
                calls.append((name, a[1] if len(a) > 1 else None))
                return fn(*a, **k)
            return wrapped

    wr = WorldRenderer(world, SpyBank(), StubTerrain(), None)
    wr.draw(pygame.Surface((640, 480)), camera(), 0, set())
    assert not calls
    near = world.add_unit(0, "coalition", "buggy", 100, 100)
    wr.draw(pygame.Surface((640, 480)), camera(), 0, {near.id})
    assert ("unit_body", "buggy") in calls
    assert far.alive


def test_air_units_drawn_above_ground_with_shadow(bank):
    world = make_world()
    heli = world.add_unit(0, "coalition", "light_heli", 200, 300, z=48)
    screen = pygame.Surface((640, 480))
    WorldRenderer(world, bank, StubTerrain(), None).draw(screen, camera(), 0, set())
    # body is drawn at altitude (above y - z*0.75), the shadow on the ground south-east
    assert _changed(screen, pygame.Rect(185, 300 - 48 * 0.75 - 14, 30, 22)) > 20
    assert _changed(screen, pygame.Rect(200 + 20, 300 + 26, 30, 30)) > 10
    assert heli.alive


def _dark_bbox(surf, top, bg=(168, 148, 108)):
    box = None
    for y in range(top, surf.get_height()):
        for x in range(surf.get_width()):
            c = tuple(surf.get_at((x, y)))[:3]
            if sum(c) < sum(bg) - 30:
                r = pygame.Rect(x, y, 1, 1)
                box = r if box is None else box.union(r)
    return box


def test_air_shadow_stays_close_to_the_aircraft(bank):
    """UI-9: the heli shadow must read as *its* shadow: clearly visible (rotor
    disc included) and near the aircraft, not ~75 px away."""
    from wasteland import view
    z = 48
    gx, gy = WorldRenderer.air_shadow_offset(z)
    full = (z * view._SHADOW_DX, z * view._SHADOW_DY)
    assert 0 < gx < 0.5 * full[0] and 0 < gy < 0.5 * full[1]     # same direction, shorter
    world = make_world()
    world.add_unit(0, "coalition", "light_heli", 200, 300, z=z)
    screen = pygame.Surface((640, 480))
    WorldRenderer(world, bank, StubTerrain(), None).draw(screen, camera(), 0, set())
    sprite_y = 300 - z * 0.75
    box = _dark_bbox(screen, 300 - 4)            # below the ground point: only the shadow
    assert box is not None and box.w > 30 and box.h > 20     # fuselage + rotor disc
    cx, cy = box.center
    assert abs(cx - 200) < 25
    assert cy - sprite_y < 65                    # was ~85 px with the full light offset
    # nothing where the full-length shadow used to fall
    assert _changed(screen, pygame.Rect(222, 346, 22, 14)) == 0


def test_construction_site_and_damaged_states(bank):
    world = make_world()
    site = world.add_building(0, "raiders", "barracks", 3, 3, complete=False, progress=0.1)
    hq = world.add_building(0, "raiders", "main_building", 8, 3)
    hq.hp = hq.max_hp * 0.2
    wr = WorldRenderer(world, bank, StubTerrain(), Effects(seed=2))
    assert wr._bstate(site) == "construct"
    assert wr._bstate(hq) == "damaged"
    hq.hp = hq.max_hp
    assert wr._bstate(hq) == "complete"
    screen = pygame.Surface((640, 480))
    wr.draw(screen, camera(), 0, {site.id})
    # construction progress bar (yellow) along the bottom of the footprint
    y = 3 * TILE + 2 * TILE - 7
    row = [screen.get_at((x, y)) for x in range(3 * TILE + 10, 3 * TILE + 50)]
    assert any(c.r > 200 and c.g > 150 and c.b < 120 for c in row)


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------

def test_effects_handle_all_events_and_stay_bounded(bank):
    fx = Effects(seed=5, sprites=bank)
    fx.pid_factions = {0: "coalition", 1: "raiders"}
    events = [
        {"type": "shot", "x": 100, "y": 100, "tx": 200, "ty": 120, "weapon": w, "owner": 0, "z": 0}
        for w in data.WEAPONS]
    events += [{"type": "impact", "x": 150, "y": 150, "warhead": wh, "splash": 10}
               for wh in data.DAMAGE_TABLE]
    events += [{"type": "explosion", "x": 120, "y": 160, "size": s, "air": s == "small"}
               for s in ("small", "medium", "large")]
    events += [
        {"type": "destroyed", "pid": 1, "id": 7, "kind": "unit", "role": "heavy", "x": 300,
         "y": 200, "by": 0},
        {"type": "destroyed", "pid": 0, "id": 8, "kind": "unit", "role": "light_heli",
         "x": 250, "y": 120, "by": 1},
        {"type": "destroyed", "pid": 0, "id": 9, "kind": "unit", "role": "soldier", "x": 90,
         "y": 90, "by": 1},
        {"type": "destroyed", "pid": 1, "id": 10, "kind": "building", "role": "refinery",
         "x": 400, "y": 300, "by": 0},
        {"type": "unit_ready", "pid": 0, "id": 3, "role": "buggy"},
        {"type": "shot"},                                  # malformed: ignored
    ]
    for ev in events:
        fx.handle(ev)
    assert fx.particles and fx.decals and fx.fires
    wrecks = [d for d in fx.decals if d[5] is not None]
    assert wrecks, "a destroyed vehicle leaves a burning wreck"
    for _ in range(60):
        for ev in events[:12]:
            fx.handle(ev)
        fx.update(1 / 30)
        assert len(fx.particles) <= Effects.MAX_PARTICLES
    assert len(fx.decals) <= Effects.MAX_DECALS
    screen = pygame.Surface((640, 480))
    screen.fill((168, 148, 108))
    vr = pygame.Rect(0, 0, 600, 480)
    fx.draw_decals(screen, 0, 0, vr)
    fx.draw(screen, 0, 0, vr)
    assert _changed(screen, pygame.Rect(0, 0, 600, 480)) > 100
    for y in range(0, 480, 20):
        assert tuple(screen.get_at((620, y)))[:3] == (168, 148, 108)
    # run long enough for the heli wreck to fall, fires to burn out and wrecks to expire
    for _ in range(int((Effects.WRECK_TIME + 15) * 30)):
        fx.update(1 / 30)
    assert not fx.fires
    assert all(d[5] is None for d in fx.decals)       # only permanent scorch marks remain
    fx.clear()
    assert not fx.particles and not fx.decals


def test_effects_projectile_tracking_flak_burst_and_rocket_trail():
    fx = Effects(seed=1)
    rocket = SimpleNamespace(x=0.0, y=0.0, z=8.0, angle=0.0, kind="rocket", alive=True)
    flak = SimpleNamespace(x=50.0, y=50.0, z=40.0, angle=0.0, kind="flak", alive=True)
    fx.track_projectiles([rocket, flak])
    for i in range(10):
        rocket.x += 6
        flak.x += 3
        fx.track_projectiles([rocket, flak])
    trail = [p for p in fx.particles if p.kind == "puff"]
    assert len(trail) >= 8
    n = len(fx.particles)
    fx.track_projectiles([rocket])       # flak vanished in the air -> air burst
    assert len(fx.particles) > n
    assert any(p.kind == "glow" and p.z > 30 for p in fx.particles)


def test_effects_tracer_reaches_air_target():
    fx = Effects(seed=1)
    heli = SimpleNamespace(x=300.0, y=100.0, z=48.0)
    fx.world = SimpleNamespace(entities={1: heli})
    fx.handle({"type": "shot", "x": 100, "y": 100, "tx": 300, "ty": 100,
               "weapon": "aa_cannon", "owner": 0, "z": 0})
    fx.handle({"type": "shot", "x": 100, "y": 100, "tx": 300, "ty": 100,
               "weapon": "hq_machine_cannon", "owner": 0, "z": 0})
    tracers = [p for p in fx.particles if p.kind == "tracer"]
    assert tracers and all(p.vz > 0 for p in tracers)
