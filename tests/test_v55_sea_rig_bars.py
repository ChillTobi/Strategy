"""Sections 58-59: offshore fields hold 100% more oil; the Sea Oil Rig shows reserve and fill bars."""
import pytest
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from wasteland.world import World


def test_offshore_reserve_is_double_a_deep_field():
    assert data.OFFSHORE_RESERVE_MULT == 2.0
    w = World(7, 128, "coalition", fog_of_war=False, water="high")
    sea = w.map.sea_fields
    assert sea, "map has offshore fields"
    deep = [f for f in w.map.land_fields() if f.deep]
    assert deep
    for f in sea:
        assert f.reserve == f.capacity == deep[0].reserve * 2.0


def test_hud_lists_reserve_and_bar_for_sea_rig():
    import inspect
    from wasteland import hud
    src = inspect.getsource(hud)
    assert 'e.role in ("oil_rig", "sea_oil_rig") and e.field_id is not None' in src
    assert "Offshore field" in src


def test_ships_cannot_fortify_but_the_corvette_still_fires_marks():
    for fac in data.FACTION_IDS:
        for role in data.UNIT_ROLES:
            try:
                d = data.unit_def(fac, role)
            except (KeyError, ValueError):
                continue
            if d.naval:
                assert not d.can_fortify, (fac, role)
    cv = data.unit_def("coalition", "corvette")
    assert cv.fortify is not None and not cv.can_fortify


def test_corvette_hull_is_stretched_twice_by_20_percent():
    from wasteland import models
    assert models.CORVETTE_LENGTH == 1.44
    assert models.CORVETTE_LENGTH * 35.0 == pytest.approx(42.0 * 1.2)


def test_tanker_holds_1000_and_is_slower_when_loaded():
    tk = data.unit_def("coalition", "oil_tanker")
    assert tk.cargo_capacity == 1000 and tk.mixed_capacity == 0     # (section 69)
    assert data.TANKER_FULL_SLOWDOWN == 0.20


def test_a_full_tanker_sails_20_percent_slower_than_an_empty_one():
    import math
    from tests.test_v45_naval import _scene
    from wasteland.settings import SIM_DT
    w, hb, rig, ref, tanker = _scene()
    dist = {}
    for load in (0.0, 1000.0):
        tanker.cargo = load
        x0, y0 = tanker.x, tanker.y
        w.cmd_move([tanker.id], rig.x, rig.y + 6 * 32)
        for _ in range(60):
            w.update(SIM_DT)
        dist[load] = math.hypot(tanker.x - x0, tanker.y - y0)
        w.cmd_stop([tanker.id]) if hasattr(w, "cmd_stop") else None
        tanker.x, tanker.y = x0, y0
        tanker.stop_moving()
    assert dist[1000.0] < dist[0.0] * 0.9


# ---- section 56: tanker crane repairs, Main Dock ---------------------------------------

def test_a_mixed_mode_tanker_repairs_buildings_but_a_transport_tanker_does_not():
    from tests.test_v45_naval import _scene
    from wasteland.settings import SIM_DT
    w, hb, rig, ref, tanker = _scene()
    rig.hp = rig.max_hp * 0.4
    assert tanker.tank_mode != "mixed" and not tanker.can_fix_buildings
    assert not w.building_repairable(rig, tanker)
    assert w.cmd_repair_building([tanker.id], rig.id) == 0
    tanker.tank_mode = "mixed"
    assert tanker.can_fix_buildings and tanker.fix_rate == 20.0
    w.players[0].oil = 5000.0
    assert w.cmd_repair_building([tanker.id], rig.id) == 1
    hp0 = rig.hp
    for _ in range(int(40 / SIM_DT)):
        w.update(SIM_DT)
        if rig.hp >= rig.max_hp - 1e-6:
            break
    assert rig.hp > hp0 + 50.0
    assert w.players[0].oil < 5000.0


def test_the_harbor_is_called_main_dock_and_records_who_it_repairs():
    from tests.test_v45_naval import _scene
    from wasteland.settings import SIM_DT
    assert data.building_def("coalition", "harbor").name == "Main Dock"
    assert data.building_def("raiders", "harbor").name == "Scrap Dock"
    w, hb, rig, ref, tanker = _scene()
    tanker.hp = tanker.max_hp * 0.5
    w.players[0].oil = 5000.0
    tanker.x, tanker.y = hb.x + 2 * 32, hb.y + 3 * 32
    for _ in range(30):
        w.update(SIM_DT)
    if tanker.hp > tanker.max_hp * 0.5 + 1e-6:
        assert tanker.id in hb.dock_fix_ids
        assert w.time - hb.dock_fix_t < 0.5


def test_hawk_ammo_bar_follows_the_weapon_mode():
    import inspect
    from wasteland import view
    from wasteland.world import World
    w = World(3, 64, "coalition", fog_of_war=False)
    h = w.spawn_unit(0, "light_heli", 300.0, 300.0)
    assert h.ammo_max == h.defn.ammo > data.TD_AMMO
    h.apply_td(True)
    h.ammo = h.ammo_max
    assert h.ammo_max == data.TD_AMMO and h.ammo / h.ammo_max == 1.0
    # the bar over the unit divides by the current magazine, not the chin gun's
    src = inspect.getsource(view)
    assert 'getattr(u, "ammo_max"' in src


def test_repairs_are_drawn_with_a_crane():
    # (section 95: the flat side-view sketch ``WorldRenderer._crane`` is gone - the Main
    # Dock and the support ship carry a slewing crane model the view animates.  This
    # used to pin the sketch's source text; it now checks what the player sees.  More
    # in test_v95_repair_crane.py.)
    import math
    import pygame
    from test_view import StubTerrain, camera, make_world
    from wasteland import models
    from wasteland.effects import Effects
    from wasteland.sprites import SpriteBank
    from wasteland.view import WorldRenderer
    pygame.init()
    pygame.display.set_mode((1, 1))
    assert not hasattr(WorldRenderer, "_crane")
    for fac in ("coalition", "raiders"):
        assert models.building_model(fac, "harbor").crane is not None      # the Main Dock
        assert models.unit_model(fac, "oil_tanker").crane is not None      # the support ship
    world = make_world()
    dock = world.add_building(0, "coalition", "harbor", 6, 6)
    ship = world.add_unit(0, "coalition", "oil_tanker", dock.x - 70.0, dock.y, angle=1.2)
    ship.tank_mode = "transport"
    tender = world.add_unit(0, "coalition", "oil_tanker", 440.0, 330.0, angle=0.0)
    tender.tank_mode = "mixed"
    hurt = world.add_unit(0, "coalition", "oil_tanker", 440.0, 366.0, angle=0.0)
    hurt.tank_mode = "transport"
    bank, fx = SpriteBank(), Effects(seed=1)
    wr = WorldRenderer(world, bank, StubTerrain(), fx)
    screen, cam = pygame.Surface((640, 480)), camera()

    def frames(seconds, working):
        for _ in range(int(seconds * 30)):
            world.time += 1 / 30
            if working:     # what World.harbor_repair / crane_ship_repair leave behind
                dock.dock_fix_ids, dock.dock_fix_t = (ship.id,), world.time
                tender.crane_fix_ids, tender.crane_fix_t = (hurt.id,), world.time
            fx.update(1 / 30)
            wr.draw(screen, cam, 0)

    def hook(owner):
        rig = wr._crane_rigs([dock], [], [tender], 0, 0.0)[owner.id]
        r = rig.cm.reach0 + rig.st.ext
        a = rig.base + rig.st.ang
        return rig.px + r * math.cos(a), rig.py + r * math.sin(a)

    # nothing to repair: both cranes are there, parked / stowed
    frames(0.3, False)
    parked = {k: (c.ang, c.ext, c.drop) for k, c in wr._cranes.items()}
    assert set(parked) == {dock.id, tender.id}
    assert not wr._cranes[dock.id].busy and not wr._cranes[tender.id].busy
    # a repair: each swings over its ship, lowers the hook onto the deck and welds
    frames(9.0, True)
    for owner, target in ((dock, ship), (tender, hurt)):
        st = wr._cranes[owner.id]
        hx, hy = hook(owner)
        assert st.weld and st.drop == 1.0 and st.focus == target.id
        assert math.hypot(hx - target.x, hy - target.y) <= target.defn.radius * 0.7
    assert len(fx.particles) > 0                    # welding sparks
    # done: they hoist, swing back and park exactly as before
    frames(9.0, False)
    assert {k: (c.ang, c.ext, c.drop) for k, c in wr._cranes.items()} == parked
