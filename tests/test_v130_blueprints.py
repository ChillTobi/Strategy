"""Blueprints, first come first served, and tanker bulldozers at oil rigs
(docs/ARCHITECTURE.md section 130)."""
import json

import pygame
import pytest

from test_v3_economy import T, arena, base, run, run_until
from wasteland import data
from wasteland.settings import TILE
from wasteland.world import World


def two(fog=False):
    w = arena()
    w.fog_of_war = fog
    base(w)
    w.spawn_building(1, "main_building", 40, 40)
    for p in w.players:
        p.oil = 5000
    a = w.spawn_unit(0, "bulldozer", T(14), T(16))
    b = w.spawn_unit(1, "bulldozer", T(38), T(30))
    return w, a, b


def site(w, pid):
    return next((e for e in w.buildings_of(pid) if not e.complete), None)


def test_a_blueprint_is_hidden_and_harmless_until_the_bulldozer_starts():
    w, a, _b = two()
    assert w.cmd_build(a.id, "power_plant", 26, 24)
    s = site(w, 0)
    x, y = s.x, s.y
    assert s.plan and "Blueprint" in s.status_text()
    assert w.is_visible_to(s, 0) and not w.is_visible_to(s, 1)
    assert w.entity_at(x, y, visible_to=0) is s and w.entity_at(x, y, visible_to=1) is None
    assert all(w.ground_passable(*t) for t in s.tiles())
    tank = w.spawn_unit(1, "heavy", x + 4 * TILE, y)
    assert not tank.can_attack(s) and w.find_target(tank) is not s
    hp = s.hp
    w.damage(s, 500, 1, tank.id)
    assert s.alive and s.hp == hp
    w.entities.pop(tank.id)
    assert run_until(w, lambda: not s.plan, 40)
    assert w.is_visible_to(s, 1) and not any(w.ground_passable(*t) for t in s.tiles())
    w.damage(s, 5, 1, None)
    assert s.hp < s.max_hp
    assert run_until(w, lambda: s.complete, 60)


def test_first_come_first_served():
    w, a, b = two()
    assert w.cmd_build(b.id, "power_plant", 26, 24)          # placed first, but far away
    assert w.can_place(0, "power_plant", 26, 24)             # (says nothing about the other plan)
    assert w.cmd_build(a.id, "light_tower", 26, 24)
    assert not w.can_place(0, "power_plant", 26, 24)         # own blueprints do count
    mine, other = site(w, 0), site(w, 1)
    w.drain_events()
    assert w.begin_construction(mine) == ""
    lost = [e for e in w.drain_events() if e["type"] == "plan_lost"]
    assert [(e["pid"], e["id"]) for e in lost] == [(1, other.id)]
    assert w.get(other.id) is None and w.players[1].oil == 5000 and mine.alive
    run(w, 0.5)
    assert b.order != "build"
    assert w.placement_problem(1, "power_plant", 26, 24)


def test_a_late_blueprint_is_paid_back():
    w, a, b = two()
    assert w.cmd_build(b.id, "power_plant", 26, 24)
    late = site(w, 1)
    w.spawn_building(0, "barracks", 25, 24)                  # (something real stands there)
    assert w.begin_construction(late) and w.get(late.id) is None
    assert w.players[1].oil == 5000


def test_one_oil_field_one_rig():
    w, a, b = two()
    f = next(f for f in w.map.oil_fields if f.rig_spots) if w.map.oil_fields else None
    if f is None:
        pytest.skip("no field in the arena")
    s = f.rig_spots[0]
    p, q = (w.spawn_building(i, "oil_rig", *s, complete=False) for i in (0, 1))
    assert w.field_rig(f.id) is None and w.field_rig(f.id, 1) is q
    assert w.begin_construction(q) == "" and w.get(p.id) is None and w.field_rig(f.id) is q


def test_a_fortified_unit_holds_up_the_start():
    w, a, b = two()
    assert w.cmd_build(b.id, "power_plant", 26, 24)
    s = site(w, 1)
    art = w.spawn_unit(0, "cannon_truck", s.x, s.y)
    b.order = "idle"
    w.cmd_fortify([art.id], True)
    run(w, 6)
    assert art.immobile
    w._rebuild_buckets()
    assert "fortified" in w.begin_construction(s) and s.alive and s.plan


def test_blueprints_do_not_keep_a_player_alive_and_are_saved():
    w, a, b = two()
    assert w.cmd_build(b.id, "power_plant", 26, 24)
    s = site(w, 1)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    s2 = w2.get(s.id)
    assert s2.plan and w2.building_grid == w.building_grid and not w2.is_visible_to(s2, 0)
    assert w2.layout_grid(1) == w.layout_grid(1) != w.building_grid
    for e in list(w.entities.values()):
        if e.owner == 1 and e is not s:
            w.kill(e)
    run(w, 1.5)
    assert w.players[1].defeated


def test_blueprint_picture():
    pygame.init()
    pygame.display.set_mode((64, 64))
    from wasteland.sprites import SpriteBank
    sp = SpriteBank()
    whole = sp.building("coalition", "barracks", "complete")
    s, anchor = sp.blueprint(whole)
    assert anchor == whole[1] and s.get_size() == whole[0].get_size()
    c = s.get_at((s.get_width() // 2, s.get_height() // 2))
    assert 60 < c.a < 200 and c.b > c.r


@pytest.mark.parametrize("fac", data.FACTION_IDS)
def test_towers_cost_300(fac):
    assert data.building_def(fac, "light_tower").cost == 300


def test_jeep_and_buggy_prices():
    assert data.unit_def("coalition", "patrol_jeep").cost == 350
    assert data.unit_def("raiders", "buggy").cost == 250


def test_selected_defences_show_their_range():
    pygame.init()
    screen = pygame.display.set_mode((800, 600))
    from wasteland.view import WorldRenderer
    w, _a, _b = two()
    view = WorldRenderer(w, None, None, None)
    t = w.spawn_building(0, "cannon_tower", 26, 24)
    f = w.spawn_building(0, "flak_tower", 29, 24)
    p = w.spawn_building(0, "power_plant", 32, 24)
    assert len(view.defence_ranges(t)) == 1 and not view.defence_ranges(p)
    r, col = view.defence_ranges(t)[0]
    assert r == t.weapon_range(t.weapons[0]) + TILE / 2 and col == view.DEFENCE_RINGS[0]
    assert view.DEFENCE_RINGS[1] in [c for _r, c in view.defence_ranges(f)] or len(view.defence_ranges(f)) == 1
    seen = []
    view._ring = lambda _s, c, r, *a, **k: seen.append(round(r))
    vr = screen.get_rect()
    ox, oy = 400 - t.x, 300 - t.y
    view._draw_defence_ranges(screen, [p.id], 0, ox, oy, vr)
    view._draw_defence_ranges(screen, [t.id], 1, ox, oy, vr)
    assert not seen
    view._draw_defence_ranges(screen, [t.id], 0, ox, oy, vr)
    assert round(r) in seen


def test_a_tanker_bulldozer_shuttles_between_rig_and_refinery():
    w, a, _b = two()
    w.players[0].oil = 0
    w.spawn_building(0, "refinery", 20, 20)
    f = next((f for f in w.map.oil_fields if f.rig_spots), None)
    if f is None:
        pytest.skip("no field in the arena")
    rig = w.spawn_building(0, "oil_rig", *f.rig_spots[0])
    rig.stored_oil = 400.0
    w.apply_tanker(a, True)
    assert w.smart_action([a.id], *(rig.x, rig.y)) == "harvest"
    w.cmd_smart([a.id], rig.x, rig.y)
    assert a.order == "harvest" and a.rig_id == rig.id
    top = [0.0]

    def twice():
        top[0] = max(top[0], a.cargo)
        return w.players[0].oil >= 199
    assert run_until(w, twice, 240) and top[0] == a.defn.cargo_capacity
