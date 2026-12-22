"""Regression tests for the fourth review round of the artillery & transport
update: Ctrl + build hotkeys while queueing, "busy" research options, the
faction name of the heliport in reasons, the compact production panel, the
force-attack cursor of fortified artillery, the dead zone under the mark
rings, force attacks on unreachable points, burning an own rig on purpose,
the sale value of a missile launcher, "Base under attack" for a building
killed in one hit, the Raiders AI's bulldozer rams / plating and the loading
screen tips.
"""
import dataclasses
import math

import pygame
import pytest

from test_content_ui import bank, click, fast_forward, key, own  # noqa: F401
from test_v4_factions import arena as faction_arena, free_rig, keep_alive
from test_v5_queue import _build_button, _setup
from test_v7_front import abil, make_app, select  # noqa: F401
from test_world import T, arena
from wasteland import data
from wasteland.ai import AIController
from wasteland.hud import BUTTON_KEYS, _lock_word
from wasteland.mapgen import WATER
from wasteland.settings import SIM_DT, TILE
from wasteland.world import (FORTIFIED_REASON, FORTIFY_FIRST_REASON, MARK_RANGE_REASON,
                             MIN_RANGE_REASON)


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


def collect(w, seconds):
    evs = []
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)
        evs += w.drain_events()
    return evs


def of(evs, etype):
    return [e for e in evs if e["type"] == etype]


def keep(w):
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)


def fortified_artillery(w, x, y):
    a = w.spawn_unit(0, "cannon_truck", x, y)
    w.cmd_fortify([a.id], True)
    run(w, data.unit_def("coalition", "cannon_truck").fortify.deploy_time + 0.2)
    assert a.fortified
    return a


# ---------------------------------------------------------------------------
# ECO-5: Ctrl + a build hotkey picks / switches the building while queueing
# ---------------------------------------------------------------------------

def _ctrl_key(app, k):
    app.keys_down.add(pygame.K_LCTRL)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=k, mod=pygame.KMOD_LCTRL,
                                         unicode="", scancode=0))
    pygame.event.post(pygame.event.Event(pygame.KEYUP, key=k, mod=pygame.KMOD_LCTRL,
                                         unicode="", scancode=0))
    app.step(1 / 60)


def test_ctrl_build_hotkeys_choose_and_switch_the_building(make_app):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, _ = _setup(app)
    plant = _build_button(g, "power_plant")
    bar = _build_button(g, "barracks")
    try:
        _ctrl_key(app, BUTTON_KEYS[plant.index])
        assert g.input.placement_role == "power_plant"
        _ctrl_key(app, BUTTON_KEYS[plant.index])           # same key: keeps placing
        assert g.input.placement_role == "power_plant"
        _ctrl_key(app, BUTTON_KEYS[bar.index])
        assert g.input.placement_role == "barracks"
        # control groups stay on Ctrl + digits
        _ctrl_key(app, pygame.K_4)
        assert g.input.groups.get(4) == [dz.id]
    finally:
        app.keys_down.discard(pygame.K_LCTRL)


def test_alt_build_hotkeys_stay_blocked(make_app):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, _ = _setup(app)
    plant = _build_button(g, "power_plant")
    key(app, BUTTON_KEYS[plant.index], mod=pygame.KMOD_LALT)
    assert g.input.placement_role is None


# ---------------------------------------------------------------------------
# ECO-6: options waiting for the running research are "busy", not "locked"
# ---------------------------------------------------------------------------

def _science(w):
    w.spawn_building(0, "main_building", 4, 4)
    w.spawn_building(0, "power_plant", 4, 9)
    w.spawn_building(0, "power_plant", 7, 9)
    w.spawn_building(0, "vehicle_factory", 10, 4)
    sc = w.spawn_building(0, "science_center", 16, 4)
    w.update(SIM_DT)
    w.players[0].oil = 20000
    return sc


def test_research_waiting_for_the_running_one_is_busy():
    w = arena()
    sc = _science(w)
    assert w.cmd_research(sc.id, "cannon_150mm")
    states = {o["id"]: (o["state"], o["reason"]) for o in w.research_state(sc.id)["options"]}
    assert states["cannon_150mm"][0] == "active"
    state, reason = states["drill_improvement"]
    assert state == "busy" and reason.startswith("Busy researching")
    assert w.can_research(sc.id, "drill_improvement", ignore_busy=True) == (True, "")
    # a missing prerequisite stays "locked" (the medic training needs a science
    # center but is researched in the barracks)
    w2 = arena()
    bar = w2.spawn_building(0, "barracks", 10, 10)
    w2.update(SIM_DT)
    opt = w2.research_state(bar.id)["options"][0]
    assert opt["state"] == "locked" and "Requires" in opt["reason"]


def _tooltip(g, b, monkeypatch):
    from wasteland import hud as hud_mod
    seen = []
    monkeypatch.setattr(hud_mod, "draw_tooltip",
                        lambda surf, pos, lines, *a, **k: seen.extend(t for t, _c in lines))
    g.hud.hover_button = b
    g.hud.draw_tooltip(g.app.screen)
    g.hud.hover_button = None
    return seen


def test_busy_research_button_reads_busy(make_app, monkeypatch):  # noqa: F811
    app = make_app("coalition")
    g = app.top
    w = g.world
    hx, hy = int(own(w, "main_building")[0].tx), int(own(w, "main_building")[0].ty)
    sc = w.spawn_building(0, "science_center", hx + 6, hy)
    for k in range(3):
        w.spawn_building(0, "power_plant", hx - 6, hy + 3 * k)
    w.update(SIM_DT)
    select(app, [sc])
    res = [b for b in g.hud.buttons if b.kind == "research"]
    click(app, res[0].rect.center)
    g.hud._refresh_buttons()
    assert res[0].state == "active"
    assert res[1].state == "busy" and not res[1].enabled and _lock_word(res[1]) == "BUSY"
    lines = _tooltip(g, res[1], monkeypatch)
    assert "Wait until the current research finishes" in lines
    assert any(t.startswith("Busy researching") for t in lines)
    app.draw()


# ---------------------------------------------------------------------------
# ECO-7: the Raiders read their own heliport name in reasons
# ---------------------------------------------------------------------------

def test_mode_switch_reason_uses_the_faction_heliport_name():
    w = faction_arena(faction="raiders")
    keep_alive(w)
    atlas = w.spawn_unit(0, "heavy_heli", T(20), T(20))
    pad = data.building_def("raiders", "heliport").name
    assert pad == "Rotor Pad"
    new = "transport" if atlas.heli_mode == "bomber" else "bomber"
    ok, reason = w.can_set_heli_mode(atlas.id, new)
    assert not ok and reason == f"Land on a {pad} to switch mode"
    st = w.ability_state(atlas.id)["heli"]
    assert "Heliport" not in st.get("switch_reason", "")


def test_scanner_reason_names_the_heliport(make_app):  # noqa: F811
    app = make_app("coalition")             # (the Raiders have neither scanner nor heliport)
    g = app.top
    w = g.world
    hawk = w.spawn_unit(0, "light_heli", T(20), T(20))
    w.complete_research(0, "recon_drop")
    hawk.scanners = 0
    select(app, [hawk])
    b = abil(g, "scanner")
    assert b is not None and not b.enabled
    assert "Heliport" in b.reason


# ---------------------------------------------------------------------------
# ECO-8: compact production panel - the counts sit clear of the names
# ---------------------------------------------------------------------------

def test_compact_production_counts_do_not_cover_the_names(make_app):  # noqa: F811
    app = make_app("raiders")
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    for k in range(3):
        w.spawn_building(0, "power_plant", mb.tx - 6, mb.ty + 3 + 3 * k)
    fac = w.spawn_building(0, "vehicle_factory", mb.tx + 6, mb.ty + 3)
    # (v8, section 14: the Raiders lost their artillery - seven buttons as
    # before, the legacy truck just cannot be trained)
    fac.defn = dataclasses.replace(fac.defn, produces=fac.defn.produces + ("cannon_truck",))
    w.update(SIM_DT)
    roles = [r for r in fac.defn.produces if w.can_produce(0, r)[0]]
    i = 0
    while len(fac.queue) < data.MAX_QUEUE and i < 60:
        w.cmd_train(fac.id, roles[i % len(roles)])
        i += 1
    select(app, [fac])
    app.draw()
    trains = [b for b in g.hud.buttons if b.kind == "train"]
    assert g.hud._produce_compact and trains and all(b.rect.h < 48 for b in trains)
    # the count is drawn beside the cost badge, above the name strip: the
    # strip looks the same with and without the counts
    with_counts = app.screen.copy()
    for b in trains:
        b.count = 0
    g.hud._refresh_buttons = lambda: None              # keep the zeroed counts
    g.hud._draw_context(app.screen)
    for b in trains:
        strip = pygame.Rect(b.rect.x, b.rect.bottom - 16, b.rect.w, 16)
        assert all(with_counts.get_at((x, y)) == app.screen.get_at((x, y))
                   for x in range(strip.x, strip.right) for y in range(strip.y, strip.bottom))


# ---------------------------------------------------------------------------
# COMBAT-4: the ATTACK cursor of fortified artillery only promises what it does
# ---------------------------------------------------------------------------

def test_attack_cursor_is_invalid_for_artillery_outside_the_rings():
    w = arena()
    keep(w)
    sn = w.spawn_unit(0, "sniper", T(40), T(20))
    a = fortified_artillery(w, T(10), T(20))
    assert w.cmd_mark(sn.id, T(40), T(25))
    w.drain_events()
    assert w.artillery_can_fire_at_mark(a.id)[0] is False
    assert w.attack_action([a.id], T(40), T(25)) == ""
    assert w.cmd_attack_at([a.id], T(40), T(25)) == ""
    refusals = [e["reason"] for e in w.drain_events() if e["type"] == "cannot_move"]
    assert refusals == [MARK_RANGE_REASON] and a.order != "bombard"


def test_attack_cursor_is_invalid_for_deploying_artillery_on_a_mark():
    w = arena()
    keep(w)
    sn = w.spawn_unit(0, "sniper", T(30), T(10))
    a = w.spawn_unit(0, "cannon_truck", T(30), T(30))
    assert w.cmd_mark(sn.id, T(30), T(16))
    w.cmd_fortify([a.id], True)
    w.update(SIM_DT)
    assert a.immobile and not a.fortified
    assert w.attack_action([a.id], T(30), T(16)) == ""
    w.drain_events()
    w.cmd_attack_at([a.id], T(30), T(16))
    assert [e["reason"] for e in w.drain_events() if e["type"] == "cannot_move"] == \
        [FORTIFY_FIRST_REASON]


def test_attack_cursor_respects_the_fortified_dead_zone_and_reach():
    w = arena()
    keep(w)
    a = fortified_artillery(w, T(30), T(30))
    near = w.spawn_unit(1, "buggy", T(32), T(30))
    near.order = "guard"
    assert w.attack_action([a.id], near.x, near.y) == ""
    assert w.attack_action([a.id], T(31), T(31)) == ""               # ground in the dead zone
    w.drain_events()
    w.cmd_attack_at([a.id], near.x, near.y)
    assert [e["reason"] for e in w.drain_events() if e["type"] == "cannot_move"] == \
        [MIN_RANGE_REASON]
    far = a.ground_range() + 3 * TILE
    assert w.attack_action([a.id], a.x + far, a.y) == ""
    w.cmd_attack_at([a.id], a.x + far, a.y)
    assert [e["reason"] for e in w.drain_events() if e["type"] == "cannot_move"] == \
        [FORTIFIED_REASON]
    # between the dead zone and the range: attack / fire at the ground
    mid = (a.ground_min_range() + a.ground_range()) / 2
    assert w.attack_action([a.id], a.x + mid, a.y) == "attack_ground"
    foe = w.spawn_unit(1, "buggy", a.x, a.y + mid)
    foe.order = "guard"
    assert w.attack_action([a.id], foe.x, foe.y) == "attack"
    # a mobile unit in the group can still close in on the near target
    b = w.spawn_unit(0, "buggy", T(20), T(20))
    assert w.attack_action([a.id, b.id], near.x, near.y) == "attack"


# ---------------------------------------------------------------------------
# COMBAT-5: no shell lands in the artillery's own dead zone
# ---------------------------------------------------------------------------

def test_artillery_inside_the_inner_ring_cannot_fire_at_the_mark():
    w = arena()
    keep(w)
    sn = w.spawn_unit(0, "sniper", T(30), T(20))
    a = fortified_artillery(w, T(30) - 4.1 * TILE, T(30))
    assert w.cmd_mark(sn.id, T(30), T(30))
    m = w.mark_of(sn.id)
    rings = w.mark_rings(m)
    assert rings["inner"] > a.ground_min_range() + m["radius"]
    assert w.artillery_can_fire_at_mark(a.id) == (False, MARK_RANGE_REASON)


def test_bombardment_from_the_inner_ring_never_hits_the_dead_zone():
    w = arena()
    keep(w)
    sn = w.spawn_unit(0, "sniper", T(30), T(20))
    assert w.cmd_mark(sn.id, T(30), T(30))
    m = w.mark_of(sn.id)
    inner = w.mark_rings(m)["inner"]
    a = fortified_artillery(w, m["x"] - inner - 2.0, m["y"])
    assert w.artillery_can_fire_at_mark(a.id)[0]
    assert w.cmd_fire_at_mark([a.id]) == 1
    imp = of(collect(w, 60), "impact")
    assert len(imp) >= 10
    minr = a.ground_min_range()
    assert min(math.hypot(e["x"] - a.x, e["y"] - a.y) for e in imp) >= minr - 1.0


def test_scattered_shell_is_pushed_out_of_the_dead_zone():
    w = arena()
    keep(w)
    a = fortified_artillery(w, T(30), T(30))
    wpn = a.weapons[0]
    mark = {"id": 99, "pid": 0, "x": a.x + 2 * TILE, "y": a.y, "radius": 3.0 * TILE}
    for _ in range(40):
        w.fire_at_point(a, wpn, mark["x"], mark["y"], mark=mark)
    for p in w.projectiles:
        assert math.hypot(p.tx - a.x, p.ty - a.y) >= a.ground_min_range() - 1e-6


# ---------------------------------------------------------------------------
# COMBAT-6: a force attack on an unreachable point gives up with a notice
# ---------------------------------------------------------------------------

def _lake(w, x0, x1, y0, y1):
    m = w.map
    for ty in range(y0, y1):
        for tx in range(x0, x1):
            m.tiles[ty * m.width + tx] = WATER
    w.refresh_terrain()
    w.update(SIM_DT)


def test_force_attack_in_the_middle_of_a_wide_lake_gives_up():
    w = arena()
    keep(w)
    _lake(w, 20, 40, 15, 35)
    s = w.spawn_unit(0, "soldier", T(10), T(25))
    hv = w.spawn_unit(0, "heavy", T(10), T(22))
    assert w.cmd_attack_at([s.id, hv.id], T(30), T(25)) == "attack_ground"
    evs = collect(w, 20)
    assert s.order != "attack_ground" and hv.order != "attack_ground"
    reasons = {e.get("reason") for e in of(evs, "cannot_move")}
    assert "Target out of reach" in reasons
    assert not of(evs, "shot")


def test_force_attack_near_the_shore_closes_in_and_fires():
    w = arena()
    keep(w)
    _lake(w, 20, 40, 15, 35)
    s = w.spawn_unit(0, "soldier", T(10), T(25))
    assert w.cmd_attack_at([s.id], T(22), T(25)) == "attack_ground"
    evs = collect(w, 30)
    assert s.order == "attack_ground" and of(evs, "shot")
    assert math.hypot(T(22) - s.x, T(25) - s.y) <= s.ground_range() + 1.0


def test_fire_spot_prefers_the_near_side_within_range():
    w = arena()
    keep(w)
    _lake(w, 20, 40, 15, 35)
    s = w.spawn_unit(0, "soldier", T(10), T(25))
    rng = s.ground_range()
    spot = w.fire_spot(s, T(22), T(25), rng)
    assert spot is not None and spot[0] < T(20)
    assert math.hypot(spot[0] - T(22), spot[1] - T(25)) <= rng
    assert w.fire_spot(s, T(30), T(25), rng) is None


# ---------------------------------------------------------------------------
# FACT-3: a force attack sets an own oil rig on fire
# ---------------------------------------------------------------------------

def test_force_attack_on_an_own_rig_ignites_it():
    w = faction_arena(faction="raiders")
    keep_alive(w)
    rig = free_rig(w, 0)
    ft = w.spawn_unit(0, "flamethrower", rig.x + 3 * TILE, rig.y)
    assert w.cmd_attack([ft.id], rig.id, force=True) == 1
    evs = collect(w, 6)
    assert rig.burning and of(evs, "rig_burning")


def test_auto_fire_never_ignites_an_own_rig():
    w = faction_arena(faction="raiders")
    keep_alive(w)
    rig = free_rig(w, 0)
    ft = w.spawn_unit(0, "flamethrower", rig.x + 3 * TILE, rig.y)
    foe = w.spawn_unit(1, "soldier", rig.x, rig.y + 2.5 * TILE)
    foe.order = "guard"
    run(w, 6)
    assert not rig.burning and ft.alive


# ---------------------------------------------------------------------------
# FACT-4: the launcher's SELL shows / reports the refunded missile too
# ---------------------------------------------------------------------------

def test_selling_a_launcher_reports_the_refunded_missile():
    w = faction_arena(faction="coalition")
    keep_alive(w)
    launcher = w.spawn_building(0, "missile_launcher", 20, 20)
    w.update(SIM_DT)
    w.players[0].oil = 4000
    assert w.cmd_buy_missile(launcher.id)
    paid = launcher.missile_paid
    st = w.ability_state(launcher.id)["sell"]
    assert st["refund"] == int(round(paid)) and st["value"] == w.sell_value(launcher.id)
    oil = w.players[0].oil
    w.drain_events()
    assert w.cmd_sell(launcher.id) == st["value"]
    assert w.players[0].oil - oil == pytest.approx(st["value"] + st["refund"])
    sold = of(w.drain_events(), "sold")
    assert sold[0]["amount"] == st["value"] + st["refund"] and sold[0]["refund"] == st["refund"]


def test_sell_button_shows_the_total(make_app):  # noqa: F811
    app = make_app("coalition")
    g = app.top
    w = g.world
    mb = own(w, "main_building")[0]
    launcher = w.spawn_building(0, "missile_launcher", mb.tx + 6, mb.ty)
    w.update(SIM_DT)
    assert w.cmd_buy_missile(launcher.id)
    select(app, [launcher])
    b = abil(g, "sell")
    st = w.ability_state(launcher.id)["sell"]
    assert b.status == f"+{st['value'] + st['refund']} OIL"


# ---------------------------------------------------------------------------
# FACT-5: a building killed in one hit is still "Base under attack!"
# ---------------------------------------------------------------------------

def test_under_attack_event_names_the_kind():
    w = arena()
    keep(w)
    pad = w.spawn_building(1, "heliport", 30, 30)
    w.drain_events()
    w.damage(pad, 5000, 0)
    w.update(SIM_DT)
    ua = of(w.drain_events(), "under_attack")
    assert ua and ua[0]["kind"] == "building" and w.get(pad.id) is None


def test_hud_reports_base_under_attack_for_a_destroyed_building(make_app):  # noqa: F811
    app = make_app("coalition")
    g = app.top
    h = g.hud
    # the building is gone already (killed by the same hit)
    h.handle_world_event({"type": "under_attack", "pid": 0, "id": 987654, "x": 10.0,
                          "y": 10.0, "kind": "building"})
    assert "Base under attack!" in h.notifications.texts()


# ---------------------------------------------------------------------------
# QA-5: the Raiders AI rams more and plates its bulldozers
# ---------------------------------------------------------------------------

def _raiders_ai(w, difficulty="hard"):
    w.players[1].faction = "raiders"
    return AIController(w, 1, difficulty)


def test_ai_scores_plating_once_it_rams_or_meets_walls():
    w = arena()
    keep(w)
    ai = _raiders_ai(w)
    for k in range(2):
        w.spawn_unit(1, "bulldozer", T(50 + k), T(50))
    assert "heavy_armor" not in ai._wanted_upgrades()
    ai.walls_seen = 4
    assert "heavy_armor" in ai._wanted_upgrades()
    ai.walls_seen = 0
    ai.rams = 1
    assert "heavy_armor" in ai._wanted_upgrades()
    # the Coalition never researches it
    w2 = arena()
    keep(w2)
    assert w2.players[0].faction == "coalition"
    ai2 = AIController(w2, 0, "hard")
    ai2.rams = 3
    ai2.walls_seen = 9
    assert "heavy_armor" not in ai2._wanted_upgrades()


def test_ai_counts_visible_enemy_walls():
    w = arena()
    keep(w)
    ai = _raiders_ai(w)
    w.spawn_building(1, "main_building", 50, 50)
    for k in range(4):
        w.spawn_building(0, data.WALL_ROLE, 44 + k, 46)
    w.update(SIM_DT)
    ai._think_intel()
    assert ai.walls_seen >= 4


def test_spare_ai_bulldozer_rams_an_enemy_building_next_to_its_rig():
    w = faction_arena(faction="coalition")        # player 1 plays the Raiders
    keep_alive(w)
    ai = AIController(w, 1, "hard")
    hq = w.spawn_building(1, "main_building", 50, 8)
    rig = free_rig(w, 1)
    w.update(SIM_DT)
    # an undefended enemy power plant close to the AI's rig, far from its base
    target = None
    for dy in range(-6, 7):
        for dx in range(-8, 9):
            tx, ty = rig.tx + dx, rig.ty + dy
            if abs(dx) > 3 and w.can_place(0, "power_plant", tx, ty):
                target = w.spawn_building(0, "power_plant", tx, ty)
                break
        if target is not None:
            break
    assert target is not None
    if math.hypot(target.x - hq.x, target.y - hq.y) <= 16 * TILE:
        pytest.skip("the test map puts the rig next to the base")
    dozers = [w.spawn_unit(1, "bulldozer", hq.x + k * TILE, hq.y + 3 * TILE) for k in range(2)]
    w.update(SIM_DT)
    ai._think_intel()
    assert ai._ram_building(dozers[0])
    assert dozers[0].order == "ram" and dozers[0].target_id == target.id and ai.rams == 1


# ---------------------------------------------------------------------------
# QA-6: loading-screen tips describe the current rules
# ---------------------------------------------------------------------------

def test_loading_tips_describe_force_attack_and_fire_at_mark():
    from wasteland.menus import TIPS
    text = " ".join(TIPS)
    assert "attack-move" not in text and "cannon trucks" not in text.lower()
    assert any("force-attack" in t for t in TIPS)
    assert any("FIRE AT MARK (T)" in t and "Artillery" in t for t in TIPS)
