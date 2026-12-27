"""Bulldozer build queue (docs/ARCHITECTURE.md section 12) and the production
queue limit of 10.

Simulation: ``cmd_build(..., queue=True)`` / ``cmd_build_wall(..., queue=True)``
append to a constructing bulldozer's ``build_queue``, the sites are built in
order, invalid ones are skipped, stop / new orders clear the queue (sites
stay), an untouched foundation sells for its full price and the queue survives
save / load.  App: Ctrl + left-click queues while Ctrl is held (several in a
row, also after picking another type), releasing Ctrl ends placement, Ctrl +
drag queues a wall line, the order numbers / route are drawn and the sidebar
shows "Building X - Queue: n".
"""
import json

import pygame
import pytest

from test_content_ui import bank, click, hq_tile, key, own  # noqa: F401
from test_content_ui import run_until as app_run_until
from test_v3_economy import T, arena, base, collect, of, run, run_until
from test_v4_integration import make_app, select  # noqa: F401
from wasteland import data
from wasteland.entities import MAX_BUILD_TRIES
from wasteland.settings import TILE
from wasteland.world import World


def queued_world(n=3):
    """Arena with a main building, oil and a bulldozer that got ``n`` power
    plants: the first placed normally, the others queued."""
    w = arena()
    base(w)
    w.players[0].oil = 10000
    dz = w.spawn_unit(0, "bulldozer", T(14), T(16))
    spots = []
    for ty in (14, 18, 22):
        for tx in range(10, 34, 3):
            if len(spots) < n and w.can_place(0, "power_plant", tx, ty):
                spots.append((tx, ty))
                # placed at once so that the next spot is checked against it
                assert w.cmd_build(dz.id, "power_plant", tx, ty, queue=len(spots) > 1)
    assert len(spots) == n
    sites = [w.get(w.layout_grid(0)[ty * w.map.width + tx]) for tx, ty in spots]
    return w, dz, sites


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------

def test_queued_sites_are_paid_placed_and_built_in_order():
    w, dz, sites = queued_world(3)
    assert w.players[0].oil == 10000 - 3 * 300
    assert all(s is not None and not s.complete for s in sites)
    # only blueprints: they block nothing until a bulldozer begins (section 130)
    assert sites[2].plan and w.ground_passable(sites[2].tx, sites[2].ty)
    assert dz.order == "build" and dz.build_id == sites[0].id
    assert dz.build_queue == [sites[1].id, sites[2].id]
    assert w.build_plan(dz.id) == [s.id for s in sites]
    evs = w.drain_events()
    q = of(evs, "build_queued")
    assert [e["pos"] for e in q] == [2, 3] and q[0]["dozer"] == dz.id
    assert len(of(evs, "building_placed")) == 3
    done = []
    for _ in range(int(200 / 0.1)):
        evs = collect(w, 0.1)
        done += [e["id"] for e in of(evs, "building_complete")]
        if len(done) == 3:
            break
    assert done == [s.id for s in sites]
    run(w, 0.5)
    assert dz.order == "idle" and dz.build_queue == [] and w.build_plan(dz.id) == []


def test_queue_on_an_idle_bulldozer_starts_at_once():
    w = arena()
    base(w)
    w.players[0].oil = 2000
    dz = w.spawn_unit(0, "bulldozer", T(14), T(16))
    assert w.cmd_build(dz.id, "power_plant", 12, 14, queue=True)
    assert dz.order == "build" and dz.build_queue == []
    assert w.build_plan(dz.id) == [dz.build_id]
    assert not of(w.drain_events(), "build_queued")


def test_a_plain_placement_redirects_and_clears_the_queue():
    w, dz, sites = queued_world(3)
    assert w.cmd_build(dz.id, "power_plant", 24, 14)
    new = w.get(w.layout_grid(0)[14 * w.map.width + 24])
    assert dz.build_id == new.id and dz.build_queue == []
    assert all(s.alive and not s.complete for s in sites)    # the sites stay placed
    # resume by right-click (cmd_resume_build) still works
    w.cmd_resume_build([dz.id], sites[1].id)
    assert dz.build_id == sites[1].id


def test_stop_clears_the_queue_but_keeps_the_sites():
    w, dz, sites = queued_world(3)
    w.cmd_stop([dz.id])
    assert dz.order == "idle" and dz.build_queue == [] and dz.build_id is None
    assert all(s.id in w.entities for s in sites)


def test_destroyed_or_sold_queued_sites_are_skipped():
    w, dz, sites = queued_world(4)
    p = w.players[0]
    # an untouched foundation refunds its full price, a started one 80 %
    oil = p.oil
    assert w.sell_value(sites[1].id) == 300
    assert w.cmd_sell(sites[1].id) == 300 and p.oil == oil + 300
    w.kill(sites[2])
    w.update(0.05)
    assert sites[2].id not in w.entities
    assert run_until(w, lambda: sites[0].complete, 60)
    assert run_until(w, lambda: sites[3].complete, 60)
    assert dz.build_queue == []
    assert sites[1].id not in w.entities
    # a started site keeps the 80 % rule
    assert w.cmd_build(dz.id, "power_plant", 12, 18)
    site = w.get(w.layout_grid(0)[18 * w.map.width + 12])
    assert run_until(w, lambda: site.build_progress > 0.05, 30)
    assert w.sell_value(site.id) == int(round(300 * data.SELL_RATIO))


def test_an_unreachable_site_is_skipped_for_the_next_queued_one():
    w, dz, sites = queued_world(3)
    run(w, 0.1)
    # pretend every approach to the current site failed
    dz.stop_moving()
    dz.x, dz.y = T(30), T(30)
    dz.tries = MAX_BUILD_TRIES
    w.update(0.05)
    evs = w.drain_events()
    assert any(e.get("reason") == "Construction site unreachable" for e in of(evs, "cannot_build"))
    assert dz.order == "build"
    run(w, 0.1)
    assert dz.build_id == sites[1].id and dz.build_queue == [sites[2].id]
    assert sites[0].alive and not sites[0].complete       # it stays as a foundation


def test_dead_bulldozer_leaves_its_sites_for_another_one():
    w, dz, sites = queued_world(3)
    w.damage(dz, 10 ** 6)
    w.update(0.05)
    assert dz.id not in w.entities
    assert all(s.alive for s in sites)
    d2 = w.spawn_unit(0, "bulldozer", T(14), T(16))
    w.cmd_resume_build([d2.id], sites[2].id)
    assert run_until(w, lambda: sites[2].complete, 60)


def test_wall_line_is_appended_to_a_busy_bulldozers_queue():
    w, dz, sites = queued_world(2)
    cells = World.wall_line(10, 20, 14, 20)
    w.drain_events()
    assert w.cmd_build_wall([dz.id], cells, queue=True) == 5
    ev = of(w.drain_events(), "wall_placed")
    assert ev and ev[0]["queued"]
    assert dz.build_id == sites[0].id
    assert dz.build_queue[0] == sites[1].id and len(dz.build_queue) == 6
    walls = [w.get(i) for i in ev[0]["ids"]]
    assert run_until(w, lambda: all(b.complete for b in walls + sites), 200)
    # without queue the wall replaces the job (as before)
    w2, d2, s2 = queued_world(2)
    assert w2.cmd_build_wall([d2.id], cells) == 5
    assert d2.build_id not in {s.id for s in s2} and len(d2.build_queue) == 4


def test_the_build_queue_survives_save_and_load():
    w, dz, sites = queued_world(3)
    run(w, 1.0)
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    d2 = w2.get(dz.id)
    assert d2.build_id == sites[0].id and d2.build_queue == [sites[1].id, sites[2].id]
    assert w2.build_plan(d2.id) == [s.id for s in sites]
    assert run_until(w2, lambda: all(w2.get(s.id).complete for s in sites), 200)
    # an old save without the field: empty queue
    d = w.to_dict()
    for e in d["entities"]:
        e.pop("build_queue", None)
    w3 = World.from_dict(json.loads(json.dumps(d)))
    assert w3.get(dz.id).build_queue == []


def test_production_queue_holds_ten():
    assert data.MAX_QUEUE == 10
    w = arena()
    hq = base(w)[0]
    w.players[0].oil = 100000
    n = sum(1 for _ in range(15) if w.cmd_train(hq.id, "bulldozer"))
    assert n == 10 and len(hq.queue) == 10


# ---------------------------------------------------------------------------
# App: Ctrl + click / drag
# ---------------------------------------------------------------------------

def _build_button(g, role):
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    return next(b for b in g.hud.buttons if b.kind == "build" and b.role == role)


def _post(t, **k):
    pygame.event.post(pygame.event.Event(t, **k))


def _ctrl_click(app, pos):
    app.keys_down.add(pygame.K_LCTRL)
    _post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
    _post(pygame.MOUSEBUTTONDOWN, pos=pos, button=1, mod=pygame.KMOD_CTRL)
    _post(pygame.MOUSEBUTTONUP, pos=pos, button=1, mod=pygame.KMOD_CTRL)
    app.step(1 / 60)


def _spot(w, role, near):
    for r in range(0, 20):
        for ty in range(near[1] - r, near[1] + r + 1):
            for tx in range(near[0] - r, near[0] + r + 1):
                if w.can_place(0, role, tx, ty):
                    return tx, ty
    raise AssertionError("no spot")


def _screen(g, role, tx, ty):
    fw, fh = data.building_def(g.world.players[0].faction, role).footprint
    return g.camera.world_to_screen((tx + fw / 2) * TILE, (ty + fh / 2) * TILE)


def _setup(app):
    g = app.top
    w = g.world
    w.players[0].oil = 20000
    dz = own(w, "bulldozer")[0]
    select(app, [dz])
    hx, hy = hq_tile(w)
    sx = 1 if hx < w.map.width / 2 else -1
    sy = 1 if hy < w.map.height / 2 else -1
    g.camera.center_on((hx + sx * 5) * TILE, (hy + sy * 4) * TILE)
    app.step(1 / 60)
    return g, w, dz, (hx, hy, sx, sy)


def test_ctrl_click_queues_three_buildings_through_the_app(make_app):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, (hx, hy, sx, sy) = _setup(app)
    app.keys_down.add(pygame.K_LCTRL)
    try:
        click(app, _build_button(g, "power_plant").rect.center)
        assert g.input.placement_role == "power_plant"
        placed = []
        for role, off in (("power_plant", (3, 6)), ("power_plant", (9, 7)), ("barracks", (13, 2))):
            if g.input.placement_role != role:
                # Ctrl still held: picking another type keeps queueing
                click(app, _build_button(g, role).rect.center)
            tx, ty = _spot(w, role, (hx + sx * off[0], hy + sy * off[1]))
            _ctrl_click(app, _screen(g, role, tx, ty))
            placed.append(w.layout_grid(0)[ty * w.map.width + tx])
            assert g.input.placement_role == role         # still placing
        assert w.build_plan(dz.id) == placed
        assert dz.build_queue == placed[1:]
        # order numbers and the route are drawn for the selected bulldozer
        routes = g.input.build_queue_routes()
        assert [(u.id, [b.id for b in s]) for u, s in routes] == [(dz.id, placed)]
        drawn = []
        real = g.input._draw_build_queue

        def spy(surf):
            drawn.append(True)
            real(surf)
        g.input._draw_build_queue = spy
        app.step(1 / 60)
        g.input._draw_build_queue = real
        assert drawn
        assert g.hud.build_status(dz) == (data.building_def("coalition", "power_plant").name, 2)
        g.process_world_events()
        msgs = [it[0] for it in g.hud.notifications.items]
        assert any(m.endswith("added to the build queue (#3)") for m in msgs)
    finally:
        app.keys_down.discard(pygame.K_LCTRL)
    app.step(1 / 60)
    assert g.input.placement_role is None            # Ctrl released: placement ends
    assert w.build_plan(dz.id) == placed
    sites = [w.get(i) for i in placed]
    assert app_run_until(app, lambda: all(s.complete for s in sites), 240, step=1.0)


def test_plain_click_still_replaces_the_job(make_app):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, (hx, hy, sx, sy) = _setup(app)
    app.keys_down.add(pygame.K_LCTRL)
    click(app, _build_button(g, "power_plant").rect.center)
    a = _spot(w, "power_plant", (hx + sx * 3, hy + sy * 6))
    _ctrl_click(app, _screen(g, "power_plant", *a))
    b = _spot(w, "power_plant", (hx + sx * 9, hy + sy * 7))
    _ctrl_click(app, _screen(g, "power_plant", *b))
    app.keys_down.discard(pygame.K_LCTRL)
    app.step(1 / 60)
    assert len(w.build_plan(dz.id)) == 2
    click(app, _build_button(g, "light_tower").rect.center)
    c = _spot(w, "light_tower", (hx - sx * 4, hy + sy * 5))
    click(app, _screen(g, "light_tower", *c))
    assert g.input.placement_role is None            # no Ctrl: one placement
    site = w.get(w.layout_grid(0)[c[1] * w.map.width + c[0]])
    assert dz.build_id == site.id and dz.build_queue == []
    # the earlier sites stay as foundations (resume by right-click)
    first = w.get(w.layout_grid(0)[a[1] * w.map.width + a[0]])
    assert first is not None and not first.complete


def test_ctrl_drag_appends_a_wall_line(make_app):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, (hx, hy, sx, sy) = _setup(app)
    a = _spot(w, "power_plant", (hx + sx * 3, hy + sy * 6))
    assert w.cmd_build(dz.id, "power_plant", *a)
    click(app, _build_button(g, "concrete_wall").rect.center)
    assert g.input.wall_mode()
    cells = next(c for k in range(8, 14) for x0 in range(hx - 6, hx + 4)
                 for c in [[(x, hy + sy * k) for x in range(x0, x0 + 4)]]
                 if all(w.can_place(0, "concrete_wall", x, yy) for x, yy in c))
    p0 = _screen(g, "concrete_wall", *cells[0])
    p1 = _screen(g, "concrete_wall", *cells[-1])
    app.keys_down.add(pygame.K_LCTRL)
    _post(pygame.MOUSEMOTION, pos=p0, rel=(0, 0), buttons=(0, 0, 0))
    _post(pygame.MOUSEBUTTONDOWN, pos=p0, button=1, mod=pygame.KMOD_CTRL)
    _post(pygame.MOUSEMOTION, pos=p1, rel=(0, 0), buttons=(1, 0, 0))
    _post(pygame.MOUSEBUTTONUP, pos=p1, button=1, mod=pygame.KMOD_CTRL)
    app.step(1 / 60)
    assert g.input.wall_mode()                       # still placing while Ctrl is held
    plan = w.build_plan(dz.id)
    assert len(plan) == 1 + len(cells)
    assert w.get(plan[0]).role == "power_plant"
    assert all(w.get(i).role == "concrete_wall" for i in plan[1:])
    app.keys_down.discard(pygame.K_LCTRL)
    app.step(1 / 60)
    assert g.input.placement_role is None


def test_ctrl_number_keys_still_store_groups(make_app):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, _ = _setup(app)
    key(app, pygame.K_3, mod=pygame.KMOD_CTRL)
    assert g.input.groups.get(3) == [dz.id]


def test_queue_survives_a_quicksave(make_app):  # noqa: F811
    from test_v4_integration import quicksave_load
    app = make_app("coalition")
    g, w, dz, (hx, hy, sx, sy) = _setup(app)
    a = _spot(w, "power_plant", (hx + sx * 3, hy + sy * 6))
    assert w.cmd_build(dz.id, "power_plant", *a)
    b = _spot(w, "power_plant", (hx + sx * 9, hy + sy * 7))
    assert w.cmd_build(dz.id, "power_plant", *b, queue=True)
    plan = w.build_plan(dz.id)
    g2 = quicksave_load(app)
    assert g2.world.build_plan(dz.id) == plan


def test_build_tooltip_mentions_the_queue(make_app, monkeypatch):  # noqa: F811
    app = make_app("coalition")
    g, w, dz, _ = _setup(app)
    from wasteland import hud as hud_mod
    seen = []
    monkeypatch.setattr(hud_mod, "draw_tooltip",
                        lambda surf, pos, lines, *a, **k: seen.extend(t for t, _c in lines))
    for role, hint in (("power_plant", "Ctrl+click: add to build queue"),
                       ("concrete_wall", "Ctrl+drag: add to build queue")):
        g.hud.hover_button = _build_button(g, role)
        g.hud.draw_tooltip(app.screen)
        assert hint in seen
