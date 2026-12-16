"""Production queue length (``data.MAX_QUEUE`` = 10) played through the real
App: two Shift-clicks on a barracks button fill the queue (``QUEUE_BATCH`` = 5
each), the button then refuses with "Queue is full", the strip under the
buttons draws all ten slots inside the panel, and a right-click refunds.
"""
import pygame

from test_content_ui import bank, click, hq_tile, own, place  # noqa: F401
from test_v4_integration import make_app, select  # noqa: F401
from wasteland import data


def _train_button(g, role):
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    return next(b for b in g.hud.buttons if b.kind == "train" and b.role == role)


def test_queue_constants():
    assert data.MAX_QUEUE == 10
    assert 1 < data.QUEUE_BATCH <= data.MAX_QUEUE


def test_shift_clicks_fill_a_queue_of_ten(make_app):  # noqa: F811
    app = make_app("coalition")
    g = app.top
    w = g.world
    bar = place(w, "barracks", hq_tile(w))
    w.players[0].oil = 20000
    select(app, [bar])
    btn = _train_button(g, "soldier")
    cost = data.unit_def("coalition", "soldier").cost
    app.keys_down.add(pygame.K_LSHIFT)
    try:
        click(app, btn.rect.center)
        assert len(bar.queue) == data.QUEUE_BATCH
        click(app, _train_button(g, "soldier").rect.center)
        assert len(bar.queue) == data.MAX_QUEUE == 10
    finally:
        app.keys_down.discard(pygame.K_LSHIFT)
    assert w.players[0].oil == 20000 - 10 * cost
    btn = _train_button(g, "soldier")
    assert not btn.enabled and btn.reason == "Queue is full"
    click(app, btn.rect.center)
    assert len(bar.queue) == 10
    assert not w.cmd_train(bar.id, "soldier")
    # every slot of the strip lies inside the context panel
    drawn = []
    real = g.hud._draw_queue

    def spy(surf, bld):
        rects = []
        orig = pygame.draw.rect

        def rec(s, col, rect, *a, **k):
            rects.append(pygame.Rect(rect))
            return orig(s, col, rect, *a, **k)
        pygame.draw.rect = rec
        try:
            real(surf, bld)
        finally:
            pygame.draw.rect = orig
        drawn.extend(rects)
    g.hud._draw_queue = spy
    app.step(1 / 60)
    g.hud._draw_queue = real
    assert drawn and all(g.hud.ctx_rect.contains(r) for r in drawn)
    # right-click cancels the last soldier with a full refund
    click(app, _train_button(g, "soldier").rect.center, button=3)
    assert len(bar.queue) == 9
    assert w.players[0].oil == 20000 - 9 * cost
