"""Every research button has its own, smoothly drawn picture."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from wasteland import data, hud, upgrade_icons


def _px(img):
    return pygame.image.tobytes(img, "RGBA")


def test_every_upgrade_has_its_own_glyph():
    glyphs = [upgrade_icons.GLYPHS[u] for u in data.UPGRADE_IDS]
    assert len(set(glyphs)) == len(glyphs)
    assert all(g in upgrade_icons._GLYPH_FN for g in glyphs)


def test_cannon_and_advanced_shells_look_different():
    a = hud.upgrade_icon("cannon_150mm", "coalition", (66, 44))
    b = hud.upgrade_icon("advanced_shells", "coalition", (66, 44))
    c = hud.upgrade_icon("uranium_ammo", "coalition", (66, 44))
    assert _px(a) != _px(b) and _px(b) != _px(c) and _px(a) != _px(c)


def test_icons_render_at_every_hud_size_and_differ():
    seen = set()
    for uid in data.UPGRADE_IDS:
        for faction in data.FACTIONS:
            for size in ((66, 44), (30, 30), (14, 14), (80, 52)):
                assert hud.upgrade_icon(uid, faction, size).get_size() == size
        seen.add(_px(hud.upgrade_icon(uid, "coalition", (66, 44))))
    assert len(seen) == len(data.UPGRADE_IDS)


def test_symbol_is_drawn_and_edges_are_smooth():
    img = hud.upgrade_icon("sea_mines", "raiders", (66, 44))
    plain = upgrade_icons.render("no_such_upgrade", "raiders", (66, 44))
    assert _px(img) != _px(plain)
    # smoothing: plenty of in-between colours, not just a handful of flat ones
    cols = {tuple(img.get_at((x, y))) for x in range(66) for y in range(44)}
    assert len(cols) > 150
