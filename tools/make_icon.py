"""Draws the game's icon into ``wasteland/assets/icon/``.

Run it after changing the artwork::

    python tools/make_icon.py

``icon.ico`` is the Windows program icon, ``icon.png`` the window / taskbar
icon.  Every size is drawn on its own, so the small ones can leave out detail
that would only turn into noise.
"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame                                   # noqa: E402

from install import ico_bytes                   # noqa: E402

OUT = os.path.join(ROOT, "wasteland", "assets", "icon")
SIZES = (256, 128, 64, 48, 32, 24, 16)
SS = 8                                          # supersampling

OUTLINE = (24, 15, 11)
DARK = (38, 29, 22)
HULL = (66, 54, 38)
LIGHT = (108, 88, 54)
RIM = (255, 190, 92)


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def draw(size):
    """The icon at ``size`` x ``size`` pixels."""
    n = size * SS
    small = size <= 32
    s = pygame.Surface((n, n), pygame.SRCALPHA)

    def px(x, y):                               # design grid: 0..100
        return (x * n / 100.0, y * n / 100.0)

    def poly(color, pts, width=0):
        pygame.draw.polygon(s, color, [px(*p) for p in pts],
                            int(width * n / 100.0))

    def rect(color, x, y, w, h, r=0):
        pygame.draw.rect(s, color, pygame.Rect(px(x, y), px(w, h)),
                         border_radius=int(r * n / 100.0))

    def circle(color, x, y, r):
        pygame.draw.circle(s, color, px(x, y), r * n / 100.0)

    def line(color, a, b, w):
        pygame.draw.line(s, color, px(*a), px(*b), max(1, int(w * n / 100.0)))

    # sunset sky
    stops = ((0.0, (74, 22, 18)), (0.38, (168, 58, 26)),
             (0.62, (232, 122, 32)), (1.0, (252, 188, 66)))
    for y in range(n):
        t = min(1.0, y / (n * 0.74))
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                s.fill(_mix(c0, c1, (t - t0) / (t1 - t0)), (0, y, n, 1))
                break
    sun = (62, 42, 31) if small else (56, 50, 27)
    circle((255, 214, 110), sun[0], sun[1], sun[2])
    circle((255, 236, 160), sun[0], sun[1], sun[2] - 6)

    if not small:                               # ruined city on the horizon
        city = (132, 52, 28)
        for x, y, w, broken in ((5, 46, 10, 5), (16, 56, 8, 0), (25, 50, 7, 4),
                                (76, 52, 8, 0), (85, 41, 11, 7)):
            poly(city, [(x, 75), (x, y), (x + w * 0.45, y),
                        (x + w * 0.6, y + broken), (x + w, y + broken), (x + w, 75)])

    # sand
    poly((150, 82, 36), [(0, 74), (22, 70), (48, 75), (74, 70), (100, 73),
                         (100, 100), (0, 100)])
    poly((92, 48, 26), [(0, 87), (30, 82), (62, 90), (100, 83), (100, 100), (0, 100)])

    # the tank, facing right; the small sizes get a bigger, plainer one
    def tank(grow, dx):
        def t(pts):
            return [(50 + (x - 50) * grow + dx, 62 + (y - 62) * grow) for x, y in pts]

        def both(color, pts):
            poly(OUTLINE, t(pts), 4.2 * grow)
            for p in t(pts):
                circle(OUTLINE, p[0], p[1], 2.0 * grow)
            poly(color, t(pts))

        # barrel and muzzle brake
        if small:       # thicker and higher: it has to show against the sun
            both(DARK, [(56, 41), (82, 32), (85, 41), (60, 51)])
            both(DARK, [(79, 26), (90, 23), (94, 39), (83, 43)])
        else:
            both(HULL, [(56, 46), (86, 40.5), (87, 46.5), (57, 52)])
            both(DARK, [(83, 38), (92, 36.5), (93.5, 48), (84.5, 49.5)])
        # turret and hatch
        both(LIGHT, [(27, 55), (32, 42), (38, 39), (56, 39), (66, 49), (65, 56)])
        both(HULL, [(36, 40), (38, 34), (48, 34), (50, 40)])
        # hull
        both(HULL, [(10, 62), (19, 54), (76, 54), (92, 63), (88, 69), (13, 69)])
        # track
        both(DARK, [(13, 68), (87, 68), (93, 73), (86, 85), (79, 88), (21, 88),
                    (14, 85), (7, 73)])
        wheels = (22, 41, 60, 79) if small else (21, 35.5, 50, 64.5, 79)
        for x in wheels:
            (cx, cy), = t([(x, 78)])
            circle(LIGHT, cx, cy, (7.4 if small else 6.3) * grow)
            circle(DARK, cx, cy, (3.0 if small else 2.6) * grow)
        # rim light from the sun
        for a, b in (((33, 42), (39, 40)), ((39, 40), (56, 40)), ((56, 40), (65, 49)),
                     ((20, 55), (75, 55)), ((76, 55), (90, 63))) + (
                         () if small else (((58, 46), (83, 41.5)),)):
            a, b = t([a, b])
            line(RIM, a, b, 1.7 * grow)
        if not small:
            a, b = t([(31, 45), (22, 16)])
            line(OUTLINE, a, b, 1.3)
            circle((214, 60, 36), b[0], b[1], 1.8)
            for x in (22, 36, 50):              # skirt plates
                both_pts = t([(x, 59), (x + 11, 59), (x + 11, 65.5), (x, 65.5)])
                poly(DARK, both_pts, 0.9)
            (cx, cy), = t([(79, 62)])
            circle((255, 232, 170), cx, cy, 2.4)

    tank(1.0 if small else 0.94, -0.5 if small else -0.5)

    # rounded corners and a dark frame
    mask = pygame.Surface((n, n), pygame.SRCALPHA)
    pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, n, n), border_radius=int(n * 0.19))
    s.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    frame = max(SS, int(n * (0.045 if not small else 0.065)))
    pygame.draw.rect(s, OUTLINE, (0, 0, n, n), frame, border_radius=int(n * 0.19))
    if not small:
        pygame.draw.rect(s, (188, 92, 44), (frame, frame, n - 2 * frame, n - 2 * frame),
                         max(SS, int(n * 0.012)), border_radius=int(n * 0.145))
    return pygame.transform.smoothscale(s, (size, size))


def main():
    os.makedirs(OUT, exist_ok=True)
    images = []
    with tempfile.TemporaryDirectory(prefix="wasteland_icon_") as tmp:
        for size in SIZES:
            path = os.path.join(tmp, "icon{}.png".format(size))
            pygame.image.save(draw(size), path)
            with open(path, "rb") as fh:
                images.append((size, fh.read()))
    with open(os.path.join(OUT, "icon.ico"), "wb") as fh:
        fh.write(ico_bytes(images))
    with open(os.path.join(OUT, "icon.png"), "wb") as fh:
        fh.write(images[0][1])


if __name__ == "__main__":
    main()
