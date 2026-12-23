"""Section 94: the slewing repair cranes - the Main Dock's tower crane and the support
ship's telescopic deck crane are model parts (rendered per heading like a turret) the
view animates: slew with easing, run out, lower the hook, weld, hoist, park.  View
state only: nothing of it is in the simulation."""
import json
import math
import os
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from test_view import StubTerrain, camera, make_world
from wasteland import models, view
from wasteland.effects import Effects
from wasteland.settings import HEIGHT_SCALE, SIM_DT, TILE
from wasteland.sprites import SpriteBank
from wasteland.view import WorldRenderer

DT = 1 / 30


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


@pytest.fixture(scope="module")
def bank():
    return SpriteBank()


def _renderer(bank, world):
    fx = Effects(seed=1)
    wr = WorldRenderer(world, bank, StubTerrain(), fx)
    return wr, fx, pygame.Surface((640, 480)), camera()


def _run(wr, fx, screen, cam, world, seconds, keep=None):
    """Play ``seconds`` of game: the world clock, the effects clock and a frame per
    step; ``keep(world)`` refreshes what the simulation would (a repair tick)."""
    poses = []
    for _ in range(int(round(seconds / DT))):
        world.time += DT
        if keep is not None:
            keep(world)
        fx.update(DT)
        wr.draw(screen, cam, 0)
        poses.append({k: (c.ang, c.ext, c.drop) for k, c in wr._cranes.items()})
    return poses


def _tanker(world, x, y, angle=0.0, mode="mixed", owner=0, faction="coalition"):
    u = world.add_unit(owner, faction, "oil_tanker", x, y, angle=angle)
    u.tank_mode = mode
    u.crane_fix_ids, u.crane_fix_t = (), -99.0
    return u


def _dock(world, tx=6, ty=6, owner=0, faction="coalition", **kw):
    b = world.add_building(owner, faction, "harbor", tx, ty, **kw)
    b.dock_fix_ids, b.dock_fix_t = (), -99.0
    return b


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rig(wr, e):
    """This frame's rig of ``e``'s crane (poses are not advanced: dt 0)."""
    if e.kind == "building":
        return wr._crane_rigs([e], [], [], 0, 0.0)[e.id]
    return wr._crane_rigs([], [], [e], 0, 0.0)[e.id]


def _tip(rig, pose=None):
    """The map point below the sheave (where the hook hangs)."""
    ang, ext = (rig.st.ang, rig.st.ext) if pose is None else pose[:2]
    r = rig.cm.reach0 + ext
    return rig.px + r * math.cos(rig.base + ang), rig.py + r * math.sin(rig.base + ang)


# -- models --------------------------------------------------------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_the_dock_and_the_support_ship_have_a_slewing_crane_model(fac):
    bm = models.building_model(fac, "harbor")
    um = models.unit_model(fac, "oil_tanker")
    for cm in (bm.crane, um.crane):
        assert isinstance(cm, models.CraneModel)
        assert cm.reach1 > cm.reach0 > 0 and cm.hook_len > 0 and cm.slides
        assert all(isinstance(sl, models.CraneSlide) and 0 < sl.share <= 1 for sl in cm.slides)
        assert sorted(cm.under + cm.over) == list(range(len(cm.slides)))
        b = cm.top.bounds()
        assert b[3] > -b[0] > 0           # a long boom along +x, a short tail behind the axis
    dock, deck = bm.crane, um.crane
    # the dock's jib reaches well over a ship moored at any side of the 3 x 3 quay ...
    assert dock.reach1 >= 1.5 * TILE + 40 and dock.mount == (48.0, 50.0)
    # ... and parks inside the quay: the inner jib is in, its tip over the footprint
    tip = models.DOCK_JIB + 4.5
    assert 0 < dock.mount[0] + tip * math.cos(dock.park) < 3 * TILE
    assert 0 < dock.mount[1] + tip * math.sin(dock.park) < 3 * TILE
    assert dock.rotations == 192 and dock.over and dock.under      # trolley on, inner jib under
    # the deck crane: stowed short of the bridge, run out to about 45 px; outlined like the hull
    assert deck.reach0 < 16 and 44 <= deck.reach1 <= 50 and deck.outline > 0 and not deck.over
    assert deck.gate < 1.0 < dock.gate + 0.5
    # no second, static crane in its way: nothing of the building stands higher than
    # the slewing ring, and the tanker's crane variant only adds the pedestal
    assert bm.complete.bounds()[5] <= models.DOCK_CRANE_Z + 1e-6
    assert "crane" in um.variants
    assert um.variants["crane"].bounds()[5] <= um.body.bounds()[5] + 1e-6
    # every other building / unit has none
    assert models.building_model(fac, "refinery").crane is None
    assert models.unit_model(fac, "harvester").crane is None


@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_crane_sprites_per_heading_shadow_hook_icon_and_ghost(bank, fac):
    for role in ("harbor", "oil_tanker"):
        cm = bank.crane(fac, role)
        a, _ = bank.crane_part(fac, role, -1, 0.0)
        b, _ = bank.crane_part(fac, role, -1, 1.0)
        assert a.get_size() != b.get_size()
        assert bank.crane_part(fac, role, -1, 0.0)[0] is a            # cached
        for i in range(len(cm.slides)):
            assert bank.crane_part(fac, role, i, 0.7)[0].get_width() > 2
            assert bank.crane_shadow(fac, role, i, 0.7)[0].get_width() > 2
        assert bank.crane_part(fac, role, len(cm.slides), 0.0) is None
        assert bank.crane_shadow(fac, role, -1, 0.3)[0].get_width() > 8
        assert bank.crane_hook(fac, role)[0].get_width() >= 3
        # headings snap to the crane's own, finer grid
        step = 2 * math.pi / cm.rotations
        assert bank.crane_angle(fac, role, step * 5 + step * 0.3) == pytest.approx(step * 5)
        # another player's colour is its own sprite
        assert bank.crane_part(fac, role, -1, 0.0, color=(40, 200, 90))[0] is not a
    assert bank.crane(fac, "refinery") is None and bank.crane_part(fac, "refinery", -1, 0) is None
    # the boom points where it is told: the sprite reaches out to the right at angle 0
    s, (ax, ay) = bank.crane_part(fac, "harbor", -1, 0.0)
    assert ax + s.get_width() > 50 and -ax < 30
    s, (ax, ay) = bank.crane_part(fac, "harbor", -1, math.pi)
    assert -ax > 50
    # the placement ghost and the icon show the dock with its crane on the mast
    parked = bank.crane_parked(fac, "harbor")
    assert parked.bounds()[5] > models.DOCK_CRANE_Z + 8.0
    assert bank.ghost(fac, "harbor")[0].get_width() >= bank.building(fac, "harbor")[0].get_width()
    assert bank.crane_parked(fac, "refinery") is None
    assert bank.icon(fac, "harbor").get_size() == bank.ICON_SIZE


def test_the_warmup_knows_the_cranes(bank):
    # a spread of headings of the top and the slides and of their shadows, the parked
    # one and the hook; the headings in between render on first use (the loading
    # screen does not wait for 192 jib headings a faction)
    for fac in ("coalition", "raiders"):
        cm = bank.crane(fac, "harbor")
        jobs = bank._crane_jobs(fac, "harbor", cm)
        heads = bank.CRANE_WARM + 1                 # (the parked heading lies between two)
        assert len(jobs) == heads * (1 + len(cm.slides)) * 2 + 1
        assert len(jobs) < cm.rotations * (1 + len(cm.slides))
        # another player's colour: the coloured parts only
        col = bank._crane_jobs(fac, "harbor", cm, (40, 200, 90))
        assert len(col) == heads * (1 + len(cm.slides))
        deck = bank.crane(fac, "oil_tanker")
        dj = bank._crane_jobs(fac, "oil_tanker", deck)
        assert len(dj) == bank.CRANE_WARM * (1 + len(deck.slides)) * 2 + 1
        assert len(bank._crane_jobs(fac, "oil_tanker", deck, (40, 200, 90))) == \
            bank.CRANE_WARM * (1 + len(deck.slides))
    # what stands still is ready after the warmup: the parked dock crane and the boom
    # stowed on a ship at every heading of its hull, with their shadows
    fresh = SpriteBank()
    for fac, role in (("coalition", "harbor"), ("coalition", "oil_tanker")):
        cm = fresh.crane(fac, role)
        for j in fresh._crane_jobs(fac, role, cm):
            j()
    made = []
    import wasteland.sprites as sprites_mod
    orig, orig_sh = sprites_mod.render, sprites_mod.render_shadow
    sprites_mod.render = lambda *a, **k: made.append("part") or orig(*a, **k)
    sprites_mod.render_shadow = lambda *a, **k: made.append("shadow") or orig_sh(*a, **k)
    try:
        cm = fresh.crane("coalition", "harbor")
        for part in range(-1, len(cm.slides)):
            fresh.crane_part("coalition", "harbor", part, cm.park)
            fresh.crane_shadow("coalition", "harbor", part, cm.park)
        deck = fresh.crane("coalition", "oil_tanker")
        for i in range(fresh.ROTATIONS):
            hull = i * 2 * math.pi / fresh.ROTATIONS
            for part in range(-1, len(deck.slides)):
                fresh.crane_part("coalition", "oil_tanker", part, hull + deck.park)
                fresh.crane_shadow("coalition", "oil_tanker", part, hull + deck.park)
        assert made == []
        # a heading in between renders on first use, once
        step = 2 * math.pi / cm.rotations
        fresh.crane_part("coalition", "harbor", -1, step)
        fresh.crane_part("coalition", "harbor", -1, step)
        assert made == ["part"]
    finally:
        sprites_mod.render, sprites_mod.render_shadow = orig, orig_sh


@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_a_crane_keeps_its_colour_at_every_heading(bank, fac):
    """A boom along the screen's columns shows only its top face, a few pixels wide: a
    rod over its middle, dark part edges or chords that straddle two pixel columns
    washed the Coalition's hazard yellow out to olive whenever a Constructor ship
    headed north or south (its boom is stowed aft) and the dock's jib pointed there."""
    def lit(role, k, n):
        """The brightly coloured pixels of the crane at heading ``k`` of ``n``."""
        cm = bank.crane(fac, role)
        a = k * 2 * math.pi / n
        box = pygame.Surface((260, 260), pygame.SRCALPHA)
        for i in cm.under + (-1,) + cm.over:
            sp, (ax, ay) = bank.crane_part(fac, role, i, a)
            box.blit(sp, (130 + ax, 150 + ay))
        count = 0
        for y in range(box.get_height()):
            for x in range(box.get_width()):
                r, g, b_, al = box.get_at((x, y))
                if al > 200 and r > 150 and g > 115 and b_ < 90:
                    count += 1
        return count

    if fac == "coalition":
        # the stowed deck crane at the 16 headings of a hull: hazard yellow at each
        deck = [lit("oil_tanker", k, 16) for k in range(16)]
        assert min(deck) >= 6, deck
        assert min(deck) * 5 >= max(deck), deck
        # the dock's jib along the rows and the columns of the screen and between
        jib = [lit("harbor", k, 16) for k in range(16)]
        assert min(jib) >= 45, jib
        assert min(jib[4], jib[12]) * 2 >= sorted(jib)[8], jib      # (due south / north)
    # both: no heading is much darker than the others (mean of the opaque pixels)
    for role, least in (("oil_tanker", 0.70), ("harbor", 0.68)):
        lum = []
        for k in range(16):
            sp, _ = bank.crane_part(fac, role, -1, k * 2 * math.pi / 16)
            tot = n = 0
            for y in range(sp.get_height()):
                for x in range(sp.get_width()):
                    r, g, b_, al = sp.get_at((x, y))
                    if al > 200:
                        tot += r + g + b_
                        n += 1
            lum.append(tot / (3.0 * n))
        assert min(lum) >= least * max(lum), (role, lum)


# -- the dock ------------------------------------------------------------------------
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_the_dock_crane_is_always_there_parked(bank, fac):
    world = make_world()
    b = _dock(world, faction=fac)
    wr, fx, screen, cam = _renderer(bank, world)
    _run(wr, fx, screen, cam, world, 0.5)
    st = wr._cranes[b.id]
    cm = bank.crane(fac, "harbor")
    assert st.ang == pytest.approx(cm.park)
    assert (st.ext, st.drop, st.busy, st.weld, st.hello) == (0.0, 0.0, False, False, 0.0)
    # the jib is on the screen: drawing without it gives another picture over the yard
    with_crane = screen.copy()
    wr2 = WorldRenderer(world, _without_cranes(bank), StubTerrain(), Effects(seed=1))
    bare = pygame.Surface(screen.get_size())
    wr2.draw(bare, cam, 0)
    mid = models.DOCK_JIB * 0.6
    jx = int(b.tx * TILE + cm.mount[0] + mid * math.cos(cm.park))
    jy = int(b.ty * TILE + cm.mount[1] + mid * math.sin(cm.park)
             - (models.DOCK_CRANE_Z + 3.0) * HEIGHT_SCALE)
    diff = sum(with_crane.get_at((jx + dx, jy + dy)) != bare.get_at((jx + dx, jy + dy))
               for dx in range(-3, 4) for dy in range(-3, 4))
    assert diff >= 12
    if fac == "coalition":      # its red tip, at the end of the parked jib
        tip = models.DOCK_JIB + 3.5
        tx = b.tx * TILE + cm.mount[0] + tip * math.cos(cm.park)
        ty = (b.ty * TILE + cm.mount[1] + tip * math.sin(cm.park)
              - (models.DOCK_CRANE_Z + 2.9) * HEIGHT_SCALE)
        px = [tuple(with_crane.get_at((int(tx) + dx, int(ty) + dy)))[:3]
              for dx in range(-3, 4) for dy in range(-3, 4)]
        assert any(r > 150 and g < 90 and b_ < 90 for r, g, b_ in px)
    # a site under construction has no crane yet
    site = _dock(world, 20, 6, faction=fac, complete=False, progress=0.5)
    _run(wr, fx, screen, cam, world, 0.1)
    assert site.id not in wr._cranes


def test_the_dock_crane_slews_lowers_welds_hoists_and_parks_without_a_jump(bank):
    world = make_world()
    b = _dock(world)
    ship = _tanker(world, b.x - 70.0, b.y - 20.0, angle=math.pi / 2, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)
    cm = bank.crane("coalition", "harbor")
    _run(wr, fx, screen, cam, world, 0.3)
    st = wr._cranes[b.id]
    rig = _rig(wr, b)

    def keep(w):
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

    poses = _run(wr, fx, screen, cam, world, 8.0, keep)
    seq = [p[b.id] for p in poses]
    work = seq[-1]
    # no popping: every frame turns / runs out / lowers a little, the tip never jumps
    for (a0, e0, d0), (a1, e1, d1) in zip([(cm.park, 0.0, 0.0)] + seq, seq):
        assert abs(_wrap(a1 - a0)) <= cm.slew * DT + 1e-6
        assert abs(e1 - e0) <= (cm.reach1 - cm.reach0) / 1.6 * DT + 1e-6
        assert abs(d1 - d0) <= DT / min(wr.CRANE_HOOK_DOWN, wr.CRANE_HOOK_UP) + 1e-6
        p0, p1 = _tip(rig, (a0, e0)), _tip(rig, (a1, e1))
        assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 8.0
    # eased: it starts slower than it cruises
    assert abs(_wrap(seq[1][0] - seq[0][0])) < 0.5 * cm.slew * DT
    # the jib runs out only once it points roughly there (it does not sweep at full length)
    assert all(e < 1.0 for a, e, d in seq if abs(_wrap(a - work[0])) > cm.gate + 0.1)
    # the hook stays hoisted during the swing and comes down only over the ship
    assert all(d == 0.0 for a, e, d in seq if abs(_wrap(a - work[0])) > 0.35)
    for a, e, d in seq:
        if d > 0.0:
            tip = _tip(rig, (a, e))
            assert math.hypot(tip[0] - ship.x, tip[1] - ship.y) <= ship.defn.radius
    # then it is down on the ship's deck, welding
    tip = _tip(rig)
    assert st.weld and st.drop == 1.0 and st.focus == ship.id and st.busy
    assert math.hypot(tip[0] - ship.x, tip[1] - ship.y) <= ship.defn.radius * 0.7
    assert len(fx.particles) > 0                      # welding sparks fly
    # while it welds the jib stands still (the weld works along the seam, not the jib)
    still = _run(wr, fx, screen, cam, world, 2.0, keep)
    assert {p[b.id][:2] for p in still} == {work[:2]}
    # the repair ends: the hook stays a moment, hoists first, then the jib swings back
    # and parks in exactly its rest pose
    poses = _run(wr, fx, screen, cam, world, 9.0)
    seq = [p[b.id] for p in poses]
    assert not st.weld
    assert seq[int(wr.CRANE_HOLD / DT) - 3][2] == 1.0
    first_turn = next(i for i, (a_, e_, d_) in enumerate(seq) if abs(_wrap(a_ - work[0])) > 0.05)
    assert seq[first_turn][2] < 0.12
    for (a0, e0, d0), (a1, e1, d1) in zip(seq, seq[1:]):
        p0, p1 = _tip(rig, (a0, e0)), _tip(rig, (a1, e1))
        assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 8.0
    assert st.ang == cm.park
    assert (st.ext, st.drop, st.busy, st.focus) == (0.0, 0.0, False, None)


def _without_cranes(bank):
    """The same sprites, but no building or ship has a crane."""
    return SimpleNamespace(**{k: getattr(bank, k) for k in dir(bank)
                              if not k.startswith("__") and k != "crane"})


def _paused_flicker(sprites, seconds, clock):
    """Play ``seconds`` of a scene with a dock crane and a deck crane at work, then
    pause it (no world tick, no effects tick) while the wall clock ``clock`` runs
    on: the mask of the pixels that change between the paused frames, and the
    renderer."""
    world = make_world()
    b = _dock(world)
    ship = _tanker(world, b.x - 70.0, b.y - 20.0, angle=math.pi / 2, mode="transport")
    far = _tanker(world, b.x + 30.0, b.y + 150.0, mode="transport")      # welded by its crew
    tk = _tanker(world, 480.0, 120.0)
    other = _tanker(world, 480.0, 156.0, mode="transport")
    fx = Effects(seed=1)
    wr = WorldRenderer(world, sprites, StubTerrain(), fx)
    screen, cam = pygame.Surface((640, 480)), camera()
    for i in range(int(round((0.2 + seconds) / DT))):
        world.time += DT
        clock[0] += DT
        if i * DT >= 0.2:               # (parked in view first: then the repairs start)
            b.dock_fix_ids, b.dock_fix_t = (ship.id, far.id), world.time
            tk.crane_fix_ids, tk.crane_fix_t = (other.id,), world.time
        fx.update(DT)
        wr.draw(screen, cam, 0)
    poses = {k: [getattr(st, n) for n in st.__slots__] for k, st in (wr._cranes or {}).items()}
    changed = pygame.mask.Mask(screen.get_size())
    first = None
    for _ in range(24):
        clock[0] += 0.137               # (not a multiple of any blink period)
        wr.draw(screen, cam, 0)
        if first is None:
            first = screen.copy()
            continue
        same = pygame.mask.from_threshold(screen, (0, 0, 0), (1, 1, 1, 255), first)
        same.invert()
        changed.draw(same, (0, 0))
    assert {k: [getattr(st, n) for n in st.__slots__]
            for k, st in (wr._cranes or {}).items()} == poses        # nothing moved
    return changed, wr, (b, tk)


def test_a_paused_frame_is_the_same_picture(bank, monkeypatch):
    """Paused, the cranes stand still and nothing of them flickers: not with the
    wall clock either, which the view's other blinking follows (``anim_time`` - the
    ships' navigation lights go on blinking in a paused game, as they always did).
    So: the pixels that change between paused frames are the same with and without
    the cranes."""
    clock = [1000.0]
    monkeypatch.setattr(view, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    bare = _without_cranes(bank)
    seen = {}
    for seconds in (2.0, 6.5):          # mid-swing, then welding (arc, glare, beacon, sparks)
        with_cranes, wr, (b, tk) = _paused_flicker(bank, seconds, clock)
        without, wr0, _ = _paused_flicker(bare, seconds, clock)
        assert not wr0._cranes                              # (the comparison has none)
        assert without.count() > 0                          # the wall clock does blink things
        only = with_cranes.copy()
        only.erase(without, (0, 0))
        assert only.count() == 0, only.get_bounding_rects()
        seen[seconds] = (wr._cranes[b.id], wr._cranes[tk.id])
    dock, deck = seen[2.0]
    assert dock.busy and not dock.weld                      # caught in the swing
    dock, deck = seen[6.5]
    assert dock.weld and deck.weld                          # both arcs were burning
    # and with the wall clock standing as well a paused frame is the very same picture
    world = make_world()
    b = _dock(world)
    ship = _tanker(world, b.x - 70.0, b.y - 20.0, angle=math.pi / 2, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)

    def keep(w):
        clock[0] += DT
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

    _run(wr, fx, screen, cam, world, 6.5, keep)
    assert wr._cranes[b.id].weld
    shots = []
    for _ in range(3):
        wr.draw(screen, cam, 0)
        shots.append(pygame.image.tobytes(screen, "RGB"))
    assert shots[0] == shots[1] == shots[2]


def test_ships_on_every_side_are_reached_and_a_far_one_is_pointed_at(bank):
    cm = bank.crane("coalition", "harbor")
    for dx, dy in ((-70, 0), (70, 0), (0, -72), (0, 70), (62, -64), (-60, 66), (-86, 10)):
        world = make_world()
        b = _dock(world, 8, 6)
        ship = _tanker(world, b.x + dx, b.y + dy, angle=0.4, mode="transport")
        wr, fx, screen, cam = _renderer(bank, world)
        _run(wr, fx, screen, cam, world, 0.2)

        def keep(w):
            b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

        _run(wr, fx, screen, cam, world, 9.0, keep)
        st = wr._cranes[b.id]
        tip = _tip(_rig(wr, b))
        assert st.weld, (dx, dy)
        # the hook is on the middle of its deck
        assert math.hypot(tip[0] - ship.x, tip[1] - ship.y) <= ship.defn.radius * 0.7, (dx, dy)
    # out of the jib's reach: it points at the ship, all the way out, the hook stays up
    # (the crew welds on the deck in its floodlight)
    world = make_world()
    b = _dock(world, 8, 6)
    ship = _tanker(world, b.x + 170.0, b.y, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)
    _run(wr, fx, screen, cam, world, 0.2)

    def keep2(w):
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

    _run(wr, fx, screen, cam, world, 7.0, keep2)
    st = wr._cranes[b.id]
    rig = _rig(wr, b)
    assert not st.weld and st.drop == 0.0 and st.busy and not st.near
    assert st.ext == pytest.approx(cm.reach1 - cm.reach0)
    assert abs(_wrap(st.ang - math.atan2(ship.y - rig.py, ship.x - rig.px))) < 0.2
    assert len(fx.particles) > 0                      # the crew's welding sparks


def test_several_ships_are_served_in_turn_the_ones_in_reach_first(bank):
    world = make_world()
    b = _dock(world, 8, 6)
    far = _tanker(world, b.x, b.y + 190, mode="transport")       # (lowest id: would be first)
    s1 = _tanker(world, b.x - 70, b.y, mode="transport")
    s2 = _tanker(world, b.x + 70, b.y, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)
    _run(wr, fx, screen, cam, world, 0.2)
    seen = []

    def keep(w):
        b.dock_fix_ids, b.dock_fix_t = (far.id, s1.id, s2.id), w.time
        st = wr._cranes.get(b.id)
        if st is not None and st.focus is not None and st.focus not in seen[-1:]:
            seen.append(st.focus)

    _run(wr, fx, screen, cam, world, 26.0, keep)
    assert set(seen) == {s1.id, s2.id} and len(seen) >= 3


def test_a_crane_never_points_at_a_ship_the_viewer_cannot_see(bank):
    world = make_world(visible_fn=lambda e, pid: e.kind == "building")
    b = _dock(world, 8, 6, owner=1, faction="raiders")
    ship = _tanker(world, b.x - 66, b.y, mode="transport", owner=1, faction="raiders")
    wr, fx, screen, cam = _renderer(bank, world)

    def keep(w):
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

    _run(wr, fx, screen, cam, world, 3.0, keep)
    st = wr._cranes[b.id]
    assert st.focus is None and st.ang == pytest.approx(bank.crane("raiders", "harbor").park)


def test_a_crane_scrolled_into_view_is_in_its_pose_a_new_one_starts_parked(bank):
    cm = bank.crane("coalition", "harbor")
    world = make_world()
    b = _dock(world)
    ship = _tanker(world, b.x - 70.0, b.y - 20.0, angle=math.pi / 2, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)

    def keep(w):
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

    # first sight in the middle of a repair: already over the ship, welding
    _run(wr, fx, screen, cam, world, DT, keep)
    st = wr._cranes[b.id]
    tip = _tip(_rig(wr, b))
    assert st.weld and st.drop == 1.0 and st.busy
    assert math.hypot(tip[0] - ship.x, tip[1] - ship.y) <= ship.defn.radius * 0.7
    # the viewer looks elsewhere while the repair ends: back in view it is parked at once
    cam.x = 30 * TILE
    _run(wr, fx, screen, cam, world, 3.0)
    assert st.weld                                  # (out of view nothing is animated)
    cam.x = 0.0
    _run(wr, fx, screen, cam, world, DT)
    assert (st.ang, st.ext, st.drop, st.busy) == (cm.park, 0.0, 0.0, False)
    # a dock completed where the viewer looks: its crane starts parked, the beacon
    # flashes, and it swings to the work from there
    site = _dock(world, 12, 6, complete=False, progress=0.9)
    s2 = _tanker(world, site.x + 70.0, site.y, mode="transport")
    _run(wr, fx, screen, cam, world, 0.2)
    site.complete = True

    def keep2(w):
        site.dock_fix_ids, site.dock_fix_t = (s2.id,), w.time

    _run(wr, fx, screen, cam, world, DT, keep2)
    st2 = wr._cranes[site.id]
    assert st2.ang == cm.park and st2.ext == 0.0 and not st2.weld
    assert st2.hello == pytest.approx(wr.CRANE_HELLO)
    _run(wr, fx, screen, cam, world, 9.0, keep2)
    assert st2.weld and st2.hello == 0.0


def test_a_jump_of_the_world_clock_does_not_reset_a_crane_in_view(bank):
    """The game ran on without a frame (a network catch-up): the crane the viewer
    watches welds on - it is not put back to its park pose to swing out again."""
    cm = bank.crane("coalition", "harbor")
    world = make_world()
    b = _dock(world)
    ship = _tanker(world, b.x - 70.0, b.y - 20.0, angle=math.pi / 2, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)
    _run(wr, fx, screen, cam, world, 0.2)

    def keep(w):
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), w.time

    _run(wr, fx, screen, cam, world, 7.0, keep)
    st = wr._cranes[b.id]
    pose = (st.ang, st.ext, st.drop)
    assert st.weld
    world.time += 4 * wr.CRANE_STALE                # no frame in between
    _run(wr, fx, screen, cam, world, DT, keep)
    assert st.weld and (st.ang, st.ext, st.drop) == pose and st.hello == 0.0
    # the same in the middle of the way back: it moves on from where it is
    _run(wr, fx, screen, cam, world, wr.CRANE_HOLD + 1.6)
    mid = (st.ang, st.ext, st.drop)
    assert st.busy and not st.weld and st.ang != cm.park
    world.time += 4 * wr.CRANE_STALE
    _run(wr, fx, screen, cam, world, DT)
    assert abs(_wrap(st.ang - mid[0])) <= cm.slew * DT + 1e-6 and st.hello == 0.0
    # a world clock that runs backwards (another game) is a fresh start
    world.time = 1.0
    _run(wr, fx, screen, cam, world, DT)
    assert (st.ang, st.ext, st.drop) == (cm.park, 0.0, 0.0)


def test_the_crane_sits_on_the_same_pixels_as_its_dock(bank):
    world = make_world()
    b = _dock(world, 4, 4)
    wr, fx, screen, cam = _renderer(bank, world)
    area = pygame.Rect(b.tx * TILE - 30, b.ty * TILE - 60, 3 * TILE + 60, 3 * TILE + 80)

    def shot(camx, shift):
        cam.x = camx
        wr.draw(screen, cam, 0)
        r = area.move(-shift, 0)
        return pygame.image.tobytes(screen.subsurface(r), "RGB")

    whole = shot(0.0, 0)
    # a camera between two pixels: dock and crane move to the next pixel column together
    assert shot(0.6, 1) == whole
    assert shot(1.0, 1) == whole
    assert shot(1.4, 2) == whole
    assert shot(2.0, 2) == whole


# -- the support ship ------------------------------------------------------------------
@pytest.mark.parametrize("heading", [0.0, 1.1, 2.6, -2.0])
@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_the_deck_crane_sits_on_the_deck_at_every_heading(bank, heading, fac):
    world = make_world()
    tk = _tanker(world, 300.0, 240.0, angle=heading, faction=fac)
    wr, fx, screen, cam = _renderer(bank, world)
    cm = bank.crane(fac, "oil_tanker")
    _run(wr, fx, screen, cam, world, 0.3)
    st = wr._cranes[tk.id]
    assert abs(_wrap(st.ang - cm.park)) < 1e-9 and (st.ext, st.drop) == (0.0, 0.0)   # stowed
    rig = _rig(wr, tk)
    assert abs(_wrap(rig.base - heading)) <= math.pi / bank.ROTATIONS + 1e-9
    mx, my = cm.mount
    c, s = math.cos(rig.base), math.sin(rig.base)
    assert math.hypot(rig.px - (tk.x + mx * c - my * s), rig.py - (tk.y + mx * s + my * c)) <= 1.0
    assert math.hypot(rig.px - tk.x, rig.py - tk.y) < 9.0                 # on the hull
    # stowed along the deck towards the bridge: the head stays over the hull
    tip = _tip(rig)
    assert math.hypot(tip[0] - tk.x, tip[1] - tk.y) < tk.defn.radius
    # in Tanker mode the crane is down: no pose, nothing drawn
    tk.tank_mode = "transport"
    assert wr._crane_rigs([], [], [tk], 0, 0.0) == {}


def test_the_deck_crane_reaches_a_ship_and_works_on_a_building(bank):
    world = make_world()
    tk = _tanker(world, 300.0, 240.0, angle=math.pi / 2)
    other = _tanker(world, 264.0, 240.0, angle=math.pi / 2, mode="transport")
    wr, fx, screen, cam = _renderer(bank, world)
    cm = bank.crane("coalition", "oil_tanker")
    _run(wr, fx, screen, cam, world, 0.3)
    st = wr._cranes[tk.id]
    stow = _rig(wr, tk).base + st.ang

    def keep(w):
        tk.crane_fix_ids, tk.crane_fix_t = (other.id,), w.time

    poses = _run(wr, fx, screen, cam, world, 6.0, keep)
    rig = _rig(wr, tk)
    tip = _tip(rig)
    assert st.weld and rig.jobs and rig.jobs[0][0] == other.id
    assert math.hypot(tip[0] - other.x, tip[1] - other.y) <= other.defn.radius * 0.7
    # the telescopic boom swings round short and reaches out when it points there
    goal = st.ang
    assert all(p[tk.id][1] < 1.0 for p in poses if abs(_wrap(p[tk.id][0] - goal)) > cm.gate + 0.1)
    # the ship turns: the boom keeps its heading on the map and its hook on the work
    world_a = rig.base + st.ang
    tk.angle = math.pi / 2 + 0.5
    _run(wr, fx, screen, cam, world, DT, keep)
    rig = _rig(wr, tk)
    assert abs(_wrap(rig.base + st.ang - world_a)) < 0.05
    _run(wr, fx, screen, cam, world, 5.0, keep)
    tip = _tip(_rig(wr, tk))
    assert st.weld and math.hypot(tip[0] - other.x, tip[1] - other.y) <= other.defn.radius * 0.7
    # done: stowed again, along the deck
    _run(wr, fx, screen, cam, world, 6.0)
    assert abs(_wrap(st.ang - cm.park)) < 1e-9
    assert (st.ext, st.drop, st.busy) == (0.0, 0.0, False)
    assert abs(_wrap(_rig(wr, tk).base + st.ang - stow - 0.5)) < 0.11
    # repairing a building (the order of section 56): the hook works a little inside its edge
    b = world.add_building(0, "coalition", "refinery", 10, 8)
    tk.angle = 0.0
    tk.x, tk.y = b.tx * TILE - 26.0, b.y
    tk.order, tk.fix_state, tk.fix_id = "repair_building", "repairing", b.id

    def keep2(w):
        tk.last_fire = w.time

    _run(wr, fx, screen, cam, world, 6.0, keep2)
    rig = _rig(wr, tk)
    tip = _tip(rig)
    assert st.weld and st.focus == b.id and rig.jobs[0][4] == 1
    assert b.tx * TILE + 2.0 <= tip[0] <= b.tx * TILE + 12.0
    assert b.id in wr._repairing and tk.id in wr._crane_done
    # berthed north of a building it keeps the weld clear of the repair icon
    x, y = wr._work_point(b, b.x + 3.0, b.ty * TILE - 20.0)
    assert abs(x - b.x) >= 16.0 and y == b.ty * TILE + 6.0


@pytest.mark.parametrize("fac", ["coalition", "raiders"])
@pytest.mark.parametrize("heading,dx,dy", [(0.0, 6.0, 38.0), (math.pi / 2, -36.0, 0.0),
                                           (-2.2, 30.0, -22.0)])
def test_the_deck_crane_swings_out_and_stows_without_a_jump(bank, fac, heading, dx, dy):
    """The support ship's boom is animated like the dock's jib: from its stowed pose
    it slews, runs out, lowers the hook, welds, hoists, swings back and stows - every
    frame a small step, never put straight into a pose while the viewer watches."""
    world = make_world()
    tk = _tanker(world, 300.0, 240.0, angle=heading, faction=fac)
    other = _tanker(world, 300.0 + dx, 240.0 + dy, angle=heading, mode="transport", faction=fac)
    wr, fx, screen, cam = _renderer(bank, world)
    cm = bank.crane(fac, "oil_tanker")
    span = cm.reach1 - cm.reach0
    _run(wr, fx, screen, cam, world, 0.3)
    st = wr._cranes[tk.id]
    rig = _rig(wr, tk)
    stow = (st.ang, st.ext, st.drop)
    assert abs(_wrap(stow[0] - cm.park)) < 1e-9 and stow[1:] == (0.0, 0.0) and not st.busy

    def keep(w):
        tk.crane_fix_ids, tk.crane_fix_t = (other.id,), w.time

    def small_steps(seq, start):
        for (a0, e0, d0), (a1, e1, d1) in zip([start] + seq, seq):
            assert abs(_wrap(a1 - a0)) <= cm.slew * DT + 1e-6
            assert abs(e1 - e0) <= span / 1.6 * DT + 1e-6
            assert abs(d1 - d0) <= DT / min(wr.CRANE_HOOK_DOWN, wr.CRANE_HOOK_UP) + 1e-6
            p0, p1 = _tip(rig, (a0, e0)), _tip(rig, (a1, e1))
            assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 4.0

    seq = [p[tk.id] for p in _run(wr, fx, screen, cam, world, 7.0, keep)]
    work = seq[-1]
    small_steps(seq, stow)
    # it takes its time: seconds of slewing, running out and lowering, in that order
    turned = next(i for i, p in enumerate(seq) if abs(_wrap(p[0] - work[0])) < 0.02)
    out = next(i for i, p in enumerate(seq) if abs(p[1] - work[1]) < 0.3)
    down = next(i for i, p in enumerate(seq) if p[2] == 1.0)
    assert turned * DT > 0.5 and out * DT > 0.8 and down > out and down > turned
    assert (down - max(out, turned)) * DT > 0.6 * wr.CRANE_HOOK_DOWN
    assert abs(_wrap(seq[1][0] - seq[0][0])) < 0.5 * cm.slew * DT        # eased
    # the boom runs out only once it points there, the hook comes down only over the work
    assert all(e < 1.0 for a, e, d in seq if abs(_wrap(a - work[0])) > cm.gate + 0.1)
    assert all(d == 0.0 for a, e, d in seq if abs(_wrap(a - work[0])) > 0.35)
    tip = _tip(rig)
    assert st.weld and st.focus == other.id and work[1] > 8.0
    assert math.hypot(tip[0] - other.x, tip[1] - other.y) <= other.defn.radius * 0.7
    # welding: the boom stands still
    still = [p[tk.id] for p in _run(wr, fx, screen, cam, world, 1.5, keep)]
    assert {p[:2] for p in still} == {work[:2]}
    # the repair ends: hold, hoist, then swing back, run in and stow - as smoothly
    seq = [p[tk.id] for p in _run(wr, fx, screen, cam, world, 7.0)]
    small_steps(seq, work)
    assert seq[int(wr.CRANE_HOLD / DT) - 3][2] == 1.0
    first_turn = next(i for i, p in enumerate(seq) if abs(_wrap(p[0] - work[0])) > 0.05)
    assert seq[first_turn][2] < 0.12 and first_turn * DT > wr.CRANE_HOLD
    assert abs(_wrap(st.ang - cm.park)) < 1e-9
    assert (st.ext, st.drop, st.busy, st.focus) == (0.0, 0.0, False, None)


# -- view state only -----------------------------------------------------------------
def test_crane_poses_are_view_state_and_forgotten_with_their_owner(bank):
    world = make_world()
    b = _dock(world)
    tk = _tanker(world, 420.0, 300.0)
    ship = _tanker(world, b.x - 70, b.y, mode="transport")
    before = [dict(vars(e)) for e in (b, tk, ship)]
    wr, fx, screen, cam = _renderer(bank, world)
    _run(wr, fx, screen, cam, world, 0.3)
    assert set(wr._cranes) == {b.id, tk.id}
    assert [dict(vars(e)) for e in (b, tk, ship)] == before        # nothing written to them
    del world.entities[tk.id]
    wr._crane_gc = 10_000
    wr.draw(screen, cam, 0)
    assert set(wr._cranes) == {b.id}
    wr.set_world(world)                                            # a loaded game starts afresh
    assert wr._cranes == {}
    # a renderer without effects follows the world clock (and stands still with it)
    wr2 = WorldRenderer(world, bank, StubTerrain(), None)
    wr2.draw(screen, cam, 0)
    for i in range(150):
        world.time += DT
        b.dock_fix_ids, b.dock_fix_t = (ship.id,), world.time
        wr2.draw(screen, cam, 0)
    st = wr2._cranes[b.id]
    assert st.focus == ship.id and st.ext > 10.0
    pose = (st.ang, st.ext, st.drop, st.t)
    wr2.draw(screen, cam, 0)
    assert (st.ang, st.ext, st.drop, st.t) == pose


def test_drawing_the_cranes_changes_nothing_in_a_real_world(bank):
    from test_v45_naval import _scene
    w, hb, rig, ref, tanker = _scene()
    tanker.tank_mode = "mixed"
    hurt = w.spawn_unit(0, "oil_tanker", tanker.x, tanker.y)
    hurt.hp = hurt.max_hp * 0.3
    for _ in range(20):
        w.update(SIM_DT)
    assert hurt.id in tanker.crane_fix_ids or hurt.id in getattr(hb, "dock_fix_ids", ())
    fx = Effects(seed=1)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface((640, 480))
    cam = SimpleNamespace(x=tanker.x - 320.0, y=tanker.y - 240.0,
                          view_rect=pygame.Rect(0, 0, 640, 480))
    state = json.dumps(w.to_dict(), sort_keys=True, default=str)
    rng = w.rng.getstate()
    for _ in range(40):                 # frames without a simulation tick in between
        fx.update(DT)
        wr.draw(screen, cam, 0)
    assert tanker.id in wr._cranes and wr._cranes[tanker.id].busy
    assert json.dumps(w.to_dict(), sort_keys=True, default=str) == state
    assert w.rng.getstate() == rng
    # and the simulation goes on the same with or without a view
    for _ in range(10):
        w.update(SIM_DT)
        fx.update(SIM_DT)
        wr.draw(screen, cam, 0)
    assert wr._cranes[tanker.id].busy


def test_a_damaged_switched_off_or_remembered_dock_keeps_its_crane(bank):
    world = make_world()
    b = _dock(world)
    wr, fx, screen, cam = _renderer(bank, world)
    _run(wr, fx, screen, cam, world, 0.2)
    assert _rig(wr, b).dim == 0.0
    whole = pygame.image.tobytes(screen, "RGB")
    b.hp = b.max_hp * 0.3                     # sooted with the dock's damaged look
    assert _rig(wr, b).dim > 0.0
    _run(wr, fx, screen, cam, world, 0.1)
    assert pygame.image.tobytes(screen, "RGB") != whole
    b.hp, b.enabled = b.max_hp, False         # switched off: dimmed like the dock
    assert _rig(wr, b).dim == wr.DISABLED_DIM
    _run(wr, fx, screen, cam, world, 0.1)
    # remembered under the fog: the crane as it was last seen, nothing moves
    snap = view._Remembered(b)
    pose = (wr._cranes[b.id].ang, wr._cranes[b.id].ext, wr._cranes[b.id].drop)
    del world.entities[b.id]
    wr.remembered_buildings = lambda pid: [snap]
    _run(wr, fx, screen, cam, world, 0.3)
    rigs = wr._crane_rigs([], [snap], [], 0, DT)
    assert rigs[b.id].jobs == () and rigs[b.id].e is snap
    assert (rigs[b.id].st.ang, rigs[b.id].st.ext, rigs[b.id].st.drop) == pose
    # ... dimmed like the remembered dock, which was switched off when last seen
    assert snap.enabled is False and rigs[b.id].dim == wr.DISABLED_DIM
    snap.enabled = True
    assert wr._crane_rigs([], [snap], [], 0, DT)[b.id].dim == 0.0
    snap.hp = snap.max_hp * 0.3
    assert 0.0 < wr._crane_rigs([], [snap], [], 0, DT)[b.id].dim != wr.DISABLED_DIM


@pytest.mark.parametrize("fac", ["coalition", "raiders"])
def test_a_sold_dock_sinks_with_its_crane(bank, fac):
    """The sold building's sinking picture is the dock with its crane parked on the
    mast (the crane is no part of the building sprite: it would vanish in one frame
    and leave a bare mast to sink)."""
    cm = bank.crane(fac, "harbor")
    whole, (ax, ay) = bank.building_whole(fac, "harbor")
    plain, (bx, by) = bank.building(fac, "harbor")
    assert bank.building_whole(fac, "harbor")[0] is whole                  # cached
    assert ay <= by and whole.get_height() >= plain.get_height()
    # the jib lies where the view draws it parked
    mid = models.DOCK_JIB * 0.6
    jx = int(cm.mount[0] + mid * math.cos(cm.park)) - ax
    jy = int(cm.mount[1] + mid * math.sin(cm.park) - (models.DOCK_CRANE_Z + 3.0) * HEIGHT_SCALE) - ay
    diff = sum(whole.get_at((jx + dx, jy + dy)) != plain.get_at((jx + dx + ax - bx, jy + dy + ay - by))
               for dx in range(-3, 4) for dy in range(-3, 4))
    assert diff >= 12
    assert bank.building_whole(fac, "harbor", color=(40, 200, 90))[0] is not whole
    assert bank.building_whole(fac, "refinery") is bank.building(fac, "refinery")
    assert bank.ghost(fac, "harbor")[0].get_size() == whole.get_size()
    fx = Effects(seed=1)
    fx.sprites = bank
    fx.sell_building(fac, "harbor", 9 * TILE + 48.0, 7 * TILE + 48.0)
    img, x, y = fx.sinkers[-1][:3]
    assert img.get_size() == whole.get_size() and (x, y) == (9 * TILE + ax, 7 * TILE + ay)
