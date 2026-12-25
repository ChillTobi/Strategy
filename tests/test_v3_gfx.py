"""Graphics of feature update 3 (ARCHITECTURE.md section 10): concrete walls,
science center, sniper / engineer / scanner box models, fortified armour with
the trophy launcher, and the view / effects for disabled buildings, stealth,
sniper marks, recon reveals, scanner boxes, heliport slots, bulldozer and
engineer field work, deep oil fields, wall placement, selling, crushing,
sabotage and trophy intercepts.

The view tests run against the real World (the renderer asks it for
``wall_links``, ``marks_of``, ``reveals_of``, ``ability_unlocked``, ...)
with a flat stub terrain so that changed pixels can be counted.
"""
import time
from types import SimpleNamespace

import pygame
import pytest

from wasteland import data, models
from wasteland.effects import Effects
from wasteland.mapgen import DIRT, OIL, OilField
from wasteland.settings import HEIGHT_SCALE, SIM_DT, TILE
from wasteland.sprites import SpriteBank
from wasteland.view import _AMMO, _MARK, WorldRenderer

BG = (168, 148, 108)
K = HEIGHT_SCALE


@pytest.fixture(scope="module", autouse=True)
def _pg():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield


@pytest.fixture(scope="module")
def bank():
    return SpriteBank()


class StubTerrain:
    def draw(self, surf, cam_x, cam_y, view_rect):
        surf.fill(BG, view_rect)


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


def camera(w=640, h=480):
    return SimpleNamespace(x=0.0, y=0.0, view_rect=pygame.Rect(0, 0, w, h))


def _count(surf, rect, pred):
    rect = pygame.Rect(rect).clip(surf.get_rect())
    sub = surf.subsurface(rect)
    return sum(1 for y in range(rect.h) for x in range(rect.w) if pred(sub.get_at((x, y))))


def _changed(surf, rect, bg=BG):
    return _count(surf, rect, lambda c: tuple(c)[:3] != bg)


def _brightness(surf, rect):
    rect = pygame.Rect(rect).clip(surf.get_rect())
    sub = surf.subsurface(rect)
    tot = n = 0
    for y in range(rect.h):
        for x in range(rect.w):
            c = sub.get_at((x, y))
            if tuple(c)[:3] != BG:
                tot += c.r + c.g + c.b
                n += 1
    return tot / max(1, n)


def _arena(faction="coalition", fog=False):
    from wasteland.world import World
    w = World(11, "small", faction, fog_of_war=fog, _empty=True)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def _T(t):
    return t * TILE + TILE / 2


def _draw(w, bank, pid=0, selection=(), fx=None, placement=None, size=(640, 480), wr=None):
    wr = wr or WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface(size)
    wr.draw(screen, camera(*size), pid, set(selection), placement=placement)
    return screen, wr


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_sniper_kneels_with_a_long_rifle(faction):
    um = models.unit_model(faction, "sniper")
    soldier = models.unit_model(faction, "soldier")
    r = data.unit_def(faction, "sniper").radius
    x0, y0, z0, x1, y1, z1 = um.body.bounds()
    # kneeling: clearly lower than a standing soldier, rifle reaching far forward
    assert z1 < soldier.body.bounds()[5] * 0.9
    assert x1 > soldier.body.bounds()[3] + 1.5
    assert max(abs(x0), abs(x1), abs(y0), abs(y1)) <= r * 2
    assert um.muzzle[0] > soldier.muzzle[0]
    # walking frames stand up (the stealthy crouch is only while it stops)
    assert um.walk and len(um.walk) == 2
    assert all(m.bounds()[5] > z1 for m in um.walk)
    assert any(p.team for p in um.body.parts)


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_engineer_has_tool_pack_and_medic_a_sidearm(faction):
    eng = models.unit_model(faction, "engineer")
    soldier = models.unit_model(faction, "soldier")
    medic = models.unit_model(faction, "medic")
    # the backpack sticks out behind the body
    assert eng.body.bounds()[0] < soldier.body.bounds()[0] - 1.0
    assert len(eng.body) > len(soldier.body)
    assert any(p.team for p in eng.body.parts)
    assert eng.walk and len(eng.walk) == 2
    # the medic now carries a gun (muzzle in front of the body)
    assert medic.muzzle[0] > 3.0


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_recon_scanner_box_model(faction):
    um = models.unit_model(faction, "recon_scanner")
    r = data.unit_def(faction, "recon_scanner").radius
    x0, y0, z0, x1, y1, z1 = um.body.bounds()
    assert max(abs(x0), abs(x1), abs(y0), abs(y1)) <= r * 1.2
    assert 8 < z1 < 20
    assert any(p.emissive for p in um.body.parts)              # the beacon light
    assert any(p.team for p in um.body.parts)
    assert um.turret is None and um.rotor is None


@pytest.mark.parametrize("faction", data.FACTION_IDS)
@pytest.mark.parametrize("role", ["cannon_truck", "heavy"])
def test_fortified_variants_and_trophy_launcher(faction, role):
    um = models.unit_model(faction, role)
    r = data.unit_def(faction, role).radius
    assert set(um.variants) == {"deploy", "fortified"}
    assert um.lazy_variants == ("deploy",)
    body, dep, fort = um.body, um.variants["deploy"], um.variants["fortified"]
    assert len(body) < len(dep) <= len(fort)

    def spread(m):
        b = m.bounds()
        return (b[3] - b[0]) + (b[4] - b[1])
    # legs / spades / berm grow outwards while deploying
    assert spread(body) < spread(fort)
    assert spread(dep) <= spread(fort) + 0.01
    assert max(abs(v) for v in fort.bounds()[:2] + fort.bounds()[3:5]) <= r * 2.2
    # the trophy launcher is a small add-on on top of the hull
    tr = um.extras["trophy"]
    tx0, ty0, tz0, tx1, ty1, tz1 = tr.bounds()
    bx0, by0, bz0, bx1, by1, bz1 = body.bounds()
    assert bx0 - 1 <= tx0 and tx1 <= bx1 + 1 and by0 - 1 <= ty0 and ty1 <= by1 + 1
    assert tz1 > bz1 * 0.6
    assert (tx1 - tx0) < 8 and any(p.emissive for p in tr.parts)


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_hawk_scanner_pod_is_an_extra_not_a_variant(faction):
    um = models.unit_model(faction, "light_heli")
    assert set(um.variants) <= {"td"}         # (the Coalition Hawk's tank destroyer mode)
    pod = um.extras["scanner"]
    x0, y0, z0, x1, y1, z1 = pod.bounds()
    assert z0 > 0 and (x1 - x0) < 10 and (y1 - y0) < 10


def test_wall_mask_drops_diagonals_next_to_orthogonal_links():
    E, SE, S, SW, W, NW, N, NE = (1 << i for i in range(8))
    assert models.WALL_DIRS[0] == (1, 0) and models.WALL_DIRS[2] == (0, 1)
    assert models.WALL_EW == E | W
    assert models.wall_mask([]) == 0
    assert models.wall_mask([(1, 0), (-1, 0)]) == E | W
    assert models.wall_mask([(1, 1)]) == SE
    # an L corner: the diagonal is covered by the orthogonal joins
    assert models.wall_mask([(1, 0), (0, 1), (1, 1)]) == E | S
    assert models.wall_mask([(-1, -1), (0, -1)]) == N
    assert models.wall_mask([(-1, 1), (1, -1)]) == SW | NE


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_wall_model_joins_posts_and_states(faction):
    E, S, W = 1, 4, 16
    straight = models.wall_model(faction, E | W)
    end = models.wall_model(faction, E)
    corner = models.wall_model(faction, E | S)
    lone = models.wall_model(faction, 0)
    assert models.wall_model(faction, E | W) is straight          # cached
    # straight runs are seamless panels; ends and corners get a pillar
    assert end.bounds()[5] > straight.bounds()[5] or len(end) > len(straight) / 2 + 2
    for m in (straight, end, corner, lone):
        x0, y0, z0, x1, y1, z1 = m.bounds()
        assert -0.5 <= x0 and x1 <= TILE + 0.5 and -0.5 <= y0 and y1 <= TILE + 0.5
        assert 8 < z1 < 22
        assert any(p.team for p in m.parts)
    # the straight segment spans the whole tile east-west and is thin
    x0, y0, _, x1, y1, _ = straight.bounds()
    assert x1 - x0 > TILE - 1 and y1 - y0 < TILE * 0.6
    # a corner reaches both edges it joins
    c = corner.bounds()
    assert c[3] > TILE - 1 and c[4] > TILE - 1
    for state in ("construct", "damaged"):
        assert models.wall_model(faction, E | W, state) is not straight
    assert models.wall_model(faction, E | W, "bogus") is straight
    # the building model (icon / ghost / generic code) is the east-west run
    bm = models.building_model(faction, "concrete_wall")
    assert bm.complete.bounds() == pytest.approx(straight.bounds())


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_science_center_model(faction):
    bm = models.building_model(faction, "science_center")
    w, h = data.BUILDINGS[(faction, "science_center")].footprint
    x0, y0, z0, x1, y1, z1 = bm.complete.bounds()
    assert x0 >= -0.5 and y0 >= -0.5 and x1 <= w * TILE + 0.5 and y1 <= h * TILE + 0.5
    assert z1 > 30                                              # domes / antenna
    assert bm.spinner is not None
    assert bm.emitters
    assert len(bm.construct) and len(bm.damaged)
    assert any(p.team for p in bm.complete.parts)


def test_no_pending_model_roles():
    # every role (feature update 3 and the faction update) has its models
    assert data.PENDING_MODEL_ROLES == ()


# ---------------------------------------------------------------------------
# sprites
# ---------------------------------------------------------------------------

def test_variant_combinations(bank):
    plain = bank.unit_body("coalition", "cannon_truck", 0.4)[0]
    fort = bank.unit_body("coalition", "cannon_truck", 0.4, 0, "fortified")[0]
    combo = bank.unit_body("coalition", "cannon_truck", 0.4, 0, "fortified+trophy")[0]
    assert len({id(plain), id(fort), id(combo)}) == 3
    # extras are normalised (order, duplicates) and unknown names ignored
    assert bank.unit_body("coalition", "cannon_truck", 0.4, 0, "fortified+trophy+trophy")[0] \
        is combo
    assert bank.unit_body("coalition", "cannon_truck", 0.4, 0, "fortified+bogus+trophy")[0] \
        is combo
    assert bank.unit_body("coalition", "cannon_truck", 0.4, 0, "bogus")[0] is plain
    only = bank.unit_body("coalition", "cannon_truck", 0.4, 0, "+trophy")[0]
    assert only is not plain and only is not combo
    heli = bank.unit_body("raiders", "light_heli", 1.0)[0]
    pod = bank.unit_body("raiders", "light_heli", 1.0, 0, "+scanner")[0]
    assert pod is not heli
    # walking infantry frames ignore variants
    w1 = bank.unit_body("coalition", "sniper", 0.0, 1)[0]
    assert bank.unit_body("coalition", "sniper", 0.0, 1, "fortified")[0] is w1


def test_wall_sprites_shadows_and_ghosts(bank):
    s1, a1 = bank.wall("raiders", models.WALL_EW)
    assert bank.wall("raiders", models.WALL_EW)[0] is s1
    s2, _ = bank.wall("raiders", 0b100)                    # joined south only
    assert s2 is not s1
    assert bank.wall("raiders", models.WALL_EW, "damaged")[0] is not s1
    assert bank.wall("raiders", models.WALL_EW, "nonsense")[0] is s1
    # anchors are relative to the tile's top-left: the run spans the tile
    assert a1[0] <= 0 and a1[1] < TILE // 2 and a1[0] + s1.get_width() >= TILE
    sh, _ = bank.wall_shadow("raiders", models.WALL_EW)
    assert sh.get_width() > 0
    g, ga = bank.wall_ghost("raiders", models.WALL_EW)
    assert ga == a1 and g.get_size() == s1.get_size()
    opaque = [(x, y) for x in range(0, s1.get_width(), 3) for y in range(s1.get_height())
              if s1.get_at((x, y)).a == 255]
    assert opaque and all(g.get_at(p).a < 200 for p in opaque)


def test_dimmed_and_translucent_copies_are_cached(bank):
    spr = bank.building("coalition", "science_center", "complete")
    d1 = bank.dimmed(spr, 0.5)
    assert bank.dimmed(spr, 0.5)[0] is d1[0] and d1[1] == spr[1]
    s, d = spr[0], d1[0]
    w, h = s.get_size()
    pts = [(x, y) for x in range(0, w, 5) for y in range(0, h, 5) if s.get_at((x, y)).a == 255]
    assert pts
    assert sum(sum(d.get_at(p)[:3]) for p in pts) < 0.6 * sum(sum(s.get_at(p)[:3]) for p in pts)
    unit = bank.unit_body("raiders", "sniper", 0.0)
    t = bank.translucent(unit, 120)
    assert bank.translucent(unit, 120)[0] is t[0]
    us = unit[0]
    opaque = [(x, y) for x in range(us.get_width()) for y in range(us.get_height())
              if us.get_at((x, y)).a == 255]
    assert opaque and all(t[0].get_at(p).a <= 121 for p in opaque)


def test_new_icons(bank):
    for f in data.FACTION_IDS:
        for role in ("concrete_wall", "science_center", "sniper", "engineer"):
            ic = bank.icon(f, role)
            assert ic.get_size() == (96, 64)
            cols = {tuple(ic.get_at((x, y)))[:3] for x in range(8, 88, 4) for y in range(8, 56, 4)}
            assert len(cols) > 30


def test_warmup_covers_new_content_but_skips_lazy_variants():
    b = SpriteBank()
    t = time.perf_counter()
    b.warmup(["raiders"])
    elapsed = time.perf_counter() - t
    assert elapsed < 4.0, elapsed
    cache = b._unit_sprites
    assert all(cache[("body", "raiders", "sniper", 0)])
    truck = cache[("body", "raiders", "cannon_truck", "fortified")]   # every 4th heading (s. 105)
    assert all(truck[::4]) and not any(truck[1::4])
    # the short deploy transition is rendered on demand
    assert ("body", "raiders", "cannon_truck", "deploy") not in cache
    # warm wall masks are cached (same object on the next call)
    s = b.wall("raiders", models.WALL_EW)[0]
    assert b.wall("raiders", models.WALL_EW)[0] is s


# ---------------------------------------------------------------------------
# view (real World)
# ---------------------------------------------------------------------------

def test_disabled_building_is_dark_with_power_off_icon(bank):
    w = _arena()
    w.spawn_building(0, "power_plant", 1, 9)
    sc = w.spawn_building(0, "science_center", 4, 4)
    box = pygame.Rect(4 * TILE, 4 * TILE - 40, 3 * TILE, 3 * TILE + 40)
    on, _ = _draw(w, bank)
    assert w.cmd_set_enabled(sc.id, False)
    off, _ = _draw(w, bank)
    assert _brightness(off, box) < 0.75 * _brightness(on, box)
    # the icon: a dark disc with a red slash in the middle of the footprint
    icon = pygame.Rect(4 * TILE + 48 - 10, 4 * TILE + 48 - 20, 20, 20)
    red = lambda c: c.r > 200 and c.g < 90 and c.b < 70           # noqa: E731
    assert _count(off, icon, red) >= 4
    # the enemy sees it dark too, but no icon
    enemy, _ = _draw(w, bank, pid=1)
    assert _count(enemy, icon, red) == 0
    assert _brightness(enemy, box) < 0.75 * _brightness(on, box)


def test_hidden_sniper_own_translucent_enemy_invisible(bank):
    w = _arena()
    sn = w.spawn_unit(0, "sniper", 200, 200)
    shown, _ = _draw(w, bank, pid=0)
    sn.hidden = True
    own, _ = _draw(w, bank, pid=0)
    enemy, _ = _draw(w, bank, pid=1, selection={sn.id})
    box = pygame.Rect(180, 175, 40, 35)
    assert _changed(own, box) > 10
    # translucent: the ground shows through (lighter than the opaque figure)
    assert _brightness(own, box) > _brightness(shown, box)
    assert _changed(enemy, box) == 0


def test_marks_are_drawn_for_the_owner_only(bank):
    w = _arena()
    sn = w.spawn_unit(0, "sniper", _T(5), _T(5))
    assert w.cmd_mark(sn.id, _T(9), _T(6))
    near = lambda c: abs(c.r - _MARK[0]) < 30 and c.g < 160 and c.b < 110 and c.r > 200  # noqa
    box = pygame.Rect(_T(9) - 50, _T(6) - 50, 100, 100)
    own, _ = _draw(w, bank, pid=0)
    other, _ = _draw(w, bank, pid=1)
    assert _count(own, box, near) > 30
    assert _count(other, box, near) == 0


def test_recon_reveal_ring_for_the_owner(bank):
    w = _arena()
    w.spawn_building(0, "power_plant", 1, 1)
    com = w.spawn_building(0, "com_station", 4, 1)
    w.update(SIM_DT)
    assert w.cmd_recon(com.id, _T(17), _T(11))
    rad = data.ReconDef().radius * TILE
    own, _ = _draw(w, bank, pid=0, size=(800, 600))
    other, _ = _draw(w, bank, pid=1, size=(800, 600))
    ring = pygame.Rect(_T(17) - rad - 4, _T(11) - rad - 4, 2 * rad + 8, 2 * rad + 8)
    cyan = lambda c: c.b > c.g and c.b > c.r + 60                    # noqa: E731
    assert _count(own, ring, cyan) > 40
    assert _count(other, ring, cyan) == 0


def test_scanner_box_falls_on_a_parachute_then_blinks(bank):
    w = _arena()
    w.complete_research(0, "recon_drop")
    heli = w.spawn_unit(0, "light_heli", _T(3), _T(3))
    assert heli.scanners == 1
    spy = SpyBank(bank)
    _draw(w, spy)
    assert any(n == "unit_body" and a[1] == "light_heli" and len(a) > 4 and "scanner" in a[4]
               for n, a in spy.calls)
    box = w.drop_scanner(heli, _T(10), _T(8))
    assert box is not None and heli.scanners == 0

    class FxSpy(Effects):
        landed = 0

        def scanner_landed(self, x, y):
            FxSpy.landed += 1
            super().scanner_landed(x, y)
    fx = FxSpy(seed=1)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface((640, 480))
    wr.draw(screen, camera(), 0, set())
    chute = pygame.Rect(box.x - 14, box.y - 50, 28, 26)
    assert _changed(screen, chute) > 60            # the canopy above the box
    for _ in range(int(1.6 / SIM_DT)):
        w.update(SIM_DT)
    for _ in range(3):
        wr.draw(screen, camera(), 0, set())
    assert FxSpy.landed == 1
    assert _changed(screen, chute.move(0, -6)) < 20
    # the own box sends radar rings out to its sight
    rad = box.defn.sight * TILE
    ring = pygame.Rect(box.x - rad - 2, box.y - rad - 2, 2 * rad + 4, 2 * rad + 4)
    cyanish = lambda c: c.b > c.r + 30 and c.g > c.r + 20            # noqa: E731
    assert _count(screen, ring, cyanish) > 30
    enemy = pygame.Surface((640, 480))
    wr.draw(enemy, camera(), 1, set())
    assert _count(enemy, ring, cyanish) < _count(screen, ring, cyanish) - 30


def test_fortified_armour_uses_stage_and_trophy_variants(bank):
    w = _arena()
    ct = w.spawn_unit(0, "cannon_truck", _T(4), _T(4))
    hv = w.spawn_unit(0, "heavy", _T(9), _T(4))
    assert w.cmd_fortify([ct.id, hv.id], True) == 2
    wr = WorldRenderer(w, bank, StubTerrain(), None)
    assert wr._body_variant(ct) == ""                         # just started
    ct.fortify_t = ct.defn.fortify.deploy_time * 0.5
    assert wr._body_variant(ct) == "deploy"
    for _ in range(int(3.5 / SIM_DT)):
        w.update(SIM_DT)
    assert ct.fortify_state == "fortified"
    assert wr._body_variant(ct) == "fortified"
    w.complete_research(0, "trophy_system")
    assert wr._body_variant(ct) == "fortified+trophy"
    assert wr._body_variant(hv) == "fortified+trophy"
    spy = SpyBank(bank)
    _draw(w, spy, selection={ct.id})
    variants = {a[4] for n, a in spy.calls if n == "unit_body" and len(a) > 4}
    assert "fortified+trophy" in variants
    # the enemy's armour does not get our trophy launchers
    e = w.spawn_unit(1, "heavy", _T(12), _T(8))
    e.fortify_state = "fortified"
    assert wr._body_variant(e) == "fortified"


def test_walls_join_their_neighbours(bank):
    w = _arena()
    for x in range(3, 7):
        w.spawn_building(0, "concrete_wall", x, 5)
    w.spawn_building(0, "concrete_wall", 6, 6)
    w.spawn_building(1, "concrete_wall", 7, 5)            # enemy walls do not join
    spy = SpyBank(bank)
    screen, wr = _draw(w, spy)
    masks = sorted(a[1] for n, a in spy.calls if n == "wall")
    E, S, W = 1, 4, 16
    # 3: end (E), 4/5: straight (E|W), 6: corner (W|S), 6,6: end (N), enemy: lone
    assert masks.count(E | W) == 2
    assert E in masks and (W | S) in masks and (1 << 6) in masks and 0 in masks
    assert any(n == "wall_shadow" for n, _ in spy.calls)
    assert _changed(screen, pygame.Rect(3 * TILE, 5 * TILE - 12, 4 * TILE, TILE + 12)) > 600


def test_wall_placement_ghost(bank):
    w = _arena()
    pl = {"faction": "raiders", "role": "concrete_wall", "cost": 90,
          "segments": [(3, 4, ""), (4, 4, ""), (5, 4, "Blocked"), (6, 4, "")]}
    spy = SpyBank(bank)
    screen, _ = _draw(w, spy, placement=pl)
    ghosts = [a[1] for n, a in spy.calls if n == "wall_ghost"]
    assert sorted(ghosts) == [0, 1, 16]          # 3 joins east, 4 joins west, 6 alone
    red = lambda c: c.r > c.g + 60 and c.r > 150                    # noqa: E731
    green = lambda c: c.g > c.r + 30                                # noqa: E731
    assert _count(screen, pygame.Rect(5 * TILE, 4 * TILE, TILE, TILE), red) > 30
    assert _count(screen, pygame.Rect(3 * TILE, 4 * TILE, TILE, TILE), green) > 20
    # bad entries are skipped without crashing
    _draw(w, bank, placement={"faction": "coalition", "segments": [("x",), (1, 2, True)]})


def test_deep_oil_field_marker(bank):
    w = _arena()
    m = w.map
    tiles = [(x, y) for x in range(8, 11) for y in range(6, 9)]
    for x, y in tiles:
        m.tiles[y * m.width + x] = OIL
    field = OilField(0, 9, 7, tiles)
    m.oil_fields = [field]
    box = pygame.Rect(9 * TILE - 4, 7 * TILE - 4, TILE + 8, TILE + 8)
    field.deep = False
    plain, _ = _draw(w, bank)
    field.deep = True
    deep, wr = _draw(w, bank)
    assert _changed(plain, box) == 0
    assert _changed(deep, box) > 6
    # a rig on the centre tile: the marker moves to a free tile of the field
    w.spawn_building(0, "oil_rig", 9, 7)
    _draw(w, bank)


def test_heliport_lamp_and_queue(bank):
    w = _arena()
    w.spawn_building(0, "power_plant", 1, 1)
    pad = w.spawn_building(0, "heliport", 6, 6)
    helis = [w.spawn_unit(0, "light_heli", _T(12 + i * 2), _T(4)) for i in range(3)]
    for h in helis:
        h.z = data.HELI_ALTITUDE
    green = lambda c: c.g > 200 and c.r < 140 and c.b < 160       # noqa: E731
    amber = lambda c: c.r > 140 and 80 < c.g < 200 and c.b < 70   # noqa: E731
    area = pygame.Rect(pad.tx * TILE - 4, pad.ty * TILE - 4, pad.w * TILE + 8, pad.h * TILE + 8)
    free, wr = _draw(w, bank)
    assert _count(free, area, green) >= 4
    assert w.cmd_land([h.id for h in helis], pad.id) == 3
    for _ in range(int(4 / SIM_DT)):
        w.update(SIM_DT)
        if pad.docked_id is not None and len(pad.pad_queue) == 2:
            break
    assert pad.docked_id is not None and len(pad.pad_queue) == 2
    wr.anim_time = 0.05                                    # lamp phase: on
    screen = pygame.Surface((640, 480))
    wr._last_t = None
    wr.draw(screen, camera(), 0, {pad.id})
    assert _count(screen, area, amber) >= 4
    # the selected pad shows numbered dashed lines to the waiting helicopters
    queued = [w.get(i) for i in pad.pad_queue]
    assert queued
    q = queued[0]
    near = pygame.Rect(q.x - 4, q.y - q.z * K - 20, 24, 16)
    digit = lambda c: c.r > 230 and c.g > 170 and c.b < 120         # noqa: E731
    assert _count(screen, near, digit) >= 3
    enemy = pygame.Surface((640, 480))
    wr.draw(enemy, camera(), 1, {pad.id})
    assert _count(enemy, area, amber) < _count(screen, area, amber)


def test_bulldozer_repair_sparks_and_wrench(bank):
    w = _arena()
    pp = w.spawn_building(0, "power_plant", 5, 5)
    pp.hp = pp.max_hp * 0.4
    dz = w.spawn_unit(0, "bulldozer", _T(9), _T(6))
    w.players[0].oil = 5000
    assert w.cmd_repair_building([dz.id], pp.id)
    for _ in range(int(4 / SIM_DT)):
        w.update(SIM_DT)
        if dz.fix_state == "repairing" and w.time - dz.last_fire < 0.05:
            break
    assert dz.fix_state == "repairing"
    fx = Effects(seed=3)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    screen = pygame.Surface((640, 480))
    wr.anim_time = 0.1                                     # wrench phase: on
    wr._last_t = None
    wr.draw(screen, camera(), 0, set())
    assert pp.id in wr._repairing
    wrench = pygame.Rect(pp.tx * TILE + TILE - 10, pp.ty * TILE - 20, 20, 30)
    assert _count(screen, wrench, lambda c: c.g > c.r + 20 and c.g < 110) >= 6
    # done -> no more sparks
    dz.last_fire = w.time - 5.0
    wr.draw(screen, camera(), 0, set())
    assert pp.id not in wr._repairing


def test_engineer_field_repair_arc_and_sabotage_charge(bank):
    w = _arena()
    buggy = w.spawn_unit(0, "buggy", _T(5), _T(5))
    buggy.hp = buggy.max_hp * 0.3
    eng = w.spawn_unit(0, "engineer", _T(5) + 20, _T(5) + 10)
    assert w.cmd_field_repair([eng.id], buggy.id)
    target = w.spawn_building(1, "power_plant", 12, 5)
    sab = w.spawn_unit(0, "engineer", 12 * TILE - 6, _T(6))
    assert w.cmd_sabotage([sab.id], target.id)
    for _ in range(int(2.0 / SIM_DT)):
        w.update(SIM_DT)
    assert eng.fix_state == "repairing" and sab.sabotage_t > 0
    wr = WorldRenderer(w, bank, StubTerrain(), Effects(seed=1))
    blue = 0
    red = 0
    screen = pygame.Surface((640, 480))
    for i in range(10):
        eng.last_fire = w.time
        wr.anim_time = i * 0.07
        wr._last_t = None
        wr.draw(screen, camera(), 0, set())
        blue += _count(screen, pygame.Rect(buggy.x - 20, buggy.y - 30, 60, 50),
                       lambda c: c.b > 200 and c.b > c.r + 40)
        red += _count(screen, pygame.Rect(target.tx * TILE - 8, _T(6) - 24, 24, 34),
                      lambda c: c.r > 200 and c.g < 120 and c.b < 100)
    assert blue > 5 and red > 2


def test_ammo_bar_for_a_selected_hawk(bank):
    w = _arena()
    h = w.spawn_unit(0, "light_heli", _T(8), _T(8))
    h.z = data.HELI_ALTITUDE
    area = pygame.Rect(h.x - 40, h.y - h.z * K - 40, 80, 80)

    def near(col):
        return lambda c: abs(c.r - col[0]) < 10 and abs(c.g - col[1]) < 10 and \
            abs(c.b - col[2]) < 10
    wr = WorldRenderer(w, bank, StubTerrain(), None)

    def frame():
        screen = pygame.Surface((640, 480))
        wr.anim_time = 0.0
        wr._last_t = None
        wr.draw(screen, camera(), 0, {h.id})
        return screen
    full = frame()
    assert _count(full, area, near(_AMMO)) >= 10
    h.ammo = 0
    empty = frame()
    assert _count(empty, area, near(_AMMO)) == 0
    assert _count(empty, area, near((230, 60, 40))) >= 10
    # not for the enemy
    h.ammo = h.ammo_max
    h.owner = 1
    assert _count(frame(), area, near(_AMMO)) == 0


# ---------------------------------------------------------------------------
# effects
# ---------------------------------------------------------------------------

def test_effects_handle_v3_events_without_entities(bank):
    fx = Effects(seed=2, sprites=bank)
    evs = [
        {"type": "sold", "kind": "building", "pid": 0, "faction": "coalition",
         "role": "power_plant", "x": 100.0, "y": 100.0, "tx": 2, "ty": 2, "refund": 200},
        {"type": "sold", "kind": "unit", "pid": 0, "role": "buggy", "x": 50.0, "y": 50.0},
        {"type": "crush", "pid": 0, "id": 5, "victim": 6, "x": 80.0, "y": 90.0},
        {"type": "sabotage_started", "pid": 0, "id": 7, "building": 8, "x": 10.0, "y": 10.0},
        {"type": "sabotage", "pid": 0, "id": 7, "building": 8, "x": 200.0, "y": 150.0},
        {"type": "intercept", "pid": 0, "id": 9, "x": 120.0, "y": 60.0, "z": 12.0},
        {"type": "scanner_drop", "pid": 0, "id": 3, "x": 30.0, "y": 30.0, "scanner": 4},
        {"type": "expired", "pid": 0, "id": 4, "role": "recon_scanner", "x": 30.0, "y": 30.0},
        {"type": "fortify", "pid": 0, "id": 9, "state": "fortified", "x": 1.0, "y": 2.0},
        {"type": "fortify", "pid": 0, "id": 9, "state": "deploying", "x": 1.0, "y": 2.0},
        {"type": "landed", "pid": 0, "id": 3, "x": 30.0, "y": 30.0},
        {"type": "field_repaired", "pid": 0, "id": 7, "unit": 2, "x": 5.0, "y": 5.0},
        {"type": "building_repaired", "pid": 0, "id": 2, "x": 5.0, "y": 5.0},
        {"type": "building_toggled", "pid": 0, "id": 2, "enabled": False},
        {"type": "reloaded", "pid": 0, "id": 3, "what": "ammo", "x": 5.0, "y": 5.0},
        {"type": "reloaded", "pid": 0, "id": 3, "what": "scanner", "x": 5.0, "y": 5.0},
        {"type": "sold", "kind": "building"},                    # malformed: ignored
        {"type": "crush"},
    ]
    n0 = len(fx.particles)
    for ev in evs:
        fx.handle(ev)
    assert len(fx.particles) > n0 + 40
    assert fx.decals                                            # the crush splat
    for _ in range(int(3.0 / SIM_DT)):
        fx.update(SIM_DT)
    assert fx.sinkers == []                                    # the sold building sank
    screen = pygame.Surface((320, 240))
    fx.draw_decals(screen, 0, 0, screen.get_rect())
    fx.draw(screen, 0, 0, screen.get_rect())
    fx.clear()
    assert not fx.particles and not fx.sinkers


def test_sell_effect_sinks_the_building_sprite(bank):
    fx = Effects(seed=1, sprites=bank)
    fx.sell_building("raiders", "science_center", 96.0, 96.0)
    assert len(fx.sinkers) == 1
    shots = []
    for t in (0.05, 0.6, 1.2):
        while fx.time < t:
            fx.update(SIM_DT)
        s = pygame.Surface((200, 200))
        s.fill(BG)
        fx.draw(s, 0, 0, s.get_rect())
        shots.append(_changed(s, pygame.Rect(0, 0, 200, 200)))
    assert shots[0] > 3000 and shots[0] > shots[1] > shots[2]


def test_crush_leaves_a_splat_decal(bank):
    fx = Effects(seed=1, sprites=bank)
    fx.crush(100.0, 100.0)
    for _ in range(int(2.0 / SIM_DT)):
        fx.update(SIM_DT)
    s = pygame.Surface((200, 200))
    s.fill(BG)
    fx.draw_decals(s, 0, 0, s.get_rect())
    assert _count(s, pygame.Rect(88, 88, 24, 24), lambda c: c.r > c.g + 25) > 15


def test_sniper_shot_trail_and_intercept_flash(bank):
    fx = Effects(seed=1, sprites=bank)
    fx.handle({"type": "shot", "weapon": "sniper_rifle", "x": 20.0, "y": 100.0,
               "tx": 300.0, "ty": 60.0, "z": 0.0})
    assert any(p.kind == "trail" for p in fx.particles)
    s = pygame.Surface((320, 200))
    s.fill(BG)
    fx.draw(s, 0, 0, s.get_rect())
    bright = lambda c: sum(tuple(c)[:3]) > 600                      # noqa: E731
    assert _count(s, pygame.Rect(60, 60, 200, 50), bright) > 60
    fx.clear()
    fx.intercept(160.0, 100.0, 14.0, (100.0, 130.0, 12.0))
    s.fill(BG)
    fx.draw(s, 0, 0, s.get_rect())
    assert _count(s, pygame.Rect(140, 70, 40, 40), bright) > 20


def test_demolition_is_bigger_than_a_small_explosion(bank):
    def lit(fn):
        fx = Effects(seed=4, sprites=bank)
        fn(fx)
        for _ in range(int(0.3 / SIM_DT)):
            fx.update(SIM_DT)
        s = pygame.Surface((300, 300))
        s.fill(BG)
        fx.draw(s, 0, 0, s.get_rect())
        return _changed(s, s.get_rect())
    big = lit(lambda fx: fx.demolition(150.0, 180.0))
    small = lit(lambda fx: fx.explosion(150.0, 180.0, "small", 0.0))
    assert big > 2 * small


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_real_world_v3_scene_renders_fast(bank, faction):
    """Walls, science centers (one off), fortified armour with trophies, a
    sniper mark, recon, a scanner drop, heliport queue, field work and a
    sale with the real World; drawn every few ticks with Effects."""
    w = _arena(faction)
    for p in w.players:
        p.oil = 50000
    w.spawn_building(0, "power_plant", 1, 1)
    w.spawn_building(0, "power_plant", 1, 4)
    sc = w.spawn_building(0, "science_center", 4, 1)
    com = w.spawn_building(0, "com_station", 8, 1)
    pad = w.spawn_building(0, "heliport", 12, 1)
    sold = w.spawn_building(0, "barracks", 16, 1)
    for x in range(2, 9):
        w.spawn_building(0, "concrete_wall", x, 8)
    w.complete_research(0, "trophy_system")
    w.complete_research(0, "recon_drop")
    w.cmd_set_enabled(sc.id, False)
    ct = w.spawn_unit(0, "cannon_truck", _T(5), _T(11))
    hv = w.spawn_unit(0, "heavy", _T(9), _T(11))
    w.cmd_fortify([ct.id, hv.id], True)
    sn = w.spawn_unit(0, "sniper", _T(8), _T(14))
    helis = [w.spawn_unit(0, "light_heli", _T(14 + i), _T(6)) for i in range(2)]
    w.cmd_land([h.id for h in helis], pad.id)
    eng = w.spawn_unit(0, "engineer", _T(3), _T(14))
    bug = w.spawn_unit(0, "buggy", _T(4), _T(15))
    bug.hp = bug.max_hp * 0.5
    w.cmd_field_repair([eng.id], bug.id)
    fx = Effects(seed=1)
    wr = WorldRenderer(w, bank, StubTerrain(), fx)
    cam = camera(720, 560)
    screen = pygame.Surface((720, 560))
    seen = set()
    frames = 0
    t0 = time.perf_counter()
    for i in range(int(6 / SIM_DT)):
        if i == 10:
            assert w.cmd_mark(sn.id, _T(12), _T(14))
            assert w.cmd_recon(com.id, _T(16), _T(12))
        if i == 20 and faction == "coalition":     # the Raiders have no scanner
            assert w.drop_scanner(helis[1], _T(18), _T(15)) is not None
        if i == 40:
            assert w.cmd_sell(sold.id) > 0
        w.update(SIM_DT)
        for ev in w.drain_events():
            seen.add(ev["type"])
            fx.handle(ev)
        fx.update(SIM_DT)
        if i % 3 == 0:
            wr.draw(screen, cam, 0, {pad.id, ct.id, sn.id})
            frames += 1
    per_frame = (time.perf_counter() - t0) / frames
    assert {"mark", "recon", "sold", "fortify"} <= seen
    assert ("scanner_drop" in seen) == (faction == "coalition")
    assert ct.fortify_state == "fortified"
    # generous bound (sim + draw + effects); catches pathological per-frame costs
    assert per_frame < 0.25, per_frame
