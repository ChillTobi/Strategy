"""Map generator 8 (docs/ARCHITECTURE.md section 102): oil in equal shares, rich fields and
the fairness check that keeps the best of several candidate maps."""
import math
import os
import threading
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data, mapfair, mapgen
from wasteland.mapgen import (BRIDGE, FAIR_ENOUGH, MOUNTAIN, OIL, ROAD, SAND, SCENERY_GROUND, WATER,
                              GameMap, OilField, candidate_count, candidate_score, fair_enough,
                              variant_seed)
from wasteland.settings import MAP_SIZES, RESOURCE_LEVELS, RESOURCE_RESERVE_MULT


def gen(seed, size, np_=2, variant=0, **kw):
    return GameMap.generate(seed, size, np_, generator=8, variant=variant, **kw)


def key(m):
    return (m.seed, m.variant, bytes(m.tiles), bytes(m.levels), bytes(m.ramps), bytes(m.rail),
            bytes(m.scenery), bytes(m.shallow), m.barrels, m.start_positions, m.heights,
            [(f.id, f.tiles, f.rich, f.deep, f.reserve, f.capacity, f.offshore, f.group)
             for f in m.oil_fields],
            [(lm.kind, lm.tx, lm.ty) for lm in m.landmarks], [b.tiles for b in m.bridges])


def groups(m):
    out = {}
    for f in m.land_fields():
        out.setdefault(f.group, []).append(f)
    return out


def middle(f):
    return f.tiles[0][0] + 1.0, f.tiles[0][1] + 1.0


def way(m, p, f):
    cx, cy = m.start_positions[p][0] + 1.5, m.start_positions[p][1] + 1.5
    x, y = middle(f)
    return math.hypot(x - cx, y - cy)


@pytest.fixture(autouse=True)
def fresh_cache():
    mapgen._VARIANTS.clear()
    yield
    mapgen._VARIANTS.clear()


# --------------------------------------------------------------------------- candidates
@pytest.mark.parametrize("args", [(5, "small", 2, "normal"), (6, "medium", 3, "high"),
                                  (7, "medium", 4, "islands")])
def test_the_same_arguments_give_the_same_map(args):
    seed, size, np_, water = args
    a = GameMap.generate(seed, size, np_, water=water, generator=8)
    mapgen._VARIANTS.clear()
    b = GameMap.generate(seed, size, np_, water=water, generator=8)
    assert key(a) == key(b)
    assert a.seed == seed


def test_a_save_rebuilds_the_chosen_variant_without_comparing(monkeypatch):
    maps = [GameMap.generate(s, "small", generator=8) for s in range(1, 9)]
    assert any(m.variant for m in maps)
    mapgen._VARIANTS.clear()
    monkeypatch.setattr(mapfair, "score", lambda m: pytest.fail("compared again"))
    for m in maps:
        d = m.to_dict()
        assert d["variant"] == m.variant and d["seed"] == m.seed
        assert key(GameMap.from_dict(d)) == key(m)


def test_the_choice_is_remembered_per_arguments(monkeypatch):
    calls = []
    real = mapfair.score
    monkeypatch.setattr(mapfair, "score", lambda m: calls.append(1) or real(m))
    a = GameMap.generate(4, "small", generator=8)
    first = len(calls)
    assert 1 <= first <= candidate_count(64, 2, "normal")
    assert key(GameMap.generate(4, 64, generator=8)) == key(a) and len(calls) == first
    # the resources change nothing about the choice, everything else does
    assert GameMap.generate(4, "small", generator=8, resources="high").variant == a.variant
    assert len(calls) == first
    GameMap.generate(4, "small", generator=8, map_type="open")
    assert len(calls) > first
    first = len(calls)
    GameMap.generate(4, "small", generator=7)           # (older generators never compare)
    assert len(calls) == first


def test_the_cache_is_bounded_and_takes_threads():
    c = mapgen._VariantCache(8)

    def work(t):
        for i in range(200):
            c.put((t, i), i)
            c.get((t, i - 1))

    ths = [threading.Thread(target=work, args=(t,)) for t in range(4)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert len(c._chosen) == 8
    c.put("a", 3)
    assert c.get("a") == 3 and c.get("b") is None


def test_the_fairest_candidate_is_kept():
    for seed, np_, size in ((1, 2, "small"), (2, 2, "small"), (3, 2, "small"), (1, 3, "medium")):
        m = GameMap.generate(seed, size, np_, generator=8)
        scores = []
        for k in range(candidate_count(MAP_SIZES[size], np_, "normal")):
            scores.append(candidate_score(gen(seed, size, np_, variant=k)))
            if min(scores) <= fair_enough(np_) or (
                    k - scores.index(min(scores)) >= mapgen.FAIR_PATIENCE
                    and min(scores) <= 2 * fair_enough(np_)):
                break
        assert m.variant == scores.index(min(scores))


@pytest.mark.parametrize("scores,built,kept", [
    ([50, 40, 45, 41, 42, 43, 1], 5, 1),                # three in a row without a better one
    ([50, 40, 45, 41, 39, 43, 1], 7, 6),
    ([90, 80, 85, 81, 82, 83, 81], 7, 1),               # ... but the best is poor
    ([50, 5, 1, 1, 1, 1, 1], 2, 1),                     # good enough
    ([30, 30, 30, 30, 1, 1, 1], 4, 0)])                 # (the first of equal ones)
def test_the_search_ends_early(monkeypatch, scores, built, kept):
    seen = []
    monkeypatch.setattr(mapgen, "FAIR_CANDIDATES", {"normal": {64: 7}})
    monkeypatch.setattr(GameMap, "_build", classmethod(
        lambda cls, *a, variant=0: seen.append(variant) or SimpleNamespace(variant=variant)))
    monkeypatch.setattr(mapgen, "candidate_score", lambda m: scores[m.variant])
    assert GameMap.generate(1, "small", generator=8).variant == kept
    assert seen == list(range(built))


def test_more_players_do_not_take_much_longer(monkeypatch):
    """Every start is compared with every other, so with more players no candidate is ever as
    even as with two: other limits (and never a time limit), so that the search ends."""
    assert [fair_enough(k) for k in range(1, 7)] == sorted(fair_enough(k) for k in range(1, 7))
    assert fair_enough(2) == FAIR_ENOUGH < fair_enough(3)
    built = []
    real = GameMap._build
    monkeypatch.setattr(GameMap, "_build", classmethod(
        lambda cls, *a, **kw: built.append(a[:3]) or real(*a, **kw)))
    for seed in range(1, 7):
        GameMap.generate(seed, "medium", 4, generator=8)
    assert len(built) <= 6 * 5                          # (all seven of each, before)


def test_the_resources_leave_the_land_as_it_is():
    """The variant is chosen with "mid" resources: "low" used to prefer the candidates without
    an expansion, the only ones of a small map that kept a rich field."""
    changed = 0
    for seed in range(1, 10):
        low, mid, high = (GameMap.generate(seed, "small", generator=8, resources=r)
                          for r in RESOURCE_LEVELS)
        changed += mid.variant > 0
        assert low.variant == mid.variant == high.variant
        assert low.start_positions == mid.start_positions == high.start_positions
        assert bytes(low.levels) == bytes(mid.levels) == bytes(high.levels)
        assert len(low.land_fields()) <= len(mid.land_fields()) <= len(high.land_fields())
        assert len(low.land_fields()) < len(high.land_fields())
        for m in (low, high):
            # (only the ground at the fields and the ways carved to them differ)
            same = sum(a == b for a, b in zip(m.tiles, mid.tiles))
            assert same > 0.93 * len(m.tiles)
            assert [f.tiles for f in m.oil_fields[:4]] == [f.tiles for f in mid.oil_fields[:4]]
    assert changed


def test_a_comparison_can_be_cancelled(monkeypatch):
    built = []
    real = GameMap._build
    monkeypatch.setattr(GameMap, "_build", classmethod(
        lambda cls, *a, **kw: built.append(1) or real(*a, **kw)))
    seed = next(s for s in range(1, 30) if GameMap.generate(s, "small", generator=8).variant >= 2)
    whole = key(GameMap.generate(seed, "small", generator=8))
    mapgen._VARIANTS.clear()
    for after in (0, 1, 2):
        built.clear()
        with pytest.raises(mapgen.GenerationCancelled):
            GameMap.generate(seed, "small", generator=8, cancelled=lambda: len(built) >= after)
        assert len(built) == after and not mapgen._VARIANTS._chosen
    # ... also before the last step, the map with the wanted resources
    built.clear()
    GameMap.generate(seed, "small", generator=8, resources="low")
    last = len(built) - 1
    mapgen._VARIANTS.clear()
    built.clear()
    with pytest.raises(mapgen.GenerationCancelled):
        GameMap.generate(seed, "small", generator=8, resources="low",
                         cancelled=lambda: len(built) >= last)
    assert not mapgen._VARIANTS._chosen
    assert key(GameMap.generate(seed, "small", generator=8, cancelled=lambda: False)) == whole


def test_variant_seeds():
    assert variant_seed(77, 0) == 77
    assert len({variant_seed(77, k) for k in range(20)}) == 20
    assert variant_seed(77, 3) == variant_seed(77, 3) != variant_seed(78, 3)
    a, b = gen(9, "small", variant=2), gen(variant_seed(9, 2), "small")
    assert bytes(a.tiles) == bytes(b.tiles) and a.barrels == b.barrels
    assert [f.deep for f in a.oil_fields] == [f.deep for f in b.oil_fields]
    before = [f.deep for f in a.oil_fields]
    mapgen.mark_deep_fields(a)                          # (the same once the seed is set back)
    assert [f.deep for f in a.oil_fields] == before


# --------------------------------------------------------------------------- oil
@pytest.mark.parametrize("size,np_", [("small", 2), ("medium", 2), ("medium", 3), ("medium", 4),
                                      ("large", 5), ("large", 6), ("huge", 4), ("giant", 2)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_home_and_expansion_fields_are_equally_far_for_everybody(size, np_, seed):
    m = gen(seed, size, np_)
    f = m.oil_fields
    for j in range(2):                                  # (ring starts: rounded to whole tiles)
        ds = [way(m, p, f[2 * p + j]) for p in range(np_)]
        assert max(ds) - min(ds) < (0.01 if np_ in (2, 4) else 1.5)
        assert 6.0 <= min(ds) and max(ds) <= 13.5
        assert all(f[2 * p + j].group == -1 for p in range(np_))
    exp = groups(m).get(0)
    if exp and not exp[0].rich:
        assert len(exp) == np_
        lo, hi = {"small": (15, 22), "medium": (19, 27)}.get(size, (20, 30))
        for p in range(np_):
            assert lo <= way(m, p, exp[p]) <= hi
            assert way(m, p, exp[p]) == min(way(m, q, exp[p]) for q in range(np_))


@pytest.mark.parametrize("size,lo,hi", [("small", 6, 8), ("medium", 8, 10), ("large", 10, 13),
                                        ("huge", 12, 16), ("giant", 16, 19)])
def test_more_fields_on_bigger_maps(size, lo, hi):
    for seed in (1, 2, 3):
        m = gen(seed, size)
        assert lo <= len(m.land_fields()) <= hi
        assert 1 <= sum(f.rich for f in m.oil_fields) <= 3


@pytest.mark.parametrize("size,np_", [("medium", 3), ("medium", 4), ("large", 5), ("large", 6),
                                      ("huge", 3), ("giant", 6)])
def test_mid_map_fields_per_player(size, np_):
    for seed in (1, 2):
        m = gen(seed, size, np_)
        assert len(m.land_fields()) - 2 * np_ >= 1.5 * np_


def test_rich_fields_are_contested_and_hold_more():
    n = MAP_SIZES["medium"]
    for res in RESOURCE_LEVELS:
        m = gen(3, "medium", resources=res)
        rich = [f for f in m.oil_fields if f.rich]
        assert rich
        plain = data.OIL_FIELD_RESERVE * RESOURCE_RESERVE_MULT[res]
        assert all(f.reserve == f.capacity == plain * (data.RICH_FIELD_RESERVE_MULT if f.rich else 1)
                   for f in m.land_fields())
        for f in rich:
            x, y = middle(f)
            assert math.hypot(x - n / 2, y - n / 2) < 0.25 * n
            a, b = way(m, 0, f), way(m, 1, f)
            assert abs(a - b) <= 0.12 * max(a, b) + 2
    # no rig stands in the radiation of the plant
    for np_ in (2, 3, 4, 5, 6):
        m = gen(4, "large", np_)
        plant = [lm for lm in m.landmarks if lm.kind == "nuclear"]
        for f in m.oil_fields:
            for lm in plant:
                (x, y), (cx, cy) = middle(f), lm.centre()
                assert math.hypot(x - cx, y - cy) > lm.radius
        # everybody has the nearest one equally far
        near = [min(way(m, p, f) for f in m.oil_fields if f.rich) for p in range(np_)]
        assert max(near) - min(near) <= 5.0


@pytest.mark.parametrize("size,np_,water", [("small", 2, "normal"), ("medium", 4, "normal"),
                                            ("medium", 2, "high"), ("large", 6, "normal"),
                                            ("large", 2, "islands"), ("huge", 3, "normal")])
def test_low_mid_high(size, np_, water):
    for seed in (1, 2):
        low, mid, high = (gen(seed, size, np_, water=water, resources=r) for r in RESOURCE_LEVELS)
        a, b, c = (len(m.land_fields()) for m in (low, mid, high))
        assert 2 * np_ <= a <= b <= c and a < c
        assert sum(f.capacity for f in low.oil_fields) < sum(f.capacity for f in mid.oil_fields) \
            < sum(f.capacity for f in high.oil_fields)
        # the terrain and the first fields stay
        assert low.start_positions == high.start_positions
        first = [[f.tiles for f in m.oil_fields[:3 * np_]] for m in (low, high)]
        assert first[0] == first[1]


@pytest.mark.parametrize("size,np_,water", [("small", 2, "normal"), ("small", 2, "high"),
                                            ("small", 2, "lakes"), ("medium", 3, "normal"),
                                            ("medium", 4, "normal"), ("large", 5, "high")])
def test_a_crater_keeps_its_rich_oil_on_low(size, np_, water):
    for seed in (1, 2, 4):
        low, mid = (gen(seed, size, np_, water=water, map_type="crater", resources=r)
                    for r in ("low", "mid"))
        rich = [f.tiles for f in low.oil_fields if f.rich]
        # (the "great" lake may fill the crater: no land for them)
        assert rich or mid.water_layout == "great"
        assert rich == [f.tiles for f in mid.oil_fields if f.rich]
        assert len(low.land_fields()) <= len(mid.land_fields())
        assert sum(f.capacity for f in low.oil_fields) < sum(f.capacity for f in mid.oil_fields)
        assert {f.group for f in low.land_fields()} == {-1} | set(range(max(
            f.group for f in low.land_fields()) + 1))


@pytest.mark.parametrize("np_", [2, 3, 4, 6])
def test_deep_fields_are_shared_out_in_groups(np_):
    for seed in (1, 2, 3):
        m = gen(seed, "large", np_)
        home = m.oil_fields[:2 * np_]
        assert len({f.id % 2 for f in home if f.deep}) == 1
        assert sum(f.deep for f in home) == np_
        for k, g in groups(m).items():
            if k >= 0:
                assert len({f.deep for f in g}) == 1
                assert len({f.rich for f in g}) == 1


@pytest.mark.parametrize("water", ["normal", "high", "lakes", "islands"])
@pytest.mark.parametrize("size,np_", [("small", 2), ("medium", 3), ("medium", 4), ("large", 2),
                                      ("large", 5), ("large", 6)])
def test_every_field_can_be_reached_and_built_on(water, size, np_):
    m = gen(11, size, np_, water=water)
    assert len(m.start_positions) == np_
    assert [f.id for f in m.oil_fields] == list(range(len(m.oil_fields)))
    g = mapfair.Grid(m)
    ways = [g.ways(g.at(x + 1, y + 1)) for x, y in m.start_positions]
    seen = set()
    for f in m.land_fields():
        assert f.rig_spots and all(m.tile(x, y) == OIL for x, y in f.tiles)
        assert not seen & set(f.tiles)
        seen |= set(f.tiles)
        reach = [w[g.at(*f.tiles[0])] < mapfair.INF for w in ways]
        if water != "islands":
            assert all(reach)
        elif m.island_at(*f.tiles[0]) in {m.island_at(x + 1, y + 1) for x, y in m.start_positions}:
            assert sum(reach) == 1
    for p in range(np_):
        assert all(ways[p][g.at(*f.tiles[0])] < mapfair.INF for f in m.oil_fields[2 * p:2 * p + 2])
    if water == "islands":                              # the same number for every player
        isles = [m.island_at(*f.tiles[0]) for f in m.land_fields()]
        home = [isles.count(m.island_at(x + 1, y + 1)) for x, y in m.start_positions]
        assert len(set(home)) == 1 and home[0] >= 2


# --------------------------------------------------------------------------- the score
def hand_made(n=64, wall=None, second_gap=True):
    """Two starts in opposite corners, everything turned half way round the centre."""
    m = GameMap(n, n)
    m.generator = 8
    m.tiles[:] = bytes([SAND]) * (n * n)
    m.start_positions = [(8, 8), (n - 11, n - 11)]
    spots = [(20, 8), (8, 20), (26, 14), (31, 31)]
    spots = spots[:3] + [(n - 2 - x, n - 2 - y) for x, y in spots[:3]] + spots[3:]
    if wall is not None:
        spots.pop()                                     # (the rich one lies where the wall goes)
    for k, (x, y) in enumerate(spots):
        tiles = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
        for a, b in tiles:
            m.tiles[b * n + a] = OIL
        m.oil_fields.append(OilField(k, x, y, tiles))
    if wall is None:
        m.oil_fields[-1].rich = True
    else:
        for x in range(n):                              # a diagonal wall with one or two gaps
            for y in range(n):
                if abs(x + y - (n - 1)) <= 2 and not (x < 6 or (second_gap and x > n - 7)):
                    m.tiles[y * n + x] = wall
    m.index_fields()
    return m


def test_a_perfectly_symmetric_map_scores_nothing():
    m = hand_made()
    r = mapfair.report(m)
    assert set(r["gaps"].values()) == {0}
    assert r["routes"] == {(0, 1): 2} and r["score"] == mapfair.score(m) == 0
    assert isinstance(mapfair.score(m), int)


def test_every_disadvantage_counts():
    n = 64
    m = hand_made()
    for y in range(4, 20):                              # a lake on the building ground of one
        for x in range(4, 8):
            m.tiles[y * n + x] = WATER
    assert mapfair.report(m)["gaps"]["room"] > 0 and mapfair.score(m) > 0
    m = hand_made()
    for x in range(12, 16):                             # a ridge on the way to a home field
        for y in range(3, 14):
            m.tiles[y * n + x] = MOUNTAIN
    r = mapfair.report(m)
    assert r["home"][0] > r["home"][1] and r["gaps"]["home"] > 0
    m = hand_made()
    for x in range(12, 60):                             # a road is a shorter way
        m.tiles[9 * n + x] = ROAD
    assert mapfair.report(m)["home"][0] < mapfair.report(m)["home"][1]


def test_routes():
    assert mapfair.count_routes(hand_made(), 0, 1) >= 2
    two = hand_made(wall=MOUNTAIN)
    assert mapfair.count_routes(two, 0, 1) == 2
    one = hand_made(wall=MOUNTAIN, second_gap=False)
    assert mapfair.count_routes(one, 0, 1) == 1
    assert mapfair.report(one)["routes"] == {(0, 1): 1}
    assert mapfair.score(one) >= mapfair.ROUTE_PENALTY
    sea = hand_made(wall=WATER)
    for y in range(64):
        for x in range(64):
            if abs(x + y - 63) <= 2:
                sea.tiles[y * 64 + x] = WATER
    assert mapfair.count_routes(sea, 0, 1) == 0
    assert mapfair.report(sea)["routes"] == {}
    sea.tiles[32 * 64 + 31] = BRIDGE
    assert mapfair.count_routes(sea, 0, 1) == 0         # (one tile does not span it)


def test_a_field_nobody_can_drive_to_is_found():
    m = hand_made()
    assert mapfair.cut_off(m) == 0
    for d in range(-2, 4):                              # a pocket round one field
        for x, y in ((26 + d, 12), (26 + d, 17), (24, 14 + d), (29, 14 + d)):
            m.tiles[y * 64 + x] = MOUNTAIN
    assert mapfair.cut_off(m) == 1
    # ... with a way in, but through another field, which nobody can cross
    m.tiles[15 * 64 + 24] = OIL
    m.oil_fields.append(OilField(9, 24, 15, [(24, 15)]))
    assert mapfair.score(m) < 200 and mapfair.cut_off(m) == 1
    before = candidate_score(m)
    m.tiles[13 * 64 + 24] = SAND
    assert mapfair.cut_off(m) == 0 and candidate_score(m) < before - 5000
    m.water = "islands"                                 # (there it is no fault)
    for x in range(64):
        m.tiles[32 * 64 + x] = WATER
    assert mapfair.cut_off(m) > 0 and candidate_score(m) < 5000
    assert mapfair.cut_off(hand_made(wall=MOUNTAIN, second_gap=False)) == 0


def test_islands_compare_what_there_is():
    for np_ in (2, 4):
        r = mapfair.report(gen(5, "medium", np_, water="islands"))
        assert r["routes"] == {} and r["gaps"]["enemies"] == 0
        assert r["gaps"]["home"] < 100


def test_step_costs_follow_the_speed_of_the_ground():
    m = gen(2, "medium", water="high")
    # (scenery only ever lies on open ground: GameMap.speed_mult ignores it elsewhere)
    m.scenery[:] = bytes((i // 7) % 4 if t in SCENERY_GROUND else 0 for i, t in enumerate(m.tiles))
    assert len(set(m.scenery)) == 4
    g = mapfair.Grid(m)
    for y in range(m.height):
        for x in range(m.width):
            c = g.straight[g.at(x, y)]
            assert (c > 0) == m.ground_passable(x, y)
            if c:
                assert c == int(10 / m.speed_mult(x, y) + 0.5)
                assert g.diag[g.at(x, y)] == int(14 / m.speed_mult(x, y) + 0.5)


def test_ways_match_a_plain_dijkstra():
    import heapq
    m = gen(3, "small")
    g = mapfair.Grid(m)
    sx, sy = m.start_positions[0]
    src = (sx + 1, sy + 1)
    best = {src: 0}
    q = [(0, src)]
    while q:
        d, (x, y) = heapq.heappop(q)
        if d > best[(x, y)]:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                a, b = x + dx, y + dy
                if not (dx or dy) or not m.ground_passable(a, b) or not (
                        m.ground_passable(a, y) and m.ground_passable(x, b)):
                    continue
                e = d + (g.diag if dx and dy else g.straight)[g.at(a, b)]
                if e < best.get((a, b), 1 << 30):
                    best[(a, b)] = e
                    heapq.heappush(q, (e, (a, b)))
    dist = g.ways(g.at(*src))
    for y in range(m.height):
        for x in range(m.width):
            assert dist[g.at(x, y)] == best.get((x, y), mapfair.INF)
    ex, ey = m.start_positions[1]
    path = g.path(dist, g.at(ex + 1, ey + 1))
    assert path[-1] == g.at(*src) and len(path) > 20


@pytest.mark.parametrize("size,seeds", [("small", 10), ("medium", 6), ("large", 3)])
def test_maps_are_fair(size, seeds):
    home, room = [], []
    for s in range(1, seeds + 1):
        r = mapfair.report(GameMap.generate(s, size, generator=8))
        home.append(r["gaps"]["home"])
        room.append(r["gaps"]["room"])
        assert r["gaps"]["third"] <= 25
    assert sorted(home)[seeds // 2] <= 8 and max(home) <= 25
    assert sorted(room)[seeds // 2] <= 12


def test_high_water_keeps_its_offshore_fields():
    """The land fields leave room for the offshore basins."""
    for size, np_ in (("small", 2), ("medium", 2), ("medium", 4), ("large", 6)):
        for seed in (1, 6):
            assert len(gen(seed, size, np_, water="high").sea_fields) >= np_


def test_no_oil_field_lies_in_the_radiation_of_the_plant():
    """The plant may have to leave the exact centre, once towards a rich field: nobody could build
    a rig there.  The check keeps another candidate."""
    args = (1841100133, "large", 6, "mid", "crater", "lakes")
    first = GameMap.generate(*args, generator=8, variant=0)
    assert mapfair.in_radiation(first) == 1
    assert mapgen.candidate_score(first) >= mapgen.CUT_OFF_PENALTY
    assert mapfair.in_radiation(GameMap.generate(*args, generator=8)) == 0
