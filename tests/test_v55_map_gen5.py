"""Map generator 5 (section 55): fewer landmarks, bridges only where they save
a real detour, railways routed from end to end.  Generator 4 maps stay as
they were (pinned below)."""
import hashlib
import math
import time
from collections import Counter

import pytest

from wasteland.mapgen import (_N4, _PASSABLE_LUT, _WATER_SURFACE_LUT, AIRPORT_MIN_SIZE_V5, BRIDGE,
                              BRIDGE_DETOUR_MULT, BRIDGE_DETOUR_SLACK, BRIDGE_MIN_WATER, CLIFF,
                              GENERATOR_VERSION, LANDMARK_BUDGET_V5, LANDMARK_GROUPS_V5, OIL,
                              RAIL_START_KEEP, RAMP, WATER, GameMap, landmark_layout)
from wasteland.settings import MAP_SIZES


def _gen(seed, size, np_=2, map_type="mixed", water="normal", generator=5):
    return GameMap.generate(seed, size, np_, map_type=map_type, water=water, generator=generator)


#: a sample over sizes, player counts and water levels
SAMPLE = [(1, "small", 2, "mixed", "normal"), (2, "small", 2, "open", "high"),
          (3, "medium", 2, "mountain", "normal"), (1, "medium", 4, "mixed", "high"),
          (2, "medium", 2, "mixed", "lakes"), (4, "large", 3, "open", "normal"),
          (2, "large", 3, "mixed", "high"), (3, "huge", 4, "mixed", "lakes"),
          (1, "huge", 4, "open", "high"), (2, "giant", 6, "mixed", "normal"),
          (3, "giant", 2, "mixed", "high"), (5, "medium", 4, "open", "islands")]


@pytest.fixture(scope="module")
def maps():
    return {case: _gen(*case) for case in SAMPLE}


def test_new_games_use_generator_5():
    assert GENERATOR_VERSION >= 5           # (6: connected lakes, section 67)
    m = _gen(3, "medium", 2, generator=5)
    assert m.generator == 5 and m.to_dict()["generator"] == 5


# ---------------------------------------------------------------------------
# 1. fewer landmarks
# ---------------------------------------------------------------------------

def test_landmark_counts_keep_the_generator_5_budget(maps):
    for (seed, size, np_, mt, water), m in maps.items():
        n = m.width
        k = 2 if np_ in (1, 2) else np_
        kinds = Counter(lm.kind for lm in m.landmarks)
        assert kinds["nuclear"] <= 1
        others = {kd: c for kd, c in kinds.items() if kd not in ("nuclear", "station")}
        # one symmetric group per kind at most, every group complete
        assert all(c == k for c in others.values()), (seed, size, kinds)
        assert len(others) <= LANDMARK_GROUPS_V5[n], (seed, size, kinds)
        if n < AIRPORT_MIN_SIZE_V5:
            assert "airport" not in others
        total = sum(c for kd, c in kinds.items() if kd != "nuclear")
        # the budget (stations count), bar the first group of a medium+ map
        assert total <= max(LANDMARK_BUDGET_V5[n], kinds["station"] + k), (seed, size, kinds)
        if n >= 96:
            assert others, (seed, size, "a medium or bigger map keeps a compound group")


def test_two_player_maps_get_about_half_the_compounds_of_generator_4():
    for seed in (1, 2):
        for size in ("medium", "large", "giant"):
            old = _gen(seed, size, 2, generator=4)
            new = _gen(seed, size, 2)
            count = lambda m: sum(1 for lm in m.landmarks if lm.kind not in ("nuclear", "station"))
            assert count(new) <= max(2, count(old) * 0.6), (seed, size, count(old), count(new))
            assert max(Counter(lm.kind for lm in new.landmarks
                               if lm.kind not in ("nuclear", "station")).values() or [0]) <= 2


# ---------------------------------------------------------------------------
# 2. bridges only where they make sense
# ---------------------------------------------------------------------------

def _ground_dist(m, a, b):
    n = m.width
    t = m.tiles
    src, goal = a[1] * n + a[0], b[1] * n + b[0]
    seen = {src: 0}
    frontier = [src]
    while frontier:
        nxt = []
        for i in frontier:
            if i == goal:
                return seen[i]
            x, y = i % n, i // n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                if ok and j not in seen and _PASSABLE_LUT[t[j]]:
                    seen[j] = seen[i] + 1
                    nxt.append(j)
        frontier = nxt
    return math.inf


def _water_sizes(m):
    n = m.width
    t = m.tiles
    comp = [-1] * (n * n)
    sizes = []
    for s in range(n * n):
        if comp[s] >= 0 or not _WATER_SURFACE_LUT[t[s]]:
            continue
        comp[s] = len(sizes)
        st, k = [s], 0
        while st:
            i = st.pop()
            k += 1
            x, y = i % n, i // n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                if ok and comp[j] < 0 and _WATER_SURFACE_LUT[t[j]]:
                    comp[j] = comp[s]
                    st.append(j)
        sizes.append(k)
    return comp, sizes


def _check_bridges(m):
    n = m.width
    comp, sizes = _water_sizes(m)
    groups = {}
    for b in m.bridges:
        groups.setdefault(b.group if b.group >= 0 else ("single", b.id), []).append(b)
    for copies in groups.values():
        saved = {}
        for b in copies:
            for x, y in b.tiles:
                saved[(x, y)] = m.tiles[y * n + x]
                m.tiles[y * n + x] = WATER
        try:
            needed = False
            for b in copies:
                x, y = b.tiles[0]
                body = sizes[comp[y * n + x]]
                d = _ground_dist(m, *b.ends)
                limit = BRIDGE_DETOUR_MULT * b.span + BRIDGE_DETOUR_SLACK
                if d == math.inf or (d > limit and body >= BRIDGE_MIN_WATER):
                    needed = True
            assert needed, (copies, "a bridge that saves no real detour")
        finally:
            for (x, y), tt in saved.items():
                m.tiles[y * n + x] = tt


def test_every_generator_5_bridge_saves_a_real_detour(maps):
    for case, m in maps.items():
        _check_bridges(m)
        for b in m.bridges:
            assert all(m.tiles[y * m.width + x] == BRIDGE for x, y in b.tiles)


def test_pointless_bridges_are_dropped_but_rivers_stay_bridged():
    dropped = 0
    for seed in (1, 2, 3, 4):
        for size, np_ in (("medium", 2), ("large", 3)):
            for water in ("normal", "high", "lakes"):
                old = _gen(seed, size, np_, water=water, generator=4)
                new = _gen(seed, size, np_, water=water)
                assert len(new.bridges) <= len(old.bridges)
                dropped += len(old.bridges) - len(new.bridges)
                if water == "high":
                    assert any(b.kind == "river" for b in new.bridges), (seed, size)
    assert dropped > 0


def test_starts_and_fields_stay_joined(maps):
    for case, m in maps.items():
        if case[4] == "islands":
            continue
        n = m.width
        reach = bytearray(n * n)
        sx, sy = m.start_positions[0]
        st = [(sy + 1) * n + sx + 1]
        reach[st[0]] = 1
        while st:
            i = st.pop()
            x, y = i % n, i // n
            for j, ok in ((i - 1, x > 0), (i + 1, x < n - 1), (i - n, y > 0), (i + n, y < n - 1)):
                if ok and not reach[j] and _PASSABLE_LUT[m.tiles[j]]:
                    reach[j] = 1
                    st.append(j)
        for px, py in m.start_positions:
            assert reach[(py + 1) * n + px + 1], case
        for f in m.oil_fields:
            if f.offshore:
                continue
            x, y = f.tiles[0]
            assert any(reach[(y + dy) * n + x + dx] for dx in (-1, 0, 1, 2) for dy in (-1, 0, 1, 2)
                       if 0 <= x + dx < n and 0 <= y + dy < n), (case, f.id)


# ---------------------------------------------------------------------------
# 3. railways with two meaningful ends
# ---------------------------------------------------------------------------

def _in_rect(lm, x, y, pad=1):
    return lm.tx - pad <= x < lm.tx + lm.w + pad and lm.ty - pad <= y < lm.ty + lm.h + pad


def _check_rails(m):
    n = m.width
    owner = {}
    for k, run in enumerate(m.rails):
        assert len(set(run)) == len(run)
        for (ax, ay), (bx, by) in zip(run, run[1:]):
            assert abs(ax - bx) + abs(ay - by) == 1, "a run is 4-connected"
        for q in run:
            owner[q] = k
    ends_ok = []
    for k, run in enumerate(m.rails):
        for x, y in (run[0], run[-1]):
            edge = x in (0, n - 1) or y in (0, n - 1)
            lm = any(_in_rect(lm, x, y) for lm in m.landmarks if lm.kind in ("station", "nuclear"))
            junction = any(owner.get((x + dx, y + dy), k) != k for dx, dy in _N4)
            ends_ok.append(edge or lm or junction)
            assert edge or lm or junction, ("a railway ends in the open", k, (x, y))
    for (x, y), _k in owner.items():
        i = y * n + x
        assert m.rail[i]
        assert m.tiles[i] not in (WATER, BRIDGE, OIL, CLIFF, RAMP)
        assert not m.levels[i]
        assert min(math.hypot(x + 0.5 - sx - 1, y + 0.5 - sy - 1)
                   for sx, sy in m.start_positions) >= RAIL_START_KEEP - 1.5
    assert sum(m.rail) == len(owner)
    # stations sit on a line: their whole track row is railway
    for lm in m.landmarks:
        if lm.kind != "station":
            continue
        rx, ry, rw, rh = landmark_layout("station", n, lm.orient)["rail"]
        for y in range(lm.ty + ry, lm.ty + ry + rh):
            for x in range(lm.tx + rx, lm.tx + rx + rw):
                assert m.rail[y * n + x], ("station off the line", lm.id)
    return ends_ok


def test_every_rail_run_has_two_meaningful_ends(maps):
    for case, m in maps.items():
        _check_rails(m)
        if case[4] == "islands":
            assert not m.rails and not any(m.rail)
        # a few lines, not a scatter of fragments
        assert len(m.rails) <= max(1, sum(1 for lm in m.landmarks if lm.kind == "station"), 6)


def _sharp_turns(run, w=4):
    """Turns of more than 50 degrees between successive ``w``-tile chords
    (a 45 degree staircase has none; a zig-zag one at every chord)."""
    ch = [(run[k + w][0] - run[k][0], run[k + w][1] - run[k][1])
          for k in range(0, len(run) - w, w)]
    out = 0
    for a, b in zip(ch, ch[1:]):
        d = abs((math.atan2(a[1], a[0]) - math.atan2(b[1], b[0]) + math.pi) % math.tau - math.pi)
        out += d > math.radians(50)
    return out


def test_railways_are_long_lines_with_gentle_turns(maps):
    lines = 0
    for case, m in maps.items():
        for run in m.rails:
            if len(run) <= 12:
                continue
            lines += 1
            assert _sharp_turns(run) <= 2 + len(run) // 60, (case, len(run))
    assert lines >= 10


def test_old_generator_rail_fragments_are_gone():
    """Generator 4 cut its spokes into pieces at water, oil and plateaus;
    generator 5 routes them round: fewer, longer runs."""
    old_runs = new_runs = 0
    for seed in (1, 2, 3):
        for size, np_, water in (("medium", 2, "high"), ("large", 3, "lakes"),
                                 ("huge", 4, "normal")):
            old_runs += len(_gen(seed, size, np_, water=water, generator=4).rails)
            new = _gen(seed, size, np_, water=water)
            new_runs += len(new.rails)
            _check_rails(new)
    assert new_runs < old_runs


# ---------------------------------------------------------------------------
# generator 4 unchanged, determinism, save / load
# ---------------------------------------------------------------------------

def _fp(m):
    extra = repr(([(lm.kind, lm.tx, lm.ty, lm.w, lm.h, lm.orient, lm.group) for lm in m.landmarks],
                  [list(r) for r in m.rails],
                  [(b.tiles, b.ends, b.kind, b.high, b.group) for b in m.bridges]))
    return hashlib.md5(bytes(m.tiles)).hexdigest(), hashlib.md5(extra.encode()).hexdigest()[:16]


#: generator 4 maps with their landmarks, railways and bridges, recorded
#: before generator 5 came in (they must never change: saves regenerate)
GEN4 = [
    ((1, "medium", 2, "mixed", "normal"), ("739a1fa62f4fe4df67b38e5ad043dcf4", "629d5b04e3372d8c")),
    ((2, "large", 3, "open", "high"), ("85693daba23ada37e9c83251c1f8d663", "8400e663d4983074")),
    ((3, "huge", 4, "mountain", "lakes"), ("7a47bff1f63c98b85b10b8ae0416f2a8", "22a99ff0fe26460d")),
    ((5, "giant", 6, "mixed", "high"), ("c24e2d9641c714d9dc0ce13d5c093b18", "ce863394d5844f8a")),
    ((4, "small", 2, "open", "islands"), ("998a25feb555f897a6623a6b13ac59ec", "67afbd04ef967122")),
]


@pytest.mark.parametrize("case,want", GEN4)
def test_generator_4_maps_are_unchanged(case, want):
    assert _fp(_gen(*case, generator=4)) == want


def test_generator_5_is_deterministic():
    a = _gen(7, "large", 3, "mixed", "high")
    b = _gen(7, "large", 3, "mixed", "high")
    assert _fp(a) == _fp(b)


def test_generator_5_map_dict_round_trip():
    m = _gen(2, "medium", 4, "mixed", "high")
    d = m.to_dict()
    assert d["generator"] == 5
    r = GameMap.from_dict(d)
    assert _fp(r) == _fp(m) and r.rail == m.rail


def test_generator_5_game_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    from wasteland import saveload
    from wasteland.world import World
    w = World(4, "small", fog_of_war=False, water="high", generator=5)
    assert w.map.generator == 5
    path = saveload.save_game(str(tmp_path / "gen5.json"), w)
    w2, _ais, _meta = saveload.load_game(path)
    assert w2.map.generator == 5 and _fp(w2.map) == _fp(w.map)


def test_generator_5_giant_map_generation_time():
    t = time.perf_counter()
    m = _gen(2, "giant", 6, "mixed", "high")
    assert time.perf_counter() - t < 5.0
    assert MAP_SIZES["giant"] == m.width
