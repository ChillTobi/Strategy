"""Whom the computer players attack first in a free-for-all (docs/ARCHITECTURE.md section 122)."""
import math

import pytest

from wasteland import custommap as cm
from wasteland.ai import AIController
from wasteland.settings import TILE
from wasteland.world import World


def targets(d, seed):
    """Each player's first target (player ids) on a hand-made map."""
    m = cm.MapSource.from_dict(d).build()
    n = len(d["starts"])
    w = World(seed, cm.size_name(d["size"]), _map=m, map_players=n, players=[
        {"faction": ("coalition", "raiders")[i % 2], "ai": i > 0, "difficulty": "hard"} for i in range(n)])
    out = []
    for i in range(n):
        x, y = AIController(w, i, "hard")._enemy_base()
        out.append(min(range(n), key=lambda j: math.hypot(m.start_positions[j][0] * TILE - x,
                                                          m.start_positions[j][1] * TILE - y)))
    return out


def shipped(name):
    return next(d for d in cm.shipped() if d["name"] == name)


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_everybody_gets_one_attacker_on_a_symmetric_map(seed):
    t = targets(shipped("Crown Mesa"), seed)
    assert sorted(t) == [0, 1, 2, 3] and all(a != i for i, a in enumerate(t))
    assert t == ([1, 2, 3, 0] if seed % 2 else [3, 0, 1, 2])


def test_a_clearly_nearer_enemy_still_comes_first():
    # Iron Strait: the neighbour on the same coast
    assert targets(shipped("Iron Strait"), 1) == targets(shipped("Iron Strait"), 2) == [2, 3, 0, 1]
