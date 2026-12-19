"""The AI uses the main building's garrison, hidden bulldozer and DETECTOR (section 23)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland.ai import AIController
from tests.test_v3_air import arena, run, T


def setup(w):
    hq = w.spawn_building(1, "main_building", 30, 30)          # Raiders (AI side)
    w.spawn_building(0, "main_building", 80, 80)               # keeps the other side alive
    ai = AIController(w, 1, "hard")
    ai.update(0.0) if hasattr(ai, "update") else None
    return hq, ai


def test_ai_garrisons_the_main_building_and_hides_a_bulldozer_when_attacked():
    w = arena()
    hq, ai = setup(w)
    men = [w.spawn_unit(1, "soldier", hq.x + (i - 2) * 24, hq.y + 3 * T(1)) for i in range(4)]
    dz = w.spawn_unit(1, "bulldozer", hq.x - 3 * T(1), hq.y + 3 * T(1))
    foe = w.spawn_unit(0, "heavy", hq.x - 2 * T(1), hq.y + 6 * T(1))
    foe.hold_fire = True
    for _ in range(20 * 30):
        w.update(1 / 30)
        ai.update(1 / 30)
        if len(hq.passengers) >= 5:
            break
    inside = [p for p in hq.passengers if p.is_infantry]
    assert len(inside) >= 3
    assert any(not p.is_infantry for p in hq.passengers)
    assert ai.hq_garrisons >= 3 and ai.dozer_hides == 1


def test_ai_comes_out_again_when_it_is_quiet():
    w = arena()
    hq, ai = setup(w)
    men = [w.spawn_unit(1, "soldier", hq.x + (i - 1) * 24, hq.y + 3 * T(1)) for i in range(3)]
    foe = w.spawn_unit(0, "heavy", hq.x + 6 * T(1), hq.y + 4 * T(1))
    foe.hold_fire = True
    for _ in range(15 * 30):
        w.update(1 / 30)
        ai.update(1 / 30)
    assert hq.passengers
    w.kill(foe, 1)
    for _ in range(40 * 30):
        w.update(1 / 30)
        ai.update(1 / 30)
    assert not hq.passengers and hq.alive


def test_ai_fires_the_detector_at_an_unseen_attacker():
    w = arena()
    hq, ai = setup(w)
    sn = w.spawn_unit(0, "sniper", hq.x + 8 * T(1), hq.y)
    victim = w.spawn_unit(1, "soldier", hq.x, hq.y + 2 * T(1))
    victim.hp = victim.max_hp = 600.0           # survives the first shots (the AI sees the hit)
    for _ in range(30 * 30):
        w.update(1 / 30)
        ai.update(1 / 30)
        if ai.detections:
            break
    assert ai.detections >= 1


# ---------------------------------------------------------------- oil reservoirs (AI)
def _eco(w):
    """Raiders AI with a refinery, a rig and a bulldozer; far from the enemy."""
    from wasteland.ai import AIController
    for r, x, y in (("main_building", 30, 30), ("refinery", 36, 30), ("oil_rig", 40, 36),
                    ("power_plant", 30, 36)):
        w.spawn_building(1, r, x, y)
    w.spawn_building(0, "main_building", 80, 80)
    w.spawn_unit(1, "bulldozer", 33 * 64, 34 * 64)
    return AIController(w, 1, "hard")


def test_ai_builds_a_reservoir_when_the_storage_is_full():
    w = arena()
    ai = _eco(w)
    w.players[1].oil = w.oil_capacity(1)        # full: income would be lost
    w.time = 400.0
    own = [b for b in w.buildings_of(1) if b.alive]
    c = ai._role_counts(own)
    assert ai._reservoir_wanted(c)
    # cheap and income is lost, so it counts as essential: next once the core exists
    for r, x, y in (("barracks", 24, 30), ("vehicle_factory", 24, 36)):
        w.spawn_building(1, r, x, y)
    ai._rig_candidate = lambda *a, **k: None
    own = [b for b in w.buildings_of(1) if b.alive]
    assert ai._next_build(own) == "oil_reservoir"


def test_ai_builds_no_reservoir_with_room_left_or_too_early():
    w = arena()
    ai = _eco(w)
    own = [b for b in w.buildings_of(1) if b.alive]
    w.time = 400.0
    w.players[1].oil = 500.0
    assert not ai._reservoir_wanted(ai._role_counts(own))
    w.players[1].oil = w.oil_capacity(1)
    w.time = 100.0
    assert not ai._reservoir_wanted(ai._role_counts(own))


def test_ai_reservoir_limit_and_spot():
    w = arena()
    ai = _eco(w)
    w.time = 400.0
    own = [b for b in w.buildings_of(1) if b.alive]
    spot = ai._find_spot("oil_reservoir", own)
    assert spot is not None
    hq = [b for b in own if b.role == "main_building"][0]
    assert ((spot[0] * 64 - hq.x) ** 2 + (spot[1] * 64 - hq.y) ** 2) ** .5 < 25 * 64
    for i in range(3):
        w.spawn_building(1, "oil_reservoir", 24 + 2 * i, 24)
    own = [b for b in w.buildings_of(1) if b.alive]
    w.players[1].oil = w.oil_capacity(1)
    assert not ai._reservoir_wanted(ai._role_counts(own))
