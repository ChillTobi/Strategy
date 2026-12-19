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
