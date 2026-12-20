"""Bulldozer mode change at the main building, offense / defense stances, detector waves."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from tests.test_v3_air import T, arena, run
from wasteland import data
from wasteland.entities import Unit
from wasteland.settings import TILE


def _hq(w, pid=0):
    return w.spawn_building(pid, "main_building", 20, 20)


# -- bulldozer mode change ------------------------------------------------------------

def test_a_far_bulldozer_drives_to_the_main_building_to_change_mode():
    w = arena()
    hq = _hq(w)
    d = w.spawn_unit(0, "bulldozer", T(36), T(30))
    assert w.cmd_tanker([d.id], True) == 1
    assert d.order == "modechange" and not d.tanker          # still a builder on the way
    run(w, 40)
    assert d.tanker and d.order == "idle"
    assert ((d.x - hq.x) ** 2 + (d.y - hq.y) ** 2) ** .5 < 6 * TILE
    # and back to a builder: it is next to the building already, so at once
    assert w.cmd_tanker([d.id], False) == 1 and not d.tanker


def test_a_bulldozer_next_to_the_main_building_changes_at_once():
    w = arena()
    _hq(w)
    d = w.spawn_unit(0, "bulldozer", T(24), T(20))
    assert w.cmd_tanker([d.id], True) == 1 and d.tanker


def test_another_order_cancels_the_walk_and_no_main_building_refuses():
    w = arena()
    d = w.spawn_unit(0, "bulldozer", T(36), T(30))
    assert w.cmd_tanker([d.id], True) == 0 and not d.tanker  # no main building at all
    _hq(w)
    assert w.cmd_tanker([d.id], True) == 1
    w.cmd_move([d.id], T(45), T(45))
    run(w, 40)
    assert not d.tanker and d.mode_bid is None


def test_mode_change_walk_survives_a_save():
    w = arena()
    _hq(w)
    d = w.spawn_unit(0, "bulldozer", T(36), T(30))
    w.cmd_tanker([d.id], True)
    u2 = Unit.from_dict(d.to_dict())
    assert u2.order == "modechange" and u2.mode_bid == d.mode_bid and u2.mode_want is True


# -- stances ---------------------------------------------------------------------------

def _chase(stance):
    w = arena()
    s = w.spawn_unit(0, "soldier", T(20), T(20))
    s.stance = stance
    e = w.spawn_unit(1, "soldier", T(32), T(20))
    e.hold_fire = True
    run(w, 15)
    return abs(s.x - T(20)) / TILE, e.hp


def test_offense_chases_far_defense_stays_normal_does_not_leave():
    off, hp_off = _chase("offense")
    dfn, hp_def = _chase("defense")
    nrm, hp_nrm = _chase("normal")
    assert hp_off <= 0 or off > 2.0                        # it went after the far enemy
    assert dfn < 0.5 and hp_def > 0                         # it did not move
    assert nrm < 0.5 and hp_nrm > 0


def test_stance_command_cycles_and_only_fighters_have_one():
    w = arena()
    s = w.spawn_unit(0, "soldier", T(20), T(20))
    h = w.spawn_unit(0, "harvester", T(22), T(20))
    m = w.spawn_unit(0, "medic", T(24), T(20))
    assert w.cmd_stance([s.id, h.id, m.id]) == 1 and s.stance == "offense"
    assert w.cmd_stance([s.id]) == 1 and s.stance == "defense"
    assert w.cmd_stance([s.id]) == 1 and s.stance == "normal"
    assert w.cmd_stance([s.id], "defense") == 1 and s.stance == "defense"
    assert w.ability_state(s.id)["stance"]["value"] == "defense"
    assert h.stance == "normal" and m.stance == "normal"
    u2 = Unit.from_dict(s.to_dict())
    assert u2.stance == "defense"


def test_defending_units_do_not_answer_a_call_for_help():
    w = arena()
    near = w.spawn_building(0, "power_plant", 20, 20)
    a = w.spawn_unit(0, "soldier", T(26), T(20))
    b = w.spawn_unit(0, "soldier", T(26), T(22))
    b.stance = "defense"
    foe = w.spawn_unit(1, "rocket_soldier", T(33), T(20))
    w.damage(near, 5.0, foe) if hasattr(w, "damage") else None
    run(w, 3)
    assert b.order in ("idle", "guard") and abs(b.x - T(26)) < TILE


# -- detector radar waves ---------------------------------------------------------------

def test_detector_stays_active_for_its_duration():
    w = arena()
    hq = _hq(w)
    assert hq.detect_t == 0.0
    assert w.cmd_detect(hq.id)
    dd = data.building_def("coalition", "main_building").detector
    assert abs(hq.detect_t - dd.duration) < 1e-6
    run(w, 4)
    assert 0 < hq.detect_t < dd.duration
    run(w, dd.duration)
    assert hq.detect_t == 0.0


def test_detector_waves_are_drawn_while_active():
    import pygame
    from wasteland.view import WorldRenderer
    pygame.init()
    w = arena()
    hq = _hq(w)
    w.cmd_detect(hq.id)
    surf = pygame.Surface((900, 700))
    r = WorldRenderer.__new__(WorldRenderer)
    r.world = w
    r.anim_time = 0.4
    calls = []
    r._ring = lambda *a, **k: calls.append(a)
    vr = pygame.Rect(0, 0, 900, 700)
    r._draw_detectors(surf, 0, -hq.x + 450, -hq.y + 350, vr)
    assert len(calls) >= 3                                  # several waves + the outline
    calls.clear()
    hq.detect_t = 0.0
    r._draw_detectors(surf, 0, -hq.x + 450, -hq.y + 350, vr)
    assert not calls
