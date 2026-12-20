"""The AI uses the main building's garrison, hidden bulldozer and DETECTOR (section 23)."""
import os
from wasteland import data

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
    hq0 = [b for b in w.buildings_of(1) if b.alive and b.role == "main_building"][0]
    ref = w.spawn_building(1, "refinery", hq0.tx + 6, hq0.ty - 3)       # reservoirs touch the refinery
    own = [b for b in w.buildings_of(1) if b.alive]
    spot = ai._find_spot("oil_reservoir", own)
    assert spot is not None and w.placement_problem(1, "oil_reservoir", *spot) == ""
    hq = [b for b in own if b.role == "main_building"][0]
    assert ((spot[0] * 64 - hq.x) ** 2 + (spot[1] * 64 - hq.y) ** 2) ** .5 < 25 * 64
    for i in range(3):
        w.spawn_building(1, "oil_reservoir", 24 + 2 * i, 24)
    own = [b for b in w.buildings_of(1) if b.alive]
    w.players[1].oil = w.oil_capacity(1)
    assert not ai._reservoir_wanted(ai._role_counts(own))


# ---------------------------------------------------------------- tanker mode (AI)
def _tank_world(second_dozer=True, fields_near=True):
    """Raiders AI with a refinery next to an unclaimed oil field and two bulldozers."""
    w = arena()
    m = w.map
    f = m.oil_fields[0]
    hq = w.spawn_building(1, "main_building", f.cx - 8, f.cy)
    w.spawn_building(1, "refinery", f.cx - 8, f.cy + 5)
    w.spawn_building(1, "power_plant", f.cx - 14, f.cy)
    w.spawn_building(0, "main_building", 90, 90)
    ds = [w.spawn_unit(1, "bulldozer", (f.cx - 4) * 64, (f.cy + 4) * 64)]
    if second_dozer:
        ds.append(w.spawn_unit(1, "bulldozer", (f.cx - 5) * 64, (f.cy + 4) * 64))
    w.time = 500.0
    ai = AIController(w, 1, "hard")
    ai.planned = None
    return w, ai, f, ds


def test_ai_switches_a_spare_bulldozer_to_tanker_mode_and_pumps():
    w, ai, f, ds = _tank_world()
    w.players[1].oil = 100.0                       # room in the storage
    ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
    assert ai.tanker_modes == 1
    run(w, 90)                                    # it drives to the main building to change
    assert sum(1 for d in ds if d.tanker) == 1
    # the tanker is not counted as a builder or harvester; the other dozer stays a builder
    dozers, harv, _ = ai._classify_units()
    assert len(dozers) == 1 and not harv and len(ai.tanker_list) == 1
    # it is sent to the free field and brings oil home
    got0 = w.players[1].oil
    for _ in range(40):
        ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
        run(w, 5)
        if w.players[1].oil > got0 + 50:
            break
    assert ai.tanker_trips >= 1 and w.players[1].oil > got0 + 50


def test_ai_keeps_its_only_bulldozer_a_builder():
    w, ai, f, ds = _tank_world(second_dozer=False)
    w.players[1].oil = 100.0
    ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
    assert ai.tanker_modes == 0 and not any(d.tanker for d in ds)


def test_ai_tanker_goes_back_to_building_when_it_is_in_danger_or_nothing_is_left():
    w, ai, f, ds = _tank_world()
    w.players[1].oil = 100.0
    ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
    run(w, 90)                                    # (the mode changes at the main building)
    tk = [d for d in ds if d.tanker][0]
    # the field's tanker share is used up: an empty tanker changes back
    for g in w.map.oil_fields:
        g.reserve = g.capacity * (1.0 - data.TANKER_FIELD_SHARE) - 1
    ai.tanker_t[tk.id] = -1e9
    tk.cargo = 0.0
    tk.order = "idle"
    ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
    run(w, 90)
    assert not tk.tanker


def test_ai_does_not_switch_during_danger_or_early():
    w, ai, f, ds = _tank_world()
    w.players[1].oil = 100.0
    ai.threat_t = w.time - 5.0                      # attacked a moment ago
    ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
    assert ai.tanker_modes == 0
    ai.threat_t = -1e9
    w.time = 100.0                                  # too early
    ai._manage_tankers(*ai._classify_units()[:1], w.buildings_of(1))
    assert ai.tanker_modes == 0


# ---------------------------------------------------------------- Sand Mutants (AI)
def _mut_world():
    w = arena()
    w.spawn_building(1, "main_building", 30, 30)
    w.spawn_building(1, "barracks", 24, 30)
    w.spawn_building(1, "science_center", 24, 24)
    w.spawn_building(0, "main_building", 80, 80)
    ai = AIController(w, 1, "hard")
    w.time = 700.0
    return w, ai


def test_ai_classifies_mutants_apart_from_snipers_and_engineers():
    w, ai = _mut_world()
    m = w.spawn_unit(1, "sand_mutant", T(30), T(36))
    assert ai._is_mutant(m) and not ai._is_sniper(m) and not ai._is_engineer(m)


def test_ai_trains_a_mutant_only_from_spare_oil_and_keeps_it_out_of_waves():
    w, ai = _mut_world()
    assert ai.prof["mutants"] == 2
    easy = AIController(w, 1, "easy")
    assert easy.prof["mutants"] == 0
    m = w.spawn_unit(1, "sand_mutant", T(30), T(36))
    home = [m]
    assert ai._manage_mutants(home, False) == []         # not handed to the waves


def test_ai_mutant_digs_in_at_the_ambush_point():
    w, ai = _mut_world()
    px, py = ai._mutant_picket()
    m = w.spawn_unit(1, "sand_mutant", px, py)
    for _ in range(40):
        ai._manage_mutants([m], False)
        run(w, 1)
        if m.dig_state == "dug":
            break
    assert m.dig_state == "dug"


def test_ai_mutant_knife_rushes_a_group_of_infantry():
    w, ai = _mut_world()
    m = w.spawn_unit(1, "sand_mutant", T(30), T(40))
    foes = [w.spawn_unit(0, "soldier", T(30 + i), T(43)) for i in range(4)]
    for f in foes:
        f.hold_fire = True
    ai._manage_mutants([m], False)
    assert ai.mutant_knives == 1 and m.order == "knife"
    run(w, 6)
    assert sum(1 for f in foes if f.alive) <= 1


def test_ai_mutant_sets_a_charge_on_a_vehicle_and_detonates_it():
    w, ai = _mut_world()
    m = w.spawn_unit(1, "sand_mutant", T(30), T(56))
    m.hold_fire = True                  # only the charge hurts the vehicle
    m.fire_on_sight = False
    car = w.spawn_unit(0, "buggy", T(34), T(56))
    car.hold_fire = True
    ai._manage_mutants([m], False)
    assert ai.mutant_charges == 1
    for _ in range(60):
        run(w, 1)
        ai._manage_mutants([m], False)
        if ai.mutant_blasts:
            break
    assert m.remote_id is None and ai.mutant_blasts == 1
    assert not car.alive or car.hp < car.max_hp


def test_ai_mutant_waits_with_the_detonation_while_an_own_unit_stands_in_the_blast():
    w, ai = _mut_world()
    m = w.spawn_unit(1, "sand_mutant", T(30), T(56))
    m.hold_fire = True                  # only the charge hurts the vehicle
    m.fire_on_sight = False
    car = w.spawn_unit(0, "buggy", T(34), T(56))
    car.hold_fire = True
    ai._manage_mutants([m], False)
    for _ in range(40):
        run(w, 1)
        if m.remote_id is not None and m.order != "remote_plant":
            break
    own = w.spawn_unit(1, "soldier", car.x + 20, car.y)
    ai._manage_mutants([m], False)
    assert ai.mutant_blasts == 0 and m.remote_id is not None


def test_ai_mutant_raids_an_exposed_building():
    w, ai = _mut_world()
    w.time = 800.0
    ai.update(0.0) if hasattr(ai, "update") else None
    rig = w.spawn_building(0, "power_plant", 60, 30)
    ai.known_buildings[rig.id] = (rig.role, rig.x, rig.y, 0, 0, 0, 0, w.time)
    m = w.spawn_unit(1, "sand_mutant", T(30), T(36))
    ai._manage_mutants([m], False)
    assert ai.mutant_raids == 1 and m.id in ai.mutant_jobs


# ---------------------------------------------------------------- neutral ruins (AI)
def _ruin_world(explored=True):
    w = arena()
    hq = w.spawn_building(1, "main_building", 30, 30)
    w.spawn_building(0, "main_building", 55, 55)
    ai = AIController(w, 1, "hard")
    w.time = 400.0
    st = {"id": 900, "kind": "mid", "tx": 36, "ty": 28, "w": 3, "h": 2, "bid": None}
    w.sites = [st]
    if explored:
        for i in range(len(w.players[1].explored)):
            w.players[1].explored[i] = True
    return w, ai, st


def test_ai_sends_riflemen_into_a_free_ruin_near_its_base():
    w, ai, st = _ruin_world()
    home = [w.spawn_unit(1, "soldier", T(32 + i), T(34)) for i in range(5)]
    for u in home:
        u.hold_fire = True
    rest = ai._manage_ruins(home, False)
    assert ai.ruin_garrisons == 4 and len(rest) == 1
    run(w, 15)
    b = w.get(st["bid"])
    assert b is not None and b.owner == 1 and len(b.passengers) == 4


def test_ai_does_not_use_ruins_when_threatened_early_or_on_easy():
    w, ai, st = _ruin_world()
    home = [w.spawn_unit(1, "soldier", T(32 + i), T(34)) for i in range(4)]
    assert ai._manage_ruins(home, True) == home
    w.time = 100.0
    assert ai._manage_ruins(home, False) == home
    w.time = 400.0
    easy = AIController(w, 1, "easy")
    assert easy._manage_ruins(home, False) == home and ai.ruin_garrisons == 0


def test_ai_ignores_unexplored_and_far_ruins_and_tops_up_a_held_one():
    w, ai, st = _ruin_world(explored=False)
    home = [w.spawn_unit(1, "soldier", T(32 + i), T(34)) for i in range(4)]
    assert ai._manage_ruins(home, False) == home            # nobody has explored it
    for i in range(len(w.players[1].explored)):
        w.players[1].explored[i] = True
    st["tx"] = 4                                            # too far from the base
    assert ai._manage_ruins(home, False) == home
    st["tx"] = 36
    ai._manage_ruins(home, False)
    run(w, 15)
    b = w.get(st["bid"])
    b.passengers.pop()                                      # one rifleman fell
    more = [w.spawn_unit(1, "soldier", T(32 + i), T(36)) for i in range(2)]
    ai._manage_ruins(more, False)
    assert ai.ruin_garrisons >= 5


def test_ruins_are_drawn_without_a_flag():
    import inspect
    from wasteland import view
    src = inspect.getsource(view.WorldRenderer._draw_sites)
    assert "polygon" not in src and "draw.line" not in src       # no flag, no brackets
    assert hasattr(view.WorldRenderer, "_draw_site_models")
