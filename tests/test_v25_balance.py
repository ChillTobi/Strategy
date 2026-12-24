"""Coalition AI balance pass (ARCHITECTURE.md section 25).

The IFV is in the AI's army roster (with a share cap) and fires its own
shorter, lighter cannon; flamethrowers make the Coalition AI prefer armour
over light jeeps; helicopters give way to ground anti-air; a broke AI
without oil rigs sells a spare harvester / building to restart.
"""
from wasteland import ai as ai_mod
from wasteland import data
from wasteland.ai import AIController
from wasteland.settings import SIM_DT, TILE

from test_v3_air import T, arena, run


def coalition_ai(w, diff="hard"):
    """Player 0 is the Coalition in an arena (human_faction default)."""
    assert w.players[0].faction == "coalition"
    return AIController(w, 0, diff)


def test_ifv_is_an_army_role_and_gets_picked():
    assert "ifv" in ai_mod.ARMY_ROLES
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    vf = w.spawn_building(0, "vehicle_factory", 10, 4)
    w.players[0].oil = 20000
    ai = coalition_ai(w)
    picks = set()
    for _ in range(200):
        ai.next_unit = None
        picks.add(ai._pick_unit([vf], []))
    assert "ifv" in picks


def test_ifv_share_is_capped():
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    vf = w.spawn_building(0, "vehicle_factory", 10, 4)
    ai = coalition_ai(w)
    combat = [w.spawn_unit(0, "ifv", T(20 + i), T(20)) for i in range(3)] + \
        [w.spawn_unit(0, "soldier", T(20 + i), T(24)) for i in range(5)]
    for _ in range(200):
        ai.next_unit = None
        assert ai._pick_unit([vf], combat) != "ifv"


def _weights_seen(ai, producers, combat, mix):
    """The weights ``_pick_unit`` draws from (the RNG draw is captured)."""
    seen = {}
    orig_mix = ai._enemy_mix
    ai._enemy_mix = lambda: dict(mix)

    class Grab:
        def uniform(self, a, b):
            seen["total"] = b
            return 0.0
    rng = ai.rng
    ai.rng = Grab()
    try:
        out = {}
        for r in ("patrol_jeep", "ifv", "light_heli", "cannon_truck"):
            # isolate one role's weight: only it is available
            saved = ai_mod.ARMY_ROLES
            ai_mod.ARMY_ROLES = (r,)
            try:
                ai.next_unit = None
                seen.clear()
                ai._pick_unit(producers, combat)
                out[r] = seen.get("total", 0.0)
            finally:
                ai_mod.ARMY_ROLES = saved
        return out
    finally:
        ai._enemy_mix = orig_mix
        ai.rng = rng


def _base(w):
    w.spawn_building(0, "main_building", 4, 4)
    vf = w.spawn_building(0, "vehicle_factory", 10, 4)
    w.spawn_building(0, "barracks", 16, 4)
    w.spawn_building(0, "heliport", 4, 12)
    w.spawn_building(0, "com_station", 10, 12)
    return [vf] + [b for b in w.buildings_of(0) if b.role in ("heliport", "barracks")]


def test_fire_lowers_the_jeep_and_raises_armour():
    w = arena()
    prods = _base(w)
    ai = coalition_ai(w)
    none = dict(air=0.0, infantry=0.0, light=0.0, armored=0.0, fire=0.0, aa=0.0, count=0.0)
    fire = dict(none, fire=0.3, infantry=0.3, count=10.0)
    base = _weights_seen(ai, prods, [], none)
    burn = _weights_seen(ai, prods, [], fire)
    inf = _weights_seen(ai, prods, [], dict(fire, fire=0.0))
    hw = ai.prof["weights"]
    assert base["patrol_jeep"] == hw["patrol_jeep"]
    # flamers are infantry (which raises the jeep weight); the fire share
    # more than undoes that
    assert burn["patrol_jeep"] < hw["patrol_jeep"]
    assert burn["patrol_jeep"] < 0.6 * inf["patrol_jeep"]
    assert burn["ifv"] > base["ifv"]
    assert burn["cannon_truck"] > base["cannon_truck"]


def test_helicopters_give_way_to_ground_anti_air():
    w = arena()
    prods = _base(w)
    ai = coalition_ai(w)
    none = dict(air=0.0, infantry=0.0, light=0.0, armored=0.0, fire=0.0, aa=0.0, count=0.0)
    aa = dict(none, light=0.5, aa=0.5, count=10.0)
    lt = dict(none, light=0.5, count=10.0)
    assert _weights_seen(ai, prods, [], aa)["light_heli"] < \
        0.5 * _weights_seen(ai, prods, [], lt)["light_heli"]


def test_enemy_mix_counts_ground_anti_air():
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    ai = coalition_ai(w)
    # Raider units seen lately: two flak jeeps (anti-air), two buggies and
    # four riflemen (no anti-air: the buggy MG hits ground only)
    for i, role in enumerate(["aa_jeep", "aa_jeep", "buggy", "buggy",
                              "soldier", "soldier", "soldier", "soldier"]):
        ai.seen_units[1000 + i] = (role, T(30), T(30), 0.0)
    mix = ai._enemy_mix()
    assert abs(mix["aa"] - 0.25) < 1e-9


def test_ifv_fires_its_own_cannon_and_the_main_building_keeps_its_range():
    d = data.unit_def("coalition", "ifv")
    assert d.weapons == ("ifv_cannon", "ifv_rocket")
    c = data.WEAPONS["ifv_cannon"]
    hq = data.WEAPONS["hq_machine_cannon"]
    assert c.targets_ground and not c.targets_air      # section 102
    assert c.range == 6.5 and c.damage == 12 and c.damage < hq.damage
    assert abs(hq.range - 10.125) < 1e-9
    mb = data.building_def("coalition", "main_building")
    assert mb.weapons == ("hq_machine_cannon",)
    # and in a fight the IFV shoots with the ifv_cannon
    w = arena()
    ifv = w.spawn_unit(0, "ifv", T(10), T(10))
    tgt = w.spawn_unit(1, "buggy", T(16), T(10))
    shots = []
    for _ in range(int(3.0 / SIM_DT)):
        w.update(SIM_DT)
        shots += [e.get("weapon") for e in w.drain_events() if e.get("type") == "shot"
                  and e.get("id") == ifv.id]
        if not tgt.alive:
            break
    assert tgt.hp < tgt.max_hp or not tgt.alive
    assert "ifv_cannon" in shots and "hq_machine_cannon" not in shots


def test_hard_profile_fields_the_launcher_and_saves_for_its_first_missile():
    """Hard: the launcher is due at 11 min and the first missile is saved for at
    once (``missile_first``), so it can fire before most hard games are decided."""
    prof = ai_mod.PROFILES
    hard = prof["hard"]
    assert hard["launcher_after"] + hard["launcher_wait"] <= 660.0
    assert hard["missile_first"] and not prof["easy"].get("missile_first", False)
    assert hard["launcher_after"] + hard["launcher_wait"] < \
        prof["easy"]["launcher_after"] + prof["easy"]["launcher_wait"]
    assert hard["launcher_oil"] <= prof["easy"]["launcher_oil"]
    assert hard["missile_save"]         # a launcher that is built gets its missile


def test_broke_ai_without_rigs_sells_to_restart():
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    w.spawn_building(0, "refinery", 10, 4)
    w.spawn_building(0, "power_plant", 16, 4)
    w.spawn_building(0, "barracks", 4, 12)
    w.spawn_building(0, "vehicle_factory", 10, 12)
    w.spawn_building(0, "com_station", 16, 12)
    w.spawn_unit(0, "bulldozer", T(8), T(18))
    for i in range(4):
        w.spawn_unit(0, "harvester", T(12 + 2 * i), T(20))
    w.players[0].oil = 300
    ai = coalition_ai(w)
    w.time = max(w.time, ai_mod.EMERGENCY_SELL_AFTER + 1.0)
    own_b = w.buildings_of(0)
    assert not any(b.role == "oil_rig" for b in own_b)
    if ai._rig_candidate(own_b, expansion=False) is None and \
            ai._rig_candidate(own_b, expansion=True) is None:
        import pytest
        pytest.skip("no free oil field on this arena")
    dozers, _, _ = ai._classify_units()
    ai._emergency_sell(w.buildings_of(0), dozers)
    assert ai.emergency_need >= 500 and ai.sold == 0      # first a grace period
    w.time += ai_mod.EMERGENCY_RIG_GRACE
    for _ in range(4):
        ai._emergency_sell(w.buildings_of(0), dozers)
        w.time += ai_mod.EMERGENCY_SELL_PAUSE + 1.0
        run(w, 0.2)
    assert w.players[0].oil >= 500
    assert ai.emergency_need >= data.building_def("coalition", "oil_rig").cost


def test_broke_ai_sells_a_spare_harvester_on_its_repair_station():
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    w.spawn_building(0, "refinery", 10, 4)
    w.spawn_building(0, "power_plant", 16, 4)
    w.spawn_building(0, "vehicle_factory", 10, 12)
    w.spawn_building(0, "repair_station", 16, 12)
    w.spawn_unit(0, "bulldozer", T(8), T(18))
    harv = [w.spawn_unit(0, "harvester", T(12 + 2 * i), T(20)) for i in range(4)]
    w.players[0].oil = 300
    ai = coalition_ai(w)
    w.time = max(w.time, ai_mod.EMERGENCY_SELL_AFTER + 1.0)
    own_b = w.buildings_of(0)
    if ai._rig_candidate(own_b, expansion=False) is None and \
            ai._rig_candidate(own_b, expansion=True) is None:
        import pytest
        pytest.skip("no free oil field on this arena")
    dozers, _, _ = ai._classify_units()
    ai._emergency_sell(w.buildings_of(0), dozers)
    w.time += ai_mod.EMERGENCY_RIG_GRACE
    for _ in range(40):
        ai._emergency_sell(w.buildings_of(0), dozers)
        run(w, 1.0)
        if w.players[0].oil >= 500:
            break
    assert w.players[0].oil >= 500
    assert sum(1 for h in harv if h.alive) == 3
    # every building still stands: the harvester went first
    assert len(w.buildings_of(0)) == len(own_b)


def _harvester_sale_setup():
    """Broke hard Coalition AI, no oil rig, four harvesters, a repair station
    (an enemy building far away keeps the game running)."""
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    w.spawn_building(0, "refinery", 10, 4)
    w.spawn_building(0, "power_plant", 16, 4)
    w.spawn_building(0, "vehicle_factory", 10, 12)
    w.spawn_building(0, "repair_station", 16, 12)
    w.spawn_building(1, "main_building", 54, 54)
    w.spawn_unit(0, "bulldozer", T(8), T(18))
    harv = [w.spawn_unit(0, "harvester", T(12 + 2 * i), T(20)) for i in range(4)]
    w.players[0].oil = 300
    ai = coalition_ai(w)
    w.time = max(w.time, ai_mod.EMERGENCY_SELL_AFTER + 1.0)
    own_b = w.buildings_of(0)
    if ai._rig_candidate(own_b, expansion=False) is None and \
            ai._rig_candidate(own_b, expansion=True) is None:
        import pytest
        pytest.skip("no free oil field on this arena")
    dozers, _, _ = ai._classify_units()
    ai._emergency_sell(own_b, dozers)
    w.time += ai_mod.EMERGENCY_RIG_GRACE
    ai._emergency_sell(w.buildings_of(0), dozers)
    return w, ai, harv, dozers


def test_a_harvester_sent_for_sale_goes_back_to_work_when_oil_arrives():
    """Review fix: once the emergency is over before the harvester reaches
    the pad, it is released (a parked full-hp unit would stay there for good)."""
    import json
    w, ai, harv, dozers = _harvester_sale_setup()
    uid, t0 = ai.emergency_harv
    assert uid is not None and t0 == ai.time
    h = w.get(uid)
    assert h.order == "repair"
    # the state survives a save (old saves load without it)
    ai2 = AIController.from_dict(w, json.loads(json.dumps(ai.to_dict())))
    assert ai2.emergency_harv == ai.emergency_harv and ai2.norig_t == ai.norig_t
    old = ai.to_dict()
    old.pop("emergency_harv")
    old.pop("norig_t")
    ai3 = AIController.from_dict(w, old)
    assert ai3.emergency_harv == (None, 0.0) and ai3.norig_t is None
    # oil arrives (a refund / a delivery) before it gets there
    w.players[0].oil = 3000
    ai._emergency_sell(w.buildings_of(0), dozers)
    assert ai.emergency_harv == (None, 0.0)
    assert h.alive and h.order != "repair" and ai.sold == 0
    run(w, 1.0)
    ai._manage_harvesters([u for u in harv if u.alive])
    assert h.order != "repair"


def test_a_harvester_sent_for_sale_is_released_when_too_few_are_left():
    w, ai, harv, dozers = _harvester_sale_setup()
    h = w.get(ai.emergency_harv[0])
    for u in [u for u in harv if u is not h][:2]:       # two others die
        w.damage(u, 1e6)
    run(w, 0.1)
    ai.emergency_t = -1e9
    ai._emergency_sell(w.buildings_of(0), dozers)
    assert ai.emergency_harv == (None, 0.0)
    assert h.alive and h.order != "repair"


def test_a_harvester_late_for_the_pad_is_released_and_a_building_sold():
    """(section 103: the drive failed, so a building goes; a fresh try comes later)"""
    w, ai, harv, dozers = _harvester_sale_setup()
    uid, t0 = ai.emergency_harv
    w.time += ai_mod.EMERGENCY_HARV_WAIT + 1.0
    w.players[0].oil = 0
    ai.emergency_t = -1e9
    ai._emergency_sell(w.buildings_of(0), dozers)
    assert w.get(uid).order != "repair" and ai.emergency_harv[0] is None and ai.sold == 1
    w.time += ai_mod.EMERGENCY_HARV_RETRY
    if not any(b.role == "repair_station" for b in w.buildings_of(0)):
        w.spawn_building(0, "repair_station", 16, 12)
    w.update(0.05)
    # (sent again, with a new clock - never parked for good)
    assert ai._emergency_sell_harvester()
    assert ai.emergency_harv[0] is not None and ai.emergency_harv[1] == ai.time > t0


def test_a_tanker_is_no_reason_to_sell_for_a_rig():
    """Review fix: a bulldozer in tanker mode (``can_harvest``) does not count
    as a harvester waiting for an oil rig."""
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    w.spawn_building(0, "refinery", 10, 4)
    w.spawn_building(0, "power_plant", 16, 4)
    w.spawn_building(0, "barracks", 4, 12)
    w.spawn_building(0, "vehicle_factory", 10, 12)
    w.spawn_building(0, "com_station", 16, 12)
    w.spawn_unit(0, "bulldozer", T(8), T(18))
    d2 = w.spawn_unit(0, "bulldozer", T(10), T(18))
    w.apply_tanker(d2, True)
    assert d2.tanker and d2.defn.can_harvest
    w.players[0].oil = 300
    ai = coalition_ai(w)
    w.time = max(w.time, ai_mod.EMERGENCY_SELL_AFTER + 1.0)
    n0 = len(w.buildings_of(0))
    dozers, _, _ = ai._classify_units()
    for _ in range(3):
        ai._emergency_sell(w.buildings_of(0), dozers)
        w.time += ai_mod.EMERGENCY_RIG_GRACE
    assert ai.emergency_need == 0 and ai.sold == 0 and ai.norig_t is None
    assert len(w.buildings_of(0)) == n0


def test_remote_charge_next_to_a_building_does_not_crash():
    """A Sand Mutant's remote charge going off beside a building (it has no
    ``radius``) hurt the building by its footprint distance (seen as an AI
    error in the balance games)."""
    w = arena()
    b = w.spawn_building(0, "power_plant", 20, 20)
    x1 = b.rect_px()[2]
    tank = w.spawn_unit(0, "heavy", x1 + 0.7 * TILE, b.y)
    tank.hold_fire = True
    m = w.spawn_unit(1, "sand_mutant", tank.x + 4 * TILE, tank.y)
    m.remote_id = tank.id
    hp0 = b.hp
    assert w.cmd_detonate([m.id]) == 1
    assert b.hp < hp0


def test_army_cap_stretches_with_banked_oil():
    """Round 2: an AI at its head-count cap with oil piling up (the Raiders'
    cheap units, normal difficulty) turns the spare oil into more army."""
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    for diff in ("normal", "hard"):
        ai = coalition_ai(w, diff)
        cap = ai.prof["army_cap"]
        assert ai._army_cap(0.0) == cap
        assert ai._army_cap(ai_mod.ARMY_SPILL_OIL) == cap
        assert ai._army_cap(ai_mod.ARMY_SPILL_OIL + 1.0) == cap + 1
        assert ai._army_cap(ai_mod.ARMY_SPILL_OIL + 3 * ai_mod.ARMY_SPILL_STEP) == cap + 4
        assert ai._army_cap(1e9) == cap + cap // 2
    # easy keeps its profile cap however much oil it banks (it banks the most)
    ai = coalition_ai(w, "easy")
    assert ai._army_cap(0.0) == ai._army_cap(1e9) == ai.prof["army_cap"]


def test_rich_normal_ai_adds_a_second_vehicle_factory():
    w = arena()
    w.spawn_building(0, "main_building", 4, 4)
    w.time = max(w.time, ai_mod.FACTORY2_RICH_AFTER + 1.0)
    for diff, due in (("easy", False), ("normal", True), ("hard", True)):
        ai = coalition_ai(w, diff)
        w.players[0].oil = 100
        assert ai._second_factory_due() is (ai.time >= ai.prof["factory2_after"])
        w.players[0].oil = ai_mod.FACTORY2_RICH_OIL + 1
        assert ai._second_factory_due() is due


def test_raiders_give_the_missing_artillery_weight_mostly_to_heavies():
    w = arena()
    w.spawn_building(1, "main_building", 40, 40)
    vf = w.spawn_building(1, "vehicle_factory", 46, 40)
    w.spawn_building(1, "power_plant", 52, 40)
    w.spawn_building(1, "science_center", 40, 46)
    w.players[1].oil = 20000
    ai = AIController(w, 1, "hard")
    assert ai.faction == "raiders"
    assert ai_mod.RAIDER_HEAVY_SHARE > ai_mod.RAIDER_LOBBER_SHARE
    none = dict(air=0.0, infantry=0.0, light=0.0, armored=0.0, fire=0.0, aa=0.0, count=0.0)
    seen = {}

    class Grab:
        def uniform(self, a, b):
            seen["total"] = b
            return 0.0
    ai._enemy_mix = lambda: dict(none)
    ai.rng = Grab()
    hw = ai.prof["weights"]
    share = hw["cannon_truck"]
    saved = ai_mod.ARMY_ROLES
    try:
        for role, part in (("heavy", ai_mod.RAIDER_HEAVY_SHARE),
                           ("catapult_truck", ai_mod.RAIDER_LOBBER_SHARE)):
            ai_mod.ARMY_ROLES = (role,)
            if not w.can_produce(1, role)[0]:
                import pytest
                pytest.skip(f"{role} not producible in this arena")
            ai.next_unit = None
            seen.clear()
            ai._pick_unit([vf], [])
            assert abs(seen["total"] - (hw[role] + part * share)) < 1e-9
    finally:
        ai_mod.ARMY_ROLES = saved


def test_ifv_cannon_flash_starts_at_the_ifv_turret():
    """Review fix: the IFV's own ``ifv_cannon`` entry uses the IFV model's
    muzzle, not the main building's (31 px up)."""
    from wasteland import models
    from wasteland.effects import _MUZZLE
    fwd, h, _r = _MUZZLE["ifv_cannon"]
    mfwd, mh = models.unit_model("coalition", "ifv").muzzle
    assert abs(fwd - mfwd) < 1.0 and abs(h - mh) < 1.0
