"""The computer players turn spare oil into army (docs/ARCHITECTURE.md section 124)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import ai as ai_mod
from wasteland import data
from wasteland.ai import PROFILES, AIController
from wasteland.settings import TILE

from test_v3_air import arena

RAIDERS = 1


def rich_ai(diff="hard", oil=20000.0, stores=3, spend=None):
    """Raiders AI with every building that trains its army; no enemy in sight, an army that
    counts as ready, no harvesters or bulldozers missing."""
    w = arena()
    w.spawn_building(RAIDERS, "main_building", 40, 40)
    for i in range(stores):
        w.spawn_building(RAIDERS, "refinery", 30, 30 + 5 * i)
    for i in range(4):
        w.spawn_building(RAIDERS, "power_plant", 36 + 3 * i, 50)
    w.spawn_building(RAIDERS, "barracks", 46, 45)
    w.spawn_building(RAIDERS, "com_station", 50, 45)
    w.spawn_building(RAIDERS, "science_center", 40, 46)
    w.spawn_building(RAIDERS, "vehicle_factory", 47, 40)
    for i in range(3):
        w.spawn_unit(RAIDERS, "bulldozer", (34 + i) * TILE, 45 * TILE)
    ai = AIController(w, RAIDERS, diff)
    if spend is not None:
        ai.prof = dict(ai.prof, spend_rich=spend)
    assert ai.faction == "raiders"
    ai.strict = True
    w.players[RAIDERS].oil = oil
    w.time = 500.0
    w.update(1 / 30)
    return w, ai


def army(w, n, role="rocket_soldier"):
    return [w.spawn_unit(RAIDERS, role, (4 + i % 16) * TILE, (4 + i // 16) * TILE) for i in range(n)]


def picks(w, ai, combat, cap, n=300):
    own = w.buildings_of(RAIDERS)
    out = []
    for _ in range(n):
        ai.next_unit = None
        out.append(ai._pick_unit(own, combat, False, cap))
    return out


def cost(role):
    return data.unit_def("raiders", role).cost


def cheap(role):
    return cost(role) < ai_mod.RICH_CHEAP_COST and role not in ("medic", "engineer")


# -- dearer units ------------------------------------------------------------------
@pytest.mark.parametrize("diff,spend", [("normal", 1), ("hard", None)])
def test_with_oil_to_spare_the_last_places_go_to_dear_units(diff, spend):
    w, ai = rich_ai(diff, spend=spend)
    cap = ai.prof["army_cap"]
    full = army(w, 2 * cap // 3)                        # two thirds of the places taken by infantry
    assert not any(cheap(r) for r in picks(w, ai, full, cap))
    assert any(cheap(r) for r in picks(w, ai, full, 0))           # (nothing to spare: as before)
    few = army(w, 4) + army(w, cap - 8, "light_tank")   # a tank army still takes some infantry
    assert any(cheap(r) for r in picks(w, ai, few, cap))
    start = army(w, cap // 2)                           # ... and so does one that is only half built
    assert any(cheap(r) for r in picks(w, ai, start, cap))


def test_hard_keeps_fewer_places_for_cheap_units_than_normal():
    for diff, some in (("normal", True), ("hard", False)):
        w, ai = rich_ai(diff, spend=None if diff == "hard" else 1)
        third = army(w, 11) + army(w, 11, "light_tank")
        assert any(cheap(r) for r in picks(w, ai, third, 32)) is some


def test_the_dearer_a_unit_the_likelier_on_hard():
    def mean(ai, cap):
        p = picks(ai.world, ai, army(ai.world, 4), cap, 600)
        return sum(cost(r) for r in p) / len(p)
    hard, normal = rich_ai()[1], rich_ai("normal", spend=1)[1]
    assert mean(hard, 32) > 1.25 * mean(hard, 0)
    assert mean(normal, 22) < 1.1 * mean(normal, 0)


def test_not_everything_becomes_the_same_tank():
    w, ai = rich_ai()
    some = army(w, 12, "heavy")
    assert "heavy" in picks(w, ai, some, 32)
    assert "heavy" not in picks(w, ai, some + army(w, 1, "heavy"), 32)


def test_aircraft_over_the_base_may_still_be_answered_with_cheap_units():
    w, ai = rich_ai()
    full = army(w, 24)
    heli = w.spawn_unit(0, "light_heli", 40 * TILE, 38 * TILE)
    ai.threats = [heli.id]
    assert "rocket_soldier" in picks(w, ai, full, 32)


def test_with_enemy_aircraft_about_the_anti_aircraft_units_are_not_held_back():
    """(The Coalition's rocket soldier is cheap and its only simple answer to helicopters.)"""
    def share(faction, air):
        w, ai = rich_ai()
        w.players[RAIDERS].faction = faction
        ai._enemy_mix = lambda: {"inf": 0.3, "veh": 0.7 - air, "air": air}
        men = [u for u in army(w, 30, "heavy")]
        got = {r: 1.0 for r in ("rocket_soldier", "soldier", "heavy", "ifv")}
        ai._rich_weights(got, men, ai_mod.Counter(), 40)
        return got
    calm, flown = share("coalition", 0.0), share("coalition", 0.3)
    assert flown["rocket_soldier"] == 1.0 > calm["rocket_soldier"]
    assert flown["soldier"] == calm["soldier"] and flown["heavy"] == calm["heavy"]


@pytest.mark.parametrize("diff", ["easy", "normal"])
def test_easy_and_normal_play_on_as_before(diff):
    """(On normal mostly the Raiders have oil to spare: with it they won far too often.)"""
    assert [PROFILES[d]["spend_rich"] for d in ("easy", "normal", "hard")] == [0, 0, 2]
    assert not PROFILES["easy"]["rich_upgrades"] and not PROFILES["normal"].get("rich_upgrades")
    got = []
    for cap in (0, 12):
        w, ai = rich_ai(diff)
        got.append(picks(w, ai, army(w, 10), cap))
        assert not ai._rich_factory_due(w.buildings_of(RAIDERS), {"vehicle_factory": 1})
        assert ai._spill(9000.0) == 9000.0
    assert got[0] == got[1]                             # the same units from the same random numbers


# -- the army cap ------------------------------------------------------------------
def test_the_cap_grows_sooner_on_hard_and_to_the_full_when_the_storage_is_full():
    w, ai = rich_ai()
    p = w.players[RAIDERS]
    cap, top = ai.prof["army_cap"], ai._army_cap(1e9)
    p.oil = 4500.0                                      # (of 8500)
    assert cap < ai._army_cap(4500.0) < ai._army_cap(ai._spill(4500.0)) < top
    assert ai._army_cap(ai._spill(ai_mod.RICH_OIL)) == cap
    p.oil = w.oil_capacity(RAIDERS) - 100.0             # income is being lost
    assert ai._army_cap(ai._spill(4000.0)) == top
    assert ai._army_cap(ai._spill(1000.0)) == cap       # (nearly all of it is saved for something)
    w, normal = rich_ai("normal")
    w.players[RAIDERS].oil = w.oil_capacity(RAIDERS)
    assert normal._spill(4500.0) == 4500.0


def test_a_small_full_storage_no_longer_stops_the_training():
    w, ai = rich_ai(stores=1)                           # 4500 oil at most: 36 units until now
    army(w, 40, "heavy")
    ai.prof = dict(ai.prof, scavengers=0)               # (section 132: they would come first)
    ai.planned = None
    for _ in range(3):                                  # (a harvester comes first)
        w.players[RAIDERS].oil = 4500.0
        assert w.oil_room(RAIDERS) == 0
        ai._think_production()
    trained = [q["role"] for b in w.buildings_of(RAIDERS) for q in b.queue if q["role"] in ai_mod.ARMY_ROLES]
    assert trained


# -- more factories ----------------------------------------------------------------
def test_a_further_factory_when_all_are_busy_and_oil_piles_up():
    w, ai = rich_ai()
    own = w.buildings_of(RAIDERS)
    vf = next(b for b in own if b.role == "vehicle_factory")
    p = w.players[RAIDERS]
    assert not ai._rich_factory_due(own, ai._role_counts(own))    # it has nothing to do
    assert w.cmd_train(vf.id, "heavy")
    assert ai._rich_factory_due(own, ai._role_counts(own))
    ai.no_spot = {r: ai.time for r in data.BUILDING_ROLES if r != "vehicle_factory"}
    assert ai._next_build(own) == "vehicle_factory" and not ai.planned_essential
    p.oil = ai_mod.RICH_FACTORY_OIL[1] - 1.0
    assert not ai._rich_factory_due(own, ai._role_counts(own))
    p.oil = 20000.0
    site = w.spawn_building(RAIDERS, "vehicle_factory", 47, 34, complete=False)
    own = w.buildings_of(RAIDERS)
    assert not ai._rich_factory_due(own, ai._role_counts(own))    # one is on its way
    w.kill(site)
    for i, due in enumerate((True, False)):
        b = w.spawn_building(RAIDERS, "vehicle_factory", 47, 28 - 6 * i)
        assert w.cmd_train(b.id, "heavy")
        own = w.buildings_of(RAIDERS)
        p.oil = 20000.0
        assert ai._rich_factory_due(own, ai._role_counts(own)) is due       # three are enough
        p.oil = ai_mod.RICH_FACTORY_OIL[2] - 1.0        # (the third for a really full storage)
        assert not ai._rich_factory_due(own, ai._role_counts(own))
    p.oil = 20000.0
    w.time = 200.0
    assert not ai._rich_factory_due(own, {"vehicle_factory": 1})  # too early


# -- upgrades ----------------------------------------------------------------------
def test_the_last_upgrades_come_from_spare_oil_only():
    w, ai = rich_ai()
    army(w, 10, "heavy")
    p = w.players[RAIDERS]
    lab = next(b for b in w.buildings_of(RAIDERS) if b.role == "science_center")
    plain = PROFILES["hard"]["upgrades"] - PROFILES["hard"]["rich_upgrades"]
    for uid in ("drill_improvement", "napalm", "heavy_armor", "deck_rocket", "flares")[:plain]:
        w.complete_research(RAIDERS, uid)
    want = ai._wanted_upgrades()[0]
    p.oil = ai_mod.SPARE_OIL - 1.0
    ai._manage_research(w.buildings_of(RAIDERS))
    assert lab.research is None and ai.research_save == 0
    p.oil = data.upgrade_def("raiders", want).cost + ai_mod.RICH_RESEARCH_OIL + 2000.0
    ai._manage_research(w.buildings_of(RAIDERS))
    assert lab.research is not None and lab.research["id"] == want and ai.research_save == 0
