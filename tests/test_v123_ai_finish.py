"""Finishing off a beaten enemy, whom to attack with three or more players
(docs/ARCHITECTURE.md section 123)."""
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import ai as ai_mod
from wasteland.ai import AIController
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World

BASE = (("main_building", 4, 4), ("refinery", 10, 4), ("power_plant", 4, 16), ("power_plant", 4, 20),
        ("barracks", 4, 10), ("vehicle_factory", 9, 12))


def T(t):
    return (t + 0.5) * TILE


def world(n, starts, size="medium", fog=True):
    """``n`` players on flat ground; player 0 (the AI of the tests) has a base."""
    w = World(11, size, fog_of_war=fog, _empty=True, generator=7, players=[
        {"faction": "coalition", "ai": i > 0, "difficulty": "hard"} for i in range(n)])
    for i, t in enumerate(w.map.tiles):
        if t != OIL:
            w.map.tiles[i] = DIRT
    w.map.start_positions = list(starts)
    w.refresh_terrain()
    for role, x, y in BASE:
        w.spawn_building(0, role, x, y)
    w.update(SIM_DT)
    w.time, w.game_over, w.winner = 900.0, False, None
    for p in w.players:
        p.defeated = False              # (their things come now)
    return w


def brain(w, diff="hard"):
    ai = AIController(w, 0, diff)
    ai.strict = True
    ai.staging = ai._compute_staging()
    return ai


def know(ai, *buildings):
    """The AI has seen these buildings (nothing else)."""
    ai.known_buildings = {b.id: [b.role, b.x, b.y, b.tx, b.ty, b.w, b.h, ai.time, b.owner]
                          for b in buildings}


def army(w, n, x=16, y=16, role="rocket_soldier", pid=0):
    return [w.spawn_unit(pid, role, T(x + i % 6), T(y + i // 6)) for i in range(n)]


def duel(diff="hard", left=("power_plant",), looked=True):
    """The enemy's base at the other end is gone except for ``left``."""
    w = world(2, [(4, 4), (80, 80)])
    ai = brain(w, diff)
    know(ai, *[w.spawn_building(1, r, 80, 76 + 4 * i) for i, r in enumerate(left)])
    w.players[0].explored[:] = bytes([1]) * len(w.players[0].explored)
    ai.foe_look[1] = w.time - (10.0 if looked else 2 * ai_mod.FOE_LOOK_TTL)
    ai._watch_foes()
    return w, ai


def ffa():
    """Three enemies: a strong one near, a beaten one a little further, a beaten one far away."""
    w = world(4, [(4, 4), (56, 4), (4, 60), (88, 88)])
    ai = brain(w)
    army(w, 20)
    big = [w.spawn_building(1, r, 56 + 5 * i, 4) for i, r in enumerate(
        ("main_building", "refinery", "vehicle_factory", "refinery", "barracks", "vehicle_factory"))]
    small = [w.spawn_building(2, "power_plant", 4, 60)]
    far = [w.spawn_building(3, "power_plant", 88, 88)]
    know(ai, *big, *small, *far)
    w.players[0].explored[:] = bytes([1]) * len(w.players[0].explored)
    ai.foe_look = {o: w.time for o in (1, 2, 3)}
    return w, ai, big, small, far


# -- who is beaten -------------------------------------------------------------------------------
def test_beaten_needs_a_recent_look_and_a_small_rest():
    assert duel()[1].beaten == [1]
    assert duel(looked=False)[1].beaten == []               # (it may have built everything anew)
    assert duel(left=("main_building", "refinery", "barracks"))[1].beaten == []
    w, ai = duel()
    for u in army(w, 6, 70, 70, "heavy", 1):                # its army was seen a moment ago
        ai.seen_units[u.id] = [u.role, w.time, u.x, u.y, u.faction, u.owner]
    ai._judge_foes([1])
    assert ai.beaten == []


def test_one_look_at_the_middle_is_not_enough():
    w, ai = duel()
    exp = w.players[0].explored
    exp[:] = bytes(len(exp))
    w._reveal_circle(0, T(81), T(81), 6 * TILE)             # (what the Com Station shows)
    ai._judge_foes([1])
    assert ai.beaten == [] and not ai.edge
    w._reveal_circle(0, T(81), T(81), 10 * TILE)
    ai._judge_foes([1])
    assert ai.beaten == [1] and not ai.edge                 # (no army at all)
    army(w, 3)
    ai._judge_foes([1])
    assert ai.edge


def test_the_com_station_looks_at_every_enemy_in_turn():
    w, ai, big, small, far = ffa()
    ai.foe_look = {1: w.time - 300.0, 2: w.time - 100.0, 3: w.time - 260.0}
    assert ai._recon_spot() == (big[0].x, big[0].y)         # the main building
    ai.foe_look[1] = w.time
    assert ai._recon_spot() == ((88 + 1.5) * TILE, (88 + 1.5) * TILE)       # ... or the start
    ai.foe_look[3] = w.time
    assert ai._recon_foe() is None
    w, ai = duel()
    ai.foe_look = {}
    assert ai._recon_foe() is None                          # (one enemy: as before)


def test_nobody_is_beaten_in_the_opening():
    w, ai = duel()
    w.time = 200.0
    ai.foe_look[1] = w.time
    ai._judge_foes([1])
    assert ai.beaten == []


def test_easy_does_not_know_about_it():
    w, ai = duel("easy")
    assert ai.beaten == [] and ai.prey is None and not ai._finishing()
    men = army(w, 8)
    ai.wave_no, ai.next_attack_t = 9, w.time + 100.0
    ai._shorten_pause(men)
    assert ai.next_attack_t == w.time + 100.0
    assert ai._manage_hunt(men, False) == men and ai.hunt is None


# -- whom to attack ------------------------------------------------------------------------------
def test_a_beaten_enemy_in_reach_comes_first_one_far_away_does_not():
    w, ai, big, small, far = ffa()
    ai._judge_foes([1, 2, 3])
    assert ai.beaten == [2, 3] and ai.prey == 2
    know(ai, *big, *far)
    ai.prey = None
    ai._judge_foes([1, 2, 3])
    assert ai.prey == 1                                     # (twice as far: not worth it)


def test_the_wave_goes_for_the_chosen_enemy():
    w, ai, big, small, far = ffa()
    men = w.units_of(0)
    ai.prey = 1
    assert ai._pick_target(men)[2] in [b.id for b in big]
    ai.prey = 2
    assert ai._pick_target(men)[2] == small[0].id


def test_the_choice_does_not_jump():
    w, ai, big, small, far = ffa()
    third = [w.spawn_building(2, r, 4 + 5 * i, 52) for i, r in enumerate(
        ("main_building", "refinery", "vehicle_factory", "refinery"))]
    know(ai, *big, *third)
    ai.prey, ai.prey_t = 1, w.time - 10.0
    ai._judge_foes([1, 2])
    assert ai.beaten == [] and ai.prey == 1                 # (2 is nearer, but not long enough ago)
    w.time += ai_mod.PREY_HOLD
    ai.wave = [w.units_of(0)[0].id]
    ai._judge_foes([1, 2])
    assert ai.prey == 1                                     # not with a wave in the field
    ai.wave = []
    ai._judge_foes([1, 2])
    assert ai.prey == 2
    know(ai, *big, *third, *far)
    ai.prey, ai.prey_t = 3, w.time - 1e6
    ai._judge_foes([1, 2, 3])
    assert ai.prey == 3                                     # a beaten one is not dropped


def test_allies_are_never_chosen():
    w, ai, big, small, far = ffa()
    for p, t in zip(w.players, (1, 2, 1, 2)):
        p.team = t
    w = World.from_dict(json.loads(json.dumps(w.to_dict())))
    if not w.allied(0, 2):
        pytest.skip("teams are set up differently")
    ai2 = AIController.from_dict(w, ai.to_dict())
    ai2.known_buildings = {i: v for i, v in ai2.known_buildings.items() if v[8] != 2}
    ai2._watch_foes()
    assert ai2.prey in (1, 3) and 2 not in ai2.beaten


# -- the waves -----------------------------------------------------------------------------------
def test_a_beaten_enemy_gets_the_next_wave_at_once():
    w, ai = duel()
    men = army(w, 10)
    ai.wave_no, ai.next_attack_t = 9, w.time + 100.0        # (a usual wave: 24 units)
    ai._manage_wave(men)
    assert not ai.wave and ai.next_attack_t == w.time + ai_mod.FINISH_PAUSE
    w.time += ai_mod.FINISH_PAUSE
    ai._manage_wave(men)
    assert sorted(ai.wave) == sorted(u.id for u in men)     # nobody has to stay at home


def test_the_base_is_not_emptied_next_to_another_strong_enemy():
    w, ai, big, small, far = ffa()
    ai._judge_foes([1, 2, 3])
    men = w.units_of(0)
    ai.wave_no, ai.next_attack_t = 9, 0.0
    ai._maybe_launch(men)
    assert len(ai.wave) == len(men) - ai.prof["keep_home"]
    ai.wave, ai.defending = [], True
    ai._maybe_launch(men)
    assert not ai.wave                                      # nobody leaves a base under attack


def test_a_full_army_does_not_wait():
    w, ai = duel(left=("main_building", "refinery", "barracks"))
    men = army(w, 23)
    ai.wave_no, ai.next_attack_t = 9, w.time + 100.0
    ai._shorten_pause(men)
    assert ai.next_attack_t == w.time + 100.0
    men += army(w, 1, 24, 24)
    ai._shorten_pause(men)
    assert ai.next_attack_t == w.time + ai.prof["full_pause"]


@pytest.mark.parametrize("beaten", [True, False])
def test_the_rest_of_a_wave_stays_with_a_beaten_enemy(beaten):
    w, ai = duel(looked=beaten)
    rest = army(w, 3, 70, 70)
    ai.wave, ai.wave_size0, ai.wave_no = [u.id for u in rest], 12, 5
    ai._choose_wave_target()
    ai._drive_wave_body()
    assert bool(ai.wave) == beaten
    if beaten:                                              # ... but not against more than it can take
        army(w, 9, 72, 72, "heavy", 1)
        for _ in range(int(0.5 / SIM_DT)):
            w.update(SIM_DT)
        ai._drive_wave_body()
        assert not ai.wave


# -- the remains ---------------------------------------------------------------------------------
def hunt_game(role, x, y):
    w = world(3, [(4, 4), (80, 80), (88, 4)])
    w.spawn_building(2, "main_building", 88, 4)
    if role == "oil_rig":
        w.spawn_building(1, role, *w.map.land_fields()[-1].rig_spots[0])
    else:
        w.spawn_unit(1, role, T(x), T(y))
    ai = brain(w)
    ai.foe_look = {1: w.time - 200.0}   # (its base was destroyed)
    return w, ai


@pytest.mark.parametrize("role", ["oil_rig", "heavy_heli"])
def test_a_squad_finds_the_last_of_an_enemy(role):
    w, ai = hunt_game(role, 70, 60)
    men = army(w, 6, role="aa_jeep") + army(w, 6, 16, 20)
    w.update(SIM_DT)
    home = ai._manage_hunt(men, False)
    squad = set(ai.hunt["units"])
    assert ai.hunt["foe"] == 1 and len(squad) == 5 and len(home) == len(men) - 5
    end = w.time + 420.0
    while not w.players[1].defeated and w.time < end:
        for _ in range(int(0.5 / SIM_DT)):
            w.update(SIM_DT)
        ai._think_intel()
        ai._manage_hunt([u for u in w.units_of(0) if u.id not in squad], False)
    assert w.players[1].defeated
    ai._manage_hunt([], False)
    assert ai.hunt is None and w.winner is None             # (player 2 was not touched)


def test_a_wave_that_only_searches_gives_the_squad():
    w, ai = hunt_game("oil_rig", 0, 0)
    wave, few = army(w, 12, 60, 60, "heavy"), army(w, 3, role="aa_jeep")
    ai.wave, ai.wave_size0 = [u.id for u in wave], 16
    ai.wave_target = [T(70), T(70), 99]                     # (it still has a building to shoot at)
    assert ai._manage_hunt(few, False) == few and ai.hunt is None and len(ai.wave) == 12
    ai.wave_target = [T(70), T(70), None]
    home, squad = ai._manage_hunt(few, False), set(ai.hunt["units"])
    assert len(squad) == 5 and squad & {u.id for u in few}  # (the only ones that hit aircraft)
    assert sorted(ai.wave + [u.id for u in home] + list(squad)) == [u.id for u in wave + few]
    assert ai.wave_size0 == 16 - (12 - len(ai.wave))


def test_somebody_in_the_squad_can_shoot_at_aircraft():
    """(The Coalition's rocket truck only hits aircraft that a scanner has marked.)"""
    w = world(2, [(4, 4), (80, 80)])
    ai = brain(w)
    trucks = army(w, 8, role="rocket_truck")
    heli = w.spawn_unit(1, "light_heli", T(24), T(16))
    assert not any(u.can_attack(heli) for u in trucks) and ai._hunt_squad(trucks, 0) == []
    squad = ai._hunt_squad(trucks + army(w, 2, 20, 20), 0)
    assert len(squad) == 5 and any(u.can_attack(heli) for u in squad)
    job = {"foe": 1, "units": [u.id for u in trucks], "x": None, "y": None, "t": w.time, "seen": []}
    for _ in range(int(0.5 / SIM_DT)):
        w.update(SIM_DT)
    assert not ai._drive_hunt(job, trucks) and ai._drive_hunt(job, squad)


def test_no_squad_without_need_or_without_units():
    w, ai = hunt_game("oil_rig", 0, 0)
    men = army(w, 12, role="aa_jeep")
    assert ai._manage_hunt(men, True) == men and ai.hunt is None        # the base is under attack
    assert ai._manage_hunt(men[:6], False) == men[:6] and ai.hunt is None
    ai.foe_look = {}                                        # (never seen: it may have a whole base)
    assert ai._manage_hunt(men, False) == men and ai.hunt is None


def test_after_a_hunt_in_vain_the_next_one_waits_longer():
    """(A last U-boat under water is not found: no squad after the other into the others' guns.)"""
    w, ai = hunt_game("oil_rig", 0, 0)
    men = army(w, 12, role="aa_jeep")
    waits = []
    for back in (False, False, False, False, True):
        w.time = ai.hunt_rest.get(1, (w.time,))[0]
        ai._manage_hunt(men, False)
        assert ai.hunt["foe"] == 1
        ai.hunt["met"] = back
        ai._drive_hunt = lambda job, units: False
        ai._manage_hunt(men, False)
        del ai._drive_hunt
        waits.append(round(ai.hunt_rest[1][0] - w.time))
        assert ai.hunt is None and ai._manage_hunt(men, False) == men and ai.hunt is None
    assert waits == [60, 180, 540, 540, 60]                 # (the last one had found something)
    w.players[1].defeated = True
    ai.hunt = {"foe": 1, "units": [], "x": None, "y": None, "t": w.time, "seen": [], "met": False}
    ai._manage_hunt(men, False)
    assert ai.hunt_rest == {}


def test_the_squad_stays_out_of_another_enemys_guns_and_remembers_what_it_saw():
    w, ai = hunt_game("oil_rig", 0, 0)
    squad = army(w, 5, role="aa_jeep")
    job = {"foe": 1, "units": [u.id for u in squad], "x": None, "y": None, "t": w.time, "seen": []}
    cells = ai._hunt_cells()
    assert ai._drive_hunt(job, squad)
    first = cells[job["i"]]
    ai._danger_at = lambda x, y: 1e9 if (x, y) == first[:2] else 0.0
    job.update(x=None, seen=[])
    assert ai._drive_hunt(job, squad) and cells[job["i"]] != first
    ai._danger_at = lambda x, y: 0.0
    ai.seen_units[999] = ["light_heli", w.time - 30.0, T(88), T(20), "raiders", 1]
    assert ai._drive_hunt(job, squad) and job["x"] is None
    assert all(ai_mod._dist(*u.goal, T(88), T(20)) < 4 * TILE for u in squad)


def test_a_side_without_oil_hunts_too():
    w, ai = hunt_game("oil_rig", 0, 0)
    army(w, 12, role="aa_jeep")
    ai.last_on, ai.broke_t = True, w.time
    ai._last_stand = lambda: True
    ai._think_intel()
    ai._think_military()
    assert ai.hunt is not None and len(ai.hunt["units"]) == 5
    ai._call_everybody(ai._classify_units()[2])
    assert ai.hunt is not None


def small_wave(towers):
    """Half a wave at home; the beaten player 2 has a power plant left, under towers or not."""
    w, ai, big, small, far = ffa()
    for i in range(towers):
        small.append(w.spawn_building(2, "cannon_tower", 8 + 3 * (i % 2), 60 + 3 * (i // 2)))
    know(ai, *big, *small, *far)
    ai._judge_foes = lambda foes: None
    ai.beaten, ai.prey, ai.edge = [2], 2, False
    ai.wave_no, ai.next_attack_t = 5, w.time - 1.0
    men = [u for u in w.units_of(0) if u.weapons][:ai._wave_size() // 2 + 1]
    assert 4 <= len(men) < ai._wave_size()
    return w, ai, men, small


def test_half_a_wave_goes_for_the_beaten_enemy_only():
    w, ai, men, small = small_wave(0)
    ai._maybe_launch(men)
    assert ai.wave and ai.wave_target[2] == small[0].id and ai.wave_for == 2
    # the last building falls: home, not on to the strong neighbour
    w.kill(small[0])
    del ai.known_buildings[small[0].id]
    ai._choose_wave_target()
    assert ai.wave == [] and ai.wave_target is None
    # what is left stands under too many guns: no launch at somebody else instead
    w, ai, men, small = small_wave(6)
    assert ai._pick_target(men, force=False) is None or not ai._goal_of(ai._pick_target(men), 2)
    ai._maybe_launch(men)
    assert ai.wave == [] and ai.wave_no == 5


def test_the_search_does_not_lead_into_a_fire():
    w, ai = hunt_game("oil_rig", 0, 0)
    squad = army(w, 5, role="aa_jeep")
    job = {"foe": 1, "units": [u.id for u in squad], "x": None, "y": None, "t": w.time, "seen": []}
    assert ai._drive_hunt(job, squad)
    tx, ty = int(job["x"] // TILE), int(job["y"] // TILE)
    w.pf.add_fire(tx, ty, 1)
    job.update(x=None, seen=[])
    assert ai._drive_hunt(job, squad)
    assert not w.pf.burning(int(job["x"] // TILE), int(job["y"] // TILE))


# -- saves ---------------------------------------------------------------------------------------
def test_the_state_is_saved_and_old_saves_load():
    w, ai, big, small, far = ffa()
    ai._watch_foes()
    ai.hunt = {"foe": 3, "units": [5, 6], "x": 100.0, "y": 200.0, "t": 880.0, "i": 7, "seen": [1, 2],
               "met": True}
    ai.hunt_rest, ai.wave_for = {2: [950.0, 2]}, 2
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    for k in ("foe_look", "beaten", "edge", "prey", "prey_t", "judged_t", "hunt", "hunt_rest",
              "wave_for"):
        assert getattr(ai2, k) == getattr(ai, k), k
    # a hunt that has no square yet comes back the same, too
    w4, ai4 = hunt_game("oil_rig", 0, 0)
    ai4._drive_hunt = lambda job, units: True
    ai4._manage_hunt(army(w4, 12), False)
    assert ai4.hunt is not None
    d4 = json.loads(json.dumps(ai4.to_dict()))
    assert AIController.from_dict(w4, d4).to_dict() == d4
    del d["finish"]
    d["seen_units"] = [[9, "soldier", w.time, 100.0, 100.0, "raiders"]]     # (without the owner)
    ai3 = AIController.from_dict(w, d)
    assert ai3.prey is None and ai3.beaten == [] and ai3.hunt is None and ai3.hunt_rest == {}
    ai3._watch_foes()
    assert ai3.prey == 1 or ai3.prey == 2
