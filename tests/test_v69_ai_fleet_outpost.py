"""Section 70: AI fleet patrols, ships shelling marks, the Recon Outpost, Longbow
anti-air posts and more home artillery."""
import json

from wasteland.ai import AIController, PROFILES
from wasteland.settings import SIM_DT, TILE

from test_v35_water_ai import BAND, connected_arena, run
from test_v57_ai_warships import coalition_arena, unlock


def T(v):
    return (v + 0.5) * TILE


def land_ai(difficulty="hard"):
    """A flat connected arena with the Coalition (player 0) as the AI."""
    w, _raider_ai = connected_arena()
    w.players[0].oil = 20000.0
    ai = AIController(w, 0, difficulty)
    ai.strict = True
    ai.next_attack_t = 1e9
    return w, ai


def test_profiles_scale_with_the_difficulty():
    n = [PROFILES[d]["outposts"] for d in ("easy", "normal", "hard")]
    assert n[0] == 0 and n[1] >= 1 and n[2] >= n[1]
    assert [PROFILES[d]["aa_posts"] for d in ("easy", "normal", "hard")] == [1, 2, 3]
    assert not PROFILES["easy"]["navy_sweep"] and PROFILES["hard"]["navy_sweep"]
    art = [PROFILES[d]["artillery"] for d in ("easy", "normal", "hard")]
    assert art == sorted(art) and art[2] >= 3


def test_a_fleet_without_a_target_patrols_the_enemy_side():
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="hard", n_ships=2)
    ai.known_buildings.clear()          # (nothing in reach is known)
    ai.next_attack_t = 1e9
    assert ai._fleet_target(ships) is None
    pts = ai._sweep_points(ships)
    assert pts
    for x, y in pts:
        assert w.npf.passable(int(x // TILE), int(y // TILE))
        assert ((x - harbor.x) ** 2 + (y - harbor.y) ** 2) ** 0.5 >= 10 * TILE
    run(w, ai, 30, lambda: ai.fleet is not None)
    assert ai.fleet is not None and ai.fleet["kind"] == "sweep"
    assert ai.navy["sweeps"] >= 1
    x0 = [s.x for s in ships]
    run(w, ai, 20)
    assert any(abs(s.x - a) > TILE for s, a in zip(ships, x0)), "the ships sail out"
    # the patrol survives a save
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert ai2.fleet is not None and ai2.fleet["kind"] == "sweep" and ai2.fleet["pts"]


def test_easy_fleets_stay_home():
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="easy", n_ships=2)
    ai.prof = dict(ai.prof, warships=2)
    ai.known_buildings.clear()
    ai.next_attack_t = 1e9
    run(w, ai, 30)
    assert ai.fleet is None and ai.navy["sweeps"] == 0


def test_a_patrol_turns_into_a_raid_when_it_finds_a_target():
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="hard", n_ships=2, fog=True)
    ai.known_buildings.clear()
    ai.next_attack_t = 1e9
    ref = w.spawn_building(1, "refinery", BAND - 4, 52)     # on the Raiders' shore
    hp0 = ref.hp
    run(w, ai, 240, lambda: ref.hp < hp0)
    assert ai.navy.get("sweeps", 0) >= 1
    assert ai.navy["raids"] >= 1 and ref.hp < hp0, "found on patrol and shelled"


def outpost_setup():
    w, ai = land_ai("hard")
    unlock(w, 0, "recon_drop")
    hq = ai._hq()
    truck = w.spawn_unit(0, "cannon_truck", hq.x, hq.y + 5 * TILE)
    ai.artillery[truck.id] = [truck.x, truck.y]
    jeep = w.spawn_unit(0, "patrol_jeep", hq.x + 3 * TILE, hq.y + 4 * TILE)
    snipers = [w.spawn_unit(0, "sniper", hq.x + (4 + i) * TILE, hq.y + 4 * TILE)
               for i in range(2)]
    w.time = 400.0
    return w, ai, truck, jeep, snipers


def test_the_ai_forms_a_recon_outpost_and_hides_it_ahead_of_the_base():
    w, ai, truck, jeep, snipers = outpost_setup()
    assert ai._outpost_possible() and ai._outpost_crew_wanted() == 2
    run(w, ai, 200, lambda: ai.outpost is not None and ai.outpost["state"] == "post")
    assert ai.outpost is not None and ai.outpost["state"] == "post"
    assert ai.outpost["jeep"] == jeep.id and jeep.outpost_ready
    assert ai.outposts_formed == 1
    hq = ai._hq()
    assert ((jeep.x - truck.x) ** 2 + (jeep.y - truck.y) ** 2) ** 0.5 > 4 * TILE
    # ... saved and loaded
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert ai2.outpost == ai.outpost and ai2.outposts_formed == 1


def test_the_outpost_marks_targets_for_the_fortified_artillery():
    w, ai, truck, jeep, snipers = outpost_setup()
    run(w, ai, 200, lambda: ai.outpost is not None and ai.outpost["state"] == "post")
    run(w, ai, 15, lambda: truck.fortified)
    assert truck.fortified
    # an enemy group in the outpost's mark range and between the artillery's rings
    fx, fy = ai._front_dir()
    ex, ey = truck.x + fx * 12 * TILE, truck.y + fy * 12 * TILE
    assert ((ex - jeep.x) ** 2 + (ey - jeep.y) ** 2) ** 0.5 > 5 * TILE
    foes = [w.spawn_unit(1, "soldier", ex + i * 20, ey) for i in range(4)]
    for f in foes:
        f.hold_fire = True
    marks0 = ai.marks
    run(w, ai, 40, lambda: truck.order == "bombard")
    assert ai.marks > marks0, "the outpost marked them"
    assert w.mark_of(jeep.id) is not None
    assert truck.order == "bombard", "and the artillery shells the mark"


def test_a_damaged_outpost_folds_up_and_drives_home():
    w, ai, truck, jeep, snipers = outpost_setup()
    run(w, ai, 200, lambda: ai.outpost is not None and ai.outpost["state"] == "post")
    jeep.hp = jeep.max_hp * 0.3
    run(w, ai, 3)
    assert ai.outpost is not None and ai.outpost["state"] == "back"
    run(w, ai, 120, lambda: ai.outpost is None)
    assert ai.outpost is None and jeep.fortify_state == ""


def test_no_outpost_without_the_upgrade_and_none_for_the_raiders():
    w, ai = land_ai("hard")
    assert ai._outpost_possible() and ai._outpost_crew_wanted() == 0
    w2, rai = connected_arena()
    assert not rai._outpost_possible()
    easy = AIController(w, 0, "easy")
    assert not easy._outpost_possible()


def test_longbows_fortify_as_anti_air_while_aircraft_are_about():
    w, ai = land_ai("hard")
    hq = ai._hq()
    tanks = [w.spawn_unit(0, "rocket_truck", hq.x + (3 + 2 * i) * TILE, hq.y + 5 * TILE)
             for i in range(4)]
    assert all(ai._is_aa_tank(t) and not ai._is_artillery_truck(t) for t in tanks)
    run(w, ai, 10)
    assert not ai.aa_posts and not any(t.fortify_state for t in tanks)
    ai.air_seen_t = ai.time
    run(w, ai, 60, lambda: sum(t.fortified for t in tanks) >= 3)
    assert len(ai.aa_posts) == ai.prof["aa_posts"] == 3
    assert sum(t.fortified for t in tanks) == 3, "three posts, the fourth stays mobile"
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).aa_posts == ai.aa_posts
    # no aircraft for a while: one stands guard (section 84), the others fold up
    ai.air_seen_t = 0.0
    w.time = 300.0
    run(w, ai, 15, lambda: sum(bool(t.fortify_state) for t in tanks) == 1)
    assert len(ai.aa_posts) == 1 == sum(bool(t.fortify_state) for t in tanks)
    # the enemy never flew: none
    ai.air_seen_t = -1e9
    run(w, ai, 15, lambda: not any(t.fortify_state for t in tanks))
    assert not ai.aa_posts and not any(t.fortify_state for t in tanks)


def test_corvettes_shell_marks_while_they_sail():
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty="hard", n_ships=1)
    ai.fleet_next_t = 1e9
    ai.next_attack_t = 1e9
    s = ships[0]
    assert s.mark_ready and not s.marks_artillery
    assert ai._arty_mark_range(s) > s.range_vs(foe_hq)
    sn = w.spawn_unit(0, "sniper", s.x + 2 * TILE, s.y - 4 * TILE)
    foes = [w.spawn_unit(1, "soldier", sn.x + 9 * TILE + i * 20, sn.y) for i in range(4)]
    for f in foes:
        f.hold_fire = True
    run(w, ai, 40, lambda: s.order == "bombard")
    assert s.order == "bombard", "the corvette fires at the sniper's mark"
