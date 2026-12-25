"""Teams (section 80): allies do not fight each other, share vision and win together."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import saveload
from wasteland.ai import AIController
from wasteland.app import sanitize_players
from wasteland.mapgen import DIRT, OIL
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World
from tests.test_v3_air import T, disarm, run


def arena(teams=None, fog=False, n=3, seed=11):
    """Flat empty medium world with ``n`` players; ``teams``: team per slot."""
    slots = [{"faction": "coalition" if i % 2 == 0 else "raiders", "ai": i > 0}
             for i in range(n)]
    if teams is not None:
        for sl, t in zip(slots, teams):
            sl["team"] = t
    w = World(seed, "medium", fog_of_war=fog, _empty=True, players=slots)
    m = w.map
    for i, t in enumerate(m.tiles):
        if t != OIL:
            m.tiles[i] = DIRT
    w.refresh_terrain()
    w.update(SIM_DT)
    return w


def keep_alive(w):
    """A far-away building per player so that nobody is defeated by accident."""
    return [w.spawn_building(p.id, "power_plant", 60 + 8 * p.id, 80) for p in w.players]


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def test_default_is_a_free_for_all():
    w = arena()
    assert [p.team for p in w.players] == [0, 1, 2]
    for a in range(3):
        assert w.allied(a, a) and not w.hostile(a, a)
        assert w.team_pids(a) == [a]
        for b in range(3):
            if a != b:
                assert w.hostile(a, b) and not w.allied(a, b)
    # unknown pids are hostile to everyone (but equal to themselves)
    assert w.hostile(0, None) and w.hostile(0, 7) and w.hostile(-1, 0)
    assert w.allied(None, None)


def test_team_slots_and_queries():
    w = arena(teams=[0, 0, 1])
    assert [p.team for p in w.players] == [0, 0, 1]
    assert w.allied(0, 1) and w.allied(1, 0) and not w.hostile(0, 1)
    assert w.hostile(0, 2) and w.hostile(1, 2)
    assert w.team_pids(0) == [0, 1] and w.team_pids(1) == [0, 1] and w.team_pids(2) == [2]
    assert w.hostile(0, 9) and w.hostile(None, 1) and w.team_pids(9) == [9]
    # assigning Player.team takes effect at once
    w.players[1].team = 1
    assert w.hostile(0, 1) and w.allied(1, 2) and w.team_pids(2) == [1, 2]


def test_slot_sanitising_keeps_valid_teams():
    slots = World.player_slots([{"faction": "coalition", "ai": False, "team": 1},
                                {"faction": "raiders", "ai": True, "team": "x"},
                                {"faction": "raiders", "ai": True, "team": 1}])
    assert [s["team"] for s in slots] == [1, 1, 1]
    raw = [{"faction": "coalition", "team": 1}, {"faction": "raiders", "team": 1},
           {"faction": "raiders", "team": 5}, {"faction": "raiders", "team": True}]
    assert [s["team"] for s in sanitize_players(raw, "medium")] == [1, 1, 2, 3]
    assert [s["team"] for s in sanitize_players(None, "medium")] == [0, 1]


# ---------------------------------------------------------------------------
# targeting
# ---------------------------------------------------------------------------
def test_free_for_all_units_shoot_each_other():
    w = arena()
    keep_alive(w)
    a = w.spawn_unit(0, "soldier", T(10), T(20))
    b = w.spawn_unit(1, "soldier", T(13), T(20))
    run(w, 3.0)
    assert a.hp < a.max_hp and b.hp < b.max_hp


def test_allies_do_not_target_each_other_but_both_target_a_third_player():
    w = arena(teams=[0, 0, 1])
    keep_alive(w)
    a = w.spawn_unit(0, "soldier", T(10), T(20))
    b = w.spawn_unit(1, "soldier", T(13), T(20))
    tower = w.spawn_building(1, "cannon_tower", 10, 23)
    run(w, 3.0)
    assert a.hp == a.max_hp and b.hp == b.max_hp and tower.hp == tower.max_hp
    assert a.target_id is None and b.target_id is None and tower.target_id is None
    assert w.find_target(a) is None and w.find_target(b) is None
    foe = w.spawn_unit(2, "heavy", T(12), T(18))
    disarm(foe)
    run(w, 1.0)
    assert a.target_id == foe.id and b.target_id == foe.id
    assert foe.hp < foe.max_hp
    assert a.hp == a.max_hp and b.hp == b.max_hp


def test_attack_orders_on_allies():
    w = arena(teams=[0, 0, 1])
    keep_alive(w)
    a = w.spawn_unit(0, "soldier", T(10), T(20))
    b = w.spawn_unit(1, "soldier", T(13), T(20))
    foe = w.spawn_unit(2, "soldier", T(40), T(40))
    # a right-click on an ally is a plain move, on an enemy an attack
    assert w.smart_action([a.id], b.x, b.y) == "move"
    assert w.smart_action([a.id], foe.x, foe.y) in ("attack", "move")
    assert w.cmd_attack([a.id], b.id) == 0 and a.target_id is None
    assert w.attack_action([a.id], b.x, b.y) == "force_attack"
    # the ATTACK command (force) works like on an own unit
    assert w.cmd_attack([a.id], b.id, force=True) == 1
    run(w, 2.0)
    assert b.hp < b.max_hp
    assert b.target_id is None          # ... and an ally never shoots back


def test_retaliation_and_alerts_skip_allies():
    w = arena(teams=[0, 0, 1])
    keep_alive(w)
    a = w.spawn_unit(0, "soldier", T(10), T(20))
    b = w.spawn_unit(1, "soldier", T(13), T(20))
    w.drain_events()
    w.damage(b, 5.0, a.owner, a.id)
    assert b.target_id is None
    assert not [e for e in w.drain_events() if e["type"] == "under_attack"]


# ---------------------------------------------------------------------------
# damage
# ---------------------------------------------------------------------------
def _splash_case(teams):
    w = arena(teams=teams)
    keep_alive(w)
    # (the Artillery: the Bastion Tank's shell has no blast any more, section 111)
    tank = w.spawn_unit(0, "cannon_truck", T(10), T(20))
    foe = w.spawn_unit(2, "heavy", T(15), T(20))
    by = w.spawn_unit(1, "soldier", T(15) + 12, T(20))      # inside the shell's blast
    own = w.spawn_unit(0, "soldier", T(15) - 12, T(20))
    disarm(foe, by, own)
    w.cmd_attack([tank.id], foe.id)
    run(w, 6.0)
    assert foe.hp < foe.max_hp
    return by, own


def test_splash_spares_allies_like_own_units():
    by, own = _splash_case(None)
    assert own.hp == own.max_hp
    assert (not by.alive) or by.hp < by.max_hp          # free-for-all: the bystander is hit
    by, own = _splash_case([0, 0, 1])
    assert own.hp == own.max_hp
    assert by.alive and by.hp == by.max_hp              # an ally is spared like an own unit


# ---------------------------------------------------------------------------
# vision
# ---------------------------------------------------------------------------
def test_allies_share_vision():
    w = arena(teams=[0, 0, 1], fog=True)
    keep_alive(w)
    w.spawn_unit(0, "soldier", T(10), T(10))
    scout = w.spawn_unit(1, "soldier", T(40), T(40))
    foe = w.spawn_unit(2, "heavy", T(42), T(40))
    disarm(scout, foe)
    run(w, 0.5)
    assert w.tile_visible(1, 40, 40) and w.tile_visible(0, 40, 40)
    assert w.players[0].explored[40 * w.map.width + 40] == 1
    assert not w.tile_visible(2, 10, 10)
    assert w.is_visible_to(scout, 0) and w.is_visible_to(foe, 0)
    assert foe in w.visible_enemies(0) and scout not in w.visible_enemies(0)
    # the enemy shares nothing: it sees the scout next to it, not player 0's man
    assert not w.tile_visible(2, 10, 10)


def test_free_for_all_shares_no_vision():
    w = arena(fog=True)
    keep_alive(w)
    w.spawn_unit(0, "soldier", T(10), T(10))
    scout = w.spawn_unit(1, "soldier", T(40), T(40))
    disarm(scout)
    run(w, 0.5)
    assert w.tile_visible(1, 40, 40) and not w.tile_visible(0, 40, 40)
    assert not w.is_visible_to(scout, 0)


def test_hidden_ally_units_are_visible_to_me():
    for fog in (False, True):
        w = arena(teams=[0, 0, 1], fog=fog)
        keep_alive(w)
        sn = w.spawn_unit(1, "sniper", T(30), T(30))
        w.spawn_unit(2, "soldier", T(30), T(33)).weapons = []
        run(w, 2.0)
        assert sn.hidden
        assert w.is_visible_to(sn, 0) and w.is_visible_to(sn, 1)
        assert not w.is_visible_to(sn, 2)
        assert w.entity_at(sn.x, sn.y, visible_to=0) is sn


# ---------------------------------------------------------------------------
# victory
# ---------------------------------------------------------------------------
def test_victory_when_one_team_remains():
    w = arena(teams=[0, 0, 1])
    hq0, hq1, hq2 = keep_alive(w)
    run(w, 0.5)
    assert not w.game_over and w.winner is None and w.winning_team is None
    assert not w.has_won(0)
    w.drain_events()
    w.kill(hq2)
    run(w, 0.2)
    evs = w.drain_events()
    assert w.game_over and w.winner == 0 and w.winning_team == 0
    assert w.has_won(0) and w.has_won(1) and not w.has_won(2)
    over = [e for e in evs if e["type"] == "game_over"]
    assert len(over) == 1 and over[0]["winner"] == 0 and over[0]["winners"] == [0, 1]
    assert [e["pid"] for e in evs if e["type"] == "player_defeated"] == [2]


def test_a_defeated_member_of_the_winning_team_has_lost():
    w = arena(teams=[0, 0, 1])
    hq0, hq1, hq2 = keep_alive(w)
    run(w, 0.2)
    w.kill(hq0)
    run(w, 0.2)
    assert w.players[0].defeated and not w.game_over
    w.kill(hq2)
    run(w, 0.2)
    assert w.game_over and w.winner == 1 and w.winning_team == 0
    assert w.has_won(1) and not w.has_won(0) and not w.has_won(2)


def test_free_for_all_victory_is_unchanged():
    w = arena()
    hq0, hq1, hq2 = keep_alive(w)
    run(w, 0.2)
    w.kill(hq2)
    run(w, 0.2)
    assert not w.game_over
    w.drain_events()
    w.kill(hq1)
    run(w, 0.2)
    assert w.game_over and w.winner == 0 and w.winning_team == 0 and w.has_won(0)
    assert not w.has_won(1)
    over = [e for e in w.drain_events() if e["type"] == "game_over"]
    assert over == [{"type": "game_over", "winner": 0}] or (
        len(over) == 1 and "winners" not in over[0] and over[0]["winner"] == 0)


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
def test_teams_survive_save_and_load(tmp_path):
    w = arena(teams=[1, 0, 1], fog=True)
    keep_alive(w)
    w.spawn_unit(2, "soldier", T(40), T(40))
    run(w, 0.5)
    path = str(tmp_path / "teams.json")
    saveload.save_game(path, w, [], {})
    w2, _ais, _meta = saveload.load_game(path)
    assert [p.team for p in w2.players] == [1, 0, 1]
    assert w2.allied(0, 2) and w2.hostile(0, 1) and w2.team_pids(0) == [0, 2]
    run(w2, 0.2)
    assert w2.tile_visible(0, 40, 40)           # the shared vision works after loading
    # World.to_dict / from_dict directly; an old save has no "team": free-for-all
    d = w.to_dict()
    assert [p.team for p in World.from_dict(d).players] == [1, 0, 1]
    for pd in d["players"]:
        del pd["team"]
    old = World.from_dict(d)
    assert [p.team for p in old.players] == [0, 1, 2] and old.hostile(0, 2)


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------
def test_ai_enemy_pids_skip_allies():
    w = arena(teams=[0, 1, 1], n=4)
    keep_alive(w)
    ai = AIController(w, 1, "normal")
    assert ai._enemy_pids() == [0, 3]
    assert len(ai._enemy_starts()) == 2
    w.players[3].defeated = True
    assert ai._enemy_pids() == [0]
    ffa = arena(n=4)
    assert AIController(ffa, 1, "normal")._enemy_pids() == [0, 2, 3]


def test_ai_does_not_plan_against_an_ally():
    w = arena(teams=[0, 1, 1], fog=False)
    keep_alive(w)
    ally = w.spawn_unit(2, "heavy", T(20), T(20))
    mine = w.spawn_unit(1, "heavy", T(22), T(20))
    ai = AIController(w, 1, "normal")
    for _ in range(int(4.0 / SIM_DT)):
        ai.update(SIM_DT)
        w.update(SIM_DT)
    assert ally.hp == ally.max_hp and mine.hp == mine.max_hp
    assert mine.target_id != ally.id
    assert all(w.hostile(1, v[-1]) for v in ai.known_buildings.values()
               if isinstance(v[-1], int))
