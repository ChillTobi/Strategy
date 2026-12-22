"""The computer player uses the Corvette's Auxiliary module (ARCHITECTURE.md
section 71).

A Coalition AI switches a corvette to Auxiliary at its Main Dock and lets a
Longbow (enemy aircraft over its waters) or a Bastion (shore targets; hard:
a spare corvette) board its stern; once the reason has passed the vehicle is
put ashore again and the corvette goes back to Mining.  Uses the island arena
of ``test_v57_ai_warships`` (Coalition AI = player 0 on the right land).
"""
import json

from wasteland import data
from wasteland.ai import AIController, AUX_AIR_S
from wasteland.mapgen import GameMap
from wasteland.settings import TILE
from wasteland.world import World

from test_v35_water_ai import T, paint, run
from test_v57_ai_warships import coalition_arena


def setup(difficulty="normal", n_ships=2, vehicle="rocket_truck"):
    w, ai, harbor, ships, foe_hq = coalition_arena(difficulty, n_ships=n_ships)
    ai.next_attack_t = 1e9
    ai.fleet_next_t = 1e9                   # (no raids)
    v = w.spawn_unit(0, vehicle, T(48), T(28)) if vehicle else None
    if vehicle == "rocket_truck":
        # the AI's anti-air posts (section 70) fortify as many Longbows as its
        # profile says: keep one more, farther from the harbor, for the deck
        away = 1.0 if v.x >= harbor.x else -1.0
        for k in range(int(ai.prof.get("aa_posts", 0))):
            w.spawn_unit(0, vehicle, v.x + away * (4 + 3 * k) * TILE, v.y)
    return w, ai, harbor, ships, v


def air_threat(w, ai, harbor):
    """A Raiders helicopter over the water by the harbor is noted, then gone."""
    h = w.spawn_unit(1, "light_heli", harbor.x - 8 * TILE, harbor.y + 2 * TILE)
    run(w, ai, 2)
    assert ai.aux_air_t > 0, "enemy aircraft at sea are an air threat"
    w.kill(h)
    run(w, ai, 1)


def s_deck(ships):
    return decked(ships)[0].deck.role


def decked(ships):
    return [s for s in ships if s.alive and s.deck is not None]


def equip_longbow(difficulty="normal"):
    w, ai, harbor, ships, v = setup(difficulty)
    air_threat(w, ai, harbor)
    run(w, ai, 120, lambda: decked(ships))
    run(w, ai, 3)                           # (the fleet notes the boarding)
    got = decked(ships)
    return w, ai, harbor, ships, (got[0].deck if got else v)   # (the one that boarded)


def test_profiles_limit_auxiliary_corvettes():
    p = {d: AIController(World(1, "small", _empty=True), 0, d) for d in ("easy", "normal", "hard")}
    assert [p[d]._aux_cap(4) for d in p] == [0, 1, 2]       # (easy: not yet)
    assert p["hard"]._aux_cap(2) == 1 and p["hard"]._aux_cap(1) == 1
    assert p["normal"]._aux_cap(4) == 1
    assert not p["easy"].prof["aux_train"] and p["normal"].prof["aux_train"]


def test_a_longbow_boards_when_enemy_aircraft_threaten_the_sea():
    w, ai, harbor, ships, v = equip_longbow()
    got = decked(ships)
    assert len(got) == 1 and got[0].deck is v and v.id not in w.entities
    s = got[0]
    assert s.ship_module == "aux" and v.carried_by == s.id
    assert ai.navy["aux_equips"] == 1 and ai.navy["aux_t"] > 0 and ai.aux_job is None
    assert "tank_rocket_aa" in [wp.id for wp in s.weapons]
    other = [o for o in ships if o is not s][0]
    assert other.ship_module == "mining", "normal: at most one auxiliary corvette"
    # no mines from the auxiliary one
    w.players[0].upgrades.append("sea_mines")
    assert ai._lay_mines([s], harbor) == [s] and ai.mine_job is None


def test_hard_puts_a_bastion_on_a_spare_corvette():
    w, ai, harbor, ships, v = setup("hard", n_ships=3, vehicle="heavy")
    run(w, ai, 150, lambda: decked(ships))
    run(w, ai, 3)
    got = decked(ships)
    assert len(got) == 1 and got[0].deck.role == "heavy"
    assert "heavy_cannon" in [wp.id for wp in got[0].weapons]
    assert sum(1 for s in ships if s.ship_module == "mining") == 2


def test_easy_waits_long_and_never_trains_a_vehicle():
    w, ai, harbor, ships, v = setup("easy", n_ships=1, vehicle=None)
    air_threat(w, ai, harbor)
    run(w, ai, 20)
    assert ai.aux_job is None and ships[0].ship_module == "mining", "too early for easy"
    w.time = ai.prof["aux_after"] + 1.0
    ai.aux_air_t = w.time
    run(w, ai, 20)
    assert ai.aux_job is None and ai.navy["aux_trains"] == 0, "easy trains none for the deck"
    # (the first Longbow is the base's anti-air post, the second one boards)
    lbs = [w.spawn_unit(0, "rocket_truck", T(48), T(26 + 2 * i)) for i in range(2)]
    ai.aux_air_t = w.time
    run(w, ai, 120, lambda: decked(ships))
    run(w, ai, 3)
    assert ships[0].deck in lbs and ai.navy["aux_equips"] == 1


def test_the_vehicle_goes_ashore_and_the_corvette_back_to_mining():
    w, ai, harbor, ships, v = equip_longbow()
    s = decked(ships)[0]
    run(w, ai, 10)
    assert s.deck is v, "kept while the threat is recent"
    ai.aux_air_t = w.time - AUX_AIR_S - 1.0
    run(w, ai, 120, lambda: s.ship_module == "mining")
    assert s.ship_module == "mining" and s.deck is None
    assert v.alive and v.id in w.entities and v.carried_by is None and not v.defn.naval
    assert ai.navy["aux_unloads"] == 1 and ai.aux_job is None


def test_a_corvette_lost_with_a_vehicle_aboard():
    w, ai, harbor, ships, v = equip_longbow()
    s = decked(ships)[0]
    w.kill(s)
    run(w, ai, 3)
    assert ai.navy["aux_losses"] == 1 and s.id not in ai.aux_decks
    assert not v.alive or v.id not in w.entities
    assert ai.aux_job is None or ai.aux_job["ship"] != s.id


def test_state_round_trips_and_a_game_saved_mid_equip_continues_identically(monkeypatch):
    w, ai, harbor, ships, v = setup()
    air_threat(w, ai, harbor)
    run(w, ai, 60, lambda: ai.aux_job is not None and ai.aux_job["veh"] is not None)
    assert ai.aux_job is not None and ai.aux_job["kind"] == "rocket_truck"
    d = json.loads(json.dumps(ai.to_dict()))
    assert AIController.from_dict(w, d).to_dict() == d
    old = json.loads(json.dumps(d))
    del old["navy"]["aux"]
    ai0 = AIController.from_dict(w, old)
    assert ai0.aux_job is None and ai0.aux_air_t < 0
    wd = json.loads(json.dumps(w.to_dict()))
    real = GameMap.from_dict
    monkeypatch.setattr(GameMap, "from_dict", staticmethod(lambda md: paint(real(md))))
    w2 = World.from_dict(wd)
    w2.water = "islands"
    ai2 = AIController.from_dict(w2, d)
    ai2.strict = True
    run(w, ai, 60)
    run(w2, ai2, 60)
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
    assert json.loads(json.dumps(ai2.to_dict())) == json.loads(json.dumps(ai.to_dict()))
    assert ai.navy["aux_equips"] == 1 and s_deck(ships) in data.DECK_WEAPONS
