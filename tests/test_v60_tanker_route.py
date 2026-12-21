"""The computer player's oil tankers sail round shore fire (ARCHITECTURE.md
section 63).

An AI plans the water route of every haul (sea rig <-> naval refinery) round
the shore guns it knows of - known enemy towers, harbor cannons, main
buildings, and guns that hit one of its tankers lately - and gives it to the
tankers (``Unit.tank_routes`` through ``World.cmd_tank_route``); a rig whose
every berth or whose best route lies under heavy fire is not hauled from.

The arena is the generated High water map of seed 3 (small) of
``test_v58_ai_sea_oil``: the Rust Raiders (player 1, the AI) pump offshore
field 6 and haul to a naval refinery at ``FAR_REF`` on the far shore of the
lake (about 30 tiles of water).  A Coalition (player 0) light tower at
``TOWER`` covers the straight way through the south-west bay; the north-east
side of the bay stays out of its reach.  The AI's harbor cannon is taken off
so the tower stands, and the tower is made very sturdy (the AI's units
would destroy it).
"""
import json
import math

from wasteland.ai import SHORE_HIT_S, SHORE_MARGIN_TILES, AIController
from wasteland.settings import TILE
from wasteland.world import World

from test_v58_ai_sea_oil import FIELD, PID, run, sea_scene

FAR_REF = (4, 34)           # naval refinery on the far shore of the south-west bay
TOWER = (9, 23)             # light tower on the bay's north-west shore
RIG_TOWER = (38, 15)        # light tower right next to the rig (covers every berth)
ENEMY = 0


def scene(difficulty="normal"):
    """The sea scene of section 61 with a finished sea rig on field 6, the
    naval refinery moved to ``FAR_REF`` and the harbor's cannon taken off."""
    w, ai, hb, ref, tanker = sea_scene(difficulty)
    ai.next_attack_t = 1e9
    f = w.map.field_by_id(FIELD)
    spot = min(t for t in f.tiles if w.can_place(PID, "sea_oil_rig", *t, builder=tanker))
    rig = w.spawn_building(PID, "sea_oil_rig", *spot, complete=False)
    w.complete_building(rig)
    w.kill(ref)
    assert w.placement_problem(PID, "refinery", *FAR_REF, wet=True) == ""
    ref = w.spawn_building(PID, "refinery", *FAR_REF, complete=False)
    w.complete_building(ref)
    w._update_power()
    hb.weapons = []
    run(w, ai, 1)
    return w, ai, hb, ref, rig, tanker


def tower(w, at=TOWER):
    t = w.spawn_building(ENEMY, "light_tower", *at, complete=False)
    w.complete_building(t)
    t.max_hp = t.hp = 1e6
    return t


class Track:
    """Damage taken, oil delivered and tiles sailed by a tanker."""

    def __init__(self, tanker):
        self.u = tanker
        self.dmg = 0.0
        self.oil = 0.0
        self.trips = 0
        self.tiles = []
        self._hp = tanker.hp
        self._cargo = tanker.cargo
        self._st = tanker.tank_state

    def __call__(self):
        u = self.u
        if u.hp < self._hp:
            self.dmg += self._hp - u.hp
        self._hp = u.hp
        if u.tank_state == "unloading" and u.cargo < self._cargo:
            self.oil += self._cargo - u.cargo
        if self._st == "unloading" and u.tank_state != "unloading":
            self.trips += 1
        self._cargo = u.cargo
        self._st = u.tank_state
        self.tiles.append((round(u.x, 3), round(u.y, 3)))
        return False


def track(w, ai, tanker, seconds, cond=None):
    tr = Track(tanker)

    def step():
        tr()
        return cond is not None and cond()
    run(w, ai, seconds, step)
    return tr


def tower_gap(t, u):
    """Tiles from the tower's footprint to the tanker."""
    x0, y0, x1, y1 = t.rect_px()
    return math.hypot(max(0.0, x0 - u.x, u.x - x1), max(0.0, y0 - u.y, u.y - y1)) / TILE


def plain(monkeypatch):
    """Turn the routes of section 63 off (the behaviour before it)."""
    monkeypatch.setattr(AIController, "_shore_routes", lambda self, t, c, l: set())


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------
def test_the_route_goes_round_a_known_tower(monkeypatch):
    w, ai, hb, ref, rig, tanker = scene()
    t = tower(w)
    ai._think_intel()
    assert t.id in ai.known_buildings
    w.cmd_tank_haul([tanker.id], rig.id)
    closest = [99.0]

    def watch():
        closest[0] = min(closest[0], tower_gap(t, tanker))
        return False
    tr = Track(tanker)
    run(w, ai, 300, lambda: tr() or watch())
    assert tr.trips >= 2 and tr.oil > 2500
    assert tr.dmg == 0.0, "the tanker sailed into the tower's reach"
    assert closest[0] > 7.0                     # (light tower: 7 tiles)
    p = ai.sea_routes[rig.id]
    assert p["ref_r"] and p["rig_r"] == list(reversed(p["ref_r"]))
    assert p["risk"] == 0.0 and not p["pause"] and p["ref"] == ref.id
    assert tanker.tank_routes == {"rig": p["rig_r"], "ref": p["ref_r"]}
    assert ai.sea["route_detours"] >= 1 and ai.sea["route_plans"] >= 1
    # the same haul without section 63 runs through the tower's fire
    plain(monkeypatch)
    w, ai, hb, ref, rig, tanker = scene()
    tower(w)
    ai._think_intel()
    w.cmd_tank_haul([tanker.id], rig.id)
    tr2 = track(w, ai, tanker, 300)
    assert tr2.dmg > 100.0 and tanker.tank_routes == {}


def test_without_a_tower_the_route_is_the_plain_one(monkeypatch):
    w, ai, hb, ref, rig, tanker = scene()
    w.cmd_tank_haul([tanker.id], rig.id)
    tr = track(w, ai, tanker, 200)
    assert tr.trips >= 1
    assert tanker.tank_routes == {} and ai.sea_routes[rig.id]["ref_r"] == []
    assert ai.sea["route_detours"] == 0
    plain(monkeypatch)
    w2, ai2, hb2, ref2, rig2, tanker2 = scene()
    w2.cmd_tank_haul([tanker2.id], rig2.id)
    tr2 = track(w2, ai2, tanker2, 200)
    assert tr.tiles == tr2.tiles               # sailed exactly as before


def test_a_tower_that_appears_mid_haul_makes_a_new_route():
    w, ai, hb, ref, rig, tanker = scene()
    w.cmd_tank_haul([tanker.id], rig.id)
    assert run(w, ai, 200, lambda: tanker.tank_state == "to_ref" and tanker.y < 19 * TILE
               and tanker.cargo > 100)
    assert tanker.tank_routes == {}
    plans = ai.sea["route_plans"]
    t = tower(w)
    assert run(w, ai, 6, lambda: tanker.tank_routes)
    assert ai.sea["route_plans"] == plans + 1 and ai.sea["route_detours"] == 1
    assert tanker.order == "tank" and tanker.tank_state == "to_ref"
    # (the leg was re-planned at once: the path follows the new route)
    run(w, ai, 0.5)
    assert tanker.path and tanker.path[-1] == tuple(tanker.tank_routes["ref"][-1])
    tr = track(w, ai, tanker, 200)
    assert tr.dmg == 0.0 and tr.trips >= 1
    assert t.alive


def test_a_hit_from_an_unseen_tower_makes_a_new_route(monkeypatch):
    w, ai, hb, ref, rig, tanker = scene()
    t = tower(w)
    seen = World.is_visible_to

    def hidden(self, e, pid):
        return False if e is t else seen(self, e, pid)
    monkeypatch.setattr(World, "is_visible_to", hidden)
    w.cmd_tank_haul([tanker.id], rig.id)
    tr = track(w, ai, tanker, 300, lambda: tanker.tank_routes)
    assert tanker.tank_routes and t.id not in ai.known_buildings
    assert ai.sea["route_hits"] >= 1 and t.id in ai.shore
    m = ai.shore[t.id]
    assert m[:4] == [t.tx, t.ty, t.tx + t.w, t.ty + t.h]
    assert m[4] == 7.0 + SHORE_MARGIN_TILES
    assert tr.dmg > 0.0
    # the tanker sails out of its reach on the new route, the next trips stay out
    assert run(w, ai, 10, lambda: tower_gap(t, tanker) > 7.5)
    tr2 = track(w, ai, tanker, 150)
    assert tr2.dmg == 0.0 and tr2.trips >= 2
    # the memory runs out after SHORE_HIT_S
    ai.shore[t.id][5] = w.time - SHORE_HIT_S - 1
    assert t.id not in {s[0] for s in ai._shore_sources()} and t.id not in ai.shore


def test_a_rig_under_fire_pauses_its_hauling_and_resumes():
    w, ai, hb, ref, rig, tanker = scene()
    rig.max_hp = rig.hp = 1e6
    w.cmd_tank_haul([tanker.id], rig.id)
    assert run(w, ai, 100, lambda: tanker.tank_state == "loading")
    t = tower(w, RIG_TOWER)
    assert run(w, ai, 10, lambda: ai.sea_routes.get(rig.id, {}).get("pause"))
    p = ai.sea_routes[rig.id]
    # the least dangerous way is still planned (the oil on board goes home)
    assert p["rig_r"] and p["risk"] > 0.0 and p["block"] == [t.id]
    assert ai._shore_blockers() == {t.id} and ai.sea["route_pauses"] == 1
    # the tanker brings its oil home, then waits at the harbor
    assert run(w, ai, 200, lambda: tanker.order != "tank" and tanker.cargo < 1e-6)
    assert run(w, ai, 60, lambda: not tanker.moving)
    assert w.at_harbor(tanker) or math.hypot(tanker.x - hb.x, tanker.y - hb.y) < 7 * TILE
    run(w, ai, 30)
    assert tanker.order != "tank"
    # the tower is destroyed (and seen gone): hauling resumes
    w.kill(t)
    assert run(w, ai, 30, lambda: tanker.order == "tank")
    assert not ai.sea_routes[rig.id]["pause"] and ai._shore_blockers() == set()


def test_the_fleet_prefers_a_tower_that_blocks_a_rig(monkeypatch):
    w, ai, hb, ref, rig, tanker = scene()
    rig.max_hp = rig.hp = 1e6
    t = tower(w, RIG_TOWER)
    other = tower(w, (24, 8))                   # (nearer to the harbor, blocks nothing)
    ai._think_intel()
    w.cmd_tank_haul([tanker.id], rig.id)
    run(w, ai, 3)
    assert ai._shore_blockers() == {t.id}
    corv = w.spawn_unit(PID, "corvette", 30.5 * TILE, 12.5 * TILE)
    tgt = ai._fleet_target([corv])
    assert tgt is not None and tgt[0] == t.id
    monkeypatch.setattr(AIController, "_shore_blockers", lambda self: set())
    tgt = ai._fleet_target([corv])
    assert tgt is not None and tgt[0] == other.id


def test_player_tankers_are_never_routed():
    w, ai, hb, ref, rig, tanker = scene()
    tower(w)
    ai._think_intel()
    other = w.spawn_unit(ENEMY, "oil_tanker", rig.x - 4 * TILE, rig.y + 3 * TILE)
    w.cmd_tank_haul([tanker.id], rig.id)
    run(w, ai, 20)
    assert tanker.tank_routes and other.tank_routes == {}
    assert other.id not in ai.sea_tankers
    # without routes the simulation takes the plain berth and path
    assert other._tank_berth(w, rig, "rig") == w.ship_berth(rig, other)
    # a new order drops the routes (the AI gives them again with its haul order)
    w.cmd_move([tanker.id], tanker.x, tanker.y)
    assert tanker.tank_routes == {}


# ---------------------------------------------------------------------------
# save and load
# ---------------------------------------------------------------------------
def test_route_state_round_trips_and_old_saves_load():
    w, ai, hb, ref, rig, tanker = scene()
    t = tower(w)
    ai._think_intel()
    w.cmd_tank_haul([tanker.id], rig.id)
    run(w, ai, 5)
    ai.shore[999] = [1.0, 2.0, 1.0, 2.0, 8.5, 3.0]
    assert ai.sea_routes and tanker.tank_routes and ai.shore_hp
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w, d)
    assert json.loads(json.dumps(ai2.to_dict())) == d
    assert ai2.sea_routes == ai.sea_routes and ai2.shore == ai.shore
    assert ai2.shore_hp == ai.shore_hp
    bad = dict(d, seaoil=dict(d["seaoil"], routes=[[1, {"ref": "x"}], [2], "y"],
                              shore=[[1, 2, 3]], shore_hp={"a": 1}))
    ai3 = AIController.from_dict(w, bad)
    assert ai3.sea_routes == {} and ai3.shore == {} and ai3.shore_hp == {}
    old = dict(d, seaoil={k: v for k, v in d["seaoil"].items()
                          if k not in ("routes", "shore", "shore_hp")})
    ai4 = AIController.from_dict(w, old)
    assert ai4.sea_routes == {} and ai4.shore == {}
    # the tanker's routes are saved with the world (only when set)
    wd = json.loads(json.dumps(w.to_dict()))
    w2 = World.from_dict(wd)
    u2 = w2.get(tanker.id)
    assert u2.tank_routes == tanker.tank_routes
    assert all(isinstance(p, tuple) for v in u2.tank_routes.values() for p in v)
    assert json.loads(json.dumps(w2.to_dict())) == wd
    assert all("tank_routes" not in e for e in wd["entities"]
               if e["kind"] == "unit" and not w.get(e["id"]).tank_routes)
    from wasteland.entities import _load_tank_routes
    assert _load_tank_routes({"rig": [[1, "a"]], "ref": [[1.0, 2.0]]}) == {"ref": [(1.0, 2.0)]}
    assert _load_tank_routes(None) == {} and _load_tank_routes({"rig": []}) == {}


def test_a_game_saved_mid_detour_continues_identically():
    w, ai, hb, ref, rig, tanker = scene()
    tower(w)
    ai._think_intel()
    w.cmd_tank_haul([tanker.id], rig.id)
    assert run(w, ai, 200, lambda: tanker.tank_routes and tanker.tank_state == "to_ref"
               and tanker.cargo > 100 and tanker.y > 22 * TILE)
    wd = json.loads(json.dumps(w.to_dict()))
    ad = json.loads(json.dumps(ai.to_dict()))
    w2 = World.from_dict(wd)
    w2.get(hb.id).weapons = []                  # (as in scene(): not saved)
    ai2 = AIController.from_dict(w2, ad)
    ai2.strict = True
    run(w, ai, 60)
    run(w2, ai2, 60)
    assert json.loads(json.dumps(w2.to_dict())) == json.loads(json.dumps(w.to_dict()))
    assert json.loads(json.dumps(ai2.to_dict())) == json.loads(json.dumps(ai.to_dict()))
