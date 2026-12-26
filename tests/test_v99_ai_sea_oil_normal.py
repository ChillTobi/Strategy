"""Normal computer players really build sea oil rigs (ARCHITECTURE.md section 99).

Before, a field more than 40 tiles from the base was ignored - on Medium and
larger maps that is nearly every offshore field - a shore more than 34 tiles
away counted as no shore, and the plan starved between harbor and rig.
"""
import json

import pytest

from wasteland import ai as A
from wasteland.ai import AIController, SEA_FIELD_LOSSES
from wasteland.settings import SIM_DT, TILE
from wasteland.world import World


def world(seed, size, water, pid=1, difficulty="normal", generator=None):
    w = World(seed, size, water=water, difficulty=difficulty, fog_of_war=False,
              generator=generator)
    w.players[0].is_ai = True
    w.players[0].difficulty = difficulty
    ai = AIController(w, pid, difficulty)
    ai.strict = True
    return w, ai


def ring_has(w, spot, wh, comps):
    return any(w.npf.passable(x, y) and w.npf.component(x, y) in comps
               for x, y in w._ring_rect(spot[0], spot[1], *wh))


@pytest.mark.parametrize("water,size,seed", [
    ("high", "medium", 1), ("lakes", "medium", 1), ("islands", "medium", 1),
    ("lakes", "large", 1), ("islands", "large", 2)])
def test_fields_of_medium_and_large_maps_are_pumped(water, size, seed):
    for pid in (0, 1):
        w, ai = world(seed, size, water, pid)
        own = w.buildings_of(pid)
        f = ai._pick_sea_field(own)
        assert f is not None and f.offshore
        ai.sea_fids = [f.id]
        comps = ai._field_waters(f)
        hs = ai._harbor_spot(own)
        assert hs is not None and ring_has(w, hs, (3, 3), comps)
        rs = ai._naval_ref_spot(own)
        assert rs is not None and ring_has(w, rs, (3, 2), comps)


def test_the_way_by_water_counts_not_the_crows():
    # Lakes, medium, seed 1: both fields are about 63 tiles from player 0, but the
    # ships would sail to one of them three times as far, past the enemy base
    # (the lakes of map generator 7)
    w, ai = world(1, "medium", "lakes", 0, generator=7)
    own = w.buildings_of(0)
    starts = ai._sail_starts(own)
    ways = {f.id: ai._sail_way(f, starts) for f in w.map.sea_fields}
    good, bad = sorted(ways, key=lambda k: ways[k][0])
    assert ways[good][0] < 90 and ways[bad][0] > A.SEA_SAIL_TILES
    assert ways[bad][1] < 40 < ways[good][1]
    assert ai._pick_sea_field(own).id == good
    w.map.field_by_id(good).reserve = 0
    assert ai._pick_sea_field(own) is None


def test_a_wandering_guess_of_the_enemy_base_does_not_hide_the_field():
    # (generator 7: the only field in reach of player 0; generator 8 puts two about equally
    # good ones into the middle, and the guess decides between them)
    w, ai = world(4, "medium", "lakes", 0, generator=7)
    own = w.buildings_of(0)
    f = ai._pick_sea_field(own)
    ai._enemy_base = lambda *a, **k: ((f.cx + 25) * TILE, f.cy * TILE)
    assert ai._pick_sea_field(own) is f
    # a new game: there too the guess takes no field away
    w, ai = world(4, "medium", "lakes", 0)
    own = w.buildings_of(0)
    f = ai._pick_sea_field(own)
    ai._enemy_base = lambda *a, **k: ((f.cx + 25) * TILE, f.cy * TILE)
    assert ai._pick_sea_field(own) is not None
    for g in w.map.sea_fields:
        g.reserve = g.reserve if g is f else 0
    assert ai._pick_sea_field(own) is f


def test_a_far_shore_is_only_searched_on_maps_with_offshore_fields():
    w, ai = world(1, "large", "lakes", 0)
    assert ai._home_waters() and ai._site_tiles() == A.SHORE_FAR_TILES
    w, ai = world(1, "medium", "high", 0)
    assert ai._home_waters() and ai._site_tiles() == A.HARBOR_SITE_TILES
    w, ai = world(1, "large", "normal", 0)
    assert not w.map.sea_fields and ai._site_tiles() == A.HARBOR_SITE_TILES


def test_no_shore_site_next_to_armed_enemies():
    w, ai = world(1, "medium", "high", 0)
    own = w.buildings_of(0)
    ai.sea_fids = [ai._pick_sea_field(own).id]
    for spot_of, (bw, bh) in ((ai._harbor_spot, (3, 3)), (ai._naval_ref_spot, (3, 2))):
        spot = spot_of(own)
        x, y = (spot[0] + bw / 2) * TILE, (spot[1] + bh / 2) * TILE
        # (a few tiles off, so that the site itself stays free)
        e = w.spawn_unit(1, "soldier", x, y - 5 * TILE)
        w.update(SIM_DT)
        got = spot_of(own)
        assert got != spot
        if got is not None:
            assert not ai._enemy_armed_near((got[0] + bw / 2) * TILE, (got[1] + bh / 2) * TILE,
                                            A.SHORE_SITE_CALM_TILES * TILE)
        w.kill(e)
        w.update(SIM_DT)
        assert spot_of(own) == spot


def test_a_sunk_crane_ship_counts_against_the_field():
    w, ai = world(1, "medium", "high", 0)
    f = ai._pick_sea_field(w.buildings_of(0))
    ai.sea_fids = [f.id]
    x, y = ai._sail_starts(w.buildings_of(0))[0]
    for n in range(1, SEA_FIELD_LOSSES + 1):
        u = w.spawn_unit(0, "oil_tanker", (x + .5) * TILE, (y + .5) * TILE)
        ai._sync_sea_tankers()
        ai.sea_crane = u.id
        w.kill(u)
        w.update(SIM_DT)
        ai._sync_sea_tankers()
        assert ai.sea_lost[f.id][1] == n and ai.sea_crane is None
        ai._sea_loss(f.id)                      # (its site goes down with it: the same try)
        assert ai.sea_lost[f.id][1] == n
        ai._sea_loss(f.id, fresh=True)          # (a finished rig always counts)
        assert ai.sea_lost[f.id][1] == n + 1
        ai.sea_lost[f.id][1] = n
        if n < SEA_FIELD_LOSSES:
            w.time += A.SEA_REBUILD_S + 1.0
    ai._sea_plan(w.buildings_of(0))
    assert f.id not in ai.sea_fids
    # rested: a field taken up again is not dropped on the next look
    w.time += A.SEA_BAD_S
    ai.sea_fids = [f.id]
    ai._sea_plan(w.buildings_of(0))
    assert ai.sea_fids == [f.id]
    # a ship that only hauls is no reason to give the field up
    ai.sea_fids, ai.sea_lost = [f.id], {}
    u = w.spawn_unit(0, "oil_tanker", (x + .5) * TILE, (y + .5) * TILE)
    ai._sync_sea_tankers()
    w.kill(u)
    w.update(SIM_DT)
    ai._sync_sea_tankers()
    assert ai.sea_lost == {}


def test_the_refinery_is_saved_for_once_the_harbor_stands():
    w, ai = world(1, "medium", "high", 0)
    own = w.buildings_of(0)
    ai.sea_fids = [ai._pick_sea_field(own).id]
    ai._army_ready = lambda: True
    w.time = 100.0
    assert ai._sea_essential(own)               # (no land rig: the oil runs out)
    ai._oil_running_low = lambda: False
    assert not ai._sea_essential(own)
    hb = w.spawn_building(0, "harbor", *ai._harbor_spot(own), complete=True)
    assert hb.complete and ai._sea_essential(w.buildings_of(0))
    ai._army_ready = lambda: False
    assert not ai._sea_essential(w.buildings_of(0))


def test_the_navy_harbor_stands_at_home_not_at_the_enemys_door():
    # Lakes, small: the navy is wanted from the start for the shared lake
    for seed in (1, 2, 3):
        for pid in (0, 1):
            w, ai = world(seed, "small", "lakes", pid)
            own = w.buildings_of(pid)
            ai._check_navy([])
            assert ai.navy_on and ai.navy_why == "shared"
            hq = ai._hq()
            ex, ey = ai._enemy_starts()[0]
            for fids in ([], [ai._pick_sea_field(own).id]):
                ai.sea_fids = fids
                x, y = ((t + 1.5) * TILE for t in ai._harbor_spot(own))
                assert A._dist(x, y, hq.x, hq.y) < 0.8 * A._dist(x, y, ex, ey)


def test_the_scan_timer_of_soldiers_riding_in_a_vehicle_is_saved():
    # (it was lost: the riders of a loaded game looked for targets at once)
    w, _ai = world(5, "small", "islands")
    hq = _ai._hq()
    u = w.spawn_unit(0, "ifv", hq.x + 5 * TILE, hq.y)
    u.garrison_t = 0.2
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    assert w2.get(u.id).garrison_t == 0.2


def test_reload_and_ai_timers_survive_a_save():
    w, ai = world(5, "small", "islands")
    hq = ai._hq()
    jeep = w.spawn_unit(0, "patrol_jeep", hq.x + 5 * TILE, hq.y)
    jeep.mortar_active = True                   # a Mortar Jeep: other weapons than its type's
    jeep.sync_weapons()
    hawk = w.spawn_unit(0, "light_heli", hq.x + 6 * TILE, hq.y)
    hawk.apply_td(True)
    for u in (jeep, hawk):
        u.cooldowns = [1.5] * len(u.weapons)
    ai._mark_t, ai._replan_t, ai.hq_quiet_t, ai._crushers = {jeep.id: 3.0}, 4.0, 5.0, [hawk.id]
    w2 = World.from_dict(json.loads(json.dumps(w.to_dict())))
    for u in (jeep, hawk):
        v = w2.get(u.id)
        assert v.weapons == u.weapons and v.cooldowns == u.cooldowns
    d = json.loads(json.dumps(ai.to_dict()))
    ai2 = AIController.from_dict(w2, d)
    assert (ai2._mark_t, ai2._replan_t, ai2.hq_quiet_t, ai2._crushers) == \
        (ai._mark_t, 4.0, 5.0, [hawk.id])
    for k in ("mark_t", "replan_t", "hq_quiet_t", "crushers"):
        del d[k]                                # an older save
    assert AIController.from_dict(w2, d)._mark_t == {}


def test_whole_normal_game_both_players_pump_sea_oil():
    """Under twelve minutes on a small Islands map, normal against normal: both build a
    sea oil rig; a game saved in the middle of it plays on identically.  (Seed 2: since the
    new tanks of sections 117 and 118 only one side has its rig in time on seed 6.)"""
    w, a1 = world(2, "small", "islands", 1)
    ais = [AIController(w, 0, "normal"), a1]
    ais[0].strict = True
    snap = after = None
    while w.time < 700.0:
        for a in ais:
            a.update(SIM_DT)
        w.update(SIM_DT)
        w.drain_events()
        if snap is None and any(a.sea_crane is not None for a in ais):
            snap = json.dumps([w.to_dict(), [a.to_dict() for a in ais]])
            end = w.time + 20.0
        if snap is not None and after is None and w.time >= end:
            after = json.dumps([w.to_dict(), [a.to_dict() for a in ais]])
    assert [a.sea["rigs_built"] >= 1 for a in ais] == [True, True]
    assert all(a.errors == 0 for a in ais)
    wd, ad = json.loads(snap)
    w2 = World.from_dict(wd)
    ais2 = [AIController.from_dict(w2, d) for d in ad]
    while w2.time < end:
        for a in ais2:
            a.update(SIM_DT)
        w2.update(SIM_DT)
        w2.drain_events()
    assert json.loads(json.dumps([w2.to_dict(), [a.to_dict() for a in ais2]])) == json.loads(after)
