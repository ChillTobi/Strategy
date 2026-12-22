"""Section 81: helicopters spread over the free pads near the one they were sent to;
the U-Boat's hull shows up 2 s after its first shot, not with it."""
import math
import types

from wasteland import data
from wasteland.settings import SIM_DT, TILE
from wasteland.view import WorldRenderer
from wasteland.world import World

from test_v3_air import T, air_base, arena, enemy_alive, land, run, run_until


def test_a_group_sent_to_one_pad_uses_the_free_pads_around_it():
    w = arena()
    enemy_alive(w)
    pads = air_base(w, pads=3)
    helis = [w.spawn_unit(0, "light_heli", T(20) + i * 30, T(20)) for i in range(3)]
    assert w.cmd_land([h.id for h in helis], pads[0].id) == 3
    assert {h.rearm_id for h in helis} == {p.id for p in pads}
    assert run_until(w, lambda: all(h.landed for h in helis), 20)
    # a fourth one queues where it was sent
    extra = w.spawn_unit(0, "light_heli", T(20), T(20))
    w.cmd_land([extra.id], pads[1].id)
    assert extra.rearm_id == pads[1].id


def test_the_whole_group_can_switch_its_mode():
    w = arena()
    enemy_alive(w)
    pads = air_base(w, pads=3)
    helis = [w.spawn_unit(0, "heavy_heli", T(18) + i * 50, T(18)) for i in range(3)]
    ids = [h.id for h in helis]
    mode = "transport" if helis[0].heli_mode == "bomber" else "bomber"
    w.cmd_land(ids, pads[1].id)
    assert run_until(w, lambda: all(h.landed for h in helis), 30)
    assert w.cmd_set_heli_mode(ids, mode) == 3
    assert all(h.heli_mode == mode for h in helis)


def test_reloading_helicopters_share_the_pads_and_do_not_wait_beside_a_free_one():
    w = arena()
    enemy_alive(w)
    pads = air_base(w, pads=2)
    parked = w.spawn_unit(0, "heavy_heli", T(8), T(12))
    land(w, parked, pads[0])
    hawk = w.spawn_unit(0, "light_heli", T(5), T(14))       # (nearest: the taken pad)
    hawk.ammo = 0
    w.cmd_rearm([hawk.id])
    assert hawk.rearm_id == pads[1].id
    # its pad gets taken on the way / a pad frees up later: it changes over
    hawk.rearm_id = pads[0].id
    run(w, 1.0)
    assert hawk.rearm_id == pads[1].id
    assert run_until(w, lambda: hawk.ammo == hawk.ammo_max, 20)
    assert parked.landed                                    # nobody had to make room


def test_a_far_away_heliport_is_not_taken_instead():
    w = arena()
    enemy_alive(w)
    pad = air_base(w)[0]
    w.spawn_building(0, "heliport", 50, 40)
    a, b = (w.spawn_unit(0, "light_heli", T(12) + i * 40, T(12)) for i in range(2))
    w.cmd_land([a.id, b.id], pad.id)
    assert a.rearm_id == b.rearm_id == pad.id


def test_a_landed_helicopter_stays_when_the_other_pad_is_taken():
    w = arena()
    enemy_alive(w)
    pads = air_base(w, pads=2)
    a, b = (w.spawn_unit(0, "light_heli", T(12) + i * 40, T(12)) for i in range(2))
    land(w, a, pads[0])
    land(w, b, pads[1])
    w.cmd_land([a.id, b.id], pads[0].id)
    run(w, 3.0)
    assert a.landed and b.landed and b.dock_id == pads[1].id


def test_the_hull_is_drawn_only_once_the_u_boat_is_up():
    u = types.SimpleNamespace(defn=types.SimpleNamespace(submarine=True), sub_state="sub")
    seen = {}
    for st in ("sub", "surfacing", "surf", "diving"):
        u.sub_state = st
        seen[st] = WorldRenderer._submerged(u)
    assert seen == {"sub": True, "surfacing": True, "surf": False, "diving": False}
    assert data.SUB_SURFACE_TIME == 2.0
