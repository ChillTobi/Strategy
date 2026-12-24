"""Section 110: a fired rocket leaves its launcher, and its booster can be heard."""
import random
from types import SimpleNamespace as NS

import pygame
import pytest

from wasteland import data, models, sound
from wasteland.sprites import SpriteBank
from wasteland.view import WorldRenderer


@pytest.fixture(scope="module")
def view():
    pygame.init()
    pygame.display.set_mode((64, 64))
    return WorldRenderer(NS(time=0.0), SpriteBank(), None, None)


def unit(role, faction, ids, cds, **kw):
    return NS(id=1, role=role, faction=faction, defn=data.UNITS[faction, role],
              weapons=[data.WEAPONS[i] for i in ids], cooldowns=list(cds), **kw)


def test_the_longbow_rail_is_bare_until_the_reload_is_done(view):
    ids = ("tank_rocket", "tank_rocket_dz_air")
    seen = [view._turret_variant(unit("rocket_truck", "coalition", ids, (cd, 0.0)))
            for cd in (0.0, 4.5, 2.0, 0.3)]
    assert seen == ["", "empty", "empty", ""]
    # ... whichever of its weapons fired
    assert view._turret_variant(unit("rocket_truck", "coalition", ids, (0.0, 4.4))) == "empty"
    um = models.unit_model("coalition", "rocket_truck")
    assert len(um.turret_variants["empty"].parts) < len(um.turret.parts)


def test_ships_show_their_rockets_only_while_loaded(view):
    ids = ("corvette_cannon",) + data.DECK_WEAPONS["rocket_truck"]
    deck = NS(role="rocket_truck")
    c = lambda *cds: view._body_variant(unit("corvette", "coalition", ids, cds, deck=deck))
    assert c(0.0, 0.0, 0.0) == "vls"
    assert c(3.0, 0.0, 0.0) == "vls"            # the gun fired, not the launcher
    assert c(0.0, 3.0, 0.0) == "vls_empty"
    b = lambda cd, fit: view._body_variant(unit("u_boat", "raiders", ("torpedo", "sub_rocket"),
                                                (4.0, cd), deck_rocket=fit))
    assert b(0.0, False) == ""                  # no launcher before the upgrade
    assert b(0.0, True) == "+rocket"
    assert b(4.0, True) == "+tube"


def test_the_empty_erector_stays_up_then_sinks(view):
    b = NS(id=77, faction="coalition", role="missile_launcher", complete=True,
           missile_state="ready", missile_progress=1.0)
    view.anim_time = 10.0
    assert view._overlay_stage(b) == "ready"
    b.missile_state, b.missile_progress = "", 0.0
    got = []
    for t in (10.1, 12.5, 13.5, 14.5, 15.5):
        view.anim_time = t
        got.append(view._overlay_stage(b))
    assert got == ["fired", "fired", "lower2", "lower1", "idle"]
    b.missile_state = "loading"
    assert view._overlay_stage(b) == "load0"
    b.missile_state = ""                        # a cancelled load never stood upright
    assert view._overlay_stage(b) == "idle"


def test_no_missile_on_the_erector_after_the_launch():
    ov = models.building_model("coalition", "missile_launcher").overlays
    for st in ("fired", "lower2", "lower1", "idle"):
        assert len(ov[st].parts) < len(ov["load0"].parts), st


@pytest.mark.parametrize("name,secs", [("rocket", 0.5), ("guided_rocket", 0.6),
                                       ("heavy_rocket", 1.2), ("missile_launch", 1.6)])
def test_the_booster_burns_on_after_the_bang(name, secs):
    x = sound._recipes()[name][0](random.Random(5))
    q = sound.RATE // 10
    rms = [(sum(v * v for v in x[i:i + q]) / q) ** 0.5 for i in range(0, len(x) - q, q)]
    assert sum(r > 0.5 * max(rms) for r in rms) * 0.1 >= secs
    assert rms[-1] < 0.1 * max(rms)             # and it flies off, it is not cut


def test_a_real_shot_empties_the_rail(view):
    from test_v4_gfx import _arena
    w = _arena()
    u = w.spawn_unit(1, "rocket_truck", 300.0, 300.0)
    foe = w.spawn_unit(0, "heavy", 460.0, 300.0)
    w.cmd_attack([u.id], foe.id)
    seen = []
    for _ in range(400):
        w.update(0.05)
        foe.hp = foe.max_hp
        v = view._turret_variant(u)
        if not seen or seen[-1] != v:
            seen.append(v)
    assert seen[:4] == ["", "empty", "", "empty"]


def test_the_corvette_is_30_percent_longer_with_room_at_the_stern():
    um = models.unit_model("coalition", "corvette")
    xs = [v[0] for p in um.body.parts for v in p.verts]
    assert max(xs) - min(xs) == pytest.approx(35.0 * 1.44 * 1.3, rel=0.04)
    assert abs(max(xs) + min(xs)) < 2.5         # still centred on the unit
