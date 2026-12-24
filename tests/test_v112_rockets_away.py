"""Section 112: a fired rocket leaves its launcher, and its booster can be heard."""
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


def _fly(weapon, frames=8):
    from wasteland.effects import Effects
    from wasteland.entities import Projectile
    fx = Effects(1)
    p = Projectile(300.0, 300.0, 12.0, data.WEAPONS[weapon], 0, None, 900.0, 300.0, 0.0, 1.0, 0)
    world = NS(entities={}, get=lambda _id: None)
    fx.track_projectiles([p])
    for _ in range(frames):
        if p.boost_t > 0.0:
            p.update(world, 1 / 30)
        else:
            p.x += 10.0
            p.travelled += 10.0
        fx.track_projectiles([p])
    return fx, p


@pytest.mark.parametrize("weapon", ["tank_rocket", "sub_rocket", "rocket_launcher"])
def test_a_rocket_trails_fire_and_then_only_smoke(weapon):
    fx, p = _fly(weapon)
    kinds = {q.kind for q in fx.particles}
    assert {"flame", "puff"} <= kinds
    fx.particles.clear()
    p.boost_t, p.travelled = 0.0, 400.0
    p.x += 10.0
    fx.track_projectiles([p])
    assert {q.kind for q in fx.particles} == {"puff"}


@pytest.mark.parametrize("weapon", ["tank_rocket", "sub_rocket", "salvo_rocket"])
def test_the_booster_lights_with_fire(weapon):
    from wasteland.effects import Effects
    fx = Effects(1)
    fx.handle(dict(type="shot", x=300.0, y=300.0, tx=600.0, ty=300.0, z=0.0, weapon=weapon,
                   owner=0, id=1))
    assert sum(q.kind == "flame" for q in fx.particles) >= 10


def test_the_missile_is_drawn_from_its_rail():
    from wasteland import effects
    p = NS(kind="missile", weapon_id="cruise", travelled=0.0)
    assert effects.launch_shift(NS(entities={}), p) == effects.MISSILE_RAIL
    p.travelled = 1000.0
    assert effects.launch_shift(NS(entities={}), p) == (0.0, 0.0)


def test_the_screamer_salvo_reaches_30_percent_further():
    assert data.UNITS["raiders", "rocket_truck"].salvo.range == pytest.approx(12.0 * 1.3)


def test_a_sandstorm_widens_the_salvo_area_but_not_its_range():
    from test_v4_gfx import _arena
    w = _arena()
    truck = w.spawn_unit(0, "rocket_truck", 300.0, 300.0)
    sd = truck.defn.salvo
    calm = w.ability_state(truck.id)["salvo"]
    w.storm_on = True
    storm = w.ability_state(truck.id)["salvo"]
    assert storm["range"] == calm["range"] == sd.range_px
    assert storm["radius"] == pytest.approx(2.0 * calm["radius"])
    far = 0.0
    for _ in range(60):
        w.fire_salvo_rocket(truck, 700.0, 300.0)
        p = w.projectiles[-1]
        far = max(far, ((p.tx - 700.0) ** 2 + (p.ty - 300.0) ** 2) ** 0.5)
    assert sd.scatter_px * 1.3 < far <= sd.scatter_px * 2.0 + 1e-6
