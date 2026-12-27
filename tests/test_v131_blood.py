"""Blood when infantry dies, the smash and splash when it is run over
(docs/ARCHITECTURE.md section 131)."""
import math

import pygame
import pytest

from test_v3_economy import T, arena, base
from wasteland import sound
from wasteland.effects import Effects
from wasteland.settings import SIM_DT


@pytest.fixture(autouse=True, scope="module")
def _screen():
    pygame.init()
    pygame.display.set_mode((64, 64))


def dead(role="soldier", x=100.0, y=100.0, **kw):
    return dict(type="destroyed", pid=0, id=5, kind="unit", role=role, x=x, y=y, z=0.0, **kw)


def stains(fx):
    return [d for d in fx.decals if len(d) > 7]


def test_every_dead_soldier_leaves_blood_a_vehicle_does_not():
    fx = Effects(seed=2)
    for r in ("soldier", "medic", "sniper", "engineer"):
        fx.handle(dead(r))
    assert len(stains(fx)) == 4 and any(p.kind == "drop" for p in fx.particles)
    fx.handle(dead("ifv"))
    assert len(stains(fx)) == 4
    s = pygame.Surface((200, 200))
    s.fill((150, 130, 100))
    for _ in range(3):
        fx.update(1.0)
    fx.draw_decals(s, 0, 0, s.get_rect())
    fx.decals, keep = [], fx.decals
    fx.decals = [d for d in keep if len(d) > 7][:1]
    s.fill((150, 130, 100))
    fx.draw_decals(s, 0, 0, s.get_rect())
    c = s.get_at((98, 102))
    assert c.r > c.g + 40


def test_stains_are_limited_and_fade_without_touching_the_shared_pictures():
    fx = Effects(seed=2)
    for i in range(fx.MAX_BLOOD + 30):
        fx.handle(dead(x=20.0 + i))
    assert len(stains(fx)) == fx.MAX_BLOOD
    s = pygame.Surface((200, 200))
    fx.time += fx.BLOOD_TIME - 1.0
    fx.draw_decals(s, 0, 0, s.get_rect())
    assert all(img.get_alpha() in (None, 255) for img in fx._splats.values())
    fx.update(2.0)
    assert not stains(fx)


def test_no_stain_below_a_soldier_who_dies_in_the_air():
    fx = Effects(seed=2)
    ev = dead()
    ev["z"] = 40.0
    fx.handle(ev)
    assert not stains(fx) and fx.particles


def test_run_over_splashes_forward_and_once():
    w = arena()
    base(w)
    tank = w.spawn_unit(0, "heavy", T(20), T(30))
    foe = w.spawn_unit(1, "soldier", T(22), T(30))
    tank.weapons = foe.weapons = ()
    w.cmd_move([tank.id], T(28), T(30))
    evs = []
    for _ in range(int(8 / SIM_DT)):
        w.update(SIM_DT)
        evs += w.drain_events()
    crush = next(e for e in evs if e["type"] == "crush")
    assert abs(crush["angle"]) < 0.6                                    # it drives east
    fx = Effects(seed=2)
    for e in evs:
        if e["type"] in ("crush", "destroyed"):
            fx.handle(e)
    assert len(stains(fx)) == 1
    drops = [p.vx for p in fx.particles if p.kind == "drop"]
    assert sum(drops) / len(drops) > 10
    assert stains(fx)[0][2].get_width() > fx._blood(False, 0.0).get_width()


def test_flames_mark_the_dead_as_burnt():
    w = arena()
    base(w)
    a = w.spawn_unit(1, "soldier", T(30), T(30))
    b = w.spawn_unit(1, "soldier", T(36), T(30))
    w.drain_events()
    w.damage(a, 999, 0, None, burn=True)
    w.damage(b, 999, 0, None)
    ev = [e for e in w.drain_events() if e["type"] == "destroyed"]
    assert [bool(e.get("burnt")) for e in ev] == [True, False]
    f = w.spawn_unit(1, "flamethrower", T(20), T(30))
    v = w.spawn_unit(0, "soldier", T(22), T(30))
    v.hp, v.weapons = 5, ()
    w.cmd_attack([f.id], v.id)
    evs = []
    for _ in range(int(6 / SIM_DT)):
        w.update(SIM_DT)
        evs += w.drain_events()
    assert any(e["type"] == "destroyed" and e["id"] == v.id and e["burnt"] for e in evs)


def test_a_burning_soldier_staggers_and_collapses():
    from wasteland.sprites import SpriteBank
    fx = Effects(seed=2, sprites=SpriteBank())
    fx.handle({"type": "explosion", "x": 100.0, "y": 100.0, "size": "small", "troop": True})
    assert not fx.particles                                              # no fireball
    fx.handle(dead(angle=0.0, burnt=True))
    assert len(fx.burners) == 1 and not stains(fx)
    s = pygame.Surface((200, 200))
    for _ in range(20):
        fx.update(SIM_DT)
        fx.draw(s, 0, 0, s.get_rect())
    b = fx.burners[0]
    assert (b[0], b[1]) != (100.0, 100.0) and any(p.kind == "flame" for p in fx.particles)
    for _ in range(int(2 / SIM_DT)):
        fx.update(SIM_DT)
    assert not fx.burners and fx.fires and fx.decals
    n = len(fx.fires)
    fx.handle(dead("ifv", x=20.0, burnt=True))
    assert len(fx.fires) == n + 3


def test_the_smash_has_a_body_and_is_louder_than_a_ricochet():
    import random
    x = sound._crush(random.Random(4))
    assert 0.3 < len(x) / sound.RATE < 0.8 and max(map(abs, x)) <= 1.0
    late = x[int(0.08 * sound.RATE):int(0.3 * sound.RATE)]
    assert math.sqrt(sum(v * v for v in late) / len(late)) > 0.03       # the wet part rings on
    assert sound._GAIN["crush"] > sound._GAIN["ricochet"]
