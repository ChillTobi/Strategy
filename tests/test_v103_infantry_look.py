"""Infantry graphics (ARCHITECTURE.md sections 103, 104): lighter figures without inner edge
lines, bent legs, a firing pose, muzzle flashes at the gun."""
import types

import pytest

from wasteland import data, effects, models
from wasteland.sprites import SpriteBank
from wasteland.view import WorldRenderer

ROLES = ("soldier", "rocket_soldier", "medic", "engineer", "flamethrower")


@pytest.mark.parametrize("faction", data.FACTION_IDS)
@pytest.mark.parametrize("role", ROLES + ("sniper", "mortar_team"))
def test_figures_stand_on_the_ground_without_inner_lines(faction, role):
    um = models.unit_model(faction, role)
    poses = [um.body] + um.walk + ([um.variants["aim"]] if "aim" in um.variants else [])
    assert ("aim" in um.variants) == (role in ROLES)
    for m in poses:
        assert -0.01 <= m.bounds()[2] < 0.1
        assert not any(p.outline for p in m.parts)
        assert any(p.team for p in m.parts)


@pytest.mark.parametrize("faction", data.FACTION_IDS)
@pytest.mark.parametrize("role", ROLES)
def test_the_muzzle_flash_sits_at_the_gun(faction, role):
    um = models.unit_model(faction, role)
    fwd, h, _r = effects._MUZZLE[data.unit_def(faction, role).weapons[0]]
    x1 = um.variants["aim"].bounds()[3]
    assert abs(fwd - um.muzzle[0]) < 1.6 and abs(h - um.muzzle[1]) < 1.6
    assert x1 - 3.5 < fwd < x1 + 1.5


def _figure(role="soldier", **kw):
    u = types.SimpleNamespace(id=1, faction="coalition", role=role, owner=0, moving=False,
                              last_fire=-100.0, defn=data.unit_def("coalition", role))
    vars(u).update(kw)
    return u


def test_a_soldier_aims_while_it_fights():
    v = WorldRenderer.__new__(WorldRenderer)
    v.world = types.SimpleNamespace(time=50.0)
    v.anim_time = 0.0
    assert v._body_variant(_figure()) == ""
    assert v._body_variant(_figure(last_fire=49.5)) == "aim"
    assert v._body_variant(_figure(last_fire=49.5, moving=True)) == ""
    assert v._body_variant(_figure(last_fire=50.0 - v.AIM_TIME - 0.1)) == ""
    assert v._body_variant(_figure("sniper", last_fire=49.5)) == ""       # (kneels anyway)
    bank = SpriteBank()
    a = bank.unit_body("coalition", "soldier", 0.0, 0, "aim")[0]
    assert a is not bank.unit_body("coalition", "soldier", 0.0)[0]


@pytest.mark.parametrize("faction", data.FACTION_IDS)
def test_soldiers_have_human_proportions(faction):
    body = models.unit_model(faction, "soldier").body
    skin = models._TROOPS[faction]["skin"]
    b = body.bounds()
    head = max((p for p in body.parts if p.color == skin and not p.team),
               key=lambda p: max(v[2] for v in p.verts))
    zs = [v[2] for v in head.verts]
    assert (b[5] - b[2]) / (max(zs) - min(zs)) > 5.0          # (robots had a head of 1/4)
    assert b[5] - b[2] > 1.8 * (b[4] - b[1])                  # taller than wide
