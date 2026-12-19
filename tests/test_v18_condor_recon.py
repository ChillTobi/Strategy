"""Scrap Condor (Raiders heavy helicopter) gets the Junk Scanner Drop; the Atlas does not."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from test_content_ui import bank  # noqa: F401
from test_v7_front import make_app  # noqa: F401
from tests.test_v3_air import arena, run, T


def test_only_the_raiders_heavy_helicopter_gets_the_scanner_drop():
    assert "scanner" in data.unit_def("raiders", "heavy_heli").abilities
    assert data.unit_def("raiders", "heavy_heli").scanner is not None
    assert data.unit_def("coalition", "heavy_heli").scanner is None
    assert "heavy_heli" in data.upgrade_def("raiders", "recon_drop").roles
    assert "heavy_heli" not in data.upgrade_def("coalition", "recon_drop").roles


def test_junk_scanner_drop_arms_the_scrap_condor():
    w = arena()
    r = [p.id for p in w.players if p.faction == "raiders"][0]
    condor = w.spawn_unit(r, "heavy_heli", T(20), T(20))
    assert condor.scanners == 0
    assert not w.ability_unlocked(r, "heavy_heli", "scanner")
    w.players[r].upgrades.append("recon_drop")
    w._apply_all_upgrades()
    assert w.ability_unlocked(r, "heavy_heli", "scanner")
    # a fresh Condor gets its box
    c2 = w.spawn_unit(r, "heavy_heli", T(24), T(24))
    assert c2.scanner_max(w) >= 1


def test_the_scanner_button_appears_on_the_condor(bank, tmp_path, monkeypatch, make_app):  # noqa: F811
    from test_v7_front import select, abil
    a = make_app("raiders")
    g = a.top
    w = g.world
    condor = w.spawn_unit(0, "heavy_heli", 400, 400)
    select(a, [condor])
    assert abil(g, "scanner") is None
    w.players[0].upgrades.append("recon_drop")
    w._apply_all_upgrades()
    select(a, [condor])
    assert abil(g, "scanner") is not None
