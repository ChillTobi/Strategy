"""Scrap Condor (Raiders heavy helicopter) gets the Junk Scanner Drop; the Atlas does not."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from wasteland import data
from test_content_ui import bank  # noqa: F401
from test_v7_front import make_app  # noqa: F401


def test_the_raiders_have_no_junk_scanner():
    assert not data.upgrade_available("raiders", "recon_drop")
    assert "recon_drop" not in data.faction_upgrades("raiders")
    assert not data.unit_available("raiders", "recon_scanner")
    for role in ("light_heli", "heavy_heli"):
        d = data.unit_def("raiders", role)
        assert d.scanner is None and "scanner" not in d.abilities
    assert data.upgrade_available("coalition", "recon_drop")
    assert data.unit_def("coalition", "light_heli").scanner is not None


def test_an_old_save_with_the_research_gets_no_box_and_no_button(bank, tmp_path, monkeypatch, make_app):  # noqa: F811
    from test_v7_front import select, abil
    a = make_app("raiders")
    g = a.top
    w = g.world
    w.players[0].upgrades.append("recon_drop")
    w._apply_all_upgrades()
    condor = w.spawn_unit(0, "heavy_heli", 400, 400)
    hawk = w.spawn_unit(0, "light_heli", 460, 400)
    assert condor.scanners == 0 and hawk.scanners == 0
    select(a, [condor, hawk])
    assert abil(g, "scanner") is None
