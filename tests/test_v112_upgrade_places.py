"""Section 112: Special Force Training in the Barracks, the sea upgrades in the Main Dock."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from wasteland import data
from tests.test_v3_air import arena


@pytest.mark.parametrize("faction,uid,where,needs", [
    ("coalition", "special_forces", "barracks", "com_station"),
    ("coalition", "sea_mines", "harbor", "science_center"),
    ("raiders", "deck_rocket", "harbor", "science_center"),
])
def test_where_it_is_researched_and_what_it_needs(faction, uid, where, needs):
    up = data.upgrade_def(faction, uid)
    assert (up.researched_at, up.requires) == (where, (needs,))
    assert uid in data.building_def(faction, where).researches
    assert uid not in data.building_def(faction, "science_center").researches
    w = arena()
    pid = 0 if faction == "coalition" else 1
    w.players[pid].faction = faction
    w.players[pid].oil = 20000
    b = w.spawn_building(pid, where, 20, 20)
    ok, reason = w.can_research(b.id, uid)
    assert not ok and reason.startswith("Requires")
    w.spawn_building(pid, needs, 30, 30)
    assert w.can_research(b.id, uid)[0] and w.cmd_research(b.id, uid)
