"""The stats files (section 116): weapons, units, buildings and upgrades (.json)."""
import copy
import json
import os
import subprocess
import sys

import pytest

from wasteland import data, net, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("name", stats.FILES)
def test_the_files_are_in_the_format_the_writer_makes(name):
    with open(stats.path_of(name), encoding="utf-8") as fh:
        text = fh.read()
    assert stats.dumps(json.loads(text)) == text


def test_a_def_survives_the_way_to_json_and_back():
    for (fid, role), d in list(data.UNITS.items()) + list(data.BUILDINGS.items()):
        raw = json.loads(stats.dumps(stats.plain(d, ("faction", "role"))))
        assert repr(stats.build(type(d), raw, role, faction=fid, role=role)) == repr(d)
    for (_fid, uid), d in data.UPGRADES.items():
        raw = json.loads(stats.dumps(stats.plain(d, ("id",))))
        assert repr(stats.build(data.UpgradeDef, raw, uid, id=uid)) == repr(d)
    for wid, w in data.WEAPONS.items():
        raw = json.loads(stats.dumps(stats.plain(w, ("id",))))
        assert repr(stats.build(data.WeaponDef, raw, wid, id=wid)) == repr(w)


def test_the_values_are_final():
    raw = stats.read("units")
    assert raw["coalition"]["rocket_truck"]["cost"] == data.unit_def("coalition", "rocket_truck").cost == 1200
    assert raw["raiders"]["heavy"]["cost"] == data.unit_def("raiders", "heavy").cost == 1500
    assert "{" not in data.unit_def("raiders", "heavy").description


def test_the_upgrades_fit_the_units_and_buildings():
    for fid in data.FACTION_IDS:
        for uid in data.UPGRADE_IDS:
            d = data.upgrade_def(fid, uid)
            offered = uid in data.building_def(fid, d.researched_at).researches
            assert offered == d.available, (fid, uid)
    infantry = {r for r in data.ALL_UNIT_ROLES if data.unit_def("coalition", r).is_infantry}
    assert set(data.upgrade_def("coalition", "special_forces").roles) == infantry


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(hpp=5), "unknown field 'hpp'"),
    (lambda r: r.pop("cost"), "field 'cost' is missing"),
    (lambda r: r.update(cost="many"), r"heavy\.cost: expected a whole number"),
    (lambda r: r.update(cost=10.5), r"heavy\.cost: expected a whole number"),
    (lambda r: r.update(hp=True), r"heavy\.hp: expected a number"),
    (lambda r: r.update(hp=float("nan")), r"heavy\.hp: expected a number"),
    (lambda r: r.update(weapons="heavy_cannon"), r"heavy\.weapons: expected a list"),
    (lambda r: r["fortify"].update(depth=1), r"heavy\.fortify: unknown field 'depth'"),
    (lambda r: r.update(faction="raiders"), "unknown field 'faction'"),
])
def test_a_mistake_is_named(change, message):
    raw = copy.deepcopy(stats.read("units")["coalition"]["heavy"])
    change(raw)
    with pytest.raises(stats.StatsError, match=message):
        stats.build(data.UnitDef, raw, "units.json: coalition.heavy", faction="coalition", role="heavy")


def _start_with(tmp_path, change):
    """Import the game's data with changed copies of the stats files."""
    raw = {n: stats.read(n) for n in stats.FILES}
    change(raw)
    for n in stats.FILES:
        (tmp_path / (n + ".json")).write_text(stats.dumps(raw[n]), encoding="utf-8")
    code = ("import sys; from wasteland import stats; stats.STATS_DIR = sys.argv[1]\n"
            "from wasteland import data\n"
            "print(data.unit_def('coalition', 'heavy').cost, data.STATS_ID)")
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.stdout.split()[-2:], p.stderr


def test_an_edited_price_reaches_the_game_and_changes_the_id(tmp_path):
    out, err = _start_with(tmp_path, lambda r: r["units"]["coalition"]["heavy"].update(cost=1234))
    assert out[0] == "1234" and out[1] != data.STATS_ID, err


@pytest.mark.parametrize("change, message", [
    (lambda r: r["units"]["coalition"]["heavy"].update(weapons=["big_gun"]),
     "units.json: coalition.heavy.weapons: there is no 'big_gun'"),
    (lambda r: r["units"]["raiders"]["heavy"].update(armor="hevy"),
     "units.json: raiders.heavy.armor: there is no 'hevy'"),
    (lambda r: r["buildings"]["raiders"]["barracks"].update(produces=["wizard"]),
     "buildings.json: raiders.barracks.produces: there is no 'wizard'"),
    (lambda r: r["upgrades"]["raiders"]["napalm"].update(roles=["dragon"]),
     "upgrades.json: raiders.napalm.roles: there is no 'dragon'"),
    (lambda r: r["upgrades"]["raiders"]["hollow_point"].update(vs_armor=[["steel", 1.4]]),
     "upgrades.json: raiders.hollow_point.vs_armor: there is no 'steel'"),
    (lambda r: r["units"]["raiders"].pop("heavy"), "units.json: 'heavy' is not there for both"),
    (lambda r: r["units"]["raiders"]["heavy"].update(description="Needs {castle}"),
     "units.json: raiders.heavy.description: bad placeholder"),
])
def test_a_broken_link_is_named(tmp_path, change, message):
    _out, err = _start_with(tmp_path, change)
    assert message in err


def test_an_entry_twice_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "STATS_DIR", str(tmp_path))
    (tmp_path / "units.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(stats.StatsError, match="units.json cannot be read: 'a' is there twice"):
        stats.read("units")
    with pytest.raises(stats.StatsError, match="weapons.json cannot be read"):
        stats.read("weapons")


def test_the_host_refuses_a_computer_with_other_stats():
    class Conn:
        encrypted = False
        sent, closed = [], ""

        def send(self, m):
            self.sent.append(m)

        def close(self, why=""):
            self.closed = why

    class Peer:
        conn, joined = Conn(), False

    host = net.HostSession.__new__(net.HostSession)
    host._handle(Peer, {"hello": "wasteland", "v": net.PROTO, "stats": "other", "pub": ""})
    assert Peer.conn.sent == [{"error": "stats"}] and Peer.conn.closed
    guest = net.ClientSession.__new__(net.ClientSession)
    guest.state, said = "hello", []
    guest._fail = said.append
    guest._handle({"error": "stats"})
    assert said == ["The host plays with different unit stats"]
