"""Tests for wasteland.saveload (save / load / list / delete, versions)."""
import gzip
import json
import os

import pytest

from wasteland import saveload
from wasteland.saveload import SaveError
from wasteland.world import World


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    yield


@pytest.fixture(scope="module")
def world():
    w = World(4242, "small", "raiders", "hard", True)
    for _ in range(20):
        w.update()
    w.drain_events()
    return w


class FakeAI:
    def __init__(self, pid, n=0):
        self.pid = pid
        self.n = n

    def to_dict(self):
        return {"pid": self.pid, "n": self.n}


def test_slot_paths(tmp_path):
    p1 = saveload.slot_path(3)
    assert os.path.basename(p1) == "slot_03.sav"
    assert saveload.slot_path("3") == p1
    assert os.path.dirname(p1) == os.path.join(str(tmp_path), "saves")
    assert os.path.basename(saveload.slot_path("quicksave")) == "quicksave.sav"
    assert os.path.basename(saveload.slot_path("my save!")) == "my_save.sav"
    explicit = str(tmp_path / "x" / "game.sav")
    assert saveload.slot_path(explicit) == explicit
    assert saveload.slot_id_from_path(p1) == 3
    assert saveload.slot_id_from_path(saveload.slot_path("quicksave")) == "quicksave"


def test_round_trip_world_ai_and_meta(world):
    from wasteland import ai as ai_mod
    ai = ai_mod.AIController(world, 1, "hard")
    for _ in range(40):
        ai.update(1 / 30)
    path = saveload.save_game(2, world, [ai], {"camera": [123.0, 456.0], "name": "Test"})
    assert os.path.exists(path)
    with open(path, "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"          # gzip
    w2, ais, meta = saveload.load_game(2)
    assert w2.time == pytest.approx(world.time)
    assert len(w2.entities) == len(world.entities)
    assert w2.players[0].faction == "raiders"
    assert w2.difficulty == "hard"
    assert len(ais) == 1 and ais[0].pid == 1 and ais[0].world is w2
    assert meta["camera"] == [123.0, 456.0]
    assert meta["name"] == "Test"
    assert meta["human_faction"] == "raiders"
    assert meta["difficulty"] == "hard"
    assert meta["game_time"] == pytest.approx(world.time)
    assert meta["human_pid"] == 0


def test_default_name_and_list(world):
    saveload.save_game(1, world, [], {})
    saveload.save_game("quicksave", world, [], {"name": "Quick"})
    saves = saveload.list_saves()
    slots = {s["slot"] for s in saves}
    assert slots == {1, "quicksave"}
    e = saveload.saves_by_slot()[1]
    assert e["faction"] == "raiders" and e["difficulty"] == "hard"
    assert e["compatible"] is True
    assert "Rust Raiders" in e["name"]
    assert e["game_time"] == pytest.approx(world.time)
    assert {s["slot"] for s in saveload.list_saves(include_quicksave=False)} == {1}


def test_delete(world):
    saveload.save_game(5, world, [], {})
    assert saveload.delete_save(5) is True
    assert saveload.delete_save(5) is False
    assert saveload.list_saves() == []


def test_missing_and_corrupt_files():
    with pytest.raises(SaveError):
        saveload.load_game(9)
    path = saveload.slot_path(4)
    with open(path, "wb") as fh:
        fh.write(b"\x1f\x8bgarbage")
    with pytest.raises(SaveError):
        saveload.load_game(4)
    with open(path, "w") as fh:
        json.dump({"hello": 1}, fh)
    with pytest.raises(SaveError):
        saveload.load_game(4)
    # a broken file is still listed, but not loadable
    entry = saveload.saves_by_slot()[4]
    assert entry["compatible"] is False


def test_incompatible_version_refused(world):
    path = saveload.save_game(6, world, [], {})
    with gzip.open(path, "rb") as fh:
        doc = json.loads(fh.read())
    doc["version"] = saveload.SAVE_FORMAT_VERSION + 1
    with gzip.open(path, "wb") as fh:
        fh.write(json.dumps(doc).encode())
    with pytest.raises(SaveError, match="version"):
        saveload.load_game(6)
    meta = saveload.read_meta(6)
    assert meta["compatible"] is False
    assert saveload.saves_by_slot()[6]["compatible"] is False


def test_plain_json_accepted(world, tmp_path):
    doc = {"format": saveload.SAVE_FORMAT_ID, "version": saveload.SAVE_FORMAT_VERSION,
           "meta": {"name": "plain"}, "world": world.to_dict(), "ai": []}
    p = tmp_path / "plain.json"
    p.write_text(json.dumps(doc))
    w2, ais, meta = saveload.load_game(str(p))
    assert len(w2.entities) == len(world.entities) and ais == [] and meta["name"] == "plain"


def test_ai_dict_and_unserialisable(world):
    path = saveload.save_game(7, world, {1: FakeAI(1, 5)}, {})
    with gzip.open(path, "rb") as fh:
        doc = json.loads(fh.read())
    assert doc["ai"] == [{"pid": 1, "state": {"pid": 1, "n": 5}}]
    with pytest.raises(SaveError):
        saveload.save_game(8, world, [], {"bad": object()})
    assert not os.path.exists(saveload.slot_path(8))


def test_helpers():
    assert saveload.format_game_time(65) == "01:05"
    assert saveload.format_game_time(3725) == "1:02:05"
    assert saveload.free_slot([1, 2, 4]) == 3
    assert saveload.free_slot(range(1, saveload.NUM_SLOTS + 1)) == 1
    assert saveload.format_date(0) != ""
