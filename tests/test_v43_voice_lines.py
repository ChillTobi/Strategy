"""Recorded radio voice lines (section 43)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import install
from wasteland import data, sound


def test_every_faction_and_order_kind_has_recorded_lines():
    for fac in data.FACTION_IDS:
        for kind in sound.ACK_KINDS:
            files = sound.voice_line_files(fac, kind)
            assert len(files) >= 3, (fac, kind)
            for f in files:
                speech = sound._load_wav(f)
                assert 0.3 < len(speech) / sound.RATE < 2.5          # trimmed, short


def test_voice_sounds_use_the_recordings_as_variants():
    names = [f"voice_{f}_attack" for f in data.FACTION_IDS]
    v = sound.synthesize_variants(names=names)
    for n in names:
        fac = n.split("_")[1]
        assert len(v[n]) == len(sound.voice_line_files(fac, "attack"))
        for clip in v[n]:
            assert max(abs(x) for x in clip) <= 1.0
            # the radio's squelch tail follows the words
            assert len(clip) > sound._n(0.5)
        assert v[n][0] != v[n][1]                                    # different lines


def test_missing_recordings_fall_back_to_radio_chatter(monkeypatch, tmp_path):
    monkeypatch.setattr(sound, "VOICE_DIR", str(tmp_path / "nothing"))
    assert sound.voice_line_files("coalition", "move") == []
    v = sound.synthesize_variants(names=["voice_coalition_move"])
    assert len(v["voice_coalition_move"]) == 3


def test_a_broken_recording_does_not_break_the_bank(tmp_path, monkeypatch):
    bad = tmp_path / "raiders_select_0.wav"
    bad.write_bytes(b"not a wav file")
    monkeypatch.setattr(sound, "VOICE_DIR", str(tmp_path))
    v = sound.synthesize_variants(names=["voice_raiders_select"])
    assert len(v["voice_raiders_select"]) == 1 and len(v["voice_raiders_select"][0]) > 0


def test_exe_build_ships_the_voice_lines():
    cmd = install.pyinstaller_command("py", "/b", "/d", onefile=True, windows=True)
    spec = cmd[cmd.index("--add-data") + 1]
    src, dst = spec.split(os.pathsep)
    assert os.path.isdir(src) and dst == os.path.join("wasteland", "assets", "voices")
