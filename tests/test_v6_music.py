"""Background music (wasteland/music.py) and its settings / menu / app hooks.

* the "Music volume" setting (default 0.4, validated, old settings files
  load) and its slider in the Settings menu,
* the DSP helpers (periodic chunks, circular mixing / filters) that make the
  loops seamless,
* the three compositions rendered at a low sample rate: length, stereo,
  level, no clipping, seamless loop point, deterministic,
* the versioned cache (valid / corrupt / truncated / outdated / unwritable),
* the CombatMeter hysteresis and what counts as fighting "near" the player,
* the MusicPlayer with the dummy audio driver: menu -> calm -> combat
  crossfades, ducking, its own channel above the effects' channels, volume 0
  = nothing generated, failures, the generator thread and its cancellation,
* the App hook: menu theme in the menus, calm / combat in a game (World
  events drive the meter), quieter under the pause menu, stop on exit.
"""
import json
import math
import os
import threading
import time
import wave
from array import array

import pygame
import pytest

from test_menus import bank, button, click, widget  # noqa: F401
from wasteland import music
from wasteland.app import App, GameScene, LoadingScene
from wasteland.menus import SettingsScene
from wasteland.music import (PIECES, RATE, CombatMeter, Curve, MusicCache, MusicPlayer, Pacer,
                             GenerationCancelled)
from wasteland.settings import TILE, UserSettings
from wasteland.ui_widgets import Slider

LOW_RATE = 2400          # compositions are checked at a low rate (fast)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

def fake_pcm(seconds=0.5, freq=220.0, amp=0.2):
    """A short quiet stereo sine as the player's stand-in for a piece."""
    n = int(seconds * RATE)
    pcm = array("h", bytes(4 * n))
    mono = array("h", [int(amp * 32767 * math.sin(2 * math.pi * freq * i / RATE)) for i in range(n)])
    pcm[0::2] = mono
    pcm[1::2] = mono
    return pcm


class FakeRender:
    """Counts the pieces it renders; optionally fails or is slow (pacing)."""

    def __init__(self, fail=(), slow=0.0):
        self.calls = []
        self.fail = set(fail)
        self.slow = slow

    def __call__(self, name, pace):
        self.calls.append(name)
        if name in self.fail:
            raise RuntimeError("synth exploded")
        t = time.perf_counter()
        while time.perf_counter() - t < self.slow:
            pace()
            time.sleep(0.002)
        return fake_pcm(), {"peak": 0.2}


@pytest.fixture()
def mixer():
    if not pygame.mixer.get_init():
        pygame.mixer.init(44100, -16, 2, 512)
    channels = pygame.mixer.get_num_channels()
    yield
    pygame.mixer.music.stop()
    try:
        pygame.mixer.music.unload()
    except pygame.error:
        pass
    pygame.mixer.stop()
    pygame.mixer.set_num_channels(channels)


def make_player(tmp_path, render=None, volume=0.5, threaded=False):
    return MusicPlayer(volume, cache_dir=str(tmp_path / "music_cache"),
                       render=render or FakeRender(), threaded=threaded)


def run(player, seconds, dt=1 / 30):
    for _ in range(int(seconds / dt)):
        player.update(dt)


# ---------------------------------------------------------------------------
# settings + menu
# ---------------------------------------------------------------------------

def test_music_volume_setting_defaults_validates_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    assert UserSettings().music_volume == pytest.approx(0.4)
    # an old settings file without the field loads with the default
    with open(UserSettings.path(), "w", encoding="utf-8") as fh:
        json.dump({"sfx_volume": 0.3, "show_fps": True}, fh)
    s = UserSettings.load()
    assert s.music_volume == pytest.approx(0.4) and s.sfx_volume == pytest.approx(0.3)
    for bad in ("loud", None, True, [1], float("nan"), float("inf")):
        s = UserSettings()
        s.apply({"music_volume": bad})
        assert s.music_volume == pytest.approx(0.4), bad
    s.apply({"music_volume": 7})
    assert s.music_volume == 1.0
    s.apply({"music_volume": -2})
    assert s.music_volume == 0.0
    s.music_volume = 0.15
    s.save()
    assert UserSettings.load().music_volume == pytest.approx(0.15)


class _VolumeSpy:
    def __init__(self):
        self.volume = None

    def set_volume(self, v):
        self.volume = v

    def set_mood(self, mood):
        pass

    def set_duck(self, f):
        pass

    def update(self, dt):
        pass


def test_settings_menu_has_a_music_slider_next_to_effects(bank, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    app = App(["--windowed", "--no-sound"], settings=UserSettings(), sprites=bank)
    app.force_mouse_focus = False
    assert app.music is None                 # no mixer, no music
    app.music = spy = _VolumeSpy()
    app.step(1 / 60)
    click(app, button(app.top, "SETTINGS").rect.center)
    st = app.top
    assert isinstance(st, SettingsScene)
    fx = widget(st, Slider, "Effects volume")
    mus = widget(st, Slider, "Music volume")
    assert mus.rect.y == fx.rect.bottom + 6       # the row right below
    assert mus.value == pytest.approx(0.4)
    # drag to zero: "Off", saved, handed to the player
    click(app, (mus.track.x + 1, mus.track.centery))
    assert app.settings.music_volume == 0.0 and spy.volume == pytest.approx(0.0)
    assert mus.fmt(mus.value) == "Off"
    click(app, (mus.track.right - 1, mus.track.centery))
    assert app.settings.music_volume == pytest.approx(1.0) and spy.volume == pytest.approx(1.0)
    assert UserSettings.load().music_volume == pytest.approx(1.0)
    # every widget stays inside the window, clear of the BACK button
    back = button(st, "BACK")
    for w in st.ui.widgets:
        if w is not back:
            assert w.rect.bottom < back.rect.top - 20 and st.window_rect().contains(w.rect)
    app.draw()
    pygame.event.clear()


# ---------------------------------------------------------------------------
# DSP helpers
# ---------------------------------------------------------------------------

def test_periodic_chunks_tile_seamlessly():
    rate = 8000
    for shape in ("sine", "warm", "saw", "hollow", "brass"):
        c = music.periodic(shape, 97.3, rate, 2.0)
        assert len(c) == 2 * rate
        # the step from the last sample to the first is an ordinary step
        steps = [abs(c[i + 1] - c[i]) for i in range(len(c) - 1)]
        assert abs(c[0] - c[-1]) <= max(steps) * 1.01
        assert max(abs(v) for v in c) <= 1.0 + 1e-6
    music.clear_caches()


def test_mix_into_wraps_around_the_loop():
    dst = music.zeros(10)
    music.mix_into(dst, [1.0, 2.0, 3.0, 4.0], 8, 0.5)
    assert list(dst) == [1.5, 2.0, 0, 0, 0, 0, 0, 0, 0.5, 1.0]
    lay = music.zeros(10)
    music.mix_layers(lay, [([1.0, 2.0], Curve([(0, 1.0)]), 2.0, 1)], 7, 5, 100)
    assert list(lay) == [2.0, 4.0, 0, 0, 0, 0, 0, 4.0, 2.0, 4.0]


def test_circular_lowpass_has_no_seam():
    rate = 4000
    x = [1.0 if (i // 400) % 2 else -1.0 for i in range(rate)]     # loops seamlessly
    y = music.lowpass_circ(x, music.lp_k(30, rate))
    plain = music.lowpass(x, music.lp_k(30, rate))
    # across the seam the circular filter takes an ordinary step; the plain
    # one starts from 0 and jumps
    step = max(abs(y[i + 1] - y[i]) for i in range(len(y) - 1))
    assert abs(y[0] - y[-1]) <= step * 1.001 < abs(plain[0] - plain[-1]) / 5


def test_envelope_and_curve_agree():
    pts = [(0.0, 0.0), (1.0, 1.0), (3.0, 0.5)]
    env = music.envelope(pts, 400, 100)
    c = Curve(pts)
    for i in (0, 50, 100, 199, 250, 399):
        assert env[i] == pytest.approx(c(i / 100), abs=0.02)
    assert c(-5) == 0.0 and c(99) == 0.5


def test_pacer_sleeps_for_its_duty_and_cancels():
    cancel = threading.Event()
    p = Pacer(0.5, cancel, slice_s=0.005)
    t0 = time.perf_counter()
    while p.work < 0.05:
        p()
    elapsed = time.perf_counter() - t0
    assert elapsed >= 0.08                  # about as long asleep as at work
    cancel.set()
    with pytest.raises(GenerationCancelled):
        p()


# ---------------------------------------------------------------------------
# the compositions
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def renders():
    return {name: music.render_piece(name, LOW_RATE) for name in PIECES}


@pytest.mark.parametrize("name", list(PIECES))
def test_pieces_are_full_length_stereo_loops_at_the_target_level(renders, name):
    pcm, stats = renders[name]
    n = int(round(PIECES[name] * LOW_RATE))
    assert len(pcm) == 2 * n
    left, right = pcm[0::2], pcm[1::2]
    assert left != right                                  # real stereo
    peak = max(max(left), -min(left), max(right), -min(right)) / 32767
    assert peak <= music.CEILING + 1e-3 and stats["peak"] <= music.CEILING + 1e-3
    rms = math.sqrt(sum(v * v for v in pcm) / len(pcm)) / 32767
    assert 20 * math.log10(rms) == pytest.approx(music.TARGET_RMS_DB[name], abs=0.6)
    assert stats["limited"] < 0.001                       # the limiter barely works
    # seamless loop point: the step across it is an ordinary step
    for ch in (left, right):
        steps = sorted(abs(ch[i + 1] - ch[i]) for i in range(len(ch) - 1))
        assert abs(ch[0] - ch[-1]) <= steps[int(len(steps) * 0.999)]
    # the music never stops: no silent bar anywhere
    bar = int(music.BAR * LOW_RATE)
    for a in range(0, n - bar + 1, bar):
        seg = left[a:a + bar]
        assert max(seg) - min(seg) > 300, f"silent bar at {a / LOW_RATE:.0f}s"


def test_pieces_are_loops_of_whole_bars_on_one_grid():
    for name, sec in PIECES.items():
        assert sec / music.BAR == int(sec / music.BAR)
        assert sec / music.PERIOD_S == int(sec / music.PERIOD_S)
        assert 60 <= sec <= 180 or name == "combat"


def test_rendering_is_deterministic(renders):
    pcm, _ = music.render_piece("combat", LOW_RATE)
    assert pcm == renders["combat"][0]


def test_combat_layer_has_a_pulse_and_calm_does_not(renders):
    """The combat layer's level swings with the beat (drums), the calm bed
    breathes slowly."""
    def beat_swing(pcm):
        left = pcm[0::2]
        w = int(music.BEAT / 4 * LOW_RATE)              # sixteenths
        lv = [max(abs(v) for v in left[a:a + w]) for a in range(0, len(left) - w, w)]
        return sum(abs(lv[i + 1] - lv[i]) for i in range(len(lv) - 1)) / (len(lv) * max(lv))
    assert beat_swing(renders["combat"][0]) > 2 * beat_swing(renders["calm"][0])


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------

def test_cache_store_validate_and_detect_damage(tmp_path):
    cache = MusicCache(str(tmp_path / "mc"))
    assert not cache.valid("calm")
    path = cache.store("calm", fake_pcm())
    assert os.path.basename(path) == f"calm_v{music.MUSIC_VERSION}_{RATE}.wav"
    assert cache.valid("calm")
    with wave.open(path, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (2, 2, RATE)
    # a flipped byte in the samples
    with open(path, "r+b") as fh:
        fh.seek(5000)
        b = fh.read(1)
        fh.seek(5000)
        fh.write(bytes([b[0] ^ 0xFF]))
    assert not cache.valid("calm")
    cache.store("calm", fake_pcm())
    with open(path, "r+b") as fh:            # truncated
        fh.truncate(os.path.getsize(path) // 2)
    assert not cache.valid("calm")
    cache.store("calm", fake_pcm())
    os.remove(os.path.join(cache.dir, MusicCache.MANIFEST))
    assert not cache.valid("calm")           # no manifest: unknown file
    cache.store("calm", fake_pcm())
    with open(os.path.join(cache.dir, MusicCache.MANIFEST), "w") as fh:
        fh.write("{ not json")
    assert not cache.valid("calm")


def test_cache_drops_other_versions_and_stale_temp_files(tmp_path, monkeypatch):
    cache = MusicCache(str(tmp_path / "mc"))
    cache.store("menu", fake_pcm())
    old = os.path.join(cache.dir, "menu_v0_22050.wav")
    stale = os.path.join(cache.dir, "calm_v1_22050.wav.123.4.tmp")
    fresh = os.path.join(cache.dir, "calm_v1_22050.wav.999.4.tmp")
    other = os.path.join(cache.dir, "readme.txt")
    for p in (old, stale, fresh, other):
        with open(p, "wb") as fh:
            fh.write(b"x")
    past = time.time() - 3600
    os.utime(stale, (past, past))
    cache.cleanup()
    left = set(os.listdir(cache.dir))
    assert os.path.basename(old) not in left and os.path.basename(stale) not in left
    assert {os.path.basename(fresh), "readme.txt", "manifest.json",
            os.path.basename(cache.path("menu"))} <= left
    # a manifest of another version invalidates everything
    with open(os.path.join(cache.dir, MusicCache.MANIFEST)) as fh:
        man = json.load(fh)
    monkeypatch.setattr(music, "MUSIC_VERSION", man["version"] + 1)
    assert not MusicCache(cache.dir).valid("menu")


# ---------------------------------------------------------------------------
# combat meter
# ---------------------------------------------------------------------------

class _World:
    """Just enough of a World for the meter: fog and one visible tile."""

    def __init__(self, fog=True, visible=((5, 5),)):
        self.fog_of_war = fog
        self.visible = set(visible)

    def tile_visible(self, pid, tx, ty):
        return pid == 0 and (tx, ty) in self.visible


def _at(tx, ty):
    return {"x": tx * TILE + 16, "y": ty * TILE + 16}


def test_meter_needs_real_fighting_and_has_hysteresis():
    m = CombatMeter()
    w = _World()
    m.observe([dict(type="shot", **_at(5, 5))] * 3, w, 0)
    assert m.update(0.1) == "calm"                       # a few shots: still calm
    m.observe([dict(type="explosion", **_at(5, 5))] * 2 + [dict(type="shot", **_at(5, 5))] * 6,
              w, 0)
    assert m.update(0.1) == "combat"
    # a short lull does not end it ...
    for _ in range(int(10 / 0.1)):
        m.update(0.1)
    assert m.mood == "combat"
    # ... a long quiet does (heat below EXIT for QUIET_HOLD, MIN_COMBAT reached)
    for _ in range(int(40 / 0.1)):
        m.update(0.1)
    assert m.mood == "calm"


def test_meter_counts_only_fighting_near_the_player():
    w = _World()
    m = CombatMeter()
    far = [dict(type="explosion", **_at(40, 40))] * 10
    m.observe(far, w, 0)
    assert m.heat == 0.0                                  # fogged, off screen
    m.observe(far, w, 0, view=pygame.Rect(40 * TILE, 40 * TILE, 200, 200))
    assert m.heat > 0                                     # on screen counts
    m2 = CombatMeter()
    m2.observe(far, _World(fog=False), 0)
    assert m2.heat == 0.0                                 # no fog: only the screen counts
    # attacks on / losses of our own things count wherever they happen
    m3 = CombatMeter()
    m3.observe([{"type": "under_attack", "pid": 0, "x": 1, "y": 1},
                {"type": "destroyed", "pid": 0, "x": 1, "y": 1},
                {"type": "destroyed", "pid": 1, "x": 1, "y": 1},
                {"type": "under_attack", "pid": 1}], w, 0)
    assert m3.heat == pytest.approx(CombatMeter.OWN["under_attack"] + CombatMeter.OWN["destroyed"])
    assert m3.update(0.0) == "combat"
    # junk events never break it
    m3.observe([{"type": "shot"}, {"type": "shot", "x": "a", "y": None}, {}], w, 0)
    m3.observe([dict(type="explosion", **_at(5, 5))] * 100, w, 0)
    assert m3.heat == CombatMeter.CAP


# ---------------------------------------------------------------------------
# player (dummy audio driver)
# ---------------------------------------------------------------------------

def test_player_menu_calm_combat_crossfades(tmp_path, mixer):
    render = FakeRender()
    p = make_player(tmp_path, render, volume=0.5)
    effects = pygame.mixer.get_num_channels()
    p.set_mood("menu")
    run(p, 0.1)
    assert render.calls[0] == "menu" and p.stream == "menu"
    assert pygame.mixer.music.get_busy()
    run(p, p.FADE_IN + 0.5)
    assert p.levels()["stream"] == 1.0
    assert pygame.mixer.music.get_volume() == pytest.approx(0.5 * p.LEVEL["menu"], abs=0.02)
    assert set(render.calls) == {"menu", "calm", "combat"}   # the rest is prepared meanwhile
    # into a game: the title theme fades out, the calm bed fades in
    p.set_mood("calm")
    run(p, p.FADE_OUT / 2)
    assert p.stream == "menu" and 0 < p.levels()["stream"] < 1
    run(p, p.FADE_OUT / 2 + p.FADE_IN + 0.5)
    assert p.stream == "calm" and p.levels()["stream"] == 1.0
    # the combat layer runs silently on our own channel above the effects'
    assert p._channel_index == effects and pygame.mixer.get_num_channels() == effects + 1
    ch = pygame.mixer.Channel(p._channel_index)
    assert ch.get_busy() and ch.get_volume() == 0.0
    calm_vol = pygame.mixer.music.get_volume()
    assert calm_vol == pytest.approx(0.5 * p.LEVEL["calm"], abs=0.02)
    # combat: the layer comes in, the calm bed ducks under it - nothing restarts
    p.set_mood("combat")
    run(p, p.COMBAT_IN / 2)
    assert 0 < p.levels()["combat"] < 1
    run(p, p.COMBAT_IN / 2 + 0.2)
    assert p.levels()["combat"] == 1.0 and p.stream == "calm"
    assert ch.get_volume() == pytest.approx(0.5 * p.LEVEL["combat"], abs=0.02)
    assert pygame.mixer.music.get_volume() == pytest.approx(calm_vol * p.CALM_UNDER_COMBAT,
                                                            abs=0.02)
    # back to calm: a slower fade
    p.set_mood("calm")
    run(p, p.COMBAT_OUT / 2)
    assert 0.3 < p.levels()["combat"] < 0.7
    run(p, p.COMBAT_OUT / 2 + 0.2)
    assert p.levels()["combat"] == 0.0 and ch.get_volume() == 0.0 and ch.get_busy()
    # pause menu: quieter, smoothly
    p.set_duck(0.5)
    run(p, 2.0)
    assert pygame.mixer.music.get_volume() == pytest.approx(calm_vol * 0.5, abs=0.02)
    p.shutdown()
    assert not pygame.mixer.music.get_busy() and not ch.get_busy()
    p.shutdown()                                   # twice is fine
    p.update(0.1)


def test_player_back_to_the_menu_takes_the_layer_along(tmp_path, mixer):
    p = make_player(tmp_path)
    p.set_mood("combat")
    run(p, p.FADE_IN + p.COMBAT_IN + 0.5)
    assert p.stream == "calm" and p.levels()["combat"] == 1.0
    p.set_mood("menu")
    run(p, p.FADE_OUT + 0.2)
    run(p, p.FADE_IN + 0.5)
    assert p.stream == "menu" and p.levels()["combat"] == 0.0
    # the channel stays ours (silent loop), no effect can land on it
    ch = pygame.mixer.Channel(p._channel_index)
    assert ch.get_busy() and p._on_channel == "silence"
    sfx = pygame.mixer.find_channel(False)
    assert sfx is None or sfx.id != p._channel_index
    # even with every effect channel busy, effects never get ours
    snd = pygame.mixer.Sound(buffer=bytes(4 * 4410))
    for _ in range(p._channel_index + 5):
        snd.play(loops=-1)
    assert pygame.mixer.Channel(p._channel_index).get_sound() is not snd
    p.shutdown()


def test_player_recovers_when_something_stops_the_mixer(tmp_path, mixer):
    p = make_player(tmp_path)
    p.set_mood("combat")
    run(p, p.FADE_IN + p.COMBAT_IN + 0.5)
    pygame.mixer.stop()                     # e.g. another module silencing everything
    pygame.mixer.music.stop()
    run(p, 0.1)
    assert pygame.mixer.music.get_busy() and pygame.mixer.Channel(p._channel_index).get_busy()
    # the channel count was lowered under us: claimed again
    pygame.mixer.set_num_channels(8)
    run(p, 0.1)
    assert p._channel_index == 8 and pygame.mixer.Channel(8).get_busy()
    p.shutdown()


def test_volume_zero_means_nothing_is_generated_or_played(tmp_path, mixer):
    render = FakeRender()
    p = make_player(tmp_path, render, volume=0.0)
    p.set_mood("menu")
    run(p, 1.0)
    assert render.calls == [] and p.stream is None and not pygame.mixer.music.get_busy()
    p.set_volume(0.3)
    run(p, 0.2)
    assert render.calls and p.stream == "menu"
    p.set_volume(0.0)                        # turned off again: fades out and stops
    run(p, p.FADE_OUT + 0.3)
    assert p.stream is None and not pygame.mixer.music.get_busy()
    p.set_volume("loud")                     # garbage keeps the old value
    assert p.volume == 0.0
    p.shutdown()


def test_cached_pieces_are_not_generated_again(tmp_path, mixer):
    first = FakeRender()
    p = make_player(tmp_path, first)
    p.set_mood("calm")
    run(p, 0.2)
    p.shutdown()
    assert sorted(first.calls) == ["calm", "combat", "menu"]
    again = FakeRender()
    p2 = make_player(tmp_path, again)
    p2.set_mood("calm")
    run(p2, 0.2)
    assert again.calls == [] and p2.stream == "calm"
    # a damaged file is generated again
    with open(p2.cache.path("menu"), "r+b") as fh:
        fh.truncate(100)
    p2.shutdown()
    third = FakeRender()
    p3 = make_player(tmp_path, third)
    p3.set_mood("menu")
    run(p3, 0.2)
    assert third.calls == ["menu"] and p3.stream == "menu"
    p3.shutdown()


def test_a_failing_piece_is_reported_once_and_the_rest_plays(tmp_path, mixer, capsys):
    render = FakeRender(fail={"combat"})
    p = make_player(tmp_path, render)
    p.set_mood("combat")
    run(p, 1.0)
    assert render.calls.count("combat") == 1 and "combat" in p.failed
    assert p.stream == "calm" and p._on_channel is None      # calm plays without a layer
    assert "cannot provide 'combat'" in capsys.readouterr().err
    p.shutdown()


def test_unwritable_cache_falls_back_to_a_temporary_file(tmp_path, mixer):
    blocker = tmp_path / "file"
    blocker.write_bytes(b"x")
    p = MusicPlayer(0.5, cache_dir=str(blocker / "music_cache"), render=FakeRender(),
                    threaded=False)
    p.set_mood("menu")
    run(p, 0.2)
    assert p.stream == "menu"
    temp = list(p._temp_files)
    assert temp and all(os.path.exists(t) for t in temp)
    p.shutdown()
    assert not any(os.path.exists(t) for t in temp)


def test_generator_thread_works_in_the_background_and_cancels(tmp_path, mixer):
    render = FakeRender(slow=0.05)
    p = make_player(tmp_path, render, threaded=True)
    p.set_mood("menu")
    t0 = time.perf_counter()
    p.update(1 / 60)
    assert time.perf_counter() - t0 < 0.03         # update() never waits for it
    for _ in range(300):
        p.update(1 / 60)
        if p.stream == "menu":
            break
        time.sleep(0.01)
    assert p.stream == "menu" and p._worker.name == "music-generator" and p._worker.daemon
    # a slow piece in progress is cancelled by shutdown, quickly
    slow = FakeRender(slow=30.0)
    q = make_player(tmp_path / "other", slow, threaded=True)
    q.set_mood("calm")
    q.update(1 / 60)
    for _ in range(100):
        if slow.calls:
            break
        time.sleep(0.01)
    t0 = time.perf_counter()
    q.shutdown()
    assert time.perf_counter() - t0 < 1.0 and not q._worker.is_alive()
    assert "calm" not in q.ready
    p.shutdown()


def test_player_without_a_mixer_does_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(pygame.mixer, "get_init", lambda: None)
    render = FakeRender()
    p = make_player(tmp_path, render)
    p.set_mood("menu")
    run(p, 0.5)
    assert not p.enabled and render.calls == [] and p.stream is None
    p.shutdown()


# ---------------------------------------------------------------------------
# app hook
# ---------------------------------------------------------------------------

def test_app_plays_the_theme_in_menus_and_calm_combat_in_a_game(bank, tmp_path, monkeypatch,  # noqa: F811
                                                                 mixer):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    app = App(["--windowed", "--no-sound"], settings=UserSettings(), sprites=bank)
    app.force_mouse_focus = False
    app.music = p = make_player(tmp_path)
    app.step(1 / 60)
    assert p.mood == "menu" and p.stream == "menu"
    app.start_new_game({"faction": "coalition", "difficulty": "easy", "map_size": "small",
                        "seed": 5, "fog_of_war": True})
    app.step(1 / 30)
    assert isinstance(app.top, LoadingScene) and p.mood == "calm"   # leads into the game
    for _ in range(400):
        app.step(1 / 30)
        if isinstance(app.top, GameScene) and p.stream == "calm":
            break
    g = app.top
    assert isinstance(g, GameScene) and p.mood == "calm" and p.stream == "calm"
    # fighting the player can see -> combat music
    hq = next(e for e in g.world.entities.values()
              if e.owner == g.pid and e.kind == "building")
    for _ in range(4):
        g.world.emit("explosion", x=hq.x, y=hq.y, z=0.0, size="medium", air=False)
        g.world.emit("shot", x=hq.x, y=hq.y, tx=hq.x, ty=hq.y, weapon="rifle", owner=1)
    app.step(1 / 30)
    assert g.music_meter.mood == "combat" and p.mood == "combat"
    # the pause menu ducks the music, the game keeps its mood
    g.open_pause_menu()
    for _ in range(30):
        app.step(1 / 30)
    assert p.duck == pytest.approx(0.55) and p.levels()["duck"] < 0.7 and p.mood == "combat"
    # back to the main menu: the title theme again
    app.go_main_menu()
    for _ in range(int((p.FADE_OUT + 1.0) * 30)):
        app.step(1 / 30)
    assert p.mood == "menu" and p.stream == "menu"
    # leaving the app stops the music
    app.running = False
    app.run()
    assert p._closed and not pygame.mixer.music.get_busy()
    pygame.event.clear()


def test_app_without_sound_has_no_music(bank, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    app = App(["--windowed", "--no-sound"], settings=UserSettings(), sprites=bank)
    assert app.music is None
    app.step(1 / 60)                           # the hook copes with no player
    app.update_music(0.1)
