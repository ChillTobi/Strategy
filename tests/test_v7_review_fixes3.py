"""Regression tests for the fifth review round of the artillery & transport
update: sidebar lines that were cut off at 1280x720, the music generator
competing with the game loop for the GIL, counter-play against the
long-range sniper / artillery combination (muzzle-flash glimpses and AI
counter-fire), harvester chain reactions and the visibly armoured Raiders
bulldozers.
"""
import os
import subprocess
import sys
import time
import wave

from test_content_ui import bank  # noqa: F401
from test_v6_music import fake_pcm, FakeRender, mixer, run as run_player  # noqa: F401
from test_v7_front import make_app, select  # noqa: F401
from test_world import T, arena
from wasteland import data, hud, models, music
from wasteland.ai import COUNTER_TIMEOUT, AIController
from wasteland.music import PIECES, RATE, MusicCache, MusicPlayer
from wasteland.render3d import Model, render
from wasteland.settings import SIM_DT, TILE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(w, seconds):
    for _ in range(int(round(seconds / SIM_DT))):
        w.update(SIM_DT)


# ---------------------------------------------------------------------------
# QA-7: no sidebar line is cut off with an ellipsis at 1280x720
# ---------------------------------------------------------------------------

def test_description_rows_keep_whole_sentences():
    desc = "First sentence here. Second one is a bit longer than the first. Third."
    w = 150
    one = hud.description_rows(desc, w, 16)
    assert one and " ".join(one).startswith("First sentence here.")
    assert "Second" not in " ".join(one)
    assert hud.description_rows(desc, w, 1000) == hud.wrap_text(desc, w, 13)
    assert hud.description_rows(desc, w, 10) == []          # not even one line
    assert hud.description_rows("", w, 1000) == []


def _drawn_texts(app, monkeypatch):
    seen = []
    orig = hud.blit_text

    def rec(surf, s, pos, *a, **k):
        seen.append(str(s))
        return orig(surf, s, pos, *a, **k)

    monkeypatch.setattr(hud, "blit_text", rec)
    app.step(1 / 60)
    monkeypatch.setattr(hud, "blit_text", orig)
    return seen


def test_artillery_and_atlas_lines_are_not_cut_at_1280(make_app, monkeypatch):  # noqa: F811
    app = make_app("coalition")
    g, w = app.top, app.top.world
    assert app.screen.get_size() == (1280, 720)
    hq = next(b for b in w.buildings_of(0) if b.role == "main_building")
    art = w.spawn_unit(0, "cannon_truck", hq.x + 6 * TILE, hq.y + 4 * TILE)
    w.cmd_fortify([art.id], True)
    for _ in range(int(3.5 / SIM_DT)):
        w.update(SIM_DT)
    assert art.fortified
    sn = w.spawn_unit(0, "sniper", art.x, art.y - 6 * TILE)
    rng = w.mark_rings({"pid": 0, "x": art.x, "y": art.y - 14 * TILE, "radius": TILE})
    assert w.cmd_mark(sn.id, art.x, art.y - (rng["inner"] + rng["outer"]) * 0.5)
    select(app, [art])
    texts = _drawn_texts(app, monkeypatch)
    assert "Mark in range - fire with T" in texts
    assert not any(t.endswith("...") for t in texts), texts
    atlas = w.spawn_unit(0, "heavy_heli", hq.x + 3 * TILE, hq.y - 4 * TILE)
    atlas.heli_mode, atlas.bombs = "transport", 0
    select(app, [atlas])
    texts = _drawn_texts(app, monkeypatch)
    assert "Mode: Transport" in texts
    assert not any(t.endswith("...") for t in texts), texts
    # whatever is shown of the description ends with a whole sentence
    desc = atlas.defn.description
    # (the state line "Land on a Heliport to switch mode" wraps: its last word is no description)
    shown = [t for i, t in enumerate(texts) if t and t in desc
             and not (t == "mode" and texts[i - 1].endswith("to switch"))]
    if shown:
        assert shown[-1].rstrip().endswith(".")


# ---------------------------------------------------------------------------
# QA-8: the music is composed in a child process (no GIL contention)
# ---------------------------------------------------------------------------

FAKE_CHILD = (
    "import sys, time; sys.path.insert(0, sys.argv[1]); "
    "from array import array; "
    "from wasteland.music import MusicCache, _write_wav; "
    "name, d, fb, mode = sys.argv[2:6]; "
    "time.sleep(30) if mode == 'hang' else None; "
    "sys.exit(3) if mode == 'crash' else None; "
    "pcm = array('h', [0, 0] * 11025); "
    "exec('try:\\n MusicCache(d).store(name, pcm)\\nexcept OSError:\\n _write_wav(fb, pcm)')"
)


def _fake_child(monkeypatch, mode="ok"):
    calls = []

    def cmd(self, name, fallback):
        calls.append(name)
        return [sys.executable, "-c", FAKE_CHILD, ROOT, name, self.cache.dir, fallback, mode]

    monkeypatch.setattr(MusicPlayer, "_child_command", cmd)
    return calls


def _no_inprocess_synthesis(name, pace):
    raise AssertionError("synthesised in the game process")


def test_the_stock_player_composes_in_child_processes(tmp_path):
    p = MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"))
    assert p._use_process                                 # stock renderer + thread
    assert not MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"), render=FakeRender())._use_process
    assert not MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"), threaded=False)._use_process
    p.shutdown()


def test_child_process_result_is_played(tmp_path, mixer, monkeypatch):  # noqa: F811
    calls = _fake_child(monkeypatch)
    p = MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"), render=_no_inprocess_synthesis,
                    threaded=False, processes=True)
    p.set_mood("menu")
    run_player(p, 0.2)
    assert calls[0] == "menu" and p.stream == "menu" and p._use_process
    assert p.stats["menu"]["process"] and p.cache.valid("menu")
    assert p._proc is None
    p.shutdown()


def test_child_process_writes_a_temp_file_when_the_cache_is_read_only(tmp_path, mixer,  # noqa: F811
                                                                     monkeypatch):
    _fake_child(monkeypatch)
    blocker = tmp_path / "file"
    blocker.write_bytes(b"x")
    p = MusicPlayer(0.5, cache_dir=str(blocker / "mc"), render=_no_inprocess_synthesis,
                    threaded=False, processes=True)
    p.set_mood("menu")
    run_player(p, 0.2)
    assert p.stream == "menu"
    temp = list(p._temp_files)
    assert temp and all(os.path.exists(t) for t in temp)
    p.shutdown()
    assert not any(os.path.exists(t) for t in temp)


def test_a_failing_child_falls_back_to_the_thread(tmp_path, mixer, monkeypatch,  # noqa: F811
                                                  capsys):
    _fake_child(monkeypatch, "crash")
    render = FakeRender()
    p = MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"), render=render, threaded=False,
                    processes=True)
    p.set_mood("menu")
    run_player(p, 0.2)
    assert not p._use_process and "menu" in render.calls and p.stream == "menu"
    assert "generator process failed: exit code 3" in capsys.readouterr().err
    p.shutdown()


def test_shutdown_kills_a_running_child(tmp_path, mixer, monkeypatch):  # noqa: F811
    _fake_child(monkeypatch, "hang")
    p = MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"), render=_no_inprocess_synthesis,
                    threaded=True, processes=True)
    p.set_mood("calm")
    p.update(1 / 60)
    for _ in range(300):
        if p._proc is not None:
            break
        time.sleep(0.01)
    proc = p._proc
    assert proc is not None and proc.poll() is None
    t0 = time.perf_counter()
    p.shutdown()
    assert time.perf_counter() - t0 < 1.5
    assert proc.wait(timeout=2.0) is not None and not p._worker.is_alive()
    assert "calm" not in p.ready


def test_real_child_composes_the_combat_layer(tmp_path, mixer, monkeypatch):  # noqa: F811
    # the game process never synthesises: the child does it all
    monkeypatch.setattr(music, "render_piece", _no_inprocess_synthesis)
    p = MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"), threaded=False, processes=True)
    t0 = time.process_time()
    path, stats = p._render_in_process("combat")
    assert time.process_time() - t0 < 1.0                  # waiting costs no CPU here
    assert stats["process"] and path == p.cache.path("combat") and p.cache.valid("combat")
    with wave.open(path, "rb") as wf:
        assert wf.getnframes() == int(round(PIECES["combat"] * RATE))
    p.shutdown()


def test_compose_main_and_the_frozen_command_line(tmp_path, monkeypatch):
    calls = []

    def fake_render(name, rate=RATE, pace=None):
        calls.append(name)
        return fake_pcm(), {}

    monkeypatch.setattr(music, "render_piece", fake_render)
    monkeypatch.setattr(music, "_lower_priority", lambda: None)
    assert music.compose_main(["menu", str(tmp_path / "mc"), str(tmp_path / "fb.wav")]) == 0
    assert calls == ["menu"] and MusicCache(str(tmp_path / "mc")).valid("menu")
    p = MusicPlayer(0.5, cache_dir=str(tmp_path / "mc"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert p._child_command("calm", "fb")[:2] == [sys.executable, "--compose-music"]
    monkeypatch.delattr(sys, "frozen")
    assert p._child_command("calm", "fb")[1] == "-c"
    p.shutdown()
    # main.py hands --compose-music to the generator (the packaged game's child)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--compose-music",
                        "no_such_piece", str(tmp_path / "mc"), str(tmp_path / "fb.wav")],
                       capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy"))
    assert r.returncode != 0 and "KeyError" in r.stderr and "usage" not in r.stderr


# ---------------------------------------------------------------------------
# QA-9: long-range fire gives the shooter away (muzzle flash) + AI counter-fire
# ---------------------------------------------------------------------------

def _sniper_duel(dist_tiles, fog=True):
    w = arena(fog=fog)
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)
    sn = w.spawn_unit(0, "sniper", T(10), T(20))
    foe = w.spawn_unit(1, "heavy", T(10 + dist_tiles), T(20))   # survives a few shots
    run(w, 3.0)                                                  # the sniper settles: hidden
    assert sn.hidden
    w.cmd_attack([sn.id], foe.id, force=True)
    for _ in range(int(20 / SIM_DT)):
        w.update(SIM_DT)
        if foe.hp < foe.max_hp:
            break
    assert foe.hp < foe.max_hp
    return w, sn, foe


def test_a_long_range_hit_gives_the_victim_a_glimpse_of_the_shooter():
    w, sn, foe = _sniper_duel(12)
    flashes = [r for r in w.reveals_of(1) if r.get("kind") == "flash"]
    assert len(flashes) == 1 and flashes[0]["src"] == sn.id
    assert not w.is_visible_to(sn, 1)    # a first shot after a rest keeps it hidden (shot gap)
    assert not [r for r in w.reveals_of(0) if r.get("kind") == "flash"]
    w.cmd_stop([sn.id])
    run(w, data.MUZZLE_FLASH.duration + 0.5)
    assert not w.reveals_of(1) and not w.is_visible_to(sn, 1)   # hidden again


def test_close_hits_and_no_fog_give_no_glimpse():
    w, _, _ = _sniper_duel(5)
    assert not [r for r in w.reveals_of(1) if r.get("kind") == "flash"]
    w, _, _ = _sniper_duel(12, fog=False)
    assert not w.reveals


def test_glimpses_are_refreshed_not_piled_up_and_saved():
    w, sn, foe = _sniper_duel(12)
    hits = 0
    for _ in range(int(12.0 / SIM_DT)):                 # several more shots
        hp = foe.hp
        w.update(SIM_DT)
        hits += foe.hp < hp
        assert len([r for r in w.reveals if r.get("kind") == "flash"]) <= 1
    assert hits >= 2
    w.cmd_stop([sn.id])
    w._muzzle_flash(1, sn, foe)
    flashes = [r for r in w.reveals if r.get("kind") == "flash"]
    assert len(flashes) == 1
    from wasteland.world import World
    w2 = World.from_dict(w.to_dict())
    assert [r for r in w2.reveals if r.get("kind") == "flash"] == flashes


def _counter_ai(difficulty="normal"):
    w = arena(fog=True)
    w.spawn_building(0, "power_plant", 2, 58)
    hq = w.spawn_building(1, "main_building", 40, 40)
    ai = AIController(w, 1, difficulty)
    sn = w.spawn_unit(0, "sniper", T(20), T(41))
    squad = [w.spawn_unit(1, "soldier", T(34), T(40 + k)) for k in range(3)]
    buggies = [w.spawn_unit(1, "buggy", T(36), T(38 + 2 * k)) for k in range(2)]
    run(w, 0.5)
    w.reveals.append({"pid": 1, "x": sn.x, "y": sn.y, "radius": TILE, "until": w.time + 3.0,
                      "kind": "flash", "src": sn.id})
    return w, ai, hq, sn, squad, buggies


def test_ai_sends_vehicles_after_a_glimpsed_sniper():
    w, ai, _, sn, squad, buggies = _counter_ai()
    home = squad + buggies
    rest = ai._manage_counterfire(home)
    job = ai.counter
    assert job is not None and job["src"] == sn.id and ai.counter_hunts == 1
    assert set(job["units"]) >= {b.id for b in buggies}           # armour first vs a sniper
    assert len(job["units"]) == ai.prof["counter_hunters"]
    assert not set(job["units"]) & {u.id for u in rest}
    for b in buggies:
        assert b.order in ("attack_move", "move", "attack")
    # it is saved (old saves without it load too)
    ai2 = AIController.from_dict(w, ai.to_dict())
    assert ai2.counter == job and ai2.flash_seen == ai.flash_seen
    d = ai.to_dict()
    d.pop("counter")
    d.pop("flash_seen")
    assert AIController.from_dict(w, d).counter is None
    # seen again: the hunters attack it directly
    sn.reveal(5.0)
    w.reveals.append({"pid": 1, "x": sn.x, "y": sn.y, "radius": TILE, "until": w.time + 3.0,
                      "kind": "flash", "src": sn.id})
    w._reveal_circle(1, sn.x, sn.y, TILE)
    assert w.is_visible_to(sn, 1)
    ai._manage_counterfire(rest)
    assert all(w.get(i).target_id == sn.id for i in job["units"] if w.get(i).can_attack(sn))
    # the shooter dies: the hunt ends and the hunters are home units again
    w.kill(sn, 1)
    assert ai._manage_counterfire(rest) == rest and ai.counter is None


def test_ai_hunt_times_out_and_easy_does_not_hunt():
    w, ai, _, sn, squad, buggies = _counter_ai()
    ai._manage_counterfire(squad + buggies)
    assert ai.counter is not None
    ai.counter["t"] -= COUNTER_TIMEOUT + 1
    ai._manage_counterfire(squad)
    assert ai.counter is None
    w, ai, _, sn, squad, buggies = _counter_ai("easy")
    assert ai._manage_counterfire(squad + buggies) == squad + buggies and ai.counter is None


def test_ai_leaves_wave_shooters_and_far_shooters_to_the_defence():
    w, ai, hq, sn, squad, buggies = _counter_ai()
    cat = w.spawn_unit(0, "catapult_truck", T(20), T(44))      # mobile: part of a wave (squad out of its reach)
    far = w.spawn_unit(0, "sniper", T(2), T(2))                 # far outside the base zone
    w.reveals[:] = [{"pid": 1, "x": e.x, "y": e.y, "radius": TILE, "until": w.time + 3.0,
                     "kind": "flash", "src": e.id} for e in (cat, far)]
    assert ai._manage_counterfire(squad + buggies) == squad + buggies
    assert ai.counter is None and ai.counter_hunts == 0
    # fortified artillery shelling the base is a stand-off shooter
    art = w.spawn_unit(0, "cannon_truck", T(22), T(30))
    w.cmd_fortify([art.id], True)
    run(w, 3.5)
    w.reveals.append({"pid": 1, "x": art.x, "y": art.y, "radius": TILE,
                      "until": w.time + 3.0, "kind": "flash", "src": art.id})
    ai._manage_counterfire(squad + buggies)
    assert ai.counter is not None and ai.counter["src"] == art.id


def test_ai_counterfire_runs_in_its_military_think():
    w, ai, _, sn, squad, buggies = _counter_ai("hard")
    for _ in range(int(4 / SIM_DT)):
        ai.update(SIM_DT)
        w.update(SIM_DT)
        if ai.counter_hunts:
            break
    assert ai.counter_hunts == 1 and ai.counter is not None


# ---------------------------------------------------------------------------
# QA-10: a loaded harvester right beside an exploding one explodes as well
# ---------------------------------------------------------------------------

def _harvesters(spacing_tiles, cargo=(1.0, 1.0, 1.0)):
    w = arena()
    w.spawn_building(0, "power_plant", 2, 58)
    w.spawn_building(1, "power_plant", 58, 58)
    hs = []
    for k, c in enumerate(cargo):
        h = w.spawn_unit(0, "harvester", T(20) + (k - 1) * spacing_tiles * TILE, T(20))
        h.cargo = c * h.defn.cargo_capacity
        hs.append(h)
    w.kill(hs[1], 1)
    run(w, 1.0)
    return hs


def test_loaded_harvesters_side_by_side_chain_react():
    hs = _harvesters(1.6)
    assert not any(h.alive for h in hs)


def test_distant_or_empty_harvesters_are_only_damaged():
    hs = _harvesters(2.6)
    assert hs[0].alive and hs[2].alive and hs[0].hp < hs[0].max_hp
    hs = _harvesters(1.6, cargo=(0.0, 1.0, 0.1))
    assert hs[0].alive and hs[2].alive                  # little or no oil to ignite
    assert data.HARVESTER_BLAST.chain > 1.0


# ---------------------------------------------------------------------------
# QA-11: the Raiders' plated bulldozers look clearly armoured
# ---------------------------------------------------------------------------

def _steel_share(img):
    w, h = img.get_size()
    n = steel = 0
    for y in range(h):
        for x in range(w):
            r, g, b, a = img.get_at((x, y))
            if a < 200:
                continue
            n += 1
            if max(r, g, b) - min(r, g, b) < 28 and (r + g + b) / 3 > 105:
                steel += 1
    return steel / max(1, n)


def test_plated_bulldozer_is_wider_and_mostly_bright_steel():
    um = models.unit_model("raiders", "bulldozer")
    plates = um.extras["plates"]

    def max_y(m):
        return max(abs(v[1]) for p in m.parts for v in p.verts)

    assert max_y(plates) > max_y(um.body) + 0.5           # wings widen the silhouette
    plain, _ = render(um.body, 0.0, (200, 60, 40))
    plated, _ = render(Model([um.body, plates]), 0.0, (200, 60, 40))
    assert _steel_share(plain) < 0.05 and _steel_share(plated) > 0.2
    assert plated.get_width() > plain.get_width() or plated.get_height() > plain.get_height()
