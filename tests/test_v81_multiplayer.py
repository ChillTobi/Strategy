"""Section 81: multiplayer - encryption, lobby, lockstep, chat and markers."""
import time

import pygame
import pytest

from wasteland import multiplayer as mp
from wasteland import net, netcrypto
from wasteland.app import App
from wasteland.settings import TILE, UserSettings
from wasteland.world import World

PORT = 47990          # discovery port of the tests (not the game's)


def spin(sessions, n=30):
    for _ in range(n):
        for s in sessions:
            s.pump()
        time.sleep(0.003)


@pytest.fixture()
def pair():
    h = net.HostSession("Test game", "Hosty", password="pw", port=0, discovery_port=PORT)
    c = net.ClientSession("127.0.0.1", h.port, "Guest", password="pw")
    spin([h, c])
    yield h, c
    c.close()
    h.close()


# ---------------------------------------------------------------------------
# encryption
# ---------------------------------------------------------------------------

def test_x25519_matches_rfc_7748():
    h = bytes.fromhex
    a = h("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    b = h("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
    pa, pb = netcrypto.x25519(a, netcrypto._BASE), netcrypto.x25519(b, netcrypto._BASE)
    assert pa.hex() == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
    shared = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
    assert netcrypto.x25519(a, pb).hex() == netcrypto.x25519(b, pa).hex() == shared


def test_chacha20_poly1305_matches_rfc_8439_and_rejects_tampering():
    h = bytes.fromhex
    key = h("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
    nonce, aad = h("070000004041424344454647"), h("50515253c0c1c2c3c4c5c6c7")
    pt = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for "
          b"the future, sunscreen would be it.")
    sealed = netcrypto.seal(key, nonce, pt, aad)
    assert sealed[:16].hex() == "d31a8d34648e60db7b86afbc53ef7ec2"
    assert sealed[-16:].hex() == "1ae10b594f09e26a7e902ecbd0600691"
    assert netcrypto.open_(key, nonce, sealed, aad) == pt
    bad = sealed[:5] + bytes([sealed[5] ^ 1]) + sealed[6:]
    with pytest.raises(netcrypto.CryptoError):
        netcrypto.open_(key, nonce, bad, aad)


def test_a_replayed_message_does_not_open():
    k = bytes(range(32))
    tx, rx = netcrypto.Cipher(k), netcrypto.Cipher(k)
    first = tx.seal(b"one")
    assert rx.open(first) == b"one"
    with pytest.raises(netcrypto.CryptoError):
        rx.open(first)


# ---------------------------------------------------------------------------
# lobby
# ---------------------------------------------------------------------------

def test_join_chat_and_slot_changes(pair):
    h, c = pair
    assert c.state == "lobby" and c.my_slot == 1
    assert c.safety and c.safety == next(iter(h.peers.values())).safety
    c.chat("hello")
    h.chat("welcome")
    c.set_my("raiders", 0)
    spin([h, c], 10)
    assert ("chat", "Guest", "hello") in h.events and ("chat", "Guest", "hello") in c.events
    assert ("chat", "Hosty", "welcome") in c.events
    assert h.lobby == c.lobby
    assert c.lobby["slots"][1]["faction"] == "raiders" and c.lobby["slots"][1]["team"] == 0
    assert h.can_start() == (False, "All players are on the same team")


def test_the_chat_travels_encrypted(pair):
    h, c = pair
    conn = c.conn
    assert conn.encrypted
    sent = []
    real = conn.sock

    class Tap:
        def send(self, data):
            sent.append(bytes(data))
            return real.send(data)

        def __getattr__(self, name):
            return getattr(real, name)
    conn.sock = Tap()
    c.chat("a very secret plan")
    spin([h, c], 5)
    conn.sock = real
    assert sent and all(b"secret" not in s for s in sent)
    assert ("chat", "Guest", "a very secret plan") in h.events


def test_wrong_password_and_full_game():
    h = net.HostSession("PW", "Hosty", password="right", port=0, discovery_port=PORT,
                        options={"map_size": "small"})
    bad = net.ClientSession("127.0.0.1", h.port, "Bad", password="wrong")
    spin([h, bad])
    assert bad.closed and "password" in bad.error
    a = net.ClientSession("127.0.0.1", h.port, "A", password="right")
    spin([h, a])
    b = net.ClientSession("127.0.0.1", h.port, "B", password="right")
    spin([h, a, b])
    assert a.state == "lobby" and b.closed and "full" in b.error       # small map: 2 players
    a.close()
    spin([h], 10)
    assert h.lobby["slots"][1]["kind"] == "open"
    h.close()


def test_games_are_found_on_the_network(pair):
    h, _c = pair
    b = net.LanBrowser(discovery_port=PORT)
    spin([h, b], 40)
    games = b.games
    b.close()
    assert len(games) == 1
    g = games[0]
    assert (g["name"], g["by"], g["port"], g["password"]) == ("Test game", "Hosty", h.port, True)
    assert g["players"] == 2


# ---------------------------------------------------------------------------
# turns, chat scopes, markers
# ---------------------------------------------------------------------------

def start_team_game():
    """Host + guest A on one team, guest B on the other."""
    h = net.HostSession("G", "Hosty", port=0, discovery_port=PORT, options={"map_size": "medium"})
    a = net.ClientSession("127.0.0.1", h.port, "Ally")
    spin([h, a])
    b = net.ClientSession("127.0.0.1", h.port, "Foe")
    spin([h, a, b])
    h.set_my(team=0)
    a.set_my(team=0)
    b.set_my(team=1)
    spin([h, a, b], 10)
    assert h.start()
    spin([h, a, b], 10)
    for s in (h, a, b):
        s.events.clear()
    for c in (a, b):
        c.conn.send({"t": "ready"})
    spin([h, a, b], 5)
    return h, a, b


def test_turns_carry_the_commands_to_everybody_in_the_same_order():
    h, a, b = start_team_game()
    assert (a.pid, b.pid) == (1, 2) and a.start_info["players"][2]["team"] == 1
    a.send_cmd("cmd_move", ([4, 5], 10.5, 20.25), {"queue": True})
    b.send_cmd("cmd_stop", ([9],), {})
    h.send_cmd("cmd_stop", ([1],), {})
    spin([h, a, b], 5)
    for turn in range(6):
        assert h.can_run(turn)
        spin([h, a, b], 4)
        for c in (a, b):
            assert c.can_run(turn)
            c.turn_done(turn)
    assert a.turns == h.turns == b.turns
    cmds = [c for k in sorted(h.turns) for c in h.turns[k]]
    assert [1, "cmd_move", [[4, 5], 10.5, 20.25], {"queue": True}] in cmds
    assert sorted(c[0] for c in cmds) == [0, 1, 2]
    assert not a.can_run(h.ready_turn + 1)
    for s in (a, b, h):
        s.close()


def test_team_chat_and_markers_reach_only_the_team():
    h, a, b = start_team_game()
    a.game_chat("attack now")              # default: the team
    b.game_chat("hello all", "all")
    a.ping(100.0, 200.0, "help")
    spin([h, a, b], 10)
    assert ("gchat", 1, "team", "attack now") in h.events
    assert ("gchat", 1, "team", "attack now") in a.events
    assert all(e[:2] != ("gchat", 1) for e in b.events)
    for s in (h, a, b):
        assert ("gchat", 2, "all", "hello all") in s.events
    assert ("ping", 1, 100.0, 200.0, "help") in h.events and ("ping", 1, 100.0, 200.0, "help") in a.events
    assert all(e[0] != "ping" for e in b.events)
    for s in (a, b, h):
        s.close()


def test_the_host_waits_for_a_slow_player_and_notes_one_who_left():
    h, a, b = start_team_game()
    last = net.MAX_LAG_TURNS
    for turn in range(last):
        assert h.can_run(turn)
        spin([h, a, b], 1)
        a.turn_done(turn)                  # b never reports
    spin([h, a, b], 5)
    assert not h.can_run(last) and h.waiting_for == ["Foe"]
    b.close()
    spin([h, a], 10)
    assert h.can_run(last) and h.waiting_for == []
    spin([h, a], 5)
    assert any(c[:2] == [2, "_left"] for cmds in a.turns.values() for c in cmds)
    a.close()
    h.close()


# ---------------------------------------------------------------------------
# commands on the world
# ---------------------------------------------------------------------------

def small_world():
    return World(5, "small", "coalition", "normal", True,
                 players=[{"faction": "coalition", "ai": False},
                          {"faction": "raiders", "ai": False}])


def test_a_player_commands_only_their_own_units():
    w = small_world()
    allowed = mp.command_names(w)
    mine, theirs = w.units_of(0)[0], w.units_of(1)[0]
    x = mine.x + 3 * TILE
    assert mp.apply_command(w, [0, "cmd_move", [[mine.id, theirs.id], x, mine.y], {}], allowed)
    assert not mp.apply_command(w, [0, "cmd_move", [[theirs.id], x, mine.y], {}], allowed)
    assert not mp.apply_command(w, [0, "update", [[mine.id]], {}], allowed)
    assert not mp.apply_command(w, [0, "cmd_move", [[mine.id]], {"nonsense": 1}], allowed)
    assert not mp.apply_command(w, [7, "cmd_stop", [[mine.id]], {}], allowed)
    assert mine.moving and not theirs.moving


def test_the_proxy_sends_commands_instead_of_running_them():
    w = small_world()
    sent = []
    proxy = mp.WorldProxy(w, lambda name, args, kw: sent.append((name, args, kw)))
    u = w.units_of(0)[0]
    assert proxy.cmd_move([u.id], u.x + 64, u.y, queue=True) == 1
    assert sent == [("cmd_move", ([u.id], u.x + 64, u.y), {"queue": True})]
    assert not u.moving
    assert proxy.units_of(0) == w.units_of(0) and proxy.tick == w.tick


def test_snapshot_and_restore_give_the_same_world():
    w = small_world()
    for _ in range(40):
        w.update(1 / 30)
    w2, _ais = mp.restore(net._json_safe(mp.snapshot(w, [])))
    assert mp.world_hash(w) == mp.world_hash(w2)
    w2.units_of(0)[0].x += 30
    assert mp.world_hash(w) != mp.world_hash(w2)


# ---------------------------------------------------------------------------
# the whole thing: two game windows playing each other
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture()
def battle(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    apps = [App(["--no-sound", "--windowed"], settings=UserSettings(), sprites=bank,
                enable_sound=False) for _ in range(2)]
    for a in apps:
        a.force_mouse_focus = False
    host, cli = apps
    h = net.HostSession("T", "Hosty", port=0, discovery_port=PORT,
                        options={"map_size": "small", "seed": 5})
    host.push(mp.LobbyScene(host, h))
    cli.push(mp.LobbyScene(cli, net.ClientSession("127.0.0.1", h.port, "Guest")))

    def run(n):
        for _ in range(n):
            for a in apps:
                a.step(1 / 30)
    run(12)
    assert h.start()
    for _ in range(600):
        run(1)
        if all(isinstance(a.top, mp.NetGameScene) for a in apps):
            break
    yield host, cli, run
    for a in apps:
        g = a.game
        if g is not None:
            g.session.close()
    pygame.event.clear()


def test_main_menu_opens_the_game_browser(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    app = App(["--no-sound", "--windowed"], settings=UserSettings(), sprites=bank,
              enable_sound=False)
    labels = [w.label for w in app.top.ui.widgets]
    assert labels[:2] == ["NEW GAME", "MULTIPLAYER"]
    next(w for w in app.top.ui.widgets if w.label == "MULTIPLAYER").on_click()
    scene = app.top
    assert isinstance(scene, mp.MultiplayerScene)
    scene.name_input.value = "Tobi"
    scene.back()
    assert app.settings.player_name == "Tobi"


def test_two_computers_play_the_same_battle(battle):
    host, cli, run = battle
    gh, gc = host.top, cli.top
    assert (gh.pid, gc.pid) == (0, 1)
    assert [p.label for p in gc.sim.players] == ["Hosty", "Guest"]
    run(40)
    guest_units = gc.sim.units_of(1)
    u = guest_units[0]
    x0 = u.x
    gc.world.cmd_move([x.id for x in guest_units], u.x - 5 * TILE, u.y)   # goes over the wire
    gh.world.cmd_move([u.id], u.x + 9 * TILE, u.y)                       # not the host's unit
    assert not u.moving
    run(150)
    assert gh.sim.tick == gc.sim.tick > 150
    assert gh.sim.get(u.id).x < x0 - TILE and gc.sim.get(u.id).x == gh.sim.get(u.id).x
    assert mp.world_hash(gh.sim) == mp.world_hash(gc.sim)


def test_chat_box_markers_and_a_menu_that_does_not_pause(battle):
    host, cli, run = battle
    gh, gc = host.top, cli.top
    run(10)

    def key(k, ch=""):
        gc._handle_event(pygame.event.Event(pygame.KEYDOWN, key=k, unicode=ch, mod=0))
    key(pygame.K_RETURN)
    assert gc.chat_open and gc.chat_scope == "all"       # no human ally in this duel
    for ch in "hi":
        key(ord(ch), ch)
    key(pygame.K_TAB)
    assert gc.chat_scope == "team"
    key(pygame.K_TAB)
    key(pygame.K_RETURN)
    assert not gc.chat_open
    gh.ping_at(320.0, 480.0, "help")
    run(10)
    assert any("Guest: hi" in line[1] for line in gh.chat_log)
    assert gh.pings and gh.pings[0]["kind"] == "help" and not gc.pings    # markers: own team only
    host.draw()
    cli.draw()
    gh.open_pause_menu()
    assert isinstance(host.top, mp.NetPauseScene)
    t = gh.sim.tick
    run(20)
    assert gh.sim.tick >= t + 18


def test_a_drifted_simulation_is_repaired_and_a_leaver_becomes_an_ai(battle):
    host, cli, run = battle
    gh, gc = host.top, cli.top
    run(30)
    gc.sim.units_of(1)[0].x += 48          # the guest's copy goes wrong
    run(4 * net.HASH_EVERY * net.TURN_TICKS)
    assert gh.session.desyncs == 1 and gc.session.desyncs == 1
    run(30)
    assert gh.sim.tick == gc.sim.tick
    assert mp.world_hash(gh.sim) == mp.world_hash(gc.sim)
    assert gc.renderer.world is gc.sim
    cli.draw()
    cli.go_main_menu()
    run(30)
    guest = gh.sim.players[1]
    assert guest.is_ai and len(gh.ais) == 1
    assert any("Guest left the game" in line[1] for line in gh.chat_log)
    t = gh.sim.tick
    run(20)
    assert gh.sim.tick > t


def test_team_mates_in_a_network_game_are_allies(bank, tmp_path, monkeypatch):
    """Host and guest on one team against an AI: allied in the world, the
    chat box starts on "team" and a marker reaches the team mate."""
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    apps = [App(["--no-sound", "--windowed"], settings=UserSettings(), sprites=bank,
                enable_sound=False) for _ in range(2)]
    for a in apps:
        a.force_mouse_focus = False
    host, cli = apps
    h = net.HostSession("T", "Hosty", port=0, discovery_port=PORT,
                        options={"map_size": "medium", "seed": 9})
    host.push(mp.LobbyScene(host, h))
    cli.push(mp.LobbyScene(cli, net.ClientSession("127.0.0.1", h.port, "Guest")))

    def run(n):
        for _ in range(n):
            for a in apps:
                a.step(1 / 30)
    run(12)
    h.set_slot(2, "ai", "normal")
    h.set_slot_attr(0, team=0)
    h.set_slot_attr(1, team=0)
    h.set_slot_attr(2, team=1)
    run(5)
    assert h.start()
    for _ in range(600):
        run(1)
        if all(isinstance(a.top, mp.NetGameScene) for a in apps):
            break
    gh, gc = host.top, cli.top
    try:
        for g in (gh, gc):
            w = g.sim
            assert w.allied(0, 1) and w.hostile(0, 2) and w.hostile(1, 2)
        run(20)
        guest_hq = gh.sim.buildings_of(1)[0]
        assert gh.sim.is_visible_to(guest_hq, 0)              # shared vision
        gc._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="",
                                            mod=0))
        assert gc.chat_open and gc.chat_scope == "team"
        gc.chat_text = "push left"
        gc.send_chat()
        gc.ping_at(500.0, 600.0, "attention")
        run(10)
        assert any("[TEAM] Guest: push left" in line[1] for line in gh.chat_log)
        assert gh.pings and gc.pings
        assert mp.world_hash(gh.sim) == mp.world_hash(gc.sim)
    finally:
        gh.session.close()
        gc.session.close()
        pygame.event.clear()
