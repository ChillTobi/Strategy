"""Front end and AI of the Patrol Jeep / MedVehicle (docs/ARCHITECTURE.md section 15).

* The Patrol Jeep model (both team colours; riders and MedVehicle extras),
  the sprite variant the view picks, the passenger badge.
* The Factory menu per faction (Coalition: Patrol Jeep, no buggy; Raiders
  unchanged) and the start units.
* Boarding by right-click both ways (cursor + BOARD / LOAD plate), the
  UNLOAD button and its U hotkey, a ground right-click that just drives.
* Sidebar: "Passengers n/2" with the seats, the MedVehicle lines, the
  display name; notifications, heal effects and sounds.
* AI: Coalition builds / scouts with Patrol Jeeps, crews one MedVehicle.

The real App is driven headlessly with posted pygame events.
"""
import pygame
import pytest

from test_content_ui import (app, bank, click, fast_forward, hq_tile, key, look_at,  # noqa: F401
                             motion, own, place, screen_of)
from test_v6_sound import mixer, sbank  # noqa: F401
from wasteland import data, models
from wasteland.ai import ARMY_ROLES, SCOUT_ROLES, AIController
from wasteland.app import App, GameScene
from wasteland.settings import SIM_DT, TILE, UserSettings
from wasteland.world import World


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def select(app, ents):
    g = app.top
    g.input.select_ids([e.id for e in ents])
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    app.step(1 / 60)


def abil(g, role):
    g.hud._refresh_buttons()
    g.hud.update(0.0)
    return next((b for b in g.hud.ability_buttons if b.role == role), None)


def info(g, e):
    return [t for t, _ in g.hud._ability_lines(e) if isinstance(t, str)
            and t not in ("bar", "seats")]


def notes(g):
    return g.hud.notifications.texts()


def jeep_scene(app, kinds=("soldier", "soldier")):
    """The start Patrol Jeep parked south of the HQ with infantry beside it."""
    g = app.top
    w = g.world
    jeep = own(w, "patrol_jeep")[0]
    hx, hy = hq_tile(w)
    jeep.x, jeep.y = (hx + 0.5) * TILE, (hy + 5.5) * TILE
    w.cmd_stop([jeep.id])
    troops = [w.spawn_unit(0, k, jeep.x - 3 * TILE + i * 16, jeep.y + 2 * TILE)
              for i, k in enumerate(kinds)]
    look_at(app, jeep)
    fast_forward(app, 0.2)
    return jeep, troops


def run_until(app, cond, seconds):
    for _ in range(int(seconds / 0.1)):
        if cond():
            return True
        fast_forward(app, 0.1)
    return cond()


def board_now(app, jeep, troops):
    w = app.top.world
    assert w.cmd_board([t.id for t in troops], jeep.id) == len(troops)
    assert run_until(app, lambda: len(jeep.passengers) == len(troops), 15)


# ---------------------------------------------------------------------------
# model and sprites
# ---------------------------------------------------------------------------

def test_patrol_jeep_model_differs_from_buggy_and_flak_jeep(bank):
    for f in data.FACTION_IDS:
        um = models.unit_model(f, "patrol_jeep")
        assert um.turret is not None and set(um.extras) >= {"riders1", "riders2", "medic"}
        # the roof MG sits on the roll bar's pintle, well above the bonnet
        assert um.turret.bounds()[5] > 13.0 and um.muzzle[1] > 12.0
    jeep = bank.unit_body("coalition", "patrol_jeep", 0.6)[0]
    buggy = bank.unit_body("coalition", "buggy", 0.6)[0]
    flak = bank.unit_body("coalition", "aa_jeep", 0.6)[0]
    medic = bank.unit_body("coalition", "patrol_jeep", 0.6, 0, "+medic+riders2")[0]
    raid = bank.unit_body("raiders", "patrol_jeep", 0.6)[0]

    def px(s):
        return pygame.image.tobytes(s, "RGBA"), s.get_size()

    assert len({px(s) for s in (jeep, buggy, flak, medic, raid)}) == 5

    # the MedVehicle look adds a lot of white
    def whites(s):
        w, h = s.get_size()
        return sum(1 for x in range(w) for y in range(h)
                   if min(s.get_at((x, y))[:3]) > 200 and s.get_at((x, y))[3] > 0)

    assert whites(medic) > whites(jeep) + 25
    # team colours: the roll bar / mark take the faction colour
    assert pygame.image.tobytes(jeep, "RGBA") != pygame.image.tobytes(
        bank.unit_body("raiders", "patrol_jeep", 0.6)[0], "RGBA")


def test_view_variant_badge_and_medvehicle_overlay(app):
    g = app.top
    w = g.world
    r = g.renderer
    jeep, troops = jeep_scene(app, ("medic", "medic"))
    assert r._body_variant(jeep) == ""
    board_now(app, jeep, troops)
    assert r._body_variant(jeep) == "+riders2"
    assert not jeep.med_active                           # no Advanced Medic Training yet
    w.complete_research(0, "medic_training")
    fast_forward(app, 0.2)
    assert jeep.med_active and jeep.display_name == "MedVehicle"
    assert r._body_variant(jeep) == "+riders2+medic"
    # wounded soldiers around it get the heal links and crosses
    hurt = [w.spawn_unit(0, "soldier", jeep.x + dx, jeep.y + 30) for dx in (-30, 0, 30)]
    for s in hurt:
        s.hp = s.max_hp * 0.3
    fast_forward(app, 0.5)
    assert set(w.med_heal_targets(0)) == {s.id for s in hurt}
    calls = []
    orig = r._dashed
    r._dashed = lambda *a, **k: (calls.append(a), orig(*a, **k))
    app.draw()
    r._dashed = orig
    assert len(calls) >= 3                               # a link to every patient
    # med_heal makes rising green crosses on the patients
    fx = g.effects
    n0 = sum(1 for p in fx.particles if p.kind == "cross")
    fx.handle({"type": "med_heal", "pid": 0, "id": jeep.id, "x": jeep.x, "y": jeep.y,
               "targets": [s.id for s in hurt], "count": 3})
    assert sum(1 for p in fx.particles if p.kind == "cross") == n0 + 3
    fx.update(0.3)
    app.draw()
    # the passenger badge is drawn on the own jeep
    badges = []
    orig_b = r._passenger_badge
    r._passenger_badge = lambda surf, cx, cy, n: badges.append(n)
    app.draw()
    r._passenger_badge = orig_b
    assert 2 in badges


# ---------------------------------------------------------------------------
# factory menu and start units per faction
# ---------------------------------------------------------------------------

def test_coalition_factory_offers_the_patrol_jeep_not_the_buggy(app):
    g = app.top
    w = g.world
    assert own(w, "bulldozer") and own(w, "patrol_jeep") and not own(w, "buggy")
    hx, hy = hq_tile(w)
    place(w, "barracks", (hx + 5, hy))
    vf = place(w, "vehicle_factory", (hx - 6, hy))
    select(app, [vf])
    roles = [b.role for b in g.hud.buttons if b.kind == "train"]
    assert "patrol_jeep" in roles and "buggy" not in roles
    jb = next(b for b in g.hud.buttons if b.role == "patrol_jeep")
    assert jb.enabled, jb.reason
    assert w.can_produce(0, "buggy") == (False, "Not available to the Iron Coalition")
    app.draw()
    # the tooltip of the button describes the jeep and the MedVehicle
    assert "MedVehicle" in data.unit_def("coalition", "patrol_jeep").description


def test_raiders_keep_the_dune_buggy(bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    pygame.event.clear()
    a = App(["--quickstart", "raiders", "--seed", "4", "--map-size", "small", "--no-sound",
             "--windowed"], settings=UserSettings(), sprites=bank)
    a.force_mouse_focus = False
    for _ in range(400):
        if isinstance(a.top, GameScene):
            break
        a.step(1 / 30)
    g = a.top
    w = g.world
    assert own(w, "bulldozer") and own(w, "buggy") and not own(w, "patrol_jeep")
    assert own(w, "buggy")[0].defn.name == "Dune Buggy"
    hx, hy = hq_tile(w)
    place(w, "barracks", (hx + 5, hy))
    vf = place(w, "vehicle_factory", (hx - 6, hy))
    select(a, [vf])
    roles = [b.role for b in g.hud.buttons if b.kind == "train"]
    assert roles == list(data.building_def("raiders", "vehicle_factory").produces)
    assert "buggy" in roles and "patrol_jeep" not in roles
    assert w.can_produce(0, "patrol_jeep") == (False, "Not available to the Rust Raiders")
    # the Raiders' buggy has no UNLOAD button
    select(a, own(w, "buggy"))
    assert abil(g, "unload") is None
    a.draw()
    pygame.event.clear()


# ---------------------------------------------------------------------------
# boarding, unloading
# ---------------------------------------------------------------------------

def test_infantry_board_by_right_click_and_unload_with_u(app):
    g = app.top
    w = g.world
    jeep, troops = jeep_scene(app, ("soldier", "rocket_soldier", "soldier"))
    select(app, troops)
    jp = screen_of(g, jeep)
    motion(app, jp)
    assert g.input._command_kind(jeep, jeep.x, jeep.y) == "pickup"   # board cursor
    plates = []
    orig = g.input._plate
    g.input._plate = lambda surf, pos, lines, below=18: plates.append([t for t, *_ in lines])
    app.draw()
    g.input._plate = orig
    assert any(p[0] == "BOARD" and "2 seats free" in p[1] for p in plates), plates
    click(app, jp, button=3)
    assert run_until(app, lambda: len(jeep.passengers) == 2, 15)
    fast_forward(app, 1.0)
    assert len(jeep.passengers) == 2                     # only two seats
    inside = {p.id for p in jeep.passengers}
    assert all(w.get(i) is None for i in inside)         # off the map while inside
    # the jeep's sidebar: passengers, seats, UNLOAD
    select(app, [jeep])
    lines = info(g, jeep)
    assert "Passengers 2/2" in lines
    seats = [c for t, c in g.hud._ability_lines(jeep) if t == "seats"]
    assert seats and len(seats[0][1]) == 2 and seats[0][2] == 2
    b = abil(g, "unload")
    assert b is not None and b.enabled and b.status == "2 TROOPS"
    app.draw()
    # a right-click on the ground drives there, the passengers stay inside
    gx, gy = jeep.x + 4 * TILE, jeep.y
    assert w.smart_action([jeep.id], gx, gy) == "move"
    click(app, g.camera.world_to_screen(gx, gy), button=3)
    fast_forward(app, 0.5)
    assert jeep.order == "move" and len(jeep.passengers) == 2
    # U lets them out around the jeep
    key(app, pygame.K_u)
    fast_forward(app, 0.2)
    assert not jeep.passengers
    out = [w.get(i) for i in inside]
    assert all(u is not None and abs(u.x - jeep.x) < 3 * TILE for u in out)
    assert any("disembarked" in n for n in notes(g))
    assert not abil(g, "unload").enabled
    app.draw()


def test_jeep_right_click_on_own_infantry_loads_it(app):
    g = app.top
    w = g.world
    jeep, troops = jeep_scene(app, ("engineer",))
    eng = troops[0]
    select(app, [jeep])
    motion(app, screen_of(g, eng))
    assert g.input._command_kind(eng, eng.x, eng.y) == "pickup"
    plates = []
    orig = g.input._plate
    g.input._plate = lambda surf, pos, lines, below=18: plates.append([t for t, *_ in lines])
    app.draw()
    g.input._plate = orig
    assert any(p[0] == "LOAD" for p in plates), plates
    click(app, screen_of(g, eng), button=3)
    fast_forward(app, 0.1)
    assert jeep.order == "pickup"
    assert any(t.startswith("Waiting for passengers") for t in info(g, jeep))
    assert run_until(app, lambda: [p.id for p in jeep.passengers] == [eng.id], 15)
    # selling at the repair station is refused while it carries someone
    assert w.ability_state(jeep.id)["sell"]["reason"] == "Unload the passengers first"


def test_board_plate_leaves_out_engineers_that_repair_the_damaged_jeep(app):
    g = app.top
    w = g.world
    jeep, troops = jeep_scene(app, ("engineer", "engineer", "soldier"))
    jeep.hp = 100
    select(app, troops)
    motion(app, screen_of(g, jeep))
    plates = []
    orig = g.input._plate
    g.input._plate = lambda surf, pos, lines, below=18: plates.append([t for t, *_ in lines])
    app.draw()
    g.input._plate = orig
    board = [p for p in plates if p[0] == "BOARD"]
    assert board and board[0][1].startswith("1 of 1 infantry"), plates
    assert "2 engineers repair it first" in board[0]
    click(app, screen_of(g, jeep), button=3)
    fast_forward(app, 0.1)
    assert sorted(u.order for u in troops) == ["board", "field_repair", "field_repair"]


# ---------------------------------------------------------------------------
# MedVehicle in the sidebar, messages, sound
# ---------------------------------------------------------------------------

def test_medvehicle_sidebar_lines_and_notifications(app):
    g = app.top
    w = g.world
    jeep, medics = jeep_scene(app, ("medic", "medic"))
    select(app, [jeep])
    assert not any("MedVehicle" in t for t in info(g, jeep))     # no medic on board
    w.cmd_board([medics[0].id], jeep.id)
    assert run_until(app, lambda: len(jeep.passengers) == 1, 15)
    assert "MedVehicle: needs 2 medics on board (1/2)" in info(g, jeep)
    w.cmd_board([medics[1].id], jeep.id)
    assert run_until(app, lambda: len(jeep.passengers) == 2, 15)
    assert "MedVehicle: needs Advanced Medic Training" in info(g, jeep)
    app.draw()
    w.complete_research(0, "medic_training")
    fast_forward(app, 0.3)
    app.step(1 / 60)
    assert jeep.med_active
    assert "MedVehicle ready" in notes(g)
    lines = info(g, jeep)
    assert any(t.startswith("MedVehicle - heals up to 5") for t in lines), lines
    hurt = [w.spawn_unit(0, "soldier", jeep.x - 40 + i * 14, jeep.y + 40) for i in range(6)]
    for s in hurt:
        s.hp = 10.0
    fast_forward(app, 0.5)
    assert any(t.startswith("MedVehicle: healing 5/5") for t in info(g, jeep))
    # the header shows the display name
    names = []
    import wasteland.hud as hud_mod
    orig = hud_mod.blit_text

    def spy(surf, s, *a, **k):
        names.append(s)
        return orig(surf, s, *a, **k)

    hud_mod.blit_text = spy
    try:
        app.draw()
    finally:
        hud_mod.blit_text = orig
    assert "MedVehicle" in names
    # a medic gets out: a normal jeep again
    key(app, pygame.K_u)
    fast_forward(app, 0.2)
    assert not jeep.med_active and jeep.display_name == "Patrol Jeep"


def test_new_events_are_voiced(mixer):
    sm, clock, _ = mixer
    clock.t += 1.0
    sm.handle({"type": "med_vehicle", "pid": 0, "id": 3, "x": 800, "y": 450,
               "active": True, "reason": ""})
    clock.t += 1.0
    sm.handle({"type": "med_heal", "pid": 0, "id": 3, "x": 800, "y": 450, "targets": [4],
               "count": 1})
    clock.t += 1.0
    sm.handle({"type": "unload", "pid": 0, "id": 3, "x": 800, "y": 450, "infantry": True,
               "bailout": True, "ground": True, "count": 2, "ids": [4, 5]})
    names = [r[3] for r in sm.trace if r[0] == "start"]
    assert "repaired" in names and "heal" in names and "clunk" in names


# ---------------------------------------------------------------------------
# AI
# ---------------------------------------------------------------------------

def test_coalition_ai_uses_patrol_jeeps_and_crews_a_medvehicle():
    assert "patrol_jeep" in ARMY_ROLES and "patrol_jeep" in SCOUT_ROLES
    w = World(5, "small", human_faction="raiders", difficulty="normal", fog_of_war=False)
    pid = 1
    assert w.players[pid].faction == "coalition"
    ai = AIController(w, pid, "normal")
    jeep = next(u for u in w.units_of(pid) if u.role == "patrol_jeep")
    # every army weight table knows the jeep
    for prof in ("easy", "normal", "hard"):
        from wasteland.ai import PROFILES
        assert PROFILES[prof]["weights"]["patrol_jeep"] > 0
    sx, sy = ai.staging if ai.staging else (jeep.x, jeep.y)
    ai.staging = (sx, sy)
    medics = [w.spawn_unit(pid, "medic", jeep.x + 20 + i * 14, jeep.y + 30) for i in range(2)]
    home = [jeep] + medics
    # nothing happens without the upgrade
    assert ai._manage_med_vehicle(list(home), False) == home
    assert all(m.order != "board" for m in medics)
    w.complete_research(pid, "medic_training")
    assert ai._med_crew_wanted() == 2
    ai.med_t = 0.0
    rest = ai._manage_med_vehicle(list(home), False)
    assert rest == []
    assert all(m.order == "board" and m.board_id == jeep.id for m in medics)
    for _ in range(int(15 / SIM_DT)):
        w.update(SIM_DT)
        if jeep.med_active:
            break
    assert jeep.med_active and len(jeep.passengers) == 2
    assert ai._med_crew_wanted() == 0
    ai.med_t = 0.0
    other = w.spawn_unit(pid, "patrol_jeep", jeep.x + 60, jeep.y)
    m3 = w.spawn_unit(pid, "medic", other.x, other.y + 30)
    assert ai._manage_med_vehicle([other, m3], False) == [other, m3]   # one is enough
    # a jeep with passengers is never picked as the scout
    ai.scout_id = None
    ai.known_buildings = {}
    ai._manage_scout([jeep])
    assert ai.scout_id is None
    # the saved timer round-trips
    ai.med_t = 123.0
    assert AIController.from_dict(w, ai.to_dict()).med_t == 123.0
