"""Integration test of the content update: the real App, both factions, real input.

Plays every new feature through posted pygame events (sidebar clicks, hotkeys,
right-clicks, F5 / F9) like a player would, and quick-saves + quick-loads in
the middle of each action to check that the state survives and the action
finishes after loading:

* com station built through the sidebar -> minimap on; power cut / station
  destroyed -> "No signal"; the build menu locks follow the prerequisites;
* cannon / flak tower each hit only their own layer;
* repair station: right-click with a damaged truck + helicopter selected;
* rocket truck: guided rockets vs a helicopter, salvo (F + left-click) vs a group;
* heavy helicopter: G -> transport, carry a cannon truck across a lake,
  G -> bomber, bomb run on the enemy HQ, reload at the heliport.

The enemy AI is switched off so that only the player's input drives the game.
"""
import math

import pygame
import pytest

from salvo_helpers import spawn_screamer
from wasteland import data, mapgen, preview
from wasteland.app import App, GameScene
from wasteland.settings import SIM_DT, TILE, UserSettings

#: per-unit fields compared before / after a quick save + load
FIELDS = ("x", "y", "z", "hp", "order", "heli_mode", "bombs", "reload", "rearm_state",
          "bomb_phase", "bomb_i", "carry_state", "salvo_cooldown", "salvo_left",
          "repair_state", "repair_id", "carried_id", "rearm_id", "dock_id")


def snapshot(w) -> dict:
    out = {"time": round(w.time, 4), "radar": w.has_radar(0)}
    for e in w.entities.values():
        if e.kind == "unit":
            for f in FIELDS:
                v = getattr(e, f)
                out[(e.id, f)] = round(v, 3) if isinstance(v, float) else v
            if e.carried is not None:
                out[(e.id, "cargo_hp")] = round(e.carried.hp, 3)
        else:
            out[(e.id, "hp")] = round(e.hp, 3)
            out[(e.id, "docked")] = e.docked_id
    for pid, p in enumerate(w.players):
        out[("oil", pid)] = round(p.oil, 3)
    return out


class Game:
    """A headless App driven like a player (see tests/test_integration.py)."""

    def __init__(self, faction: str, seed: int, bank):
        pygame.event.clear()
        self.app = App(["--quickstart", faction, "--seed", str(seed), "--map-size", "small",
                        "--no-sound", "--windowed"], settings=UserSettings(), sprites=bank)
        self.app.force_mouse_focus = False
        self.wait_game()
        self.world.players[0].oil = 60000

    # -- plumbing ----------------------------------------------------------
    @property
    def g(self) -> GameScene:
        return self.app.top

    @property
    def world(self):
        return self.app.top.world

    def wait_game(self, old_world=None) -> None:
        for _ in range(600):
            top = self.app.top
            if isinstance(top, GameScene) and top.world is not old_world:
                break
            self.app.step(0.0)
        assert isinstance(self.app.top, GameScene)
        for ai in self.g.ais:
            ai.update = lambda *a, **k: None      # a passive enemy

    def step(self, n: int = 1, dt: float = 1 / 60) -> None:
        for _ in range(n):
            self.app.step(dt)

    def ff(self, seconds: float) -> None:
        """Fast-forward the simulation, running the HUD / input / frames as well."""
        g = self.g
        for i in range(max(1, int(round(seconds / SIM_DT)))):
            g.sim_tick()
            if i % 6 == 5:
                g.process_world_events()
                g.hud.update(0.2)
                g.input.update(0.2)
                g.effects.update(0.2)
                self.app.step(0.0)
        g.process_world_events()

    def until(self, cond, seconds: float, chunk: float = 0.25) -> bool:
        for _ in range(int(seconds / chunk)):
            if cond():
                return True
            self.ff(chunk)
        return cond()

    def post(self, t, **kw) -> None:
        pygame.event.post(pygame.event.Event(t, **kw))

    def move(self, pos) -> None:
        self.post(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))
        self.step()

    def click(self, pos, button: int = 1) -> None:
        pos = (int(pos[0]), int(pos[1]))
        self.move(pos)
        self.post(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)
        self.step()
        self.post(pygame.MOUSEBUTTONUP, pos=pos, button=button)
        self.step(2)

    def drag(self, a, b) -> None:
        self.move(a)
        self.post(pygame.MOUSEBUTTONDOWN, pos=a, button=1)
        self.step()
        for i in range(1, 5):
            self.move((a[0] + (b[0] - a[0]) * i // 4, a[1] + (b[1] - a[1]) * i // 4))
        self.post(pygame.MOUSEBUTTONUP, pos=b, button=1)
        self.step(2)

    def key(self, k, dt: float = 1 / 60) -> None:
        self.post(pygame.KEYDOWN, key=k, mod=0, unicode="", scancode=0)
        self.step(1, dt)
        self.post(pygame.KEYUP, key=k, mod=0, unicode="", scancode=0)
        self.step(1, dt)

    # -- game helpers --------------------------------------------------------
    def own(self, role: str, pid: int = 0) -> list:
        return [e for e in self.world.entities.values()
                if e.owner == pid and e.role == role and e.alive]

    def screen(self, x: float, y: float, z: float = 0.0):
        return self.g.camera.world_to_screen(x, y, z)

    def look(self, x: float, y: float) -> None:
        self.g.camera.center_on(x, y)
        self.step()

    def select(self, *ents) -> None:
        """Click one entity, or box-select several, with the mouse."""
        cx = sum(e.x for e in ents) / len(ents)
        cy = sum(e.y for e in ents) / len(ents)
        self.look(cx, cy)
        pts = [self.screen(e.x, e.y, getattr(e, "z", 0.0)) for e in ents]
        if len(ents) == 1:
            self.click(pts[0])
        else:
            self.drag((min(x for x, _ in pts) - 22, min(y for _, y in pts) - 22),
                      (max(x for x, _ in pts) + 22, max(y for _, y in pts) + 22))
        assert self.g.input.selection == {e.id for e in ents}

    def right_click(self, x: float, y: float, z: float = 0.0) -> None:
        self.look(x, y)
        self.click(self.screen(x, y, z), button=3)

    def menu_button(self, role: str):
        hud = self.g.hud
        hud._refresh_buttons()
        return next(b for b in hud.buttons if b.role == role)

    def ability(self, role: str):
        hud = self.g.hud
        hud._refresh_buttons()
        hud.update(0.0)
        return next((b for b in hud.ability_buttons if b.role == role), None)

    def spot(self, role: str, near) -> tuple:
        w = self.world
        fw, fh = data.building_def(w.players[0].faction, role).footprint
        cx, cy = near
        for r in range(0, 30):
            for ty in range(cy - r, cy + r + 1):
                for tx in range(cx - r, cx + r + 1):
                    if max(abs(tx - cx), abs(ty - cy)) != r or not w.can_place(0, role, tx, ty):
                        continue
                    if all(w.ground_passable(x, y) for x in range(tx - 1, tx + fw + 1)
                           for y in range(ty - 1, ty + fh + 1) if w.map.in_bounds(x, y)):
                        return tx, ty
        raise AssertionError(f"no spot for {role}")

    def place(self, role: str, near):
        """A finished building, spawned directly (setup only)."""
        return self.world.spawn_building(0, role, *self.spot(role, near))

    def build(self, dozer, role: str, near):
        """Build through the sidebar and a placement click; wait for completion."""
        tx, ty = self.spot(role, near)
        fw, fh = data.building_def(self.world.players[0].faction, role).footprint
        wx, wy = (tx + fw / 2) * TILE, (ty + fh / 2) * TILE
        self.select(dozer)
        self.look(wx, wy)
        b = self.menu_button(role)
        assert b.enabled, (role, b.reason)
        self.click(b.rect.center)
        assert self.g.input.placement_role == role
        self.click(self.screen(wx, wy))
        site = next(e for e in self.world.buildings_of(0) if e.role == role
                    and (e.tx, e.ty) == (tx, ty))
        assert self.until(lambda: site.complete, 60, chunk=1.0), role
        return site

    def quick_save_load(self) -> None:
        """F5 + F9 with the game frozen; the loaded state must match exactly."""
        w0 = self.world
        before = snapshot(w0)
        self.key(pygame.K_F5, dt=0.0)
        self.key(pygame.K_F9, dt=0.0)
        self.wait_game(old_world=w0)
        after = snapshot(self.world)
        diff = {k: (before.get(k), after.get(k)) for k in set(before) | set(after)
                if before.get(k) != after.get(k)}
        assert not diff, diff

    def inward(self, e) -> tuple:
        """Unit vector from ``e`` toward the map centre (open ground, not the edge)."""
        m = self.world.map
        dx, dy = m.width * TILE / 2 - e.x, m.height * TILE / 2 - e.y
        d = math.hypot(dx, dy) or 1.0
        return dx / d, dy / d

    def lake_crossing(self, hq):
        """(land tile, land tile) on both sides of >= 3 water tiles, nearest the HQ."""
        w, m = self.world, self.world.map
        best = None
        for ty in range(3, m.height - 3):
            for tx in range(3, m.width - 3):
                if not w.ground_passable(tx, ty):
                    continue
                for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    x, y, n = tx + dx, ty + dy, 0
                    while m.in_bounds(x, y) and m.tile(x, y) == mapgen.WATER:
                        x, y, n = x + dx, y + dy, n + 1
                    fx, fy = x + dx, y + dy
                    if (n >= 3 and 3 <= fx < m.width - 3 and 3 <= fy < m.height - 3
                            and w.ground_passable(x, y) and w.ground_passable(fx, fy)):
                        d = math.hypot(tx - hq.x / TILE, ty - hq.y / TILE)
                        if best is None or d < best[0]:
                            best = (d, (tx, ty), (fx, fy))
        assert best is not None, "no lake on this map"
        return best[1], best[2]


@pytest.fixture(scope="module")
def bank():
    pygame.init()
    pygame.display.set_mode((1280, 720))
    from wasteland.sprites import SpriteBank
    b = SpriteBank()
    b._app_warm = True
    return b


@pytest.fixture(params=[("coalition", 11), ("raiders", 4)], ids=["coalition", "raiders"])
def game(request, bank, tmp_path, monkeypatch):
    monkeypatch.setenv("WASTELAND_HOME", str(tmp_path))
    # generator 7: the units are put at fixed distances from the base, straight towards the
    # centre, which only these maps keep open (generator 8, seed 4: a ridge right there).
    # tests/test_v108_ui_rich.py starts games on the newest generator
    monkeypatch.setattr(preview, "GENERATOR_VERSION", 7)
    gm = Game(*request.param, bank)
    assert gm.world.map.generator == 7
    yield gm
    pygame.event.clear()


def test_new_content_through_the_real_app(game):
    gm = game
    w = gm.world
    hq = gm.own("main_building")[0]
    dozer = gm.own("bulldozer")[0]
    hx, hy = int(hq.x // TILE), int(hq.y // TILE)

    # ---- com station: build menu locks, radar on / off ------------------------
    gm.select(dozer)
    for role in ("com_station", "repair_station", "cannon_tower", "flak_tower"):
        assert not gm.menu_button(role).enabled
    plants = [gm.place("power_plant", (hx + 4, hy)), gm.place("power_plant", (hx + 4, hy + 3))]
    gm.place("barracks", (hx, hy + 4))
    gm.ff(0.2)
    gm.select(dozer)
    assert gm.menu_button("com_station").enabled
    assert not gm.menu_button("cannon_tower").enabled          # needs the vehicle factory
    assert not gm.menu_button("flak_tower").enabled            # needs the com station
    assert not gm.g.hud.radar_online()
    cs = gm.build(dozer, "com_station", (hx - 4, hy))
    gm.ff(0.5)
    assert w.has_radar(0) and gm.g.hud.radar_online()
    gm.select(dozer)
    assert gm.menu_button("flak_tower").enabled
    for p in plants:
        w.kill(p)
    gm.place("refinery", (hx - 4, hy + 6))     # barracks need no energy since update 3
    gm.ff(0.5)
    assert not gm.g.hud.radar_online()                         # no power -> no signal
    gm.app.draw()
    plants = [gm.place("power_plant", (hx + 4, hy)), gm.place("power_plant", (hx + 4, hy + 3)),
              gm.place("power_plant", (hx + 7, hy))]
    gm.ff(0.5)
    assert gm.g.hud.radar_online()
    gm.place("vehicle_factory", (hx - 1, hy + 8))
    gm.ff(0.2)
    gm.select(dozer)
    assert gm.menu_button("cannon_tower").enabled and gm.menu_button("repair_station").enabled
    w.kill(cs)
    gm.ff(0.5)
    assert not gm.g.hud.radar_online()
    gm.select(dozer)
    assert not gm.menu_button("flak_tower").enabled            # lost with the station
    gm.select(gm.own("vehicle_factory")[0])
    assert not gm.menu_button("rocket_truck").enabled          # needs the com station too
    cs = gm.place("com_station", (hx - 4, hy))
    gm.ff(0.5)
    assert gm.g.hud.radar_online()

    # ---- towers: each hits only its own layer ----------------------------------
    ct = gm.place("cannon_tower", (hx + 8, hy + 6))
    ft = gm.place("flak_tower", (hx + 8, hy + 8))
    ux, uy = gm.inward(ct)
    truck = w.spawn_unit(1, "cannon_truck", ct.x + 6 * TILE * ux, ct.y + 6 * TILE * uy)
    heli = w.spawn_unit(1, "light_heli", ft.x + 6 * TILE * ux, ft.y + 6 * TILE * uy)
    t0, h0 = truck.hp, heli.hp
    assert gm.until(lambda: truck.hp < t0 and heli.hp < h0, 8)
    for e in (truck, heli):
        if e.alive:
            w.kill(e)

    # ---- repair station: right-click with a damaged truck + helicopter ---------
    rs = gm.place("repair_station", (hx - 6, hy + 5))
    truck = w.spawn_unit(0, "cannon_truck", hq.x + 3 * TILE * ux, hq.y + 3 * TILE * uy)
    heli = w.spawn_unit(0, "light_heli", hq.x + 4 * TILE * ux, hq.y + 4 * TILE * uy)
    gm.ff(1.0)
    truck.hp, heli.hp = truck.max_hp * 0.3, heli.max_hp * 0.4
    home = {u.id: (u.x, u.y) for u in (truck, heli)}
    gm.select(truck, heli)
    gm.look(rs.x, rs.y)
    assert gm.g.input.cursor_kind(gm.screen(rs.x, rs.y)) == "repair"
    gm.click(gm.screen(rs.x, rs.y), button=3)
    assert truck.order == heli.order == "repair"
    oil0 = w.players[0].oil
    assert gm.until(lambda: "repairing" in (truck.repair_state, heli.repair_state), 30)
    gm.ff(1.0)
    gm.quick_save_load()                                       # mid-repair
    w = gm.world
    truck, heli = w.get(truck.id), w.get(heli.id)
    assert gm.until(lambda: truck.hp >= truck.max_hp and heli.hp >= heli.max_hp
                    and truck.order != "repair" and heli.order != "repair", 60)
    assert w.players[0].oil < oil0
    gm.ff(8)
    for u in (truck, heli):
        assert math.hypot(u.x - home[u.id][0], u.y - home[u.id][1]) < 2.5 * TILE

    # ---- rocket truck: locked without the com station, rockets, salvo ----------
    vf = gm.own("vehicle_factory")[0]
    gm.select(vf)
    assert gm.menu_button("rocket_truck").enabled
    ux, uy = gm.inward(hq)
    rts = [spawn_screamer(w, 0, hq.x + (7 + i) * TILE * ux, hq.y + 7 * TILE * uy)
           for i in range(2)]
    gm.ff(1.0)
    target = w.spawn_unit(1, "light_heli", rts[0].x + 6 * TILE * ux, rts[0].y + 6 * TILE * uy)
    h0 = target.hp
    assert gm.until(lambda: target.hp < h0, 8)                 # guided rockets hit air
    if target.alive:
        w.kill(target)
    gx, gy = rts[0].x + 13 * TILE * ux, rts[0].y + 13 * TILE * uy
    group = [w.spawn_unit(1, "soldier", gx + (i % 3 - 1) * 20, gy + (i // 3) * 20)
             for i in range(6)] + [w.spawn_unit(1, "cannon_truck", gx, gy - TILE)]
    hp0 = sum(e.hp for e in group)
    gm.select(*rts)
    assert gm.ability("salvo").enabled
    gm.key(pygame.K_f)
    assert gm.g.input.target_mode == "salvo"
    gm.look((gx + rts[0].x) / 2, (gy + rts[0].y) / 2)
    gm.click(gm.screen(gx, gy))
    assert all(t.order == "salvo" for t in rts)
    assert gm.until(lambda: any(0 < t.salvo_left < 8 for t in rts), 20, chunk=0.1)
    gm.quick_save_load()                                       # mid-salvo
    w = gm.world
    rts = [w.get(t.id) for t in rts]
    assert gm.until(lambda: all(t.order != "salvo" for t in rts), 20)
    gm.ff(3)
    alive = [w.get(e.id) for e in group if w.get(e.id) is not None]
    assert sum(e.hp for e in alive) < hp0 * 0.7
    assert all(t.salvo_cooldown > 15 for t in rts)
    gm.select(rts[0])
    assert gm.ability("salvo").status.startswith("RELOAD")
    for e in alive:
        w.kill(e)

    # ---- heavy helicopter: transport a cannon truck across a lake ---------------
    gm.place("heliport", (hx + 2, hy - 5))
    (ax, ay), (bx, by) = gm.lake_crossing(hq)
    cargo = w.spawn_unit(0, "cannon_truck", (ax + 0.5) * TILE, (ay + 0.5) * TILE)
    hh = w.spawn_unit(0, "heavy_heli", cargo.x + 3 * TILE * ux, cargo.y + 3 * TILE * uy)
    gm.ff(1.0)
    gm.select(hh)
    assert w.cmd_land([hh.id]) == 1         # modes are switched on a heliport (10.1)
    assert gm.until(lambda: hh.landed, 40)
    gm.key(pygame.K_g)
    assert hh.heli_mode == "transport"
    gm.look(cargo.x, cargo.y)
    assert gm.g.input.cursor_kind(gm.screen(cargo.x, cargo.y)) == "pickup"
    gm.click(gm.screen(cargo.x, cargo.y), button=3)
    assert hh.order == "pickup"
    assert gm.until(lambda: hh.carried is not None, 40)
    assert cargo.id not in w.entities and w.carrier_of(cargo.id) is hh
    dest = ((bx + 0.5) * TILE, (by + 0.5) * TILE)
    gm.right_click(*dest)
    assert hh.order == "move" and hh.carried is not None      # a plain move
    assert gm.until(lambda: hh.order != "move", 40)            # arrives still loaded
    assert hh.carried is not None
    gm.key(pygame.K_u)                                         # UNLOAD where it is
    assert hh.order == "unload"
    gm.ff(0.3)
    gm.quick_save_load()                                       # carrying, mid-flight
    w = gm.world
    hh = w.get(hh.id)
    assert hh.carried is not None and hh.carried.id == cargo.id
    assert gm.until(lambda: hh.carried is None and hh.order != "unload", 40)
    cargo = w.get(cargo.id)
    assert cargo is not None and cargo.alive and cargo.carried_by is None
    assert math.hypot(cargo.x - dest[0], cargo.y - dest[1]) < 3 * TILE
    assert w.ground_passable(int(cargo.x // TILE), int(cargo.y // TILE))

    # ---- heavy helicopter: bomber, a run on the enemy HQ, reload at the heliport -
    gm.select(hh)
    assert w.cmd_land([hh.id]) == 1
    assert gm.until(lambda: hh.landed, 40)
    gm.key(pygame.K_g)
    assert hh.heli_mode == "bomber"
    assert gm.until(lambda: hh.bombs == hh.bombs_max, 20)   # loaded on the pad
    ehq = gm.own("main_building", pid=1)[0]
    # the HQ is hidden in the fog: a right-click there is a plain move since
    # update 3 (10.1); the ATTACK command bombs the spot
    assert w.attack_action([hh.id], ehq.x, ehq.y) == "bomb"
    assert w.cmd_attack_at([hh.id], ehq.x, ehq.y) == "bomb"
    assert hh.order == "bomb"
    e0 = ehq.hp
    assert gm.until(lambda: hh.bomb_phase == "run" and hh.bomb_i >= 2, 60, chunk=0.1)
    gm.quick_save_load()                                       # bombs falling, run half done
    w = gm.world
    hh, ehq = w.get(hh.id), w.get(ehq.id)
    assert gm.until(lambda: hh.order == "rearm", 20)
    gm.ff(1.5)                                                 # the last bombs land
    assert ehq.hp < e0 - 300                                   # a whole stick hit the HQ
    assert hh.bombs == 0 and w.cmd_bomb([hh.id], ehq.x, ehq.y, ehq.id) == 0   # empty
    assert gm.until(lambda: hh.rearm_state == "reloading" and hh.reload > 0.3, 60)
    gm.quick_save_load()                                       # reloading on the pad
    w = gm.world
    hh = w.get(hh.id)
    assert hh.rearm_state == "reloading"
    assert gm.until(lambda: hh.bombs == hh.bombs_max and hh.order != "rearm", 30)
    gm.app.draw()
