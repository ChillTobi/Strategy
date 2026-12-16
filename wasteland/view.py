"""WorldRenderer: draws the battlefield (terrain, entities, effects, overlays).

Draw order (all clipped to ``camera.view_rect``)::

    terrain -> decals -> ruins -> building + ground-unit shadows
    -> buildings and ground units (y-sorted together; construction progress;
       buildings with a drivable pad sort by their back row, so units parked
       on the pad are drawn on top of it)
    -> projectiles (shells, rockets, falling bombs)
    -> air-unit shadows -> air units (+ animated rotors, a carried vehicle
       hanging on its cable below a transport helicopter)
    -> repair arcs between a repair station's rigs and the unit on its pad
    -> effects -> fog of war
    -> overlays: selection markers, health bars, harvester cargo pips,
       rally point of a selected producer, placement ghost, drag rectangle

The renderer never mutates the world. It is written against the documented
entity attributes with duck typing (see ARCHITECTURE.md, section 5), so it
works with any object exposing those attributes.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, Optional, Tuple

import pygame

from . import data
from .settings import HEIGHT_SCALE, LIGHT_DIR, TILE

K = HEIGHT_SCALE
# ground offset of a shadow cast from height z (light from the north-west)
_SHADOW_DX = -LIGHT_DIR[0] / LIGHT_DIR[2]
_SHADOW_DY = -LIGHT_DIR[1] / LIGHT_DIR[2]
# Aircraft cast their shadow with a shortened light offset.  The true offset
# (z * (0.64, 0.79), ~(31, 38) px at cruising altitude) on top of the
# z * HEIGHT_SCALE lift of the sprite would put the shadow ~75 px from the
# aircraft, where it no longer reads as its shadow; the lift alone already
# conveys the altitude.
AIR_SHADOW_SCALE = 0.35

_OWN_SEL = (120, 255, 140)
_ENEMY_SEL = (255, 96, 72)
_HOVER = (230, 230, 210)
_OIL = (236, 176, 48)
_BOMB = (226, 96, 58)
_SALVO = (250, 150, 60)
_CARGO = (230, 190, 90)


def _hp_color(r: float) -> Tuple[int, int, int]:
    if r > 0.6:
        return (70, 220, 70)
    if r > 0.3:
        return (235, 210, 50)
    return (230, 60, 40)


class _Remembered:
    """Snapshot of an enemy building as the viewer last saw it.

    Has the attributes ``_draw_building`` needs, so it is drawn exactly like
    the real thing (and then darkened by the fog on top).
    """

    __slots__ = ("id", "owner", "faction", "role", "tx", "ty", "w", "h", "complete",
                 "build_progress", "hp", "max_hp", "turret_angle", "kind", "x", "y")

    def __init__(self, b):
        self.id = b.id
        self.kind = "building"
        self.update(b)

    def update(self, b) -> None:
        self.owner, self.faction, self.role = b.owner, b.faction, b.role
        self.tx, self.ty, self.w, self.h = b.tx, b.ty, b.w, b.h
        self.x, self.y = b.x, b.y
        self.complete = getattr(b, "complete", True)
        self.build_progress = getattr(b, "build_progress", 1.0)
        self.hp, self.max_hp = b.hp, b.max_hp
        self.turret_angle = getattr(b, "turret_angle", 0.0)


class WorldRenderer:
    """Draws the world for one viewing player.

    ``effects`` gets ``sprites``, ``world`` and ``pid_factions`` attached so
    it can spawn wreck hulks and aim tracers at aircraft.
    """

    CULL_MARGIN = 96          # px around the view for sprites that stick out
    TALL_MARGIN = 140         # buildings below the view can rise into it

    def __init__(self, world, sprites, terrain, effects):
        self.sprites = sprites
        self.terrain = terrain
        self.effects = effects
        self.world = None
        self.set_world(world)
        self._rng = random.Random(4242)
        self._last_t: Optional[float] = None
        self._last_fx_time: Optional[float] = None
        self._dust_acc: Dict[int, float] = {}
        self._amb_acc: Dict[int, float] = {}
        self._tile_tints: Dict[tuple, pygame.Surface] = {}
        self._rect_fill: Dict[tuple, pygame.Surface] = {}
        self.anim_time = 0.0
        # enemy buildings remembered under the fog: viewer pid -> {id: snapshot}
        self._memory: Dict[int, Dict[int, _Remembered]] = {}
        self._memory_t: Dict[int, float] = {}

    def set_world(self, world) -> None:
        """Switch to another world (e.g. after loading a save)."""
        self.world = world
        self._memory = {}
        self._memory_t = {}
        fx = self.effects
        if fx is not None:
            if getattr(fx, "sprites", None) is None:
                fx.sprites = self.sprites
            fx.world = world
            try:
                fx.pid_factions = {p.id: p.faction for p in world.players}
            except (AttributeError, TypeError):
                pass

    # ------------------------------------------------------------------
    # visibility
    # ------------------------------------------------------------------
    def _visible(self, e, pid: int) -> bool:
        if e.owner == pid:
            return True
        w = self.world
        fn = getattr(w, "is_visible_to", None)
        if fn is not None:
            try:
                return bool(fn(e, pid))
            except Exception:       # never let a query crash the frame
                return True
        try:
            p = w.players[pid]
            vis = p.visible
            mw = w.map.width
            tx, ty = int(e.x // TILE), int(e.y // TILE)
            return bool(vis[ty * mw + tx])
        except (AttributeError, IndexError, TypeError):
            return True

    # ------------------------------------------------------------------
    # remembered enemy buildings (classic RTS "last seen" structures)
    # ------------------------------------------------------------------
    MEMORY_INTERVAL = 0.25    # s of game time between memory refreshes

    def _footprint_seen(self, player, b) -> bool:
        """Is any footprint tile of ``b`` currently visible to ``player``?"""
        vis = getattr(player, "visible", None)
        if vis is None:
            return True
        mw = self.world.map.width
        mh = self.world.map.height
        for y in range(max(0, b.ty), min(mh, b.ty + b.h)):
            row = y * mw
            for x in range(max(0, b.tx), min(mw, b.tx + b.w)):
                if vis[row + x]:
                    return True
        return False

    def update_memory(self, viewer_pid: int, force: bool = False) -> None:
        """Remember enemy buildings the viewer sees; forget ones seen gone.

        Called by :meth:`draw` (throttled). Render-side state only: the world
        is never touched.
        """
        world = self.world
        if not getattr(world, "fog_of_war", True):
            self._memory.pop(viewer_pid, None)
            return
        t = float(getattr(world, "time", self.anim_time))
        last = self._memory_t.get(viewer_pid)
        if not force and last is not None and 0.0 <= t - last < self.MEMORY_INTERVAL:
            return
        self._memory_t[viewer_pid] = t
        mem = self._memory.setdefault(viewer_pid, {})
        try:
            player = world.players[viewer_pid]
        except (IndexError, TypeError, AttributeError):
            return
        ents = world.entities
        for e in ents.values():
            if e.kind != "building" or e.owner == viewer_pid or not getattr(e, "alive", True):
                continue
            if self._visible(e, viewer_pid):
                snap = mem.get(e.id)
                if snap is None:
                    mem[e.id] = _Remembered(e)
                else:
                    snap.update(e)
        for bid in list(mem):
            e = ents.get(bid)
            alive = e is not None and getattr(e, "alive", True)
            if not alive and self._footprint_seen(player, mem[bid]):
                del mem[bid]

    def remembered_buildings(self, viewer_pid: int):
        """Snapshots of enemy buildings the viewer remembers but can't see now."""
        mem = self._memory.get(viewer_pid)
        if not mem:
            return []
        ents = self.world.entities
        out = []
        for bid, snap in mem.items():
            e = ents.get(bid)
            if e is not None and getattr(e, "alive", True) and self._visible(e, viewer_pid):
                continue
            out.append(snap)
        return out

    # ------------------------------------------------------------------
    # main entry
    # ------------------------------------------------------------------
    def draw(self, surf: pygame.Surface, camera, viewer_pid: int, selection=(),
             hover_id: Optional[int] = None, placement: Optional[dict] = None,
             drag_rect: Optional[pygame.Rect] = None) -> None:
        """Render the battlefield into ``camera.view_rect`` of ``surf``."""
        world = self.world
        vr = pygame.Rect(camera.view_rect)
        cam_x, cam_y = float(camera.x), float(camera.y)
        ox = vr.x - cam_x
        oy = vr.y - cam_y
        selection = selection or set()
        now = time.perf_counter()
        dt = 0.0 if self._last_t is None else max(0.0, min(0.1, now - self._last_t))
        self._last_t = now
        self.anim_time += dt
        fx = self.effects
        # ambient emitters follow the effects clock, so nothing piles up while
        # the game (and Effects.update) is paused
        fx_time = getattr(fx, "time", None)
        if fx_time is not None:
            last = self._last_fx_time
            amb_dt = 0.0 if last is None else max(0.0, min(0.1, fx_time - last))
            self._last_fx_time = fx_time
        else:
            amb_dt = 0.0

        old_clip = surf.get_clip()
        surf.set_clip(vr)
        self.terrain.draw(surf, cam_x, cam_y, vr)
        if fx is not None and hasattr(fx, "draw_decals"):
            fx.draw_decals(surf, cam_x, cam_y, vr)
        if hasattr(self.terrain, "draw_ruins"):
            self.terrain.draw_ruins(surf, cam_x, cam_y, vr)

        # ---- gather visible entities ----------------------------------
        m = self.CULL_MARGIN
        wx0, wy0 = cam_x - m, cam_y - m
        wx1, wy1 = cam_x + vr.w + m, cam_y + vr.h + self.TALL_MARGIN
        buildings, ground, air = [], [], []
        for e in list(world.entities.values()):
            if not getattr(e, "alive", True):
                continue
            if e.kind == "building":
                x0 = e.tx * TILE
                y0 = e.ty * TILE
                if x0 > wx1 or y0 > wy1 or x0 + e.w * TILE < wx0 or y0 + e.h * TILE < wy0:
                    continue
            else:
                z = getattr(e, "z", 0.0)
                if e.x < wx0 or e.x > wx1 or e.y - z * K < wy0 or e.y > wy1:
                    continue
            if not self._visible(e, viewer_pid):
                continue
            if e.kind == "building":
                buildings.append(e)
            elif getattr(e.defn, "flying", False):
                air.append(e)
            else:
                ground.append(e)
        self.update_memory(viewer_pid)
        ghosts = [g for g in self.remembered_buildings(viewer_pid)
                  if not (g.tx * TILE > wx1 or g.ty * TILE > wy1 or
                          (g.tx + g.w) * TILE < wx0 or (g.ty + g.h) * TILE < wy0)]

        drawn: Dict[int, pygame.Rect] = {}     # entity id -> screen rect of its sprite

        # ---- shadows ---------------------------------------------------
        sp = self.sprites
        for b in buildings + ghosts:
            s, (ax, ay) = sp.building_shadow(b.faction, b.role, self._bstate(b))
            surf.blit(s, (b.tx * TILE + ox + ax, b.ty * TILE + oy + ay))
        for u in ground:
            s, (ax, ay) = sp.unit_shadow(u.faction, u.role, u.angle)
            surf.blit(s, (u.x + ox + ax, u.y + oy + ay))

        # ---- buildings + ground units, y-sorted ------------------------
        items = [(self._sort_y(b), 0, b) for b in buildings + ghosts]
        items += [(u.y, 1, u) for u in ground]
        items.sort(key=lambda it: (it[0], it[1], it[2].id))
        for _, kind, e in items:
            if kind == 0:
                r = self._draw_building(surf, e, ox, oy)
                if not isinstance(e, _Remembered):
                    drawn[e.id] = r
            else:
                drawn[e.id] = self._draw_unit(surf, e, ox, oy)

        # ---- projectiles ----------------------------------------------
        projs = getattr(world, "projectiles", ())
        if fx is not None and hasattr(fx, "track_projectiles"):
            fx.track_projectiles(projs)
        self._draw_projectiles(surf, projs, ox, oy, vr)

        # ---- aircraft ----------------------------------------------------
        air.sort(key=lambda u: u.y)
        for u in air:
            z = getattr(u, "z", 0.0)
            s, (ax, ay) = sp.unit_shadow(u.faction, u.role, u.angle)
            gx, gy = self.air_shadow_offset(z)
            surf.blit(s, (u.x + gx + ox + ax, u.y + gy + oy + ay))
            cargo = getattr(u, "carried", None)
            if cargo is not None:
                s, (ax, ay) = sp.unit_shadow(cargo.faction, cargo.role, u.angle)
                gx, gy = self.air_shadow_offset(max(0.0, z - data.CARRY_HANG_Z))
                surf.blit(s, (u.x + gx + ox + ax, u.y + gy + oy + ay))
        for u in air:
            drawn[u.id] = self._draw_unit(surf, u, ox, oy)

        # ---- repair arcs (rig tips -> unit on the pad) ---------------------
        self._draw_repairs(surf, buildings, ox, oy, amb_dt)

        # ---- ambient emitters (smoke, dust, fire on damaged things) -----
        if fx is not None and amb_dt > 0:
            self._ambient(buildings, ground, air, amb_dt)

        # ---- effects + fog ------------------------------------------------
        if fx is not None:
            fx.draw(surf, cam_x, cam_y, vr)
        if hasattr(self.terrain, "draw_fog"):
            try:
                player = world.players[viewer_pid]
            except (IndexError, TypeError, AttributeError):
                player = None
            if player is not None:
                self.terrain.draw_fog(surf, cam_x, cam_y, vr, player)

        # ---- overlays ------------------------------------------------------
        for e in buildings:
            r = drawn.get(e.id)
            if r is not None:
                self._building_overlay(surf, e, r, ox, oy, viewer_pid, selection, hover_id)
        for e in ground + air:
            r = drawn.get(e.id)
            if r is not None:
                self._unit_overlay(surf, e, r, viewer_pid, selection, hover_id)
        for e in buildings:
            if e.id in selection and e.owner == viewer_pid:
                self._draw_rally(surf, e, ox, oy)
        if placement:
            self._draw_placement(surf, placement, ox, oy)
        if drag_rect is not None and drag_rect.w > 1 and drag_rect.h > 1:
            self._draw_drag(surf, drag_rect)
        surf.set_clip(old_clip)

    # ------------------------------------------------------------------
    # entities
    # ------------------------------------------------------------------
    @staticmethod
    def air_shadow_offset(z: float) -> Tuple[float, float]:
        """Ground offset of an aircraft's shadow at altitude ``z`` (world px)."""
        k = z * AIR_SHADOW_SCALE
        return k * _SHADOW_DX, k * _SHADOW_DY

    @staticmethod
    def _sort_y(b) -> float:
        """Y-sort key of a building: its bottom edge, or, for buildings with
        a drivable pad (repair station), the back edge of the pad so that
        units parked on it are drawn on top."""
        bdef = data.BUILDINGS.get((b.faction, b.role))
        pad = getattr(bdef, "pad_tiles", ()) if bdef is not None else ()
        if pad:
            return (b.ty + min(t[1] for t in pad)) * TILE - 0.5
        return (b.ty + b.h) * TILE - 0.5

    @staticmethod
    def _bstate(b) -> str:
        if not getattr(b, "complete", True):
            return "construct"
        if b.hp < b.max_hp * 0.5:
            return "damaged"
        return "complete"

    def _draw_building(self, surf, b, ox, oy) -> pygame.Rect:
        sp = self.sprites
        bx = b.tx * TILE + ox
        by = b.ty * TILE + oy
        state = self._bstate(b)
        s, (ax, ay) = sp.building(b.faction, b.role, state)
        surf.blit(s, (bx + ax, by + ay))
        rect = pygame.Rect(bx + ax, by + ay, s.get_width(), s.get_height())
        if state == "construct":
            prog = max(0.0, min(1.0, getattr(b, "build_progress", 0.0)))
            if prog > 0.3:
                # the finished building rises out of the scaffolding
                cs, (cax, cay) = sp.building(b.faction, b.role, "complete")
                h = cs.get_height()
                reveal = int(h * (prog - 0.3) / 0.7)
                if reveal > 0:
                    area = pygame.Rect(0, h - reveal, cs.get_width(), reveal)
                    surf.blit(cs, (bx + cax, by + cay + h - reveal), area)
                rect.union_ip(pygame.Rect(bx + cax, by + cay, cs.get_width(), h))
        else:
            cx = (b.tx + b.w / 2.0) * TILE + ox
            cy = (b.ty + b.h / 2.0) * TILE + oy
            t = sp.building_turret(b.faction, b.role, getattr(b, "turret_angle", 0.0))
            if t is not None:
                ts, (tax, tay) = t
                surf.blit(ts, (cx + tax, cy + tay))
            spin = (sp.building_spinner(b.faction, b.role, self._spinner_angle(b))
                    if hasattr(sp, "building_spinner") else None)
            if spin is not None:
                ts, (tax, tay) = spin
                surf.blit(ts, (cx + tax, cy + tay))
        return rect

    SPIN_RATE = 1.4           # rad/s of a working radar antenna

    def _spinner_angle(self, b) -> float:
        """Radar antennas turn while the station has power (frozen otherwise)."""
        base = (b.id * 0.7) % (2 * math.pi)
        if isinstance(b, _Remembered) or not getattr(b, "powered", True):
            return base
        return base + self.anim_time * self.SPIN_RATE

    def _draw_unit(self, surf, u, ox, oy) -> pygame.Rect:
        sp = self.sprites
        z = getattr(u, "z", 0.0)
        anim = getattr(u, "anim", 0.0)
        if z > 0 and getattr(u.defn, "flying", False):
            z += math.sin(anim * 2.3 + u.id) * 1.2          # gentle hover bob
        sx = u.x + ox
        sy = u.y - z * K + oy
        cargo = getattr(u, "carried", None)
        if cargo is not None:
            self._draw_cargo(surf, u, cargo, sx, sy, z)
        frame = 0
        if u.defn.category == "infantry" and getattr(u, "moving", False):
            frame = (0, 1, 0, 2)[int(anim * 7.0) % 4]
        variant = ""
        if getattr(u.defn, "bomb_load", None) is not None and getattr(u, "bombs", 1) <= 0:
            variant = "empty"           # the bomb racks are bare until reloaded
        if variant:
            s, (ax, ay) = sp.unit_body(u.faction, u.role, u.angle, frame, variant)
        else:
            s, (ax, ay) = sp.unit_body(u.faction, u.role, u.angle, frame)
        surf.blit(s, (sx + ax, sy + ay))
        rect = pygame.Rect(int(sx + ax), int(sy + ay), s.get_width(), s.get_height())
        t = sp.unit_turret(u.faction, u.role, getattr(u, "turret_angle", u.angle), u.angle)
        if t is not None:
            ts, (tax, tay) = t
            surf.blit(ts, (sx + tax, sy + tay))
        if hasattr(sp, "rotors"):
            rots = sp.rotors(u.faction, u.role, u.angle, anim)
        else:
            rot = sp.rotor(u.faction, u.role, u.angle, anim) if hasattr(sp, "rotor") else None
            rots = [rot] if rot is not None else []
        for rs, (rax, ray) in rots:
            surf.blit(rs, (sx + rax, sy + ray))
        return rect

    def _draw_cargo(self, surf, heli, cargo, sx, sy, z) -> None:
        """The vehicle hanging below a transport helicopter, on its cable.

        ``(sx, sy)`` is the helicopter's projected screen position at its
        (bobbing) altitude ``z``; the vehicle hangs ``CARRY_HANG_Z`` lower,
        turned with the helicopter and swinging slightly.
        """
        sp = self.sprites
        hang = min(float(data.CARRY_HANG_Z), max(0.0, z))
        swing = math.sin(self.anim_time * 1.9 + heli.id) * 1.2
        ang = heli.angle
        vx = sx - math.sin(ang) * swing
        vy = sy + hang * K + math.cos(ang) * swing
        s, (ax, ay) = sp.unit_body(cargo.faction, cargo.role, ang)
        surf.blit(s, (vx + ax, vy + ay))
        t = sp.unit_turret(cargo.faction, cargo.role, ang, ang)
        if t is not None:
            ts, (tax, tay) = t
            surf.blit(ts, (vx + tax, vy + tay))
        # cable from the hook to the vehicle's roof (four slings meet there)
        top = sp.unit_top(cargo.faction, cargo.role) if hasattr(sp, "unit_top") else 10.0
        if hasattr(sp, "hook_offset"):
            hx, hy, hz = sp.hook_offset(heli.faction, heli.role, ang)
        else:
            hx, hy, hz = 0.0, 0.0, 2.0
        p0 = (sx + hx, sy + hy - hz * K)
        p1 = (vx, vy - top * K)
        pygame.draw.line(surf, (24, 22, 20), p0, p1, 2)
        pygame.draw.line(surf, (120, 116, 104), (p0[0] - 1, p0[1]), (p1[0] - 1, p1[1]), 1)
        pygame.draw.rect(surf, (40, 38, 34), (int(p1[0]) - 2, int(p1[1]) - 1, 4, 3))

    def _draw_projectiles(self, surf, projs, ox, oy, vr) -> None:
        fx = self.effects
        for p in projs:
            if not getattr(p, "alive", True):
                continue
            kind = getattr(p, "kind", "bullet")
            if kind == "bullet":
                continue        # bullets are shown as tracers by Effects
            z = getattr(p, "z", 0.0)
            sx = p.x + ox
            sy = p.y - z * K + oy
            if not vr.collidepoint(sx, sy):
                continue
            a = getattr(p, "angle", 0.0)
            ca, sa = math.cos(a), math.sin(a)
            if kind == "bomb":
                self._draw_bomb(surf, p, sx, sy, ox, oy, ca, sa)
            elif kind == "rocket" and getattr(p, "weapon_id", "") == "salvo_rocket":
                # heavier artillery rocket: longer body, big exhaust flame
                gx, gy = p.x + z * _SHADOW_DX + ox, p.y + z * _SHADOW_DY + oy
                if z < 60:
                    pygame.draw.line(surf, (60, 54, 44), (gx - ca * 4, gy - sa * 4),
                                     (gx + ca * 4, gy + sa * 4), 2)
                pygame.draw.line(surf, (58, 60, 56), (sx - ca * 5, sy - sa * 5),
                                 (sx + ca * 4, sy + sa * 4), 3)
                pygame.draw.line(surf, (214, 210, 196), (sx - ca * 2, sy - sa * 2),
                                 (sx + ca * 4, sy + sa * 4), 1)
                if fx is not None and hasattr(fx, "_glow"):
                    g = fx._glow(6, "fire", 8)
                    surf.blit(g, (sx - ca * 8 - 6, sy - sa * 8 - 6),
                              special_flags=pygame.BLEND_RGB_ADD)
            elif kind == "rocket":
                # tiny shadow, body and exhaust flame
                gx, gy = p.x + z * _SHADOW_DX + ox, p.y + z * _SHADOW_DY + oy
                pygame.draw.line(surf, (60, 54, 44), (gx - ca * 3, gy - sa * 3),
                                 (gx + ca * 3, gy + sa * 3), 2)
                pygame.draw.line(surf, (70, 72, 70), (sx - ca * 4, sy - sa * 4),
                                 (sx + ca * 3, sy + sa * 3), 3)
                pygame.draw.line(surf, (200, 200, 190), (sx, sy), (sx + ca * 3, sy + sa * 3), 1)
                if fx is not None and hasattr(fx, "_glow"):
                    g = fx._glow(4, "fire", 7)
                    surf.blit(g, (sx - ca * 6 - 4, sy - sa * 6 - 4),
                              special_flags=pygame.BLEND_RGB_ADD)
            elif kind == "shell":
                pygame.draw.line(surf, (255, 200, 110), (sx - ca * 5, sy - sa * 5), (sx, sy), 2)
                pygame.draw.circle(surf, (255, 240, 190), (int(sx), int(sy)), 1)
            elif kind == "flak":
                pygame.draw.line(surf, (255, 170, 80), (sx - ca * 4, sy - sa * 4), (sx, sy), 2)
            else:
                pygame.draw.circle(surf, (255, 230, 160), (int(sx), int(sy)), 1)

    @staticmethod
    def _draw_bomb(surf, p, sx, sy, ox, oy, ca, sa) -> None:
        """A dark finned bomb falling (nose tipping down) + its small shadow."""
        z = getattr(p, "z", 0.0)
        ft = getattr(p, "fall_time", 0.0) or 1.0
        f = max(0.0, min(1.0, getattr(p, "fall_t", 0.0) / ft))
        gx, gy = WorldRenderer.air_shadow_offset(z)
        r = max(1, 3 - int(z / 30))
        pygame.draw.ellipse(surf, (30, 28, 24), (p.x + gx + ox - r, p.y + gy + oy - 1, 2 * r, 3))
        ln = 4.0 * (1.0 - 0.6 * f)       # it pitches nose-down: shorter from above
        nx, ny = sx + ca * ln * 0.5, sy + sa * ln * 0.5 + 1.5 * f
        bx, by = sx - ca * ln * 0.5, sy - sa * ln * 0.5 - 1.5 * f
        pygame.draw.line(surf, (34, 34, 30), (bx, by), (nx, ny), 4)
        pygame.draw.line(surf, (96, 98, 88), (bx, by - 1), (nx, ny - 1), 1)
        pygame.draw.line(surf, (24, 24, 22), (bx - sa * 2.5, by + ca * 2.5),
                         (bx + sa * 2.5, by - ca * 2.5), 1)        # tail fins

    # ------------------------------------------------------------------
    # repair stations (welding arcs between rigs and the unit on the pad)
    # ------------------------------------------------------------------
    REPAIR_FLASH = 0.3        # s after the last repair tick the arcs keep burning

    def _draw_repairs(self, surf, buildings, ox, oy, dt) -> None:
        sp = self.sprites
        if not hasattr(sp, "building_tool_points"):
            return
        world = self.world
        now = float(getattr(world, "time", 0.0))
        fx = self.effects
        rng = self._rng
        for b in buildings:
            if not getattr(b.defn, "repair_rate", 0) or not getattr(b, "complete", True):
                continue
            uid = getattr(b, "docked_id", None)
            if uid is None or now - getattr(b, "last_fire", -99.0) > self.REPAIR_FLASH:
                continue
            u = world.entities.get(uid) if hasattr(world, "entities") else None
            if u is None:
                continue
            uz = getattr(u, "z", 0.0) + (6.0 if getattr(u, "z", 0.0) > 4 else 5.0)
            x0, y0 = b.tx * TILE, b.ty * TILE
            for i, (px, py, pz) in enumerate(sp.building_tool_points(b.faction, b.role)):
                # each rig burns in short bursts
                if math.sin(self.anim_time * 9.0 + i * 2.1 + b.id) < -0.35:
                    continue
                ex = u.x + rng.uniform(-4.0, 4.0) + (px - b.defn.pad_offset[0]) * 0.18
                ey = u.y + rng.uniform(-3.0, 3.0)
                a = (x0 + px + ox, y0 + py - pz * K + oy)
                e = (ex + ox, ey - uz * K + oy)
                self._arc(surf, a, e)
                if fx is not None:
                    if hasattr(fx, "_glow"):
                        g = fx._glow(5, "spark", 8)
                        surf.blit(g, (e[0] - 5, e[1] - 5), special_flags=pygame.BLEND_RGB_ADD)
                    if dt > 0 and hasattr(fx, "repair_sparks") and rng.random() < dt * 14:
                        fx.repair_sparks(ex, ey, uz)

    def _arc(self, surf, a, e) -> None:
        """Jagged bright welding arc from ``a`` to ``e`` (screen px)."""
        rng = self._rng
        pts = [a]
        for k in (0.3, 0.55, 0.8):
            pts.append((a[0] + (e[0] - a[0]) * k + rng.uniform(-2.0, 2.0),
                        a[1] + (e[1] - a[1]) * k + rng.uniform(-2.0, 2.0)))
        pts.append(e)
        pygame.draw.lines(surf, (90, 150, 255), False, pts, 3)
        pygame.draw.lines(surf, (230, 245, 255), False, pts, 1)

    # ------------------------------------------------------------------
    # ambient effects (purely visual)
    # ------------------------------------------------------------------
    def _ambient(self, buildings, ground, air, dt) -> None:
        fx = self.effects
        rng = self._rng
        sp = self.sprites
        for b in buildings:
            complete = getattr(b, "complete", True)
            ratio = b.hp / b.max_hp if b.max_hp else 1.0
            acc = self._amb_acc.get(b.id, rng.random()) + dt
            if acc < 0.25:
                self._amb_acc[b.id] = acc
                continue
            self._amb_acc[b.id] = 0.0
            x0, y0 = b.tx * TILE, b.ty * TILE
            if complete and hasattr(sp, "building_emitters"):
                for em in sp.building_emitters(b.faction, b.role):
                    ex, ey, ez = em[0], em[1], em[2]
                    kind = em[3] if len(em) > 3 else "smoke"
                    if kind == "flame":
                        fx.emit_flame(x0 + ex, y0 + ey, ez, 2.2)
                        fx.emit_flame(x0 + ex, y0 + ey, ez, 1.8)
                    elif getattr(b, "powered", True) or kind != "steam":
                        fx.emit_smoke(x0 + ex, y0 + ey, ez, 3.0 if kind == "steam" else 3.5,
                                      dark=kind == "smoke", life=2.6)
            if ratio < 0.5 and complete:
                n = 1 if ratio > 0.25 else 2
                for _ in range(n):
                    px = x0 + rng.uniform(0.2, 0.8) * b.w * TILE
                    py = y0 + rng.uniform(0.3, 0.8) * b.h * TILE
                    pz = rng.uniform(6, 18)
                    fx.emit_smoke(px, py, pz, 4.0, True, 2.4)
                    if ratio < 0.3 or rng.random() < 0.4:
                        fx.emit_flame(px, py, pz - 3, 2.6)
            elif not complete and rng.random() < 0.35:
                fx.emit_dust(x0 + rng.uniform(0.1, 0.9) * b.w * TILE, y0 + b.h * TILE - 4, 3.0)
        for u in ground:
            cat = u.defn.category
            if cat == "infantry":
                continue
            if getattr(u, "moving", False):
                acc = self._dust_acc.get(u.id, 0.0) + dt
                if acc > 0.14:
                    acc = 0.0
                    back = u.defn.radius * 0.8
                    fx.emit_dust(u.x - math.cos(u.angle) * back, u.y - math.sin(u.angle) * back,
                                 2.0 + u.defn.radius * 0.12)
                self._dust_acc[u.id] = acc
            if u.hp < u.max_hp * 0.4 and rng.random() < dt * 4.0:
                fx.emit_smoke(u.x, u.y, 8.0, 2.6, True, 1.8)
                if u.hp < u.max_hp * 0.2:
                    fx.emit_flame(u.x, u.y, 6.0, 1.8)
        for u in air:
            z = getattr(u, "z", 0.0)
            if u.hp < u.max_hp * 0.4 and rng.random() < dt * 5.0:
                fx.emit_smoke(u.x, u.y, z + 6, 2.4, True, 1.4)
            if z < data.HELI_ALTITUDE * 0.7 and rng.random() < dt * 10.0:
                # rotor wash kicks up dust while hooking / landing on a pad
                a = rng.uniform(0, 2 * math.pi)
                r = u.defn.radius * rng.uniform(0.6, 1.2)
                fx.emit_dust(u.x + math.cos(a) * r, u.y + math.sin(a) * r, 3.0)
        if len(self._dust_acc) > 512:
            self._dust_acc.clear()
        if len(self._amb_acc) > 512:
            self._amb_acc.clear()

    # ------------------------------------------------------------------
    # overlays
    # ------------------------------------------------------------------
    @staticmethod
    def _brackets(surf, rect: pygame.Rect, color, length: int = 5, width: int = 1) -> None:
        x0, y0, x1, y1 = rect.left, rect.top, rect.right - 1, rect.bottom - 1
        ln = max(3, min(length, rect.w // 3, rect.h // 3))
        for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1),
                                 (x1, y1, -1, -1)):
            pygame.draw.line(surf, color, (cx, cy), (cx + dx * ln, cy), width)
            pygame.draw.line(surf, color, (cx, cy), (cx, cy + dy * ln), width)

    @staticmethod
    def _bar(surf, x: int, y: int, w: int, h: int, ratio: float, color=None) -> None:
        ratio = max(0.0, min(1.0, ratio))
        pygame.draw.rect(surf, (12, 12, 10), (x - 1, y - 1, w + 2, h + 2))
        pygame.draw.rect(surf, (52, 48, 42), (x, y, w, h))
        fw = int(round(w * ratio))
        if fw > 0:
            col = color or _hp_color(ratio)
            pygame.draw.rect(surf, col, (x, y, fw, h))
            if h >= 3:
                hi = (min(255, col[0] + 50), min(255, col[1] + 50), min(255, col[2] + 50))
                pygame.draw.line(surf, hi, (x, y), (x + fw - 1, y))

    @staticmethod
    def _pips(surf, x: int, y: int, n: int, filled: int, color) -> None:
        for i in range(n):
            r = pygame.Rect(x + i * 4, y, 3, 3)
            pygame.draw.rect(surf, (12, 12, 10), r.inflate(2, 2))
            pygame.draw.rect(surf, color if i < filled else (60, 56, 48), r)

    def _unit_overlay(self, surf, u, rect: pygame.Rect, pid, selection, hover_id) -> None:
        sel = u.id in selection
        hov = u.id == hover_id
        ratio = u.hp / u.max_hp if u.max_hp else 1.0
        damaged = ratio < 0.999
        if not (sel or hov or damaged):
            return
        r = rect.inflate(-2, -2)
        own = u.owner == pid
        if sel:
            self._brackets(surf, r, _OWN_SEL if own else _ENEMY_SEL, 5)
        elif hov:
            self._brackets(surf, r, _HOVER, 4)
        bw = max(14, min(30, r.w))
        bx = r.centerx - bw // 2
        by = r.top - 5
        self._bar(surf, bx, by, bw, 2 if not sel else 3, ratio)
        cap = getattr(u.defn, "cargo_capacity", 0)
        if cap and own and (sel or hov):
            filled = int(round(5 * getattr(u, "cargo", 0.0) / cap))
            self._pips(surf, r.centerx - 10, r.bottom + 2, 5, filled, _OIL)
        if own and (sel or hov):
            self._ability_marks(surf, u, r)
        vet = getattr(u, "veterancy", 0) or 0
        if vet and (sel or hov):
            for i in range(min(3, vet)):
                cx = bx + bw + 3
                cy = by + 1 + i * 3
                pygame.draw.lines(surf, (250, 220, 90), False,
                                  [(cx, cy), (cx + 2, cy + 2), (cx + 4, cy)], 1)

    def _ability_marks(self, surf, u, r: pygame.Rect) -> None:
        """Bomb pips / bomb reload bar (heavy helicopter in bomber mode) and
        salvo reload bar (rocket truck) below a selected or hovered own unit;
        a transport shows a cargo mark left of its health bar instead (the
        space below belongs to the hanging vehicle)."""
        load = getattr(u.defn, "bomb_load", None)
        if getattr(u, "heli_mode", "") == "transport":
            bw = max(14, min(30, r.w))
            self._cargo_mark(surf, r.centerx - bw // 2 - 8, r.top - 9,
                             getattr(u, "carried", None) is not None)
        elif load is not None:
            n = load.count
            bombs = int(getattr(u, "bombs", n))
            x = r.centerx - n * 2
            if bombs <= 0 and getattr(u, "reload", 0.0) > 0.0:
                self._bar(surf, x, r.bottom + 2, n * 4 - 1, 2, u.reload, _BOMB)
            else:
                self._pips(surf, x, r.bottom + 2, n, bombs, _BOMB)
        salvo = getattr(u.defn, "salvo", None)
        if salvo is not None:
            cd = float(getattr(u, "salvo_cooldown", 0.0))
            if cd > 0.0:
                self._bar(surf, r.centerx - 10, r.bottom + 2, 20, 2,
                          1.0 - cd / max(0.1, salvo.reload), _SALVO)

    @staticmethod
    def _cargo_mark(surf, cx: int, y: int, loaded: bool) -> None:
        """Small hook + crate below a transport helicopter: filled when a
        vehicle hangs on the hook, an empty outline otherwise."""
        pygame.draw.line(surf, (20, 18, 16), (cx, y - 1), (cx, y + 2), 3)
        pygame.draw.line(surf, _CARGO, (cx, y - 1), (cx, y + 2), 1)
        box = pygame.Rect(cx - 5, y + 3, 11, 6)
        pygame.draw.rect(surf, (20, 18, 16), box.inflate(2, 2))
        if loaded:
            pygame.draw.rect(surf, _CARGO, box)
            pygame.draw.line(surf, (90, 70, 30), (box.x + 1, box.centery), (box.right - 2, box.centery))
        else:
            pygame.draw.rect(surf, (120, 116, 104), box, 1)

    def _building_overlay(self, surf, b, rect: pygame.Rect, ox, oy, pid, selection,
                          hover_id) -> None:
        sel = b.id in selection
        hov = b.id == hover_id
        ratio = b.hp / b.max_hp if b.max_hp else 1.0
        own = b.owner == pid
        fx0 = b.tx * TILE + ox
        fy0 = b.ty * TILE + oy
        fw, fh = b.w * TILE, b.h * TILE
        complete = getattr(b, "complete", True)
        if sel or hov:
            br = pygame.Rect(fx0 + 1, rect.top + 2, fw - 2, fy0 + fh - rect.top - 3)
            col = (_OWN_SEL if own else _ENEMY_SEL) if sel else _HOVER
            self._brackets(surf, br, col, 9 if sel else 6, 2 if sel else 1)
        if sel or hov or ratio < 0.999:
            bw = max(24, int(fw * 0.7))
            self._bar(surf, int(fx0 + (fw - bw) / 2), max(rect.top - 6, fy0 - 80), bw, 3, ratio)
        if not complete:
            prog = max(0.0, min(1.0, getattr(b, "build_progress", 0.0)))
            bw = int(fw * 0.8)
            self._bar(surf, int(fx0 + (fw - bw) / 2), int(fy0 + fh - 7), bw, 3, prog,
                      (240, 196, 60))
        if own and complete and (sel or hov) and getattr(b.defn, "storage", 0):
            filled = int(round(5 * getattr(b, "stored_oil", 0.0) / b.defn.storage))
            self._pips(surf, int(fx0 + fw / 2 - 10), int(fy0 + fh + 2), 5, filled, _OIL)
        if (own and complete and not getattr(b, "powered", True)
                and getattr(b.defn, "power", 0) < 0 and int(self.anim_time * 2.5) % 2 == 0):
            self._power_icon(surf, int(fx0 + fw / 2), int(fy0 + fh / 2 - 10))
        if own and complete and sel:
            q = getattr(b, "queue", None)
            if q:
                bw = max(24, int(fw * 0.7))
                self._bar(surf, int(fx0 + (fw - bw) / 2), max(rect.top - 1, fy0 - 75), bw, 2,
                          float(q[0].get("progress", 0.0)), (90, 170, 255))

    @staticmethod
    def _power_icon(surf, cx: int, cy: int) -> None:
        pts = [(cx + 1, cy - 7), (cx - 4, cy + 1), (cx, cy + 1), (cx - 2, cy + 7),
               (cx + 4, cy - 1), (cx, cy - 1)]
        pygame.draw.polygon(surf, (255, 220, 40), pts)
        pygame.draw.polygon(surf, (90, 30, 10), pts, 1)

    def _draw_rally(self, surf, b, ox, oy) -> None:
        rally = getattr(b, "rally", None)
        if not rally or not getattr(b.defn, "produces", ()):
            return
        sx = (b.tx + b.w / 2.0) * TILE + ox
        sy = (b.ty + b.h / 2.0) * TILE + oy
        rx, ry = rally[0] + ox, rally[1] + oy
        d = math.hypot(rx - sx, ry - sy)
        if d < 2:
            return
        ux, uy = (rx - sx) / d, (ry - sy) / d
        dash = 6.0
        off = (self.anim_time * 20.0) % (dash * 2)
        t = off
        while t < d:
            t1 = min(d, t + dash)
            pygame.draw.line(surf, (230, 230, 210), (sx + ux * t, sy + uy * t),
                             (sx + ux * t1, sy + uy * t1), 1)
            t += dash * 2
        col = data.FACTIONS.get(b.faction).color if b.faction in data.FACTIONS else _OWN_SEL
        pygame.draw.ellipse(surf, (20, 20, 20), (rx - 4, ry - 2, 8, 4))
        pygame.draw.line(surf, (220, 220, 210), (rx, ry), (rx, ry - 14), 1)
        wave = math.sin(self.anim_time * 6.0) * 1.5
        pygame.draw.polygon(surf, col, [(rx + 1, ry - 14), (rx + 9, ry - 11 + wave),
                                        (rx + 1, ry - 8)])

    def _tile_tint(self, ok: bool) -> pygame.Surface:
        key = ("tile", ok)
        s = self._tile_tints.get(key)
        if s is None:
            s = pygame.Surface((TILE, TILE), pygame.SRCALPHA)
            col = (60, 230, 90) if ok else (240, 50, 40)
            s.fill(col + (70,))
            pygame.draw.rect(s, col + (170,), s.get_rect(), 1)
            self._tile_tints[key] = s
        return s

    def _draw_placement(self, surf, pl: dict, ox, oy) -> None:
        try:
            faction, role = pl["faction"], pl["role"]
            tx, ty = int(pl["tx"]), int(pl["ty"])
        except (KeyError, TypeError, ValueError):
            return
        valid = bool(pl.get("valid", True))
        bdef = data.BUILDINGS.get((faction, role))
        if bdef is None:
            return
        w, h = bdef.footprint
        per_tile = {}
        for item in pl.get("tiles", ()) or ():
            try:
                per_tile[(int(item[0]), int(item[1]))] = bool(item[2])
            except (IndexError, TypeError, ValueError):
                pass
        for j in range(h):
            for i in range(w):
                ok = per_tile.get((tx + i, ty + j), valid)
                surf.blit(self._tile_tint(ok), ((tx + i) * TILE + ox, (ty + j) * TILE + oy))
        if hasattr(self.sprites, "ghost"):
            gs, (gx, gy) = self.sprites.ghost(faction, role)
        else:
            gs, (gx, gy) = self.sprites.building(faction, role, "complete")
        surf.blit(gs, (tx * TILE + ox + gx, ty * TILE + oy + gy))
        col = (90, 240, 110) if valid else (250, 70, 50)
        pygame.draw.rect(surf, col, (tx * TILE + ox, ty * TILE + oy, w * TILE, h * TILE), 2)

    def _draw_drag(self, surf, r: pygame.Rect) -> None:
        r = pygame.Rect(r)
        r.normalize()
        key = (r.w, r.h)
        fill = self._rect_fill.get(key)
        if fill is None:
            if len(self._rect_fill) > 64:
                self._rect_fill.clear()
            fill = pygame.Surface((max(1, r.w), max(1, r.h)), pygame.SRCALPHA)
            fill.fill((120, 255, 140, 28))
            self._rect_fill[key] = fill
        surf.blit(fill, r.topleft)
        pygame.draw.rect(surf, (150, 255, 160), r, 1)
