"""Weather: the sandstorm (ARCHITECTURE.md section 27).

``StormMixin`` is a base class of :class:`wasteland.world.World`: it keeps
the storm schedule and state and implements every storm rule of the
simulation.  The rest of the world calls into it through a few small hooks
(``sight_tiles_of``, ``mark_range_px``, ``_airworthy``, ``storm_active`` ...).

Only a world created with ``weather="sandstorm"`` ever has a storm.  The
schedule comes from its own RNG (``random.Random(f"storm:{seed}:{k}")`` for
storm ``k``), so ``World.rng`` and with it every clear-weather game stay
untouched.  The rolls for aircraft caught in the air and for missile scatter
are seeded per storm / unit / launch, so a storm plays out the same way
after a save / load.

Timeline of storm ``k``: a ``storm_warning`` event ``STORM_WARNING`` s
before it starts, ``storm_start`` at ``start`` (radar jammed, recon dead,
sight halved, marks imprecise, aircraft forced down and grounded),
``storm_end`` ``STORM_DURATION`` s later; storm ``k + 1`` starts
``uniform(STORM_INTERVAL)`` s after that.  The Sand Mutant
(``UnitDef.storm_immune``) ignores every unit-level effect.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

from . import data
from .settings import TILE

#: ``cannot_move`` reason for orders to aircraft held on the ground
STORM_GROUNDED_REASON = "Sandstorm - aircraft grounded"
#: refusal reason of the com station recon and the scanner drop
STORM_RECON_REASON = "Sandstorm"
#: shown for a finished aircraft held in its production queue
STORM_HOLD_TEXT = "Waiting for the storm"
#: how far (tiles) an aircraft caught in the air looks for a landing spot
STORM_LAND_SEARCH_TILES = 12
#: an aircraft this close (px) above its ground level (a landed transport /
#: the pad, with a vehicle on the sling: the vehicle touching the ground) is
#: physically down - taking off or setting down - and counts as landed
STORM_GROUND_EPS = 1.0
#: how far (tiles) a vehicle on the sling may be set down from its aircraft
STORM_SLING_SEARCH_TILES = 3


def storm_start_after(seed: int, k: int, prev_end: float) -> float:
    """Start time (s) of storm ``k``: ``uniform(STORM_FIRST)`` for the first,
    else ``uniform(STORM_INTERVAL)`` s after ``prev_end`` (the end of storm
    ``k - 1``).  Deterministic per seed and index."""
    rng = random.Random(f"storm:{int(seed)}:{int(k)}")
    if k <= 0:
        return rng.uniform(*data.STORM_FIRST)
    return float(prev_end) + rng.uniform(*data.STORM_INTERVAL)


def storm_times(seed: int, n: int) -> List[Tuple[float, float]]:
    """(start, end) of the first ``n`` storms of a game with ``seed``."""
    out: List[Tuple[float, float]] = []
    end = 0.0
    for k in range(n):
        start = storm_start_after(seed, k, end)
        end = start + data.STORM_DURATION
        out.append((start, end))
    return out


class StormMixin:
    """Sandstorm state and rules of the :class:`World` (see the module doc)."""

    # ------------------------------------------------------------------
    # state, persistence
    # ------------------------------------------------------------------
    def _init_weather(self) -> None:
        """Fresh weather state for a new game (``self.weather`` is set)."""
        #: index of the current / next storm
        self.storm_k = 0
        #: start / end time (world s) of storm ``storm_k`` (inf: never)
        self.storm_start = math.inf
        self.storm_end = math.inf
        #: storm ``storm_k`` is raging now
        self.storm_on = False
        #: its ``storm_warning`` has been emitted
        self.storm_warned = False
        #: (transient) tick of the last storm start / end: the ``radar``
        #: events of that tick carry ``reason="sandstorm"``
        self._storm_flip_tick = -1
        #: weapon range factor shared with every hindered entity
        #: (``Entity._storm``, see ``World._attach_terrain``): 1.0, or
        #: ``STORM_RANGE_MULT`` while the storm rages.  One list kept for the
        #: whole game, so entities attached earlier see every change.
        box = getattr(self, "_storm_box", None)
        if box is None:
            self._storm_box = box = [1.0]
        box[0] = 1.0
        if self.weather == "sandstorm":
            self.storm_start = storm_start_after(self.seed, 0, 0.0)
            self.storm_end = self.storm_start + data.STORM_DURATION

    def _weather_to_dict(self) -> dict:
        """Weather keys of :meth:`World.to_dict`."""
        fin = math.isfinite(self.storm_start)
        return {"weather": self.weather,
                "storm": {"k": self.storm_k,
                          "start": self.storm_start if fin else None,
                          "end": self.storm_end if fin else None,
                          "on": self.storm_on, "warned": self.storm_warned}}

    def _weather_from_dict(self, d: dict) -> None:
        """Restore the weather of a save (old saves: clear weather)."""
        w = d.get("weather", "clear")
        self.weather = w if w in ("clear", "sandstorm") else "clear"
        self._init_weather()
        st = d.get("storm")
        if self.weather != "sandstorm" or not isinstance(st, dict):
            return
        self.storm_k = int(st.get("k", 0))
        if st.get("start") is not None:
            self.storm_start = float(st["start"])
            self.storm_end = float(st.get("end") if st.get("end") is not None
                                   else self.storm_start + data.STORM_DURATION)
        self.storm_on = bool(st.get("on", False))
        self.storm_warned = bool(st.get("warned", False))
        self._storm_box[0] = data.STORM_RANGE_MULT if self.storm_on else 1.0

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    @property
    def storm_active(self) -> bool:
        """Is a sandstorm raging right now (gameplay effects on)?"""
        return self.storm_on

    def storm_hinders(self, e) -> bool:
        """Does the raging storm hinder entity ``e`` (every unit and building
        except a ``storm_immune`` unit - the Sand Mutant)?"""
        return self.storm_on and not getattr(e.defn, "storm_immune", False)

    def storm_level(self) -> float:
        """Visual intensity 0..1: fades in over ``STORM_RAMP`` s (a little
        dust already drifts in just before), out over the last ``STORM_RAMP``
        s.  Visuals only - the gameplay effects are on / off."""
        if self.weather != "sandstorm" or not math.isfinite(self.storm_start):
            return 0.0
        t = self.time
        ramp = max(1e-6, data.STORM_RAMP)
        if self.storm_on:
            return max(0.0, min(1.0, (t - self.storm_start) / ramp + 0.25,
                                (self.storm_end - t) / ramp))
        before = self.storm_start - t
        if 0.0 <= before < ramp:
            return 0.25 * (1.0 - before / ramp)
        return 0.0

    def storm_info(self) -> dict:
        """Storm state for the HUD: ``{"state": "clear" | "warning" | "storm",
        "start", "end", "eta" (s until it starts; not while raging),
        "remaining" (s it still rages; 0 otherwise), "index", "level"}``.
        Clear weather: ``{"state": "clear", "start": None, ...}``."""
        if self.weather != "sandstorm" or not math.isfinite(self.storm_start):
            return {"state": "clear", "start": None, "end": None, "eta": None,
                    "remaining": 0.0, "index": 0, "level": 0.0}
        t = self.time
        if self.storm_on:
            state = "storm"
        elif self.storm_warned:
            state = "warning"
        else:
            state = "clear"
        return {"state": state, "start": self.storm_start, "end": self.storm_end,
                "eta": None if self.storm_on else max(0.0, self.storm_start - t),
                "remaining": max(0.0, self.storm_end - t) if self.storm_on else 0.0,
                "index": self.storm_k, "level": self.storm_level()}

    def sight_tiles_of(self, e) -> float:
        """Effective sight (tiles) of entity ``e``: ``e.sight_tiles``, times
        ``STORM_SIGHT_MULT`` while the storm hinders it.  Fog of war and every
        sight-based rule use this."""
        s = e.sight_tiles
        if self.storm_on and not getattr(e.defn, "storm_immune", False):
            return s * data.STORM_SIGHT_MULT
        return s

    def sight_px_of(self, e) -> float:
        return self.sight_tiles_of(e) * TILE

    def mark_range_px(self, u) -> float:
        """How far (px) sniper ``u`` places an artillery mark: its normal
        sight, ``STORM_MARK_RANGE_MULT`` of it in the storm (defined on the
        UNHALVED sight, so the storm makes it 50 %, not 25 %)."""
        r = u.sight_px
        op = getattr(u.defn, "outpost", None)
        if op is not None:
            r = op.mark_range_px             # a fortified Recon Outpost marks from far away
        if self.storm_hinders(u):
            r *= data.STORM_MARK_RANGE_MULT
        return r

    def storm_imminent(self) -> bool:
        """A sandstorm has been announced (warning) or rages now."""
        return self.storm_on or self.storm_warned

    def radar_jammed(self) -> bool:
        """The storm disturbs every radar (the minimap shows static)."""
        return self.storm_on

    def recon_blocked(self) -> bool:
        """The storm blinds recon (com station scans, scanner boxes)."""
        return self.storm_on

    # ------------------------------------------------------------------
    # simulation step
    # ------------------------------------------------------------------
    def _update_weather(self) -> None:
        """(World.update, every tick, sandstorm games only) warning, start
        and end of the storms."""
        t = self.time
        if self.storm_on:
            if t >= self.storm_end:
                self._storm_finish()
            return
        if not self.storm_warned and t >= self.storm_start - data.STORM_WARNING:
            self.storm_warned = True
            self.emit("storm_warning", eta=max(0.0, self.storm_start - t),
                      start=self.storm_start, duration=data.STORM_DURATION)
        if t >= self.storm_start:
            self._storm_begin()

    def _storm_begin(self) -> None:
        self.storm_on = True
        self._storm_box[0] = data.STORM_RANGE_MULT     # shorter weapon range
        self.storm_warned = True
        self._storm_flip_tick = self.tick
        self.emit("storm_start", until=self.storm_end, duration=data.STORM_DURATION)
        # aircraft: every one in the air is forced down; landed ones stay
        taken: List[Tuple[float, float]] = []
        caught = []
        for e in list(self.entities.values()):
            if (e.kind != "unit" or not e.alive or not e.is_air or e.carried_by is not None
                    or e.defn.is_object or getattr(e.defn, "storm_immune", False)
                    or e.defn.gunship is not None):         # (section 71: it flies home)
                continue
            if self._aircraft_on_ground(e):
                if e.dock_id is not None and not self._over_own_pad(e):
                    # at ground height away from the pad it holds (it had just
                    # set off for it): it gives the pad up and sits here
                    e.clear_orders(self)
                e.storm_grounded = True
                e.storm_spot = None
                if e.dock_id is None:
                    taken.append((e.x, e.y))
                    if e.goal is not None or e.path_pending:
                        e.stop_moving()
            else:
                caught.append(e)
        for u in sorted(caught, key=lambda u: u.id):
            self._force_landing(u, taken)
        # a homing missile on a designation loses its precision
        for p in self.projectiles:
            if p.alive and p.kind == "missile" and p.track_id is not None and not p.scatter:
                self._scatter_missile(p, f"track:{p.track_id}")
        if self.fog_of_war:
            self._update_fog()      # halved sight at once

    def _storm_finish(self) -> None:
        self.storm_on = False
        self._storm_box[0] = 1.0
        self._storm_flip_tick = self.tick
        self.emit("storm_end", index=self.storm_k)
        for e in list(self.entities.values()):
            if e.kind == "unit" and getattr(e, "storm_grounded", False):
                e.storm_grounded = False
                e.storm_spot = None
                if e.dock_id is None and e.order == "idle":
                    e.guard_pos = (e.x, e.y)     # lifts off and hovers on the spot
        # schedule the next one
        self.storm_k += 1
        self.storm_start = storm_start_after(self.seed, self.storm_k, self.storm_end)
        self.storm_end = self.storm_start + data.STORM_DURATION
        self.storm_warned = False
        if self.fog_of_war:
            self._update_fog()

    # ------------------------------------------------------------------
    # aircraft
    # ------------------------------------------------------------------
    def _aircraft_on_ground(self, u) -> bool:
        """Already down when the storm hits (left alone, no landing roll): on
        a heliport / repair pad (also sinking onto the pad it holds), a
        transport touched down in the field, or any aircraft still at its
        ground height (:meth:`_at_ground_height`: just lifting off a pad or
        the field, or about to touch down)."""
        if u.touchdown:
            return True
        if u.dock_id is not None and u.order in ("rearm", "land", "repair") \
                and self._over_own_pad(u):
            return True
        return self._at_ground_height(u)

    def _over_own_pad(self, u) -> bool:
        """Aircraft ``u`` is over the pad it holds (``dock_id``)."""
        pad = self.get(u.dock_id) if u.dock_id is not None else None
        if pad is None or not pad.alive or pad.kind != "building":
            return False
        px, py = pad.pad_point_for(u)
        return math.hypot(px - u.x, py - u.y) <= 2.0

    @staticmethod
    def _at_ground_height(u) -> bool:
        """Aircraft ``u`` is physically on the ground: at most
        ``STORM_GROUND_EPS`` above ``LANDED_ALTITUDE`` / ``PAD_ALTITUDE``;
        with a vehicle on the sling within ``STORM_GROUND_EPS`` of the
        set-down height ``CARRY_HANG_Z + 2`` (the vehicle on the ground - not
        an Atlas hovering low over a vehicle it is hooking or lifting)."""
        if u.carried is not None:
            return abs(u.z - (data.CARRY_HANG_Z + 2)) <= STORM_GROUND_EPS
        return u.z <= max(data.LANDED_ALTITUDE, data.PAD_ALTITUDE) + STORM_GROUND_EPS

    def _storm_landing_spot(self, u, taken: Sequence[Tuple[float, float]],
                            at: Optional[Tuple[float, float]] = None
                            ) -> Optional[Tuple[float, float]]:
        """Nearest free spot for aircraft ``u`` to come down on: passable
        ground (no water / cliff), no building, not burning, no ground unit
        and away from the other aircraft coming down (``taken``); with a
        vehicle on the sling also room to set the vehicle down beside it
        (:meth:`_beside_spot`).  None within ``STORM_LAND_SEARCH_TILES``."""
        x, y = self.clamp_point(*(at if at is not None else (u.x, u.y)))
        sep = max(1.2 * TILE, 2.3 * u.radius)
        tx, ty = int(x // TILE), int(y // TILE)
        v = u.carried
        avoid = [(sx, sy, u.radius) for sx, sy in taken]

        def ok(rx: int, ry: int, cx: float, cy: float) -> bool:
            if not self._storm_ground_ok(rx, ry):
                return False
            for sx, sy in taken:
                if math.hypot(sx - cx, sy - cy) < sep:
                    return False
            if not self._spot_free(cx, cy, u):
                return False
            return v is None or self._beside_spot(cx, cy, u, v, avoid) is not None

        if ok(tx, ty, x, y):
            return (x, y)
        for r in range(1, STORM_LAND_SEARCH_TILES + 1):
            ring = []
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    if max(abs(ox), abs(oy)) != r:
                        continue
                    cx, cy = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                    ring.append(((cx - x) ** 2 + (cy - y) ** 2, tx + ox, ty + oy, cx, cy))
            ring.sort()
            for _d, rx, ry, cx, cy in ring:
                if ok(rx, ry, cx, cy):
                    return (cx, cy)
        return None

    def nearest_land_drop(self, x: float, y: float,
                          max_tiles: int = STORM_LAND_SEARCH_TILES
                          ) -> Optional[Tuple[float, float]]:
        """Centre (px) of the nearest tile within ``max_tiles`` of (x, y)
        where an aircraft can come down / set a vehicle down (section 47):
        ground as in :meth:`_storm_ground_ok` (land, no deck, no building,
        no fire).  Units standing there are not checked (:meth:`cmd_unload`
        finds a free spot around it).  None: open water all around - the AI
        uses it so a drop or a storm landing never targets the sea."""
        x, y = self.clamp_point(x, y)
        tx, ty = int(x // TILE), int(y // TILE)
        if self._storm_ground_ok(tx, ty):
            return ((tx + 0.5) * TILE, (ty + 0.5) * TILE)
        for r in range(1, int(max_tiles) + 1):
            best = None
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    if max(abs(ox), abs(oy)) != r:
                        continue
                    cx, cy = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                    d = (cx - x) ** 2 + (cy - y) ** 2
                    if (best is None or (d, oy, ox) < best[0]) \
                            and self._storm_ground_ok(tx + ox, ty + oy):
                        best = ((d, oy, ox), cx, cy)
            if best is not None:
                return (best[1], best[2])
        return None

    def _storm_ground_ok(self, rx: int, ry: int) -> bool:
        """Tile (rx, ry) can take an aircraft / a vehicle coming down in the
        storm: on the map, passable (no water / cliff), no bridge deck (it
        may fall, section 32), no building, no fire."""
        if not self.map.in_bounds(rx, ry) or not self.pf.passable(rx, ry):
            return False
        if getattr(self, "bridges", None) and self.map.bridge_at(rx, ry) is not None:
            return False
        return not self.building_grid[ry * self.map.width + rx] and not self.pf.burning(rx, ry)

    def _beside_spot(self, x: float, y: float, u, v,
                     avoid: Sequence[Tuple[float, float, float]] = ()
                     ) -> Optional[Tuple[float, float]]:
        """Nearest free tile centre for unit ``v`` to stand on BESIDE unit
        ``u`` at (x, y): the two do not overlap (at least ``u.radius +
        v.radius`` apart), behind ``u`` first; ground as in
        :meth:`_storm_ground_ok`, no ground unit, clear of the other aircraft
        on / coming down to the ground (``avoid``: (x, y, radius)).  None
        within ``STORM_SLING_SEARCH_TILES``.  Used for a sling vehicle set
        down by an aircraft forced down in the storm (and, the other way
        round, for the aircraft when the vehicle took the spot)."""
        need = u.radius + v.radius
        tx, ty = int(x // TILE), int(y // TILE)
        back = u.angle + math.pi
        for r in range(1, STORM_SLING_SEARCH_TILES + 1):
            ring = []
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    if max(abs(ox), abs(oy)) != r:
                        continue
                    cx, cy = (tx + ox + 0.5) * TILE, (ty + oy + 0.5) * TILE
                    d = math.hypot(cx - x, cy - y)
                    if d < need:
                        continue
                    turn = abs((math.atan2(cy - y, cx - x) - back + math.pi)
                               % (2.0 * math.pi) - math.pi)
                    ring.append((round(d, 3), round(turn, 6), tx + ox, ty + oy, cx, cy))
            ring.sort()
            for _d, _t, rx, ry, cx, cy in ring:
                if not self._storm_ground_ok(rx, ry):
                    continue
                if any(math.hypot(ax - cx, ay - cy) < ar + v.radius for ax, ay, ar in avoid):
                    continue
                if self._spot_free(cx, cy, v):
                    return (cx, cy)
        return None

    def _grounded_aircraft(self, skip) -> List[Tuple[float, float, float]]:
        """(x, y, radius) of every aircraft held on the ground off a pad by
        the storm (at its landing spot when still coming down), except
        ``skip``."""
        out = []
        for e in self.entities.values():
            if (e is skip or e.kind != "unit" or not e.alive or not e.is_air
                    or e.carried_by is not None or e.dock_id is not None
                    or not getattr(e, "storm_grounded", False)):
                continue
            px, py = e.storm_spot if e.storm_spot is not None else (e.x, e.y)
            out.append((px, py, e.radius))
        return out

    def storm_set_down(self, u) -> bool:
        """Aircraft ``u`` held on the ground by the storm (a forced landing
        touching down, a transport unloading in the field) sets vehicle
        ``u.carried`` down BESIDE itself (:meth:`_beside_spot`): the two
        never share a spot.  False (the vehicle stays on the sling) when the
        ground around it has no room for the vehicle."""
        v = u.carried
        if v is None:
            return False
        spot = self._beside_spot(u.x, u.y, u, v, self._grounded_aircraft(u))
        if spot is None:
            return False
        self.set_down(u, spot)
        return True

    def _force_landing(self, u, taken: List[Tuple[float, float]]) -> None:
        """Storm start: aircraft ``u`` is in the air - it drops its order and
        comes down on the nearest free spot (no spot: it crashes)."""
        spot = self._storm_landing_spot(u, taken)
        u.clear_orders(self)            # (gives up a pad / a landing queue)
        u.storm_grounded = True
        if spot is None:
            self.emit("storm_crash", pid=u.owner, id=u.id, role=u.role, x=u.x, y=u.y,
                      landed=False)
            self.kill(u)
            return
        taken.append(spot)
        u.storm_spot = (float(spot[0]), float(spot[1]))
        u.guard_pos = u.storm_spot
        self.emit("storm_landing", pid=u.owner, id=u.id, role=u.role, x=spot[0], y=spot[1])

    def storm_landing_outcome(self, u) -> Tuple[str, float]:
        """Roll for aircraft ``u`` touching down in the storm:
        ``("crash" | "damage" | "safe", damage fraction)``.  Deterministic
        per game, storm and unit."""
        rng = random.Random(f"stormfall:{self.seed}:{self.storm_k}:{u.id}")
        r = rng.random()
        frac = rng.uniform(*data.STORM_DAMAGE_FRAC)
        if r < data.STORM_CRASH_CHANCE:
            return "crash", frac
        if r < data.STORM_CRASH_CHANCE + data.STORM_DAMAGE_CHANCE:
            return "damage", frac
        return "safe", 0.0

    def storm_touchdown(self, u) -> None:
        """(Unit update) a forced landing touches down: roll crash / heavy
        damage / safe.  A vehicle on the sling is set down first, beside the
        aircraft (:meth:`storm_set_down`; damaged in a crash) - with no room
        left there the aircraft flies on to the next spot with room (no roll
        yet), or, with none, keeps the vehicle on the sling; infantry on
        board bail out of a crash, hurt."""
        outcome, frac = self.storm_landing_outcome(u)
        v = u.carried
        if v is not None and not self.storm_set_down(u):
            if outcome == "crash":
                # (the wreck does not stay: the vehicle may stand where it was)
                self.set_down(u, self.drop_spot(u.x, u.y, v, max_radius=STORM_SLING_SEARCH_TILES)
                              or (u.x, u.y))
            else:
                # the ground filled up since the spot was chosen: on to the
                # next one with room for both (not touched down yet: no roll)
                taken = [(x, y) for x, y, _r in self._grounded_aircraft(u)]
                spot = self._storm_landing_spot(u, taken)
                if spot is not None and math.hypot(spot[0] - u.x, spot[1] - u.y) > 1.0:
                    u.storm_spot = (float(spot[0]), float(spot[1]))
                    u.guard_pos = u.storm_spot
                    return
                # nowhere: it sits down with the vehicle still on the sling
        u.storm_spot = None
        if v is not None and outcome == "crash":
            v.hp = max(1.0, v.hp - v.max_hp * frac)
        if outcome == "crash":
            self.emit("storm_crash", pid=u.owner, id=u.id, role=u.role, x=u.x, y=u.y,
                      landed=True)
            if u.passengers:
                riders, u.passengers = u.passengers, []
                self._bail_out(u, riders)
            self.kill(u)
            return
        if outcome == "damage":
            lost = min(u.hp - 1.0, u.max_hp * frac)
            if lost > 0.0:
                u.hp -= lost
            self.emit("storm_damage", pid=u.owner, id=u.id, role=u.role, x=u.x, y=u.y,
                      damage=max(0.0, lost))
        self.emit("landed", pid=u.owner, id=u.id, x=u.x, y=u.y, pad=None, field=True,
                  storm=True)

    def _airworthy(self, units: list) -> list:
        """``units`` without the aircraft the storm holds on the ground; they
        refuse the order with one ``cannot_move`` event per command."""
        if not self.storm_on:
            return units
        held = [u for u in units if getattr(u, "storm_grounded", False)]
        if not held:
            return units
        self.emit("cannot_move", pid=held[0].owner, id=held[0].id, ids=[u.id for u in held],
                  reason=STORM_GROUNDED_REASON)
        return [u for u in units if not getattr(u, "storm_grounded", False)]

    def _storm_ids(self, ids) -> list:
        """:meth:`_airworthy` on unit ids (other ids pass through)."""
        if not self.storm_on:
            return ids
        ids = list(ids) if not isinstance(ids, (int, str)) else [ids]
        held = [self.entities[i] for i in ids
                if i in self.entities and getattr(self.entities[i], "storm_grounded", False)]
        if not held:
            return ids
        self._airworthy(held)
        drop = {u.id for u in held}
        return [i for i in ids if i not in drop]

    def storm_holds_production(self, udef) -> bool:
        """A finished aircraft waits in its queue while the storm rages."""
        return self.storm_on and udef.flying and not udef.storm_immune

    # ------------------------------------------------------------------
    # cruise missiles
    # ------------------------------------------------------------------
    def _scatter_missile(self, p, key: str) -> None:
        """Give cruise missile ``p`` its storm miss: a deterministic random
        offset of up to ``STORM_MISSILE_SCATTER`` x its splash radius (stored
        on the projectile, applied to its aim point)."""
        rmax = data.STORM_MISSILE_SCATTER * p.weapon.splash
        rng = random.Random(f"stormmissile:{self.seed}:{self.storm_k}:{key}")
        ang = rng.uniform(0.0, 2.0 * math.pi)
        r = rmax * math.sqrt(rng.random())
        p.scatter = rmax
        p.aim_dx = math.cos(ang) * r
        p.aim_dy = math.sin(ang) * r
        if p.track_id is None:
            # a point strike: the impact point moves now (clamped to the map)
            ax, ay = p.tx, p.ty
            p.tx, p.ty = self.clamp_point(ax + p.aim_dx, ay + p.aim_dy)
            p.aim_dx, p.aim_dy = p.tx - ax, p.ty - ay

    @staticmethod
    def missile_aim(p) -> Tuple[float, float]:
        """Where missile ``p`` was AIMED (its target point without the storm
        miss): the drawn target mark is centred here."""
        return p.tx - getattr(p, "aim_dx", 0.0), p.ty - getattr(p, "aim_dy", 0.0)


__all__ = ["StormMixin", "storm_times", "storm_start_after", "STORM_GROUNDED_REASON",
           "STORM_RECON_REASON", "STORM_HOLD_TEXT", "STORM_LAND_SEARCH_TILES",
           "STORM_GROUND_EPS", "STORM_SLING_SEARCH_TILES"]
