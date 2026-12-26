"""Bridges: destroyable, rebuildable crossings over water (ARCHITECTURE.md section 32).

``BridgeMixin`` is a base class of :class:`wasteland.world.World` (like
:class:`wasteland.weather.StormMixin`).  The map (generator 2+) supplies the
geometry (``GameMap.bridges``, :class:`wasteland.mapgen.Bridge`); the world
keeps the live state of every bridge in ``World.bridges``, a list of dicts
indexed by the map bridge id::

    {"id", "hp", "max_hp", "state": "intact" | "collapsing" | "destroyed",
     "t" (s until a collapsing deck falls), "progress" (0..1 rebuild of a
     destroyed bridge), "by" (pid of the last damager / rebuilder or None)}

Rules:

* Bridges are neutral: anybody's explosives wear them down, anybody's
  bulldozer repairs or rebuilds them.
* Damage comes from ground blasts only (:meth:`damage_bridges`: shells,
  rockets, bombs, missiles, barrels, oil fireballs, remote charges); splash
  always counts, the direct part only for point fire (attack-ground, bombs,
  missiles).  Bullets / flames do nothing (``data.BRIDGE_WARHEAD_MULT``).
* At 0 hp the deck crumbles for ``BRIDGE_COLLAPSE_DELAY`` s and falls: its
  tiles become WATER (map + path finder), every ground unit on it dies,
  barrels and uranium crates on it sink and paths across it are recomputed.
* A bulldozer (order ``"rebuild_bridge"``) rebuilds a destroyed bridge
  (paid as the work goes on, ``BRIDGE_REBUILD_COST_PER_TILE`` per deck tile)
  or repairs a damaged one; no main building is needed.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from . import data
from .entities import BUILD_REACH_PX, point_rect_dist
from .mapgen import WATER_SURFACE, Bridge
from .settings import TILE

#: bridge height lines (section 48: ``Bridge.high``)
HIGH_BRIDGE_NOTE = "High bridge - ships pass under"
LOW_BRIDGE_NOTE = "Low bridge - blocks ships"


class BridgeMixin:
    """Live bridge state and rules of the :class:`World` (see the module doc)."""

    # ------------------------------------------------------------------
    # state, persistence
    # ------------------------------------------------------------------
    def _make_bridges(self) -> None:
        """Fresh live state from ``self.map.bridges``: a standing deck is
        intact at full hp, a fallen one (WATER tiles) destroyed."""
        m = self.map
        self.bridges: List[dict] = []
        #: (transient) bridge id -> world time of its last "bridge_damaged" event
        self._bridge_ev_t = {}
        for bd in getattr(m, "bridges", ()):
            mx = data.BRIDGE_HP_PER_TILE * max(1, len(bd.tiles))
            ok = m.bridge_intact(bd.id)
            self.bridges.append({"id": bd.id, "hp": mx if ok else 0.0, "max_hp": mx,
                                 "state": "intact" if ok else "destroyed", "t": 0.0,
                                 "progress": 0.0, "by": None})
        #: per player: bridge id -> the bridge dict as that player last saw it
        #: (see :meth:`bridge_known`; saved, so a load reveals nothing)
        self.bridge_memory: List[dict] = [{} for _ in getattr(self, "players", ())]
        #: the look a player who never had eyes on a deck assumes: as generated
        self._bridge_seed = [dict(b) for b in self.bridges]

    def reset_bridges(self) -> None:
        """Rebuild the live bridge state after the map's bridges / tiles were
        edited (tests) and re-read the terrain."""
        self.map.index_bridges()
        self._make_bridges()
        self.refresh_terrain()

    def _sync_bridges(self) -> None:
        """After a direct edit of the map tiles (tests): forget bridges whose
        deck is no longer BRIDGE / WATER and rebuild the live state when it
        disagrees with the tiles."""
        m = self.map
        bridges = getattr(m, "bridges", None)
        if not bridges:
            if getattr(self, "bridges", None):
                self._make_bridges()
            return
        W = m.width
        keep = [bd for bd in bridges
                if all(m.tiles[y * W + x] in WATER_SURFACE for x, y in bd.tiles)]
        stale = len(keep) != len(bridges) or len(self.bridges) != len(keep)
        if len(keep) != len(bridges):
            m.bridges = keep
            m.index_bridges()
        if not stale:
            for b in self.bridges:
                if (b["state"] == "destroyed") == m.bridge_intact(b["id"]):
                    stale = True
                    break
        if stale:
            self._make_bridges()

    def _bridges_to_dict(self) -> List[dict]:
        return [dict(b) for b in self.bridges]

    def _bridge_memory_to_dict(self) -> List[list]:
        """Per player: ``[bridge id, last-seen dict]`` pairs (JSON-safe)."""
        out = []
        if not self.bridges:
            return out
        for mem in self._bridge_mems():
            out.append([[int(bid), dict(snap)] for bid, snap in sorted(mem.items())])
        return out

    def _bridge_memory_from_dict(self, d: dict) -> None:
        """Restore :attr:`bridge_memory` (``d["bridge_memory"]``; old saves:
        none, every unseen deck then looks as generated)."""
        n = len(self.players)
        self.bridge_memory = [{} for _ in range(n)]
        saved = d.get("bridge_memory")
        if not isinstance(saved, list):
            return
        keys = ("id", "hp", "max_hp", "state", "t", "progress", "by")
        for pid, pairs in enumerate(saved[:n]):
            if not isinstance(pairs, list):
                continue
            mem = self.bridge_memory[pid]
            for pair in pairs:
                try:
                    bid, snap = int(pair[0]), pair[1]
                except (TypeError, ValueError, IndexError):
                    continue
                if not (0 <= bid < len(self.bridges)) or not isinstance(snap, dict):
                    continue
                b = dict(self.bridges[bid])
                b.update({k: snap[k] for k in keys if k in snap})
                b["id"] = bid
                if b.get("state") not in ("intact", "collapsing", "destroyed"):
                    b["state"] = "intact"
                mem[bid] = b

    def _bridges_from_dict(self, d: dict) -> None:
        """Restore the saved bridge state (``d["bridges"]``; old saves: the
        map's own state) and re-apply every bridge that is not standing to the
        freshly regenerated map and the path finder."""
        self._make_bridges()
        saved = d.get("bridges")
        if not isinstance(saved, list):
            return
        for b, sb in zip(self.bridges, saved):
            if not isinstance(sb, dict):
                continue
            st = sb.get("state", "intact")
            b["state"] = st if st in ("intact", "collapsing", "destroyed") else "intact"
            b["max_hp"] = float(sb.get("max_hp", b["max_hp"]))
            b["hp"] = max(0.0, min(b["max_hp"], float(sb.get("hp", b["max_hp"]))))
            b["t"] = float(sb.get("t", 0.0))
            b["progress"] = max(0.0, min(1.0, float(sb.get("progress", 0.0))))
            by = sb.get("by")
            b["by"] = int(by) if by is not None else None
            if b["state"] == "destroyed":
                self._set_deck(b["id"], False)
        self._bridge_memory_from_dict(d)

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    def bridge(self, bid) -> Optional[dict]:
        """Live state of bridge ``bid`` (or None)."""
        if bid is None:
            return None
        try:
            bid = int(bid)
        except (TypeError, ValueError):
            return None
        if 0 <= bid < len(self.bridges):
            return self.bridges[bid]
        return None

    def bridge_def(self, bid) -> Bridge:
        """Geometry of bridge ``bid`` (:class:`wasteland.mapgen.Bridge`)."""
        return self.map.bridges[int(bid)]

    def bridge_rect_px(self, bid) -> Tuple[float, float, float, float]:
        """(x, y, w, h) px of the deck of bridge ``bid``."""
        tx, ty, w, h = self.map.bridges[int(bid)].rect_tiles()
        return (tx * TILE, ty * TILE, w * TILE, h * TILE)

    def _bridge_box(self, bid) -> Tuple[float, float, float, float]:
        """(x0, y0, x1, y1) px of the deck (for ``point_rect_dist``)."""
        x, y, w, h = self.bridge_rect_px(bid)
        return (x, y, x + w, y + h)

    def _bridge_dist(self, bid, x: float, y: float) -> float:
        """Distance (px) of the point (x, y) from the deck of bridge ``bid`` (0: on it)."""
        bd = self.map.bridges[int(bid)]
        if not bd.line:
            return point_rect_dist(x, y, *self._bridge_box(bid))
        (ax, ay), (bx, by) = bd.axis()
        ax, ay, bx, by = ax * TILE, ay * TILE, bx * TILE, by * TILE
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        return max(0.0, math.hypot(x - ax - dx * t, y - ay - dy * t) - 0.9 * TILE)

    def bridge_centre(self, bid) -> Tuple[float, float]:
        """Centre (px) of the deck of bridge ``bid``."""
        return self.map.bridges[int(bid)].centre_px()

    def bridge_high(self, bid) -> bool:
        """Do ships pass under bridge ``bid`` (section 48, ``Bridge.high``)?"""
        return bool(getattr(self.map.bridges[int(bid)], "high", False))

    def bridge_height_note(self, bid) -> str:
        """Tooltip / selection line of bridge ``bid``'s height (section 48)."""
        return HIGH_BRIDGE_NOTE if self.bridge_high(bid) else LOW_BRIDGE_NOTE

    def ship_blocked(self, tx: int, ty: int) -> bool:
        """Navigation query for the naval units that come later (section 48):
        :meth:`wasteland.mapgen.GameMap.ship_blocked` on the live map - the
        decks follow :meth:`_set_deck` (collapse / rebuild / load), so a
        fallen low bridge opens the waterway and a rebuilt one closes it."""
        return self.map.ship_blocked(tx, ty)

    def bridge_seen(self, b: dict, pid: int, tx: Optional[int] = None,
                    ty: Optional[int] = None) -> bool:
        """Has player ``pid`` explored the deck of ``b`` (tile (tx, ty) of it,
        else any deck tile; always with the fog off)?"""
        if not self.fog_of_war:
            return True
        if not 0 <= pid < len(self.players):
            return False
        m = self.map
        exp = self.players[pid].explored
        if tx is not None and ty is not None:
            return m.in_bounds(tx, ty) and bool(exp[ty * m.width + tx])
        return any(exp[y * m.width + x] for x, y in m.bridges[b["id"]].tiles)

    def bridge_at(self, x: float, y: float, pid: Optional[int] = None) -> Optional[dict]:
        """The bridge whose deck (standing or fallen) covers the point (x, y)
        px; with ``pid`` only if that player has explored the tile, and as
        that player knows it (:meth:`bridge_known`: last seen under the fog)."""
        if not self.bridges:
            return None
        tx, ty = int(x // TILE), int(y // TILE)
        bd = self.map.bridge_at(tx, ty)
        if bd is None:
            return None
        b = self.bridge(bd.id)
        if b is None or (pid is not None and not self.bridge_seen(b, pid, tx, ty)):
            return None
        return self.bridge_known(b, pid)

    def bridge_visible(self, bid, pid: int) -> bool:
        """Does player ``pid`` see any deck tile of bridge ``bid`` right now
        (always with the fog off)?"""
        if not self.fog_of_war:
            return True
        if not 0 <= pid < len(self.players):
            return False
        m = self.map
        vis = self.players[pid].visible
        W = m.width
        return any(vis[y * W + x] for x, y in m.bridges[int(bid)].tiles)

    def bridge_known(self, b: Optional[dict], pid: Optional[int]) -> Optional[dict]:
        """Bridge ``b`` as player ``pid`` knows it: the live dict while the
        player sees its deck (or the fog is off / ``pid`` is None), else the
        copy taken when the player last had eyes on it (a collapse, damage or
        rebuild in the fog does not leak; never seen: as generated).  Every
        UI decision about a bridge (look, cursor, hover text, order kind)
        goes through this.  Do not modify the returned dict."""
        if b is None or pid is None or not self.fog_of_war:
            return b
        if not 0 <= pid < len(self.players):
            return b
        bid = b["id"]
        if self.bridge_visible(bid, pid):
            return b
        # read-only: the memory is only written by the fog pass
        # (_remember_bridges), so renderer calls never change sim state
        mems = getattr(self, "bridge_memory", None) or ()
        snap = mems[pid].get(bid) if pid < len(mems) else None
        if snap is None:
            seeds = getattr(self, "_bridge_seed", ())
            snap = seeds[bid] if bid < len(seeds) else b
        return snap

    def _bridge_mems(self) -> List[dict]:
        """:attr:`bridge_memory`, one dict per player (grown as needed)."""
        mems = getattr(self, "bridge_memory", None)
        if mems is None:
            mems = self.bridge_memory = []
        while len(mems) < len(self.players):
            mems.append({})
        return mems

    def _remember_bridges(self) -> None:
        """After the fog pass: every player's memory of the decks they see."""
        if not self.bridges or not self.fog_of_war:
            return
        mems = self._bridge_mems()
        m = self.map
        W = m.width
        defs = m.bridges
        for pid, p in enumerate(self.players):
            vis = p.visible
            mem = mems[pid]
            for b in self.bridges:
                if any(vis[y * W + x] for x, y in defs[b["id"]].tiles):
                    mem[b["id"]] = dict(b)

    @staticmethod
    def bridge_standing(b: Optional[dict]) -> bool:
        """Is the deck of ``b`` intact (not crumbling, not fallen)?"""
        return b is not None and b["state"] == "intact"

    @staticmethod
    def bridge_needs_work(b: Optional[dict]) -> bool:
        """Can a bulldozer work on ``b``: destroyed (rebuild) or standing and
        damaged (repair)?"""
        if b is None:
            return False
        if b["state"] == "destroyed":
            return True
        return b["state"] == "intact" and b["hp"] < b["max_hp"] - 1e-6

    @staticmethod
    def can_work_bridge(u) -> bool:
        """Can unit ``u`` rebuild / repair bridges (a bulldozer, not in
        tanker mode)?"""
        if u is None or u.kind != "unit" or not u.alive or u.is_air:
            return False
        d = u.defn
        return bool(d.can_build and d.building_repair_rate > 0 and not u.tanker)

    def bridge_rebuild_cost(self, bid) -> float:
        """Oil a full rebuild of bridge ``bid`` costs."""
        return data.BRIDGE_REBUILD_COST_PER_TILE * len(self.map.bridges[int(bid)].tiles)

    def terrain_comp_at(self, x: float, y: float) -> int:
        """Terrain-only ground component (buildings / walls ignored) of the
        point (x, y) px, or of the nearest land tile within 3 tiles; 0:
        none.  Two points with different labels are cut apart by water /
        cliffs (e.g. a fallen bridge), not by anything built."""
        pf = self.pf
        tx, ty = int(x // TILE), int(y // TILE)
        c = pf.terrain_component(tx, ty)
        if c:
            return c
        for r in range(1, 4):
            best, bd = 0, 1e18
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    if max(abs(ox), abs(oy)) != r:
                        continue
                    c = pf.terrain_component(tx + ox, ty + oy)
                    if c and ox * ox + oy * oy < bd:
                        best, bd = c, ox * ox + oy * oy
            if best:
                return best
        return 0

    # ------------------------------------------------------------------
    # land masses (section 47: Lakes / Islands)
    # ------------------------------------------------------------------
    def _hq_spots(self) -> dict:
        """pid -> (x, y) px of the player's main building (the lowest id of
        the living ones, finished or not); cached per tick."""
        c = getattr(self, "_hq_spot_cache", None)
        if c is not None and c[0] == self.tick:
            return c[1]
        spots: dict = {}
        for e in self.entities.values():
            if e.kind == "building" and e.role == "main_building" and e.alive:
                old = spots.get(e.owner)
                if old is None or e.id < old[0]:
                    spots[e.owner] = (e.id, e.x, e.y)
        out = {pid: (x, y) for pid, (_i, x, y) in spots.items()}
        self._hq_spot_cache = (self.tick, out)
        return out

    def land_comp_of(self, pid: int) -> int:
        """Terrain component (:meth:`terrain_comp_at`) of player ``pid``'s
        home: under its main building (terrain labels ignore buildings),
        else at its start position.  0: unknown."""
        spot = self._hq_spots().get(pid)
        if spot is None:
            starts = self.map.start_positions
            if not 0 <= pid < len(starts):
                return 0
            sx, sy = starts[pid]
            spot = ((sx + 1.5) * TILE, (sy + 1.5) * TILE)
        return self.terrain_comp_at(spot[0], spot[1])

    def land_split(self) -> bool:
        """Are two players still in the game on different land (water or a
        fallen bridge between their homes)?  Cached on the terrain
        components, the defeated flags and the main building spots."""
        alive = tuple(p.id for p in self.players if not p.defeated)
        spots = self._hq_spots()
        key = (self.pf.tcomp_version, alive, tuple(spots.get(pid) for pid in alive))
        c = getattr(self, "_land_split_cache", None)
        if c is not None and c[0] == key and c[1] is self.pf:
            return c[2]
        comps = {self.land_comp_of(pid) for pid in alive}
        comps.discard(0)
        split = len(comps) > 1
        self._land_split_cache = (key, self.pf, split)
        return split

    def _potential_labels(self) -> List[int]:
        """Component labels of the terrain with every bridge deck (standing
        or fallen) counted as land; derived from the static terrain, rebuilt
        only when the whole terrain is re-read (``pf.static_version``)."""
        pf = self.pf
        c = getattr(self, "_potential_cache", None)
        if c is not None and c[0] is pf and c[1] == pf.static_version:
            return c[2]
        grid = bytearray(pf.static)
        for bd in getattr(self.map, "bridges", None) or ():
            for tx, ty in bd.tiles:
                if 0 <= tx < pf.width and 0 <= ty < pf.height:
                    grid[pf.index(tx, ty)] = 1
        labels = pf._label(grid)
        self._potential_cache = (pf, pf.static_version, labels)
        return labels

    def potential_comp_at(self, x: float, y: float) -> int:
        """Like :meth:`terrain_comp_at` but on the land a rebuilt bridge
        could join: every deck, standing or fallen, counts as land.  Two
        points with different labels are cut apart by real water (an
        Islands map: only a transport helicopter gets across); equal labels
        with different :meth:`terrain_comp_at` mean a fallen bridge."""
        labels = self._potential_labels()
        pf = self.pf
        W, H = pf.width, pf.height
        tx, ty = int(x // TILE), int(y // TILE)
        if 0 <= tx < W and 0 <= ty < H:
            c = labels[pf.index(tx, ty)]
            if c:
                return c
        for r in range(1, 4):
            best, bd = 0, 1e18
            for oy in range(-r, r + 1):
                for ox in range(-r, r + 1):
                    if max(abs(ox), abs(oy)) != r:
                        continue
                    nx, ny = tx + ox, ty + oy
                    if not (0 <= nx < W and 0 <= ny < H):
                        continue
                    c = labels[pf.index(nx, ny)]
                    if c and ox * ox + oy * oy < bd:
                        best, bd = c, ox * ox + oy * oy
            if best:
                return best
        return 0

    def bridge_on_tile(self, tx: int, ty: int) -> bool:
        """Is tile (tx, ty) a bridge deck (standing or not)?  Aircraft never
        land / set vehicles down there."""
        return bool(self.bridges) and self.map.bridge_at(tx, ty) is not None

    # ------------------------------------------------------------------
    # damage and collapse
    # ------------------------------------------------------------------
    def damage_bridges(self, x: float, y: float, radius: float, dmg: float, warhead: str,
                       pid: Optional[int], direct: bool = False, falloff: float = 1.0) -> None:
        """A ground blast of ``dmg`` (``warhead``) at (x, y): every standing
        bridge whose deck lies within ``radius`` px takes the splash (linear
        falloff x ``falloff``); ``direct`` (point fire) also counts a hit on
        the deck itself without splash.  ``pid`` gets the credit."""
        if not self.bridges or dmg <= 0.0:
            return
        mult = data.bridge_damage_multiplier(warhead)
        if mult <= 0.0:
            return
        reach = max(0.0, radius)
        for b in self.bridges:
            if b["state"] != "intact":
                continue
            x0, y0, x1, y1 = self._bridge_box(b["id"])
            if x < x0 - reach - 1 or x > x1 + reach + 1 or y < y0 - reach - 1 or y > y1 + reach + 1:
                continue
            d = self._bridge_dist(b["id"], x, y)
            f = 0.0
            if direct and d <= 2.0:
                f = 1.0
            elif reach > 0.0 and d <= reach:
                f = max(0.0, 1.0 - falloff * d / reach)
            if f <= 0.0:
                continue
            self._hurt_bridge(b, dmg * f * mult, pid)

    def _hurt_bridge(self, b: dict, amount: float, pid: Optional[int]) -> None:
        if amount <= 0.0 or b["state"] != "intact":
            return
        b["hp"] = max(0.0, b["hp"] - amount)
        if pid is not None:
            b["by"] = int(pid)
        cx, cy = self.bridge_centre(b["id"])
        last = self._bridge_ev_t.get(b["id"], -1e9)
        down = b["hp"] <= 0.0
        if down or self.time - last >= data.BRIDGE_DAMAGED_EVENT_GAP:
            self._bridge_ev_t[b["id"]] = self.time
            self.emit("bridge_damaged", id=b["id"], x=cx, y=cy, hp=b["hp"],
                      max_hp=b["max_hp"], by=b["by"])
        if down:
            b["state"] = "collapsing"
            b["t"] = data.BRIDGE_COLLAPSE_DELAY
            b["progress"] = 0.0

    def _update_bridges(self, dt: float) -> None:
        """Count down crumbling decks; they fall when the time is up."""
        for b in self.bridges:
            if b["state"] == "collapsing":
                b["t"] -= dt
                if b["t"] <= 0.0:
                    self._collapse_bridge(b)

    def _set_deck(self, bid: int, ok: bool) -> List[Tuple[int, int]]:
        """Stand / drop the deck tiles on the map, in the path finder and the
        speed table.  Returns the deck tiles."""
        m = self.map
        bd = m.bridges[bid]
        m.set_bridge_intact(bid, ok)
        W = m.width
        for tx, ty in bd.tiles:
            self.pf.set_terrain(tx, ty, ok)
            self.npf.set_terrain(tx, ty, not m.ship_blocked(tx, ty))    # ships (section 49)
            self._speed[ty * W + tx] = m.speed_mult(tx, ty)
        # a rig / refinery dock may have stood on the deck (or may move back
        # off a makeshift spot): never leave a dock on the water
        self._refresh_docks()
        return list(bd.tiles)

    def _collapse_bridge(self, b: dict) -> None:
        """The deck of ``b`` falls into the water: tiles to WATER, ground
        units on it die, barrels / uranium crates sink, paths across it are
        recomputed."""
        bid = b["id"]
        deck = set(self._set_deck(bid, False))
        b["state"] = "destroyed"
        b["hp"] = 0.0
        b["t"] = 0.0
        b["progress"] = 0.0
        by = b["by"]
        if self._active_search is not None:
            # its endpoints were chosen with the bridge standing
            self._active_search[2].abandon()
        x0, y0, x1, y1 = self._bridge_box(bid)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        killed = 0
        reach = math.hypot(x1 - x0, y1 - y0) / 2.0 + TILE
        for e in self.entities_in_radius(cx, cy, reach):
            if (e.kind != "unit" or not e.alive or e.air_layer or e.is_air
                    or e.carried_by is not None or e.defn.is_object):
                continue
            if (int(e.x // TILE), int(e.y // TILE)) in deck:
                self.kill(e, by, None, blast=False)
                killed += 1
        if self.barrels:
            self.barrels = [br for br in self.barrels
                            if (int(br["x"] // TILE), int(br["y"] // TILE)) not in deck]
        drops = getattr(self, "uranium_drops", None)
        if drops:
            # uranium crates on the deck sink with it (section 46)
            for c in [c for c in drops if (int(c["x"] // TILE), int(c["y"] // TILE)) in deck]:
                drops.remove(c)
                self.emit("uranium_lost", pid=None, id=None, x=c["x"], y=c["y"], drop=c["id"])
        self._repath_through(deck)
        if by is not None and 0 <= by < len(self.players):
            st = self.players[by].stats
            st["bridges_destroyed"] = st.get("bridges_destroyed", 0) + 1
        bd = self.map.bridges[bid]
        self.emit("bridge_destroyed", id=bid, x=cx, y=cy, x0=x0, y0=y0, x1=x1, y1=y1,
                  horizontal=bd.horizontal, by=by, killed=killed)

    def _restore_bridge(self, b: dict, by: Optional[int] = None) -> None:
        """The rebuilt deck of ``b`` stands again (full hp)."""
        self._set_deck(b["id"], True)
        b["state"] = "intact"
        b["hp"] = b["max_hp"]
        b["t"] = 0.0
        b["progress"] = 0.0
        if by is not None:
            b["by"] = int(by)
        cx, cy = self.bridge_centre(b["id"])
        self.emit("bridge_rebuilt", id=b["id"], x=cx, y=cy, by=by)

    # ------------------------------------------------------------------
    # bulldozers: rebuild / repair
    # ------------------------------------------------------------------
    def cmd_rebuild_bridge(self, ids, bid) -> int:
        """Send bulldozers to rebuild the destroyed bridge ``bid`` or repair
        it when it stands damaged (order ``"rebuild_bridge"``).  Dozers that
        cannot reach either end get one ``cannot_build`` notice.  Returns the
        number of bulldozers sent."""
        b = self.bridge(bid)
        if not self.bridge_needs_work(b):
            return 0
        n = 0
        refused = []
        for u in self._units(ids):
            if not self.can_work_bridge(u):
                continue
            if self.bridge_work_spot(b, u, 0) is None and not self._at_bridge(b, u):
                refused.append(u)
                continue
            u.clear_orders(self)
            u.order = "rebuild_bridge"
            u.bridge_id = b["id"]
            u.fix_state = "to_site"
            u.tries = 0
            n += 1
        if refused:
            self.emit("cannot_build", pid=refused[0].owner, reason="Bridge unreachable")
        return n

    def _at_bridge(self, b: dict, u) -> bool:
        """Is ``u`` within working reach of the deck of ``b``?"""
        return self._bridge_dist(b["id"], u.x, u.y) <= BUILD_REACH_PX

    def bridge_work_spot(self, b: dict, u, attempt: int = 0) -> Optional[Tuple[float, float]]:
        """Centre (px) of a free passable land tile next to the deck of ``b``
        that bulldozer ``u`` can reach (its own ground component), nearest
        first; ``attempt`` picks the next candidates after failed approaches.
        None: neither end is reachable."""
        pf = self.pf
        tx, ty, w, h = self.map.bridges[b["id"]].rect_tiles()
        ut = (int(u.x // TILE), int(u.y // TILE))
        comp = pf.component(*ut)
        if not comp:
            near = pf.nearest_passable(ut[0], ut[1], max_radius=4)
            comp = pf.component(*near) if near is not None else 0
        if not comp:
            return None
        deck = set(self.map.bridges[b["id"]].tiles)
        angled = self.map.bridges[b["id"]].line is not None
        cands = []
        for y in range(ty - 1, ty + h + 1):
            for x in range(tx - 1, tx + w + 1):
                if (x, y) in deck or (not angled and tx <= x < tx + w and ty <= y < ty + h):
                    continue
                if not pf.passable(x, y) or pf.component(x, y) != comp:
                    continue
                cx, cy = (x + 0.5) * TILE, (y + 0.5) * TILE
                if angled and self._bridge_dist(b["id"], cx, cy) > 0.9 * TILE:
                    continue
                cands.append((round((cx - u.x) ** 2 + (cy - u.y) ** 2, 3), x, y, cx, cy))
        if not cands:
            return None
        cands.sort()
        _d, _x, _y, cx, cy = cands[int(attempt) % len(cands)]
        return (cx, cy)

    def bridge_work_step(self, b: dict, u, dt: float) -> bool:
        """Bulldozer ``u`` works ``dt`` s on ``b``: rebuild progress (destroyed)
        or hp (standing, damaged), paying its owner's oil as it goes.  False:
        no oil left (the work stops)."""
        p = self.players[u.owner]
        n = max(1, len(self.map.bridges[b["id"]].tiles))
        if b["state"] == "destroyed":
            dp = min(dt / (data.BRIDGE_REBUILD_TIME_PER_TILE * n), 1.0 - b["progress"])
            if dp > 0.0:
                cost = data.BRIDGE_REBUILD_COST_PER_TILE * n * dp
                if cost > p.oil:
                    if p.oil <= 1e-9:
                        return False
                    dp *= p.oil / cost
                    cost = p.oil
                p.oil -= cost
                b["progress"] = min(1.0, b["progress"] + dp)
                b["by"] = u.owner
            u.last_fire = self.time
            if b["progress"] >= 1.0 - 1e-9:
                self._restore_bridge(b, u.owner)
            return True
        if b["state"] != "intact":
            return True
        gain = min(data.BRIDGE_REPAIR_RATE * dt, b["max_hp"] - b["hp"])
        if gain <= 0.0:
            return True
        per_hp = (data.BRIDGE_REPAIR_COST * data.BRIDGE_REBUILD_COST_PER_TILE * n
                  / max(1.0, b["max_hp"]))
        cost = gain * per_hp
        if cost > p.oil:
            if p.oil <= 1e-9:
                return False
            gain = p.oil / per_hp if per_hp > 0 else gain
            cost = p.oil
        p.oil -= cost
        b["hp"] = min(b["max_hp"], b["hp"] + gain)
        u.last_fire = self.time
        if b["hp"] >= b["max_hp"] - 1e-6:
            b["hp"] = b["max_hp"]
            cx, cy = self.bridge_centre(b["id"])
            self.emit("bridge_repaired", id=b["id"], x=cx, y=cy, by=u.owner)
        return True
