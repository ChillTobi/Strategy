# Wasteland Command — architecture contract

A post-apocalyptic real-time strategy game in the spirit of classic 90s RTS
games, written in Python 3.10+ with **pygame-ce** (`import pygame`; code must
also work with plain `pygame` 2.x — avoid pygame-ce-only APIs, or guard them).
No other third-party dependencies (no numpy).

Run: `python main.py`. Tests: `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -m pytest -q`.

This document is the **contract** between modules. Names, signatures and
attribute names below are binding. If you own a module, implement exactly this
API (you may add more). If you consume a module, rely only on what is written
here. `wasteland/settings.py` and `wasteland/data.py` already exist and are
shared, read-only for module authors (append-only additions are allowed only if
absolutely necessary and must be mentioned in your final report).

## 0. Conventions

* World coordinates are floats in **world pixels**; `TILE = 32` px per tile.
  `+x` east, `+y` south (screen down). Tile `(tx, ty)` covers
  `[tx*TILE, (tx+1)*TILE) x [ty*TILE, (ty+1)*TILE)`.
* Angles are radians, `math.atan2(dy, dx)` convention: 0 = east,
  `pi/2` = south (down the screen).
* Height: world `z` (px, up). Projection to the screen (see `settings.HEIGHT_SCALE`):
  `screen_x = x - cam.x + view.x`, `screen_y = y - z*HEIGHT_SCALE - cam.y + view.y`.
  The view is the classic top-down 2D view; 3D comes from pre-rendered,
  lit 3D models, height-shaded terrain, extruded ruins/mountains and shadows.
* Fixed-step simulation: `World.update(SIM_DT)` is called `SIM_HZ` (30) times per
  second; rendering runs at up to `FPS` and never mutates the world.
* Deterministic simulation: use `world.rng` (a `random.Random`) inside the
  simulation, never the global `random`.
* Player 0 is the human, players 1..N-1 (N = 2..6) are AIs in a free-for-all
  (section 26: everyone is hostile to everyone, `owner != pid`).
  `world.players[i].id == i`.
* Everything that must survive save/load lives in the World / AI and is
  serialised by their `to_dict()`/`from_dict()` (JSON-safe types only).

## 1. Package layout and ownership

```
main.py                         entry point -> wasteland.app.main()
wasteland/settings.py           (shared) constants + UserSettings
wasteland/data.py               (shared) factions, weapons, units, buildings
wasteland/mapgen.py             [MAP]    GameMap + procedural generation
wasteland/mapfair.py            [MAP]    fairness score of a map (section 109)
wasteland/mapthemes.py          [MAP]    map themes, routes between the bases (section 109)
wasteland/mapscenery.py         [MAP]    dunes, dead forests, wreck fields (section 109)
wasteland/terrain.py            [MAP]    TerrainRenderer: terrain, ruins, fog, minimap
wasteland/pathfinding.py        [SIM]    A* on the tile grid
wasteland/entities.py           [SIM]    Entity / Unit / Building / Projectile behaviour
wasteland/world.py              [SIM]    World, Player, commands, events, save data
wasteland/render3d.py           [GFX]    tiny software 3D renderer (flat-shaded polygons)
wasteland/models.py             [GFX]    3D model definitions for every unit/building
wasteland/sprites.py            [GFX]    SpriteBank: cached pre-rendered rotations + icons
wasteland/effects.py            [GFX]    Effects: explosions, muzzle flashes, smoke, tracers
wasteland/view.py               [GFX]    WorldRenderer: draws the battlefield
wasteland/ai.py                 [AI]     AIController
wasteland/app.py                [APP]    App: window, scene stack, main loop
wasteland/camera.py             [APP]    Camera
wasteland/hud.py                [APP]    Sidebar (minimap, oil, energy, build/production)
wasteland/input.py              [APP]    selection, commands, placement mode (GameScene input)
wasteland/menus.py              [APP]    main menu, new game, pause, settings, save/load
wasteland/saveload.py           [APP]    save/load files
wasteland/sound.py              [APP]    synthesised sound effects (optional audio)
wasteland/ui_widgets.py         [APP]    Button, Slider, Toggle, Dropdown, fonts, theme
tests/test_*.py                 each owner adds tests for their modules
```

## 2. Shared data (`data.py`) — already written

`unit_def(faction, role) -> UnitDef`, `building_def(faction, role) -> BuildingDef`,
`WEAPONS[id] -> WeaponDef`, `damage_multiplier(warhead, armor)`,
`FACTIONS`, `UNIT_ROLES`, `BUILDING_ROLES`, `CONSTRUCTION_MENU`, tuning constants
(`STARTING_OIL`, `OIL_FIELD_RESERVE`, `HARVEST_LOAD_RATE`, `HARVEST_UNLOAD_RATE`,
`LOW_POWER_PRODUCTION_FACTOR`, `MAX_QUEUE`, `HELI_ALTITUDE`, `AI_INCOME_MULT`).
Model key for any def: `defn.model == f"{faction}_{role}"`.
The content update (com station, repair station, cannon / flak tower, rocket
truck, heavy helicopter) added roles and fields: see **section 9**.
Feature update 3 (economy, air, infantry, armour): **section 10**.  The
faction update made the factions asymmetric (`UnitDef` / `BuildingDef` /
`UpgradeDef.available`, `construction_menu(faction)`, flamethrower, catapult
truck, napalm, cruise missile launcher, burning fields): **section 11**.

## 3. MAP — `mapgen.py`

```python
# tile type ids
SAND, DIRT, ROCK, ROAD, RUBBLE, WATER, MOUNTAIN, RUIN, OIL = range(9)
TILE_NAMES: dict[int, str]

class OilField:
    id: int
    cx: int; cy: int                # centre tile
    tiles: list[tuple[int, int]]    # tiles of type OIL belonging to this field
    reserve: float                  # remaining oil (starts at data.OIL_FIELD_RESERVE)

class Ruin:                         # a destroyed city building, drawn extruded in 3D
    tx: int; ty: int; w: int; h: int  # tile rect (all tiles are RUIN type)
    height: float                   # px of world z for the tallest part
    style: int                      # visual variant seed
    # (any extra fields you need for rendering)

class GameMap:
    width: int; height: int         # in tiles
    seed: int
    tiles: bytearray                # width*height tile ids, index ty*width+tx
    heights: list[float]            # width*height terrain elevation (px, for shading)
    oil_fields: list[OilField]
    ruins: list[Ruin]
    start_positions: list[tuple[int, int]]  # top-left tile of a guaranteed free 3x3
                                    # main-building area, one per player (index = player id)

    num_players: int; resources: str; map_type: str   # generation parameters (section 25)

    @classmethod
    def generate(cls, seed: int, size: int, num_players: int = 2,
                 resources: str = "mid", map_type: str = "mixed") -> "GameMap"
    def in_bounds(self, tx, ty) -> bool
    def tile(self, tx, ty) -> int   # out of bounds -> MOUNTAIN
    def ground_passable(self, tx, ty) -> bool   # terrain only (no buildings)
    def buildable(self, tx, ty) -> bool  # SAND/DIRT/ROCK/ROAD/RUBBLE (not OIL)
    def speed_mult(self, tx, ty) -> float  # ROAD 1.15, SAND 0.9, RUBBLE 0.75, else 1.0
    def field_at(self, tx, ty) -> OilField | None  # field owning an OIL tile
    def to_dict(self) -> dict       # {"seed","size","num_players","resources","map_type",
                                    #  "reserves":[...],"capacities":[...]} (map is regenerated)
    @classmethod
    def from_dict(cls, d) -> "GameMap"
```

Generation must be **deterministic** for `(seed, size, num_players, resources, map_type)`
(use `random.Random(seed)`),
must look post-apocalyptic (desert, rocky ground, dirt, cracked roads, destroyed
cities = ruin clusters + rubble + roads, lakes, mountain ridges), and guarantee:
start positions in opposite corners for 2 players, the four corners for 4, a fair ring
around the centre for 3, 5 or 6 (section 25) (≥ 6 tiles from edges), a buildable 3x3
plus ~10x10 of mostly buildable land around each start, two oil fields
(each ≥ 4 OIL tiles, at least 2x2 contiguous so a 2x2 oil rig fits fully on OIL)
within ~6–14 tiles of each start, 2–4 extra fields mid-map, and that all starts
and all oil fields are mutually reachable by ground (flood fill; carve passes if needed).
Oil rig placement rule (enforced by SIM): footprint 2x2 tiles, **all** 4 tiles
must be OIL tiles of the same field.

## 4. MAP — `terrain.py`

```python
class TerrainRenderer:
    def __init__(self, game_map: GameMap)
    def draw(self, surf, cam_x: float, cam_y: float, view_rect: pygame.Rect) -> None
        # draws ground for the visible area; chunked + cached (e.g. 512px chunks)
    def draw_ruins(self, surf, cam_x, cam_y, view_rect) -> None
        # extruded 3D ruins / mountain faces that stick up (drawn after ground,
        # before units; simple approach acceptable: ruins baked into the chunks)
    def draw_fog(self, surf, cam_x, cam_y, view_rect, player) -> None
        # player.explored / player.visible (bytearrays, 1 byte per tile):
        # unexplored = black, explored-but-not-visible = darkened. Soft edges.
    def minimap_base(self, size: int) -> pygame.Surface   # cached terrain thumbnail
    def oil_field_changed(self, field_id: int) -> None    # optional: e.g. dried up visuals
```

`terrain.py` must not import from `world.py`/`entities.py` (use duck typing for `player`).

## 5. SIM — `world.py`, `entities.py`, `pathfinding.py`

### Player
```python
class Player:
    id: int; faction: str; color: tuple; is_ai: bool
    difficulty: str | None     # AI difficulty, None for the human (section 26)
    @property label -> str     # "You" / "AI 3 (Hard)"; @property number -> id + 1
    oil: float
    power_produced: int; power_consumed: int   # recomputed every tick
    explored: bytearray; visible: bytearray    # width*height, 0/1
    defeated: bool
    stats: dict   # "units_built","units_lost","units_killed","buildings_built","buildings_lost","oil_harvested"
    @property low_power -> bool  # power_consumed > power_produced
    @property power_ratio -> float
```

### World
```python
class World:
    def __init__(self, seed: int, map_size: str = "medium",
                 human_faction: str = "coalition", difficulty: str = "normal",
                 fog_of_war: bool = True, _empty: bool = False, _map=None,
                 resources="mid", players=None, map_type="mixed", weather="clear")
        # creates GameMap (num_players = len(players)), the players of the slot
        # list (section 26; None = 2 players: human = player 0, AI = other faction),
        # places each main building (completed) at its start position, data.START_UNITS (bulldozer + buggy)
        # next to it, STARTING_OIL each; reveals around the start.
    map: GameMap
    players: list[Player]
    entities: dict[int, Entity]          # alive entities by id
    projectiles: list[Projectile]
    time: float; tick: int
    rng: random.Random
    difficulty: str; fog_of_war: bool   # difficulty: the hardest AI's (legacy summary)
    winner: int | None                   # player id once the game is decided
    building_grid: list[int]             # width*height, entity id of building on tile or 0

    def update(self, dt: float) -> None
    def drain_events(self) -> list[dict]

    # queries
    def get(self, eid) -> Entity | None
    def units_of(self, pid) -> list[Unit]; def buildings_of(self, pid) -> list[Building]
    def entity_at(self, x, y, pid_filter=None) -> Entity | None   # topmost at world point
        # (aircraft at their drawn position, ground units, then buildings incl.
        #  the part of their sprite above the footprint: world.BUILDING_RISE)
    def units_in_rect(self, rect: pygame.Rect|tuple, pid) -> list[Unit]
    def entities_in_radius(self, x, y, r) -> list[Entity]
    def has_building(self, pid, role, completed=True) -> bool
    def can_build_role(self, pid, role) -> tuple[bool, str]   # main building + prereqs
    def can_produce(self, pid, unit_role) -> tuple[bool, str]
    def can_place(self, pid, role, tx, ty, builder=None) -> bool   # builder: the dozer
    def is_visible_to(self, entity, pid) -> bool               # fog + stealth check (10.6)
    def ground_passable(self, tx, ty) -> bool                  # terrain AND no building

    # commands (used identically by the human UI and by the AI)
    def cmd_move(self, ids, x, y, queue=False) -> None   # spreads a group into a formation
    def cmd_attack(self, ids, target_id) -> None
    def cmd_stop(self, ids) -> None
    def cmd_smart(self, ids, x, y) -> None   # right-click semantics, see below
    def cmd_build(self, dozer_id, role, tx, ty) -> bool   # place site + pay + assign dozer
    def cmd_resume_build(self, dozer_ids, site_id) -> None
    def cmd_harvest(self, harvester_ids, rig_id) -> None
    def cmd_heal(self, medic_ids, target_id) -> None
    def cmd_train(self, building_id, unit_role) -> bool   # pay up front, enqueue
    def cmd_cancel_train(self, building_id, index=-1) -> None  # refund
    def cmd_set_rally(self, building_id, x, y) -> None

    # persistence
    def to_dict(self) -> dict
    @classmethod
    def from_dict(cls, d) -> "World"
```

`cmd_smart(ids, x, y)` (the right-click): looks up `entity_at(x, y)` (only
entities visible to the issuing player count). Enemy → attack (units that can't
hit it just move toward it). Own oil rig + harvesters → harvest. Own unfinished
building + bulldozers → resume build. Own damaged infantry + medics → heal.
Otherwise → move. Air units ignore terrain.

### Events (`drain_events`) — list of dicts, consumed each frame by the app
```
{"type":"shot", "x","y","tx","ty","weapon": weapon_id, "owner": pid, "z": float}
{"type":"impact", "x","y","warhead", "splash": px}
{"type":"explosion", "x","y","size": "small"|"medium"|"large", "air": bool}
{"type":"unit_ready", "pid", "id", "role"}
{"type":"building_placed", "pid", "id", "role"}
{"type":"building_complete", "pid", "id", "role"}
{"type":"destroyed", "pid", "id", "kind": "unit"|"building", "role", "x","y", "by": pid|None}
{"type":"under_attack", "pid", "id", "x","y", "kind"}    # throttled: max 1 per 8 s per player; kind "unit"|"building"
{"type":"insufficient_oil", "pid"}
{"type":"low_power", "pid"}                              # when it starts
{"type":"cannot_build", "pid", "reason": str}
{"type":"oil_delivered", "pid", "amount"}
{"type":"field_depleted", "field_id"}
{"type":"production_refund", "pid", "id", "amount"}      # queue of a destroyed producer refunded
{"type":"game_over", "winner": pid | None}               # None = draw (both sides wiped out together)
{"type":"player_defeated", "pid"}                        # section 26: a player is out (before game_over)
{"type":"storm_warning", "eta", "start", "duration"}     # sandstorm games only (section 27), global
{"type":"storm_start", "until", "duration"} / {"type":"storm_end", "index"}   # global
{"type":"bridge_damaged", "id", "x","y", "hp", "max_hp", "by"}    # section 30; ~1/s per bridge, global
{"type":"bridge_destroyed", "id", "x","y", "x0","y0","x1","y1", "horizontal", "by", "killed"}
{"type":"bridge_rebuilt", "id", "x","y", "by"} / {"type":"bridge_repaired", "id", "x","y", "by"}
{"type":"garrison_taken", "pid", "id", "role", "x","y", "landmark": kind}   # section 46: "landmark" only for landmarks
{"type":"loot_cache", "pid", "id", "x","y", "oil", "site"}           # section 46: military base, first taker
{"type":"hospital_heal", "pid", "id", "targets": [ids], "x","y"}     # section 46: every HOSPITAL_PULSE s
{"type":"radiation", "pid", "ids", "x","y"}                          # section 46: own units hurt, RAD_EVENT_GAP
{"type":"uranium_loading", "pid", "id", "site", "drop", "x","y"}     # section 46: a dozer starts loading
{"type":"uranium_loaded", "pid", "id", "site", "drop", "left": int|None, "x","y"}
{"type":"uranium_delivered", "pid", "id", "bid", "role", "energy", "total", "x","y"}
{"type":"uranium_dropped", "pid", "id", "x","y", "drop"}             # a carrier died / was sold: a crate
{"type":"uranium_lost", "pid"|None, "id"|None, "x","y"[, "drop"]}    # over water / a crate on a falling bridge
{"type":"repair_finished", ..., "airport": True}                     # section 46: a held airport repaired it
```

### Entities (`entities.py`)
Common attributes the renderer / HUD / AI rely on:
```python
class Entity:
    id: int; owner: int; kind: "unit"|"building"; role: str; faction: str
    defn: UnitDef | BuildingDef
    x: float; y: float          # centre, world px
    z: float                    # altitude (air units), else 0
    angle: float                # body facing
    turret_angle: float         # turret facing (== angle when no turret)
    hp: float; max_hp: float
    alive: bool
    target_id: int | None       # current attack target
    last_fire: float            # world.time of the last shot (muzzle flash)
    selected_radius -> float    # property, px, for selection circles/hit tests

class Unit(Entity):
    order: str                  # "idle","move","attack","harvest","build","heal","guard"
    path: list[tuple[float,float]]
    moving: bool
    anim: float                 # walk / rotor animation phase (seconds)
    cargo: float                # harvester oil load
    harvest_state: str          # "to_rig","loading","to_refinery","unloading","waiting",""
    veterancy: int (optional)

class Building(Entity):
    tx: int; ty: int; w: int; h: int     # footprint (top-left tile)
    complete: bool
    build_progress: float       # 0..1 (construction)
    queue: list[dict]           # [{"role": str, "progress": 0..1, "cost": int}], [0] is active
    rally: tuple[float,float] | None
    powered: bool               # False when the owner is low on power (towers can't fire)
    stored_oil: float           # oil rig storage
    field_id: int | None        # oil rig's field
    dock: tuple[float,float]    # refinery / rig docking point for harvesters

class Projectile:
    x: float; y: float; z: float; angle: float
    kind: str                   # 'bullet' | 'shell' | 'rocket' | 'flak' | 'bomb' (section 9)
    owner: int; alive: bool
```

### Rules the simulation must implement
* **Construction**: only bulldozers construct. Requires the owner to have a
  completed main building (`can_build_role`). Main building is not buildable.
  Prerequisites: `vehicle_factory` and `heliport` need completed `barracks`.
  `cmd_build` validates placement (all footprint tiles in bounds, buildable,
  ground passable, no building, no visible enemy ground units on it, own
  units are moved off it without losing their orders; reachable by ground
  from the bulldozer; for human players only on explored tiles; oil rig: all
  tiles OIL of one field, field reserve > 0, not already rigged), pays the cost, creates a Building with `complete=False`,
  `build_progress=0`, `hp=max_hp*0.1`, and orders the dozer to drive next to
  it and build. Progress advances `dt / build_time` per adjacent dozer
  (several dozers stack); hp grows with progress, and only while the owner
  has a completed main building (otherwise dozers give up with a
  `cannot_build` event). Dozer stops building when ordered elsewhere; resume
  via right-click. A dozer that fails to reach its site 4 times in a row
  gives up with `cannot_build` "Construction site unreachable". A site has
  no sight until work on it has started. Completed refinery spawns its
  free harvester which auto-harvests the nearest own rig.
* **Production**: buildings with `produces` hold a queue (max `MAX_QUEUE` = 10;
  a Shift-click in the HUD queues `QUEUE_BATCH` = 5).
  `cmd_train` checks `can_produce` (completed producer building owned,
  prereqs, main building **not** required for training) and oil, pays, enqueues.
  Progress `dt / build_time` × (`LOW_POWER_PRODUCTION_FACTOR` if low power and the
  producer consumes energy, `power < 0`; the main building and barracks run at full speed).
  Finished units spawn at a free tile next to the building's exit and move to
  the rally point if set. Helicopters spawn on the pad at `HELI_ALTITUDE`.
* **Power**: completed buildings add `defn.power` (+produce / -consume).
  Construction sites consume nothing. `powered = not low_power`. Towers with
  `needs_power_to_fire` don't fire when unpowered. Disabled buildings
  (10.6) consume nothing.
* **Oil**: completed oil rigs pump `pump_rate`/s from their field (reserve)
  into `stored_oil` (cap `storage`). Harvesters cycle: go to rig dock, load
  `HARVEST_LOAD_RATE`/s from `stored_oil` until full (or rig empty & field dry →
  move on to another rig / go unload partial), drive to the nearest completed
  own refinery dock, unload `HARVEST_UNLOAD_RATE`/s into `player.oil` (× AI
  income multiplier for AI players), repeat. Only one harvester docks at a rig
  or refinery at a time (others wait nearby). Idle harvesters auto-seek work.
* **Combat**: each weapon has range/cooldown/targets_ground/targets_air.
  Idle/guarding units and armed buildings auto-acquire the nearest visible
  enemy in range (re-evaluated ~every 0.4 s). Units with an explicit attack
  order chase their target. Units that are attacked while idle retaliate if
  they can. Shots create Projectiles (bullets are fast) and a `shot` event;
  damage = `weapon.damage * damage_multiplier(warhead, target armor)`, with
  linear falloff splash for `splash > 0`. Air units can only be hit by
  weapons with `targets_air`; ground-only weapons never target air.
  Turrets rotate toward targets; non-turret units turn their body.
  Medics auto-heal damaged own infantry within sight.  (Section 10:
  fortified units never chase, hidden snipers cannot be targeted, heavy
  vehicles crush enemy infantry.)
* **Movement**: ground units path with A* (8-neighbour, no corner cutting)
  over `ground_passable`; terrain `speed_mult` applies. Group moves use a
  formation offset per unit. Units softly separate (no hard collisions);
  units never end up inside buildings or impassable tiles; a unit driving
  head-on into another one sidesteps to its right. Path requests are
  budgeted per tick (A* expansions + smoothing work); a long search is
  suspended and resumed in the next tick instead of exceeding the budget. Air units fly straight, hover at `HELI_ALTITUDE`.
  Bulldozers / harvesters are ground vehicles.
* **Fog of war**: each player has `explored`/`visible`. Recompute `visible`
  ≈ every 0.25 s from owned entities' `sight`. If `fog_of_war` is False,
  everything is visible/explored. Auto-targeting only targets entities
  visible to the attacker's owner.
* **Victory**: a player with no buildings and no armed units (only bulldozers,
  harvesters or medics left, or nothing at all) is defeated; when only
  one player remains, set `winner` and emit `game_over` (every elimination
  also emits `player_defeated`, section 26). If the last players
  are wiped out in the same tick it is a draw (`winner` None, `game_over`
  still emitted once; `world.game_over` is True).
* `to_dict()`/`from_dict()` round-trip the full state (map via seed + reserves,
  entities incl. orders/paths/queues, players incl. explored as base64, projectiles,
  time, rng state via `rng.getstate()` converted to lists, next id).

## 6. GFX — `render3d.py`, `models.py`, `sprites.py`, `effects.py`, `view.py`

* `render3d.py`: a small flat-shaded polygon renderer. Primitives (box,
  cylinder, cone, wedge/prism, generic convex polyhedron) in model space
  (units = world px, z up). Render with rotation about z (yaw), projection
  `(x, y, z) -> (x, y - z*HEIGHT_SCALE)`, back-face culling, painter's sort,
  Lambert shading with `LIGHT_DIR` + ambient, optional per-part team colour,
  supersampling ×2 then smoothscale down for anti-aliasing. Plus a soft
  ground shadow (projected silhouette, semi-transparent).
* `models.py`: a 3D model for every `f"{faction}_{role}"` (all 12 unit roles
  and all 12 building roles for both factions, see section 9 for the new ones). Coalition = clean military
  (olive/khaki concrete, rounded domes, angular armour); Raiders = welded
  scrap (rust, mismatched plates, spikes, exhaust stacks). Units with turrets
  have a separate turret part. Helicopters have rotor parts (rendered as a
  translucent disc, animated in view). Buildings: plus a "construction site"
  look (scaffold + partial structure) and damaged look (darker, holes).
* `sprites.py`:
```python
class SpriteBank:
    ROTATIONS = 32
    def __init__(self)                      # requires pygame display initialised
    def warmup(self, factions=None, progress_cb=None)  # pre-render everything
    def warm_colors(self, pairs, progress_cb=None)     # extra (faction, colour) trims (section 26)
    def unit_body(self, faction, role, angle) -> tuple[Surface, tuple[int,int]]  # surf, anchor offset
    # unit_body / unit_turret / building / building_turret / building_spinner /
    # building_overlay / wall take an optional color= (the owner's trim, section 26)
    def unit_turret(self, faction, role, angle) -> tuple[Surface, tuple[int,int]] | None
    def unit_shadow(self, faction, role, angle) -> tuple[Surface, tuple[int,int]]
    def building(self, faction, role, state="complete"|"construct"|"damaged") -> tuple[Surface, tuple[int,int]]
    def building_turret(self, faction, role, angle) -> tuple[Surface, tuple[int,int]] | None
        # rotating gun of main_building / light_tower; anchor relative to building centre
    def icon(self, faction, role, size=(96, 64)) -> Surface   # sidebar button picture
```
  The anchor offset is added to the entity's projected screen position
  (centre for units, footprint top-left for buildings) to get the blit pos.
  All renders cached. Warmup of everything must take < ~6 s.
* `effects.py`:
```python
class Effects:
    def handle(self, event: dict) -> None   # consumes world events (shot/impact/explosion/destroyed)
    def update(self, dt: float) -> None
    def draw(self, surf, cam_x, cam_y, view_rect) -> None
```
  Explosions (fireball + debris + smoke), muzzle flashes, tracers, rocket
  smoke trails, burning wrecks/scorch marks (decals), dust from moving vehicles optional.
* `view.py`:
```python
class WorldRenderer:
    def __init__(self, world, sprites: SpriteBank, terrain: TerrainRenderer, effects: Effects)
    def draw(self, surf, camera, viewer_pid: int, selection: set[int],
             hover_id: int | None = None, placement: dict | None = None,
             drag_rect: pygame.Rect | None = None) -> None
```
  Draws (clipped to `camera.view_rect`): terrain → decals → building shadows +
  buildings (+ construction progress bar) → ground unit shadows → ground units
  (y-sorted together with buildings) → projectiles → air unit shadows → air units
  (+ animated rotors) → effects → fog → selection markers, health bars (selected,
  hovered or damaged), rally point line for a selected factory, harvester cargo
  pips, placement ghost (`placement = {"faction","role","tx","ty","valid": bool}`;
  footprint tinted green/red + translucent model), selection drag rectangle.
  Enemy entities not visible to `viewer_pid` are not drawn. `camera` has
  `.x, .y` (world px of view top-left) and `.view_rect` (screen rect of the map view).

## 7. AI — `ai.py`
```python
class AIController:
    def __init__(self, world, pid: int, difficulty: str)
    def update(self, dt: float) -> None    # called every sim tick; think every ~0.5–1 s
    def to_dict(self) -> dict
    @classmethod
    def from_dict(cls, world, d) -> "AIController"
```
Uses only World queries and `cmd_*` commands (no cheating besides
`AI_INCOME_MULT`, which the SIM applies). Builds a base (power, refinery, rigs
on nearby fields, barracks, factory, heliport, towers, more power as needed),
keeps harvesters/bulldozers busy, trains a mixed army that counters what it
sees, defends its base when attacked, and launches attack waves whose size and
timing scale with difficulty (easy: first attack ~6 min, small; hard: ~3 min,
larger, smarter target choice). Must never crash on any world state.

Waves advance in ~11-tile legs along one A* route to their target (never a
straight-line leg, which can point through a ridge whose detour starts the
other way). A wave whose path distance to the target does not drop by 4 tiles
in 30 s moves straight at it; after 60 s it is called off and the next wave
launches 30 s later. A guessed target is replaced as soon as a real enemy
building is known; when a known building falls, the ring around its ruins
(and the last-seen positions of enemy ground units) is searched before
map-wide guesses. Spent rigs do not count toward `max_rigs`; once its own oil
runs low (or after 15 min) the AI also claims contested central fields and
guards such a rig with a small escort (how it finds the next field: section 125).

Approach modes (direct / avoid / flank / rear, routes around known
defences, failed-side memory): see section 24.

Balance pass (details and measurements in section 29): the Coalition AI
trains IFVs (at most one per `ifv_share` = 12 combat units, 14 on normal),
answers flamethrowers with artillery, heavies and IFVs instead of jeeps and
caps its Patrol Jeeps at a quarter of the army; the Raiders' AI gives most of
its missing artillery weight to the Scrap Crawler; both build fewer
helicopters the more ground anti-air they see. On normal and hard (profile key
`army_spill`, never easy) oil banked above 2500 stretches `army_cap` by up to
half, and a normal or hard AI with 4000+ oil adds its second factory from
10 min. The hard Coalition AI's launcher is due at 11 min (`launcher_wait` 120)
and it saves for the first missile at once (`missile_first`, `missile_reserve`
500), so the missile usually flies before the game is decided. A broke AI whose oil rigs are all gone sells a spare harvester on its
repair pad, then a building, to rebuild one; a harvester sent there goes back
to work when the sale is no longer needed.

## 8. APP — `app.py`, `camera.py`, `hud.py`, `input.py`, `menus.py`, `saveload.py`, `sound.py`, `ui_widgets.py`

* Window: `UserSettings.resolution` (resizable not required), fullscreen option.
  Layout: map view = left part `Rect(0, 0, W - SIDEBAR_W, H)`; sidebar on the right.
* **Sidebar (top → bottom)**: minimap (`MINIMAP_SIZE` square: terrain base,
  fog, coloured unit/building dots, white camera rectangle; left-click/drag
  moves camera, right-click issues `cmd_smart` to the selection); **oil
  counter** (animated count-up); **energy bar** (produced vs consumed with
  numbers, green / yellow / red, flashes when low); then the context panel:
  selected entity name, faction, hp bar, state (e.g. "Loading oil 320/500");
  build buttons (icons from `SpriteBank.icon`, name, cost, hotkey, greyed with
  tooltip reason when unavailable) for: a selected **bulldozer** →
  `CONSTRUCTION_MENU`; a selected producing building → its `produces`
  with queue counts and progress overlay (left-click enqueue, right-click
  cancel/refund); a multi-selection shows unit-type counts. A "Menu" button.
  Notifications/messages ticker in the map view (e.g. "Construction complete",
  "Insufficient oil", "Low power", "Base under attack", "Unit ready").
* **Mouse control**: left-click selects a single unit or a building (buildings
  are always selected individually; enemy entities can be selected to inspect
  but not commanded); left-drag box selects multiple own units (no buildings);
  Shift adds; double-click selects all on-screen own units of that type, and
  Shift + double-click adds them to the current selection. Ctrl+n stores a
  control group, Ctrl+Shift+n adds the selection to it; a unit or building is
  only ever in one group (storing it in another removes it from the old one; emptied groups are deleted).
  Right-click: `cmd_smart` for selected own units; for a selected own
  producing building sets its rally point. In placement mode (after clicking a
  construction button with a dozer selected) a ghost follows the mouse snapped
  to tiles; left-click places (`cmd_build`), right-click / Esc cancels.
  Context cursor (move / attack / harvest / build / heal / invalid).
* **Camera**: scrolls when the mouse is within `edge_margin` px of the window
  border (if `edge_scroll`), with **middle-mouse-button drag** (grab-and-pan),
  and with arrow keys / WASD. Clamped to the map. Speed from settings.
  Hotkeys: `S` stop, `H`/Space jump to main building, Ctrl+1..9 groups / 1..9
  recall, `Esc` pause menu, `F5` quick-save, `F9` quick-load.
* **Menus** (dark, rusty post-apocalyptic theme; title art drawn procedurally,
  e.g. a ruined skyline): Main menu: **New Game**, **Load Game**, **Settings**,
  **Exit**. New Game screen: player slots (faction / AI difficulty each), map
  size, map type, resources, weather, seed, fog of war, live map preview,
  Start (section 28).
  In-game pause menu (Esc / Menu button): Resume, **Save Game**, **Load Game**,
  **Settings**, Exit to Main Menu, **Exit** (desktop). Save/Load screen:
  slots list (name, faction, date, game time), save to slot/overwrite,
  load, delete. Settings: resolution, fullscreen, scroll speed, edge scroll,
  sfx volume, show FPS — applied live and persisted via `UserSettings.save()`.
  Victory / defeat screen with stats.
* `saveload.py`: `save_game(path_or_slot, world, ai_controllers, meta) `,
  `load_game(...) -> (world, ai_controllers, meta)`, `list_saves() -> list[dict]`,
  `delete_save(slot)`; JSON (optionally gzip) in `settings.saves_dir()`, with a
  version field.
* `sound.py`: `SoundManager(volume)`, `.handle(event)`, `.play(name)`,
  `.set_volume(v)`; sounds synthesised at start-up (pure Python `array` →
  `pygame.mixer.Sound(buffer=...)`), positional volume falloff by distance
  to camera optional; **must silently no-op when the mixer can't initialise**.
* Loading screen while `SpriteBank.warmup` runs.

## 9. Content update — com station, repair station, cannon / flak tower, rocket truck, heavy helicopter

This section is **binding** for the GFX, APP and AI owners. Everything in
sections 2–8 stays valid; where this section extends a rule it says so.
All numbers live in `data.py` (Raider units: 85 % hp, 112 % speed, 90 % cost,
92 % damage; Raider buildings: 90 % hp and cost — the usual modifiers).

### 9.1 New content and balance

| Role | Coalition | Raiders | Kind | Cost C/R | HP C/R | Notes |
|---|---|---|---|---|---|---|
| `com_station` | Com Station | Junk Radio | building 2x2 | 800 / 720 | 900 / 810 | power -40, sight 10, build 16 s, needs **barracks**. `provides_radar`: the owner's minimap works only while a completed com station is powered. Unlocks flak tower and rocket truck. |
| `repair_station` | Repair Depot | Grease Pit | building 3x3 | 900 / 810 | 1000 / 900 | power -30, build 16 s, needs **vehicle factory**. North row = workshop (blocked), the south 3x2 tiles are a **drivable pad** (`pad_tiles`). Repairs 30 hp/s, oil cost = 25 % of the unit cost per full max hp. |
| `cannon_tower` | Cannon Tower | Thumper Tower | building 1x1 | 700 / 630 | 900 / 810 | power -25, sight 8, build 14 s, needs **vehicle factory**. `tower_cannon`: 85 dmg cannon, 7.5 tiles, 2.2 s, splash 16, **ground only**, needs power. |
| `flak_tower` | Flak Tower | Sky Shredder | building 1x1 | 600 / 540 | 600 / 540 | power -20, sight 10, build 12 s, needs **com station**. `tower_flak`: 2 x 24 dmg flak, 9 tiles, 0.6 s, splash 16, **air only**, needs power. |
| `rocket_truck` | Longbow Rocket Truck | Screamer Truck | vehicle, medium armour | 1100 / 990 | 320 / 272 | vehicle factory, needs **com station**, speed 72/81, sight 9, build 18 s, radius 12. Weapon `guided_rocket` (48 dmg rocket, 8 tiles, 1.8 s, ground + air, homing, turret). Ability **salvo**. |
| `heavy_heli` | Atlas Heavy Copter | Scrap Condor | air | 1500 / 1350 | 650 / 552 | heliport, speed 120/134, sight 9, build 26 s, radius 18, **no gun**. Abilities **transport** + **bomb** (mode switch). |

* **Salvo** (`SalvoDef`): 8 x `salvo_rocket` (75 dmg, warhead `he`, splash
  28 px, arcing rocket at 420 px/s), 0.15 s apart, max distance truck → area centre 12
  tiles, rockets land uniformly scattered within 1.6 tiles of the clicked
  point, **reload 28 s** starting with the first rocket. Ground only. A full
  salvo on a 3x3 building deals ≈ 400–480, on a clustered infantry squad it
  kills about half and wounds the rest. It outranges every tower (artillery
  role) but the truck is expensive and loses to cannon trucks / tanks in a
  straight fight (its guided rockets do well against aircraft, light
  vehicles and infantry). The AI leads its salvos by the target cluster's
  movement.
* **Bomb load** (`BombDef`): 6 x `heavy_bomb` (110 dmg, warhead `bomb`,
  splash 40 px), drop points 0.75 tiles (24 px) apart → a 120 px line
  centred on the target, bombs fall for `BOMB_FALL_TIME` = 0.7 s. A run
  through a 3x3 building deals ≈ 500–650. **Reload 10 s on a heliport pad**
  (x2 on low power) plus the flight home.
* New warheads in `DAMAGE_TABLE`: `he` (inf 1.0, light 0.9, medium 0.8,
  heavy 0.6, building 0.8, air 0) and `bomb` (inf 0.8, light/medium/heavy/
  building 1.0, air 0).
* `CONSTRUCTION_MENU` is now `power_plant, refinery, oil_rig, barracks,
  light_tower, vehicle_factory, heliport, com_station, repair_station,
  cannon_tower, flak_tower` (11 buttons). `vehicle_factory.produces` =
  `buggy, cannon_truck, aa_jeep, rocket_truck, heavy, harvester`;
  `heliport.produces` = `light_heli, heavy_heli`.

**Looks** (GFX; Coalition = clean olive military, Raiders = welded rusty scrap):
com station — C: concrete bunker with a lattice mast + radar dish; R: shack
with a junk antenna and a bent satellite dish. Repair station — C: clean
workshop with a crane arm reaching over a striped concrete apron; R: lean-to
of scrap with a hook crane over an oily dirt pad. Cannon tower — C: squat
concrete casemate with a long-barrel turret; R: barrel-stack tower with a
crude thick gun. Flak tower — C: round tower with a twin-barrel flak turret;
R: scaffold tower with a multi-barrel junk flak gun. Rocket truck — C: 6-wheel
truck with a boxy rotating launcher (rocket tubes visible); R: pickup with a
welded rack of pipes. Heavy helicopter — C: big twin-rotor (or large single
rotor) transport with a winch and bomb racks; R: bulky scrap copter with a
hook and dangling bombs. Both new units need a **team colour** part; the
rocket truck and both new towers have a **turret** (`turret_angle`); the
heavy helicopter has a **rotor**.

### 9.2 `data.py` — new fields (all with defaults, so old code keeps working)

```python
class WeaponDef:   arc: float = 0.0          # px apex of a ballistic arc (0 none; shells always arc)
                   projectile: ... | 'bomb'  # new projectile kind
class SalvoDef:    weapon="salvo_rocket"; count=8; interval=0.15; range=12.0 (tiles);
                   scatter=1.6 (tiles); reload=28.0;  range_px, scatter_px properties
class BombDef:     weapon="heavy_bomb"; count=6; spacing=0.75 (tiles); reload=10.0;  spacing_px
class UnitDef:     abilities: tuple[str] = ()     # 'salvo' | 'transport' | 'bomb' (sidebar buttons)
                   salvo: SalvoDef | None = None
                   bomb_load: BombDef | None = None
                   can_transport, can_bomb, can_salvo -> bool     # properties
                   carryable -> bool   # category == "vehicle" (can be lifted)
                   repairable -> bool  # category in ("vehicle", "air")
class BuildingDef: provides_radar: bool = False
                   repair_rate: float = 0.0       # hp/s on the pad (0 = no repair)
                   repair_cost: float = 0.0       # oil per hp = unit cost / unit max_hp * this
                   repairs: tuple[str] = ()       # accepted unit categories
                   pad_tiles: tuple[(dx, dy)] = ()  # footprint tiles that stay drivable
                   rearms_aircraft: bool = False  # heliport: heavy helis reload bombs here
                   pad_offset -> (px, py)         # pad centre rel. to footprint top-left
                                                  # (footprint centre if no pad_tiles)
# constants
LOW_POWER_REPAIR_FACTOR = 0.5   # repair + bomb reload speed on low power
PAD_ALTITUDE = 14               # z of a helicopter sitting on a pad (reloading / repairing)
HOOK_ALTITUDE = 26              # z of a heavy heli hooking / setting down a vehicle
CARRY_HANG_Z = 50               # draw the carried vehicle at z = heli.z - CARRY_HANG_Z
CARRY_ALTITUDE = 62             # z of a heavy heli carrying a vehicle (the cargo stays visible)
BOMB_FALL_TIME = 0.7            # s; BOMB_LEAD_PX = 14 (release before the drop point)
```

### 9.3 Entity attributes (read-only for GFX / APP / AI)

```python
class Unit:   # in addition to section 5 (all units have them; defaults when unused)
    order: str      # + "repair", "salvo", "bomb", "rearm", "pickup", "unload"
    armed -> bool   # weapons or a bomb load (victory counts heavy helis as armed)
    # heavy helicopter
    heli_mode: str          # "bomber" (default) | "transport"; "" for other units
    bombs: int; bombs_max -> int
    reload: float           # 0..1 bomb reload progress while sitting on the pad
    rearm_id: int|None; rearm_state: str   # "to_pad"|"waiting"|"reloading"|"no_pad"|""
    bomb_target: (x, y)|None; bomb_target_id: int|None
    bomb_phase: str         # "approach" | "run" | ""
    bomb_dir: float         # flight direction of the committed line
    bomb_n: int; bomb_i: int   # bombs in the line / dropped so far
    carried: Unit|None      # the vehicle hanging below (NOT in world.entities)
    carried_id -> int|None
    carry_target_id: int|None; unload_pos: (x, y)|None
    carry_state: str        # "to_unit"|"hooking"|"to_drop"|"lowering"|""
    # carried vehicle
    carried_by: int|None    # id of the helicopter carrying it
    # rocket truck
    salvo_cooldown: float   # s until the salvo is ready (0 = ready); salvo_ready -> bool
    salvo_target: (x, y)|None; salvo_left: int  # rockets of the running salvo still to fire
    # repair
    repair_id: int|None; repair_state: str  # "to_station"|"waiting"|"repairing"|"no_oil"|""
    repair_return: (x, y)|None            # where the unit drives back to afterwards
    dock_id: int|None       # also set while it holds a repair pad / heliport pad
    target_altitude() -> float   # z an aircraft climbs / sinks to (z follows at 60 px/s)

class Building:
    docked_id: int|None     # repair station: unit on the pad; heliport: heli reloading
    pad_point() -> (x, y)   # pad centre in world px (repair apron / heliport pad)
    blocked_tiles() -> list # footprint minus pad tiles (tiles() is still the full footprint)
    radar_active -> bool    # completed + powered com station
    last_fire: float        # repair station: world.time of the last repair tick (sparks)

class Projectile:
    kind: + 'bomb'          # falls from the heli (sx, sy, sz) to (tx, ty, 0): z = sz*(1-f^2)
    fall_t, fall_time: float  # bombs only (fall_time 0 for everything else)
    # salvo rockets: kind 'rocket', weapon_id 'salvo_rocket', target_id None,
    # arcing flight (WeaponDef.arc = 90 px apex) to a ground point
```

### 9.4 New World commands (human UI and AI alike)

```python
def cmd_salvo(ids, x, y) -> int            # rocket trucks with a ready salvo: order "salvo";
                                           # out of range (> 12 tiles) -> drive into range first.
                                           # Not-ready trucks ignore it. Returns #trucks ordered.
def cmd_set_heli_mode(ids, mode) -> None   # "transport" | "bomber"; refused while carrying
                                           # (stays transport); cancels a bomb run / pickup
def cmd_bomb(ids, x, y, target_id=None) -> int   # bomb run (bomber mode, loaded, not carrying)
                                           # on a ground spot or an enemy ground unit/building
                                           # (aircraft cannot be bombed); empty bombers are
                                           # sent to rearm instead. Returns #runs started.
def cmd_rearm(ids) -> None                 # fly to the nearest own heliport and reload
def cmd_pickup(heli_ids, vehicle_id) -> bool   # nearest empty transport-mode heli lifts an own
                                           # ground vehicle (not infantry, not aircraft);
                                           # the vehicle stops and waits
def cmd_unload(heli_ids, x, y) -> None     # carrying helis fly there and set the vehicle down
                                           # on the nearest free passable spot (<= 5 tiles)
def cmd_repair(ids, station_id) -> int     # damaged own vehicles / aircraft go to the station,
                                           # come back to where they were when done.
                                           # Infantry / undamaged / enemy units are ignored.
cmd_attack(ids, target_id)                 # extended: bomber-mode heavy helis bomb ground targets
```

**`cmd_smart` (right-click), extended** — the group is split per unit
(`World.smart_action` tells which applies, for the context cursor):
1. Own completed **repair station** under the cursor: damaged vehicles /
   helicopters → `cmd_repair`; everything else continues below.
2. Heavy heli in **transport** mode: carrying → `cmd_unload(x, y)` (anywhere,
   own buildings included; only rule 1 takes precedence); empty and the cursor
   is on an own liftable vehicle → `cmd_pickup` (nearest heli lifts it, the
   other helis fly there); otherwise move. A carrying heli whose drop zone has
   no free spot just moves there.
3. Heavy heli in **bomber** mode with bombs, not carrying, cursor on **an
   enemy ground unit / building** → `cmd_bomb`; on **empty ground** only when
   the whole group consists of heavy helicopters (in a mixed group the
   bombers move along with the army). The minimap right-click never bombs
   (it is a plain move for bombers, and honours Ctrl). On own entities, enemy
   aircraft or when empty → normal rules (move / move toward the enemy).
4. Everyone else: unchanged section 5 rules (attack, harvest, unload oil,
   resume build, heal, move).
A plain move of a loaded bomber or a carrying transport needs `cmd_move`
(UI: e.g. a "move only" modifier — APP's choice).

### 9.5 New queries

```python
def has_radar(pid) -> bool          # completed com station and the owner not on low power
                                    # (minimap works; otherwise APP shows "No signal")
def can_salvo(eid) -> (bool, str)   # ("Reloading 12 s", "Salvo in progress", "No salvo")
def can_set_heli_mode(eid, mode) -> (bool, str)   # ("Unload the vehicle first", ...)
def can_lift(heli, vehicle) -> bool
def smart_action(ids, x, y) -> str  # "bomb"|"pickup"|"unload"|"repair"|"harvest"|"build"|
                                    # "heal"|"attack"|"move" ("" = no own units). "move" is
                                    # also returned on an own entity without an action
                                    # (input may show "select" there, as today).
def ability_state(eid) -> dict      # {} for units without abilities, else any of:
    "salvo": {"ready": bool, "cooldown": s, "reload": s total, "progress": 0..1 (1 = ready),
              "firing": bool, "moving": bool (driving into range), "left": int, "count": 8,
              "range": px, "radius": px}
    "heli":  {"mode": str, "bombs": int, "max_bombs": int, "reload": 0..1,
              "rearm_state": str, "carrying": role|None, "carried_id": int|None,
              "carried_hp": 0..1|None, "can_bomb": bool, "state": order}
    "repair": {"state": repair_state, "station": id}     # only while order == "repair"
def carrier_of(unit_id) -> Unit|None   # heli carrying that unit (control groups / selection)
def carried_units(pid=None) -> list[Unit]
def repair_usable(station, unit=None) -> bool
def nearest_rearm_pad(pid, x, y) -> Building|None
def drop_spot(x, y, unit) -> (x, y)|None
```

### 9.6 Simulation rules

* **Towers**: cannon / flak towers are ordinary armed buildings (auto-target
  within range, turret, `needs_power_to_fire`). Ground-only / air-only comes
  from their weapon flags. Their shots leave the barrel the sprite shows:
  `world._BUILDING_MUZZLE` (distance, height) matches `effects._MUZZLE`.
* **Radar**: `has_radar(pid)`. Built-but-unpowered or unfinished com stations
  give no radar. The `radar` event fires when the state changes (not at start).
* **Repair station**: its pad is drivable (the pad tiles are owned in
  `building_grid` — no construction, clicks select the station — but not
  blocked for movement). One unit at a time holds the pad (`docked_id`);
  others wait within 3 tiles. On the pad: +`repair_rate` hp/s
  (x `LOW_POWER_REPAIR_FACTOR` on low power), paying
  `hp * unit.cost / unit.max_hp * repair_cost` oil continuously; with no oil
  the repair halts (`repair_state "no_oil"`, one `insufficient_oil` event)
  and resumes when oil arrives; after `REPAIR_NO_OIL_PATIENCE` (20 s) at 0 oil
  every unit of the queue gives up (`repair_aborted`) and leaves the pad /
  stops waiting, so nothing stays locked in `repair`. Fully repaired → `repair_finished`, the unit
  drives back to `repair_return`, or just off the pad. Idle damaged
  vehicles / helis parked on the pad are taken automatically. Helicopters
  hover over the pad at `PAD_ALTITUDE`. Turreted units still shoot from the
  pad. Station destroyed → units go idle. A right-click on a unit standing on
  the pad counts as a click on the station; units of the clicked group that
  need no repair gather next to the station, never on its pad.
* **Heavy heli transport**: fly over the vehicle, sink to `HOOK_ALTITUDE`,
  then `World.lift`: the vehicle is **removed from `world.entities`** (so it
  is excluded from collisions, targeting, fog, spatial grids, selection,
  victory counting and rendering of entities) and stored in `heli.carried`
  (saved inside the heli's dict). Unload: fly to the drop point, sink, set the
  vehicle down on a free passable spot (re-picked if it became occupied); it
  comes back with the **same id**, hp, veterancy and cargo, order idle. No
  free spot within `UNLOAD_SEARCH_TILES` → the order is refused / dropped with
  an `unload_failed` event (the heli keeps the vehicle). A carried vehicle's
  reload timers (salvo cooldown, weapon cooldowns) keep running
  (`Unit.tick_carried`). While carrying, the heli flies at `CARRY_ALTITUDE`. If the
  heli dies while carrying, the vehicle dies too (`destroyed` event for both,
  stats count both, credited to the same killer).
* **Bomb run**: the heli homes in on the target (moving units are followed)
  until it is ≤ 3 tiles further out than the first drop point, then **commits**
  to a straight line through the target along its approach direction (too
  close: it first flies out to an entry point). Near the map edge the committed
  line slides back along its direction until all 6 points are on the map
  (`fit_bomb_line`). Drop point *i* =
  `target + dir * (i - (n-1)/2) * spacing`; each bomb is released 14 px before
  its point and falls 0.7 s, landing exactly on it. Splash only (no direct
  target), never hits aircraft or own units. Target destroyed before the
  commit → run cancelled (bombs kept). After the last bomb: order `rearm` to
  the nearest heliport (busy pads count 8 tiles further). One heli per pad;
  others wait within 3 tiles. On the pad (z = `PAD_ALTITUDE`) `reload` goes
  0 → 1 over `BombDef.reload` s (slower on low power), then `bombs` = 6, event
  `reloaded`, and the heli lifts off just south of the pad. No heliport →
  `rearm_state "no_pad"` (event `no_rearm_pad`): after a run it first flies back
  to where the run was ordered from (away from the target's defences), then
  hovers and looks again every second. An idle
  bomber-mode heli with fewer than 6 bombs goes to rearm on its own.
  Interrupting the reload loses its progress.
* **Rocket truck salvo**: out of range → drive toward the area until within
  12 tiles, then stop, turn the launcher and fire 8 rockets 0.15 s apart at
  random points within the scatter radius (`world.rng`, deterministic). The
  first rocket starts the 28 s cooldown, so an interrupted salvo is spent.
  The normal guided rockets keep firing while the truck drives into range and
  pause only while the salvo is aimed / launched. Event `reloaded`
  (`ability: "salvo"`) when the cooldown ends.

### 9.7 New events (`drain_events`)

```
{"type":"salvo", "pid", "id", "x","y", "tx","ty", "count", "radius"}   # first rocket of a salvo
    # + one "shot" per rocket: weapon "salvo_rocket", tx/ty = its scattered impact point, tz 0
{"type":"bomb_drop", "pid", "id", "x","y","z", "tx","ty", "index", "count"}  # one per bomb
{"type":"bomb_explode", "pid", "x","y", "radius"}   # extra event for sound / screen shake;
    # the visual blast comes from the normal "impact" event (warhead "bomb", splash 40)
{"type":"pickup", "pid", "id" (heli), "unit" (vehicle id), "role", "x","y"}
{"type":"unload", "pid", "id" (heli), "unit", "role", "x","y"}
{"type":"repair_started", "pid", "id", "station", "x","y"}
{"type":"repair_finished", "pid", "id", "station", "x","y"}
{"type":"reloaded", "pid", "id", "ability": "bomb"|"salvo", "x","y"}
{"type":"radar", "pid", "online": bool}            # minimap on / off
{"type":"insufficient_oil", "pid"}                 # also when a repair halts for lack of oil
{"type":"repair_aborted", "pid", "id", "station", "x","y"}  # gave up: no oil for 20 s
{"type":"no_rearm_pad", "pid", "id", "x","y"}      # a bomber has no heliport to reload at
{"type":"unload_failed", "pid", "id", "x","y"}     # no free spot to set a vehicle down
```

### 9.8 Save games

`World.SAVE_VERSION` stays 1: every new field has a default, so saves from
before the update load unchanged (`Entity._load_fields` only sets keys that
are present; `Projectile.from_dict` and `Player.from_dict` fill defaults).
Unit dicts gain the fields of 9.3 plus `"carried"`: the nested dict of the
carried vehicle (or null). Building dicts gain `scan_t`, projectile dicts
`fall_t` / `fall_time`, player dicts `had_radar`.

### 9.9 Notes for the other owners

* **GFX**: models for the 6 new roles (both factions); sprite icons; rocket
  truck / cannon tower / flak tower have turrets (the `TURRET_ROLES` /
  turret-building lists in `tests/test_sprites.py` must be extended), heavy
  heli has a rotor. Draw `heli.carried` (its body sprite, rotated with the
  heli's `angle`) at `(heli.x, heli.y, heli.z - CARRY_HANG_Z)` with a cable,
  before the heli; the heli's shadow should include it. Units standing on a repair
  pad must be drawn **on top of** the station (y-sort the station by its
  workshop row, or draw the pad as a decal-like base). New projectile kind
  `bomb` (small dark bomb falling), salvo rockets are arcing `rocket`s. Update
  `world.BUILDING_RISE` for the 4 new buildings (current values are
  estimates; `tests/test_sim_fixes.py::test_building_rise_table_matches_sprites`
  checks them against the sprites) — ask the SIM owner or edit only that table.
* **APP**: minimap shows "No signal" unless `world.has_radar(pid)`; sidebar
  buttons for `abilities` (Salvo with cooldown from `ability_state`, then a
  left-click on the map calls `cmd_salvo`; Transport / Bomber toggle via
  `cmd_set_heli_mode`; bomb / cargo state); context cursor from
  `smart_action` (new cursors: repair, pickup, unload, bomb); status texts
  come from `status_text()`. The construction menu has 11 entries.
* **AI**: build com station → flak towers / rocket trucks, cannon towers at
  chokepoints, a repair station after the factory (send damaged vehicles with
  `cmd_repair`), `cmd_salvo` on clustered enemies / buildings when
  `can_salvo`, `cmd_bomb` with bomber helis on hard targets (they rearm on
  their own), optional `cmd_pickup` / `cmd_unload` transports. Every
  difficulty builds at least one cannon tower (easy after 12 min). Salvos at
  moving units are led by the cluster's heading; an easy AI lets at most 2
  good salvo chances pass. Ready bombers that find no target within their
  air-defence limit accept up to twice the limit after `BOMB_PATIENCE` s.
  Repairs are called off below `REPAIR_GIVE_UP_OIL` oil, and queued /
  approaching units that can fight leave the queue when the base is attacked.
  A lost repair station is rebuilt only after the profile's
  `repair_rebuild` delay, on the far side of the base from the enemy.

## 10. Feature update 3 — economy, air, infantry and armour

This section is **binding** for everyone after the data / simulation part 1
(the simulation parts 2 and 3, then GFX, APP and AI).  Everything in
sections 2–9 stays valid unless this section changes it; where it does, it
says so.  Every field below has a default, so code that ignores it keeps
working.  The **[P1]**, **[P2]**, **[P3]** marks say which simulation part
implements a rule (P1 = economy and buildings, P2 = air and commands, P3 =
infantry and armour; all three are implemented).  Entity attributes of all
three parts exist with defaults and are saved and loaded.

### 10.1 Changes to existing content

| What | Before | Now |
|---|---|---|
| Start units [P1] | main building + bulldozer | main building + `data.START_UNITS` = bulldozer **and buggy** (human and AI) |
| Harvester [P1] | main building or vehicle factory | **only** `vehicle_factory` (`main_building.produces == ("bulldozer",)`); the refinery still brings its free harvester |
| Coalition `vehicle_factory` name [P1] | Vehicle Factory | **Factory** (role id unchanged; Raiders keep "Chop Shop"); every lock reason / description uses `BuildingDef.name` (descriptions are templated: `{vehicle_factory}` etc. become the faction's names) |
| Energy [P1] | barracks -20, light tower -15 + `needs_power_to_fire` | barracks **0**, light tower **0** and fires without power; main building still +40 |
| `heli_mg` (Hawk / Vulture) [P2] | ground only, unlimited | **ground and air**, `UnitDef.ammo` = 40 shots, `ammo_reload` = 4 s on a heliport pad |
| Medic [P1] | unarmed | `sidearm` (3.2 dmg `mg`, 4 tiles, 0.7 s = 40 % of the rifle); still heals first; now counts as armed for victory |
| Bulldozer, harvester, heavy, cannon truck, rocket truck [P3] | — | `crushes = True` |
| Heavy heli [P2] | mode switch anywhere | mode switch **only while landed on an own heliport** |
| Heliport [P2] | one bomber reloading, others wait | **one landing slot** with a queue (10.6) |
| `cmd_smart` bomber on ground [P2] | bomb run when the group is only bombers | **plain move** (10.5); bomb a spot with the ATTACK command |
| Heli right-click on an own heliport [P2] | move | **land** there (`cmd_land`, smart action `"land"`) |

### 10.2 New content and balance (all numbers in `data.py`)

| Role | Coalition | Raiders | Kind | Cost C/R | HP C/R | Notes |
|---|---|---|---|---|---|---|
| `sniper` | Sniper | Deadeye | infantry | 400 / 360 | 40 / 34 | barracks, speed 34/38, sight 10, build 12 s. `sniper_rifle`: 70 dmg (Raiders 64), 9 tiles (2x rifle), 3.0 s, warhead `sniper`, ground only. One shot kills any soldier / rocket soldier / medic of either faction; vs vehicles x0.03–0.10, buildings x0.15 (about 3.5 dps - slow, but it works). `stealth` + `mark` (10.7). |
| `engineer` | Combat Engineer | Wrecker | infantry | 500 / 450 | 50 / 42 | barracks, speed 36/40, sight 6, build 10 s, `sidearm`. Field repair 7.5 hp/s (1/4 of the repair station, free), range 1.5 tiles. Sabotage: 5 s next to an enemy building destroys it; main building instead loses 40 % of its max hp. |
| `recon_scanner` | Recon Scanner | Junk Scanner | category `"object"` | – | 60 / 51 | dropped by a Hawk (upgrade `recon_drop`), never produced, speed 0, sight 7 (its fog reveal), armour light, `lifetime` 240 s; it may be dropped into water (exact spot, no `drop_spot`). |
| `concrete_wall` | Concrete Wall | Scrap Wall | building 1x1 | 30 / 30 | 600 / 540 | power 0, sight 1, build 2.5 s per segment, no prereq. `wall`, `auto_target False`, `counts_for_victory False`. Drag-placed (10.5). |
| `science_center` | Science Center | Tinker Lab | building 3x3 | 1500 / 1350 | 1200 / 1080 | power -50, sight 6, build 24 s, needs the **Factory**. Researches `cannon_150mm`, `drill_improvement`, `recon_drop`, `trophy_system`. |

Upgrades (`UpgradeDef`, same cost for both factions; research halts while
the building is disabled or — if it consumes energy — the base is on low
power; one research at a time per building and the same upgrade never twice
at once):

| id | Coalition / Raiders name | At | Cost | Time | Effect |
|---|---|---|---|---|---|
| `cannon_150mm` | 150mm Cannon / Big Bore Barrels | science center | 1500 | 60 s | `roles` cannon_tower, heavy, cannon_truck: damage x1.25, range x1.2 (all their weapons, so the Raider heavy's rocket pods too) [P1] |
| `drill_improvement` | Drill Improvement / Deep Drill Bits | science center | 1000 | 45 s | oil rigs on **deep** fields pump x1.6 (20 → 32 oil/s) [P1] |
| `recon_drop` | Recon Drop (Coalition only) | science center | 800 | 40 s | `unlocks` "scanner" for light_heli [P1 grants the box, P2 the drop] |
| `medic_training` | Advanced Medic Training (Coalition only; the Raiders have no Medic) | **barracks**, `requires` science_center | 600 | 30 s | medics heal x1.6 per tick and x1.4 faster (10 → 22.4 hp/s) [P1] |
| `trophy_system` | Trophy System / Rocket Swatter | science center | 1200 | 50 s | `unlocks` "trophy" for heavy, cannon_truck [P3] |

Other numbers: `SELL_RATIO` 0.8 (buildings, of the price paid),
`UNIT_SELL_RATIO` 0.8 (units, of the unit price, whatever the health),
`BUILDING_REPAIR_COST` 0.35 (a full 0 → max bulldozer repair costs 35 % of
`BuildingDef.value`; main building value 3000 / 2700), bulldozer
`building_repair_rate` 25 hp/s x `max(1, sqrt(w*h)/2)` (1x1/2x2: 25, 3x2:
30.6, 3x3: 37.5 hp/s; several bulldozers stack), `WALL_MAX_SEGMENTS` 24,
`DEEP_FIELD_SHARE` 0.5, `CRUSH_REACH` 0.8, `LAND_HOVER_TILES` 2.5,
`SELL_CONFIRM_TIME` 3 s (UI), `RESEARCH_REFUND` 1.0 (cancel). Fortify 3 s,
x1.5 range, x0.5 damage from `mg` / `autocannon` / `sniper`; cannon truck
strikes sniper marks from up to 3x its normal range. Stealth: free move 1.5
tiles, detection 3 tiles, revealed 2 s after moving / shooting. Mark: 2.5
tiles radius, 30 s. Trophy: 1.5 tiles, 3 s reload, `rocket` projectiles,
fortified only. Recon: 6 tiles radius, 10 s, 120 s cooldown.

**Roles waiting for models (done).** `data.PENDING_MODEL_ROLES` held sniper,
engineer, recon_scanner, concrete_wall and science_center while their models
were missing (they were simulated but left out of `UNIT_ROLES`,
`BUILDING_ROLES`, `CONSTRUCTION_MENU` and `BuildingDef.produces`).  The
models exist now and the tuple is empty (`()`); `CONSTRUCTION_MENU` has the
science center and the concrete wall, the barracks produce soldier,
rocket_soldier, medic, sniper (Coalition only since section 11), engineer.
World validation uses the `ALL_*` tuples.

### 10.3 `data.py` — new fields and constants

```python
# warhead "sniper": inf 1.0, light 0.10, medium 0.05, heavy 0.03, building 0.15, air 0
# weapons "sniper_rifle", "sidearm"; heli_mg.targets_air = True
class FortifyDef:  deploy_time=3.0; range_mult=1.5; resist_warheads=("mg","autocannon","sniper");
                   resist_mult=0.5; mark_range_mult=0.0 (cannon truck 3.0)
class StealthDef:  free_move=1.5; detect_range=3.0 (tiles); move_reveal=2.0; shot_reveal=2.0 (s)
                   free_move_px, detect_range_px
class MarkDef:     radius=2.5 (tiles); duration=30.0;  radius_px
class SabotageDef: plant_time=5.0; reach=1.05 (tiles from the footprint); resistant=("main_building",);
                   resistant_damage=0.4 (of max hp);  reach_px
class TrophyDef:   range=1.5 (tiles); reload=3.0; kinds=("rocket",); needs_fortified=True;  range_px
class ScannerDef:  role="recon_scanner"; count=1
class ReconDef:    radius=6.0 (tiles); duration=10.0; cooldown=120.0;  radius_px
class UnitDef:     ammo=0 (0 = unlimited); ammo_reload=0.0; crushes=False; fortify=None;
                   stealth=None; mark=None; field_repair_rate=0.0; field_repair_range=0.0;
                   sabotage=None; building_repair_rate=0.0; trophy=None; scanner=None;
                   lifetime=0.0 (s, 0 = forever)
                   abilities += 'land' | 'scanner' | 'fortify' | 'mark' | 'field_repair' |
                                'sabotage' | 'repair_building'   (sidebar buttons)
                   is_object (category "object"), can_attack_cmd (weapons or bomb load:
                   gets the ATTACK button), can_fortify, can_mark, can_sabotage,
                   can_field_repair, can_repair_buildings
class BuildingDef: wall=False; auto_target=True; counts_for_victory=True; sellable=True;
                   repair_value=0; researches=(); abilities=() ('recon'); recon=None
                   can_disable (power < 0), value (repair_value or cost)
class UpgradeDef:  id, name, cost, time, researched_at, requires=(), description,
                   roles=(), damage_mult=1, range_mult=1, heal_mult=1, heal_speed_mult=1,
                   pump_mult=1, unlocks=()
UPGRADES[(faction, id)]; UPGRADE_IDS; upgrade_def(faction, id); upgrades_at(faction, role)
START_UNITS, WALL_ROLE ("concrete_wall"), SELL_RATIO, UNIT_SELL_RATIO, BUILDING_REPAIR_COST,
WALL_MAX_SEGMENTS, DEEP_FIELD_SHARE, RESEARCH_REFUND, CRUSH_REACH, LAND_HOVER_TILES,
SELL_CONFIRM_TIME, ALL_UNIT_ROLES, ALL_BUILDING_ROLES, PENDING_MODEL_ROLES
```

`mapgen`: `OilField.deep: bool`, set by `mapgen.mark_deep_fields(m)` at the
end of `GameMap.generate` from a string-seeded RNG per field (the tiles,
fields and ruins are bit-identical to before; not saved, regenerated).  Of
the two fields nearest every start exactly one is deep, of the others half.
HUD tooltip of a field / rig on it: "Deep field".

### 10.4 Entity attributes (read-only for GFX / APP / AI)

```python
class Entity:
    upgrade_damage, upgrade_range: float  # [P1] cached upgrade factors (World.apply_upgrades)
    damage_mult -> float     # now also x upgrade_damage
    range_mult -> float      # upgrade_range (units: x FortifyDef.range_mult while fortified)
    weapon_range(w) -> px    # w.range_px * range_mult; range_vs / max_range include it

class Unit:
    order: + "repair_building" [P1], "attack_move", "land", "drop_scanner" [P2],
             "field_repair", "sabotage" [P3]
    # P1
    build_queue: list[int]   # bulldozer: wall / site ids still to build after build_id
    fix_id: int|None; fix_state: "to_site"|"repairing"|""   # dozer -> building (P1),
                             # engineer -> vehicle (P3, order "field_repair")
    repair_park: bool        # repair order that parks a full-hp unit on the pad
    repair_state: + "parked" # standing on the repair pad at full hp (sellable)
    parked -> bool           # on an own repair pad (repairing / no_oil / parked): sellable
    upgrade_heal: float      # medic heal factor (heal_mult * heal_speed_mult)
    # P2
    ammo: int; ammo_max -> int     # ammo_max 0 = unlimited (ammo unused); Entity.ammo_max
                                   # is 0 for buildings
    attack_pos: (x, y)|None        # attack-move destination
    rearm_return: (x, y)|None      # where a heli flies back to after rearming
    rearm_state: + "landed"        # sitting on a heliport pad, nothing left to reload;
                                   # also used by order "land" (to_pad / waiting /
                                   # reloading / landed / no_pad)
    landed -> bool                 # dock_id is a heliport and rearm_state reloading|landed
    reload: 0..1                   # now also ammo / mode-switch reload progress on the pad
                                   # (1.0 while "landed")
    scanners: int; scanner_target: (x, y)|None
    needs_rearm(world) -> bool     # ammo < max, bomber with bombs < max, or scanner missing
    scanner_max(world) -> int      # 0 until the recon_drop upgrade, then ScannerDef.count
    # P3
    fortify_state: ""|"deploying"|"fortified"|"undeploying"; fortify_t: s left of the switch
    fortified -> bool; immobile -> bool (fortify_state != "")
    marks_artillery -> bool        # fortified and FortifyDef.mark_range_mult > 0 (cannon truck)
    mark_range(w) -> px            # w.range_px * upgrade_range * mark_range_mult
    max_mark_range() -> px         # 0 unless marks_artillery
    trophy_cd: float               # s until the trophy system is ready again
    hidden: bool; reveal_t: float; still_pos: (x, y)|None    # sniper stealth
    still_t: float                 # s standing still (still_pos follows after STEALTH_SETTLE)
    reveal(seconds)                # uncover a stealth unit (World.fire calls it per shot)
    sabotage_id: int|None; sabotage_t: float                  # s planted so far
    life_t: float                  # s left for units with a lifetime (recon scanner)

class Entity:   # P3, every entity (buildings: same as range_vs / weapon_range)
    reach_vs(world, target) -> px          # range_vs + a fortified cannon truck's reach
                                           # into its owner's marks (target inside one)
    weapon_reach(world, w, target) -> px   # per weapon; used by update_weapons

class Building:
    enabled: bool            # [P1] False = disabled (DISABLE button)
    operational -> bool      # complete and enabled and (powered or power >= 0)
    paid: float              # [P1] oil paid (cmd_build / wall: the price; spawned: the price)
    research: {"id", "progress": 0..1, "cost"}|None; researching -> id|None   # [P1]
    recon_cd: float          # [P2 uses; P1 ticks it] s until the recon is ready
    pad_queue: list[int]     # [P2] heliport: helis waiting to land, in order
    radar_active             # now also requires enabled
```

World state: `world.reveals` (list of `{"pid","x","y","radius" px,"until"
time,"kind":"recon"}`, P2) and `world.marks` (list of `{"pid","sniper","x",
"y","radius" px,"until"}`, P3) — saved; `player.upgrades: list[str]` (P1).

### 10.5 World commands and queries

```python
# ---- P1: economy and buildings (implemented) ----------------------------------
cmd_repair_building(dozer_ids, bid) -> int  # own completed damaged building; dozers drive
                     # next to it (build_spot) and repair (order "repair_building"); stops when
                     # full (event building_repaired) or the oil runs out (insufficient_oil)
cmd_set_enabled(bid, enabled: bool) -> bool # energy consumers only (BuildingDef.can_disable)
can_disable(bid) -> bool
cmd_sell(bid) -> int        # refund sell_value + production queue / research in full (event
                            # production_refund) and remove; main building refused. Returns
                            # the building's refund (0 = refused, cannot_build event)
can_sell(bid) -> (bool, reason); sell_value(bid) -> int     # round(paid * SELL_RATIO), minus
                            # the free unit's cost * SELL_RATIO while Building.free_unit_id
                            # (the refinery's harvester) lives (never below 0)
cmd_sell_unit(uid) -> int   # unit parked on an own repair pad: round(paid * UNIT_SELL_RATIO);
                            # Unit.paid = the queue entry's cost, 0 for a free unit, None
                            # (older saves, spawn_unit) = its list price
can_sell_unit(uid) -> (bool, reason)   # "Park it on a <Repair Depot> to sell it",
                            # "Unload the vehicle first", "Unload the passengers first",
                            # "Only vehicles and helicopters ..."
unit_sell_value(uid) -> int
cmd_repair(ids, station_id, park=False) -> int   # park=True: undamaged units drive onto the
                            # pad and stay ("parked") until ordered away or another unit waits
cmd_build_wall(dozer_ids, cells) -> int   # cells: list of (tx, ty) (normally wall_line);
                            # each valid segment is paid (30) and placed as a site (blocks at
                            # once); invalid ones skipped; stops when the oil runs out
                            # (insufficient_oil). Dozers build them one after another, a
                            # group spreads over the line. Returns #segments placed.
World.wall_line(tx0, ty0, tx1, ty1) -> [(tx, ty)]  # static: drag snapped to 8 directions,
                            # length = drag projected on it, <= WALL_MAX_SEGMENTS
wall_plan(pid, cells, builder=None) -> [(tx, ty, problem)]  # ghost: "" = valid segment
wall_links(b) -> [(dx, dy)] # neighbour tiles (8-neighbourhood) with an own wall segment
cmd_research(bid, upgrade_id) -> bool      # pays, starts (event research_started)
cmd_cancel_research(bid) -> None           # refund RESEARCH_REFUND of the cost
can_research(bid, upgrade_id) -> (bool, reason)   # oil not checked; reasons: "Already
                            # researched", "Busy researching X", "Being researched elsewhere",
                            # "Requires Science Center", "Under construction", ...
research_state(bid) -> {"active": id|None, "progress", "halted": bool, "options": [{"id",
                            "name", "cost", "time", "description", "state": "done"|"active"|
                            "available"|"busy"|"locked", "reason"}]}   # {} without researches
    # "busy": only waits for the building's running research ("Busy researching X")
    # or the same upgrade elsewhere; "locked": a missing prerequisite (reason)
has_upgrade(pid, id) -> bool; upgrade_factor(pid, role, attr) -> float
ability_unlocked(pid, role, ability) -> bool   # "scanner" / "trophy" gate
apply_upgrades(entity); complete_research(pid, id, b=None)  # completion hook (tests use it)
pump_rate(rig) -> oil/s; building_repairable(b, dozer=None); building_repair_rate(b, dozer);
building_repair_cost(b) -> oil per hp; pad_wanted(station, holder) -> bool

# ---- P2: air and commands (implemented) ------------------------------------------
cmd_attack(ids, target_id)  # unchanged for units; bomber-mode heavy helis bomb ground
                            # targets (as before); own armed BUILDINGS in the ids take the
                            # target if it is in range (held while valid and in range)
cmd_attack_move(ids, x, y) -> None   # armed units: order "attack_move" (formation slots,
                            # attack_pos): move there, engage visible enemies met on the way
                            # (acquired every ACQUIRE_INTERVAL within weapon range + 3
                            # tiles, chased on a leash of 6 tiles from where the fight
                            # started), then continue; idle at the end (within 1 tile).
                            # Bomber-mode heavy helis without cargo in the group: cmd_bomb
                            # (x, y) (empty ones rearm). Unarmed units / transports: plain
                            # move. Immobile (fortified) units ignore it.
attack_action(ids, x, y) -> "attack"|"attack_move"|"bomb"|""  # cursor in ATTACK mode:
                            # "attack" on a visible enemy one of them can shoot, "bomb" on an
                            # enemy ground target only bombers can hit or on ground (or an
                            # enemy nobody can hit, e.g. aircraft) for a group of nothing but
                            # loaded bombers, else "attack_move"; "" without any unit with
                            # UnitDef.can_attack_cmd
cmd_attack_at(ids, x, y) -> str     # the left-click in ATTACK mode: "attack" / "bomb" on an
                            # enemy -> cmd_attack, else cmd_attack_move(x, y); returns the
                            # action of attack_action. Selected towers: cmd_attack on an
                            # enemy in range ("attack"), else "".
cmd_land(ids, pad_id=None) -> int   # helicopters (abilities "land") fly to heliport pad_id
                            # or the best own one (nearest_rearm_pad), queue, land, reload
                            # ammo / bombs / scanner, then stay landed (order "land",
                            # rearm_state "landed") until ordered away or displaced. Already
                            # landed helis just stay. No heliport: rearm_state "no_pad",
                            # event no_rearm_pad, it hovers and looks again every second.
cmd_rearm(ids)              # now every heli with needs_rearm (bombs, ammo, scanner box);
                            # lifts off when done. Landed helis are left alone.
cmd_set_heli_mode(ids, mode) -> int  # only while landed on an own usable heliport;
                            # -> bomber: bombs = 0, rearm_state "reloading" (BombDef.reload
                            # on the pad); -> transport: the bombs are unloaded (bombs = 0).
                            # The heli stays landed (order becomes "land"). Event heli_mode.
                            # Returns the number switched.
can_set_heli_mode(eid, mode) -> (bool, reason)  # "Unload the vehicle first" (bomber while
                            # carrying, checked first), "Land on a Heliport to switch mode";
                            # (True, "") for the current mode
cmd_recon(bid, x, y) -> bool  # com station: adds a reveal (ReconDef radius, duration),
                            # recon_cd = cooldown; visible at once; event recon. Refused:
                            # cannot_build event with the can_recon reason
can_recon(bid) -> (bool, reason)   # "Recharging 87 s", "Disabled", "No power",
                            # "Under construction", "No recon"
reveals_of(pid) -> list[dict]      # active reveals of pid (GFX draws them for their owner)
cmd_drop_scanner(ids, x, y) -> int  # the heli of ids with scanners > 0 nearest to the spot:
                            # order "drop_scanner", flies there (still shooting at what is
                            # in range), drop_scanner() spawns a recon_scanner unit on the
                            # nearest free passable point (<= 3 tiles), scanners -= 1, event
                            # scanner_drop, then hovers there (idle). Returns 0 or 1.
expire(unit)                # lifetime over: removed, event expired (no destroyed / stats)
cmd_smart (right-click), changed: a bomber-mode heavy heli on EMPTY GROUND (or on own
    entities) always MOVES (no bomb run, also for a group of only helis); on an enemy
    ground unit / building -> bomb run (unchanged). A heli's right-click on an own usable
    heliport -> cmd_land(ids, heliport) (not while carrying a vehicle: that unloads);
    smart_action "land". Fortified units ignore move parts (P3).
ability_state(eid) additions: "ammo": {"ammo","max","reload","state"} (rearm_state);
    "heli" (heavy heli) += {"landed": bool, "can_switch": bool (to the other mode),
    "switch_reason": str, "queue": int (helis queued at its pad)};
    "land": {"state": rearm_state ("" unless order rearm / land), "pad": id|None,
    "queue_pos": int|None, "landed": bool}; "scanner": {"count", "max", "unlocked": bool};
    every unit with can_attack_cmd: "attack": {}; static objects only "lifetime":
    {"left", "total"}; buildings: "recon": {"ready", "cooldown", "total", "radius" px,
    "duration", "reason"}, heliports "pad": {"landed": id|None, "queue": [ids]}
nearest_rearm_pad(pid, x, y, u=None) -> Building|None   # distance + 8 tiles if another
                            # heli holds the slot + 6 tiles per other heli queued at /
                            # heading for it (u not counted)
start_rearm(u, back=None) -> bool; auto_rearm(u)   # rearm (back: where to fly afterwards)
pad_queue_clean(pad) -> list; pad_queue_waiting(pad, holder=None) -> bool
pad_hover_spot(pad, u=None) -> (x, y)   # LAND_HOVER_TILES from the pad, by queue place
rearm_time(u) -> s          # max(ammo_reload if ammo missing, BombDef.reload if bombs
                            # missing); 0 = nothing (the scanner box loads at touch-down)

# ---- P3: infantry and armour (implemented) ----------------------------------------
cmd_fortify(ids, on=True) -> int    # units with defn.fortify: deploy (True) / undeploy
                            # (False) / toggle each (None); 3 s each way, a switch in
                            # progress is reversed keeping its progress; deploying drops the
                            # order (stop); undeploying keeps idle / attack. Event fortify per
                            # unit. Returns #switched.
cmd_move / cmd_attack_move / cmd_repair / the move parts of cmd_smart: immobile units are
                            # left out with ONE cannot_move event per command ("id" = the
                            # first, "ids" = all of them); the others carry it out.
cmd_attack(ids, tid)        # an immobile unit takes the target only within reach_vs (marks
                            # included), else it is refused (cannot_move). cmd_stop keeps
                            # the mode. can_lift refuses immobile vehicles; repair pads
                            # never pick them up; own immobile units block placement
                            # ("Blocked by a fortified unit").
warhead_factor(warhead, target) -> float   # damage_multiplier x resist_mult (fortified,
                            # warhead in resist_warheads); used for direct and splash hits
cmd_mark(sniper_id, x, y) -> bool   # within the sniper's sight; replaces its old mark;
                            # does not reveal the sniper or change its order; event mark.
                            # Refused: cannot_build event with the can_mark reason
can_mark(sniper_id, x, y) -> (bool, reason)   # "Out of sight", "Outside the map", "No mark"
marks_of(pid) -> list[dict]        # active marks (GFX draws them for their owner only)
mark_of(sniper_id) -> dict|None; in_mark(pid, target) -> bool   # centre / footprint inside
cmd_sabotage(eng_ids, bid) -> int  # visible enemy building (sites and walls too): walk next
                            # to it (build_spot, 4 tries -> cannot_build "Building
                            # unreachable"), plant 5 s; detonate(eng, b) at the end
cmd_field_repair(eng_ids, uid) -> int   # own damaged ground vehicle (category "vehicle",
                            # not carried), 7.5 hp/s within 1.5 tiles of its edge, free
field_repairable(v, eng=None) -> bool; find_field_repair_target(eng) -> Unit|None
cmd_smart additions: engineers on an enemy building -> sabotage; on an own damaged vehicle
    -> field_repair (smart_action "sabotage" / "field_repair").
is_visible_to(entity, pid)   # extended: an enemy's hidden sniper is invisible (also with
                            # fog off). Everything (drawing, minimap, targeting, AI, entity_at
                            # with visible_to) uses it.
visible_enemies(pid, x=None, y=None, radius=None) -> [Entity]   # enemies pid can see
enemy_near(u, radius) -> bool      # any enemy (seen or not) within radius px (stealth)
ability_state additions: "fortify": {"state", "progress" 0..1 (1 when not switching),
    "time", "fortified", "left" s, "mark_range" px (0 unless marks_artillery)};
    "mark": {"active", "x", "y", "left" s, "range" px (= sight), "radius" px, "duration"};
    "stealth": {"hidden", "reveal" s}; "sabotage": {"target", "progress" 0..1, "planting"};
    "field_repair": {"target", "state" (fix_state), "rate"}; "trophy": {"unlocked",
    "ready" (unlocked, reloaded and fortified), "cooldown", "reload"}
Unit.status_text: "Fortifying n%", "Fortified", "Undeploying n%", "Moving to repair",
    "Repairing vehicle", "Moving to sabotage", "Planting charge n%", "Idle - hidden",
    "Idle - revealed"
```

`smart_action` (P1) also returns `"repair_building"` (bulldozers on an own
damaged completed building) and `"repair"` for a single undamaged
vehicle / helicopter on an own repair station (it parks: `cmd_repair(...,
park=True)`); groups of undamaged units still gather beside the station.
`ability_state(eid)` (P1) now also answers for **buildings**: `{"sell":
{"can","value","reason","refund"}` ("refund": oil the sale also returns from the
queue / research / bought missile), "power": {"can_disable","enabled"}, "research":
research_state}` (research only where `researches`); units: `"sell":
{"can","value","reason"}` (vehicles / aircraft), `"dozer": {"state","fix_id",
"fix_state","build_id","queued"}` (bulldozers).

### 10.6 Simulation rules

* **Start / energy / harvester** [P1]: see 10.1.
* **Disable** [P1]: `cmd_set_enabled(bid, False)` on a building with power < 0.
  Disabled: draws no energy (left out of `power_consumed`), does nothing —
  `Building.update` only ticks `recon_cd`: no production progress, no
  research, no firing (target cleared), no pumping, no repair-pad scan; a
  disabled com station gives no radar and no recon; a disabled repair station
  is not `repair_usable` (units leave it); a disabled heliport is not
  `rearm_pad_usable` (no reloading / landing there); a disabled refinery takes
  no oil (`nearest_refinery` skips it). Queues are kept. Event
  `building_toggled`. Saved (`enabled`).
* **Sell** [P1]: building → `round(paid * 0.8)` (sites are prepaid: 80 % of
  the price whatever the progress) + the whole production queue + research
  refunded; removed from the grid without `destroyed` / stats; units on its
  pad are released; event `sold`. Known trade-off: a refinery sells for 80 %
  although its free harvester stays (as in the classics).
* **Sell units / parking** [P1]: `cmd_repair(ids, st, park=True)` (or a right-click
  of a single undamaged vehicle / heli on the station): it queues for the pad
  like a repair; on the pad at full hp `repair_state "parked"` (helicopters
  hover at `PAD_ALTITUDE`); it leaves the pad (to `pad_exit`) as soon as
  another unit waits for it. Damaged units on the pad (repairing / no_oil) are
  sellable too. `cmd_sell_unit`: flat 80 % of the unit price, an Atlas must
  unload first, infantry cannot be sold; event `sold` (`kind "unit"`), no
  `units_lost`.
* **Bulldozer repairs** [P1]: hp per s = 25 x size factor per dozer, oil per hp
  = `value * 0.35 / max_hp` paid continuously (partial when short); at 0 oil the
  dozer gives up (`insufficient_oil`). Unreachable 4 times → `cannot_build`
  "Building unreachable". Full → `building_repaired` once, dozers go idle.
* **Walls** [P1]: sites block ground movement at once (`pf.set_blocked`); a
  destroyed / sold segment frees the tile. Placing any building (or wall line)
  re-paths moving ground units whose path crosses the new footprint
  (`_repath_through`). Walls are never auto-acquired by units / towers
  (`find_target` skips `auto_target False`), only attacked on explicit orders;
  they do not count for victory; destroyed walls give a "small" explosion.
  Event `wall_placed` (one per line, no `building_placed` per segment);
  `building_complete` comes per segment (APP: no voice line for walls).
* **Research** [P1]: `Building.update` → `World.advance_research` while
  `operational`; completion: `player.upgrades.append`, all entities of the
  player get new factors (`apply_upgrades`, also every later spawn and after
  loading), event `research_complete`; "scanner" unlock gives every light heli
  its box at once. Destroyed building: unfinished part refunded
  (`production_refund`, like the queue).
* **Upgrades** [P1]: U1 via `damage_mult` / `range_mult` of the entity (all
  weapon ranges use `weapon_range`); U2 via `pump_rate(rig)`; U4 via
  `upgrade_heal` in the heal step. Medics scan for patients before they look
  for targets, and shoot (sidearm) only when nobody needs healing.
* **Hawk ammo / rearm** [P2]: every shot of a unit with `ammo_max > 0` costs 1
  (a burst counts once); at 0 it cannot fire, emits `ammo_empty` once and —
  when its order is idle / guard / attack / attack_move (`AUTO_REARM_ORDERS`;
  an explicit move or scanner drop is finished first) — starts an automatic
  rearm (`auto_rearm`: order "rearm", `rearm_return` = where it was) at the
  best heliport (none: "no_pad" hover, `rearm_return` kept); on the pad
  `reload` 0→1 over `rearm_time` s (x `LOW_POWER_REPAIR_FACTOR` on low power);
  then `ammo = ammo_max`, `reloaded` (`ability "ammo"`), and it flies back to
  `rearm_return` (order move; idle there). Any landing also refills ammo,
  bombs (bomber mode) and — at touch-down — the scanner box (`reloaded`,
  `ability "scanner"`). An empty Hawk does not acquire targets. A moving
  helicopter's non-turret gun fires at targets within `AIR_FIRE_CONE` (1.2 rad)
  of its heading (hovering: it turns to them); helis landing, queueing,
  sitting on the pad or flying a scanner drop shoot at enemies in range
  (`_fire_at_will`), they do not chase.
* **Heliport slot** [P2]: `docked_id` is the one heli holding / sitting on the
  slot; a heli within `LAND_CLAIM_PX` (3.5 tiles) of the pad claims it when it
  is free and the (cleaned) `pad_queue` is empty or starts with it, otherwise it
  appends itself to `pad_queue` and hovers at `pad_hover_spot` (2.5 tiles,
  spread by queue place) — rearm_state "waiting". Event `landed` when it
  claims the slot over the pad. A heli done reloading on an automatic rearm
  ("rearm") lifts off at once; a landed ("land") heli lifts off to `pad_exit`
  beside the pad (then idle) when another heli is queued. Any new order lifts
  it off (`release_dock` also leaves the queue). Heliport destroyed /
  disabled / sold: landed and queued helis re-target another heliport, or
  hover in place (`rearm_state "no_pad"`, retry every second). Production of
  a heli while the slot is held spawns it at `pad_hover_spot`.
* **Mode switch** [P2]: see `cmd_set_heli_mode` (10.5): only landed, the
  bombs are unloaded / loaded on the pad, the heli stays landed. The AI ferry
  and the HUD mode buttons must land first (`cmd_land`).
* **Attack-move / attack mode** [P2]: see 10.5. The bomber right-click fix: a
  plain right-click on ground never bombs.
* **Recon** [P2]: `_update_fog` also marks every live reveal circle of a player
  visible + explored (and `cmd_recon` at once); expired reveals are removed
  each tick (the fog returns with the next fog pass); the reveal works like
  normal vision (units / buildings there can be seen and targeted). Needs a
  completed, enabled and powered com station (`operational`); the cooldown
  keeps running while disabled.
* **Scanner** [P2]: the box is a `recon_scanner` unit (owner = dropper): its
  `sight` reveals fog like any unit, `life_t` counts down from `lifetime` (any
  unit with `lifetime > 0`), at 0 it is removed (`expire`: event `expired`, not
  `destroyed`); enemies can shoot it (armour light, ground); it ignores all
  commands (`_units` skips `is_object` units), is never returned by
  `units_in_rect` (no box selection), is not armed (a player with only a box
  left is defeated), never moves (`Unit.update` returns early, push weight 0),
  is not crushed (P3).
* **Fortify** [P3]: 3 s deploy / undeploy (`fortify_t` counts down in
  `Unit._tick_modes`, event `fortify` with the new state, `"mobile"` when it
  is free again), immobile meanwhile: `set_goal` only stops an immobile unit,
  so no order can move it; it keeps shooting (normal range while switching).
  Fortified: `range_mult` x1.5, damage from warheads in `resist_warheads`
  x0.5 (`warhead_factor`, direct and splash). It never chases: a target out of
  reach is dropped (an attack order ends), it does not walk back to a guard
  post, it is not pushed by the separation (push weight 0, only the push-out
  of blocked tiles moves it). A fortified **cannon truck** may also
  auto-target / attack enemies inside an active mark of its owner within
  `w.range_px * upgrade_range * mark_range_mult` (3x its normal, unfortified
  range; with the 150mm cannon 3 x 1.2; the target must be visible;
  `reach_vs` / `weapon_reach` / `find_target`); outside the marks its range is
  the normal fortified 1.5x.
* **Sniper** [P3]: `hidden` is recomputed at the end of every `Unit.update`
  from the movement of that update (separation pushes do not count):
  standing still hides it; `still_pos` is where it stands once it has stood
  still `STEALTH_SETTLE` (1 s); moving no further than `free_move` (1.5 tiles)
  from `still_pos` keeps it hidden unless an enemy unit / building (seen or
  not) is within `detect_range` (3 tiles); otherwise `reveal_t =
  move_reveal` (2 s, so it stays revealed 2 s after it stops). Every shot
  (`World.fire`) sets `reveal_t = shot_reveal` (2 s). `hidden` makes it
  invisible to every enemy (`is_visible_to`, also with fog off): not drawn,
  not on the minimap, not selectable / clickable, never auto-acquired, an
  enemy's weapons do not fire at it even with an explicit order (they lose it
  as a target out of sight), no retaliation against it. Splash, bombs, salvos
  and crushing still hit it. The owner always sees it (GFX: semi-transparent
  when hidden). Snipers auto-acquire (and retaliate against) **infantry
  only**; explicit attack orders on anything they can hit are obeyed.
  Marking does not reveal. Marks live 30 s (also after the sniper died), one
  per sniper; expired marks are removed each tick.
* **Engineer** [P3]: field repair free of oil, `field_repair_rate` hp/s while
  within `field_repair_range` of the vehicle's edge (it follows a moving
  vehicle); done → event `field_repaired`, next damaged vehicle in sight or
  idle. Idle engineers (scan every 0.4 s, before they look for targets)
  repair damaged own ground vehicles within their sight on their own.
  Sabotage: progress `sabotage_t` only while standing within `reach_px` of
  the footprint; leaving the reach / new order / death cancels (progress
  lost); event `sabotage_started` when the charge is first placed; after
  `plant_time` the building is killed (`kill(b, eng.owner, eng.id)`, normal
  `destroyed` event, stats) or a resistant one (main building) takes
  `resistant_damage * max_hp` (`damage`, so `under_attack`); event
  `sabotage` either way. The engineer survives. A planting / repairing
  engineer holds its spot (push weight 0) and does not shoot.
* **Medic / engineer sidearm** [P1/P3]: both carry `sidearm`; they heal /
  repair first and shoot only when idle with nothing to fix.
* **Crushing** [P3]: a ground unit with `crushes` that moved during its own
  update this tick kills enemy infantry (hidden snipers too) whose centre is
  closer than `(r_vehicle + r_inf) * CRUSH_REACH` (checked before the
  separation pass; event `crush`, then the normal `destroyed` / stats /
  veterancy credited to the vehicle). Standing vehicles and own infantry
  crush nobody (pushed aside as before).
* **Trophy** [P3]: units with `trophy`, the `trophy` upgrade and (if
  `needs_fortified`) fortified, `trophy_cd == 0`: each tick (after the units
  moved, before the projectiles) the nearest enemy projectile of `kinds`
  within `range_px` (one aimed at the unit: `range_px + radius`) is destroyed
  without impact, event `intercept`, `trophy_cd = reload`. Projectiles aimed
  at aircraft are ignored, bullets / shells / flak / bombs never intercepted,
  so a salvo still gets through. It protects neighbours too (anything passing
  within the range).

### 10.7 New events

```
{"type":"sold", "pid", "id", "kind": "building"|"unit", "role", "x","y", "amount"}    # P1
    # buildings: "amount" = everything credited, "refund" = the part of it from the
    # refunded queue / research / bought missile (cmd_sell returns the building part)
{"type":"building_toggled", "pid", "id", "role", "enabled": bool}                      # P1
{"type":"building_repaired", "pid", "id", "role", "x","y"}    # dozer repair finished  P1
{"type":"wall_placed", "pid", "ids": [...], "count", "cost"}                           # P1
{"type":"research_started", "pid", "id", "upgrade"}                                    # P1
{"type":"research_complete", "pid", "id" (building or None), "upgrade", "name"}        # P1
{"type":"research_cancelled", "pid", "id", "upgrade", "amount"}                        # P1
{"type":"ammo_empty", "pid", "id", "x","y"}                                            # P2
{"type":"reloaded", ..., "ability": "ammo"|"bomb"|"salvo"|"scanner"}                   # P2
{"type":"landed", "pid", "id", "pad", "x","y"}    # claimed the slot, sinking onto it   P2
{"type":"heli_mode", "pid", "id", "mode"}                                              # P2
{"type":"recon", "pid", "id", "x","y", "radius", "duration"}                           # P2
{"type":"scanner_drop", "pid", "id", "x","y", "scanner": unit id}                      # P2
{"type":"expired", "pid", "id", "role", "x","y"}            # scanner box ran out      P2
{"type":"cannot_move", "pid", "id", "ids", "reason"}        # "Fortified - undeploy first" P3
    # one per command: "id" the first refusing unit, "ids" all of them
{"type":"fortify", "pid", "id", "state", "x","y"}   # deploying|fortified|undeploying|mobile P3
{"type":"mark", "pid", "id", "x","y", "radius", "duration"}                            # P3
{"type":"sabotage_started", "pid", "id", "building", "role", "owner", "x","y"}         # P3
    # pid / id: the engineer; owner: the building's owner; x/y: the engineer
{"type":"sabotage", "pid", "id", "building", "role", "owner", "x","y", "destroyed"}    # P3
{"type":"field_repaired", "pid", "id" (engineer), "unit", "x","y"}                     # P3
{"type":"crush", "pid", "id" (vehicle), "victim", "role", "owner" (victim's), "x","y"} # P3
{"type":"intercept", "pid", "id", "x","y","z", "weapon", "owner" (shooter's)}         # P3
```

### 10.8 Save games

`SAVE_VERSION` stays 1. New entity fields are saved by `_FIELDS` and loaded
only when present (old saves: defaults — full ammo from the def, enabled,
`paid` = price, no research, mobile, not hidden, `still_t` 0); player dicts
gain `upgrades` (default `[]`),
the world dict `reveals` / `marks` (default `[]`).  Upgrade factors are not
saved but recomputed on load.  `saveload.validate` accepts every role of
`ALL_UNIT_ROLES` / `ALL_BUILDING_ROLES`.  Deep fields come from the map seed.

### 10.9 Notes for the other owners

* **GFX**: models for sniper, engineer (both with a gun), recon scanner (small
  box with an antenna), concrete wall (1x1 segment; draw joins toward
  `world.wall_links(b)`), science center (3x3); then clear
  `data.PENDING_MODEL_ROLES` and add `BUILDING_RISE` entries. Disabled
  buildings dark + power-off icon (`not b.enabled`); hidden own snipers
  semi-transparent (`u.hidden`; enemies never see them: `is_visible_to`);
  marks (`marks_of(viewer)`) / reveals as ground circles for their owner;
  fortified / deploying look (`fortify_state`, `fortify_t`); sell, crush,
  intercept (`x, y, z` of the destroyed rocket), sabotage
  (`sabotage_started` / `sabotage`), field repair (an engineer's `last_fire`
  is updated every tick it repairs / plants, like the bulldozer's) and
  scanner drop effects; landed / queued helis.
* **APP**: ATTACK button + `A` (10.5: cursor from `attack_action`, left-click
  `cmd_attack_at`, right-click / Esc cancels), LAND (`L`, `cmd_land`; new
  context cursor `"land"` on an own heliport), mode buttons greyed with
  "Land on a Heliport to switch mode" (`ability_state["heli"]["can_switch"]` /
  `switch_reason`), Ammo n/max (`"ammo"`), FORTIFY (`F`), MARK (`M`),
  RECON (`R`, also on the minimap), DROP SCANNER, REPAIR (bulldozer) /
  field repair / sabotage via right-click (cursors `"field_repair"` /
  `"sabotage"` from `smart_action`); FORTIFY toggles with `cmd_fortify(ids,
  None)` and shows `ability_state["fortify"]` (progress while switching);
  the `cannot_move` event is the "Fortified - undeploy first" notice; MARK
  cursor validity from `can_mark`; DISABLE and SELL (two clicks,
  `SELL_CONFIRM_TIME`) on buildings, SELL on parked units, research panel
  (`research_state`, left-click `cmd_research`, right-click
  `cmd_cancel_research`) in the science center and the barracks, wall drag
  placement (`wall_line` + `wall_plan` ghost with per-segment validity and
  total cost, release → `cmd_build_wall`), "Deep field" tooltip. Hint text in
  menus.py still says "vehicle factory" — use the building names.
* **Tests changed by P2** (expectations the request deliberately changes):
  airborne `cmd_set_heli_mode` calls in the sim tests set `heli_mode`
  directly; the right-click-on-ground bomb asserts in `test_content_fixes.py` /
  `test_content_fixes_ui.py` expect `"move"`; the mode-toggle UI tests and
  `test_content_integration.py` land on a heliport first (`cmd_land`) and bomb
  the fogged HQ with `cmd_attack_at`.  The old airborne ferry tests of
  `test_content_ai.py` became `test_no_ferry_flight_without_a_heliport` and
  `test_leftover_transport_without_a_heliport_sets_its_vehicle_down`; the
  ferry that lands to switch modes is tested in `test_v3_ai.py`.
* **Tests changed by P3**: `tests/test_ai.py::test_hard_outperforms_easy`
  compares the hard and easy AI's losses as a whole (units + buildings):
  crushing, fire and missiles change the scripted duel and a late easy wave
  may still destroy an outlying rig / refinery of the hard AI (which loses
  less than half as many units).
* **AI**: starts with a buggy (scout / harass); harvesters only from the
  factory; science center + upgrades by difficulty; snipers, engineers
  (sabotage, field repair), fortified cannon trucks with sniper marks,
  bulldozer repairs of damaged buildings, `cmd_land` / heli mode switching on
  the pad (the ferry: `cmd_land`, wait for `landed`, `cmd_set_heli_mode`,
  then `cmd_pickup`; back to bomber the same way — bombs need
  `BombDef.reload` on the pad), recon on suspected bases (`cmd_recon` when
  `can_recon`); Hawks rearm on their own (orders "rearm" / "land" belong to
  the simulation like the other ability orders); bombers are sent with
  `cmd_attack_at` / `cmd_bomb` (a right-click on ground no longer bombs);
  selling / walls optional. Fortified units ignore `cmd_move` (one
  `cannot_move` event per command): undeploy them first (`cmd_fortify(ids,
  False)`, 3 s) and keep fortified trucks out of wave orders; use
  `cmd_mark` (sniper sight) to give them targets at up to 3x range; keep
  infantry away from enemy heavy vehicles (crushing); enemy snipers are
  invisible while hidden (do not plan with them). Light towers
  no longer need energy, and Hawks now shoot aircraft (count them as air
  defence for bomb runs).

## 11. Faction update — asymmetric factions, fire and the cruise missile

This section is **binding** for the GFX, APP and AI owners after the
simulation part (implemented: `data.py`, `world.py`, `entities.py`,
`pathfinding.py`; tests in `tests/test_v4_factions.py`).  Sections 2–10 stay
valid unless this section changes them.  Every new field has a default.

### 11.1 What changed

| What | Before | Now |
|---|---|---|
| Raiders `sniper` (Deadeye) | barracks unit of both factions | **Coalition only**. Raider barracks no longer list it, `can_produce` refuses it ("Not available to the Rust Raiders"); Raider snipers in old saves stay as **legacy** units (same def, model and rules — `data.LEGACY_UNIT_ROLES`). Raider fortified cannon trucks keep the generic mark code (they simply have no marks). |
| `flamethrower` | – | Raiders barracks unit (**Torcher**) |
| `catapult_truck` | – | Raiders factory vehicle (**Barrel Slinger**) |
| `napalm` | – | Raiders science-center upgrade (Coalition never sees it) |
| `missile_launcher` | – | Coalition building (**Cruise Missile Launcher**), needs a science center |
| Ground movement | A* on passability | + a **fire cost overlay** (burning tiles cost extra, never block) |

### 11.2 New content and balance (all numbers in `data.py`)

| Role | Faction (name) | Kind | Cost | HP | Notes |
|---|---|---|---|---|---|
| `flamethrower` | Raiders (Torcher) | infantry, barracks | 270 | 60 | speed 38, sight 5, build 8 s, radius 5. `flamethrower`: 12 dmg every 0.3 s (x0.92 faction) = ~37 dps, **2.5 tiles**, warhead `flame`, projectile `flame` (360 px/s, homing), ground only. Each hit leaves a `FLAME_PATCH`; hitting an enemy oil rig sets it **on fire** (`ignites`). |
| `catapult_truck` | Raiders (Barrel Slinger) | vehicle, light armour, factory | 900 | 255 | speed 65, sight 8, build 18 s, radius 12, turret (the throwing arm), `crushes`. `fire_barrel`: 70 dmg warhead `fire`, **11 tiles, minimum range 3 tiles**, reload 5.5 s, splash 48 px (1.5 tiles), projectile `barrel` (240 px/s, arc apex 110 px, **not homing**: flies to where the target was), ground only (buildings too), leaves a `BARREL_FIRE`; ignites a rig it lands on. |
| `missile_launcher` | Coalition (Cruise Missile Launcher) | building 2x2 | 2000 | 900 | power -60, sight 5, build 30 s, needs **science_center**, ability `missile` (`MissileDef`): missile 3000 oil, loads 300 s. `cruise_missile`: 1300 dmg warhead `missile`, splash 80 px (2.5 tiles) with falloff 0.6 (the edge still takes 40 %), projectile `missile` (1100 px/s, arc apex 160 px, not homing, **never intercepted**). |

Upgrade `napalm` (Raiders "Napalm", science center, 1200 oil, 45 s):
`fire_damage_mult` 1.4 and `fire_duration_mult` 1.5 for every burning field
the owner starts (patches, barrels, burning rigs) and the burn time / burn
damage of the rigs it ignites.  Raiders research `cannon_150mm,
drill_improvement, recon_drop, trophy_system, napalm` (+ `medic_training` in
the barracks); the Coalition the old five.

New warheads: `flame` (inf 1.0, light 0.45, medium 0.25, heavy 0.12,
building 0.9, air 0), `fire` (1.0 / 0.9 / 0.6 / 0.35 / 0.8 / 0), `missile`
(1.0 / 1.0 / 0.9 / 0.75 / 1.0 / 0).  One missile on the centre: power plant
(700 / 630), heliport (900 / 810), repair station (1000 / 900) are destroyed;
the main building (3000 / 2700) survives with 1300 damage (~43 % / 48 %); a
heavy tank (800) at the centre dies, units further out are crippled.

Burning fields (`FireDef(kind, radius, duration, intensity)`):

| Field | Radius | Duration | Intensity | Started by |
|---|---|---|---|---|
| `FLAME_PATCH` (`"patch"`) | 0.75 tiles | 2.5 s | 0.6 | every flamethrower hit (at the target; on a building at its edge facing the shooter; pushed along the line of fire so it never reaches the shooter itself) |
| `BARREL_FIRE` (`"barrel"`) | 2 tiles | 8 s | 1.0 | every barrel impact |
| `RIG_FIRE` (`"rig"`) | 2 tiles around the rig centre | 8 s | 1.0 | a burning oil rig (the rig itself is not hurt by its own field) |

Damage per second inside a field = `FIRE_DPS[armor] * intensity`:
infantry 30, light 24, medium 10, heavy 3, building 6, **air 0** — **own
units burn too**.  Overlapping fields add up to at most `FIRE_STACK_CAP` =
1.5.  Heavy armour (`FIRE_SLOW`: heavy x0.5) drives at half speed while in a
fire.  A burning rig takes `RIG_BURN_DPS` = 40 hp/s for 8 s (320 of 600 hp;
with napalm 56 hp/s for 12 s, which burns it down) and pumps nothing.
Other constants: `FIRE_PATH_COST` 8 (A* extra cost per burning tile),
`FIRE_REPATH_MIN` 4 s, `FIRE_MAX_FIELDS` 160, `FIRE_ESCAPE_TILES` 5.

**Roles waiting for models (done).** flamethrower, catapult_truck and
missile_launcher were kept in `data.PENDING_MODEL_ROLES` until their models
existed; the tuple is `()` again.  The Raider barracks produce soldier,
rocket_soldier, medic, engineer, flamethrower; the Raider factory buggy,
cannon_truck, aa_jeep, rocket_truck, heavy, harvester, catapult_truck;
`construction_menu("coalition")` has missile_launcher after science_center.
The global `CONSTRUCTION_MENU` holds both factions' buildings — use
`construction_menu(faction)`.

### 11.3 `data.py` — new fields, constants and functions

```python
class FireDef:   kind="patch"|"barrel"|"rig"; radius (tiles); duration (s); intensity; radius_px
FLAME_PATCH, BARREL_FIRE, RIG_FIRE                       # the three FireDefs above
class WeaponDef: min_range=0.0 (tiles; min_range_px); homing=True; fire=None (FireDef);
                 ignites=False; splash_falloff=1.0     # splash f = 1 - falloff * d / splash
                 projectile: + 'flame' | 'barrel' | 'missile'
class MissileDef: weapon="cruise_missile"; cost=3000; load_time=300.0; radius_px
class UnitDef:     available: bool = True   # this faction may train it
class BuildingDef: available: bool = True; missile: MissileDef|None; abilities += 'missile'
class UpgradeDef:  available: bool = True; fire_damage_mult=1.0; fire_duration_mult=1.0
# base dicts take "factions": (fid, ...) (default: all) -> available per faction def.
# Every def exists for BOTH factions (look-ups never fail, legacy units load).
BuildingDef.produces / .researches  # only roles / upgrades available to that faction
unit_available(f, role); building_available(f, role); upgrade_available(f, uid)
faction_units(f) -> UNIT_ROLES the faction has; faction_buildings(f) -> BUILDING_ROLES it has
construction_menu(f) -> CONSTRUCTION_MENU filtered by availability (use this, not
                        CONSTRUCTION_MENU, for the bulldozer's menu)
faction_upgrades(f) -> UPGRADE_IDS it can research
LEGACY_UNIT_ROLES = {"coalition": (), "raiders": ("sniper",)}   # still in old saves
FIRE_DPS, FIRE_SLOW, FIRE_STACK_CAP, FIRE_PATH_COST, FIRE_REPATH_MIN, FIRE_MAX_FIELDS,
FIRE_ESCAPE_TILES, RIG_BURN_DPS
CONSTRUCTION_MENU / UNIT_ROLES / BUILDING_ROLES stay the union of both factions.
```

### 11.4 Entity attributes (read-only for GFX / APP / AI)

```python
class Entity:
    has_min_range: bool          # some weapon has a minimum range (derived, not saved)
    min_range_vs(target) -> px   # 0 unless every weapon that can hit target has a minimum
class Unit:
    fire_t: float                # world.time the burn pass last found it in a fire
    in_fire(world) -> bool       # standing in a fire now (heavy armour is slowed)
class Building:
    burn_t: float; burn_by: pid|None; burning -> bool   # oil rig on fire (s left, igniter)
    missile_state: ""|"loading"|"ready"; missile_progress: 0..1; missile_paid: float
    status_text: "On fire! (n s)", "Loading missile n%[ (halted)]", "Missile ready"
class Projectile:
    kind: + 'flame' (short homing stream), 'barrel' (lobbed: target_id None, arcs to
          (tx, ty)), 'missile' (target_id None, shooter_id = launcher id, arcs high)
```

World state: `world.fires` — list of dicts `{"id", "pid" (who started it),
"x", "y" (world px), "radius" (px), "start", "until" (world time), "duration"
(s, napalm included), "intensity" (x FIRE_DPS, napalm included, before the
stack cap), "kind" ("patch"|"barrel"|"rig"), "source" (burning rig id or
None)}`; `world.next_fire_id`.  Both saved.  The path finder's overlay
(`pf.fire`, `pf.extra`, `pf.fire_tiles`, `pf.burning(tx, ty)`) is derived.

### 11.5 World commands and queries

```python
# fire
add_fire(pid, x, y, fdef, source=None) -> dict   # start a field (napalm of pid applied);
                     # a "patch" within 0.75 r of another patch of pid only refreshes it, a
                     # field of the same source is extended; >= FIRE_REPATH_MIN s re-paths
                     # ground units whose path crosses it (not those whose goal is inside)
ignite_rig(rig, pid) -> bool   # completed rig: burn_t = max(burn_t, 8 s * napalm), field
                     # RIG_FIRE (source rig.id), event rig_burning when it starts burning
burn_rig(rig, dt)    # (Building.update) damage + countdown, event rig_extinguished
fire_factor(pid, attr) -> float          # "fire_damage_mult" / "fire_duration_mult"
is_burning(x, y) -> bool; fire_at(x, y) -> intensity (capped); fires_near(x, y, r) -> [dict]
fire_strength(f) -> 0..1                 # burn time left / duration (GFX fade-out)
fire_cells(x, y, r) -> [(tx, ty)]        # tiles a field covers (path overlay)
fire_escape(u) -> (x, y)|None            # nearest reachable non-burning tile (<= 5 tiles)
# cruise missile (launcher id = bid)
can_buy_missile(bid) -> (bool, reason)   # "No missile", "Under construction", "Loading n%",
                                         # "Missile ready", "Needs 3000 oil"
cmd_buy_missile(bid) -> bool             # pays, missile_state "loading" (event missile_bought;
                                         # short of oil: insufficient_oil, else cannot_build)
cmd_cancel_missile(bid) -> int           # while loading: full refund (event missile_cancelled)
advance_missile(b, dt)                   # (Building.update) only while operational: paused
                                         # when disabled or on low power; done -> "ready"
can_launch_missile(bid) -> (bool, reason)  # "Disabled", "Loading n%", "Buy a missile first",
                                         # "Under construction" (power is not needed to launch)
can_target_missile(pid, x, y) -> bool    # on the map and the tile VISIBLE to pid right now
                                         # (fog off: always; explored-but-dark: no; a recon
                                         # reveal / scanner box makes it visible)
cmd_launch_missile(bid, x, y) -> bool    # ready + target visible, else cannot_build with the
                                         # reason ("Target not visible"); missile from the
                                         # launcher centre (z 24) to (x, y, 0); state "" again
missiles_in_flight(pid=None) -> [Projectile]
missile_state(bid) -> {"state", "progress" 0..1 (1 when ready), "left" s, "load_time", "cost",
    "loading", "ready", "halted" (loading but not operational), "can_buy", "buy_reason",
    "can_launch", "launch_reason", "radius" px, "damage", "in_flight"}   # {} otherwise
ability_state(bid) buildings: + "missile": missile_state(bid) (launchers),
    "burning": {"left" s, "by" pid} (a burning rig)
can_build_role / can_produce / can_research: "Not available to the <faction name>" for the
    other faction's content (checked first).
```

### 11.6 Simulation rules

* **Lobbed weapons**: a weapon with `homing False` fires at the target's
  position at the moment of the shot (`Projectile.target_id` None, `tz` 0);
  the impact only does splash (own units are not hit by splash, as before).
  `min_range`: `update_weapons` never fires that weapon at a target closer
  than it, `find_target` skips such targets, and a unit told to attack one
  (or retaliating) **backs off** straight away from it until it is beyond the
  minimum range + 1 tile, then fires (fortified units cannot back off).
* **Flame / barrel impacts** (`projectile_impact` → `_impact_fire`): with
  `ignites`, an enemy completed oil rig that is the direct target or under the
  impact point is set on fire (`ignite_rig`); with `fire`, `add_fire` at the
  impact point (a flame on a building: at its edge facing the shooter). A
  field that would reach the ground unit that fired it is moved along the
  line of fire until it does not (`_fire_clear_of_shooter`: a Torcher next
  to its target never sets itself on fire).
  Events `barrel_impact` (barrels) / `missile_impact` (missiles) after the
  usual `impact`.
* **Burning fields** (`World._update_fires`, after the separation step): expired
  fields are removed every tick (overlay too); every `FIRE_EVERY` = 6 ticks
  (0.2 s) the burn pass damages every alive ground entity whose shape is
  inside a field (units: centre distance minus half their radius; buildings:
  footprint distance) — own and enemy alike, walls and scanner boxes
  included, aircraft never, carried vehicles never — with `FIRE_DPS[armor] *
  min(sum of intensities, FIRE_STACK_CAP) * 0.2 s`.  Credit: the owner of the
  strongest field there (`damage(..., by_pid)`: under_attack, stats, `destroyed
  by`); own fire credits nobody; no retaliation (no attacker id).  Units found
  in fire get `fire_t = time` (`in_fire` for `FIRE_HOLD` 0.3 s → heavy armour
  x0.5 speed).  **Idle** ground units (order "idle", not moving / waiting for a
  path / fortified / docked) found in a fire step out: order "move" to
  `fire_escape(u)`, then idle there.  Busy units (attacking, guarding,
  harvesting, building, fortified) stay.
* **Fire avoidance** (D5): every field puts its `fire_cells` on the path
  finder's overlay; A* adds `FIRE_PATH_COST` per burning tile (so it detours up
  to ~8 tiles per burning tile and goes through when there is no other way —
  a unit is never trapped); path smoothing and the shared-path shortcut never
  draw a straight line through a burning tile.  New fields burning
  `FIRE_REPATH_MIN` s or longer (barrels, rigs) re-path the ground units whose
  remaining path crosses them, once (`_repath_through(..., skip_goals_inside)`);
  flame patches (2.5 s) only affect new searches (no A* storms).  This applies
  to every ground unit of both players, human and AI alike.
* **Burning rig**: `burn_t` counts down in `Building.update` (also while
  disabled; before production / pumping), `RIG_BURN_DPS * napalm` damage per s
  credited to `burn_by`, no pumping while `burning`, harvesters may still load
  its stored oil (they burn a little, heavy armour); re-igniting extends it.
  At 0: `rig_extinguished`.  Its field keeps burning to its own end (8 s, or
  longer when re-ignited) even if the rig is destroyed meanwhile.
* **Patches** merge (same owner, within 0.75 x radius → refresh `start` /
  `until` / `duration`), so a flame stream on one spot keeps one patch.
  Beyond `FIRE_MAX_FIELDS` the oldest patch (else the field closest to its
  end) is dropped.
* **Cruise missile**: one per launcher.  `cmd_buy_missile` pays 3000;
  `missile_progress` += dt / 300 while the launcher is `operational` (complete,
  enabled, powered); `missile_ready` event at 1.  Launch needs a ready missile,
  an enabled launcher and a currently visible target point.  The projectile
  (kind `missile`) flies at 1100 px/s (a medium map diagonal in ~3–4 s); the
  trophy system only takes `rocket` projectiles and flak never shoots
  projectiles, so it cannot be intercepted.  Impact: splash 80 px, `f = 1 -
  0.6 * d / 80` (buildings: footprint distance, 0 when hit inside), x
  `damage_multiplier("missile", armour)`, never own entities, never aircraft.
  Selling the launcher refunds a bought missile in full (with the 80 % of the
  building); destruction refunds the unloaded part (`production_refund`).
* **Raider snipers** (legacy): unchanged section 10 rules.

### 11.7 New events

```
{"type":"ignite", "pid", "id" (fire id), "x","y", "radius", "duration", "kind"}   # new field
{"type":"rig_burning", "pid" (rig owner), "id" (rig), "x","y", "by" (igniter), "duration"}
{"type":"rig_extinguished", "pid", "id", "x","y"}
{"type":"barrel_impact", "pid", "id" (shooter), "x","y", "radius" (splash px), "fire_radius"}
    # + the usual "impact" (warhead "fire", splash 48)
{"type":"missile_bought", "pid", "id" (launcher), "cost"}
{"type":"missile_cancelled", "pid", "id", "amount"}
{"type":"missile_ready", "pid", "id", "x","y"}
{"type":"missile_launched", "pid", "id", "x","y" (launcher), "tx","ty", "eta" (s)}
{"type":"missile_warning", "pid" (the WARNED player), "by" (launching player), "id", "eta"}
    # APP: "Missile launch detected!" (no target position is given away)
{"type":"missile_impact", "pid", "id" (launcher), "x","y", "radius"}
    # + the usual "impact" (warhead "missile", splash 80)
"shot" events now also carry weapon "flamethrower" / "fire_barrel" (no shot for missiles)
```

### 11.8 Save games

`SAVE_VERSION` stays 1.  World dicts gain `fires` / `next_fire_id` (default
`[]` / 1; the path overlay is rebuilt on load), unit dicts `fire_t`, building
dicts `burn_t`, `burn_by`, `missile_state`, `missile_progress`,
`missile_paid` (all default when missing).  Missiles / barrels / flames in
flight are ordinary projectile dicts.  Raider snipers in old saves load and
keep working (`saveload.validate` accepts every role of `ALL_UNIT_ROLES`).

### 11.9 Notes for the other owners

* **GFX**: models for `raiders_flamethrower` (crouched trooper with fuel tanks
  and a nozzle), `raiders_catapult_truck` (scrap truck with a throwing arm on a
  turret base: `turret_angle`; a barrel in the cup), `coalition_missile_launcher`
  (2x2 pad with an erector / silo; show `missile_state` "loading" / "ready",
  e.g. the missile rising with `missile_progress`), plus `BUILDING_RISE`; models
  are only needed for the faction that has the role (`unit_available` /
  `building_available`; keep `raiders_sniper` for `LEGACY_UNIT_ROLES`) — make
  `SpriteBank.warmup` skip unavailable pairs or add simple models for them;
  then clear `PENDING_MODEL_ROLES` (11.2; done).  Draw `world.fires` as flickering
  ground fires (radius, fade with `fire_strength(f)`, smoke; patches small,
  barrel fields big, rig fires around the rig; `b.burning` rigs: flames on the
  derrick).  Projectiles: `flame` (short orange stream / fireball from the
  nozzle), `barrel` (tumbling burning barrel on its arc, shadow on the ground),
  `missile` (big missile with a long smoke trail, climbing from the launcher;
  the viewer's OWN missiles are drawn after the fog so a strike over unseen
  ground stays visible to the player who ordered it).
  Effects: `ignite`, `barrel_impact` (splash of burning oil), `missile_impact`
  (large blast, screen shake), `missile_launched` (launch plume), heavy
  vehicles in fire may show heat shimmer.  Fires are visible through the fog
  only where the viewer sees (`tile_visible`).
* **APP**: use `data.construction_menu(faction)` for the bulldozer menu (the
  global `CONSTRUCTION_MENU` holds both factions' buildings) and
  `defn.produces` / `defn.researches` as before (already per faction).
  Launcher panel from `ability_state(bid)["missile"]`: BUY MISSILE (3000,
  `can_buy` / `buy_reason`, right-click cancels while loading →
  `cmd_cancel_missile`), progress bar + time left (+ "halted" when unpowered /
  disabled), LAUNCH (hotkey e.g. `N`, enabled when `can_launch`) → target mode:
  cursor green where `can_target_missile(pid, x, y)`, red elsewhere (main view
  and minimap), left-click `cmd_launch_missile`, right-click / Esc cancels.
  Messages / voice: `missile_warning` for the warned player ("Missile launch
  detected!"), `missile_ready` ("Missile ready"), `rig_burning` for the rig
  owner ("Oil rig on fire!").  Sounds for flame shots, barrel throws /
  impacts, missile launch / impact, fire crackle.  Tooltips: "On fire" for
  burning rigs; the HUD unit info of the catapult can show its minimum range.
* **AI**: Raiders — train flamethrowers (vs infantry / buildings, escort them;
  order them onto enemy oil rigs: `cmd_attack(ids, rig)` sets the rig on
  fire), catapult trucks behind the wave vs clusters / defences / base
  buildings (they back off by themselves when enemies come within 3 tiles;
  keep own infantry out of the barrel fields — the fire hurts own units), and
  research `napalm`; never plan snipers / marks for the Raiders (no snipers;
  legacy ones may still be used).  Coalition — build the launcher when rich
  (needs a science center, 2000 + 3000 per missile), `cmd_buy_missile`, then
  fire at high-value **visible** targets (`can_target_missile`): power plants
  (low power cripples the base), refineries, factories, heliports, science
  centers, clustered units; never the main building expecting to kill it
  (1300 < 3000).  Both: pathing around fire is automatic (A*); keep waves out
  of `world.fires` when choosing gather / siege spots (`is_burning`,
  `fires_near`); expect the burn pass to move idle units out of fires.
  `tests/test_v3_ai.py` changed (D1): `test_ai_trains_and_uses_the_new_units`
  requires snipers only from Coalition AIs; `test_snipers_and_engineers_are_
  trained_but_capped` uses a Coalition AI (and checks that the Raiders AI never
  picks a sniper); `test_hard_ai_walls_sieges_and_rearms` requires sieges
  again (the Raiders besiege with catapult trucks: siege kind `"lob"`, the
  Coalition with sniper marks: `"mark"`).


### 11.10 Integration notes

Played end to end through the real App for both factions (sections 10 and
11; `tests/test_v4_integration.py`).  Changes made during integration:

* **AI**: a ferry flight only starts when a usable heliport exists (the mode
  is switched on the pad); a broke AI without a bulldozer buys one first
  (even under attack), sells at most one building every
  `EMERGENCY_SELL_PAUSE` s (missile launcher first) and production keeps
  `AIController.emergency_need` (bulldozer + refinery) while not defending,
  so a base is no longer sold off building by building.
* **HUD**: selection details that do not fit end with "..." on the last
  visible line; the PLACING label of a short build button sits between the
  hotkey and cost badges (left out when there is no room).
* **Tests**: the old airborne ferry tests became
  `test_no_ferry_flight_without_a_heliport` /
  `test_leftover_transport_without_a_heliport_sets_its_vehicle_down`;
  `test_hard_outperforms_easy` compares units + buildings lost; no test
  is xfailed any more.


## 12. Build queue — bulldozers queue construction sites (Ctrl + click)

Binding for SIM, APP, GFX and AI (implemented in `world.py`, `entities.py`,
`input.py`, `hud.py`; tests in `tests/test_v5_queue.py`).  Sections 2–11
stay valid; the bulldozer queue reuses the wall line's `Unit.build_queue`
(section 10), so wall building, resume-by-right-click, AI construction and
save games work as before.  Also part of this update: the production queue of
every producing building holds **`data.MAX_QUEUE` = 10** units (section 5).

### 12.1 World commands and queries

```python
cmd_build(dozer_id, role, tx, ty, queue=False) -> bool
    # queue=False: as before (a busy bulldozer is redirected; the earlier
    #   unfinished site stays placed; its build queue is cleared).
    # queue=True: the site is placed and paid exactly the same way (foundation,
    #   blocks its tiles, event building_placed), but a bulldozer that is
    #   constructing (build_plan non-empty) keeps its job and appends the site
    #   to its build_queue (event build_queued).  An idle / otherwise busy
    #   bulldozer starts at once (no build_queued).
cmd_build_wall(dozer_ids, cells, queue=False) -> int
    # queue=True: constructing bulldozers append their share of the line to
    #   build_queue; the others start on it as before.  wall_placed gets
    #   "queued": bool (True if at least one bulldozer queued it).
build_plan(dozer_id) -> list[int]
    # [current site] + queued sites, unfinished own live sites only, in the
    # order they will be built (duplicates dropped); [] when not constructing.
sell_value(bid)      # a site with build_progress == 0 refunds 100 % of paid
                     # (started sites keep the 80 % rule of section 10)
```

### 12.2 Rules

* When the current site is finished, destroyed, sold or lost to another
  owner, the bulldozer takes the next valid site of `build_queue` (sites no
  other own bulldozer works on first — groups on a wall line spread out; for
  a single bulldozer simply the queue order) and drives there.  Sites that
  are gone or complete are dropped from the queue.
* A site the bulldozer cannot reach (`MAX_BUILD_TRIES` failed approaches,
  event `cannot_build` "Construction site unreachable") is skipped when more
  sites are queued; it stays as a foundation.
* `clear_orders` empties the queue: STOP, any new non-queued order (move,
  repair, a plain `cmd_build`, `cmd_resume_build` ...) clears it; the queued
  sites stay as foundations (resume them by right-click).  Losing the main
  building gives the whole job up as before.
* A dead bulldozer leaves its sites as foundations.
* Saved and restored with the unit (`build_queue`; old saves: `[]`).

### 12.3 Event

```python
{"type": "build_queued", "pid", "id" (site), "dozer", "role", "pos"}
    # pos: 1-based place of the site in build_plan (2 = right after the current one)
```

### 12.4 APP / GFX

* **Input** (`InputController`): a left-click in placement mode with Ctrl
  held (`KMOD_CTRL` on the event or `app.ctrl_held()`) calls
  `try_place(queue=True)` → `cmd_build(..., queue=True)` for the selected
  bulldozer with the shortest `build_plan` (then the one whose plan ends
  nearest, `queue_dozer`).  Placement stays active
  (`InputController.queue_placing`) while Ctrl is held; choosing another type
  in the menu keeps queueing; releasing Ctrl ends placement mode (checked in
  `update`, never in the middle of a wall drag), as do right-click / Esc.
  Ctrl + drag in wall mode → `cmd_build_wall(..., queue=True)` and the wall
  tool stays active while Ctrl is held.  Ctrl + 1..9 and Ctrl + right-click
  (force move) are unchanged.
* **Overlay** (`InputController.draw_overlay` → `_draw_build_queue`): for
  every selected own bulldozer with a plan (`build_queue_routes()` →
  `[(dozer, [sites])]`) a thin dashed route from the bulldozer through its
  sites and a numbered badge on each site (1 = current, green; 2, 3 ...
  amber); a site shared by several selected bulldozers is numbered once.
  While placing with Ctrl held, a "Build queue #n" plate follows the mouse.
* **HUD**: `Hud.build_status(unit)` → `(site name, queued count)` or None;
  the status line of a selected constructing bulldozer reads
  "Building X - Queue: n" (in the compact construction-menu header of small
  windows it replaces the icon: "Building X" / "Queue: n" + health bar).
  Build-menu tooltips add "Ctrl+click: add to build queue" (walls:
  "Ctrl+drag: add to build queue").  Messages: `build_queued` → "X added to
  the build queue (#n)", `wall_placed` with `queued` → "Wall: n segments
  queued (... oil)".
* **AI**: may use `queue=True` but does not have to; production respects
  `data.MAX_QUEUE` (= 10) through `cmd_train`.

## 13. Artillery and transport rework

Binding for the UI (APP), GFX, sound and AI owners after the simulation part
(implemented: `data.py`, `world.py`, `entities.py`; tests in
`tests/test_v7_artillery.py`, `tests/test_v7_transport.py`,
`tests/test_v7_misc.py`).  Sections 2–12 stay valid unless this section
changes them.  Every new field has a default, old saves load.  **No new event
types** were added (the sound test voices every event type): the new
situations reuse `landed`, `pickup`, `unload`, `impact`, `explosion`, `shot`,
`mark` and `cannot_move` with extra keys (13.7).

### 13.1 What changed

| What | Before | Now |
|---|---|---|
| Coalition `cannon_truck` | "Cannon Truck", needs a factory | **"Artillery"** (role id unchanged; Raiders keep "Boomstick Truck", described as artillery), prereqs `("com_station",)` → lock reason "Requires Com Station" (Raiders: their com station's name) |
| `heavy` (both factions) | needs a power plant | prereqs `("science_center", "power_plant")` → "Requires Science Center" |
| Sniper rifle | 9 tiles, sight 10 | **13.5 tiles** (x1.5), sight **14** (MARK reaches as far as the sniper sees) |
| Sniper marks | 30 s, auto-shelled by fortified trucks | **stay** until replaced / cleared / the sniper dies; shelled **only on order** (FIRE AT MARK), imprecisely |
| Fortified artillery | 1.5x range | 1.5x range **and a 4-tile dead zone** (`FortifyDef.min_range`); the heavy tank's fortify is unchanged |
| ATTACK (A) | enemy = attack, ground = attack-move | **force attack**: any entity (enemy, own, neutral) or a ground point; ground = fire at that point (`cmd_attack_move` still exists for scripts / the AI, no key) |
| Atlas mode switch | only landed on the pad | landed on an own pad **or hovering idle within 2.5 tiles of a free own pad** (it then lands there); bombs loaded never block it |
| Atlas transport | hooks one vehicle while hovering | **one vehicle XOR up to 10 infantry**; loading and unloading need a **landing** on a clear spot; landed it is a ground target; passengers die with it |
| Harvester | dies | with oil on board it **explodes** (area damage to everyone + a short fire) |
| Bulldozer | builds / repairs | also **rams buildings** on order (I2); Raiders upgrade **Scrap Plating** (`heavy_armor`) |

### 13.2 `data.py`

```python
FortifyDef.min_range = 0.0 (tiles; cannon_truck 4.0), .min_range_px
FortifyDef.mark_splash = 32.0      # px: splash of a shell fired into a mark (at least)
FortifyDef.mark_scatter = 0.35     # the mark circle grows by this at full mark reach
MARK_PERMANENT = 1e9; MarkDef.duration = MARK_PERMANENT      # marks stay
RamDef(dps=25, reach=1.05 tiles, warhead="ram", unlock="ram_light", event_every=0.5)
BlastDef(radius=2.5 tiles, damage=250, warhead="blast", min_radius=1.0, fire, min_fire=0.75,
         chain=2.2)   # loaded harvesters in it: + chain x falloff x own load x max hp
BLAST_FIRE = FireDef(kind="blast", radius=1.75, duration=5, intensity=1)
HARVESTER_BLAST = BlastDef(fire=BLAST_FIRE)
DAMAGE_TABLE["ram"]   = infantry 0, light 1.0, medium 0, heavy 0, building 1.0, air 0
DAMAGE_TABLE["blast"] = 1.0 / 1.0 / 0.85 / 0.65 / building 0.8 / air 0
UnitDef.troop_capacity (heavy_heli 10), .ram (bulldozer RamDef()), .blast (harvester)
UnitDef.can_ram, .can_carry_troops; can_attack_cmd now includes the ram (bulldozers
    get the ATTACK button)
UpgradeDef.armor_mult (damage taken), .ram_mult (ram damage)
"heavy_armor": Raiders only ("Scrap Plating"; Coalition name "Heavy Armor" is never
    shown), science center, 1000 oil, 40 s, roles ("bulldozer",), armor_mult 0.6,
    ram_mult 1.5, unlocks ("ram_light",)
LANDED_ALTITUDE = 3 (z of a transport landed in the field), BOARD_REACH = 0.9 tiles,
BOARD_PATIENCE = 20 s (a landed transport waits that long for its infantry),
CARGO_DWELL = 0.5 s (on the ground before lifting / setting down)
```

### 13.3 Entity attributes (read-only for GFX / APP / AI)

```python
Entity.air_layer        # True for aircraft that are NOT landed in the field: the hit
                        # layer (weapons, splash, fire, bombs use it).  Unit.is_air stays
                        # "is a flying type" (movement, drawing height, separation).
Entity.ground_range() / ground_min_range() / weapon_min_range(w, air=False)
Unit.touchdown          # transport landed in the field to load / unload (ground target)
Unit.passengers         # [Unit] infantry on board (NOT in world.entities; carried_by =
                        # heli id; saved nested like Unit.carried)
Unit.cargo_count, .cargo_room (0 while a vehicle hangs below), .has_cargo
Unit.load_ids           # pickup order: ids still to load (vehicle or infantry)
Unit.land_pos           # where it lands (pickup / unload), Unit.cargo_t (s on the ground)
Unit.carry_state        # pickup: "to_unit" -> "landing" -> "loading";
                        # unload: "to_drop" -> "landing" -> "unloading"
                        # (old saves: "hooking" -> "to_unit", "lowering" -> "to_drop")
Unit.board_id           # infantry with order "board": the transport it walks to
Unit.fire_pos           # order "attack_ground": the point it fires at
Unit.mark_id            # order "bombard": the mark it shells
Unit.attack_force       # the current attack / ram is a force attack (own targets allowed)
Unit.upgrade_armor, .upgrade_ram   # cached upgrade factors (1.0)
Unit.plated             # upgrade_armor < 1 (Scrap Plating): DRAW EXTRA ARMOUR PLATES
Unit.has_min_range      # also True for a fortified artillery (dead zone)
Projectile.force        # impact hurts the shooter's side too (never the shooter)
Projectile.splash       # px override of the weapon's splash (mark shells) or None
New orders: "attack_ground", "bombard", "ram", "board" (all count as busy for the AI's
    ABILITY_ORDERS where it matters: "bombard", "board" should be added there).
```

### 13.4 World commands and queries

```python
# -- force attack (J1) ---------------------------------------------------------
cmd_attack(ids, target_id, force=False) -> int
    # force=True (ATTACK): own / neutral targets allowed (friendly fire); units
    # that cannot hit the target ignore it (one cannot_move "Cannot attack that
    # target"); without force (right-click) own targets are ignored and unarmed
    # units move toward the enemy as before.  Bomber Atlas: bomb run (own target:
    # on its spot); bulldozers: order "ram" (can_ram); fortified units refuse
    # targets beyond their range (FORTIFIED_REASON) or inside the dead zone
    # (MIN_RANGE_REASON "Too close - inside the minimum range").  Towers in ids
    # take the target in range.  Returns units / towers given the target.
cmd_attack_ground(ids, x, y) -> int
    # order "attack_ground": close in until (x, y) is within a ground weapon's
    # range (backing off out of a minimum range), then fire at the point until
    # STOP / a new order; splash hits whatever stands there (own too); MGs just
    # hit the ground.  Bombers: bomb run on the point.  No ground weapon (and
    # bulldozers): refused, one cannot_move "Cannot attack the ground".
attack_action(ids, x, y) -> "bombard" | "attack" | "force_attack" | "bomb" | "ram"
                           | "attack_ground" | ""      ("": nobody can - invalid cursor)
    # "bombard" only if some selected artillery may fire at that mark
    # (artillery_can_fire_at_mark); immobile (fortified / switching) units only
    # count for targets / points between their minimum range and their range.
cmd_attack_at(ids, x, y) -> same string; fortified artillery + a click inside an own
    mark -> cmd_fire_at_mark; else entity under the cursor (any owner) ->
    cmd_attack(force=True); else cmd_attack_ground.  "" emits one cannot_move
    with the reason (MARK_RANGE_REASON / FORTIFY_FIRST_REASON, FORTIFIED_REASON,
    MIN_RANGE_REASON, else "Cannot attack that").
    # attack_ground on a ground unit: it paths to World.fire_spot(u, x, y, rng,
    # min_rng) - the nearest reachable tile with the point between min_rng and
    # ~90 % of rng; none (a point in a wide lake) or still out of range after
    # MAX_BUILD_TRIES approaches: cannot_move "Target out of reach", idle.
# -- sniper marks and the artillery (G2-G5) -----------------------------------
marks: dicts {"id", "pid", "sniper", "x", "y", "radius" px, "placed", "until"}
    ("until" = placed + MARK_PERMANENT; GFX: age = time - placed, no expiry blink)
cmd_mark(sniper_id, x, y) -> bool        # replaces the sniper's mark (new id)
cmd_clear_mark(sniper_id) -> bool        # CLEAR MARK (no event)
mark_of(sniper_id), marks_of(pid), mark_by_id(mark_id), mark_at(pid, x, y) -> dict|None
mark_rings(mark) -> {"inner": px, "outer": px}
    # outer = 3 x the artillery's normal range (150mm included; 18 tiles base);
    # inner = the distance from which no scattered shell can land in the
    # fortified dead zone: (min_range + R) / (1 - R x mark_scatter / outer)
    # for a mark of radius R (~6.8 tiles for the 4-tile dead zone and a
    # 2.5-tile mark).  fire_at_point also pushes any shell that would land in
    # the shooter's dead zone out to its edge.  An artillery whose centre is
    # between the rings (distance to the mark centre) AND that is fortified can
    # bombard it.  Draw both rings for the owner when a sniper / an artillery is
    # selected or the mark is hovered (faintly otherwise is fine).
is_artillery(u) -> bool                  # fortify.mark_range_mult > 0 (cannon_truck)
artillery_can_fire_at_mark(uid, mark_id=None) -> (bool, reason)
    # reasons: "Not artillery", "No mark", "Fortify first",
    #          "Out of range - place between the rings and fortify"
    # mark_id None: the nearest own mark between its rings
mark_for(uid, mark_id=None) -> dict|None # the mark it would shell
cmd_fire_at_mark(ids, mark_id=None) -> int
    # order "bombard" for each artillery that may; others: one cannot_move with
    # the reason.  Shells (normal reload) land at a random point inside the mark
    # (radius x (1 + 0.35 x distance / mark reach)), splash >= 32 px, hurt
    # everyone there (own units too).  Ends on STOP / new order / undeploying /
    # the mark gone (replaced, cleared, sniper dead).  Right-click (cmd_smart)
    # into an own mark with fortified artillery selected = the same.
fire_at_point(shooter, weapon, x, y, mark=None)   # (update_weapons) one ground shot
find_target: no longer extends into marks; skips targets inside min ranges.
# -- Atlas (H1 / H2) ------------------------------------------------------------
can_set_heli_mode(eid, mode) -> (bool, reason)
    # True when landed on an own pad OR idle / holding within PAD_SWITCH_TILES
    # (2.5) of an own usable pad whose slot is free.  Reasons: "Land on a Heliport
    # to switch mode", "Unload the vehicle first", "Unload the passengers first".
cmd_set_heli_mode(ids, mode) -> int      # hovering beside the pad: lands there
    # (order "land"); bombs -> 0 (transport) / reloaded on the pad (bomber)
can_load(heli, e) -> bool                # own vehicle (can_lift) or own infantry with room
can_lift(heli, v)                        # + the transport must be empty (no passengers)
landing_spot(x, y, heli) -> (x, y)|None  # passable, no building, no ground unit
cmd_load(heli_ids, target_ids) -> int    # vehicles: nearest empty heli each; infantry
    # fill the rest (8 each, nearest first; their order "board").  Returns helis ordered.
cmd_pickup(heli_ids, vehicle_id) -> bool # = cmd_load(heli_ids, [vehicle_id]) > 0
cmd_board(inf_ids, heli_id) -> int       # infantry board an own transport (joins a
    # landing in progress); refusals: cannot_move "No room on board" /
    # "Switch to transport mode".  Returns infantry ordered.
board(heli, inf)                         # (entities) infantry gets in: leaves entities
unload_cargo(heli) -> bool               # (entities) vehicle set down / passengers out
cmd_unload(heli_ids, x, y)               # any cargo: fly, land on landing_spot, unload,
    # take off; no spot -> unload_failed (as before)
carrier_of(uid)                          # also finds passengers (keeps control groups)
carried_units(pid)                       # vehicles only (as before)
# -- bulldozer and harvester (I1 / I2 / K3) -------------------------------------
can_ram(u, t, force=False) -> bool       # enemy buildings (walls, sites too); light
    # ground vehicles with "ram_light" (heavy_armor); own targets only with force;
    # never infantry / aircraft.  Bulldozers never ram on their own.
harvester_blast(h, by_pid)               # (kill) loaded harvester fireball
kill(e, by_pid, by_id, blast=True)       # blast=False: cargo dying with its Atlas
damage(): units take amount x upgrade_armor
# -- right-click (cmd_smart / smart_action) ---------------------------------------
# bulldozer on an enemy building (or light vehicle with Scrap Plating) -> ram
#   (smart_action "attack"); infantry on an own transport with room -> board
#   (smart_action "pickup"); transport on own infantry / vehicle -> load
#   ("pickup"); transport with cargo on ground -> unload; fortified artillery
#   into an own mark -> bombard ("attack").
```

`ability_state(uid)` additions:

```python
"attack": {"ground": bool (has a ground weapon), "ram": bool, "order": "attack" |
           "attack_ground" | "bombard" | "ram" | "", "point": (x, y) | None}
"fortify": + "min_range" px
"bombard": {"can", "reason", "marks" (own marks), "mark" (id being shelled | None),
            "inner", "outer"}                      # artillery only
"mark": + "id", "permanent": True, "age" s, "rings": mark_rings | None
           ("left" is huge now: do not show a countdown)
"heli": + "passengers", "capacity", "passenger_roles", "carry_state", "touchdown",
          "boarding" (ids still expected)
"dozer": + "ram" (target id | None), "plated", "ram_light"
```

### 13.5 Simulation rules

* **Marks** have ids (`World.next_mark_id`, saved); a sniper keeps one mark;
  marking does not reveal it.
* **Fortified artillery**: auto-targets visible enemies within 1.5x range but
  never inside the dead zone (also not via `cmd_attack`, `cmd_attack_ground`,
  retaliation); a target that drifts into the dead zone is dropped.  Mobile
  artillery has no minimum range.  The bullet resistance stays.
* **Bombardment** is manual only (B1's automatic fire into marks is gone).
* **Force attack** targets stay attacked until destroyed / replaced / STOP;
  a ground point forever until STOP.  Friendly fire credits nobody.
* **Transport**: the Atlas flies to the cargo, chooses `landing_spot` next to
  it (a vehicle: next to the vehicle; infantry: their centroid), lands
  (`LANDED_ALTITUDE`, a vehicle sling at `CARRY_HANG_Z + 2`), emits
  `landed` (`field: True`), and is a ground target until it lifts again.
  A vehicle is lifted after `CARGO_DWELL`; infantry walk over and board one
  by one (`pickup` with `infantry: True`); it takes off when full, when every
  expected passenger is in, or after `BOARD_PATIENCE`.  Unloading: lands at
  the drop point, vehicle set down / passengers placed around it (`unload`
  with `infantry`, `count`), takes off.  If the transport dies, passengers
  die (`destroyed` each); a harvester on the sling does not explode.
* **Harvester blast**: radius `max(1, 2.5 x load)` tiles, centre damage
  `250 x load`, linear falloff to 0 at the edge, warhead `blast`, every ground
  unit / building (own too, aircraft not), credited to the killer; a
  `BLAST_FIRE` field (radius `max(0.75, 1.75 x load)` tiles, 5 s).  A loaded
  harvester caught in it also takes `chain x falloff x its load x its max hp`
  (tank rupture, `BlastDef.chain = 2.2`): one right beside it (about 1.6
  tiles, full load) explodes in turn, one further out only loses hp.
* **Muzzle flash** (`data.MUZZLE_FLASH`, counter-play against the 13.5-tile
  sniper and 18-tile bombardment): a hit by a unit at least 7 tiles away that
  the victim's owner cannot see adds a `World.reveals` entry `{"kind":
  "flash", "src": shooter id, ...}` for that player (1 tile, 3 s; refreshed
  per shooter, saved).  A sniper is seen only during its own shot reveal.
  GFX draws it as a pulsing red ring with ticks (`View._draw_reveals`).  The
  AI remembers glimpses (`AIController.flash_seen`) and hunts stand-off
  shooters (stealth or fortified) that shell its base area with
  `counter_hunters` home units, vehicles first against snipers
  (`_manage_counterfire`, job `AIController.counter`, saved).
* **Ram**: within `reach` of the footprint / vehicle edge it deals
  `dps x upgrade_ram x warhead factor` per second; buildings are approached via
  `build_spot` (4 tries, then cannot_build "Target unreachable").
* **Scrap Plating** applies to existing and new Raider bulldozers
  (`apply_upgrades`), carried units and passengers too.

### 13.6 Save games

New unit fields (`fire_pos`, `mark_id`, `ram_t`, `passengers`, `load_ids`,
`land_pos`, `cargo_t`, `board_id`, `attack_force`), projectile fields
(`force`, `splash`) and `World.next_mark_id`; old marks get ids and become
permanent; old hooking / lowering transports land instead.

### 13.7 Events (existing types, new keys)

```python
{"type": "landed", "pid", "id", "x", "y", "pad": None, "field": True, "loading": bool}
{"type": "pickup", ..., "infantry": True, "passengers": n}      # a soldier boarded
{"type": "unload", ..., "infantry": True, "count": n}           # passengers got out
{"type": "impact", "x", "y", "z", "warhead": "ram", "splash": 0, "ram": True,
 "pid", "id", "target"}                                          # blade hit (every 0.5 s)
{"type": "explosion", "x", "y", "z": 0, "size": "large", "air": False, "blast": True,
 "radius" px}                                                    # harvester fireball
{"type": "shot", ..., "ground": True, "mark": id | None}         # force fire at a point
{"type": "mark", ..., "mark": id, "duration": MARK_PERMANENT}
{"type": "cannot_move", "pid", "id", "ids", "reason"}            # refusals (attack,
    # fire at mark, board / load "No place to land there")
```

### 13.8 Notes for the other owners

* **APP (input / HUD)**: `attack_cursor` must map the new `attack_action`
  results — a distinct force-attack cursor for `"force_attack"` and
  `"attack_ground"`, `"ram"` → attack cursor, `"bombard"` → artillery cursor,
  `""` → invalid; the ATTACK tooltip / README controls describe the force
  attack.  New buttons: **FIRE AT MARK** on a selected artillery whenever own
  marks exist (hotkey suggestion: the next free key, e.g. `B`; disabled with
  `ability_state["bombard"]["reason"]`; click = `cmd_fire_at_mark(ids)` on
  the nearest mark, or target mode + click on a mark = that `mark_id`),
  **CLEAR MARK** on a sniper with a mark (`cmd_clear_mark`), and the MARK
  button status must not show a countdown any more.  UNLOAD must use
  `has_cargo` (passengers too); sidebar "Passengers n/8" or "Carrying: X".
  Right-click with infantry on an own Atlas = board (`smart_action` says
  "pickup"); the `cannon_truck` is "Artillery" in all texts; README tables:
  artillery needs a Com Station, the heavy tank a Science Center, sniper
  range 13.5, Scrap Plating, harvester explosion, bulldozer ram.
* **GFX**: draw the mark rings (13.4), marks without the expiry blink (use
  `placed`), the Atlas on the ground while `touchdown` (z ≈ 3; rotor wash on
  `landed` with `field`), boarding infantry, the harvester fireball
  (`explosion` with `blast`), ram sparks (`impact` warhead `ram`), plated
  bulldozers (`Unit.plated`), shells landing scattered in a mark.
* **Music** (`music.py`): every piece is synthesised in a low-priority child
  process (`compose_main`, started as `python -c ...` or, in the packaged
  game, as `<exe> --compose-music <piece> <cache dir> <fallback wav>` -
  `main.py` hands that over before anything else); the generator thread only
  waits for it, so the game loop never competes with the synthesis for the
  GIL.  Without a working child process it falls back to the paced
  in-thread synthesis (`Pacer`).
* **Sound**: optional — `impact` warhead `ram` (metal scrape), `explosion`
  with `blast` (big fireball), `pickup` / `unload` with `infantry` (boots
  instead of the winch / clunk).
* **AI**: (1) sieges: the trucks must now be ordered to bombard —
  `cmd_fire_at_mark([truck ids], mark_id)` once fortified between the rings
  (`mark_rings`); marks stay, so clear / move them (`cmd_mark`) when the
  target is gone; three AI tests are marked `xfail` until then
  (`test_v3_ai.py::test_hard_ai_walls_sieges_and_rearms`,
  `::test_wave_besieges_defences_with_fortified_trucks_and_a_sniper`,
  `test_v4_ai.py::test_coalition_ai_fires_cruise_missiles_at_what_it_sees`).
  (2) Build order: the artillery needs a com station and the heavy tank a
  science center (`can_produce` explains) — do not stall waiting for them.
  (3) Research `heavy_armor` (Raiders) when bulldozers ram; bulldozers may
  ram walls in the way (`cmd_attack(dozers, wall_id)`).  (4) Ferrying still
  works through `cmd_pickup` / `cmd_unload` (now with landings; `carry_state`
  values changed); troop transport via `cmd_load` / `cmd_board` is optional.
  (5) Add "bombard", "board", "attack_ground" and "ram" to `ABILITY_ORDERS`
  where the AI must not re-task such units.

## 14. Balance tweaks

Binding for the UI (APP), GFX, sound and AI owners after the simulation part
(implemented: `data.py`, `world.py`, `entities.py`, `mapgen.py` (field
capacity only, no generation change); tests in `tests/test_v8_sim.py`).
Sections 2–13 stay valid unless this section changes them.  Every new field
has a default, old saves load.  **No new event types** (the sound test voices
every event type): the new situations reuse `mark`, `cannot_move`,
`cannot_build` and `missile_launched` with extra keys (14.6).

### 14.1 What changed

| What | Before | Now |
|---|---|---|
| Fortified artillery (`cannon_truck`) | 1.5x range | **2.1x** (`FortifyDef.range_mult`; +40 %); dead zone unchanged (4 tiles); the heavy tank stays 1.5x |
| Shells into a sniper mark | scatter `R x (1 + 0.35 d / reach)` from up to 3x range | scatter **x0.75** (`FortifyDef.mark_precision`), outer ring **4.5x** range (`mark_range_mult`); the inner ring stays where it was (`mark_inner_ref = 3.0`: computed for the old reach and unscaled scatter, so still no shell can land in the dead zone) |
| STOP FIRING | – | toggle on units with `UnitDef.can_hold_fire` (abilities `"hold_fire"`: artillery and heavy tank) |
| Target choice of idle / guarding / attack-moving units | nearest (armed -1 tile, buildings +2 tiles) | `World.target_score` (14.4): weapon effectiveness and threats count; ammo-limited units (Hawk) skip armour and buildings |
| Harvesters | only at oil rigs | also **directly on SHALLOW fields** (no rig) at half the load rate, only the first 30 % of a field's capacity |
| Rust Raiders | Boomstick Truck (artillery), Trophy System | **neither** (`UnitDef.available` / `UpgradeDef.available` False; legacy trucks of old saves keep working, a researched Trophy System of an old save is dropped, a running one is refunded) |
| Main building | start only, not buildable | **bulldozers build it** (4000 oil, 45 s, no prerequisite, both factions the same cost; buildable without an own main building); several per player are fine; never sellable |
| Refinery | 1000 | **2000** (still with its free harvester; sells for 1600) |
| `STARTING_OIL` | 2500 | **3500** (the usual opening stays affordable) |
| Sniper | MARK (area) | + **DESIGNATE** a single enemy ground unit for a **homing** cruise missile |

### 14.2 `data.py`

```python
FortifyDef.mark_precision = 1.0 (artillery 0.75), FortifyDef.mark_inner_ref = 0.0 (artillery 3.0)
cannon_truck: FortifyDef(range_mult=2.1, mark_range_mult=4.5, min_range=4.0,
              mark_precision=0.75, mark_inner_ref=3.0), factions=("coalition",),
              abilities ("fortify", "hold_fire")
heavy: abilities ("fortify", "hold_fire"); UnitDef.trophy is None for factions without
       the Trophy System upgrade (the Raiders)
sniper: abilities ("mark", "designate")
UnitDef.can_hold_fire ("hold_fire" in abilities), UnitDef.can_designate ("designate")
UpgradeDef "trophy_system": factions ("coalition",); Raiders texts never promise the
       artillery / the Trophy System (cannon_150mm: tower + heavy tank)
LEGACY_UNIT_ROLES["raiders"] = ("sniper", "cannon_truck")
main_building: cost 4000, build_time 45, buildable (in CONSTRUCTION_MENU before the wall),
       sellable False, flat cost (both factions)
refinery: cost 2000
STARTING_OIL = 3500
FIELD_LOAD_FACTOR = 0.5          # scooping a shallow field: x HARVEST_LOAD_RATE
SURFACE_OIL_SHARE = 0.3          # share of a field's capacity harvesters may scoop
AMMO_MIN_EFF = 0.3               # ammo-limited units never AUTO-target below this
DESIGNATE_RANGE_MULT = 1.2       # x the sniper's weapon range (16.2 tiles)
DESIGNATE_FOLLOW_STOP = 0.8      # a following sniper closes in to this share of it
```

`mapgen.OilField.capacity` (the original reserve; saved in `GameMap.to_dict`
as `"capacities"`, old saves: the generated reserve), `.surface_floor`
(`capacity x (1 - SURFACE_OIL_SHARE)`), `.surface_oil` (reserve above the
floor; 0 on deep fields).  Oil pumped by rigs counts too.

### 14.3 Entity attributes (read-only for GFX / APP / AI)

```python
Unit.hold_fire          # STOP FIRING is on (no shot at all: no auto target, no
                        # retaliation, no bombardment shell, no ordered fire)
Unit.left_post          # an idle unit moved off its guard post to fight (walks back)
Unit.field_id           # harvester scooping a shallow field directly: the field id
Unit.scoop_pos          # ... the spot on it (one tile, spread over the field)
Unit.field_auto         # ... picked automatically (switches to an own rig when one is free)
Unit.harvest_state      # new values "to_field", "scooping" (status "Collecting oil (slow)")
Unit.designate_id       # sniper, order "designate": the designated enemy unit
Unit.designate_pos      # its last designated position
Projectile.track_id / .track_pid   # homing cruise missile: the designated unit / the
                        # player whose designation it follows (None: plain missile)
New order: "designate" (status "Designating target" / "Following the designated target";
    AI: add it to ABILITY_ORDERS).
Building.paid: 0 for a pre-placed (start) main building.
```

### 14.4 World commands and queries

```python
# -- STOP FIRING (R3) ---------------------------------------------------------
cmd_hold_fire(ids, on=True) -> int       # on=None toggles each unit; only units with
    # can_hold_fire (others ignored); returns units switched.  ON: the target is
    # dropped, attack / attack_ground orders end (idle on the spot), attack-move
    # becomes a move; a "bombard" order is KEPT (paused: no shells) and goes on
    # when switched OFF while the mark exists.  cmd_attack / cmd_attack_ground /
    # cmd_attack_move / cmd_fire_at_mark switch it OFF and execute.
ability_state(uid)["hold_fire"] = {"on": bool, "paused": "bombard" | ""}
    # APP: toggle button "STOP FIRING" (active look while on; hotkey suggestion W),
    # selection info shows status_text() "Holding fire" / "Fortified - holding fire".
# -- target choice (R4) ---------------------------------------------------------
target_score(ent, e, d=None) -> px      # lower is better: gap + (1 - min(1, eff)) x
    # 4 tiles (eff = effectiveness: best data.damage_multiplier of ent's weapons that
    # can hit e's layer) + 2 tiles for buildings - 1 tile for armed units - 1 more
    # if it can hurt ent (a threat) - 1 tile for ent.last_attacker
effectiveness(ent, e) -> float
find_target(ent, radius=None)            # best target_score; None while hold_fire;
    # ammo-limited units (ammo_max > 0) skip targets with effectiveness < AMMO_MIN_EFF
    # (heavy armour, buildings) - explicit cmd_attack still allowed
# Simulation: an idle unit re-evaluates its AUTO target every scan and switches when
# another scores TARGET_SWITCH_MARGIN (1.5 tiles) better (ordered targets are never
# replaced); retaliation replaces a harmless auto target by the attacker in range
# (keeps ordered targets and threats); a unit that left its guard post to fight
# walks back once nothing is left to shoot (also when the target died / fled out of
# sight); a turreted ground unit chasing a target closes in to 85 % of its range
# instead of stopping on the edge; a flying helicopter's chin gun fires on a move
# order within AIR_FIRE_CONE (with ammunition, effectiveness filter as above).
# -- direct field harvesting (R5 / R11) ------------------------------------------
cmd_harvest_field(harvester_ids, field_id) -> int
    # own harvesters drive onto the field (field_spot spreads them over its free
    # tiles) and scoop at HARVEST_LOAD_RATE x FIELD_LOAD_FACTOR until full, then
    # unload at a refinery and come back.  Own complete rig on it: = cmd_harvest at
    # the rig.  Refused (one cannot_move with field_problem): deep field
    # (DEEP_FIELD_NOTE), surface oil gone (SURFACE_DEPLETED_NOTE), depleted, a rig.
field_problem(field_id) -> str, field_scoopable(field_id) -> bool
oil_field(field_id) -> OilField|None, field_rig(field_id) -> Building|None
field_at_px(x, y) -> OilField|None, field_for(u) -> OilField|None, field_spot(u, f)
oil_field_note(field_id) -> str          # field TOOLTIP line:
    # SHALLOW_FIELD_NOTE "Shallow field - harvesters can collect directly (slow)"
    # DEEP_FIELD_NOTE "Deep field - needs an oil rig"
    # SURFACE_DEPLETED_NOTE "Surface oil depleted - build an oil rig"
field_info(field_id) -> {"id", "deep", "reserve", "capacity", "surface_left",
                         "scoopable", "rig", "note", "harvesters"}
scoop_field(u, f, dt), rig_for(u, exclude=None)        # (entities)
harvester_seek_work(u): own rig first, else (with a refinery) the nearest
    scoopable shallow field (field_auto); nothing: idle as before.
cmd_smart / smart_action: harvesters right-clicking a scoopable shallow field (or
    one with an own rig) -> harvest there; smart_action says "harvest".
# -- main building (R9) -----------------------------------------------------------
can_build_role(pid, "main_building") needs no main building; construction_problem(
    pid, role=None) is "" for role "main_building"; a site of it is built without
    one.  has_main_building: any complete one.  Victory: a bulldozer counts as an
    asset while its owner has the oil for a main building.
# -- sniper designation (R12) -------------------------------------------------------
designate_range(u) -> px                 # 1.5 x the sniper's weapon range (gap)
can_designate(sniper_id, target_id) -> (bool, reason)
    # a VISIBLE enemy ground unit (no aircraft, buildings, scanner boxes, hidden
    # snipers, carried units) within designate_range.  Reasons: "Cannot designate",
    # DESIGNATE_TARGET_REASON "Designate an enemy vehicle or soldier",
    # "Target not visible", DESIGNATE_RANGE_REASON "Out of range"
cmd_designate(sniper_id, target_id) -> bool     # order "designate" (replaces the old
    # designation); refused: one cannot_move with the reason.  Does not reveal the
    # sniper; it does not shoot; it FOLLOWS the target beyond designate_range (moving
    # reveals it per the stealth rules).  Ends (sniper idle): a new order / STOP,
    # cmd_clear_designation, target or sniper dead, the target hidden / carried, a
    # cruise missile hit (the tracked target or anything designated in the blast).
cmd_designate_at(sniper_id, x, y) -> bool       # DESIGNATE target mode: unit under (x, y)
cmd_clear_designation(sniper_id) -> bool        # CLEAR (no event)
designations(pid=None) -> [{"sniper", "pid", "target", "target_pid", "role", "x", "y"}]
designations_seen_by(pid)                # own designations + those on pid's units
designation_of(sniper_id), is_designated(target_id, pid=None), designated_at(pid, x, y)
is_visible_to(unit, pid): True while a sniper of pid designates it (fog only;
    hidden snipers stay hidden)
ability_state(sniper)["designate"] = {"active", "target", "x", "y", "following", "range"}
# -- homing cruise missile ----------------------------------------------------------
cmd_launch_missile(bid, x, y, target_id=None) -> bool
    # target_id (or, without it, a unit under (x, y) designated by the owner): homing
    # missile (Projectile.track_id) - follows the unit while the designation lasts,
    # then flies on to the last designated position; blast as before (splash only).
    # A target_id that is not designated: cannot_build "Target not designated".
cmd_launch_at_designation(bid, sniper_id=None) -> bool   # TARGET DESIGNATED quick
    # option (None: the owner's designation nearest to the launcher); no
    # designation: cannot_build "No designated target"
missile_state(bid) += {"designations": designations(owner), "can_launch_designated"}
```

### 14.5 Save games

New unit fields (`hold_fire`, `left_post`, `field_id`, `scoop_pos`,
`field_auto`, `designate_id`, `designate_pos`), projectile fields
(`track_id`, `track_pid`), map `capacities`.  Old saves: defaults (no hold
fire, no designation, capacity = generated reserve); a Raiders player's
`trophy_system` upgrade is dropped (a running research of it refunded);
Raiders cannon trucks keep working (fortify, bombard if they have marks).

### 14.6 Events (existing types, new keys)

```python
{"type": "mark", "pid", "id": sniper, "mark": None, "x", "y", "radius": 0, "duration": 0,
 "designate": True, "target": unit id, "target_pid"}            # designation placed
{"type": "missile_launched", ..., "target": id | None, "homing": bool}
{"type": "cannot_move", "pid", "id", "ids", "reason"}           # designation / field
                                                                # harvesting refusals
{"type": "cannot_build", "pid", "reason"}   # "Target not designated", "No designated
                                            # target" (launch)
```

### 14.7 Notes for the other owners

* **APP (input / HUD)**: STOP FIRING toggle (14.4, suggested key `W`, check it
  is free); sniper **DESIGNATE** (target mode, suggested key `D`; click an
  enemy unit = `cmd_designate_at`; button state from
  `ability_state["designate"]`, CLEAR = `cmd_clear_designation`, refusal
  reasons from `can_designate`); LAUNCH target mode: a click on a designated
  unit already makes a homing missile (`cmd_launch_missile` resolves it), plus
  a **TARGET DESIGNATED** quick button when `missile_state()["designations"]`
  is not empty (`cmd_launch_at_designation`).  Harvester cursor on scoopable
  shallow fields (`smart_action` "harvest"); oil field tooltip
  `oil_field_note` / `field_info`.  The main building in the bulldozer menu
  (4000); no SELL for it.  The Raiders' factory / science center lists come
  from `data` (no artillery, no Trophy System; lock text "Not available to
  the Rust Raiders" via `can_produce` / `can_research`).  README: artillery
  2.1x / 4.5x / precise, STOP FIRING, Raiders without artillery and Trophy
  System, main building 4000, refinery 2000, starting oil 3500, shallow
  fields, designation.
* **GFX**: the pulsing **red dot** on every target of
  `designations_seen_by(player)` (and a faint laser line from the sniper for
  its owner); a homing missile is a normal `missile` projectile (it just
  turns); harvesters scooping on a field (state "scooping": use the loading
  animation).
* **Sound**: `mark` with `designate` may use a laser beep; the helicopter
  rotor change (R6) is sound-only.
* **AI**: the Raiders cannot train `cannon_truck` or research
  `trophy_system` (use catapult trucks / heavies); the refinery costs 2000 and
  the start oil is 3500; harvesters may scoop shallow fields early
  (`cmd_harvest_field`, `field_info`); a second main building only when rich;
  more than one main building may exist and losing one is no defeat; add
  "designate" to `ABILITY_ORDERS`; optional: designate a valuable unit near a
  sniper and `cmd_launch_at_designation` when a missile is ready; ammo-limited
  Hawks no longer auto-target armour (order them explicitly if needed).

## 15. Patrol Jeep and MedVehicle

Binding for the UI (APP), GFX, sound and AI owners after the simulation part
(implemented: `data.py`, `world.py`, `entities.py`, `saveload.py`; tests in
`tests/test_v9_sim.py`).  Sections 2–14 stay valid unless this section
changes them.  Every new field has a default, old saves load.  **Two new
event types** (`med_vehicle`, `med_heal`, 15.6) — `sound.py` must mention
both (`tests/test_v6_sound.py::test_every_world_event_is_voiced`); boarding,
unloading and bailing out reuse `pickup` / `unload` with extra keys.

### 15.1 What changed

| What | Before | Now |
|---|---|---|
| `buggy` | both factions ("Scout Buggy" / "Dune Buggy") | **Raiders only** (`factions=("raiders",)`): the Coalition Factory no longer lists it, `can_produce` → "Not available to the Iron Coalition".  Coalition buggies of old saves are **legacy** units (`LEGACY_UNIT_ROLES["coalition"] = ("buggy",)`: same def, model and rules, keep working). The Dune Buggy is unchanged. |
| `patrol_jeep` | – | **Coalition only** ("Patrol Jeep"; Raiders: "Not available to the Rust Raiders"), Factory, no other prerequisite |
| `START_UNITS` | `("bulldozer", "buggy")` for everybody | **per faction**: `{"coalition": ("bulldozer", "patrol_jeep"), "raiders": ("bulldozer", "buggy")}`; use `data.start_units(faction)` |
| Troop transport | Atlas only (air, lands to load) | + the Patrol Jeep (ground, **2 infantry**, never vehicles, no landing); the Atlas behaves exactly as before |
| Passengers when the carrier dies | die (Atlas) | Atlas: die (unchanged); **Patrol Jeep: bail out** alive with half their current hp |
| MedVehicle | – | a Patrol Jeep with **exactly 2 medics** on board + **Advanced Medic Training** heals up to **5** own infantry at once |

### 15.2 `data.py`

```python
WEAPONS["jeep_mg"]: "Roof Machine Gun", 10 dmg, 5 tiles, 0.25 s, mg, bullet, turret
class MedVehicleDef: medics=2; medic_role="medic"; upgrade="medic_training";
                     max_targets=5; range=3.0 (tiles; range_px); name="MedVehicle";
                     scan_every=0.25 (s, target choice); pulse_every=1.0 (s, med_heal events)
UnitDef.med_vehicle: Optional[MedVehicleDef] = None        # patrol_jeep only
UnitDef.ground_transport -> bool    # troop_capacity > 0 and not flying (the jeep);
                                    # can_transport stays the Atlas' "transport" ability
"patrol_jeep": vehicle, light armour, hp 220, speed 105 (buggy 120), turn 4.0, sight 8,
    cost 450, build 10 s, vehicle_factory, weapons ("jeep_mg",), radius 10,
    troop_capacity 2, med_vehicle MedVehicleDef(), factions ("coalition",), crushes False
"buggy": factions ("raiders",) (Coalition description: "No longer built ...")
vehicle_factory.produces: + "patrol_jeep" (after "buggy"; filtered per faction as usual)
START_UNITS: Dict[faction, Tuple[role, ...]]; start_units(faction) -> tuple
LEGACY_UNIT_ROLES["coalition"] = ("buggy",)
BAIL_OUT_HP_LOSS = 0.5   # share of the CURRENT hp a bailing-out passenger loses
```

### 15.3 Entity attributes (read-only for GFX / APP / AI)

```python
Unit.passengers          # also the jeep's riders (NOT in world.entities, carried_by =
                         # jeep id, saved nested); their x / y follow the jeep
Unit.cargo_room / has_cargo / cargo_count   # generic (jeep: capacity 2)
Unit.board_ready         # infantry ordered to board can get in now: Atlas touchdown,
                         # or a jeep with order "pickup" (carry_state "loading")
Unit.med_active          # the jeep is a MedVehicle right now (saved)
Unit.med_targets         # ids of the infantry it heals right now (saved)
Unit.med_t, Unit.med_pulse_t   # timers (saved)
Unit.display_name        # "MedVehicle" while med_active, else defn.name  (HUD: use this)
Unit.status_text()       # jeep: "Waiting for passengers n/2", "Idle - n/2 on board",
                         # "MedVehicle - healing n", "MedVehicle - ready"
```

### 15.4 World commands and queries

```python
# -- generalised troop transport (Atlas + Patrol Jeep) ---------------------------
troop_carrier(u) -> bool        # can take infantry now: Atlas in transport mode, or a
                                # ground troop carrier (always)
can_load(carrier, e)            # own infantry with room (any infantry role); vehicles
                                # only for the Atlas (can_lift: the jeep never lifts)
cmd_load(carrier_ids, target_ids) -> int   # jeep: order "pickup", carry_state "loading"
    # at once - it STOPS and waits (no landing); the infantry get order "board" and get
    # in when within radius + BOARD_REACH of it (World.board); the jeep goes idle when
    # full, when everybody is in or after BOARD_PATIENCE (20 s).  It shoots meanwhile.
cmd_board(inf_ids, carrier_id) -> int      # also the jeep (stops it; "No room on board")
board(carrier, inf)                        # event pickup + "ground": bool
cmd_unload(ids, x, y)           # jeep: (x, y) IGNORED - passengers get out around the
                                # jeep where it is, at once (unload_here); Atlas unchanged
unload_here(jeep) -> int        # passengers out now (a waiting pickup ends, any other
                                # order - e.g. a move - goes on); none fits: unload_failed
cmd_unload_here(ids) -> int     # UNLOAD button for both: jeeps at once, an Atlas lands
                                # where it hovers (= cmd_unload(ids, u.x, u.y))
bail_spot(x, y, p, max_radius=6) -> (x, y)|None   # free walkable, non-burning spot
troop_carriers(pid, ground=None) -> [Unit]         # carriers that can take infantry now
carrier_of(uid)                 # finds jeep passengers too, also of a jeep under an Atlas (control groups)
# -- right-click (cmd_smart / smart_action) ---------------------------------------
# infantry on an own jeep with room -> "board" (smart_action "pickup"); engineers on a
#   DAMAGED own jeep repair it instead ("field_repair"), the others board.
# jeep on own infantry it can load -> "pickup" (cmd_load).  jeep with passengers on the
#   ground / anything else -> the usual move / attack (NO unload by right-click).
# -- MedVehicle ---------------------------------------------------------------------
med_vehicle_check(u) -> (bool, reason)   # reasons: "Not a Patrol Jeep",
    # "MedVehicle: needs 2 medics on board (n/2)" (exactly 2 medics needed),
    # "MedVehicle: needs Advanced Medic Training" (the faction's upgrade name)
med_vehicle_state(uid) -> {"active", "reason", "name" (display name), "medics", "needed",
    "upgrade" (researched), "upgrade_name", "targets" [ids], "max_targets", "range" px,
    "rate" hp/s}                         # {} for units without a MedVehicleDef
med_heal_rate(pid, mv=None) -> hp/s      # medic heal_rate x heal_mult x heal_speed_mult
med_heal_candidates(u) -> [Unit]         # <= 5 damaged own infantry within 3 tiles
    # (centre distance - patient radius), lowest hp share first; never vehicles,
    # aircraft, carried units, enemies or the jeep itself
update_med_vehicle(u, dt)                # (Unit.update, every tick)
med_vehicles(pid=None, active=True) -> [Unit]  # active=False: jeeps that are not (yet)
med_heal_targets(pid=None) -> {infantry id: jeep id}   # GFX heal effect
unit_name(uid) -> str                    # display name ("MedVehicle" when active)
ability_state(jeep):
    "passengers": {"count", "capacity" (2), "roles", "ids", "names", "loading" (order
                   pickup), "boarding" (ids still expected), "can_unload"}
    "med_vehicle": med_vehicle_state(uid)
    "sell": reason "Unload the passengers first" while it carries anybody
```

### 15.5 Simulation rules

* **Boarding** (ground): the jeep stands still with order `"pickup"` (it may be
  nudged by the separation pass), infantry walk to it (`"board"`) and get in
  within `radius + BOARD_REACH` (0.9 tiles); passengers leave
  `world.entities`, ride along (their position follows the jeep), never shoot,
  never take damage (fire, splash), are never healed by MedVehicles and are
  saved inside the jeep.  Giving the jeep another order ends the pickup (the
  walkers go idle, as with the Atlas).
* **Unloading**: `cmd_unload` / `cmd_unload_here` / the UNLOAD button put the
  passengers on free spots around the jeep (behind it first, `drop_spot`
  within 3 tiles; who does not fit stays inside).  A jeep with passengers
  that is right-clicked somewhere just drives there.
* **Bail-out**: when the jeep is destroyed (`kill`, not as cargo of a dying
  Atlas) its passengers get out alive around the wreck (`bail_spot`: passable,
  not burning, free; else the nearest free walkable tile up to 6 / 12 tiles;
  a jeep dying in a fire puts them outside the fire), each losing
  `BAIL_OUT_HP_LOSS` (50 %) of its current hp (at least 1 hp left), idle.
  Only the jeep counts as lost.  Event `unload` with `bailout: True`.  A jeep
  carried by a dying Atlas dies with its riders (Atlas rule).  The Atlas'
  own passengers still die with it.  A jeep killed by a projectile impact or a
  harvester blast lets its riders out only after that impact is fully
  resolved (direct hit, splash, new fire): they are not hit by the same
  splash again and `bail_spot` already sees the new fire.  Riders that
  return to the map get their upgrade factors refreshed (`apply_upgrades`),
  and `_apply_all_upgrades` also covers the riders of a jeep in an Atlas sling.
* **MedVehicle**: every tick `update_med_vehicle` checks the condition
  (exactly 2 passengers of role `medic`, owner has `medic_training`): this
  works for jeeps built before the research the moment it completes, and
  reverts at once when a medic gets out (unload, bail-out).  Every
  `scan_every` (0.25 s) it picks `med_heal_candidates` (most damaged first,
  max 5); each tick every patient still in range and damaged gets
  `med_heal_rate * dt` (10 x 1.6 x 1.4 = 22.4 hp/s for the Coalition) — while
  standing or moving, whatever its order.  The medics inside never heal on
  their own (they are not on the map).  It keeps its MG.  No healing of
  vehicles, aircraft or itself.
* **Not a crusher** (light, `crushes` False); repaired at the Repair Station
  and by engineers; sold there for 80 % only when empty; fire avoidance /
  force attack as every ground vehicle; can be lifted by an Atlas (with its
  riders inside).

### 15.6 Events

```python
# new types (sound.py must mention them)
{"type": "med_vehicle", "pid", "id" (jeep), "x", "y", "active": bool, "reason"}
    # the jeep became / stopped being a MedVehicle (APP: "MedVehicle ready")
{"type": "med_heal", "pid", "id" (jeep), "x", "y", "targets": [ids], "count"}
    # at most every pulse_every (1 s) while it heals (GFX: green pulse on the targets;
    # sound: soft heal chime, throttled)
# existing types, new keys
{"type": "pickup", ..., "infantry": True, "passengers": n, "ground": bool}   # boarded
{"type": "unload", ..., "infantry": True, "count": n, "ground": bool}         # got out
{"type": "unload", ..., "bailout": True, "ground": True, "ids": [...]}        # jeep died
{"type": "unload_failed", "pid", "id", "x", "y"}          # jeep: nobody fits outside
{"type": "cannot_move", ..., "reason": "No room on board"}
```

### 15.7 Save games

New unit fields `med_active`, `med_targets`, `med_t`, `med_pulse_t` (defaults
when missing); jeep passengers are the existing nested `passengers` list.
`saveload.validate_world` also checks passengers (known infantry role, finite
hp).  Old saves: Coalition buggies load and keep working (legacy role); start
units only matter for new games.

### 15.8 Notes for the other owners

* **GFX** (`models.py`): add a `patrol_jeep` builder to `_UNIT_BUILDERS` for
  the Coalition (open jeep with a roll bar, a roof MG on a turret:
  `turret_angle`; two seats - optionally draw small figures for
  `len(u.passengers)`); keep `coalition_buggy` (legacy).  **Until it exists
  every world with a Coalition player crashes the renderer (`KeyError:
  'patrol_jeep'`)**, because the Coalition starts with one.  MedVehicle look
  while `u.med_active`: white panels / red cross on the bonnet and roof (an
  overlay or a model variant), and the usual heal effect on every id of
  `world.med_heal_targets()` (or a small green pulse on `med_heal`).  The
  passenger count badge (`View._passenger_badge`) already works through
  `u.passengers`.
* **APP (HUD / input)**: UNLOAD button + `U` for jeeps with `has_cargo`
  (`cmd_unload_here(ids)` or `cmd_unload([id], u.x, u.y)`; tooltip: "Let the
  passengers out here"); sidebar "Passengers n/2" with role icons / names
  from `ability_state["passengers"]`; name from `u.display_name` /
  `world.unit_name`; MedVehicle line from `ability_state["med_vehicle"]`
  ("MedVehicle - heals up to 5 soldiers" when active, else its `reason`,
  e.g. "MedVehicle: needs Advanced Medic Training"; show it only when the jeep
  carries a medic or always - your choice); `smart_action` "pickup" gives the
  load / board cursor; a jeep with passengers right-clicking the ground shows
  the move cursor.  Messages: `med_vehicle` active → "MedVehicle ready".
  README: the Coalition has no buggy (Patrol Jeep instead), start units per
  faction, the jeep / MedVehicle rules.
* **Sound**: voice `med_vehicle` (e.g. a confirmation blip) and `med_heal`
  (soft chime, throttled); `pickup` / `unload` with `ground` may use a door
  slam instead of the rotor / boots; `bailout` a crash + boots.
* **AI**: the Coalition cannot train `buggy` any more (`can_produce` says
  why) — scout / raid with `patrol_jeep` (start unit and factory); Raiders
  unchanged.  Optional MedVehicle: once `has_upgrade(pid, "medic_training")`,
  pick a jeep from `med_vehicles(pid, active=False)` that is empty
  (`not u.passengers`) and two idle medics, `cmd_board([m1, m2], jeep_id)`
  (or `cmd_load([jeep_id], [m1, m2])`); it is active as soon as both are in
  (`u.med_active`), then keep it with the army (it heals while moving).
  "board" and "pickup" are already in `ABILITY_ORDERS`; a jeep waiting for
  passengers has order `"pickup"`.  The legacy `"buggy"` in `ARMY_ROLES`,
  the infantry-mix weights and the scout candidates must get `"patrol_jeep"`
  for the Coalition (the role check `unit_available` keeps the Raiders on the
  buggy).


## 16. Oil barrels

* `GameMap.barrels` is a list of `(tx, ty, oil)`, made by `place_barrels` from
  its own RNG (`wasteland-barrels:<seed>:<size>`), so existing maps do not
  change. Mirrored pairs, 4 / 8 / 14 / 24 / 34 on small / medium / large / huge / giant
  (with 3, 5 or 6 players: rotated groups of one per player instead, section 25),
  oil 200-1000 in steps of 10. Barrels are not entities (owners are always
  players): `World.barrels` holds dicts `id, x, y, oil, hp, burn[, fuse]`
  and is saved as `"barrels"` / `"next_barrel_id"` (old saves have none).
* A harvester or a bulldozer in tanker mode (`World.takes_barrels`, no ships) within
  `BARREL_PICKUP` px loads the oil into its tank (event `barrel_collected`; the rest
  stays in the barrel); it counts once unloaded at a refinery. `cmd_collect_barrel`
  is a move; `cmd_smart` picks it for them on a click near a seen barrel. One sent to
  a barrel goes back to work when it is empty, one driving past keeps its order.
* Barrels take damage from this tick's `impact` / blast `explosion` events
  and from fire (`BARREL_FIRE_FUSE`). A barrel at zero hp or with a spent
  fuse explodes (`_explode_barrel`, event `barrel_explode` plus a blast
  `explosion`): radius and damage scale with its oil, no kill credit, loaded
  harvesters take extra, neighbours get a short fuse (chain reaction).
* AI: an idle, empty harvester fetches the nearest seen barrel within 22
  tiles when no enemy unit is in sight near it (`_fetch_barrel`).

## 17. Walls block direct fire

* `WeaponDef.indirect` (truck_cannon, guided_rocket, salvo_rocket, fire_barrel,
  heavy_bomb, cruise_missile) shoots over walls; every other weapon is direct.
* `World.wall_between(x0, y0, x1, y1, ignore)` samples the line over
  `building_grid` (any wall of any side, standing, except the `ignore` ids);
  it exits at once while no wall was ever built (`_has_walls`).
  `World.line_blocked(shooter, weapon, x, y, target)` adds the exceptions:
  indirect weapons, air shooters and air targets are never blocked.
* `find_target` skips targets for which every ground weapon is blocked;
  `Entity.update_weapons` holds a blocked direct shot and an auto-targeting
  unit drops that target and looks for another one.


## 18. Patrol and group numbers

* Order `"patrol"` (`World.cmd_patrol(ids, points)`): `Unit.patrol_pts` holds the
  route (the unit's start point first), `patrol_i` the point it heads for,
  `patrol_wait` the seconds left of the `PATROL_WAIT` (3 s) wait at a point.
  `Unit._update_patrol` works like attack-move (engages visible enemies with the
  leash, then goes on), loops through the points in order and waits at each.
  Up to `PATROL_MAX_POINTS - 1` clicked points; groups keep their formation per
  point.  Bomber-mode heavy helicopters and immobile units are not sent; any other
  order (`clear_orders`) ends the patrol.  Saved in the unit's fields.
* UI: ability `patrol` (button PATROL, key O; P is the pause key), target mode
  `"patrol"`: Shift+click adds a point, a plain click / Enter / right-click starts.
  `InputController.patrol_points` holds the pending route.  Routes of selected
  patrolling units and the pending route are drawn dashed with numbered points.
* Control group numbers: `InputController.group_labels()` gives `{id: "2"}` for
  the selected own entities that are in a group; the game scene hands it to
  `Renderer.group_labels` and `Renderer._group_label` draws a small white number at
  the bottom right corner of the selection brackets (units and buildings), only
  while they are selected.


## 19. Calls for help, field of view, scanner

* `World._call_for_help(victim, attacker)` (from `damage`, throttled per victim):
  idle / guarding armed units of the victim's owner within 12 tiles (20 for a
  building) go to its help - attack a visible attacker, else walk to the victim -
  on a leash, then back to their old post (`Unit.help_home`, `help_until`).
  Medics, engineers, harvesters, builders, units holding fire or busy stay out.
  The AI's `_detect_threats` also watches every own armed unit not in a wave (not
  only workers) and reaches 16 tiles; its base radius is 12 tiles (10 at outposts).
* Field of view: `Entity.sight_tiles` = max(defn.sight, longest weapon range x
  `SIGHT_RANGE_MARGIN` 1.05); the fog uses it, so a fortified artillery and the
  cannon tower see 5% past their reach.
* Recon scanner: `lifetime` 240 s; `drop_scanner` places the box exactly where it
  is aimed, also on water.

### 19.x Sniper FIRE ON SIGHT

`Unit.fire_on_sight` (default True, saved). `World.cmd_fire_on_sight(ids, on=None)` toggles it for snipers (hotkey V). While off, `find_target`, `_retaliate` and `_call_for_help` skip the sniper, so it stays hidden until it gets an order; ordered attacks, designations and marks still work. Switching it off drops an automatic target. The sniper's building multiplier is 0.15, so an ordered attack on a building has a visible effect.

### 19.z Landing, low power and air-capable machine guns

- **Landing on a pad:** `PAD_ALTITUDE` is 1 px (the skids touch the pad); aircraft descend at `DESCEND_RATE` (26 px/s, slower than the 60 px/s climb). On the pad the sprite stops bobbing and the rotor slows (`View`'s `grounded`).
- **Low power:** the cruise missile keeps loading at `LOW_POWER_MISSILE_FACTOR` (0.5) instead of pausing; only a disabled or unfinished launcher halts. The repair station keeps repairing at `LOW_POWER_REPAIR_FACTOR` (0.5), as before.
- **Air targets:** (reverted later, section 30) the Buggy's and Patrol Jeep's machine guns (`buggy_mg`, `jeep_mg`) had `targets_air` here.

### 19.y Raiders armour classes and flame immunity

Raiders-only overrides in `data._build_units` (`_RAIDER_ARMOR`, `_RAIDER_IMMUNE`): the Scrap Crawler (`heavy`) and the Guzzler (`harvester`) are **medium** armour, the Barrel Slinger (`catapult_truck`) is **light**. The Coalition keeps heavy armour for its Bastion Tank and Oil Harvester; the Screamer Truck and the Scrap Dozer were already medium. `UnitDef.immune_warheads`: the Torcher (`flamethrower`) takes no flame damage, from direct hits (`World.warhead_factor` returns 0) or from burning ground (`World._burn` skips it).

### 19.w Recon drop is Coalition only

The Rust Raiders have no scanner: `recon_drop` and the unit `recon_scanner` are `factions=("coalition",)`, the Raiders'
light and heavy helicopters have no `"scanner"` ability or `ScannerDef`, and the Science Center does not offer them the
research.  Roles stay defined, so older saves still load (a researched Junk Scanner Drop has no effect).

### 19.v Coalition IFV

`UNITS[("coalition", "ifv")]`: medium armour, 520 hp, speed 80, 950 oil, built at the Factory with no extra requirement, `troop_capacity` 5 (boards and unloads like the Atlas and the Patrol Jeep). Weapons: `ifv_cannon` (12 dmg, 0.35 s, 6.5 tiles, air + ground) and `ifv_rocket` (60 dmg, 4 s reload; air only and 5.5 tiles since section 23). Model `models._ifv` (tracked hull, turret with machine cannon and twin rocket pod); `loop_heavy` engine bed; AI weight in every army mix (in `ARMY_ROLES` since section 29, at most one per `IFV_SHARE` = 12 combat units). Coalition only; the Raiders never see it.

### 20.1 Sniper and cruise missile marks

- `StealthDef.shot_gap` (sniper 5.0 s, `shot_reveal` 3.0 s): `Unit.shot_fired(world)` only reveals a stealth unit when its previous shot was fired less than `shot_gap` s earlier; `Unit.last_shot_t` is saved. `StealthDef.defense_detect` (tiles) lets armed enemy buildings see a hidden unit that close even while it stands still (Sand Mutant).
- The selected sniper shows its weapon range as a dashed ring (`Renderer._draw_stealth_ranges`).
- A designated unit stays visible to the sniper's owner inside the fog (`World.is_visible_to`) for as long as the designation lasts, i.e. while it is within the designate range.
- `World.missile_marks(pid)`: target marks of cruise missiles from the launch until `data.MISSILE_MARK_AFTER` (3 s) after the impact (`missile_afterglow`, not saved); drawn on the map (`_draw_missile_marks`) and the minimap.

## 21. Sand Mutant (Rust Raiders)

- Unit `sand_mutant` (Raiders only, Barracks, prerequisite Science Center, flat cost 1000, build time 60 s, 170 hp so exactly three sniper shots kill it); weapon `mutant_rifle` (2x the soldier's rifle damage, +10 % range).
- `StealthDef(free_move=3.5, detect_range=1.5, shot_gap=5.0, defense_detect=2.0)`: `World.is_visible_to` lets an armed, completed building of the viewer see a hidden unit within `defense_detect` tiles (`World._defence_sees`); sensors, the fog and reveals never do.
- `DigDef`: `Unit.start_dig` (sand / dirt only; `dig_state` "" / "digging" / "dug" / "undigging", `dig_t`), `World.cmd_dig`. Dug in: speed x`speed_mult` (0.12), moving never reveals, `regen` hp/s while still, climbs out by itself on other terrain. Busy digging it does not walk.
- Timed charge: `SabotageDef.fuse` > 0 (3 s) makes `Unit._update_sabotage` call `World.plant_charge` after `plant_time` and the planter may leave; `World.charges` (saved) are ticked by `_tick_charges`; at 0 the building is killed (`resistant` roles lose `resistant_damage` of max hp) and the planter is revealed `blast_reveal` s (`blast_reveal_dug` if dug in). The owner sees blinking countdowns (`World.charges_of`); the victim gets a "charge_planted" event.
- `RemoteChargeDef` (range 13.5 tiles = sniper rifle): `World.cmd_remote_charge(ids, vehicle_id)` (order "remote_plant"; any visible ground vehicle, own too), `Unit.remote_id` (one per mutant, cleared when the vehicle dies), `World.cmd_detonate` -> `Unit.detonate_remote` -> `World.remote_blast` (450 damage, half splash within 1.2 tiles); `World.remote_charges_of(pid)` feeds the range ring around the charged vehicle (green in range, red out of range). Right-click on an enemy vehicle = remote charge (`smart_action` "sabotage" cursor); REMOTE CHARGE (Z) is a target mode for any vehicle.
- `KnifeDef`: `Unit.start_knife` / `_update_knife` (order "knife", 5x speed, kills up to `count` visible enemy infantry within `radius` tiles one after another, `cooldown` 30 s, uncovered `reveal` s afterwards); `World.cmd_knife`.
- Buttons (sidebar): DIG IN / CLIMB OUT (I), KNIFE (Y), REMOTE CHARGE (Z), DETONATE (H), SABOTAGE (J, timed charge), FIRE ON SIGHT (V). The AI trains and uses it (see section 23, AI Sand Mutants).

## 22. Neutral fortified ruins (garrisons)

- Some destroyed city buildings are occupiable sites: `World.sites` (saved; `World._make_sites`, deterministic per seed, never within `data.SITE_KEEP_CLEAR` tiles of a start, counts `data.SITE_QUOTA` per map size). Kinds: low (2x2, holds 5), mid (3x2, 8), high (3x3, 12), picked from ruins that are big enough; the footprint sits at the ruin's corner.
- Roles `garrison_low` / `garrison_mid` / `garrison_high` (`BuildingDef.garrison` = capacity, not sellable, not counted for victory, never built from the menu). The first infantry unit to enter turns the site into a real building of its owner (`World.enter_site`, site `bid`); the garrison is `Building.passengers` (not in `world.entities`, saved inside the building like a transport's riders).
- Orders: `World.cmd_garrison(ids, site_id)` (order "garrison", `Unit._update_garrison`): any infantry (soldiers, rocket soldiers, medics, engineers, snipers, Sand Mutants) walks next to the ruin and gets in; right-click a free ruin (`smart_action` "pickup" cursor) or an own garrison building with room. An enemy-held ruin cannot be entered. `World.cmd_evacuate(building_id)` (EVACUATE, U) lets everybody out and the empty building disappears (the ruin is neutral again).
- Occupants shoot out with their own weapons (`World._garrison_tick`: `find_target` from the building centre every 0.3 s, `Unit.update_weapons`); the enemy attacks the building like any other. If it is destroyed (`World._garrison_collapse`) the occupants get out alive but lose `BAIL_OUT_HP_LOSS` of their health and the site is free.
- Display: a free explored ruin is drawn as the garrison building model itself (`SpriteBank.neutral_building`: same model, light-grey banner; `WorldRenderer._draw_site_models`, right after the plain ruins) with a small grey capacity number under it (no flag, no overlay brackets), "n/capacity" under an own garrison (`Renderer._draw_sites`); the sidebar shows the garrison bar and EVACUATE.


## 23. Main building overhaul, oil storage, tanker, oil reservoir

- **Construction.** `Unit._nearby_site` (9 tiles): a bulldozer that finished its queue takes an
  unfinished own site nobody works on. A site never started refunds 100% (`sell_value`); the sidebar
  calls the button CANCEL.
- **IFV / sniper / walls.** `ifv_rocket`: `targets_ground=False`, range 5.5, `hit_chance=0.8` (a
  `WeaponDef.hit_chance < 1` homing shot flies wide; only the splash counts). Sniper: 800 oil,
  prerequisite `com_station`. `line_blocked` / `_can_shoot_over`: buildings never stop at walls.
  The IFV has its own `ifv_cannon` (section 29); only the main building fires `hq_machine_cannon`.
- **Main building.** `BuildingDef.garrison=6`, `dozer_slot=1`, `engineer_repair` (share of max hp per
  engineer and second; a hidden bulldozer heals twice as fast), `detector=DetectorDef` (10.125 tiles =
  75% of the sniper rifle, 10 s, 150 s; the cooldown is `Building.recon_cd`). Its gun
  (`hq_machine_cannon`) has the same range. `World.site(-bid)` is a pseudo site for an own main
  building, so `cmd_garrison` / `enter_site` / `cmd_evacuate` / `_garrison_tick` work as for ruins
  (`_release_empty_garrison` only removes `garrison_*` roles). `World.cmd_detect(bid)`, event `detector`.
  Hotkeys: DETECTOR **C** (building command), TANKER **G** (shared with the helicopter MODE).
- **Oil storage.** `BuildingDef.oil_store`: main building 2500, refinery 2000, oil reservoir 1000 (only
  completed buildings). `World.oil_capacity / oil_room`; `deliver_oil` credits at most the room, a
  harvester waits at the dock while the storage is full (event `storage_full`), a barrel stays until
  there is room. Refunds and the start oil (3500) are not limited.
- **Tanker.** `Unit.tanker` swaps `Unit.defn` for `data.tanker_def(faction)` (cargo 200, `can_harvest`,
  no build / ram, `TANKER_BLAST`); `World.cmd_tanker`, `can_set_tanker` (switching back needs an empty
  tank). `field_problem(fid, u)` lets a tanker scoop any field while `tanker_field_left > 0` (the first
  10% of the capacity); tankers never load from rigs and never look for work on their own.
- **Oil reservoir.** Role `oil_reservoir`: 2 x 1 tiles, light armour, 300 oil, no energy, last entry of the
  build menu (key L, the menu has 16 entries; the tiny-window fallback uses 2 px gaps).
  `World._reservoir_burst`: its share of the stock (`oil * store / capacity`) is lost and burns as
  `RESERVOIR_BLAST` scaled by the fill (`_oil_blast`, shared with the harvester fireball).
- **AI use of the main building** (`AIController._manage_main_building`, tests in
  `tests/test_v23_ai_main_building.py`). Counters `detections`, `hq_garrisons`, `dozer_hides`.
  1. *Detector:* fired when an attacker was hit-detected recently (`threat_t` < 6 s), is not visible
     (`threats` empty) and `threat_pos` lies within 1.4 x the detector radius of an HQ.
  2. *Garrison:* a visible ground threat within 14 tiles of an HQ sends armed, non-support, non-stealth
     infantry (idle or moving, within 12 tiles) into the free garrison room; idle engineers
     (within 16 tiles) go in too while the HQ is damaged (< 95 % hp). Garrisoned units are removed
     from the attack/defend groups.
  3. *Hiding:* one bulldozer (idle or busy building/repairing/moving, within 10 tiles of the HQ,
     threat within 9 tiles of it) hides in the free dozer slot, only while the HQ is at full health.
     Hidden dozers count toward the economy's bulldozer total, so no extra one is queued.
  4. *Coming out:* `cmd_evacuate` once no close threat has been seen for 12 s and the HQ is repaired
     (or 45 s of quiet).
- **AI oil reservoirs** (`AIController._reservoir_wanted`, constants `RESERVOIR_MAX = 3`,
  `RESERVOIR_FULL = 0.10`, counter `reservoirs`). Once a refinery stands and 240 s have passed, the AI
  adds an oil reservoir (an essential, cheap build) whenever less than 10 % of its storage is free,
  because income is lost then; at most 3 (one on easy). It is placed deep behind the main building,
  in a row (`_anchor`), so an exploding full reservoir does not take the base core along.
- **AI tanker mode** (`AIController._manage_tankers`, `_tanker_field`; constants `TANKER_*`; counters
  `tanker_modes`, `tanker_trips`). Tankers are classified apart (`tanker_list`): neither builders nor
  harvesters, and they count toward the bulldozer total so none is trained to replace them.
  A builder switches (not on easy, not before 420 s, at most 1 tanker, never the last builder) when it is
  idle, nothing is planned or unfinished, the storage has 600+ room, no threat for 25 s, and a free
  field (no rig, 150+ oil left in the 10 % tanker share, within 28 tiles of a refinery, no armed enemy
  within 9 tiles) exists. An idle tanker with oil goes to the refinery, an empty one takes the next
  field; it switches back (always empty first) when builders are missing, something essential is
  to be built, danger shows, or no field is left; 40 s between two switches (`tanker_t`, per
  bulldozer, saved as `"tanker_t"`). On normal maps this
  is opportunistic: the AI's own rigs use up the 10 % share of its fields quickly.
- **AI Sand Mutants** (`AIController._manage_mutants`, `_is_mutant`, constants `MUTANT_*`, profile `mutants`
  = 0 easy / 1 medium / 2 hard; counters `mutant_raids`, `mutant_knives`, `mutant_charges`,
  `mutant_blasts`). `sand_mutant` is in `ARMY_ROLES`; the production weight is 3 only while fewer than
  `mutants` live, after `MUTANT_AFTER` (600 s), `specialist_gap` since the last one and oil above the
  price + `MUTANT_SPARE_OIL`. Mutants are no engineers / snipers for the AI (`_is_engineer` and
  `_is_sniper` exclude units with `defn.dig`) and are kept out of attack waves. Each mutant:
  1. detonates its remote charge once the vehicle is within 95 % of the range and no own unit
     stands in the blast (`splash + 0.8` tiles); standing in the blast itself it first walks out;
  2. knife-rushes when `MUTANT_KNIFE_MIN` (3) visible enemy infantry are inside the knife radius;
  3. sets a remote charge on an enemy ground vehicle within 12 tiles that no armed enemy guards
     (7 tiles), at most every 12 s;
  4. on hard (`raids`): sneaks to an exposed building (`_raid_target`) and plants the timed charge
     (climbs out of the sand first);
  5. otherwise waits dug in at the ambush point 9 tiles in front of the staging area.
  Training is opportunistic: in 25-minute AI-vs-AI games on medium maps only some games afford one.
- **Barrels need a tanker.** `TANKER_CAPACITY` is 100. Only a bulldozer in tanker mode loads a loose
  barrel (right-click, `cmd_collect_barrel`, `_update_barrels`): it takes at most its free capacity
  (`min(barrel oil, room)`), the rest stays in the barrel (smaller blast), and the oil is credited only
  when the tanker unloads at a refinery (a full tanker, or one that emptied the barrel, drives home by
  itself). Harvesters and soldiers ignore barrels. The AI sends spare tankers to barrels first, then to
  free fields (`_nearest_barrel`, `_fetch_barrel`); a builder also switches to tanker mode when only a
  barrel is available.
- **AI ruins** (`AIController._manage_ruins`, `RUIN_*`, profile `ruins` = 0 / 1 / 2, counter
  `ruin_garrisons`). From 240 s and while not under threat, up to `ruins` free, explored ruins within
  26 tiles of the base (no armed enemy within 10 tiles, no known danger) are manned with a squad of 4
  idle riflemen (no support, sniper or mutant), preferring larger ones nearer the staging area; a held
  ruin whose garrison fell is topped up. The garrisoned units stay inside (they defend the base).

## 24. Sneaky attack approaches (routes, flanks, memory)

Attack waves (section 7) pick an *approach mode* at launch. Easy waves stay
direct and behave exactly as before; normal waves steer around towers they
know and sometimes swing to a flank; hard waves avoid known defences and
recently seen armies, often come from a flank or the rear, regroup there,
slip past side fights and change sides after a failed attack. Tests:
`tests/test_v24_ai_sneaky.py`.

- **Per-call A\* costs.** `PathFinder.find_tiles(sx, sy, gx, gy,
  max_expansions=MAX_EXPANSIONS, extra=None)` passes `extra` to `_AStar`,
  which reads it instead of `pf.extra` for this one search. Contract: a list
  of length `pf.size` (padded index `(ty + 1) * pf.pw + tx + 1`), built fresh
  by the caller (`list(pf.extra)` + its own costs, so burning tiles still
  count). Nobody writes it into `pf.extra` or caches it across ticks: fire
  mutates `pf.extra` in place and the world's background searches read it.
  `start_search`, `PathSearch` and `find_path` are unchanged.
- **Modes** (`AIController.wave_mode`, `WAVE_MODES`):
  `"direct"` = the plain route of section 7 (byte-identical code path);
  `"avoid"` = the route with the danger overlay; `"flank"` / `"rear"` =
  overlay + a waypoint beside / behind the target. `_pick_wave_mode` (only at
  launch, from `_maybe_launch`; `_apply_wave_mode` sets the mode and the
  waypoint): easy (`route_danger` and `flank_chance` 0) and air-only waves
  are direct and draw no random numbers; search points, the first wave and
  targets closer than `FLANK_MIN_TILES` (24) to the staging point are
  "avoid" (no draw); otherwise one draw against `flank_chance` (or a forced
  flank, `flank_next`) and one against `rear_share`. A rear wave without
  room behind the target tries a flank; no usable point gives "avoid".
  The mode is reset to direct when the wave is gone (top of `_manage_wave`).

  | profile key | easy | normal | hard |
  |---|---|---|---|
  | `route_danger` (cost per tile per `DEFENSE_VALUE` point) | 0.0 | 0.025 | 0.04 |
  | `route_margin` (tiles added to each defence's route radius) | 0 | 1 | 3 |
  | `route_units` (avoid seen armies) | False | False | True |
  | `flank_chance` | 0.0 | 0.25 | 0.55 |
  | `rear_share` (of the flanking waves) | 0.0 | 0.0 | 0.35 |
  | `flank_noise` (random waypoint score) | 0.0 | 15.0 | 40.0 |
  | `flank_regroup` | False | False | True |
  | `approach_memory` (s) | 0.0 | 240.0 | 600.0 |
  | `sneak_conduct` | False | False | True |

- **Overlay** (`_route_costs(tx, ty, keep_off=False)`, used by every
  non-direct plan; None when there is nothing to add, then the plain search
  runs): per known `DEFENSE_VALUE` building a disc of its *route radius*
  (`_route_radius`: the building's longest weapon range with every range
  upgrade its faction can research - the AI cannot see research - at least
  the `DEFENSE_VALUE` radius, plus `route_margin`; e.g. a cannon tower
  9.4 x 1.2 = 11.3 tiles) around its footprint centre, `c0 = min(ROUTE_TILE_MAX (6), value * route_danger)` with
  a linear falloff to 50 % at the rim; discs that cover the target
  (`dist <= (radius + 1)` tiles) count only `ROUTE_TARGET_WEIGHT` (30 %),
  because the wave has to enter them (this also keeps the search bounded).
  Hard adds `ROUTE_UNIT_COST` (1.5) discs of `ROUTE_UNIT_RADIUS` (6) around
  every 8x8-tile cell with at least `ROUTE_UNIT_MIN` (3) armed ground
  non-economy units seen within `ROUTE_UNIT_TTL` (90 s), and, while
  `time < bad_route_until`, `ROUTE_BAND_COST` (2) on the 4x4 cells of the
  corridor a failed wave took. `keep_off` (the first half of a flank / rear
  route, lead -> waypoint) adds a `ROUTE_TILE_MAX` disc of
  `FLANK_KEEP_OFF_TILES` (7) around the target itself, so the way to a
  rear point goes round the target instead of past it. The sum per tile is capped at
  `ROUTE_COST_CAP` (10). `_find_route` searches with `ROUTE_MAX_EXP` (40000)
  expansions and falls back to a plain search if that cap is hit or no
  route comes back. The overlay and searches run only inside `_plan_route`
  (launch, re-target, off-route at most every 8 s, route stopped short):
  never per tick or per unit.
- **Legs.** In non-direct modes a leg whose segment passes a known defence
  that does not cover the target closer than its route radius
  (`_leg_crosses_danger`) is shortened to `ROUTE_SAFE_LEG_TILES` (6). Legs
  never run past the waypoint.
- **Waypoint** (`_approach_point`): 8 sectors (k x 45 degrees around the
  target), radius `clamp(0.45 D, 12, 20)` tiles for a flank and
  `clamp(0.3 D, 10, 14)` for the rear (D = staging-to-target distance),
  clamped to `[4, size - 5]`, snapped with `nearest_passable(comp=staging
  component, max_radius=4)`; points within 6 tiles of the target are
  dropped. The angle of the snapped point off the bearing target -> staging
  must lie in `FLANK_BAND` (60..120 degrees) or `REAR_BAND` (135..180) give or
  take `FLANK_BAND_SLACK` (15; penalty `FLANK_ANGLE_PEN` = 40 per 15 degrees
  outside the band). Score = known defence at the point and at 1/4, 1/2,
  3/4 of the way to the target (the target's own cover left out) + angle
  penalty + 250 for a failed sector (100 for its neighbours) +
  `uniform(0, flank_noise)`. The route is lead -> waypoint -> target
  (`wave_wp_i` = waypoint index); a route longer than `FLANK_MAX_STRETCH`
  (2.5) x the octile distance + 10 drops the waypoint. A re-target keeps
  the mode but routes straight to the new target (the waypoint is only
  computed at launch).
- **Regroup** (hard, `flank_regroup`, `_at_waypoint`): once the wave's route
  index reaches `wave_wp_i - 2` it holds (idle stragglers are moved to the
  waypoint; holding counts as progress) until `FLANK_REGROUP_SHARE` (75 %)
  of its ground units are within 5 tiles or `FLANK_REGROUP_S` (20 s) passed;
  then the waypoint is cleared and the next leg goes out at once.
- **Watchdog.** Each non-direct `_plan_route` refreshes the progress
  watchdog (`wave_best = 1e9`), at most `ROUTE_RESET_MAX` (3) times per
  target (`wave_replans`), so a long detour does not look like a stall but a
  wave pushed around forever still reaches the direct / abort fallbacks.
  A stalled flank / rear wave first degrades to "avoid" (waypoint and route
  dropped, counter `flank_degrades`); the next stall goes direct as in
  section 7, then the wave is called off.
- **Passing side defences** (normal / hard, every non-direct wave,
  `_pass_side_defences`): a known `DEFENSE_VALUE` building that does not
  cover the target, has not hit a wave unit (`last_attacker`) and has no
  wave unit within its upgraded weapon range is left out of the wave's
  fight list: the wave goes round it instead of turning to fight it.
- **Sneak conduct** (hard, `sneak_conduct`, `_sneaking(cx, cy)`): a flank /
  rear wave whose remaining route is longer than `SNEAK_HOLD_TILES` (14) and
  whose centre is more than 14 tiles (straight) from the target starts no
  side sieges, ignores buildings (towers included) and only fights armed
  units within `SNEAK_CONTACT_TILES` (6) of a wave unit or that hit one
  (the wave's own `last_attacker`, never the enemy's order target);
  the "don't bleed / re-target" block is skipped. A siege already running is
  still driven, the `_outmatched` / `wave_retreat` recall stays active, and
  near the target the wave fights and sieges as usual.
- **Memory** (`_note_approach`, `approach_memory` s; easy none). The approach
  side `wave_side` is the sector of the waypoint, or (avoid) of the route
  tile 12 tiles before its end (`_route_sector`). Failure (`_wave_failed`,
  `wave_size0 >= 4`): the wave was wiped out (also seen in `_think_military`,
  which prunes dead ids before the wave is driven), emptied by damaged-unit
  retreats, recalled (beaten or outmatched) or aborted by the watchdog - and
  only when it failed on its approach (`_approach_tested`): within
  `APPROACH_BLAME_TILES` (20) path tiles of the target or as many straight
  tiles from it (the wave centre, else the route tile it had reached). A
  wave beaten in mid-field blames nothing. Normal remembers the last failed
  side; hard up to `MAX_BAD_SECTORS` (4) sides plus the corridor
  (`bad_route_cells`, at most `MAX_BAD_CELLS` = 64 4x4 cells of the route
  from `ROUTE_BAND_BACK` (32) tiles before the point it had reached, without
  the last `ROUTE_BAND_SKIP` = 12 tiles), and a failed "avoid" wave forces the next
  wave to flank (`flank_next`). Success (the target building is gone on
  arrival) clears that side and the corridor. The core-assault recall, the
  "too well defended" arrival and partial damaged-unit retreats are neutral.
  Expired sides are pruned at launch.
- **Late launch** (normal / hard, `_maybe_launch`): a wave more than
  `LATE_LAUNCH_AFTER` (240 s) overdue launches with at least
  `max(4, LATE_LAUNCH_SHARE (0.35) x wave size)` fighters, so a broke AI
  that cannot grow to its next wave size still attacks. Easy is unchanged.
- **Information rule.** The feature reads only `known_buildings`,
  `seen_units` (last-seen positions), own units, terrain and the
  path finder's components: never enemy fog data or unseen entities.
- **Determinism.** Random draws only in `_pick_wave_mode` and
  `_approach_point`, both at launch and from `self.rng`.
- **Save games** (`to_dict` / `from_dict`, `AI_SAVE_VERSION` stays 1; older
  or broken values load the defaults): `wave_mode` ("direct"), `wave_wp`
  (None), `wave_wp_i` (-1; also -1 with the waypoint dropped when it is not
  an index of `wave_route`), `wave_wp_t` (0.0), `wave_side` (-1, valid
  -1..7), `wave_replans` (0), `flank_next` (False), `bad_sectors` ([], at
  most 4 `[sector, until]`), `bad_route_cells` ([], ints, at most 64),
  `bad_route_until` (0.0); numbers must be finite (inf / NaN load the
  defaults). Counters (in `COUNTERS`): `avoid_waves`,
  `flank_waves`, `rear_waves`, `route_detours` (a non-direct route more
  than 1.15 x the straight distance, once per target), `approach_switches`
  (a waypoint chosen away from a failed side), `failed_approaches`,
  `flank_degrades`.

## 25. Giant map, map types, up to 6 starts, map preview

`mapgen.py` and the new `preview.py` (no `world` / `entities` imports).

* **Determinism.** `GameMap.generate(seed, size, num_players=2, resources="mid",
  map_type="mixed")`: these five values fully determine the map, and `to_dict` /
  `from_dict` carry all of them (`"map_type"` defaults to `"mixed"`, `"num_players"` to 2,
  so old saves regenerate exactly their map). `num_players` is clamped to
  `1 .. settings.MAX_PLAYERS` (6); an unknown `map_type` means `"mixed"`.
  **"mixed" with 1, 2 or 4 players is byte-identical to the maps before this section**
  (tiles, starts, fields, deep flags, barrels, ruins, heights; pinned by hashes in
  `tests/test_v24_mapgen.py`). `_Generator(m, rng, np, resources="mid", map_type="mixed")`
  keeps its classic positional arguments.
* **Giant 196x196** (`MAP_SIZES["giant"]`). Size tables: cities `(5, 7)` (about 55-90 ruins),
  7 mid-map oil fields (one in the centre plus three mirrored pairs; low 5, high 9),
  `data.SITE_QUOTA[196] = (8, 6, 4)`, barrels scale by area (34). The extra-field dict
  literal in `place_oil` evaluates every `rng.choice`, so new sizes only get constants there
  (the random stream of the older sizes is untouched). Generation of a giant map takes
  about 0.3-0.4 s on average single-threaded (any type, 2-6 players; 12-15 seeds per case),
  the slowest measured case about 0.5 s; with 8 processes on 4 cores about 0.6 s on
  average and up to 1 s.
* **Map types** (`settings.MAP_TYPES`, `mapgen.MAP_TYPE_TERRAIN`): each type scales the share
  the random stream picks for mountains / water and sets the rock / dirt percentiles, so all
  types draw the same noise fields and one seed gives related layouts.
  | type | mountain factor | water factor | mountain share | notes |
  |---|---|---|---|---|
  | `open` | 0.3 | 0.7 | ~3.5-6 % | rock percentile 0.90, dirt 0.72: more open sand |
  | `mixed` | 1.0 | 1.0 | ~11-16 % | the classic map |
  | `mountain` | 2.6 | 0.9 | ~22-32 % | massive ridges, valleys joined by carved 2-tile passes |
* **Starts** (`_Generator.place_starts`). 1, 2 and 4 players: the classic corners
  (`_corner_starts`, same random draws). 3, 5 and 6 players: `_ring_starts`, player `p` at angle
  `rot + 2*pi*p/np` (`rot` random, so player 0 can get any slot) on the largest circle that keeps
  every 3x3 `RING_MARGIN` (8) tiles from the edges, each pulled 0-2 tiles inward. Every start
  has the same distance to the centre and to both neighbours (6 players on giant: ~86 tiles
  apart, on large ~52). All section 3 guarantees hold for every start (clear_starts, two
  fields 6-14 tiles away with a rig spot, ground reachability). On every map that uses
  `_connect_all` (below) each start also reaches its own two fields (`oil_fields[2p]`,
  `[2p + 1]`) by a short ground path: at most `_HOME_PATH_FACTOR` (2) x the straight-line
  distance (start centre to field centre) + `_HOME_PATH_SLACK` (4) tiles, so never more
  than about 31 tiles.
* **Fairness of the shared resources.** With 1, 2 or 4 players the mid-map fields and barrels
  stay point-mirrored through the centre (`_point_mirrored`). With 3, 5 or 6 players:
  `place_rotated_fields` puts a centre field when the extra count is odd and then
  `round(rest / np)` (at least 1) groups of `np` fields, each a random spot inside the ring of
  starts (≥ `MID_FIELD_KEEP` = 20 tiles from every start) and its rotations by `2*pi/np`
  about the centre; a group is placed completely or rolled back (tiles and keep-out marks
  restored). `place_barrels` does the same with `round(2*pairs / np)` groups (same oil per
  group, `_rotations`).
* **Connectivity.** "mixed" with corner starts up to huge (`_LEGACY_MAX_SIZE` = 160, the
  sizes old saves can hold) keeps the classic loop (`_connect_classic`: 60 rounds,
  components recomputed per round). Every other map, giant "mixed" with corner starts
  included (giant is newer than any save, and the capped loop left 900-1450 tile valleys,
  some with oil barrels, and took up to 2 s on some seeds), uses `_connect_all`. It first
  runs `_connect_home_fields`: for each start and each of its two fields a bounded BFS
  (`ground_dist`) measures the ground path; if it is longer than `home_path_limit`, a pass
  is carved from the field to the start's centre tile (`_carve` with the costs of
  `_HOME_CARVE_COSTS`: the usual water 9 / mountain 7 / ruin 5, then 3 / 2 / 2, then all
  1, re-measuring after each). The last one is a shortest 4-connected line, so the bound
  always holds; in a fuzz of 780 maps the usual costs sufficed for all but one field.
  Without this a field 11-12 tiles away could count as connected through a route of up to
  570 tiles round a ridge. Carving only opens tiles and `fill_shore_spits` only floods dead
  ends, so later steps keep the bound. Then the
  passable components are computed once; starts, oil fields and then every open area of at
  least `_POCKET_MIN` (20) tiles, biggest first, are carved to the reached area (multi-source
  Dijkstra from the whole pocket, so pockets in a map corner work too), and the carved path
  plus everything it opened is flood-filled into the reached set. No round cap: mountain maps
  never keep big unreachable valleys (the classic loop left up to 3500 tiles cut off on some
  seeds).
* **`preview.render_preview(game_map, size_px, colors=None, num_players=None) -> Surface`**:
  square picture; one pixel per tile in `terrain.MINIMAP_COLORS` with light hill shading
  (mountains by height, water by depth, ground lit from the top left), scaled up (nearest
  neighbour, then smoothscale), oil fields as dark dots (`OIL_DOT`) with a light rim, and for
  `start_positions[:num_players]` (default `game_map.num_players`) a disc in the player colour
  (`colors`, default `data.PLAYER_COLORS`) with the 1-based number (`draw_start_marker`).
  About 10 ms (giant, 300 px). `caption(size, map_type, num_players)` gives
  "Giant 196x196 - Mountain - 6 players".
* **`preview.PreviewCache(max_maps=6, generate=None)`**: `request(seed, size, num_players,
  resources, map_type, water) -> key` (`make_key` normalises), `get(key) -> GameMap | None`,
  `pending(key)`, `error(key)`, `busy()`, `wait(key, timeout)` (tests), `surface(key, size_px,
  colors, num_players)` (cached `render_preview`, UI thread only), `clear()`. A daemon thread
  generates one map at a time; a request made meanwhile waits and a newer one replaces it
  (superseded requests are dropped, also when the newer request is for a cached map or the
  one being generated, e.g. the user goes back to the previous option); finished maps live
  in an LRU of `max_maps`. Nothing
  raises into the UI: a failed generation is stored as an error string and a new request
  retries. Debouncing option changes is the caller's job. The cached maps are shared and must
  not be changed; a starting game takes its map out of the cache with `take` (section 109). A map
  being generated that nobody wants any more is cancelled (`release(key)`: the screen is left).

## 26. Free-for-all with up to 6 players

`world.py` (players, colours, victory, saves), `entities.py` (income), `ai.py`, `app.py`,
`saveload.py`, `sprites.py`, `view.py`, `effects.py`, `hud.py`, `menus.py` (`GameOverScene`).

* **Slots.** `World(seed, size, ..., players=[{"faction": fid | "random", "ai": bool,
  "difficulty": str}, ...])`: slot `i` becomes player `i`, slot 0 must be the human (else
  `ValueError`), 1..`MAX_PLAYERS` (6) slots. `World.player_slots(players, human_faction,
  difficulty, seed)` validates: unknown / `"random"` factions are resolved by
  `world.resolve_faction(faction, seed, i)` = `random.Random(f"faction:{seed}:{i}")` (never
  `world.rng`; the ONE resolver also used by `App.new_game_options` and the New Game screen's
  slot colours, section 28), a bad AI difficulty becomes
  "normal", the human's is None. `players=None` is the classic duel (`human_faction` against an
  AI of the other faction at `difficulty`), so every old caller and test is unchanged. The map is
  generated with `num_players=len(players)` and the world's `map_type`; a given `_map` needs
  `num_players >= len(players)` (else `ValueError`). Everybody is hostile to everybody (no
  teams, no neutral owner); the existing `owner != pid` checks did not change.
* **Player.** `difficulty` (None for the human), `color` (`data.assign_player_colors`: the
  first player of each faction keeps the faction colour, the others get the first free palette
  colour, non-faction colours first; the human always keeps its faction colour, a duel looks as
  before), `label` ("You", "AI 3 (Hard)"; the number is `id + 1`, as on the map preview) and
  `number`. `world.difficulty` stays as a legacy summary (the hardest AI); assigning it sets
  every AI player's difficulty (what it meant in a duel). `World.income_mult(pid)` is the AI
  income bonus of that player's difficulty (1.0 for the human), used by `deliver_oil` and the
  harvester's refinery-room check (`Harvester._unload`). `under_attack_t` has one entry per
  player.
* **Victory.** Unchanged last-one-standing; every newly defeated player emits
  `player_defeated` (pid) before a possible `game_over`. A defeated player's leftover units (a
  lone harvester ...) stay and can be shot. `GameScene` reacts to `player_defeated` of its own pid
  like a lost `game_over` (notification, `GameOverScene(victory=False)` after
  `GAME_OVER_DELAY`; the AIs stop as the result screen covers the game), announces other
  eliminations ("AI 3 (Hard) has been eliminated") while the game goes on, and saving is refused
  once the human is defeated. A save of such a game opens on the result screen.
* **AI.** `_initial_enemy_guess` is the nearest other start (a duel: the opposite corner, as
  before); `_advance_guess` visits the unexplored starts of the remaining enemies first
  (nearest first) when there are more than two players. `known_buildings` entries gain a 9th
  field, the owner (`[role, x, y, tx, ty, w, h, last_seen, owner]`; 8-field entries of old saves
  / tests still work, `_kb_owner` looks the owner up while the building exists). With more than
  two players `_enemy_base` groups them per owner and aims at a *focus* enemy (`focus_pid`,
  saved): the one whose HQ (else building centroid) is closest to the own base; it stays the
  focus while it is not more than 1.3x (+4 tiles) further than the closest, and defeated
  owners are skipped. Duels keep the old rule exactly. `seen_units` entries gain the unit's
  faction (5th field) so `_enemy_mix` decodes mirror / mixed opponents right (fallback: the
  other faction). `AIController.from_dict` without a difficulty takes the player's.
  Performance (headless, 5 AIs + an idle human on giant, 1500 s): about 2.4 ms per tick
  (simulation + all AIs; 3 ms per tick at the busiest minutes, 250 entities), worst single
  tick ~60 ms (path searches).
* **App.** `App.new_game_options(options)` (used by `start_new_game`) validates the
  New Game dict: `seed` (an int; drawn at random once if missing or bad), sizes / resources /
  `map_type` (`MAP_TYPES`) / `weather` (`WEATHERS`), and `players` via
  `sanitize_players(raw, map_size, faction, difficulty, seed)`: 2 ..
  `max_players(map_size)` slots (extra slots are dropped, a lone slot gets an opponent), slot 0
  human, concrete factions (`"random"` resolved by `world.resolve_faction(f, seed, i)`, so the
  result is deterministic per seed and equals what the New Game screen shows), valid AI
  difficulties. A legacy dict
  (faction / difficulty only) becomes the duel. `faction` is then slot 0's and `difficulty` the
  hardest AI's. `LoadingScene` passes `players`, `map_type` and `weather` to `World`, creates
  one AI per AI player with its own difficulty and pre-renders the extra colours
  (`extra_colors(world)` -> `SpriteBank.warm_colors`, "Painting the war machines"; ~0.6-0.9 s
  per new colour, cached for the session). Quickstart: `--players N` (the human plus N-1
  random-faction AIs, clamped to the map size), `--map-type`, `--weather`.
* **Saves.** `SAVE_VERSION` etc. stay 1. `Player.to_dict` adds `"difficulty"` and `"color"`;
  the world adds `"map_type"`. Old saves: AI players get `world.difficulty`, colours come from
  `assign_player_colors` of the saved factions, `under_attack_t` is padded to the players, the
  map type defaults to the map's ("mixed"). The save meta gains `"players"` (count),
  `"map_type"` and `"weather"`; `"difficulty"` stays a string (the summary). `load_game` creates
  a controller for every AI player missing from a save that has AI state (with that player's
  difficulty; also the fallback for an unreadable AI state); `validate_world` allows 2..6
  players and requires a start per player.
* **Colours on screen.** Sprite cache keys get the colour appended only when it differs from
  the faction's own (`SpriteBank._tk`), so duel keys and their tests are unchanged.
  `WorldRenderer.set_world` builds `_pcolors` (only non-faction colours) and passes `color=` to
  every team-coloured sprite call (units, turrets, carried cargo, buildings, overlays, guns,
  antennas, walls, remembered buildings) via `_ckw`; rally flags use the owner's colour;
  `Effects.pid_colors` tints sinking sold buildings. Selection brackets and HP bars stay
  own / enemy (binary). The minimap already used `Player.color`. The info panel shows
  "Enemy - AI 3 (Hard) (Rust Raiders)" in the owner's colour when there are more than two
  players. `GameOverScene` has one stats column per player (the human first; header = label in
  the player colour, faction, WINNER / DEFEATED / FIGHTING ON), its window widens with the
  players (`LABEL_W + 60 + COL_W * n`, clamped to the screen; 6 columns fit 1024x600).

## 27. Weather: sandstorm

New Game option `weather` (`settings.WEATHERS`: `"clear"` | `"sandstorm"`), stored as `World.weather`.
All storm rules live in `wasteland/weather.py` (`StormMixin`, a base class of `World`); the rest of the
code calls a few hooks. Tests: `tests/test_v26_sandstorm.py`.

### 27.1 Schedule and state
- Only `weather == "sandstorm"` ever storms; `World.update` calls `_update_weather()` first thing
  (before `_update_power`), clear games skip it and never touch `world.rng` (their simulation is
  unchanged).
- Storm `k` (0, 1, ...): `weather.storm_start_after(seed, k, prev_end)` draws from
  `random.Random(f"storm:{seed}:{k}")`: the first starts at `uniform(STORM_FIRST)` s (420-660), each
  next one `uniform(STORM_INTERVAL)` s (540-900) after the previous ended; it lasts `STORM_DURATION`
  (120 s); `storm_warning` fires `STORM_WARNING` (30 s) before. `weather.storm_times(seed, n)` lists them.
- State: `storm_k`, `storm_start`, `storm_end`, `storm_on`, `storm_warned`. Saved in `World.to_dict`
  as `"weather"` and `"storm": {"k", "start", "end", "on", "warned"}`; a save without them loads as
  clear weather (`_weather_from_dict`).
- Queries: `world.storm_active` (gameplay effects on / off), `world.storm_level()` 0..1 (visuals only:
  fades in over `STORM_RAMP` s with a little dust just before, out over the last `STORM_RAMP` s),
  `world.storm_info()` -> `{"state": "clear"|"warning"|"storm", "start", "end", "eta", "remaining",
  "index", "level"}` (HUD, AI), `world.storm_imminent()` (warning or raging),
  `world.storm_hinders(e)` (raging and `e` is not `storm_immune`).
- Events (global, no pid): `storm_warning` (`eta`), `storm_start` (`until`, `duration`), `storm_end`.
  Per aircraft: `storm_landing` (pid, id, role, x, y: the spot it comes down on), `storm_crash`
  (pid, id, role, x, y, `landed`; followed by `destroyed`), `storm_damage` (pid, id, role, x, y,
  `damage`), and `landed` with `storm: True` for every touchdown that is not a crash. The `radar`
  event fires for every player whose radar drops / returns with `reason: "sandstorm"`.

### 27.2 Effects while the storm rages
The Sand Mutant (`UnitDef.storm_immune`) is exempt from every unit-level effect (sight, mark range).
1. **Radar jammed.** `has_radar` and the `_update_power` radar loop are False; `Building.jammed`
   (derived, not saved) marks radar buildings (`radar_active` False, status "Radar jammed - sandstorm").
   The minimap shows sand-tinted static with "SANDSTORM" and the remaining time.
2. **No recon.** `can_recon` -> `(False, "Sandstorm")`; running com station scans (`reveals` with
   `kind == "recon"`) neither reveal nor draw (`reveals_of`) until they expire; recon scanner boxes
   (objects) see nothing; `cmd_drop_scanner` refuses (one `cannot_move`, reason "Sandstorm"), the
   SCANNER target mode does not open. Muzzle-flash reveals and the main building DETECTOR still work.
3. **Marks.** `designate_range` and the artillery mark range `mark_range_px(u)` (the sniper's
   UNHALVED sight x `STORM_MARK_RANGE_MULT` - 50 %, not 25 %; `can_mark`, `ability_state["mark"]["range"]`,
   the input preview and the AI use it) are halved; shells into a mark spread `STORM_MARK_SPREAD_MULT`
   (x2) wider (`fire_at_point`). A cruise missile launched in the storm, or homing on a designation
   when it starts, gets a deterministic miss (`_scatter_missile`, seeded per seed / storm / launch):
   `Projectile.aim_dx`, `aim_dy` (offset of the impact from the aim; a homing missile adds it to the
   target's position) and `scatter` (largest miss = `STORM_MISSILE_SCATTER` x splash); saved with the
   projectile (defaults 0). `missile_marks` centres the mark on the AIMED point with
   `radius = splash + scatter` and a `scatter` key (the view adds a dashed ring for the blast).
4. **Sight halved.** `world.sight_tiles_of(e)` / `sight_px_of(e)` (x `STORM_SIGHT_MULT`) for every unit
   and building; `_update_fog` uses it (and runs at once at storm start and end), as do the medic /
   engineer target searches and the AI's sight-based siege maths. With the fog off sight changes nothing.
   **Weapon range halved too** (nobody shoots further than the dust lets them see):
   `World._storm_box` (one list for the whole game, 1.0 or `STORM_RANGE_MULT` = 0.5 while the storm
   rages, restored on load) is handed to every non-`storm_immune` entity in `_attach_terrain`
   (`Entity._storm`); `range_mult` multiplies it in, so `weapon_range`, `range_vs`, `max_range`,
   range rings and the AI's reach maths all shrink. `sight_tiles` divides it back out of its
   range-based floor, so sight is halved once. `designate_range` keeps its 50 % of the clear-weather
   reach; artillery fire into sniper marks keeps its own reach (the marks already shrink and
   scatter).
5. **Aircraft.** At storm start every aircraft in the air (not sitting on a pad - also one already
   over the pad it holds - not a transport touched down in the field, and not one still at ground
   height: `_at_ground_height`, z at most `STORM_GROUND_EPS` = 1 px above `LANDED_ALTITUDE` /
   `PAD_ALTITUDE`, with a sling vehicle within 1 px of `CARRY_HANG_Z + 2` - lifting off after unloading
   or a reload, or about to touch down; these are grounded where they are without a roll, one at ground
   height away from a pad it holds gives that pad up, one setting down to unload / board infantry
   finishes that) drops its order and comes down on `_storm_landing_spot` (nearest passable tile
   without building / fire / ground unit, apart from the other aircraft coming down, within
   `STORM_LAND_SEARCH_TILES` = 12; with a sling vehicle also room for the vehicle beside it,
   `_beside_spot`; none: it crashes at once). New saved `Unit` fields: `storm_grounded` (held on the
   ground until the storm ends) and `storm_spot` (the forced landing in progress). `Unit._storm_hold` flies it there and lets it sink;
   at touchdown `World.storm_touchdown` rolls `storm_landing_outcome(u)` (deterministic:
   `random.Random(f"stormfall:{seed}:{k}:{uid}")`): a sling vehicle is set down first BESIDE the
   aircraft (`storm_set_down`: nearest free tile centre at least the two radii away, behind it first,
   within `STORM_SLING_SEARCH_TILES` = 3, clear of the other grounded aircraft; the ground filled up
   since the spot was chosen: it flies on to the next spot with room - no roll yet - or, with none,
   keeps the vehicle on the sling); `STORM_CRASH_CHANCE` crash (the vehicle losing `STORM_DAMAGE_FRAC`
   of its max hp; infantry on board bail out hurt like from a ground carrier; the aircraft is destroyed), `STORM_DAMAGE_CHANCE` heavy damage (`STORM_DAMAGE_FRAC`
   of max hp, never below 1 hp), else safe. While grounded: `target_altitude` is `PAD_ALTITUDE` on a
   pad / `LANDED_ALTITUDE` elsewhere (a stop or a lost pad never lifts it), `storm_down` (off any pad)
   makes it a ground target (`air_layer` False), it neither moves nor shoots; on a pad it reloads /
   is repaired but never leaves (`_update_rearm`, `_update_repair`); a touched-down transport finishes
   unloading (a vehicle via `storm_set_down`, beside it) / boarding infantry (no vehicle lift). Orders are refused with ONE `cannot_move` per
   command, reason `weather.STORM_GROUNDED_REASON` ("Sandstorm - aircraft grounded"): `_mobile`
   (move, patrol, attack-move, repair), `cmd_attack`, `cmd_attack_ground`, `cmd_attack_at`, `cmd_smart`,
   `cmd_bomb`, `cmd_rearm`, `cmd_land` / `cmd_set_heli_mode` (allowed for helicopters on a pad),
   `cmd_load`, `cmd_board` (onto a grounded Atlas), `cmd_unload` (a grounded transport in the field lets
   its passengers out where it sits); `start_rearm` returns False and `hold_no_pad` does not fly.
   `ability_state(uid)["storm"] = {"grounded", "landing", "left", "passengers"}`. Finished aircraft wait
   in the production queue (`item["wait"] = "storm"`, status "... ready - waiting for the storm").
   At storm end the flags clear: aircraft lift off and hover on the spot (idle), pad helicopters
   that came to rearm leave. While a storm is announced or raging a helicopter parked on a pad with
   order `land` does not make room for a queued one.

### 27.3 Presentation
- **View** (`stormfx.py`, called from `WorldRenderer._draw_storm` after the fog, before the overlays,
  clipped to the battlefield): a sand-coloured haze plus three pre-rendered tileable layers (dust
  billows, fine and coarse streaks) scrolled with the camera and the wind; intensity `storm_level()`,
  clock = the effects clock (stops while paused). Scanner rings are hidden in the storm; grounded
  aircraft sit still (no hover bob).
- **HUD**: warning "Sandstorm in 30 s - land your aircraft", start / end notifications (the storm
  `radar` events are not repeated), a flashing "SANDSTORM IN 0:25" countdown during the warning and a
  "SANDSTORM 1:43" banner (top centre of the view, `Sidebar.storm_banner`) while it rages
  (during the warning and the storm the message stack starts below the band,
  `Sidebar.notifications_pos`, so the two never overlap), storm texts in the minimap tooltip,
  the com station info and the unit info ("Grounded - sandstorm 1:12").
- **Sound** (`SYNTH_VERSION` 9): `storm_wind`, a seamless wind bed in `LOOP_NAMES` (not a burst loop)
  whose level follows `storm_level()` in `update_world`; `storm_gust` at the start; `alarm` for the
  warning; `radar_off` / `radar_on` at start / end; a crash / hard landing of an own aircraft is heard.

### 27.4 AI
`AIController._storm_state()`; during the warning `_storm_air` lands every airborne aircraft once
(`cmd_land` on a heliport - a full one queues and is forced down next to it; a transport with a vehicle
sets it down where it is; without heliport a `cmd_stop`). Around a storm (warning or raging) it issues
no air orders: bombers, ferries (a running ferry sets its vehicle down / ends; its timeout pauses),
Hawk rearming and scanner drops pause, an air scout waits; grounded aircraft are filtered out of the
army (`_think_military`, `_free_ids`, repairs). Recon and designations go through `can_recon` /
`can_designate`, so they stop / shrink by themselves. Mark sieges: the sniper spot
(`_siege_sniper_spot`) is `SIEGE_SNIPER_TILES` from the footprint, nearer when the storm cuts the mark
reach - such a nearer spot only out of every known defence's reach. A siege is not started in the storm
without one; a running siege whose sniper cannot mark any more walks the sniper in on its line
(`_siege_sniper_closer`, no refused `cmd_mark`), else it ends (`_end_siege`) and the wave is called off
home (`_end_wave`) instead of idling or walking half blind into the defences. After the storm Hawks
parked with order `land` are released (`cmd_stop`).

## 28. New Game screen

`menus.NewGameScene` (tests: `tests/test_v27_new_game.py`).

* **State** in plain attributes, rebuilt into widgets by `build()` (so a resize keeps the setup):
  `slots` (always `MAX_PLAYERS` dicts `{"faction": fid | "random", "difficulty"}`; slot 0 is the
  human, its difficulty None), `num_players` (2..`max_players(map_size)`; a size change clamps
  it, the hidden slots keep their choices), `map_size`, `map_type`, `resources`, `weather`, `fog`,
  `seed_text`. Properties for the classic callers: `faction` (slot 0) and `difficulty` (the
  hardest active AI; setting it sets every AI). Until AI 2's faction is picked (or restored from
  the settings) it follows the human's as the opposite faction. Setters (`_set_size`,
  `_set_players`, `_set_faction(i, fid)`, `_set_slot_diff(i, d)`, `_set_resources`, ...) also put
  the state into the widgets (`_sync_rows`).
* **Layout** from the actual content rect (`window_size` 1240x680, clamped to the screen; at the
  minimum 1024x600 the window is 984x560): right column a square preview (`min(38 % of the
  width, height - 156)`: 264 px at the minimum, 384 px at 1280x720), a two-line caption
  (`L["caption"]`: size, type and players, at 14 px or 13 px when that does not fit;
  `L["water_cap"]`: the water layout, section 47 - always reserved so the preview never jumps)
  and a faction info box (name in the faction colour, blurb, "ONLY HERE" from `faction_specials`, cut to what
  fits); left column the players header (`Segmented` "Players" with 2..max cells and a hint),
  one 30-40 px row per slot (numbered marker via `preview.draw_start_marker` in the slot colour, name, faction `Dropdown`,
  difficulty `Segmented` for AIs), a separator, then four option rows (Map size, Map type +
  Water (`Dropdown`, section 47), Resources + Weather, Fog of war + Seed + RANDOMISE); spare height goes into the separator gap
  so the options end level with the info box. BACK / START and a one-line summary at the bottom.
  No click handler runs before the widgets (open drop-down lists get every click first); hover
  tooltips (players, map type, weather - the storm summary; `weather_tip()` builds the schedule
  from `data.STORM_FIRST`, `STORM_INTERVAL + STORM_DURATION` start to start, `STORM_DURATION`
  and `STORM_WARNING`) are drawn with `draw_tooltip`.
* **Colours**: every swatch and preview marker is the `Player.color` the slot gets in the game.
  `slot_colors(factions, seed, reveal=True)` resolves the "random" slots with
  `slot_factions(factions, seed)` (= `world.resolve_faction`, the same seed-keyed draw as
  `new_game_options` / `World.player_slots`, section 26) and runs `data.assign_player_colors`
  over ALL slots, so a random slot also takes its colour and a later fixed slot gets the colour it
  really plays with. A random slot still reads "Random" with a "?" badge (the drawn faction is not
  named). While the seed field is empty the screen assigns with `blank_seed` (drawn when the
  screen opens and used by `options()` for that case) and `reveal=False` draws the random slots in
  `RANDOM_SLOT_COLOR` (grey); the fixed slots stay exact. Without any seed `slot_colors` leaves
  random slots out (grey, best guess).
* **Preview**: one `preview.PreviewCache` shared on the app (`app.preview_cache`, created on
  first use). The map for `make_key(seed, size, num_players, resources, map_type, water)` is requested
  at once when the screen opens and `DEBOUNCE` (0.25 s) after the last change of one of those;
  `preview_state()` -> "none" (empty seed) / "pending" / "error" / "ready". While pending the last
  picture stays, dimmed, under an animated "Generating..."; a failed generation shows its error
  text. Faction changes only re-render the cached picture (`cache.surface` keyed by the colours),
  never regenerate. The UI thread never waits for a generation.
* **Start** (Enter or START): `options()` = `faction` (slot 0), `difficulty` (summary),
  `map_size`, `map_type`, `resources`, `weather`, `seed` (`blank_seed` if empty), `fog_of_war` and
  `players` (`[{"faction", "ai", "difficulty"}]` for the active slots) -> `App.start_new_game`
  (validated by `new_game_options`, section 26). `start()` persists difficulty, map size,
  resources, fog, map type, weather, `num_players` and `ai_slots` (all five AI slots) in
  `UserSettings`, and `app.last_faction`; the next screen restores them. Left / Right cycle the
  human's faction (not while typing the seed or with a list open); Esc closes a list, else goes back.

## 29. Coalition AI balance pass

AI-vs-AI games on hard went clearly to the Raiders (small maps 4-13). Changes:

- **IFV in the army.** `ARMY_ROLES` gains `ifv` (the profile weights easy 1.5 / normal 2.0 /
  hard 2.5 had never been used; normal is now 1.3). `_pick_unit` caps it at
  `max(1, len(combat) // ifv_share)` (queued ones count; profile key `ifv_share`, default
  `IFV_SHARE` = 12 on easy and hard, normal 14; easy's `army_cap` of 12 allows one at a time): its medium armour shrugs off the Raiders' MGs and flames, so
  a few go a long way (small hard, seeds 3-18, Coalition-Raiders wins: one per 8 units 15-7,
  one per 10 12-8; 12 since the second round below). The rifleman dampener (x0.6) also applies once the IFV is available.
- **IFV gun.** New `ifv_cannon` (12 dmg, 6.5 tiles, 0.35 s, air + ground): the IFV had shared
  `hq_machine_cannon` and so gained its 10.125-tile range. The main building keeps that gun.
  Presentation: double tracer and `hq_cannon` sound like `hq_machine_cannon`; the muzzle
  (`effects._MUZZLE`, 13 forward / 11.2 up) is the IFV model's own (`models._ifv`).
- **Fire counters.** Against flamers (`mix["fire"]`, Coalition AIs only) artillery, heavies and
  IFVs get `x (1 + 3 fire)`; buggies and Patrol Jeeps `x max(0.5, 1 - 1.5 fire)` (light armour
  burns; aircraft are fire-immune and lost the bonus). Patrol Jeeps: at most
  `max(3, len(combat) // 4)`.
- **Anti-air aware helicopters.** `_enemy_mix` adds `aa`: the share of seen non-flying enemy
  units with an anti-air weapon; `light_heli` weight `x max(0.3, 1 - 1.5 aa)` (both factions).
  `AIR_DEFENSE_UNITS` adds `ifv` 45, `patrol_jeep` 10, `buggy` 8 for bomb runs.
- **Hard cruise missiles** (Coalition only): `launcher_oil` 4000 (was 3000), `launcher_wait`
  300 (was 180), `missile_reserve` 1000 (was 500), `missile_save` stays True: before
  `launcher_after + launcher_wait` = 14 min (was 12 min) the launcher comes only from spare
  oil, and a missile is bought only with 1000 oil to spare besides its price. (A first
  review-round version - `launcher_oil` 6000, `launcher_wait` 99999, no saving - meant a hard
  Coalition AI in practice never built its launcher, 0 of 6 instrumented games, while easy did
  in 4 of 6; with 14 min it stands in 8 of 8 small hard games at 14-16 min, and the win split is
  unchanged within noise: 9-13-10 against 10-12-10 with the 19 min variant.)
- **No-rig restart.** `_emergency_sell` also counts a missing oil rig (harvesters but no rig
  standing or being built, a free field known): the rig's cost joins the reserve at once
  (unless the rig is already planned) and the sale threshold after `EMERGENCY_RIG_GRACE`
  (30 s; `norig_t`, harvesters may still scoop shallow fields). Bulldozers in tanker mode
  (`can_harvest`) do not count as harvesters here. Broke, it first sells a spare harvester
  (`_emergency_sell_harvester`: at least `EMERGENCY_KEEP_HARVESTERS` = 2 stay; an idle / empty
  one is parked on an own repair station and sold there, waiting at most
  `EMERGENCY_HARV_WAIT` = 40 s), then a building as before. A harvester on its way to the pad
  is stopped (`_release_emergency_harv`, so the harvester manager sends it back to work) as
  soon as the sale is no longer needed (enough oil, the rig no longer missing, only
  `EMERGENCY_KEEP_HARVESTERS` left) or it is late; a parked full-hp unit would otherwise stay
  on the pad for good. `emergency_harv` and `norig_t` are saved (`to_dict`; older saves load
  with none).
- **Remote blast on buildings.** `World.remote_blast` (Sand Mutant charge) measured its splash
  with `e.radius`, which buildings lack (an AI error in the balance runs); buildings now use the
  distance to their footprint.
- **Dozer hide.** `_manage_main_building` no longer re-sends a bulldozer into the main building
  while another one is already on its way in (each try was refused with a `cannot_move`).

Second round (normal games went 86 % to the Coalition, medium hard about 70 %):

- **Army cap spill.** `army_cap` counts heads, so the AI of cheap units (the Raiders,
  mostly on normal: at the cap with 2500+ oil a fifth of the time, storage full 12 %) banked
  oil it could not spend. `_army_cap(spare)`: oil above `ARMY_SPILL_OIL` = 2500 (after the
  production reserve) adds one unit per `ARMY_SPILL_STEP` = 500, at most half the cap again.
  Normal and hard only (profile key `army_spill`; easy keeps its `army_cap` of 12 - it banks
  the most oil and would field 18 for about half of every game). Hard AIs are rarely rich
  enough to notice (cap stretched in 0-2 % of 30 s samples).
- **Second factory when rich.** `_second_factory_due`: besides `factory2_after` (hard: 720 s),
  a normal or hard AI adds the second vehicle factory after `FACTORY2_RICH_AFTER` = 600 s once
  oil exceeds `FACTORY2_RICH_OIL` = 4000 (easy never; for hard this only moves it up to 120 s
  earlier when rich).
- **Raider heavies.** The Raiders split the missing artillery weight `RAIDER_HEAVY_SHARE` =
  0.75 to the Scrap Crawler and `RAIDER_LOBBER_SHARE` = 0.1 to the catapult truck (were
  0.25 / 0.25): in AI-vs-AI games the Crawler destroys about 2-3x its price (kills by the
  shooter's role), the catapult about half.
- **IFV share** `IFV_SHARE` 10 -> 12 (easy and hard; normal keeps 14).

Review round:

- **Easy unchanged in practice.** No earlier round measured easy, and with the army-cap
  spill the easy Coalition won every decided game (small easy seeds 3-12: 8-0-12, main
  0-0-20). Easy now has `army_spill=False` (see above); it keeps the IFV in its mix, at most
  one at a time. Small easy seeds 3-22: 0-0-40, the same per-game picture as main (Coalition
  buildings destroyed 10 vs 4, main 9 vs 3; units destroyed 137 vs 101, main 138 vs 104).
- **Hard keeps its launcher** (14 min, see "Hard cruise missiles" above).
- **Harvester sale fixes** (released when no longer needed, tankers excluded, state saved)
  and the IFV muzzle (see above). Tests: `tests/test_v25_balance.py`; the hard duel in
  `tests/test_v4_ai.py` checks that the launcher is built, the normal medium duel that a
  missile is launched and every strike hits something.

Measured with both side assignments per seed (Coalition-Raiders-undecided; only decided
games count, main in brackets), final code:

| map / difficulty | seeds | result | Coalition share |
|---|---|---|---|
| small hard, 35 min | 3-18 | 9-13-10 (main 4-13-15) | 41 % (main 24 %) |
| small hard, 35 min | 19-26 (not tuned on) | 3-5-8 | 38 % |
| small hard, 35 min | 3-26 pooled | 12-18-18 | 40 % |
| medium hard, 40 min | 3-18 | 9-11-12 (seeds 3-10: 2-3-11, main 2-5-9) | 45 % |
| small normal, 35 min | 3-22 | 16-11-13 (seeds 3-12: 9-6-5, main 4-2-14) | 59 % |
| small easy, 35 min | 3-22 | 0-0-40 (seeds 3-12 main 0-0-20) | - |

(Small normal was measured before the review round, whose changes do not touch normal
except the harvester sale fixes.) No AI errors. Hard stays at the Raiders' edge of even
(40-45 %, about +-9 % for 30 decided games): the knobs were picked on small hard seeds 3-18
and medium seeds 3-10, and held-out seeds came out a little lower each time. Before the
launcher went back to 14 min, small hard was 10-11-11 / 4-6-6 (45 % pooled).

## 30. Rules fixes: ground-only guns, no Scrap Crawler fortify, hard launcher

- **Ground-only guns:** `tower_mg` (Light Tower / Lamp Tower), `buggy_mg` and
  `jeep_mg` have no `targets_air`. Air defence comes from flak, rockets, the IFV,
  Hawks / Vultures and the main building's `hq_machine_cannon`.
  `ai.AIR_DEFENSE_UNITS` no longer lists the Buggy or Patrol Jeep.
- **Scrap Crawler:** `data._build_units` strips `fortify` from the Raiders'
  `heavy` (ability and `FortifyDef`). The Coalition's Bastion Tank keeps it.
  The Raiders AI therefore has no home gun (`AIController._home_gun` is False
  for every Raider unit).
- **Hard cruise missile launcher** (Coalition only): `launcher_wait` 120 (due at
  `launcher_after` 540 + 120 = 11 min, was 14), `missile_reserve` 500 (was 1000),
  and the new profile key `missile_first` (hard only): until the first missile is
  bought, production saves for it at once instead of waiting for
  `MISSILE_IDLE_SAVE` or `MISSILE_ARMY_SHARE`. Small hard, 35 min, seeds 3-18:
  Coalition 8, Raiders 12, undecided 12 (before: 9-13-10); 23 missiles bought
  and 14 launched in 32 games, with a launch in 13 games.
- **AI crash fix:** `_manage_mutants` drops a sabotage raid whose target
  building no longer exists (it called `is_visible_to(None)`).

## 31. Mode change at the main building, stances, detector waves

* **Bulldozer mode change.** `World.cmd_tanker(ids, on)` no longer switches in place:
  a bulldozer within `MODE_CHANGE_REACH` (2 tiles) of its nearest own finished
  `main_building` switches at once (`World.apply_tanker`); otherwise it gets order
  `modechange` with `Unit.mode_bid` / `mode_want` (both saved) and walks next to the
  building (`Unit._update_modechange`, retries `MAX_BUILD_TRIES`), then runs the same
  `can_set_tanker` check. Any new order (`clear_orders`) cancels it. No main building:
  `cannot_build` "Needs a main building to change mode". The AI's `_manage_tankers`
  skips tankers/builders that are still walking (`modechange`).
* **Stances.** `Unit.stance` in `entities.STANCES` ("normal" default, "offense",
  "defense"; saved). `World.can_stance(u)` (armed, not harvester/builder/medic, not
  immobile), `World.cmd_stance(ids, stance=None)` (None cycles; defense re-anchors
  `guard_pos` where the unit stands). `Unit.leash_limits()` replaces the fixed
  `LEASH_PX` / `CHASE_MARGIN_PX` in `_engage`: offense 16 / 10 tiles
  (`OFFENSE_*`), defense 1 / 0.5 tiles (`DEFENSE_*`), normal 6 / 3. Offense also
  searches `max_range + 10 tiles` for an auto target (`acquire_radius`). Calls for
  help (`World._call_for_help`) reach 1.5x as far but only offense units use the
  extra reach; defense units never answer. HUD: one `stance` button (hotkey `,`) after
  PATROL in `ABILITY_ORDER`, state `ability_state(id)["stance"]["value"]`. The AI keeps
  every unit on "normal".
* **Detector waves.** `Building.detect_t` (saved) is set to `DetectorDef.duration` by
  `cmd_detect` and counts down in `Building.update`. `WorldRenderer._draw_detectors`
  draws, while it is positive, four phase-shifted expanding rings, a faint dashed
  outline and a sweeping arm out to the detector radius (green for the viewer's
  own, orange for an enemy building that is visible to the viewer).


## 32. Water level and bridges

User request: an option for maps with more water (naval units come later) and bridges that can be
destroyed. New Game option **Water** (`settings.WATER_LEVELS`: `"normal"` | `"high"`,
`WATER_NAMES`, `UserSettings.water`), stored as `World.water` / `GameMap.water`. Tests:
`tests/test_v30_water_map.py` (map), `tests/test_v30_bridges.py` (simulation),
`tests/test_v30_bridge_ui.py` (graphics / UI).

### 32.1 Map (`mapgen.py`)
- New tile `BRIDGE` (9): passable, not buildable, `SPEED_MULT` 1.1; `WATER_SURFACE =
  {WATER, BRIDGE}`. A standing deck is BRIDGE, a fallen one WATER; the `Bridge` objects persist
  (`GameMap.bridges`, indexed by `id`: deck `tiles` sorted, `horizontal`, `width` 1 | 2, `ends`
  (the two land tiles of the first lane, sorted), `kind` "river" | "highway" | "link", `span`,
  `rect_tiles()`, `centre_px()`). `GameMap.bridge_at(tx, ty)`, `bridge_intact(bid)`,
  `set_bridge_intact(bid, ok) -> changed tiles`, `index_bridges()`.
- `GameMap.generator` (`GENERATOR_VERSION` = 2 for new games, default 1) and `water`;
  `to_dict` writes both only when `generator != 1`, `from_dict` defaults to 1 / "normal", so old
  saves and every generator-1 map regenerate byte-identically (no bridges; the CLASSIC pins of
  `tests/test_v24_mapgen.py`). `GameMap.generate(..., water="normal", generator=1)`.
- Generator 2 (`_Generator._run_v2`): "normal" is the generator-1 terrain plus bridges (fords and
  highway gaps over water become bridges); "high" (about 10-15 % water) adds rivers (a ring around
  the centre plus spokes, 3-3.8 tiles wide, mirrored / rotated like the starts, own string-seeded rng)
  and lakes linked by channels, dries all water within `HOME_DRY` tiles of every start, places
  planned river bridges all-or-nothing per symmetry group, highway bridges and "link" bridges from
  the connectivity pass (span <= `BRIDGE_MAX_LEN` = 8; a ford only where no span fits).
  Guarantees: every start reaches its two home fields without bridges; with all bridges up every
  start reaches every other by ground; on "high" the largest 2x2-navigable water component holds
  >= 90 % of the water. Heights: a deck sits at water height.

### 32.2 Simulation (`bridges.py`, `BridgeMixin`, a base class of `World`)
- `World(..., water="normal", generator=None)`: None = `GENERATOR_VERSION`. `world.bridges` is a
  list of dicts indexed like `map.bridges`: `{"id", "hp", "max_hp" (BRIDGE_HP_PER_TILE x deck tiles),
  "state": "intact" | "collapsing" | "destroyed", "t", "progress" (0..1 rebuild of a fallen deck),
  "by"}`. Bridges are neutral: anybody damages, repairs or rebuilds them.
- Queries: `bridge(bid)`, `bridge_at(x, y, pid=None)` (px; with `pid` only an explored deck tile),
  `bridge_def(bid)`, `bridge_rect_px(bid)`, `bridge_centre(bid)`, `bridge_seen(b, pid)`,
  `bridge_standing(b)`, `bridge_needs_work(b)`, `can_work_bridge(u)`, `bridge_rebuild_cost(bid)`.
- Damage (`damage_bridges`): ground blasts only (shells, rockets, bombs, missiles, barrels, oil
  fireballs, remote charges; `data.bridge_damage_multiplier`: 0 for bullets / flames); splash always,
  the direct part only for point fire. At 0 hp the deck crumbles `BRIDGE_COLLAPSE_DELAY` s
  ("collapsing") and falls (`_collapse_bridge`): tiles to WATER (map, path finder `set_terrain`, speed
  table), ground units on it die, barrels sink, paths across are recomputed; stat
  `bridges_destroyed`.
- Orders: ATTACK mode on a seen standing bridge -> `attack_action` returns `"attack_bridge"`
  (`cmd_attack_ground` sets `Unit.fire_bridge`; the units go idle once it is down). Bulldozers
  (not tankers) right-clicking a seen fallen / damaged bridge -> `smart_action` `"rebuild_bridge"` /
  `"repair_bridge"`, `cmd_rebuild_bridge(ids, bid)`, order `"rebuild_bridge"` (`Unit.bridge_id`,
  `bridge_progress`, `fix_state` "to_site" | "rebuilding" | "repairing"), paid as the work goes on
  (`BRIDGE_REBUILD_COST_PER_TILE` per deck tile, repair `BRIDGE_REPAIR_COST` of that per missing
  fraction); "insufficient_oil" at 0 oil, `cannot_build` "Bridge unreachable".
- AI: rebuilds fallen bridges that cut it off (`_rebuild_bridge`), waves end at unreachable
  targets, `_pick_target` prefers reachable ones; it never destroys bridges on purpose.
- Save: world `"bridges"` (the dicts; a fallen deck is re-applied to the regenerated map and the
  path finder), unit fields `bridge_id`, `bridge_progress`, `fire_bridge`, AI counter
  `bridge_rebuilds`; all read with defaults (old saves: generator 1, no bridges).

### 32.3 Rendering
- **Terrain** (`terrain.py`): BRIDGE is drawn exactly like WATER everywhere (`_WET`: hill-shade
  height, `_compute_water_depth`, decal placement, the `_draw_water` mask, the minimap colour and
  depth). Nothing of a bridge is baked into the chunks or the cached minimap, so a deck falling or
  being rebuilt never invalidates them.
- **Model** `models.bridge_model(n_water, width_tiles, state, seed, horizontal)` (cached,
  `BRIDGE_STATES`: "intact", "damaged" (sagging charred middle, railing gaps, holes), "destroyed"
  (deck stubs with jagged ends, shattered pier stumps, rubble), "rebuild1".."rebuild3" (the stubs
  grown back over steel scaffolding with hazard rails)). Footprint coordinates with one abutment
  tile per bank; the deck top is z = 0 (units drawn on the ground stand on it), girders / piers go
  down to the water at `BRIDGE_WATER_Z` (-7). N-S bridges are the E-W model turned by 90 degrees.
- **Sprites**: `SpriteBank.bridge(n_water, width, state, variant, horizontal)` and
  `bridge_shadow(...)` (cast onto the water plane), cached with the wall sprites; the variant only
  matters for "damaged" / "destroyed" (2 looks). `sprites.bridge_origin(bd)` = world px of the
  sprite box's top-left (deck plus abutments). `warm_bridges(bridges)` pre-renders the intact and
  destroyed looks in the `LoadingScene` (a few ms each).
- **View** (`WorldRenderer`): `_draw_bridges` right after the terrain (before decals, units, effects
  and the fog). Fog: `bridge_looks(pid)` -> `{bid: (sprite state, hp ratio, progress, live state)}`
  of every explored bridge AS LAST SEEN (refreshed while any deck tile is visible; the live looks
  with the fog off), so a bridge falling in the dark still shows standing. Look: hp below
  `BRIDGE_DAMAGED_RATIO` (60 %) or collapsing -> "damaged" (a collapsing deck shudders), fallen ->
  "destroyed" / "rebuildK" by progress. `_draw_bridge_bars` (overlay pass, above the fog): an hp bar
  over a damaged visible bridge, a blue progress bar over one being rebuilt, both also while hovered
  (`mouse_world`). Bulldozers at work throw welding sparks at the deck edge.
- **Effects**: `bridge_destroyed` -> `Effects.bridge_collapse(x0, y0, x1, y1, bid)`: staggered
  blasts along the span, concrete debris, spray columns and rings, a 0.6 s shake, the damaged deck
  (water part only) sinking away (a `sinkers` entry with a 7th field: drop px) while the view
  already draws the fallen look; scorch decals that lay on the deck are removed. `bridge_damaged` ->
  `bridge_hit` (chips, grit), `bridge_rebuilt` -> dust along the deck + `repair_done`,
  `bridge_repaired` -> `repair_done`. Water (`Effects._wet`: tile WATER, a standing deck is not wet):
  scorches become a `water_splash`, wrecks sink in a splash, no persistent fires, bullets kick up
  spray, explosion dust turns to spray.
- **Sound**: `bridge_destroyed` -> "explosion_large" + "collapse" 0.25 s later; `bridge_damaged`
  -> "crumble"; rebuilt / repaired -> "repaired"; a bulldozer rebuilding plays the construction
  work sound (no new sound, `SYNTH_VERSION` unchanged).

### 32.4 Input, HUD, menus
- **Input**: "attack_bridge" shows `input.BRIDGE_ATTACK_CURSOR` ("force_attack", via `attack_cursor`); the ATTACK preview reads "ATTACK
  BRIDGE" with its hp; the marker sits on the bridge centre. Smart actions map through
  `input.BRIDGE_WORK_CURSORS` ("rebuild_bridge" -> "build", "repair_bridge" ->
  "repair_building"); the REPAIR mode also works on a bridge (`_repair_plan(t, wx, wy)`, preview
  "REBUILD BRIDGE" / "REPAIR BRIDGE" with the oil cost). Hover plate `_draw_bridge_label` (after the
  barrel plate): "Bridge 540/1200" / "Destroyed bridge rebuilt 40%" / "Bridge collapsing!", the
  bulldozer hint with the oil cost (`_bridge_cost_text`), "Explosives can destroy it (A + click)";
  it shows the last-seen look (`_bridge_look`).
- **HUD**: `_draw_minimap_bridges` (in `_draw_minimap_fire_and_missiles`): explored bridges as last
  seen - a light deck line with a dark edge, a fallen one as two reddish stubs. Notifications
  (`_bridge_event`) when the player caused it or sees the deck: "Bridge destroyed - 2 units went
  down with it" (good) / "A bridge was destroyed" (warn + minimap ping), "Bridge rebuilt" /
  "A bridge was rebuilt", "Bridge repaired".
- **New Game** (`menus.py`): "Water" shares the "Map type" row (`water_dd`, a `Dropdown` since
  section 47 - four levels do not fit a `Segmented` there; 212 px, label 64; the map type keeps
  the rest with label 90 - a fifth option row does not fit at 1024 x 600), tooltip `WATER_TIP`;
  part of `map_key`, `_sync_rows`, `options()`, `start()` (saved in the settings) and the status
  line (`settings.WATER_SUMMARY`, e.g. "rivers and bridges"). Changing it regenerates the preview.
- **Preview** (`preview.py`): `make_key` / `PreviewCache.request` take `water="normal"` as the
  last optional parameter; the key gets a sixth field only when the water is not "normal" (keys of
  normal maps keep their five fields), `key_water(key)`. `_generate` uses
  `generator=GENERATOR_VERSION` (what a new game plays on); `draw_bridges` draws the decks as
  light lines; caption line 2 names the water layout (`preview.water_caption`, section 47).
- **App**: `new_game_options` validates `water`, `LoadingScene` passes it to `World` and warms the
  bridge sprites, CLI `--water normal|high|lakes|islands` (quickstart, default from the
  settings), save meta `"water"` (`saveload.build_meta` setdefault; older saves "normal").


## 33. Mountain line of fire, dozer blade, tank destroyer

* **Mountains.** `World.mountain_between(x0, y0, x1, y1)` steps along the line (0.4 tile)
  and is True if a `MOUNTAIN` tile other than the shooter's / target's own lies on it.
  `World.line_blocked(shooter, weapon, x, y, target, marked)`: air shooters, buildings and
  air targets never block; **indirect** weapons are blocked by mountains unless `marked`
  (a bombardment of a sniper mark); direct weapons keep the wall rule (section 17).
  `_can_shoot_over` / `find_target` apply the same rule, so lobbers do not choose targets
  behind a ridge. `Unit.update_weapons` passes `marked=(target is None and mark point)`.
* **Dozer Blade.** `UpgradeDef.front_mult` (0.4), Raiders only, researched at the
  Science Center, roles `heavy` (the Scrap Crawler, the tank with the two rocket pods). `Entity.upgrade_front` is cached by
  `apply_upgrades`; `World.damage` applies it when the attacker (`by_id`) lies within
  `FRONT_ARC` (70 degrees) of the target's heading. `Unit.plated` is also True, which
  adds the "plates" model extra (`models._crawler_blade`). The AI researches it with
  two or more heavy tanks.
* **Tank destroyer.** Upgrade `tank_destroyer` (Coalition only - the Vulture Copter has no such mode; heliport, 1200 oil, unlocks `"td"`).
  `Unit.td` (saved) swaps `weapons` to `td_rocket` (`Unit.apply_td`, restored in
  `from_dict`), `ammo_max` is `data.TD_AMMO` (10) and `scanner_max` 0.
  `World.cmd_td_mode` / `can_td_mode` follow `cmd_set_heli_mode` (heliport pad, landed or
  hovering next to a free pad; the Hawk reloads there; event `td_mode`).
  `Unit.td_designated` (own sniper designation): `weapon_reach` / `reach_vs` x1.5
  (`TD_DESIGNATED_RANGE`) and `World.fire` damage x1.2 (`TD_DESIGNATED_DAMAGE`).
  `td_rocket` has `targets_air=False`. HUD: TD button (key `.`), glyph "rockets".


## 34. Prices, upgrade icons, oil display, IFV model, Recon Outpost

* **Data.** IFV 700 (listed right after the Patrol Jeep in the factory's `produces`), artillery
  900 (needs the Com Station), rocket truck 800 (Com Station), `vehicle_factory` 2000 (the Raiders
  pay 90%). `cannon_150mm` has `factions=("coalition",)`, the Raiders' description says so; old
  Raiders saves drop it on load (`apply_upgrades` ignores unavailable upgrades); the AI only
  considers it when `data.upgrade_available`.
* **HUD.** Researched research buttons (`b.kind == "research"`, `state == "done"`) are drawn by
  `_draw_done_upgrade` as an icon tile with a check mark (name only in the tooltip).
  `_draw_oil` shows `current` (22 px bold) and `/ max` (13 px, dim; `Theme.BAD` when full).
  The IFV model (`models._ifv`) has the cannon on the turret and a 2x2 launcher on its side;
  `effects._MUZZLE["ifv_cannon"]` is its muzzle.
* **Recon Outpost** (`data.OutpostDef`, on the Patrol Jeep only). Active when the jeep carries
  `crew` (2) snipers and the owner has `recon_drop` (`World.outpost_check`; `Unit.outpost_active`
  saved; event `outpost`). Then `Unit.troop_cap` = 2 + `extra_slots` (2), `display_name` is "Recon
  Outpost", the model gets the `outpost` extra. `World.update_outpost` each tick: hidden enemy
  stealth units within `detect_px` (5 tiles) are `reveal(0.6)`d; FORTIFY (the existing
  `cmd_fortify`, `deploy_time` 4 s) makes it `outpost_ready`: `hidden` unless an enemy is within
  `reveal_px` (3 tiles) or it shot (`reveal_time`, 2 s), `can_mark` / `mark_range_px` use
  `outpost_range` (19.4 tiles, section 91) and refuse "Fortify the Recon Outpost first"; `outpost_blips(pid)` lists
  enemies within `blip_px` (12 tiles) that the owner cannot see (markers only, drawn by
  `view._draw_outpost_overlays`, which also draws the selected outpost's radii).
  The passengers beyond the first two snipers (`outpost_extras`) shoot via
  `_outpost_garrison_tick` while it is fortified, FIRE ON SIGHT is on and it is not holding fire.
  The HUD gates FORTIFY / MARK / CLEAR MARK / FIRE ON SIGHT for jeeps on `outpost_active` /
  `outpost_ready` and shows the "Recon Outpost" lines; `sound.py` voices `outpost`.


## 35. Coalition Rocket Tank, Hollow Point, Uranium Ammunition, Advanced Artillery Shells

* **Longbow Rocket Tank** replaces the Coalition `rocket_truck` role (the Raiders keep the Screamer Truck with
  its guided rocket and 8-rocket salvo; the Coalition has no salvo any more).  Medium armour, hp 420, speed of
  the heavy tank, 800 oil, needs a Com Station.  Weapon `tank_rocket` (130 dmg, 8 tiles, reload 4.5 s, ground
  only, `indirect`, splash 22).  `UnitDef.designated_fire` gives it the Tank Destroyer's designated-target bonus
  (+50 % range, +20 % damage).  It marks like artillery (`FortifyDef.mark_when = "mobile"`: `Unit.mark_ready`
  is true while *not* fortified, `mark_range_mult` 1.8, FIRE AT MARK, precision 0.5).  Fortified (3 s) it swaps
  to `FortifyDef.fortified_weapons = ("tank_rocket_aa",)` (air only, range x1.5) through `Unit.sync_weapons()`,
  which also serves the Hawk's tank-destroyer weapons.
* **Upgrades** (`UpgradeDef.warhead_mult`, `vs_armor`, role `"*"` = every unit): **Hollow Point Load**
  (Raiders, 1500 oil, 90 s, role `heavy`): `World.damage` multiplies by `attacker.upgrade_vs[target.armor]`
  (heavy x1.4, medium x1.15, light x1).  **Uranium Ammunition** (Raiders, 1800 oil, 75 s): `Entity.damage_for(w)`
  applies `upgrade_warhead` (mg / autocannon / cannon x1.1).  **Advanced Artillery Shells** (Coalition, 1800 oil,
  75 s) unlocks `shells`.
* **Shells**: `Unit.shell` ("blast" | "long", saved) is switched by `World.cmd_set_shell` (event `shell_mode`,
  HUD ability `shell`, key `/`).  Long shells: range x1.5, damage x0.85, splash 0, scatter x0.6 on sniper marks,
  mark reach x3 (`SHELL_LONG_*`).  Blast shells with the upgrade: `Projectile.blast_mult` 1.15 on the splash.
* **Defence cannons** (the cannon tower's `tower_cannon`) do x0.9 damage to infantry and 30 % of their shells land
  1.5-2.5 tiles beside an infantry target (`TOWER_CANNON_INFANTRY_*`).
* **Oil rig under construction** no longer blocks direct scooping: `World._field_rig_done` (a *finished* rig)
  replaces "any rig" in `field_problem`; harvesters keep scooping the free field tiles and switch to the rig when
  it is done.  Deep fields still need a rig.

## 36. RELOAD button

The old REARM button (bombers only) is now **RELOAD** for every helicopter that can run out of something
(ammunition, bombs in bomber mode, the scanner box); transport-mode Atlases keep UNLOAD.  `World.cmd_rearm(ids,
back=True)` sends each helicopter that needs a reload to the best heliport (`start_rearm`) and has it fly back to
where it was when ordered (`rearm_return`), like the automatic rearm of an empty helicopter.  The LAND button
keeps its meaning: land on a pad and stay there.

LAND is a target mode (`input.TARGET_MODES["land"]`, HUD `TARGET_ABILITIES`): a click on an own heliport still goes
to `World.cmd_land(ids, pad_id)` (pad, queue, reload); any other point goes to `World.cmd_land_at(ids, x, y)`.
The helicopters take the nearest free ground spot (`weather._storm_landing_spot(u, taken, at=(x, y))`), fly there
(`order "land"`, `rearm_state "field"`, `land_pos`) and set down: `Unit.field_landed` (saved) lowers the target
altitude to `LANDED_ALTITUDE`, `Unit.field_down` makes it a ground target like a touched-down transport
(`touchdown`).  A new order calls `clear_orders` and it lifts off.  A helicopter down at storm start counts as
`_aircraft_on_ground`: no forced landing, no crash roll (section 27).  Nothing is reloaded in the field.

## 37. Outpost exit rule, Bastion price, shell speed, 2x2 oil fields, reservoir contact

* **Recon Outpost rings** (`view._draw_outpost_overlays`) animate slowly: phases `t * 0.25` (detection ring) and
  `-t * 0.18` (sensing ring), previously `t * 6.0` / `-t * 4.0`.
* **Exit rule.** `World.outpost_deployed(u)` is true while an outpost is `deploying` / `fortified`. Then
  `unload_cargo` releases only `outpost_extras(u)` (never the two sniper crew); with no extras `unload_here` emits
  `cannot_move` ("Fold up the outpost first - the snipers stay inside while it is deployed") and the HUD UNLOAD
  button is disabled with the same reason. Folded up again, everybody may leave.
* **Prices.** Coalition `heavy` (Bastion Tank) costs 1600; the Scrap Crawler (Raiders `heavy`) keeps 1080
  (`_round_cost(1200 * cost_m)`).
* **150mm Cannon** adds `UpgradeDef.shell_speed_mult = 1.15`: `Entity.upgrade_shell_speed` scales the speed of
  every `shell` projectile of cannon tower, Bastion Tank and Artillery (both `fire` and `fire_at_point`).
* **Oil fields.** Map generator 3 (`GENERATOR_VERSION = 3`) trims every field to the 2x2 core of an oil rig
  (`commit_field`). Generators 1 and 2 are untouched, so old seeds and saves keep their maps. In `World.__init__`
  all oil-field tiles are blocked in the path finder (`pf.set_blocked`), so ground units never drive over a field;
  `pf.terrain_passable` stays true, so rigs can still be placed. Harvesters scoop from the 8-neighbourhood ring
  around the field (`World.field_spot`).
* **Oil reservoir placement.** `placement_problem` requires the footprint to be edge-adjacent to an own refinery
  or to another own oil reservoir (`World._depot_contact`); otherwise "Must touch a Refinery or another Oil
  Reservoir". The AI anchors its reservoirs at the refinery (`ai._anchor`).

## 38. Bastion Tank seat

* Coalition `heavy` (Bastion Tank): `troop_capacity = 1`, `UnitDef.crew_seat = True` (the Raiders' Scrap Crawler has
  no seat). It boards, unloads, drops its rider (half health) and cannot be sold with a rider exactly like the
  Patrol Jeep (`ground_transport` rules).
* `World.update_crew_seat(u, dt)` (every tick while the seat is taken): an **engineer** repairs the tank at its
  `field_repair_rate` (free, no oil); a **medic** does nothing; any other infantry **shoots out of the tank** with
  its own weapons, finding its own targets every 0.3 s, unless the tank holds fire.
* Smart action: engineers right-clicking an own damaged tank with a free seat **board** it (the engineer inside
  repairs); with the seat taken they repair from outside as before.

## 39. Flame Lamp Tower, Flame Tank, Vulture speed

* **Flame streams.** `WeaponDef.stream` (s of constant fire per burst) and `stream_rest` (s of rest afterwards):
  `Entity.update_weapons` keeps a per-weapon `stream_t`; every shot costs `cooldown` of the stream, when it is used
  up the weapon rests for `stream_rest`. A lost target ends the stream. Not saved (a loaded game starts a new stream).
* **Warhead `flamer`** (mounted flame cannons): infantry x1.0, light x1.0, medium x0.35, heavy x0.12, building x0.55.
* **Raiders' Lamp Tower** (`light_tower`) has `tower_flame` instead of the autocannon: 16 dmg every 0.3 s, 4.5 tiles
  (the autocannon reaches 7), 2 s streams with a 1 s rest; during a stream it out-damages the autocannon against
  infantry and light vehicles. The Coalition's Light Tower is unchanged.
* **Flame Tank** (`flame_tank`, Raiders only): light armour, 380 hp, 1000 oil flat (no Raiders discount), 20 s, needs
  a Factory and the Science Center. `tank_flame`: 16 dmg every 0.25 s, 4 tiles, a 3 s stream then 4 s rest, ground only;
  the fire it starts (`TANK_FLAME_PATCH`) burns just 1 s. Napalm (`roles` now include `flame_tank` and `light_tower`)
  raises fire damage and duration. Has its own model and engine sound; the Raiders AI builds it (`flame_tank` weight).
* **Vulture Copter** speed = Hawk speed x1.10 (the Raiders' generic x1.12 speed bonus does not apply to it).

## 40. Weapon sound rework

* `_gunshot` gained `punch` (a falling mid tone: the gas blast) and `snap` (a second brighter crack just behind
  the first); MG, Hawk chin gun and autocannon use them plus a slap-back echo (`echo_delay` ~0.09 s).
* `_blast` gained `whoosh` (the shell tearing away), `ring_at` (breech clang after the shot) and `echo_repeats`.
  Cannon and tank cannon got a clang and whoosh; the Coalition **Artillery** (`truck_cannon`) has its own
  `artillery` recipe: sub boom at 36 Hz, a long rumble, a whoosh and two returning echoes (3.3 s).
* `_rocket` gained `whump` (soft ignition thump) and `sizzle` (the smoke trail hissing away); rockets, guided
  rockets, pods and salvo rockets use them.
* `_flame` is layered: igniter click and "foomp", turbulent roar with two slow swirls, a hissing nozzle jet and
  crackle pops; 0.6 s with soft ends so a stream of shots blends into one steady roar.

## 41. Animated menu backdrop

`menus.Backdrop` now draws separate layers (sky with stars, a sun and slow god rays; a far and a near ruined skyline
that sway against each other for parallax; a haze band; the foreground with the broken highway, pylon, a car wreck
and a crashed helicopter) and animates on top of them: smoke columns with flickering additive fire glow and rising
embers (there are no vehicles on the road: they read as floating, so the convoy was removed),
helicopter fly-bys every 14-26 s, vultures circling, distant explosions flashing on the horizon every 4-9 s, and a
rocket with a smoke trail every 16-30 s that ends in a flash. The layers are cached per window size (`_build`);
the scene costs about 5 ms per frame at 1100x650.

## 42. Building model and menu skyline polish

- `models._oil_reservoir`: domed roofs, a roof catwalk, a lower manifold, hazard foot bands, valve housings with red valve wheels and a raised bund wall (the 2 x 1 footprint and light plating are unchanged).
- `models._garrison`: a broken-off roof corner with bent rebar, rubble heaps at the base, window frames and a crack per floor. The 5/8/12 capacity, the sandbags and the banner are unchanged.
- `menus.Backdrop._detail_building`: every skyline silhouette now gets floor slabs, a window grid (about 55% knocked out, some lit), a sunlit left edge and a dark right edge, sometimes a collapsed corner with a hanging slab, rooftop water tanks or aerials, and dangling cables. It is baked into the cached layers, so it costs nothing per frame.

## 43. Spoken radio lines and construction sounds

- **Recorded lines:** `wasteland/assets/voices/<faction>_<kind>_<i>.wav` (dry 22050 Hz mono 16-bit speech, 4 per faction and acknowledgement kind `select` / `move` / `attack`), made by `tools/make_voices.py` with eSpeak NG (three speakers per faction; Coalition `en-us` voices, Raiders `croak` / low `m7` / `m6`). `sound.voice_line_files` lists them, `_load_wav` resamples to `RATE` and trims the silence, `_voice_line` adds a 60 ms lead-in (extra drive for attack orders) and the shared field-radio chain `_radio` (band limit, drive, hiss, squelch, Coalition roger beep). Each file is one variant of `voice_<faction>_<kind>`. A missing or unreadable file falls back to the formant radio chatter (`_voice`), so the bank always builds.
- **Acknowledgement timing:** a new move / attack order cuts a still-talking answer short (60 ms fade); a re-selection within `_ACK_TALK_GAP` (0.6 s) of the last answer stays quiet, a later one interrupts.
- **Packaging:** `install.pyinstaller_command` adds `--add-data <root>/wasteland/assets/voices<pathsep>wasteland/assets/voices`; `VOICE_DIR` resolves next to `sound.py`, which is also where PyInstaller unpacks it.
- **Construction:** `construct` (3 variants, ~2.2 s, played every 2.2 s near a working builder) shuffles a rivet-gun burst, an arc welder with spark pops, a heavy steel plate thud with a long clang and a chain rattle. `placed` is a foundation thud with settling gravel and a hydraulic sigh. The new `build_complete` (bolts clunk home, hydraulic hiss, a rising power hum, then a short chime) replaces the plain `complete` chime for finished buildings; `complete` stays for the other UI uses.
- `SYNTH_VERSION` 12 (stale sound caches are rebuilt).

## 44. Oil rig placement ghost

`InputController._tile_ok` (the per-tile green / red of the placement ghost) used `ground_passable`, which has been false for every oil tile since oil fields were closed to driving units (section 37), so the oil rig's ghost was red on a field where `World.placement_problem` accepted it. For the rig the ghost now checks the static terrain (`pf.terrain_passable`) and the OIL tile, exactly like `placement_problem`; every other building still needs walkable ground.

## 45. Plateaus and high ground

User request: raised terrain that matters in combat. Generator 4 (`mapgen.GENERATOR_VERSION` = 4,
new games) adds plateaus with cliffs and ramps; generators 1 to 3 stay flat and byte-identical
(maps, simulation and rendering). Tests: `tests/test_v33_plateaus_map.py` (map),
`tests/test_v33_plateaus_sim.py` (simulation, AI), `tests/test_v33_plateaus_gfx.py` (rendering,
camera, picking).

### 45.1 Map (`mapgen.py`)
- New tiles `CLIFF` (10, impassable, unbuildable: the raised rim and its face) and `RAMP` (11,
  passable; `RAMP_N/E/S/W` = the direction one climbs). Every tile has a level 0..`MAX_LEVEL` (2)
  in `GameMap.levels` (bytearray; a ramp stores its UPPER level), `ramps` (direction per tile),
  `has_levels`. Invariant I1: neighbouring passable tiles differ by at most one level, and only
  through a ramp.
- `place_plateaus` (before `place_cities`; `_PlateauPlan`, `_Shape`, ramp helpers): share
  `PLATEAU_SHARE` per map type (5-7 %), kept `PLATEAU_START_KEEP` tiles from starts and
  `PLATEAU_CENTRE_KEEP` from the centre, `PLATEAU_APRON` free tiles round the rim, exact copies for
  1 / 2 / 4 players, rotated copies shifted up to 3 tiles (`_PLATEAU_JITTER`) on ring maps. Each
  plateau gets runs of ramps at least 2 wide (>= 4 level-1 ramp tiles); some get a level-2 tier.
  When the first pass (`_plateau_pass`) places under `PLATEAU_SPARSE` of the target (high water),
  a second pass with its own stream tries `PLATEAU_SPARSE_TRIES` times as often with small plateaus
  (R 3.5-4.5) nearer the river network.
- Existing passes respect them: `compute_heights` shades CLIFF like rock and RAMP like dirt,
  `_carve_v2` never opens a CLIFF or jumps over a RAMP, shore spits / bridge abutments keep off
  them, barrels lie on level 0 only.
- Height and projection: `LEVEL_Z` (20) x `HEIGHT_SCALE` = `LEVEL_LIFT` (15 px per level),
  `MAX_LIFT` (30, <= TILE). `GameMap.ground_z(x, y)` (ramps interpolate), `lift_px(x, y)`,
  `project(x, y)` (ground point -> flat view point), `unproject(vx, vy)` (the front-most ground
  point under a view point; points hidden behind a raised rim resolve to that rim),
  `combat_level(tx, ty)` / `combat_levels()` (a ramp counts as its LOWER level).
- Save: nothing new (the map is regenerated from the seed; `to_dict` writes `generator`).

### 45.2 Simulation (`entities.py`, `world.py`)
- `data.ELEV_RANGE_BONUS` / `ELEV_SIGHT_BONUS` (0.15 per level), `ELEV_RANGE_MULT`,
  `ELEV_SIGHT_MULT`, `elev_range_mult(shooter_level, target_level)`: a ground target one / two
  levels below is hit at x1.15 / x1.30 range; no bonus against aircraft or upwards; minimum ranges
  and melee / utility radii are not scaled. Sight x`ELEV_SIGHT_MULT[level]`.
- `Entity.terrain_level` (-1 for aircraft, else the footprint / tile combat level),
  `point_level(x, y)`, `elev_mult(target)`, `elev_mult_level(level)`, `elev_top_mult()`;
  `range_vs`, `weapon_reach`, `acquire_radius`, the attack-move / patrol `find_target` radii, the
  point branch of `update_weapons` and `_update_attack_ground` use them.
- `World.levels` (`map.combat_levels()`, None on flat maps or when no CLIFF / RAMP tile is left -
  a test arena painted flat plays flat), `level_at(tx, ty)`, `level_px(x, y)`,
  `_on_level(tx, ty, lv)`, `refresh_terrain()` (re-reads the levels, re-attaches every entity),
  `_attach_terrain(e)` (from `apply_upgrades`: spawns and loads), `_all_entities()` (includes
  garrison passengers - they now also get upgrade refreshes).
- Range sites: `fire_spot`, `cmd_attack_ground`, `_fixed_reach`, `find_target`,
  `designate_range(u, t=None)`, `_mark_check` (outer ring by the level of the mark centre),
  `mark_rings()` gains `"outer_levels": [outer*1.15, outer*1.30]`, `fire_at_point` scatter.
- Level-aware placement: `_formation` keeps ground slots on the goal's level first;
  `bail_spot(..., level=None)` / `drop_spot(..., level=None)` search same-level spots first (jeep
  bail-outs, garrison evacuation and collapse via `_garrison_level(b)`, transport unloads);
  paradrops may still land on plateaus.
- Picking (decision 4): `entity_at` widens the query by `MAX_LIFT` and tests aircraft and units at
  their drawn position and buildings against their lifted footprint; `units_in_rect` tests drawn
  positions on maps with levels; `drawn_z(e)`.
- Save: nothing new (levels follow the map; entities re-attach on load).

### 45.3 AI (`ai.py`)
- `_danger_at` uses `elev_range_mult(defence level, point level)`; `_covers` and the pass-side
  defence test use the exact factor, `_route_costs` and the pass-side reach the worst case.
- `_siege_spot_elevated` (level maps): each ray step also tries the 8 points 2 tiles away
  (`_SIEGE_AROUND`) and keeps the highest level in reach and out of danger, preferring points
  not within 2 tiles of a RAMP (fortified trucks would wall it off; one is taken only when no
  step has another); lob sieges use the
  per-spot elevated reach; mark targeting and `_lob_target` include the bonus.
- High ground: towers / flak towers get `HIGH_GROUND_SPOT_BONUS` (3 tiles per level) in
  `_find_spot` (24 candidates on level maps only, so flat maps draw the same rng);
  `_open_spot_near` (home artillery) takes the highest valid spot, never within 2 tiles of a RAMP.

### 45.4 Rendering and input
- **Terrain** (`terrain.py`, all gated on `has_levels`): `_chunk_raised`, `_compose_ground`
  (raised chunks compose one tile row taller), `_draw_plateaus` per level: cast shadow, cliff wall
  extruded from the masks with a strata texture, the raised top (ground lifted 15 / 30 px, a
  per-level tint, a NW-lit / SE-dark bevel), a dark outline. `_draw_ramp` / `_ramp_gradient`: N/S
  ramps stretched or squashed, E/W sheared, treads, rails and an edge line. CLIFF / RAMP join the
  rock / dirt blend groups; decals keep off CLIFF / RAMP and level edges (`_level_edges`); minimap
  and preview `plateau_shade` (south cliffs dark, tops lighter per level); the fog lip
  (`_fog_lips`) lifts a fog cell whose southern neighbour is higher before the blur.
- **View** (`WorldRenderer`): `_lmap` (only on maps with levels; class default None), `_lift`,
  `_blift`, `_ulift`, `_air_gz`, `_tile_lift`: units, buildings, ghosts, shadows, projectiles and
  trails (`effects.projectile_lift`), fires, rally points, links, marks, designations, reveals,
  detectors, scanners and barrels are drawn lifted; aircraft lift fades to 0 at `HELI_ALTITUDE`
  (`effects.AIR_FADE_Z`, `point_lift`). Only aircraft fade: high points of buildings and ground
  units (tower muzzle flashes and tracers via `_on_shot`, chimney smoke / flames via the view's
  `_ambient` / `_draw_fire_flames`, `Effects.set_source_air(False)`; tower shells via
  `projectile_lift(m, p, shooter_air(world, p))`) keep the full lift. Stealth / dead-zone rings
  and `outer_levels` get faint extra rings at the elevated range.
- **Camera**: `set_map`, `screen_to_ground`, `ground_to_screen`, `view_to_ground`
  (`screen_to_world` stays flat); `app` calls `camera.set_map(m)` and takes `mouse_world` from
  `screen_to_ground`.
- **Input**: world commands and picking use `screen_to_ground` / `ground_to_screen`; the drag box
  stays flat; `_elev_ring` draws a dashed ring at range x `elev_top_mult()` (attack building ring,
  designate and min-range rings); mark mode draws the `outer_levels` rings.
- Known limits: a unit at the north foot of a cliff overlaps the raised rim; salvo rings are not
  elevated (the salvo range is not either).

## 46. Old-world landmarks, railways, radiation and uranium

User request: pre-war ruins worth fighting over. Generator 4 places neutral landmark compounds
(military base, train station, airport, hospital, one nuclear plant) whose core is a garrison
building infantry can take (section 22 rules), railways between stations, a radiation zone round
the plant and uranium loads bulldozers bring home for permanent energy. Generators 1 to 3 have
none. Tests: `tests/test_v34_landmarks_map.py`, `tests/test_v34_landmarks_sim.py`,
`tests/test_v34_landmarks_ui.py`.

### 46.1 Map (`mapgen.py`)
- `place_landmarks` (after `prune_bridges`, before `finalise_ruins`): exactly one nuclear plant
  at the map centre (it replaces the centre oil field; ids renumbered), stations on the rails,
  groups of military bases / hospitals / airports (airports only on maps >= 128) as exact copies
  per start (fair within 10 tiles), nothing on plateaus, start / home keep-outs, no start or home
  field inside the radiation.
- `GameMap.landmarks`: `Landmark(lid, kind, tx, ty, w, h, site, orient, blocks, pads, spots,
  radius, uranium, group, style)`: compound rect, `site` = the core footprint
  (`data.LANDMARK_FOOTPRINT`), `radius` = the plant's radiation radius in tiles,
  `blocks` (impassable scenery, RUIN tiles not in `m.ruins`), `pads` (ROAD / runway / platform),
  `spots` (named points: "uranium", "cache", ...), `centre()`, `centre_px()`; `_landmark_of`
  (tile -> landmark). `landmark_layout(kind, size, q)` and `_LM_ORIENTS` (military, hospital,
  nuclear 0; airport 0 / 2; station 0-3 with a vertical 7x8 layout for odd turns); the nuclear
  plant falls back to compact layouts on 96 / 64 maps (`lm.w`/`lm.h` tell the variant).
- Railways: `m.rail` (bytearray mask), `m.rails` (runs of 4-connected tiles, >= `RAIL_MIN_RUN`),
  `RAIL_SPEED_MULT` 1.2 on rail tiles, `RAIL_START_KEEP`; stations are chosen first and tracks
  planned through them (`landmark_layout(...)["rail"]` = the station's track row); ring maps try
  `STATION_OFFSETS` at the same radius on every spoke.

### 46.2 Simulation (`data.py`, `world.py`, `entities.py`, `pathfinding.py`, `bridges.py`)
- Roles `garrison_military` (3x3, 3000 hp, 12 seats, weapon `base_mg`; a building gun without a
  turret fires all round), `garrison_station` (4x2), `garrison_airport` (4x2, rearms aircraft),
  `garrison_hospital` (4x3), `garrison_nuclear` (3x3); cost 0, not buildable / sellable, not
  counted for victory; names "Old Military Base", "Train Station", "Old Airport", "Old Hospital",
  "Nuclear Plant". Sand Mutants are immune to the "radiation" warhead.
- Sites: `_make_landmark_sites` adds a site per landmark (`landmark`, `bid`; `uranium`
  = `URANIUM_PER_SITE` (3) for the plant, `loot` = `MILITARY_LOOT` (1500) for military bases; no rng,
  so ruin sites keep their random stream), `_index_landmarks`, `landmark_sites()`,
  `landmark_info(bid | sid, sid=...)` (kind, name, bonus, uranium, loot, radius_px, holder,
  site, capacity; `sid=` looks up by site id only, as site and early entity ids overlap),
  `LANDMARK_BONUS` (texts). `enter_site` pays the loot once and emits `garrison_taken` with
  `landmark`.
- Fog of war: `site_memory` (per player: site id -> holder / uranium / loot as last seen,
  written by `_remember_sites` after every fog pass for the sites any of whose tiles the player
  sees; saved). `site_known(st, pid)` gives the live state while seen, else that memory (never
  seen: free, initial stock); `site_at(x, y, pid)`, `can_take_uranium(..., known=True)`, the
  right-click plan, the cursor, the hover plate, the neutral site models / labels and the
  plant's drums all go through it (a capture, evacuation or drained plant in the fog does not
  show; a right-click on a stale plant / ruin is a plain move). Crates (dynamic) count only
  while their tile is visible.
- Holder bonuses (`_landmark_tick`): hospital heals own infantry within `HOSPITAL_RADIUS` (4 hp/s)
  and inside (8 hp/s); a held airport repairs own landed aircraft for free (`AIRPORT_REPAIR`,
  `airport_repairs`); the station holder's ground units get x`RAIL_HOLDER_MULT` (1.25) on rails
  (`speed_mult_at(x, y, pid)`, cached per tick).
- Radiation: `radiation_at(x, y, crates=True)`, `radiation_zones()` (dicts `sid`, `x`, `y`,
  `radius`, `core`; radius `RAD_RADIUS[map size]` tiles, full strength inside `RAD_CORE`),
  `in_radiation(u)`, `radiation_escape`; `_update_radiation` every `FIRE_EVERY` ticks deals
  `RAD_DPS[armour]` scaled by strength (crates: `CRATE_RAD_RADIUS`, half); immune: aircraft,
  objects, carried units, garrison passengers, units immune to "radiation". Idle units step out.
  Nothing can be built in the zone (`RADIATION_BUILD_REASON`); the path finder gets a static cost
  layer (`add_static_cost` / `clear_static_cost` / `static_cost`, `RAD_PATH_COST`, x2 in the core;
  fire cost adds on top and no longer erases it).
- Uranium: `can_take_uranium` (reasons; the reservation of a crate / the plant's stock counts
  only the own dozers on their way, races between players go to the first to finish loading),
  `cmd_take_uranium` (the nearest dozer goes, the others wait just outside the radiation zone),
  `load_uranium` (nothing if the crate / stock is gone by then) (`URANIUM_LOAD_TIME` 8 s at the plant, `URANIUM_PICKUP_TIME` 2 s for a
  crate; then it auto-delivers), `uranium_target_ok`, `uranium_target`, `cmd_deliver_uranium`,
  `deliver_uranium` (+`URANIUM_ENERGY` = 200 permanent energy, stacking: `Player.energy_bonus`,
  `uranium_loads`; dropped for a defeated player), loaded dozers drive x`URANIUM_SPEED_MULT`.
  Crates: `uranium_drops` (dicts `id`, `x`, `y`), `uranium_at(x, y, pid)` (visible tile),
  `uranium_drop(id)`; nothing is built over or right next to a crate
  (`URANIUM_CRATE_BUILD_REASON`; "Cannot build here" while the player does not see it);
  `_drop_uranium` on kill / sell / expire (over water or with no passable tile the load is lost);
  an HQ entered with a load delivers at once; a falling bridge sinks the crates on its deck;
  `can_set_tanker` refuses while loaded. Smart actions `take_uranium` / `deliver_uranium`
  (aliases "collect" / "unload" from `smart_action`), `ability_state(id)["uranium"]`, building
  state `"landmark"`.
- Stats: `uranium_delivered`, `landmarks_taken`, `loot_oil`.
- Save: world `"uranium_drops"`, `"next_drop_id"` (an old save without them regenerates its
  landmark sites), `"sites"` (with the landmark fields), `"site_memory"` (rows `[sid, holder,
  uranium, loot]` per player); player `"energy_bonus"`,
  `"uranium_loads"`; unit fields `uranium`, `uranium_site`, `uranium_drop`, `uranium_t`,
  `uranium_bid`, `rad_t`; AI counters below. All read with defaults.

### 46.3 AI (`ai.py`)
- Profile keys `landmarks` (easy 0, normal 1, hard 2), `uranium` (off on easy), `loot`.
- `_manage_landmarks` takes sites by value, keeps held ones manned and grabs loot - never at
  the cost of the next wave: no fresh landmark job while the first wave is due within
  `LANDMARK_WAVE_MARGIN` s (or overdue), squads only out of the home fighters above
  `_wave_size()`, and all landmark garrisons (inside + walking there) at most
  max(`LANDMARK_SQUAD_MILITARY`, `LANDMARK_ARMY_SHARE` x fighters);
  `_manage_uranium` starts after 300 s with >= 2 dozers and 25 s without a threat, fetches from
  the plant or crates (site cap max(45 tiles, 0.7 x map width)) the dozer can reach by ground
  (`_site_reachable`, pf component); a trip that ends without a load (idle, or stepping out of
  the radiation) rests that source for `URANIUM_RETRY_S` and sends the dozer home
  (`_uranium_call_off`; `uranium_job`, `uranium_failed`, saved); `_uranium_claims` counts the
  visible enemy bulldozers at a source that load before the own one (loading longer, or there
  first): a source whose known stock (`site_known`) they take is not chosen, and a trip under
  way is called off before the world refuses it ("No uranium left", counter `uranium_aborts`);
  `_escape_radiation` (never into a fire: `_unburnt`);
  `_unirradiated` (from `_unburnt`) pushes `_snap` / `_move` destinations out of the zones;
  `_power_balance` counts `energy_bonus`; `_manage_ruins` skips landmark sites. Counters
  `landmark_garrisons`, `uranium_trips`, `uranium_loads`, `rad_escapes`, `loot_grabs`,
  `uranium_aborts`.

### 46.4 Models and sprites (`models.py`)
- `OLD_WORLD` (`_OW`): the shared pre-war palette (weathered concrete, olive, brick, terracotta,
  cream, hazard yellow, rust, glass); helpers `_ow_slits`, `_ow_windows`, `_ow_rubble`,
  `_ow_banner` (team flag + a cloth streamer in the holder faction's colours: the factions look
  different, a free landmark is neutral grey).
- Core builders (`_BUILDING_BUILDERS`): `_lm_military` (sloped command bunker, sandbagged roof,
  radar, gun position, camouflage net), `_lm_station` (brick hall, terracotta roof, clock tower,
  platform canopy), `_lm_airport` (terminal with a curved roof, glass front, broken jet bridge,
  sign), `_lm_hospital` (three cream storeys, red cross, roof helipad, entrance canopy, a collapsed
  corner), `_lm_nuclear` (containment drum under a cracked `dome` with n <= 12 - finer domes cost
  a quarter second of warmup - hazard band, annex; `REACTOR_BREACH` = the steam vent). Neutral
  sprites (`SpriteBank.neutral_building`) show a free landmark; `world.BUILDING_RISE` holds the
  measured rises (complete / construction).
- Scenery (never an entity): `landmark_scenery(kind, w, h, blocks, orient=0, style=0)` - one
  combined model of the compound in compound-local px: blast walls (some broken) and corner
  watchtowers, hangars, the control tower, an airliner wreck, goods wagons (two per block, turned
  for vertical stations), the cooling tower (frustums, n = 12) and turbine hall; hospitals have
  none. `landmark_emitters(kind, w, h, blocks, site)` -> `(x, y, z, "steam_big" | "steam")`.

### 46.5 Terrain, preview and minimap
- `TerrainRenderer._init_landmarks`: `_lms`, `_lm_mask` (compound rects), `_lm_keep` (rect + 1
  ring: no decals, checked before any rng draw so generators 1 / 2 are unchanged), `_rail` (None
  without rails), `_rail_lines` (`_rail_line`: 5-tile moving average turns a staircase into a
  smooth polyline). Trees and bushes inside the radiation radius become bones.
- `_compose_ground` step 3b `_draw_landmark_ground` (crisp concrete slabs `_lm_slab` /
  `_slab_texture` under the site, blocks and pads; the airport's largest pad is the runway with
  threshold bars and centre dashes `_runway_marks`; per kind `_marks_airport` (taxi line, apron
  box), `_marks_military` (helipad H `_helipad`, yellow ticks), `_marks_hospital` (parking lines,
  ambulance bay with a red cross), `_marks_station` (yellow platform edge), `_marks_nuclear`
  (hazard stripes round the fuel store, broken dashed fence); then `_draw_rails`: ballast, sleepers
  every 6.5 px, two steel rails, red / white buffer stops). Step 5b `_draw_radiation_tint`
  (`RAD_TINT`, radial falloff, cached per radius in `_rad_tints`). Step 6 bakes the scenery
  sprites (`_landmark_sprite`: cached by kind, size, orientation, style; its shadow mask merges
  into the chunk's shadow layer) sorted with the ruins by their south edge. Landmarks are never on
  plateaus, so nothing of this is lifted.
- `preview.draw_landmarks(surf, m, sc, ox=0, oy=0)` (preview and the cached minimap base): rails as
  brown lines, each compound a translucent rect with its core square (`LANDMARK_COLORS`; the
  hospital with a red cross), the plant's radiation as a dashed yellow ring. A no-op for maps
  without landmarks.

### 46.6 View, effects, sound
- **View** (`WorldRenderer`): `_draw_site_models` draws the neutral core with its shadow;
  `_draw_landmark_items` (after the site models): the plant's uranium drums at
  `spots["uranium"]` (as many as the player last saw), the military loot crates with a gold glint
  while the cache is there, seen uranium crates with a pulsing glow (`_crate_glow`); `_lm_value`
  remembers uranium / loot while the core tile is visible. `_draw_radiation` (overlay, explored
  zones): a slowly turning dashed yellow ring at the radius, a faint core ring, a trefoil
  (`_trefoil`) on top; a green dashed ring round each visible crate. `_draw_sites`: the label of a
  free or own landmark adds a trefoil and the uranium count (nuclear) or "$" while the loot is
  there; enemy-held: no label. `_draw_uranium_load`: a yellow drum on a carrier.
  `_landmark_emitters` (world px, cached) and `_landmark_ambient`: steam over the cooling tower and
  the reactor, green radiation motes over units in the zone and over visible crates.
- **Effects**: `_GLOW_COLORS["rad"]`, `emit_steam` (white "steam" puffs), `rad_motes`,
  `uranium_flash`; `handle`: `hospital_heal` -> heal pulses, `loot_cache` -> money sparkle,
  `uranium_loaded` / `uranium_delivered` -> uranium flash (big on delivery), `uranium_dropped` ->
  dust + motes, `uranium_lost` -> water splash.
- **Sound** (`SYNTH_VERSION` 10): new loop `GEIGER_LOOP` ("geiger": irregular clicks over a hiss,
  seamless; not a burst loop) whose level follows the nearest explored radiation zone or visible
  crate to the camera centre (`_geiger_scan`, full inside the zone, fading out over half a screen
  beyond its edge, panned), one-shots "geiger_burst" and "uranium_charge". Events:
  `hospital_heal` -> "heal", `loot_cache` -> "cash", `radiation` -> "geiger_burst",
  `uranium_loading` -> "winch", `uranium_loaded` -> "clunk", `uranium_delivered` ->
  "uranium_charge", `uranium_dropped` -> "geiger_burst", `uranium_lost` -> "fizzle" (anyone's).

### 46.7 Input and HUD
- **Input**: cursors "take_uranium" (trefoil + green arrow) and "deliver_uranium" (trefoil +
  bolt), `URANIUM_CURSORS`; `_uranium_kind(units, target, wx, wy)` turns the "collect" / "unload"
  smart actions into them in `_command_kind` (before the dozer repair / barrel cases) and
  `_dozers_fix` yields to it (a loaded dozer right-clicking a damaged main building delivers);
  markers in `command_at`. Hover plate `_draw_landmark_label` (after the bridge plate; free,
  explored landmarks and seen crates): name, "Free - holds N infantry", the bonus, loot or
  "Looted", "Uranium: X of 3 loads left" (as last seen; "unknown" under the fog), radiation and
  no-build warnings.
- **HUD**: ability DELIVER URANIUM (`ABILITY_ORDER` after TANKER, key H - shared with DETONATE,
  which no bulldozer has; glyph "uranium"): LOADED / DELIVERING / LOADING xx % with progress,
  disabled without a delivery building. Selection info of a landmark: holder bonus, uranium left,
  loot. Energy panel: a trefoil badge by the bolt once uranium was delivered, the tooltip line
  "Uranium: +400 (2 loads)". Notifications (`_landmark_event`): own capture with what the bonus
  does, "The enemy took the ..." (+ minimap ping, only when seen), loot, "Units in radiation!",
  uranium loaded / crate picked up, "Uranium delivered: +200 energy (total +N)", dropped (+ ping),
  lost. Minimap: landmarks, rails and the radiation ring come with the cached base
  (`draw_landmarks`); `_draw_minimap_uranium` adds blinking seen crates and rings own carriers.

## 47. Water layouts, Lakes and Islands

User request: "The map generator always creates a center island, that shall not be always the
case, also add maps with greater lakes or oceans, where no bridge is or unit can shoot over it."
Decisions: two new water levels, **Lakes** (always land-connected) and **Islands** (one island
per player, ground armies cross only in transport helicopters, the AI airlifts); High water picks
a random layout per seed (the ring with the central island is one of four); the preview names the
layout. Tests: `tests/test_v35_water_layouts_map.py` (map), `tests/test_v35_water_sim.py`
(simulation), `tests/test_v35_water_ai.py` (AI), `tests/test_v35_water_ui.py` (UI, save, docs).

### 47.1 Map (`settings.py`, `mapgen.py`)
- `settings.WATER_LEVELS = ("normal", "high", "lakes", "islands")` (least to most water and
  isolation; "normal" stays first, preview keys depend on it), `WATER_NAMES`, `WATER_GEN3 =
  {"lakes", "islands"}`, `WATER_SUMMARY` (New Game status line). Generator gate in
  `GameMap.generate`: `generator < 4` and water in `WATER_GEN3` -> "normal", so generators 1 to 3
  stay byte-identical by construction.
- Derived fields, never saved (`generate` / `from_dict` rebuild them from the seed):
  `GameMap.water_layout` - "" for normal water and generator 1, "ring" for generator-2 High, else
  one of `mapgen.WATER_LAYOUTS`: high `ring` | `radial` | `lake` | `bands`; lakes `seas` | `great` |
  `inland_ring`; islands `split` | `quad` | `cross` | `sectors` | `star`. `deep` (bytearray, 1 =
  deep water never bridged, forded or dried), and on Islands `island_of` (per tile, -1 on water)
  plus `islands` (`Island`: `id`, `area`, `centre`, `starts`, `neutral`, `fields`);
  `island_at(tx, ty)` (-1: water / no islands map).
- Layout pick: its own stream `random.Random(f"wasteland-water3:{seed}:{n}:{np}")`, so the main
  and river streams are untouched and the ring layout equals the earlier generator-4 High map (before layouts).
  High "bands" only for 3-4 players or 1-2 players on 96+ maps; Islands: 1-2 players `split`
  (+ `quad` on 96+), 4 players `quad` | `cross`, 3/5/6 players `sectors` | `star` (`star` only
  when cramped).
- Lakes: fat unions of discs (every deep tile inside a deep disc of radius >= `SEA_HALF` =
  `ISLAND_GAP / 2 + 0.3`, `ISLAND_GAP` = 20: too wide to shoot across), no bridge and no ford
  over deep water, every start joined to every other by land with every bridge down.
- Islands: channels of radius `SEA_HALF` (a gap of at least `ISLAND_GAP` tiles between any two
  islands, foreign land >= 25 tiles from every start), a neutral central island with the nuclear
  plant only for `quad` / `sectors`, neutral areas below `ISLAND_MIN_AREA` (150) drown, no rails
  or stations, oil in k-fold rotated groups so every player island has the same number of fields
  (at least 3). The nuclear plant is skipped for `mapgen.NO_PLANT_LAYOUTS` (`lake`, `great`,
  `split`, `cross`, `star`). Plateaus keep `PLATEAU_SEA_KEEP` (4) tiles from deep water.

### 47.2 Simulation (`pathfinding.py`, `bridges.py`, `world.py`, `entities.py`, `weather.py`)
- `PathFinder.tcomp_version` (terrain components may have changed), an unreachable-goal cache for
  `nearest_passable` and a bounded far-goal fallback (`far_goal_tile`): a click across an ocean
  drives the units to their nearest shore instead of doing nothing.
- `World.land_comp_of(pid)`, `land_split()` (living players on different land), `potential_comp_at(x,
  y)` (every bridge deck, standing or fallen, counts as land). `_formation` spreads the slots on
  the units' own land when the goal is on other land.
- A ground move / smart order onto other land emits ONE `cannot_move` with `reason =
  entities.NO_LAND_ROUTE_REASON` ("No land route - use a transport helicopter"); not for a fallen
  bridge, open water or aircraft. `unload_failed` carries `reason` "no_land" (no land within
  reach) or "no_room".
- On Islands a newly produced heavy helicopter comes out in `heli_mode = "transport"`.
  `World.nearest_land_drop(x, y, max_tiles)`: where an aircraft can come down (storm rules are
  unchanged: an aircraft with no land within `STORM_LAND_SEARCH_TILES` crashes).

### 47.3 AI (`ai.py`)
- `_land_split()` replaces the bridge-only gates; on Islands (`_island_mode()`) the AI trains
  lifters (transport helicopters kept out of the ordinary heavy pool), picks a safe landing zone on
  the target island and runs an airlift (assemble -> lift -> hold -> assault, with stall and
  timeout watchdogs), never orders units to unreachable staging points and never unloads over
  water (also in a storm). Lakes use a ground-distance field from the HQ for rigs, harvesters and
  the front. Nothing changes (no new rng draws) on Normal / High maps where all starts are
  land-connected. Airlift state is saved; old saves get the defaults.

### 47.4 UI (`menus.py`, `preview.py`, `hud.py`, `input.py`, `app.py`)
- **New Game**: Water is a `Dropdown` (`water_dd`, 212 px slot, label 64; its list opens over
  Weather and Seed and gets every click first), compact `WATER_TIP` (one sentence per level), the
  status line appends `WATER_SUMMARY[water]`. Lakes and Islands are offered for every map size
  and player count (the generator falls back, the UI never clamps).
- **Preview caption line 2** (`L["water_cap"]`): `preview.water_caption(water, layout)` with
  `WATER_LAYOUT_TEXT` - e.g. "High water: river ring, central island", "High water: rivers across
  the map", "High water: big central lake", "High water: diagonal river bands", "Lakes: one great
  lake and rivers", "Lakes: inland seas and rivers", "Lakes: ring of lakes and rivers" (section
  42; before: "..., no bridges"),
  "Islands: one island per player" (every text <= 264 px at 14 px). Drawn in water blue
  (`WATER_CAPTION`) from the ready map's `water_layout`; while pending / failed the level alone
  ("High water", "Lakes", "Islands") in `TEXT_DIM`; nothing for normal water.
- **In game**: a new-game hint after the usual one (`menus.WATER_HINTS`, Lakes and Islands; not on
  load); the train tooltip of a transport helicopter on Islands adds `hud.ISLANDS_TRANSPORT_LINE`
  ("Islands map: the only way to move ground units to another island - comes out in transport
  mode"); the `cannot_move` reason is shown as a warning; `unload_failed` "no_land" reads "No land
  within reach - fly closer to the shore" ("no_room": "No room to set down"); with the storm
  warning, "Sandstorm coming - N aircraft over open water: land them" (`Hud.aircraft_over_water`:
  own aircraft in the air over WATER tiles, once per warning).
- **UNLOAD AT**: with only carrying transport helicopters selected, Alt + right-click
  (`App.alt_held`) on land orders `cmd_unload(ids, x, y)` (fly there and set down; cursor
  "unload", `InputController.unload_at_kind`); open water the player has explored shows "invalid"
  and orders nothing. Documented in the UNLOAD ability tooltip.
- **CLI**: `--water {normal,high,lakes,islands}`.

### 47.5 Save and load
- No new keys: `water` and `generator` are in the map dict as before; the layout, `deep` and the
  islands are derived from the seed. `saveload._check_version` refuses a save whose map generator
  is newer than `GENERATOR_VERSION` or whose water level is not in `WATER_LEVELS` ("This save
  needs a newer version of the game"); `read_meta` / `list_saves` mark it incompatible, so a
  future build's map is never loaded onto a different one.

## 48. Rivers on Lakes, offshore oil, high and low bridges

User requests: "With lakes there shall be still rivers"; "Rivers on lakes should also have bridges
that can be destroyed and the oil fields are in the water, there is no island. This is for naval
units later"; asked whether to keep oil fields in the water as offshore fields, "Keep offshore
fields"; "Some bridge are high enough that ships can swim underneath them others block".
Naval units do not exist yet: this section prepares the map and the data for them and makes it
visible; ground play stays as it was. Only map generator 4 (the branch generator) changes;
generators 1-3 stay byte-identical (888 fingerprints checked). Tests:
`tests/test_v42_lakes_rivers_map.py` (map), `tests/test_v42_offshore_oil.py` (map, simulation,
AI, terrain, minimap) and `tests/test_v42_bridge_height.py` (map, simulation, models, sprites,
view, minimap, hover plates).

### 48.1 Rivers on Lakes (`mapgen.py`)
- The great lakes stay as in section 47: deep, never bridged, too wide to shoot across. `deepw`
  is a copy of them; `keep_water` also holds the rivers.
- `add_lake_rivers` (end of `add_lakes`, own stream `wasteland-lake-rivers:`) adds narrow rivers
  like High water's: "great" and "inland_ring" get symmetric rivers from the lake to the map edge,
  midway between neighbouring players (1-2 players: towards the empty corners); "seas" gets High
  water's `_bands` (a river across the land in front of each start, through the seas), retried
  straight when no reach is long enough for a bridge.
- `_lake_river_gaps` cuts a dry gap of about 5-6 tiles (`LAKE_GAP_LEN`, at `LAKE_GAP_FRACS`) into
  every copy at the same point until the starts are joined by land: a river on Lakes never
  completes a land cut between starts. `_connect_regions` checks this with all bridges down.
- `place_lake_river_bridges` builds "river" bridge groups (normal destroyable, rebuildable
  bridges) on reaches at least `LAKE_BRIDGE_DEEP_KEEP` (2) tiles from deep water; no deck touches
  a great lake. Neutral areas may sit behind bridges.
- Texts: `settings.WATER_SUMMARY["lakes"]` "great lakes and rivers"; captions "Lakes: one great
  lake and rivers", "Lakes: inland seas and rivers", "Lakes: ring of lakes and rivers";
  `menus.WATER_TIP`, `menus.WATER_HINTS["lakes"]` (armies march "round the shores and over the
  river bridges"), the `--water` help and the README say so.

### 48.2 Offshore oil fields
- **Data**: `OilField.offshore` (bool). `to_dict` writes `"offshore": true` only when true,
  `from_dict` defaults to False (old saves unchanged). The tiles stay WATER in `GameMap.tiles`
  (ground pathing, building and passability unchanged; impassable for ground units).
  `GameMap.offshore_at(tx, ty)`, `GameMap.land_fields()`; `index_fields` fills `_field_of` (land
  only: `field_at` never returns an offshore field) and `_offshore_of`. Offshore fields come
  after every land field in `oil_fields` (the first `2 * players` are still the home fields).
- **Placement** (`place_offshore`, own stream `wasteland-offshore:`, on the final terrain):
  every tile within `OFFSHORE_SHORE` (3) of the 2x2 is WATER (no islet, no shore, no deck); in
  groups (pairs for 1-2 players, quarter turns for 4, rotations for 3/5/6), `OFFSHORE_KEEP` (10)
  tiles from each other and from land fields. High, Lakes and Islands maps get a few; Normal maps
  practically none. They never count toward per-player fairness (Islands keep >= 3 equal LAND
  fields per player; `Island.fields` lists land fields only).
- **Offshore basins** (High water, generator 4 only; `_offshore_basins`, no draws): rivers are
  3-3.8 tiles wide, too narrow for the 8x8 of open water, so `add_rivers_v3` digs an open basin
  (`OFFSHORE_BASIN_R` = 5.5, a disc on a whole tile corner plus two small lobes along the course)
  on every river course of every layout (the ring one too: its network is otherwise generator
  3's), at the same profile point of every copy, its centre turned exactly as `place_offshore`
  turns a field. The point is the first from the course head whose basin keeps clear of the
  starts (no nearer than the river banks), of the ring island / the plant's hub, of the map edge
  and `OFFSHORE_BASIN_BRIDGE_KEEP` (+ its radius) of the crossings planned along the courses; a
  crossing over the ring channel moves round the ring by itself. No deck (`span_at`) or link
  bridge (`_carve_v2`) is laid over a basin's 8x8 box (`_basin_core`). `place_offshore` tries the
  basin centres (`offshore_basins`) first, keeping only `OFFSHORE_BASIN_LAND_KEEP` (7) from land
  fields there, then its random spots as before. Medium and larger High maps of every layout get
  offshore fields; small maps with 3, 5 or 6 players are too crowded for a basin and may have
  none.
- **Land fields never on islets** (generator 4): `try_field` / `force_field` reject a 2x2 with
  water, on a dry area under `OIL_ISLET_AREA` (100) tiles or with fewer than `OIL_RING_LAND` (2)
  dry tiles around it. Every land field is reachable by land from a start (Islands: from that
  island's start).
- **Simulation, AI** (`world.py`, `entities.py`, `ai.py`): every system that uses oil fields
  skips offshore fields. Rig placement is refused with `world.OFFSHORE_OIL_REASON` ("Offshore oil
  - needs a Sea Oil Rig"; a land rig only - the Sea Oil Rig of section 49 stands there); AI rig / expansion planning, harvesters, tankers and direct scooping
  iterate `land_fields()`; barrels never land on them; `World.oil_field_note` returns
  `OFFSHORE_FIELD_NOTE`; `field_info` carries `"offshore"`.
- **Render** (`terrain.py`): `TerrainRenderer._offshore` lists them; `_draw_offshore` (chunk
  step 5a, after the water) paints a wide, ragged rainbow sheen (`tex["irid"]`), the dark crude
  slick over the 2x2 (`tex["crude"]`, the land pools' textures) with a sheen rim, and a rusty
  marker buoy (`offshore_buoy(f)`: off the slick's north-east corner; `BUOY_RUST`, `BUOY_BAND`,
  `BUOY_LAMP`) with a ripple ring. Baked into the cached chunks (the field never changes).
- **Minimap and preview**: a dark oil square with a rusty rim (`preview.draw_offshore_field`,
  `OFFSHORE_OIL`, `OFFSHORE_RIM`) instead of the round dot with a light rim of a land field.
- **Hover plate** (`input.py`): `_draw_field_label` falls back to `GameMap.offshore_at` (also
  under the oil rig placement ghost) and shows `OFFSHORE_FIELD_TEXT` "Offshore oil field - needs
  a Sea Oil Rig (Main Dock + Oil Tanker)" and the reserve (section 49).

### 48.3 High and low bridges
- **Data**: `Bridge.high` (True: ships pass underneath; False: the standing deck blocks them) and
  `Bridge.group` (symmetry group, -1 none). Derived, never saved (bridges regenerate from the
  seed; the map dict has no new keys); `Bridge.to_dict` / `from_dict` carry them for tools, a
  missing `high` derives from kind and span.
- **Rule** (`mapgen.bridge_default_high(kind, span)`, every generator, never random): highway
  bridges high, link bridges low, river spans of `HIGH_BRIDGE_SPAN` (4) or more high, shorter
  low. `_Generator._bridge_heights` (draws nothing from the map streams): a symmetry group takes
  the height of its shortest copy; generator 4 only, river groups of span 3 are high half the time
  (stream `wasteland-bridge-height:`). Generator 2/3 maps use the plain rule.
- **Navigation API** for the naval units: `GameMap.ship_blocked(tx, ty)` / `World.ship_blocked`:
  True for land, off the map and a standing LOW deck; False for water, a HIGH deck and a destroyed
  deck (its tiles are WATER again). Destroying a low bridge opens the waterway, rebuilding closes
  it (also across save / load: the deck follows `_set_deck`). No naval movement code yet.
  `World.bridge_high(bid)`, `World.bridge_height_note(bid)` (`bridges.HIGH_BRIDGE_NOTE`,
  `LOW_BRIDGE_NOTE`).
- **Model** (`models.bridge_model(n, width, state, seed, horizontal, high=False)`): a standing
  HIGH deck (intact / damaged, `bridge_high_look`) rides over a far water line
  (`BRIDGE_WATER_Z_HIGH` = -34 against the low -7): a deep steel box girder, paired tall concrete
  columns on cap beams that stick out past both deck edges (seen beside N-S decks too), steel
  arches between the supports under each side (water shows through: the clearance), and a
  rust-red through-arch over each curb with hangers and wind bracing across the deck near the
  crown (reads in both orientations; a damaged deck loses the arch pieces over its broken
  stretch). Under-deck parts are layer -1 (foam -2), the over-deck arch layer 1, so the painter
  never sorts them through the deck. The shore walls drop to the far water only on the water
  side and no wider than the deck. A LOW deck sits just above the water on squat rusty pontoon
  floats (no tall piers). The fallen and rebuild looks are the same for both heights
  (`bridge_water_z(high, state)` is the low line there), so the destroyed look is unchanged.
- **Sprites** (`sprites.SpriteBank.bridge` / `bridge_shadow` / `warm_bridges`, `high` last
  argument, in the cache key): the shadow is cast onto the water line of the look, so a high
  deck's shadow falls about 20 px further to the south-east on the water. `view._draw_bridges`
  and the collapse sinker (`effects`) pass `Bridge.high`. `_draw_bridges` culls coarsely with
  `view.BRIDGE_CULL_PAD` round the box (a high shadow reaches ~75 px past it), then by the
  sprites' own rects. The sinking piece of a N-S deck ends `effects.BRIDGE_SINK_DROP` (6) px past
  the last water tile for both heights (the high sprite only differs over the water): the south
  abutment and its shore wall stay put.
- **Minimap**: a high deck is drawn a little brighter (`Sidebar.MM_BRIDGE_HIGH` =
  `preview.BRIDGE_DECK_HIGH`), as on the preview.
- **Hover plate** (`input._draw_bridge_label`, `_bridge_height_text`): a line under the head,
  `BRIDGE_HIGH_TEXT` "High bridge - ships pass under" or `BRIDGE_LOW_TEXT` "Low bridge - blocks
  ships"; a fallen low bridge says `BRIDGE_LOW_DOWN_TEXT` "Low bridge - fallen, ships can pass".

## 49. Harbor, ships, naval refinery, oil tanker and sea oil rig

User request: a Harbor (shore, cannon, ship repair, detector, 3500), a refinery that may stand
partly in the water (naval variant 2500, dock, one free oil tanker), the Oil Tanker (1500 oil
transport; mixed: 600 oil and a crane), the Sea Oil Rig (1200, 50 oil/s) and ships that are
slower than vehicles. This builds on section 48: the offshore oil fields (`OilField.offshore`),
`GameMap.offshore_at` / `ship_blocked` and the high and low bridges. `GameMap.sea_fields`,
`all_fields` and `field_by_id(fid)` are small helpers over `oil_fields`.

**Water path finding.** `World.npf` is a second `PathFinder` whose static terrain is
`not map.ship_blocked(x, y)` (water, and the deck of a HIGH bridge is passable; land and a low
bridge's standing deck are not); `_set_deck` keeps it in step when a bridge falls or is rebuilt.
Buildings standing in the water block it like they block `pf`. Units with `defn.naval` are
routed by `_ship_path` (goal snapped to the nearest water), ignore terrain speed and are kept
apart by `_separate_ships`; formations group by domain (ground / naval / air).

**Buildings.** `BuildingDef.water_mode`: `"shore"` (harbor: water and land tiles plus a free
water ring tile), `"partial"` (refinery: land plus an optional water part; `naval_cost` when it
stands in the water) and `"sea"` (sea oil rig: all four tiles on one offshore field, which is the
only way to use it; a land rig is still refused there). AI players are refused every water tile
except for `"sea"` roles and the `"shore"` harbor (section 53: the AI sails landing craft), and
for a `"partial"` refinery that it asks to put into the water (`wet=True`, section 61). `Building.in_water` is set by `spawn_building`
and saved. `water_free_unit` (once refinery: `oil_tanker`) is spawned on the water by
`complete_building` when `in_water`; since section 69 no building sets it. `ship_repair` (harbor) heals own ships within 7 tiles for
`repair_cost` of their price while powered.

**Oil tanker.** `UnitDef.naval`, `cargo_capacity` 1500, `mixed_capacity` 600, `crane`.
`tank_mode` ("transport" / "mixed", `cmd_tank_mode`, refused while more oil is on board than
fits) decides `tank_capacity` and `Unit.builds` (a crane tanker builds naval buildings from the
water, `ship_build_spot`). `order == "tank"` runs `_update_tank` (`to_rig` -> `loading` ->
`to_ref` -> `unloading`, at 3x the harvester rates, waits while the oil storage is full);
`ship_berth` picks a water tile next to the target in the ship's own water body, and
`cmd_tank_haul` / `cmd_tank_unload` refuse with a notice when there is none ("No sea route"). A
refinery or harbor can split a water body: only reachable berths count. An AI may give its
tankers fixed water routes for the two haul legs (`Unit.tank_routes`, section 63); player
tankers never have them and sail exactly as described here. The bulldozer's build
menu has the harbor as its 17th entry (no positional hotkey); a mixed tanker's menu holds only
the sea oil rig (`data.construction_menu(faction, naval=True)`).

**AI:** section 61 (the AI builds a naval refinery and sea oil rigs and runs tankers); on
Islands maps the AI uses harbors and landing craft for sealifts (section 54), and warships where
a navy is useful (section 60). Tests: `tests/test_v45_naval.py`.

## 50. Longbow range and designated damage, cheap range rings

**Longbow Rocket Tank** (Coalition `rocket_truck`): both rockets reach 9.6 tiles (+20 %:
`tank_rocket` mobile, `tank_rocket_aa` fortified, which with `range_mult` 1.5 reached 14.4
tiles; 10 and 15 since section 110). Against a sniper-designated target the rocket does `data.LONGBOW_DESIGNATED_DAMAGE`
(1.25) - the Hawk's tank-destroyer rockets keep `TD_DESIGNATED_DAMAGE` (1.2); the designated
range bonus (`TD_DESIGNATED_RANGE`, 1.5) is shared. `mark_range_mult` went from 1.8 to 1.5 so
that the sniper-mark reach stays at 14.4 tiles.

**Range rings** (`input._dashed_circle`): the translucent layer covers only the visible part of
the ring (its box clipped to the screen) and off-screen dashes are skipped; opaque rings draw
straight onto the screen. The mark preview's rings - the artillery's outer ring and its larger
high-ground rings (section 45) - used to allocate and blend a layer the size of the whole ring
every frame (25 ms for one ring 1800 px wide, about 1 ms now). Tests:
`tests/test_v50_longbow_mark_fps.py`.

## 51. Ship sounds

User request: ships had no sounds of their own (the oil tanker borrowed the bulldozer's engine).
Tests: `tests/test_v51_ship_sounds.py`.

- **Sound** (`SYNTH_VERSION` 14): new burst loop `SHIP_LOOP` ("loop_ship": a slow marine diesel
  under bow-wave wash and screw churn, swelling once per loop), heard like the vehicle engines for
  `ROTOR_BURST` s when a ship is sent to a new position. `_loop_of(defn, role)` gives every unit
  with `naval=True` this loop (any faction, future ships included).
- `ship_horn` (two detuned reedy low tones a fifth apart, shore echo) answers a move order instead
  of an engine rev; in a mixed group the ship wins (`_REV_RANK`).
- `splash` (plop, falling spray, droplets): `World.open_water_at(x, y)` (read-only: open WATER,
  not a bridge deck) sets `water=True` on ground-level `impact` events and bomb impacts. In water
  bullets and shells only splash (no ricochet / blast); rockets, HE and bombs splash and keep their
  blast (`_SPLASH_LEVEL`).
- `ship_sink` (hull groan and tearing metal, inrushing water, rising bubbles), scheduled 0.25 s
  after the explosion when a ship is destroyed (`_unit_naval(role)`).
- No simulation change: the new event field is ignored by everything but the sound layer.

## 52. Transport boat

User request: a transport boat for both sides that carries 5 vehicles or 20 troopers, has an AA
gun and costs 1200. Builds on section 49 (harbor, ships, `World.npf`, `_ship_path`) and on the
troop transports of sections 13 and 15 (`passengers`, `load_ids`, `carry_state`, `cmd_load` /
`cmd_board` / `board`, `_update_board`). Tests: `tests/test_v52_landing_craft.py`.

**Data.** Role `landing_craft` ("Landing Craft" / "Scrap Ferry"), built at the harbor
(`harbor.produces` = `("oil_tanker", "landing_craft")`), cost 1200 for both factions
(`_FLAT_COST_UNITS`), medium armour, hp 1000 (Raiders 850), speed 42 (slower than harvester and
bulldozer), radius 18, `naval=True`, `troop_capacity=20`, new `UnitDef.vehicle_capacity=5`.
`UnitDef.boat_transport` = naval and `troop_capacity > 0`; such a boat is also
`ground_transport` (it does not fly), so the jeep paths (HUD passengers block, UNLOAD button,
passengers riding along, right-click LOAD / BOARD, `_loader`) apply; the differences are
branched on `boat_transport`. Weapon `boat_flak` ("Deck Flak", 20 dmg, 8 tiles, flak,
`targets_ground=False`): air targets only; sound "flak".

**Slots.** `data.BOAT_VEHICLE_SLOTS = 4`: a vehicle takes 4 of the 20 slots, an infantry unit 1,
at most `vehicle_capacity` vehicles - so 5 vehicles OR 20 troopers OR a mix (3 vehicles + 8
troopers). `Unit.slot_of(e)`, `cargo_slots`, `cargo_vehicles`, `vehicle_room`; `cargo_room` is
now "free slots" (unchanged for every other carrier: all their passengers take 1).
Eligible (`World.boat_can_load`): own ground units only - infantry, and vehicles with
`defn.carryable` (category "vehicle": tanks, artillery, harvesters, bulldozers, jeeps, IFVs)
that are not ships, not flying, not fortified / switching modes (`immobile`) and not carrying
a slung vehicle. Vehicles keep their own passengers (an IFV with riders stays loaded; the
riders do not take boat slots). Everything on board is in `boat.passengers` (vehicles too);
`World._all_entities` / `_inner_entities` walk nested cargo, `carrier_of` finds a rider of a
vehicle on a boat (its vehicle), and the passengers follow the boat (riders of a carried
vehicle too). Saves nest as before (`Unit.to_dict`); `saveload._check_passengers` accepts
vehicles only inside a boat, recursively.

**Loading at a shore.** `World.boat_berth(boat, x, y, max_tiles, ground_from=None)` ->
`(berth, shore)`: the passable land tile (no building, not a bridge deck; in the ground
component of the first of `ground_from` when given) nearest (x, y) within `max_tiles` that has
an open-water neighbour (8 neighbours, not a bridge) in the boat's own water body; the berth is
that water tile (diagonal +0.2 tiles, a berth another ship sits on +4 tiles). `cmd_board(ids,
boat)` (right-click on the own boat with ground units; `_smart_plan` gives them `"board"`,
smart action "pickup") and `cmd_load([boat], ids)` (boat selected + right-click / LOAD on own
units) go through `_boat_take` (nearest first, slot rule, a pickup in progress counts its
pending units) and `_order_load`, which looks for a berth near the units' centre
(`BOAT_PICKUP_SEARCH` = 30 tiles); none -> `cannot_move` "No shore the boat can reach".
The boat gets order `"pickup"`, `land_pos` = berth, new `Unit.shore_pos` = the land point
(saved), `carry_state` `"to_unit"` (sailing, `_sail_to_berth`, at most `MAX_BERTH_TRIES` path
attempts) -> `"loading"` (waiting, shooting, `BOARD_PATIENCE` as for the jeep). Infantry and
vehicles get order `"board"` (`_update_board_boat`): they go to `shore_pos`, wait there until
the boat has arrived and get in within `BOAT_BOARD_REACH` (1.5) tiles of its edge
(`World.board`, event `pickup` with `boat`, `vehicle`, `infantry`).

**Unloading.** UNLOAD button / U (`cmd_unload_here`; the HUD button calls it for boats): only
where the boat touches a shore (`World.boat_shore`: a land tile centre within
`BOAT_SHORE_REACH` = 1.8 tiles), else `unload_failed` "Move the boat to a shore". Alt +
right-click on land (`InputController.unload_at_units` now includes loaded boats) /
`cmd_unload(ids, x, y)`: berth nearest (x, y) within `BOAT_UNLOAD_SEARCH` = 8 tiles (none:
`unload_failed` "No shore the boat can reach there"), order `"unload"` (`"to_drop"` ->
`"unloading"`), then `World.boat_unload(boat, shore)` puts vehicles first, then infantry on
free land spots around the shore point (`drop_spot`, 4 tiles, no decks; vehicles need room of
their own). Who does not fit stays on board (`unload_failed` "no_room" after
`UNLOAD_PATIENCE`). Event `unload` with `boat`, `count`, `vehicles`. The HUD shows reasons
other than "no_land" / "no_room" verbatim.

**Destruction.** A sinking boat kills everyone on board (no bail-out; vehicles and their riders
too, `kill(..., blast=False)`: no harvester blast), each counted as a lost / killed unit.

**Front end.** Model `models._landing_craft` (flat well deck, raised bow ramp, stern wheelhouse,
twin flak turret on its roof, team bands; extras `load1`..`load3`, picked by the view from the
slots taken). HUD: "CARGO n veh + m inf / s/20 slots" with a bar, loading / not-at-a-shore
lines, UNLOAD tooltip; right-click preview "BOARD" / "LOAD". Sound: the ship loop and horn of
section 51; boarding / unloading over the ramp is a clunk (heavier for vehicles).

**AI.** None: the AI never builds harbors in the water and `landing_craft` is not in
`ARMY_ROLES`; its jeep ferrying (`_pack_carriers`, `_hold_lz`) skips naval carriers.

## 53. Corvette, U-Boat and sea mines

Two more ships for the Harbor (`produces`), both `naval=True` (own path finder, section 45):
the Coalition's **Corvette** (`corvette`, 900 oil, medium armour, shell cannon `corvette_cannon`,
`indirect`, unguided like the Artillery's) and the Raiders' **U-Boat** (`u_boat`, 1100 oil x0.9, `submarine=True`,
weapon `torpedo`). Both are slower than any vehicle.

- **Torpedo**: `WeaponDef.naval_only` - `Entity._wet(target)` is true for a ship or a building
  with `in_water`; `weapon_hits`, `can_attack` and `range_vs` skip the weapon otherwise. Its
  projectile kind is `torpedo` (homing, drawn as a dark body with a bubble wake); warhead
  `torpedo` in `DAMAGE_TABLE`.
- **U-Boat state** (`Unit.sub_state`): `sub` (submerged) -> first shot (`World.fire` hook) ->
  `surfacing` (`SUB_SURFACE_TIME` 2 s, no fire) -> `surf` (fires, visible) -> `diving` (2 s,
  no fire) -> `sub`. `update_weapons` refuses fire in `surfacing` / `diving`. `hidden` is true in
  `sub` and `surfacing`; hidden units are never targeted (the existing stealth rule), but the
  U-Boat has no `StealthDef`, so detectors never reveal it. `World.cmd_dive` (DIVE / SURFACE
  button, `'`) toggles; a manual dive sets `hold_fire` so it stays down. On the surface with no
  target for `SUB_AUTO_DIVE` (7 s) it dives by itself.
- **Detection**: `World._scanner_sees` - an enemy recon scanner box within its sight radius makes
  a submerged U-Boat visible (`is_visible_to`). Ships cannot shoot at what they cannot see.
- **Sea mines**: `World.mines` (`id, owner, x, y, t0, ship, rev{pid: until}`, saved with the
  world, old saves: none). The Sea Mines upgrade (Science Center, 1200 oil, Coalition only)
  unlocks the `mine` ability: `cmd_lay_mine` lays one mine where the Corvette floats (3 per
  ship, `MINE_COOLDOWN` 3 s between two). `_update_mines`: after `MINE_ARM_TIME` an enemy
  ship (`naval`, a different owner) within `MINE_TRIGGER` (2 tiles from its hull, section 91) sets it off; every
  ship in `MINE_BLAST` (3 tiles, any owner) takes up to `MINE_DAMAGE` (325). A submerged
  U-Boat triggers and is hurt by mines too - the only thing that can harm it besides its
  own kind of detection. `mine_visible_to`: own mines are drawn; enemy mines only while
  `cmd_detect` (main building / Harbor detector) lists them in `rev` (for the detector's
  duration).
- **HUD**: `mine` (LAY MINE, `;`, shows laid/total and the reload) and `dive` (DIVE /
  SURFACE, `'`, shows the state). Models `_corvette` (turret) and `_u_boat`; mines are drawn
  by `View._draw_mines`.
- **Sea oil rig fix**: `spawn_building` looked only at land fields (`field_at`), so a sea oil
  rig got `field_id = None` and never pumped. It now falls back to `offshore_at`; saves
  with such a rig are repaired on load.
- **Corvette cannon**: `UnitDef.shells` (Artillery and Corvette) replaces the old
  `role == "cannon_truck"` checks - the SHELL button / `cmd_set_shell`, long-shell range and
  no-blast shells, and the blast shells all work on both. The 150mm Cannon and Advanced
  Artillery Shells upgrades list the `corvette` role. Its `FortifyDef(mark_when="mobile",
  mark_range_mult=2.5, min_range=3)` lets it bombard sniper marks while sailing (rings 4 -
  18.8 tiles); it has no FORTIFY ability.
- AI: section 58 (Coalition AIs build corvettes, Raiders AIs U-Boats).

**AI.** On Islands maps the AI builds a harbor and sails its waves over (section 54); elsewhere
it builds one only when a navy is useful (section 60) or for sea oil (section 61). `landing_craft` is not in `ARMY_ROLES`, and its jeep ferrying
(`_pack_carriers`, `_hold_lz`) skips naval carriers.

## 54. AI boats

User request: "Let Ai use boats". On Islands maps (`AIController._island_mode()`: a living enemy
on land that no bridge joins) the AI used to airlift its attack waves with transport helicopters
(section 47.3). It now also builds a harbor, trains landing craft (section 52) and **sails** its
waves over where a sea route exists; helicopters stay for places boats cannot reach and for the
time before the harbor stands. Land-connected maps (Normal / High / Lakes) are untouched: no new
random draw, no harbor, no boat (a 200 s duel hashed byte-identical before and after on all three).
Tests: `tests/test_v54_ai_boats.py` (including one whole headless Islands game).

### 53.1 Rules (`world.py`)
- `placement_problem`: an AI player may now place `water_mode == "shore"` buildings (the harbor)
  besides `"sea"` ones; every other water tile (refinery, towers, ...) is still refused for it
  (section 61: except a refinery it places in the water on purpose, `wet=True`).
  The harbor's other checks (free water ring tile, builder reaches the ring) apply as for a human.
- `_no_land_route_notice` skips ships (a boat sailing to a berth next to land no longer emits
  "No land route - use a transport helicopter").

### 53.2 Harbor and boats (`ai.py`)
- **Harbor** (`_next_build`): island mode, a vehicle factory, `harbor_after` reached (easy 840 s,
  normal 480 s, hard 360 s) and `_sea_route()` (open water reaches a shore of an enemy land) -> a
  `("harbor", ...)` want: optional (spare oil, army ready) at first, essential (saved for) from
  `harbor_after + 120 s` with two rigs. Counted by `_role_counts`, so it is built once and rebuilt
  only when gone. Power is added as for any building.
- **Site** (`_harbor_spot`, called by `_find_spot("harbor")`, no rng): every 3x3 within
  `HARBOR_SITE_TILES` (34) of the main building that holds land and water, avoids the reserved
  lanes, has a ring water tile in a water body (`World.npf` component) listed by `_sea_reach()` and
  at least 3 land ring tiles of the home land; scored by the distance to the enemy shore of that
  water body nearest the enemy base + 0.5 x the distance to the main building; the first 40
  by score are checked with `World.can_place`. `_sea_reach()` = `{water body: land tiles of the
  enemy land next to it}`, cached on the npf component list identity and `pf.tcomp_version`
  (deterministic: derived from the world only, never saved).
- **Boats**: `profile["boats"]` (easy 1, normal 2, hard 3) landing craft are kept (`_train_boats`,
  before the heavy helicopters in `_think_production`): the first is saved for (the army waits for
  the oil), further ones come from spare oil (+ 500); a lost one is replaced after `heavy_gap`
  (`boat_next_t`). The harbor gets no land rally point. `self.boats` (saved) is adopted from the
  world each think (`_sync_boats`); a loss is counted (`boat_losses`) and remembered in `lift_lost`
  while a sealift runs. The island army cap grows by `ISLAND_ARMY_PER_BOAT` (6) per boat.
- **Not army**: `_classify_units` leaves ships out of `combat`, so boats are never fighters, wave
  members, escorts, defenders or repaired / retreated like the army (the harbor repairs them within
  `HARBOR_REACH`); `_home_engineers` skips ships. `_park_boats` (every military think) sends idle
  empty boats (and damaged ones) back to a harbor berth (`World.ship_berth`, within
  `SEA_PARK_TILES` = 6 of it), and puts the cargo of a boat that has no sealift to serve ashore
  at the pier.

### 53.3 The sealift (`ai.py`)
The sealift is the **same job** as the airlift: `self.airlift` with `"sea": True` plus `"bz"`
(landing berth), `"pb"` (pier berth), `"tries"`; `lz` is the landing shore (land) and `pz` the
pier (land). Everything that resets, recalls, ends or saves the airlift (`_manage_wave`, `_defend`
recall, `_end_wave`, `_finish_airlift`, `_load_airlift`) works for it unchanged; `_drive_airlift`
hands a sea job to `_drive_sealift`, and `_airlift_assault`, `_hold_lz`, `_finish_airlift`,
`_cargo_claims`, `_airborne_ids` (units on boats stay in the wave), the beachhead and the
assault / hold / stall rules are shared. States are the airlift's (`assemble`, `lift`, `hold`,
`assault`; `lift_assault_share`, `lift_hold_s`, `LIFT_*` timers, `lift_reinforce`).
- **Start** (`_start_lift` = `_start_sealift` or else `_start_airlift`, in `_launch_island` and
  `_drive_wave_body`): `airlift_after` reached, a harbor, a ready boat (`_ready_boats`: empty,
  not on a pickup / unload, at least `SEA_REPAIR_HP` of its hp), a **pier** (`_pier`:
  `World.boat_berth` around the harbor, on the home land) and a **landing shore**
  (`_sea_landing_zone`): every land tile of the target's land within `SEA_LZ_TILES` (46) of the
  target that is explored, no bridge deck, not burning / irradiated, has `SEA_SHORE_ROOM` free
  land tiles around and open water of the boat's own water body next to it (the berth search of
  the player's UNLOAD AT confirms the best six: `World.boat_berth(boat, x, y, BOAT_UNLOAD_SEARCH)`).
  Score as for the airlift's landing zone (known defence x 50, sail distance x 0.3, walk to the
  target x 0.5, lost-corridor penalty, hard: flanks / rear; easy: the nearest undefended one).
  No route / no berth / no explored shore -> `sea_fail_t` (retry after 10 s; fog: a recon is asked
  for) and the helicopters take over, without them the wave is called off as before.
- **Load**: units gather at the pier (`LIFT_PZ_TILES`), `assemble` ends at 60 % there or after
  `LIFT_ASSEMBLE_S`; `_assign_boats` gives every ready boat a batch (`_boat_batch`: vehicles by
  `LIFT_ORDER`, at most 3 while infantry waits, then infantry with medics / engineers last, then the
  vehicles that still fit - the slot rule) of units within `SEA_LOAD_TILES` of the pier with
  `cmd_load`; the boat sails to the shore by them, they board, it leaves after `BOARD_PATIENCE`
  at the latest (so never waits for ever). The rest is fetched by the next trip.
- **Sail and unload**: a loaded boat that is not in a pickup gets `cmd_unload(boat, lz)`;
  a boat that comes back with its cargo counts a try, `SEA_UNLOAD_TRIES` (3) end the sealift
  (`sea_stalls`, `sea_fail_t`, `_finish_airlift(stalled=True)`: wave failed, back-off, the loaded
  boats unload at the pier). If an armed enemy stands at the shore before anyone landed the shore
  is chosen again (as the airlift's landing zone).
- **Sandstorm**: no rule. `weather.py` / the storm code touch aircraft (forced landing, grounded
  orders), ranges and production, never ships, so a crossing runs on in a storm.
- **Lost boat**: the cargo goes down with it (section 52); `_sync_boats` counts it
  (`boat_losses`), `boat_next_t` delays the replacement and the corridor goes to `lift_lost`. The
  sealift goes on with the other boats; with none left and nobody landed it ends as stalled
  (`_wave_failed`, `next_attack_t` back-off), landed survivors hold the shore as a beachhead.
- **Watchdogs**: `LIFT_STALL_S` without progress (a boat loading or sailing with cargo, units
  landing) and `LIFT_TIMEOUT` as for the airlift. Beachhead survivors are never evacuated by boat
  (`lift_evacuate` / `beach_evac` stay a helicopter job; they are not set after a sealift).
- Left as they are for sealifts: the escort / SEAD / commando options (`lift_escort`, `lift_sead`,
  `lift_commando`) act only on the airlift's flights; IFV packing (`lift_pack_ifv`) is not needed
  (an IFV is just a vehicle on the boat and keeps its riders).

### 53.4 Save and load
New saved keys: `boats`, `boat_next_t`, `sea_fail_t`; counters `sealifts`, `sea_trips`,
`sea_stalls`, `boat_losses`, `harbors` (harbors ordered); the airlift job carries `sea`, `bz`,
`pb`, `tries`. Old saves and malformed values load the defaults (no boats, no sealift; a sea job
with a missing key is dropped). A game saved while a boat sails with its load continues
identically (tested on the arena and in the whole-game test).

### 53.5 Profile numbers
| | easy | normal | hard |
|---|---|---|---|
| `boats` | 1 | 2 | 3 |
| `harbor_after` | 840 s | 480 s | 360 s |
| `transports` (helicopters, unchanged) | 1 | 2 | 3 |

### 53.6 Not done on purpose
No evacuation by boat, no second pier; one harbor per AI (shared with the sea oil of
section 61).
(Warships and their escort of a crossing came with section 58.)

## 55. Map generator 5: fewer landmarks, sensible bridges and railways

User feedback: "The amount of other buildings is too high, like military bases, hospitals,
airports", "bridges sometimes are set into just a small piece of water", "Railways also placed
without sense". `mapgen.GENERATOR_VERSION` 4 -> 5; new games use generator 5. Generators 1-4 are
byte-identical (every change below is behind `generator >= 5`; `tests/test_v55_map_gen5.py` pins
generator 4 maps including their landmarks, rails and bridges). Everything that branched on
`generator >= 4` (plateaus, landmarks, water layouts, offshore oil, AI, saves) holds for 5 too;
`saveload._check_generator` accepts 5. Tests that check generator 4 specifics (bridge heights,
"Lakes" river bridges, landmark kinds on a medium map) pin `generator=4`.

### 55.1 Fewer landmarks (`_Generator._place_lm_groups_v5`)
- `LANDMARK_GROUPS_V5` = {64: 0, 96: 1, 128: 2, 160: 3, 196: 3} symmetric groups besides the
  plant and the stations, **one per kind** in `LANDMARK_ORDER_V5` (military, hospital, airport);
  airports only from `AIRPORT_MIN_SIZE_V5` (160).
- `LANDMARK_BUDGET_V5` = {64: 3, 96: 6, 128: 8, 160: 10, 196: 12} compounds (stations count, the
  plant not); the first group of a medium or bigger map is always tried, so the feature stays
  visible on 4-6 player maps. The plant (one, centre) and the symmetric-group fairness rule are
  unchanged. A 2-player map: small 2 stations; medium + 1 military; large + hospital; huge /
  giant + airport (generator 4: up to 24 compounds on a giant map).

### 55.2 Bridges only where they make sense (`_Generator.drop_pointless_bridges`)
Runs after the landmarks (the terrain is final bar ruins), over every bridge (river, highway,
lake-river and the connectivity pass's link bridges) in id order. With its deck taken off, a
bridge **stays** if there is no ground path between its two ends (a connectivity guarantee may
rest on it), or the path is at least `BRIDGE_DETOUR_MULT * span + BRIDGE_DETOUR_SLACK` (3 x span
+ 10) tiles **and** its water body (4-connected water + decks) has `BRIDGE_MIN_WATER` (40) tiles
or more. Otherwise it is taken off (the deck becomes water again; the water stays). A symmetry
group goes only as a whole (every copy pointless with all copies gone). Taking one off only
lengthens the others' detours, so the kept ones stay justified; `prune_bridges` runs again
(an islet that lost one of two bridges). Sweep (seeds 1-6, small..giant, 2-6 players): normal
water 21 of 34 bridges dropped (mostly highway bridges over ponds), high 35 of 665, lakes 65 of
574 (river bridges next to a dry ford); every high-water map keeps river bridges.

### 55.3 Railways (`_Generator.place_rails_v5`)
Stations are chosen as before (`place_stations`). Instead of cutting the planned spokes into
pieces at water / oil / plateaus and dropping short runs, each line is **routed**:
- `_rail_route`: A* over (tile, heading) with 8 headings. Straight steps cost 1, diagonal steps
  `RAIL_DIAG_COST` (laid as a two-tile staircase, x first, so a 45 degree stretch is an even
  staircase that `terrain._rail_line` smooths into a straight line), a 45 degree turn
  `RAIL_TURN_COST`, a 90 degree turn `RAIL_SHARP_COST` (tight spots only); mountains
  (`RAIL_MOUNTAIN_COST`, become rock cuttings) and ruins (`RAIL_RUIN_COST`, rubble) cost extra.
  The track rules are unchanged (`_rail_tile_ok`: no water, bridge, oil + ring, plateau, start
  area `RAIL_START_KEEP`; landmark keep-outs only where the route allows it). A cheap 4-connected
  flood checks the goal is reachable first; `RAIL_SEARCH_MAX` bounds a search.
- With stations, one line per station: **plant** (`_plant_exit`: two tiles from the plant's fence
  ring out through its keep-out band, on the side facing the station) -> the station's track row
  (two tiles beyond the rect at each end, `_station_row`) -> **map edge** (`_station_outer_legs`:
  the edge in the station's direction from the centre, else any edge; 1, 2, 4 players route the
  outer legs as exact turned copies where the stations line up and the copies fit). A leg that
  cannot be routed tries a **junction** with another line; a station cut off on both sides runs
  its inner side to any edge; failing all that the line ends at the station (the run is trimmed
  to the station rect). Without stations: one line per spoke from the plant to the edge, or none.
  No railways on "islands" (unchanged).
- Result: every run (`GameMap.rails`, 4-connected) ends at a station / the plant (within one tile
  of its rect), the map edge or next to another run; stations sit on their line; about one line
  per spoke (generator 4: up to 28 fragments on a giant map). A station whose surroundings are
  closed in by water on every side keeps just its own track row (rare: 5 of 243 stations in an
  84-map sweep). `RAIL_SPEED_MULT` and the station holder boost (section 46) are unchanged.

## 56. Bridge look: rusty, broken, sand-covered approaches

User request: "the bridges look like they where somehow placed there. Make it better by adding some
street parts to it covered in sand. The bridges shall look rusty. They have holes, are interrupted
and broken, make transitions smoother." Render only: tiles, simulation, picking and the fog memory
(`bridge_known`) are unchanged, for every generator and old saves. Minimap and preview unchanged.
Tests: `tests/test_v55_bridge_look.py`.

- **Model** (`models.bridge_model`): rust-brown girders, railings, arches and pontoons with streaks
  (`_rusty`), weathered grey-brown concrete, patched and cracked asphalt, worn lane dashes, chipped
  and interrupted curbs, missing railing sections with sagging loose ends and bent posts, a curb
  piece hanging over the side, sand drifts against the curbs and a few cosmetic deck holes (dark
  water, jagged rim, rebar) or riveted plates; units still cross. The wear has its own random
  streams (holes a dedicated one), so it is identical in every state of one bridge; damaged adds
  shell holes and scorch, destroyed shows long jagged stubs with rusty girders bent into the water,
  rebar, a torn railing and debris (lumps, tilted slabs, twisted steel).
- **Banks**: an earth/sand embankment with riprap sloping into the water, a stained bank wall (on
  the south bank of a N-S deck it leans back under the deck) and a rusty expansion joint where the
  slab starts 10 px inland. Land parts (`BRIDGE_LAND_TAG`) are rendered separately by
  `SpriteBank.bridge` and dissolve over the outer `BRIDGE_END_FADE` (16) px of each end
  (`sprites.fade_bridge_ends`). Bank and land parts (`BRIDGE_BANK_TAG`) cast no shadow; a high
  deck's shadow is clipped to water and deck tiles with a soft fringe (`sprites.clip_to_water`,
  cached per bridge and look). Sprite variants: `id & 3` for intact, damaged and destroyed.
- **Approach roads**: `sprites.bridge_approach_tiles(m, bd)` covers the bank tile plus 2-4 tiles
  outward per lane (`BRIDGE_APPROACH_TILES`, deterministic from map seed and bridge id), stopping at
  the first tile that is not ground (SAND / DIRT / ROCK / ROAD / RUBBLE on the bank's level, no
  landmark compound, no rail; player buildings are ignored so the fog leaks nothing).
  `bridge_approach_decals(m, bd, textures)` (pygame only) draws sun-bleached cracked asphalt with
  potholes and worn lane marks, ragged edges, rippled sand creeping in and drifting across (thicker
  away from the bridge), sand shoulders (`BRIDGE_APPROACH_PAD` = 10 px, softly cut over non-ground
  tiles), embankment stones and an end that dissolves into the terrain. `WorldRenderer.bridge_roads`
  builds them once per bridge on first sight (~5 ms), caches them (cleared by `set_world`), and
  `_draw_bridges` blits them for explored bridges before any deck, unit or effect.

## 57. Naval look

User request: "continue with improving the graphics of the naval buildings and ships". Render
only: sizes, radii, footprints, turret mounts, picking, selection rings, HP bars, visibility and
the simulation are unchanged. Tests: `tests/test_v56_naval_look.py`.

- **Hulls** (`models._Hull`): every ship hull is built from convex pieces - an antifouling bottom
  (Coalition red, Raiders fouled rust-black) and a black boot-top stripe at the water line, a
  flared main hull (narrower at the water line than at the deck) and a raised, raked forecastle
  (the landing craft: `blunt`, a box bow). `side` / `streak` lay thin plates on the flat midbody
  sides: plating seams, rust streaks from the deck edge and the hawse pipes, the team stripe along
  the sheer, hull numbers; the Raiders weld odd patch plates on and hang tyres over the side.
  `UnitModel.waterline` is the hull's convex outline at z = 0 (body space).
- **Ships**: the oil tanker has a stern accommodation block with bridge, wings and windows, a
  funnel with team band and soot, lifeboats on davits, mast and radar, a cargo pipe run under a
  catwalk, tank hatches, a manifold with valves, the deck crane and an anchor windlass (Raiders:
  a rusty slop barge with scrap tanks, drums, a corrugated shack roof and sooty stacks). The
  Corvette: haze grey, angular bridge block, tripod mast with radar, funnel, life-raft canisters,
  an aft gun, mine rails with mines and its gun turret on the forecastle deck (the turret now
  starts at deck height; `muzzle` follows the barrel tip). The U-Boat: a long octagon-section hull awash, a deck
  casing with limber holes, a taller conning tower with periscope, snorkel and antenna, a deck
  gun, bow and stern planes, rudder and prop guard, welded patches and rust; variant `sub` (lazy)
  is only the periscope and snorkel head. The landing craft: ribbed side walls with a rubbing
  strake, a softer anti-skid grid, bow ramp ribs with hazard chevrons and chains, wheelhouse
  windows all round, exhausts, mast, rafts; cargo extras are tarped vehicles, crates and troops.
- **Water** (`sprites.ship_water_sprite`, `SpriteBank.ship_water(faction, role, angle, mode,
  phase)`, cached per rotation, mode and one of `SHIP_WATER_PHASES` foam frames, deterministic):
  a soft dark shade under the hull and a foam line 2 px outside the water line (it shows below the
  hull's sides, so the ship sits in the water); under way also a foam crescent round the stem,
  short broken wake arms at the Kelvin angle and churned white water astern (`SHIP_WAKE_LEN`
  hull lengths). Modes `idle` / `moving` from `Unit.moving`; a submerged U-Boat (`sub_state ==
  "sub"`, `WorldRenderer._submerged`) is `sub` / `sub_moving`: a dark hull shape under the
  surface with a ripple ring or a periscope feather and bubble trail, the `sub` body variant
  (still translucent for its owner) and no cast shadow. The view draws all ship water in one pass
  before the shadows (`_draw_wake`, `WAKE_FPS`), so no wake covers another ship.
- **Buildings**: the harbor is a weathered quay (worn patches, joints, chevron kerbs, bollards,
  tyre fenders, rust stains, sand drifts) with a warehouse under a corrugated roof (only two
  ridges are `roof`, so the damaged look gets a couple of holes), roller door, vents, the detector
  mast and dish, stacked ribbed containers, fuel drums, a jib crane and a big gantry crane with a
  container on its spreader; the cannon turret is unchanged. The sea oil rig stands on braced legs
  with splash-zone bands, rust and `_foam_ring`s (flat emissive layer -1 parts tagged `foam`: no
  shadow, kept as they are by `make_damaged`), a boat landing with a ladder, a railed deck, the
  derrick, an accommodation module with windows, a lifeboat capsule, an oil tank and riser, a
  pedestal crane, a helideck (Raiders: a scrap pad) and a flare boom off the north-west corner
  (the flame emitter and first fire point moved there). `models.SEA_RIG_LEGS` lists the legs.
- **Waterfronts** (`sprites.waterfront_decal(m, tx, ty, w, h, role, seed)`): for a harbor, a
  refinery or a sea rig with a water tile, drawn under the buildings by
  `WorldRenderer._draw_waterfronts` for the buildings the viewer sees or remembers, built once per
  building and cached in `_waterfronts` (cleared by `set_world`). Footprint edges over water get a
  dark wet band and a blurred double foam line (harbor: pile stubs under the south face and a
  short concrete pier on piles out of its longest water side, `HARBOR_PIER` px); edges over land
  get sand and grit spilling onto the terrain (`WATERFRONT_PAD`); a rig gets a shade under its
  deck and an oil sheen. The refinery's mooring tiles (`_draw_docks`, same tile choice as before)
  are cached `jetty_tile` sprites: weathered planks with a gap, rusty stringers, pile heads with
  foam, a bollard and tyres.
- **Sea mines**: `models.sea_mine_model()` (rusty riveted sphere with contact horns, cached as
  `SpriteBank.sea_mine()`) bobbing in a foam ring; the blink rules are unchanged.
- **Caching / cost**: ship shadows skip the fine detail parts; the warmup renders every
  `SpriteBank.SHIP_WARM_STEP`-th (4th) ship heading, the others on first use (~3 ms), keeping the
  warmup at its old cost. Water sprites and decals render lazily.

## 58. Sea Oil Rig bars, richer offshore fields
Request: "The sea oil rig does not have a bar that shows how it fills up and the field reserve
like the other rigs. - the sea reserve has 100% more oil than deep reserves".
- **Sidebar**: the "Field reserve", fill bar and "Pumps n oil/s" lines of a selected rig were
  keyed to role `oil_rig` only; they now also apply to `sea_oil_rig` (the field is found with
  `field_by_id`, which covers offshore fields). Offshore fields are labelled "Offshore field".
- **Reserve**: `data.OFFSHORE_RESERVE_MULT = 2.0`; the generator gives offshore fields
  `OIL_FIELD_RESERVE * 2.0 * resource level`. A deep land field has the plain reserve (deep only
  adds the Drill Improvement pump bonus), so offshore fields hold twice as much. Saved maps keep
  the reserve they were generated with. Tests: `tests/test_v55_sea_rig_bars.py`.


### 58.2 Ships do not fortify, longer Corvette, lighter tanker
Request: "The boats can't fortify - make the Cannon Boats bigger in the length by 20% - the
oiltanker can now only hold 1000 and is 20% slower when filled".
- `UnitDef.can_fortify` is False for naval units: no FORTIFY button or hotkey. The Corvette keeps
  its `FortifyDef`, which only carries the mark-fire numbers (it still fires at sniper marks).
- `models.CORVETTE_LENGTH = 1.44` (1.2, later another 20%) stretches the Corvette's hull along its axis (the turret is not
  stretched; turret mount and muzzle move with it).
- Oil Tanker: `cargo_capacity` 1500 -> 1000 (mixed mode stays 600). `step_move` multiplies a
  naval carrier's speed by `1 - TANKER_FULL_SLOWDOWN * cargo/capacity` (`TANKER_FULL_SLOWDOWN =
  0.20`), so a full tanker is 20% slower and a half-full one 10%. An old save holding more than
  1000 oil keeps it (it just counts as full for the slowdown).

## 59. Tanker crane repair, "Main Dock", dock repair arcs
Request: "Oil tanker in mixed mode can't repair but they should - there is not repair animation
at the Dock (call it now Main Dock)".
- `UnitDef.crane_repair_rate` (oil tanker: 20 hp/s on a size-2 building, like a bulldozer's 25);
  `Unit.can_fix_buildings` / `Unit.fix_rate` are true only with the crane up (mixed mode). They
  replace the static `defn.can_repair_buildings` checks of the REPAIR button, the right-click
  repair, `building_repairable`, `building_repair_rate` and the sidebar, so the existing
  `repair_building` order (walk to the building's ring, pay oil per hp) works for ships. Switching
  back to transport mode ends the repair.
- The harbor's display names are "Main Dock" (Coalition) and "Scrap Dock" (Raiders); the role id
  stays `harbor` (saves, tests, AI).
- `World.harbor_repair` stores `Building.dock_fix_ids` / `dock_fix_t` (not saved) for the ships it
  mended this tick; `view._draw_dock_repairs` draws two welding arcs from the dock's roof to each
  such ship plus glow and sparks, for `REPAIR_FLASH` seconds after the last tick. (Since section 95 the
  dock's slewing crane does this.)
Tests: `tests/test_v55_sea_rig_bars.py` (the last two tests).

### 59.2 Repairs with a crane
(Replaced by the slewing crane models of section 95.)
Request: "Use a crane for repair". `view._crane` draws a tower crane: a lattice mast, a horizontal jib with counter-jib,
counterweight and cab, a trolley and a cable down to the hook. The Main
Dock's crane stands on its roof, its jib reaches over each ship it is mending and the hook comes down, where the
welding arcs and sparks burn; a tanker in mixed mode repairing a building raises its deck crane
over the building's edge instead of the bulldozer's blade sparks.

## 60. AI warships

User request: "Let the AI build corvettes and U-boats". A Coalition AI trains Corvettes, a Raiders
AI U-Boats (section 53) at its harbor and runs them with a small fleet controller. All of it is in
`wasteland/ai.py` ("SECTION 58"); no rule of the simulation changed. Tests:
`tests/test_v57_ai_warships.py` (including one whole headless Islands game, Coalition AI against
Raiders AI).

### 60.1 When the AI wants a navy
- **Islands** (`_island_mode()` with a `_sea_route()`): always, at the harbor of section 54, after
  its first landing craft.
- **Other maps** (`_check_navy`, run by the intel brain; reads the world only): `navy_on` is
  latched (saved, with `navy_why` and a water point `navy_pt`) once
  (a) a visible enemy ship (any naval unit) or enemy building standing in the water lies on a
  *home water* - a water body (`World.npf` component, at least `NAVY_MIN_WATER` = 80 tiles) that
  touches the home land within `HARBOR_SITE_TILES` (34) of the main building (`_home_waters`,
  cached on the water components and the main building's tile) - `why = "ships"`; or an own unit
  or building was last hit by an enemy ship on such water (`"attacked"`: the AI cannot reach it
  without a harbor), or
  (b) `navy_reach` (normal / hard) and, every `NAVY_CHECK_S` (10 s), a home water tile lies within
  `NAVY_REACH_TILES` (12; the Corvette's gun reaches 7.5 - 9 tiles from the water) of a known enemy
  key building (`NAVY_KEY_ROLES`: main building, refinery, factory, power plant, barracks, rigs,
  harbor, science center, com station) - `"reach"`.
  Without such water nothing changes: no harbor, no warship, no new random draw. A 900 s hard / normal
  duel on Normal water (seeds 3, 7, 9 small; seed 3 medium for 600 s) hashes byte-identical before
  and after (world and AI state, the new `navy` key left out). On the High and Lakes maps tried
  (seed 3 High, seed 5 Lakes, small) the lake between the bases reaches the enemy base, so (b)
  turns the navy on there.
- **Harbor** (`_next_build`): off Islands, with `navy_on`, a vehicle factory, `navy_after` reached
  and a `_navy_goal()` (the body of `navy_pt` if it is a home water): optional (spare oil) at first,
  saved for from `navy_after + 120 s` with two rigs and the army standing. `_harbor_spot` takes its
  goal tile from `_navy_goal()` when `_sea_reach()` is empty (Islands unchanged). One harbor
  (section 61: shared with the sea oil; a navy wanted only for "reach" gives way to the sea oil
  field's water when the two differ).

### 60.2 Training (`_train_warships`, after the landing craft in `_think_production`)
Role by faction (`_warship_role`: `corvette` / `u_boat`). Needs a finished harbor and
`_navy_wanted()`, never while defending, on Islands only once a landing craft exists. `warships`
are kept; the first two (a raid needs them) are saved for once the army stands (`_army_ready`), more
need spare oil (+ `WARSHIP_SPARE` 600); a lost one is replaced after `warship_gap`. They are
adopted by `_sync_warships` (`warships`, saved) and are no army: `_classify_units` already leaves
ships out of `combat`, so they count toward neither `army_cap` nor wave sizes.
**Research**: the Coalition adds Sea Mines (score 3.2) with two corvettes when `sea_mines` > 0
(normal / hard); corvettes count as cannons for the 150mm Cannon and with the cannon trucks for the
Advanced Artillery Shells (both list the `corvette` role).

### 60.3 The fleet (`_manage_fleet`, every military think while it has ships or a navy is wanted)
- **Repair**: below `FLEET_REPAIR_HP` (40 %) a ship joins `fleet_repair` and sails to its post at
  the harbor (`_fleet_post`: water tiles 3 - 6.5 tiles from the harbor, 2 tiles apart, inside the
  repair reach); it is ready again at `FLEET_READY_HP` (90 %).
- **Escort**: while a sealift (section 54) is in `lift` / `hold` / `assault`, the ready ships
  attack-move to the landing berth `bz`; a Corvette first shells visible defences / armed units
  within `FLEET_SHORE_TILES` (10) of the landing shore from a firing spot; U-Boats meet the enemy
  ships on the way (they torpedo them by themselves).
- **Raid** (`FLEET_RAID_MIN` = 2 ready ships, `warships` >= 2, every `FLEET_RAID_PAUSE` 60 s):
  `_fleet_target` scores visible enemy ships and known enemy buildings (`FLEET_TARGET_VALUE`:
  harbor 6, sea oil rig 5, tanker / landing craft 4, warships 3.5, refinery 3.5, ...; +1.5 in the
  water) by value, distance from the own harbor and known defence at the spot (`_sea_danger`: towers
  and enemy harbor cannons). Only targets some ship can hit **from a water tile of its own water
  body** count (`_firing_spot`: within 85 % of its range, at least `FLEET_MIN_TILES` = 4 off for a
  Corvette, the tile nearest the ship); a U-Boat only takes ships and buildings in the water
  (`naval_only`). Ships sail to the spot (`cmd_attack_move`, so they fight what they meet) and
  fire once in range (`cmd_attack` only from where they are - never a chase that would end on an
  unreachable shore). A destroyed target makes way for the next one; `FLEET_RAID_TIMEOUT` (300 s)
  or no ship left ends the raid.
- **Defend** (ships not on a job): enemy ships within `FLEET_GUARD_TILES` (16) of the harbor or an
  own building in the water are engaged; a Corvette also shells an enemy attacking the base (the
  threat point) from a firing spot within 30 tiles of the harbor; else the ships wait at their posts.
- **Sea mines** (Coalition, Sea Mines researched, `sea_mines` > 0: normal 3, hard 6): one Corvette at
  a time (`mine_job`) lays mines at `mine_plan` - spots on the water path (`npf.find_tiles`) from the
  harbor toward the enemy's water (Islands: the enemy shore nearest its base; else `navy_pt`),
  `MINE_HARBOR_KEEP` (9) - `MINE_FAR_TILES` (18) tiles from the harbor and `MINE_GAP_TILES` (3)
  apart, so never at the berths and posts where a blast would hit the own ships (own mines are not
  set off by own ships). A spot whose mine went off is mined again.
- **U-Boats** keep the sim's own behaviour: submerged while sailing, they surface only to fire and
  dive again after `SUB_AUTO_DIVE`. Their posts are at the own harbor, which no enemy scanner
  covers; the AI never orders a manual dive (a held fire is released). **Sandstorm**: no rule
  (the storm does not touch ships, section 54).

### 60.4 Save and load
New key `navy`: `on`, `why`, `pt`, `check_t`, `ships`, `next_t`, `fleet` (`kind`, `tid`, `spot`, `t`,
`ships`), `fleet_next_t`, `repair`, `mine_plan`, `mine_h`, `mine_job` and `counters`
(`NAVY_COUNTERS`: ships built / lost, raids, escorts, attack orders, repairs, mines laid, first
ship / first shot times). Old saves and malformed values load the defaults (no navy wanted, no
fleet job). A game saved mid-raid continues identically (tested on the arena and in the whole game).

### 60.5 Profile numbers
| | easy | normal | hard |
|---|---|---|---|
| `warships` | 1 | 2 | 4 |
| `navy_after` (harbor off Islands) | 960 s | 540 s | 420 s |
| `warship_gap` | 420 s | 240 s | 150 s |
| `navy_reach` (rule b) | no | yes | yes |
| `sea_mines` | 0 | 3 | 6 |

Easy keeps one warship that only guards the harbor (a raid needs two).

### 60.6 The whole game
Seed 4, small Islands, `resources="high"`, hard Coalition AI against hard Raiders AI, 15 minutes:
Raiders harbor 450 s, first U-Boat 533 s, Coalition harbor 535 s, first warship hit 561 s, first
Corvette 578 s; 3 Corvettes and 3 U-Boats built, 2 of each lost, about 2450 damage dealt by
warships; about 26 s wall time. On `resources="mid"` the Coalition of that seed is too short of
oil for a warship before 15 minutes. `test_v54_ai_boats`'s whole game now runs with `warships=0`
(it tests the sealift; the warships change that game).

### 60.7 Not done on purpose
No use of the Corvette's mark bombardment (`FIRE AT MARK`)
or shell switching by the fleet, no scanner avoidance for U-Boats away from home, one harbor per AI.

## 61. AI sea oil

User request: "Let the AI build sea oil rigs and tankers". An AI that reaches an offshore field
by water now builds a harbor (shared with its boats and warships), a refinery partly in the water,
raises the free Oil Tanker's (Slop Barge's) crane at the harbor, builds a Sea Oil Rig with it,
lowers the crane again and hauls the rig's oil to the naval refinery. Everything is in
`wasteland/ai.py` ("SECTION 61"); the only simulation change is the `wet` flag of
`World.placement_problem` / `can_place` / `cmd_build`. Tests: `tests/test_v58_ai_sea_oil.py`
(including one whole headless Islands game, hard AI against hard AI).

### 61.1 The chain and why
- The Sea Oil Rig needs a **harbor** (prerequisite) and is built only by a tanker with its crane
  up (mixed mode), which a tanker gets only next to an own harbor (`World.at_harbor`); a tanker
  unloads only at a refinery standing in the water. So the cheapest working chain is: **harbor**
  (3500, or the one the AI already has) -> **naval refinery** (2500, it brings the first tanker
  for free, so no tanker is bought) -> the tanker sails to the harbor, mixed mode -> **sea rig**
  (1200) -> back to the harbor, transport mode (1000 oil instead of 600) -> `cmd_tank_haul`
  rig -> naval refinery (the simulation loops the trips by itself). 7200 oil in all.
- **Placement rule** (`world.py`): an AI is still refused every water tile of a `"partial"`
  building unless it passes `wet=True` (only `_try_build` for the planned naval refinery does);
  the AI's normal refinery placement never ends up in the water.

### 61.2 When (`_sea_ok`, `_sea_due`, `_sea_plan`, `_pick_sea_field`)
- `_sea_ok`: the profile keeps sea rigs (`sea_rigs` > 0), the map has offshore fields
  (`map.sea_fields`) and water path finding. Without them nothing of this section runs (no new
  random draw, no new want): Normal maps of generator 5 have none, and a 900 s hard / normal duel
  (small seeds 3, 7, 9; medium seed 3 for 600 s) hashes byte-identical before and after (world
  and AI state, the new `seaoil` key left out).
- `_sea_due`: from `sea_oil_after` once `sea_land_rigs` land rigs pump, or (`sea_early`: normal /
  hard) from half that time when the land oil is short - the pumped fields run low
  (`_oil_running_low`) or, from `SEA_SHORT_AFTER` (420 s), no land field is left to claim (both
  rig candidates None); never within `SEA_QUIET_S` (30 s) of an attack on the base.
- `_pick_sea_field`: an offshore field with oil and no foreign rig whose water (`_field_waters`:
  the npf components round it) is a **home water** (`_home_waters`, section 60) and, once they
  stand, the water of the own harbor and naval refinery (`_sea_need`: one harbor per AI); within
  `SEA_FIELD_TILES` (100, section 99) of the main building and not farther than 1.1 x its distance to
  the nearest enemy start. Score: the way by water (section 99) - 0.25 x distance to the enemy, +30 tiles when a known
  enemy building stands within `SEA_EXPOSED_TILES` (12), +20 tiles for a rig lost there in the
  last 4 minutes. A field with `SEA_FIELD_LOSSES` (3) lost rigs / failed build orders rests for
  `SEA_BAD_S` (600 s).
- `_sea_plan` (economy brain) keeps `sea_fids` (fields pumped or planned, in order): notes own
  sea rigs (`sea_rigs`: finished, lost - a rig sold on a dry field is no loss), drops fields that
  were taken, ran dry, were given up or are out of the harbor's water, and adds the next field
  when due; a second one (hard: `sea_rigs` 2) only once every planned rig pumps and with
  `SEA_MORE_OIL` (3000) in the bank or the land oil low.

### 61.3 Buildings (`_next_build`, `_sea_wants`, `_harbor_spot`, `_naval_ref_spot`)
- With a plan, `_sea_wants` adds: the **harbor** while there is none (vehicle factory needed);
  then a **refinery in the water** (`("refinery", essential, True)`: `planned_wet`, its own
  `no_spot` key `refinery_wet`) while no naval refinery touches the field's water; then a power
  plant if the rig would leave less than 30 power. They are optional (spare oil) at first and
  saved for (`_sea_essential`) from `sea_oil_after + SEA_SAVE_S` (120 s) with two land rigs, or
  when the land oil runs low - both only with the army standing, so defence is never starved.
- `_harbor_spot`: off Islands the goal tile is the navy's (section 60) or else the first planned
  field (`_sea_goal`); when both exist on different water bodies the sea field wins over a navy
  wanted only for "reach" (an enemy ship or attack keeps the navy's water). Islands unchanged.
- `_naval_ref_spot` (no rng): every 3x2 within `HARBOR_SITE_TILES` (34) of the main building with
  land and water tiles, off the reserved lanes, a ring water tile on the field's water and at least
  3 ring land tiles of the home land (the bulldozer builds it from the land); by distance to the
  field + 0.5 x distance to the main building; the first `SEA_SITE_TRIES` (40) are checked with
  `World.can_place(..., wet=True)`.
- **Rig counts**: `pumping` = land rigs + sea rigs replaces `rigs >= 2` in the income gates of
  `_next_build` (heliport, harbor, com station, science center, missile launcher); `max_rigs`,
  the near / expansion rigs, towers per rig, harvesters (`_wanted_harvesters`) and the bulldozer
  tankers (`TANKER_FIELD_SHARE`) stay land only. `_oil_running_low` and `_rig_spent` (selling
  spent rigs) include sea rigs. Bulldozers never resume a sea rig site or repair a sea rig.

### 61.4 The tankers (`_manage_sea_oil`, `_drive_crane`, `_train_sea_tankers`)
- `sea_tankers` (saved) adopts every own `oil_tanker` (free or trained); a lost one is counted
  and the next one waits `SEA_TANKER_GAP` (120 s). Tankers are no army: `_classify_units` leaves
  ships out (not in `ARMY_ROLES`, waves, defence or repairs).
- **Crane job** (`sea_crane`): while a planned field has no rig (a lost one after
  `SEA_REBUILD_S`, 90 s) or a rig site is unfinished, one tanker (mixed first, then empty, then
  nearest to the harbor) unloads if it carries more than 600, sails to a harbor berth, switches to
  mixed (`cmd_tank_mode`), then `cmd_build`s the rig on the field (oil for it, 20 power to spare,
  not while the base is attacked) or resumes the site. A failed order counts like a lost rig.
- **Hauling**: every other tanker (and the crane tanker once nothing is left to build) switches
  back to transport at the harbor and gets `cmd_tank_haul` to the pumping rig with the fewest
  tankers; a tanker already hauling (or unloading the oil of a lost rig) is left alone. Without a
  rig it unloads its oil and waits at the harbor.
- **Training** at the harbor (only once a naval refinery stands, it brings the first): per pumping
  rig one tanker, two (at most `sea_tankers`) when it lies more than `SEA_HAUL_FAR_TILES` (10)
  from the naval refinery; one while a rig is still to be built. The replacement a pumping rig
  waits for is saved for; more need spare oil (+ `SEA_TANKER_SPARE` 300). Never while defending.
- **Guard**: the fleet of section 60 already guards the harbor and every own building in the
  water (sea rig, naval refinery); warships are not needed for sea oil. Section 62 adds tanker
  escorts.

### 61.5 Save and load
New key `seaoil`: `fids`, `rigs` ([field, rig id, finished]), `lost` ([field, time, count]),
`tankers`, `crane`, `next_t`, `wet` (`planned_wet`) and `counters` (`SEA_COUNTERS`: plan, naval
refineries ordered, tankers adopted / ordered / lost, rigs ordered / built / lost, mode switches,
haul orders and first times). Old saves and malformed values load the defaults. A game saved while
a tanker hauls continues identically (tested on the High water map and in the whole game).

### 61.6 Profile numbers
| | easy | normal | hard |
|---|---|---|---|
| `sea_rigs` | 1 | 1 | 2 |
| `sea_oil_after` | 1200 s | 600 s | 420 s |
| `sea_land_rigs` | 3 | 3 | 2 |
| `sea_early` (short land oil: from half the time) | no | yes | yes |
| `sea_tankers` (per rig) | 1 | 2 | 2 |

### 61.7 The whole game
Seed 5, small Islands, `resources="mid"`, hard AI against hard AI, 15 minutes (about 25 s wall):
harbors 531 s (Raiders) / 534 s (Coalition), naval refinery and free tanker 590 s / 646 s, sea
rig 622 s / 785 s, first delivery 647 s / 810 s; about 12900 (Raiders) and 4950 (Coalition)
oil came from the sea, of about 109400 / 97500 oil delivered in all. The Coalition of that seed
waits about 2 minutes for the 1200 oil of the rig. Other maps tried: High small seed 3 (the
Coalition builds the chain on the far lake, its navy shares the harbor; the Raiders stay short of
oil), Lakes small seed 4 (the Raiders), High small seed 7 (the Coalition). The warship game of
section 60 (Islands seed 4) has its offshore fields about 40 tiles from the bases and is unchanged.

### 61.8 Not done on purpose
No second harbor or naval refinery for a field on another water body (tanker escorts: section
62), no hauling in mixed mode (the crane tanker always lowers its crane first), no crane
repairs of sea rigs by the AI (the harbor only repairs ships).

## 62. AI tanker escorts

User request: "Let the AI escort tankers with warships". The fleet of section 60 now sails with
the oil tankers of section 61. Everything is in `wasteland/ai.py` (`_fleet_convoy` and the
`_convoy_*` helpers next to `_manage_fleet`); no rule of the simulation changed. Tests:
`tests/test_v59_ai_convoy.py` (including one whole headless Islands game, hard AI against hard AI).

### 62.1 Who, when, how many
- **Who**: ready warships (not sailing home for repairs) once the sealift escort of section 60
  is not running - a sealift in `lift` / `hold` / `assault` takes every ready ship and clears the
  escorts. `_fleet_convoy` runs right after it in `_manage_fleet`, before the raid, only while the
  AI has sea tankers or escorts (`self.sea_tankers or self.convoy`): without sea oil nothing of
  this section runs.
- **Which tankers**: own oil tankers out on the water for their job (`_convoy_active`): order
  `tank` in `to_rig` / `loading` / `to_ref` / `unloading`, or `build` with the crane.
- **Reason** (`_convoy_reason`, per tanker):
  `"alert"` - within `CONVOY_ALERT_S` (180 s) of an alert (`_convoy_watch`, every fleet think: an
  armed enemy ship visible on the water body of an own tanker, an own tanker or sea rig with less
  hp than at the last look, or one gone - a rig sold on a dry field counts too);
  `"danger"` - known defences (`_sea_danger`) at the tanker, its destination, the midpoint or its
  rig; `"always"` - `convoy_always` (hard). No reason, no escort: ships stay at their posts and raid
  as before.
- **How many**: at most `convoy_escorts`, and with 3+ warships one ready ship always stays home.
  Tankers with a real reason come first; one escort per rig convoy (the tankers hauling from one
  rig), then a second one (to the unescorted tanker, else the same one, behind it). The ship
  nearest to the tanker on its water body is taken. With a real reason a ship may be taken off a
  running raid (escorts come first; a normal AI with two ships then has no raid while it
  escorts); for `"always"` only ships not on a raid.
- **End**: the tanker idles (back at the harbor / done) for `CONVOY_KEEP_S` (25 s; a short pause
  keeps the pair, `convoy_seen`) or dies (`convoy_losses`), the ship drops
  below `FLEET_REPAIR_HP` (it sails home; another ready ship takes over on the same think), the
  reason lapses, or the ship and tanker are on different water.

### 62.2 Escorting (`_convoy_drive`)

An escort more than `2 * CONVOY_FAR_TILES` away sails to the first point of the tanker's route that it
reaches in time (it is hardly faster than a tanker and would only trail behind it).
- **Fight**: the tanker's attacker (`last_attacker`, an enemy, visible, attackable, within
  `CONVOY_REACT_TILES` (14) of the tanker, while the tanker is damaged and the alert is less than
  10 s old) first, then enemy ships and - for a Corvette - armed enemies (units, towers) visible
  within `CONVOY_GUARD_TILES` (8) of the tanker, ships first. The escort fires from where it is
  (`_ship_attack`), chases a ship (`_ship_go`), or shells a land target from a firing spot
  (`_firing_spot`, so the Corvette's minimum range holds) no farther than 12 tiles from the tanker.
  A U-Boat only takes ships and buildings in the water. Sea mines are never targeted.
- **Follow**: else it sails `CONVOY_LEAD_TILES` (2.5) ahead of the tanker toward the tanker's
  destination (its path goal, else its refinery / rig / building site; the second escort 2 tiles
  behind), snapped to a water tile of the tanker's body. It is ordered again (attack-move, so it
  fights what it meets) only when it is farther than `CONVOY_FAR_TILES` (4) from the tanker or its
  spot moved more than `CONVOY_MOVE_TILES` (2.5) (the tanker turned) - no new order every think.
- **Mines**: own mines are not set off by own ships (`World._update_mines`), and section 60 lays
  them 9 - 18 tiles out on the way to the enemy; nothing to avoid. The tanker's route itself
  goes round known shore guns and those that hit it (section 63); the escort follows the tanker
  wherever it sails.

### 62.3 Save and load
Under `navy`: `convoy` ([ship id, tanker id] pairs), `convoy_alert_t`, `convoy_hp` ([id, hp] of
the tankers and sea rigs at the last look), `convoy_tick_t` (the last look, for `convoy_s`). New
counters in `NAVY_COUNTERS`: `convoys` (assignments), `convoy_s` (escort seconds), `convoy_fights`
(engage orders), `convoy_alerts`, `convoy_losses` (escorted tankers lost), `convoy_t` (first
escort). Old saves and malformed values load the defaults (no escort, no alert). A game saved
mid-escort continues identically (tested on the High water map).

### 62.4 Profile numbers
| | easy | normal | hard |
|---|---|---|---|
| `convoy_escorts` | 0 | 1 | 2 |
| `convoy_always` | no | no | yes |

### 62.5 Checks
- The 900 s hard / normal duels on Normal water (small seeds 3, 7, 9; medium seed 3 hard for
  600 s) and the warship game of section 60 (Islands seed 4, `resources="high"`, 900 s - no sea
  tankers there) hash byte-identical before and after (world and AI state, the `navy` key left out).
- The whole game (seed 5, small Islands, hard against hard, 15 minutes, about 27 s wall): the
  Raiders escort their tanker about 251 s (4 escort assignments, 6 engage orders), the Coalition
  1.5 s (its two corvettes are lost or under repair most of the time); no tanker lost.

### 62.6 Not done on purpose
No escort for the landing craft outside a sealift, escorts are not counted toward a raid's size
while they escort. (A tanker under fire from the shore now changes its route: section 63.)

## 63. AI tankers avoid shore fire

User request: "Let the tankers avoid shore fire on their route". The oil tankers of an AI
(section 61) now sail round the shore guns it knows of on the way between a sea rig and the naval
refinery. The planning is in `wasteland/ai.py` (`_shore_*` next to `_drive_crane`, called from
`_manage_sea_oil`); the simulation got one small, optional hook that only the AI sets. Tests:
`tests/test_v60_tanker_route.py`.

### 63.1 What the AI knows (`_shore_sources`, `_shore_watch`)
- **Known shore guns**: every known enemy building (`known_buildings`: seen or remembered, the
  usual fog rules) whose faction's building of that role has a ground weapon - towers, the harbor
  cannon, the main building's machine cannon, garrisons; flak towers do not count. Reach:
  the weapon range with every range upgrade the faction could have (the AI cannot see research;
  `_shore_bld_reach`, cached per faction and role), times the high-ground factor on plateau maps,
  plus `SHORE_MARGIN_TILES` (1.5), measured from the footprint (the simulation measures a
  building's range from its footprint too).
- **Remembered guns** (`shore`, id -> footprint, reach, time): the attacker of an own tanker hit
  since the last look (less hp, or a new `last_attacker` - the harbor can mend the hp between two
  looks), when it is an enemy building or land unit (ships and aircraft are the escorts' business,
  section 62). Its position is taken from the shot even when it is not in sight (the game's muzzle
  flash shows a far shooter to the victim, too). Also fortified / dug-in enemy units seen whose
  reach touches the water of a tanker. A memory runs out after `SHORE_HIT_S` (240 s), or once its
  spot is in sight with the gun gone; a gun that is also a known building counts once.
- The picture is taken on every economy think while the AI has sea tankers (cheap: a sorted list
  of a few discs). Its CRC (`sig`) tells when a route must be planned again.

### 63.2 The route (`_shore_plan`, per pumping rig)
- **Water body**: the one both the rig's and the refinery's berths touch (the refinery is
  `World.nearest_naval_refinery` to the rig, as the tanker picks it at the rig). Each water tile
  gets the number of guns that reach its centre (`_shore_cover`).
- **Plain** when no berth of the rig or the refinery is in reach and the simulation's own path
  between the berths nearest to each other touches no covered tile: the plan is empty and the
  tankers sail as before (exactly: same berths, same path).
- **Round the guns** otherwise: the berths with the fewest guns (then nearest to the other end),
  an A* tile path over `World.npf` with `SHORE_GUN_COST` (14) extra per gun on each covered tile
  (a private overlay, like the wave routes of section 24; a search that hits the expansion limit
  or misses the berth falls back to the plain one), then string pulling that never cuts a corner
  into more guns' reach than the tile path itself passes there (`_shore_smooth`, lines checked
  with `npf.line_clear` and `SHORE_STEP_PX` samples). `ref_r` is that polyline (rig berth first,
  refinery berth last), `rig_r` the same reversed. With no safe way the least dangerous one is
  taken (escorts, section 62, still come along).
- `risk` is the most guns reaching any point of the route. **Pause** when the rig's every berth is
  in reach or `risk` >= `SHORE_HEAVY` (2 guns): `block` lists the known enemy buildings reaching
  the route.
- **Re-planning** (`_shore_routes`): when the refinery changes at once, when `sig` changes at most
  every `SHORE_REPLAN_S` (2 s) per rig; a hit from a new gun therefore re-plans the leg within
  a think or two. Plans of rigs gone (or with no hauling tanker) are dropped.

### 63.3 How the tankers follow it (simulation hook, `wasteland/world.py` / `entities.py`)
- `Unit.tank_routes` (`{"rig": [...], "ref": [...]}`, waypoints in px, the last one the berth)
  is set only by `World.cmd_tank_route(ids, rig_route, ref_route)`, which the AI calls after its
  haul order and whenever a plan changes; a tanker sailing a leg stops so that `_update_tank` sets
  the goal again (the leg is re-planned at once). Every new order (`clear_orders`) drops the
  routes, so they never outlive the haul they were made for.
- `_update_tank` takes the berth from `Unit._tank_berth`: the route's end when it is an open water
  tile next to the building in the tanker's water body (`World.route_berth`; another ship there:
  the free berth nearest to it), else `ship_berth` as before.
- `World._ship_path` for a tanker with routes on a `tank` leg whose goal lies within
  `TANK_ROUTE_GOAL_PX` (3 tiles) of the leg route's end: from the route's waypoint nearest to the
  tanker (the next one once it is past it) to the goal; a stretch it cannot sail straight (pushed
  off the route, another berth) is searched with `npf.find_path`. Anything else: the plain path.
- Player tankers never get routes: nothing changes for them. Saved: `tank_routes` is written into
  a unit's save data only when set (older saves and every other unit stay byte-identical) and
  validated on load (`_load_tank_routes`).

### 63.4 Reaction and pausing (`_manage_sea_oil`)
- A hit from the shore is noted on the next economy think, the rig is re-planned and the tanker's
  current leg follows the new route from where it is (it leaves the guns' reach by the route's
  nearest waypoint).
- A paused rig gets no tankers: one on its way there or loading with oil on board sails home to
  unload (`cmd_tank_unload`, still on the planned route), an empty one waits at the harbor;
  hauling resumes when a new plan (the gun destroyed and seen gone, a memory run out) has no pause.
- **The fleet** (section 60): a known enemy building in the `block` list of a paused rig is worth
  `SHORE_RAID_BONUS` (3) more as a raid target (`_fleet_target`), so the warships go for the tower
  that shuts the rig. The field penalty of `_pick_sea_field` (section 61) is unchanged.
- **Escorts** (section 62) follow the tanker's position and its path goal, so they follow the new
  route without change. Sea mines: own mines do not hurt own ships. The landing craft of the
  sealifts (section 54) are not routed this way (their berth search is a different one).

### 63.5 Save and load
Under `seaoil`: `routes` ([rig id, plan] pairs: `ref`, `sig`, `t`, `rig_r`, `ref_r`, `risk`,
`pause`, `block`), `shore` ([id, x0, y0, x1, y1, reach, time]), `shore_hp` ([tanker id, hp,
attacker or -1]). New counters in `SEA_COUNTERS`: `route_plans`, `route_detours` (plans that leave
the plain way), `route_hits` (own tankers hit from the shore), `route_pauses`. Old saves and
malformed entries load the defaults (a rig is planned again, a gun forgotten). A game saved while a
tanker sails a detour continues identically (tested).

### 63.6 Checks
- The test arena (High water, seed 3 small, the rig on field 6, the naval refinery on the far
  shore of the south-west bay, a Coalition light tower on the bay's shore): about 185 damage per
  300 s of hauling without the routes, none with them (same oil delivered); a tower seen mid-haul
  re-plans the current leg at once; a tower the AI cannot see costs about 14 hits (110 damage,
  inside its reach before the first hit and while leaving), the following trips none; a tower
  next to the rig pauses the hauling until it is destroyed.
- The 900 s hard / normal duels on Normal water (small seeds 3, 7, 9), medium seed 3 (hard, 600 s)
  and the warship game of section 60 (Islands seed 4, `resources="high"`, 900 s) hash
  byte-identical before and after (world and AI state, the `seaoil` key left out).
- The whole sea oil game of section 61 (Islands seed 5, hard against hard, 15 minutes) and the
  other maps tried (High seeds 3 and 7, Lakes seed 4, Islands seed 6) deliver the same sea oil as
  before: no AI tanker there sails into shore fire (the one hit on Islands seed 6 is from a
  helicopter), so the plans stay plain.

### 63.7 Not done on purpose
No avoidance for the crane tanker on its way to build a rig or for the landing craft, no danger
from enemy ships in the plan (escorts), one water route per rig (a second tanker of the same rig
sails the same way and takes the next free berth), a remembered unit is not followed when it
moves (the next hit notes its new position).

## 64. Upgrade icons

`wasteland/upgrade_icons.py` draws the research buttons' pictures. Each symbol
is painted four times too large with shaded `pygame.draw` shapes (outlines,
highlights, glows) and scaled down with `smoothscale`, so edges are soft.
`hud.upgrade_icon(uid, faction, size)` caches the result. Every upgrade has its
own glyph (`GLYPHS`): the 150 mm cannon is a firing gun barrel, Advanced
Artillery Shells are three differently coloured shells, Uranium Ammo is a dart
round with a radiation trefoil, Dozer Blade is a tracked dozer, Scrap/Heavy
Armour is a riveted plate, Tank Destroyer and Hollow Point have a rocket and a
mushrooming round, Sea Mines a spiked mine. The plate is lightly tinted by the
faction colour. Purely visual; no effect on the simulation or saves.


No route change for a tanker under fire from the shore, no escort for the landing craft outside
a sealift, escorts are not counted toward a raid's size while they escort.

## 65. Explosion sounds
Request: "Improve the sound of explosions. Like when cannon bullets hit or rockets." Sound only;
`SYNTH_VERSION` 14 -> 15 so the cached bank is rebuilt.
- `sound._blast` has five new layers, all off by default (cannon shots and other users of
  `_blast` sound as before): `kick` (one and a half cycles of a low sine: the pressure wave),
  `body` (band-passed noise with a few ms attack: the fireball's "whoomp"), `crunch` (gravel and
  metal torn up at the point of impact), `shrapnel` (short falling whistles of fragments) and
  `fire` (a low roar plus crackle pops as the fireball burns out).
- Retuned recipes: `impact` (cannon shell hit: kick, crunch, dirt, fragments), `rocket_hit` (more
  fireball, fire crackle), `explosion_small/medium/large`, `bomb` and `missile_blast` (deeper kick,
  bigger body, fragments, burning tail; the large ones echo twice).
Tests: `tests/test_v65_explosion_sounds.py`.

### 65.1 Built like a recording
Feedback: "Still sounds flat". Measured: the energy sat in one 80-250 Hz hump (small speakers
barely play it), heavy saturation squashed the dynamics (crest 2.5) and the tails died within
0.4 s. `sound._boom(rng, size, crunch, fire, fragments, debris, echoes)` now builds every hit and
explosion: an N-wave shock front that sets the peak (the rest sits below it, crest 3-5), a
fireball of brown-pink noise centred at 300-1500 Hz with a closing low-pass, a low boom with its
2nd and 3rd harmonics (heard on laptop speakers too), a rolling rumble, discrete terrain echoes
(later = darker and quieter) and a diffuse tail; `size` 0 (shell hit, ~1.2 s) .. 1 (cruise
missile, ~4.6 s) scales them. `impact`, `rocket_hit`, `explosion_*`, `bomb` and `missile_blast`
use it; `SYNTH_VERSION` 17. The `_blast` layers of 65 stay for other sounds.


## 66. Corvette mine stock and reload
Request: "The cannon boat has to go back to reload the seamines".
- A Corvette (`"mine" in abilities`) carries `Unit.mines` = `data.MINE_STOCK` (3) mines. `cmd_lay_mine` takes one;
  at 0 `can_lay_mine` refuses ("Out of mines - RELOAD at the Main Dock") and `mines_empty` is emitted.
  The old "3 mines lying per ship" cap is gone: the stock is the limit.
- `World.cmd_mine_reload(ids)` sails ships that need mines to the nearest own complete building with
  `ship_repair > 0` (`ship_berth`); `cmd_rearm` calls it first, so the helicopter RELOAD button (`R`) also serves ships.
- While `at_harbor(u)` the unit tick loads one mine per `MINE_RELOAD_TIME` (2.5 s, `Unit.mine_rl`) and emits
  `reloaded` with `ability="mines"`.
- HUD: the RELOAD button shows `MINES have/cap` or `LOADING`; LAY MINE shows the stock. The AI only lays mines
  with `s.mines > 0`. `mines`/`mine_rl` are saved; old saves load with a full stock.
- Tests: `tests/test_v66_mine_reload.py`.


## 67. Connected water on "lakes" maps
Request: "When the map is with lakes, all the water shall still be connected".
- `GENERATOR_VERSION` 6. Older saves keep their generator and regenerate as before; only water "lakes"
  changes, and its terrain tiles stay identical to generator 5.
- `_Generator.join_lake_water` (last step of `_run_v2`): every bridge on the map is high (ships pass
  under), then each separate water body (a sea, a river cut by its dry gap, a pond) is joined to the
  largest one by the cheapest ford over land, three tiles wide. Ford tiles are `GameMap.shallow`
  (derived, never saved): land for ground units, water for ships (`ship_blocked` is False), never
  buildable (`buildable`, `is_shallow`). So the "every start joined by land with every bridge down"
  rule of section 48 still holds.
- Fords keep off oil fields, landmarks and ruins (with a margin, as tall scenery reaches north), and
  stay `SHALLOW_START_KEEP` (9) tiles from the starts. Tiers: railways, plateaus and ramps only if
  nothing else reaches the body, then down to `SHALLOW_START_NEAR` (4.5) tiles from a start. A body
  no ford can reach would dry up; that never happened in the sweeps (96 maps, 2-4 players,
  small to huge).
- Terrain (`terrain.py`): `_draw_shallows` paints thin water with soft banks and ripples over the
  ground, no decals on fords; the minimap tints them towards water.
- Tests: `tests/test_v67_connected_lakes.py`.


## 68. Lakes joined by water channels
Request: "There are still two big lakes independent of each other and they are circled around the
center. The map in general does not need symmetric appearance".
- `GENERATOR_VERSION` 7 (generator 6 saves regenerate as before). Section 67's fords joined the
  crescents of an "inland_ring" map, but only by a thin ford that hardly reads as water.
- `_Generator._channel_lakes` (end of `add_lakes`): ponds under `LAKE_POND_MAX` (60) tiles that are
  not lake / river network water dry up; then every other lake is joined to the largest by the
  cheapest channel (discs of `LAKE_CHANNEL_R`, network water `keep_water`), at least
  `LAKE_CHANNEL_START_KEEP` (18) tiles from every start and off the map edge. Not symmetric.
- A channel must not cut the land (`_land_cut_key`: the land areas of 30+ tiles and every start in
  one area, with all water a wall). If it would, up to `LAKE_CHANNEL_TRIES` other routes are tried
  (the middle of the failed one is banned). If every route cuts (a ring of lakes whose rivers reach
  the map edge), the shortest is dug anyway and a bridge is planned over its middle:
  `place_channel_bridges` builds it with the other crossings (a "river" bridge, two lanes where
  they fit, high as every "lakes" bridge). So the "every start joined with every bridge down" rule of
  section 48 no longer holds on generator 7 lakes maps; bulldozers rebuild bridges.
- Section 67's `join_lake_water` stays as the safety net after the later steps. Sweep (96 maps, 2-4
  players, small to huge): one water body and every base reachable by ground on all; 8 maps still
  needed a short ford.
- Tests: `tests/test_v68_lake_channels.py`; section 67's tests now pin generator 6.

## 65. Designated air targets, Longbow designated fire, ship long shells

* **Aircraft can be designated** by snipers and fortified Recon Outposts
  (`World._designatable`); buildings and objects still cannot. Cruise missiles
  do not hit aircraft, so the red dot mostly serves the Longbow and the Hawk.
* **Longbow**: `WeaponDef.designated_only` weapons (`tank_rocket_dz_air` mobile,
  `tank_rocket_dz_ground` fortified) fire only at a target an own sniper
  designates (`Entity._dz_ok`, the entity holds the world in `_dzw`). So a mobile
  Longbow also hits designated aircraft, a fortified one also designated ground
  units (plus the usual 1.5x designated reach and +25 % damage). Designated-only
  weapons are ignored by ground range, mark, point-fire and AI anti-air counts.
* **Ships**: Advanced Artillery Shells' long shells multiply a Corvette's mark
  reach by `SHIP_LONG_MARK_RANGE` (1.5) instead of `SHELL_LONG_MARK_RANGE` (3).


## 69. Naval update 3

Request: the water refinery gives no ship, the Oil Tanker becomes the Support Ship (Tanker /
Constructor), Cannon Towers and Concrete Sea Walls in the water, unarmed transports, a modular
Corvette (Mining / Auxiliary with a Longbow or Bastion on the stern), Support Ships repair ships,
the Trophy System also protects ships. Role ids stay (`oil_tanker`, `corvette`, `landing_craft`).

* **Refinery**: `water_free_unit` dropped; a water refinery brings the land harvester only. The AI
  (`_train_sea_tankers`) trains its first support ship as soon as the naval refinery is placed,
  saves for it and checks it before landing craft and warships. Islands game (seed 5, hard vs
  hard, 900 s): ships at 621 / 651 s, rigs 679 / 723 s, first deliveries 704 / 749 s. AI
  corvettes stay in Mining; the AI does not load decks (since section 71 it does).
* **Support Ship** (`oil_tanker`, names "Support Ship" / "Support Barge"). `tank_mode` values stay
  `"transport"` (Tanker) and `"mixed"` (Constructor); `cmd_tank_mode` also takes `"tanker"` /
  `"constructor"`. `mixed_capacity` is 0: Constructor loads no oil (`cmd_tank_haul` refuses,
  `_update_tank` only unloads leftovers from old "mixed" saves and idles), and the switch to it is
  refused with oil aboard ("Unload the oil first"). Mode change only at an own Main Dock
  (`TANK_MODE_HARBOR_REASON`). `UnitDef.crane_ship_repair` (15 hp/s): `World.crane_ship_repair`
  heals own damaged ships (not itself) within `CRANE_SHIP_REPAIR_RANGE` (3 tiles) for
  `CRANE_SHIP_REPAIR_COST` of the harbor repair price; `Unit.crane_fix_ids` drives the view's
  welding beams (`_draw_ship_crane_repairs`; since section 95 the deck crane of the view).
* **Cannon Tower in the water**: `BuildingDef.water_mode = "dual"`: a naval builder (the crane)
  places it on all-water tiles like `"sea"`, a bulldozer on land as before. `naval_cost` = cost +
  `WATER_TOWER_EXTRA` (300) per faction. Placement refuses a land builder on water
  (`CRANE_NEEDED_REASON`); AI players need `wet=True`. The sprite stands on a concrete caisson
  (`sprites.waterfront_decal`).
* **Concrete Sea Wall** (`SEA_WALL_ROLE` = `"sea_wall"`): a wall building (`wall=True`, 70 flat
  cost in `_FLAT_COST_BUILDINGS`, 700 hp, `water_mode "sea"`). `wall_plan` / `cmd_build_wall` take
  the role (sea wall when all builders are naval); the npf blocks it like any building in the
  water. Model `_sea_wall` (`wall_model(..., sea=True)`: concrete blocks over a dark plinth with
  blue marker lights), sprites `bank.wall(..., sea=True)`; sound treats it like a wall.
* **Landing Craft**: `weapons` empty (the `boat_flak` def stays for old content); turret replaced by
  a searchlight mast.
* **Corvette**: cost 1800, ability `"module"`; `Unit.ship_module` `"mining"` / `"aux"` (saved),
  `cmd_ship_module` only at an own Main Dock, back to Mining only with an empty deck. Mines are laid
  and reloaded only in Mining; each reloaded mine pays `MINE_RELOAD_COST` (500), the reload waits
  without oil. In Auxiliary `Unit.deck` holds one vehicle (`DECK_WEAPONS` roles: `rocket_truck`,
  `heavy`), kept out of `world.entities` and saved nested (`"deck"`; `saveload._check_passengers`
  validates it). Loading: `cmd_deck_board` (smart plan `"deck"`) sends the vehicle and the ship to
  a shore (`board_deck` order), `deck_load` stores it; `deck_unload` / `corvette_unload` (UNLOAD,
  Alt+right-click) put it ashore (`deck_unload` order). `sync_weapons` appends the deck weapons:
  Longbow = `tank_rocket_aa` + `tank_rocket_dz_ground` (designated only, `designated_bonus`),
  Bastion = `heavy_cannon`. The vehicle keeps hp / veterancy and dies with the ship (`kill`).
  Model variants `"vls"` (vertical launcher block) and `"turret2"` (second gun aft); the Support
  Ship's crane is the `"crane"` variant (Constructor only).
* **Trophy System**: cost 3000; `TrophyDef(needs_fortified=False)` on corvette, support ship and
  landing craft; the models show the launcher cups as a trophy extra.
* **HUD**: MODULE button (`G`, MINING / AUXILIARY), TANKER MODE shows TANKER / CONSTRUCTOR, info
  lines Module / Mode, crane build menu: Sea Oil Rig, Cannon Tower, Concrete Sea Wall.
* Tests: `tests/test_v63_naval3.py`.

## 70. AI: fleet patrols, marks from the sea, Recon Outpost, Longbow anti-air posts
Requests: "check the AI use of Ships, still not the best", "let AI use Sniper and
Recon Outposts with Artillery strikes", "deploy the Longbow as Anti-Air. Also deploy
Artillery". All in `wasteland/ai.py`; nothing in the simulation changed.

* **Profiles** (`PROFILES`): `navy_sweep` (normal / hard), `outposts` (0 / 1 / 1),
  `aa_posts` (0 / 1 / 2), `artillery` 0 / 2 / 3 (was 0 / 1 / 2), `warships` 1 / 3 / 5
  (was 1 / 2 / 4), `navy_after` 960 / 420 / 300 s (was 960 / 540 / 420).
* **Patrols** (`fleet["kind"] == "sweep"`): `_fleet_start_raid` finds no target ->
  `_fleet_start_sweep`: `_sweep_points` picks up to `FLEET_SWEEP_POINTS` water spots of
  the ships' water body on the enemy's side (grid of `FLEET_SWEEP_STEP` tiles, the one
  nearest to the enemy base first, then far apart), `_fleet_drive_sweep` attack-moves
  leg by leg (`FLEET_SWEEP_ARRIVE`, `FLEET_SWEEP_LEG`); a target from `_fleet_target`
  turns the patrol into a raid.  One ship stays home when three or more are ready;
  ships finished meanwhile join on the first leg.  `FLEET_SWEEP_PAUSE` between patrols.
  Counter `navy["sweeps"]`; the fleet dict saves `pts`, `i`, `wt`.
* **Sea mines**: wanted from the first Corvette (was the second), score 4.5, and they do
  not use up the `upgrades` budget (`_manage_research`).  On Islands a missing landing
  craft is replaced before more warships are bought (`_train_warships`).
* **Marks from the sea**: `_manage_snipers` adds ships with `mark_ready` to the mark
  artillery, `_arty_mark_range` gives their reach, `_bombard_marks` checks `mark_ready`
  (not `fortified`); `_manage_fleet` leaves a ship with order `bombard` alone.
* **Recon Outpost** (`self.outpost`, `_manage_outpost`, states `board` -> `move` ->
  `post` -> `back`): needs `_outpost_possible` (profile, Patrol Jeep with an
  `OutpostDef`, the upgrade on offer), Recon Drop researched (score 5.6 once home
  artillery or a Corvette exists), home artillery, `OUTPOST_AFTER`.  Two extra snipers
  are trained (`_outpost_crew_wanted`).  `_outpost_spot`: `OUTPOST_TILES` ahead of the
  home artillery, `OUTPOST_SIDE` off the way, out of known danger - what it marks is in
  the artillery's rings.  At its post `_mark_for(jeep, arty)` runs every think.  Below
  `OUTPOST_RETREAT_HP` it folds up and drives home; `OUTPOST_RETRY` before the next.
* **Longbow anti-air posts** (`self.aa_posts`, `_manage_aa_posts`): while
  `air_seen_t` is younger than `AA_POST_KEEP`, up to `aa_posts` home Longbows
  (`_is_aa_tank`) fortify next to the base core; afterwards they undeploy.
  `_is_artillery_truck` no longer counts units with `mark_when == "mobile"` (a Longbow
  was taken as home artillery and fortified into its air-only mode at the front).
* Saves: `outpost`, `outpost_next_t`, `outposts_formed`, `aa_posts`, `sweep_next_t`
  (old saves load without them).
* Tests: `tests/test_v69_ai_fleet_outpost.py`; `test_v57_ai_warships.py` and
  `test_v54_ai_boats.py` adapted to the new numbers.

## 71. AI corvette modules

Request: "Let the AI use the corvette auxiliary mode" (later: "even on easy it equips a few").
Coalition AI only (`_manage_aux`, called from `_manage_fleet` after the repair split; U-Boats
have no `"module"` ability). One job at a time, `aux_job` (saved under `"navy"` / `"aux"`).

* **Reasons** (`_aux_wanted`, by priority): a **Longbow** (`rocket_truck`) while enemy aircraft
  were seen within `AUX_AIR_TILES` (14) of an own ship / support ship / sea rig / the harbor, or
  a known enemy heliport plus `AUX_AIR_FLEET` (3) enemy aircraft seen in the last 150 s
  (`aux_air_t`, kept `AUX_AIR_S` = 180 s); a **Bastion** (`heavy`) while a fleet raid aims at a
  building or a sealift escort meets armed shore buildings (`aux_shore_t`, `AUX_SHORE_S` = 300 s),
  and on hard (`aux_spare`) on a spare corvette once it has 3+. Otherwise Mining.
* **How many** (`_aux_cap`): `min(aux_corvettes, max(1, corvettes // 2))`, 0 before `aux_after`:
  easy 1 from 1200 s and never trains a vehicle for it; normal 1; hard 2 (so with 2+ corvettes
  at least one stays Mining). Deck vehicles over the cap or without a reason are surplus.
* **Job** (`_aux_start` / `_aux_drive`; only ready ships on no raid / escort, not during a
  sealift): `"unload"` (surplus deck: `corvette_unload` at the shore nearest the harbor, the
  vehicle rejoins home defence) -> `"dock"` (sail to `ship_berth`, `cmd_ship_module` at the Main
  Dock) -> `"berth"` (wait for the vehicle, sail to `boat_berth(harbor, AUX_BERTH_TILES,
  ground_from=[vehicle])`) -> `"board"` (`cmd_deck_board`, the human's smart "deck" plan). An
  empty Auxiliary corvette without use goes back to Mining (`aux_resets`). The job's ship leaves
  the fleet's ready list; repairs still come first.
* **Vehicle** (`_aux_vehicles`, military think, before defence / escorts / waves): an own Longbow /
  Bastion from `home` (no wave, escort, raid ...) within `AUX_VEH_TILES` (40) of the harbor on
  its land; under attack only one that is not fighting. It leaves `home` (and the repair / salvo
  managers) and drives to the boarding shore. None at home: production (`_train_aux_vehicle`,
  after the warships) trains one from spare oil (`AUX_SPARE` 500 over the price, not while
  defending, once per job; normal / hard only), else the job gives up after `AUX_TRAIN_WAIT`
  (30 s). Any job gives up after `AUX_JOB_S` (90 s); the next waits `AUX_RETRY_S` (120 s).
* **Fleet**: auxiliary corvettes raid / escort / guard as before; convoy escorts prefer a Longbow
  corvette while aircraft are about and take a Bastion one last (`_aux_escort_rank`); only Mining
  corvettes lay mines (so no reload is paid for the others).
* **Losses**: `aux_decks` (ship -> deck role at the last look) counts a corvette lost with a
  vehicle aboard (`aux_losses`); a lost job ship ends the job.
* Counters in `navy`: `aux_equips`, `aux_unloads`, `aux_fails`, `aux_losses`, `aux_trains`,
  `aux_resets`, `aux_t` (first boarding).
* Islands game (seed 4, hard vs hard, 900 s, `test_v57` whole game): the Coalition's corvettes
  come at 720 s; one Longbow job (enemy aircraft over the harbor) started at 722 s and gave up at
  752 s - no Longbow at home and production defended the base - so no auxiliary corvette that
  game; the game, its save / load check and the other counters are unchanged.
* Tests: `tests/test_v64_ai_aux.py`.

Under attack the production trains no deck vehicle, except a Longbow for an
anti-aircraft job (it defends the base on its way to the dock).

Main's anti-air posts (section 70) fortify up to `aa_posts` home Longbows first: a
deck Longbow is only taken when one more than that stands at home.

## 72. Crane builds Main Dock, Refinery and Oil Depot

Request: "A construction ship can also build a Main Dock, Refinery and Depot. The Depot can also
be placed in the water". The "construction ship" is the Support Ship (`oil_tanker`) in
Constructor mode (section 69); the Main Dock is `harbor`, the Depot `oil_reservoir`.

* **Menu**: `data.construction_menu(faction, naval=True)` lists every building that has a
  `water_mode`, in `data.CRANE_MENU_ORDER`: Sea Oil Rig, Main Dock, Refinery, Oil Reservoir,
  Cannon Tower, Sea Wall. The bulldozer menu is unchanged. `Hud._crane_price` shows the water
  price of the "dual" cannon tower (1000); the dock, refinery and depot show their plain price
  (a refinery partly in the water costs `naval_cost` 2500, `World.build_cost`). The tooltip adds
  a "Crane: ..." line.
* **Dock / Refinery by a crane** (`World.placement_problem`): the footprint rules of
  `"shore"` / `"partial"` are those of the bulldozer; a naval builder now only has to reach open
  water next to the site (`npf` component of the ship, work range as for all crane jobs,
  `ship_build_spot`). A site whose ring has no open water (refinery on dry land) is refused with
  `CRANE_NO_WATER_REASON` ("No open water next to it for the ship"); a ship in another water
  body gets "The support ship cannot reach this place". A crane refuses buildings with no water
  mode (`CRANE_NOT_THIS_REASON`). `cmd_build` with a ship in Tanker mode emits
  `CRANE_NEEDED_REASON`.
* **Oil Reservoir** (`water_mode "dual"`, price 300 in both places: `_NO_WATER_SURCHARGE` keeps
  the cannon tower's surcharge off it): a crane builds it on all-water tiles (same rules as the
  cannon tower: no bridge, no land tile), a bulldozer on land; without a builder the tile
  decides. The contact rule (`_depot_contact`: an own refinery, also one with a water dock, or an
  own reservoir, on land or in the water) is unchanged. It is a normal building: `oil_store` 1000
  counts for `oil_capacity` once complete, `explodes_with_oil`, sellable, repairable, targetable;
  it blocks `npf` like any building in the water (and is no dock: tankers unload only at a
  refinery standing in the water, harvester paths use `pf` and are untouched).
* **AI**: unchanged; a computer player's reservoir and refinery placement still uses bulldozers
  and land tiles (an AI is refused water tiles of a "dual" building without `wet=True`).
* **Input / look**: `InputHandler._builders_for` picks ships for sea buildings and for "dual"
  ones on a water tile, bulldozers otherwise; `placement_info` judges the ghost with that builder
  (green / red tiles in the water for the cannon tower and depot too). The depot in the water
  stands on the same concrete caisson as the water cannon tower (`sprites.waterfront_decal`,
  `WorldRenderer.WATERFRONT_ROLES`); the Main Dock and Refinery models are unchanged.
* Tests: `tests/test_v65_crane_depot.py` (and the menu lines of `tests/test_v63_naval3.py`).

## 73. Auto designate

Snipers ("Sniper" / "Deadeye") and fortified Recon Outposts have an AUTO
DESIGNATE toggle: right-click on the DESIGNATE button (left-click still starts
the target mode or clears a running designation). `Unit.auto_designate` (saved)
makes an idle designator pick a target through `World.try_auto_designate`:
every `ACQUIRE_INTERVAL` it takes the visible enemy in reach it may designate
(aircraft included), most expensive first, then the nearest, preferring one no
own designator has yet. Such a designation (`Unit.designate_auto`, saved) is
dropped, not followed, when the target leaves the reach; manual designations
still follow. A sniper holding a mark never auto-designates. The button shows
"AUTO READY" / "AUTO ON TARGET".

## 74. Airfield and Gunship (Rust Raiders)

Request: a Raiders-only *airfield* (5 x the size of a heliport, 3000 oil) that houses a new
heavy aircraft, the *Gunship* (4000 oil; both prices flat, no Raiders discount): four propeller engines (a classic aircraft, no vertical take-off), a
cannon and a gatling; limited flight time (144 s, raised twice on request) and ammunition; circles a point and attacks
every unit or ship; medium armour; 2 flares against rockets (20 s reload each); can be
designated; 3 s taxi + 3 s roll before lift-off. Follow-up: helicopters may land on the airfield
to reload (at most 5) - and they block the Gunships' parking.

* **Data** (`data.py`): `GunshipDef` (`fuel` 144, `refuel_cost` 800, `refuel_time` 8, `orbit_radius`
  3.4 tiles, `taxi_time` 3, `roll_time` 3, `flares` 2, `flare_reload` 20, `flare_range` 5 tiles,
  `bingo` 0.15 = the share of the fuel at which it turns back, `home_reserve` 6 s) on `UnitDef.gunship`; weapons `gunship_cannon` (69 dmg, 8 tiles, 1.8 s, blast)
  and `gunship_gatling` (8 dmg, 6.5 tiles, 0.14 s, autocannon), both `targets_air=False`;
  the unit `gunship` (`armor="medium"`, `flying`, `ammo` 420, `factions=("raiders",)`); the
  building `airfield` (footprint `AIRFIELD_FOOTPRINT` 5 x 4, barracks, -50 power, `produces`
  gunship, `rearms_aircraft`, `heli_spots` 5). Airfield geometry constants `AIRFIELD_RUNWAY_*`,
  `AIRFIELD_APRON_Y`, `AIRFIELD_SPOTS` (five parking spots, tiles from the left).
* **State machine** (`wasteland/gunship.py`, called from `Unit.update` instead of the order
  dispatch; fields `gs_*` on `Unit`, saved): `parked -> taxi_out (3 s) -> roll (3 s, lift-off in
  the last third) -> air`; `air -> return -> hold -> final -> rollin (3 s) -> taxi_in (3 s) ->
  refuel -> parked`. Orders go through `World.split_gunships` at the top of `cmd_move`,
  `cmd_attack`, `cmd_attack_move`, `cmd_stop`, `cmd_patrol` (ignored), `cmd_land`, `cmd_rearm`:
  move / attack-move / attack set `gs_orbit` (attack: `gs_follow`, the circle follows the
  target), a parked gunship takes off when the runway is free; LAND = home and stay; RELOAD =
  the same; only the automatic return flies out again (`gs_back`). `air_layer` is True only while airborne, so a parked
  gunship is a ground target and flak / AA fire cannot hit it there.
* **Flight**: the unit steers itself (turn rate limited) around `gs_orbit`, aiming at the point
  `ORBIT_STEP` ahead on the circle; `_aim` picks the followed target or `find_target`. Fuel
  runs down while airborne; at `bingo` (or earlier: flight time home + `home_reserve`; or with an
  empty magazine) it turns back (`gs_back` keeps its circle). `hold` circles clockwise around the approach point (its
  north point is the approach point, flying east) until the runway and a bay are free, then
  `final` glides straight to the runway start. Fuel 0 in the air: `gunship_crash` and `kill`.
  No airfield left: it circles on until the fuel is out; parked / taxiing ones die with the
  airfield. A sandstorm calls airborne gunships home (they ignore the forced-landing code) and
  keeps them parked.
* **Refuel**: on the apron `refuel` waits (`gs_wait == "oil"`) until the owner has 800 oil, pays
  once, works `refuel_time` s, then fuel and magazine are full (`reloaded`, `gunship_refuel`).
* **Flares**: `gunship.flare_defence` (every tick, from `World.update`): an enemy `rocket` /
  `missile` projectile aimed at an airborne gunship within `flare_range` is destroyed, one
  charge used (`flare` event: effect + sound); charges come back one at a time (`gs_flare_t`).
* **Designation**: `_designatable` already accepted any visible enemy unit, so a Coalition
  sniper can designate a flying gunship (test).
* **Parking and helicopters**: the apron has five spots; a gunship is a big plane and takes `gunship.BAY_SPOTS` = 3
  neighbouring ones (it parks on the middle one), so an airfield holds one gunship plus two
  helicopters; `gunship.spots_used` counts three per
  gunship in `SLOT_STATES` (its bay `gs_slot` = the left of its three spots) and one per helicopter whose
  `dock_id` is the airfield (`Unit.dock_spot`). `BuildingDef.heli_spots` marks a multi-spot
  landing field: `World.dock_free` / `claim_pad` / `refresh_dock` / `nearest_rearm_pad`,
  `Building.pad_point_for` and `Unit._land_on` / `release_dock` are spot aware (a heliport
  keeps its single pad). Helicopters take the far-end spot first; the sixth waits in the
  normal pad queue. Production of a gunship waits (`item["wait"] = "room"`) while no three
  neighbouring spots are free, and a returning gunship circles in `hold` until a bay is free.
* **UI**: the sidebar shows the state, a fuel bar, the flares and what it waits for
  (`world.ability_state` -> `"gunship"`, `hud._gunship_lines`); no LAND button, RELOAD
  reads "TO AIRFIELD"; no PATROL button; a fuel bar and one pip per flare charge under the
  unit; models `_gunship` (four lift props, side cannon, gatling) and `_airfield` (runway,
  taxi lane, five apron spots, control tower, hangar); `flare`, `gunship_*` sounds / effects.
* The AI does not build or fly gunships (it builds no airfield); its helicopters may land on an
  airfield like on a heliport.
* **Landing** uses no fuel once the runway and a bay are free (`HOLD` lining up, `FINAL`), so a
  gunship only runs dry waiting when the airfield is full.
* **Waiting circle**: `HOLD_RADIUS` 3.5 tiles must exceed the turning circle (speed / turn_rate,
  about 3 tiles); with the old 2 tiles a gunship coming from the south or east never lined up and
  crashed.  Near the south edge the circle lies north of the approach point, near the west edge the
  approach point moves in.
* **Requirements**: the airfield needs the com station, the gunship the science center.
* **Incendiary cannon**: `gunship_cannon` has `fire=INCENDIARY_PATCH` (1.1 tiles, 3 s) and `ignites`
  (oil rigs); the Raiders' Napalm upgrade applies.
* **Map edge**: `_steer` lets a gunship (only it) fly up to `EDGE_TILES` = 24 past the edge; clamped at
  the edge it got stuck.  `World.is_visible_to` treats it as standing on the nearest edge tile.
* **Flare effect** (`Effects.flares`): four pairs of burning stars with smoke trails.
* **Helicopters and repair**: the airfield also builds the Raiders' helicopters (`produces`
  gunship, light_heli, heavy_heli; for the Raiders `produced_at` = heliport or airfield).  A damaged
  gunship is repaired on the apron (`GunshipDef.repair_rate` 30 hp/s, `repair_cost` 0.25: a full
  repair costs a quarter of its price; after the refuel is paid).  It stays until repaired
  (`gs_wait == "repair"`) after a landing; without oil nothing holds it back.  The Repair Depot
  does not take gunships.
* Tests: `tests/test_v71_airfield_gunship.py` (the file name predates the section number).
* Model: `_gunship` is a straight-winged propeller plane - fuselage with nose glazing, high
  wing with four engines and forward propeller blades (static, no rotor), T-tail, tricycle gear;
  it has no `rotor` (tests: `ROTOR_ROLES` only lists the helicopters).
* Guns and battle zone: both guns reach `data.GUNSHIP_GUN_RANGE` = 6.0 x 2.1 = 12.6 tiles (the
  fortified Artillery's range) and the orbit radius is 12 tiles (`GunshipDef.orbit_radius`), so
  the point it circles is always in reach. AUTO ATTACK (`World.cmd_gunship_auto`, button / key
  P, `Unit.gs_auto`, saved): off, the aircraft only fires once it has entered the battle zone
  (`gs_engaged`, within `ENGAGE_FACTOR` = 1.5 x the radius of the circle centre; reset on every
  new order and after a refuel); on, it shoots on the way out and back as well. The sidebar
  says which: "Guns cold until the battle zone", "In the battle zone - guns hot",
  "Auto attack: shoots all the way".


## 75. Naval, gunship and airfield graphics
Request: "Improve the naval, gunship and airport graphics". Drawing only; no rule changed.
- **Gunship:** new model (glazed nose with shark mouth, tapered wing, four nacelles, swept fin,
  guns out of the starboard flank). `UnitModel.props` lists `(x, y, z, radius)` of forward-facing
  propellers; `SpriteBank.props()` gives cached spinning or still sprites, and the view keeps them
  still while the plane is parked or refuelling.
- **Airfield:** markings, tyre marks, three round hangars, tower with a turning radar (`spinner`),
  fuel dump. `models.AIRFIELD_LIGHTS` are the edge lights; `view._runway_lights` runs a bright pair
  along the runway while the building is complete, enabled and powered.
- **Ships and sea buildings:** more deck detail and lighter colours on the Oil Tanker, Corvette,
  U-Boat, Landing Craft, Main Dock and Sea Oil Rig. `view._nav_lights` draws red (port) and green
  (starboard) lights on ships and the gunship; never on a submerged or hidden boat.

## 76. Mortar Team and Special Force Training

* **Mortar Team** (`mortar_team`, Coalition only, barracks, needs a factory (`vehicle_factory`), 250 oil, 12 s, 120 hp, speed 28,
  radius 6). No weapon while mobile; `FortifyDef(deploy_time=3, range_mult=1, fortified_weapons=("mortar_grenade",))`,
  so `Unit.sync_weapons` arms it once fortified (the default fortify damage resistance vs bullets also applies).
  `UnitDef.can_attack_cmd` is also true for units with fortified weapons.
* **`mortar_grenade`**: 45 damage, 3 - 9.5 tiles (`min_range` 3), cooldown 4 s, `indirect` (over walls), ground only,
  unguided shell (`homing=False`, speed 260), splash 42 px (1.3 tiles, falloff 0.6), warhead `mortar` (infantry 1.0, light
  0.6, medium 0.3, heavy 0.12, building 0.2, air 0). **Scatter**: new `WeaponDef.scatter` (px); `World.fire` /
  `fire_at_point` move the aim point to a uniform random point of that disc with the world RNG
  (`World.scatter_point`, `data.MORTAR_SCATTER_PX` = half a tile, independent of the distance), so it is deterministic.
  A fortified infantry unit with a fortify seat turns its body towards the target (no turret).
* **Seat** (`UnitDef.fortify_seat` + `crew_seat`, `troop_capacity = 1`): reuses the Bastion plumbing (`can_load`,
  `cmd_board`, `update_crew_seat`, UNLOAD, passengers saved inside the carrier). `can_load` only accepts an ordinary
  infantry unit while the team is `fortified` (no second mortar team, no unit that is itself deploying). The rider shoots
  with its own weapons (not while the team holds fire); a **medic** heals (`World._seat_heal`: the team and up to 3 hurt
  own infantry within its heal range); an **engineer** repairs the team. When the team leaves the fortified state
  (`release_seat`) or dies (always bails out, like the jeep) the rider is put next to it. Saves validate the seat
  (`saveload._check_passengers`).
* **Special Force Training** (`special_forces`, Coalition only; the Rust Raiders get "Not available to the Rust Raiders."):
  Science Center, 1500 oil, 60 s, `roles` = every `category == "infantry"` role, `range_mult` 1.10 and the new
  `UpgradeDef.speed_mult` 1.10 (`Entity.upgrade_speed`, used in `Unit.step_move`; sight unchanged). Glyph `commando`
  in `upgrade_icons`.
* **UI / art / sound**: info panel "Seat: Soldier" / hints, weapon text "Mortar Grenade (fortified only, ground only, min
  3 tiles)"; model `_mortar_team` (slung tube; `deploy` and `fortified` variants with sandbags; extra `riders1` = the
  seated soldier); sound class `mortar` (thump, always with the shell whistle), `SYNTH_VERSION` 18.
* **Mortar Jeep** (`UnitDef.mortar_jeep = MortarJeepDef()` on the Coalition Patrol Jeep; mirrors the Recon Outpost):
  `World.mortar_jeep_check` / `update_mortar_jeep` (every tick) set `Unit.mortar_active` (saved) when a Mortar Team
  is on board and the owner has a finished Repair Depot (`repair_station`); `sync_weapons` then swaps the machine
  gun for `mortar_grenade` (same numbers and scatter as the team, no fortification). It fires only while standing
  still (`Unit.update`: `can_fire` is off while `moving`), the body turns to the target. A Mortar Team takes two
  seats (`Unit.slot_of` = 2; `can_load` / `cmd_board` count slots), so no second rider fits. Losing the depot turns
  it back into a plain jeep carrying the team (UNLOAD works as always). Special Force Training reaches it through
  `Unit.upgrade_mortar` (the Mortar Team role's range factor; the speed bonus is infantry only). View: sprite
  extra `mortar` (tube on the bed) and turret variant `mortar` (bare post instead of the pintle gun); HUD line
  "Mortar Jeep"; `display_name` "Mortar Jeep"; event `mortar_jeep`.
* The AI uses mortar teams since section 77.
* Tests: `tests/test_v67_mortar.py` (the file name predates the section number).

### 76.x Medic is Coalition only

The Medic (`medic`) and Advanced Medic Training (`medic_training`) are `factions=("coalition",)`. The Rust
Raiders can neither train a Medic nor research the upgrade (tooltip "Not available to the Rust Raiders.").
Raiders medics inside an older save keep working: the role stays defined, only production and research are gated.

## 77. The Coalition AI uses Mortar Teams, the Mortar Jeep and Special Force Training

Code: `wasteland/ai.py` (section 77 block before "scouting"), tests `tests/test_v68_ai_mortar.py`. Coalition only
(`_mortar_on`); the Rust Raiders have no Mortar Team, so for them nothing here runs and the saved `mortar` block stays
empty. Profile keys: `mortar_teams` (easy 0, normal 1, hard 2), `mortar_jeeps` (0, 1, 1), `mortar_attack` (hard),
`special_forces` (easy 1 = only after 20 min when rich, normal / hard 2).

* **Training** (`_train_mortar`, after the corvette-deck vehicle in `_think_production`): not in `ARMY_ROLES` (it is no
  army unit and has no unit-mix weight). Needs `can_produce` (so the Factory), game time >= 200 s, >= 4 combat units, oil
  >= price + `MORTAR_SPARE` (300) beyond the reserve, `MORTAR_GAP` (60 s) since the last one, and not (under attack with
  fewer than 4 fighters). Cap `_mortar_cap`: profile value, hard + 1 once it owns 4+ ground combat vehicles (3). Teams
  riding in a jeep count (`_mortar_total`: passengers are no entities).
* **Out of the army**: `_classify_units` skips `fortify_seat` units and the jeep of the running job, so teams never join
  the blob, a wave or the defence; they have their own manager `_manage_mortar` (military think, after the MedVehicle).
* **Fire posts** (`_mortar_team_step`, per-team record in `AIController.mortar`: `mode` `def` / `atk`, `ref`, `post`,
  `tgt_t`, `seat_next`). `def`: `_mortar_post` 5 - 8 tiles behind the defence line towards the base (`_mortar_def_ref`:
  a threat within 22 tiles of the base for 45 s, else the staging point), spot from `_open_spot_near` (the artillery's
  rules). `atk` (`mortar_attack`, hard): when an attack wave's centre is within 22 tiles of its target
  (`_mortar_attack_ref`) the post is 7 - 9 tiles from the target on the base's side (tries 8, 7, 9, 6.5 tiles and angles
  up to 0.9 rad, 4 - 9.2 tiles from the target, teams fanned out by slot), never within a known enemy tower's reach
  (`_in_tower_range`: light / cannon tower radius + 0.5); none found -> it waits. The team walks there, fortifies and
  stays. An `atk` team packs up (`cmd_fortify(False)`) when the wave ends or its target moves > 12 tiles, or after
  `MORTAR_IDLE_S` (40 s) fortified without a target (the idle clock starts when it stands fortified); then it takes a new
  post. A `def` team is only moved when the front left (16 tiles) and it had no target for 2 minutes. An already
  fortified team found by a load stays where it is.
* **Seat** (`_mortar_seat_step`; the AI had no Bastion seat code, so this is the first): a fortified `def` team without
  rider, not while the base is threatened: an idle home medic first, else (>= 4 home fighters) a soldier / rocket soldier,
  nearest to the team, `cmd_board`. Only `home` units, so never wave units. One job `mortar_seat` {team, unit, t}:
  success when the unit is in `team.passengers` (a passenger is no entity any more), after `MORTAR_SEAT_S` (60 s) it is
  stopped and that team waits `MORTAR_SEAT_RETRY` (120 s) (the corvette-deck pattern).
* **Mortar Jeep** (`_mortar_jeep_step` / `_mortar_jeep_drive`, job `mortar_jeep` {jeep, team, state, t, st, spot, ref}):
  with a finished Repair Depot, a team and an idle empty Patrol Jeep from `home` (not the outpost / scout jeep, hp >= 70 %)
  and no threat, `board`: the team unfortifies (its rider gets out), `cmd_board`s, 60 s limit (else retry in 120 s); both
  seats are taken so no second rider is added. Cap: one jeep; normal only with a spare team (>= 2), easy never. `post`:
  the same posts as the teams (6 - 8 tiles behind the line / 8 tiles from a hard wave's target), it stands still and fires;
  `back`: an enemy ground unit within 3.2 tiles (the 3-tile dead zone) -> it drives 7 tiles away from it (leaning
  towards the base), resumes when nothing is within 4.4 tiles, and does not drive to a post spot an enemy stands next to;
  `repair`: below 50 % hp it goes to a repair station (`cmd_repair`, costs oil), back to the post at 90 %. Without the
  Depot the jeep reverts: state `unload` (`cmd_unload_here` until empty), the team is a free team again, jeep and team
  rejoin the normal handling (job gone, 120 s pause).
* **Special Force Training** (`_special_forces_due`, `_wanted_upgrades`, `_manage_research`): wanted (score 3.5) when
  the player has >= 6 infantry or a Mortar Team (normal / hard), easy after 20 min (`SPECIAL_FORCES_EASY_S`) with oil
  above `SPARE_OIL`. Like Sea Mines it is outside the `upgrades` budget. `data.upgrade_available` keeps the Raiders out.
* **Save**: `to_dict()["mortar"]` {teams, seat, jeep, jeep_next_t, train_t, stats}; `_load_mortar` validates every field
  (old or broken saves: defaults). Statistics `AIController.mortar_stats` (`MORTAR_STATS`).
* Limits: the team walks alone to an attack post (speed 28); posts need a known target position and known towers
  (`known_buildings`); only towers count as enemy reach, not flak guns, sandbags or HQ; `MORTAR_ATK` posts are chosen once
  per target (a new one only after the target moves 12 tiles).

## 78. Cannon, artillery, rocket and explosion sounds
Request: "Improve the explosion and firing sounds off the cannons, artillery and rockets (incl.
Launches)". Sound only; `SYNTH_VERSION` 19. Measured before: cannon shots had ~77% of their energy
in one 100-300 Hz hump and 5% in 300-1000 Hz; rockets were mostly hiss above 1 kHz.
- `_layers`: noise in bands, each with its own level (RMS), decay and attack, so highs die first and
  lows roll on. `_shock`: pressure wave plus small extra fronts. `_thud`: low boom with overtones.
  `_outdoors`: ground slap, diffuse tail, blurred echoes off the hills.
- `_heavy_gun(size, ...)` makes `cannon`, `tank_cannon`, `tower_cannon`, `naval_cannon` (new) and
  `artillery`: muzzle gas push, shell tearing the air, breech and case after the shot.
- `_launch(size, ...)` replaces `_rocket`: tube bang, motor in four bands, exhaust crackle, sliding
  ground reflection (`_doubled`). New `heavy_rocket` (Longbow) and `torpedo`; the cruise missile
  launch uses it too.
- `_boom` (hits, explosions, bombs) uses the same layers plus a second fuel-air push and thumping
  wreckage. New `shell_burst` for Artillery and gunship shells.
- Routing: `impact` events carry `weapon`; `_WEAPON_IMPACT` picks a heavier hit per weapon.
- Fixed: `artillery` had no category (it was mixed as a UI sound) and no loudness entry; the
  Corvette's cannon still used the autocannon sound.

## 79. Engine sounds: buggy, helicopters, gunship
Request: "Make better engine sound for the buggy and helicopters and aircraft." Sound only;
`SYNTH_VERSION` 20.
- **Light vehicles** (`loop_light`, `rev_light`; buggy and jeeps): `_buggy_loop` / `_buggy_rev`.
  `_pipe_pulse` makes each firing a ringing exhaust note plus rasp instead of a puff of noise;
  four cylinders fire with unequal level and timing (`_CYL_LEVEL`, `_CYL_LATE`), which gives the
  burble. Fan whirr, valve ticks, intake roar. The rev is blip, clutch sag, pull away.
- **Helicopters** (`rotor_light`, `rotor_heavy`, `heli_takeoff`, `heli_land`): `_blade_pass`
  (pressure swing + blade slap), a buzzing tail rotor (`_harm`), `_turbine` (two beating whine
  tones, octave, jet hiss) and downwash in sharp pulses.
- **Gunship:** new loop `prop_plane` (`_prop_loop`): four propellers at `_PROP_HZ`, slightly out of
  step so the drone beats, plus exhaust bark and air. It is a bed, not a 2 s burst: `_scan_units`
  keeps it on from the taxi out to the taxi in, at the level `_PROP_LEVEL[gs_state]` (full in the
  take-off roll and in the air, off when parked). The change to `ROLL` plays `prop_takeoff` (full
  throttle, peak at lift-off, then down to the drone's notes; `SYNTH_VERSION` 21). `gunship_taxi` plays the new `prop_runup`
  (engines start one after the other and run up). Before, the gunship used the helicopter rotor.

## 80. Teams

Players can be allied. Every player has a team (`Player.team`, default: its own pid, the classic
free-for-all). With the default nothing changes: `World._team_mode` is False and every team rule
is skipped (same simulation, tick for tick).

**API** (`wasteland/world.py`)
- `Player.team: int` (a property: assigning it refreshes the world's caches). Slots of
  `World(players=[...])` take an optional `"team": int` (missing / not an int: the slot index);
  `World.player_slots` and `app.sanitize_players` (int with `0 <= team < slots`, else the slot
  index) pass it through. `World.set_team(pid, team)` is the same as assigning `Player.team`.
- `World.allied(a, b)` / `World.hostile(a, b)`: same team / not. A player is its own ally; an
  unknown, negative or `None` pid is hostile to everyone but itself.
- `World.team_pids(pid)`: the pids of `pid`'s team, `pid` included.
- `World.winning_team` (team id or None) and `World.has_won(pid)`.
- Caches, rebuilt by `World._sync_teams`: `_team` (team per pid; hot loops compare
  `team[a.owner] != team[b.owner]`), `_mates` (team pids per pid), `_team_mode`.
- Saves: `Player.to_dict` writes `"team"`; a save without it loads as a free-for-all.

**Rules**
- *Targeting.* Nothing picks an ally by itself: `World.find_target`, the keep-target checks in
  `entities.py` (idle / guard, attack-move, patrol, fire at will, passengers), retaliation and
  the under-attack alert (`World.damage`), auto-designation, the knife rush, sabotage, remote
  charges, ramming, `gunship._aim`. A right-click on an ally's unit or building is a plain
  move (`World._smart_plan`). Orders stay own-only: an ally's units, transports, pads, garrisons
  and repair stations cannot be commanded or used.
- *Force attack.* The ATTACK command on an ally works exactly like on an own unit
  (`cmd_attack(force=True)`, `attack_action` says `"force_attack"`); without `force` it is refused.
- *Damage.* Wherever the shooter's own units are spared, allies are spared the same way: direct
  hits and splash (`World._projectile_impact`, `_shell_hit`), crushing, sea mines, trophy systems and flares,
  rigs set alight by a stray shot. What hurts own units hurts allies too (fire, barrels, charges,
  forced fire). Damage between allies never counts as an attack: no alert, no retaliation, no
  kill statistics.
- *Vision.* `World._update_fog` ORs the `visible` arrays within every team of two or more
  (`_share_team_vision`) and adds the result to each member's `explored`; `_reveal_circle` reveals
  for the whole team. `World.is_visible_to` treats an ally's entity as one's own (hidden snipers,
  mutants, submerged boats and scanner boxes included) and sees what any ally sees (designations,
  defence and scanner detection). `mine_visible_to` shows allies' mines and what allies' radar found.
- *Victory.* `World._check_victory`: the game ends when all surviving players are on one team.
  `World.winner` stays a pid (the lowest surviving pid of the winning team); the `game_over` event
  then also carries `winners` (pids) and `team`. `has_won(pid)` is true for every surviving
  member of the winning team; a defeated player has lost, whatever its team does later.
- *AI.* `AIController._enemy_pids` and `_enemy_starts` skip allies, so team mates never enter the
  known buildings, threats or targets. The AI does not coordinate with its allies.
## 81. Multiplayer

Request: a multiplayer mode behind its own main-menu button; create a game
(server) or search the lobby for one; an encrypted lobby chat; in-game
messages to team-mates or all (Enter opens the box and sends, default
team-mates); map markings for notification or help.

### 81.1 Modules
| module | content |
|---|---|
| `netcrypto.py` | X25519 (RFC 7748), ChaCha20-Poly1305 (RFC 8439), HKDF-SHA256, `session_keys`, `Cipher` (counter nonce). Plain Python, checked against the RFC vectors. |
| `net.py` | `Conn` (non-blocking TCP, 4-byte length frames, JSON, zlib above 400 bytes, sealed after the hello), `LanBrowser` (UDP query on port 47624), `Session` -> `HostSession` / `ClientSession`. No pygame, no threads: `pump()` once a frame. |
| `multiplayer.py` | `MultiplayerScene` (browser), `LobbyScene`, `NetPauseScene`, `NetGameScene`; the window-free helpers `world_hash`, `WorldProxy`, `apply_command`, `snapshot` / `restore`, `game_options`. |

`App.open_multiplayer()` pushes the browser; `App.start_network_game(session)`
loads the battle through `LoadingScene(new_game=..., net=session)`, which
pumps the session while it works, names the players (`Player.nick`, shown
by `Player.label`) and builds a `NetGameScene` with `human_pid = session.pid`.
`App.step` calls `update_background(dt)` of a game scene with
`runs_in_background` that is covered by a menu, so the battle never pauses.
`GameScene.update` stops its step loop when `sim_tick()` returns False.

### 81.2 Connection and encryption
1. Client -> host, plain: `{"hello": "wasteland", "v": PROTO, "pub": hex}`;
   host answers the same with its own fresh public key.
2. Both compute the X25519 secret; `session_keys(secret, host_pub,
   client_pub, password)` gives one ChaCha20-Poly1305 key per direction
   (HKDF, the SHA-256 of the password is part of the input key) and the
   three-word safety code (derived without the password).
3. Every later frame is `seal(counter nonce, flag byte + JSON)`. A wrong
   password, a changed, replayed or reordered frame fails to open and
   closes the connection.
Idle connections send `{"t": "ka"}` every `KEEPALIVE` s; `TIMEOUT` is 45 s
(a client may block for a while when it builds its sprites).

### 81.3 Lobby
The host owns `lobby = {"name", "options", "slots"}` and sends it to every
joined client after each change (`{"t": "lobby"}`). A slot is `{"kind":
"human" | "ai" | "open" | "closed", "name", "cid", "faction", "team",
"difficulty"}`; there are `max_players(map_size)` of them, slot 0 is the
host. Client messages: `join`, `chat`, `slot` (own faction / team), `leave`.
Host calls: `set_option`, `set_slot` (open / closed / AI, removes a guest),
`set_slot_attr`, `start()` (needs two players on two teams). `start` sends
`{"t": "start", options, players, pid}`: the used slots in order are the
world's players (`game_options` turns it into `World(...)` arguments, with
`team`, section 80), teams renumbered from 0.

`LobbyScene` is laid out like `NewGameScene` (request: "a new multiplayer
game looks like a new game, with additional chat"): player table (faction,
team, slot kind / AI difficulty), the same map option widgets, seed with
RANDOMISE, and the live map preview from the shared `app.preview_cache`
(`map_key()` follows the lobby, 0.25 s debounce); the chat sits under the
preview. Guests get the option widgets in `readonly` (drawn, never given
events).

### 81.4 Lockstep
* A turn is `TURN_TICKS` = 3 ticks. Before the first tick of turn *k*
  `NetGameScene.sim_tick` asks `session.can_run(k)`: a client may if it
  holds the command list of *k*; the host may unless a client is not loaded
  or more than `MAX_LAG_TURNS` behind ("Waiting for ..."), and on entering
  *k* it closes the list of turn *k* + `INPUT_DELAY` (2) and sends it.
* `GameScene.world` is a `WorldProxy`: reads go to the real world
  (`NetGameScene.sim`), a `cmd_*` call is sent (`session.send_cmd`) and
  returns a prediction (the list length, True, or `attack_action` for
  `cmd_attack_at`). HUD and input need no change.
* `apply_command(world, [pid, name, args, kwargs], allowed)` runs a command
  on every computer: only `cmd_*` names, the first argument reduced to the
  entities `pid` owns (dropped when none is left), exceptions swallowed.
  Computer players run on every computer from the same seed.
* `[pid, "_left", [], {}]` (a lost connection) turns the player into a
  normal-difficulty AI in the same tick everywhere.
* Clients behind the host add up to 4 extra ticks per frame.

### 81.5 Drift repair
Every `HASH_EVERY` (20) turns each computer reports `world_hash` (tick,
entity ids / owners, positions and health rounded to 1/16, oil, defeats).
On a difference the host, at its next turn start, sends `snapshot()` (the
save-game dict of world and AIs, about 30 kB compressed) with a new epoch
and loads it itself; clients load it and continue from that turn with the
command lists they already hold (kept for 60 turns). Reports of an older
epoch are ignored. `NetGameScene._load` swaps the world in place
(`renderer.set_world`, `terrain.map`, `camera.set_map`). Float results of
`math` functions can differ between operating systems, so this is what
keeps a Windows / Linux game together.

### 81.6 Chat and markers
Not part of the simulation. `{"t": "gc", text, scope}` and `{"t": "pg",
x, y, kind}` go to the host, which relays them to the sender's team
(`scope == "team"`, all markers) or to everybody. `NetGameScene` keeps
`chat_log` (lines fade after `CHAT_LIFETIME`) and `pings` (`PING_LIFETIME`,
drawn on the battlefield and the minimap). Keys: Enter opens / sends, Tab
switches the scope, Esc cancels, Shift+Enter opens "to all"; Alt + left /
right click sets an "attention" / "help" marker. While the box is open
no key reaches the game. Default scope: team if a human ally exists.

### 81.7 Limits
No central server (LAN search or address); no saving, loading or pausing;
nobody can join a running battle; the host leaving ends the game; the
plain-Python cipher is not constant-time. All players need the same game
version: `PROTO` changes with the wire format and with the map generator (section 109).

## 82. U-Boat: size, deck rocket, sounds; the gunship's home base

Requests: a U-Boat sound of its own ("water that is pushed and submerged a
ping"), the U-Boat 30 % larger, a rocket it fires on the surface at ground
and air targets that starts vertically and has the Artillery's range; a
gunship's home base is the airfield it was built at.

* **Size:** `models.U_BOAT_SCALE = 1.3` scales the body, the submerged
  variant, the waterline and the muzzle; `radius` 16 -> 21.
* **Deck rocket:** weapon `sub_rocket` (90 damage, 12.6 tiles = a fortified
  Artillery's reach, 5 s, ground and air, homing). Two new `WeaponDef`
  fields:
  * `surface_only` - `Entity._stowed(w)` is True while `sub_state` is not
    `"surf"`; `weapon_hits`, `can_attack`, `range_vs` and the fire loop skip
    such a weapon, so a submerged boat still only looks for torpedo targets.
  * `boost` - seconds of vertical launch. `Projectile.boost_t` counts it
    down: the rocket climbs at `BOOST_CLIMB` px/s over the launch point,
    then flies on as usual from that height (`sz`). The view draws it nose
    up meanwhile. A weapon with `boost` needs no aim of the hull.
* **Sounds:** `SUB_LOOP` ("loop_sub": a surging rush of pushed water, the
  deep, a faint electric hum - no diesel) replaces the ship loop for
  `submarine` units; a move order answers with `sub_ping` while submerged
  and with nothing but the water burst on the surface (no horn). The
  `sub_state` event plays `sub_dive` (vents, rush, bubbles) and
  `sub_surface` (tanks blown, the hull breaks the surface); while the boat
  is still hidden only its owner hears it.
* **Gunship home:** already the rule of section 71 (`gs_home` is set in
  `on_spawn` and only replaced by the nearest airfield once the home is
  gone); now pinned by a test.

## 83. Raiders' Speed Boat

Request: "The rust raider now have a speed boat which has a auto cannon,
like the ifv. It's a faster and has medium armor."

Unit `speed_boat` (Raiders only, built at the harbor): naval, medium
armour, base 380 hp / speed 74 / cost 800 (Raiders: 323 hp, 83, 720 oil),
weapon `ifv_cannon` (the IFV's auto cannon: ground and air). Every other
ship does 43-49, so it is nearly twice as fast, and still slower than an
IFV or a buggy on land. Model `models._speed_boat` (planing hull, open
cockpit, two outboards, a foredeck turret); it uses the ship engine loop
and horn. The AI does not build it (`WARSHIP_ROLES` is unchanged).

### 83.1 Raiders prices set by hand
Request: "Cost: Scrap Crawler 1500. Flametank 1200. Flak jeep 600. Screamer
Truck 700. Buggy 300." `data._RAIDER_COSTS` holds the Raiders' final oil
price per role and is applied last in the unit build loop, after the faction
discount (was 1080 / 1000 / 540 / 720 / 360). Coalition prices are unchanged.

### 83.2 Water bed for the Corvette, a mix for the tanker, ping only when dived
Request: "The uboat loop is also good for the corvette and tanker. And dived
it should be the ping only. The tanker has also the current sound so mix it."
`_loop_of`: Corvette -> `SUB_LOOP` (it keeps its horn), Oil Tanker ->
`TANKER_LOOP` (`_tanker_loop`: ship diesel + water bed, horn kept). A
submerged U-Boat starts no move burst any more: only `sub_ping` answers.
Landing craft and Speed Boat keep the diesel loop.

### 83.3 Speed Boat engine
Request: "speed boat shall have of course a sound of a faster boat".
`SPEEDBOAT_LOOP` (`_speedboat_loop`): two detuned high-revving outboards,
spray and the hull slapping the waves; played as the usual move burst, no
horn.

### 83.4 Corvette: diesel again, heavy armour
Request: "Thd corvette keeps it's diesel sound and has heavy armor." The
Corvette is back on `SHIP_LOOP` (`_WATER_BED_ROLES` is empty) and its armour
class is `heavy` (was medium); hp unchanged.

## 84. AI: airfield and Gunships, earlier navy, Longbow air defence
Requests: "Let the AI build the airfield and gunship. Improve the AI to also build ships in the
game. Currently on normal it doesn't do it", "I also see no longbow fortified for air defense".
All in `wasteland/ai.py`; no rule of the simulation changed. Tests: `tests/test_v80_ai_gunship_navy.py`.

* **Earlier navy** (`_navy_shared`, `navy_why = "shared"`): off Islands maps a navy used to wait until
  an enemy ship or shore building had been scouted. Now a home water that also comes within
  `navy_shared` (40) tiles of an enemy start latches it at once, on every difficulty. Checked after
  "ships" / "attacked" / "reach"; a lone lake next to the base still brings no navy, so most Normal
  water maps stay without ships. Like "reach" it gives way to the sea oil field's water.
  `navy_after` normal 330 s (was 420); the harbor is saved for `navy_save` s later.
* **`_save_for_big`**: the first harbor / warship / airfield / gunship is saved for once the army stands,
  or `BIG_WAIT_S` after it became due (attack waves kept the army small, so it was put off for ever).
  A warship leaves the price of a sea oil rig alone while the crane waits for it.
* **Airfield** (Raiders; `gunships` 1 / 1 / 2, `airfield_after` 1200 / 780 / 600 s): after the com station
  and the science center, sited behind the base. Other aircraft are never built there (its apron belongs
  to the gunships), it gets no rally point.
* **Gunships** (`_train_gunship`, `_manage_gunships`): not in the army lists. Over ground attackers of
  the base first, else a sortie to the best known building whose `_air_danger` stays below
  `bomb_danger * GUNSHIP_DANGER` (patience raises it, an own wave there halves it), `GUNSHIP_JOB_S` per
  target; only with the oil for the refuel. Below `gunship_hp` it goes home for repairs and avoids that
  spot for `GUNSHIP_RETRY`. Home before a sandstorm. State saved under `gunships`.
* **Longbow anti-air posts** (section 70 extended): `aa_posts` 1 / 2 / 3 (was 0 / 1 / 2). `_aa_posts_wanted`:
  all while aircraft were seen in the last `AA_POST_KEEP` s, one once the enemy is known to fly
  (aircraft seen before, a heliport / airfield known) or from `aa_after` (1080 / 660 / 480 s) on.
  `_train_aa_tank` trains the missing ones (before, only a Longbow that happened to be at home was used).

## 85. Helicopters use every free pad; the U-Boat's hull comes up 2 s after the shot
Requests: "When helicopters land to change mode or reload they shall use every free port nearby. Not
just the one was selected", "The uboat does appear 2s after the shot on the surface". Tests:
`tests/test_v81_pads_uboat.py`.

* `World.pad_open(pad, u)`: a landing slot is free and not already claimed by another own helicopter on
  its way (airfields count their spots). `free_pad_near(pad, u, x, y)`: the nearest open pad within
  `PAD_SPREAD_TILES` (24) of `pad`.
* `cmd_land(ids, pad_id)`: the nearest helicopter gets the clicked pad, the others the open pads around
  it; the rest queue at the clicked one. One already landed elsewhere stays when that pad is taken.
  `nearest_rearm_pad` (RELOAD, automatic rearming) prefers an open pad the same way, `_switch_pad` (mode
  switch beside a pad) one nobody else heads for.
* `Unit._update_rearm`: on every scan a helicopter whose pad is taken changes over to an open one nearby,
  so nobody hovers beside a free pad.
* U-Boat: the simulation already kept it hidden for `SUB_SURFACE_TIME` (2 s) after the first torpedo, but
  the renderer drew the hull as soon as it fired. `WorldRenderer._submerged` now covers `"surfacing"` too.

## 86. Screenshots with F12
Request: "Screenshots can be made with f12". `App.dispatch` catches F12 before
any scene (game, menus, chat box) and `App.step` saves the frame just drawn
with `save_screenshot` to `settings.screenshots_dir()` (time-stamped PNG, a
counter for several within one second). The confirmation is drawn after the
capture, so it never shows up in a picture.

## 87. Longbow price
Request: "The longbow cost now 1000". `_COALITION_ROCKET_TANK["cost"]` (was
800); the Raiders' Screamer Truck stays at 700.

## 88. Prices: Science Center, cruise missile, upgrades
Request: "Science center cost now 3000. And the cruise missle cost 3500. The
upgrade, cannon, artillery shells cost 2500. Special force training cost 2000.
Drill improvement 3000. Seamines 2000." Science Center 1500 -> 3000, flat for
both factions; `MissileDef.cost` 3000 -> 3500 (per shot, the launcher stays at
2000); 150mm Cannon 1500 and Advanced Artillery Shells 1800 -> 2500; Special
Force Training 1500 -> 2000; Drill Improvement 1000 -> 3000 (both factions);
Sea Mines 1200 -> 2000. The AI reads its budgets from these numbers. With the
dearer upgrades a normal Coalition AI never got to its missile launcher, so
research now waits (`_launcher_first`) from one upgrade on while a due
launcher or its first missile is unpaid, for `LAUNCHER_FIRST_TIME` at most.
On normal the launcher is due at 13 min (`launcher_wait` 60, was 360) and the first
missile is saved for at once with 500 oil to spare (`missile_first`, as on hard). Measured on
16 medium duels of 25 min (normal): the missile flew in 15 instead of 8, and the Coalition's
share of all units and buildings stayed the same (42 % against 41 %).

## 89. Fire Bomber, Hawk missiles, paratroopers; no Raiders heliport

**Prices and factions.** `heliport` costs 500 and is Coalition only, as is
`heavy_heli` (both keep their Raiders definitions, `available=False`, so older saves
load). The Raiders' `light_heli` is `produced_at` the `airfield`, which builds
`("gunship", "bomber", "light_heli")`.

**Fire Bomber** (role `bomber`, Raiders). `UnitDef.gunship` (300 s fuel, 200 oil,
no flares, `bay=2` apron spots) gives it the whole flight state machine of
`gunship.py`; `slot_xy` / `free_slot` / `room` take the bay size. `UnitDef.bomber`
(`BomberDef`) adds the runs: `World.cmd_bomber_run(ids, kind, x, y, angle)` with kind
`"guns"` (`Unit.ammo`, 60 rounds) or `"barrels"` (`Unit.bombs`, 8). State:
`gs_run`, `gs_run_pos`, `gs_run_dir`, `gs_run_phase`, `gs_run_i` (all saved).
`gunship._update_run`: *approach* on a circle that touches the line `line_up` tiles before
it, *line* (pure pursuit), *attack*; off the line at its start it goes round again. Shots
strike points on the line itself, so the result does not depend on the flight path.
Its weapons never fire outside a run (`target_id` is cleared). Spent loads refuse
(`cannot_move`); a run ordered while it reloads is flown afterwards. With both loads
spent it goes home and stays. Warheads: `ap` (armour, 0.25 vs buildings) and
`firebomb` (0.30 vs buildings; the fire is `BARREL_FIRE`, `napalm` applies).

**Controls.** Target modes `gun_run` (V) and `barrels` (B): `InputController.run_start`
is set on the press, `run_angle` follows the mouse, the release calls `finish_run`.

**Hawk.** `aa_missile` has `WeaponDef.own_stock`: it uses `Unit.missiles`
(`UnitDef.missiles`, `missiles_max` is 0 in tank destroyer mode), not the magazine; an
empty stock counts as stowed (`Unit._stowed`), so the reach falls back to the gun's. No
designation bonus. Reloaded with the magazine; older saves get full missiles.

**Paradrop.** `World.cmd_paradrop(ids, x, y)`, order `paradrop` (P): the transport flies
over the point without landing, `para_jump` puts one passenger after another on free
ground (`CHUTE_SPACING`), then it returns. `Unit.chute_t` counts `CHUTE_TIME` down: no
moving or shooting, not crushed or burnt. No free ground: they stay on board
(`unload_failed`). Vehicles are refused.

**AI.** `fire_bombers` (1 / 1 / 2) per profile, `_train_fire_bomber`,
`_manage_fire_bombers` (runs along the main axis of the best visible group, else barrels
on an oil rig), saved under `"fire_bombers"`. The airfield no longer waits for the science
center; `_plane_fits` never builds more planes than the aprons hold, hard adds a second
airfield.

Before a run the AI weighs `_plane_risk`: the share of its hp the plane would lose to every
known anti-air weapon whose reach the flight crosses (`_air_guns`: range and damage from the
stats files, plus `BOMBER_UNSEEN` around each enemy base), at most `BOMBER_RISK`. Lone cheap
units are not worth a flight (`BOMBER_LONE`), a moving group is led (`BOMBER_LEAD_S`). On the
way `_reaim_bomber` follows the same group, never one behind the plane, or turns back.
Waiting for a target it accepts up to `BOMBER_PATIENCE` more (`_bomber_limit`).
Before, it flew to where a group stood at take-off and took unseen defences for none.
Fresh medium maps, before / after: normal (8 games, 25 min) planes lost 7 / 1, value of
ground units damaged within 10 s of a run 2541 / 5557; hard (6 games, 20 min) lost 6 / 1,
4600 / 16229 (10706 of it in one game). On small hard maps (seeds 5-8, 20 min) barrels fell
in 1 of 4 games instead of 3: there it turns back more often. The Raiders' share of all value did not grow
(normal 59 / 56 %, hard 65 / 63 %).

## 90. Texture cuts at chunk borders

Two causes of straight cuts in the baked ground (`terrain.py`). On the map's bottom
chunk row there is no extra tile row to compose (`ext == 0`), so `_build_chunk` drew the
plateau walls into `ground` itself and copied them up as the plateau's top; under a
plateau `surf` is now always a copy. And `_ground_relief` sampled its noise at twice the
world position, so the relief of rocky ground jumped wherever two chunks cropped their
mask differently; it is world-anchored now.

## 91. Recon Outpost sight, proximity fuse of the sea mines

- A Recon Outpost marks and designates `Unit.outpost_range`: `OutpostDef.crew_mult` (1.2) x the
  designate reach of its sniper crew with their upgrades, at least `mark_range` (19.44 tiles =
  1.2 x 16.2). It sees `sight_mult` (1.2) x that while FORTIFIED: 23.3 tiles
  (`Entity.sight_tiles`; high ground and the sandstorm act on it as on any sight). Unfortified
  it keeps the jeep's 8 tiles.
- `_update_mines` measures from the mine to the ship's hull (centre distance - `radius`):
  proximity fuse `MINE_TRIGGER` 2 tiles, blast `MINE_BLAST` 3 tiles, `MINE_DAMAGE` falling to
  half at its rim (a ship that trips the fuse takes about two thirds of it).
- `outpost_blips` skips a submerged U-Boat: neither a Recon Outpost nor a sniper finds one
  (not seen, sensed, uncovered or designated; on the surface it is designated like any ship); a recon scanner box or a sea mine still does.

## 92. Infantry costs, Atlas seats, no designation of infantry

- Costs: `rocket_soldier` 200 (was 250), `mortar_team` 250 (was 350), `engineer` 250 (was 500);
  the Raiders pay their usual 90 % (180 / 220). The Atlas (`heavy_heli`) carries 10 infantry.
- `_designatable` refuses infantry (`DESIGNATE_TARGET_REASON`): snipers, Recon Outposts, AUTO
  DESIGNATE and the AI laser only vehicles, ships and aircraft.
- Fix: a save made between choosing a wave's flank waypoint and planning its route lost the
  waypoint on loading (`_load_approach`); index -1 (not planned yet) is now kept.

## 93. Coalition AI: the navy comes back

Request: "Fix the coalition AI issue": on Islands maps the hard Coalition AI built no Corvette in
time any more (`test_whole_islands_game_with_corvettes_and_u_boats`, seed 4). All in
`wasteland/ai.py`; no rule of the simulation changed, no price, no value in `PROFILES`. The new
rules need a harbor: games without one play as before. Tests: `tests/test_v93_ai_navy_fix.py`.

Cause (traced in the seed 4 game): since sections 82 and 84 the Raiders' U-Boats are out early and
shoot a harbor with the deck rocket from 12.6 tiles. In that game the Coalition's harbor is finished
at 539 s and under fire from 559 s (54 % of its hp at 570 s). Nothing in the build order answered
that:

* the first two warships were only saved for "once the army stands"; any other one needed spare oil
  on top of the building being saved for, and all of them waited for the first landing craft;
* a ship that shoots at the harbor is a threat, so the base "defends" while U-Boats are there, and no
  ship was ever ordered while defending: the oil went to army units that cannot reach a U-Boat;
* both landing craft were sunk (613 s, 671 s), and "the landing craft come first" then blocked the
  warships until the lost landing craft could be replaced (from 822 s; three were built first).

The first Corvette was ready at 902 s, six minutes after the harbor (in other games never: seed 2
with medium oil lost four harbors and a site in 20 minutes without a single Corvette).

Fix:

* **Enemy ships at the harbor** (`_watch_harbor`, every think from `_detect_threats`):
  `navy["foe_t"]` is the last time an enemy ship shot at an own harbor (a site counts; seen by the hp
  it lost, the attacker still afloat and within `FLEET_GUARD_TILES` - `last_attacker` outlives the
  shot) or an armed enemy ship was seen within `FLEET_GUARD_TILES` of it. `_harbor_raided()`: within
  the last `HARBOR_RAID_KEEP` (180 s). `foe_t` is one of the `NAVY_COUNTERS` and saved with them.
* **The first warship first** (`_warship_first`): the harbor is raided, the AI has not had a warship
  yet (`navy["warships_built"] == 0`, none on order) and the profile's `navy_after` has passed. Then
  the first warship comes before the landing craft (`_train_boats` steps back) and is saved for at
  once (the army waits), as the first landing craft always was. A building that is being saved for
  keeps its oil as before. While the base defends itself the warship is still ordered / saved for if
  nothing but ships threatens it (`dry_threat_t`: last threat that was no ship - a ground unit, an
  aircraft, a building, a hidden sniper, also when ships threaten the base in the same look; a
  U-Boat that hits out of the deep is a ship; saved, older saves take `threat_t`) and at least 4
  fighters stand. Every later warship follows the old rules (never while defending, after the
  landing craft, `warship_gap`), so the army waits for this only until the AI has had its first
  warship.
* **Landing craft rule**: "the landing craft come first" no longer blocks the warships while a lost
  landing craft cannot be replaced yet (`boat_next_t`).
* **Harbor repair** (`_rescue_harbor`, first thing for the idle bulldozers in `_think_economy`): a
  finished harbor below `HARBOR_URGENT_HP` (0.5) is repaired at once, before the next building is
  started and although one is being saved for. Up to `HARBOR_CREWS` (2) bulldozers, one always stays
  free (a lone bulldozer is never taken). Not without `BUILDING_REPAIR_MIN_OIL`, not with an armed
  enemy seen within 8 tiles, not within `HARBOR_CALM_S` (10 s) of an enemy ship at the harbor. The
  harbor also has a `REPAIR_IMPORTANCE` (2.0) for ordinary repairs now. The rule acts rarely: in
  six 20-minute games the harbor was below half hp in 537 economy thinks, 494 of them inside
  `HARBOR_CALM_S` (ships still there), and one bulldozer was sent. That one saved the harbor (seed
  1, medium oil: lost without the rule); the seed 4 and seed 2 games play the same without it.

Both factions use the rules (a Raiders AI answers Corvettes at its harbor with a U-Boat).

In the seed 4 test game now: the Corvette is ordered a quarter of a minute after the U-Boats' first
hit and ready at 594 s, and the harbor stands (20 minutes: three Corvettes, the harbor is never
lost). Either production rule alone is enough for that game (only the landing craft rule: the
Corvette is ready at 722 s).

Measured on 14 Islands games (small maps, hard against hard, 20 minutes; seeds 1, 2, 3, 4, 6, 7, 9, 13
with plenty of oil, 1, 2, 5, 7, 8, 9 with medium oil), the Coalition before -> after: games without
any Corvette 2 -> 1 (seed 9, medium oil: the harbor stands 25 s both times), Corvettes built
43 -> 55 (sunk 38 -> 40), landing craft 60 -> 53, finished harbors lost 17 -> 15, harbor sites lost
6 -> 11, seconds with a harbor 7370 -> 7284, buildings lost 143 -> 139, ground fighters alive after
10 / 15 / 19 minutes 226 / 195 / 169 -> 221 / 191 / 166; Raiders' U-Boats built 112 -> 119, sunk
76 -> 80. Three of the games (no enemy ship at the harbor before the first warship) play exactly as
before. Single games still go either way (seed 4 with plenty of oil: five Corvettes from 902 s
before, three from 594 s after; seed 8 with medium oil: two before, one after).

Tried and dropped:

* A harbor lost to enemy ships not rebuilt at once (150 s wait per harbor lost that way, 450 s at
  most, unless an own warship is afloat). In the same 14 games it cost a fifth of the time with a
  harbor (5795 s against 7349 s without the wait), ten Corvettes (43 against 53) and eight landing
  craft, for seven harbors / sites fewer lost.
* Longbows for anti-air posts only where the base has room for a post (section 84 buys them also
  for a post that is never manned at a base at the map's edge). It is no part of the navy, changes
  land games, and two duel tests that pass without it failed with it
  (`test_rocket_trucks_scale_with_difficulty`, `test_games_still_end`). Still open.
* The first warship (and landing craft) not waiting for a dearer planned building: the Corvette
  came 21 s earlier, was sunk 160 s earlier and the harbor fell; with medium oil on seed 1 the
  Coalition lost twice as many buildings.
* The first-warship rule for every lost fleet and while aircraft attack, with a latch that never
  ran out: more Corvettes, but the army's production then also waited while aircraft attacked the
  base and again for every lost fleet.

Open:

* A site is placed and paid when the order is given, not when the bulldozer arrives, and the AI does
  not escort it. U-Boats that wait under water still sink a new site (seed 2 with plenty of oil: a
  harbor and five sites).
* One Corvette against several U-Boats is often lost (40 of 55 in the 14 games). The second one is
  only saved for once the army stands.
* While nothing but ships threatens the base and the first warship is not paid for, the army's
  production waits, until the AI has had its first warship (seed 4 test game: about 15 s).
* With little oil the first warship is still late: the Longbow saving of section 84
  (`_train_aa_tank`) runs before the ship trainers and holds the production turn (seed 4 with
  medium oil: 92 s with `_warship_first` true and nothing ordered). Same order as before the fix.
* Not part of this change: the whole-game Islands tests of `test_v58_ai_sea_oil` and
  `test_v59_ai_convoy` (seed 5) fail since section 89, with and without it: the Coalition builds no
  naval refinery and so no sea oil rig in 15 minutes. (Fixed by section 99.)

## 94. Sand Mutant graphics

Drawing only; no rule, save or AI change.

- **Figure** (`models._mutant_figure`, `_sand_mutant`): its own model instead of the shared
  `_humanoid`: hunched, sand-grey hide, ragged cloak, one swollen arm with bone spurs, horns,
  glowing goggles, team-coloured head wrap and arm band. Small parts have no edge lines
  (`_part_flat`), which would turn them black at game size.
- **Dug in**: variant `dug` is a lying pose (`_mutant_prone`) under a sand-strewn cloak;
  `crawl1` / `crawl2` move the elbows while it crawls. `dig1` / `dig2` are the standing figure
  sunk into the ground (`_sunk` cuts the model off at z = 0). `WorldRenderer._dig_stage` picks
  the stage from `dig_t`, in reverse when it climbs out.
- **Sand** (`sprites.scrape_sprite`, `SpriteBank.scrape`): a small height field per rotation - a
  scooped-out bed in an uneven rim, lit from the terrain's light, with soft edges; `crawl` adds the
  furrow behind. It is drawn under the body for everybody who sees the unit (the old flat mound
  was an overlay for the owner only). A dug-in mutant casts no figure shadow.
- An own hidden mutant is drawn at `DUG_ALPHA` in the sand (`HIDDEN_ALPHA` otherwise). Digging
  throws up dust, crawling leaves a little.

## 95. Repair cranes of the Main Dock and the support ship

Request: "The repair crane of the dock and tanker looks weird improve the graphics and animation".
The crane of section 59.2 (`view._crane`) was a flat side elevation drawn with 1 px lines on the
top-down scene, and only while something was repaired. It is replaced by a real model part,
rendered by `render3d` like a turret, and animated by the view. View only: no rule, no saved state
and nothing of the lockstep simulation changed (`world.py` / `entities.py` are untouched).
Tests: `tests/test_v95_repair_crane.py`, `tests/test_v55_sea_rig_bars.py` (the last test).

**What is model** (`models.CraneModel` / `CraneSlide`, `BuildingModel.crane`, `UnitModel.crane`):
`top` is the rotating superstructure with the boom along `+x` and the slewing axis at the origin,
`mount` its place in footprint / body coordinates, `slides` the parts that travel along the boom
(a model at its inner stop, moved out by its `share` of the extension; `over`: it rides on the
boom instead of sliding out of it), `hook` the hook block. `reach0..reach1` / `tip_z0..tip_z1` are
the radius and height of the cable's upper end all the way in / out.

* **Main Dock** (`_dock_crane`, `_dock_crane_mast`): a tower crane in the middle of the yard. The
  lattice mast on its concrete foot is part of the building model (built, damaged and remembered
  with it). The top: machinery house, ballast, cab, tower head with tie rods, a fixed outer jib
  (`DOCK_JIB` = 55 px) and two slides: the slimmer **inner jib** that telescopes out of it
  (`DOCK_JIB_OUT` = 40 px) and the **trolley** saddle riding on top. Parked it is short enough to
  lie inside the 3 x 3 quay (`DOCK_CRANE_PARK` = 42 degrees, over the repair berth); run out the
  hook reaches 95 px from the mast, i.e. about 47 px past the quay edge on every side.
  The static gantry crane and the corner jib crane of section 57 are gone (one crane, not three);
  the south-east yard is a repair berth (a boat on keel blocks, plate stacks, gas bottles).
* **Support Ship** (`_deck_crane`): the `"crane"` body variant (Constructor mode) only adds the
  pedestal on the centreline (`DECK_CRANE_MOUNT`); on it a slewing house with an A-frame and a
  four-section telescopic boom (three slides, `DECK_BOOM_STEP` = 10.6 px each): 14 px stowed along
  the deck towards the bridge, 46 px run out. Its sprites get the soft outline of the hull's.
* Coalition: hazard-yellow steel, white inner jib / sections with a red head, team band. Raiders:
  rust with a lit top chord, barrier stripes, a salvaged yellow inner jib / section and a
  bare-metal head, oil-drum ballast, sheet roofs.

**Sprites** (`SpriteBank.crane`, `crane_part`, `crane_shadow`, `crane_hook`, `crane_parked`,
`crane_angle`): the top and every slide per heading, cached with `_cached_rot` like a turret.
`CraneModel.rotations`: 192 headings for the dock's long jib (about 3 px of tip travel a step), 96
for the deck crane; shadows at most `CRANE_SHADOW_ROTATIONS` = 96 (the jib casts a plain stand-in,
`shade`). A slide is one sprite per heading that is only moved along the boom, so the reach is
continuous without a sprite per pose. The warmup (`_crane_jobs`) renders `CRANE_WARM` = 32
evenly spread headings of every part and its shadow plus the parked heading - all a parked dock
crane and a boom stowed on a ship at any hull heading show - about 0.07 s a faction; the headings
in between render on first use while the crane slews (about 1.5 ms for all parts of one dock
heading, at most one new heading a frame). Warming all 192 x 3 parts cost 0.33 s a faction and
0.7 - 1.0 s of loading time for both. `warm_colors` adds the same headings in other players'
colours. `building_whole` is the dock with its crane parked on the mast as one sprite: the
placement ghost and the picture of a sold dock sinking into the ground (`Effects.sell_building`;
the crane is no part of the building sprite and would vanish at once); the icon shows it too.

**Pixel fit.** A boom along the screen's columns shows only its top face, a few pixels wide, so
what covers or thins that face shows as a change of colour with the heading (the stowed deck crane
turned from hazard yellow to olive whenever the ship headed north or south). Hence: the deck
crane's pendants run from the A-frame to the boom's flanks near its root, not along its middle;
the slim inner boom sections and the lattice chords have no dark part edges (`outline=False`: a
0.9 px chord is all edge); and the dock's top sits `DOCK_JIB_OFF` = 0.5 px beside the slewing axis
and `DOCK_CRANE_LIFT` = half a screen pixel above the mast's ring, so that the three chords of a jib
along the rows or columns fall on whole pixels instead of straddling two each.

**What is drawn live** (`WorldRenderer._draw_crane`): the cable (a two-tone line from the projected
sheave `x, y - z * HEIGHT_SCALE` to the hook block, drawn *behind* the boom), the hook's own small
shadow, the blinking amber beacon, a floodlight under the boom head with its pool on the work, and
the weld: bursts of a white point, a flickering blue glare and an arc from the hook, sparks
(`Effects.repair_sparks`) and a wisp of smoke. All flicker is derived from the crane's own clock
(`_noise`), particles use the view's rng - a paused frame is the same picture as the one before.
The crane's shadow is drawn right before it, over what lies under the boom (roofs, quay, decks,
water); the shadows of top and slides are merged in one scratch surface so they do not darken twice.

**Animation** (`_CraneAnim` per owner id in `WorldRenderer._cranes`; `_crane_rigs` builds a
`_CraneRig` per crane in view, `_crane_advance` / `_crane_step` move it). Dropped with `set_world`
and for owners that are gone. It advances by the effects clock (`amb_dt`; the world clock without
effects), so nothing moves while the game is paused.

1. **Parked**: the dock's crane is always there, the ship's is stowed along the deck.
2. A job appears (`_crane_jobs`: the ships of `dock_fix_ids` / `crane_fix_ids`, the building of a
   `repair_building` order; only what the viewer sees): the beacon flashes, the hook is hoisted
   (`travel`) and the top **slews** the short way with a speed that ramps up and brakes into the
   heading; the trolley / boom **runs out** once the heading error is under `CraneModel.gate`.
3. Over the work the **hook lowers** (`CRANE_HOOK_DOWN`), then the **weld** burns under it and
   works a few px along the seam while the boom stands still (`CRANE_DEAD`: the boom follows only
   when the work drifts further).
4. The repair ends: the hook stays `CRANE_HOLD` s (no hoisting between two repair ticks), is
   **hoisted** (`CRANE_HOOK_UP`), the top **swings back**, retracts and **parks** in exactly its
   rest pose.

* The hook point is the middle of the ship's deck nearest to the crane (`_deck_point`), on a
  building a little inside its nearest edge and clear of the repair icon (`_work_point`).
* Several jobs: one at a time, those in reach first, moving on every `CRANE_DWELL` s; the others
  are welded by their crew (flashes and sparks on deck). The crew also welds on the ship the hook
  is on its way to, so a repair shows from its first tick and not only some seconds later, when
  the jib has swung round and the hook is down.
* Out of reach (the dock repairs within `HARBOR_REACH` = 7 tiles, more than any jib; `CRANE_SLACK`
  px of grace): the boom points at the ship, all the way out, the hook stays up, the floodlight
  lies on the ship and its crew welds.
* A ship turning under a working boom: the boom keeps its heading on the map.
* A crane not watched for `CRANE_STALE` s of game time (first sight, scrolled back into view) is
  put straight into its pose instead of replaying the swing; one that appears where the viewer
  looks (the dock was completed, the ship switched to Constructor mode) starts parked with the
  beacon flashing for `CRANE_HELLO` s. A crane that was animated in the last frame
  (`_crane_live`) just moves on when the world clock jumps (a network catch-up): it is neither
  put into a pose nor reset.
* Draw order and pixels: a parked crane is drawn right after its dock / ship in the y-sorted pass,
  a working one after all buildings and ground units (the jib swings over a ship drawn later than
  the dock), before projectiles and aircraft. Both are placed on the integer pixel origin of the
  carrier's sprite (`_org`), so dock and crane never shift against each other.
* A switched-off dock's crane is dimmed, a damaged dock's (`_bstate`) sooted like its overlays
  (`_crane_dim`); a dock remembered under the fog shows the crane as it was last seen, dimmed or
  sooted the same way.

Open: a ship farther than the reach is only pointed at; the cranes appear with the dock's
completion / the mode switch without an erecting animation (beacon only); the jib is never hidden
by anything on the ground and flies under aircraft; its shadow is projected on the ground plane,
so on roofs and decks it lies a little off.

## 96. The Main Dock's cannon faces outside

Request: "The cannon of the dock shall point always outside". A building turret kept the direction
of its last shot, and a new one always started pointing down the screen, over the yard. The dock's cannon
stands in the north-east corner, so `World.dock_rest_angle` picks north, north-east or east (the
directions in which the barrel leaves the dock), whichever has the largest share of water within
7 tiles; north-east on a tie. `Building.rest_angle` holds it (saved; computed on load for older
saves). `spawn_building` starts the turret there, and without a target it turns back at
`BUILDING_REST_RATE`. While it has a target it aims at it, whatever the direction. Other building
turrets are unchanged (`rest_angle` None). Tests: `tests/test_v96_dock_cannon_rest.py`.

## 97. Airfield slots, fuel range, planes landing in the open

**Slots.** The Fire Bomber's `GunshipDef.bay` is 1; `free_slot` hands single spots out from the
far end (`AIRFIELD_STAGGER` moves them up / down so wings overlap less), so spots 0-2 stay free
for a gunship; a parked bomber in the way moves over (`_update_parked`). `gunship.spots_booked`
counts the planes whose home it is (also airborne), queued planes and helicopters on the apron;
`World.apron_problem` refuses another plane in `cmd_train`, on the HUD button and for the AI.
A finished Fire Bomber ignores the rally point; a Gunship still flies there.

**Repair.** `gunship.repair_helicopter`: a helicopter on the apron is repaired at the planes'
rate and price; a RELOAD waits for it.

**RELOAD / RETURN HOME.** `cmd_rearm(back=True)` keeps `gs_back`; an empty Fire Bomber also
comes back (not the AI's, which plans its own runs). `cmd_land` (button `home`) stays;
`gs_homebound` turns a plane that is already taking off round.

**Range.** `range_check`: `"far"` (not even with full tanks: refused) or `"fuel"` (refuel
first). `_fuel_short` adds `QUEUE_RESERVE` per other plane on its way to the runway.

**In the open.** States `field_in`, `field_final`, `field_roll`, `field`, `field_out`; the strip
is `gs_strip` (saved). `find_strip` looks for `STRIP_TILES` of free ground on one level in 8
directions. With less than `DIVERT_FUEL` s and the runway out of reach (or blocked, or gone)
`_divert` does the same by itself; with no strip either it crashes as before. On the ground it is
a ground target and does not burn with its airfield. `World.cmd_fuel_plane` (order `fuel_plane`,
right-click) pumps a tanker's cargo in at `refuel_cost / fuel` oil per second of flight: fuel
only. The AI flies a stranded plane home or sends a loaded harvester (`_rescue_plane`).

Tests: `tests/test_v97_airfield_planes.py`.

## 98. A support ship repairs from the water

`Unit._update_fix` sent a ship to `World.build_spot` (land tiles), so a building standing in open
water, e.g. a cannon tower, was "unreachable" unless the ship happened to be next to it. Ships now
use `ship_build_spot`, as for construction. Tests: `tests/test_v98_ship_repair.py`.

## 99. AI: sea oil rigs in ordinary games
Request: "The Ai still does not build sea oil rigs in normal." All in `wasteland/ai.py`
(section 61's code); no rule of the simulation changed. Tests: `tests/test_v99_ai_sea_oil_normal.py`.

Measured first (normal against normal, 25 game minutes, 14 games on High / Lakes / Islands maps,
plus one hard and one easy game): only 4 of 32 computer players built a sea rig, on one Medium and
two Small maps. Now 28 of 32 do, mostly between minute 9 and 16 (and 9 of 10 in five more games).

* **Fields were "too far"**: only fields within 40 tiles of the main building counted; on Medium and
  larger maps they lie 42 to 90 tiles away. `SEA_FIELD_TILES` is 100 now: the ship hauls from the
  refinery at the shore, not from the base.
* **The way by water decides** (`_sail_map`, `_sail_way`, `_sail_starts`): a flood over the water
  path finder from the field (cached until the water changes, never saved). A way longer than
  `SEA_SAIL_TILES` (120) rules a field out, one passing within `SEA_WAY_DANGER_TILES` (26) of the
  enemy base costs `SEA_WAY_DANGER_SCORE`. By the crow's flight a ship was sent round the whole
  lake past the enemy, again and again.
* **Enemy's side**: measured from the enemy start positions, not `_enemy_base()`, whose guess
  wanders with every building seen.
* **Far shores** (`_site_tiles`): no open water within `HARBOR_SITE_TILES` (34)? Then up to
  `SHORE_FAR_TILES` (56), on maps with offshore fields only.
* **Sites**: a harbor for the sea oil alone and the naval refinery stay near the base with a short
  way to the field, and neither is started with armed enemies seen within
  `SHORE_SITE_CALM_TILES` (16, beyond siege range; `_shore_calm`, also for the navy's harbor, where enemy ships do not count). A
  navy for "reach" / "shared" no longer pulls the harbor to the enemy's shore: it stands at the
  home shore too, on the sea field's water when one is planned.
* **Saving**: once the harbor stands the naval refinery is saved for at once (the army standing, or
  `BIG_WAIT_S` after `sea_oil_after`), at its price in the water; land oil that is gone counts as short; normal waits for two
  land rigs instead of three.
* **Lost crane ships** count against the field like a lost rig (`SEA_FIELD_LOSSES`); ship and
  unfinished rig lost together are one try (`_sea_loss`). A field taken up again after its rest
  stays planned.

* **Saves** (found by the whole-game tests): the scan timer of soldiers riding in a vehicle
  (`Unit.garrison_t`) and the AI's marking, re-planning, "HQ quiet" and crusher state are saved
  now, a unit with swapped weapons (Mortar Jeep, tank-hunting Hawk, fortified Rocket Tank) keeps
  its reload, and a patrol that turned into a raid drops its patrol legs.

Open: on some Lakes maps only one field is within reach of both sides; the first to build gets it.

## 100. Deck Rocket Launcher and Flare Launcher (Raiders upgrades)

`deck_rocket` (science center, 1500 oil, 50 s) unlocks the U-Boat's `sub_rocket`:
`World.apply_upgrades` caches `Entity.deck_rocket`, without it `_stowed` treats the weapon like one
under water. `flares` (airfield, 1000 oil, 40 s) sets `Unit.flares_max` to `GunshipDef.flares`
(Gunship 2, Fire Bomber 1), else 0; charges are fitted loaded, also to planes in the air. In older
saves both are locked until researched. The AI buys them once it owns a U-Boat / a plane.
Tests: `tests/test_v100_rocket_flare_upgrades.py`.

## 101. Balance: six small changes

* Sand Mutant: dug in it crawls 10 % faster (`DigDef.speed_mult` 0.12 -> 0.132); walking is unchanged.
* Blast shells (Advanced Artillery Shells, Artillery and Corvette): `SHELL_BLAST_RADIUS` (1.10)
  widens the blast, also at a sniper mark, on top of the 15 % more blast damage.
* Flame Tank: medium armour (was light).
* Flak Jeep: `aa_cannon` reaches 7.7 tiles (was 7.0); its armour was light already.
* Barrel Slinger: `fire_barrel` reaches 12.1 tiles (was 11.0), the dead zone stays 3 tiles.
* Speed Boat: its own `boat_cannon` (13.2 damage, 7.15 tiles), 10 % above the `ifv_cannon` it
  shared with the IFV, which is unchanged.

Tests: `tests/test_v101_balance.py`.

## 102. Balance: Vulture, Hawk, Coalition light tower (cost and hp), IFV

* **IFV**: `ifv_cannon` no longer targets aircraft; only `ifv_rocket` does. The rocket also
  fires at vehicles, ships and buildings now (`WeaponDef.spares_infantry`: never at soldiers). The Speed Boat's
  `boat_cannon` keeps its anti-air fire.

* **Vulture Copter**: 20 % faster (224 px/s), 48 rounds, chin gun range 7.15 tiles (`heli_mg` is its
  gun only now). The Flare Launcher also covers it: `UnitDef.flares = 1`; reload and range are those
  of `GunshipDef`. A landed helicopter throws none.
* **Hawk**: hp 242 and its own gun `hawk_cannon` (9.9 damage, `autocannon` warhead).
* **Coalition light tower**: cost 450, hp 650; still ground only (its gun already matches the IFV's).

## 103. Infantry graphics
(The figures themselves were rebuilt in section 104.)
Request: "Improve the graphics of the infantery". Drawing only; no rule, save or AI change.
Tests: `tests/test_v103_infantry_look.py`.

- **Figures** (`models._humanoid`): own, lighter cloth colours (`_TROOPS`) that set trousers, jacket,
  vest and helmet apart; legs bend at the knee (`_leg`), jackets, pouches / bandolier, packs, and
  headgear per trade (`_headgear`). No edge lines inside a figure: they turned parts this small
  black. The sprite keeps its one outer outline.
- **Firing pose**: variant `aim` (rocket troops kneel, the others lean into the gun), shown by
  `WorldRenderer._body_variant` for `AIM_TIME` s after a shot while standing. Rendered on demand.
- **Sampling**: `SpriteBank.unit_body` renders units with walk poses at 4x instead of 2x.
- **Muzzle flashes** (`effects._MUZZLE`) follow the new gun positions.

## 104. Human figures
Request: "they still look like robots. Make them human look like". Drawing only.
Tests: `tests/test_v103_infantry_look.py`.

- **Body** (`models._humanoid`): about seven heads tall instead of four. Rounded parts from two
  primitives, `_loft` (stacked ellipses: trunk, head, helmets, packs) and `_limb` (tapering arm /
  leg segments with round ends); a waist, sloping shoulders, a neck, a face with a nose, bare hands.
- **Stance**: relaxed with one foot ahead, the weapon carried slantwise across the body; walking
  lifts the trailing heel and swings a medic's arms; `_weapon` returns where the hands belong and
  `_arm` bends the elbow to reach them.
- **Drawing order**: parts are painted whole, one after the other. A band round a helmet is
  therefore a slice *between* two shells, never a ring around one.
- **Light** (`SpriteBank.TROOP_EDGE`, `TROOP_GAIN`): foot soldiers get a thinner outline and
  brighter light (`render3d.render(gain=...)`) than vehicles; the Sand Mutant keeps its own look.
- **Warm-up**: walking poses and shadows of foot soldiers are pre-rendered for every 2nd
  heading, the others on first use (2-4 ms each).

## 105. Vehicle graphics
Request: "Now make the same for the vehicles" (after the infantry, sections 103-104). Drawing only.
Tests: `tests/test_v105_vehicle_look.py`.

- **Models** (`models.DETAILED_VEHICLES`): all ground vehicles of both factions are rebuilt with
  shaped hulls instead of slabs: `_plan` (stacked eight-cornered outlines: hulls, turrets, cabs),
  `_cham` (bevelled box), `_cab`, and small fittings (`_grille`, `_hatch`, `_lamps`, `_stack`,
  `_roll`). Wheels have rims, tracks have cleats and separate road wheels, tanks have skirts.
  Muzzles, turret mounts and the places of the extras (riders, trophy, plates) are unchanged.
- **Paint** (`_VEHICLE_PAINT`): brighter, dusty colours of their own; buildings keep `_PALETTES`.
- **Drawing order** (`render3d._order_parts`): when parts block each other in a circle, the pairs
  whose outlines do not overlap on the screen are dropped before the circle is broken by depth.
  Before, a small part could vanish behind a hull it lies in front of; ships gain the most.
- **Shadows** skip parts under 2.2 units in models with more than 24 parts. `_Compiled.seps`
  (the separating planes) is computed on first use, as shadows never need it.
- **Warm-up** (`SpriteBank.warm_step`): vehicles are pre-rendered for every 4th heading, the
  others on first use (about 2-9 ms each).

## 106. Building, ship and aircraft graphics
Request: "Make the same now for the buildings, ships and aircrafts" and "Make a few changes in hawk
helicopter, so that it looks heavier". Drawing only: footprints, heights, muzzles, emitters, turret
mounts and overlays are unchanged. Tests: `tests/test_v106_building_ship_air_look.py`.

- **Aircraft**: rounded fuselages (`_tube`) with frames, cockpits and engines. The Hawk is a broad
  armoured gunship with two turbines, stub wings and wheels; the Vulture is a welded frame. They are
  in `models.DETAILED_VEHICLES` and so warm every 4th heading (section 105).
- **Ships**: brighter paint (`_SHIP_PAINT`, `_NV_*`), doors, windows, railings and deck gear.
- **Buildings**: own paint (`_BUILDING_PAINT`; infantry and scenery keep `_PALETTES`), then
  `_dress(m, faction, role, P, w, h)` in `building_model`:
  - `_role_details`: hand-placed fittings of single buildings (roof ribs, sheets, pipes, lights);
  - `_dress_ground`: joints, cracks, stains and sand on the slab. The slab and its paint are in
    layer -1, so they are always drawn first;
  - `_dress_roof` / `_dress_wall`: seams, parapet, vents and windows on flat roofs and south walls,
    only where nothing else stands. The places come from a fixed seed per building.
  - `_UNDRESSED` buildings (harbour, sea rig, airfield, walls) only get the paint.
- **Speed**: shadows skip parts thinner than 0.12 in models with more than 24 parts; construction
  sites skip the thin paint. The warm-up takes about as long as before.

## 107. Environment graphics
Request: "Add now more detail to the environment and improve it's graphics". Drawing only: maps,
saves and rules are unchanged, nothing new blocks a unit. Tests: `tests/test_v107_environment.py`.

- **Scenery** (`groundcover.py`): `make_sprites(rng)` draws the sprites (3x too large, scaled down):
  craters, dead trees, grass, bushes, cacti, reeds, stones, bones, dried mud, wheel tracks, sand
  drifts, skid marks, manholes, telegraph poles, lamps, signs, road blocks, tyres, lorries.
  `place(...)` scatters them by ground kind (shore, road side, foot of a mountain, open ground); it
  has its own random stream from the map seed, so the older decals keep their places. Starts,
  compounds, rails, plateau rims, ramps and fords stay clear; no plants in radiation.
- **Drawing**: `_decal_cells` lists the decals per chunk (sprites reach at most 64 px). `FLAT` kinds
  are drawn before the water, standing ones after it.
- **Ground**: `_emboss` lights the sand and dirt textures as low relief, wind ripples lie in fields,
  and `_shade_rgb` lets the ground colour drift slowly between iron-red and pale.
- **Roads** have a dusty verge, a crumbling edge and patches of blown sand. **Plateau walls** are
  sandstone (`tex["cliff"]`), ramps packed earth.
- **Water**: softer depth steps, brighter shallows; `draw_glints` (called by the view every frame,
  about 0.05 ms) lets sun glints come and go where the water is two tiles deep or more.

## 108. Gunship: a target per gun

`gunship._aim` picks the main target (`target_id`) as before, then `Unit.gs_guns` (saved), one id per
weapon: the cannon wants buildings, ships, heavy and medium armour, the gatling the rest
(`World.find_target(only=...)`); without a suitable one in reach a gun takes the main target. While
the guns are cold only the ordered target is shot at. `gunship.fire_guns` replaces
`update_weapons`. `GUNSHIP_CANNON_INFANTRY_MISS` (30 %) of the shells at infantry land 1.5 to 2.5
tiles off. Tests: `tests/test_v108_gunship_guns.py`.

## 109. Map generator 8: fair maps, rich oil, routes, themes, scenery

`GENERATOR_VERSION = 8`. Generators 1 to 7 build exactly the maps they always did; a theme asked
of them plays as "mixed".

### 109.1 Candidates (`mapgen.py`, `mapfair.py`)
* `GameMap.generate` builds several candidates and keeps the one with the lowest `mapfair.score`.
  Candidate `k` is the map of `variant_seed(seed, k)`; `GameMap.variant` names the chosen one.
  Saves store it, so loading builds that one map without comparing.
* The score adds up gaps in percent between the best and the worst placed player: the drive to the
  home fields, to the third field and to the rich fields, building room round the start, distance
  to the enemies; plus a penalty for neighbours with fewer than two separate ways.
  `candidate_score` adds 40 without a rich field, 20 without a garrison ruin and 10000 if a start
  or land field cannot be driven to (`mapfair.cut_off`); none of the three on islands. A field in
  the radiation of the nuclear plant (`mapfair.in_radiation`) costs 10000 as well.
* The search ends at `candidate_count` (`FAIR_CANDIDATES`, for more than two players also
  `FAIR_CANDIDATES_MORE`), at a score of `fair_enough(players)`, or after `FAIR_PATIENCE`
  candidates without a better one, unless the best is still over twice that score.
* Candidates are always compared with resources "mid"; the chosen variant is then built with the
  wanted ones, so the resources do not change the land (`_VARIANTS` is keyed without them).
* `cancelled` (a callable) is asked before every candidate and before the final build; it ends in
  `GenerationCancelled` and nothing is remembered.
* The search depends only on the arguments, never on time: in multiplayer every computer
  generates the map itself and must find the same one. Hence also `net.PROTO` 2.
* `_VARIANTS` remembers the last choices; `PreviewCache.take` hands the previewed map to the game.

### 109.2 Oil (`_Generator._place_oil_v8`)
* In this order: two home fields per player, equally far for everybody; an expansion field each
  (`V8_EXPANSION`); a rich group near the middle; more groups up to `V8_MID_FIELDS` /
  `V8_PER_PLAYER`. A group (`OilField.group`) is one site turned for every player.
* Home fields: two common searches off the routes, two more that only avoid their core, then every
  start on its own. "low" drops one group: a spread group, else the rich one, in a crater the
  expansion. `_unplug_oil` carves a way round a field that plugs the only way to a base or field.
* `OilField.rich`: `RICH_FIELD_RESERVE_MULT` (2.0) times the oil, pumped `RICH_FIELD_PUMP_MULT`
  (1.5) times as fast (`World.pump_rate`). Gold ring on preview, minimap and ground.

### 109.3 Routes and themes (`mapthemes.py`)
* `apply_theme` shapes canyon, crater, city and riverbed (`settings.MAP_THEMES`).
  `GameMap.dry_bed` marks the floor of a dry river, which is drawn as cracked clay.
* `carve_routes` opens a short narrow pass and longer open flanks between neighbouring bases, as
  turned copies. `route_mask` (1 edge, 2 core) keeps plateaus and landmarks off them. A river
  crossing every base has is one group (copies are matched by the nearest crossing): all its
  bridges are built, or none. A deck entered from the side stays if it is the only way to a
  field, a start or open land. `mapfair.count_routes` counts separate ways.
* Cities keep off the core of the routes; `_garrison_ruins` adds a missing ruin of each size.

### 109.4 Scenery (`mapscenery.py`)
* `GameMap.scenery` is an overlay on sand, dirt and rock: dunes, dead forests and wreck fields
  slow ground units to `SCENERY_SPEED` (0.8 / 0.75 / 0.7). It never blocks, can be built on and
  leaves starts and narrow passages free. Path finding does not avoid it.

### 109.5 Computer players (`ai.py`)
* A rich field is valued like one 12 tiles nearer (`RICH_FIELD_BONUS`). At most two harvesters
  per rig, plus one for each rich rig.
* Opening on generator 8, not on Islands: a third rig waits for 12 fighters or until 240 s (hard)
  / 300 s (easy, normal), its harvesters and a refinery for a distant rig a little longer.
* Broke sides: without a rig, the first rig (also further away) comes before every other building.
  Without any harvester a side sells after 30 s and builds only what leads to a new one. If a
  harvester sent off to be sold does not arrive, a building goes instead. All this only while a
  field is left that the side could use (`_oil_left`): an own rig that still holds oil; a land field
  with oil that can be reached, has nobody else's rig and lies within 17 tiles of the main building
  or not on the enemies' side (measured against every enemy base); a sea field on the home water; and
  always when `_rig_candidate` finds a field, so it is never stricter than what the side would
  claim. Otherwise nothing is saved or sold for a refinery, a rig or a harvester.
  `emergency_need`, `restart`, `missile_save` and `research_save` are saved with the game.
* Last stand (`_last_stand`): after 300 s without income and with less than 2000 oil, until there is
  an income again or 4500 oil. A rig with harvesters, a sea rig or a tanker is no income if nothing
  has been delivered for 300 s; after the first last stand a tanker only counts once it has brought a
  load, and for 180 s after each. Everybody attacks: damaged units and helicopters stay in the wave,
  artillery, AA posts, outpost, escort, scout and garrisons join it (it waits until they have folded
  up), no wave is recalled, no defence is too strong, the next wave follows within 45 s. Within 16 tiles of a
  known gun everybody runs at it; aircraft fly straight at it. Nothing is
  saved for a missile or a special unit. Mortar Teams go for the next target that can be reached by
  land and pause 8 s after a failed search for a post. A wave that is good for nothing any more is
  released (`_wave_spent`): nobody in it can bring a building down while somebody at home can, or
  nobody has a target; no kill, loss, damage or new ground for 120 s; or it has not fought for 20 s
  and four times as many units that can break buildings are ready at home. A lift is not watched
  before its assault.
* All in (`_all_in`): a last stand without a usable field, or after 900 s without income; it lasts at
  least 60 s unless the last stand itself ends. The side builds only a barracks (if nothing trains
  fighters), sells harvesters, bulldozers and buildings one by one (`LAST_STAND_SELL_ORDER`; one place
  that trains fighters stays) when it has less than 500 oil, or at any amount when nothing was trained
  for 60 s, and buys fighters, mostly against buildings. It attacks with 32 of them, when nothing is
  left to buy or sell, or 120 s after the all-in began or the last sale. The repair station and the
  main building stay while a harvester or bulldozer can still be sold on the pad: one that leaves it
  repaired turns back, a failed drive makes only that vehicle wait 30 s, and after two the station is
  no longer kept for it. On land with armed aircraft, heliport and airfield go last: when nothing was
  trained for 60 s and no aircraft was at work, or waiting for the wave, for 120 s. On islands the
  side first gets one transport (landing craft or heavy helicopter) if it has none, paid for by
  sales; there heliport, airfield and harbor go last, and only with a transport. A Coalition side
  without any way over the water builds a heliport (`_stranded`); the Raiders have none. Two sides
  that use everything up can still draw: of 64 computer games, nearly all with low resources, 40 of
  48 on land and lakes and 7 of 16 on islands had a winner within 50 minutes. Saved as `last_on`,
  `emergency_t` and `last_stand`.

### 109.6 Menus
* `PreviewCache` cancels a map that is no longer wanted (`release` when a screen is left).
  `Scene.quiet`: while a preview is pending the menu draws at `app.QUIET_FPS`, so the generator
  gets the processor. Tooltips never cover their widget; the open map type list describes the
  highlighted row (`menus.MAP_TYPE_TIPS`); open lists take Up / Down, Enter and Escape.
* Hover plates name slow ground (`input.SCENERY_TEXT`) and rich fields.

### 109.7 Limits
* Islands have no land routes and often no rich field. With five or six players the building room
  differs more between the starts than with two.

Tests: `tests/test_v109_*.py`.

## 110. Balance: Longbow range and cost

* **Longbow Rocket Tank**: range 10 tiles (was 9.6), fortified (`range_mult` 1.5) 15 tiles against
  aircraft (was 14.4); cost 1200 (was 1000). The designated bonus (x 1.5) comes on top: 15 tiles
  mobile, 22.5 fortified. On a Corvette's deck it reaches 10 tiles, too.
* The sniper-mark reach stays at 14.4 tiles (`mark_range_mult` 1.44).
* Sight follows the range as for every unit (`SIGHT_RANGE_MARGIN`, 5 % more): 10.5 and 15.75 tiles.

Tests: `tests/test_v110_longbow.py`.

## 111. Balance: Bastion Tank shell

`heavy_cannon` (Bastion Tank, also on a Corvette's deck) has no blast any more (was 20 px) and its
shell flies 50 % faster: 690 px/s (was 460). It stays unguided: it hits what stands where it lands.

Tests: `tests/test_v111_bastion_shell.py`.

## 112. Fired rockets leave their launcher, booster sounds
Request: the rockets of the Longbow, the ships and the cruise missile launcher "are still there when
are fired"; the start sound should let you hear the booster. Drawing and sound only.
Tests: `tests/test_v112_rockets_away.py`.

- `WorldRenderer._rocket_away(u, ids)`: one of the weapons `ids` is reloading (the new rocket is
  drawn `ROCKET_LOADED` s before the next shot). It picks the Longbow's turret `empty`, the
  Corvette's body `vls_empty` and the U-Boat's extra `tube` instead of `rocket`.
- The Corvette without a Longbow on deck shows no rockets, the U-Boat no tube before its upgrade.
- **Missile launcher**: after a launch the empty erector stays upright (`fired`), then sinks
  (`lower2`, `lower1`). The view keeps the time itself (`_erector_up`), nothing is saved. The two
  white tanks lying on the pad looked like missiles; they are four upright olive tanks now.
- **Fire and stream** (request: "show a rocket stream and fire at start"):
  `Effects.rocket_ignition` (jet of fire and smoke out of the tail; rolling over the deck for a
  vertical tube), `Effects._rocket_stream` (fire for the first `BOOST_PX` and in the vertical
  climb, white smoke all the way) and `WorldRenderer._draw_jet` (flickering tail flame), scaled per
  weapon by `effects.ROCKET_JET`. The cruise missile pours fire onto its pad and trails it for
  3 x `BOOST_PX`. `effects.launch_shift` draws a Corvette's rocket from its stern module and the
  missile from its rail; the simulation is unchanged.
- **Longer Corvette** (request: 30% longer, room for a second turret or launcher):
  `models.CORVETTE_AFT` adds free deck at the stern only; the modules stand there 1.5x as large and
  unstretched. Muzzle flashes start at the bow gun or the stern module
  (`effects._CORVETTE_GUNS`). Its hit `radius` grew from 16 to 17; ranges and speed did not change.
- **Sound**: `_booster` (swell, full thrust, flying off; ragged lows and crackle) and `_boosted`
  (igniter, then the booster) make `rocket`, `guided_rocket`, `heavy_rocket` and `missile_launch`.
- **Screamer Truck salvo** (request: "range is 30% higher now"): `SalvoDef.range` 12 -> 15.6 tiles.
- **Screamer salvo in a sandstorm** (request: "no effect on the range, but on the precision so the
  area increases"): the range stays 15.6 tiles; `World.salvo_scatter_px` doubles the radius the
  rockets scatter over (`STORM_SALVO_SCATTER_MULT`, 1.6 -> 3.2 tiles), and so the target circle.

## 113. Where upgrades are researched

* Special Force Training: Barracks, needs a Com Station, 2500 oil (was Science Center, 2000).
* Sea Mines and Deck Rocket Launcher: Main Dock, need a Science Center (were researched there). Both cost 3000 (Sea Mines was 2000, the launcher 1500).
All three take 90 s.

## 114. Low power

`LOW_POWER_PRODUCTION_FACTOR` and `LOW_POWER_RESUPPLY_FACTOR` (both 1/3); no repair on a repair
station (repair state `no_power`) or an airfield; `World.deep_field_stalled` stops a rig on a deep
field below `LOW_POWER_DEEP_FIELD_MIN` of its capacity. Tower fire, Com Station recon and radar were
already off. The cruise missile still loads at half speed. Tests: `tests/test_v114_low_power.py`.

## 115. Empty start slots

Request: "the AI player can be also set to none and stick with the map configuration". With three or
more players every AI row of the New Game screen has the choice **None** (`menus.NO_AI`, slot key
`"none"`). The map is still generated for the chosen player count; the start just stays empty, with
its oil fields. One AI always remains (a game without an enemy would be won at once).

- Options: an empty slot is `{"none": True}`. `app.sanitize_players` drops it and gives the others a
  `"start"` (their slot index); `map_players` is the number of starts. "random" factions are still
  drawn by the slot index.
- `GameMap.seat(seats)` reorders `start_positions`, so `start_positions[pid]` stays the start of player
  pid and the empty starts follow behind. `seats` is saved with the map only when it is needed.
- `Player.slot` (from the seats) keeps the menu's number: "AI 4" stays AI 4 without an AI 3.
- An AI on a map with more than two starts looks for its enemy at the taken starts, also when only two
  players are in the game (they need not sit in opposite corners).

Tests: `tests/test_v115_empty_slots.py`.

## 116. Stats files

Request: "Arrange the units/buildings first in a json style" (the first step towards a unit editor).
The stats of the weapons, units and buildings moved from Python tables in `data.py` to
`wasteland/assets/stats/weapons.json`, `units.json` and `buildings.json`. They are the only source: there
is no copy in the code. Older sections name `_UNIT_BASE`, `_build_units`, `_RAIDER_COSTS` and so on;
their results are what the files hold now (also `_UPGRADE_BASE`).

- Layout: `{weapon id: {...}}` and `{faction: {role: {...}}}`. The values are final. No faction modifier
  is applied any more, so a change to one faction leaves the other as it is.
- The fields are those of `WeaponDef`, `UnitDef` and `BuildingDef`. A field that is left out has the
  default of the class; parts such as `fortify` or `salvo` are written in full.
- `stats.build` checks every field name and type, `data._check_links` every weapon, role, upgrade and
  armour class. A mistake raises `stats.StatsError` with file, entry and field.
- `stats.plain` and `stats.dumps` write the same format back (for the editor).
- Multiplayer: the hello carries `data.STATS_ID`, a hash of the four files. The host refuses a computer
  with other stats ("The host plays with different unit stats").
- `upgrades.json` (request: "Move the upgrades to json too") has the same layout with the upgrade id in
  place of the role and the fields of `UpgradeDef`. The order of the file is the menu order. `roles` lists every
  role an upgrade affects (`"*"`: all); a new infantry unit has to be added to `special_forces`.
- Still in Python: the damage table, fire, terrain and economy constants.

Tests: `tests/test_v116_stats.py`.

## 117. Raiders light tank (Rust Hound)

Unit `light_tank` (vehicle factory, 800 oil, no further requirement), weapon `shell_cannon`: unguided
`shell` projectiles with splash and their own warhead `shellcannon` (Uranium Ammunition counts it as a
cannon). Range equals `ifv_cannon`. Model `models._light_tank`; the AI trains it (`weights`). Tests:
`tests/test_v117_light_tank.py`.

AI: at most one light tank per six combat units, fewer against aircraft (it has no anti-air), and a
low weight on easy, so an easy AI does not defend better than before. Three seeded AI games moved to
other seeds.

## 118. Bastion Tank: ramming, machine gun and smoke

- `UnitDef.ram_light` (130): a tank that moves into an enemy light ground vehicle in front of it does this
  damage every `data.RAM_EVERY` s (`World._ram_light`, called from `_crush`; `Unit.ram_t` is the timer). It is
  not `UnitDef.ram`, the bulldozers' ordered attack.
- `WeaponDef.secondary` (`bastion_mg`): `Entity._fire_secondary` gives this gun its own target (`mg_target`),
  infantry or a light vehicle in its own range; the main gun's choice of target ignores it. Fortifying and the
  150mm Cannon do not change it.
- `UnitDef.smoke` (`SmokeDef`), `World.cmd_smoke`, `World.smokes` (saved): static clouds. `World.fire` rolls
  `miss` for enemy shots with a ground target or a ground shooter inside (`_smoke_spoils`): the shot loses its
  target and lands 1.5-2.5 tiles off. `Entity.smoked` halves the sight of enemy ground units inside.
  Salvos and barrages at a point are aimed at the ground and are not affected.
- AI (normal, hard): `_use_smoke`; `_wave_fight` rams standing light vehicles close by (hunters only).

Tests: `tests/test_v118_bastion.py`.

## 119. Unit editor

Request: a unit editor in the style of the game, in its own folder. `python -m editor` (PySide6, listed only
in `editor/requirements.txt`); the game never imports it.

- `data.load_stats(raw)` makes and checks all defs from the content of the four stats files without touching
  the module's tables. The game builds its tables with it, the editor checks unsaved values with it. New
  checks: `bomber.gun` / `bomber.barrel` must exist, no negative numbers (except `power`), and `hp`, `radius`
  and `time` above zero.
- `editor/model.py` (no Qt): `Document` with values by path, undo, list of changes, `problem()` and `save()`
  (all files are written beside the old ones first; `Conflict` if a file changed since it was read). Fields,
  types and help texts come from the dataclasses in `data.py`: a new field shows up by itself.
- `editor/texts.py`: names, units, groups and list columns. A field that is not in a group comes under OTHER.
- `editor/look.py`: Qt style from `ui_widgets.Theme`; metal plate and pictures are drawn by the game's code.
- `editor/fields.py`, `editor/window.py`: widgets and window. An ability with its own values can only be added
  where the other faction's version has it.

Tests: `tests/test_v119_editor.py` (the window tests are skipped without PySide6).

## 120. Hand-made maps and the map editor

Request: a map editor in the unit editor. The program is now called "Editor"; maps are its fifth page.

**In the game** (`wasteland/custommap.py`, no Qt):

- `MapSource` is what a map file holds: the ground, levels, ramps, scenery and fords as rows of letters and the
  objects (starts, oil, barrels, ruins, landmarks, bridges, rails) as lists. The ground is the one *under* the
  objects, so removing one leaves no hole. `build(resources)` makes the `GameMap`; it only depends on the file and
  the resources, so every computer gets the same map. `from_map` turns a generated map into a source.
- `tidy()` drops what cannot stand (order: starts, oil, landmarks, bridges, ruins, barrels) and is applied to every
  source that is read. `from_dict` refuses anything else with a `MapError`: map files and the host's map are
  foreign data.
- `check(map)` lists errors and warnings (ways between the starts, oil, room, evenness).
- Files: `~/.wasteland_command/maps/*.json`. `available()` lists the ones with two starts or more.
- `GameMap.custom` holds the source; saves store it, with `generator` = `SAVE_MARK` so that older versions refuse
  the save.
- New Game: option `custom_map` (the whole dict); size, water and number of starts come from the map. Players get
  their start through `"start"`, like with empty slots (section 116).
- Multiplayer: the host sends the map (`{"t": "map", "map": ...}`) when it chooses one and to everybody who joins;
  the options only name it. `net.PROTO` is 3.

**In the editor**: `mapdoc.py` (no Qt: brushes, stamps, symmetry, undo by whole states, files), `mapview.py` (the
canvas) and `mappage.py` (tools, dialogs, checks).

- The canvas draws with the game's `TerrainRenderer` and `SpriteBank`. Its textures are kept between versions of a
  map, and only the chunks near a change are drawn again, a few per event loop turn. During a stroke the tiles are
  only tinted; the real picture comes when the mouse button is released.
- On hand-made maps every tile rolls its small decoration (craters, plants, wrecks) from its own random stream, so
  a change leaves the rest of the ground alone. Generated maps look as before.
- A symmetric change turns the tiles and the object's rect by quarters. Landmarks take the nearest layout they have.
- TRY IT starts `main.py --quickstart coalition --map FILE` on a temporary file.

Tests: `tests/test_v120_custom_maps.py`, `tests/test_v120_map_editor.py` (its window tests need PySide6).

## 121. Maps that come with the game

Request: "Make three or four handmade maps for the game". Four map files (section 120) in
`wasteland/assets/maps` (`custommap.SHIPPED_DIR`): Rusty Ford (small, 2 starts), Crown Mesa (medium, 4),
Dead City and Iron Strait (large, 4). They were drawn with the editor's own tools and its symmetry; the
files are the source, change them in the editor.

- `custommap.shipped()` lists them, `menus.own_maps()` puts them before the player's maps. A map of the player's
  with the same name takes the place of a shipped one.
- The editor opens them too; `MapDocument.target()` never writes into `SHIPPED_DIR`, saving makes the player's copy.
- `check()` has nothing to say about any of them and the starts differ by 7 % at most.
- Rusty Ford was moved round after AI games (hard, 20 min): with the rich fields beside the ford the Raiders led in
  7 of 8, with them behind the bases both sides lead about equally often.

Tests: `tests/test_v121_shipped_maps.py`.

## 122. Free-for-all: everybody gets one attacker

Found while checking the balance of the maps of section 121. Without scouting an AI attacks the nearest start. On a
symmetric map two are equally near, and the tie went to the smaller x: on Crown Mesa starts 1 and 3 both attacked 4,
2 and 4 both attacked 1, and nobody attacked 3. `AIController._next_start` now takes, among the starts within
`START_TIE` of the nearest, the next one round the map, the same way round for every AI (the way depends on the
world's seed). A clearly nearer enemy still comes first.

Four hard AIs, 20 min, 12 games per map (every split of the factions over the starts twice); average share of all
units and buildings:

| Map | start 1 / 2 / 3 / 4 before | after | Coalition's share before | after |
|---|---|---|---|---|
| Crown Mesa | 19 / 35 / 42 / 4 % | 29 / 21 / 19 / 30 % | 49 % | 45 % |
| Dead City | 27 / 21 / 25 / 27 % | 24 / 22 / 29 / 24 % | 42 % | 54 % |
| Iron Strait (no tie) | 23 / 23 / 28 / 25 % | - | 48 % | - |

The standard error is 2-3 points for a start and about 2 for a faction, so the maps themselves were left alone.
Tests: `tests/test_v122_ai_targets.py`.

## 123. Finishing off a beaten opponent, and whom to attack with three or more players

What AI games showed (four hard AIs, 30 min):

- Waves took the building that is nearest and worth most, no matter whose. An AI worth 74,000 oil saw that an enemy
  had five undefended buildings left and sent its next waves to a strong one and to an oil rig of a third.
- With other enemies known nobody looked for the rest of a side whose known buildings were all gone. One lived on for
  ten minutes with an oil rig, one with a heavy helicopter in transport mode (every armed unit keeps a player in the
  game, and `Unit.armed` counts its bomb load).
- A full army stood at home during the pause after a wave.
- In a duel two of twelve units went home from three undefended buildings, and the winner, without oil, waited minutes
  until its small army reached the usual size of a wave.

What changed (`ai.py`, section "finishing off a beaten enemy"; settings in `PROFILES`):

| Setting | easy | normal | hard | |
|---|---|---|---|---|
| `finish_share` | 0 | 0.12 | 0.2 | an enemy whose known worth is at most this share of the own worth is **beaten** |
| `edge` | 0 | 2.5 | 1.5 | own army / known army and guns of the enemy: from here on **clearly stronger** |
| `full_pause` | 0 | 90 s | 45 s | pause between two waves when clearly stronger, or with a full wave at home |
| `hunt_squad` | 0 | 3 | 5 | units that look for the last buildings and units |

Zero switches a rule off: easy plays exactly as before.

- **Only what is known counts.** `_foe_worth` adds up the known buildings and the armed units seen lately. That number
  says nothing about a base nobody looked at, so `_judge_foes` also asks for the middle of the base (the known main
  building, else the start) to have been in sight during the last `FOE_LOOK_TTL` s and for the ground round it to be
  explored. With three or more players the Com Station therefore looks at the base that was out of sight longest
  (`_recon_foe`) before it refreshes old buildings.
- **One enemy after the other** (`_choose_prey`, three or more players): the waves go for the nearest known base. A
  beaten enemy counts as nearer (`PREY_BEATEN`); buildings of the others count as further away (`PREY_OTHERS` in
  `_pick_target`), so a wave still takes what lies on its way. The choice stays for `PREY_HOLD` s, while a wave is
  out, and until a beaten enemy is gone. `focus_pid` (section 26) still decides about towers, staging and the economy,
  and the first target is the one of section 122. Who is human plays no part.
- **Against a beaten enemy** the next wave follows after `FINISH_PAUSE` s with `FINISH_SIZE` of the usual size, and the
  rest of a wave stays as long as it is stronger than what stands there (`_mop_up`). `keep_home` units stay behind
  unless every enemy is beaten, and a threatened base still calls everybody back. With three or more players a wave
  below the usual size is for this enemy only (`wave_for`): it does not start when his rest stands under too many
  guns, and it comes home when he is gone instead of marching on to a strong one.
- **The hunt** (`_manage_hunt`): an enemy is still in the game but nothing of it is known. A squad of fast fighters,
  one of them able to shoot at aircraft and one at buildings, looks through the map in squares of `HUNT_CELL` tiles,
  its start and the oil fields preferred, or goes where a unit was seen a moment ago. It comes from the units at home,
  or from a wave that only searches as well, in the last stand (section 109) too. A defended place is left to the
  waves, and so are squares under known guns of others. After a hunt in vain the next one for the same enemy waits
  `HUNT_RETRY` s, then three and nine times as long (`hunt_rest`). On islands only aircraft go.

Tried and left out: calling back the last units of a wave while a full army waits at home (hardly ever happened), and
turning on a leader whose known worth is 1.5 times that of the others. It named the strongest player in 84 % of the
cases, but such knowledge is rare; the AIs changed their target twice as often and nothing else changed.

Four hard AIs, 30 min, 20 games (the four maps of the shared list and fresh seeds):

| | before | after |
|---|---|---|
| players knocked out | 15 | 32 |
| games with a player knocked out | 12 | 17 |
| sides that fell below 15 % of the strongest | 26 | 37 |
| ... and were still in the game five minutes later | 5 | 0 |

Duels keep their winners: hard beats easy after 16.2 minutes on average (17.6 before), normal beats easy after 22.6
(23.5), hard beats normal after 23.7 (24.1); 9 of 11 duels between hard AIs end within 40 minutes (7 before).

(These numbers are from this part alone, without sections 124-126 and the corrections of the review.)

Known limits: a last U-boat under water is not found. Units at posts (artillery, anti-aircraft, mortars, escorts) do not
join the waves, so an AI without income can still wait for minutes with a third of its army at home.

Tests: `tests/test_v123_ai_finish.py`.

## 124. AI: what to do with spare oil

An AI that is ahead ends up with 6,000-14,000 oil in a full storage. What stopped it, second by second in games of the
old code while it had more than 2500: nearly always the army cap, then the production speed (all queues full), hardly
ever a reserve. The cap counts heads, and a third to half of those 32-48 heads were cheap infantry; a small storage
(4500-6500) never held enough to stretch the cap; the second factory came at 10-12 min although the oil lay there from
minute 7; the five upgrades were bought by minute 14.

Profile key `spend_rich`: 0 easy and normal (as before), 2 hard. "Spare" is the oil beyond the reserves.

Normal had 1, but there mostly the Raiders have oil to spare. In 72 duels between two normal AIs on 36 maps, every map
from both sides, the Raiders' share of all value (100 % for a win) was 63 % before sections 123-129, 83 % with them and
69 % without this one (+6 % with a standard error of 4 on the same maps). None of the other sections did that: without
the finishing it was 87 % (48 duels).

- **Places** (1, which no difficulty uses now, and 2): with `RICH_OIL` to spare and `RICH_TAKEN` of the cap taken, `_rich_weights` trains units cheaper
  than `RICH_CHEAP_COST` only up to `RICH_CHEAP_SHARE` of the cap (half on normal, a quarter on hard; medics and
  engineers do not count). Not in the last stand (section 109) and not during an air raid, when the flak has to come fast.
  Against an enemy that flies, units that hit aircraft are not held back until they are a fifth of the army, or as
  large a share as his aircraft (the Coalition's rocket soldier is cheap and would be the first to go).
- **Dearer units** (2): the weight of a role grows with its cost, but none gets more than `RICH_ROLE_SHARE` of the cap.
  In field battles of drawn armies the dearer mix won 22 of 24 with equal heads and 12 of 24 with equal oil: it is no
  better for its price, only for its place.
- **Cap** (2): `_spill` stretches it `RICH_SPILL` times as fast, and fully as soon as the storage is full. The highest
  cap is the same as before (48 on hard, 33 on normal), and `_army_cap` itself is unchanged.
- **Factories** (2): a second and a third vehicle factory with `RICH_FACTORY_OIL`, from `RICH_FACTORY_AFTER`, while all
  the others are at work.
- **Upgrades** (2): `upgrades` is 8 on hard, but the last `rich_upgrades` = 3 are bought only from spare oil and never
  saved for.

New rules against the old ones in the same game, hard, seeds not used for tuning, both sides played:

| | games | new rules | old rules |
|---|---|---|---|
| duels won | 8 | 5 | 0 |
| duels undecided at 40 min, ahead | | 2 | 1 |
| army value in duels at 10 / 15 / 20 / 25 min | | 16.2 / 22.8 / 30.9 / 28.1k | 12.5 / 16.7 / 17.0 / 12.2k |
| average share of all value, four players (1 = even) | 6 | 1.27 | 0.73 |

A game with four players depends more on the start than on the rules: on Crown Mesa starts 2 and 4 won whoever had the
new ones. Normal lost all 5 games against the old hard (4 of them with drafts that gave it at least as much) and won one
and lost one against the old normal. On the same 16 seeds a game minute cost 4 % more computing time.

What it does not do: the oil still piles up. The side that is ahead has more than 2500 for 37 % of the game (old rules:
39 %); once its 48 places are filled with good units and everything is bought, nothing is left to buy.

Tests: `tests/test_v124_ai_spare_oil.py`.

## 125. The AI looks for new oil before the old runs out

Found in games of hard AIs: a field lasts 17 minutes at most, and after 20 minutes most sides were down to one
working rig or none although free fields with oil were left. Looked at every 10 s in six games (749 looks after
minute 5 with at most one working rig), the reasons were, several at once possible: the free field rested for
240 s because a rig was lost there (257), it was nearer to the enemy than to the own base (213), a known enemy
building stood within 9 tiles (73), no main building (70), too little oil for the rig (25). A bulldozer was
missing only 11 times. Besides:

- A site is paid when it is placed, the bulldozer drives there afterwards. 50 of 62 lost sites were shot within 5 s
  of being placed: an enemy stood there already. Fields next to the base had no rest at all.
- A field was refused for the whole game when the first free tile beside it was a pocket between cliffs
  (10 of 610 pairs of a player and a field on 22 maps).
- Three refineries at dry fields kept the AI from building one at a new far rig.

Three switches in `PROFILES`, all off on easy, which plays exactly as before:

| | easy | normal | hard |
|---|---|---|---|
| `oil_ahead`: a rig whose field is dry within this many s is fading | 0 | 180 | 300 |
| `oil_short`: with fewer lasting rigs the next field is urgent | 0 | 2 | 3 |
| `oil_far`: the next field may lie on the enemy's side | no | no | yes |

- **In time.** `_rig_fading` compares what is left with the pumping rate. A fading rig does not count towards
  `max_rigs`, `_oil_running_low` looks `oil_ahead` s ahead, and a side short of oil (`_oil_short`) builds the next rig
  before a refinery for a far one. Refineries without a lasting rig nearby (`_spare_refineries`) do not count towards
  the three allowed; no refinery is built for a fading rig.
- **Not where an enemy stands.** `_watched`: no site where an armed enemy (no aircraft) was seen within
  `FIELD_WATCH_TILES` in the last 45 s (8 s next to the base). Bulldozers on the way to such a place turn round when
  an armed enemy is near, and nobody is sent there before it is quiet again. The site decides, not the place where the
  bulldozer is: with an enemy beside the road only it would be stopped and sent on in the same step, and the site
  given up after six such rounds.
- **Shorter rest.** A side short of oil comes back after 60 s per rig lost on that field (`field_losses`), 240 s at
  most. A site shot between two looks of `_think_intel` counts as lost too.
- **Look first, then build** (hard). Short of oil, with the army ready and once contested fields are open
  (`_contest_fields`), the AI also takes fields on the enemy's side: not within `FAR_CLAIM_TILES` of another start or
  behind an enemy's base, and only after all others. The rig is paid only when the field is visible and quiet. Until
  then it is the `claim_wish`, and the escort for contested rigs goes there first (`_claim_spot`). It stays until the
  site stands, also when oil or a bulldozer is missing at that moment, but not longer than `CLAIM_S`. If it
  does not get there in that time, the field rests like after a loss. With three or more players a field next to any
  enemy's start is his (`_contested` too, so the escort stays with the site). Only a side without a lasting rig
  and without the army to look first takes such a field blindly: it has nothing to lose. A contested field where a rig was lost is
  looked at in the same way.
- **Cliffs.** `_ring_joins` tries every tile round the rig, not only the first.
- A rig site the bulldozers gave up (`blacklist`) is sold, so that the field is free again.

Hard AIs, the new against the old AI in the same game, each game played twice with the sides swapped, on seeds not
used while tuning (Rusty Ford 614 and 615, medium 611, small 613 and, with four players, Crown Mesa 621, Dead City
622, Iron Strait 623, medium 624; 16 games of 30-35 min, 24 sides each):

| Per side | old | new | only old AIs (8 games) |
|---|---|---|---|
| Time after minute 5 with at most one working rig | 27 % | 19 % | 24 % |
| ... although a free field was left | 24 % | 18 % | 23 % |
| Working rigs after 20 min | 1.2 | 1.7 | 1.1 |
| Oil collected | 152 000 | 171 000 | 157 000 |
| Bulldozers lost | 2.1 | 2.1 | 2.4 |
| Rigs placed / finished ones lost / sites lost | 11.9 / 4.2 / 3.8 | 12.2 / 4.8 / 3.2 | 13.2 / 4.6 / 4.9 |

The oil is 19 000 more in the same seat (standard error 7 600; more in 17 of 24); against games of old AIs alone it is
14 000, the rest is oil the other side did not get. Small 613, Dead City 622 and medium 624 show no gain, and neither
do six more games on seeds where earlier versions had looked bad: medium 221 and 225 about even, Rusty Ford 401 worse
both ways round (contested rigs lost again and again to pushes and helicopters; `_watched` leaves aircraft out).
Without looking first the AI lost far more sites with four players and had nothing to show for it.

Tests: `tests/test_v125_ai_new_oil.py`.

## 126. AI: Fire Bombers that hit something

Since section 89 the Raiders' planes came home, but two runs in three hit nothing. Why, from the flights of ten games:
the target was a group in sight at the moment of the order, and the flight there takes 15-35 s. Harvesters drove off,
attackers walked on, and when the group had left everybody's sight the plane went on to the old place and emptied its
load there; on the last 11 tiles the aim could not be changed at all. Known buildings did not count (an oil rig only
after 150 s without a group), so a parked plane mostly waited for a group to come into sight. Barrels were only kept
clear of own troops at the middle of the line: one run burnt 800 oil worth of them.

`PROFILES[...]["bomber_aim"]` (normal, hard) switches the new rules on; easy plays as before.

- `_run_marks` lists what a run can hit as far as the AI knows: enemy ground units in sight, where they will be when
  the plane is there and how far they may have strayed from that (`BOMBER_DRIFT`), and `known_buildings` of players
  still in the game.
- `_run_harm` is the damage (in oil) to expect of one line: length and reach of the guns or barrels, damage table,
  fire, the burning of an oil rig. Buildings that survive count `BOMBER_HURT`, kills `BOMBER_KILL`, rigs `BOMBER_RIG`.
- `_best_run` compares lines over the richest spots (`_run_lines`: straight from the plane, along the group, through
  two targets) with both loads and takes the one that pays most: damage minus `_plane_price`, the price of the plane x
  risk squared. At least `BOMBER_GAIN` must be left, about the price of the refuel (`BOMBER_GAIN_AIR` for a plane that
  is out already). No barrels where the fire reaches own or allied troops or where they are heading (`_burns_own`);
  the guns do not hurt them.
- `_route_risk` is `_plane_risk` for the whole flight, the way home included; the limit is `BOMBER_ROUND_TRIP` x
  `BOMBER_RISK`. After a plane turned back the parked ones wait `BOMBER_REST` s, longer each time in a row: what drove
  it home is still about, and every landing costs a refuel. What is known of an enemy base replaces what is assumed (`_route_guns`). Helicopters that were seen
  and lost again still count, wide about their base (`BOMBER_FLYERS`): without that they shot down two of the lost
  planes in three, often on a flight ordered seconds after another one had turned back because of them.
- In the air only the danger that turning back would spare counts (`_back_risk`). Compared with the danger of the whole
  flight the planes often flew home from the edge of the target, with their load and through the same guns.
- `_follow_run`, every think step on the last `BOMBER_EYES` tiles: aim anew without a loop; a target too close for
  the middle of the line gets its beginning. While nothing worth it is in sight the line is pushed on, so the plane
  holds its fire until it is over the place (`fb_goals`, saved). Nothing there either: another target, else home with
  the load. Farther away it turns back only when the danger it sees by now costs more than the run is worth.
- `bomber_wait`: s without a group before a building is attacked: 90 on normal, 0 on hard.

11 games of 30 min on other seeds than those the constants were set on, before and after (damage as it was booked, by
the plane that did it, in oil; the last column: own troops burnt):

| AI, maps | planes built / lost | runs | runs with 100 oil of damage or more | damage per plane | own |
|---|---|---|---|---|---|
| hard, small | 6 / 1, now 6 / 0 | 9, now 11 | 56 %, now 91 % | 280, now 920 | 0, now 0 |
| hard, medium | 9 / 4, now 10 / 8 | 37, now 15 | 22 %, now 93 % | 780, now 2150 | 460, now 0 |
| normal, both | 7 / 2, now 7 / 3 | 23, now 6 | 26 %, now 100 % | 640, now 1090 | 1110, now 0 |

There are fewer runs, because the plane waits for something worth its price, and on medium maps more planes are lost:
the good targets stand in the enemy's base. Who wins did not change. (`_back_risk` was added after a look at the
small ones of these games.) A think step of the hard Raiders takes 0.3 ms more.

Tests: `tests/test_v126_bomber_targets.py`.

## 127. Editor: two parts, default and settings files, map size, units and buildings on maps

Requests: a default and a load setting for the units; map size, NEW and LOAD easier to find; units and buildings on
maps; deep, rich and sea oil easier to find (they were an option of the oil tool); the editor split in Units and Maps.

**Stats.** `wasteland/assets/stats/default/` holds a copy of the four stats files that only the editor's DEFAULT and
LOAD read. **After every balance change run `python -m wasteland.stats`**; a test compares the copies.
A settings file (SAVE AS) holds all four files in one. `Document.load_from` lays it over the defaults, so files of an
older version still load: entries they do not have keep the default, unknown ones are dropped (both are counted).
DEFAULT and LOAD are one undo step with the path `WHOLE`.

**Maps.** Two new object lists in `MapSource`: `buildings` and `units`, `(x, y, role, start number from 0)`. A map
with one of them is written as format 2, which older versions refuse; all others stay format 1 with the same digest.

- `tidy()` drops what cannot stand: `building_stands` and `unit_stands` follow the rules of `World.placement_problem`
  (shore, water, plateau edges, oil field). When a start goes, what belongs to it goes too (`keep_starts`).
- `World._setup_placed` spawns them once, at a new game: buildings first, complete and free, then the units. Start
  numbers go through `map.seats`; an empty start and what the player's faction does not have are left out. A placed
  refinery brings no harvester. Gunships and Fire Bombers are parked on the first airfield with room.
- `MapSource.resize` keeps the middle and fills new ground with the most common open ground; the size is a part of the
  undo state.
- With symmetry, a copy belongs to the player whose start is the copy of the owner's start; without one it is left out.

Tests: `tests/test_v127_editor.py`.

**Layout** (later request). NEW, LOAD, SAVE, SAVE AS, DEFAULT, UNDO, REDO and TRY IT are a menu strip above UNITS and
MAPS (`EditorWindow._menu`), always in the same places: NEW and TRY IT are grey for values, DEFAULT for maps. Units, buildings and
landmarks are tools too, but are chosen on the right (`PLACE`, `MapPage._side_panel`): one panel of stacked cards with
the tabs Map, Units, Buildings and Landmarks. "Map !" says that CHECK found something.
The tools `bridge_high` and `bridge_low` set the height of a bridge (section 32), which before came from its length.
A right click or Esc while the left button is held gives up a stroke or a move (`MapView.canceled`,
`MapPage.cancel`, `MapDocument.cancel`): the map goes back to the state of the last undo step.

## 128. Bridges, roads and railways at 45 degrees

Requests: bridges, roads and railways at an angle, then only at 45 degrees, with a proper transition to the land and
smooth edges; a bridge length that can be seen and set. Only maps made by hand have them; the generator still builds
along the axes. A map with one of them is written as format 3. `mapgen.snap45` turns a dragged line into one of the 8
directions (editor and `drag_bridge`); `tidy()` drops anything else from a file.

**Bridges.** In `MapSource.bridges` the fifth value 2 (down to the right) or 3 (up to the right) makes the first four
the box round the two bank tiles the bridge joins (`slant`, `slant_ends`). `Bridge.line` holds these two tiles, `angle`
and `axis()` the direction and the centre line, `skew` (`shore_skew`) how the shore runs at each end.

- `mapgen.slant_tiles` says which tiles the 2 lanes cover, in integers only, so every machine gets the same ones. The
  water tiles among them are the deck: path finding, ships, collapse and rebuilding work per tile as before.
  `BridgeMixin._bridge_dist` replaces the distance to the deck's rect for hits and bulldozers.
- The model is the same one, sheared so that its ends and piers run along the shore, then turned
  (`bridge_model(slant=)`); its origin is then the middle. The wall of an end with land to the south leans back.
- `parts()` are the tiles an object really covers (not the box of an angled bridge).
- The editor's LONGEST is an argument (`longest`) of `find_bridge` and `drag_bridge`, not a part of the map. A map holds
  up to `BRIDGE_LONGEST` tiles.

**Roads.** `streets` are `(x0, y0, x1, y1, width)`; one of an even width runs along the corners of its tiles, like a
2-lane bridge. `build()` sets their tiles (`street_tiles`) to ROAD where the ground is open, and keeps what was below in
`GameMap.street_under`, only for drawing. `street_lines` says what is drawn: a road near a bridge swings over to its deck
(instead of the approach decals of section 55), an angled bridge without a road gets a short one, and an end that leads
nowhere fades. `TerrainRenderer._paint_streets` draws them into the road mask, so the tiles leave no steps.

**Railways** stay lists of tiles. `_rail_line` puts a stretch that equals `tile_line` of its ends exactly on the line, also on
generated maps. A track that begins where another ends carries it on.

**Smooth edges.** Tracks and lane marks at an angle are drawn `SMOOTH` (4) times as large and scaled down; angled bridges
are rendered with 4 instead of 2 samples a pixel each way. What runs along the axes looks as before.

Tests: `tests/test_v128_angled_bridges.py`, `tests/test_v127_editor.py`.

## 129. AI: Hawks with tank rockets, so that the Coalition keeps up

With sections 123-126 both sides play better, but the Raiders gained more: they had the oil to spare, and what they
buy with it is Scrap Crawlers, which cost the Coalition 6 of the 9 harvesters it lost in a duel. Up to minute 12 both
sides were even, then the Raiders' army grew on. Field battles for the same oil showed what the Coalition's usual mix
is worth against the Raiders' usual army (share of the own army left minus the enemy's): the mix -0.26, Hawks +0.07,
**Hawks with tank rockets +0.46**. No AI had ever bought the Tank Destroyer Kit (section 32).

- `tank_hawks` in `PROFILES`: the share of the Hawks that carries tank rockets, 0.67 on hard, 0.5 on normal, 0 on easy.
  `_tank_hawks` lowers it against infantry (the full share from `TANK_HAWK_VEHICLES` seen vehicles on) and aircraft,
  which the rockets cannot hit.
- `_wanted_upgrades` asks for the kit with two Hawks and enemy vehicles about.
- `_switch_hawks` changes the weapon when a Hawk is on a pad to rearm, or next to one because it was just built; none
  is called home for it. One with ammunition left only gives it up for a free pad and while the base is not under
  attack. It changes back only when two more than wanted carry rockets, and never because the enemy is out of sight
  (a sandstorm lasts as long as the memory of `seen_units`).
- `_defend` does not send a Hawk with tank rockets to meet aircraft.
- The kit and Drill Improvement no longer wait for the first cruise missile (`LAUNCHER_NOT_BEFORE`, section 88; not
  on easy). The kit used up the one upgrade that was allowed before it, and the drill came at minute 15 instead of 10.
- With the kit, Hawks weigh more the more of the enemy army is armoured.

The Raiders' share of all value in duels between two hard AIs, 48 on 24 maps: 59 % before section 123, 63 % now (+4 %,
standard error 7); four hard players, 24 games: 55 %, and 60 % with an earlier draft of this section. For normal see
section 124.

Tried and left out: saving for the second harvester before the first attack (hard 72 %, normal unchanged); harvesters
that turn back from an enemy force (about as many were lost, only later); more heavy tanks and Hawks but fewer snipers and riflemen, up to 4 cannon towers, one IFV per 4, 6
or 8 fighters instead of 12. In 24 duels each the Raiders' share stayed between 71 and 92 % (78 % without them).

Also: no fire post of a Mortar Team lies in the zone of a nuclear plant any more (it waited outside for ever).

Tests: `tests/test_v129_ai_tank_hawks.py`.

## 130. Blueprints, first come first served; tanker bulldozers at oil rigs

**Blueprints.** A placed building is only a plan (`Building.plan`, saved) until a bulldozer or crane ship reaches it.
`World._plan_ids` holds them; they are not in `building_grid` and block no path. `is_visible_to` shows them to the owner
and allies only, `can_attack` and `damage` ignore them, and they do not keep a player in the game (`_check_victory`).
`layout_grid(pid)` is the grid plus the player's own and allied blueprints: placement rules, clicks and the AI's base
layout use it, so own buildings still cannot be placed on each other while an enemy's blueprint is never given away.

`begin_construction` (first tick of work) puts the site on the grid and moves units off it. Every other blueprint on its
tiles or oil field is cancelled with all its oil back (event `plan_lost`). A fortified unit on the ground stops the start;
the blueprint stays. `field_rig(id)` ignores blueprints, `field_rig(id, pid)` counts the player's own ones.

The view draws a pale blue ghost (`Sprites.blueprint`) with a dashed outline, without shadow or health bar.

**Tanker bulldozers** (section 23) work an own oil rig like a harvester: `cmd_harvest` and the right-click plan take them.
They carry their 100 oil to the refinery and come back. They still look for no work of their own.

**Range rings.** A selected own armed building, also a blueprint, shows how far it shoots (`_draw_defence_ranges`): orange
against the ground, blue against aircraft, one ring if both are equal.

Prices: Light Tower and Lamp Tower 300, Patrol Jeep 350, Dune Buggy 250.

Tests: `tests/test_v130_blueprints.py`.

## 131. Blood and burning units

* `Effects.blood` runs on every `destroyed` event of an infantry unit: red spray, flying drops and a stain. Stains are
  ground decals tagged `"blood"` (12 directions, 3 variants, cached): at most `MAX_BLOOD`, each fades after
  `BLOOD_TIME`. None on water, nor under soldiers who die in the air.
* The `crush` event carries `angle`, the way the vehicle drives: a larger splash is thrown that way, and the
  `destroyed` event that follows adds no second stain. The `crush` sound is a thud, snapping bones and a wet squelch.
* **Flames.** `damage(burn=True)` (burning fields, `data.BURN_WARHEADS`, the fireball of oil) marks the `destroyed` event
  `burnt`. Such a soldier staggers on in flames for `BURN_RUN` s (`Effects.burners`, no blood), cries `burn_death` and
  collapses into a small fire on a charred spot; a vehicle burns in more places and longer.
* The `explosion` event of a dying soldier carries `troop` and draws no fireball any more.
* Purely visual: nothing of it is part of the simulation or of a save game.

Tests: `tests/test_v131_blood.py`.

## 132. Minelayer and Scavenger

* **Minelayer** (`minelayer`, Coalition; `UnitDef.land_mines` = 6). It uses the sea mine code: ability `"mine"`,
  `World.cmd_lay_mine`, `Unit.mines`; its entries in `World.mines` carry `"land": True`. `Unit.mine_cap` and
  `lays_mines` cover both layers. No upgrade needed. `_can_lay_land_mine`: not on water, bridges or buildings, and
  `LAND_MINE_GAP` from other own mines.
* `_update_land_mines`: the first enemy ground unit within `LAND_MINE_TRIGGER` sets a mine off; every ground unit
  within `LAND_MINE_BLAST` is hurt (own too). Ships and flying aircraft neither trigger nor suffer. Visibility and
  detector as for sea mines (`mine_visible_to`).
* Reload: `cmd_mine_reload` / RELOAD sends it to the nearest own repair station and back. On the pad it is repaired
  first, then loads (`repair_state` `"loading_mines"`); a visit for repairs loads mines as well.
* **Wrecks** (`World.wrecks`, saved): `kill` leaves one for each vehicle or aircraft on land with `WRECK_OIL_SHARE` of
  its price, gone after `WRECK_LIFE` s. `seen` lists the players who have had it in view.
* **Scavenger** (`scavenger`, Raiders; `can_harvest` + `scavenges`): the harvest order with the states `to_wreck` and
  `salvaging`, then the usual trip to a refinery. Rigs and fields are closed to it. `wreck_for` finds the next wreck
  within `SALVAGE_SEEK` tiles of itself or of its last wreck; two Scavengers never take the same one.
* AI (`_manage_field_crews`, profile keys `land_mines`, `scavengers`; normal and hard, not on Islands): one
  Minelayer mines the way from the enemy, 1 / 2 Scavengers clear wrecks near the base. Bought from spare oil only.
* Both need a `repair_station` (`prereqs`).

Tests: `tests/test_v132_field_crews.py`.

## 133. AI: Fire Bombers in wings

Before this the Raiders' AI mostly owned one Fire Bomber, and most of its ordered runs turned back on the way. Normal
and hard only (`bomber_aim`); easy keeps its rules.

* **Number.** `fire_bombers` is 3 on normal and 5 on hard, `airfield_after` 600 / 480 s, one Gunship each.
  `_train_special` trains bombers before the Gunship, which waits for the first `BOMBER_SAVED`; these are saved for,
  further ones come from spare oil. A lost one may be replaced after `BOMBER_GAP` s. `bomber_wait` is 0: known
  buildings are targets at once.
* **Wing.** When `_manage_fire_bombers` finds a run for a parked plane, every other plane that is parked, whole and
  can pay its refuel starts with it. `_wingman` picks its line beside the leader's; every other wingman prefers the
  guns (`BOMBER_STRAFE`). `_wing_share` divides the expected fire among the planes with a target within `BOMBER_WING`
  tiles, so a wing dares more than one plane.
* **On the way.** `_follow_run` turns back only when the danger costs `BOMBER_NERVE` times what the run is worth (the
  flight and the refuel are paid for). A plane sent to strafe keeps to its guns when it takes a new aim.
* **Rest of the load.** A plane in the air without a run takes any further one worth `BOMBER_GAIN_MORE`.
* `fb_stats["gun_runs"]` / `["barrel_runs"]` count *ordered* runs; the event `bomber_run` is a run really flown.

Flown runs per game on normal (12 duels of up to 30 minutes, the same maps): guns 0.1 -> 4.8, barrels 0.5 -> 6.7.

Tests: `tests/test_v133_bomber_wings.py`.
