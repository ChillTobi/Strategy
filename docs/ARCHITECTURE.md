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
* Player 0 is the human, player 1 the AI. `world.players[i].id == i`.
* Everything that must survive save/load lives in the World / AI and is
  serialised by their `to_dict()`/`from_dict()` (JSON-safe types only).

## 1. Package layout and ownership

```
main.py                         entry point -> wasteland.app.main()
wasteland/settings.py           (shared) constants + UserSettings
wasteland/data.py               (shared) factions, weapons, units, buildings
wasteland/mapgen.py             [MAP]    GameMap + procedural generation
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

    @classmethod
    def generate(cls, seed: int, size: int, num_players: int = 2) -> "GameMap"
    def in_bounds(self, tx, ty) -> bool
    def tile(self, tx, ty) -> int   # out of bounds -> MOUNTAIN
    def ground_passable(self, tx, ty) -> bool   # terrain only (no buildings)
    def buildable(self, tx, ty) -> bool  # SAND/DIRT/ROCK/ROAD/RUBBLE (not OIL)
    def speed_mult(self, tx, ty) -> float  # ROAD 1.15, SAND 0.9, RUBBLE 0.75, else 1.0
    def field_at(self, tx, ty) -> OilField | None  # field owning an OIL tile
    def to_dict(self) -> dict       # {"seed","size","reserves":[...]} (map is regenerated)
    @classmethod
    def from_dict(cls, d) -> "GameMap"
```

Generation must be **deterministic** for `(seed, size)` (use `random.Random(seed)`),
must look post-apocalyptic (desert, rocky ground, dirt, cracked roads, destroyed
cities = ruin clusters + rubble + roads, lakes, mountain ridges), and guarantee:
start positions in opposite corners (≥ 6 tiles from edges), a buildable 3x3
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
                 fog_of_war: bool = True, _empty: bool = False)
        # creates GameMap, 2 players (human = player 0, AI = other faction),
        # places each main building (completed) at its start position, one bulldozer
        # next to it, STARTING_OIL each; reveals around the start.
    map: GameMap
    players: list[Player]
    entities: dict[int, Entity]          # alive entities by id
    projectiles: list[Projectile]
    time: float; tick: int
    rng: random.Random
    difficulty: str; fog_of_war: bool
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
    def is_visible_to(self, entity, pid) -> bool               # fog check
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
{"type":"under_attack", "pid", "id", "x","y"}            # throttled: max 1 per 8 s per player
{"type":"insufficient_oil", "pid"}
{"type":"low_power", "pid"}                              # when it starts
{"type":"cannot_build", "pid", "reason": str}
{"type":"oil_delivered", "pid", "amount"}
{"type":"field_depleted", "field_id"}
{"type":"production_refund", "pid", "id", "amount"}      # queue of a destroyed producer refunded
{"type":"game_over", "winner": pid | None}               # None = draw (both sides wiped out together)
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
    kind: str                   # 'bullet' | 'shell' | 'rocket' | 'flak'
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
* **Production**: buildings with `produces` hold a queue (max `MAX_QUEUE`).
  `cmd_train` checks `can_produce` (completed producer building owned,
  prereqs, main building **not** required for training) and oil, pays, enqueues.
  Progress `dt / build_time` × (`LOW_POWER_PRODUCTION_FACTOR` if low power).
  Finished units spawn at a free tile next to the building's exit and move to
  the rally point if set. Helicopters spawn on the pad at `HELI_ALTITUDE`.
* **Power**: completed buildings add `defn.power` (+produce / -consume).
  Construction sites consume nothing. `powered = not low_power`. Towers with
  `needs_power_to_fire` don't fire when unpowered.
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
  Medics auto-heal damaged own infantry within sight.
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
  one player remains, set `winner` and emit `game_over`. If the last players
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
* `models.py`: a 3D model for every `f"{faction}_{role}"` (all 10 unit roles
  and all 8 building roles for both factions). Coalition = clean military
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
    def unit_body(self, faction, role, angle) -> tuple[Surface, tuple[int,int]]  # surf, anchor offset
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
guards such a rig with a small escort.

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
  Shift adds; double-click selects all on-screen own units of that type.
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
  **Exit**. New Game screen: faction choice (with blurb + preview icon),
  difficulty, map size, seed (random/editable), fog of war toggle, Start.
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
