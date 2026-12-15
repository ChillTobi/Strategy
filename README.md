# Wasteland Command

A post-apocalyptic real-time strategy game in the spirit of the classic 90s
RTS games (Command & Conquer and friends), written in pure Python with
[pygame-ce](https://pyga.me/).

The world is drawn in a classic top-down 2D view, but every unit and building
is a real 3D model, flat-shaded and lit by a small software renderer and
pre-rendered at 32 rotations. The terrain is height-shaded, ruins and
mountains are extruded, and everything casts shadows.

![Wasteland Command screenshot](docs/screenshot.jpg)

## Features

* **Two factions** with their own unit and building models and names:
  the disciplined, well-armoured **Iron Coalition** and the cheap, fast
  **Rust Raiders** riding welded scrap.
* **Procedural post-apocalyptic maps**: desert and dunes, rocky ground,
  lakes, impassable mountain ridges, and destroyed cities with cracked roads,
  rubble and burnt-out ruins. Each map comes from a seed, in three sizes
  (64, 96 and 128 tiles).
* **Oil economy**: plant oil rigs on oil fields, and harvesters carry the
  crude to your refinery. Fields run dry over time.
* **Energy**: power plants supply energy. On low power, production runs at
  half speed and light towers stop firing.
* **Construction with bulldozers**: you start with a main building and one
  bulldozer. The main building is required for all construction and defends
  itself with a machine cannon that hits ground and air.
* **Infantry** (soldier, rocket soldier, medic), **vehicles** (MG buggy,
  medium-armoured cannon truck, AA jeep, faction heavy) and a fast
  **recon helicopter**.
* **Fog of war**: explored-but-unseen areas are darkened, and enemy
  structures are remembered where you last saw them.
* **A computer opponent** on three difficulty levels. It builds a base,
  expands to more oil fields, counters your unit mix, defends, and launches
  attack waves.
* **Effects**: muzzle flashes, tracers, rocket smoke trails, shells, flak
  bursts, explosions with debris and shockwaves, burning wrecks, scorch marks
  and helicopter crashes.
* **Sound effects** synthesised in code at start-up (no asset files).
* **Menus**: new game, save and load (10 slots plus a quicksave), settings,
  and exit, both from the main menu and from the in-game pause menu, plus a
  victory/defeat screen with statistics (load or start a new game from there).

## Installation

Python 3.10 or newer is required.

```bash
pip install -r requirements.txt     # installs pygame-ce
```

The only dependency is `pygame-ce`. Plain `pygame` 2.x also works.

## Running

```bash
python main.py                          # main menu
python main.py --quickstart coalition   # jump straight into a game
python main.py --quickstart raiders --difficulty hard --map-size large --seed 1234
python main.py --help                   # all options
```

| Option | Meaning |
|---|---|
| `--windowed` / `--fullscreen` | override the window mode from the settings |
| `--quickstart FACTION` | skip the menus and start as `coalition` or `raiders` |
| `--seed N` | map seed for `--quickstart` (default: random) |
| `--difficulty {easy,normal,hard}` | AI difficulty for `--quickstart` |
| `--map-size {small,medium,large}` | map size for `--quickstart` |
| `--no-sound` | disable audio |

Settings and save games are stored in `~/.wasteland_command`. Set the
`WASTELAND_HOME` environment variable to use a different folder.

## Controls

### Mouse

| Action | Effect |
|---|---|
| Left-click | Select a unit or a building. Buildings and enemies are always selected on their own; enemies can be inspected but not commanded. |
| Left-drag | Box-select your own units (never buildings). The box stays anchored on the map, so you can edge-scroll while dragging to select a large group |
| Shift + left-click / drag | Add units to the selection, or remove them |
| Double-click a unit | Select all your units of that type on screen |
| Right-click | Context command for the selected units: **move**, **attack** an enemy, **harvest** (harvesters on an oil rig), **unload** (loaded harvesters on a refinery), **resume construction** (bulldozers on an unfinished building), **heal** (medics on wounded infantry) |
| Right-click with a factory selected | Set the rally point for new units |
| Middle mouse button held | Grab and pan the map |
| Mouse at the screen border | Edge scrolling (can be turned off in Settings); the cursor turns into an arrow pointing the scroll direction |
| Minimap left-click / drag | Move the camera |
| Minimap right-click | Send the selected units there |

### Sidebar (navigation panel)

From top to bottom: **minimap**, **oil counter**, **energy bar**, and the
**context panel** for the current selection. The panel grows with the window
height (260 px at 720p up to 340 px at 1080p).

The energy bar shows the produced capacity as a bright fill; the part your
buildings use is dimmed, so a mostly bright bar means plenty of spare power.
The numbers read "used / produced". Demand above the supply shows as a
hatched red overflow.

The context panel shows:

* **Bulldozer selected**: the construction menu. Click a building, move the
  ghost (green = OK, red = blocked) and left-click to place it. Right-click or
  Esc cancels. The nearest selected bulldozer drives there and builds it.
  The oil rig ghost snaps to the nearest free spot of the oil field under
  the mouse.
* **Barracks, vehicle factory, heliport or main building selected**: its
  production menu. Left-click queues one unit, Shift + click queues five, and
  right-click cancels the last queued unit of that type with a full refund.
  Up to 5 units per queue.
* **Several units selected**: one button per unit type with counts. Click
  one to keep only that type; right-click removes that type from the
  selection.
* Locked buttons show why in their tooltip (e.g. "Requires Barracks").
  Costs you cannot afford are shown in red.

### Keyboard

| Key | Effect |
|---|---|
| Arrow keys, W A S D | Scroll the map (**S** scrolls only when none of your units are selected) |
| S | Stop the selected units |
| H or Space | Jump to your main building |
| Ctrl + 1..9 | Store the selection as a control group |
| 1..9 | Recall a control group (press twice to centre the camera on it) |
| Shift + 1..9 | Add a control group to the selected units (a building group, or a selected building or enemy, is replaced instead: buildings are always selected on their own) |
| Z X C V B N M | Sidebar buttons by position (build or train) |
| Esc | Cancel building placement or a selection box, otherwise open the pause menu |
| P, Pause, F10 | Pause menu |
| F5 / F9 | Quick-save / quick-load (F9 also works on the victory/defeat screen) |

## Gameplay

1. **Start**: you have a main building, one bulldozer and 2,500 oil. The enemy
   starts in the opposite corner.
2. **Economy**: build a **power plant**, then an **oil rig** on one of the
   black oil pools near your base. A rig only fits where all 4 of its tiles
   are oil, and only one rig fits per field. Then build a **refinery**, which
   comes with a free harvester. The harvester shuttles oil from the rig to
   the refinery automatically.
3. **Army**: **barracks** train infantry and unlock the **vehicle factory** and
   the **heliport**. Defend your base with **light towers**.
4. **Win**: destroy every enemy building and armed unit (a side left with only
   bulldozers, harvesters or medics can never fight back and is defeated). If
   the last forces of both sides die at the same moment, the game ends in a draw.

The buttons are always available while you have a bulldozer and your main
building: power plant, refinery, oil rig, barracks and light tower. The
vehicle factory and heliport unlock once a barracks is complete.

Buildings can only be placed on explored land that your bulldozer can drive
to (the area around your start and its oil fields are known from the
beginning). Without the main building, bulldozers stop working, even on
sites that were started earlier. When a barracks, factory or heliport is
destroyed, the oil for its unfinished queue is refunded.

### Tips

* Keep an eye on the energy bar. Each building draws power, and on **low
  power** production is halved and light towers stop firing.
* A rig pumps 20 oil/s into its storage (max 1500). One harvester per rig
  keeps up with that on short routes. Build extra harvesters at the main
  building or the vehicle factory for distant fields.
* Each oil field holds 30,000 oil, so a rig runs dry after about 25 minutes.
  Expand to the fields in the middle of the map, and guard those rigs: the
  AI likes to raid them, and it sends an escort to claim them itself once
  its own fields run low.
* Rocket soldiers and AA jeeps are your answer to helicopters. Mobile
  ground-only units (MG buggy, cannon truck, heavy) cannot shoot at aircraft.
  Your main building's machine cannon and light towers can.
* Cannons are poor against infantry, and machine guns are poor against armour.
  See the damage table below and mix your army.
* Medics heal nearby wounded infantry on their own. Right-click a wounded
  soldier with medics selected to send them there.
* A bulldozer that was pulled away from a construction site can finish it
  later: select it and right-click the site.
* Helicopters have the longest sight in the game (12 tiles). Use them to
  scout the fog.
* Units gain veterancy (+12% damage per level) at 3, 7 and 12 kills.

## Factions, units and buildings

All numbers below come straight from `wasteland/data.py`. Raider units have
85% hit points, 112% speed, 90% cost and 92% weapon damage compared with the
Coalition; Raider buildings have 90% hit points and cost. Harvesters,
refineries and oil rigs cost the same for both factions. Ranges are in tiles
(1 tile = 32 px).

### Units

| Role | Iron Coalition | Rust Raiders | Built at | Cost (C / R) | HP (C / R) | Armour | Speed px/s (C / R) | Weapon |
|---|---|---|---|---|---|---|---|---|
| bulldozer | Dozer | Scrap Dozer | main building | 1000 / 900 | 600 / 510 | medium | 55 / 62 | Constructs buildings |
| harvester | Oil Harvester | Guzzler | main building, vehicle factory | 1000 / 1000 | 900 / 765 | heavy | 60 / 67 | Carries 500 oil |
| soldier | Trooper | Raider | barracks | 100 / 90 | 60 / 51 | infantry | 36 / 40 | Assault Rifle (8 dmg, 4.5 tiles, ground) |
| rocket soldier | Rocket Trooper | Tube Gunner | barracks | 250 / 220 | 50 / 42 | infantry | 32 / 36 | Rocket Launcher (45 dmg, 6 tiles, ground+air) |
| medic | Field Medic | Patcher | barracks | 150 / 140 | 45 / 38 | infantry | 38 / 43 | Heals 10 hp/s within 2.5 tiles |
| buggy | Scout Buggy | Dune Buggy | vehicle factory | 400 / 360 | 180 / 153 | light | 120 / 134 | Machine Gun (9 dmg, 5 tiles, ground) |
| cannon truck | Cannon Truck | Boomstick Truck | vehicle factory | 700 / 630 | 420 / 357 | medium | 70 / 78 | Field Cannon (55 dmg, 6 tiles, ground) |
| aa jeep | Skyguard Jeep | Flak Jeep | vehicle factory | 600 / 540 | 260 / 221 | light | 95 / 106 | AA Cannon (18 dmg, 7 tiles, ground+air) |
| heavy | Bastion Tank | Scrap Crawler | vehicle factory (needs power plant) | 1200 / 1080 | 800 / 680 | heavy | 50 / 56 | C: Heavy Cannon (100 dmg, 6.5 tiles, ground)<br>R: Twin Rocket Pods (2 x 34 dmg, 6.5 tiles, ground) |
| light heli | Hawk Helicopter | Vulture Copter | heliport | 900 / 810 | 220 / 187 | air | 170 / 190 | Chin Gun (9 dmg, 5 tiles, ground) |

### Buildings

| Role | Iron Coalition | Rust Raiders | Size | Cost (C / R) | HP (C / R) | Power | Requires | Produces / function |
|---|---|---|---|---|---|---|---|---|
| main building | Command Center | Stronghold | 3x3 | 0 / 0 | 3000 / 2700 | +40 | start building | Dozer, Oil Harvester; Machine Cannon (22 dmg, 8 tiles, ground+air) |
| power plant | Power Plant | Scrap Generator | 2x2 | 300 / 270 | 700 / 630 | +100 | - | Generates energy for the base. |
| refinery | Refinery | Crude Refinery | 3x2 | 1000 / 1000 | 1100 / 990 | -30 | - | comes with a free harvester |
| oil rig | Oil Rig | Oil Derrick | 2x2 | 500 / 500 | 600 / 540 | -10 | - | pumps 20 oil/s, stores 1500, must sit on an oil field |
| barracks | Barracks | Raider Camp | 2x2 | 400 / 360 | 800 / 720 | -20 | - | Trooper, Rocket Trooper, Field Medic |
| light tower | Light Tower | Lamp Tower | 1x1 | 350 / 320 | 500 / 450 | -15 | - | Tower Autocannon (12 dmg, 7 tiles, ground+air); needs power to fire |
| vehicle factory | Vehicle Factory | Chop Shop | 3x3 | 1200 / 1080 | 1400 / 1260 | -40 | barracks | Scout Buggy, Cannon Truck, Skyguard Jeep, Bastion Tank, Oil Harvester |
| heliport | Heliport | Rotor Pad | 2x2 | 1000 / 900 | 900 / 810 | -30 | barracks | Hawk Helicopter |

### Damage table (warhead vs armour multiplier)

| Warhead | infantry | light | medium | heavy | building | air |
|---|---|---|---|---|---|---|
| mg | 1 | 0.6 | 0.3 | 0.15 | 0.1 | 0.6 |
| autocannon | 0.8 | 0.9 | 0.6 | 0.35 | 0.3 | 1 |
| cannon | 0.4 | 0.9 | 1 | 0.9 | 0.9 | 0 |
| rocket | 0.3 | 1 | 1 | 1 | 0.7 | 1 |
| flak | 0.5 | 0.6 | 0.4 | 0.2 | 0.2 | 1.5 |


The AI gets an oil income multiplier of 0.75 on easy, 1.0 on normal and 1.3 on
hard. Otherwise it plays by the same rules and only sees what its units see
(it does know the map layout, so it may build on land it has not explored).

## Project structure

```
main.py                   entry point (python main.py)
requirements.txt
docs/ARCHITECTURE.md      the module contract (APIs between the modules)
wasteland/
  settings.py             constants (tile size, sidebar, projection, light) + UserSettings
  data.py                 factions, weapons, units, buildings, economy tuning
  mapgen.py               procedural map generation (GameMap, OilField, Ruin)
  terrain.py              TerrainRenderer: chunk-cached ground, ruins, fog, minimap
  pathfinding.py          A* on the tile grid with connected regions and path smoothing
  entities.py             Entity / Unit / Building / Projectile behaviour
  world.py                World + Player: rules, commands, events, fog, save data
  render3d.py             small software 3D renderer (flat shading, shadows)
  models.py               3D models of every unit and building for both factions
  sprites.py              SpriteBank: cached pre-rendered rotations, shadows, icons
  effects.py              explosions, muzzle flashes, tracers, smoke, wrecks, decals
  view.py                 WorldRenderer: draws the battlefield and its overlays
  ai.py                   AIController: the computer opponent
  app.py                  App: window, scene stack, main loop, loading, game scene
  camera.py               Camera: scrolling, edge scroll, middle-mouse pan
  hud.py                  Sidebar: minimap, oil, energy, build/production panel
  input.py                selection, commands, placement mode, cursors
  menus.py                title, new game, pause, save/load, settings, game over
  saveload.py             gzip JSON save games with a version number
  sound.py                synthesised sound effects
  ui_widgets.py           theme, fonts, buttons, sliders, dropdowns, Scene base class
tests/                    pytest suite (one or more files per module)
```

The simulation runs at a fixed 30 ticks per second and is deterministic for a
given seed. Rendering runs at up to 60 FPS and never changes the world.
Sprites are pre-rendered during the loading screen (about 1.5 s) and the
terrain is pre-rendered into 512 px chunks, so a frame is mostly blits.
A mid-game frame with about 150 entities at 1280x720 takes about 6 ms for
simulation and rendering together.

## Running the tests

```bash
pip install pytest
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -m pytest -q
```

`tests/conftest.py` sets the dummy video and audio drivers and points
`WASTELAND_HOME` at `tests/.wasteland_home`, so the tests never touch your
real settings or save games. The full suite takes about a minute. To also run
the slow AI-vs-AI match matrix, set `WASTELAND_SLOW_TESTS=1`.

## License

GNU Affero General Public License v3.0, see [LICENSE](LICENSE).
