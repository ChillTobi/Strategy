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

* **Two asymmetric factions** with their own unit and building models and
  names: the disciplined, well-armoured **Iron Coalition** with snipers and a
  **cruise missile launcher**, and the cheap, fast **Rust Raiders** riding
  welded scrap, with **flamethrowers**, **barrel-throwing catapult trucks**
  and the **Napalm** upgrade (see [Faction differences](#faction-differences)).
* **Procedural post-apocalyptic maps**: desert and dunes, rocky ground,
  lakes, impassable mountain ridges, and destroyed cities with cracked roads,
  rubble and burnt-out ruins. Each map comes from a seed, in five sizes
  (small 64, medium 96, large 128, huge 160 and giant 196 tiles).
* **Map types** (New Game screen): **Open land** (very few mountains, less
  water, wide open desert), **Mountain** (about a quarter of the map is
  mountain ridges, crossed by carved passes; every valley stays reachable),
  **Mixed** (the classic map) and four themes: **Canyon** (rock walls and
  narrow passes), **Crater** (a ring of rock round the middle, usually with
  rich oil inside), **Ruined city** (a big dead city in the middle) and
  **Dry riverbed** (a broad bed of cracked clay winds across the map).
* **Fair maps**: the game builds several versions of every new map, compares
  how far each player drives to oil, how much room there is to build and how
  many ways lead to the neighbours, and keeps the fairest one. Except on
  Islands, neighbouring bases are normally joined by at least two separate
  ways, such as a short narrow pass and a longer open flank.
* **Slow ground**: dunes, dead forests and wreck fields slow ground units by
  20 to 30%. They never block the way and can be built on.
* **Water** (New Game screen): **Normal** (lakes as usual, a few bridges),
  **High** (rivers and bridges cut the map; the river layout changes with
  the seed - a ring round a central island, rivers across the map, a big
  central lake or diagonal bands), **Lakes** (great lakes or inland seas
  too wide to shoot across and never bridged, plus narrow rivers with
  bridges; all the water is one body for ships: the lakes are joined by
  water channels, small ponds dry up, every bridge is high so ships pass
  under, and where a channel would cut the land a bridge crosses it; a
  short shallow ford - land for ground units, water for ships - is the
  last resort; the layout need not be symmetric) and **Islands** (everybody on an own island; ground units cross
  only in transport helicopters or in Landing Craft from a Main Dock - the
  computer players do both: they airlift their first waves, build a Main Dock
  and sail the later ones over, and they add warships: Corvettes for the
  Coalition, U-Boats for the Raiders, which guard the dock, escort the
  crossings and raid the enemy's ships, dock and shore; a Coalition computer
  player switches a Corvette to Auxiliary and puts a Longbow on it when enemy
  aircraft show up over its waters, or a Bastion for shore raids, and back to
  Mining once that is over - easy ones only late and with one corvette). On the other
  layouts a computer player builds a Main Dock and warships only when the water
  is worth it: enemy ships showed up on the water next to its base, or that
  water also comes near an enemy start. Bridges can be blown up and rebuilt by
  bulldozers. Some bridges are high (a tall steel arch on pillars: ships
  will pass under them), others low (a flat deck just above the water: it
  blocks ships until it is blown up). The preview names the layout the seed
  picked.
* **Offshore oil** (High water, Lakes and Islands): some oil fields lie out
  in open water, shown as a dark slick with a rusty buoy. A **Sea Oil Rig**
  (built by a Support Ship in Constructor mode from a Main Dock) pumps them; land rigs and harvesters
  cannot use them. Computer players go for them too once their first land
  rigs pump (or their land oil runs short; easy ones only late): they build a
  Main Dock (the same one their boats and warships use) and a refinery partly
  in the water, train a Support Ship at the dock, switch it to Constructor
  mode there, build the Sea Oil Rig, switch back to Tanker and haul its oil
  home, replacing lost support ships and rigs.
* **Start positions**: two players start in opposite corners and four in the
  four corners; three, five or six players start evenly spaced on a ring
  around the map centre. The mid-map oil fields and oil barrels are laid out
  in matching groups (mirrored for two players, otherwise rotated), so every
  start gets the same share.
* **Oil economy**: plant oil rigs on oil fields, and harvesters carry the
  crude to your refinery. Harvesters can also scoop **shallow** fields
  directly without a rig (half the load rate, only the first 30% of a
  field's capacity); **deep** fields always need a rig. Fields run dry over
  time. **Oil barrels** lie scattered over the map (200-1000 oil each, in
  mirrored pairs so both sides get the same): a **harvester**
  (up to 500 oil) or a **tanker** (a bulldozer in tanker mode, G; up to 100 oil, it can also load at your oil rigs)
  drives over one (or right-click it) and loads it; the oil counts once it is
  unloaded at a refinery (what does not fit stays in the barrel).
  Barrels are fragile: shells, bullets, fire and burning wrecks set them
  off, and a big one blows up nearby units and buildings, and its
  neighbours too.
* **Energy**: power plants supply energy. **On low power** the cannon and flak
  towers stop firing, repair stations and airfields stop repairing, vehicles,
  aircraft and ships take three times as long to build, ammunition and fuel
  take three times as long to resupply, the Com Station's recon and minimap
  are off, and a **deep oil field below half** of its reserve cannot be pumped.
  Barracks are not affected. The main building,
  the barracks and light towers need no energy. Every other energy consumer
  can be **switched off** (DISABLE) to save power.
* **Weather: sandstorms** (New Game option *Weather: Sandstorms*): after
  7-11 minutes, then every 11-17 minutes, a heavy sandstorm sweeps over the
  map for two minutes. It
  jams every radar, blinds recon, halves the sight and the weapon range
  of all units and buildings, makes cruise missile strikes and artillery marks imprecise and
  grounds all aircraft - only the Raiders' Sand Mutant does not care (see
  [Sandstorms](#sandstorms)).
* **Construction with bulldozers**: you start with a main building, one
  bulldozer and one fast scout (the Iron Coalition a **Patrol Jeep**, the
  Rust Raiders a **Dune Buggy**). The main building is required for all
  construction and defends itself with a machine cannon that hits ground and
  air. Bulldozers can build **more main buildings** (4000 oil, 45 s) - also
  to replace a lost one; losing one of several is no defeat. Bulldozers also **repair** damaged buildings for a little oil (a full
  repair costs 35% of the building's price), build **concrete walls** in a
  dragged line and **ram** enemy buildings with their blade.
* **Infantry** (soldier, rocket soldier, medic, **engineer**, plus the
  Coalition's **sniper** or the Raiders' **flamethrower**), **vehicles** (the
  Coalition's **Patrol Jeep** or the Raiders' MG **Dune Buggy**, the
  Coalition's medium-armoured **artillery**, faction heavy, rocket truck,
  and the Raiders' **catapult truck** and **Flak Jeep**), a fast **recon helicopter**
  (Hawk: auto cannon, 40 rounds; Vulture: machine gun, 48 rounds; both against ground and air. The Hawk also carries 4
  heat-seeking air-to-air missiles), the Coalition's **heavy helicopter** and the
  Raiders' **Fire Bomber** and **Gunship**.
* **Stances** (STANCE button, `,` key; armed fighters only, not builders, harvesters or
  medics): the button cycles **normal** -> **offense** -> **defense**. *Offense* units
  spot and chase enemies much further (they leave their post up to 16 tiles, search
  10 tiles beyond their weapon range) and also answer calls for help from further away.
  *Defense* units hold the spot where they stood when you set it (the last position or
  the buildings they guard): they shoot what comes into range but hardly move
  (1 tile) and ignore calls for help. *Normal* is the old behaviour.
* **Patrol Jeep** (Iron Coalition): a light jeep with a roof machine gun that
  carries **two soldiers** of any infantry type. With **two medics** on board
  and **Advanced Medic Training** researched it becomes a **MedVehicle**
  (white panels, red crosses, flashing light bar) that heals **up to 5**
  wounded soldiers within 3 tiles at once - while it stands or drives.
* **ATTACK command** (A) for every armed unit and tower: a **force attack** -
  click anything (an enemy, a neutral object, even your own unit or
  building) or a plain ground point, and the units move into range and keep
  firing at it until it is destroyed or you stop them.
* **Sell** any building but the main building for 80% of its price, and
  vehicles / helicopters parked on the repair pad for 80% of what you paid
  for them (a refinery's free harvester is worth nothing; a transport with
  passengers must unload them first).
* **Science center** with one-time upgrades: 150mm Cannon (Coalition only), Drill Improvement
  (deep oil fields pump 60% more), Recon Drop (Hawks drop a scanner box),
  Trophy System (Coalition only: fortified tanks and artillery, and the
  Corvette, Support Ship and Landing Craft, shoot down rockets),
  Napalm and Scrap Plating (Raiders only: hotter, longer fires; armoured
  bulldozers) and, bought in the barracks, Advanced Medic Training.
* **Fire** (Raiders): the flamethrower burns infantry and buildings and sets
  oil rigs ablaze (a burning rig stops pumping and burns down for 8 s); the
  catapult truck lobs burning oil barrels that leave a burning field. Fire
  hurts everyone on the ground, own units too, and slows heavy armour; all
  ground units path around burning areas.
* **Cruise missile** (Coalition): buy a missile for 3500 oil, it loads for 5
  minutes, then strike any spot you can currently see. It cannot be shot
  down and destroys a power plant, heliport or repair station in one hit;
  the main building survives. The enemy is warned at the launch. Fired at a
  unit a sniper **designates**, it becomes a **homing** missile.
* **Sniper** (Coalition): hidden while standing still, one-shots infantry
  from 13.5 tiles and sets an **artillery mark** that stays until it is
  replaced or cleared. It can also **DESIGNATE** a single enemy vehicle,
  ship or aircraft, no infantry (up to ~16 tiles, 1.2x its range) for the cruise missile: a red
  laser dot marks the target (its owner sees it too), the sniper follows it
  when it gets out of range, and a missile launched at it tracks it. A
  sniper either marks or designates: a new mark ends its designation and a
  designation removes its mark. A **right-click on DESIGNATE** switches
  **AUTO DESIGNATE** (also for a fortified Recon Outpost): an idle designator
  picks the most valuable enemy in reach by itself and never chases it. The
  **FIRE ON SIGHT** button (V) is on by
  default; switched off, the sniper never opens fire by itself and stays hidden
  until you order an attack (an ordered attack on a building does about 8
  damage a shot - weak, but it works). **Engineer**: repairs vehicles in the field
  and sabotages enemy buildings. Medics and engineers carry a sidearm.
* **Cannons fire unguided shells** (artillery, heavy tanks, cannon towers):
  a shell flies to where the target was when it fired, so a unit that
  drives away is missed and only the blast can still reach it. The
  artillery's shells explode with a small blast (~0.8 tiles).
* **Artillery** (Coalition only; needs a factory and a com station) and the
  Coalition's Bastion Tank has **one infantry seat** (right-click it with infantry; UNLOAD / `U` lets the rider out): a rider shoots out of the tank with its own weapon, an engineer repairs the tank, a medic gives no benefit. It can **fortify** (the Raiders' Scrap Crawler cannot): half damage from machine guns, 1.5x range for
  the heavy tank and **2.1x** (12.6 tiles) for the artillery. Fortified
  artillery has a 4-tile dead zone around it and, on **FIRE AT MARK**,
  bombards a sniper mark from up to **4.5 times** its range (27 tiles): it
  must stand between the two range rings drawn around the mark. The shells
  scatter over the whole mark (25% tighter than on a plain spot), so several
  artillery units cover the area. **STOP FIRING** (W) makes artillery and
  heavy tanks hold their fire (a barrage pauses) until you press it again.
* **Muzzle flash**: whoever is hit from 7 tiles or more by a shooter they
  cannot see gets a 3-second glimpse of it (a pulsing red ring marks the
  spot) - hunt down snipers and artillery that shell you from afar. The AI
  does the same with a few fast units.
* **Crushing**: bulldozers, harvesters, heavy and light tanks, artillery and rocket
  trucks run over enemy infantry, with a smash and a splash of blood. Soldiers
  killed by flames stagger on burning, burnt vehicles keep burning longer. The **Bastion Tank** also **rams light vehicles**
  (buggies, flak jeeps, Barrel Slingers, Patrol Jeeps): drive into one, 130 damage
  every 0.8 s while it pushes.
* **Smoke** (N, Bastion Tank): a cloud of 3 tiles around the tank for 10 s. 40% of the
  enemy shots into it or out of it miss, and enemy ground units inside see only half
  as far; your own side is not affected. Reloads in 45 s.
* A harvester destroyed with oil on board
  **explodes** in a fireball that hurts everything around it - a loaded
  harvester right beside it goes up as well.
* **Rocket truck**: fires guided rockets at ground and air targets on its own,
  and on command a **salvo** of 8 heavy rockets onto a ground area (long
  reload).
* **Heavy helicopter** (Coalition) with two modes: as a **transport** it carries one of
  your vehicles **or up to 10 infantry** - it lands to load and to unload; infantry can
  also jump out in a fly-by (**PARADROP**, P), a vehicle always needs a landing;
  as a **bomber** it drops 6 bombs in a line along its flight path and then
  flies home to reload at a heliport. The mode is switched only while it is
  landed on a heliport (bombs still on board simply stay on the pad). On
  **Islands** maps it is the only way across and comes out in transport
  mode; Alt + right-click the ground with loaded transports selected
  (**UNLOAD AT**) to fly there and set the cargo down.
* **Heliports** (Coalition only, 500 oil) have one landing slot; helicopters sent to a taken one use any
  free heliport nearby (within 24 tiles) and only queue up when there is none. They land, rearm,
  reload or switch mode one after another (LAND, L).
* **Airfield and Gunship (Rust Raiders)**: the Scrap Airfield (3000 oil) has a
  runway and five parking spots. It builds helicopters and the **Gunship** (4000
  oil), and repairs a damaged Gunship on its apron: order it
  somewhere and it circles that point, shooting every ground unit and ship in reach
  (never aircraft), for up to 144 s of fuel; then it lands and refuels for 800 oil.
  Medium armour; the **Flare Launcher** upgrade (airfield) gives it 2 flares against
  rockets and the Fire Bomber 1. Helicopters can land on the apron to
  reload too (up to 5) and are repaired there for oil, but each takes a parking spot the
  planes need: a Gunship takes three, a Fire Bomber one. With every spot spoken for (also
  by planes in the air) no more planes can be ordered.
* **Planes: RELOAD, RETURN HOME, LAND**: **RELOAD** (R) flies home, refuels, reloads and
  comes back to the battle zone; **RETURN HOME** (Home key, also for helicopters) stays at
  the base. An order too far for the way back is refused; when only the fuel on board is
  short the plane refuels first. **LAND** (L) sets a plane down in the open on a free, flat
  strip 4 tiles long; it also does so by itself instead of crashing when it cannot reach its
  runway. There a loaded harvester (or bulldozer in tanker mode) right-clicked on it fills
  its tanks; ammunition and repairs are only available at the airfield.
  The Raiders have no heliport: their Vulture Copter comes from the airfield.
* **Fire Bomber (Rust Raiders)**: a twin-engine bomber from the airfield (2000 oil, 5 min
  of fuel, 30 % faster than the Gunship). It attacks along a **line**: **GUN RUN** (V)
  empties two machine cannons that go through armour, **BARRELS** (B) drops 8 fire
  barrels. Hold the left button to set the middle of the line, move the mouse to turn
  it, let go to order. One load of each; refuelling and reloading costs 200 oil. Both
  do little to buildings; the Napalm upgrade strengthens the fire.
* **Com station**: your minimap only works while you own a powered com
  station (otherwise it shows "NO SIGNAL"). It unlocks the flak tower, the
  rocket truck and the artillery, and its **RECON** reveals any spot of the map for 10 seconds
  (2 minute reload).
* **Defences**: light tower (ground only), **cannon tower** (heavy cannon,
  ground only; a Support Ship in Constructor mode also builds it in the water
  for 300 more) and **flak tower** (air only); **concrete wall** on land and
  **Concrete Sea Wall** in the water (built by the Support Ship's crane). **Repair station**: damaged
  vehicles and helicopters are repaired on its pad for a little oil.
* **Map resources** (New Game screen: Low / Mid / High): how much oil the
  map holds. Mid gives 30000 oil per field and twice that in a **rich
  field**; most maps have some of those near the middle, the same share for
  every player. Low gives every field 60% of that and one group of fields
  fewer (small maps, and medium ones with 3 or 4 players, usually lose their
  rich fields, crater maps their third fields instead); High gives 160%
  and one group more. Bigger maps have more fields. Every player
  keeps their two start fields; the terrain stays the same. The choice is
  saved with the game and remembered for the next one.
* **Fog of war**: explored-but-unseen areas are darkened, and enemy
  structures are remembered where you last saw them.
* **Free-for-all for up to 6 players**: you against 1 to 5 computer players
  (a small map is a duel, a medium map holds 4, large, huge and giant maps
  6). Every side fights every other one; each AI has its own faction and
  difficulty, and every player has its own colour (unit trim, minimap, map
  preview, results), so two Raider armies can be told apart. When an AI is
  wiped out you get a message; if you lose your base while two or more AIs
  are still fighting, the game ends in defeat for you. The results screen
  lists everyone's statistics.
* **Computer opponents** on three difficulty levels. Each builds a base,
  expands to more oil fields, counters your unit mix, defends, and launches
  attack waves. It also builds com stations, cannon and flak towers and a
  repair station, sends damaged vehicles to repair, fires rocket salvos at
  clustered targets, flies bomb runs against valuable buildings and ferries
  vehicles to the front with its heavy helicopters. It researches upgrades,
  trains snipers and engineers, fortifies its artillery between the rings of
  its snipers' marks and bombards them, repairs its buildings, demolishes
  undefended enemy walls with bulldozers and uses recon. The Raiders' AI burns enemy rigs and bases with
  flamethrowers and catapult trucks, the Coalition's AI fires cruise missiles
  at valuable buildings it can see - or, homing, at a valuable unit its
  sniper designates. How it attacks depends on the level: easy attacks
  straight down the obvious path. Normal steers its waves out of the range
  of towers it has seen and sometimes swings to a flank. Hard goes around
  known defences (even out of upgraded tower range) and recently seen armies, comes in from the side or the rear, slips past
  side fights, regroups before the push, and attacks from a different side
  after a failed attack. Each AI plays its own faction: the Coalition's AI
  mixes a few IFVs into its army (one per 12 combat units, 14 on normal),
  meets flamethrowers with armour rather than jeeps, and (on hard) only
  builds its missile launcher from 11 minutes and saves for its first
  missile at once. On normal and hard it also buys the Tank Destroyer Kit and
  sends half or more of its Hawks against vehicles with tank rockets; the
  Raiders' AI leans on its Scrap Crawlers in place of the artillery it lacks.
  On normal and hard an AI that banks oil at its army limit trains up to half
  again as many units (easy never does), and a rich normal or hard AI adds its
  second factory from 10 minutes. With oil to spare, hard also trains better
  units instead of more cheap ones and buys the last upgrades. Normal and hard
  finish a beaten opponent: they press on instead of pausing and search the map
  for the last buildings and units. With three or more players they go for one
  opponent after the other and prefer one who is already beaten. They claim
  the next oil field before the old one is dry - hard, with an army, even on
  the enemy's side. The Raiders' Fire Bombers only fly at targets they can
  reach and hurt. Both factions' AIs build fewer helicopters
  against an army full of anti-air, and an AI that has lost all its oil rigs
  sells a spare harvester (or a building) to rebuild one. The Coalition's
  normal and hard AI keeps a Mortar Team or two fortified at fire posts
  (hard: also 7-9 tiles from the target of a stopped attack wave) with a
  medic or soldier as rider, may crew a Mortar Jeep, and researches Special
  Force Training.
* **Effects**: muzzle flashes, tracers, rocket smoke trails, shells, flak
  bursts, explosions with debris and shockwaves, burning wrecks, scorch marks
  and helicopter crashes.
* **Sound and music** synthesised in code: punchy weapon, vehicle, aircraft
  and soldier sounds plus an original dark-ambient / industrial soundtrack
  that follows the battle, and spoken radio replies (see [Audio](#audio)).
* **Menus**: new game, save and load (10 slots plus a quicksave), settings,
  and exit, both from the main menu and from the in-game pause menu, plus a
  victory/defeat screen with statistics (load or start a new game from there).
* **New Game screen** with a live **map preview**: pick the number of players
  and, per slot, the faction (Iron Coalition, Rust Raiders or Random) and each
  AI's difficulty; then the map size, map type, resources, weather, fog of war
  and seed. The preview on the right shows the map as it will be generated,
  with every start numbered in the player's colour (see
  [New Game screen](#new-game-screen)). The last setup is remembered.

## Installation

Python 3.10 or newer is required. The installer creates a virtual environment
in `.venv` inside the game folder and installs the only dependency,
`pygame-ce`, into it, so nothing is installed system-wide.

**Windows:** double-click `install.bat`, then start the game with `start.bat`.

**Linux:**

```bash
./install.sh      # standard installation into .venv
./start.sh        # start the game
```

`start.bat` / `start.sh` run the standard installation automatically if the game
is not installed yet, and pass extra arguments to the game (for example
`./start.sh --quickstart raiders`).

The install scripts only find a suitable Python and run `install.py`, which
takes these options (pass them to `install.bat` / `install.sh` or run
`python install.py` directly):

| Option | Meaning |
|---|---|
| *(none)* | Standard installation: create `.venv` and install the dependencies |
| `--exe` | Also build a standalone executable with PyInstaller: `dist\WastelandCommand.exe` on Windows (no Python needed to run it), a native binary on Linux |
| `--onedir` | With `--exe`: build a folder instead of a single file (starts faster) |
| `--recreate` | Delete and rebuild the virtual environment |
| `--venv DIR` | Use another folder for the virtual environment |
| `--no-venv` | Install into the running Python instead of a virtual environment |
| `--run` | Start the game when the installation is done |

Notes:
* `start.bat` / `start.sh` use the default `.venv`. After `--venv DIR` or
  `--no-venv`, start the game with the command the installer prints at the end.
* `install.bat` waits for a key press at the end only when it was
  double-clicked or the installation failed (set `WASTELAND_NO_PAUSE=1` to
  never wait).
* The `.exe` has no console window: its messages and error reports go to
  `wasteland.log` in the settings folder (`%USERPROFILE%\.wasteland_command`).
* An executable can not be built in a folder whose path contains parentheses
  (e.g. `Strategy-main (1)`) on Linux; rename the folder first.
* On Debian/Ubuntu the virtual environment needs the `python3-venv` package
  (`sudo apt install python3-venv`).
* The virtual environment stores absolute paths: after moving the game folder,
  run the installer with `--recreate`.
* Settings and save games live in your home folder (`~/.wasteland_command`),
  so reinstalling or using the `.exe` keeps them.

Manual installation without the scripts: `pip install -r requirements.txt`
(plain `pygame` 2.x also works instead of `pygame-ce`).

## Running

```bash
./start.sh                               # main menu (Windows: start.bat)
./start.sh --quickstart coalition        # jump straight into a game
./start.sh --quickstart coalition --map my_map.json     # on a map made with the editor
./start.sh --quickstart raiders --difficulty hard --map-size large --seed 1234
./start.sh --quickstart coalition --players 4 --map-size large --map-type mountain
./start.sh --help                        # all options
```

Without the start scripts, run `main.py` with the Python of the virtual
environment: `.venv/bin/python main.py` (Windows: `.venv\Scripts\python main.py`).

| Option | Meaning |
|---|---|
| `--windowed` / `--fullscreen` | override the window mode from the settings |
| `--quickstart FACTION` | skip the menus and start as `coalition` or `raiders` |
| `--seed N` | map seed for `--quickstart` (default: random) |
| `--difficulty {easy,normal,hard}` | AI difficulty for `--quickstart` |
| `--map-size {small,medium,large,huge,giant}` | map size for `--quickstart` |
| `--resources {low,mid,high}` | oil on the map for `--quickstart` |
| `--players N` | free-for-all for `--quickstart`: you and N-1 AIs of random factions at `--difficulty` (2-6, limited by the map size) |
| `--map-type {open,mountain,mixed,canyon,crater,city,riverbed}` | map type for `--quickstart` |
| `--weather {clear,sandstorm}` | weather for `--quickstart` |
| `--water {normal,high,lakes,islands}` | water level for `--quickstart` |
| `--no-sound` | disable audio (effects and music) |

Settings and save games are stored in `~/.wasteland_command`. Set the
`WASTELAND_HOME` environment variable to use a different folder.

## Controls

### New Game screen

* **Players** (2-6, limited by the map size: Small 2, Medium 4, Large, Huge
  and Giant 6; a smaller map size lowers the count): one row per player with
  its colour and number (the same numbered marker as on the map preview), the
  name (*You*, *AI 2* ...), the faction drop-down (Iron Coalition / Rust
  Raiders / Random - a random slot shows a "?" on its marker; its faction is
  drawn from the seed, so every marker already has the colour that player
  gets in the game, only with an empty seed a random slot's marker is grey)
  and for the computer players the difficulty
  (Easy / Normal / Hard). Until you pick AI 2's faction yourself it takes the
  faction opposite to yours (the classic duel).
  With 3 or more players an AI can also be set to **None**: the map stays the
  same, but that start and its oil fields are free. At least one AI remains.
* **Map size** (Small 64 ... Giant 196 tiles), **Map type** (Open land /
  Mountain / Mixed / Canyon / Crater / Ruined city / Dry riverbed, and your
  own maps from the [editor](#maps)) and
  **Water** (Normal / High / Lakes / Islands), both drop-down lists, **Resources** (Low / Mid / High), **Weather** (Clear /
  Sandstorms - hover it for a summary of the storm effects), **Fog of war**
  and the **Seed** (type a number or press RANDOMISE; an empty seed means a
  random map that cannot be previewed).
* **Map preview**: generated in the background a quarter of a second after
  the last change of seed, size, player count, resources, map type or water
  ("Generating..." meanwhile; comparing several versions of the map takes
  from under a second to a few seconds on big maps with many players); faction changes only recolour the start
  markers. The caption names size, type and player count, a second line the
  water layout (for example "High water: rivers across the map"); the box below
  describes your faction and what only it has.
* **Left / Right** arrows cycle your faction, **Enter** starts the game,
  **Esc** closes an open drop-down list or goes back. With a list open, **Up / Down**
  and **Enter** pick an entry. The setup (players,
  factions, difficulties and map options) is remembered for the next game.

### Mouse

| Action | Effect |
|---|---|
| Left-click | Select a unit or a building. Buildings and enemies are always selected on their own; enemies can be inspected but not commanded. |
| Left-drag | Box-select your own units (never buildings). The box stays anchored on the map, so you can edge-scroll while dragging to select a large group |
| Shift + left-click / drag | Add units to the selection, or remove them |
| Double-click a unit | Select all your units of that type on screen |
| Right-click | Context command for the selected units: **move**, **attack** an enemy, **harvest** (harvesters on an oil rig, or directly on a shallow oil field - slow),  **unload** (loaded harvesters on a refinery), **resume construction** (bulldozers on an unfinished building), **repair building** (bulldozers on a damaged own building), **heal** (medics on wounded infantry), **field repair** (engineers on a damaged own vehicle), **sabotage** (engineers on an enemy building), **repair** (damaged vehicles / helicopters on your repair station; a single undamaged vehicle parks on the pad, where it can be sold), **land** (helicopters on your heliport), **load** (a heavy helicopter in transport mode on one of your vehicles or infantry: it lands next to them and they board; a Patrol Jeep on your infantry: it stops and they walk over and get in), **board** (infantry on your heavy helicopter in transport mode or on your Patrol Jeep with free seats; engineers right-clicking a damaged own jeep repair it instead), a loaded heavy helicopter or Patrol Jeep right-clicking the ground just moves there with its cargo on board - use **UNLOAD (U)** to land / stop where it is and let the cargo out, **bomb** (a loaded heavy helicopter in bomber mode on an enemy ground target; on empty ground a bomber just moves - use ATTACK to bomb a spot), **bombard** (fortified artillery on your sniper mark), **ram** (bulldozers on an enemy building; Raiders' bulldozers with Scrap Plating also on light vehicles). The cursor shows which command a right-click gives. A right-click on the minimap is a move. |
| Ctrl + right-click | Plain move, whatever is under the cursor (also on the minimap) |
| Alt + right-click | **UNLOAD AT**: loaded transport helicopters (only those selected) fly there and set the cargo down |
| Right-click with a factory selected | Set the rally point for new units |
| Right-click with a tower selected | Attack the enemy under the cursor if it is in range |
| Middle mouse button held | Grab and pan the map |
| Mouse at the screen border | Edge scrolling (can be turned off in Settings); the cursor turns into an arrow pointing the scroll direction |
| Minimap left-click / drag | Move the camera (only with radar: a powered com station) |
| Minimap right-click | Send the selected units there (only with radar) |
| Salvo targeting | After the **SALVO** button / F: the area under the mouse is previewed with the trucks' range; left-click fires, Shift + left-click keeps aiming with the trucks that are still ready, right-click or Esc cancels |
| Missile targeting | After **LAUNCH** (N) on a cruise missile launcher: a big blast circle follows the mouse and lists what the strike would destroy or damage. It turns red with "Target must be visible" over fogged or dark (explored but unseen) ground. The first left-click locks the target (crosshair, also on the minimap), a second left-click on it (or Enter) within 5 s fires; right-click or Esc cancels |
| Catapult trucks | With catapult trucks selected, the cursor shows their minimum range rings and "TOO CLOSE" for targets inside it, and "GROUND TARGETS ONLY" over aircraft |
| Flamethrowers on an oil rig | The cursor turns into a flame (**Ignite**): a right-click sets the rig on fire |
| Hover a fire | After a moment a plate shows "Burning ground" or "Burning oil rig" and the seconds left |
| Target modes | After **ATTACK** (A), **REPAIR** (K), **SABOTAGE** (J), **MARK** (M), **DESIGNATE** (D), **DROP SCANNER** (C), **RECON** (R) or **LAUNCH** (N) the cursor changes and the area or target is previewed (range circles, red when out of reach). Left-click gives the order, Shift + left-click keeps the mode, right-click or Esc cancels. ATTACK is a **force attack**: left-click any target - an enemy, a neutral object or your own unit or building (friendly fire on purpose) - or a ground point; the units move until it is in range and fire at it until it is destroyed, the order is replaced or STOP (S). The cursor shows what happens: attack, force attack (own / neutral target, amber with a warning sign), fire at the ground, bomb run (bombers), ram (bulldozers, buildings only) or bombard (fortified artillery inside a sniper mark); a crossed-out cursor means nobody selected can attack that. Units without a weapon for the target ignore the order and a notice says so. ATTACK, MARK, DROP SCANNER, RECON and LAUNCH also take a left-click on the minimap |
| Concrete wall | Pick the wall in the construction menu, then press the left button on the first tile, drag and release: a straight line (horizontal, vertical or diagonal, up to 24 segments) is previewed with every segment green or red and the total cost; the selected bulldozers build the valid segments one after another. Shift keeps the wall tool, Ctrl + drag adds the line to the bulldozer's build queue, right-click or Esc cancels |
| Ctrl + left-click (placing a building) | **Build queue**: the site is placed and paid at once, but a bulldozer that is already constructing finishes its current job first and then drives to the queued sites in order. Placement stays active while Ctrl is held, so you can queue several buildings in a row (pick another type in the menu with Ctrl still held to keep queueing); releasing Ctrl, right-click or Esc ends it. With the bulldozer selected its sites show their order (1, 2, 3 ...) and a dashed route, and the panel reads "Building X - Queue: n". A plain click (no Ctrl) or STOP clears the queue; the queued sites stay as foundations |
| Hover an oil field | After a moment a plate shows whether it is a **shallow**, **deep** or **rich** field, how much oil is left and "Shallow field - harvesters can collect directly (slow)", "Deep field - needs an oil rig" or "Surface oil depleted - build an oil rig" |
| Designate targeting | After **DESIGNATE** (D, snipers): the snipers' designation range is drawn; left-click an enemy vehicle, ship or aircraft in range to put the laser on it. Press D again (the button reads LASER OFF) or right-click the button to clear it. In **LAUNCH** targeting a designated unit shows "HOMING MISSILE"; lock and confirm as usual, the missile follows the unit |

### Sidebar (navigation panel)

From top to bottom: **minimap**, **oil counter** ("current / max": the capacity in a smaller font, red when full), **energy bar**, and the
**context panel** for the current selection. The panel grows with the window
height (260 px at 720p up to 340 px at 1080p).

The minimap needs **radar**: it works only while you own a completed com
station that has power. Without one it shows "NO SIGNAL" (with the reason:
build a com station, still under construction, or not enough power) and
clicks on it do nothing. "Radar online" / "Radar offline" messages report the
changes. This holds in games without fog of war too.

The energy bar shows the produced capacity as a bright fill; the part your
buildings use is dimmed, so a mostly bright bar means plenty of spare power.
The numbers read "used / produced". Demand above the supply shows as a
hatched red overflow.

The context panel shows:

* **Bulldozer selected**: the construction menu. Click a building, move the
  ghost (green = OK, red = blocked) and left-click to place it. Right-click or
  Esc cancels. The nearest selected bulldozer drives there and builds it.
  Ctrl + click adds the building to the bulldozer's build queue instead
  (see Controls); the header then shows "Building X - Queue: n".
  The oil rig ghost snaps to the nearest free spot of the oil field under
  the mouse.
* **Barracks, factory, heliport or main building selected**: its
  production menu. Left-click queues one unit, Shift + click queues five, and
  right-click cancels the last queued unit of that type with a full refund.
  Up to 10 units per queue (the strip under the buttons shows all 10 slots).
* **Cruise missile launcher selected** (Coalition): **BUY MISSILE** (B,
  3500 oil; its tooltip says why it is unavailable: not enough oil, a missile
  is loading or already loaded; right-click cancels a loading missile with a
  full refund) and **LAUNCH** (N) with READY or the load time left (mm:ss).
  The panel shows the load progress; loading pauses while the launcher is
  disabled or the base is low on power.
* **Science center selected** (and the barracks for the medic upgrade): the
  upgrade buttons with cost, research time, a progress bar while researching
  and, once bought, a small icon with a check mark (no text; the tooltip names
  it) - only things you can still use show text. One research at a time; left-click starts it,
  right-click cancels it with a full refund. A locked upgrade says why in its
  tooltip (busy, not enough oil, requires a Science Center). Research halts
  while the building is disabled or the base is low on power.
* **Any own building**: **SELL** (Del, click twice within 3 s: the button
  turns into CONFIRM? and shows the refund), and on energy consumers
  **DISABLE / ENABLE** (O). A disabled building is dark, draws no energy and
  does nothing. Towers get ATTACK (A); the com station gets RECON (R) with
  its cooldown sweep.
* **Several units selected**: one button per unit type with counts. Click
  one to keep only that type; right-click removes that type from the
  selection.
* Locked buttons show why in their tooltip (e.g. "Requires Barracks").
  Costs you cannot afford are shown in red.
* **Ability buttons** (rows at the bottom of the panel; for bulldozers in
  the header of the construction menu) with their hotkeys:
  * **ATTACK** (A, every armed unit and bulldozers): force attack target mode
    (see Target modes); bulldozers only ram buildings (the button reads RAM).
    Hawks show their ammunition.
  * **SALVO** (F): enter salvo targeting. The button shows READY, MOVING IN,
    FIRING or the reload time with a cooldown sweep. Trucks that are out of
    range drive into range first.
  * **FORTIFY / UNDEPLOY** (F, artillery and the Bastion Tank): deploy or
    undeploy (3 s each way, progress on the button). A fortified unit cannot
    move: a move order shows "Fortified - undeploy first". Selected fortified
    artillery shows its 4-tile dead zone (red hatched circle) and its range.
  * **STOP FIRING** (W, artillery and heavy tanks): a toggle - lit with
    HOLDING while on: the units fire at nothing (no own targets, no shots
    back, a barrage into a mark pauses). Press again to fire at will (a
    paused barrage goes on if the mark still exists); an ATTACK or FIRE AT
    MARK order also switches it off. The selection info says "Holding
    fire".
  * **FIRE AT MARK** (T, artillery, while you have a sniper mark): bombard
    the nearest mark in reach until stopped. Disabled with the reason
    "Fortify first" or "Out of range - place between the rings and fortify".
  * **MARK** (M, snipers): place the sniper's artillery mark (one per sniper;
    a new one replaces the old). Around every own mark two rings are drawn:
    fortified artillery between the outer (4.5x range) and the inner ring
    (its 4-tile dead zone plus the shell scatter over the mark, ~7 tiles) can
    fire at it. Hover a mark to see the labels.
  * **CLEAR MARK** (X, snipers with a mark): remove the mark.
  * **DESIGNATE / LASER OFF** (D, snipers): laser-designate an enemy unit
    for a homing cruise missile (target mode), or clear the designation.
    The button shows ON TARGET or FOLLOWING.
  * **TARGET DESIGNATED** (E, cruise missile launcher while a sniper
    designates): launch the ready missile at the designated unit (the one
    nearest to the launcher) as a homing missile.
  * **BOMBER / TRANSPORT** (G): switch the heavy helicopter's mode. Only
    possible while it is landed on a heliport (greyed out with "Land on a
    Heliport to switch mode" in the air), also with bombs still loaded; a
    carrying helicopter must unload first. In bomber mode the button shows
    the loaded bombs.
  * **RELOAD** (R, every helicopter with ammunition, bombs or a scanner box): fly back to the
    nearest heliport now, reload, then return to where you left off. **LAND** (L) instead sets
    the helicopter down where you click and keeps it there.
  * **UNLOAD** (U, transports and Patrol Jeeps): land and set the vehicle
    down / let the passengers out next to the helicopter; a Patrol Jeep
    lets its passengers out around itself where it is.
  * **LAND** (L, helicopters): then click the map: the helicopters set down on the free ground
    next to the click and stay there (a ground target) until ordered away. A helicopter that is
    already down when a sandstorm hits is left alone (no forced landing, no crash roll), so LAND
    before the storm arrives. Clicking an own heliport lands on its pad instead (reloads there,
    shows the landing queue position).
  * **SCANNER** (C, Hawks after Recon Drop): drop the scanner box on a spot.
    Enemies never see the box, so they cannot shoot at it (blasts and
    fires can still destroy it).
  * **REPAIR** (K): bulldozers repair a damaged own building, engineers a
    damaged own vehicle.
  * **SABOTAGE** (J, engineers): walk to an enemy building and blow it up.
  * **SELL** (Del): sell the unit parked on your repair pad (two clicks).
* The selection info shows the ability state: "Salvo ready" or the reload
  time, the helicopter mode, "Carrying: Artillery (100%)", "Passengers 5/8"
  (also a small number badge on the helicopter or jeep; a Patrol Jeep shows
  its two seats with the riders' icons and names), "MedVehicle: healing
  3/5 soldiers" / "MedVehicle: needs Advanced Medic Training", "Landed -
  boarding",
  "Bombs: 6/6", "Bombarding the mark", "Dead zone: 4 tiles", "Ramming",
  "Ammo 12/40", "Landing queue #2", "Reloading 40%", "Repairing: 75%",
  "Fortified" / "Deploying 40%", "Holding fire", "Designating Bastion
  Tank - following", "Hidden from the enemy" / "Revealed",
  "Planting charge 60%", "Disabled", "Research 45%"; a repair station shows
  the unit on its pad, a heliport the landed and waiting helicopters, a com
  station whether the radar is online and the recon reload, an oil rig
  whether it sits on a deep field (and "ON FIRE" with the seconds left while
  it burns), a unit standing in a fire "IN FIRE" (heavy armour: slowed to
  50%), a missile launcher its load state and blast radius. For own units the
  weapon lines show a minimum range ("min 3 tiles") and fire traits.

### Keyboard

| Key | Effect |
|---|---|
| Arrow keys, W A S D | Scroll the map (**S** scrolls only when none of your units are selected, **A** only when nothing that can attack is selected, **W** not while artillery / heavy tanks and **D** not while snipers are selected) |
| S | Stop the selected units |
| A | Force attack target mode (armed units, bulldozers and towers) |
| O | **Patrol** target mode (any mobile unit except bulldozers, also the PATROL button): click a point and the selected units walk there, wait 3 s, return to where they started and keep looping. Shift + click adds more points (up to 8): the route runs through them in order, with a 3 s wait at each point. A plain click, Enter or a right-click starts the patrol. Patrolling units fight enemies they meet, then carry on; any new order ends the patrol. Routes of selected units are drawn as numbered dashed loops |
| H or Space | Jump to your main building |
| Ctrl + Shift + 1..9 | Add the selection to a control group without clearing its other members |
| Ctrl + 1..9 | Store the selection as a control group (a unit is only in one group: it leaves its old one); its number is shown as a small white number at the bottom right corner of the selection brackets of each selected unit or building of the group (nothing is shown while nothing is selected) |
| 1..9 | Recall a control group (press twice to centre the camera on it) |
| Shift + 1..9 | Add a control group to the selected units (a building group, or a selected building or enemy, is replaced instead: buildings are always selected on their own) |
| Z X C V B N M Q E R T Y I O U | Sidebar buttons by position (build, train or research) |
| F | Rocket trucks: salvo targeting; artillery / Bastion Tank: fortify or undeploy |
| T | Fortified artillery: fire at the sniper mark |
| W | Artillery / heavy tanks: STOP FIRING on / off |
| G | Heavy helicopters: switch Transport / Bomber (landed on a heliport) |
| U | Heavy helicopters: land and unload the vehicle or the passengers; Patrol Jeeps: let the passengers out |
| R | Helicopters: RELOAD (fly to a heliport, reload and fly back); com station: RECON targeting |
| L | Helicopters: land on a heliport |
| V / B | Fire Bomber: GUN RUN / BARRELS (hold the left button, move to turn the line) |
| P | Atlas with infantry on board: PARADROP |
| C | Hawks (Recon Drop): drop the scanner box |
| . | Hawks (Tank Destroyer Kit): switch chin gun / tank rockets (on a heliport pad; Coalition only) |
| M | Snipers: artillery mark |
| X | Snipers: clear the artillery mark |
| D | Snipers: designate a target for the cruise missile / clear the designation |
| K | Bulldozers: repair a building; engineers: repair a vehicle |
| J | Engineers: sabotage |
| O | Selected building: DISABLE / ENABLE |
| B | Cruise missile launcher: buy a missile |
| N | Cruise missile launcher: launch targeting |
| E | Cruise missile launcher: launch at the designated target (homing) |
| Enter | Missile targeting: fire at the locked target |
| Delete | Sell the selected building, or the unit parked on the repair pad (press twice) |
| Esc | Cancel building or wall placement, a target mode (and a locked missile target), a sell confirmation or a selection box, otherwise open the pause menu |
| P, Pause, F10 | Pause menu |
| F12 | **Screenshot**: saves the screen as a PNG in `~/.wasteland_command/screenshots` (works in menus too) |
| F5 / F9 | Quick-save / quick-load (F9 also works on the victory/defeat screen) |
| Enter | Multiplayer: open the chat box, Enter again sends (Shift+Enter: write to everybody) |
| Tab | Multiplayer chat box: switch between "to team" and "to all" |
| Alt + left click | Multiplayer: mark a spot on the map or minimap for your team |
| Alt + right click | Multiplayer: call for help at that spot (red marker) |

## Multiplayer

**MULTIPLAYER** in the main menu opens the game browser.

- **Host a game:** type your name (and a password if you want one) and press
  HOST A GAME. You get the lobby: set the map, add computer players, close
  slots, and start the battle when everybody is in.
- **Join a game:** games on your local network appear in the list by
  themselves - pick one and press JOIN (or double-click it). For a host
  elsewhere, type their address into "Host address". Over the internet the
  host has to forward TCP port 47623 on their router (or use a VPN); there
  is no central server.
- **Lobby:** it looks like the New Game screen - players, map size, map
  type, water, resources, weather, fog of war, seed and the map preview -
  with the chat next to it. Only the host changes the map and the slots
  (open, closed, computer player); every player picks a faction and a team. Players on the same
  team do not shoot each other, share what they see, and win together. The
  lobby chat is encrypted like all the game's network traffic; both sides
  see the same three-word *safety code* if nobody sits in between.
- **In the battle:**
  - **Enter** opens the chat box and Enter sends the message. It goes to
    your team by default; **Tab** switches to everybody (Shift+Enter opens
    it that way). In a game where you have no human team-mate it starts on
    "all".
  - **Alt + left click** on the map or the minimap sets a yellow marker
    your team sees for a few seconds; **Alt + right click** is the red
    "needs help" marker. Both also appear as a chat line.
  - The menu (Esc) does not pause the game. Network games cannot be saved.
  - A player who leaves or loses the connection is replaced by a computer
    player. If the host leaves, the game ends.
  - A defeated player can stay and watch while their team fights on.
- The computers play in lockstep: only commands are sent, so a 56k line is
  enough, and every order takes about 0.2 s to start. If two computers ever
  disagree about the battle, the host's state is copied to everybody
  ("Connection resynchronised"). Everybody needs the same game version.

## Gameplay

1. **Start**: you have a main building, one bulldozer, one scout vehicle
   (Coalition: Patrol Jeep, Raiders: Dune Buggy) and 3,500 oil. In a duel
   the enemy starts in the opposite corner (with 4 players every corner is
   taken; 3, 5 or 6 players start on a ring around the map centre).
2. **Economy**: build a **power plant**, then an **oil rig** on one of the
   black oil pools near your base. A rig only fits where all 4 of its tiles
   are oil, and only one rig fits per field. Then build a **refinery**, which
   (2000 oil), which comes with a free harvester. The harvester shuttles oil
   from the rig to the refinery automatically. Without a free rig it scoops
   a nearby **shallow** field directly (half as fast, only the field's first
   30%; right-click a shallow field to send harvesters there).
3. **Army**: **barracks** train infantry and unlock the **factory**, the
   **heliport** and the **com station** (radar for the minimap). The factory
   builds vehicles and harvesters and unlocks the **cannon tower**, the
   **repair station** and the **science center** (which unlocks the heavy
   tank and the Coalition's **cruise missile launcher**); the com station
   unlocks the **flak tower**, the **rocket truck** and the Coalition's
   **artillery**. Defend your base with light,
   cannon and flak towers and concrete walls.
4. **Win**: destroy every enemy building and armed unit (a side left with only
   bulldozers, harvesters or medics can never fight back and is defeated). If
   the last forces of both sides die at the same moment, the game ends in a draw.
   With more players it is a free-for-all: the last side standing wins, the
   AIs fight each other as well as you, and losing your base ends the game
   for you even while AIs are still fighting.

The buttons are always available while you have a bulldozer and your main
building: power plant, refinery, oil rig, barracks, light tower and concrete
wall. A further **main building** (Command Center / Stronghold, 4000 oil)
can be built at any time, even without one. The factory, heliport and com station unlock once a barracks is
complete, the repair station, cannon tower and science center with a
factory, the flak tower with a com station, and (Coalition only) the cruise
missile launcher with a science center.

A placed building is first only a **blueprint**: a blue ghost that enemies can
neither see nor attack, and that blocks nobody's way. It becomes a real
construction site, visible to everyone, when the bulldozer starts to work on it.
If two players plan on the same ground, the one whose bulldozer starts first gets
it; the other blueprint is cancelled and paid back in full.

Buildings can only be placed on explored land that your bulldozer can drive
to (the area around your start and its oil fields are known from the
beginning). Without a main building, bulldozers can only build a new main
building; other sites wait until one stands again. When a barracks, factory or heliport is
destroyed, the oil for its unfinished queue is refunded.

### Sandstorms

With the New Game option **Weather: Sandstorms** a heavy sandstorm hits the
map for **two minutes**, the first one after 7-11 minutes, then again 9-15
minutes after the last one ended. A warning comes **30 seconds** before it
hits ("Sandstorm in 30 s - land your aircraft", a flashing countdown at the
top of the screen); while it rages a banner shows the time left
("SANDSTORM 1:43"; the messages in the top-left corner move below it), the
view turns into a haze of blowing sand and the wind howls.

* **Radar disturbed**: the minimap shows nothing but sandy static.
* **Recon does not work**: the com station's RECON is unavailable (a scan
  that is running stops revealing), scanner boxes see nothing and no scanner
  can be dropped. The main building's DETECTOR still works.
* **Sight halved** for every unit and building - the fog closes in.
* **Marks are imprecise**: snipers designate and place artillery marks at
  only **50%** of their normal range, artillery shells into a mark scatter
  twice as wide, and a cruise missile launched in the storm (or homing on a
  designated unit) misses by up to 1.5 times its blast radius - its target
  circle shows the possible miss.
* **Aircraft cannot fly.** Every helicopter still in the air when the storm
  hits must come down on the spot (the nearest clear patch of ground). The
  landing is rough: it may crash (passengers jump out hurt, a vehicle on the
  sling is set down damaged) or be heavily damaged. Helicopters that are
  already down - on a heliport or repair pad, or a transport landed in the
  field - are safe. Grounded aircraft cannot take off, move or shoot until the
  storm is over (they are ground targets meanwhile); on a pad they still
  reload and repair. A landed transport can let its passengers out
  (UNLOAD). Finished helicopters wait in the heliport's queue. Land your
  aircraft on heliports during the warning!
* The **Sand Mutant** knows the desert: it keeps its full sight in the storm.

The computer opponent also lands its aircraft when the warning comes and
sits the storm out.

### Tips

* Keep an eye on the energy bar. Most buildings draw power, and on **low
  power** production is halved, research halts and the cannon and flak
  towers stop firing. Switch off what you do not need right now (O).
* A rig pumps 30 oil/s into its storage (max 1500). One harvester per rig
  keeps up with that on short routes. Build extra harvesters in the factory
  for distant fields. About half of the oil fields are **deep**: with Drill
  Improvement their rigs pump 60% more. Harvesters can scoop the **shallow**
  fields without a rig, at half the speed of a rig, until 30% of the field
  is gone ("Surface oil depleted - build an oil rig"); a rig pumps the rest.
* Select a harvester or a tanker (bulldozer, G) and move the mouse over a barrel: the
  cursor turns into an oil drop with a plus, a plate shows its oil, and a right-click
  sends it to load the oil. With the barrel empty it goes back to work by itself, a
  full one drives to the refinery first. Oil
  barrels only show once you have explored their tile. Watch for enemies: the AI
  sends its spare tankers to barrels too.
* Each oil field holds 30,000 oil, so a rig pumps it dry in about 17 minutes
  (faster with Drill Improvement or on Low resources). A **rich** field holds 60,000 and is pumped 50% faster.
  Expand to the fields in the middle of the map, and guard those rigs: the
  AI likes to raid them, and it sends an escort to claim them itself once
  its own fields run low.
* Rocket soldiers, rocket trucks, flak towers and Hawks are your answer to
  helicopters (the Raiders also have the Flak Jeep). Buggies and Patrol
  Jeeps cannot shoot at aircraft.
  Mobile ground-only units (Patrol Jeep, MG buggy, artillery, heavy) and the
  light / lamp tower cannot shoot at aircraft. Your main building's machine
  cannon can.
* Hawks carry 40 rounds (the Vulture 48). When they run dry they fly to a heliport, land
  (one at a time per pad), rearm and return.
* Snipers stay invisible to the enemy while they stand still and after small
  moves; moving further, or moving within 3 tiles of an enemy, and every shot
  reveals them for a moment. Heavy vehicles crush infantry they drive over.
* An engineer that reaches an enemy building plants a charge in 5 seconds
  and destroys it (the main building only loses 40% of its health). Kill it
  or drive it off before the charge is set.
* Cannons are poor against infantry, and machine guns are poor against armour.
  See the damage table below and mix your army.
* Medics heal nearby wounded infantry on their own. Right-click a wounded
  soldier with medics selected to send them there.
* **Patrol Jeep (Coalition)**: select infantry and right-click your jeep (or
  select the jeep and right-click your infantry) - the jeep stops, they walk
  over and get in (2 seats). Engineers right-clicking a damaged jeep repair
  it first instead of boarding (the BOARD label says so); the other infantry
  get in. Passengers ride along unharmed but do not shoot.
  Right-clicking the ground with a loaded jeep just drives there; UNLOAD (U)
  lets them out around the jeep. If the jeep is destroyed the passengers
  bail out alive, losing half of their current health. Sell a jeep at the
  repair station only when it is empty.
* **Recon Outpost** (Coalition): once the scanner upgrade **Recon Drop** is
  researched, a Patrol Jeep with **two snipers** on board is a Recon Outpost
  (antenna mast, dish and camouflage netting; its name changes). It shows
  hidden enemy units within **5 tiles**, **FORTIFY** (F, **4 s** each way,
  the jeep then cannot move) hides it: it can **mark** targets for artillery
  and **designate** them up to **19.4 tiles** away (20% more than its snipers on foot,
  whose upgrades count), **sees** 20% further than that (**23 tiles**) and senses hidden enemies within **12
  tiles** (only a red marker, nothing is revealed), but never a submerged U-Boat. It has FIRE ON
  SIGHT (V, only the machine gun) and **two extra seats** (4 in total) whose
  riders shoot out of it while it is fortified and FIRE ON SIGHT is on. Enemy
  units within 3 tiles, or a shot, give it away for 2 s. It turns back into
  a normal jeep when a sniper leaves. Selected, its detection and sensing
  radii are drawn.
  While it is deployed only the extra riders can get out; the snipers leave once it is folded up.
* **MedVehicle**: put exactly two medics into a Patrol Jeep after
  researching Advanced Medic Training at the barracks and it heals the 5
  most wounded own soldiers within 3 tiles at once, each at the trained
  medic rate (22.4 hp/s), also while driving. It keeps its machine gun; it
  heals no vehicles or itself, and the medics inside do not heal on their
  own. Without the upgrade the sidebar says "MedVehicle: needs Advanced Medic
  Training"; when a medic gets out it is a normal jeep again.
* A bulldozer that was pulled away from a construction site can finish it
  later: select it and right-click the site.
* Hold Ctrl while placing to plan a whole base at once: the bulldozer works
  through its build queue on its own (queued sites that were destroyed or
  sold are skipped).
* Helicopters have the longest sight in the game (12 tiles). Use them to
  scout the fog.
* Units gain veterancy (+12% damage per level) at 3, 7 and 12 kills.
* Build a **com station** early: without radar you are blind on the
  minimap, and the rocket truck and flak tower need it.
* A **rocket salvo** wrecks groups of vehicles, infantry and buildings, but
  the 28-second reload leaves the trucks with their single guided rockets
  only. Fire it at clusters, not at a lone unit.
* **Heavy helicopters** are slow and unarmed: send bomb runs where the enemy
  has little anti-air (flak towers, AA jeeps, rocket soldiers), or behind an
  attack. The bombs fall in a line along the flight path, so approach across
  a row of buildings. After the drop the helicopter flies home to reload on
  its own; with no heliport left it flies back to where you sent it from
  and reports "No heliport to rearm". In transport mode it can lift a heavy
  tank across a mountain ridge or out of trouble, or fly a squad of 8
  troopers behind the enemy lines; it lands to load and unload and is a
  ground target while landed. If the helicopter is shot down, everything on
  board is lost with it.
* **Artillery siege**: hide a sniper within sight of the target, MARK it,
  then place your artillery between the rings around the mark, FORTIFY and
  FIRE AT MARK. The shells scatter over the whole mark (your own units
  there are hit too), so bring several guns. Fortified artillery cannot hit
  anything inside its 4-tile dead zone: guard it. Use **STOP FIRING** (W) to
  keep a hidden battery silent until the moment comes.
* **Homing missile**: DESIGNATE (D) a valuable enemy unit with a sniper, then
  LAUNCH at it (or TARGET DESIGNATED, E, at the launcher). The missile
  follows it; if the laser goes off in flight it hits the last designated
  spot. The target's owner sees the red dot and gets "You are being
  targeted!" - kill or blind the sniper.
* A full **harvester** is a bomb: if it is destroyed with oil on board it
  explodes (up to 2.5 tiles, 250 damage at the centre, a short fire), and
  that can set off the next loaded harvester. Keep harvester routes away
  from the front.
* **Walls block direct fire.** Rifles, machine guns, tank cannons, tower
  guns and rocket launchers cannot shoot over a wall, yours or the enemy's;
  units don't pick targets behind one. Only lobbed weapons fly over: the
  Coalition **Artillery**, the **Rocket Truck**, the Raiders' **catapult**,
  bombs and cruise missiles. Aircraft and shots at aircraft ignore walls.
  Bring artillery, or ram the wall down with a bulldozer.
* **Bulldozers** can demolish enemy walls and buildings with their blade
  (25 damage/s each); the Raiders' Scrap Plating makes them tougher, hit
  harder and lets them ram light vehicles too.
* Right-click your **repair station** with damaged vehicles or helicopters
  selected. They are repaired one at a time on the pad (helicopters hover
  over it), which costs a little oil, and go back to where they were
  afterwards. On low power or with no oil the repair
  stops; after 20 seconds without oil the units give up and leave the pad.
* **Sell** buildings you no longer need (80% back), and park worn-out
  vehicles on the repair pad to sell them.
* **Fire** (Raiders) hurts everyone standing in it, your own units too: do
  not lob barrels onto your own front line. Infantry and light vehicles burn
  fast, heavy armour barely burns but is slowed to half speed. Units path
  around burning ground on their own.
* A Torcher next to an enemy **oil rig** sets it on fire: the rig stops
  pumping and takes heavy damage for 8 seconds (12 with Napalm). Rigs are
  thin-skinned targets for a raid.
* **Barrel Slingers** cannot hit anything closer than 3 tiles: keep a screen
  of infantry or vehicles in front of them.
* The **cruise missile** (Coalition) needs a target you can see right now:
  scout first (a Hawk, a sniper or RECON), then strike. Power plants are
  the classic target: one hit destroys them and darkens the enemy's base.
  Loading pauses on low power.
* When "Missile launch detected!" flashes, the enemy fired a cruise missile:
  it hits within seconds and cannot be shot down. Spread out valuable
  buildings and keep spare power plants.

## Factions, units and buildings

All numbers below come from the stats files in `wasteland/assets/stats/`
(`weapons.json`, `units.json`, `buildings.json`, `upgrades.json`). You can change them there: the game
reads them when it starts, and all players of a multiplayer game need the same files.
The [editor](#editor) is the easy way to do that.
Range and damage belong to the weapon, everything else to the unit or building.
As a rule, Raider units have
85% hit points, 112% speed, 90% cost and 92% weapon damage compared with the
Coalition; Raider buildings have 90% hit points and cost. Harvesters,
refineries and oil rigs cost the same for both factions. Ranges are in tiles
(1 tile = 32 px).

### Faction differences

Both factions share the base roster. These units, buildings and upgrades
exist for one side only:

| | Iron Coalition | Rust Raiders |
|---|---|---|
| Barracks | **Sniper**: hidden while standing still, one-shots infantry, marks areas for artillery | **Torcher** (flamethrower): devastating against infantry and buildings, sets oil rigs on fire, leaves small fires; **Sand Mutant** (needs a Science Center) |
| Factory | **Artillery** (cannon truck): fortifies to 2.1x range, bombards sniper marks; **Patrol Jeep**: roof MG, carries 2 infantry, MedVehicle with 2 medics | **Barrel Slinger** (catapult truck): lobs burning oil barrels, area damage and a burning field; **Dune Buggy**: fast MG buggy |
| Buildings | **Cruise Missile Launcher**: 3500 oil per missile, 5 min load, strikes any visible spot | - |
| Science center | **Trophy System**: fortified heavy tanks and artillery, Corvettes, Support Ships and Landing Craft shoot down rockets | **Napalm**: fires do 40% more damage and burn 50% longer; **Scrap Plating**: armoured bulldozers |
| Character | more hit points and firepower, pricier | 90% cost, 112% speed, 85% hit points |

Old saves in which the Raiders still own snipers or Boomstick Trucks (their
former artillery), or the Coalition still owns Scout Buggies, keep them
working; they simply cannot train new ones. A Trophy System researched by the Raiders in an old save is dropped
(a running research of it is refunded).

### Units

| Role | Iron Coalition | Rust Raiders | Built at | Cost (C / R) | HP (C / R) | Armour | Speed px/s (C / R) | Weapon |
|---|---|---|---|---|---|---|---|---|
| bulldozer | Dozer | Scrap Dozer | main building | 1000 / 900 | 600 / 510 | medium | 55 / 62 | Constructs buildings and walls (after a job it helps with unfinished own sites within 9 tiles); repairs buildings (25 hp/s x size, oil); **rams** enemy buildings (25 dmg/s, ram warhead; ordered only, never on its own); crushes infantry; **TANK (G)**: tanker mode (the bulldozer drives to your main building to change mode, either way) - carries 100 oil to a refinery, pumps 10% of any oil field, cannot build, bursts into flames when destroyed loaded (BUILD switches back once the oil is delivered); can hide in a full-health main building (right-click it) |
| oil tanker (Support Ship) | Support Ship | Support Barge | harbor | 1000 / 900 | 800 / 680 | medium | 38 / 42 | **Ship** (sails on water only, slower than every vehicle). **TANKER MODE (G)**, changed only at an own Main Dock: **Tanker** hauls the oil of a Sea Oil Rig to a refinery standing in the water (1000 oil; right-click the rig, then the refinery; it then shuttles by itself), **up to 20% slower when loaded**, bursts like a loaded harvester when destroyed with oil on board; **Constructor** carries no oil (the switch is refused while oil is aboard: unload it first) but raises a crane that builds the Sea Oil Rig, **Cannon Towers in the water**, **Concrete Sea Walls**, a **Main Dock** on a shore, a **Refinery** (partly in the water, or on land next to open water) and **Oil Reservoirs in the water**, **repairs own buildings** (right-click a damaged one: 20 hp/s for a little oil) and **repairs own ships** within 3 tiles by itself (15 hp/s each, a little oil; not itself). Trophy System protects it |
| corvette | Corvette (Coalition only) | - | harbor | 1800 / - | 650 / - | heavy | 44 / - | **Ship**. A normal shell cannon (ground targets) that takes the **150mm Cannon** and **Advanced Artillery Shells** upgrades (SHELL button) and bombards sniper marks while sailing (FIRE AT MARK, rings 4 - 18.8 tiles). **MODULE (G)**, changed only at an own Main Dock: **Mining** - with **Sea Mines** it lays up to 3 sea mines, one at a time (**LAY MINE**, `;`), reloading costs **500 oil per mine**; **Auxiliary** - carries one **Longbow** or **Bastion** on the stern (right-click the corvette with it while the corvette touches a shore; **UNLOAD (U)** or **Alt+right-click** land puts it back ashore): a Longbow adds a vertical launcher (AA rocket against aircraft, ground rockets only on designated targets), a Bastion a second turret (its main cannon). The vehicle keeps its hit points and veterancy and goes down with the ship; back to Mining only with an empty deck. Trophy System protects it. Slower than any vehicle |
| u boat | - | Dredger Sub (Raiders only) | harbor | - / 990 | - / 468 | medium | - / 45 | **Submarine**: hidden under water and out of reach of ships. On the surface it also fires, with the **Deck Rocket Launcher** upgrade, a **deck rocket** at ground and air targets: it launches straight up and reaches 12.6 tiles, as far as a fortified Artillery. The first homing torpedo (ships and waterside buildings only) is fired submerged, then it surfaces (2 s) and fires on; **DIVE / SURFACE** (`'`) takes 2 s and stops the fire; it dives by itself after 7 s without a target. Found only by a recon scanner box or a sea mine |
| speed boat | - | Speed Boat (Raiders only) | harbor | - / 720 | - / 323 | medium | - / 83 | **Fastest ship** by far (the other ships do 43-49). Auto cannon (13.2 dmg, 7.15 tiles): ground, ships and aircraft. For raids on tankers and against helicopters over the water. |
| landing craft | Landing Craft | Scrap Ferry | harbor | 1200 / 1200 | 1000 / 850 | medium | 42 / 47 | **Ship, transport.** Carries **5 vehicles or 20 infantry** (a vehicle takes the room of 4 soldiers, so e.g. 3 vehicles + 8 infantry); vehicles keep their own riders. Loads and unloads only at a **shore**: right-click it with ground units (or select it and right-click own units) - it sails to the shore nearest them and they get in there; **UNLOAD (U)** where it touches a shore, **Alt+right-click** land: sails to the nearest shore and puts everyone ashore. **Unarmed**; the Trophy System protects it. Everyone on board goes down with it |
| harvester | Oil Harvester | Guzzler | factory | 1000 / 1000 | 900 / 765 | heavy / medium (Guzzler) | 60 / 67 | Carries 500 oil; crushes infantry; **explodes** when destroyed with oil on board (full load: 250 dmg at the centre, 2.5 tiles, blast warhead, own units too; a short fire); a loaded harvester right beside it (about 1.5 tiles) explodes as well - a chain reaction |
| soldier | Trooper | Raider | barracks | 100 / 90 | 60 / 51 | infantry | 36 / 40 | Assault Rifle (8 dmg, 4.5 tiles, ground) |
| rocket soldier | Rocket Trooper | Tube Gunner | barracks | 200 / 180 | 50 / 42 | infantry | 32 / 36 | Rocket Launcher (45 dmg, 6 tiles, ground+air) |
| mortar team (Coalition only) | Mortar Team | - | barracks (needs a factory) | 250 / - | 120 / - | infantry | 28 / - | none on the move; **fortified** (3 s): Mortar Grenade (45 dmg, 3-9.5 tiles, ground only, lobbed over walls, 1.3-tile blast, lands up to half a tile from the aim point; strong vs infantry, weak vs buildings); the fortified team holds **one more soldier** (rifleman / rocket trooper shoots, medic heals, engineer repairs); the soldier leaves when the team packs up or dies. In a **Patrol Jeep** (it takes both seats) with a finished Repair Depot the jeep becomes a **Mortar Jeep**: it lobs the same grenade without fortifying (standing still), instead of its machine gun |
| medic | Field Medic | - (Coalition only) | barracks | 150 | 45 | infantry | 38 | Heals 10 hp/s within 2.5 tiles (Advanced Medic Training: x1.6, 40% faster); Sidearm (3.2 dmg, 4 tiles, ground) |
| sniper (Coalition only) | Sniper | - | barracks (needs com station) | 800 / 720 | 40 / 34 | infantry | 34 / 38 | Sniper Rifle (70 dmg, 13.5 tiles, ground, every 3 s; sniper warhead: deadly to infantry only); sight 14 tiles; hidden while standing still; **Mark** (2.5 tiles, stays until replaced or cleared) for fortified artillery; **Designate** one enemy ground unit within 20 tiles for a homing cruise missile (red laser dot; follows the target out of range) |
| engineer | Combat Engineer | Wrecker | barracks | 250 / 220 | 50 / 42 | infantry | 36 / 40 | Sidearm (3.2 dmg, 4 tiles, ground); field repair of own vehicles 7.5 hp/s (free); **Sabotage**: destroys an enemy building after 5 s next to it (main building: -40% hp) |
| buggy (Raiders only) | - | Dune Buggy | factory (one at the start) | - / 250 | - / 153 | light | - / 134 | Machine Gun (9 dmg, 5 tiles, ground) |
| patrol jeep (Coalition only) | Patrol Jeep | - | factory (one at the start) | 350 / - | 220 / - | light | 112 / - | Roof Machine Gun (10 dmg, 5 tiles, ground, turret); carries **2 infantry** (any type; bail out with half their health when it is destroyed); **MedVehicle** with exactly 2 medics on board + Advanced Medic Training: heals up to 5 own infantry within 3 tiles at 22.4 hp/s each; does not crush infantry |
| cannon truck (artillery, Coalition only) | Artillery | - | factory (needs com station) | 900 / - | 420 / - | medium | 70 / - | Field Cannon (55 dmg, 6 tiles, ground, splash 16 px); **Fortify**: 2.1x range (12.6 tiles), half damage from mg / autocannon / sniper, dead zone of 4 tiles; **Fire at Mark**: bombards a sniper mark from ~7 to 27 tiles, shells scatter over the mark (25% tighter than on a plain spot); **Stop Firing** toggle; crushes infantry |
| aa jeep (Raiders only) | - | Flak Jeep | factory (needs com station) | - / 600 | - / 221 | light | - / 106 | AA Cannon (18 dmg, 7.7 tiles, ground+air) |
| heavy | Bastion Tank | Scrap Crawler | factory (needs power plant and science center) | 1600 / 1500 | 800 / 680 | heavy / medium (Scrap Crawler) | 50 / 56 | C: Heavy Cannon (100 dmg, 8.45 tiles, ground, fast shell without a blast) and a Roof Machine Gun (9 dmg every 0.25 s, 5 tiles) with its own targets: infantry and light vehicles; rams light vehicles; **Smoke**<br>R: Twin Rocket Pods (2 x 34 dmg, 8.45 tiles, ground); **Fortify**: 1.5x range, half damage from mg / autocannon / sniper; **Stop Firing** toggle; crushes infantry |
| light heli | Hawk Helicopter | Vulture Copter | heliport / airfield | 900 / 810 | 242 / 187 | air | 170 / 224 | Hawk: Auto Cannon (9.9 dmg, 6.5 tiles, ground+air), 40 rounds; Vulture: Chin Gun (9 dmg, 7.15 tiles, ground+air), 48 rounds, 1 flare with the Flare Launcher; either, rearms on a heliport in 4 s; **Hawk only: 4 heat-seeking missiles** (90 dmg, 9 tiles, aircraft only; a designation gives them no bonus; not on board in Tank Destroyer mode); Recon Drop (Coalition only): one scanner box; **Tank Destroyer Kit** (Coalition Hawk only, researched at the heliport): on a pad it switches to 10 tank rockets (70 dmg, 7.5 tiles, ground only, no scanner drop, no fire at aircraft) - at a sniper-designated target +20 % damage and +50 % range |
| rocket truck | **Longbow Rocket Tank** (tracked, same speed as the Bastion Tank) | Screamer Truck | factory (needs com station) | 1200 / 700 | 420 / 357 (Raiders truck 320 / 272) | medium | 50 / 80 | Coalition: one **Heavy Rocket** (130 dmg, small blast, **10 tiles**, ground only, reload 4.5 s, no salvo); fires at **designated** targets (+50 % range, **+25 % damage**) and **marks** like artillery (up to 14 tiles, FIRE AT MARK while mobile); **fortified** (3 s) it only shoots **air** (AA Rocket 10 tiles, +50 %: 15 tiles); crushes infantry. Raiders: Guided Rocket (48 dmg, 8 tiles, ground+air); **Salvo**: 8 x Salvo Rocket (75 dmg, splash 28 px) on a ground area, 15.6 tiles, reload 28 s |
| heavy heli | Atlas Heavy Copter | - (Coalition only) | heliport | 1500 / - | 650 / - | air | 120 / - | **Bomber**: 6 x Heavy Bomb (110 dmg, splash 40 px, ground) in a line, rearms at a heliport; **Transport**: carries one vehicle or up to 10 infantry, lands to load and unload; **PARADROP** (P): the infantry jump in a fly-by and float down for 3 s; the mode is switched on a heliport (also with bombs loaded) |
| bomber | - | Fire Bomber (Raiders only) | airfield | - / 2000 (flat) | - / 552 | medium | - / 134 | Twin-engine plane that takes off and lands like the Gunship (one parking spot). **GUN RUN** (V): 60 machine cannon rounds (60 dmg, armour-piercing, a quarter of it to buildings) along 10 tiles; **BARRELS** (B): 8 Fire Barrels (80 dmg, burning ground, 30 % to buildings) along 8 tiles. Several bombers fly side by side. A right-click on an enemy is a gun run over it, on the ground it circles there. **300 s of fuel**; with both loads spent or at 15 % fuel it goes home, **reloads and refuels for 200 oil** and waits |
| gunship | - | Gunship (Raiders only) | airfield (+ science center) | - / 4000 (flat) | - / 935 | medium | - / 103 | **Heavy four-engine propeller aircraft** (a classic plane: it needs the runway, no vertical take-off) with a **incendiary** side cannon (69 dmg, small blast, the ground burns on for 3 s; Napalm strengthens it) and a gatling gun, both **ground units, buildings and ships only - never aircraft**. Ordered anywhere (move, attack-move, attack) it **circles that point** (or the attacked unit) on a circle of 12 tiles and shoots everything in reach. Each gun picks its own target: the **cannon** prefers buildings, ships and heavy or medium vehicles, the **gatling** infantry and light vehicles; without such a target both fire at the same one. 30% of the cannon's shells at infantry fly wide. Its guns reach as far as a **fortified Artillery (12.6 tiles)**, so the centre of the circle is always covered. **AUTO ATTACK (P)**: off, the guns stay cold on the way out and open fire once the plane is in the battle zone (1.5 x the circle radius around the point); on, it also shoots whatever it meets on the way out and back. **144 s of fuel** and 420 rounds: it turns back by itself at 15 % fuel (earlier when far from home), lands on its airfield and **refuels for 800 oil** (the order is kept: it flies out again). **RELOAD (R)** sends it home early (it stays there until ordered out again); it has no LAND button. It may fly past the map edge and comes back. **2 flares** (20 s reload each) decoy rockets and missiles aimed at it. Take-off: 3 s taxi to the runway + 3 s roll to lift-off. Medium armour (machine guns do little, rockets and flak hurt); snipers can designate it. Out of fuel in the air (or with no airfield left) it crashes; a sandstorm calls it home. |
| ifv (Coalition only) | IFV | - | factory (listed next to the Patrol Jeep) | 700 / - | 520 / - | medium | 80 / - | IFV Cannon (12 dmg, 6.5 tiles, ground only; the cannon sits on the turret, the 2x2 rocket launcher on its side) and a rocket (60 dmg, 5.5 tiles, reloads in 4 s; aircraft, vehicles, ships and buildings, not soldiers); carries 5 infantry |
| sand_mutant (Raiders only) | - | Sand Mutant | barracks (needs science center) | - / 1000 | - / 60 | infantry | - / 170 | Mutant rifle (2x the Raider's damage, +10 % range). Hidden while still (moves up to 3.5 tiles unseen; armed buildings within 2 tiles see it). **DIG IN (I)** on sand/dirt: crawls at 13.2 % speed unseen, regenerates 6 hp/s, 1.5 s to dig/climb out. **Timed charge**: right-click / SABOTAGE an enemy building, 1 s to plant, goes off after 3 s (main building: 40 % damage); the blast uncovers it (2 s dug in, else 5 s). **Remote charge (Z / right-click an enemy vehicle)** on any ground vehicle, own included, one at a time; **DETONATE (H)** within the ring (a sniper shot, 13.5 tiles): 450 damage, half splash. **KNIFE (Y)**: kills up to 5 visible soldiers within 7 tiles in a row, 30 s recharge. Three sniper shots kill it |
| (map feature) | Watch Post / Fortified House / Bunker Tower (Coalition), Lookout Shack / Scrap Fort / Junk Citadel (Raiders) | - | neutral ruins drawn as fortified concrete buildings with a grey banner | - | - | building | 700 / 1100 / 1600 | Any infantry (incl. snipers and Sand Mutants) can move in by right-clicking a marked ruin: 5 / 8 / 12 per building. The garrison shoots out with its own weapons; EVACUATE (Q) lets it out; if the building falls the occupants get out hurt. An enemy-held ruin cannot be entered |
| flamethrower (Raiders only) | - | Torcher | barracks | - / 270 | - / 60 | infantry (immune to flame) | - / 38 | Flamethrower (12 dmg every 0.3 s, 2.5 tiles, ground, flame warhead); leaves burning patches (0.75 tiles, 2.5 s); attacking an oil rig sets it on fire |
| catapult truck (Raiders only) | - | Barrel Slinger | factory | - / 900 | - / 255 | light | - / 65 | Burning Oil Barrel (70 dmg, 3 to 12.1 tiles, ground incl. buildings, every 5.5 s, splash 48 px); leaves a burning field (2 tiles, 8 s); crushes infantry |
| light tank (Raiders only) | - | Rust Hound | factory | - / 800 | - / 527 | medium | - / 83 | Explosive Autocannon (24 dmg every 0.7 s, 6.5 tiles like the IFV, ground and sea only): real shells that burst (0.75 tiles); weak against heavy armour; crushes infantry |
| minelayer (Coalition only) | Minelayer | - | factory (needs repair station) | 800 / - | 440 / - | medium | 72 / - | Unarmed. **LAY MINE** (;): 6 hidden land mines, one where it stands (300 dmg, 1.5 tiles, every ground unit in the blast, own ones too); armed after 2 s, set off by enemy vehicles and soldiers. RELOAD (R) at a repair station: 60 oil and 2 s per mine. A detector shows enemy mines for a while |
| scavenger (Raiders only) | - | Scavenger | factory (needs repair station) | - / 600 | - / 400 | medium | - / 84 | Unarmed. Strips **wrecks**: every vehicle or aircraft destroyed on land, of any side, leaves one with 20 % of its price in oil for 90 s. Right-click a wreck (oil drop); it goes on with others nearby by itself and brings up to 400 oil to a refinery. Also takes loose oil barrels, but nothing from rigs or fields |
| flame tank (Raiders only) | - | Flame Tank | factory (needs science center) | - / 1200 | - / 323 | medium | - / 67 | Flame Cannon (16 dmg every 0.25 s, 4 tiles, ground only): a **constant 3 s stream**, then a 4 s rest; the ground burns for just 1 s afterwards; Napalm makes it worse |
| recon scanner | Recon Scanner | - (Coalition only) | dropped by a Hawk (Recon Drop) | - | 60 / 51 | light | - | Reveals 7 tiles around it for 4 min (also when dropped into water), then expires |

### Buildings

| Role | Iron Coalition | Rust Raiders | Size | Cost (C / R) | HP (C / R) | Power | Requires | Produces / function |
|---|---|---|---|---|---|---|---|---|
| main building | Command Center | Stronghold | 3x3 | 4000 / 4000 (45 s; free at the start) | 3000 / 2700 | +40 | - (start building; bulldozers build more, also without one) | Dozer; Machine Cannon (22 dmg, 10.1 tiles = 75% of a sniper shot, ground+air); holds **6 infantry** that shoot out of it plus **one bulldozer** (right-click to move in, EVACUATE Q); each **engineer** inside repairs it (and the hidden bulldozer), more engineers faster; **DETECTOR (C)** uncovers every hidden unit within 10.1 tiles for 10 s (2 min 30 s reload) - green radar waves roll out of the building while it is active (orange for an enemy's); stores 2500 oil; cannot be sold; losing one of several is no defeat |
| oil reservoir | Oil Reservoir | Fuel Tank | 2x1 | 300 / 300 | 450 / 405 | 0 | build menu **L** | Must touch a refinery or another reservoir. Bulldozers build it on land, a Support Ship in Constructor mode builds it **in the water** (same 300 oil, on a concrete caisson; it must still touch a refinery or another reservoir). Stores 1000 oil (raises the oil limit), no energy, light armour; explodes in a fireball (scaled by its fill) and takes its share of the stock when destroyed |
| power plant | Power Plant | Scrap Generator | 2x2 | 300 / 270 | 700 / 630 | +100 | - | Generates energy for the base. |
| refinery | Refinery | Crude Refinery | 3x2 | 2000 / 2000 (**2500** with part of it in the water) | 1100 / 990 | -30 | - | comes with a free harvester; sells for 1600. **Naval variant:** it may stand partly in the water (at least one land tile and a free water tile next to it, all tiles buildable); when finished in the water it gets a dock on the water (no free ship: train a Support Ship at a Main Dock); a bulldozer still reaches it from the land; a Support Ship in Constructor mode also builds it, from the open water next to it (a refinery on dry land with no open water beside it is refused for the ship) |
| harbor | Main Dock | Scrap Dock | 3x3 | 3500 / 3500 | 1600 / 1440 | -40 | factory | Must stand on the shore: part of the footprint in the water, part on land, with a free water tile next to it (bulldozers build it from the land, a Support Ship in Constructor mode from the water). Builds the **Support Ship** and the **Landing Craft** (transport boat); a **Harbor Cannon** (70 dmg, 10.5 tiles, small blast) like the main building's machine cannon; repairs own ships within 7 tiles (25 hp/s for a little oil, no pad); a **detector** that reveals invisible units |
| sea oil rig | Sea Oil Rig | Sea Derrick | 2x2 | 1200 / 1200 | 700 / 630 | -20 | harbor | Only on an **offshore oil field** (all four tiles water); pumps **50 oil/s**, stores 1500, sits on a field with **twice** the oil of a land field; built by a Support Ship in Constructor mode, whose crane works from the water next to it; hauled away by tankers |
| oil rig | Oil Rig | Oil Derrick | 2x2 | 500 / 500 | 600 / 540 | -10 | - | pumps 30 oil/s (45 on a rich field), stores 1500, must sit on an oil field |
| barracks | Barracks | Raider Camp | 2x2 | 400 / 360 | 800 / 720 | 0 | - | Trooper, Rocket Trooper, Field Medic (Coalition), Combat Engineer, Mortar Team (Coalition), Sniper (Coalition) / Torcher (Raiders); research: Advanced Medic Training (Coalition) |
| light tower | Light Tower | Lamp Tower | 1x1 | 300 / 300 | 650 / 450 | 0 | - | Coalition: Tower Autocannon (12 dmg, 7 tiles, ground only). **Raiders: Lamp Flamer** (16 dmg every 0.3 s, 4.5 tiles, ground only): hotter than the autocannon against infantry and light vehicles, a constant 2 s stream then a 1 s rest; fires without power |
| factory (role `vehicle_factory`) | Factory | Chop Shop | 3x3 | 2000 / 1800 | 1400 / 1260 | -40 | barracks | Longbow Rocket Truck, Bastion Tank, Oil Harvester; Coalition also the Patrol Jeep and the Artillery, Raiders the Dune Buggy, the Flak Jeep and the Barrel Slinger |
| heliport | Heliport | - (Coalition only) | 2x2 | 500 / - | 900 / - | -30 | barracks | Hawk Helicopter, Atlas Heavy Copter; one landing slot: rearms, reloads bombs and scanner boxes, switches the heavy helicopter's mode |
| airfield | - | Scrap Airfield (Raiders only) | 5x4 | - / 3000 (flat) | - / 1620 | -50 | barracks, com station | Five times the size of a heliport: a **runway** along the top (take-off roll west to east), a taxi lane and an **apron with 5 parking spots**. Builds the **Vulture Copter**, the **Fire Bomber** (one spot) and the **Gunship**, which it houses and repairs (production of a Gunship waits while no bay is free; a damaged one on the apron is repaired for up to a quarter of its price). A Gunship, being a big plane, takes **three** neighbouring spots, a **helicopter that lands here to reload (up to 5, LAND / RELOAD)** takes one - so helicopters block the Gunships' bays (they park at the far end first). Gunships on the ground are ground targets; destroying the airfield destroys the parked ones. |
| com station | Com Station | Junk Radio | 2x2 | 800 / 720 | 900 / 810 | -40 | barracks | radar: the minimap works while it stands and has power; **Recon**: reveals 6 tiles anywhere for 10 s, reload 2 min; unlocks flak tower, rocket truck and (Coalition) artillery |
| repair station | Repair Depot | Grease Pit | 3x3 | 900 / 810 | 1000 / 900 | -30 | factory | repairs vehicles and helicopters on its pad, 30 hp/s; costs 1/4 of the unit's cost per full repair; units parked on the pad can be sold for 80% |
| cannon tower | Cannon Tower | Thumper Tower | 1x1 | 700 / 630 (in the water **1000 / 930**) | 900 / 810 | -25 | factory | Tower Cannon (85 dmg, 9.4 tiles, ground and ships, splash 16 px); needs power to fire. Bulldozers build it on land; a Support Ship in Constructor mode builds it in the water (on a concrete caisson) |
| flak tower | Flak Tower | Sky Shredder | 1x1 | 600 / 540 | 600 / 540 | -20 | com station | Flak Battery (2 x 24 dmg, 9 tiles, air, splash 16 px); needs power to fire |
| concrete wall | Concrete Wall | Scrap Wall | 1x1 | 30 / 30 | 600 / 540 | 0 | - | blocks ground units (not aircraft); placed as a dragged line of up to 24 segments |
| sea wall | Concrete Sea Wall | Scrap Sea Wall | 1x1 | 70 / 70 | 700 / 630 | 0 | - | water only, built by a Support Ship in Constructor mode (dragged line like the land wall); blocks ships, the enemy can shoot it down |
| science center | Science Center | Tinker Lab | 3x3 | 3000 / 3000 | 1200 / 1080 | -50 | factory | researches the upgrades below; unlocks the heavy tank; research halts while disabled or on low power |
| missile launcher (Coalition only) | Cruise Missile Launcher | - | 2x2 | 2000 / - | 900 / - | -60 | science center | BUY MISSILE (3500 oil, loads 5 min, paused while disabled or on low power), then LAUNCH at any visible spot: Cruise Missile (1300 dmg at the centre, blast 2.5 tiles with falloff, 1100 px/s, cannot be intercepted); destroys a power plant, heliport or repair station in one hit, the main building only loses about 40% |

Every building except the main building can be sold for 80% of the price
paid (a site under construction: 80% of what was spent so far; a foundation
whose construction has not started yet, e.g. a queued one, refunds 100%).
While a refinery's free harvester lives, the harvester's value is kept out of
the refinery's refund (the harvester came with the price). Buildings
with negative power can be disabled. A bulldozer repair from 0 to full costs
35% of the building's price.

### Upgrades

One-time purchases per player, one research at a time per building; a
cancelled research is refunded in full.

| Upgrade | Bought at | Cost | Time | Effect |
|---|---|---|---|---|
| 150mm Cannon (Coalition only) | science center | 2500 | 60 s | +25% damage, +20% range and 15% faster shells for the cannon tower, the heavy tank and the artillery |
| Hollow Point Load (Raiders only) | science center | 1500 | 90 s | the Scrap Crawler's rocket pods do +40 % to heavy and +15 % to medium armour, nothing extra to light |
| Uranium Ammunition (Raiders only) | science center | 1800 | 75 s | +10 % damage for all Raiders machine guns, autocannons and cannons (not rockets) |
| Advanced Artillery Shells (Coalition only) | science center | 2500 | 75 s | unlocks the SHELL button (`/`) on the Artillery: **long-range shells** (+50 % range, -15 % damage, no blast, tighter on sniper marks, mark reach x3) or **blast shells** (+15 % blast damage, +10 % blast radius) |
| Sea Mines (Coalition only) | dock (needs science center) | 3000 | 90 s | unlocks LAY MINE on the Corvette (it carries 3 mines; when they are used up it must sail back to an own Main Dock - RELOAD, `R` - which loads one mine every 2.5 s for 500 oil each, waiting while the oil runs short; Mining module only): mines are invisible to the enemy, blow up as soon as an enemy ship (U-Boats too) comes within 2 tiles, hurt every ship in the blast (up to 260 damage, 3 tiles) and show up under radar detection (main building / Harbor detector) |
| Drill Improvement | science center | 3000 | 45 s | oil rigs on deep oil fields pump 60% more |
| Recon Drop | science center | 800 | 40 s | every Hawk carries one recon scanner box (DROP SCANNER, C), reloaded on a heliport |
| Trophy System (Coalition only) | science center | 3000 | 50 s | fortified heavy tanks and artillery, and the Corvette, Support Ship and Landing Craft (no fortify needed), shoot down an incoming rocket within 1.5 tiles, then reload for 3 s |
| Advanced Medic Training | barracks (needs a science center) | 600 | 30 s | medics heal 60% more per tick and 40% faster; a Coalition Patrol Jeep with 2 medics on board becomes a MedVehicle |
| Special Force Training (Coalition only) | barracks (needs com station) | 2500 | 90 s | every infantry unit moves 10% faster and its weapons reach 10% further (the fortified mortar too) |
| Deck Rocket Launcher (Raiders only) | dock (needs science center) | 3000 | 90 s | the submarine also fires a guided rocket at ground and air targets while it is on the surface |
| Flare Launcher (Raiders only) | airfield | 1000 | 40 s | flares decoy incoming rockets: 2 per Gunship, 1 per Fire Bomber and Vulture Copter, 20 s reload each |
| Napalm (Raiders only) | science center | 1200 | 45 s | fires of Torchers, Barrel Slingers and burning oil rigs do 40% more damage and burn 50% longer |
| Scrap Plating (Raiders only) | science center | 1000 | 40 s | every Raiders bulldozer takes 40% less damage, rams buildings 50% harder and can also ram light vehicles (buggies, jeeps) on order; plated bulldozers carry welded armour plates |

### Fire

Burning fields (Torcher patches, barrel fields, burning oil rigs) damage
everything on the ground inside them every second, own units included, by
armour: infantry 30, light 24, medium 10, heavy 3 (and slowed to 50% speed),
buildings 6, aircraft 0 (per intensity; a patch has 0.6, a barrel field and
a rig 1.0, overlapping fields add up to at most 1.5). Fields fade out when
they expire. Ground units path around burning tiles when a detour exists,
and idle units step out of a fire.

### Damage table (warhead vs armour multiplier)

| Warhead | infantry | light | medium | heavy | building | air |
|---|---|---|---|---|---|---|
| mg | 1 | 0.6 | 0.3 | 0.15 | 0.1 | 0.6 |
| autocannon | 0.8 | 0.9 | 0.6 | 0.35 | 0.3 | 1 |
| cannon | 0.4 | 0.9 | 1 | 0.9 | 0.9 | 0 |
| shellcannon (Rust Hound) | 0.9 | 1 | 0.75 | 0.4 | 0.7 | 0 |
| rocket | 0.3 | 1 | 1 | 1 | 0.7 | 1 |
| flak | 0.5 | 0.6 | 0.4 | 0.2 | 0.2 | 1.5 |
| he (salvo rockets) | 1 | 0.9 | 0.8 | 0.6 | 0.8 | 0 |
| bomb | 0.8 | 1 | 1 | 1 | 1 | 0 |
| sniper | 1 | 0.1 | 0.05 | 0.03 | 0.02 | 0 |
| flame (Torcher) | 1 | 0.45 | 0.25 | 0.12 | 0.9 | 0 |
| fire (burning barrel) | 1 | 0.9 | 0.6 | 0.35 | 0.8 | 0 |
| missile (cruise missile) | 1 | 1 | 0.9 | 0.75 | 1 | 0 |
| ram (bulldozer blade) | 0 | 1 | 0 | 0 | 1 | 0 |
| blast (exploding harvester) | 1 | 1 | 0.85 | 0.65 | 0.8 | 0 |


The AI gets an oil income multiplier of 0.75 on easy, 1.0 on normal and 1.3 on
hard (each computer player by its own difficulty). Otherwise it plays by the same rules and only sees what its units see
(it does know the map layout, so it may build on land it has not explored).

## Editor

One program with two parts: **UNITS** (sections Units, Buildings, Weapons and Upgrades) and **MAPS**.
The menu at the top (NEW, LOAD, SAVE, SAVE AS, DEFAULT, UNDO, REDO, TRY IT) is for the part that is shown.

Start `editor/start.sh` (Linux) or `editor\start.bat` (Windows). The first start installs PySide6
(Qt) into the game's `.venv`; the game itself does not need it. Or by hand:

```
.venv/bin/python -m pip install -r editor/requirements.txt
.venv/bin/python -m editor
```

* The list shows all units, buildings, weapons or upgrades. Double-click a number to change it; every
  value of the chosen entry is on the right. **Every field** also shows those that only have their default.
* Type a number or a change: `+10%`, `-5%`, `*1.2`. Up and Down go in small steps.
* Range and damage belong to the weapon. A unit links to its weapons, and a weapon shows who uses it.
* Changed values are amber and can be reset one by one. **CHANGES** lists all of them. Undo is Ctrl+Z.
* The editor checks everything with the game's own rules and saves only what the game can start with.
* **DEFAULT** goes back to the values the game comes with, for the chosen entry or for everything. **SAVE AS** keeps
  all values in a file of their own (in `~/.wasteland_command/stats`), **LOAD** brings them back. Both can be undone,
  and the game only changes when you press **SAVE**.
* The game uses the new values at its next start. A game built with `--exe` has to be built again.
* Descriptions are plain text: change them too when they name a number.
* An ability needs the game's code behind it, so try a changed one in a game.

### Maps

The **MAPS** page shows the map exactly as the game draws it.

* **NEW** starts from a generated map (type, water, players, seed) or from empty sand; **LOAD** lists your maps
  and those that come with the game (your changes to one of them are saved as your own copy).
* Pick a tool on the left and paint: ground, water, fords, mountains, scenery, plateaus with ramps. Objects are
  starts, oil fields (normal, deep, rich, and sea oil on water), oil barrels, ruins, landmarks, railways and bridges:
  ships pass under a **High bridge**, a **Low bridge** stops them while it stands.
  Click on water for a straight bridge, or drag from bank to bank for one at 45 degrees; LONGEST sets how much water
  it may cross (up to 40 tiles). Roads and railways are dragged as straight lines, also at 45 degrees; a road that comes near a
  bridge is joined to it.
  **Move** drags an object, **Erase** removes objects, scenery, ramps and rails.
* The panel on the right has the tabs **Map** (name, size, small map, check), **Units**, **Buildings** and
  **Landmarks**: choose something in one of the lists, then click on the map. Units and buildings are there from the beginning, for the player you choose above the list
  (the number of the start). Walls are drawn by dragging, oil rigs snap to their
  field, planes start on the player's airfield. What the player's faction does not have is left out in the game.
* **SAVE AS** saves the map under another name; the old one stays.
* **SIZE** (top right) changes the size of the map. The middle stays the middle, and a smaller map loses its edges.
* **Symmetry** 2 or 4 repeats every change on the opposite side or in all four corners, which keeps a map fair.
* Mouse wheel: zoom. Right mouse button or arrow keys: move the map. While you draw or move something,
  a right click or `Esc` cancels it. `[` and `]`: brush size, `R`: turn a
  landmark, `G`: grid.
* **CHECK** lists what is wrong or unfair (no way between two starts, uneven oil, too little room). Click a line to
  go there. You can save at any time, but the game only offers maps with at least two starts.
* **TRY IT** starts the game on the map without saving it.
* In the game, handmade maps are at the end of **Map type** (New Game and multiplayer lobby), marked with ». The map
  sets the size, the water and the number of starts. In multiplayer the host's map is sent to the others.
* Maps are files in `~/.wasteland_command/maps`. Copy one there to use a friend's map.

### Handmade maps

Four maps come with the game, in New Game and in the multiplayer lobby under **Map type** (marked with »):

| Map | Size | Players | |
|---|---|---|---|
| **Rusty Ford** | Small | 2 | A river between the bases: a ford in the middle, a bridge on each side |
| **Crown Mesa** | Medium | 4 | A two-storey mesa in the middle overlooks four rich oil fields |
| **Dead City** | Large | 4 | Street fights in a big ruined city with rich oil in its heart |
| **Iron Strait** | Large | 4 | Two coasts, oil at sea and an island with four high bridges that ships pass under |

## Audio

All audio is **original**. The effects and music are procedurally synthesised
by the game itself, in pure Python (standard library + the pygame-ce mixer, no
numpy). The only audio files are the short spoken radio lines in
`wasteland/assets/voices/`: they were recorded for this project with the open
source speech synthesiser [eSpeak NG](https://github.com/espeak-ng/espeak-ng)
(`tools/make_voices.py`; the audio eSpeak NG produces is not covered by its
GPL licence). There are no downloaded tracks or third-party samples, so the
sound and the music are part of this project and covered by its licence
(AGPL-3.0) - there is nothing else to license.

**Sound effects** (`wasteland/sound.py`): weapons (rifles, machine guns,
autocannons, cannons, artillery, rockets, missiles, bombs, flamethrowers,
burning barrels), vehicle engines and helicopter rotors near the camera (a
short ~2 s burst when a vehicle or helicopter is sent to a new position,
plus take-off and landing - no continuous engine or rotor drone), a laser beep for sniper designations,
spoken radio acknowledgements (four lines each for selecting, moving and
attacking per faction - the Coalition crisp with a roger beep, the Raiders
gruff and crunchy; a new order cuts an old answer short), soldiers' cries,
construction sounds (rivet guns, arc welders, steel plates and chains while a
builder works, a foundation thud when a building is placed, bolts, hydraulics
and a power-up hum when it is finished), UI sounds. Every sound has
several variants with small pitch / volume changes, is panned by its position
on screen, attenuated by distance and mixed with voice limits and a limiter
so big battles never clip.

**Music** (`wasteland/music.py`) - three looping pieces in D Phrygian on a
common 80 BPM grid:

| Piece | Length | Used | Content |
|---|---|---|---|
| Title theme | 96 s | menus, loading | hollow drone, tolling bell, slow chorale, a lonely horn melody, wind and radio static |
| Calm | 144 s | building up your base | breathing drone, an eight-chord pad progression, a sparse glass-bell motif with echoes, a distant machine heartbeat, metal and static |
| Combat | 72 s | fighting near your units or base | industrial drums, bass ostinato, tremolo string clusters and brass swells, layered on top of the calm music |

The game crossfades between calm and combat on its own: shots and explosions
that you can see, and attacks on your own units and buildings, raise the
"combat heat"; the combat layer fades in within a few seconds and fades out
again only when the fighting has been over for a while (from about half a
minute after a skirmish), so it does not flip back and forth.
Under the pause menu the music continues more quietly.

Generating the music takes some CPU time once: on the first start each
piece is composed in a separate low-priority background process, so neither
the menus nor a battle slow down while it runs (the title theme starts after
roughly 10 seconds, the in-game music is ready about 15 seconds later; if no
background process can be started, a paced background thread does the work
more slowly). The result is cached as WAV files (about 27 MB) in
`~/.wasteland_command/music_cache`; later starts play it at once. The cache
is versioned and checksummed - it is safe to delete, and a damaged or
outdated file is simply generated again. The sound effects have a similar
cache in `~/.wasteland_command/cache`.

**Settings** (main menu or pause menu -> SETTINGS): *Effects volume* and
*Music volume* (default 40 %; 0 = "Off" - then no music is generated or
played at all). Both are stored in `settings.json`; older settings files
without the music volume simply use the default. `--no-sound` turns off all
audio.

## Project structure

```
main.py                   entry point (python main.py)
requirements.txt
install.py                installer: venv (default) or --exe build with PyInstaller
tools/make_icon.py        draws the game icon (wasteland/assets/icon/)
editor/                   editor for the stats files and for maps (start.sh / start.bat inside)
install.sh / install.bat  standard installation (Linux / Windows)
start.sh / start.bat      start the game from .venv (installs first if needed)
docs/ARCHITECTURE.md      the module contract (APIs between the modules)
wasteland/
  settings.py             constants (tile size, sidebar, projection, light) + UserSettings
  data.py                 factions, damage table, economy tuning; the fields of every stat
  stats.py                reads the stats files
  assets/stats/           weapons.json, units.json, buildings.json, upgrades.json
  mapgen.py               procedural map generation (GameMap, OilField, Ruin)
  mapfair.py              fairness score of a map: oil, building room, separate ways
  mapthemes.py            map themes and the ways between the bases
  mapscenery.py           dunes, dead forests and wreck fields (slow ground)
  terrain.py              TerrainRenderer: chunk-cached ground, ruins, fog, minimap
  pathfinding.py          A* on the tile grid with connected regions and path smoothing
  entities.py             Entity / Unit / Building / Projectile behaviour
  world.py                World + Player: rules, commands, events, fog, save data
  weather.py              sandstorm schedule and rules (StormMixin, a base of World)
  render3d.py             small software 3D renderer (flat shading, shadows)
  models.py               3D models of every unit and building for both factions
  sprites.py              SpriteBank: cached pre-rendered rotations, shadows, icons
  effects.py              explosions, muzzle flashes, tracers, smoke, wrecks, decals
  stormfx.py              sandstorm haze and blowing sand over the battlefield
  view.py                 WorldRenderer: draws the battlefield and its overlays
  ai.py                   AIController: the computer opponent
  app.py                  App: window, scene stack, main loop, loading, game scene
  camera.py               Camera: scrolling, edge scroll, middle-mouse pan
  hud.py                  Sidebar: minimap, oil, energy, build/production panel
  input.py                selection, commands, placement mode, cursors
  menus.py                title, new game, pause, save/load, settings, game over
  preview.py              New Game map preview: picture of a map + background generation cache
  saveload.py             gzip JSON save games with a version number
  net.py                  multiplayer: encrypted connection, LAN game search, lobby, lockstep turns
  netcrypto.py            X25519 + ChaCha20-Poly1305 in plain Python (no extra dependency)
  multiplayer.py          game browser, lobby, networked game scene, chat and map markers
  sound.py                synthesised sound effects (cached PCM bank, mixing, loops)
  music.py                procedurally composed background music + MusicPlayer
  ui_widgets.py           theme, fonts, buttons, sliders, dropdowns, Scene base class
tests/                    pytest suite (one or more files per module)
```

The simulation runs at a fixed 30 ticks per second and is deterministic for a
given seed. Rendering runs at up to 60 FPS and never changes the world.
Sprites are pre-rendered during the loading screen (about 2 s) and the
terrain is pre-rendered into 512 px chunks, so a frame is mostly blits.
A mid-game frame with about 150 entities at 1280x720 takes about 6 ms for
simulation and rendering together.

## Running the tests

```bash
.venv/bin/python -m pip install pytest
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy .venv/bin/python -m pytest -q
```

(Windows: `.venv\Scripts\python -m pip install pytest`, then
`.venv\Scripts\python -m pytest -q`.)

`tests/conftest.py` sets the dummy video and audio drivers and points
`WASTELAND_HOME` at `tests/.wasteland_home`, so the tests never touch your
real settings or save games. The full suite takes about three minutes. To also run
the slow AI-vs-AI match matrix, set `WASTELAND_SLOW_TESTS=1`.

## License

GNU Affero General Public License v3.0, see [LICENSE](LICENSE).

## Computer opponent: fleet patrols, Recon Outpost, anti-air Longbows

On normal and hard the computer opponent now:

* **patrols with its ships.** When no target at the water is known, its ready
  warships sail a patrol over the enemy's side of their water and attack
  what they find (ships, sea rigs, docks, buildings at the shore). One ship
  stays at the dock when three or more sail. Navies come earlier and are one
  ship bigger; Sea Mines are researched from the first Corvette on.
* **shells marks from the sea.** Corvettes fire at sniper and outpost marks
  in their reach.
* **keeps a Recon Outpost** (Coalition, after Recon Drop): two snipers board
  a Patrol Jeep, it hides a little ahead of the home artillery, fortifies and
  marks targets for artillery strikes. Badly damaged it drives home.
* **deploys Longbows as anti-air.** One (easy), two (normal) or three (hard)
  Longbows fortify next to the base while enemy aircraft are about; one stays
  on guard once the enemy is known to fly, and from about 18 / 11 / 8 minutes in
  any case. Missing ones are trained for the job.
* **flies Fire Bombers and Gunships** (Rust Raiders): it builds the Scrap Airfield
  (from about 20 / 10 / 8 minutes) and keeps one (easy), three (normal) or five (hard)
  Fire Bombers and one Gunship; on normal and hard the bombers come first. All
  bombers that are ready attack together, some with BARRELS and some with a GUN
  RUN, over groups of vehicles and soldiers they can see, oil rigs and other known
  buildings. Gunships attack whoever
  attacks its base, else enemy buildings that are not too well defended
  against aircraft, and go home for repairs when shot up.
* **deploys more artillery** at the front of its base (normal 2, hard 3).

The easy opponent does none of this.

## Mountains, dozer blade and tank destroyer

* **Artillery behind mountains.** Lobbed weapons (artillery, rocket truck, Barrel Slinger) can't fire over a `MOUNTAIN` tile: units don't pick
  targets behind a ridge, and attack orders hold fire. A bombardment of a sniper **mark** is
  the one exception. Direct fire only has the wall rule.
* **Dozer Blade** (Raiders, Science Center, 1000 oil): a steel blade on the front of the
  Scrap Crawler (the tank with the two rocket pods). Shots from the front arc (+-70 degrees) do 60 % less damage.
* **Tank Destroyer Kit** (Coalition, heliport, 1200 oil): Hawks (not the Raiders' Vulture Copter) switch on a heliport
  pad to 10 tank rockets for ground targets (no fire at aircraft, no recon drop). Against a
  sniper-designated target the rockets do 20 % more damage and reach 50 % further.
