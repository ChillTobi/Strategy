"""Move cursor for ships: water is a valid destination for a ship (it showed
the "not movable" cursor there), land is not; ground units are unchanged."""
from test_v30_bridge_ui import bank, game  # noqa: F401
from wasteland.mapgen import BRIDGE, WATER
from wasteland.settings import TILE


def _explore_all(w):
    p = w.players[0]
    for i in range(len(p.explored)):
        p.explored[i] = 1


def test_ships_get_the_move_cursor_on_water(game):
    g = game.top
    w = g.world
    inp = g.input
    m = w.map
    _explore_all(w)
    wet = [(tx, ty) for ty in range(m.height) for tx in range(m.width)
           if m.tile(tx, ty) == WATER and not m.ship_blocked(tx, ty)]
    dry = [(tx, ty) for ty in range(m.height) for tx in range(m.width)
           if m.tile(tx, ty) not in (WATER, BRIDGE) and m.ground_passable(tx, ty)]
    assert wet and dry
    sx, sy = wet[len(wet) // 2]
    ship = w.spawn_unit(0, "oil_tanker", (sx + 0.5) * TILE, (sy + 0.5) * TILE)
    tank = w.spawn_unit(0, "heavy", (dry[0][0] + 0.5) * TILE, (dry[0][1] + 0.5) * TILE)
    try:
        def kind(t):
            return inp._command_kind(None, (t[0] + 0.5) * TILE, (t[1] + 0.5) * TILE)
        far_wet = max(wet, key=lambda t: abs(t[0] - sx) + abs(t[1] - sy))
        far_dry = dry[len(dry) // 2]
        inp.selection = {ship.id}
        assert kind(far_wet) == "move"
        assert kind(far_dry) == "invalid"
        inp.selection = {tank.id}
        assert kind(far_wet) == "invalid"
        assert kind(far_dry) == "move"
        # mixed selection: wherever one of them can go
        inp.selection = {ship.id, tank.id}
        assert kind(far_wet) == "move" and kind(far_dry) == "move"
        # under a bridge: a high deck lets ships through, a low one does not
        for bd in m.bridges:
            t = bd.tiles[len(bd.tiles) // 2]
            inp.selection = {ship.id}
            assert kind(t) == ("move" if bd.high else "invalid"), bd.id
    finally:
        inp.selection = set()
        w.kill(ship)
        w.kill(tank)
