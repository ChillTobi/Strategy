"""The Rocket Tank (Coalition, section 35) has no salvo any more: salvo tests use the Raiders'
Screamer Truck, whichever faction the test world's player plays."""


def spawn_screamer(w, pid, x, y):
    p = w.players[pid]
    old = p.faction
    p.faction = "raiders"
    try:
        return w.spawn_unit(pid, "rocket_truck", x, y)
    finally:
        p.faction = old
