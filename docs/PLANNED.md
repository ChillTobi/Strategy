# Planned features

Ideas that were discussed and saved for later. Nothing here is built yet.

## Online multiplayer through a relay server

**Goal:** play over the internet without port forwarding or a VPN.

**Today** (`docs/ARCHITECTURE.md`, section 81): one player hosts, the others connect directly to
TCP port 47623. The battle runs in lockstep on every computer and only commands are sent. This
works on the local network, over a VPN, or when the host forwards the port.

**Decision:** a small relay server, not a dedicated game server.
- Host and guests all connect *out* to the relay, so no router has to be changed.
- The relay only passes frames on and runs no battle, so one small rented server is enough for
  many games.
- The encryption stays between the players; the relay cannot read chat or commands.
- LAN play stays as it is.

**To build**
1. The relay program (standard library only, like `net.py`): rooms with a short join code, a list
   of public games, limits against abuse (rooms, connections, traffic, idle time).
2. `net.py`: `HostSession` / `ClientSession` over a relay connection as well as a direct one.
3. Multiplayer menu: "Host online", "Join with code", list of public games, relay address in the
   settings.
4. Reconnecting after a short dropout (today a lost player is replaced by a computer player).
5. A game version check with a clear message (today only the protocol number `PROTO` exists).
6. A setup guide for the server, and tests with several game copies on one machine.

**Needs from the owner:** a rented server for the relay, and a test over the real internet.

**Not solved by a relay**
- The game still depends on the host's computer; handing the host role over is a separate step.
- Every computer knows the whole map, so a modified game could reveal it. Only an authoritative
  dedicated server that hides this could prevent it, at the cost of rebuilding much of the
  multiplayer.
