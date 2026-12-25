# flightlab

A Python environment for JSBSim's F-16, with an autopilot that holds altitude,
heading and speed, flies waypoints and aerobatics, and recovers from stalls,
dives and terrain.

## Setup

    pip install -e ".[dev]"
    pytest -n 4

## Demos

    python -m flightlab hold        # also: waypoints loop roll immelmann recover
    python -m flightlab loop --csv logs/loop.csv

## Use

```python
from flightlab import Aircraft, Autopilot, InitialConditions

aircraft = Aircraft(InitialConditions(altitude_ft=15000, airspeed_kt=350))
autopilot = Autopilot(dt=1/60)
for _ in range(60 * 60):
    controls = autopilot.hold(aircraft.state, altitude_ft=18000,
                              heading_deg=90, airspeed_kt=400)
    aircraft.step(controls, dt=1/60)
```

| File | Contents |
|---|---|
| `sim.py` | `Aircraft` (reset/step), `State`, `Controls`, `InitialConditions` |
| `autopilot.py` | Control loops and automatic recovery |
| `navigation.py` | `Waypoint`, `WaypointFollower` |
| `maneuvers.py` | `Loop`, `AileronRoll`, `Immelmann` |

## Notes

- Airspeeds are calibrated knots. `heading_deg` in `hold()` is ground track, so
  wind drift is corrected.
- Throttle 0.5 is full dry thrust; above that is afterburner.
- The gains are tuned to JSBSim's bundled `f16`. Another aircraft model needs new
  values for `_g_per_stick` and `FULL_ROLL_RATE`.
- Terrain is JSBSim's default smooth Earth at sea level. The recovery logic uses
  only the height directly below, so it does not look ahead for rising ground.

# wtadvisor

A read-only advisor for War Thunder air battles. It rates each hostile on the map as a
threat and as a target, gives its reasons, and recommends defend, caution or engage. It
never sends input to the game.

    python -m wtadvisor demo                         # simulated battle, no game needed
    python -m wtadvisor live                         # while in a battle; --role air|ground
    python -m wtadvisor live --record logs/a.jsonl   # then: python -m wtadvisor replay logs/a.jsonl

Add `--gui` to any of these for a map in the browser: scroll to zoom. It opens
http://127.0.0.1:8112, reachable only from the same PC. A demo or replay has a plain grid,
because the map picture comes from the running game.

The page's **Settings** button changes polling speed, RWR and radar reading, how long a signal
is kept, Nuclear Escalation sites, target type and the warning levels while you fly. They are
saved for the next `--gui` run; options given on the command line win for that run.

It asks the game for data 10 times a second and reads the scopes 5 times a second.
`python -m wtadvisor rate` measures how often the game's data really changes; adjust with
`live --polls 20`.

Run it on the PC that runs the game. `live` needs only Python unless it reads the screen.

### Matching the in-game map

Turn on **Match the in-game map** in Settings (needs `pip install numpy mss opencv-python`).
While the game's full-screen map is open, the page shows the same area and follows its zoom
and panning; when it closes, the page returns to its own view. Zooming the page yourself takes
over until the map is next opened.

The game does not report this, so the screen is compared with the map picture from the local
API. It only looks while War Thunder is the window in front, needs a borderless window, and
ignores the minimap. Very high zoom on a small map window may not be recognised.

**Draw over the in-game map** puts the marks on the game's own map instead, or as well: known
sites with SAM reach, RWR directions, radar contacts, and rings around the suggested target
and top threat. It is a see-through window that passes clicks to the game, appears only while
the map is open, and hides while you zoom or pan until the map holds still.

## Where the data comes from

| Source | Gives | Does not give |
|---|---|---|
| Local API, port 8111 | Your flight data; map markers with type, side and heading | Radar, RWR, enemy altitude or identity |
| `--scopes` (reads your screen) | RWR directions and tracking lamps; radar azimuth and range | Launches the RWR does not show as `MSL` |

Only markers the game shows you exist here. Modes that hide enemies on the map leave
little to work with. **CLEAR does not mean safe**, and a launch warning always overrides
this tool.

## Nuclear Escalation: known sites

    python -m wtadvisor live --gui --nuclear 13.0    # the match's top battle rating

Adds the enemy's scripted sites (depots, bases, SAMs, ships and so on) from
[majorlier's interactive map](https://majorlier.github.io/nuclear-thunder-interactive-map/),
even if nobody has spotted them. The map and your side are recognised from the airfields the
game reports. The data is downloaded on first use and cached; it refreshes when that site
publishes a new version.

- These are mission positions, **not live ones**: a site may already be destroyed. Players
  are never included.
- Ships move and mobile launchers spawn at random, so theirs are approximate.
- SAM ranges use the longer of the two nations' systems. BR selects the scenario.

## Reading radar and RWR

    pip install numpy mss opencv-python
    python -m wtadvisor detect                 # test: switch to the game within 5 seconds
    python -m wtadvisor live --gui --scopes

Both displays are found on the screen automatically, and the radar's range and angle limits
are read from its labels, so changing range in flight is fine. `detect` saves
`logs/scopes_found.png` with everything it found marked; it also takes a screenshot file.

It needs a borderless window, third-person view, green symbols, a round RWR and the
rectangular radar panel. It reads:

- RWR: the direction and text of each symbol, and the AI TRK and SAM TRK lamps. `MSL`
  (missile) means DEFEND at once, `NVL` is matched only to ships, and `M29` and the like only
  to aircraft. Letters not seen in a screenshot yet are read as `?`. Symbols
  blink, so each is kept for 1 second after it was last seen (adjustable in Settings).
- Radar: azimuth and range of each aircraft and missile symbol. Other marks are ignored as
  clutter. Not friend or foe, and a missile may be your own.

A symbol under the sweep bar or touching a cursor bar is missed until they separate.

Settings shows a live picture of what it sees, with everything it found marked.

`MSL` was tested with letters taken from other words, not a real missile warning. The lamps
have only been seen unlit, and the digits 6 and 8 were inferred from the others, so
check those first. For other displays, set the areas by hand: copy `scopes.example.json` to
`scopes.json`, set each `region` (`[left, top, width, height]`), `colour`, `half_angle_deg` and
`range_km`, run `python -m wtadvisor calibrate scopes.json` with both displays empty, then use
`--scopes scopes.json`.

## Fair play

Gaijin staff have described tools using port 8111 data as acceptable on the forum, but have
called displaying enemy markers a fine line. Reading the screen goes beyond the API. Check the
current rules or ask support first, especially about `--scopes` and map matching. The safest
place for the output is its own window; the overlay option goes furthest beyond what they
have commented on.

## Fuel

Minutes left are estimated from how fast the fuel weight falls, so they appear after at
least 20 seconds and lag throttle changes. A warning appears below 5 minutes
(adjustable in Settings).

## Tuning

The page's settings cover the common ones. The other weights and ranges are in `Settings` in `wtadvisor/engine.py`. They are hand-picked
starting points, not measured from battles; scores are for ranking, not probabilities.
