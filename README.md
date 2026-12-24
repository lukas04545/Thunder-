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
