"""A scripted battle in the game's own JSON format, for running without the game."""

from __future__ import annotations

import math

from .model import range_bearing, wrap180

SIZE_M = 65536
RED, BLUE = [250, 12, 0], [23, 77, 255]


def frames(duration_s: float = 90, dt: float = 0.5):
    """Yields recorded-style frames. We fly north; a fighter comes in, others wander."""
    movers = [  # icon, colour, east, north, heading, speed
        ["Fighter", RED, 3000, 32000, 186, 300],
        ["Bomber", RED, -4000, 9000, 340, 150],
        ["Fighter", BLUE, -2000, -1500, 0, 240],
    ]
    for tick in range(int(duration_s / dt)):
        t = tick * dt
        own_north = 250 * t
        objects = [_marker("aircraft", "Player", [250, 200, 30], 0, own_north, 0),
                   _marker("ground_model", "Airdefence", RED, 9000, 26000)]
        emitters, radar = [], []
        for icon, colour, east, north, heading, speed in movers:
            h = math.radians(heading)
            e, n = east + speed * t * math.sin(h), north + speed * t * math.cos(h)
            objects.append(_marker("aircraft", icon, colour, e, n, heading))
            distance, bearing = range_bearing(e, n - own_north)
            relative = wrap180(bearing)
            if colour is RED and icon == "Fighter" and distance < 25000 and abs(relative) < 90:
                emitters.append(relative)
            if abs(relative) < 60 and distance < 20000:
                radar.append([relative, distance])
        yield {"t": t, "emitters": emitters, "radar": radar,
               "state": {"valid": True, "H, m": 4000, "TAS, km/h": 900, "IAS, km/h": 720,
                         "Mfuel, kg": 2000 - 5 * t, "Mfuel0, kg": 3200},
               "indicators": {"valid": True, "army": "air", "type": "demo"},
               "map": {"valid": True, "map_generation": 1,
                       "map_min": [-SIZE_M / 2, -SIZE_M / 2], "map_max": [SIZE_M / 2, SIZE_M / 2]},
               "objects": objects}


def _marker(category, icon, colour, east, north, heading=None):
    marker = {"type": category, "icon": icon, "color[]": colour,
              "x": 0.5 + east / SIZE_M, "y": 0.5 - north / SIZE_M}
    if heading is not None:
        h = math.radians(heading)
        marker |= {"dx": math.sin(h), "dy": -math.cos(h)}
    return marker
