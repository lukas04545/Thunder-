"""Waypoint following on top of Autopilot.hold()."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .autopilot import Autopilot
from .sim import FT_PER_NM, G_FPS2, Controls, State, wrap180


@dataclass(frozen=True)
class Waypoint:
    lat_deg: float
    lon_deg: float
    altitude_ft: float
    airspeed_kt: float = 350.0


def range_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Great-circle distance (nm) and initial true bearing (deg)."""
    a1, a2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    h = math.sin((a2 - a1) / 2) ** 2 + math.cos(a1) * math.cos(a2) * math.sin(dlon / 2) ** 2
    distance = 2 * 3440.065 * math.asin(min(1.0, math.sqrt(h)))
    y = math.sin(dlon) * math.cos(a2)
    x = math.cos(a1) * math.sin(a2) - math.sin(a1) * math.cos(a2) * math.cos(dlon)
    return distance, math.degrees(math.atan2(y, x)) % 360.0


class WaypointFollower:
    """Fly waypoints in order, then keep circling back to the last one."""

    def __init__(self, autopilot: Autopilot, route: Sequence[Waypoint],
                 capture_nm: float = 0.5):
        if not route:
            raise ValueError("route must contain at least one waypoint")
        self.autopilot = autopilot
        self.route = list(route)
        self.capture_nm = capture_nm
        self.index = 0  # number of waypoints reached
        self._extending = False

    @property
    def done(self) -> bool:
        return self.index >= len(self.route)

    def update(self, s: State) -> Controls:
        if not self.done:
            wp = self.route[self.index]
            distance, bearing = range_bearing(s.lat_deg, s.lon_deg, wp.lat_deg, wp.lon_deg)
            if distance <= self.capture_nm:
                self.index += 1
        wp = self.route[min(self.index, len(self.route) - 1)]
        distance, bearing = range_bearing(s.lat_deg, s.lon_deg, wp.lat_deg, wp.lon_deg)

        # A waypoint inside the turning circle can never be reached by turning
        # toward it, so extend straight ahead until there is room. The larger
        # radius for resuming the turn stops this from chattering.
        bank = math.radians(self.autopilot.max_bank_deg)
        radius_nm = s.speed_fps ** 2 / (G_FPS2 * math.tan(bank)) / FT_PER_NM
        chord = 2 * radius_nm * abs(math.sin(math.radians(wrap180(bearing - s.track_deg))))
        self._extending = distance < chord * (1.4 if self._extending else 1.0)
        if self._extending and distance > self.capture_nm:
            bearing = s.track_deg
        return self.autopilot.hold(s, wp.altitude_ft, bearing, wp.airspeed_kt)
