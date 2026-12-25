"""Shared types. Positions are metres (east, north); bearings are degrees, 0 = north."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum


class Side(Enum):
    HOSTILE = "hostile"
    FRIENDLY = "friendly"
    UNKNOWN = "unknown"


class Kind(Enum):
    FIGHTER = "fighter"
    BOMBER = "bomber"
    ATTACKER = "attacker"
    HELICOPTER = "helicopter"
    AIR_DEFENCE = "air defence"
    GROUND = "ground"

    @property
    def airborne(self) -> bool:
        return self in (Kind.FIGHTER, Kind.BOMBER, Kind.ATTACKER, Kind.HELICOPTER)


@dataclass(frozen=True)
class OwnShip:
    east: float
    north: float
    heading_deg: float
    speed_ms: float
    ias_kmh: float
    altitude_m: float  # above sea level, not above ground
    fuel_kg: float | None = None
    fuel_fraction: float | None = None  # of a full tank, not of the fuel taken

    @property
    def velocity(self) -> tuple[float, float]:
        h = math.radians(self.heading_deg)
        return self.speed_ms * math.sin(h), self.speed_ms * math.cos(h)


@dataclass(frozen=True)
class Contact:
    """One map marker. The map gives no altitude and no identity."""
    east: float
    north: float
    side: Side
    kind: Kind
    heading_deg: float | None = None


@dataclass(frozen=True)
class Emitter:
    """An RWR symbol: a direction relative to our nose, and its text if that was read."""
    relative_deg: float
    label: str = ""

    @property
    def source(self) -> str:
        """What sent it: "missile", "naval", "aircraft", "SAM", or "" when not known."""
        if self.label in ("MSL", "NVL"):
            return {"MSL": "missile", "NVL": "naval"}[self.label]
        if re.fullmatch(r"(M|SU)\d\d", self.label):  # M29 is a MiG-29
            return "aircraft"
        return "SAM" if re.fullmatch(r"SA\d+", self.label) else ""

    @property
    def description(self) -> str:
        known = {"missile": "Missile", "naval": "Naval radar", "aircraft": "Aircraft radar",
                 "SAM": "SAM radar"}.get(self.source, "RWR emitter")
        return f"{known} ({self.label})" if self.label.strip("?") else known


@dataclass(frozen=True)
class RadarHit:
    relative_deg: float
    range_m: float
    kind: str = ""  # "aircraft" or "missile", from its symbol

    @property
    def description(self) -> str:
        where = f"{self.range_m / 1000:.1f} km"
        if self.kind == "missile":
            return f"Missile on your radar, {where} (could be your own)"
        return f"Radar contact, {where}: identify before firing"


@dataclass(frozen=True)
class Site:
    """An enemy site known from the mission layout, not from being seen."""
    kind: str
    east: float
    north: float
    threat_range_m: float  # anti-aircraft reach, 0 for none
    exact: bool            # False: it moves, or spawns at random around this point


@dataclass
class Snapshot:
    time_s: float
    own: OwnShip | None
    contacts: list[Contact] = field(default_factory=list)
    emitters: list[Emitter] = field(default_factory=list)
    radar: list[RadarHit] = field(default_factory=list)
    map_id: object = None
    map_size: tuple[float, float] | None = None
    map_origin: tuple[float, float] = (0.0, 0.0)  # world coordinates of the top left corner
    airfields: list[tuple[Side, float, float]] = field(default_factory=list)
    sites: list[Site] = field(default_factory=list)
    intel_status: str = ""
    tracked_by: list[str] = field(default_factory=list)  # "air", "SAM": lit RWR lamps
    scope_status: str = ""
    status: str = ""  # why `own` is missing


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def range_bearing(east: float, north: float) -> tuple[float, float]:
    return math.hypot(east, north), math.degrees(math.atan2(east, north)) % 360.0
