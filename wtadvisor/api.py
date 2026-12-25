"""Client and parser for the game's local web server (http://127.0.0.1:8111)."""

from __future__ import annotations

import json
import math
import time
import urllib.request

from .model import Contact, Kind, OwnShip, Side, Snapshot, range_bearing

ENDPOINTS = {"state": "state", "indicators": "indicators",
             "objects": "map_obj.json", "map": "map_info.json"}


class GameError(Exception):
    """The local server did not give a usable answer."""


class Client:
    MAP_EVERY_S = 1.0  # the map's size and name hardly ever change

    def __init__(self, url: str = "http://127.0.0.1:8111", timeout_s: float = 1.0):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self._map: tuple[float, dict] | None = None  # when fetched, answer
        # A system proxy must never be used for localhost.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def map_image(self) -> bytes:
        with self._open(f"{self.url}/map.img", timeout=5) as response:
            return response.read()

    def fetch(self) -> dict:
        """Raw JSON from every endpoint, keyed as in ENDPOINTS."""
        frame, now = {}, time.monotonic()
        for key, path in ENDPOINTS.items():
            if key == "map" and self._map and now - self._map[0] < self.MAP_EVERY_S:
                frame[key] = self._map[1]
                continue
            try:
                with self._open(f"{self.url}/{path}", timeout=self.timeout_s) as response:
                    frame[key] = json.loads(response.read().decode("utf-8", "replace"))
            except (OSError, ValueError) as error:
                raise GameError(f"{self.url}/{path}: {error}") from error
        if not self._map or frame["map"] is not self._map[1]:
            self._map = now, frame["map"]
        return frame


def _side(obj: dict) -> Side:
    """Markers carry only a colour: red hostile; blue ally or green squadmate."""
    rgb = obj.get("color[]")
    if not rgb:
        text = str(obj.get("color", "")).lstrip("#")
        try:
            rgb = [int(text[i:i + 2], 16) for i in (0, 2, 4)]
        except ValueError:
            return Side.UNKNOWN
    r, g, b = rgb[:3]
    if r > 150 and g < 0.5 * r and b < 0.5 * r:
        return Side.HOSTILE
    if max(g, b) > 1.3 * r:
        return Side.FRIENDLY
    return Side.UNKNOWN


def _kind(obj: dict) -> Kind | None:
    category = str(obj.get("type", "")).lower()
    icon = str(obj.get("icon", "")).lower()
    if category == "aircraft" or "helicopter" in category + icon:
        if "helicopter" in category + icon:
            return Kind.HELICOPTER
        if "bomber" in icon:
            return Kind.BOMBER
        if "assault" in icon or "attack" in icon:
            return Kind.ATTACKER
        return Kind.FIGHTER
    if category.startswith("ground"):
        if any(word in icon for word in ("airdef", "spaa", "sam", "aaa")):
            return Kind.AIR_DEFENCE
        return Kind.GROUND
    return None  # airfields, spawn points, capture zones


def _heading(obj: dict) -> float | None:
    dx, dy = obj.get("dx", 0.0), obj.get("dy", 0.0)
    return range_bearing(dx, -dy)[1] if math.hypot(dx, dy) > 1e-6 else None


def parse_frame(frame: dict, time_s: float) -> Snapshot:
    state, indicators, info = frame["state"], frame["indicators"], frame["map"]
    objects = frame["objects"]
    if isinstance(objects, dict):
        objects = objects.get("objects", [])
    if not info.get("valid") or "map_max" not in info or "map_min" not in info:
        return Snapshot(time_s, None, status="not in a battle")
    if indicators.get("army", "air") != "air":
        return Snapshot(time_s, None, status="not in an aircraft (only air vehicles are supported)")

    width = info["map_max"][0] - info["map_min"][0]
    height = info["map_max"][1] - info["map_min"][1]
    map_id = (info.get("map_generation"), width, height)

    def position(obj):  # map y runs downwards
        return obj["x"] * width, -obj["y"] * height

    player, contacts, airfields = None, [], []
    for obj in objects:
        if obj.get("type") == "airfield" and all(k in obj for k in ("sx", "sy", "ex", "ey")):
            middle = {"x": (obj["sx"] + obj["ex"]) / 2, "y": (obj["sy"] + obj["ey"]) / 2}
            airfields.append((_side(obj), *position(middle)))
            continue
        if "x" not in obj or "y" not in obj:
            continue
        if str(obj.get("icon", "")).lower() == "player":
            player = obj
        elif (kind := _kind(obj)) is not None:
            contacts.append(Contact(*position(obj), _side(obj), kind, _heading(obj)))

    if player is None or not state.get("valid"):
        return Snapshot(time_s, None, map_id=map_id, status="no player aircraft on the map")

    heading = _heading(player)
    if heading is None:
        heading = indicators.get("compass")
    if heading is None:
        return Snapshot(time_s, None, map_id=map_id, status="own heading unavailable")
    fuel, full = state.get("Mfuel, kg"), state.get("Mfuel0, kg")
    own = OwnShip(*position(player), heading_deg=heading,
                  speed_ms=state.get("TAS, km/h", 0.0) / 3.6,
                  ias_kmh=state.get("IAS, km/h", 0.0),
                  altitude_m=state.get("H, m", 0.0),
                  fuel_kg=fuel,
                  fuel_fraction=fuel / full if fuel is not None and full else None)
    return Snapshot(time_s, own, contacts, map_id=map_id, map_size=(width, height),
                    map_origin=(info["map_min"][0], info["map_max"][1]), airfields=airfields)
