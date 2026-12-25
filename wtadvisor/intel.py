"""Known mission sites for Nuclear Escalation, from the community map by majorlier:
https://majorlier.github.io/nuclear-thunder-interactive-map/

That map shows the mission's scripted AI sites, which are the same in every match. It knows
nothing about players or about what has been destroyed. The data is fetched when needed and
only a condensed copy is cached; none of it ships with this package.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .model import Side, Site, Snapshot

SOURCE = "https://majorlier.github.io/nuclear-thunder-interactive-map"
CACHE = Path.home() / ".cache" / "wtadvisor" / "nuclear.json"
FORMAT = 1  # raise when condense() changes

# Each map's mirrored mission has the same sites with the teams swapped, so it is not needed.
MAPS = {"Archipelago": "map_data", "South Eastern City": "map_data_city",
        "Kamchatka": "map_data_kamchatka", "Northern Islands": "map_data_northern_islands"}

KINDS = {  # start of the site's name in the data -> what we call it
    "airfield_main": "main airfield", "airfield": "airfield",
    "fuel_storage": "fuel depot", "ammo_storage": "ammo depot", "base": "vehicle base",
    "long_sam_site": "long-range SAM", "short_sam_site": "medium-range SAM",
    "strongpoint": "strongpoint", "longrange_radar": "early-warning radar",
    "aircraftcarrier": "aircraft carrier", "destroyer": "destroyer", "frigate": "frigate",
    "coastal_battery": "coastal battery", "mlrs": "rocket artillery",
    "tactical_missile_launcher": "ballistic missile launcher"}
# Empty foundations, and escorts standing beside a SAM site that is listed anyway.
SKIPPED = ("longrange_radar_place", "spaa_cover", "sam_cover")
SURFACE_ONLY = re.compile("mlrs|tbm|asm")  # these cannot shoot at aircraft
MATCH_M = 1500


class IntelError(Exception):
    pass


def _kind(name: str) -> str | None:
    stem = re.sub(r"^t\d_", "", name)
    if stem.startswith(SKIPPED):
        return None
    return next((kind for prefix, kind in KINDS.items() if stem.startswith(prefix)), None)


def _anti_air_range(unit: str, specs: dict) -> float:
    if SURFACE_ONLY.search(unit):
        return 0.0
    return max((min(w["ai_maximum"] or 0, w["effective_maximum"] or 0)
                for w in specs.get(unit, {}).get("weapons") or []), default=0.0)


def condense(maps: dict[str, list], specs: dict, presets: list) -> dict:
    """Reduce about 11 MB of source data to positions and anti-aircraft ranges."""
    ranges = {p["id"]: {} for p in presets}
    result = {}
    for map_name, records in maps.items():
        sites, runways = {}, []
        for record in records:
            for runway in record["runways"]:
                (x0, _, z0), (x1, _, z1) = runway["start"], runway["end"]
                runways.append([record["team"], (x0 + x1) / 2, (z0 + z1) / 2])
            kind = _kind(record["name"])
            if kind is None:
                continue
            x, z = record["world_pos"][0], record["world_pos"][2]
            # Vehicles of one battery share a position, so they become one site.
            sites[kind, record["team"], round(x), round(z)] = \
                record["runtime_position_kind"] == "fixed"
            for era, units in record["units_by_era"].items():
                # Which nation holds a site is not known, so keep the longer range.
                reach = max((_anti_air_range(u["name"], specs) for u in units), default=0.0)
                ranges[era][kind] = max(ranges[era].get(kind, 0.0), reach)
        result[map_name] = {"runways": runways,
                            "sites": [[*key, exact] for key, exact in sites.items()]}
    return {"maps": result, "ranges": ranges,
            "eras": [[p["id"], p["label"], *p["rank_range"]] for p in presets]}


def _download(path: str):
    request = urllib.request.Request(f"{SOURCE}/{path}", headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
    return json.loads(body)


def load(cache: Path = CACHE, download=_download) -> dict:
    """The condensed data, refreshed when the site publishes a new version."""
    try:
        cached = json.loads(cache.read_text())
        if cached["format"] != FORMAT:
            cached = None
    except (OSError, ValueError, KeyError):
        cached = None
    try:
        version = download("version.json")["version"]
        if cached and cached["version"] == version:
            return cached
        files = [*(f"{name}.json" for name in MAPS.values()), "unit_specs.json", "presets.json"]
        with ThreadPoolExecutor(4) as pool:
            *maps, specs, presets = pool.map(download, files)
        data = condense(dict(zip(MAPS, maps)), specs, presets["presets"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        if cached:
            return cached
        raise IntelError(f"could not load the Nuclear Escalation data: {error!r}") from error
    data |= {"format": FORMAT, "version": version}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


class Intel:
    """Recognises the map and our side from the airfields the game reports."""

    def __init__(self, data: dict, battle_rating: float):
        self._maps = data["maps"]
        rank = round((battle_rating - 1) * 3)
        eras = data["eras"]
        era = next((e for e in eras if rank <= e[3]), eras[-1])
        self.scenario = era[1]
        self._ranges = data["ranges"][era[0]]
        self._map_id: object = None
        self._found: tuple[str, int] | None = None  # map name, enemy team

    def update(self, snapshot: Snapshot) -> None:
        """Add the enemy's known sites to the snapshot."""
        if snapshot.own is None:
            return
        if snapshot.map_id != self._map_id:
            self._map_id, self._found = snapshot.map_id, None
        if self._found is None:
            self._found = self._recognise(snapshot)
        if self._found is None:
            snapshot.intel_status = "Known sites: map not recognised as Nuclear Escalation"
            return
        name, enemy = self._found
        snapshot.intel_status = f"Known sites: {name}, {self.scenario} scenario"
        west, north = snapshot.map_origin
        snapshot.sites = [Site(kind, x - west, z - north, self._ranges.get(kind, 0.0), exact)
                          for kind, team, x, z, exact in self._maps[name]["sites"]
                          if team == enemy]

    def _recognise(self, snapshot: Snapshot) -> tuple[str, int] | None:
        west, north = snapshot.map_origin
        fields = [(side, x + west, y + north) for side, x, y in snapshot.airfields
                  if side is not Side.UNKNOWN]
        scores = []
        for name, layout in self._maps.items():
            for enemy in (1, 2):
                hits = sum(any((team == enemy) == (side is Side.HOSTILE)
                               and math.hypot(x - rx, z - rz) < MATCH_M
                               for team, rx, rz in layout["runways"])
                           for side, x, z in fields)
                scores.append((hits, name, enemy))
        scores.sort(reverse=True)
        best, runner_up = scores[0], scores[1]
        # Carriers also show as airfields, so not every one has to match.
        if best[0] >= 2 and best[0] * 2 >= len(fields) and best[0] > runner_up[0]:
            return best[1], best[2]
        return None
