"""The settings a user can change while the advisor runs, and where they are saved."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .engine import Settings

SAVED = Path.home() / ".cache" / "wtadvisor" / "settings.json"
RATINGS = [round(1 + rank / 3, 1) for rank in range(23, 42)]  # 8.7 to 14.7

# "live" settings do nothing in a demo or replay. The page builds its form from this list.
SPEC = [
    {"key": "polls_per_s", "group": "Speed", "label": "Game updates", "unit": "per second",
     "min": 1, "max": 30, "step": 1, "default": 10, "live": True},
    {"key": "scopes_per_s", "group": "Speed", "label": "RWR and radar readings",
     "unit": "per second", "min": 1, "max": 10, "step": 1, "default": 5, "live": True,
     "help": "Uses the most CPU. Lower it if the game stutters."},
    {"key": "scopes", "group": "RWR and radar", "label": "Read them from the screen",
     "default": False, "live": True,
     "help": "Not covered by what Gaijin has said about the API. Ask support before online use."},
    {"key": "rwr_hold_s", "group": "RWR and radar", "label": "Keep a signal after its last ping",
     "unit": "s", "min": 0.2, "max": 5, "step": 0.1, "default": 1},
    {"key": "match_map", "group": "Map", "label": "Match the in-game map", "default": False,
     "live": True, "help": "When you open the map in game, this map shows the same area. "
     "Reads your screen, so ask support before online use."},
    {"key": "overlay", "group": "Map", "label": "Draw over the in-game map", "default": False,
     "live": True, "help": "Marks are drawn on top of the game while its map is open. Gaijin staff "
     "called showing enemy markers a fine line, and this goes furthest: ask support first."},
    {"key": "nuclear", "group": "Nuclear Escalation", "label": "Show known enemy sites",
     "default": False,
     "help": "Shows targets nobody has spotted. Ask Gaijin support before online use."},
    {"key": "battle_rating", "group": "Nuclear Escalation", "label": "Top battle rating of the match",
     "choices": [[r, f"{r:.1f}"] for r in RATINGS], "default": 13.0},
    {"key": "role", "group": "Advice", "label": "Suggest targets",
     "choices": [["any", "Air and ground"], ["air", "Air only"], ["ground", "Ground only"]],
     "default": "any"},
    {"key": "engage_km", "group": "Advice", "label": "Prefer targets within", "unit": "km",
     "min": 3, "max": 60, "step": 1, "default": 12},
    {"key": "caution_pct", "group": "Advice", "label": "Say CAUTION from", "unit": "% risk",
     "min": 10, "max": 90, "step": 5, "default": 35},
    {"key": "defend_pct", "group": "Advice", "label": "Say DEFEND from", "unit": "% risk",
     "min": 20, "max": 95, "step": 5, "default": 65},
    {"key": "low_fuel_minutes", "group": "Advice", "label": "Warn when fuel is below",
     "unit": "min", "min": 1, "max": 30, "step": 1, "default": 5},
]
_BY_KEY = {item["key"]: item for item in SPEC}


def _check(item: dict, value):
    """The value in its proper type, or ValueError."""
    if "choices" in item:
        for choice, _ in item["choices"]:
            if value == choice:
                return choice
    elif isinstance(item["default"], bool):
        if isinstance(value, bool):
            return value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if item["min"] <= value <= item["max"]:
            return value
    raise ValueError(f"{item['key']}: {value!r} is not allowed")


class Options:
    def __init__(self, path: Path | None = None):
        """With a path, start from the settings saved there and save changes to it."""
        self.values = {item["key"]: item["default"] for item in SPEC}
        self.notes: dict[str, str] = {}  # shown beside a setting, such as why it cannot work
        self._path = path
        try:
            saved = json.loads(path.read_text()) if path else {}
        except (OSError, ValueError):
            saved = {}
        for key, value in saved.items() if isinstance(saved, dict) else ():
            try:
                self.values[key] = _check(_BY_KEY[key], value)
            except (KeyError, ValueError):
                pass  # from another version: keep the default

    def __getitem__(self, key: str):
        return self.values[key]

    def update(self, changes: dict) -> None:
        """Apply and save all of the changes, or raise ValueError and apply none."""
        if not isinstance(changes, dict) or not changes.keys() <= _BY_KEY.keys():
            raise ValueError("unknown setting")
        self.values = self.values | {k: _check(_BY_KEY[k], v) for k, v in changes.items()}
        self.save()

    def reset(self) -> None:
        self.update({item["key"]: item["default"] for item in SPEC})

    def save(self) -> None:
        if self._path:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._path.write_text(json.dumps(self.values, indent=2))
            except OSError:
                pass  # they still apply until the advisor stops

    def engine_settings(self) -> Settings:
        v = self.values
        return replace(Settings.for_role(v["role"]), engage_range=v["engage_km"] * 1000,
                       caution_risk=v["caution_pct"] / 100, defend_risk=v["defend_pct"] / 100,
                       low_fuel_minutes=v["low_fuel_minutes"], rwr_hold_s=v["rwr_hold_s"])
