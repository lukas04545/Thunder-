"""Runs the engine with settings that can change at any moment."""

from __future__ import annotations

import subprocess
import sys
import time
from collections import deque

from .api import Client, GameError, parse_frame
from .engine import Advice, Engine
from .model import Emitter, RadarHit, Snapshot
from .options import Options

NEEDS = "Reading the screen needs: pip install numpy mss opencv-python"


def auto_reader():
    try:
        from .autoscope import AutoReader
    except ImportError as error:
        raise SystemExit(NEEDS) from error
    return AutoReader()


def snapshot_from(frame: dict, intel=None) -> Snapshot:
    snapshot = parse_frame(frame, frame["t"])
    snapshot.emitters = [Emitter(*e) if isinstance(e, list) else Emitter(e)
                         for e in frame.get("emitters", [])]
    snapshot.radar = [RadarHit(*hit) for hit in frame.get("radar", [])]
    snapshot.tracked_by = frame.get("tracked_by", [])
    snapshot.scope_status = frame.get("scope_status", "")
    if intel:
        intel.update(snapshot)
    return snapshot


class Session:
    def __init__(self, options: Options, scope_config: str | None = None, strict: bool = False):
        """`strict` ends the program when a setting cannot work, instead of noting why."""
        self.options = options
        self.engine = Engine()
        self._scope_config = scope_config
        self._strict = strict
        self._intel = None
        self._applied: dict = {}
        self._reader, self._scopes_on = None, False
        self.page_url: str | None = None  # where the overlay gets its data
        self._watcher, self._overlay, self._overlay_problem = None, None, ""
        self._map_wanted = False, False  # match the page, draw the overlay
        self._map_changes: deque = deque()

    def _failed(self, key: str, reason: str) -> None:
        if self._strict:
            raise SystemExit(reason)
        self.options.notes[key] = f"{reason}. Switch this off and on to try again."

    def _apply(self) -> None:
        values = self.options.values
        if values == self._applied:
            return
        self.engine.settings = self.options.engine_settings()
        wanted = values["nuclear"], values["battle_rating"]
        if wanted != (self._applied.get("nuclear"), self._applied.get("battle_rating")):
            self.options.notes.pop("nuclear", None)
            self._intel = self._load_intel(values["battle_rating"]) if values["nuclear"] else None
        self._applied = dict(values)

    def _load_intel(self, battle_rating: float):
        from .intel import Intel, IntelError, load
        try:
            return Intel(load(), battle_rating)
        except IntelError as error:
            self._failed("nuclear", str(error))
            return None

    def advise(self, frame: dict) -> tuple[Snapshot, Advice | None]:
        self._apply()
        snapshot = snapshot_from(frame, self._intel)
        return snapshot, self.engine.update(snapshot)

    # --- Live data ---------------------------------------------------------------------

    def _switch_scopes(self) -> None:
        if self.options["scopes"] == self._scopes_on:
            return
        self._scopes_on = self.options["scopes"]
        self.options.notes.pop("scopes", None)
        self._reader = None
        if self._scopes_on:
            try:
                if self._scope_config:
                    from .scopes import ScopeReader
                    self._reader = ScopeReader(self._scope_config)
                else:
                    self._reader = auto_reader()
            except ImportError:
                self._failed("scopes", NEEDS)
            except (SystemExit, OSError, ValueError, KeyError) as error:
                self._failed("scopes", str(error))

    def _switch_map(self, client: Client) -> None:
        """Start or stop map matching and the overlay, which depends on it."""
        wanted = self.options["match_map"], self.options["overlay"]
        if wanted != self._map_wanted:
            before, self._map_wanted = self._map_wanted, wanted
            if any(wanted) != any(before):
                if self._watcher:
                    self._watcher.close()
                self._watcher = None
                if any(wanted):
                    try:
                        from .gamemap import MapWatcher
                        self._watcher = MapWatcher(client.map_image)
                    except ImportError:
                        pass
            if wanted[1] != before[1]:
                self._stop_overlay()
                if wanted[1] and self._watcher and self.page_url:
                    self._overlay = subprocess.Popen(
                        [sys.executable, "-m", "wtadvisor.overlay", self.page_url],
                        stderr=subprocess.PIPE, text=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        problem = self._watcher.problem if self._watcher else NEEDS
        self.options.notes["match_map"] = problem if wanted[0] else ""
        if wanted[1] and self._overlay and self._overlay.poll() is not None:
            if self._overlay.stderr:
                reason = self._overlay.stderr.read().strip().splitlines()
                self._overlay.stderr.close()
                self._overlay.stderr = None
                self._overlay_problem = (f"The overlay stopped: {reason[-1] if reason else 'closed'}. "
                                         "Switch this off and on to try again.")
            problem = self._overlay_problem
        self.options.notes["overlay"] = problem if wanted[1] else ""

    def _stop_overlay(self) -> None:
        if self._overlay and self._overlay.poll() is None:
            self._overlay.terminate()
        self._overlay = None

    def close(self) -> None:
        self._stop_overlay()
        if self._watcher:
            self._watcher.close()

    def page_extras(self) -> dict:
        """The part of the map open in game, for the page and for the overlay."""
        place = self._watcher.place if self._watcher else None
        return {"matching": self._map_wanted[0],
                "gameMap": place.view if place and self._map_wanted[0] else None,
                "overlay": {"view": place.view, "box": place.box}
                if place and self._map_wanted[1] else None}

    def scope_image(self) -> bytes | None:
        """A picture of what the automatic reader last saw and found."""
        last = getattr(self._reader, "last", None)
        if last is None:
            return None
        from .autoscope import picture
        return picture(*last)

    def _read_scopes(self) -> dict:
        reading = self._reader.read()
        if self._scope_config:
            (emitters, hits), data = reading, {}
        else:
            emitters, hits = reading.emitters, reading.radar
            data = {"tracked_by": reading.tracked_by, "scope_status": reading.status}
        return data | {"emitters": [[e.relative_deg, e.label] for e in emitters],
                       "radar": [[h.relative_deg, h.range_m, h.kind] for h in hits]}

    def _note_rate(self, now: float, changed: bool) -> None:
        window = 5.0
        if changed:
            self._map_changes.append(now)
        while self._map_changes and now - self._map_changes[0] > window:
            self._map_changes.popleft()
        self.options.notes["polls_per_s"] = (
            f"The game's map changed {len(self._map_changes) / window:.1f} times a second over the "
            "last 5 seconds. Asking much faster than that gains nothing.")

    def live_frames(self, client: Client):
        """Raw frames for as long as anyone asks, at the current speed settings."""
        scope_data, scopes_at, objects = {}, float("-inf"), None
        while True:
            started = time.monotonic()
            self._switch_scopes()
            self._switch_map(client)
            if not self._reader:
                scope_data = {}
            try:
                frame = client.fetch()
            except GameError as error:
                yield {"error": str(error)}
            else:
                frame["t"] = started
                self._note_rate(started, objects is not None and frame["objects"] != objects)
                objects = frame["objects"]
                if self._watcher and frame["map"].get("valid"):
                    self._watcher.playing(str([frame["map"].get(k) for k in ("map_generation", "map_min", "map_max")]))
                # Allow for the loop's own jitter, or a reading would slip to the next poll.
                if self._reader and started - scopes_at >= 1 / self.options["scopes_per_s"] - 0.01:
                    scopes_at, scope_data = started, self._read_scopes()
                yield frame | scope_data
            time.sleep(max(0.0, 1 / self.options["polls_per_s"] - (time.monotonic() - started)))
