"""Serves the browser view on this machine only."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from .engine import Advice, Assessment, clock
from .model import Snapshot
from .options import SPEC, Options

PAGE = Path(__file__).with_name("page.html")


def to_json(snapshot: Snapshot, advice: Advice | None) -> dict:
    """What the page draws. Positions are metres right of and below the map's top left."""
    if advice is None:
        return {"status": snapshot.status}
    own = snapshot.own

    def contact(a: Assessment) -> dict:
        t = a.track
        return {"id": t.id, "x": a.east, "y": -a.north, "side": t.side.value,
                "kind": t.kind.value, "air": t.kind.airborne, "heading": t.heading_deg,
                "age": a.age_s, "emitting": a.emitting, "onRadar": a.on_radar,
                "clock": clock(a.relative_deg), "risk": a.risk, "riskReasons": a.risk_reasons,
                "score": a.score, "scoreReasons": a.score_reasons}

    return {"posture": advice.posture, "risk": advice.risk, "action": advice.action,
            "warnings": advice.warnings, "fuelMinutes": advice.fuel_minutes,
            "own": {"x": own.east, "y": -own.north, "heading": own.heading_deg,
                    "ias": own.ias_kmh, "altitude": own.altitude_m},
            "mapSize": snapshot.map_size, "mapId": str(snapshot.map_id),
            "contacts": [contact(a) for a in advice.contacts],
            "threats": [a.track.id for a in advice.threats],
            "targets": [a.track.id for a in advice.targets],
            "scopes": snapshot.scope_status, "intel": snapshot.intel_status,
            "sites": [{"x": a.site.east, "y": -a.site.north, "kind": a.site.kind,
                       "reach": a.site.threat_range_m, "exact": a.site.exact,
                       "inReach": a.in_reach, "emitting": a.emitting, "clock": clock(a.relative_deg),
                       "score": a.score, "reasons": a.reasons} for a in advice.sites],
            "emitters": [{"bearing": own.heading_deg + e.relative_deg, "text": e.description,
                          "clock": clock(e.relative_deg)} for e in advice.unknown_emitters],
            "missiles": [own.heading_deg + e.relative_deg for e in snapshot.emitters
                         if e.source == "missile"],
            "radar": [{"bearing": own.heading_deg + h.relative_deg, "range": h.range_m,
                       "text": h.description, "missile": h.kind == "missile",
                       "clock": clock(h.relative_deg)} for h in advice.unknown_radar]}


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two copies share a port and mix their answers.
    allow_reuse_address = os.name != "nt"


class WebView:
    def __init__(self, port: int, map_image: Callable[[], bytes] | None = None,
                 options: Options | None = None, live: bool = True,
                 scope_image: Callable[[], bytes | None] | None = None,
                 place: Callable[[], dict] = dict):
        options = options or Options()
        self._body = json.dumps({"status": "starting"}).encode()
        view = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                elif path == "/data":
                    self._send(view._body, "application/json")
                elif path == "/place":  # straight from the watcher, not at the game's pace
                    self._send(json.dumps(place()).encode(), "application/json")
                elif path == "/options":
                    self._send_options()
                elif path == "/scopes.png" and scope_image and (seen := scope_image()):
                    self._send(seen, "image/png")
                elif path == "/map.img" and map_image:
                    try:
                        self._send(map_image(), "application/octet-stream")
                    except OSError:
                        self.send_error(502)
                else:
                    self.send_error(404)

            def do_POST(self):
                # Other websites can post here too, but not with this type unless we agree.
                if self.headers.get("Content-Type") != "application/json":
                    self.send_error(415)
                    return
                try:
                    changes = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.path == "/options":
                        options.update(changes)
                    elif self.path == "/options/reset":
                        options.reset()
                    else:
                        self.send_error(404)
                        return
                except (TypeError, ValueError):
                    self.send_error(400)
                    return
                self._send_options()

            def _send_options(self) -> None:
                spec = [item for item in SPEC if live or not item.get("live")]
                self._send(json.dumps({"spec": spec, "values": options.values,
                                       "notes": options.notes}).encode(), "application/json")

            def _send(self, body: bytes, content_type: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = _Server(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def publish(self, data: dict) -> None:
        self._body = json.dumps(data).encode()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
