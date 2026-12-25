"""War Thunder tactical advisor: python -m wtadvisor {live,demo,replay,calibrate}"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .api import Client, GameError, parse_frame
from .demo import frames as demo_frames
from .engine import Advice, Engine, Settings, clock
from .model import Emitter, RadarHit

COLOURS = {"DEFEND": "\033[1;31m", "CAUTION": "\033[1;33m", "ENGAGE": "\033[1;32m", "CLEAR": "\033[1m"}


def render(advice: Advice, colour: bool = False) -> str:
    on, off = (COLOURS[advice.posture], "\033[0m") if colour else ("", "")
    lines = [f"{on}{advice.posture}{off}  risk {advice.risk:.0%}  {advice.action}"]
    if advice.fuel_minutes is not None:
        lines.append(f"  fuel: about {advice.fuel_minutes:.0f} min at the current burn rate")
    lines += [f"  ! {warning}" for warning in advice.warnings]
    for title, items, value, reasons in (
            ("Threats", advice.threats, "risk", "risk_reasons"),
            ("Targets", advice.targets, "score", "score_reasons")):
        if items:
            lines.append(title)
        for a in items[:4]:
            lines.append(f"  {getattr(a, value):4.0%}  {a.track.kind.value:<11} "
                         f"{clock(a.relative_deg):<11} {', '.join(getattr(a, reasons))}")
    for e in advice.unknown_emitters:
        lines.append(f"  RWR emitter at {clock(e.relative_deg)}, not matched to the map")
    for h in advice.unknown_radar:
        lines.append(f"  Radar contact at {clock(h.relative_deg)}, {h.range_m / 1000:.1f} km, "
                     "not on the map: identify before firing")
    return "\n".join(lines)


def snapshot_from(frame: dict):
    snapshot = parse_frame(frame, frame["t"])
    snapshot.emitters = [Emitter(angle) for angle in frame.get("emitters", [])]
    snapshot.radar = [RadarHit(*hit) for hit in frame.get("radar", [])]
    return snapshot


def live_frames(args):
    client, reader = Client(args.url), None
    if args.scopes:
        from .scopes import ScopeReader
        reader = ScopeReader(args.scopes)
    while True:
        started = time.monotonic()
        try:
            frame = client.fetch()
        except GameError as error:
            yield {"error": str(error)}
        else:
            frame["t"] = started
            if reader:
                emitters, hits = reader.read()
                frame["emitters"] = [e.relative_deg for e in emitters]
                frame["radar"] = [[h.relative_deg, h.range_m] for h in hits]
            yield frame
        time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


def show(frames, engine: Engine, record=None, pace: float | None = None, every_s: float = 0) -> None:
    """Redraws in place on a terminal; otherwise prints one block per update."""
    screen = sys.stdout.isatty()
    last = None
    for frame in frames:
        if "error" in frame:
            text = f"waiting for War Thunder ({frame['error']})"
        else:
            if record:
                record.write(json.dumps(frame) + "\n")
                record.flush()
            snapshot = snapshot_from(frame)
            advice = engine.update(snapshot)
            text = render(advice, screen) if advice else f"waiting: {snapshot.status}"
            if not screen:
                if last is not None and frame["t"] - last < every_s:
                    continue
                last = frame["t"]
                text = f"--- t={frame['t']:.1f}\n{text}"
        print(("\033[2J\033[H" if screen else "") + text, flush=True)
        if pace and screen:
            time.sleep(pace)


def main() -> None:
    parser = argparse.ArgumentParser(prog="wtadvisor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="advise during a battle")
    live.add_argument("--url", default="http://127.0.0.1:8111")
    live.add_argument("--interval", type=float, default=0.5, help="seconds between polls")
    live.add_argument("--scopes", type=Path, help="scope config; also reads RWR/radar from screen")
    live.add_argument("--record", type=Path, help="save every frame to this .jsonl file")
    demo = commands.add_parser("demo", help="simulated battle, no game needed")
    replay = commands.add_parser("replay", help="re-run a recording")
    replay.add_argument("file", type=Path)
    for command in (live, demo, replay):
        command.add_argument("--role", choices=["any", "air", "ground"], default="any",
                             help="which targets to suggest")
    calibrate = commands.add_parser("calibrate", help="save the empty scopes as the baseline")
    calibrate.add_argument("scopes", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "calibrate":
            from .scopes import ScopeReader
            for path in ScopeReader(args.scopes).calibrate():
                print(f"wrote {path}: check that it shows exactly the scope")
            return
        engine = Engine(Settings.for_role(args.role))
        if args.command == "demo":
            show(demo_frames(), engine, pace=0.25, every_s=10)
        elif args.command == "replay":
            with args.file.open() as fh:
                show((json.loads(line) for line in fh), engine, pace=0.25)
        elif args.record:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            with args.record.open("w") as fh:
                show(live_frames(args), engine, record=fh)
        else:
            show(live_frames(args), engine)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
