"""War Thunder tactical advisor: python -m wtadvisor {live,demo,replay,detect,rate,calibrate}"""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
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
    if any(a.score > 0 for a in advice.sites):
        lines.append("Known enemy sites (not seen, may be destroyed)")
        for a in advice.sites[:4]:
            lines.append(f"  {a.score:4.0%}  {a.site.kind:<26} "
                         f"{clock(a.relative_deg):<11} {', '.join(a.reasons)}")
    for e in advice.unknown_emitters:
        lines.append(f"  {e.description} at {clock(e.relative_deg)}, not matched to the map")
    for h in advice.unknown_radar:
        lines.append(f"  Radar contact at {clock(h.relative_deg)}, {h.range_m / 1000:.1f} km, "
                     "not on the map: identify before firing")
    return "\n".join(lines)


def snapshot_from(frame: dict, intel=None):
    snapshot = parse_frame(frame, frame["t"])
    snapshot.emitters = [Emitter(*e) if isinstance(e, list) else Emitter(e)
                         for e in frame.get("emitters", [])]
    snapshot.radar = [RadarHit(*hit) for hit in frame.get("radar", [])]
    snapshot.tracked_by = frame.get("tracked_by", [])
    snapshot.scope_status = frame.get("scope_status", "")
    if intel:
        intel.update(snapshot)
    return snapshot


def auto_reader():
    try:
        from .autoscope import AutoReader
    except ImportError as error:
        raise SystemExit("Reading the screen needs: pip install numpy mss opencv-python") from error
    return AutoReader()


def detect(args) -> None:
    """Try the automatic scope reading once and save a picture of what it found."""
    reader = auto_reader() if args.image is None else None
    import cv2
    from .autoscope import annotate, read_screen
    if reader:
        for left in range(args.delay, 0, -1):
            print(f"Switch to the game: reading the screen in {left} s ", end="\r", flush=True)
            time.sleep(1)
        print()
        reading, image = reader.search()
    else:
        image = cv2.imread(str(args.image))
        if image is None:
            raise SystemExit(f"cannot open {args.image} as a picture")
        image = image[..., ::-1]
        reading = read_screen(image)
    print(reading.status)
    for e in reading.emitters:
        print(f"  {e.description} at {clock(e.relative_deg)} ({e.relative_deg:+.0f} deg)")
    for h in reading.radar:
        print(f"  Radar contact at {h.relative_deg:+.0f} deg, {h.range_m / 1000:.1f} km")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, picture in (("scopes_seen.png", image), ("scopes_found.png", annotate(image, reading))):
        cv2.imwrite(str(args.output / name), picture[..., ::-1])
        print(f"wrote {args.output / name}")


def measure_rate(args) -> None:
    """Poll flat out and count how often the game's answers really change."""
    client = Client(args.url)
    took, changes, last = [], {"state": 0, "objects": 0}, {}
    print(f"Fly around for {args.seconds:g} s ...", flush=True)
    started = time.monotonic()
    while (now := time.monotonic()) - started < args.seconds:
        try:
            frame = client.fetch()
        except GameError as error:
            raise SystemExit(f"War Thunder is not answering: {error}") from error
        took.append(time.monotonic() - now)
        for key in changes:
            changes[key] += key in last and frame[key] != last[key]
            last[key] = frame[key]
    elapsed = time.monotonic() - started
    print(f"Possible: {len(took) / elapsed:.0f} polls/s "
          f"({1000 * sorted(took)[len(took) // 2]:.0f} ms each)")
    print(f"New flight data: {changes['state'] / elapsed:.1f} times/s")
    print(f"New map positions: {changes['objects'] / elapsed:.1f} times/s")
    print("Polling faster than the data changes gains nothing; set it with live --interval.")


SCOPES_EVERY_S = 0.2  # reading the screen costs far more than asking the game


def live_frames(args, client: Client):
    reader, scope_data, scopes_at = None, {}, float("-inf")
    if args.scopes == "auto":
        reader = auto_reader()
    elif args.scopes:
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
            if reader and started - scopes_at >= SCOPES_EVERY_S:
                scopes_at = started
                reading = reader.read()
                if args.scopes == "auto":
                    emitters, hits = reading.emitters, reading.radar
                    scope_data = {"tracked_by": reading.tracked_by,
                                  "scope_status": reading.status}
                else:
                    emitters, hits = reading
                scope_data["emitters"] = [[e.relative_deg, e.label] for e in emitters]
                scope_data["radar"] = [[h.relative_deg, h.range_m] for h in hits]
            frame |= scope_data
            yield frame
        time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


def paced(frames, args):
    """Play frames at the speed they were recorded, unless the output is going to a file."""
    last = None
    for frame in frames:
        if last is not None and (args.gui or sys.stdout.isatty()):
            time.sleep(min(max(0.0, frame["t"] - last), 1.0))
        last = frame["t"]
        yield frame


def show(frames, engine: Engine, record=None, every_s: float = 0, intel=None) -> None:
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
            snapshot = snapshot_from(frame, intel)
            advice = engine.update(snapshot)
            text = render(advice, screen) if advice else f"waiting: {snapshot.status}"
            if snapshot.scope_status:
                text += f"\n{snapshot.scope_status}"
            if snapshot.intel_status:
                text += f"\n{snapshot.intel_status}"
            if not screen:
                if last is not None and frame["t"] - last < every_s:
                    continue
                last = frame["t"]
                text = f"--- t={frame['t']:.1f}\n{text}"
        print(("\033[2J\033[H" if screen else "") + text, flush=True)


def show_in_browser(frames, engine: Engine, view, record=None, intel=None) -> None:
    from .web import to_json
    for frame in frames:
        if "error" in frame:
            view.publish({"status": f"War Thunder is not answering ({frame['error']})"})
            continue
        if record:
            record.write(json.dumps(frame) + "\n")
            record.flush()
        snapshot = snapshot_from(frame, intel)
        view.publish(to_json(snapshot, engine.update(snapshot)))


def open_view(args, client: Client | None):
    from .web import WebView
    try:
        view = WebView(args.port, client.map_image if client else None)
    except OSError as error:
        raise SystemExit(f"Cannot use port {args.port} ({error}). Is wtadvisor already running? "
                         "Otherwise pick another with --port.") from error
    print(f"Showing at {view.url} (Ctrl+C here to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(view.url)
    return view


def run(args) -> None:
    engine = Engine(Settings.for_role(args.role))
    intel = None
    if getattr(args, "nuclear", None) is not None:
        from .intel import Intel, IntelError, load
        try:
            intel = Intel(load(), args.nuclear)
        except IntelError as error:
            raise SystemExit(str(error)) from error
    client = Client(args.url) if args.command == "live" else None
    files, record = [], None
    if args.command == "live":
        frames = live_frames(args, client)
        if args.record:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            record = args.record.open("w")
            files.append(record)
    elif args.command == "demo":
        frames = paced(demo_frames(), args)
    else:
        recording = args.file.open()
        files.append(recording)
        frames = paced((json.loads(line) for line in recording), args)
    try:
        if not args.gui:
            show(frames, engine, record, every_s=10 if args.command == "demo" else 0,
                 intel=intel)
            return
        view = open_view(args, client)
        show_in_browser(frames, engine, view, record, intel)
        print("Finished; the page keeps the last moment until you press Ctrl+C.", flush=True)
        while True:
            time.sleep(1)
    finally:
        for file in files:
            file.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="wtadvisor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="advise during a battle")
    live.add_argument("--url", default="http://127.0.0.1:8111")
    live.add_argument("--interval", type=float, default=0.1, help="seconds between polls")
    live.add_argument("--scopes", nargs="?", const="auto", metavar="CONFIG",
                      help="also read RWR and radar from the screen: found automatically, or "
                           "from the areas in a config file")
    live.add_argument("--record", type=Path, help="save every frame to this .jsonl file")
    demo = commands.add_parser("demo", help="simulated battle, no game needed")
    replay = commands.add_parser("replay", help="re-run a recording")
    replay.add_argument("file", type=Path)
    for command in (live, replay):
        command.add_argument("--nuclear", type=float, metavar="BR",
                             help="Nuclear Escalation: add known enemy sites; BR is the top "
                                  "battle rating of the match, e.g. 13.0")
    for command in (live, demo, replay):
        command.add_argument("--role", choices=["any", "air", "ground"], default="any",
                             help="which targets to suggest")
        command.add_argument("--gui", action="store_true", help="show a map in the browser")
        command.add_argument("--port", type=int, default=8112, help="port for --gui")
        command.add_argument("--no-browser", action="store_true",
                             help="with --gui, only print the address")
    check = commands.add_parser("detect", help="test the automatic RWR and radar reading")
    check.add_argument("image", type=Path, nargs="?", help="a screenshot; default: the live screen")
    check.add_argument("--delay", type=int, default=5, help="seconds to switch to the game")
    check.add_argument("--output", type=Path, default=Path("logs"), help="folder for the pictures")
    rate = commands.add_parser("rate", help="measure how fast the game updates its data")
    rate.add_argument("--url", default="http://127.0.0.1:8111")
    rate.add_argument("--seconds", type=float, default=10)
    calibrate = commands.add_parser("calibrate", help="save the empty scopes as the baseline")
    calibrate.add_argument("scopes", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "detect":
            detect(args)
            return
        if args.command == "rate":
            measure_rate(args)
            return
        if args.command == "calibrate":
            from .scopes import ScopeReader
            for path in ScopeReader(args.scopes).calibrate():
                print(f"wrote {path}: check that it shows exactly the scope")
            return
        run(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
