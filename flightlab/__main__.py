"""Demo flights: python -m flightlab {hold,waypoints,loop,roll,immelmann,recover}"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

from . import (Aircraft, AileronRoll, Autopilot, Immelmann, InitialConditions, Loop,
               Waypoint, WaypointFollower)

DT = 1 / 60
FIGURES = {"loop": Loop, "roll": AileronRoll, "immelmann": Immelmann}


def main() -> None:
    parser = argparse.ArgumentParser(prog="flightlab", description=__doc__)
    parser.add_argument("demo", choices=["hold", "waypoints", *FIGURES, "recover"])
    parser.add_argument("--csv", type=Path, help="write the state at every tick to this file")
    args = parser.parse_args()

    ic = InitialConditions(altitude_ft=15000, airspeed_kt=420)
    if args.demo == "recover":
        ic = InitialConditions(altitude_ft=15000, airspeed_kt=130, pitch_deg=60, roll_deg=120)
    aircraft = Aircraft(ic)
    ap = Autopilot(DT)
    follower = WaypointFollower(ap, [
        Waypoint(0.15, 0.0, 18000), Waypoint(0.15, 0.15, 12000), Waypoint(0.0, 0.15, 15000)])
    figure = FIGURES[args.demo](ap) if args.demo in FIGURES else None
    exit_heading = 0.0
    duration = 240 if args.demo == "waypoints" else 60

    rows = []
    s = aircraft.state
    for tick in range(int(duration / DT)):
        if args.demo == "waypoints":
            controls = follower.update(s)
            if follower.done:
                break
        elif figure and not figure.done:
            controls = figure.update(s)
            exit_heading = 180.0 if args.demo == "immelmann" else 0.0
        elif args.demo == "hold":
            controls = ap.hold(s, 18000, 90, 350)
        else:
            controls = ap.hold(s, 15000, exit_heading, 350)
        s = aircraft.step(controls, DT)
        rows.append({**asdict(s), **asdict(controls), "mode": ap.mode.value})
        if tick % 120 == 0:
            print(f"t={s.time_s:5.1f}  alt={s.altitude_ft:6.0f} ft  {s.airspeed_kt:4.0f} kt  "
                  f"hdg={s.heading_deg:4.0f}  pitch={s.pitch_deg:+4.0f}  roll={s.roll_deg:+5.0f}  "
                  f"{s.load_factor:+4.1f} g  {ap.mode.value}")
        if aircraft.crashed:
            print("CRASHED")
            break

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
