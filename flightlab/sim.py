"""Thin, typed wrapper around JSBSim's F-16.

Units at this boundary: feet, knots, degrees, seconds. Angular rates are rad/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jsbsim

FT_PER_NM = 6076.12
G_FPS2 = 32.174


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def wrap180(deg: float) -> float:
    """Wrap an angle to [-180, 180)."""
    return (deg + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Controls:
    """Pilot inputs. Out-of-range values are clipped when applied."""

    pull: float = 0.0  # -0.44 (full push) .. 1 (full aft stick)
    roll: float = 0.0  # -1 (left) .. 1 (right)
    rudder: float = 0.0  # -1 .. 1
    throttle: float = 0.5  # 0 idle, 0.5 full dry thrust, 1 full afterburner
    speedbrake: float = 0.0  # 0 .. 1


@dataclass(frozen=True)
class InitialConditions:
    altitude_ft: float = 20000.0
    airspeed_kt: float = 350.0  # calibrated
    heading_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    wind_north_kt: float = 0.0  # velocity of the air, positive = blowing north
    wind_east_kt: float = 0.0


@dataclass(frozen=True)
class State:
    time_s: float
    lat_deg: float
    lon_deg: float
    altitude_ft: float
    agl_ft: float
    airspeed_kt: float  # calibrated
    mach: float
    qbar_psf: float
    speed_fps: float  # inertial
    climb_fps: float
    track_deg: float  # direction of travel over the ground
    heading_deg: float
    pitch_deg: float
    roll_deg: float
    alpha_deg: float
    beta_deg: float
    load_factor: float  # along the body's up axis, g
    lateral_g: float  # toward the right wing, g
    axial_g: float  # thrust minus drag along the nose, g
    p: float
    q: float
    r: float

    @property
    def gamma_deg(self) -> float:
        """Flight-path angle."""
        return math.degrees(math.asin(clamp(self.climb_fps / max(self.speed_fps, 1.0), -1, 1)))


class Aircraft:
    """An airborne F-16. Call reset() to restart it, step() to advance it."""

    PHYSICS_HZ = 120

    def __init__(self, ic: InitialConditions | None = None):
        self.reset(ic)

    def reset(self, ic: InitialConditions | None = None) -> State:
        ic = ic or InitialConditions()
        # A new executive avoids integrator state leaking between episodes.
        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)
        if not fdm.load_model("f16"):
            raise RuntimeError("JSBSim could not load its bundled f16 model")
        fdm.set_dt(1.0 / self.PHYSICS_HZ)
        # Order matters: JSBSim converts calibrated airspeed to true airspeed
        # when it is set, so altitude and attitude must already be in place.
        for name, value in (
            ("lat-geod-deg", ic.lat_deg),
            ("long-gc-deg", ic.lon_deg),
            ("h-sl-ft", ic.altitude_ft),
            ("psi-true-deg", ic.heading_deg % 360.0),
            ("theta-deg", ic.pitch_deg),
            ("phi-deg", ic.roll_deg),
            ("vc-kts", ic.airspeed_kt),
        ):
            fdm[f"ic/{name}"] = value
        if not fdm.run_ic():
            raise RuntimeError("JSBSim failed to initialise")
        kt = 1.68781
        fdm["atmosphere/wind-north-fps"] = ic.wind_north_kt * kt
        fdm["atmosphere/wind-east-fps"] = ic.wind_east_kt * kt
        fdm["propulsion/set-running"] = -1
        fdm["gear/gear-cmd-norm"] = 0.0
        fdm["gear/gear-pos-norm"] = 0.0
        self.fdm = fdm
        self.crashed = False
        self.state = self._read()
        return self.state

    def step(self, controls: Controls, dt: float = 1 / 60) -> State:
        """Hold `controls` for `dt` seconds. A crashed aircraft stays put."""
        if self.crashed:
            return self.state
        f = self.fdm
        # JSBSim's elevator sign is the reverse of ours: negative pulls.
        f["fcs/elevator-cmd-norm"] = -clamp(controls.pull, -0.44, 1.0)
        f["fcs/aileron-cmd-norm"] = clamp(controls.roll, -1.0, 1.0)
        f["fcs/rudder-cmd-norm"] = clamp(controls.rudder, -1.0, 1.0)
        f["fcs/throttle-cmd-norm"] = clamp(controls.throttle, 0.0, 1.0)
        f["fcs/speedbrake-cmd-norm"] = clamp(controls.speedbrake, 0.0, 1.0)
        for _ in range(max(1, round(dt * self.PHYSICS_HZ))):
            f.run()
            # The model starts airborne with gear up, so any contact is a crash.
            if f["position/h-agl-ft"] < 5.0:
                self.crashed = True
                break
        self.state = self._read()
        return self.state

    def _read(self) -> State:
        f = self.fdm
        vn, ve = f["velocities/v-north-fps"], f["velocities/v-east-fps"]
        climb = f["velocities/h-dot-fps"]
        return State(
            time_s=f["simulation/sim-time-sec"],
            lat_deg=f["position/lat-geod-deg"],
            lon_deg=f["position/long-gc-deg"],
            altitude_ft=f["position/h-sl-ft"],
            agl_ft=f["position/h-agl-ft"],
            airspeed_kt=f["velocities/vc-kts"],
            mach=f["velocities/mach"],
            qbar_psf=f["aero/qbar-psf"],
            speed_fps=math.sqrt(vn * vn + ve * ve + climb * climb),
            climb_fps=climb,
            track_deg=math.degrees(math.atan2(ve, vn)) % 360.0,
            heading_deg=f["attitude/psi-deg"] % 360.0,
            pitch_deg=f["attitude/theta-deg"],
            roll_deg=wrap180(f["attitude/phi-deg"]),
            alpha_deg=f["aero/alpha-deg"],
            beta_deg=f["aero/beta-deg"],
            load_factor=f["accelerations/Nz"],
            lateral_g=f["accelerations/Ny"],
            axial_g=f["accelerations/Nx"],
            p=f["velocities/p-rad_sec"],
            q=f["velocities/q-rad_sec"],
            r=f["velocities/r-rad_sec"],
        )
