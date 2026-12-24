"""Cascaded F-16 autopilot with automatic stall, dive and terrain recovery.

    altitude -> climb rate -> load factor -> stick
    heading  -> bank angle -> roll rate   -> stick
    airspeed -> throttle / speedbrake
"""

from __future__ import annotations

import math
from enum import Enum

from .sim import G_FPS2, Controls, State, clamp, wrap180


class Mode(Enum):
    NORMAL = "normal"
    STALL_RECOVERY = "stall recovery"
    DIVE_RECOVERY = "dive recovery"


class Autopilot:
    """Create one per aircraft and call it at a fixed interval `dt`."""

    MAX_G = 8.0
    MIN_G = -1.0
    FULL_ROLL_RATE = 3.1  # rad/s at full lateral stick, measured
    MIN_SPEED_KT = 200.0  # climbs are traded away below about this
    TERRAIN_FLOOR_FT = 500.0  # AGL height a pull-out must preserve

    def __init__(self, dt: float = 1 / 60, max_bank_deg: float = 70.0,
                 max_climb_fps: float = 250.0):
        self.dt = dt
        self.max_bank_deg = max_bank_deg
        self.max_climb_fps = max_climb_fps
        self.reset()

    def reset(self) -> None:
        self.mode = Mode.NORMAL
        self._g_integral = 0.0
        self._speed_integral = 0.0

    # --- public control modes ---------------------------------------------

    def hold(self, s: State, altitude_ft: float, heading_deg: float,
             airspeed_kt: float) -> Controls:
        """Fly to and hold an altitude, ground track and calibrated airspeed."""
        recovery = self.recover(s)
        if recovery:
            return recovery

        climb_limit = self.max_climb_fps * clamp((s.airspeed_kt - self.MIN_SPEED_KT) / 60, 0, 1)
        # Never aim below the terrain floor, however the target was chosen.
        ground_ft = s.altitude_ft - s.agl_ft
        error = max(altitude_ft, ground_ft + self.TERRAIN_FLOOR_FT) - s.altitude_ft
        # Far away, follow the parabola that a constant 8 ft/s^2 level-off
        # needs; close in, a proportional law. This prevents overshoot.
        climb = math.copysign(min(0.25 * abs(error), math.sqrt(2 * 8.0 * abs(error))), error)
        climb = clamp(climb, -self.max_climb_fps, climb_limit)
        vertical = G_FPS2 + clamp(0.8 * (climb - s.climb_fps), -14.0, 40.0)
        # Subtract what is already held up by thrust (nose high) and by side
        # force: the model slips about 3 degrees in turns, and its fly-by-wire
        # resists trimming that out with rudder.
        roll, pitch = math.radians(s.roll_deg), math.radians(s.pitch_deg)
        vertical -= G_FPS2 * (s.axial_g * math.sin(pitch)
                              - s.lateral_g * math.sin(roll) * math.cos(pitch))
        vertical = max(vertical, 0.3 * G_FPS2)

        # Split the available lift: altitude first, then turn with the rest.
        lift_limit = G_FPS2 * clamp(0.75 * self._g_per_stick(s), 1.05, 0.9 * self.MAX_G)
        vertical = min(vertical, lift_limit)
        turn_limit = min(vertical * math.tan(math.radians(self.max_bank_deg)),
                         math.sqrt(max(0.0, lift_limit ** 2 - vertical ** 2)))
        turn_rate = 0.3 * math.radians(wrap180(heading_deg - s.track_deg))
        lateral = clamp(s.speed_fps * turn_rate, -turn_limit, turn_limit)
        bank = math.degrees(math.atan2(lateral, vertical))

        # While rolling, pull only what keeps the vertical part of lift right.
        cos_tilt = math.cos(roll) * math.cos(pitch)
        g = min(vertical / G_FPS2 / cos_tilt, self.MAX_G) if cos_tilt > 0.2 else 1.0
        throttle, brake = self.speed(s, airspeed_kt)
        return self.attitude(s, bank, g, throttle, brake)

    def attitude(self, s: State, bank_deg: float, g: float, throttle: float,
                 speedbrake: float = 0.0) -> Controls:
        """Track a bank angle and load factor. No recovery protection."""
        return self.rates(s, math.radians(wrap180(bank_deg - s.roll_deg)) * 2.5, g,
                          throttle, speedbrake)

    def rates(self, s: State, roll_rate: float, g: float, throttle: float,
              speedbrake: float = 0.0) -> Controls:
        """Track a roll rate (rad/s) and load factor. No recovery protection."""
        g = clamp(g, self.MIN_G, self.MAX_G)
        gain = self._g_per_stick(s)
        error = g - s.load_factor
        # The fly-by-wire settles near 0.6 g with the stick centred.
        base = (g - 0.6) / gain + 0.15 * error / gain
        pull = base + self._g_integral
        saturated = (pull >= 1.0 and error > 0) or (pull <= -0.44 and error < 0)
        if not saturated:
            self._g_integral = clamp(
                self._g_integral + 1.2 * error / gain * self.dt, -0.5, 0.5)
        return Controls(
            pull=clamp(base + self._g_integral, -0.44, 1.0),
            roll=clamp(roll_rate / self.FULL_ROLL_RATE, -1.0, 1.0),
            throttle=clamp(throttle, 0.0, 1.0),
            speedbrake=clamp(speedbrake, 0.0, 1.0),
        )

    def speed(self, s: State, airspeed_kt: float) -> tuple[float, float]:
        """Return (throttle, speedbrake) to track a calibrated airspeed."""
        error = airspeed_kt - s.airspeed_kt
        raw = 0.4 + 0.02 * error + self._speed_integral
        if not ((raw >= 1 and error > 0) or (raw <= 0 and error < 0)):
            self._speed_integral = clamp(
                self._speed_integral + 0.0015 * error * self.dt, -0.4, 0.6)
        return clamp(raw, 0.0, 1.0), clamp((-error - 30) / 50, 0.0, 1.0)

    # --- recovery ----------------------------------------------------------

    def recover(self, s: State) -> Controls | None:
        """Return recovery controls if the aircraft is in danger, else None."""
        previous = self.mode
        self.mode = self._select_mode(s)
        if self.mode is not previous:
            self._g_integral = 0.0
        if self.mode is Mode.STALL_RECOVERY:
            # Unload to let speed build; roll toward upright so the nose falls
            # through the horizon and the later pull-out points at the sky.
            return self.attitude(s, 0.0, 0.3, 1.0)
        if self.mode is Mode.DIVE_RECOVERY:
            upright = abs(s.roll_deg) < 60
            return self.attitude(s, 0.0, self.MAX_G if upright else 0.5,
                                 0.0 if s.airspeed_kt > 350 else 1.0,
                                 1.0 if s.airspeed_kt > 450 else 0.0)
        return None

    def _select_mode(self, s: State) -> Mode:
        descending = s.gamma_deg < -2
        # Terrain takes priority over everything, including a stall.
        if self.terrain_danger(s):
            return Mode.DIVE_RECOVERY
        if s.alpha_deg > 22 or s.airspeed_kt < 140:
            return Mode.STALL_RECOVERY
        if self.mode is Mode.STALL_RECOVERY and s.airspeed_kt < 220:
            return Mode.STALL_RECOVERY
        if s.gamma_deg < -50:
            return Mode.DIVE_RECOVERY
        if self.mode is Mode.DIVE_RECOVERY and descending:
            return Mode.DIVE_RECOVERY
        return Mode.NORMAL

    def terrain_danger(self, s: State) -> bool:
        """True when a pull-out must start now to stay above the terrain floor."""
        return (s.gamma_deg < -2
                and s.agl_ft - self._pullout_loss_ft(s) < self.TERRAIN_FLOOR_FT)

    def _pullout_loss_ft(self, s: State) -> float:
        """Conservative height needed to level off from the current descent."""
        gamma = math.radians(s.gamma_deg)
        g = clamp(0.7 * self._g_per_stick(s), 1.5, 0.75 * self.MAX_G)
        radius = s.speed_fps ** 2 / (G_FPS2 * (g - math.cos(gamma)))
        # Time to roll upright, plus a second for the g to build.
        delay = 1.0 + math.radians(abs(s.roll_deg)) / 2.0
        return -s.climb_fps * delay + radius * (1 - math.cos(gamma))

    @staticmethod
    def _g_per_stick(s: State) -> float:
        """Approximate steady load-factor change for full aft stick, measured."""
        return clamp(0.3 + 0.0105 * s.qbar_psf, 0.8, 8.0)
