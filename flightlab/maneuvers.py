"""Aerobatic figures. Each is a small state machine driving an Autopilot."""

from __future__ import annotations

import math

from .autopilot import Autopilot
from .sim import G_FPS2, Controls, State, clamp, wrap180


class Maneuver:
    """Call update() each tick until `done`.."""

    # Minimum height above ground and calibrated airspeed to start safely.
    ENTRY_AGL_FT = 3000.0
    ENTRY_SPEED_KT = 300.0
    ENTRY_G = 5.0  # sets the radius of looping figures

    def __init__(self, autopilot: Autopilot):
        self.autopilot = autopilot
        self.done = False
        self.aborted = False
        self._started = False

    def update(self, s: State) -> Controls:
        if not self._started:
            if s.agl_ft < self.ENTRY_AGL_FT or s.airspeed_kt < self.ENTRY_SPEED_KT:
                raise ValueError(
                    f"{type(self).__name__} needs at least {self.ENTRY_AGL_FT:.0f} ft AGL "
                    f"and {self.ENTRY_SPEED_KT:.0f} kt")
            self._started = True
            self.entry = s
            self._turned = 0.0  # degrees of pitch or roll completed
        if self.autopilot.terrain_danger(s):
            self.done = self.aborted = True
            return self.autopilot.recover(s)
        return self._fly(s)

    def _fly(self, s: State) -> Controls:
        raise NotImplementedError

    def _pull(self, s: State) -> Controls:
        """Fly a circle in the vertical plane of the entry heading.

        Bank angle is undefined at the vertical, so roll is steered by keeping
        the right wing perpendicular to that plane instead.
        """
        self._turned += math.degrees(s.q) * self.autopilot.dt
        right, up = _body_axes(s)
        psi = math.radians(self.entry.heading_deg)
        normal = (-math.sin(psi), math.cos(psi), 0.0)
        error = -math.atan2(_dot(up, normal), _dot(right, normal))
        # Centripetal acceleration for a fixed radius, plus gravity's share.
        radius = self.entry.speed_fps ** 2 / (G_FPS2 * (self.ENTRY_G - 1))
        g = max(1.0, s.speed_fps ** 2 / (G_FPS2 * radius) + up[2])
        # Power up the climbing half, idle down the other to limit speed.
        return self.autopilot.rates(s, 2.5 * error, g, 1.0 if s.gamma_deg > -5 else 0.0)


class AileronRoll(Maneuver):
    """A 360-degree roll, begun slightly nose-up to offset the lost lift."""

    ENTRY_SPEED_KT = 250.0

    def __init__(self, autopilot: Autopilot, direction: int = 1):
        super().__init__(autopilot)
        self.direction = 1 if direction >= 0 else -1
        self._raised = False

    def _fly(self, s: State) -> Controls:
        if not self._raised:
            self._raised = s.pitch_deg > 10
            return self.autopilot.attitude(s, 0.0, 2.5, 0.8)
        self._turned += math.degrees(s.p) * self.direction * self.autopilot.dt
        remaining = 360 - self._turned
        self.done = remaining < 3
        rate = clamp(math.radians(remaining) * 2.5, 0.2, 2.5)
        return self.autopilot.rates(s, rate * self.direction, 0.5, 0.8)


class Loop(Maneuver):
    """A full loop, at constant radius."""

    ENTRY_AGL_FT = 5000.0
    ENTRY_SPEED_KT = 380.0

    def _fly(self, s: State) -> Controls:
        self.done = self._turned > 300 and s.gamma_deg > -1
        return self._pull(s)


class Immelmann(Maneuver):
    """Half loop, then roll upright: reverses heading and gains altitude."""

    ENTRY_SPEED_KT = 380.0

    def __init__(self, autopilot: Autopilot):
        super().__init__(autopilot)
        self._rolling = False

    def _fly(self, s: State) -> Controls:
        if not self._rolling:
            self._rolling = self._turned > 120 and s.gamma_deg < 8
            return self._pull(s)
        self.done = abs(s.roll_deg) < 5
        return self.autopilot.attitude(s, 0.0, 0.5, 1.0)


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _body_axes(s: State):
    """Right-wing and canopy-up unit vectors in north-east-up coordinates."""
    ph, th, ps = (math.radians(x) for x in (s.roll_deg, s.pitch_deg, s.heading_deg))
    sp, cp, st, ct, sy, cy = (math.sin(ph), math.cos(ph), math.sin(th),
                              math.cos(th), math.sin(ps), math.cos(ps))
    right = (sp * st * cy - cp * sy, sp * st * sy + cp * cy, -sp * ct)
    up = (-(cp * st * cy + sp * sy), -(cp * st * sy - sp * cy), cp * ct)
    return right, up
