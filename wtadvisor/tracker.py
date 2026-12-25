"""Links anonymous map markers between polls so speed and closure can be estimated."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .model import Contact, Kind, Side, Snapshot

MEMORY_S = 8.0          # keep a lost contact this long
WINDOW_S = 5.0          # velocity is fitted over this much history
MIN_FIT_S = 1.5
MAX_SPEED_MS = {True: 900.0, False: 40.0}  # by Kind.airborne
SLACK_M = 150.0         # marker quantisation


@dataclass
class Track:
    id: int
    side: Side
    kind: Kind
    east: float
    north: float
    heading_deg: float | None
    seen_s: float
    velocity: tuple[float, float] | None = None
    history: deque = field(default_factory=deque, repr=False)

    def update(self, contact: Contact, now: float) -> None:
        self.east, self.north = contact.east, contact.north
        self.heading_deg = contact.heading_deg
        self.seen_s = now
        self.history.append((now, contact.east, contact.north))
        while now - self.history[0][0] > WINDOW_S:
            self.history.popleft()
        self.velocity = self._fit()

    def _fit(self) -> tuple[float, float] | None:
        """Least-squares slope, which tolerates markers that refresh slower than we poll."""
        if self.history[-1][0] - self.history[0][0] < MIN_FIT_S:
            return None
        n = len(self.history)
        mt, me, mn = (sum(p[i] for p in self.history) / n for i in range(3))
        var = sum((t - mt) ** 2 for t, _, _ in self.history)
        return (sum((t - mt) * (e - me) for t, e, _ in self.history) / var,
                sum((t - mt) * (n_ - mn) for t, _, n_ in self.history) / var)

    def predicted(self, now: float) -> tuple[float, float]:
        ve, vn = self.velocity or (0.0, 0.0)
        dt = now - self.seen_s
        return self.east + ve * dt, self.north + vn * dt


class Tracker:
    def __init__(self) -> None:
        self.tracks: list[Track] = []
        self._map_id: object = None
        self._next_id = 1

    def update(self, snapshot: Snapshot) -> list[Track]:
        now = snapshot.time_s
        if snapshot.map_id != self._map_id:
            self.tracks, self._map_id = [], snapshot.map_id

        pairs = []
        for i, track in enumerate(self.tracks):
            east, north = track.predicted(now)
            gate = MAX_SPEED_MS[track.kind.airborne] * (now - track.seen_s) + SLACK_M
            for j, contact in enumerate(snapshot.contacts):
                if (contact.side, contact.kind) != (track.side, track.kind):
                    continue
                if math.hypot(contact.east - track.east, contact.north - track.north) <= gate:
                    miss = math.hypot(contact.east - east, contact.north - north)
                    pairs.append((miss, i, j))
        used_tracks, used_contacts = set(), set()
        for _, i, j in sorted(pairs):
            if i not in used_tracks and j not in used_contacts:
                used_tracks.add(i)
                used_contacts.add(j)
                self.tracks[i].update(snapshot.contacts[j], now)

        for j, c in enumerate(snapshot.contacts):
            if j not in used_contacts:
                track = Track(self._next_id, c.side, c.kind, c.east, c.north, c.heading_deg, now)
                track.update(c, now)
                self.tracks.append(track)
                self._next_id += 1
        self.tracks = [t for t in self.tracks if now - t.seen_s <= MEMORY_S]
        return self.tracks
