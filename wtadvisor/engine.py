"""Scores each hostile as a threat and as a target, then picks a posture.

Every score is 0-1 and carries the reasons behind it. Nothing here touches the game.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

from .model import Emitter, Kind, OwnShip, RadarHit, Side, Site, Snapshot, range_bearing, wrap180
from .tracker import Track, Tracker

SHIPS = ("aircraft carrier", "destroyer", "frigate")


@dataclass(frozen=True)
class Settings:
    """The tuning knobs. Distances are metres."""
    defend_risk: float = 0.65
    caution_risk: float = 0.35
    # Range at which a threat of this kind has lost half its weight.
    threat_range: dict = field(default_factory=lambda: {
        Kind.FIGHTER: 8000, Kind.ATTACKER: 4000, Kind.HELICOPTER: 3000,
        Kind.BOMBER: 1500, Kind.AIR_DEFENCE: 6000, Kind.GROUND: 800})
    target_value: dict = field(default_factory=lambda: {
        Kind.FIGHTER: 0.9, Kind.ATTACKER: 1.0, Kind.BOMBER: 1.0, Kind.HELICOPTER: 0.7,
        Kind.AIR_DEFENCE: 0.45, Kind.GROUND: 0.45})
    engage_range: float = 12000
    site_value: dict = field(default_factory=lambda: {
        "fuel depot": 0.9, "ammo depot": 0.9, "vehicle base": 0.8,
        "ballistic missile launcher": 0.8, "strongpoint": 0.7, "early-warning radar": 0.7,
        "coastal battery": 0.7, "rocket artillery": 0.7, "aircraft carrier": 0.6,
        "destroyer": 0.5, "frigate": 0.5, "medium-range SAM": 0.5, "long-range SAM": 0.5,
        "airfield": 0.3, "main airfield": 0.2})
    strike_range: float = 40000    # as engage_range, for known sites
    site_seen_radius: float = 1500  # a live marker this close replaces the known site
    support_radius: float = 5000   # hostiles this close to a target defend it
    risk_aversion: float = 0.6     # how much danger around a target lowers its score
    min_target_score: float = 0.15
    switch_margin: float = 1.2     # a new target must beat the current one by this ratio
    rwr_tolerance_deg: float = 12
    radar_tolerance_deg: float = 6
    radar_tolerance_range: float = 0.15
    missile_risk: float = 0.9      # added while the RWR shows a missile
    rwr_hold_s: float = 1.0        # RWR symbols blink: drop one only after this long without it
    tracked_risk: float = 0.45     # added while an RWR tracking lamp is lit
    low_speed_kmh: float = 350
    low_fuel_minutes: float = 5
    low_fuel: float = 0.05         # fraction of a full tank, used until the burn rate is known

    @classmethod
    def for_role(cls, role: str) -> Settings:
        settings = cls()
        if role == "air":
            settings.site_value.clear()
        for kind in Kind:
            if role == "air" and not kind.airborne or role == "ground" and kind.airborne:
                settings.target_value[kind] = 0.0
            elif role == "ground":
                settings.target_value[kind] = 1.0
        return settings


@dataclass
class Assessment:
    track: Track
    east: float              # predicted to now, unlike the track's last position
    north: float
    range_m: float
    bearing_deg: float
    relative_deg: float
    closing_ms: float | None
    nose_on: float           # 1 = pointing at us, 0 = pointing away
    age_s: float
    emitting: bool = False
    on_radar: bool = False
    risk: float = 0.0
    risk_reasons: list[str] = field(default_factory=list)
    score: float = 0.0
    score_reasons: list[str] = field(default_factory=list)


@dataclass
class SiteAssessment:
    site: Site
    range_m: float
    bearing_deg: float
    relative_deg: float
    in_reach: bool           # we are inside its anti-aircraft range
    emitting: bool = False
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)


@dataclass
class Advice:
    posture: str             # DEFEND, CAUTION, ENGAGE or CLEAR
    risk: float
    action: str
    threats: list[Assessment]
    targets: list[Assessment]
    unknown_emitters: list[Emitter]
    unknown_radar: list[RadarHit]
    warnings: list[str]
    contacts: list[Assessment]         # everything on the map, friendlies included
    sites: list[SiteAssessment]        # known but not seen, best strike target first
    fuel_minutes: float | None = None  # at the recent burn rate


def clock(relative_deg: float) -> str:
    return f"{round(relative_deg % 360 / 30) % 12 or 12} o'clock"


def _combine(risks) -> float:
    """Chance that at least one of several independent risks applies."""
    safe = 1.0
    for risk in risks:
        safe *= 1.0 - risk
    return 1.0 - safe


class FuelGauge:
    """Minutes left, from the fall in fuel weight: the API reports no time or flow."""
    MIN_S, MAX_S, MIN_BURN_KG = 20.0, 120.0, 5.0  # the weight is coarse, so wait for a real drop

    def __init__(self) -> None:
        self._history: deque = deque()

    def reset(self) -> None:
        self._history.clear()

    def update(self, now: float, fuel_kg: float | None) -> float | None:
        if fuel_kg is None:
            return None
        if self._history and fuel_kg > self._history[-1][1] + 1:  # refuelled
            self.reset()
        self._history.append((now, fuel_kg))
        while now - self._history[0][0] > self.MAX_S:
            self._history.popleft()
        # The shortest usable span follows throttle changes soonest.
        for then, before in reversed(self._history):
            if now - then >= self.MIN_S and before - fuel_kg >= self.MIN_BURN_KG:
                return fuel_kg * (now - then) / (before - fuel_kg) / 60
        return None


class ScopeMemory:
    """Keeps blinking RWR symbols, lamps and radar contacts alive between pings."""
    SAME_DEG = 12.0
    SAME_RANGE = 0.1

    def __init__(self) -> None:
        self._symbols: list[tuple[float, float, str]] = []  # last seen, true bearing, label
        self._lamps: dict[str, float] = {}
        self._radar: list[tuple[float, float, RadarHit]] = []  # last seen, true bearing, hit

    def update(self, snapshot: Snapshot, hold_s: float) -> None:
        """Add what was seen within the last `hold_s` seconds to the snapshot."""
        now, heading = snapshot.time_s, snapshot.own.heading_deg
        old = [s for s in self._symbols if now - s[0] <= hold_s]
        seen = []
        for emitter in snapshot.emitters:
            bearing, label = heading + emitter.relative_deg, emitter.label
            unread = not label or "?" in label
            matches = [s for s in old if abs(wrap180(s[1] - bearing)) <= self.SAME_DEG
                       and (unread or s[2] == label or not s[2] or "?" in s[2])]
            if matches:
                match = min(matches, key=lambda s: abs(wrap180(s[1] - bearing)))
                old.remove(match)
                if unread:  # half faded: keep the text from when it was clear
                    label = match[2] or label
            seen.append((now, bearing, label))
        self._symbols = seen + old
        # Stored as true bearings, so a held symbol stays put while we turn.
        snapshot.emitters = [Emitter(wrap180(b - heading), text) for _, b, text in self._symbols]

        self._lamps |= {name: now for name in snapshot.tracked_by}
        self._lamps = {name: t for name, t in self._lamps.items() if now - t <= hold_s}
        snapshot.tracked_by = list(self._lamps)

        fresh = [(now, heading + hit.relative_deg, hit) for hit in snapshot.radar]
        kept = [old for old in self._radar if now - old[0] <= hold_s and not any(
            old[2].kind == hit.kind and abs(wrap180(old[1] - bearing)) <= self.SAME_DEG / 2
            and abs(old[2].range_m - hit.range_m) <= max(500, self.SAME_RANGE * hit.range_m)
            for _, bearing, hit in fresh)]
        self._radar = fresh + kept
        snapshot.radar = [replace(hit, relative_deg=wrap180(bearing - heading))
                          for _, bearing, hit in self._radar]


class Engine:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.tracker = Tracker()
        self._target_id: int | None = None
        self._fuel = FuelGauge()
        self._scopes = ScopeMemory()

    def update(self, snapshot: Snapshot) -> Advice | None:
        """Advice for this moment, or None when there is no player aircraft."""
        tracks = self.tracker.update(snapshot)
        own = snapshot.own
        if own is None:
            self._target_id = None
            self._fuel.reset()
            self._scopes = ScopeMemory()
            return None
        self._scopes.update(snapshot, self.settings.rwr_hold_s)
        everyone = [self._geometry(own, t, snapshot.time_s) for t in tracks]
        unknown_radar = self._match_radar(everyone, snapshot.radar)
        missiles = [e for e in snapshot.emitters if e.source == "missile"]
        unknown_emitters = self._match_rwr(
            everyone, [e for e in snapshot.emitters if e.source != "missile"])
        sites = self._assess_sites(own, snapshot.sites, everyone)
        unknown_emitters = self._match_site_emitters(sites, unknown_emitters)

        hostiles = [a for a in everyone if a.track.side is Side.HOSTILE]
        for a in hostiles:
            self._score_risk(a)
        for a in hostiles:
            self._score_target(a, hostiles)
        threats = sorted((a for a in hostiles if a.risk >= 0.05), key=lambda a: -a.risk)
        targets = self._rank_targets(hostiles)

        # An unmatched emitter may be friendly or far away, so it adds only a little.
        risk = _combine([a.risk for a in threats] + [0.15] * min(len(unknown_emitters), 3)
                        + self._site_risks(sites)
                        + ([self.settings.tracked_risk] if snapshot.tracked_by else [])
                        + ([self.settings.missile_risk] if missiles else []))
        warnings = [f"{kind} radar is tracking you" for kind in snapshot.tracked_by]
        warnings += [f"{e.description} at {clock(e.relative_deg)}" for e in missiles]
        if reaching := sorted((s for s in sites if s.in_reach), key=lambda s: s.range_m):
            near = reaching[0]
            others = f" and {len(reaching) - 1} more" if len(reaching) > 1 else ""
            warnings.append(f"inside the reach of a known {near.site.kind} at "
                            f"{clock(near.relative_deg)}, {near.range_m / 1000:.0f} km{others}")
        if own.ias_kmh < self.settings.low_speed_kmh:
            warnings.append(f"slow ({own.ias_kmh:.0f} km/h IAS): little energy to defend with")
            risk = min(1.0, risk * 1.2)
        minutes = self._fuel.update(snapshot.time_s, own.fuel_kg)
        if minutes is not None:
            if minutes < self.settings.low_fuel_minutes:
                warnings.append(f"about {minutes:.0f} min of fuel left: plan the trip home")
        elif own.fuel_fraction is not None and own.fuel_fraction < self.settings.low_fuel:
            warnings.append(f"tank {own.fuel_fraction:.0%} full: plan the trip home")

        posture, action = self._decide(own, risk, threats, targets, unknown_emitters)
        if missiles:
            relative = min((e.relative_deg for e in missiles), key=abs)
            posture = "DEFEND"
            action = (f"missile at {clock(relative)}: turn to "
                      f"{self._beam(own, own.heading_deg + relative):03d} to put it on your beam")
        if posture == "ENGAGE" and snapshot.tracked_by:
            posture, action = "CAUTION", f"a radar is tracking you; {action}"
        if posture == "CLEAR" and snapshot.tracked_by:
            posture, action = "CAUTION", "a radar is tracking you; be ready to defend"
        if posture == "CLEAR" and reaching:
            posture, action = "CAUTION", "nothing spotted worth attacking"
        if not targets and posture != "DEFEND" and sites and sites[0].score > 0:
            best = sites[0]
            action += (f". Known target, not seen: {best.site.kind} at {clock(best.relative_deg)}, "
                       f"{best.range_m / 1000:.0f} km, heading {round(best.bearing_deg) % 360:03d}")
        return Advice(posture, risk, action, threats, targets,
                      unknown_emitters, unknown_radar, warnings, everyone, sites, minutes)

    @staticmethod
    def _geometry(own: OwnShip, track: Track, now: float) -> Assessment:
        east, north = track.predicted(now)
        de, dn = east - own.east, north - own.north
        distance, bearing = range_bearing(de, dn)
        closing = None
        if track.velocity and distance > 1:
            ve, vn = own.velocity
            closing = -((track.velocity[0] - ve) * de + (track.velocity[1] - vn) * dn) / distance
        nose_on = 0.5
        if track.heading_deg is not None:
            off = wrap180(track.heading_deg - (bearing + 180))
            nose_on = (1 + math.cos(math.radians(off))) / 2
        return Assessment(track, east, north, distance, bearing, wrap180(bearing - own.heading_deg),
                          closing, nose_on, now - track.seen_s)

    def _match_radar(self, everyone: list[Assessment], hits: list[RadarHit]) -> list[RadarHit]:
        """Mark tracks the radar also sees; return hits that match nothing on the map."""
        s, unknown = self.settings, []
        for hit in hits:
            if hit.kind == "missile":  # the map never shows these
                unknown.append(hit)
                continue
            candidates = []
            for a in everyone:
                angle = abs(wrap180(a.relative_deg - hit.relative_deg)) / s.radar_tolerance_deg
                gate = max(500.0, s.radar_tolerance_range * a.range_m)
                distance = abs(a.range_m - hit.range_m) / gate
                if a.track.kind.airborne and angle <= 1 and distance <= 1:
                    candidates.append((angle + distance, a.track.id, a))
            if candidates:
                min(candidates)[2].on_radar = True
            else:
                unknown.append(hit)
        return unknown

    @staticmethod
    def _could_be(emitter: Emitter, kind: Kind) -> bool:
        return {"aircraft": kind.airborne, "SAM": kind is Kind.AIR_DEFENCE,
                "naval": False}.get(emitter.source, kind is not Kind.GROUND)

    def _match_rwr(self, everyone: list[Assessment], emitters: list[Emitter]) -> list[Emitter]:
        """Attribute each emitter to the nearest plausible track along its bearing."""
        unknown = []
        for emitter in emitters:
            candidates = [
                (a.track.side is not Side.HOSTILE, a.range_m, a.track.id, a) for a in everyone
                if self._could_be(emitter, a.track.kind)
                and abs(wrap180(a.relative_deg - emitter.relative_deg))
                <= self.settings.rwr_tolerance_deg]
            if candidates:
                min(candidates)[3].emitting = True
            else:
                unknown.append(emitter)
        return unknown

    def _assess_sites(self, own: OwnShip, sites: list[Site],
                      everyone: list[Assessment]) -> list[SiteAssessment]:
        s = self.settings
        seen = [a for a in everyone if a.track.side is Side.HOSTILE and not a.track.kind.airborne]
        sams = [site for site in sites if site.kind.endswith("SAM")]
        result = []
        for site in sites:
            if any(math.hypot(a.east - site.east, a.north - site.north) < s.site_seen_radius
                   for a in seen):
                continue
            distance, bearing = range_bearing(site.east - own.east, site.north - own.north)
            relative = wrap180(bearing - own.heading_deg)
            a = SiteAssessment(site, distance, bearing, relative,
                               in_reach=distance < site.threat_range_m)
            ahead = (1 + math.cos(math.radians(relative))) / 2
            guards = sum(sam is not site and math.hypot(sam.east - site.east,
                                                        sam.north - site.north) < 15000
                         for sam in sams)
            a.score = (s.site_value.get(site.kind, 0.0) / (1 + (distance / s.strike_range) ** 2)
                       * (0.4 + 0.6 * ahead) * (1 - 0.2 * min(guards, 3)))
            a.reasons.append(f"{distance / 1000:.0f} km")
            if site.threat_range_m:
                a.reasons.append(f"air defence reaches {site.threat_range_m / 1000:.0f} km")
            if guards:
                a.reasons.append("another SAM site nearby" if guards == 1
                                 else f"{guards} other SAM sites nearby")
            if not site.exact:
                a.reasons.append("position approximate")
            result.append(a)
        return sorted(result, key=lambda a: -a.score)

    def _match_site_emitters(self, sites: list[SiteAssessment],
                             emitters: list[Emitter]) -> list[Emitter]:
        """An emitter with no live marker may be a known site that has us in reach."""
        unknown = []
        for emitter in emitters:
            source = emitter.source
            candidates = [
                a for a in sites if source != "aircraft"
                and (a.site.kind in SHIPS if source == "naval"
                     else a.in_reach and not (source == "SAM" and a.site.kind in SHIPS))
                and abs(wrap180(a.relative_deg - emitter.relative_deg))
                <= self.settings.rwr_tolerance_deg]
            if candidates:
                match = min(candidates, key=lambda a: a.range_m)
                if not match.emitting:
                    match.emitting = True
                    match.reasons.append("matches an RWR emitter")
            else:
                unknown.append(emitter)
        return unknown

    @staticmethod
    def _site_risks(sites: list[SiteAssessment]) -> list[float]:
        """Only the worst counts: these overlap, and any of them may already be destroyed."""
        return [max((0.3 * (1 - a.range_m / a.site.threat_range_m) + (0.2 if a.emitting else 0)
                     for a in sites if a.in_reach), default=0.0)]

    def _score_risk(self, a: Assessment) -> None:
        kind = a.track.kind
        reach = self.settings.threat_range[kind]
        proximity = 1 / (1 + (a.range_m / reach) ** 2)
        a.risk_reasons.append(f"{a.range_m / 1000:.1f} km")
        if kind.airborne:
            closing = min(max((a.closing_ms or 0.0) / 500, 0.0), 1.0)
            intent = 0.25 + 0.45 * a.nose_on + 0.2 * closing
            if a.nose_on > 0.85:
                a.risk_reasons.append("nose on you")
            if closing > 0.3:
                a.risk_reasons.append(f"closing {a.closing_ms:.0f} m/s")
            if abs(a.relative_deg) > 120:
                intent += 0.1
                a.risk_reasons.append("behind you")
        else:
            intent = 0.7
        risk = proximity * intent
        if a.emitting:
            # Radar reaches further than the proximity curve assumes.
            risk = _combine([risk, 0.35 / (1 + (a.range_m / (3 * reach)) ** 2)])
            a.risk_reasons.append("matches an RWR emitter")
        if a.age_s > 1:
            risk *= max(0.3, 1 - a.age_s / 10)
            a.risk_reasons.append(f"last seen {a.age_s:.0f} s ago")
        a.risk = risk

    def _score_target(self, a: Assessment, hostiles: list[Assessment]) -> None:
        s, kind = self.settings, a.track.kind
        if a.age_s > 2 or s.target_value[kind] == 0:
            return
        reach = 1 / (1 + (a.range_m / s.engage_range) ** 2)
        ahead = (1 + math.cos(math.radians(a.relative_deg))) / 2
        a.score_reasons.append(f"{a.range_m / 1000:.1f} km")
        if ahead > 0.9:
            a.score_reasons.append("in front of you")
        aspect = 1.0
        if kind.airborne:
            aspect = 1 - 0.6 * a.nose_on
            if a.nose_on < 0.2:
                a.score_reasons.append("flying away from you")
        score = s.target_value[kind] * reach * (0.2 + 0.8 * ahead) * aspect
        if a.on_radar:
            score = _combine([score, 0.2])
            a.score_reasons.append("on your radar")

        guards = [b for b in hostiles if b is not a and b.track.kind is not Kind.GROUND
                  and math.hypot(b.track.east - a.track.east,
                                 b.track.north - a.track.north) < s.support_radius]
        danger = _combine([a.risk] + [0.2] * len(guards))
        if guards:
            a.score_reasons.append(f"{len(guards)} defender(s) nearby")
        elif kind.airborne:
            a.score_reasons.append("isolated")
        a.score = score * (1 - s.risk_aversion * danger)

    def _rank_targets(self, hostiles: list[Assessment]) -> list[Assessment]:
        targets = sorted((a for a in hostiles if a.score >= self.settings.min_target_score),
                         key=lambda a: -a.score)
        current = next((a for a in targets if a.track.id == self._target_id), None)
        if current and targets[0].score < current.score * self.settings.switch_margin:
            targets.remove(current)
            targets.insert(0, current)
        self._target_id = targets[0].track.id if targets else None
        return targets

    @staticmethod
    def _beam(own: OwnShip, bearing_deg: float) -> int:
        """The nearer heading that puts this bearing at 90 degrees."""
        return round(min((bearing_deg + 90, bearing_deg - 90),
                         key=lambda h: abs(wrap180(h - own.heading_deg)))) % 360

    def _decide(self, own, risk, threats, targets, unknown_emitters) -> tuple[str, str]:
        s = self.settings
        if risk >= s.defend_risk and threats:
            top = threats[0]
            return "DEFEND", (f"turn to {self._beam(own, top.bearing_deg):03d} to put the {top.track.kind.value} at "
                              f"{clock(top.relative_deg)} on your beam")
        if targets:
            best = targets[0]
            what = (f"{best.track.kind.value} at {clock(best.relative_deg)}, "
                    f"heading {round(best.bearing_deg) % 360:03d}")
            if risk >= s.caution_risk:
                return "CAUTION", f"possible target: {what}; watch the threats below first"
            return "ENGAGE", f"suggested target: {what}"
        if threats and risk >= s.caution_risk:
            return "CAUTION", f"no good target; keep clear of {clock(threats[0].relative_deg)}"
        if unknown_emitters:
            return "CAUTION", (f"{unknown_emitters[0].description} at {clock(unknown_emitters[0].relative_deg)} "
                               "with nothing on the map there")
        return "CLEAR", "no good target or serious threat on the map"
