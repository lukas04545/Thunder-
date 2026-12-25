import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from wtadvisor import (Client, Contact, Emitter, Engine, GameError, Kind, OwnShip, RadarHit,
                       Settings, Side, Snapshot, parse_frame)
from wtadvisor.__main__ import render
from wtadvisor.demo import frames
from wtadvisor.options import SPEC, Options
from wtadvisor.session import Session, snapshot_from

OWN = OwnShip(0, 0, heading_deg=0, speed_ms=250, ias_kmh=700, altitude_m=4000)


def hostile(east, north, heading=None, kind=Kind.FIGHTER, side=Side.HOSTILE):
    return Contact(east, north, side, kind, heading)


def advise(*contacts, own=OWN, engine=None, t=0.0, **extra):
    return (engine or Engine()).update(Snapshot(t, own, list(contacts), **extra))


def test_parse_frame():
    s = parse_frame(next(frames()), 0)
    assert (s.own.east - 32768, s.own.north + 32768) == pytest.approx((0, 0))
    assert s.own.heading_deg == pytest.approx(0)
    assert s.own.speed_ms == pytest.approx(250)
    assert [(c.side, c.kind) for c in s.contacts] == [
        (Side.HOSTILE, Kind.AIR_DEFENCE), (Side.HOSTILE, Kind.FIGHTER),
        (Side.HOSTILE, Kind.BOMBER), (Side.FRIENDLY, Kind.FIGHTER)]
    assert s.contacts[1].north - s.own.north == pytest.approx(32000)
    assert s.contacts[1].heading_deg == pytest.approx(186)


@pytest.mark.parametrize("change, status", [
    ({"map": {"valid": False}}, "not in a battle"),
    ({"indicators": {"valid": True, "army": "tank"}}, "not in an aircraft"),
    ({"state": {"valid": False}}, "no player"),
    ({"objects": []}, "no player")])
def test_unusable_frames_give_a_reason(change, status):
    s = parse_frame(next(frames()) | change, 0)
    assert s.own is None and status in s.status
    assert Engine().update(s) is None


def test_hex_colours():
    frame = next(frames())
    for obj, colour in zip(frame["objects"][1:], ["#fa0C00", "#174DFF", "#39D921", "#ffffff"]):
        del obj["color[]"]
        obj["color"] = colour
    assert [c.side for c in parse_frame(frame, 0).contacts] == [
        Side.HOSTILE, Side.FRIENDLY, Side.FRIENDLY, Side.UNKNOWN]


def test_velocity_when_markers_refresh_slower_than_polls():
    engine = Engine()
    for tick in range(13):
        t = tick * 0.5
        advice = advise(hostile(0, 20000 - 300 * int(t), 180), engine=engine, t=t)
    assert len(engine.tracker.tracks) == 1
    assert engine.tracker.tracks[0].velocity[1] == pytest.approx(-300, abs=30)
    assert advice.threats[0].closing_ms == pytest.approx(550, abs=30)


def test_crossing_contacts_keep_their_identity():
    engine = Engine()
    for tick in range(40):
        x = -2000 + 100 * tick
        advise(hostile(x, 10000, 90), hostile(-x, 10300, 270), engine=engine, t=tick * 0.5)
    first, second = engine.tracker.tracks
    assert first.velocity[0] == pytest.approx(200, abs=1)
    assert second.velocity[0] == pytest.approx(-200, abs=1)


def test_tracks_expire_and_reset_on_a_new_map():
    engine = Engine()
    advise(hostile(0, 5000), engine=engine, map_id=1)
    advise(engine=engine, t=5, map_id=1)
    assert len(engine.tracker.tracks) == 1
    advise(engine=engine, t=9, map_id=1)
    assert not engine.tracker.tracks
    advise(hostile(0, 5000), engine=engine, t=10, map_id=1)
    advise(engine=engine, t=10.5, map_id=2)
    assert not engine.tracker.tracks


def test_risk_ordering():
    def risk(*args, **kw):
        return advise(hostile(*args), **kw).risk
    assert risk(0, 4000, 180) > risk(0, 12000, 180)
    assert risk(0, 4000, 180) > risk(0, 4000, 0)
    assert risk(0, 4000, 180, emitters=[Emitter(5)]) > risk(0, 4000, 180)
    assert risk(0, 4000, 180, Kind.FIGHTER) > risk(0, 4000, 180, Kind.BOMBER)


def test_defend_turns_the_short_way_to_the_beam():
    advice = advise(hostile(500, 2000, 194), hostile(0, 3000, 180), emitters=[Emitter(14)])
    assert advice.posture == "DEFEND"
    assert "turn to 284" in advice.action


def test_prefers_isolated_target_flying_away():
    advice = advise(hostile(-1000, 6000, 350), hostile(1000, 6000, 190))
    assert advice.targets[0].track.east == -1000


def test_friendlies_and_unknowns_are_never_targets():
    advice = advise(hostile(0, 2000, 0, side=Side.FRIENDLY),
                    hostile(500, 2000, 0, side=Side.UNKNOWN),
                    radar=[RadarHit(0, 2000), RadarHit(30, 9000)])
    assert not advice.targets and not advice.threats
    assert advice.unknown_radar == [RadarHit(30, 9000)]


def test_unmatched_emitter_is_reported():
    advice = advise(emitters=[Emitter(-90)])
    assert advice.posture == "CAUTION" and "9 o'clock" in advice.action


def test_target_does_not_flicker():
    engine = Engine()
    advise(hostile(-1000, 6000, 0), hostile(1000, 6100, 0), engine=engine)
    advice = advise(hostile(-1000, 6100, 0), hostile(1000, 6000, 0), engine=engine, t=0.5)
    assert advice.targets[0].track.east == -1000


def test_role_filters_targets():
    contacts = [hostile(0, 5000, 0), hostile(0, 5000, kind=Kind.GROUND)]
    for role, kind in (("air", Kind.FIGHTER), ("ground", Kind.GROUND)):
        advice = advise(*contacts, engine=Engine(Settings.for_role(role)))
        assert {a.track.kind for a in advice.targets} == {kind}


def test_demo_runs_through_every_posture_that_matters():
    engine, seen = Engine(), set()
    for frame in frames():
        advice = engine.update(snapshot_from(json.loads(json.dumps(frame))))
        assert 0 <= advice.risk <= 1 and render(advice)
        seen.add(advice.posture)
    assert {"DEFEND", "ENGAGE"} <= seen


def fly_fuel(start_kg, burn_kg_s, seconds, full_kg=4000):
    engine = Engine()
    for tick in range(seconds * 2 + 1):
        fuel = int(start_kg - burn_kg_s * tick / 2)  # the game reports whole kilograms
        own = OwnShip(0, 0, 0, 250, 700, 4000, fuel_kg=fuel, fuel_fraction=fuel / full_kg)
        advice = advise(own=own, engine=engine, t=tick / 2)
    return engine, advice


def test_fuel_is_judged_by_minutes_not_tank_fraction():
    _, advice = fly_fuel(540, 0.64, 60)  # 13% of a full tank, 13 minutes
    assert advice.fuel_minutes == pytest.approx(13, abs=1)
    assert not advice.warnings
    engine, advice = fly_fuel(540, 3, 60)
    assert advice.fuel_minutes == pytest.approx(2, abs=0.2)
    assert "2 min" in advice.warnings[0]
    refuelled = OwnShip(0, 0, 0, 0, 700, 0, fuel_kg=3000, fuel_fraction=0.75)
    assert advise(own=refuelled, engine=engine, t=61).fuel_minutes is None


def test_client_over_http():
    frame = next(frames())
    bodies = {"/state": frame["state"], "/indicators": frame["indicators"],
              "/map_obj.json": frame["objects"], "/map_info.json": frame["map"]}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(bodies[self.path]).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    client = Client(url)
    assert parse_frame(client.fetch(), 0).own is not None
    bodies["/map_info.json"] = {"valid": False}
    assert client.fetch()["map"] == frame["map"]  # asked for again only after a while
    client.MAP_EVERY_S = 0
    assert client.fetch()["map"] == {"valid": False}
    server.shutdown()
    server.server_close()
    with pytest.raises(GameError):
        Client(url).fetch()


def test_web_view():
    from wtadvisor.web import WebView, to_json
    engine = Engine()
    snapshot = snapshot_from(next(frames()))
    snapshot.radar.append(RadarHit(-120, 3000))
    view = WebView(0, lambda: b"picture")
    try:
        view.publish(to_json(snapshot, engine.update(snapshot)))

        def get(path):
            with urllib.request.urlopen(view.url + path) as response:
                return response.read()
        data = json.loads(get("/data"))
        assert data["own"]["x"] == data["own"]["y"] == 32768
        assert len(data["contacts"]) == 4 and data["mapSize"] == [65536, 65536]
        assert {*data["threats"], *data["targets"]} <= {c["id"] for c in data["contacts"]}
        assert data["radar"][0]["clock"] == "8 o'clock"
        assert get("/map.img?x") == b"picture" and b"<canvas" in get("/")
        with pytest.raises(urllib.error.HTTPError):
            get("/../pyproject.toml")
        view.publish(to_json(Snapshot(0, None, status="not in a battle"), None))
        assert json.loads(get("/data")) == {"status": "not in a battle"}
    finally:
        view.close()


def nuclear_source():
    """A tiny stand-in for the site's files. Team 2's fields lie north, team 1's south."""
    def record(name, team, x, z, unit=None, fixed="fixed", runway=False):
        return {"name": f"t{team}_{name}", "team": team, "world_pos": [x, 0, z],
                "runtime_position_kind": fixed,
                "runways": [{"start": [x - 500, 0, z], "end": [x + 500, 0, z]}] if runway else [],
                "units_by_era": {era: [{"name": unit}] if unit else [] for era in ("old", "new")}}
    records = [
        record("airfield_01", 1, 0, -20000, runway=True),
        record("airfield_main", 1, 9000, -25000, runway=True),
        record("airfield_01", 2, 0, 20000, runway=True),
        record("airfield_main", 2, 9000, 25000, runway=True),
        record("fuel_storage_large_01", 2, 0, 10000),
        record("fuel_storage_large_01", 1, 0, -10000),
        record("long_sam_site_01", 2, 5000, 15000, "sam"),
        record("sam_cover_foundation_01", 2, 5100, 15000, "sam"),
        record("mlrs_01", 2, -9000, 9000, "x_mlrs", fixed="random_spawn_area_center"),
        record("mlrs_02", 2, -9000, 9000, "x_mlrs", fixed="random_spawn_area_center")]
    gun = {"weapons": [{"ai_maximum": 70000, "effective_maximum": 60000}]}
    files = {"version.json": {"version": "1"}, "map_data.json": records,
             "unit_specs.json": {"sam": gun, "x_mlrs": gun},
             "presets.json": {"presets": [
                 {"id": "old", "label": "Old", "rank_range": [0, 30]},
                 {"id": "new", "label": "New", "rank_range": [31, 50]}]}}
    return lambda path: files.get(path, [])


def nuclear_snapshot(friendly_z):
    """We sit at world (0, 0) heading north, seeing both sides' airfields."""
    frame = next(frames())
    x = lambda e: 0.5 + e / 65536
    y = lambda n: 0.5 - n / 65536
    for sign, colour in ((1, "#174DFF"), (-1, "#fa0C00")):
        for e, n in ((0, 20000), (9000, 25000)):
            z = n * sign * friendly_z
            frame["objects"].append({"type": "airfield", "color": colour, "sx": x(e - 500),
                                     "ex": x(e + 500), "sy": y(z), "ey": y(z)})
    return parse_frame(frame, 0)


def test_nuclear_sites(tmp_path):
    from wtadvisor.intel import Intel, IntelError, load
    source, cache = nuclear_source(), tmp_path / "c" / "nuclear.json"
    data = load(cache, source)
    snapshot = nuclear_snapshot(friendly_z=-1)
    intel = Intel(data, 13.0)
    intel.update(snapshot)
    assert snapshot.intel_status == "Known sites: Archipelago, New scenario"
    found = {s.kind: s for s in snapshot.sites}
    assert len(snapshot.sites) == 5  # escorts dropped, one battery merged, no friendly sites
    fuel = found["fuel depot"]
    assert (fuel.east - snapshot.own.east, fuel.north - snapshot.own.north) == pytest.approx(
        (0, 10000), abs=1)
    assert found["long-range SAM"].threat_range_m == 60000
    assert found["rocket artillery"].threat_range_m == 0 and not found["rocket artillery"].exact

    swapped = nuclear_snapshot(friendly_z=1)
    Intel(data, 9.0).update(swapped)
    assert [s.kind for s in swapped.sites] == ["airfield", "main airfield", "fuel depot"]
    assert "Old" in swapped.intel_status

    other = parse_frame(next(frames()), 0)
    intel.update(other)
    Intel(data, 13.0).update(other := parse_frame(next(frames()), 0))
    assert not other.sites and "not recognised" in other.intel_status

    def offline(path):
        raise OSError("offline")
    assert load(cache, offline) == data
    with pytest.raises(IntelError):
        load(tmp_path / "missing.json", offline)


def test_known_sites_in_advice():
    from wtadvisor import Site
    sites = [Site("fuel depot", 0, 20000, 0, True), Site("long-range SAM", 20000, 0, 60000, True)]
    quiet = advise()
    advice = advise(sites=sites, emitters=[Emitter(88)])
    assert "Known target, not seen: fuel depot at 12 o'clock, 20 km" in advice.action
    assert "long-range SAM at 3 o'clock" in advice.warnings[0]
    assert not advice.unknown_emitters and advice.sites[1].emitting
    assert quiet.risk < advice.risk < 0.5
    assert (quiet.posture, advice.posture) == ("CLEAR", "CAUTION")
    assert "may be destroyed" in render(advice)
    # A live marker takes over from the known site, and a live target comes first.
    live = advise(hostile(300, 20000, kind=Kind.GROUND), hostile(0, 5000, 0), sites=sites)
    assert [a.site.kind for a in live.sites] == ["long-range SAM"]
    assert "not seen" not in live.action
    air = advise(sites=sites, engine=Engine(Settings.for_role("air")))
    assert "not seen" not in air.action and air.warnings


def test_missile_overrides_everything_and_holds_while_it_blinks():
    engine = Engine()
    target = hostile(0, 6000, 0)
    advice = advise(target, engine=engine, emitters=[Emitter(80, "MSL")])
    assert advice.posture == "DEFEND" and advice.risk >= 0.9
    assert advice.action == "missile at 3 o'clock: turn to 350 to put it on your beam"
    assert not advice.unknown_emitters
    assert advise(target, engine=engine, t=0.9).posture == "DEFEND"
    assert advise(target, engine=engine, t=1.2).posture == "ENGAGE"


def test_blinking_rwr_is_held_for_a_second():
    engine = Engine()

    def step(t, *emitters, heading=0, tracked=()):
        own = OwnShip(0, 0, heading, 250, 700, 4000)
        snapshot = Snapshot(t, own, emitters=list(emitters), tracked_by=list(tracked))
        engine.update(snapshot)
        return [(round(e.relative_deg), e.label) for e in snapshot.emitters], snapshot.tracked_by
    assert step(0, Emitter(30, "M29"), tracked=["SAM"]) == ([(30, "M29")], ["SAM"])
    assert step(0.5, heading=20) == ([(10, "M29")], ["SAM"])       # off, and we turned
    assert step(0.9, Emitter(33, "M?9")) == ([(33, "M29")], ["SAM"])  # same symbol, half faded
    assert step(1.8) == ([(33, "M29")], [])                        # counts from the last ping
    assert step(2.0) == ([], [])
    # Different symbols on nearly the same bearing stay apart.
    assert len(step(3, Emitter(0, "M29"), Emitter(5, "MSL"))[0]) == 2
    assert len(step(3.2, Emitter(1, "M29"))[0]) == 2


def test_radar_contacts_are_held_and_missiles_kept_apart():
    engine = Engine()
    fighter = hostile(0, 9000, 180)

    def step(t, *hits):
        return advise(fighter, engine=engine, t=t, radar=list(hits))
    advice = step(0, RadarHit(1, 9000, "aircraft"), RadarHit(0, 9000, "missile"))
    assert advice.targets[0].on_radar
    assert [h.kind for h in advice.unknown_radar] == ["missile"]
    assert step(0.8).targets[0].on_radar
    advice = step(0.9, RadarHit(2, 8800, "aircraft"))  # the same one, moved: no double
    assert [h.kind for h in advice.unknown_radar] == ["missile"]
    assert not step(2.0).targets[0].on_radar


def test_rwr_text_limits_what_it_can_match():
    from wtadvisor import Site
    ship = Site("destroyer", 0, 50000, 35000, False)
    sam = Site("long-range SAM", 0, 20000, 60000, True)
    fighter = hostile(0, 9000, 180)

    def matched(label, *contacts):
        advice = advise(*contacts, sites=[ship, sam], emitters=[Emitter(0, label)])
        return ([a.track.kind for a in advice.contacts if a.emitting]
                + [a.site.kind for a in advice.sites if a.emitting]
                + [e.description for e in advice.unknown_emitters])
    assert matched("M29", fighter) == [Kind.FIGHTER]
    assert matched("M29") == ["Aircraft radar (M29)"]
    assert matched("NVL", fighter) == ["destroyer"]
    assert matched("SA10", fighter) == ["long-range SAM"]
    assert matched("", fighter) == [Kind.FIGHTER]


def test_recordings_from_before_labels_still_replay():
    frame = next(frames()) | {"emitters": [10.0, [20.0, "NVL"]]}
    assert snapshot_from(frame).emitters == [Emitter(10.0), Emitter(20.0, "NVL")]


def test_options_are_checked_saved_and_restored(tmp_path):
    path = tmp_path / "new" / "settings.json"
    options = Options(path)
    assert options.values == {item["key"]: item["default"] for item in SPEC}
    options.update({"polls_per_s": 20, "role": "air", "nuclear": True, "battle_rating": 12.7})
    assert Options(path).values == options.values
    for bad in ({"polls_per_s": 0}, {"polls_per_s": "5"}, {"polls_per_s": True}, {"role": "x"},
                {"nuclear": 1}, {"nope": 1}, [], {"polls_per_s": 5, "role": "x"}):
        with pytest.raises(ValueError):
            options.update(bad)
    assert options["polls_per_s"] == 20
    path.write_text('{"polls_per_s": 999, "gone": 1, "role": "ground"}')
    assert (Options(path)["polls_per_s"], Options(path)["role"]) == (10, "ground")
    path.write_text("broken")
    assert Options(path)["role"] == "any"


def test_changed_options_apply_to_the_next_frame():
    options = Options()
    session = Session(options)
    all_frames = list(frames())
    _, advice = session.advise(all_frames[0])
    assert advice.targets
    options.update({"role": "ground", "defend_pct": 20, "caution_pct": 10})
    _, advice = session.advise(all_frames[60])
    assert advice.posture == "DEFEND"
    assert not any(a.track.kind.airborne for a in advice.targets)


def test_a_setting_that_cannot_work_says_why(monkeypatch):
    from wtadvisor import intel

    def fail():
        raise intel.IntelError("offline")
    monkeypatch.setattr(intel, "load", fail)
    options = Options()
    options.update({"nuclear": True})
    _, advice = Session(options).advise(next(frames()))
    assert advice and "offline" in options.notes["nuclear"]
    with pytest.raises(SystemExit):
        Session(options, strict=True).advise(next(frames()))


def test_options_over_http(tmp_path):
    from wtadvisor.web import WebView
    options = Options(tmp_path / "s.json")
    view = WebView(0, options=options, live=False)

    def post(body, path="/options", kind="application/json"):
        request = urllib.request.Request(view.url + path, body.encode(), {"Content-Type": kind})
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())
    try:
        answer = post('{"rwr_hold_s": 2.5}')
        assert answer["values"]["rwr_hold_s"] == options["rwr_hold_s"] == 2.5
        assert "polls_per_s" not in {item["key"] for item in answer["spec"]}
        for body, kind in (('{"rwr_hold_s": 99}', "application/json"), ("junk", "application/json"),
                           ('{"rwr_hold_s": 3}', "text/plain")):  # what another site could send
            with pytest.raises(urllib.error.HTTPError):
                post(body, kind=kind)
        assert options["rwr_hold_s"] == 2.5
        assert post("{}", "/options/reset")["values"]["rwr_hold_s"] == 1
    finally:
        view.close()


def test_scope_reading():
    np = pytest.importorskip("numpy")
    from wtadvisor.scopes import merge_baseline, read_b_scope, read_rwr
    green = (0, 255, 0)
    empty = np.full((201, 201, 3), 40, np.uint8)
    yy, xx = np.mgrid[:201, :201]
    empty[abs(np.hypot(xx - 100, yy - 100) - 60) < 1] = green  # range ring

    rwr = empty.copy()
    rwr[96:105, 168:172] = rwr[96:105, 174:178] = green  # two digits, one symbol, 3 o'clock
    rwr[20:28, 97:104] = green                           # 12 o'clock
    assert sorted(e.relative_deg for e in read_rwr(rwr, green, empty)) == pytest.approx(
        [0, 90], abs=2)

    radar = np.zeros((201, 201, 3), np.uint8)
    radar[48:53, 148:153] = green
    hit, = read_b_scope(radar, green, half_angle_deg=60, range_km=40)
    assert (hit.relative_deg, hit.range_m) == pytest.approx((30, 30000), abs=1)

    with pytest.raises(ValueError, match="calibrate"):
        read_rwr(rwr[:100], green, empty)

    # A baseline frame caught before the ring was drawn must not hide it from the others.
    merged = merge_baseline([np.zeros_like(empty), empty], green)
    assert read_rwr(empty, green, merged) == []
