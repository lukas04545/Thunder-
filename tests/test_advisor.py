import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from wtadvisor import (Client, Contact, Emitter, Engine, GameError, Kind, OwnShip, RadarHit,
                       Settings, Side, Snapshot, parse_frame)
from wtadvisor.__main__ import render, snapshot_from
from wtadvisor.demo import frames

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
    assert parse_frame(Client(url).fetch(), 0).own is not None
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
