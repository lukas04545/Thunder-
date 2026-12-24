import pytest

from flightlab import (Aircraft, AileronRoll, Autopilot, Controls, Immelmann,
                       InitialConditions, Loop, Waypoint, WaypointFollower)
from flightlab.navigation import range_bearing
from flightlab.sim import wrap180

DT = 1 / 60


def fly(aircraft, control, seconds, until=lambda: False):
    """Step `aircraft` with control(state), returning every state."""
    states = [aircraft.state]
    for _ in range(int(seconds / DT)):
        states.append(aircraft.step(control(states[-1]), DT))
        assert not aircraft.crashed, f"crashed at t={states[-1].time_s:.1f}"
        if until():
            break
    return states


def test_initial_conditions_are_respected():
    s = Aircraft(InitialConditions(altitude_ft=30000, airspeed_kt=280, heading_deg=200,
                                   pitch_deg=5, roll_deg=-30)).state
    assert s.altitude_ft == pytest.approx(30000, abs=5)
    assert s.airspeed_kt == pytest.approx(280, abs=2)
    assert s.heading_deg == pytest.approx(200, abs=0.5)
    assert s.pitch_deg == pytest.approx(5, abs=0.5)
    assert s.roll_deg == pytest.approx(-30, abs=0.5)


def test_simulation_is_deterministic():
    def run():
        ac, ap = Aircraft(), Autopilot(DT)
        return fly(ac, lambda s: ap.hold(s, 21000, 45, 380), 10)[-1]
    assert run() == run()


def test_crash_is_detected_and_final():
    ac = Aircraft(InitialConditions(altitude_ft=2000, airspeed_kt=400, pitch_deg=-60))
    for _ in range(600):
        ac.step(Controls(), DT)
    assert ac.crashed
    assert ac.step(Controls(), DT) == ac.state


@pytest.mark.parametrize("altitude,speed,heading", [
    (18000, 350, 90), (8000, 300, 270), (15000, 450, 179), (30000, 280, 10), (15000, 230, 330)])
@pytest.mark.parametrize("wind", [0, 60])
def test_hold_captures_and_stays(altitude, speed, heading, wind):
    ac = Aircraft(InitialConditions(altitude_ft=15000, airspeed_kt=350, wind_east_kt=wind))
    ap = Autopilot(DT)
    states = fly(ac, lambda s: ap.hold(s, altitude, heading, speed), 150)
    for s in states[-1200:]:
        assert s.altitude_ft == pytest.approx(altitude, abs=50)
        assert s.airspeed_kt == pytest.approx(speed, abs=5)
        assert abs(wrap180(s.track_deg - heading)) < 1
    overshoot = max((s.altitude_ft - altitude) * (1 if altitude > 15000 else -1) for s in states)
    if altitude != 15000:
        assert overshoot < 150


def test_level_turn_keeps_altitude_and_g_limit():
    ac, ap = Aircraft(InitialConditions(airspeed_kt=400)), Autopilot(DT)
    states = fly(ac, lambda s: ap.hold(s, 20000, 180, 400), 60)
    assert max(abs(s.altitude_ft - 20000) for s in states) < 300
    assert max(s.load_factor for s in states) < 9


@pytest.mark.parametrize("wind", [0, 60])
def test_waypoints_are_reached_in_order(wind):
    ac, ap = Aircraft(InitialConditions(altitude_ft=15000, wind_north_kt=wind)), Autopilot(DT)
    route = [Waypoint(0.15, 0, 18000), Waypoint(0.15, 0.15, 12000), Waypoint(0, 0, 15000)]
    nav = WaypointFollower(ap, route)
    fly(ac, nav.update, 300, until=lambda: nav.done)
    assert nav.done


def test_waypoint_inside_turning_circle_is_reached():
    ac, ap = Aircraft(), Autopilot(DT, max_bank_deg=45)
    nav = WaypointFollower(ap, [Waypoint(0, 0.015, 20000)])  # 0.9 nm abeam
    # The circle is 6 nm wide, so flying out and back takes about three minutes.
    fly(ac, nav.update, 240, until=lambda: nav.done)
    assert nav.done


def test_range_bearing():
    distance, bearing = range_bearing(0, 0, 0, 1)
    assert distance == pytest.approx(60, abs=0.1)
    assert bearing == pytest.approx(90)
    assert range_bearing(10, 179.5, 10, -179.5)[0] < 60


@pytest.mark.parametrize("heading", [0, 135])
@pytest.mark.parametrize("figure,turn", [(Loop, 0), (AileronRoll, 0), (Immelmann, 180)])
def test_figures_finish_on_heading(figure, turn, heading):
    ac = Aircraft(InitialConditions(altitude_ft=12000, airspeed_kt=420, heading_deg=heading))
    m = figure(Autopilot(DT))
    states = fly(ac, m.update, 60, until=lambda: m.done)
    end = states[-1]
    assert m.done and not m.aborted
    assert abs(wrap180(end.track_deg - heading - turn)) < 6
    assert abs(end.roll_deg) < 10
    if figure is Loop:
        assert end.altitude_ft == pytest.approx(12000, abs=1500)
        assert max(s.pitch_deg for s in states) > 80
        assert min(s.pitch_deg for s in states) < -80
    if figure is Immelmann:
        assert end.altitude_ft > 15000


@pytest.mark.parametrize("figure", [Loop, AileronRoll, Immelmann])
def test_figures_are_safe_from_minimum_entry(figure):
    ac = Aircraft(InitialConditions(altitude_ft=figure.ENTRY_AGL_FT + 20,
                                    airspeed_kt=figure.ENTRY_SPEED_KT + 2))
    ap = Autopilot(DT)
    m = figure(ap)
    fly(ac, m.update, 60, until=lambda: m.done)
    assert m.done and not m.aborted
    fly(ac, lambda s: ap.hold(s, 5000, 0, 350), 30)


def test_figure_refuses_unsafe_entry():
    ac = Aircraft(InitialConditions(altitude_ft=1000, airspeed_kt=420))
    with pytest.raises(ValueError):
        Loop(Autopilot(DT)).update(ac.state)


@pytest.mark.parametrize("roll", [0, 90, 180, -135])
@pytest.mark.parametrize("pitch,speed,altitude", [
    (60, 130, 15000), (85, 110, 15000), (0, 100, 12000), (-30, 130, 12000),
    (-80, 350, 15000), (-45, 500, 12000), (-20, 400, 4000)])
def test_recovers_from_upsets(pitch, speed, altitude, roll):
    ac = Aircraft(InitialConditions(altitude_ft=altitude, airspeed_kt=speed,
                                    pitch_deg=pitch, roll_deg=roll))
    ap = Autopilot(DT)
    states = fly(ac, lambda s: ap.hold(s, 15000, 0, 350), 150)
    end = states[-1]
    assert min(s.agl_ft for s in states) > 200
    assert end.altitude_ft == pytest.approx(15000, abs=200)
    assert abs(end.roll_deg) < 5


def test_hold_commanded_into_ground_is_refused():
    ac, ap = Aircraft(InitialConditions(altitude_ft=6000)), Autopilot(DT)
    states = fly(ac, lambda s: ap.hold(s, -5000, 0, 400), 90)
    assert min(s.agl_ft for s in states) > 200
