import json
import time

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from wtadvisor.gamemap import MapMatcher, MapWatcher, is_game_title  # noqa: E402
from wtadvisor.overlay import GREEN, RED, shapes  # noqa: E402


def scenery(size, seed, blur=3):
    noise = np.random.default_rng(seed).integers(0, 255, (*size, 3), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), blur), None, 0, 255, cv2.NORM_MINMAX)


MAP = scenery((1024, 1024), 1)


def screen(view=None, box=(420, 20, 1040, 1040)):
    """A 1920x1080 screen with part of the map drawn in box (left, top, width, height)."""
    image = scenery((1080, 1920), 2, blur=5)
    if view:
        x, y, w, h = box
        left, top, right, bottom = (round(v * 1024) for v in view)
        part = cv2.resize(MAP[top:bottom, left:right], (w, h), interpolation=cv2.INTER_CUBIC)
        for k in range(1, 9):  # the game's grid
            part[:, k * w // 9] = part[k * h // 9] = 20
        for px, py in np.random.default_rng(3).integers(20, 1000, (30, 2)):  # and its icons
            cv2.circle(part, (int(px), int(py)), 12, (250, 40, 30), -1)
        image[y:y + h, x:x + w] = part * 0.8
    return image


@pytest.fixture(scope="module")
def matcher():
    return MapMatcher(MAP)


@pytest.mark.parametrize("view", [(0, 0, 1, 1), (0.125, 0.25, 0.625, 0.75), (0.5, 0.5, 0.75, 0.75)])
def test_visible_part_is_found(matcher, view):
    size = view[2] - view[0]
    assert matcher.find(screen(view)).view == pytest.approx(view, abs=0.05 * size)


def test_full_width_map(matcher):
    view = 0.1, 0.2, 0.9, 0.65
    place = matcher.find(screen(view, (0, 0, 1920, 1080)))
    assert place.view == pytest.approx(view, abs=0.02)
    assert place.box == pytest.approx((0, 0, 1920, 1080), abs=30)


def test_map_is_followed_through_a_zoom_without_drift(matcher):
    view = 0.1, 0.1, 0.9, 0.9
    place = matcher.find(screen(view))
    for step in range(1, 15):
        edge = 0.1 + 0.02 * step
        view = edge, edge, 1 - edge, 1 - edge
        place = matcher.follow(screen(view), place)
        assert place, f"lost at step {step}"
    assert place.view == pytest.approx(view, abs=0.05 * (view[2] - view[0]))
    assert matcher.follow(screen(), place) is None  # closed


def test_no_map_and_minimap_are_ignored(matcher):
    assert matcher.find(screen()) is None
    assert matcher.find(screen((0.25, 0.25, 0.75, 0.75), (20, 740, 320, 320))) is None
    assert matcher.find(np.zeros((1080, 1920, 3), np.uint8)) is None


def test_watcher_opens_zooms_closes_and_survives_errors():
    shown, loads = {"view": None}, []

    def load():
        loads.append(1)
        if len(loads) == 1:
            raise OSError("still loading")
        return cv2.imencode(".png", MAP[..., ::-1])[1].tobytes()

    def grab():
        return None if shown["view"] == "other window" else (screen(shown["view"]), 100, 0)

    def wait_for(check):
        end = time.monotonic() + 15
        while not check():
            assert time.monotonic() < end
            time.sleep(0.02)
    watcher = MapWatcher(load, grab)
    try:
        time.sleep(0.1)
        assert not loads  # nothing to match before a battle
        watcher.playing("one")
        wait_for(lambda: "still loading" in watcher.problem)
        shown["view"] = 0, 0, 1, 1
        wait_for(lambda: watcher.view and watcher.view[2] > 0.9)
        assert watcher.place.box[0] == pytest.approx(520, abs=40)  # moved by the window's corner
        shown["view"] = 0.25, 0.25, 0.75, 0.75
        wait_for(lambda: watcher.view and watcher.view[2] < 0.8)
        shown["view"] = "other window"
        wait_for(lambda: watcher.view is None)
        assert watcher.problem == "" and len(loads) == 2
    finally:
        watcher.close()


def test_only_the_game_window_counts():
    assert is_game_title("War Thunder") and is_game_title("War Thunder - In battle")
    assert not is_game_title("wtadvisor - Google Chrome")
    assert not is_game_title("War Thunder - Home - Google Chrome")
    assert not is_game_title("")


def overlay_data(**changes):
    from wtadvisor.demo import frames
    from wtadvisor.options import Options
    from wtadvisor.session import Session
    from wtadvisor.web import to_json
    data = to_json(*Session(Options()).advise(next(frames())))
    place = {"view": [0.25, 0.25, 0.75, 0.75], "box": [100, 50, 1000, 1000]}
    return json.loads(json.dumps(data | {"overlay": place} | changes))


def test_overlay_marks_line_up_with_the_map():
    data = overlay_data(missiles=[90])
    data["mapSize"], data["own"]["x"], data["own"]["y"] = [100000, 100000], 50000, 50000
    data["sites"] = [{"kind": "SAM", "x": 30000, "y": 70000, "reach": 5000, "exact": True,
                      "inReach": False, "emitting": False, "score": 0}]
    drawn = shapes(data)
    assert ("circle", RED, 1, 100, 900, 100) in drawn  # 50 km across 1000 pixels
    line = next(s for s in drawn if s[:3] == ("line", RED, 4))
    assert line[4:6] == (500, 500) and line[6] > 1000 and line[7] == pytest.approx(500)
    assert ("circle", GREEN, 3) in {s[:3] for s in drawn}


def test_overlay_is_empty_unless_the_map_is_open():
    assert shapes({}) == shapes({"status": "waiting"}) == shapes(overlay_data(overlay=None)) == []
    assert shapes(overlay_data())
