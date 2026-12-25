"""Works out which part of the map the game's own full-screen map is showing.

The game does not report this, so the picture on screen is matched against the map image from
the local API. Nothing is sent to the game and no keys are watched: if the map is visible, it
is open.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from typing import Callable, NamedTuple

import cv2
import numpy as np

View = tuple[float, float, float, float]  # left, top, right, bottom, as fractions of the map


class Place(NamedTuple):
    view: View
    box: tuple[int, int, int, int]  # where that part is on screen: left, top, width, height


MAP_PX = 2048      # sizes the pictures are matched at
SCREEN_PX = 1000
TRACK_PX = 720
MIN_MATCHES = 12
MIN_HEIGHT = 0.45  # of the window: anything smaller is the minimap


def _grey(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    scale = min(1.0, size / max(image.shape[:2]))
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def _even_light(grey: np.ndarray) -> np.ndarray:
    """Local contrast only, so that a dimmed map compares well with the original."""
    grey = grey.astype(np.float32)
    mean = cv2.blur(grey, (31, 31))
    spread = np.sqrt(np.maximum(cv2.blur(grey * grey, (31, 31)) - mean * mean, 4))
    return np.clip(128 + 45 * (grey - mean) / spread, 0, 255).astype(np.uint8)


class MapMatcher:
    def __init__(self, map_image: np.ndarray):
        self._map, _ = _grey(map_image, MAP_PX)
        self._points, self._features = cv2.SIFT_create(8000).detectAndCompute(self._map, None)
        self._screen_sift = cv2.SIFT_create(1500)
        self._matcher = cv2.BFMatcher()
        self._move: np.ndarray | None = None  # map to screen pixels, for following it

    def find(self, screen: np.ndarray) -> Place | None:
        """The visible part of the map, or None when no large map is on this screen."""
        grey, shrunk = _grey(screen, SCREEN_PX)
        points, features = self._screen_sift.detectAndCompute(grey, None)
        if features is None or self._features is None or len(features) < MIN_MATCHES:
            return None
        pairs = [p for p in self._matcher.knnMatch(features, self._features, k=2) if len(p) == 2]
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < MIN_MATCHES:
            return None
        on_screen = np.float32([points[m.queryIdx].pt for m in good])
        on_map = np.float32([self._points[m.trainIdx].pt for m in good])
        move, inliers = cv2.estimateAffinePartial2D(on_map, on_screen, method=cv2.RANSAC,
                                                    ransacReprojThreshold=3)
        if move is None or inliers.sum() < MIN_MATCHES:
            return None
        scale = math.hypot(move[0, 0], move[1, 0])
        if scale < 0.05 or abs(move[1, 0]) > 0.02 * scale or move[0, 0] < 0:
            return None  # the game never turns its map
        area = self._shared_area(grey, move)
        if area is None or area[3] - area[1] < MIN_HEIGHT * grey.shape[0]:
            return None
        self._move = np.diag([scale / shrunk] * 2) @ [[1, 0, 0], [0, 1, 0]]
        self._move[:, 2] = move[:, 2] / shrunk
        return self._place(*(v / shrunk for v in area))

    def follow(self, screen: np.ndarray, last: Place) -> Place | None:
        """Where the map just seen at `last` has moved to; far quicker than find().

        The map is drawn where it was and compared with the screen, so errors never add up.
        None means it moved too far, or closed.
        """
        grey, shrunk = _grey(screen, TRACK_PX)
        x, y, w, h = (round(v * shrunk) for v in last.box)
        now = _even_light(grey[y:y + h, x:x + w])
        move = self._move * shrunk
        move[:, 2] -= x, y
        for _ in range(2):  # the second pass confirms and refines the first
            laid = _even_light(cv2.warpAffine(self._map, move, now.shape[::-1]))
            points = cv2.goodFeaturesToTrack(laid, 150, 0.02, 12)
            if points is None or len(points) < MIN_MATCHES:
                return None
            moved, ok, _ = cv2.calcOpticalFlowPyrLK(laid, now, points, None, winSize=(21, 21),
                                                    maxLevel=4)
            ok = ok.ravel() == 1
            if ok.sum() < MIN_MATCHES:
                return None
            step, inliers = cv2.estimateAffinePartial2D(points[ok], moved[ok], method=cv2.RANSAC,
                                                        ransacReprojThreshold=2)
            if step is None or inliers.sum() < max(MIN_MATCHES, 0.4 * len(points)):
                return None
            scale = math.hypot(step[0, 0], step[1, 0])
            if abs(step[1, 0]) > 0.02 * scale or step[0, 0] < 0:
                return None
            # The map never turns, so drop the last trace of rotation.
            centre = points[ok].mean(axis=0).ravel()
            shift = step[:, :2] @ centre + step[:, 2] - scale * centre
            move = np.hstack([scale * move[:, :2], (scale * move[:, 2] + shift)[:, None]])
        move[:, 2] += x, y
        self._move = move / shrunk
        left, top, width, height = last.box
        return self._place(left, top, left + width, top + height)

    def measure(self, screen: np.ndarray, last: Place) -> Place:
        """The same place with its box corrected, as zooming can change the map window's size."""
        grey, shrunk = _grey(screen, SCREEN_PX)
        area = self._shared_area(grey, self._move * shrunk)
        if area is None:
            return last
        left, top, right, bottom = (v / shrunk for v in area)
        x, y, w, h = last.box
        if max(abs(left - x), abs(top - y), abs(right - x - w), abs(bottom - y - h)) < 0.03 * h:
            return last  # only noise
        return self._place(left, top, right, bottom)

    def _place(self, left: float, top: float, right: float, bottom: float) -> Place:
        """What part of the map lies in this box of the screen."""
        across, down = (self._move[i, i] * self._map.shape[1 - i] for i in (0, 1))
        x, y = self._move[:, 2]
        return Place((float((left - x) / across), float((top - y) / down),
                      float((right - x) / across), float((bottom - y) / down)),
                     tuple(round(v) for v in (left, top, right - left, bottom - top)))

    def _shared_area(self, grey: np.ndarray, move: np.ndarray) -> tuple[int, int, int, int] | None:
        """The box on screen where the picture really is the map laid over it."""
        size = grey.shape[::-1]
        laid = cv2.warpAffine(self._map, move, size).astype(np.float32)
        inside = cv2.warpAffine(np.ones_like(self._map), move, size, flags=cv2.INTER_NEAREST)
        grey = grey.astype(np.float32)

        def mean(a):
            return cv2.blur(a, (41, 41))
        ma, mb = mean(grey), mean(laid)
        va, vb = mean(grey * grey) - ma * ma, mean(laid * laid) - mb * mb
        alike = (mean(grey * laid) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-3))
        same = ((alike > 0.5) & (inside > 0)).astype(np.uint8)
        same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, np.ones((61, 61)))  # icons, plain sea
        count, _, stats, _ = cv2.connectedComponentsWithStats(same)
        if count < 2:
            return None
        x, y, w, h, _ = stats[1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())]
        # Blurring smears the edges, so count only rows and columns that are mostly map.
        box = same[y:y + h, x:x + w]
        columns, rows = (np.flatnonzero(box.mean(axis=axis) > 0.5) for axis in (0, 1))
        if not len(columns) or not len(rows):
            return None
        return (int(x + columns[0]), int(y + rows[0]),
                int(x + columns[-1]) + 1, int(y + rows[-1]) + 1)


def game_area(monitors: list[dict]) -> dict | None:
    """Where the game is on screen, or None while another window is in front.

    The advisor's own page shows the same map, so other windows must not be looked at.
    """
    if sys.platform != "win32":
        return monitors[1]
    import ctypes
    from ctypes import wintypes
    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = wintypes.HWND
    window = wintypes.HWND(user.GetForegroundWindow())
    title = ctypes.create_unicode_buffer(256)
    user.GetWindowTextW(window, title, 256)
    if not is_game_title(title.value):
        return None
    rect, corner = wintypes.RECT(), wintypes.POINT(0, 0)
    user.GetClientRect(window, ctypes.byref(rect))
    user.ClientToScreen(window, ctypes.byref(corner))
    if rect.right < 300 or rect.bottom < 300:
        return None
    return {"left": corner.x, "top": corner.y, "width": rect.right, "height": rect.bottom}


def is_game_title(title: str) -> bool:
    """"War Thunder", perhaps with a state after it, but not a browser tab about the game."""
    browsers = "chrome", "edge", "firefox", "opera", "brave", "vivaldi"
    return title.startswith("War Thunder") and not any(b in title.lower() for b in browsers)


class MapWatcher:
    """Looks for the game's map in the background, so that slow matching delays nothing else."""
    CLOSED_S, OPEN_S = 0.08, 0.01  # pause between looks
    MEASURE_S = 0.5  # how often the edges of the map window are checked
    LOST_S = 0.3     # frames caught in the middle of a zoom can be unreadable

    def __init__(self, load_image: Callable[[], bytes], grab: Callable | None = None):
        self._load_image, self._grab = load_image, grab
        self._wanted: str | None = None  # the map being played
        self._stop = threading.Event()
        self.place: Place | None = None  # in pixels of the whole desktop
        self._last: Place | None = None   # the same, in pixels of the game window
        self._before: np.ndarray | None = None  # thumbnail of the last picture searched
        self._seen = self._searched = self._measured = -math.inf
        self.problem = ""
        threading.Thread(target=self._run, daemon=True).start()

    def playing(self, map_id: str) -> None:
        self._wanted = map_id

    @property
    def view(self) -> View | None:
        place = self.place
        return place.view if place else None

    def close(self) -> None:
        self._stop.set()

    def _screen(self):
        """A function that pictures the game, made in the thread that uses it."""
        if self._grab:
            return self._grab
        import mss
        screen = mss.mss()

        def grab():
            area = game_area(screen.monitors)
            if area is None:
                return None
            return np.asarray(screen.grab(area))[..., 2::-1].copy(), area["left"], area["top"]
        return grab

    def _run(self) -> None:
        try:
            grab = self._screen()
        except Exception as error:  # no display, or mss is missing
            self.problem = f"Cannot read the screen: {error}"
            return
        matcher, loaded = None, None
        while not self._stop.is_set():
            try:
                if self._wanted != loaded:
                    self.place, matcher, wanted = None, None, self._wanted
                    data = np.frombuffer(self._load_image(), np.uint8)
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                    if image is None:
                        raise ValueError("the game's map picture is unreadable")
                    matcher, loaded = MapMatcher(image[..., ::-1]), wanted
                    self._last, self._searched = None, -math.inf
                if matcher:
                    self._look(matcher, grab())
                self.problem = ""
            except Exception as error:  # keep trying: the game may be loading or changing mode
                self.place = None
                self.problem = f"Cannot match the map: {error}"
                self._stop.wait(2)
            self._stop.wait(self.OPEN_S if self.place else self.CLOSED_S)

    def _look(self, matcher: MapMatcher, grabbed) -> None:
        now = time.monotonic()
        if grabbed is None:
            self.place = self._last = None
            return
        picture, x, y = grabbed
        found = None
        if self._last:
            found = matcher.follow(picture, self._last)
            if found and now - self._measured > self.MEASURE_S:
                found, self._measured = matcher.measure(picture, found), now
        if not found:
            # Opening the map changes the whole picture; otherwise a slow search can wait.
            small = cv2.resize(picture, (32, 18), interpolation=cv2.INTER_AREA).astype(np.int16)
            changed = self._before is None or np.abs(small - self._before).mean() > 12
            if not (self._last or now - self._searched > (0.25 if changed else 1)):
                return
            self._before = small
            found = matcher.find(picture)
            self._searched = self._measured = time.monotonic()
        if found:
            self._last, self._seen = found, now
            left, top, *size = found.box
            self.place = Place(found.view, (left + x, top + y, *size))
        elif self._last and now - self._seen > self.LOST_S:
            self.place = self._last = None
