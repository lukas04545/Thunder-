"""Works out which part of the map the game's own full-screen map is showing.

The game does not report this, so the picture on screen is matched against the map image from
the local API. Nothing is sent to the game and no keys are watched: if the map is visible, it
is open.
"""

from __future__ import annotations

import math
import sys
import threading
from typing import Callable, NamedTuple

import cv2
import numpy as np

View = tuple[float, float, float, float]  # left, top, right, bottom, as fractions of the map


class Place(NamedTuple):
    view: View
    box: tuple[int, int, int, int]  # where that part is on screen: left, top, width, height


MAP_PX = 2048      # sizes the pictures are matched at
SCREEN_PX = 1000
MIN_MATCHES = 12
MIN_HEIGHT = 0.45  # of the window: anything smaller is the minimap


def _grey(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    scale = min(1.0, size / max(image.shape[:2]))
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


class MapMatcher:
    def __init__(self, map_image: np.ndarray):
        self._map, _ = _grey(map_image, MAP_PX)
        self._points, self._features = cv2.SIFT_create(8000).detectAndCompute(self._map, None)
        self._screen_sift = cv2.SIFT_create(1500)
        self._matcher = cv2.BFMatcher()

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
        (left, top, right, bottom), (height, width) = area, self._map.shape
        x, y = move[0, 2], move[1, 2]
        view = (float((left - x) / scale / width), float((top - y) / scale / height),
                float((right - x) / scale / width), float((bottom - y) / scale / height))
        return Place(view, tuple(round(v / shrunk) for v in (left, top, right - left, bottom - top)))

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


def _aligned(a: Place, b: Place) -> bool:
    """Whether both put the map at the same spot on screen, whatever part they found."""
    def corners(place):
        (left, top, right, bottom), (x, y, w, h) = place
        across, down = w / (right - left), h / (bottom - top)  # pixels per whole map
        return [(x + (u - left) * across, y + (v - top) * down)
                for u, v in (a.view[:2], a.view[2:])]
    return all(math.dist(p, q) < 8 for p, q in zip(corners(a), corners(b)))


class MapWatcher:
    """Looks for the game's map in the background, so that slow matching delays nothing else."""
    CLOSED_S, OPEN_S = 0.5, 0.15  # pause between looks

    def __init__(self, load_image: Callable[[], bytes], grab: Callable | None = None):
        self._load_image, self._grab = load_image, grab
        self._wanted: str | None = None  # the map being played
        self._stop = threading.Event()
        self.place: Place | None = None  # in pixels of the whole desktop
        self.steady = False  # not being zoomed or moved right now
        self.problem = ""
        threading.Thread(target=self._run, daemon=True).start()

    def playing(self, map_id: str) -> None:
        self._wanted = map_id

    @property
    def view(self) -> View | None:
        place = self.place
        return place.view if place else None

    def _see(self, place: Place | None) -> None:
        before, self.place = self.place, place
        self.steady = bool(before and place) and _aligned(before, place)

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
        matcher, loaded, misses = None, None, 0
        while not self._stop.is_set():
            try:
                if self._wanted != loaded:
                    matcher, wanted = None, self._wanted
                    self._see(None)
                    data = np.frombuffer(self._load_image(), np.uint8)
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                    if image is None:
                        raise ValueError("the game's map picture is unreadable")
                    matcher, loaded = MapMatcher(image[..., ::-1]), wanted
                found = None
                if matcher and (grabbed := grab()) is not None:
                    picture, x, y = grabbed
                    if found := matcher.find(picture):
                        left, top, *size = found.box
                        found = Place(found.view, (left + x, top + y, *size))
                misses = 0 if found else misses + 1
                if found or misses > 1:  # one miss can be a frame caught mid-zoom
                    self._see(found)
                self.problem = ""
            except Exception as error:  # keep trying: the game may be loading or changing mode
                self._see(None)
                self.problem = f"Cannot match the map: {error}"
                self._stop.wait(2)
            self._stop.wait(self.OPEN_S if self.view else self.CLOSED_S)
