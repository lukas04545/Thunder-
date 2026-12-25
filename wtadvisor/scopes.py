"""Optional: read the RWR and radar scopes from your own screen.

The local API has no radar or RWR data, so this finds lit symbols inside screen
regions you define. It needs a third-person view, where scopes stay in one place.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .model import Emitter, RadarHit


def _grow(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1)
        out = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def find_symbols(image: np.ndarray, colour, baseline: np.ndarray | None = None, *,
                 tolerance: float = 90, merge_px: int = 3, min_px: int = 6,
                 max_fraction: float = 0.05) -> list[tuple[float, float]]:
    """Centres (x, y) of lit symbols in an RGB image.

    Pixels already lit in `baseline` (the scope's rings and ticks) are ignored, and
    fragments within about 2 * merge_px of each other count as one symbol.
    """
    def lit(pixels):
        difference = pixels[..., :3].astype(float) - np.asarray(colour, float)
        return np.sqrt((difference ** 2).sum(axis=-1)) < tolerance

    mask = lit(image)
    if baseline is not None:
        if baseline.shape[:2] != image.shape[:2]:
            raise ValueError("baseline size differs from the scope region; calibrate again")
        mask &= ~_grow(lit(baseline), 2)
    todo = _grow(mask, merge_px)
    centres = []
    for y, x in zip(*np.nonzero(todo)):
        if not todo[y, x]:
            continue
        todo[y, x] = False
        stack, pixels = [(y, x)], []
        while stack:
            cy, cx = stack.pop()
            if mask[cy, cx]:
                pixels.append((cx, cy))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < todo.shape[0] and 0 <= nx < todo.shape[1] and todo[ny, nx]:
                    todo[ny, nx] = False
                    stack.append((ny, nx))
        if min_px <= len(pixels) <= max_fraction * mask.size:
            centres.append(tuple(np.mean(pixels, axis=0).tolist()))
    return centres


def merge_baseline(frames: list[np.ndarray], colour) -> np.ndarray:
    """Each pixel at its closest to the symbol colour, so flicker and sweeps are covered."""
    stack = np.stack(frames)
    distance = ((stack.astype(float) - np.asarray(colour, float)) ** 2).sum(axis=-1)
    best = distance.argmin(axis=0)
    return np.take_along_axis(stack, best[None, ..., None], axis=0)[0]


def read_rwr(image: np.ndarray, colour, baseline=None, **options) -> list[Emitter]:
    """A square region centred on a round scope whose top is the aircraft's nose."""
    height, width = image.shape[:2]
    found = []
    for x, y in find_symbols(image, colour, baseline, **options):
        dx, dy = x - (width - 1) / 2, (height - 1) / 2 - y
        if 0.12 < math.hypot(dx, dy) / (width / 2) <= 1:
            found.append(Emitter(math.degrees(math.atan2(dx, dy))))
    return found


def read_b_scope(image: np.ndarray, colour, half_angle_deg: float, range_km: float,
                 baseline=None, **options) -> list[RadarHit]:
    """A rectangular scope: azimuth across, range upwards from zero at the bottom."""
    height, width = image.shape[:2]
    return [RadarHit((2 * x / (width - 1) - 1) * half_angle_deg,
                     (1 - y / (height - 1)) * range_km * 1000)
            for x, y in find_symbols(image, colour, baseline, **options)]


class ScopeReader:
    def __init__(self, config_path: Path):
        try:
            import mss
            import mss.tools
        except ImportError as error:
            raise SystemExit('Scope reading needs: pip install numpy mss') from error
        self._to_png = mss.tools.to_png
        self._screen = mss.mss()
        self.path = Path(config_path)
        self.config = json.loads(self.path.read_text())
        self._baselines = {}
        for name in self._names():
            if (file := self._file(name, "npy")).exists():
                self._baselines[name] = np.load(file)

    def _names(self) -> list[str]:
        return [name for name in ("rwr", "radar") if name in self.config]

    def _file(self, name: str, suffix: str) -> Path:
        return self.path.with_name(f"{self.path.stem}.{name}.{suffix}")

    def _grab(self, name: str) -> np.ndarray:
        left, top, width, height = self.config[name]["region"]
        shot = self._screen.grab({"left": left, "top": top, "width": width, "height": height})
        return np.frombuffer(shot.rgb, np.uint8).reshape(shot.height, shot.width, 3)

    def calibrate(self, samples: int = 10, interval_s: float = 0.2) -> list[Path]:
        """Save each empty scope as its baseline, plus a PNG to check the region by eye."""
        written, frames = [], {name: [] for name in self._names()}
        for _ in range(samples):
            for name in frames:
                frames[name].append(self._grab(name))
            time.sleep(interval_s)
        for name in frames:
            image = merge_baseline(frames[name], self.config[name]["colour"])
            np.save(self._file(name, "npy"), image)
            png = self._file(name, "png")
            self._to_png(image.tobytes(), (image.shape[1], image.shape[0]), output=str(png))
            written.append(png)
        return written

    def read(self) -> tuple[list[Emitter], list[RadarHit]]:
        emitters, hits = [], []
        if "rwr" in self.config:
            c = self.config["rwr"]
            emitters = read_rwr(self._grab("rwr"), c["colour"], self._baselines.get("rwr"),
                                **c.get("options", {}))
        if "radar" in self.config:
            c = self.config["radar"]
            hits = read_b_scope(self._grab("radar"), c["colour"], c["half_angle_deg"],
                                c["range_km"], self._baselines.get("radar"),
                                **c.get("options", {}))
        return emitters, hits
