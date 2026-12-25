"""Finds the radar panel and the RWR on a screenshot and reads them, with no setup.

Written against the third-person HUD with green symbols: a round RWR, and the rectangular
radar panel that prints its own azimuth and range limits. Images are RGB arrays.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .model import Emitter, RadarHit

LIT = 45        # how much greener than its other channels a symbol pixel is
LIT_FAINT = 30  # second try, for thin lines on small HUD scales

# Digits of the HUD font at 14 px, brightness 0-9, taken from screenshots.
DIGITS = {
    "0": """03788730 39988993 79400497 88000088 97000079 97000079 97000079
            97000079 97000079 97000079 88000088 79400497 39988993 03789730""",
    "1": """0069700 0899700 8969700 4409700 0009700 0009700 0009700
            0009700 0009700 0009700 0009700 0009700 5669865 9999999""",
    "2": """02677500 28988870 79422694 98000196 54000296 00000792 00007950
            00178500 03884000 18830000 69300000 88000000 98555553 99999996""",
    "3": """89999980 66666980 00005920 00039400 00196000 00897400 00999980
            00000696 00000088 86000079 88000088 79300397 19988991 01788710""",
    "4": """000004970 000008970 000079970 000496970 000880970 007940970 049600970
            088000970 694000970 999999998 677777987 000000970 000000970 000000970""",
    "5": """69999990 69666660 69000000 69000000 69688600 69977980 03000396
            00000088 00000079 96000079 87000078 69200296 08977990 00688600""",
    "7": """99999999 77777789 00000088 00000397 00000793 00003970 00007930
            00039700 00079300 00397000 00694000 00891000 00880000 00870000""",
    "9": """01577510 17888871 69522596 88000088 97000079 97000079 88200189
            49866799 05888789 00222179 75000079 88100297 49866894 04788740""",
}

# The letters seen so far, in the same form. Others are read as "?".
LETTERS = {
    "A": """0004684000 0005897100 0026888300 0048888400 0058668610 0178448730 0388337840
            0487127850 1685226872 3798888983 4887667884 6862222786 7840000487 8840000488""",
    "C": """016898500 199878970 795000794 880000296 970000075 970000000 970000000
            970000000 970000000 970000075 880000297 795000795 199878980 016898600""",
    "I": """9999999 7779877 0009700 0009700 0009700 0009700 0009700
            0009700 0009700 0009700 0009700 0009700 7779877 9999999""",
    "K": """675001687 796004796 796127972 796159841 796489510 797797300 798973000
            798972000 797796200 796599500 796279730 796037972 796025995 795002797""",
    "L": """96000000 96000000 96000000 96000000 96000000 96000000 96000000
            96000000 96000000 96000000 96000000 96111110 98777774 88888875""",
    "M": """773000575 996000897 988002897 978305697 976607497 973818097 970867097
            970795097 970472097 970020097 970000097 970000097 970000097 960000096""",
    "N": """86000177 98200277 98500277 98710277 87650277 86470277 95264277
            86046277 86027477 86015777 86003887 86001797 85000497 64000165""",
    "R": """99998720 98778991 97000595 97000096 97000096 97000096 97000695
            98778980 99999710 97009800 97006940 97001980 97000694 97000298""",
    "S": """004888400 069878950 385000583 483000384 385000000 058500000 004872000
            000178500 000004860 000000483 483000384 486000683 069888960 004888400""",
    "T": """999999998 666897665 000482000 000482000 000482000 000483000 000483000
            000583000 000583000 000583000 000583000 000583000 000583000 000583000""",
    "U": """97000079 97000079 97000079 97000079 97000079 97000079 97000079
            97000079 97000079 97000079 88000088 79400497 29978992 02799720""",
    "V": """5840000168 4960000287 2870000386 1682000583 0585001781 0396003860 0277004840
            0068316820 0048527700 0028738500 0017868300 0005987000 0003995000 0001663000""",
    "W": """472000027 482000028 482000028 482000028 482077128 483388338 583477438
            584555648 585533658 586512668 587500588 588400588 598300389 597100179""",
}

# Radar symbols, taken from the icons beside the panel.
SYMBOLS = {
    "aircraft": """0000000330000000 0000000550000000 0000000660000000 0000000880000000 0000000990000000
            0000000990000000 0000000990000000 0000004994000000 0000009999000000 0000049999400000
            0000599999950000 0006999999996000 0089999999999800 0899999999999980 1999999999999991
            0000005995000000 0000004994000000 0000007997000000 0000079999700000 0000896996980000
            0000331991330000""",
    "missile": """00011000 00033000 00077000 00199100 00099000 00099000 00199100 00099000
            00199000 00299200 00799700 03999930 05999940 00199100 00199100 00599500
            00199100 00199200 00199100 00399300 00399300 00799700 06988960 16665661""",
}
# Overlap needed, 0-1. Clutter reaches 0.2 as an aircraft but 0.7 as a missile, being thin too.
SYMBOL_MATCH = {"aircraft": 0.62, "missile": 0.73}


@dataclass
class Reading:
    emitters: list[Emitter] = field(default_factory=list)
    radar: list[RadarHit] = field(default_factory=list)
    tracked_by: list[str] = field(default_factory=list)  # "air", "SAM": lit warning lamps
    rwr_box: tuple[int, int, int, int] | None = None     # left, top, right, bottom
    radar_box: tuple[int, int, int, int] | None = None
    limits: tuple[float, float] | None = None            # half angle, range in km
    marks: list[tuple[float, float]] = field(default_factory=list)  # symbols, in pixels

    @property
    def status(self) -> str:
        rwr = "found" if self.rwr_box else "not found"  # no count: the symbols blink
        if not self.radar_box:
            radar = "not found"
        elif not self.limits:
            radar = "found, but its edges or numbers are unreadable"
        else:
            radar = (f"found, {self.limits[1]:g} km, "
                     f"\N{PLUS-MINUS SIGN}{self.limits[0]:g}\N{DEGREE SIGN}")
        return f"RWR: {rwr}. Radar: {radar}."


def greenness(image: np.ndarray) -> np.ndarray:
    channels = image.astype(np.int16)
    return channels[..., 1] - np.maximum(channels[..., 0], channels[..., 2])


def _components(mask: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    """Labels, and (label, left, top, width, height, pixels) for each blob."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels, [(i, *map(int, s)) for i, s in enumerate(stats) if i]


# --- Numbers ---------------------------------------------------------------------------

def _shape(glyph: np.ndarray) -> np.ndarray:
    """Size-independent form, centred and normalised so a dot product is a correlation."""
    grid = cv2.resize(glyph.astype(np.float32), (10, 14), interpolation=cv2.INTER_AREA)
    grid -= grid.mean()
    return grid / (np.linalg.norm(grid) or 1)


def _pixels(rows: str) -> np.ndarray:
    return np.array([[int(c) for c in row] for row in rows.split()], np.float32)


def _templates() -> dict[str, tuple[np.ndarray, float]]:
    glyphs = {d: _pixels(rows) for d, rows in DIGITS.items()}
    # These two were not in the screenshots, so they are built from their neighbours.
    glyphs["6"] = glyphs["9"][::-1, ::-1]
    glyphs["8"] = np.maximum(glyphs["3"], glyphs["3"][:, ::-1])
    return {d: (_shape(g), g.shape[1] / g.shape[0]) for d, g in glyphs.items()}


TEMPLATES = _templates()
ALL_TEMPLATES = TEMPLATES | {
    c: (_shape(g), g.shape[1] / g.shape[0]) for c, g in ((c, _pixels(r)) for c, r in LETTERS.items())}


def _character(glyph: np.ndarray, templates=TEMPLATES) -> str | None:
    shape, aspect = _shape(glyph), glyph.shape[1] / glyph.shape[0]
    scores = sorted(((float((shape * t).sum()) - abs(aspect - a), d)
                     for d, (t, a) in templates.items()), reverse=True)
    return scores[0][1] if scores[0][0] > 0.7 and scores[0][0] - scores[1][0] > 0.03 else None


def read_number(green: np.ndarray, height: float) -> float | None:
    """The first number in a strip whose digits are about `height` pixels tall."""
    if not green.size:
        return None
    zoom = max(1.0, 28 / height)  # small digits run together unless enlarged first
    green = cv2.resize(green.astype(np.float32), None, fx=zoom, fy=zoom,
                       interpolation=cv2.INTER_CUBIC)
    height *= zoom
    _, blobs = _components(green > max(LIT_FAINT, 0.45 * np.percentile(green, 99)))
    blobs = sorted(b for b in ((x, y, w, h, n) for _, x, y, w, h, n in blobs) if b[4] >= 2)
    text, right, base = "", None, 0
    for x, y, w, h, _ in blobs:
        tall = 0.75 * height <= h <= 1.3 * height and w <= height
        if right is not None and x - right > 0.55 * height:
            break
        if tall:
            digit = _character(np.clip(green[y:y + h, x:x + w], 0, None))
            if digit is None:
                if text:
                    return None  # a half-read number is worse than none
                continue
            text, right, base = text + digit, x + w, y + h
        elif text and h < 0.4 * height and abs(y + h - base) <= 0.15 * height:
            text, right = text + ".", x + w
    try:
        return float(text)
    except ValueError:
        return None


def read_word(green: np.ndarray) -> str:
    """The text filling this image; "?" stands for each character that is not recognised."""
    zoom = max(1.0, 28 / green.shape[0])
    green = cv2.resize(green.astype(np.float32), None, fx=zoom, fy=zoom,
                       interpolation=cv2.INTER_CUBIC)
    _, blobs = _components(green > max(LIT_FAINT, 0.45 * np.percentile(green, 99)))
    return "".join(_character(np.clip(green[y:y + h, x:x + w], 0, None), ALL_TEMPLATES) or "?"
                   for _, x, y, w, h, _ in sorted(blobs, key=lambda b: b[1])
                   if h > 0.6 * green.shape[0])


# --- RWR -------------------------------------------------------------------------------

def find_ring(labels: np.ndarray, blobs) -> tuple[float, float, float] | None:
    """Centre and radius of the largest complete circle."""
    best = None
    for i, x, y, w, h, _ in blobs:
        if min(w, h) < 80 or abs(w - h) > 0.05 * w or (best and w / 2 <= best[2]):
            continue
        cx, cy, radius = x + (w - 1) / 2, y + (h - 1) / 2, (min(w, h) - 1) / 2
        blob = cv2.dilate((labels[y:y + h, x:x + w] == i).astype(np.uint8), np.ones((3, 3)))
        angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        px = np.rint(cx - x + (radius - 1) * np.cos(angles)).astype(int)
        py = np.rint(cy - y + (radius - 1) * np.sin(angles)).astype(int)
        if blob[py, px].mean() > 0.92:
            best = cx, cy, radius
    return best


def _read_rwr(green: np.ndarray, image: np.ndarray, ring, level: int, out: Reading) -> None:
    cx, cy, radius = ring
    left, top = max(0, int(cx - radius)), max(0, int(cy - radius))
    inside = green[top:int(cy + radius) + 1, left:int(cx + radius) + 1] > level
    out.rwr_box = (left, top, left + inside.shape[1], top + inside.shape[0])
    yy, xx = np.mgrid[:inside.shape[0], :inside.shape[1]]
    distance = np.hypot(xx + left - cx, yy + top - cy) / radius
    inside &= (distance < 0.95) & (distance > 0.2)  # drop the rim and the centre mark
    labels, blobs = _components(inside)
    for i, _, _, w, h, n in blobs:
        # Circles drawn round a symbol: large and hollow. The text inside is what counts.
        if n < 6 or (max(w, h) > 0.2 * radius and n < 0.25 * w * h):
            inside[labels == i] = False
    gap = max(3, round(0.07 * radius))
    joined = cv2.morphologyEx(inside.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, gap)))
    for _, x, y, w, h, n in _components(joined)[1]:
        if n < 10:
            continue
        px, py = left + x + (w - 1) / 2, top + y + (h - 1) / 2
        x0, y0 = max(0, x - 1), max(0, y - 1)
        near = cv2.dilate(inside[y0:y + h + 1, x0:x + w + 1].astype(np.uint8), np.ones((3, 3)))
        word = np.clip(green[top + y0:top + y0 + near.shape[0],
                             left + x0:left + x0 + near.shape[1]], 0, None) * near
        out.emitters.append(Emitter(math.degrees(math.atan2(px - cx, cy - py)), read_word(word)))
        out.marks.append((px, py))

    # The AI TRK and SAM TRK lamps under the ring are dim until lit.
    for name, x0, x1 in (("air", -0.68, -0.05), ("SAM", 0.05, 0.68)):
        lamp = image[int(cy + 1.16 * radius):int(cy + 1.48 * radius),
                     max(0, int(cx + x0 * radius)):int(cx + x1 * radius)].astype(np.int16)
        if lamp.size:
            r, g, b = lamp[..., 0], lamp[..., 1], lamp[..., 2]
            lit = ((g - np.maximum(r, b) > LIT) | (r - np.maximum(g, b) > 80)).mean()
            if 0.02 < lit < 0.7:  # unlit is 0, lit text alone about 0.05
                out.tracked_by.append(name)


# --- Radar -----------------------------------------------------------------------------

def find_grid(labels: np.ndarray, blobs) -> tuple[int, int, int, int] | None:
    """Left, top, right, bottom of the scan zone: a box with solid sides and bottom.

    Labels can touch the box, so its sides are the outermost solid columns, not the blob's edges.
    """
    best = None
    for i, x, y, w, h, _ in blobs:
        if h < 100 or (best and h <= best[3] - best[1]):
            continue
        blob = labels[y:y + h, x:x + w] == i
        near = cv2.dilate(blob.astype(np.uint8), np.ones((1, 3))) > 0  # sides may slip a pixel
        sides = np.flatnonzero(near.mean(axis=0) > 0.85)
        if not len(sides):
            continue
        left, right = int(sides[0]), int(sides[-1]) + 1
        if not 0.04 * h < right - left < 1.6 * h:
            continue
        rows = np.flatnonzero(near[:, left:left + 3].any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        if blob[max(0, bottom - 4):bottom, left:right].any(axis=0).mean() > 0.85:
            best = x + left, y + top, x + right, y + bottom
    return best


PANEL_ASPECT = 1.03  # width over height


def _panel_edges(image: np.ndarray, grid) -> tuple[list[int], list[int]]:
    """Columns where the tinted panel might start and end, nearest to the scan zone first.

    The panel spans the full azimuth range and can be wider than the zone. Its edge is a jump
    in colour at the same column all the way down, but so is the edge of anything beside it.
    """
    left, top, right, bottom = grid
    height = bottom - top
    x0, x1 = max(0, left - 2 * height), min(image.shape[1], right + 2 * height)
    strip = image[top + height // 10:bottom - height // 20, x0:x1].astype(np.float32)

    def edges(columns):
        jumps = []
        for x in columns:
            c = x - x0
            if 3 <= c <= strip.shape[1] - 3:
                step = strip[:, c:c + 3].mean(axis=1) - strip[:, c - 3:c].mean(axis=1)
                jumps.append((x, float(np.abs(np.median(step, axis=0)).sum())))
        return [x for i, (x, jump) in enumerate(jumps)
                if jump > 12 and jump == max(j for _, j in jumps[max(0, i - 3):i + 4])]

    # The zone can also reach the panel's own edge.
    return [left, *edges(range(left - 6, x0, -1))], [right, *edges(range(right + 6, x1))]


def _read_limits(green: np.ndarray, top: int, height: int, p_right: int,
                 level: int) -> tuple[float, float] | None:
    """Half angle and range from the labels at the panel's top right corner."""
    digit = 0.046 * height

    def strip(x0, y0, x1, y1):
        return green[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
    range_km = read_number(strip(p_right - 0.3 * height, top - 0.09 * height,
                                 p_right + 3, top - 1), digit)
    corner = strip(p_right - 0.16 * height, top + 0.005 * height,
                   p_right - 3, top + 0.075 * height).copy()
    if not range_km or not corner.size:
        return None
    corner[:, (corner > level).mean(axis=0) > 0.95] = 0  # a side of the scan zone
    half_angle = read_number(corner, digit)
    return (half_angle, range_km) if half_angle and 10 <= half_angle <= 180 else None


def _pose(symbol: np.ndarray, turn_deg: float = 0) -> np.ndarray:
    """The symbol on a small canvas, centred and with a standard size, whatever its scale."""
    weight = np.clip(symbol, 0, None).astype(np.float32)
    weight /= weight.max() or 1
    yy, xx = np.mgrid[:weight.shape[0], :weight.shape[1]]
    total = weight.sum() or 1
    cx, cy = (weight * xx).sum() / total, (weight * yy).sum() / total
    spread = math.sqrt((weight * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / total) or 1
    move = cv2.getRotationMatrix2D((float(cx), float(cy)), turn_deg, 7 / spread)
    move[:, 2] += 20 - cx, 20 - cy
    return cv2.warpAffine(weight, move, (41, 41), flags=cv2.INTER_LINEAR)


POSES = {kind: np.array([_pose(_pixels(rows), turn) for turn in range(0, 360, 6)])
         for kind, rows in SYMBOLS.items()}


def match_symbol(glow: np.ndarray) -> tuple[float, str]:
    """How well a blob overlaps the best known symbol, at any size and heading."""
    pose = _pose(glow)
    return max((float((np.minimum(pose, known).sum(axis=(1, 2))
                       / np.maximum(pose, known).sum(axis=(1, 2))).max()), kind)
               for kind, known in POSES.items())


def _erase_lines(lit: np.ndarray) -> None:
    """Remove the grid and the sweep bar, which run the whole way across.

    Where a symbol lies over a line, both sides of the line are lit; those pixels stay.
    """
    original = lit.copy()
    for grid, before in ((lit, original), (lit.T, original.T)):
        columns = np.flatnonzero(before.mean(axis=0) > 0.6)
        for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1):
            if len(run):
                first, last = run[0], run[-1] + 1
                over = np.zeros(len(grid), bool)
                if first > 0 and last < grid.shape[1]:
                    over = before[:, first - 1] & before[:, last]
                grid[:, first:last] &= over[:, None]


def _read_radar(green: np.ndarray, image: np.ndarray, grid, level: int, out: Reading) -> None:
    left, top, right, bottom = grid
    height = bottom - top
    lefts, rights = _panel_edges(image, grid)
    p_right = rights[0]
    for p_right in rights:  # the right one has the labels where they belong
        if limits := _read_limits(green, top, height, p_right, level):
            out.limits = limits
            break
    p_left = min(lefts, key=lambda x: abs(p_right - x - PANEL_ASPECT * height))
    width = p_right - p_left
    if abs(width - PANEL_ASPECT * height) > 0.08 * height:
        out.limits = None  # not the panel this was written for
    out.radar_box = (p_left, top, p_right, bottom)
    if not out.limits:
        return
    half_angle, range_km = out.limits

    zone = green[top:bottom, left:right]
    lit = zone > level
    # The angle labels sit in the top corners of the panel, inside a wide scan zone.
    label_rows = slice(0, int(0.075 * height))
    lit[label_rows, :max(0, int(p_left + 0.16 * height) - left)] = False
    lit[label_rows, max(0, int(p_right - 0.12 * height) - left):] = False
    _erase_lines(lit)
    labels, blobs = _components(lit)
    for i, x, y, w, h, n in blobs:
        if not 0.03 * height < max(w, h) < 0.14 * height or n < 12 or max(w, h) > 5 * min(w, h):
            continue  # wrong size, or a plain bar such as the cursor
        glow = np.where(labels[y:y + h, x:x + w] == i, zone[y:y + h, x:x + w], 0)
        score, kind = match_symbol(glow)
        if score < SYMBOL_MATCH[kind]:
            continue  # clutter
        px, py = left + x + (w - 1) / 2, top + y + (h - 1) / 2
        out.radar.append(RadarHit((2 * (px - p_left) / (width - 1) - 1) * half_angle,
                                  (bottom - 1 - py) / (height - 1) * range_km * 1000, kind))
        out.marks.append((px, py))


def read_screen(image: np.ndarray) -> Reading:
    out, green = Reading(), greenness(image)
    for level in (LIT, LIT_FAINT):
        labels, blobs = _components(green > level)
        blobs = [b for b in blobs if min(b[3], b[4]) >= 10 and max(b[3], b[4]) >= 80]
        if not out.rwr_box and (ring := find_ring(labels, blobs)):
            _read_rwr(green, image, ring, level, out)
        if not out.radar_box and (grid := find_grid(labels, blobs)):
            _read_radar(green, image, grid, level, out)
        if out.rwr_box and out.radar_box:
            break
    return out


def annotate(image: np.ndarray, reading: Reading) -> np.ndarray:
    """A copy showing what was found, for checking by eye."""
    picture = np.ascontiguousarray(image[..., :3]).copy()
    for box in (reading.rwr_box, reading.radar_box):
        if box:
            cv2.rectangle(picture, box[:2], (box[2] - 1, box[3] - 1), (255, 200, 0), 2)
    for x, y in reading.marks:
        cv2.circle(picture, (round(x), round(y)), 12, (255, 60, 220), 2)
    return picture


def picture(image: np.ndarray, reading: Reading) -> bytes:
    """A PNG of what was found, at most 1600 pixels wide."""
    marked = annotate(image, reading)
    scale = min(1.0, 1600 / marked.shape[1])
    if scale < 1:
        marked = cv2.resize(marked, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", marked[..., ::-1])[1].tobytes()


class AutoReader:
    """Reads the live screen, searching all of it only until both displays are found."""

    SEARCH_EVERY_S = 3.0

    def __init__(self) -> None:
        try:
            import mss
        except ImportError as error:
            raise SystemExit("Reading the screen needs: pip install numpy mss opencv-python") from error
        self._screen = mss.mss()
        self._area: dict | None = None
        self._complete = False
        self._searched = -math.inf
        self.last: tuple[np.ndarray, Reading] | None = None  # for showing what was seen

    def grab(self, area: dict) -> np.ndarray:
        shot = self._screen.grab(area)
        return np.frombuffer(shot.rgb, np.uint8).reshape(shot.height, shot.width, 3)

    def read(self) -> Reading:
        now = time.monotonic()
        reading = Reading()
        if self._area:
            image = self.grab(self._area)
            reading = read_screen(image)
            self.last = image, reading
            if self._complete and reading.rwr_box and reading.radar_box:
                return reading
        if now - self._searched >= self.SEARCH_EVERY_S:
            self._searched = now
            reading, _ = self.search()
        return reading

    def search(self) -> tuple[Reading, np.ndarray]:
        """Look over every monitor and keep the one showing the most."""
        best = None
        for monitor in self._screen.monitors[1:]:
            image = self.grab(monitor)
            reading = read_screen(image)
            found = (reading.rwr_box is not None) + (reading.radar_box is not None)
            if best is None or found > best[0]:
                best = found, reading, image, monitor
        found, reading, image, monitor = best
        self.last = image, reading
        self._complete, self._area = found == 2, None
        if found:
            # Room for the labels round the radar and the lamps under the RWR.
            boxes = [b for b in (reading.rwr_box, reading.radar_box) if b]
            margin = max(b[3] - b[1] for b in boxes) // 2
            left = max(0, min(b[0] for b in boxes) - margin)
            top = max(0, min(b[1] for b in boxes) - margin)
            right = min(image.shape[1], max(b[2] for b in boxes) + margin)
            bottom = min(image.shape[0], max(b[3] for b in boxes) + margin)
            self._area = {"left": monitor["left"] + left, "top": monitor["top"] + top,
                          "width": right - left, "height": bottom - top}
        return reading, image
