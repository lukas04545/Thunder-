"""Automatic scope reading, checked against real screenshots in tests/screens."""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from wtadvisor import Engine, OwnShip, Snapshot
from wtadvisor.autoscope import greenness, picture, read_screen

SCREENS = Path(__file__).parent / "screens"
# Where the digits of "37" and one of each other digit sit in the radar screenshot.
GLYPHS = {"1": (8, 45, 7), "3": (308, 22, 8), "4": (18, 45, 9), "7": (320, 22, 8),
          "5": (106, 22, 8), "0": (337, 45, 8)}


def load(name):
    return cv2.imread(str(SCREENS / name))[..., ::-1].copy()


def with_range(text):
    """The radar screenshot with another range, set in the HUD's own digits."""
    image = load("radar_tws.png")
    glyphs = {d: image[y:y + 14, x:x + w].copy() for d, (x, y, w) in GLYPHS.items()}
    image[20:38, 285:332] = 70
    for i, digit in enumerate(reversed(text)):
        glyph = glyphs[digit]
        image[22:36, 320 - 11 * i:320 - 11 * i + glyph.shape[1]] = glyph
    return image


def with_symbol(word, x, y):
    """The RWR screenshot with another symbol, set in letters from the screenshots."""
    image, radar = load("rwr.png"), load("radar_tws.png")
    letters = {"M": image[60:74, 147:156].copy(), "2": image[60:74, 159:167].copy(),
               "9": image[60:74, 170:178].copy(), "L": image[52:66, 218:226].copy(),
               "N": image[52:66, 195:203].copy(), "V": image[52:66, 205:215].copy(),
               "S": radar[3:17, 190:199]}
    for letter in word:
        glyph = letters[letter]
        image[y:y + 14, x:x + glyph.shape[1]] = glyph
        x += 11
    return image


def test_radar_screenshot():
    reading = read_screen(load("radar_tws.png"))
    assert reading.limits == (70, 37) and reading.rwr_box is None
    assert reading.radar_box == pytest.approx((50, 40, 362, 343), abs=2)
    assert reading.radar == []  # the streak at the top is clutter, not a target


# The aircraft and missile icons beside the panel, used as the symbols they stand for.
ICONS = {"aircraft": (369, 138, 16, 21), "missile": (373, 208, 8, 24)}


def add_symbol(image, kind, x, y, turn=0, scale=1.0):
    """Draw the HUD's own icon centred on (x, y)."""
    left, top, w, h = ICONS[kind]
    icon = np.pad(np.clip(greenness(load("radar_tws.png"))[top:top + h, left:left + w] - 20, 0, None)
                  .astype(np.float32), 14)
    centre = (icon.shape[1] - 1) / 2, (icon.shape[0] - 1) / 2
    icon = cv2.warpAffine(icon, cv2.getRotationMatrix2D(centre, turn, scale), icon.shape[::-1])
    alpha = (icon / icon.max())[..., None]
    y0, x0 = y - icon.shape[0] // 2, x - icon.shape[1] // 2
    area = image[y0:y0 + icon.shape[0], x0:x0 + icon.shape[1]]
    area[:] = area * (1 - alpha) + np.array([80, 220, 120]) * alpha


@pytest.mark.parametrize("kind", ["aircraft", "missile"])
@pytest.mark.parametrize("turn, scale", [(0, 1), (45, 1), (100, 0.8), (180, 1.4), (290, 1)])
def test_radar_symbols(kind, turn, scale):
    image = load("radar_tws.png")
    add_symbol(image, kind, 265, 230, turn, scale)
    hit, = read_screen(image).radar
    assert hit.kind == kind
    assert hit.relative_deg == pytest.approx(26.5, abs=1.5)
    assert hit.range_m == pytest.approx(13700, abs=500)


@pytest.mark.parametrize("x, y", [(217, 150), (240, 115), (206, 191)])
def test_radar_symbol_over_grid_lines(x, y):
    image = load("radar_tws.png")
    add_symbol(image, "aircraft", x, y)
    hit, = read_screen(image).radar
    assert hit.kind == "aircraft"


@pytest.mark.parametrize("beside", [(120, 120, 120), (255, 255, 255), (0, 0, 0)])
def test_hard_edges_beside_the_panel(beside):
    image = np.full((600, 900, 3), beside, np.uint8)
    radar = load("radar_tws.png")
    add_symbol(radar, "aircraft", 265, 230)
    image[100:472, 200:607] = radar[:, 40:]  # as if another HUD element starts next to it
    reading = read_screen(image)
    assert reading.radar_box == pytest.approx((210, 140, 522, 443), abs=2)
    assert reading.radar[0].relative_deg == pytest.approx(26.5, abs=1)


def test_marks_that_are_not_symbols_are_ignored():
    image = load("radar_tws.png")
    green = 60, 186, 92
    image[230:232, 240:254] = green            # dash
    image[250:290, 262:265] = green            # streak
    image[300:304, 240:244] = green            # dot
    cv2.rectangle(image, (160, 220), (171, 231), green, 1)
    assert read_screen(image).radar == []


def test_rwr_screenshot():
    reading = read_screen(load("rwr.png"))
    assert reading.radar_box is None and reading.tracked_by == []
    assert sorted(e.relative_deg for e in reading.emitters) == pytest.approx([3, 34], abs=2)
    assert {e.label: e.source for e in reading.emitters} == {"M29": "aircraft", "NVL": "naval"}


@pytest.mark.parametrize("scale", [0.75, 1, 1.5])
def test_missile_symbol(scale):
    image = cv2.resize(with_symbol("MSL", 80, 150), None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    reading = read_screen(image)
    missile, = [e for e in reading.emitters if e.source == "missile"]
    assert missile.relative_deg == pytest.approx(-109, abs=3)
    assert len(reading.emitters) == 3


@pytest.mark.parametrize("text", ["74", "150", "35", "7"])
def test_other_ranges(text):
    image = with_range(text)
    add_symbol(image, "aircraft", 265, 191)
    reading = read_screen(image)
    assert reading.limits == (70, int(text))
    assert reading.radar[0].range_m == pytest.approx(500 * int(text), rel=0.03)


def test_unreadable_range_gives_no_contacts():
    image = load("radar_tws.png")
    image[20:38, 300:365] = 70
    add_symbol(image, "aircraft", 265, 230)
    reading = read_screen(image)
    assert reading.radar_box and not reading.radar and "unreadable" in reading.status


@pytest.mark.parametrize("scale", [0.75, 1, 1.25, 1.5, 2])
def test_both_on_a_full_screen_at_other_sizes(scale):
    rng = np.random.default_rng(1)
    screen = cv2.GaussianBlur(rng.integers(40, 160, (900, 1600, 3), np.uint8), (0, 0), 4)
    radar = load("radar_tws.png")
    add_symbol(radar, "aircraft", 265, 230)
    screen[500:872, 100:547] = radar
    screen[550:865, 1200:1502] = load("rwr.png")
    screen = cv2.resize(screen, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    reading = read_screen(screen)
    assert sorted(e.relative_deg for e in reading.emitters) == pytest.approx([3, 34], abs=4)
    assert {e.label for e in reading.emitters} == {"M29", "NVL"}
    assert reading.limits == (70, 37)
    hit, = reading.radar
    assert hit.kind == "aircraft" and hit.relative_deg == pytest.approx(26.5, abs=1.5)
    assert picture(screen, reading).startswith(b"\x89PNG")


def test_nothing_on_an_ordinary_picture():
    screen = np.zeros((600, 800, 3), np.uint8)
    screen[300:] = 60, 120, 50  # grass
    reading = read_screen(screen)
    assert reading.rwr_box is None and reading.radar_box is None


def test_lit_lamp_means_tracking():
    image = load("rwr.png")
    lamp = image[262:305, 160:241].astype(int)
    lit = np.abs(lamp - np.median(lamp, axis=(0, 1))).sum(axis=-1) > 15
    image[262:305, 160:241][lit] = 107, 237, 137
    reading = read_screen(image)
    assert reading.tracked_by == ["SAM"] and len(reading.emitters) == 2
    own = OwnShip(0, 0, 0, 250, 700, 4000)
    advice = Engine().update(Snapshot(0, own, tracked_by=reading.tracked_by))
    assert advice.posture == "CAUTION" and "SAM radar is tracking you" in advice.warnings
