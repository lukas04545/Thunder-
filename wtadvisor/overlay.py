"""Draws the advisor's marks over the map open in game: `python -m wtadvisor.overlay URL`.

An ordinary see-through window on top of the game that lets every click through. It runs as its
own process, reads what the browser page reads, and never touches the game itself.
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.request

RED, GREEN, AMBER, GREY = "#ff6b5e", "#5fd38a", "#f2b84b", "#c3cace"
CLEAR = "#010203"  # drawn as fully transparent
EVERY_MS = 20      # for the map's position
DATA_EVERY_S = 0.1  # for everything else
GONE_S = 3.0  # quit this long after the advisor stops answering


def shapes(data: dict) -> list[tuple]:
    """What to draw, in pixels from the corner of the map area.

    ("line", colour, width, dashed, x0, y0, x1, y1), ("circle", colour, width, x, y, radius),
    ("box", colour, dashed, x, y, diamond) and ("text", colour, x, y, text). Markers the game
    already shows are not repeated; the target and the threat only get a ring.
    """
    place = data.get("overlay")
    if not place or not data.get("own"):
        return []
    left, top, right, bottom = place["view"]
    width, height = place["box"][2:]
    map_w, map_h = data["mapSize"]
    sx, sy = width / (right - left) / map_w, height / (bottom - top) / map_h

    def at(x, y):
        return (x - left * map_w) * sx, (y - top * map_h) * sy

    def toward(bearing, metres):
        angle = math.radians(bearing)
        return at(own["x"] + math.sin(angle) * metres, own["y"] - math.cos(angle) * metres)
    own, out = data["own"], []
    here, far = at(own["x"], own["y"]), 2 * max(map_w, map_h)
    for i, site in enumerate(data["sites"]):
        x, y = at(site["x"], site["y"])
        sam = site["kind"].endswith("SAM")
        if sam:
            out.append(("circle", RED, 2 if site["inReach"] else 1, x, y, site["reach"] * sx))
        out.append(("box", AMBER if site["emitting"] else RED, not site["exact"], x, y, sam))
        if sx > 0.02 or (i == 0 and site["score"] > 0):
            out.append(("text", "#ffc9c4", x + 11, y, site["kind"]))
    for emitter in data["emitters"]:
        out.append(("line", AMBER, 2, True, *here, *toward(emitter["bearing"], far)))
    for bearing in data["missiles"]:
        out.append(("line", RED, 4, True, *here, *toward(bearing, far)))
    for contact in data["contacts"]:
        x, y = at(contact["x"], contact["y"])
        if contact["emitting"]:
            out.append(("line", AMBER, 2, True, *here, x, y))
        target = contact["id"] in data["targets"][:1]
        if target:
            out.append(("circle", GREEN, 3, x, y, 16))
            out.append(("text", GREEN, x + 26, y, "target"))
        if contact["id"] in data["threats"][:1] and contact["risk"] >= 0.15:
            out.append(("circle", RED, 3, x, y, 22 if target else 16))
            if not target:
                out.append(("text", RED, x + 26, y, "threat"))
    for hit in data["radar"]:
        x, y = toward(hit["bearing"], hit["range"])
        out.append(("box", GREY, False, x, y, False))
        out.append(("text", GREY, x + 11, y, "missile" if hit["missile"] else "radar"))
    out.append(("text", GREY, 8, height - 12, "wtadvisor overlay"))
    return out


def _draw(canvas, items: list[tuple]) -> None:
    canvas.delete("all")
    for kind, colour, *rest in items:
        if kind == "line":
            width, dashed, *ends = rest
            canvas.create_line(*ends, fill=colour, width=width, dash=(8, 6) if dashed else ())
        elif kind == "circle":
            width, x, y, r = rest
            canvas.create_oval(x - r, y - r, x + r, y + r, outline=colour, width=width)
        elif kind == "box":
            dashed, x, y, diamond = rest
            r = 8 if diamond else 6
            corners = ((x, y - r, x + r, y, x, y + r, x - r, y) if diamond
                       else (x - r, y - r, x + r, y - r, x + r, y + r, x - r, y + r))
            canvas.create_polygon(*corners, outline=colour, fill="", width=2,
                                  dash=(3, 2) if dashed else ())
        else:
            x, y, text = rest
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):  # readable on any background
                canvas.create_text(x + dx, y + dy, text=text, fill="#14181b", anchor="w",
                                   font=("Segoe UI", 10, "bold"))
            canvas.create_text(x, y, text=text, fill=colour, anchor="w",
                               font=("Segoe UI", 10, "bold"))


def _raise_untouchable(root) -> None:
    """Windows: keep it on top, never focused, with every click passing to the game."""
    import ctypes
    from ctypes import wintypes
    user = ctypes.WinDLL("user32")
    user.GetAncestor.argtypes = wintypes.HWND, wintypes.UINT
    user.GetAncestor.restype = wintypes.HWND
    user.GetWindowLongW.argtypes = wintypes.HWND, ctypes.c_int
    user.SetWindowLongW.argtypes = wintypes.HWND, ctypes.c_int, wintypes.LONG
    user.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, *[ctypes.c_int] * 4, wintypes.UINT)
    window = user.GetAncestor(root.winfo_id(), 2)  # GA_ROOT
    style = user.GetWindowLongW(window, -20)  # GWL_EXSTYLE
    # LAYERED, TRANSPARENT (to clicks), TOOLWINDOW (not in Alt+Tab), NOACTIVATE
    user.SetWindowLongW(window, -20, style | 0x80000 | 0x20 | 0x80 | 0x08000000)
    # HWND_TOPMOST; NOSIZE, NOMOVE, NOACTIVATE
    user.SetWindowPos(window, wintypes.HWND(-1), 0, 0, 0, 0, 0x1 | 0x2 | 0x10)


def main(url: str) -> None:
    windows = sys.platform == "win32"
    if windows:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # real pixels, like the screen reader
    try:
        import tkinter
    except ImportError:
        raise SystemExit("The overlay needs tkinter, which this Python lacks") from None
    fetch = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    root = tkinter.Tk()
    root.title("wtadvisor overlay")
    root.overrideredirect(True)
    root.geometry("1x1+0+0")
    root.attributes("-topmost", True)
    if windows:
        root.attributes("-transparentcolor", CLEAR)
    canvas = tkinter.Canvas(root, bg=CLEAR, highlightthickness=0, borderwidth=0)
    canvas.pack(fill="both", expand=True)
    root.update()
    if windows:
        _raise_untouchable(root)
    box, answered, shown = None, time.monotonic(), False
    data, data_at, drawn = {}, -math.inf, None

    def get(path):
        with fetch(url + path, timeout=1) as response:
            return json.loads(response.read())

    def tick():
        nonlocal box, answered, shown, data, data_at, drawn
        try:
            place = get("/place")["overlay"]
            answered = time.monotonic()
            if place and answered - data_at > DATA_EVERY_S:
                data, data_at = get("/data"), answered
            data["overlay"] = place
        except (OSError, ValueError, KeyError):
            data = {}
            if time.monotonic() - answered > GONE_S:
                root.destroy()
                return
        items = shapes(data)
        # The window is never hidden, only emptied: showing it again could take the focus.
        wanted = data["overlay"]["box"] if items else [0, 0, 1, 1]
        if wanted != box:
            box = wanted
            root.geometry(f"{box[2]}x{box[3]}+{box[0]}+{box[1]}")
        if items != drawn:
            _draw(canvas, items)
            drawn = items
        if windows and items and not shown:
            _raise_untouchable(root)
        shown = bool(items)
        root.after(EVERY_MS, tick)
    tick()
    root.mainloop()


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except KeyboardInterrupt:
        pass
