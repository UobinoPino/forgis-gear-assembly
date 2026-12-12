"""The parts on the table in the robot's base frame, from wrist-camera photos: what the robot acts on.

    from forgis_team.world import Locator

    loc = Locator("runs/gears_ortho_v2/weights/best.pt")
    views = [loc.look(image, state["tcp_pose"]) for image, state in photos]   # each photo: its parts, base frame
    parts, carriers = loc.merge(views)                                         # one entry a part, from all photos
    for p in parts:
        print(p.cls, p.colour, p.kit_size, p.x, p.y, p.z_top, p.d)             # m, m, m, mm

look(): the photo rectified onto the table (forgis_team.ortho), the detector run on it, and every box turned into
the part's axis in the base frame. A box spans the part's silhouette, from its foot on the side toward the camera to
its top on the far side (the parallax, see forgis_team.ortho), so its centre is not the part's; but with the part's
height and the camera's foot and height known, the box's sides give the axis and the radius exactly (solve_box). The
colour comes from the pixels in the box (black, red, green, yellow), the kit from the colour (kit.COLOUR_KIT),
checked by the diameter: rings and carriers are 10 mm apart from one kit to the next, gears only 2 to 4 (there the
colour decides). A gear inside a carrier's outline sits on its plate, a ring centred on a carrier too: higher.
merge(): the same part seen in several photos becomes one, placed by the views that saw it best (whole, confident,
near the camera's foot where the parallax is small); then each carrier's turn, pegs and what sits on them
(parts.fit_carrier).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from forgis_team.kit import COLOUR_KIT, GEAR_THICKNESS, KITS, Kit, nearest_kit
from forgis_team.ortho import Ortho, View
from forgis_team.parts import Carrier, Part, PartsDetector, fit_carrier

PLATE_TOP = 6.5  # mm, a carrier's plate before its kit is known (6 or 7)
SIZES = {"carrier": (105, 180), "ring": (105, 180), "gear": (30, 62), "peg": (12, 32)}  # mm: else not that part
PEG_TOP = 15.0
RING_H = 16.0


def solve_box(view: View, box, z_bottom: float, z_top: float):
    """The axis (x, y, base frame, m) and radius (m) of an upright cylinder from z_bottom to z_top (m above the table)
    whose silhouette on the orthophoto has this box (u0, v0, u1, v1 px). Along each axis the box's two sides come
    from the cylinder's bottom or top disc, whichever reaches further out (it depends on which side of the camera's
    foot each side is): two equations, the centre and the radius. Returns x, y, radius from x, radius from y."""
    cx, cy, _ = view.camera
    H = view.camera[2] - view.table_z
    mb = (H - view.z_map) / (H - z_bottom)
    mt = (H - view.z_map) / (H - z_top)
    x0, x1 = view.to_base(np.array([box[0], box[2]]) - 0.5, np.array([0, 0]))[0]
    y_far, y_near = view.to_base(np.array([0, 0]), np.array([box[1], box[3]]) - 0.5)[1]

    def axis(lo, hi):  # lo < hi, relative to the foot
        if lo >= 0:  # all beyond the foot: the near side is the bottom's, the far side the top's
            a, b = lo / mb, hi / mt
        elif hi <= 0:
            a, b = lo / mt, hi / mb
        else:  # over the foot: both sides are the top's
            a, b = lo / mt, hi / mt
        return (a + b) / 2, (b - a) / 2

    qx, rx = axis(x0 - cx, x1 - cx)
    qy, ry = axis(y_near - cy, y_far - cy)
    return cx + qx, cy + qy, rx, ry


def silhouette_box(view: View, x: float, y: float, radius: float, z_bottom: float, z_top: float):
    """solve_box's inverse: the box (u0, v0, u1, v1, orthophoto px) of an upright cylinder of this radius whose axis
    is at x, y (base frame, m), from z_bottom to z_top (m above the table)."""
    cx, cy, _ = view.camera
    H = view.camera[2] - view.table_z
    xs, ys = [], []
    for z in (z_bottom, z_top):
        m = (H - view.z_map) / (H - z)
        px, py, r = cx + m * (x - cx), cy + m * (y - cy), m * radius
        xs += [px - r, px + r]
        ys += [py - r, py + r]
    u0, v0 = view.to_pixel(min(xs), max(ys))
    u1, v1 = view.to_pixel(max(xs), min(ys))
    return float(u0) + 0.5, float(v0) + 0.5, float(u1) + 0.5, float(v1) + 0.5


@dataclass
class Seen:
    """A part in one photo."""

    cls: str
    conf: float
    box: tuple  # orthophoto px: u0, v0, u1, v1
    x: float = math.nan  # base frame, m: its axis
    y: float = math.nan
    d: float = math.nan  # mm, measured (nan if the box is cut)
    base: float = 0.0  # mm above the table: 0, or a carrier's plate
    colour: str = "unknown"
    colour_share: float = 0.0
    whole: bool = True  # not cut by the orthophoto's border nor by the grey
    tan: float = 0.0  # tan of the view angle at the part: its parallax
    weight: float = 0.0


@dataclass
class WorldPart:
    cls: str
    x: float  # base frame, m: the part's axis
    y: float
    z_top: float  # its top face, base frame, m
    d: float  # mm, measured
    colour: str
    kit_size: int | None  # from the colour, checked by the diameter
    conf: float  # the best view's
    views: int
    note: str = ""
    role: str = "loose"
    base: float = 0.0  # mm above the table: 0, or a carrier's plate
    spread: float = math.nan  # mm: how far the views' positions are from the merged one (weighted rms)
    seen: list = field(default_factory=list, repr=False)


class Locator:
    def __init__(self, weights, ortho: Ortho | None = None, imgsz: int = 1216, conf: float = 0.35):
        self.ortho = ortho or Ortho.load()
        self.detector = PartsDetector(weights, imgsz=imgsz, conf=conf)

    def look(self, image, tcp_pose, gripper_width: float | None = None) -> tuple[View, list[Seen]]:
        view = self.ortho.rectify(image, tcp_pose, gripper_width)
        found = self.detector.detect([view.image])[0]
        return view, self.place(view, found)

    def place(self, view: View, found: list[Part]) -> list[Seen]:
        seen = []
        for p in found:
            box = (p.u - p.w / 2, p.v - p.h / 2, p.u + p.w / 2, p.v + p.h / 2)
            s = Seen(p.cls, p.conf, box)
            u0, v0, u1, v1 = (round(float(b)) for b in box)
            inside = view.valid[max(v0, 0) : max(v1, 0), max(u0, 0) : max(u1, 0)]
            s.whole = not p.cut and inside.size > 0 and inside.mean() > 0.9
            s.colour, s.colour_share = colour_of(view, box)
            seen.append(s)
        # heights: carriers first (on the table); a gear inside a carrier sits on its plate, a ring on it if centred
        carriers = [s for s in seen if s.cls == "carrier"]
        for s in carriers:
            self._solve(view, s, 0.0, PLATE_TOP)
        for s in seen:
            if s.cls == "carrier":
                continue
            if s.cls == "peg":
                self._solve(view, s, PLATE_TOP, PEG_TOP)
                continue
            top = GEAR_THICKNESS if s.cls == "gear" else RING_H
            self._solve(view, s, 0.0, top)
            for c in carriers:
                r = math.hypot(s.x - c.x, s.y - c.y) * 1000
                cr = (c.d / 2) if not math.isnan(c.d) else 70.0
                if (s.cls == "gear" and r < cr - 5) or (s.cls == "ring" and r < 15):
                    s.base = PLATE_TOP
                    self._solve(view, s, PLATE_TOP, PLATE_TOP + top)
                    break
        for s in seen:
            s.tan = float(view.view_tan(s.x, s.y))
            s.weight = s.conf * (1.0 if s.whole else 0.3) / (1 + s.tan**2)
        return [s for s in seen if math.isnan(s.d) or SIZES[s.cls][0] <= s.d <= SIZES[s.cls][1]]

    @staticmethod
    def _solve(view: View, s: Seen, z_bottom_mm: float, z_top_mm: float):
        s.base = z_bottom_mm
        s.x, s.y, rx, ry = solve_box(view, s.box, z_bottom_mm / 1000, z_top_mm / 1000)
        s.d = (rx + ry) * 1000 if s.whole else math.nan

    def merge(self, views, min_share: float = 0.25) -> tuple[list[WorldPart], list[Carrier]]:
        """All the photos' parts (look()'s results, or their Seen lists) as one list: a part a cluster of sightings of
        the same type closer than 4 cm (carriers, rings), 1.5 cm (gears) or 1 cm (pegs) to its best one; then the
        kits, the carriers and what sits on them. With look()'s results (their views known) a part is dropped when
        its axis is off the table, or when fewer than min_share of the photos that saw its place found it: a glint,
        a shadow, something at the table's edge. self.dropped keeps them."""
        sightings, orthos = [], []
        for v in views:
            if isinstance(v, tuple):
                orthos.append(v[0])
                sightings += v[1]
            else:
                sightings += v
        sightings.sort(key=lambda s: -s.weight)
        clusters: list[list[Seen]] = []
        for s in sightings:
            if math.isnan(s.x):
                continue
            reach = {"carrier": 0.04, "ring": 0.04, "gear": 0.015, "peg": 0.01}[s.cls]
            for c in clusters:
                if c[0].cls == s.cls and math.hypot(c[0].x - s.x, c[0].y - s.y) < reach:
                    c.append(s)
                    break
            else:
                clusters.append([s])
        parts = [self._one(c) for c in clusters]
        self.dropped = []
        if orthos:
            x0, x1, y0, y1 = self.ortho.window
            kept = []
            for p in parts:
                could = sum(1 for o in orthos if sees(o, p.x, p.y))
                if not (x0 - 0.005 <= p.x <= x1 + 0.005 and y0 - 0.005 <= p.y <= y1 + 0.005):
                    p.note = (p.note + "; " if p.note else "") + "off the table"
                    self.dropped.append(p)
                elif could >= 4 and p.views < min_share * could:
                    p.note = (p.note + "; " if p.note else "") + f"found in {p.views} of {could} photos"
                    self.dropped.append(p)
                else:
                    kept.append(p)
            parts = kept
        # a colour's kit from this bench's rings and carriers of that colour (sized: 10 mm apart from kit to kit)
        sized: dict[str, list[int]] = {}
        for p in parts:
            if p.cls in ("ring", "carrier") and p.kit_size and "fits no kit" not in p.note:
                sized.setdefault(p.colour, []).append(p.kit_size)
        for p in parts:
            if p.cls in ("gear", "peg") and sized.get(p.colour):
                k = max(set(sized[p.colour]), key=sized[p.colour].count)
                if k != p.kit_size:
                    p.note = (p.note + "; " if p.note else "") + f"{p.colour} rings/carriers here are {k}"
                    p.kit_size = k
        return parts, self._carriers(parts)

    def _one(self, c: list[Seen]) -> WorldPart:
        w = np.array([s.weight for s in c])
        x = float(np.average([s.x for s in c], weights=w))
        y = float(np.average([s.y for s in c], weights=w))
        ds = [(s.d, s.weight) for s in c if not math.isnan(s.d)]
        d = float(weighted_median(*zip(*ds))) if ds else math.nan
        votes: dict[str, float] = {}
        for s in c:
            if s.colour != "unknown":
                votes[s.colour] = votes.get(s.colour, 0.0) + s.weight * s.colour_share
        colour = max(votes, key=votes.get) if votes else "unknown"
        kit, note = kit_of(c[0].cls, colour, d)
        base = c[0].base
        height = {"carrier": kit.peg_top if kit else PEG_TOP, "ring": RING_H, "gear": GEAR_THICKNESS, "peg": 0.0}[
            c[0].cls
        ]
        if c[0].cls == "peg":
            base, height = 0.0, kit.peg_top if kit else PEG_TOP
        n, dd = self.ortho.n, self.ortho.d
        table_z = (dd - n[0] * x - n[1] * y) / n[2]
        spread = math.sqrt(np.average([(s.x - x) ** 2 + (s.y - y) ** 2 for s in c], weights=w)) * 1000
        return WorldPart(
            c[0].cls,
            x,
            y,
            table_z + (base + height) / 1000,
            d,
            colour,
            kit.size if kit else None,
            max(s.conf for s in c),
            len(c),
            note,
            base=base,
            spread=spread,
            seen=c,
        )

    @staticmethod
    def _carriers(parts: list[WorldPart]) -> list[Carrier]:
        """Each carrier's turn and pegs, its planets, sun and ring (parts.fit_carrier, in mm)."""
        as_parts = []
        for p in parts:
            q = Part(p.cls, 0, 0, 0, 0, p.conf, x=p.x * 1000, y=p.y * 1000, d=p.d)
            as_parts.append(q)
        out = []
        for p, q in zip(parts, as_parts):
            if p.cls != "carrier":
                continue
            kit = KITS.get(p.kit_size) if p.kit_size else None
            if kit is None:
                continue
            same = [r for pp, r in zip(parts, as_parts) if pp.colour == p.colour or pp.colour == "unknown"]
            car = fit_carrier(q, kit, same)
            out.append(car)
        for p, q in zip(parts, as_parts):
            p.role = q.role
        return out


def sees(view: View, x: float, y: float) -> bool:
    """Whether the photo saw this point of the table (in its orthophoto, not grey)."""
    u, v = view.to_pixel(x, y)
    u, v = round(float(u)), round(float(v))
    h, w = view.valid.shape
    return 0 <= u < w and 0 <= v < h and bool(view.valid[v, u])


def weighted_median(values, weights):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    return v[np.searchsorted(np.cumsum(w), 0.5 * w.sum())]


def kit_of(cls: str, colour: str, d_mm: float) -> tuple[Kit | None, str]:
    """The kit: by colour (COLOUR_KIT), checked by the diameter; a ring's or carrier's diameter wins over its colour
    when they disagree (10 mm apart from kit to kit), a gear's colour wins (2 to 4 mm apart)."""
    by_colour = KITS.get(COLOUR_KIT.get(colour, 0))
    if cls == "peg" or math.isnan(d_mm):
        return by_colour, "" if by_colour else "no colour, no size"
    by_size, off = nearest_kit(cls, d_mm)
    if cls in ("ring", "carrier"):
        if abs(off) < 5:
            note = "" if by_colour in (None, by_size) else f"colour says {by_colour.size}, size {by_size.size}"
            return by_size, note
        return by_colour, f"size {d_mm:.0f} mm fits no kit"
    if by_colour is None:
        return by_size, "gear sized, no colour"
    if abs(d_mm - by_colour.gear_d) > abs(off) + 2:
        return by_colour, f"looks like a {by_size.size} gear ({d_mm:.0f} mm)"
    return by_colour, ""


def colour_of(view: View, box) -> tuple[str, float]:
    """The part's colour: the most common among its box's pixels (in the inscribed ellipse) that are neither the
    white table nor unseen; and its share of them."""
    import cv2

    hh, ww = view.image.shape[:2]
    u0, v0, u1, v1 = (round(float(b)) for b in box)
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, ww), min(v1, hh)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return "unknown", 0.0
    crop = view.image[v0:v1, u0:u1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yy, xx = np.mgrid[0 : v1 - v0, 0 : u1 - u0]
    a, b = (u1 - u0) / 2, (v1 - v0) / 2
    ellipse = ((xx + 0.5 - a) / a) ** 2 + ((yy + 0.5 - b) / b) ** 2 <= 1
    use = ellipse & view.valid[v0:v1, u0:u1] & ~((s < 45) & (v > 160))
    classes = {
        "black": (v < 90) & ~((s > 150) & (v > 45)),
        "red": (s >= 110) & ((h >= 160) | (h <= 8)) & (v >= 45),
        "green": (s >= 50) & (h >= 35) & (h <= 95) & (v >= 60),
        "yellow": (s >= 60) & (h >= 12) & (h < 35) & (v >= 80),
    }
    counts = {k: int((m & use).sum()) for k, m in classes.items()}
    total = sum(counts.values())
    best = max(counts, key=counts.get)
    if counts[best] < 20:
        return "unknown", 0.0
    return best, counts[best] / total
