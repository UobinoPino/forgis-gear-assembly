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


def solve_cut_box(view: View, box, z_bottom: float, z_top: float, radius: float, x: float, y: float):
    """solve_box for a box cut by the orthophoto's border or by its grey (the gripper, what the camera did not see):
    there the box stops where the picture does, and its centre is off by half of what is missing. On each axis with
    one side cut, the centre from the other side and the part's known radius (m, its kit's) instead. x, y: a first
    guess of its axis (solve_box's). Returns x, y and the cut sides (of "u0", "u1", "v0", "v1")."""
    cx, cy, _ = view.camera
    H = view.camera[2] - view.table_z
    mb = (H - view.z_map) / (H - z_bottom)
    mt = (H - view.z_map) / (H - z_top)
    xl, xh = view.to_base(np.array([box[0], box[2]]) - 0.5, np.array([0, 0]))[0] - cx
    yh, yl = view.to_base(np.array([0, 0]), np.array([box[1], box[3]]) - 0.5)[1] - cy

    def axis(lo, hi, lo_cut, hi_cut):  # as solve_box's, relative to the foot
        if lo_cut and not hi_cut:  # the far-out side is the top disc's beyond the foot, else the bottom's
            return hi / (mt if hi > 0 else mb) - radius
        if hi_cut and not lo_cut:
            return lo / (mb if lo >= 0 else mt) + radius
        a = lo / (mb if lo >= 0 else mt)
        b = hi / (mt if hi > 0 else mb)
        return (a + b) / 2

    cut = set()
    for _ in range(3):  # the sides' extreme points from the guess, the guess from the sides
        cut = cut_sides(view, box, x, y, radius, mb, mt)
        if not cut:
            break
        x = cx + axis(xl, xh, "u0" in cut, "u1" in cut)
        y = cy + axis(yl, yh, "v1" in cut, "v0" in cut)
    return x, y, cut


def cut_sides(view: View, box, x: float, y: float, radius: float, mb: float, mt: float, reach: int = 4) -> set:
    """The sides of a box (u0 left, u1 right, v0 far, v1 near) that are not the part's own edge: where the part's
    outline would touch that side (from its guessed axis x, y and radius, m) the picture stops, by the orthophoto's
    border or its grey, within `reach` px of it."""
    cx, cy, _ = view.camera
    h, w = view.valid.shape
    ppm = 1000 * view.ppm
    cut = set()
    for side, (dx, dy) in {"u0": (-1, 0), "u1": (1, 0), "v0": (0, 1), "v1": (0, -1)}.items():
        ex, ey = x + dx * radius - cx, y + dy * radius - cy  # the extreme point, relative to the foot
        m = mt if (ex if dx else ey) * (dx or dy) > 0 else mb  # the top disc reaches further out beyond the foot
        pu, pv = view.to_pixel(cx + m * ex, cy + m * ey)
        span = max(2, round(0.25 * radius * m * ppm))  # along the side: the outline within ~3% of r of the edge
        if dx:
            edge = box[0] if dx < 0 else box[2]
            us = np.arange(round(edge) - reach, round(edge) + reach)
            vs = np.arange(round(float(pv)) - span, round(float(pv)) + span + 1)
        else:
            edge = box[3] if dy < 0 else box[1]
            vs = np.arange(round(edge) - reach, round(edge) + reach)
            us = np.arange(round(float(pu)) - span, round(float(pu)) + span + 1)
        outside = us.min() < 0 or vs.min() < 0 or us.max() >= w or vs.max() >= h
        if outside or not view.valid[np.ix_(vs, us)].all():
            cut.add(side)
    return cut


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
    view: View | None = field(default=None, repr=False, compare=False)  # the orthophoto it was seen in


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
    mask: bool = False  # for training labels (place_by_pixels): never seen whole nor placeable: left out, greyed


class Locator:
    # a part's kit from its colour (this bench: kit.COLOUR_KIT); False where colours say nothing of sizes (the
    # synthetic images): a ring's or carrier's size decides then, as kit_of did before 2026-12-13
    kits_by_colour = True
    # a box cut by the orthophoto's border or its grey: its centre from its sides that are not cut and its kit's
    # diameter (solve_cut_box); False: from all four sides, as before 2026-12-13
    cut_by_kit = True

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
            s = Seen(p.cls, p.conf, box, view=view)
            s.whole = not p.cut and whole_in(view, box)
            s.colour, s.colour_share = colour_of(view, box)
            seen.append(s)
        # heights: carriers first (on the table); a gear sits on a carrier's plate only on one of its pegs or in its
        # middle (the sun), a ring only centred on it; anything else lies on the table
        carriers = [s for s in seen if s.cls == "carrier"]
        for s in carriers:
            self._solve(view, s, 0.0, PLATE_TOP, self._kit_d(s))
            if not math.isnan(s.d):  # its kit's plate (6 or 7 mm), when its size says which kit it is
                kit, off = nearest_kit("carrier", s.d)
                if abs(off) < 5:
                    self._solve(view, s, 0.0, kit.plate_top, self._kit_d(s))
        for s in seen:
            if s.cls == "carrier":
                continue
            if s.cls == "peg":
                self._solve(view, s, PLATE_TOP, PEG_TOP, self._kit_d(s))
                continue
            top = GEAR_THICKNESS if s.cls == "gear" else RING_H
            self._solve(view, s, 0.0, top, self._kit_d(s))
            # where it would be if it sat on a plate (the table's guess is off by the plate's height times the slant)
            xp, yp, _, _ = solve_box(view, s.box, PLATE_TOP / 1000, (PLATE_TOP + top) / 1000)
            for c in carriers:
                if on_carrier(s.cls, xp, yp, c.x, c.y, c.d, tol=10.0):
                    self._solve(view, s, PLATE_TOP, PLATE_TOP + top, self._kit_d(s))
                    break
        for r in seen:  # a carrier under its ring: the ring hides its rim, and is on the same axis
            if r.cls == "ring" and r.base > 0:
                c = min(carriers, key=lambda c: math.hypot(c.x - r.x, c.y - r.y), default=None)
                if c is not None and math.hypot(c.x - r.x, c.y - r.y) < 0.015:
                    c.x, c.y = r.x, r.y
        for s in seen:
            s.tan = float(view.view_tan(s.x, s.y))
            s.weight = s.conf * (1.0 if s.whole else 0.3) / (1 + s.tan**2)
        return [s for s in seen if math.isnan(s.d) or SIZES[s.cls][0] <= s.d <= SIZES[s.cls][1]]

    def _solve(self, view: View, s: Seen, z_bottom_mm: float, z_top_mm: float, d_mm: float = math.nan):
        """Its axis from its box; d_mm: its kit's diameter, for a box cut by the picture's border or grey."""
        s.base = z_bottom_mm
        s.x, s.y, rx, ry = solve_box(view, s.box, z_bottom_mm / 1000, z_top_mm / 1000)
        s.d = (rx + ry) * 1000 if s.whole else math.nan
        if not s.whole and self.cut_by_kit and not math.isnan(d_mm):
            zb, zt = z_bottom_mm / 1000, z_top_mm / 1000
            s.x, s.y, _ = solve_cut_box(view, s.box, zb, zt, d_mm / 2000, s.x, s.y)

    def _kit_d(self, s: Seen) -> float:
        """A sighting's diameter (mm) by its colour's kit, before the merge knows its kit; nan if colours say nothing."""
        size = COLOUR_KIT.get(s.colour) if self.kits_by_colour else None
        return KITS[size].diameter(s.cls) if size in KITS else math.nan

    def merge(self, views, min_share: float = 0.25) -> tuple[list[WorldPart], list[Carrier]]:
        """All the photos' parts (look()'s results, or their Seen lists) as one list: a part a cluster of sightings of
        the same type closer than 4 cm (carriers, rings), 1.5 cm (gears) or 1 cm (pegs) to its best one; then the
        kits, the carriers and what sits on them. With look()'s results (their views known) a part is dropped when
        less than half its radius is on the table (something dark past the table's edge), or when fewer than
        min_share of the photos that saw its place found it (a glint, a shadow). self.dropped keeps them."""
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
        if any(s.view is not None for s in sightings):  # the heights again, from the merged carriers: every sighting
            self._resolve(parts, clusters)  # solved with its kit's plate, a gear on a carrier only at a peg or centre
            parts = [self._one(c) for c in clusters]
        for r in parts:  # a carrier under its ring: on the ring's axis (the ring hides its rim)
            if r.cls == "ring" and r.base > 0:
                c = min(
                    (p for p in parts if p.cls == "carrier"),
                    key=lambda c: math.hypot(c.x - r.x, c.y - r.y),
                    default=None,
                )
                if c is not None and math.hypot(c.x - r.x, c.y - r.y) < 0.015:
                    c.x, c.y = r.x, r.y
                    c.note = (c.note + "; " if c.note else "") + "under its ring: placed by it"
        self.dropped = []
        if orthos:
            x0, x1, y0, y1 = self.ortho.window
            kept = []
            for p in parts:
                could = sum(1 for o in orthos if sees(o, p.x, p.y))
                # at least half its radius on the table: the window's far and side edges are the table's (a dark
                # thing past them is not a part); its near edge is only where the photos stop being useful
                d = KITS[p.kit_size].diameter(p.cls) if p.kit_size in KITS else p.d
                r = (d if not math.isnan(d) else {"carrier": 130, "ring": 130, "gear": 41, "peg": 21.5}[p.cls]) / 4000
                if not (x0 + r <= p.x <= x1 - r and y0 - 0.005 <= p.y <= y1 - r):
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

    def _resolve(self, parts: list[WorldPart], clusters: list[list[Seen]]) -> None:
        def kit_of_carrier(p: WorldPart) -> Kit:
            if p.kit_size in KITS:
                return KITS[p.kit_size]
            return nearest_kit("carrier", p.d)[0] if not math.isnan(p.d) else KITS[140]

        cars = [(p, kit_of_carrier(p)) for p in parts if p.cls == "carrier"]
        for p, c in zip(parts, clusters):
            if p.cls == "carrier":
                bottom, top = 0.0, kit_of_carrier(p).plate_top
            elif p.cls == "peg":
                kit = min(cars, key=lambda ck: math.hypot(ck[0].x - p.x, ck[0].y - p.y))[1] if cars else KITS[140]
                bottom, top = kit.plate_top, kit.peg_top
            else:
                h = GEAR_THICKNESS if p.cls == "gear" else RING_H
                bottom = 0.0
                use = [s for s in c if s.view is not None and s.whole] or [s for s in c if s.view is not None]
                for cp, kit in cars:  # where it would be on this carrier's plate, from every photo
                    pl = kit.plate_top / 1000
                    xy = np.array([solve_box(s.view, s.box, pl, pl + h / 1000)[:2] for s in use])
                    w = np.array([s.weight for s in use])
                    px, py = np.average(xy, axis=0, weights=w) if len(xy) else (p.x, p.y)
                    if on_carrier(p.cls, px, py, cp.x, cp.y, kit.carrier_d, tol=8.0):
                        bottom = kit.plate_top
                        break
                top = bottom + h
            d = KITS[p.kit_size].diameter(p.cls) if p.kit_size in KITS else math.nan
            for s in c:
                if s.view is not None:
                    self._solve(s.view, s, bottom, top, d)
                    s.tan = float(s.view.view_tan(s.x, s.y))
                    s.weight = s.conf * (1.0 if s.whole else 0.3) / (1 + s.tan**2)

    def _one(self, c: list[Seen]) -> WorldPart:
        use = [s for s in c if s.whole] or c  # the position from the photos that saw the part whole, if any did
        w = np.array([s.weight for s in use])
        x = float(np.average([s.x for s in use], weights=w))
        y = float(np.average([s.y for s in use], weights=w))
        ds = [(s.d, s.weight) for s in c if not math.isnan(s.d)]
        d = float(weighted_median(*zip(*ds))) if ds else math.nan
        votes: dict[str, float] = {}
        for s in c:
            if s.colour != "unknown":
                votes[s.colour] = votes.get(s.colour, 0.0) + s.weight * s.colour_share
        colour = max(votes, key=votes.get) if votes else "unknown"
        kit, note = kit_of(c[0].cls, colour, d, by_colour=self.kits_by_colour)
        spread_from = [(s.x, s.y) for s in use]
        if c[0].cls in ("ring", "carrier") and kit is not None and self.kits_by_colour and " mm says " in note:
            # its boxes are not its kit's size (a shadow in them, or labels drawn from such boxes): its place and
            # size from its own colour's pixels instead, where it has one (not black: its shadow is dark too)
            top = RING_H if c[0].cls == "ring" else kit.plate_top
            got = []
            for s in use:
                cb = colour_box(s.view, s.box, colour) if s.view is not None and s.whole else None
                if cb is not None:
                    sx, sy, rx, ry = solve_box(s.view, cb, s.base / 1000, (s.base + top) / 1000)
                    got.append((sx, sy, 1000 * (rx + ry), s.weight))
            if len(got) >= 3:
                g = np.array(got)
                gx, gy = (float(np.average(g[:, i], weights=g[:, 3])) for i in (0, 1))
                gd = float(weighted_median(g[:, 2], g[:, 3]))
                note += f"; by its {colour} pixels {gd:.0f} mm, {1000 * math.hypot(gx - x, gy - y):.1f} mm from its boxes'"
                x, y, d, w = gx, gy, gd, g[:, 3]
                spread_from = [(r[0], r[1]) for r in got]
        base = c[0].base
        height = {"carrier": kit.peg_top if kit else PEG_TOP, "ring": RING_H, "gear": GEAR_THICKNESS, "peg": 0.0}[
            c[0].cls
        ]
        if c[0].cls == "peg":
            base, height = 0.0, kit.peg_top if kit else PEG_TOP
        n, dd = self.ortho.n, self.ortho.d
        table_z = (dd - n[0] * x - n[1] * y) / n[2]
        spread = math.sqrt(np.average([(sx - x) ** 2 + (sy - y) ** 2 for sx, sy in spread_from], weights=w)) * 1000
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


def whole_in(view: View, box, margin: float = 3.0) -> bool:
    """The part all in the photo: its box clear of the orthophoto's border, and its outline (the box's inscribed
    ellipse, a margin wider) seen everywhere: no grey on it (a box guessed over grey says little about its place)."""
    h, w = view.valid.shape
    u0, v0, u1, v1 = (float(b) for b in box)
    if u0 < margin or v0 < margin or u1 > w - margin or v1 > h - margin:
        return False
    a, b = (u1 - u0) / 2 + margin, (v1 - v0) / 2 + margin
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    X0, X1 = max(int(cu - a), 0), min(math.ceil(cu + a) + 1, w)
    Y0, Y1 = max(int(cv - b), 0), min(math.ceil(cv + b) + 1, h)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    inside = ((xx + 0.5 - cu) / a) ** 2 + ((yy + 0.5 - cv) / b) ** 2 <= 1
    return bool(view.valid[Y0:Y1, X0:X1][inside].mean() >= 0.995)


def on_carrier(cls: str, x: float, y: float, cx: float, cy: float, carrier_d_mm: float, tol: float) -> bool:
    """A gear on a carrier: on one of its pegs (on the pegs' circle) or in its middle (the sun); a ring: centred on it.
    tol (mm): how far off it may be found."""
    r = math.hypot(x - cx, y - cy) * 1000
    if cls == "ring":
        return r < 15
    if cls != "gear":
        return False
    kit = nearest_kit("carrier", carrier_d_mm)[0] if not math.isnan(carrier_d_mm) else None
    peg_r = [kit.peg_r] if kit else [k.peg_r for k in KITS.values()]
    return r < tol or min(abs(r - pr) for pr in peg_r) < tol


def place_by_pixels(parts: list[WorldPart], tolerance_px: float = 8.0) -> list[str]:
    """For training labels: a red, green or yellow part's place from its own colour's pixels instead of its boxes,
    where the boxes are known to mislead (2026-12-13):
    - a loose gear: the detector's yellow boxes stop ~4 mm short of the gear on the robot's side (their centre 1.5 mm
      off; green and red 0.1-0.6 mm), the robot measured it too (scripts/finger_offset.py);
    - a ring or carrier never seen whole (cut by the picture's edge): its boxes stretched ~30 px on the far side by
      labels made from the old merge (an edge ring placed 3.5 cm off).
    A part never seen whole that its colour cannot place (black: its shadow is dark too) gets mask=True: its labels
    left out, its place greyed in the training images. Each sighting's colour box (colour_box) is solved as a cut box
    (solve_cut_box: its sides not cut and the kit's diameter) and kept if its uncut sides span what the kit's
    silhouette would there (a part seen whole: only blobs not cut either); the part goes to their median if they agree
    (within 3 mm) and it moves less than 4 mm (whole: yellow gears moved 1.6-3.7 on layout C, others 0.5-2) or 45 mm
    (never whole). Planets, suns and whole rings and carriers are left as they are (a same-coloured
    neighbour joins the blob; whole rings and carriers have _one's own colour check). Returns what it did, line by line."""
    said = []
    for p in parts:
        whole = any(s.whole for s in p.seen)
        if p.cls == "peg" or p.kit_size not in KITS:
            continue
        if p.cls in ("ring", "carrier") and whole:
            continue
        if p.cls == "gear" and p.role != "loose":
            continue
        where = f"{p.cls} {p.colour} at ({p.x:.4f}, {p.y:.4f})"
        if p.colour not in ("red", "green", "yellow"):
            if not whole:
                p.mask = True
                p.note = (p.note + "; " if p.note else "") + "never seen whole, no colour to place it by: masked"
                said.append(f"{where}: never seen whole, {p.colour}: masked")
            continue
        kit = KITS[p.kit_size]
        r = kit.diameter(p.cls) / 2000
        top = {"gear": GEAR_THICKNESS, "ring": RING_H, "carrier": kit.plate_top}[p.cls]
        zb, zt = p.base / 1000, (p.base + top) / 1000
        xs, ys = [], []
        for s in p.seen:
            if s.view is None:
                continue
            cb = colour_box(s.view, s.box, p.colour, margin=15)
            if cb is None:
                continue
            x0, y0, _, _ = solve_box(s.view, cb, zb, zt)
            x, y, cut = solve_cut_box(s.view, cb, zb, zt, r, x0, y0)
            pb = silhouette_box(s.view, x, y, r, zb, zt)
            u_ok = bool({"u0", "u1"} & cut) or abs((cb[2] - cb[0]) - (pb[2] - pb[0])) < tolerance_px
            v_ok = bool({"v0", "v1"} & cut) or abs((cb[3] - cb[1]) - (pb[3] - pb[1])) < tolerance_px
            if whole and cut:  # a part seen whole: only its colour's blobs seen whole too
                continue
            if len(cut) < 3 and u_ok and v_ok:
                xs.append(x)
                ys.append(y)
        if len(xs) < 2:
            if not whole:
                p.mask = True
                p.note = (p.note + "; " if p.note else "") + "never seen whole, not placed by its colour: masked"
                said.append(f"{where}: never seen whole, its colour placed it in {len(xs)} views: masked")
            continue
        x, y = float(np.median(xs)), float(np.median(ys))
        agree = float(np.median(np.hypot(np.array(xs) - x, np.array(ys) - y))) * 1000
        shift = math.hypot(x - p.x, y - p.y) * 1000
        if agree > 3.0 or shift > (4.0 if whole else 45.0):
            if not whole:
                p.mask = True
            said.append(f"{where}: its colour says {shift:.1f} mm off (views within {agree:.1f} mm): "
                        + ("masked" if not whole else "left as it is"))
            continue
        said.append(f"{where}: placed by its {p.colour} pixels, {len(xs)} views, moved {shift:.1f} mm "
                    f"(dx {(x - p.x) * 1000:+.1f}, dy {(y - p.y) * 1000:+.1f})")
        p.note = (p.note + "; " if p.note else "") + f"placed by its {p.colour} pixels ({shift:.1f} mm from its boxes')"
        p.x, p.y = x, y
    return said


def mask_region(view: View, x: float, y: float, r: float, z_bottom: float, z_top: float, margin: float = 0.025):
    """The orthophoto's box (u0, v0, u1, v1 px, clipped) to grey for a masked part: its silhouette widened by margin
    (m), which covers it even placed a few centimetres off."""
    h, w = view.valid.shape
    u0, v0, u1, v1 = silhouette_box(view, x, y, r + margin, z_bottom, z_top)
    return max(int(u0), 0), max(int(v0), 0), min(math.ceil(u1), w), min(math.ceil(v1), h)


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


def kit_of(cls: str, colour: str, d_mm: float, by_colour: bool = True) -> tuple[Kit | None, str]:
    """The kit: by colour (COLOUR_KIT), the diameter only checks it (a note when they disagree); by size only when the
    colour is unknown, or for a ring or carrier when by_colour is False (colours that say nothing of sizes). A ring's or carrier's size used to win: at the new exposure the green 130 ring read 135-139 mm
    (its shadow in the detector's box, then labels drawn from that), a ruler said 130 and its green pixels 130.
    A colour is a vote over every view; a size rides on the detector's boxes."""
    colour_kit = KITS.get(COLOUR_KIT.get(colour, 0))
    if cls == "peg" or math.isnan(d_mm):
        return colour_kit, "" if colour_kit else "no colour, no size"
    by_size, off = nearest_kit(cls, d_mm)
    if not by_colour and cls in ("ring", "carrier"):  # sizes decide (colours random, as in the synthetic images)
        if abs(off) < 5:
            return by_size, "" if colour_kit in (None, by_size) else f"colour says {colour_kit.size}, size {by_size.size}"
        return colour_kit, f"size {d_mm:.0f} mm fits no kit"
    if colour_kit is None:
        if cls in ("ring", "carrier") and abs(off) >= 5:
            return None, f"no colour, size {d_mm:.0f} mm fits no kit"
        return by_size, f"{cls} sized, no colour"
    if cls in ("ring", "carrier"):
        if abs(d_mm - colour_kit.diameter(cls)) > 5:
            return colour_kit, f"size {d_mm:.0f} mm says {by_size.size}"
        return colour_kit, ""
    if abs(d_mm - colour_kit.gear_d) > abs(off) + 2:
        return colour_kit, f"looks like a {by_size.size} gear ({d_mm:.0f} mm)"
    return colour_kit, ""


def colour_box(view: View, box, colour: str, margin: int = 12):
    """The box (u0, v0, u1, v1 px) of the biggest blob of a red, green or yellow part's own colour in and around its
    detector box (by hue, as colour_of): the part without its shadow. None for black (its shadow is dark too) or
    when there is none."""
    import cv2

    if colour not in ("red", "green", "yellow"):
        return None
    hh, ww = view.image.shape[:2]
    u0, v0 = max(int(box[0]) - margin, 0), max(int(box[1]) - margin, 0)
    u1, v1 = min(math.ceil(box[2]) + margin, ww), min(math.ceil(box[3]) + margin, hh)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return None
    crop = view.image[v0:v1, u0:u1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, v = hsv[..., 0], hsv[..., 2]
    c = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    coloured = (c >= np.maximum(18, v // 4)) & ~((h > 95) & (h < 140) & (c < 45))
    hue = {"red": (h >= 160) | (h <= 10), "green": (h >= 35) & (h <= 95), "yellow": (h >= 11) & (h < 35)}[colour]
    mask = cv2.morphologyEx((coloured & hue).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, hgt, _ = st[i]
    return u0 + x, v0 + y, u0 + x + w, v0 + y + hgt


def colour_of(view: View, box) -> tuple[str, float]:
    """The part's colour: the most common among its box's pixels (in the inscribed ellipse) that are neither the
    table nor unseen; and its share of them. By chroma (the strongest channel less the weakest), not by brightness:
    a black part is colourless however lit, a green one in shadow (its wall, the lens's dark edge, a lower
    exposure) is dark but still green. Coloured pixels go by hue; dark colourless ones (and the slight blue cast of
    black PLA) are black; light colourless ones are the table or its shadows and do not vote."""
    import cv2

    hh, ww = view.image.shape[:2]
    u0, v0, u1, v1 = (round(float(b)) for b in box)
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, ww), min(v1, hh)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return "unknown", 0.0
    crop = view.image[v0:v1, u0:u1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.int16)
    h, v = hsv[..., 0], hsv[..., 2]
    c = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)  # chroma
    yy, xx = np.mgrid[0 : v1 - v0, 0 : u1 - u0]
    a, b = (u1 - u0) / 2, (v1 - v0) / 2
    ellipse = ((xx + 0.5 - a) / a) ** 2 + ((yy + 0.5 - b) / b) ** 2 <= 1
    coloured = c >= np.maximum(18, v // 4)
    bluish = (h > 95) & (h < 140) & (c < 45)  # black PLA's cast
    use = ellipse & view.valid[v0:v1, u0:u1] & (coloured | (v < 120))
    classes = {
        "black": ((~coloured) | bluish) & (v < 120),
        "red": coloured & ~bluish & ((h >= 160) | (h <= 10)),
        "green": coloured & ~bluish & (h >= 35) & (h <= 95),
        "yellow": coloured & ~bluish & (h >= 11) & (h < 35),
    }
    counts = {k: int((m & use).sum()) for k, m in classes.items()}
    total = sum(counts.values())
    best = max(counts, key=counts.get)
    if counts[best] < 20:
        return "unknown", 0.0
    return best, counts[best] / total
