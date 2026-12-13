"""The gear-kit parts in a top-down image: the YOLO detector's boxes, then what they mean.

    from forgis_team.parts import PartsDetector, interpret

    detector = PartsDetector("runs/gears_v1/weights/best.pt")
    parts = detector.detect([image])[0]                      # boxes: carrier, ring, gear, peg (a free peg)
    kit, carriers = interpret(parts, to_mm)                  # to_mm(u, v) -> (x, y) in mm on the table

`to_mm` turns a pixel into a point on the table: a scale for the synthetic images (u / s, v / s); on the robot,
forgis_team.calibration.Calibration.pixel_to_base at the parts' height. `interpret` then gives every part its centre
and diameter in mm, the kit size (rings and carriers are 10 mm apart from one kit to the next), and each carrier's
centre and turn fitted to its pegs and planets, which pegs hold a planet, and whether the sun and the ring are on.
The planets and the sun are the same part: a gear is a planet or the sun only by where it sits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from forgis_team.kit import KITS, N_PLANETS, Kit, nearest_kit

CLASSES = ("carrier", "ring", "gear", "peg")
COLOURS = {"carrier": (60, 180, 75), "ring": (230, 50, 50), "gear": (0, 200, 255), "peg": (255, 0, 255)}  # BGR


@dataclass
class Part:
    cls: str
    u: float  # box centre, px
    v: float
    w: float  # box size, px
    h: float
    conf: float
    cut: bool = False  # the box touches the image's border: its size says nothing
    x: float = math.nan  # centre, mm
    y: float = math.nan
    d: float = math.nan  # diameter, mm
    role: str = "loose"


@dataclass
class Carrier:
    part: Part
    kit: Kit
    x: float  # centre, mm: fitted to the pegs when two or more are seen, else the box's
    y: float
    yaw: float = math.nan  # deg in [0, 90): direction of a peg from the centre, in to_mm's axes
    seen: int = 0  # pegs and planets it was fitted to
    pegs: np.ndarray | None = None  # (4, 2) mm
    planets: list = field(default_factory=lambda: [None] * N_PLANETS)
    sun: Part | None = None
    ring: Part | None = None


class PartsDetector:
    """The trained YOLO model (Ultralytics, imported only here)."""

    def __init__(self, weights, imgsz: int = 512, conf: float = 0.3):
        from ultralytics import YOLO

        self.model, self.imgsz, self.conf = YOLO(str(weights)), imgsz, conf

    def detect(self, images) -> list[list[Part]]:
        """images: paths or BGR arrays. One list of Part per image."""
        out = []
        for r in self.model.predict(images, imgsz=self.imgsz, conf=self.conf, verbose=False, stream=True):
            hh, ww = r.orig_shape
            b = r.boxes
            parts = []
            for (x0, y0, x1, y1), c, p in zip(
                b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
            ):
                cut = bool(x0 < 2 or y0 < 2 or x1 > ww - 2 or y1 > hh - 2)
                parts.append(Part(CLASSES[c], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, float(p), cut))
            out.append(parts)
        return out


def interpret(parts: list[Part], to_mm) -> tuple[Kit | None, list[Carrier]]:
    """Fill in mm, the kit, and the carriers with what sits on them."""
    for p in parts:
        p.x, p.y = to_mm(p.u, p.v)
        if not p.cut:
            xl, yl = to_mm(p.u - p.w / 2, p.v)
            xr, yr = to_mm(p.u + p.w / 2, p.v)
            xt, yt = to_mm(p.u, p.v - p.h / 2)
            xb, yb = to_mm(p.u, p.v + p.h / 2)
            p.d = (math.hypot(xr - xl, yr - yl) + math.hypot(xb - xt, yb - yt)) / 2

    def size_of(p: Part) -> Kit | None:  # the kit a part's diameter says, if close to one (else a wrong box)
        if math.isnan(p.d):
            return None
        k, off = nearest_kit(p.cls, p.d)
        return k if abs(off) < 0.12 * p.d else None

    votes = [k.size for k in (size_of(p) for p in parts if p.cls in ("ring", "carrier")) if k]
    if not votes:
        votes = [k.size for k in (size_of(p) for p in parts if p.cls == "gear") if k]
    kit = KITS[max(set(votes), key=votes.count)] if votes else None
    carriers = []
    for c in sorted((p for p in parts if p.cls == "carrier"), key=lambda p: -p.conf):
        k = size_of(c) if not c.cut else kit
        if k is not None and not math.isnan(c.x):
            carriers.append(fit_carrier(c, k, parts))
    return kit, carriers


def fit_carrier(c: Part, k: Kit, parts: list[Part]) -> Carrier:
    car = Carrier(c, k, c.x, c.y)
    tol = 0.3 * k.peg_r
    on_pegs = [p for p in parts if p.cls in ("peg", "gear") and abs(math.hypot(p.x - c.x, p.y - c.y) - k.peg_r) < tol]
    for _ in range(2):  # the turn from the pegs, then the centre that fits them best, then both again
        if not on_pegs:
            break
        a = np.array([math.atan2(p.y - car.y, p.x - car.x) for p in on_pegs])
        yaw = np.angle(np.exp(4j * a).sum()) / 4
        if len(on_pegs) >= 2:
            phi = yaw + np.round((a - yaw) / (np.pi / 2)) * np.pi / 2
            car.x = float(np.mean([p.x for p in on_pegs] - k.peg_r * np.cos(phi)))
            car.y = float(np.mean([p.y for p in on_pegs] - k.peg_r * np.sin(phi)))
        car.yaw = float(np.degrees(yaw) % 90)
        car.seen = len(on_pegs)
    if not math.isnan(car.yaw):
        ang = np.radians(car.yaw) + np.arange(N_PLANETS) * np.pi / 2
        car.pegs = np.stack([car.x + k.peg_r * np.cos(ang), car.y + k.peg_r * np.sin(ang)], 1)
        for p in parts:
            if p.cls != "gear":
                continue
            dist = np.hypot(car.pegs[:, 0] - p.x, car.pegs[:, 1] - p.y)
            i = int(np.argmin(dist))
            if dist[i] < 0.3 * k.gear_d and car.planets[i] is None:
                car.planets[i], p.role = p, f"planet {i}"
    for p in parts:
        r = math.hypot(p.x - car.x, p.y - car.y)
        if p.cls == "gear" and r < 0.25 * k.gear_d and car.sun is None:
            car.sun, p.role = p, "sun"
        if p.cls == "ring" and r < 0.1 * k.ring_od and car.ring is None:
            car.ring, p.role = p, "ring on carrier"
    return car


def draw(image: np.ndarray, parts: list[Part], carriers: list[Carrier], to_px) -> np.ndarray:
    """The boxes, and each carrier's centre, pegs and state; to_px(x, y) is to_mm's inverse."""
    import cv2

    out = image.copy()
    for p in parts:
        col = COLOURS[p.cls]
        p0, p1 = (int(p.u - p.w / 2), int(p.v - p.h / 2)), (int(p.u + p.w / 2), int(p.v + p.h / 2))
        cv2.rectangle(out, p0, p1, col, 2)
        label = f"{p.cls} {p.conf:.2f}" + ("" if math.isnan(p.d) else f" {p.d:.0f}mm")
        cv2.putText(out, label, (p0[0] + 2, p0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    for c in carriers:
        cu, cv_ = (int(t) for t in to_px(c.x, c.y))
        cv2.drawMarker(out, (cu, cv_), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
        if c.pegs is not None:
            for i, (px, py) in enumerate(c.pegs):
                pu, pv = (int(t) for t in to_px(px, py))
                cv2.line(out, (cu, cv_), (pu, pv), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(out, str(i), (pu + 4, pv - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        state = (
            f"{c.kit.size} mm kit, turn {c.yaw:.1f} deg, planets {sum(p is not None for p in c.planets)}/4"
            f"{', sun' if c.sun else ''}{', ring' if c.ring else ''}"
        )
        cv2.putText(out, state, (cu - 120, cv_ + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
    return out
