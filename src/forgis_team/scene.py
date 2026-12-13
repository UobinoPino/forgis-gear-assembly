"""The bench as the robot knows it after the survey: every part with its CAD where it was found, counted by colour.

    from forgis_team.scene import Bench

    bench = Bench.load("data/world/bench_1/parts.json")     # or Bench.from_world(*locator.merge(views))
    print(bench.inventory_text())                           # per colour: carriers, rings, gears; a whole kit or not
    plan = bench.kit_for("red")                             # can the red kit be assembled? with which parts, where
    print(plan.message)                                     # plan.ok, plan.carrier, plan.gears, plan.ring
    image = bench.draw_cad(photo, tcp_pose, ortho.cal)      # the CAD's outlines drawn into a cam2 photo
    bench.log_rerun()                                       # the 3D scene (after rerun.init and rerun.save/spawn)

The CAD is the organisers' STL files: only triangles, in the part's own frame (mm, z up, the origin on the part's
axis at its bottom face; a carrier's pegs at 0, 90, 180 and 270 degrees), with no colour and no position. Each part
is placed by its pose from the survey: turned about the vertical by its yaw (a carrier's from its pegs; a gear's or a
ring's teeth are not measured, so 0), its axis at (x, y), its top at z_top. The pegs are the carrier's own (in its
CAD): the detected ones are marked, not drawn.

A kit to assemble is a carrier, five gears (four planets and the sun: the same gear) and a ring, all of one colour
(kit.COLOUR_KIT gives its size). kit_for() says whether the bench holds them, which ones to use (the gears nearest
the carrier first; those already on it count), and, when some are missing, the same-size parts of other colours.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np

from forgis_team.calibration import pose_to_matrix
from forgis_team.config import ROOT
from forgis_team.kit import COLOUR_KIT, KITS

NEED = {"carrier": 1, "gear": 5, "ring": 1}  # a kit: its carrier, 4 planets and the sun (the same gear), its ring
RGB = {  # the parts' colours in the 3D scene (black a dark grey, to see its shape)
    "black": (55, 55, 60),
    "red": (205, 35, 35),
    "green": (60, 180, 75),
    "yellow": (235, 200, 40),
    "unknown": (160, 160, 160),
}
OUTLINE = {  # BGR, drawn over the photos: as forgis_team.parts.COLOURS
    "carrier": (60, 180, 75),
    "ring": (230, 50, 50),
    "gear": (0, 200, 255),
}


@dataclass
class Item:
    """A part on the bench (base frame, m), as the survey found it."""

    id: str
    cls: str  # carrier, ring, gear, peg
    colour: str
    kit: int | None
    x: float
    y: float
    z_top: float
    d_mm: float | None = None
    views: int = 0
    spread_mm: float = math.nan
    role: str = "loose"  # loose, planet k, sun, ring on carrier
    note: str = ""
    yaw_deg: float | None = None  # a carrier's turn (its pegs at yaw + k 90 deg); None: not measured

    @property
    def loose(self) -> bool:
        return self.role == "loose"

    def where(self) -> str:
        return f"({self.x:.3f}, {self.y:.3f})"


@dataclass
class KitPlan:
    """What assembling one colour's kit takes: the parts to use, or what is missing."""

    colour: str
    kit: int | None
    ok: bool
    carrier: Item | None
    gears: list[Item]  # the five to use (already on the carrier first), fewer if missing
    ring: Item | None
    missing: dict[str, int]  # class -> how many more
    substitutes: dict[str, list[Item]] = field(default_factory=dict)  # same size, other colours, loose
    message: str = ""
    assembled: bool = False  # the five gears and the ring already on the carrier: nothing left to do


def load_stl(path: Path) -> np.ndarray:
    """An STL file's triangles (n x 3 x 3, the file's units): ASCII or binary."""
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        vals = [
            line.split()[1:4]
            for line in data.decode("ascii", "ignore").splitlines()
            if line.strip().startswith("vertex")
        ]
        return np.array(vals, float).reshape(-1, 3, 3)
    n = int.from_bytes(data[80:84], "little")
    rec = np.frombuffer(data[84 : 84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


@cache
def cad(kit: int, cls: str) -> tuple[np.ndarray, np.ndarray]:
    """A part's CAD in its own frame, in metres: triangles (n x 3 x 3) and their normals (n x 3)."""
    tri = load_stl(KITS[kit].stl(cls)) / 1000.0
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    return tri, nrm


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


class Bench:
    def __init__(self, items: list[Item], photos: list[str] | None = None):
        self.items = items
        self.photos = photos or []

    # ------------------------------------------------------------------ reading the survey's results

    @classmethod
    def load(cls, path) -> Bench:
        """From the parts.json that scripts/locate_world.py writes."""
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        parts = record["parts"]
        carriers = record.get("carriers", [])
        rows = [
            (
                p["cls"],
                p["colour"],
                p.get("kit"),
                p["x"],
                p["y"],
                p["z_top"],
                p.get("d_mm"),
                p.get("views", 0),
                p.get("spread_mm", math.nan),
                p.get("role", "loose"),
                p.get("note", ""),
            )
            for p in parts
        ]
        fits = [(c["kit"], c["x"], c["y"], c.get("yaw_deg")) for c in carriers]
        return cls(_items(rows, fits), record.get("photos", []))

    @classmethod
    def from_world(cls, parts, carriers) -> Bench:
        """From forgis_team.world's Locator.merge(): its WorldParts and Carriers (mm, degrees)."""
        rows = [
            (
                p.cls,
                p.colour,
                p.kit_size,
                p.x,
                p.y,
                p.z_top,
                None if math.isnan(p.d) else p.d,
                p.views,
                p.spread,
                p.role,
                p.note,
            )
            for p in parts
        ]
        fits = [(c.kit.size, c.x / 1000, c.y / 1000, None if math.isnan(c.yaw) else c.yaw) for c in carriers]
        return cls(_items(rows, fits))

    # ------------------------------------------------------------------ counting

    def of(self, cls: str, colour: str | None = None) -> list[Item]:
        return [i for i in self.items if i.cls == cls and (colour is None or i.colour == colour)]

    def colours(self) -> list[str]:
        found = {i.colour for i in self.items if i.cls != "peg"}
        return sorted(found, key=lambda c: (c == "unknown", c))

    def inventory(self) -> dict[str, dict]:
        """Per colour: its kit's size, how many carriers, rings and gears (loose / on a carrier), a whole kit or not."""
        out = {}
        for colour in self.colours():
            gears = self.of("gear", colour)
            row = {
                "kit": COLOUR_KIT.get(colour),
                "carrier": len(self.of("carrier", colour)),
                "ring": len(self.of("ring", colour)),
                "gear": len(gears),
                "gear_mounted": sum(not g.loose for g in gears),
            }
            plan = self.kit_for(colour) if colour != "unknown" else None
            row["whole_kit"] = plan is not None and plan.ok
            row["assembled"] = plan is not None and plan.assembled
            out[colour] = row
        return out

    def inventory_text(self) -> str:
        lines = [f"{'colour':8s} {'kit':>4s} {'carrier':>7s} {'ring':>4s} {'gears':>9s}  whole kit"]
        for colour, r in self.inventory().items():
            gears = f"{r['gear']}" + (f" ({r['gear_mounted']} on)" if r["gear_mounted"] else "")
            lines.append(
                f"{colour:8s} {r['kit'] or '?':>4} {r['carrier']:7d} {r['ring']:4d} {gears:>9s}  "
                f"{'assembled' if r['assembled'] else 'yes' if r['whole_kit'] else 'no'}"
            )
        pegs = len(self.of("peg"))
        lines.append(f"(+ {pegs} pegs seen on the carriers; a kit needs 1 carrier, 5 gears, 1 ring)")
        return "\n".join(lines)

    def kit_for(self, colour: str) -> KitPlan:
        """Whether the bench holds the whole kit of this colour, the parts to use, and else what is missing."""
        colour = colour.lower()
        size = COLOUR_KIT.get(colour)
        carriers = sorted(self.of("carrier", colour), key=lambda c: -c.views)
        carrier = carriers[0] if carriers else None
        if carrier is not None and carrier.kit:
            size = carrier.kit

        def on_carrier(p: Item) -> bool:  # mounted on the carrier chosen (not on another one)
            if carrier is None or p.loose or not size:
                return False
            return math.hypot(p.x - carrier.x, p.y - carrier.y) < KITS[size].carrier_d / 2000

        gears = self.of("gear", colour)
        mounted = [g for g in gears if on_carrier(g)]
        free = [g for g in gears if g.loose]
        if carrier is not None:
            free.sort(key=lambda g: math.hypot(g.x - carrier.x, g.y - carrier.y))
        use = (mounted + free)[: NEED["gear"]]
        rings = [r for r in self.of("ring", colour) if r.loose or on_carrier(r)]
        ring = max(rings, key=lambda r: r.views) if rings else None
        have = {"carrier": int(carrier is not None), "gear": len(use), "ring": int(ring is not None)}
        missing = {c: NEED[c] - have[c] for c in NEED if have[c] < NEED[c]}

        substitutes: dict[str, list[Item]] = {}
        if size:
            for c in missing:
                subs = [
                    i
                    for i in self.of(c)
                    if i.colour != colour and i.loose and (i.kit == size or COLOUR_KIT.get(i.colour) == size)
                ]
                if subs:
                    substitutes[c] = subs

        plan = KitPlan(colour, size, not missing, carrier, use, ring, missing, substitutes)
        plan.assembled = plan.ok and not any(g.loose for g in use) and not ring.loose
        plan.message = _message(plan, len(carriers), len(gears) - len(mounted) - len(free))
        return plan

    # ------------------------------------------------------------------ the CAD where the parts are

    def drawable(self) -> list[Item]:
        return [i for i in self.items if i.cls in ("carrier", "ring", "gear") and i.kit in KITS]

    def pose(self, item: Item) -> tuple[np.ndarray, np.ndarray]:
        """The part's CAD frame in the base frame: rotation (3 x 3) and translation (m): its bottom on its support."""
        tri, _ = cad(item.kit, item.cls)
        height = float(tri[..., 2].max())
        return rot_z(item.yaw_deg or 0.0), np.array([item.x, item.y, item.z_top - height])

    def placed(self, item: Item) -> np.ndarray:
        """The part's CAD triangles in the base frame (n x 3 x 3, m)."""
        tri, _ = cad(item.kit, item.cls)
        R, t = self.pose(item)
        return tri @ R.T + t

    def draw_cad(self, image: np.ndarray, tcp_pose, cal) -> np.ndarray:
        """A cam2 photo (BGR) with every part's CAD outline drawn where the survey put it, and the pegs it saw: on a
        right estimate, each outline sits on its part (a gear's teeth turned anyhow: their turn is not measured)."""
        import cv2

        out = image.copy()
        H, W = out.shape[:2]
        scale = W / cal.width
        cam_T_base = np.linalg.inv(pose_to_matrix(tcp_pose) @ cal.tcp_T_camera)

        def project(points):
            pc = np.asarray(points, float).reshape(-1, 3) @ cam_T_base[:3, :3].T + cam_T_base[:3, 3]
            uv, _ = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal.K, cal.D)
            return uv.reshape(-1, 2) * scale, pc[:, 2]

        labels = []
        for item in self.drawable():
            uv, depth = project(self.placed(item))
            if (depth < 0.03).any():
                continue
            tri = uv.reshape(-1, 3, 2)
            lo, hi = tri.reshape(-1, 2).min(0), tri.reshape(-1, 2).max(0)
            if hi[0] < 0 or hi[1] < 0 or lo[0] >= W or lo[1] >= H:
                continue  # not in this photo
            mask = np.zeros((H, W), np.uint8)
            pts = np.clip(tri * 4, -8 * max(W, H), 8 * max(W, H)).astype(np.int32)
            cv2.fillPoly(mask, list(pts), 255, cv2.LINE_8, 2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, contours, -1, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.drawContours(out, contours, -1, OUTLINE[item.cls], 2, cv2.LINE_AA)
            labels.append((item, (int(np.clip(lo[0], 0, W - 1)), int(np.clip(lo[1] - 8, 20, H - 1)))))
        pegs = self.of("peg")
        if pegs:
            uv, depth = project([(p.x, p.y, p.z_top) for p in pegs])
            for (u, v), z in zip(uv, depth):
                if z > 0.03 and 0 <= u < W and 0 <= v < H:
                    cv2.drawMarker(out, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 22, 3)
        for item, (u, v) in labels:  # last, over every outline
            text = f"{item.cls} {item.colour} {item.kit}"
            cv2.putText(out, text, (u, v), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(out, text, (u, v), cv2.FONT_HERSHEY_SIMPLEX, 0.9, OUTLINE[item.cls], 2, cv2.LINE_AA)
        return out

    # ------------------------------------------------------------------ the 3D scene (Rerun)

    def log_rerun(self, table_corners=None, mosaic=None, plans: list[KitPlan] | None = None) -> None:
        """Logs the bench to the current Rerun recording (static): the base frame's axes, the table, the photo of it
        (mosaic: image BGR and its window x0, x1, y0, y1 and the table plane n, d), every part's CAD in its colour,
        the pegs seen, and the inventory with the kit plans as a text panel."""
        import rerun as rr

        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log(
            "world/base",
            rr.Arrows3D(
                origins=np.zeros((3, 3)),
                vectors=np.eye(3) * 0.1,
                colors=[(230, 60, 60), (60, 200, 60), (60, 90, 230)],
                labels=["x", "y", "z"],
            ),
            static=True,
        )
        if table_corners is not None:
            c = np.asarray(table_corners, float) - [0, 0, 0.001]  # just under the photo
            rr.log(
                "world/table",
                rr.Mesh3D(vertex_positions=c, triangle_indices=[[0, 1, 2], [0, 2, 3]], albedo_factor=(205, 205, 200)),
                static=True,
            )
        if mosaic is not None:
            image, (x0, x1, y0, y1), (n, d) = mosaic
            z = lambda x, y: (d - n[0] * x - n[1] * y) / n[2]
            corners = [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]  # the image's top-left, top-right, ...
            rr.log(
                "world/table/photo",
                rr.Mesh3D(
                    vertex_positions=[(x, y, z(x, y)) for x, y in corners],
                    triangle_indices=[[0, 2, 1], [0, 3, 2]],  # facing up
                    vertex_texcoords=[(0, 0), (1, 0), (1, 1), (0, 1)],
                    albedo_texture=image[..., ::-1],  # RGB
                ),
                static=True,
            )
        tops, labels = [], []
        for item in self.drawable():
            tri, nrm = cad(item.kit, item.cls)
            R, t = self.pose(item)
            rr.log(f"world/parts/{item.id}", rr.Transform3D(translation=t, mat3x3=R), static=True)
            rr.log(
                f"world/parts/{item.id}/cad",
                rr.Mesh3D(
                    vertex_positions=tri.reshape(-1, 3),
                    triangle_indices=np.arange(3 * len(tri)).reshape(-1, 3),
                    vertex_normals=np.repeat(nrm, 3, axis=0),
                    albedo_factor=RGB.get(item.colour, RGB["unknown"]),
                ),
                static=True,
            )
            tops.append((item.x, item.y, item.z_top + 0.015))
            spread = "" if math.isnan(item.spread_mm) else f" ±{item.spread_mm:.1f}mm"
            labels.append(f"{item.id} ({item.views} views{spread})")
        if tops:
            rr.log("world/labels", rr.Points3D(tops, labels=labels, radii=0.002, colors=(40, 40, 40)), static=True)
        pegs = self.of("peg")
        if pegs:
            rr.log(
                "world/pegs_seen",
                rr.Points3D([(p.x, p.y, p.z_top + 0.002) for p in pegs], radii=0.004, colors=(255, 0, 255)),
                static=True,
            )
        text = "## Inventory\n\n```\n" + self.inventory_text() + "\n```\n"
        for plan in plans or []:
            text += f"\n## {plan.colour} kit\n\n{plan.message}\n"
        rr.log("inventory", rr.TextDocument(text, media_type=rr.MediaType.MARKDOWN), static=True)


def _items(rows, fits) -> list[Item]:
    """parts.json's rows as Items, numbered by class and colour; a carrier takes its fit's centre and turn (from
    its pegs) when there is one."""
    items, count = [], {}
    order = {"carrier": 0, "ring": 1, "gear": 2, "peg": 3}
    for cls, colour, kit, x, y, z_top, d, views, spread, role, note in sorted(
        rows, key=lambda r: (order.get(r[0], 9), r[1], r[3], r[4])
    ):
        n = count[(cls, colour)] = count.get((cls, colour), 0) + 1
        item = Item(
            f"{cls}_{colour}_{n}",
            cls,
            colour,
            kit,
            x,
            y,
            z_top,
            d,
            views,
            math.nan if spread is None else spread,
            role or "loose",
            note or "",
        )
        if cls == "carrier" and fits:
            k, fx, fy, yaw = min(fits, key=lambda f: math.hypot(f[1] - x, f[2] - y))
            if (kit is None or k == kit) and math.hypot(fx - x, fy - y) < 0.02:
                item.x, item.y, item.yaw_deg = fx, fy, yaw
        items.append(item)
    return items


def _message(plan: KitPlan, n_carriers: int, elsewhere: int) -> str:
    name = f"{plan.colour} kit" + (f" ({plan.kit} mm)" if plan.kit else "")
    if plan.assembled:
        return f"{name}: already assembled at {plan.carrier.where()} (5 gears and the ring on its carrier)."
    if plan.ok:
        c, r = plan.carrier, plan.ring
        on = sum(not g.loose for g in plan.gears)
        loose = [g.where() for g in plan.gears if g.loose]
        turn = "turn unknown" if c.yaw_deg is None else f"turned {c.yaw_deg:.0f} deg"
        text = (
            f"{name}: ready. Carrier at {c.where()} ({turn}); 5 gears"
            + (f" ({on} already on it)" if on else "")
            + (": " + ", ".join(loose) if loose else "")
            + f"; ring at {r.where()}"
            + (" (already on it)" if not r.loose else "")
            + "."
        )
        if n_carriers > 1:
            text += f" ({n_carriers} {plan.colour} carriers on the bench: the most seen one taken.)"
        return text
    have = {
        "carrier": 1 - plan.missing.get("carrier", 0),
        "gear": 5 - plan.missing.get("gear", 0),
        "ring": 1 - plan.missing.get("ring", 0),
    }
    lacks = ", ".join(f"{n} {c}{'s' if n > 1 else ''} (found {have[c]} of {NEED[c]})" for c, n in plan.missing.items())
    text = f"{name}: NOT enough parts to assemble it: missing {lacks}."
    if elsewhere:
        text += f" {elsewhere} {plan.colour} gear(s) sit on another carrier."
    if plan.substitutes:
        subs = "; ".join(
            f"{len(v)} {c}{'s' if len(v) > 1 else ''} " + ", ".join(f"{i.colour} at {i.where()}" for i in v[:5])
            for c, v in plan.substitutes.items()
        )
        text += f" Same-size parts of other colours on the bench: {subs}."
    return text


def table_corners() -> np.ndarray:
    """The table's four corners (base frame, m), as scripts/measure_table.py measured them."""
    return np.array(json.loads((ROOT / "calibration" / "table.json").read_text())["corners"], float)
