"""Where the parts are, in the robot's base frame: wrist-camera photos (with their .json) to one list of parts.

    python scripts/locate_world.py data/captures/bench_1                  # every photo there; prints the parts
    python scripts/locate_world.py data/captures/bench_1 --measure        # the diameters by colour: COLOUR_KIT
    python scripts/locate_world.py photo1.jpg photo2.jpg --weights runs/gears_v1/weights/best.pt

Each photo is rectified onto the table, the detector runs on it, and every box becomes a part's axis in the base
frame with its colour, diameter and kit (forgis_team.world); the photos' parts are then merged. Writes
data/world/<folder>/: each orthophoto with its boxes and the parts' axes (*_world.jpg), and parts.json: the merged
parts (x, y, z_top in metres, base frame; d in mm), the carriers' turn and pegs.

    python scripts/locate_world.py data/captures/bench_1 --labels datasets/real_ortho_v1

--labels also writes the orthophotos as a YOLO dataset (all in val), each labelled with the merged parts drawn back
into it (their kit's size, the parallax of the photo): what all the photos agree on, a real test set for a model
trained on synthetic images. Look at the *_labels.jpg before trusting it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from forgis_team.config import DATA, ROOT
from forgis_team.ortho import load_photo
from forgis_team.parts import COLOURS
from forgis_team.world import Locator


def photos_in(paths):
    out = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("cam2_*.jpg")) if p.is_dir() else [p]
        out += [f for f in files if f.with_suffix(".json").exists()]
    return out


def draw(view, seen):
    img = view.image.copy()
    for s in seen:
        col = COLOURS[s.cls]
        u0, v0, u1, v1 = (round(float(b)) for b in s.box)
        cv2.rectangle(img, (u0, v0), (u1, v1), col, 2 if s.whole else 1)
        u, v = view.to_pixel(s.x, s.y)
        cv2.drawMarker(img, (round(float(u)), round(float(v))), col, cv2.MARKER_CROSS, 12, 2)
        d = "" if math.isnan(s.d) else f" {s.d:.0f}"
        cv2.putText(
            img,
            f"{s.cls[:4]} {s.colour[:3]}{d}",
            (u0, max(v0 - 4, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            col,
            1,
            cv2.LINE_AA,
        )
    cu, cv_ = view.to_pixel(view.camera[0], view.camera[1])
    cv2.drawMarker(img, (int(cu), int(cv_)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 24, 2)
    return img


def write_labels(dest: Path, files, orthos, parts, carriers, check: Path) -> int:
    """The orthophotos with the merged parts drawn back in as YOLO boxes: what all the photos agree on."""
    from forgis_team.kit import KITS, PEG_D
    from forgis_team.ortho import GREY
    from forgis_team.parts import CLASSES
    from forgis_team.world import RING_H, mask_region, silhouette_box

    for d in ("images/val", "labels/val"):
        (dest / d).mkdir(parents=True, exist_ok=True)
    shapes = []  # cls, x, y, radius, z_bottom, z_top (m)
    masked = []  # parts left out (place_by_pixels): greyed in every photo, with their boxes there
    for p in parts:
        kit = KITS.get(p.kit_size) if p.kit_size else None
        if getattr(p, "mask", False):
            k = kit or KITS[140]
            top = {"carrier": k.plate_top, "ring": RING_H, "gear": 16.0, "peg": k.peg_top}[p.cls]
            masked.append((p, k.diameter(p.cls) / 2000, p.base / 1000, (p.base + top) / 1000))
            continue
        if p.cls == "peg" or kit is None:
            continue
        top = {"carrier": kit.plate_top, "ring": 16.0, "gear": 16.0}[p.cls]
        shapes.append((p.cls, p.x, p.y, kit.diameter(p.cls) / 2000, p.base / 1000, (p.base + top) / 1000))
    for c in carriers:
        for (px, py), planet in zip(c.pegs if c.pegs is not None else [], c.planets):
            if planet is None:
                shapes.append(("peg", px / 1000, py / 1000, PEG_D / 2000, c.kit.plate_top / 1000, c.kit.peg_top / 1000))
    total = 0
    for f, view in zip(files, orthos):
        H, W = view.image.shape[:2]
        image = view.image.copy()
        for p, r, zb, zt in masked:
            u0, v0, u1, v1 = mask_region(view, p.x, p.y, r, zb, zt)
            image[v0:v1, u0:u1] = GREY
            for sg in p.seen:  # and its boxes in this photo, a little wider
                if sg.view is view:
                    a0, b0 = max(int(sg.box[0]) - 10, 0), max(int(sg.box[1]) - 10, 0)
                    image[b0 : int(sg.box[3]) + 10, a0 : int(sg.box[2]) + 10] = GREY
        lines, vis = [], image.copy()
        for cls, x, y, r, zb, zt in shapes:
            u0, v0, u1, v1 = silhouette_box(view, x, y, r, zb, zt)
            a0, b0, a1, b1 = max(u0, 0.0), max(v0, 0.0), min(u1, W), min(v1, H)
            if a1 <= a0 or b1 <= b0:
                continue
            inside = (a1 - a0) * (b1 - b0) / ((u1 - u0) * (v1 - v0))
            seen = view.valid[int(b0) : int(np.ceil(b1)), int(a0) : int(np.ceil(a1))].mean()
            if inside < 0.4 or seen < 0.3:
                continue
            lines.append(
                f"{CLASSES.index(cls)} {(a0 + a1) / 2 / W:.6f} {(b0 + b1) / 2 / H:.6f} {(a1 - a0) / W:.6f} {(b1 - b0) / H:.6f}"
            )
            cv2.rectangle(vis, (round(a0), round(b0)), (round(a1), round(b1)), COLOURS[cls], 2)
        cv2.imwrite(str(dest / "images" / "val" / f"{f.stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (dest / "labels" / "val" / f"{f.stem}.txt").write_text("\n".join(lines) + "\n", newline="\n")
        cv2.imwrite(str(check / f"{f.stem}_labels.jpg"), vis)
        total += len(lines)
    (dest / "data.yaml").write_text(
        "train: images/val\nval: images/val\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        newline="\n",
    )
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photos", nargs="+", help="photos or folders of them, each with its .json (tool pose)")
    ap.add_argument(
        "--weights", type=Path, default=None, help="default: the newest of models/gears_ortho_v5.pt, v4, v3, v2"
    )
    ap.add_argument("--imgsz", type=int, default=1216)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", type=Path, default=None, help="default data/world/<the first folder's name>")
    ap.add_argument("--measure", action="store_true", help="print the rings' and carriers' diameters by colour")
    ap.add_argument("--labels", type=Path, default=None, help="write the orthophotos + consensus labels there")
    ap.add_argument(
        "--pixels",
        action="store_true",
        help="for training labels: loose coloured gears and edge parts placed by their colour's pixels, black edge "
        "parts masked (world.place_by_pixels); parts.json gets them",
    )
    args = ap.parse_args()
    candidates = (  # the team's models in git, newest first; then the first one
        ROOT / "models" / "gears_ortho_v5.pt",
        ROOT / "models" / "gears_ortho_v4.pt",
        ROOT / "models" / "gears_ortho_v3.pt",
        ROOT / "models" / "gears_ortho_v2.pt",
        ROOT / "runs" / "gears_v1" / "weights" / "best.pt",
    )
    weights = args.weights or next((w for w in candidates if w.exists()), None)
    if weights is None:
        raise SystemExit("no weights: train first (scripts/train_yolo.py) or give --weights")
    files = photos_in(args.photos)
    if not files:
        raise SystemExit("no photos with their .json there")
    first = Path(args.photos[0])
    out = args.out or DATA / "world" / (first.name if first.is_dir() else first.parent.name)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} photos, weights {weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights}")

    loc = Locator(weights, imgsz=args.imgsz, conf=args.conf)
    views, orthos = [], []
    for f in files:
        image, pose, width = load_photo(f)
        view, seen = loc.look(image, pose, width)
        views.append((view, seen))
        orthos.append(view)
        cv2.imwrite(str(out / f"{f.stem}_world.jpg"), draw(view, seen))
    parts, carriers = loc.merge(views)
    for p in loc.dropped:
        print(f"dropped: {p.cls} {p.colour} at ({p.x:.4f}, {p.y:.4f}), {p.note}")
    if args.pixels:
        from forgis_team.world import place_by_pixels

        for line in place_by_pixels(parts):
            print(f"pixels: {line}")

    print(
        f"\n{'part':8s} {'colour':7s} {'kit':>4s} {'x m':>8s} {'y m':>7s} {'z_top':>6s} {'d mm':>6s} {'views':>5s}"
        f" {'±mm':>5s} {'conf':>5s}  role / note"
    )
    order = {"carrier": 0, "ring": 1, "gear": 2, "peg": 3}
    for p in sorted(parts, key=lambda p: (order[p.cls], p.colour, p.x)):
        d = "" if math.isnan(p.d) else f"{p.d:6.1f}"
        print(
            f"{p.cls:8s} {p.colour:7s} {p.kit_size or '':>4} {p.x:8.4f} {p.y:7.4f} {p.z_top:6.3f} {d:>6s} "
            f"{p.views:5d} {p.spread:5.1f} {p.conf:5.2f}  {p.role}{' / ' + p.note if p.note else ''}"
        )
    for c in carriers:
        held = sum(p is not None for p in c.planets)
        print(
            f"carrier {c.kit.size}: centre ({c.x / 1000:.4f}, {c.y / 1000:.4f}), turn {c.yaw:.1f} deg from "
            f"{c.seen} pegs/planets, planets {held}/4{', sun' if c.sun else ''}{', ring' if c.ring else ''}"
        )
    record = {
        "photos": [str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f) for f in files],
        "parts": [
            {
                "cls": p.cls,
                "colour": p.colour,
                "kit": p.kit_size,
                "x": round(p.x, 5),
                "y": round(p.y, 5),
                "z_top": round(p.z_top, 5),
                "d_mm": None if math.isnan(p.d) else round(p.d, 1),
                "views": p.views,
                "spread_mm": round(p.spread, 1),
                "base_mm": p.base,
                "conf": round(p.conf, 3),
                "role": p.role,
                "note": p.note,
                "mask": p.mask,
            }
            for p in parts
        ],
        "carriers": [
            {
                "kit": c.kit.size,
                "x": round(c.x / 1000, 5),
                "y": round(c.y / 1000, 5),
                "yaw_deg": None if math.isnan(c.yaw) else round(c.yaw, 2),
                "pegs": None if c.pegs is None else np.round(c.pegs / 1000, 5).tolist(),
                "planets": [p is not None for p in c.planets],
                "sun": c.sun is not None,
                "ring": c.ring is not None,
            }
            for c in carriers
        ],
    }
    (out / "parts.json").write_text(json.dumps(record, indent=1))
    print(f"\n{out / 'parts.json'}; the orthophotos with their boxes: {out}/*_world.jpg")

    if args.labels:
        n = write_labels(args.labels, files, orthos, parts, carriers, out)
        print(f"\n{args.labels}: {len(files)} orthophotos, {n} boxes; drawn in {out}/*_labels.jpg")

    if args.measure:
        print("\ndiameters by colour (every whole sighting, mm): median, spread, count")
        for cls in ("carrier", "ring", "gear"):
            for colour in ("black", "red", "green", "yellow", "unknown"):
                ds = [s.d for _, v in views for s in v if s.cls == cls and s.colour == colour and not math.isnan(s.d)]
                if ds:
                    q = np.percentile(ds, [25, 50, 75])
                    print(f"  {cls:8s} {colour:7s} {q[1]:6.1f}  ({q[0]:.1f} .. {q[2]:.1f})  n {len(ds)}")


if __name__ == "__main__":
    main()
