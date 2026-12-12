"""How far the parts found are from where they are, in millimetres: the whole chain (detector, then each box solved
for its part's axis, forgis_team.world) on synthetic orthophotos whose ground truth is known.

    python scripts/eval_world.py                                   # datasets/gears_ortho_v2 test split, models/gears_ortho_v4.pt
    python scripts/eval_world.py --split val --weights runs/gears_ortho_v2/weights/best.pt

Each image's ground truth (gt/<split>/<name>.json) has the camera and every part's axis in the base frame; the
detections are solved as on the robot (Locator.place) and matched to the labelled parts of the same type, nearest
first, within 25 mm (gears, pegs: 15). Prints, by type: how many were found, the axis's error (median, 90th
percentile, worst), the same for the parts seen whole (the sightings a merged position is made of: locate_world
uses only those when it has any), the diameter's error; and the boxes that match nothing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from forgis_team.config import ROOT
from forgis_team.kit import KITS, PEG_D
from forgis_team.ortho import View
from forgis_team.parts import PartsDetector
from forgis_team.world import Locator


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "gears_ortho_v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / "gears_ortho_v4.pt")
    ap.add_argument("--imgsz", type=int, default=1216)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    loc = Locator.__new__(Locator)  # no Ortho needed: each image's view comes from its ground truth
    loc.detector = PartsDetector(args.weights, imgsz=args.imgsz, conf=args.conf)
    files = sorted((args.data / "images" / args.split).glob("*.jpg"))
    errs: dict[str, list] = {c: [] for c in ("carrier", "ring", "gear", "peg")}
    missed = {c: 0 for c in errs}
    extra = {c: 0 for c in errs}
    for f in files:
        gt = json.loads((args.data / "gt" / args.split / f"{f.stem}.json").read_text())
        image = cv2.imread(str(f))
        valid = ~(np.abs(image.astype(int) - 128) <= 4).all(axis=2)  # the grey: not seen
        cam = np.array(gt["camera"])
        view = View(
            image,
            valid,
            tuple(gt["window"]),
            gt["ppm"],
            cam,
            cam[2] - gt["camera_height_mm"] / 1000,
            gt["z_map_mm"] / 1000,
        )
        seen = loc.place(view, loc.detector.detect([image])[0])
        truth = [
            (i["cls"], i["x"], i["y"], KITS[i["kit"]].diameter(i["cls"])) for i in gt["instances"] if i["labelled"]
        ]
        truth += [("peg", p["x"], p["y"], PEG_D) for p in gt["pegs"] if p["labelled"]]
        used = set()
        for cls, x, y, d in truth:
            reach = 0.015 if cls in ("gear", "peg") else 0.025
            best = min(
                (s for k, s in enumerate(seen) if k not in used and s.cls == cls),
                key=lambda s: math.hypot(s.x - x, s.y - y),
                default=None,
            )
            if best is None or math.hypot(best.x - x, best.y - y) > reach:
                missed[cls] += 1
                continue
            used.add(seen.index(best))
            errs[cls].append(
                (
                    math.hypot(best.x - x, best.y - y) * 1000,
                    best.d - d if not math.isnan(best.d) else math.nan,
                    best.whole,
                )
            )
        for k, s in enumerate(seen):
            if k not in used:
                extra[s.cls] += 1
    print(f"{len(files)} images ({args.split}), {args.weights.name}")
    print(
        f"{'part':8s} {'found':>11s}  {'axis error mm: median':>21s} {'p90':>5s} {'worst':>6s}   "
        f"{'seen whole: n':>13s} {'median':>6s} {'p90':>5s}   {'diameter mm: median':>19s} {'p90 |.|':>7s}  {'extra':>5s}"
    )
    for cls, e in errs.items():
        n = len(e) + missed[cls]
        if not n:
            continue
        a = np.array([v[0] for v in e])
        aw = np.array([v[0] for v in e if v[2]])  # the sightings a merged position is made of
        d = np.array([v[1] for v in e if not math.isnan(v[1])])
        print(
            f"{cls:8s} {len(e):5d}/{n:<5d}  {np.median(a):21.2f} {np.percentile(a, 90):5.2f} {a.max():6.2f}   "
            f"{len(aw):13d} {np.median(aw):6.2f} {np.percentile(aw, 90):5.2f}   "
            f"{np.median(d) if len(d) else math.nan:+19.2f} {np.percentile(np.abs(d), 90) if len(d) else math.nan:7.2f}"
            f"  {extra[cls]:5d}"
        )


if __name__ == "__main__":
    main()
