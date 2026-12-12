"""The parts detector at work: its error in mm on the synthetic test images, or what it finds in photos. Moves nothing.

    python scripts/locate_parts.py --eval datasets/gears_synth_v1                     # errors in mm, and overlays
    python scripts/locate_parts.py --images frames/ --imgsz 1024                      # photos: overlays, a line a part
    python scripts/locate_parts.py --images photo.jpg --px-per-mm 0.8                 # with a scale: mm and kit size

--weights defaults to runs/gears_v1/weights/best.pt. The error is the distance between a part's true centre and its
box's, for parts wholly in view and at least 60 % visible; it is what the arm would miss by, from the image alone.
Overlays go next to the weights (runs/<name>/located/, or --out): the true parts as green circles, the boxes, and
each carrier's centre, pegs (0-3) and state.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from forgis_team.config import ROOT
from forgis_team.kit import nearest_kit
from forgis_team.parts import CLASSES, PartsDetector, draw, interpret

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def gt_items(gt: dict) -> list[dict]:
    items = []
    for g in gt["instances"]:
        items.append(
            {
                "cls": g["cls"],
                "u": g["u"],
                "v": g["v"],
                "d": g["d_px"],
                "kit": g["kit"],
                "rot": g["rot"],
                "labelled": g["labelled"],
                "clean": g["inside"] > 0.999 and g["visible"] > 0.6,
            }
        )
    for g in gt["pegs"]:
        items.append(
            {
                "cls": "peg",
                "u": g["u"],
                "v": g["v"],
                "d": g["d_px"],
                "labelled": g["labelled"],
                "clean": g["inside"] > 0.999,
            }
        )
    return items


def match(G, P):
    """Pairs (truth, box) by centre distance, at most half the true diameter apart."""
    if not G or not P:
        return []
    cost = np.array([[math.hypot(g["u"] - p.u, g["v"] - p.v) for p in P] for g in G])
    far = cost > np.array([0.5 * g["d"] for g in G])[:, None]
    cost[far] = 1e6
    rows, cols = linear_sum_assignment(cost)
    return [(G[r], P[c]) for r, c in zip(rows, cols) if not far[r, c]]


def evaluate(detector, dataset: Path, split: str, out_dir: Path, overlays: int, limit: int | None) -> None:
    gts = sorted((dataset / "gt" / split).glob("*.json"))[:limit]
    images = [dataset / "images" / split / f"{g.stem}.jpg" for g in gts]
    stats = {c: {"tp": 0, "fp": 0, "fn": 0, "err": [], "derr": [], "kit_ok": [], "scale": []} for c in CLASSES}
    carrier = {"box": [], "fitted": [], "yaw": []}
    scene_kit = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, (gpath, ipath, parts) in enumerate(zip(gts, images, detector.detect([str(p) for p in images]))):
        gt = json.loads(gpath.read_text())
        s = gt["scale_px_per_mm"]
        kit, carriers = interpret(parts, lambda u, v, s=s: (u / s, v / s))
        items = gt_items(gt)
        sizes = {g["kit"] for g in gt["instances"] if g["labelled"]}
        if kit is not None and len(sizes) == 1:
            scene_kit.append(kit.size in sizes)
        for c in CLASSES:
            G = [g for g in items if g["cls"] == c]
            P = [p for p in parts if p.cls == c]
            pairs = match(G, P)
            st = stats[c]
            for g, p in pairs:
                if not g["labelled"]:
                    continue  # a part hidden too much to count either way
                st["tp"] += 1
                if not g["clean"]:
                    continue
                st["err"].append(math.hypot(g["u"] - p.u, g["v"] - p.v) / s)
                st["scale"].append(s)
                if not math.isnan(p.d):
                    st["derr"].append(p.d - g["d"] / s)
                    if c != "peg":
                        st["kit_ok"].append(nearest_kit(c, p.d)[0].size == g["kit"])
                car = next((k for k in carriers if k.part is p), None) if c == "carrier" else None
                if car is not None and car.seen >= 2:
                    carrier["box"].append(math.hypot(g["u"] / s - p.x, g["v"] / s - p.y))
                    carrier["fitted"].append(math.hypot(g["u"] / s - car.x, g["v"] / s - car.y))
                    carrier["yaw"].append(abs((car.yaw - (-g["rot"]) % 90 + 45) % 90 - 45))
            matched = {id(p) for _, p in pairs}
            st["fp"] += sum(id(p) not in matched for p in P)
            st["fn"] += sum(g["labelled"] for g in G) - sum(g["labelled"] for g, _ in pairs)
        if n < overlays:
            img = cv2.imread(str(ipath))
            for g in items:
                if g["labelled"]:
                    cv2.circle(img, (int(g["u"]), int(g["v"])), int(g["d"] / 2), (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / ipath.name), draw(img, parts, carriers, lambda x, y, s=s: (x * s, y * s)))

    print(f"\n{len(gts)} images ({split}). Centre error, mm: parts wholly in view and at least 60 % visible")
    print(
        f"{'class':8s} {'recall':>7s} {'precis.':>7s} {'n':>5s} {'median':>7s} {'p90':>7s} {'max':>7s}"
        f" {'diam.err':>8s} {'kit ok':>7s}"
    )
    for c, st in stats.items():
        e, de = np.array(st["err"]), np.abs(st["derr"])
        line = (
            f"{c:8s} {st['tp'] / max(1, st['tp'] + st['fn']):7.3f} {st['tp'] / max(1, st['tp'] + st['fp']):7.3f}"
            f" {len(e):5d}"
        )
        line += f" {np.median(e):7.2f} {np.percentile(e, 90):7.2f} {e.max():7.2f}" if len(e) else " " * 24
        line += f" {np.median(de):8.2f}" if len(de) else " " * 9
        line += f" {np.mean(st['kit_ok']):7.1%}" if st["kit_ok"] else ""
        print(line)
    err = np.concatenate([np.array(st["err"]) for st in stats.values()])
    scale = np.concatenate([np.array(st["scale"]) for st in stats.values()])
    print("\nby scale (all classes):")
    for lo, hi in ((0.5, 1.0), (1.0, 2.0), (2.0, 3.01)):
        m = (scale >= lo) & (scale < hi)
        if m.any():
            print(
                f"  {lo:.1f}-{hi:.1f} px/mm: median {np.median(err[m]):.2f} mm, p90 {np.percentile(err[m], 90):.2f},"
                f" {m.sum()} parts"
            )
    if carrier["fitted"]:
        print(
            f"\ncarriers with 2+ pegs or planets seen ({len(carrier['fitted'])}): centre error median "
            f"{np.median(carrier['box']):.2f} mm from the box, {np.median(carrier['fitted']):.2f} mm fitted to the "
            f"pegs; turn error median {np.median(carrier['yaw']):.2f} deg, p90 {np.percentile(carrier['yaw'], 90):.2f}"
        )
    if scene_kit:
        print(f"kit size right in {np.mean(scene_kit):.1%} of the one-kit images")
    print(f"overlays: {out_dir}")


def photos(detector, paths: list[Path], scale: float | None, out_dir: Path) -> None:
    files = []
    for p in paths:
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES) if p.is_dir() else [p]
    out_dir.mkdir(parents=True, exist_ok=True)
    s = scale or math.nan
    for f, parts in zip(files, detector.detect([str(f) for f in files])):
        kit, carriers = interpret(parts, lambda u, v, s=s: (u / s, v / s))
        counts = {c: sum(p.cls == c for p in parts) for c in CLASSES}
        print(
            f"{f.name}: " + ", ".join(f"{n} {c}" for c, n in counts.items() if n) + (f"; kit {kit.size}" if kit else "")
        )
        for p in sorted(parts, key=lambda p: (p.cls, -p.conf)):
            mm = "" if math.isnan(p.x) else f"  mm ({p.x:7.1f}, {p.y:7.1f}) d {p.d:5.1f}"
            print(f"    {p.cls:8s} {p.conf:.2f}  px ({p.u:6.1f}, {p.v:6.1f}) {p.w:5.0f}x{p.h:<5.0f}{mm}  {p.role}")
        cv2.imwrite(
            str(out_dir / f"{f.stem}.jpg"), draw(cv2.imread(str(f)), parts, carriers, lambda x, y, s=s: (x * s, y * s))
        )
    print(f"overlays: {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, default=ROOT / "runs" / "gears_v1" / "weights" / "best.pt")
    ap.add_argument(
        "--imgsz",
        type=int,
        default=512,
        help="the network's input; photos larger than the training "
        "images need more (1024 or the photo's width) so that parts keep their size in pixels",
    )
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--eval", type=Path, help="a synth_topdown.py dataset: errors on its test split")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, help="only the first N images")
    ap.add_argument("--overlays", type=int, default=12)
    ap.add_argument("--images", type=Path, nargs="+", help="photos, or folders of them")
    ap.add_argument("--px-per-mm", type=float, help="the photos' scale on the table, if known")
    ap.add_argument("--out", type=Path, help="the overlays' folder (default: runs/<name>/eval_<split> or located)")
    args = ap.parse_args()
    if not (args.eval or args.images):
        ap.error("give --eval or --images")
    detector = PartsDetector(args.weights, args.imgsz, args.conf)
    run = args.weights.parent.parent
    if args.eval:
        evaluate(detector, args.eval, args.split, args.out or run / f"eval_{args.split}", args.overlays, args.limit)
    if args.images:
        photos(detector, args.images, args.px_per_mm, args.out or run / "located")


if __name__ == "__main__":
    main()
