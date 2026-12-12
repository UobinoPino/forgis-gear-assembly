"""Close looks at single parts (forgis_team.closeup), tried on photos already taken; nothing moves.

    python scripts/closeup.py --plan                        # every part of parts.json: the TCP pose for a close look
    python scripts/closeup.py --test-survey                 # each part refined on every survey photo that sees it
                                                            #   from near (slant < 0.5): offset and spread in mm
    python scripts/closeup.py --photo cam2_..._hover.jpg --part 3     # one photo, one part: overlay in data/closeup/

The parts come from locate_world.py's parts.json (default data/world/bench_1/parts.json); --part is its index there,
as --plan lists them. A photo needs its .json (tool pose).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from forgis_team.closeup import closeup_pose, refine
from forgis_team.config import DATA
from forgis_team.kit import KITS
from forgis_team.ortho import Ortho, load_photo


def draw(r, cls, kit, base_mm, out: Path):
    """The window's orthophoto, the outline points used, the fitted part's top (far) and foot (near) circles."""
    from forgis_team.closeup import heights

    view = r.view
    img = view.image.copy()
    for u, v in r.outline.astype(int):
        cv2.circle(img, (int(u), int(v)), 1, (255, 0, 255), -1)
    zb, zt = heights(cls, kit, base_mm)
    H = view.camera[2] - view.table_z
    foot = np.asarray(view.camera[:2])
    for z, col in ((zb, (0, 160, 255)), (zt, (0, 200, 0))):
        m = (H - view.z_map) / (H - z)
        c = foot + m * (np.array([r.x, r.y]) - foot)
        u, v = view.to_pixel(c[0], c[1])
        rad = m * r.d / 2 * view.ppm
        cv2.circle(img, (round(float(u)), round(float(v))), round(rad), col, 1, cv2.LINE_AA)
    u, v = view.to_pixel(r.x, r.y)
    cv2.drawMarker(img, (round(float(u)), round(float(v))), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    if r.hole is not None:
        for hu, hv in r.hole_outline.astype(int):
            cv2.circle(img, (int(hu), int(hv)), 1, (255, 255, 0), -1)
        u, v = view.to_pixel(r.hole[0], r.hole[1])
        cv2.drawMarker(img, (round(float(u)), round(float(v))), (255, 120, 0), cv2.MARKER_TILTED_CROSS, 12, 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parts", type=Path, default=DATA / "world" / "bench_1" / "parts.json")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--test-survey", action="store_true")
    ap.add_argument("--photo", type=Path)
    ap.add_argument("--part", type=int)
    ap.add_argument("--tcp-z", type=float, default=0.16)
    ap.add_argument("--max-tan", type=float, default=0.5)
    args = ap.parse_args()

    record = json.loads(args.parts.read_text())
    parts = record["parts"]
    ortho = Ortho.load()
    big = [i for i, p in enumerate(parts) if p["cls"] in ("carrier", "ring", "gear")]

    if args.plan:
        print(
            f"{'#':>3} {'part':8s} {'colour':7s} {'x':>8s} {'y':>7s}   TCP for the close look (x, y, z)   px/mm  clear"
        )
        for i in big:
            p = parts[i]
            kit = KITS.get(p["kit"]) if p["kit"] else None
            radius = (kit or KITS[140]).diameter(p["cls"]) / 2000
            look = closeup_pose(ortho, (p["x"], p["y"]), radius, tcp_z=args.tcp_z)
            x, y, z = look.pose[:3]
            print(
                f"{i:3d} {p['cls']:8s} {p['colour']:7s} {p['x']:8.4f} {p['y']:7.4f}   "
                f"({x:8.4f}, {y:7.4f}, {z:5.3f})          {look.px_per_mm:4.2f}  {look.clear}"
            )
        return

    if args.photo:
        p = parts[args.part]
        kit = KITS.get(p["kit"]) if p["kit"] else None
        image, pose, width = load_photo(args.photo)
        r = refine(image, pose, p["cls"], (p["x"], p["y"]), ortho, kit, p.get("base_mm", 0.0), gripper_width=width)
        if r is None:
            raise SystemExit("no outline found near the part")
        off = math.hypot(r.x - p["x"], r.y - p["y"]) * 1000
        print(
            f"{p['cls']} {p['colour']}: refined ({r.x:.4f}, {r.y:.4f}), survey ({p['x']:.4f}, {p['y']:.4f}): "
            f"{off:.1f} mm apart; diameter {r.d:.1f} mm, fit rms {r.rms:.2f} mm, {r.points} points, "
            f"{r.coverage:.0%} of the outline, slant {r.tan:.2f}"
        )
        if r.hole is not None:
            hx, hy, hd, hrms, hcov = r.hole
            print(
                f"  centre hole: ({hx:.4f}, {hy:.4f}), {math.hypot(hx - r.x, hy - r.y) * 1000:.1f} mm from the rim's "
                f"centre; diameter {hd:.1f} mm, fit rms {hrms:.2f} mm, {hcov:.0%} of it"
            )
        out = DATA / "closeup" / f"{args.photo.stem}_part{args.part}.jpg"
        draw(r, p["cls"], kit, p.get("base_mm", 0.0), out)
        print(out)
        return

    if args.test_survey:
        folders = {Path(f).parent for f in record["photos"]}
        photos = sorted(f for d in folders for f in Path(d).glob("cam2_*.jpg") if f.with_suffix(".json").exists())
        loaded = [(f, *load_photo(f)) for f in photos]
        print(f"{len(loaded)} photos; each part refined where the view's slant < {args.max_tan}")
        print(
            f"{'#':>3} {'part':8s} {'colour':7s} {'n':>3s}  {'offset mm':>9s}  {'spread mm':>9s}  {'d mm':>6s}  {'fit rms':>7s}"
        )
        for i in big:
            p = parts[i]
            kit = KITS.get(p["kit"]) if p["kit"] else None
            got = []
            for f, image, pose, width in loaded:
                cam = np.asarray(pose[:3])  # quick slant check with the TCP; refine reports the true one
                if math.hypot(p["x"] - cam[0], p["y"] - cam[1]) / max(cam[2] + 0.16, 0.1) > args.max_tan + 0.2:
                    continue
                r = refine(
                    image, pose, p["cls"], (p["x"], p["y"]), ortho, kit, p.get("base_mm", 0.0), gripper_width=width
                )
                if r is None or r.tan > args.max_tan or r.coverage < 0.6 or r.rms > 1.5:
                    continue
                got.append(r)
            if not got:
                print(f"{i:3d} {p['cls']:8s} {p['colour']:7s}   0")
                continue
            xs, ys = np.array([g.x for g in got]), np.array([g.y for g in got])
            mx, my = xs.mean(), ys.mean()
            spread = math.sqrt(np.mean((xs - mx) ** 2 + (ys - my) ** 2)) * 1000
            off = math.hypot(mx - p["x"], my - p["y"]) * 1000
            print(
                f"{i:3d} {p['cls']:8s} {p['colour']:7s} {len(got):3d}  {off:9.1f}  {spread:9.2f}  "
                f"{np.median([g.d for g in got]):6.1f}  {np.median([g.rms for g in got]):7.2f}"
            )
            holes = [(g, g.hole) for g in got if g.hole is not None]
            if holes:
                hx, hy = np.array([h[0] for _, h in holes]), np.array([h[1] for _, h in holes])
                hspread = math.sqrt(np.mean((hx - hx.mean()) ** 2 + (hy - hy.mean()) ** 2)) * 1000
                apart = [math.hypot(h[0] - g.x, h[1] - g.y) * 1000 for g, h in holes]
                print(
                    f"    centre hole {len(holes):3d}  {math.hypot(hx.mean() - p['x'], hy.mean() - p['y']) * 1000:9.1f}  "
                    f"{hspread:9.2f}  {np.median([h[2] for _, h in holes]):6.1f}  "
                    f"{np.median([h[3] for _, h in holes]):7.2f}   rim-hole {np.median(apart):.1f} mm"
                )
        return
    ap.print_help()


if __name__ == "__main__":
    main()
