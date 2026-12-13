"""How late cam2's frames are, from a run of scripts/motion_lag_test.py: where the parts appear in the frames taken
while the arm moved, against where the frames taken at rest put them.

    python scripts/motion_lag.py data/captures/motion_20261213_092431

Each frame's pose is the robot's at the frame's stamp (the cell's clock, interpolated between the recorded states).
A frame at rest: the arm still from 1.5 s before its stamp to 0.3 s after; their parts, merged, are the reference.
A frame in motion: placed with the pose at stamp - lag, for lags from -0.5 to 2 s; the lag at which its parts land
on the reference's is the frame's. The camera only translates along a move_l (same turn, same height), so a lag
shifts all the parts by the arm's travel in that time.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from forgis_team import ROOT
from forgis_team.world import Locator

REACH = {"carrier": 0.008, "ring": 0.008, "gear": 0.006, "peg": 0.005}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / "gears_ortho_v5.pt")
    args = ap.parse_args()
    meta = json.loads((args.folder / "frames.json").read_text())
    st = json.loads((args.folder / "states.json").read_text())["states"]
    st = sorted((s for s in st if s["stamp"] and s["tcp_pose"]), key=lambda s: s["stamp"])
    ts = np.array([s["stamp"] for s in st])
    poses = np.array([s["tcp_pose"] for s in st])

    def pose_at(t):
        p = np.array([np.interp(t, ts, poses[:, i]) for i in range(7)])
        p[3:] /= np.linalg.norm(p[3:])
        return p

    def speed(t0, t1):  # the most the TCP moved between t0 and t1, m/s over the span
        sel = (ts >= t0) & (ts <= t1)
        if sel.sum() < 2:
            return math.nan
        xyz = poses[sel, :3]
        return float(np.linalg.norm(xyz - xyz[0], axis=1).max() / max(t1 - t0, 1e-3))

    loc = Locator(args.weights)
    width = meta.get("gripper_width")
    still, moving = [], []
    for f in meta["frames"]:
        t = f["stamp"]
        img = cv2.imread(str(args.folder / "frames" / f["file"]))
        v = (pose_at(t + 0.05) - pose_at(t - 0.05))[:3] / 0.1
        if speed(t - 1.5, t + 0.3) < 0.0005:
            still.append((f, img, pose_at(t)))
        elif np.linalg.norm(v) > 0.01:
            moving.append((f, img, t, v))
    print(f"{len(meta['frames'])} frames: {len(still)} at rest, {len(moving)} moving (> 1 cm/s), the rest in between")
    gaps = np.diff([f["stamp"] for f in meta["frames"]])
    lat = [f["laptop"][1] - f["laptop"][0] for f in meta["frames"]]
    print(f"frame stamps {np.median(gaps):.2f} s apart (median), a frame's call {np.median(lat):.2f} s (median)")

    views = [loc.look(img, p.tolist(), width) for f, img, p in still]
    ref, _ = loc.merge(views)
    ref = [p for p in ref if sum(s.whole for s in p.seen) >= 2]
    print(f"reference: {len(ref)} parts seen whole in >= 2 frames at rest")

    lags = np.arange(-0.5, 2.0001, 0.005)
    rows = []
    for f, img, t, v in moving:
        p0 = pose_at(t)
        view, seen = loc.look(img, p0.tolist(), width)
        seen = [s for s in seen if s.whole and not math.isnan(s.x)]
        if not seen:
            continue
        xy = np.array([[s.x, s.y] for s in seen])
        shift = np.array([pose_at(t - lag)[:2] - p0[:2] for lag in lags])  # lag -> where the camera really was
        best = None
        for k, d in enumerate(shift):
            q = xy + d
            errs = []
            for s, (x, y) in zip(seen, q):
                e = min((math.hypot(r.x - x, r.y - y) for r in ref if r.cls == s.cls), default=1.0)
                if e < REACH[s.cls]:
                    errs.append(e)
            score = (len(errs), -float(np.mean(errs)) if errs else 0.0)
            if best is None or score > best[0]:
                best = (score, lags[k], errs)
        (n, neg), lag, errs = best
        e0 = []
        for s, (x, y) in zip(seen, xy):  # with the pose at the stamp, no lag
            e0.append(min((math.hypot(r.x - x, r.y - y) for r in ref if r.cls == s.cls), default=1.0))
        rows.append((t, np.linalg.norm(v), v, lag, n, len(seen), -neg * 1000, float(np.median(e0)) * 1000))
    print(f"\n{'frame':>5s} {'speed cm/s':>10s} {'direction':>10s} {'lag s':>6s} {'parts':>6s} {'err mm':>6s}"
          f" {'no lag: median mm':>18s}")
    t0 = meta["frames"][0]["stamp"]
    for t, sp, v, lag, n, m, e, e0 in rows:
        d = "x+" if abs(v[0]) > abs(v[1]) and v[0] > 0 else "x-" if abs(v[0]) > abs(v[1]) else "y+" if v[1] > 0 else "y-"
        print(f"{t - t0:5.1f} {sp * 100:10.1f} {d:>10s} {lag:6.3f} {n:3d}/{m:<2d} {e:6.2f} {e0:18.1f}")
    good = [r for r in rows if r[4] >= 3]
    if good:
        lag = np.array([r[3] for r in good])
        print(f"\nlag over {len(good)} frames with >= 3 parts matched: median {np.median(lag):.3f} s, "
              f"spread (MAD) {np.median(np.abs(lag - np.median(lag))):.3f} s, range {lag.min():.3f} .. {lag.max():.3f}")


if __name__ == "__main__":
    main()
