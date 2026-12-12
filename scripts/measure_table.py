"""The table's top in the robot's base frame, from wrist-camera photos with their robot state (survey_images.py).

    python scripts/measure_table.py data/captures/bench_1

Every pixel of every photo (not the gripper's) is taken to the table's plane (calibration/tool/fingertip.json,
touched) with the photo's tool pose, and votes on the 1 cm cell it lands in: white (the table) or not (the floor, the
room, a part). The table is the cells mostly seen white, holes (the parts) filled; a rectangle is fitted to them.
Writes calibration/table.json (corners, centre, size, turn, the plane) and data/table_check.jpg: the votes and the
rectangle drawn back into a photo. The orthophotos' window (forgis_team.ortho, synth_ortho.py) is this table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from forgis_team.calibration import Calibration, pose_to_matrix
from forgis_team.config import DATA, ROOT

CELL = 0.01  # m
X_RANGE, Y_RANGE = (-1.2, 1.2), (-0.4, 2.0)  # the grid, base frame (m)


def table_plane() -> tuple[np.ndarray, float]:
    f = json.loads((ROOT / "calibration" / "tool" / "fingertip.json").read_text())
    return np.array(f["plane_n"]), float(f["plane_d"])


def pixel_rays(cal, w, h, step):
    """Unit-z rays in the camera frame for a grid of pixels (every `step` px of a w x h image)."""
    vs, us = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    scale = cal.width / w
    p = ((np.stack([us, vs], -1).reshape(-1, 1, 2) + 0.5) * scale - 0.5).astype(np.float64)
    xy = cv2.fisheye.undistortPoints(p, cal.K, cal.D).reshape(-1, 2)
    return us.ravel(), vs.ravel(), np.c_[xy, np.ones(len(xy))]


def base_to_pixel(cal, pts, tcp, width):
    cam_T_base = np.linalg.inv(pose_to_matrix(tcp) @ cal.tcp_T_camera)
    P = (cam_T_base[:3, :3] @ np.asarray(pts, float).T + cam_T_base[:3, 3:4]).T
    img, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal.K, cal.D)
    return img.reshape(-1, 2) * width / cal.width, P[:, 2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--camera", default="cam2")
    ap.add_argument("--white", type=int, default=235, help="grey level of the table (it is often saturated)")
    ap.add_argument("--share", type=float, default=0.6, help="a cell is table if seen white this often")
    args = ap.parse_args()

    cal = Calibration.load(args.camera)
    n, d = table_plane()
    grip_path = ROOT / "calibration" / args.camera / "gripper_closed.png"
    grip = cv2.imread(str(grip_path), cv2.IMREAD_UNCHANGED)[..., 3] if grip_path.exists() else None
    nx, ny = round((X_RANGE[1] - X_RANGE[0]) / CELL), round((Y_RANGE[1] - Y_RANGE[0]) / CELL)
    seen = np.zeros((ny, nx), np.int32)
    white_votes = np.zeros((ny, nx), np.int32)
    rays = None
    photos = []
    for f in sorted(p for folder in args.folders for p in folder.glob(f"{args.camera}_*.jpg")):
        meta_path = f.with_suffix(".json")
        if not meta_path.exists():
            continue
        tcp = json.loads(meta_path.read_text())["state_after"]["tcp_pose"]
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        if rays is None:
            us, vs, rays = pixel_rays(cal, w, h, 4)
            free = np.ones(len(us), bool) if grip is None else cv2.resize(grip, (w, h))[vs, us] < 32
        T = pose_to_matrix(tcp) @ cal.tcp_T_camera
        r = rays @ T[:3, :3].T
        o = T[:3, 3]
        t = (d - n @ o) / (r @ n)
        ok = free & (t > 0) & (r[:, 2] / np.linalg.norm(r, axis=1) < -0.25)  # not grazing: the far floor
        p = o + t[:, None] * r
        ix = np.floor((p[:, 0] - X_RANGE[0]) / CELL).astype(int)
        iy = np.floor((p[:, 1] - Y_RANGE[0]) / CELL).astype(int)
        ok &= (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        is_white = img[vs, us] >= args.white
        np.add.at(seen, (iy[ok], ix[ok]), 1)
        np.add.at(white_votes, (iy[ok], ix[ok]), is_white[ok].astype(np.int32))
        photos.append((f, tcp))
    share = np.where(seen > 0, white_votes / np.maximum(seen, 1), 0)
    table = ((share >= args.share) & (seen >= 3)).astype(np.uint8)
    table = cv2.morphologyEx(table, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    k, labels, stats, _ = cv2.connectedComponentsWithStats(table)
    if k < 2:
        raise SystemExit("no table found")
    table = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    holes = table.copy()
    cv2.floodFill(holes, None, (0, 0), 1)
    table |= 1 - holes  # the parts lying on it
    ys, xs = np.nonzero(table)
    pts = np.c_[X_RANGE[0] + (xs + 0.5) * CELL, Y_RANGE[0] + (ys + 0.5) * CELL].astype(np.float32)
    (cx, cy), (sw, sh), angle = cv2.minAreaRect(pts)
    corners = cv2.boxPoints(((cx, cy), (sw, sh), angle)).astype(float)
    fill = len(pts) * CELL * CELL / (sw * sh)
    z = (d - n[0] * corners[:, 0] - n[1] * corners[:, 1]) / n[2]
    corners3 = np.c_[corners, z]
    print(
        f"{len(photos)} photos; table cells {len(pts)} ({len(pts) * CELL * CELL:.2f} m2); rectangle {sw:.3f} x "
        f"{sh:.3f} m, centre ({cx:+.3f}, {cy:.3f}), turned {angle:.1f} deg, {100 * fill:.0f} % of it seen as table"
    )
    print("corners (base frame, m):", corners3.round(3).tolist())
    out = ROOT / "calibration" / "table.json"
    out.write_text(
        json.dumps(
            {
                "corners": corners3.round(4).tolist(),
                "centre": [round(float(cx), 4), round(float(cy), 4)],
                "size": [round(float(sw), 4), round(float(sh), 4)],
                "angle_deg": round(float(angle), 2),
                "plane_n": n.tolist(),
                "plane_d": d,
                "photos": len(photos),
                "seen_share": round(float(fill), 3),
                "note": "a side never seen (behind the gripper, near the robot) is where the seen table ends",
            },
            indent=1,
        )
    )
    print("wrote", out)

    f, tcp = photos[len(photos) // 2]
    img = cv2.imread(str(f))
    h, w = img.shape[:2]
    for i in range(4):  # the sides as many points: the lens bends them
        a, b = corners3[i], corners3[(i + 1) % 4]
        px, depth = base_to_pixel(cal, a + np.linspace(0, 1, 300)[:, None] * (b - a), tcp, w)
        px = px[depth > 0.05]
        cv2.polylines(img, [px.astype(np.int32)], False, (255, 0, 255), 5, cv2.LINE_AA)
    votes = cv2.cvtColor((255 * share).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    votes[seen == 0] = (60, 0, 0)
    cv2.polylines(votes, [((corners - [X_RANGE[0], Y_RANGE[0]]) / CELL).astype(np.int32)], True, (255, 0, 255), 2)
    votes = cv2.resize(votes[::-1], (h // 2, h // 2), interpolation=cv2.INTER_NEAREST)  # y up
    DATA.mkdir(exist_ok=True)
    cv2.imwrite(str(DATA / "table_check.jpg"), np.hstack([img[::2, ::2], votes]))
    print("check:", DATA / "table_check.jpg", "on", f.name)


if __name__ == "__main__":
    main()
