"""Camera intrinsics (focal length, centre, distortion) from photos of a calibration board taken through the cell.

    python scripts/calibrate_camera.py --camera cam2               # take the photos, then calibrate
    python scripts/calibrate_camera.py --camera cam2 capture       # photos only
    python scripts/calibrate_camera.py --camera cam2 solve         # calibrate from the photos already taken

Photos: the board flat on the table, the arm moved by hand (freedrive, with --freedrive, or from the pendant) to
~20 different views: near and far, tilted 20-40 degrees each way, the board in the centre, the corners and the edges
of the image. Press Enter for each photo; one is kept only if the board is found. Someone stays at the emergency stop.

Board: the cell's ChArUco by default (5 x 7 squares, 13.2 mm, DICT_4X4_50, as in the Jetson repository's
calibration.yaml); MEASURE the printed square and pass --square. Or a plain checkerboard: --board checker --size 9 6
(inner corners) --square 0.025.

Writes data/calib/<camera>/: the photos (NNN.jpg), the robot state at each (NNN.json) and intrinsics.json. Prints
fx, fy, cx, cy (pixels), the distortion, the reprojection error and the lens's focal length in mm.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from forgis_team import DATA

PIXEL_MM = 0.00345  # the Lucid PHX032S-C's IMX265: 3.45 um pixels at full size (2048 wide)
SENSOR_WIDTH_PX = 2048  # a smaller image (binning, the cell's dataset mode: 1024 x 768) has bigger pixels


def make_detector(args):
    """A function image -> (object points Nx3 in metres, image points Nx2), or None if the board isn't found."""
    if args.board == "checker":
        cols, rows = args.size
        grid = np.zeros((cols * rows, 3), np.float64)
        grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square

        def detect(gray):
            found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
            return (grid, corners.reshape(-1, 2).astype(np.float64)) if found else None

        return detect

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
    board = cv2.aruco.CharucoBoard(tuple(args.size), args.square, args.marker, dictionary)
    detector = cv2.aruco.CharucoDetector(board)
    all_corners = np.asarray(board.getChessboardCorners(), np.float64)

    def detect(gray):
        corners, ids, _, _ = detector.detectBoard(gray)
        if ids is None or len(ids) < args.min_corners:
            return None
        return all_corners[ids.ravel()], corners.reshape(-1, 2).astype(np.float64)

    return detect


def capture(args, folder: Path, detect) -> None:
    from cell_api import CellError

    from forgis_team import CellConfig

    cell = CellConfig.load().connect()
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("*.jpg")))
    if args.freedrive:
        cell.freedrive(True)
        print("freedrive on: guide the arm by hand")
    try:
        while True:
            key = input(f"[{n} photos] Enter = photo, q = done: ").strip().lower()
            if key == "q":
                break
            try:
                jpeg = cell.image(args.camera)
            except CellError as e:  # e.g. a frame not fresh: just try again
                print("  no image:", e)
                continue
            gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            found = None if gray is None else detect(gray)
            if found is None:
                print("  board not found: not kept (closer, less tilted, or better light)")
                continue
            (folder / f"{n:03d}.jpg").write_bytes(jpeg)
            (folder / f"{n:03d}.json").write_text(json.dumps(cell.state(), indent=1))
            print(f"  kept {n:03d}.jpg: {len(found[1])} corners")
            n += 1
    finally:
        if args.freedrive:
            cell.freedrive(False)
            print("freedrive off")


def solve(args, folder: Path, detect) -> int:
    objs, imgs, names, size = [], [], [], None
    for path in sorted(folder.glob("*.jpg")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        found = detect(gray)
        if found is not None:
            objs.append(found[0])
            imgs.append(found[1])
            names.append(path.name)
    print(f"{len(names)} photos with the board in {folder}")
    if len(names) < 8:
        print("too few: take at least 15-20")
        return 1

    # pinhole + polynomial distortion (OpenCV's usual model)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [o.astype(np.float32) for o in objs], [i.astype(np.float32) for i in imgs], size, None, None
    )
    per_image = []
    for o, i, r, t, name in zip(objs, imgs, rvecs, tvecs, names):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per_image.append((float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i) ** 2, axis=1)))), name))
    result = {"camera": args.camera, "image_size": list(size), "photos": names, "pinhole": describe(rms, K, size)}
    result["pinhole"]["dist"] = dist.ravel().tolist()

    # fisheye (equidistant): better for wide-angle lenses with strong barrel distortion
    try:
        rms_f, K_f, D_f, _, _ = cv2.fisheye.calibrate(
            [o.reshape(-1, 1, 3) for o in objs],
            [i.reshape(-1, 1, 2) for i in imgs],
            size,
            None,
            None,
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-9),
        )
        result["fisheye"] = describe(rms_f, K_f, size)
        result["fisheye"]["dist"] = D_f.ravel().tolist()
    except cv2.error as e:
        print("fisheye model failed (often a photo with the board badly seen):", str(e).splitlines()[-1])

    for model in ("pinhole", "fisheye"):
        if model in result:
            r = result[model]
            print(
                f"{model:8s} rms {r['rms_px']:.3f} px  fx {r['fx']:.1f}  fy {r['fy']:.1f}  cx {r['cx']:.1f}  "
                f"cy {r['cy']:.1f}  (~{r['focal_mm']:.2f} mm lens, {r['hfov_deg']:.1f} x {r['vfov_deg']:.1f} deg)"
            )
    worst = sorted(per_image, reverse=True)[:3]
    print("worst photos (pinhole):", ", ".join(f"{name} {err:.2f} px" for err, name in worst))
    best = min((m for m in ("pinhole", "fisheye") if m in result), key=lambda m: result[m]["rms_px"])
    result["best"] = best
    print(f"use: {best} (lower error). Under ~0.5 px is good; above 1 px, drop the worst photos and solve again")
    (folder / "intrinsics.json").write_text(json.dumps(result, indent=1))
    print("saved", folder / "intrinsics.json")
    return 0


def describe(rms, K, size) -> dict:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = size
    return {
        "rms_px": float(rms),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "K": K.tolist(),  # valid at image_size only: at another size, scale fx, fy, cx, cy with it
        "focal_mm": float(fx * PIXEL_MM * SENSOR_WIDTH_PX / w),
        # pinhole field of view from fx, fy (a fisheye lens sees more at the edges)
        "hfov_deg": math.degrees(2 * math.atan(w / (2 * fx))),
        "vfov_deg": math.degrees(2 * math.atan(h / (2 * fy))),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", choices=["capture", "solve"], help="default: both")
    p.add_argument("--camera", default="cam2")
    p.add_argument("--board", choices=["charuco", "checker"], default="charuco")
    p.add_argument("--size", type=int, nargs=2, default=[5, 7], help="charuco: squares; checker: inner corners")
    p.add_argument("--square", type=float, default=0.0132, help="square side in metres, as measured on the print")
    p.add_argument("--marker", type=float, default=0.0099, help="charuco: marker side in metres")
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--min-corners", type=int, default=10, help="charuco: fewer corners than this, photo not kept")
    p.add_argument("--freedrive", action="store_true", help="put the arm in freedrive while taking the photos")
    p.add_argument("--out", type=Path, help="default: data/calib/<camera>")
    args = p.parse_args(argv)
    folder = args.out or DATA / "calib" / args.camera
    detect = make_detector(args)
    if args.step in (None, "capture"):
        capture(args, folder, detect)
    if args.step in (None, "solve"):
        return solve(args, folder, detect)
    return 0


if __name__ == "__main__":
    sys.exit(main())
