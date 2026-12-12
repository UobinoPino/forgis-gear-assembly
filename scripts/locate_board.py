"""Where the calibration board lies now, in the robot's base frame, from a few wrist-camera photos and the calibration
already done (calibration/cam2: the lens and the camera on the tool). For a board moved since hand_eye.py: no new
hand-eye calibration, since the camera hasn't moved on the tool.

python scripts/calibrate_camera.py capture --camera cam2 --square 0.0279 --marker 0.0205   # 3-10 photos, Enter each
python scripts/locate_board.py --square 0.0279 --marker 0.0205

Each photo gives the board's pose: base_T_board = base_T_tcp . tcp_T_camera . camera_T_board. The board doesn't move,
so they should all agree: their spread is a check of the whole camera calibration (a wrong --square shows too, as a
spread growing with the distance). The mean is saved in data/calib/<camera>/board.json, which calibrate_fingertip.py
and check_calibration.py then use instead of hand_eye.json's board. Moves nothing.
"""

import argparse
import json
import math
import sys

import cv2
import numpy as np
from calibrate_camera import make_detector, still
from hand_eye import board_in_camera, spread

from forgis_team import DATA
from forgis_team.calibration import Calibration, pose_to_matrix


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam2")
    p.add_argument("--board", choices=["charuco", "checker"], default="charuco")
    p.add_argument("--size", type=int, nargs=2, default=[5, 7])
    p.add_argument("--square", type=float, required=True, help="square side in metres, as measured on the print")
    p.add_argument("--marker", type=float, required=True, help="marker side in metres")
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--min-corners", type=int, default=6)
    p.add_argument("--first", type=int, default=0, help="use the photos from this number on")
    p.add_argument("--last", type=int, default=10**6, help="and up to this number")
    p.add_argument(
        "--max-reprojection", type=float, default=2.0, help="a photo fitting worse than this (px) is left out"
    )
    args = p.parse_args(argv)
    cal = Calibration.load(args.camera)
    detect = make_detector(args)
    folder = DATA / "calib" / args.camera
    tcps, cams, names = [], [], []
    for path in sorted(folder.glob("[0-9]*.jpg")):
        if not args.first <= int(path.stem) <= args.last:
            continue
        info = path.with_suffix(".json")
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        found = None if gray is None or not info.exists() else detect(gray)
        if found is None:
            continue
        state = json.loads(info.read_text())
        if still(state) is False:
            print(f"  {path.name}: the arm was moving: left out")
            continue
        obj, img = found
        scale = cal.width / gray.shape[1]  # a binned photo: its corners at the lens calibration's size
        T, err = board_in_camera(obj, (img + 0.5) * scale - 0.5, cal.K, cal.D)
        if T is None or err > args.max_reprojection:
            print(f"  {path.name}: a poor fit of the board ({err or 0:.1f} px): left out")
            continue
        tcps.append(pose_to_matrix(state["tcp_pose"]))
        cams.append(T)
        names.append(path.name)
    if len(names) < 2:
        print(f"{len(names)} usable photos in {folder}: at least 2 needed (3-10 is better)")
        return 1
    errors, angles, board = spread(tcps, cams, cal.tcp_T_camera)
    keep = errors <= max(3 * float(np.median(errors)), 0.002)
    for name, e in zip(names, errors):
        if e > max(3 * float(np.median(errors)), 0.002):
            print(f"  {name}: {1000 * e:.1f} mm off the others: left out (the camera lagging?)")
    if keep.sum() >= 2 and not keep.all():
        errors, angles, board = spread(
            [t for t, k in zip(tcps, keep) if k], [c for c, k in zip(cams, keep) if k], cal.tcp_T_camera
        )
    n = board[:3, 2] if board[2, 2] > 0 else -board[:3, 2]
    heights = [float(n @ (b @ cal.tcp_T_camera @ c)[:3, 3]) for b, c, k in zip(tcps, cams, keep) if k]
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    print(f"{len(heights)} photos used")
    print(f"the board's origin in the base frame: x {board[0, 3]:.4f}  y {board[1, 3]:.4f}  z {board[2, 3]:.4f} m")
    print(f"its plane {tilt:.2f} deg off level")
    print(
        f"photo to photo: {1000 * float(np.sqrt(np.mean(errors**2))):.1f} mm rms (worst {1000 * float(errors.max()):.1f}), "
        f"{float(np.sqrt(np.mean(angles**2))):.2f} deg rms; its height {1000 * float(np.std(heights)):.2f} mm rms"
    )
    print("good: under ~2 mm and ~0.5 deg (the height is what the fingertip calibration needs)")
    result = {
        "camera": args.camera,
        "base_T_board": board.tolist(),
        "square_m": args.square,
        "photos": len(heights),
        "position_rms_mm": 1000 * float(np.sqrt(np.mean(errors**2))),
        "rotation_rms_deg": float(np.sqrt(np.mean(angles**2))),
        "height_rms_mm": 1000 * float(np.std(heights)),
    }
    (folder / "board.json").write_text(json.dumps(result, indent=1))
    print("saved", folder / "board.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
