"""Where a camera fixed in the cell (cam1) is in the robot's base frame, from the wrist camera's calibration.

python scripts/calibrate_camera.py capture --camera cam1 --square 0.030 --marker 0.022   # 1: its lens (see below)
python scripts/calibrate_camera.py solve --camera cam1 --square 0.030 --marker 0.022
python scripts/fixed_camera.py --camera cam1                                             # 2: where it is
python scripts/fixed_camera.py --camera cam1 --solve                                     # again, from the pairs saved

1, the lens: ~25 photos of the board from the fixed camera, the board moved by hand between photos: near and far,
in every part of the image, and TILTED differently each time (lean it on something: flat on the table every time
isn't enough). It must rest still for each photo. The arm stays where it is.

2, the place: the board flat on the table where BOTH cameras see it, the arm still. Each Enter takes one photo from
each camera at the same moment. The wrist camera (calibrated: calibration/cam2) says where the board is in the base
frame; the fixed camera sees the same board, so:

    base_T_cam1 = base_T_tcp . tcp_T_cam2 . cam2_T_board . inverse(cam1_T_board)

Take 4 or more pairs, the board at another place of the table and the arm elsewhere each time (--freedrive to guide it
by hand): the result is their mean, and their spread says how good it is. Moves nothing by itself.
Writes data/calib/<camera>/pairs/ and data/calib/<camera>/extrinsics.json (base_T_camera).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from calibrate_camera import corner_shift, make_detector, still
from hand_eye import transform

from forgis_team import DATA
from forgis_team.calibration import Calibration, find, pose_to_matrix


def board_pose(obj, img, K, D, fisheye: bool):
    """The board in the camera frame (4x4) and the reprojection error (px)."""
    points = img.reshape(-1, 1, 2)
    rays = cv2.fisheye.undistortPoints(points, K, D) if fisheye else cv2.undistortPoints(points, K, D)
    ok, rvec, tvec = cv2.solvePnP(obj, rays, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None
    if fisheye:
        proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
    else:
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return transform(cv2.Rodrigues(rvec)[0], tvec), err


def grab(cell, camera: str, detect):
    """The camera's present view with the board found: (jpeg, why not). Two frames in a row must agree (the cell's
    cameras can lag); a stale frame is asked again."""
    from cell_api import CellError

    previous, why = None, "no image"
    for _ in range(10):
        try:
            jpeg = cell.image(camera)
        except CellError as e:
            if "not fresh" not in str(e):
                return None, str(e)
            why, previous = "frames not fresh", None
            time.sleep(0.3)
            continue
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        found = None if gray is None else detect(gray)
        if found is None:
            why, previous = "board not found", None
        elif previous is not None and corner_shift(previous, found) <= 1.0:
            return jpeg, ""
        else:
            why, previous = "the image kept changing", found
        time.sleep(0.3)
    return None, why


def capture(args, folder: Path, detect) -> None:
    from forgis_team import CellConfig

    cell = CellConfig.load().connect()
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("*.json")))
    if args.freedrive:
        cell.freedrive(True)
        print("freedrive on: guide the arm by hand")
    try:
        while True:
            key = input(f"[{n} pairs] Enter = one photo from each camera (arm and board still), q = done: ")
            if key.strip().lower() == "q":
                break
            before = cell.state()
            if still(before) is False:
                print("  the arm is moving: not taken")
                continue
            shots = {}
            for camera in (args.wrist, args.camera):
                shots[camera], why = grab(cell, camera, detect)
                if shots[camera] is None:
                    print(f"  {camera}: {why}: not kept (both cameras must see the board)")
                    break
            else:
                after = cell.state()
                if still(after) is False or np.linalg.norm(np.subtract(before["tcp_pose"], after["tcp_pose"])) > 1e-3:
                    print("  the arm moved during the photos: not kept")
                    continue
                for camera, jpeg in shots.items():
                    (folder / f"{n:03d}_{camera}.jpg").write_bytes(jpeg)
                (folder / f"{n:03d}.json").write_text(json.dumps(after, indent=1))
                print(f"  kept pair {n:03d}")
                n += 1
    finally:
        if args.freedrive:
            cell.freedrive(False)
            print("freedrive off")


def corners(path: Path, detect, width: int):
    """The board's corners in the photo, at the intrinsics' image width (a binned photo: the same view)."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    found = None if gray is None else detect(gray)
    if found is None:
        return None
    scale = width / gray.shape[1]
    return found[0], (found[1] + 0.5) * scale - 0.5


def solve(args, folder: Path, detect) -> int:
    wrist = Calibration.load(args.wrist)
    lens = json.loads(find(f"{args.camera}/intrinsics.json").read_text())
    model = lens.get("best", "fisheye")
    K, D, width = np.array(lens[model]["K"]), np.array(lens[model]["dist"]), lens["image_size"][0]
    results, names = [], []
    for path in sorted(folder.glob("[0-9]*.json")):
        a = corners(folder / f"{path.stem}_{args.wrist}.jpg", detect, wrist.width)
        b = corners(folder / f"{path.stem}_{args.camera}.jpg", detect, width)
        if a is None or b is None:
            print(f"  {path.stem}: the board not found in both photos: left out")
            continue
        wrist_T_board, e1 = board_pose(*a, wrist.K, wrist.D, True)
        fixed_T_board, e2 = board_pose(*b, K, D, model == "fisheye")
        if wrist_T_board is None or fixed_T_board is None or max(e1, e2) > args.max_reprojection:
            print(f"  {path.stem}: a poor fit of the board ({e1 or 0:.1f} and {e2 or 0:.1f} px): left out")
            continue
        base_T_tcp = pose_to_matrix(json.loads(path.read_text())["tcp_pose"])
        results.append(base_T_tcp @ wrist.tcp_T_camera @ wrist_T_board @ np.linalg.inv(fixed_T_board))
        names.append(path.stem)
    if not results:
        print("no usable pair in", folder)
        return 1
    U, _, Vt = np.linalg.svd(np.mean([T[:3, :3] for T in results], axis=0))  # the mean rotation
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    t = np.mean([T[:3, 3] for T in results], axis=0)
    off = [1000 * np.linalg.norm(T[:3, 3] - t) for T in results]
    turn = [np.degrees(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1))) for T in results]
    print(f"{len(results)} pairs used")
    print(
        f"{args.camera} in the base frame: x {t[0]:.3f}  y {t[1]:.3f}  z {t[2]:.3f} m, looking along {R[:, 2].round(2).tolist()}"
    )
    if len(results) > 1:
        worst = names[int(np.argmax(off))]
        print(
            f"pair to pair: {np.sqrt(np.mean(np.square(off))):.1f} mm rms (worst {max(off):.1f} mm, pair {worst}), {np.sqrt(np.mean(np.square(turn))):.2f} deg rms"
        )
        print("good: a few mm and under ~0.5 deg. One pair far off: delete its three files and --solve again")
    else:
        print("one pair only: nothing to compare it with. Take 4 or more, the board moved in between")
    out = DATA / "calib" / args.camera / "extrinsics.json"
    result = {
        "camera": args.camera,
        "base_T_camera": transform(R, t).tolist(),
        "pairs": len(results),
        "position_rms_mm": float(np.sqrt(np.mean(np.square(off)))),
        "rotation_rms_deg": float(np.sqrt(np.mean(np.square(turn)))),
    }
    out.write_text(json.dumps(result, indent=1))
    print("saved", out)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam1", help="the fixed camera")
    p.add_argument("--wrist", default="cam2", help="the calibrated camera on the tool")
    p.add_argument("--board", choices=["charuco", "checker"], default="charuco")
    p.add_argument("--size", type=int, nargs=2, default=[5, 7])
    p.add_argument("--square", type=float, default=0.030)
    p.add_argument("--marker", type=float, default=0.022)
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--min-corners", type=int, default=8)
    p.add_argument("--freedrive", action="store_true", help="the arm guided by hand between the pairs")
    p.add_argument("--solve", action="store_true", help="only solve again from the pairs saved")
    p.add_argument(
        "--max-reprojection", type=float, default=2.0, help="a photo fitting worse than this (px) is left out"
    )
    args = p.parse_args(argv)
    folder = DATA / "calib" / args.camera / "pairs"
    detect = make_detector(args)
    if not args.solve:
        find(f"{args.camera}/intrinsics.json")  # before any photo: the lens first
        capture(args, folder, detect)
    return solve(args, folder, detect)


if __name__ == "__main__":
    sys.exit(main())
