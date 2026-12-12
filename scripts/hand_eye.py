"""Hand-eye calibration: where the wrist camera is relative to the tool (TCP), from the calibration photos.

    python scripts/hand_eye.py --camera cam2

Moves nothing: it uses what calibrate_camera.py saved in data/calib/<camera>/ (each photo NNN.jpg, the robot state at
that moment NNN.json, and intrinsics.json). Run calibrate_camera.py first, with the board lying still on the table for
the whole session and the same --size here as there. The translation is only as right as --square: MEASURE the
printed square and marker (the cell's small board: 13.2 and 9.9 mm, the default; its big one: --square 0.030 --marker
0.022). If the board was moved between sessions, use the last one only: --first N (the first photo's number).

For each photo: the board's pose in the camera (from the corners and the fisheye intrinsics) and the tool's pose in
the base (tcp_pose). The camera's pose in the tool frame is the one that puts the board at the same place in the base
frame from every photo. Photos taken with the arm moving are left out, then the photos that disagree most.

Writes data/calib/<camera>/hand_eye.json: tcp_T_camera (4 x 4, metres), the same as xyz + quaternion [x, y, z, w],
base_T_board, and how well the photos agree (the board's position in the base frame: spread in mm).
A point seen by the camera, in the base frame:  p_base = base_T_tcp @ tcp_T_camera @ p_camera.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from calibrate_camera import make_detector, matrix_to_quat, quat_to_matrix, still

from forgis_team import DATA

METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def transform(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def board_in_camera(obj, img, K, D):
    """The board's pose in the camera frame from its corners (fisheye model), and the reprojection error (px)."""
    rays = cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2), K, D)  # normalised, distortion removed
    ok, rvec, tvec = cv2.solvePnP(obj, rays, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None
    proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return transform(cv2.Rodrigues(rvec)[0], tvec), err


def solve(base_T_tcp: list, cam_T_board: list):
    """The best tcp_T_camera over OpenCV's methods: the one where the board moves least in the base frame."""
    best = None
    for name, method in METHODS.items():
        try:
            R, t = cv2.calibrateHandEye(
                [T[:3, :3] for T in base_T_tcp],
                [T[:3, 3] for T in base_T_tcp],
                [T[:3, :3] for T in cam_T_board],
                [T[:3, 3] for T in cam_T_board],
                method=method,
            )
        except cv2.error:
            continue
        if not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
            continue
        tcp_T_cam = transform(R, t)
        errors = spread(base_T_tcp, cam_T_board, tcp_T_cam)[0]
        score = float(np.sqrt(np.mean(errors**2)))
        if best is None or score < best[0]:
            best = (score, name, tcp_T_cam)
    return best


def refine(base_T_tcp, cam_T_board, tcp_T_cam, extent: float) -> np.ndarray:
    """tcp_T_camera adjusted (damped Gauss-Newton, numeric Jacobian) so that the board's four corners land at the
    same places in the base frame from every photo."""
    corners = np.array([[0, 0, 0, 1], [extent, 0, 0, 1], [0, extent, 0, 1], [extent, extent, 0, 1]], float).T

    def residuals(x):
        X = transform(cv2.Rodrigues(x[:3])[0], x[3:])
        points = np.array([(b @ X @ c @ corners)[:3].T for b, c in zip(base_T_tcp, cam_T_board)])
        return (points - points.mean(axis=0)).ravel()

    x = np.concatenate([cv2.Rodrigues(tcp_T_cam[:3, :3])[0].ravel(), tcp_T_cam[:3, 3]])
    cost, damping = np.sum(residuals(x) ** 2), 1e-3
    for _ in range(100):
        r = residuals(x)
        J = np.column_stack([(residuals(x + 1e-6 * e) - r) / 1e-6 for e in np.eye(6)])
        step = np.linalg.solve(J.T @ J + damping * np.eye(6), -J.T @ r)
        new_cost = np.sum(residuals(x + step) ** 2)
        if new_cost < cost:
            x, damping = x + step, damping / 3
            if cost - new_cost < 1e-14:
                break
            cost = new_cost
        else:
            damping *= 10
    return transform(cv2.Rodrigues(x[:3])[0], x[3:])


def spread(base_T_tcp, cam_T_board, tcp_T_cam):
    """Each photo's board position in the base frame: its distance to their mean (m), its rotation off the mean
    (deg), and the mean pose."""
    boards = [b @ tcp_T_cam @ c for b, c in zip(base_T_tcp, cam_T_board)]
    centre = np.mean([T[:3, 3] for T in boards], axis=0)
    U, _, Vt = np.linalg.svd(np.mean([T[:3, :3] for T in boards], axis=0))  # the closest rotation to the mean
    R_mean = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    errors = np.array([np.linalg.norm(T[:3, 3] - centre) for T in boards])
    angles = np.array(
        [math.degrees(math.acos(np.clip((np.trace(R_mean.T @ T[:3, :3]) - 1) / 2, -1, 1))) for T in boards]
    )
    return errors, angles, transform(R_mean, centre)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam2")
    p.add_argument("--board", choices=["charuco", "checker"], default="charuco")
    p.add_argument("--size", type=int, nargs=2, default=[5, 7], help="charuco: squares; checker: inner corners")
    p.add_argument("--square", type=float, default=0.0132, help="square side in metres, as measured on the print")
    p.add_argument("--marker", type=float, default=0.0099, help="charuco: marker side in metres")
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--min-corners", type=int, default=10)
    p.add_argument("--first", type=int, default=0, help="use the photos from this number on (the board moved since)")
    p.add_argument("--max-reprojection", type=float, default=2.0, help="a photo worse than this (px) is left out")
    p.add_argument("--max-mismatch", type=float, default=1.5, help="tool turn against camera turn (deg), see above")
    p.add_argument("--out", type=Path, help="default: data/calib/<camera>")
    args = p.parse_args(argv)
    folder = args.out or DATA / "calib" / args.camera
    if not (folder / "intrinsics.json").exists():
        print(f"no {folder / 'intrinsics.json'}: run calibrate_camera.py first")
        return 1
    intrinsics = json.loads((folder / "intrinsics.json").read_text())
    if "fisheye" not in intrinsics:
        print("intrinsics.json has no fisheye model: run calibrate_camera.py solve again")
        return 1
    K, D = np.array(intrinsics["fisheye"]["K"]), np.array(intrinsics["fisheye"]["dist"])
    width = intrinsics["image_size"][0]
    detect = make_detector(args)

    names, base_T_tcp, cam_T_board = [], [], []
    left_out = {"no robot state": 0, "arm moving": 0, "board not found": 0, "bad fit": 0}
    for path in sorted(folder.glob("[0-9]*.jpg")):
        if int(path.stem) < args.first:
            continue
        state_file = path.with_suffix(".json")
        if not state_file.exists():
            left_out["no robot state"] += 1
            continue
        state = json.loads(state_file.read_text())
        if "tcp_pose" not in state:
            left_out["no robot state"] += 1
            continue
        if still(state) is False:
            left_out["arm moving"] += 1
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        found = detect(gray)
        if found is None:
            left_out["board not found"] += 1
            continue
        scale = width / gray.shape[1]  # a binned photo: its corners at the intrinsics' size
        T, err = board_in_camera(found[0], (found[1] + 0.5) * scale - 0.5, K, D)
        if T is None or err > args.max_reprojection:
            left_out["bad fit"] += 1
            continue
        pose = np.asarray(state["tcp_pose"], float)
        names.append(path.name)
        base_T_tcp.append(transform(quat_to_matrix(pose[3:7]), pose[:3]))
        cam_T_board.append(T)
    skipped = ", ".join(f"{n} {why}" for why, n in left_out.items() if n)
    print(f"{len(names)} photos used" + (f" ({skipped}: left out)" if skipped else ""))
    if len(names) < 10:
        print("too few: at least 10 photos from different orientations, the arm still")
        return 1

    # a photo whose camera turned by another angle than the tool did, against most other photos: the image wasn't the
    # arm's view at that pose (a lagging camera frame), whatever the camera's place on the tool
    def turn(R):
        return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

    n = len(names)
    mismatch = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            tool = turn(base_T_tcp[i][:3, :3].T @ base_T_tcp[j][:3, :3])
            camera = turn(cam_T_board[i][:3, :3] @ cam_T_board[j][:3, :3].T)
            mismatch[i, j] = mismatch[j, i] = abs(tool - camera)
    agree = np.nanmedian(mismatch, axis=1) <= args.max_mismatch
    if 10 <= agree.sum() < n:
        print(f"{n - agree.sum()} photos don't match their robot pose (a lagging camera frame), left out:", end=" ")
        print(", ".join(name for name, k in zip(names, agree) if not k))
        names = [x for x, k in zip(names, agree) if k]
        base_T_tcp = [x for x, k in zip(base_T_tcp, agree) if k]
        cam_T_board = [x for x, k in zip(cam_T_board, agree) if k]
    tilts = [turn(base_T_tcp[0][:3, :3].T @ T[:3, :3]) for T in base_T_tcp]
    if max(tilts) < 15:
        print(f"the tool turned by {max(tilts):.0f} deg at most between these photos: too little (30 or more)")
        return 1

    # twice: these photos, then without those whose board lands far from the others'
    _, method, tcp_T_cam = solve(base_T_tcp, cam_T_board)
    errors = spread(base_T_tcp, cam_T_board, tcp_T_cam)[0]
    keep = errors <= max(3 * np.median(errors), 0.002)
    if 10 <= keep.sum() < len(names):
        print(f"{len(names) - keep.sum()} photos disagree with the others, left out:", end=" ")
        print(", ".join(n for n, k in zip(names, keep) if not k))
        names = [n for n, k in zip(names, keep) if k]
        base_T_tcp = [T for T, k in zip(base_T_tcp, keep) if k]
        cam_T_board = [T for T, k in zip(cam_T_board, keep) if k]
        _, method, tcp_T_cam = solve(base_T_tcp, cam_T_board)
    tcp_T_cam = refine(base_T_tcp, cam_T_board, tcp_T_cam, extent=5 * args.square)
    errors, angles, base_T_board = spread(base_T_tcp, cam_T_board, tcp_T_cam)

    xyz, quat = tcp_T_cam[:3, 3], matrix_to_quat(tcp_T_cam[:3, :3])
    view = tcp_T_cam[:3, 2]  # the camera's viewing direction in the tool frame
    print(f"camera in the tool frame (method {method}, then refined):")
    print(f"  position  x {1000 * xyz[0]:+.1f}  y {1000 * xyz[1]:+.1f}  z {1000 * xyz[2]:+.1f} mm")
    print(f"  quaternion [x, y, z, w] {[round(float(v), 4) for v in quat]}")
    print(f"  it looks {math.degrees(math.acos(np.clip(view[2], -1, 1))):.1f} deg off the tool axis")
    print(
        f"the board in the base frame, photo to photo: {1000 * np.sqrt(np.mean(errors**2)):.1f} mm rms "
        f"(worst {1000 * errors.max():.1f} mm), {np.sqrt(np.mean(angles**2)):.2f} deg rms"
    )
    board = base_T_board[:3, 3]
    print(f"the board's origin in the base frame: x {board[0]:.3f}  y {board[1]:.3f}  z {board[2]:.3f} m")
    print("good: under ~2 mm and ~0.5 deg. Worse: more photos with bigger tilts, the board not moved, --square right")
    result = {
        "camera": args.camera,
        "tcp_T_camera": tcp_T_cam.tolist(),
        "xyz": xyz.tolist(),
        "quat_xyzw": quat.tolist(),
        "base_T_board": base_T_board.tolist(),
        "method": method,
        "photos": names,
        "position_rms_mm": float(1000 * np.sqrt(np.mean(errors**2))),
        "position_worst_mm": float(1000 * errors.max()),
        "rotation_rms_deg": float(np.sqrt(np.mean(angles**2))),
        "square_m": args.square,
    }
    (folder / "hand_eye.json").write_text(json.dumps(result, indent=1))
    print("saved", folder / "hand_eye.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
