"""Camera intrinsics (focal length, centre, distortion) from photos of a calibration board taken through the cell.

    python scripts/calibrate_camera.py --camera cam2               # take the photos, then calibrate
    python scripts/calibrate_camera.py --camera cam2 capture       # photos only
    python scripts/calibrate_camera.py --camera cam2 solve         # calibrate from the photos already taken
    python scripts/calibrate_camera.py --camera cam2 --auto        # the arm moves by itself, then calibrate
    python scripts/calibrate_camera.py --camera cam2 --auto --dry-run   # only print the poses it would visit

--auto: you place the arm by hand (freedrive) above the board, the tool pointing down, the board centred in the image;
the script then takes ~40 photos from poses around it (aimed beside the board so it lands near the image's edges and corners,
tilted, rolled, nearer and farther), each by a straight line from the start and back at 5 cm/s, the TCP never below
--min-z nor farther than --max-travel from the start, and takes a photo at each. Ctrl-C stops the arm.

Photos: the board flat on the table, the arm moved by hand (freedrive, with --freedrive, or from the pendant) to
~20 different views: near and far, tilted 20-40 degrees each way, the board in the centre, the corners and the edges
of the image. Press Enter for each photo; one is kept only if the board is found. Someone stays at the emergency stop.

Board: the cell's ChArUco by default (5 x 7 squares, 13.2 mm, DICT_4X4_50, as in the Jetson repository's
calibration.yaml); MEASURE the printed square and pass --square. Or a plain checkerboard: --board checker --size 9 6
(inner corners) --square 0.025.

A photo is taken only with the arm still (state()'s moving and velocity), and kept only if the tool didn't move
during it (tcp_pose before and after, within 1 mm): each photo and its robot pose are the same moment, as the
hand-eye calibration needs.

Writes data/calib/<camera>/: the photos (NNN.jpg), the robot state at each (NNN.json) and intrinsics.json. Prints
fx, fy, cx, cy (pixels), the distortion, the reprojection error and the lens's focal length in mm.
"""

import argparse
import json
import math
import re
import sys
import time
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


def corner_shift(a, b) -> float:
    """The largest move (px) of a corner found in both detections (object points, image points); inf if too few."""
    seen = {tuple(np.round(o, 6)): i for o, i in zip(*a)}
    shifts = [np.linalg.norm(i - seen[k]) for o, i in zip(*b) if (k := tuple(np.round(o, 6))) in seen]
    return float(max(shifts)) if len(shifts) >= 4 else math.inf


def shoot(cell, args, folder: Path, n: int, detect) -> bool:
    """One photo with its robot state, kept as NNN.jpg + NNN.json if the arm was still, the board is found and the
    image is the arm's present view: the cell's cameras can lag (a frame from before the arm stopped), so two frames
    in a row must show the board at the same place (within 1 px)."""
    from cell_api import CellError

    before = cell.state()
    if still(before) is False:
        print("  the arm is moving: not taken")
        return False
    previous, jpeg, found, why = None, None, None, "no image"
    for _ in range(10):
        try:
            jpeg = cell.image(args.camera)
        except CellError as e:
            if "not fresh" not in str(e):
                print("  no image:", e)
                return False
            why, previous = "frames not fresh", None
            time.sleep(0.3)
            continue
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        found = None if gray is None else detect(gray)
        if found is None:
            why, previous = "board not found", None
        elif previous is not None and corner_shift(previous, found) <= 1.0:
            break
        else:
            why, previous = "the image kept changing (the camera lagging or shaking)", found
        found = None
        time.sleep(0.3)
    if found is None:
        print(f"  {why}: not kept")
        return False
    after = cell.state()
    if still(after) is False or moved_mm(before, after) > 1.0:  # the photo and the pose: the same moment
        print(f"  the arm moved {moved_mm(before, after):.1f} mm during the photo: not kept")
        return False
    (folder / f"{n:03d}.jpg").write_bytes(jpeg)
    (folder / f"{n:03d}.json").write_text(json.dumps(after, indent=1))
    print(f"  kept {n:03d}.jpg: {len(found[1])} corners")
    return True


def capture(args, folder: Path, detect) -> None:
    from forgis_team import CellConfig

    cell = CellConfig.load().connect()
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("*.jpg")))
    if args.freedrive:
        cell.freedrive(True)
        print("freedrive on: guide the arm by hand")
    try:
        while True:
            key = input(f"[{n} photos] Enter = photo (let go of the arm first), q = done: ").strip().lower()
            if key == "q":
                break
            n += shoot(cell, args, folder, n, detect)
    finally:
        if args.freedrive:
            cell.freedrive(False)
            print("freedrive off")


# --- automatic: the arm goes by itself to poses around a start pose -------------------------------------------------


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """[x, y, z, w], w >= 0."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = math.copysign(x, R[2, 1] - R[1, 2])
    y = math.copysign(y, R[0, 2] - R[2, 0])
    z = math.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def rot(axis: str, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def plan_poses(start, args, count: int) -> tuple[list, float]:
    """Poses [x, y, z, qx, qy, qz, qw] around start: the tool axis aimed at points around where it meets the board,
    tilted, rolled, nearer and farther. Returns the poses and the start's distance to the board along the tool axis."""
    p0, R0 = np.asarray(start[:3], float), quat_to_matrix(np.asarray(start[3:7], float))
    down = -R0[2, 2]  # the tool axis' z component, negated: 1 = straight down
    if down < 0.7:
        raise SystemExit("the tool must point down at the board (within ~45 degrees) at the start")
    dist0 = (p0[2] - args.board_z) / down  # from the TCP to the board along the tool axis
    if dist0 < 0.12:
        raise SystemExit(f"the tool is {dist0:.2f} m from the board: start higher")
    pivot = p0 + R0[:, 2] * dist0  # where the tool axis meets the board
    half_fov = math.radians(args.fov / 2)
    rng = np.random.default_rng(args.seed)
    side = math.ceil(math.sqrt(min(count, 49)))
    grid = [(i, j) for i in np.linspace(-1, 1, side) for j in np.linspace(-1, 1, side)]
    rng.shuffle(grid)
    poses = [[*p0.tolist(), *matrix_to_quat(R0).tolist()]]  # the first: the start itself, as a check
    for _ in range(50 * count):
        if len(poses) == count:
            break
        gx, gy = grid[len(poses) % len(grid)]
        dist = dist0 + rng.uniform(-args.depth, args.depth)
        # aim the camera beside the board, so that the board lands towards the image's edges and corners; the camera
        # looks along the tool axis from camera_back behind the TCP
        reach = args.reach * (dist + args.camera_back) * math.tan(half_fov)
        tilt_x, tilt_y = rng.uniform(-args.tilt, args.tilt, 2)
        R = R0 @ rot("x", tilt_x) @ rot("y", tilt_y) @ rot("z", rng.uniform(-args.roll, args.roll))
        aim = pivot + R0[:, 0] * gx * reach + R0[:, 1] * gy * reach
        p = aim - R[:, 2] * dist
        to_board = pivot - (p - R[:, 2] * args.camera_back)
        off_axis = math.acos(np.clip(to_board @ R[:, 2] / np.linalg.norm(to_board), -1, 1))
        if p[2] < args.min_z or np.linalg.norm(p - p0) > args.max_travel or off_axis > 0.8 * half_fov:
            continue  # too low, too far from the start, or the board out of the image: another draw
        poses.append([*p.tolist(), *matrix_to_quat(R).tolist()])
    return poses, dist0


WORKSPACE_REFUSAL = re.compile(r"\b([xyz]) (-?[\d.]+) m outside (-?[\d.]+) \.\. (-?[\d.]+) m \(the cell's workspace\)")


def inside(pose, box: dict, margin: float = 0.005) -> bool:
    """box: axis -> (low, high), as learnt from the cell's refusals or given with --workspace."""
    return all(low + margin <= pose["xyz".index(axis)] <= high - margin for axis, (low, high) in box.items())


def auto(args, folder: Path, detect) -> None:
    from cell_api import CellError

    from forgis_team import CellConfig

    cell = CellConfig.load().connect()
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("*.jpg")))
    print("Place the arm by hand: the tool pointing down, 0.15-0.30 m above the board, the board centred in the image.")
    cell.freedrive(True)
    try:
        input("freedrive on. Enter when the arm is placed (let go of it first): ")
    finally:
        cell.freedrive(False)
    time.sleep(0.5)
    state = cell.state()
    if state.get("mode") != "ready":
        raise SystemExit(f"the robot is {state.get('mode')!r}, not 'ready'")
    start = state["tcp_pose"]
    box = {}  # the cell's workspace box, axis -> (low, high): --workspace, else learnt from its refusals
    if args.workspace:
        lo, hi = args.workspace[:3], args.workspace[3:]
        box = {axis: (lo[i], hi[i]) for i, axis in enumerate("xyz")}
    if box and not inside(start, box, margin=0.0):
        raise SystemExit(f"the start {[round(v, 3) for v in start[:3]]} is outside --workspace")
    pool, dist0 = plan_poses(start, args, count=10 * args.poses)  # more than needed: some fall outside the box
    poses = [q for q in pool if inside(q, box)]
    print(
        f"up to {args.poses} photos from {len(poses)} candidate poses around the start (the board {dist0:.2f} m away): "
        f"tilts up to {args.tilt:.0f} deg, the TCP never below z = {args.min_z:.2f} m nor farther than "
        f"{args.max_travel:.2f} m from the start, {args.speed} m/s; each move from the start and back."
    )
    if args.dry_run:
        for q in poses[: args.poses]:
            print("  ", [round(v, 4) for v in q])
        return
    if input("Someone at the emergency stop? Type yes to start (Ctrl-C stops the arm): ").strip().lower() != "yes":
        return
    kept = 0
    try:
        for pose in poses:
            if kept == args.poses:
                break
            if not inside(pose, box):  # outside a limit learnt since: not even tried
                continue
            print(f"photo {kept + 1}/{args.poses}")
            try:
                cell.move_l(pose, speed=args.speed, acceleration=args.acceleration)
            except CellError as e:
                limit = WORKSPACE_REFUSAL.search(str(e))
                if limit:  # refused before moving: learn the box's side, skip the poses beyond it
                    axis, low, high = limit[1], float(limit[3]), float(limit[4])
                    box[axis] = (low, high)
                    print(f"  outside the cell's workspace: {axis} kept within {low:.3f} .. {high:.3f} m from now on")
                    continue
                print("  move refused or failed:", e)
                if cell.state().get("mode") != "ready":
                    print("  the robot is not ready any more: stopping")
                    break
            else:
                time.sleep(args.settle)
                if shoot(cell, args, folder, n, detect):
                    n, kept = n + 1, kept + 1
            cell.move_l(start, speed=args.speed, acceleration=args.acceleration)
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    print(f"{kept} new photos kept, {n} in {folder}")


def still(state: dict):
    """False if the robot says it is moving (moving, or a joint faster than 0.01 rad/s); None if it doesn't say."""
    if state.get("moving"):
        return False
    velocity = state.get("velocity")
    if velocity is not None and max((abs(v) for v in velocity if not math.isnan(v)), default=0.0) > 0.01:
        return False
    return True if "moving" in state or velocity is not None else None


def moved_mm(a: dict, b: dict) -> float:
    """How far the tool went between two states (mm); 0 if a state has no tcp_pose."""
    if "tcp_pose" not in a or "tcp_pose" not in b:
        return 0.0
    return 1000 * math.dist(a["tcp_pose"][:3], b["tcp_pose"][:3])


def solve(args, folder: Path, detect) -> int:
    # intrinsics hold for one image size. The cell's cameras switch between full size and a binned dataset size (the
    # same view, fewer pixels): the smaller photos' corners are scaled to the biggest size, where the result holds
    objs, imgs, names, sizes = [], [], [], []
    for path in sorted(folder.glob("*.jpg")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        found = detect(gray)
        if found is not None:
            objs.append(found[0])
            imgs.append(found[1])
            names.append(path.name)
            sizes.append(gray.shape[::-1])
    if not names:
        print("no photos with the board in", folder)
        return 1
    size = max(sizes)
    keep = []
    for k, (w, h) in enumerate(sizes):
        scale = size[0] / w
        if abs(size[1] / h - scale) > 0.01:  # another shape: a crop, not the same view
            print(f"  {names[k]} is {w}x{h}, not the shape of {size[0]}x{size[1]}: left out")
            continue
        imgs[k] = (imgs[k] + 0.5) * scale - 0.5  # pixel centres: a binned pixel covers scale x scale full ones
        keep.append(k)
    scaled = sum(1 for k in keep if sizes[k] != size)
    if scaled:
        print(f"{scaled} smaller photos scaled to {size[0]}x{size[1]} (binned: the same view)")
    objs, imgs, names = [objs[k] for k in keep], [imgs[k] for k in keep], [names[k] for k in keep]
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
        "K": K.tolist(),  # at image_size; for a binned image half that size, halve fx, fy, cx, cy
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
    a = p.add_argument_group("automatic photos (--auto): the arm moves by itself around where you place it")
    a.add_argument("--auto", action="store_true", help="the arm goes to the poses by itself; someone at the E-stop")
    a.add_argument("--dry-run", action="store_true", help="with --auto: print the poses, move nothing")
    a.add_argument("--poses", type=int, default=40)
    a.add_argument("--tilt", type=float, default=25.0, help="max tilt about the tool's x and y (deg)")
    a.add_argument("--roll", type=float, default=30.0, help="max roll about the tool axis (deg)")
    a.add_argument("--depth", type=float, default=0.05, help="+- distance to the board (m)")
    a.add_argument("--reach", type=float, default=0.4, help="aim beside the board: share of the half field of view")
    a.add_argument("--fov", type=float, default=100.0, help="the camera's horizontal field of view (deg)")
    a.add_argument("--camera-back", type=float, default=0.22, help="the camera's distance behind the TCP (m)")
    a.add_argument("--board-z", type=float, default=0.0, help="the board's height in the robot's base frame (m)")
    a.add_argument("--min-z", type=float, default=0.10, help="the TCP never below this z in the base frame (m)")
    a.add_argument("--max-travel", type=float, default=0.30, help="no pose farther than this from the start (m)")
    a.add_argument(
        "--workspace",
        type=float,
        nargs=6,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        help="the cell's workspace box (m, base frame); without it, learnt from the cell's refusals",
    )
    a.add_argument("--speed", type=float, default=0.05, help="TCP speed (m/s)")
    a.add_argument("--acceleration", type=float, default=0.2, help="TCP acceleration (m/s^2)")
    a.add_argument("--settle", type=float, default=0.7, help="wait after each move before the photo (s)")
    a.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    folder = args.out or DATA / "calib" / args.camera
    detect = make_detector(args)
    if args.step in (None, "capture"):
        (auto if args.auto else capture)(args, folder, detect)
        if args.dry_run:
            return 0
    if args.step in (None, "solve"):
        return solve(args, folder, detect)
    return 0


if __name__ == "__main__":
    sys.exit(main())
