"""The arm photographs the bench by itself: poses above where it starts (higher and lower, shifted, turned about the
vertical, a little tilted), a wrist-camera photo at each with the robot's state, then back to the start.

    python scripts/survey_images.py --dry-run                       # print the poses, move nothing
    python scripts/survey_images.py --note "kits 140 and 150, loose"

Start with the tool pointing down above the bench, the camera seeing the parts. The TCP goes to every --heights
(base frame z, m) and every shift --dx x --dy (m) from the start, turned by --yaws and tilted by --tilts (degrees,
taken in turn); straight lines at --speed (5 cm/s), never below --min-z nor farther than --max-travel from the start.
A pose the cell refuses (outside its workspace) is skipped. Someone at the emergency stop; Ctrl-C stops the arm.

Photos and their .json (as capture_images.py: camera, time, note, cell, state before and after, plus the pose asked
for) go to data/captures/<session>/; a photo is kept only if the arm was still (within 1 mm) while it was taken.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from cell_api import CellError
from scipy.spatial.transform import Rotation

from forgis_team import DATA, CellConfig


def plan(start: list[float], args) -> list[dict]:
    """The poses, a layer per height, each layer a snake over the shifts so that the moves stay short."""
    p0, r0 = np.asarray(start[:3], float), Rotation.from_quat(start[3:7])
    if args.centre:  # the shifts from a point over the bench, not from where the arm starts
        p0 = np.array([args.centre[0], args.centre[1], p0[2]])
    q0 = r0.as_quat()
    heights = sorted(args.heights, key=lambda z: abs(z - p0[2]))  # the nearest layer first
    poses, k = [], 0
    for h in heights:
        for i, dy in enumerate(args.dy):
            for dx in args.dx if i % 2 == 0 else args.dx[::-1]:
                yaw, tilt = args.yaws[k % len(args.yaws)], args.tilts[(k // len(args.yaws)) % len(args.tilts)]
                k += 1
                r = Rotation.from_euler("z", yaw, degrees=True) * r0 * Rotation.from_euler("x", tilt, degrees=True)
                q = r.as_quat()
                q = -q if q @ q0 < 0 else q  # the same rotation, the start's sign
                p = p0 + [dx, dy, 0.0]
                p[2] = h
                poses.append({"pose": [*p.tolist(), *q.tolist()], "dx": dx, "dy": dy, "z": h, "yaw": yaw, "tilt": tilt})
    return poses


def check(item: dict, start: list[float], args) -> str | None:
    """Why the pose is not visited, or None."""
    pose = item["pose"]
    p, r = np.asarray(pose[:3]), Rotation.from_quat(pose[3:])
    if p[2] < args.min_z:
        return f"z {p[2]:.3f} below --min-z"
    origin = np.array([*args.centre, p[2]]) if args.centre else np.asarray(start[:3])
    if np.linalg.norm(p - origin) > args.max_travel:
        return "farther than --max-travel from the start (or --centre)"
    if r.apply([0, 0, 1])[2] > -0.8:
        return "the tool not pointing down"
    turn = math.degrees((r * Rotation.from_quat(start[3:7]).inv()).magnitude())
    if turn > abs(item["yaw"]) + abs(item["tilt"]) + 1.0:  # never a turn other than the one asked for
        return f"a {turn:.0f} degree turn from the start"
    return None


class Patient:
    """The cell's client, retrying a call the Wi-Fi did not deliver (cell_api's Unreachable: nothing was sent, so a
    retry is safe; a move sent twice goes to the same pose) for up to `wait` seconds."""

    def __init__(self, cell, wait: float = 60.0):
        self.cell, self.wait = cell, wait

    def __getattr__(self, name):
        from cell_api.client import Unreachable

        fn = getattr(self.cell, name)
        if not callable(fn):
            return fn

        def call(*a, **k):
            end = time.time() + self.wait
            while True:
                try:
                    return fn(*a, **k)
                except Unreachable as e:
                    if time.time() > end:
                        raise
                    print(f"  (the cell unreachable: {str(e).splitlines()[0][:60]}...; trying again)", flush=True)
                    time.sleep(3.0)

        return call


def coverage(poses) -> None:
    """How many of the photos see each 2 cm square of the bench (forgis_team.ortho: in view, not behind the gripper)."""
    from forgis_team.ortho import Ortho

    base = Ortho.load()
    coarse = Ortho(base.cal, base.window, 0.05, base.z_map, base.grippers)
    w, h = base.cal.width, round(base.cal.width * 3 / 4)
    count = np.zeros(coarse.size[::-1], int)
    for item in poses:
        mx, my, _ = coarse.maps(item["pose"], (w, h))
        count += coarse.seen(mx, my, (w, h))
    x0, x1, y0, y1 = base.window
    print(f"the table (window x {x0}..{x1}, y {y0}..{y1}) seen by how many photos, rows far to near:")
    for row in count[::3]:
        print(
            "  "
            + "".join(" " if c == 0 else "." if c < 3 else ":" if c < 6 else "+" if c < 10 else "#" for c in row[::2])
        )
    print("  ( blank 0, . 1-2, : 3-5, + 6-9, # 10+ )")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", default="cam2")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.16, 0.26, 0.36], help="TCP z, base frame (m)")
    ap.add_argument("--dx", type=float, nargs="+", default=[-0.15, -0.05, 0.08], help="shifts from the start (m)")
    ap.add_argument("--dy", type=float, nargs="+", default=[-0.12, -0.05, 0.02], help="shifts from the start (m)")
    ap.add_argument("--yaws", type=float, nargs="+", default=[0.0, 30.0, -30.0], help="turns about the vertical")
    ap.add_argument("--tilts", type=float, nargs="+", default=[0.0, 10.0, -10.0], help="about the tool's x (deg)")
    ap.add_argument(
        "--centre", type=float, nargs=2, help="x y (m): shift from this point over the bench, not the start"
    )
    ap.add_argument("--min-z", type=float, default=0.12, help="the TCP never below this z, base frame (m)")
    ap.add_argument("--max-travel", type=float, default=0.30, help="no pose farther than this from the start (m)")
    ap.add_argument("--speed", type=float, default=0.05, help="TCP speed (m/s)")
    ap.add_argument("--acceleration", type=float, default=0.2, help="TCP acceleration (m/s^2)")
    ap.add_argument("--settle", type=float, default=1.0, help="wait after a move before the photo (s): camera lag")
    ap.add_argument("--session", help="the folder's name in data/captures/ (default: the time)")
    ap.add_argument("--note", default="")
    ap.add_argument("--dry-run", action="store_true", help="print the poses, move nothing")
    ap.add_argument("--yes", action="store_true", help="someone is at the emergency stop: don't ask")
    args = ap.parse_args()

    cfg = CellConfig.load()
    cell = Patient(cfg.connect())
    state = cell.state()
    if state.get("mode") != "ready" or state.get("moving"):
        if not args.dry_run:
            raise SystemExit(f"the robot is {state.get('mode')!r}, moving {state.get('moving')}: not starting")
        print(f"(the robot is {state.get('mode')!r}: it could not start now; planning only)")
    start = [float(v) for v in state["tcp_pose"]]
    if Rotation.from_quat(start[3:7]).apply([0, 0, 1])[2] > -0.8:
        raise SystemExit("the tool must point down at the start")
    poses = []
    for item in plan(start, args):
        why = check(item, start, args)
        if why:
            print(f"  left out: {why}: {item['pose'][:3]}")
        else:
            poses.append(item)
    print(
        f"{len(poses)} poses from {[round(v, 3) for v in start[:3]]}: TCP z {min(args.heights)}-{max(args.heights)} m, "
        f"turns {args.yaws} deg, tilts {args.tilts} deg, {args.speed} m/s, then back to the start"
    )
    for n, item in enumerate(poses):
        print(
            f"  {n:2d} x {item['pose'][0]:+.3f} y {item['pose'][1]:.3f} z {item['pose'][2]:.3f}"
            f"  yaw {item['yaw']:+4.0f}  tilt {item['tilt']:+4.0f}"
        )
    coverage(poses)
    if args.dry_run:
        return
    if not args.yes and input("Someone at the emergency stop? Type yes to start: ").strip().lower() != "yes":
        return
    folder = DATA / "captures" / (args.session or time.strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    kept = 0
    try:
        if poses and start[2] < poses[0]["pose"][2]:  # lower than the first pose: straight up first, then across
            cell.move_l(
                [start[0], start[1], poses[0]["pose"][2], *start[3:7]], speed=args.speed, acceleration=args.acceleration
            )
        for n, item in enumerate(poses):
            try:
                cell.move_l(item["pose"], speed=args.speed, acceleration=args.acceleration)
            except CellError as e:
                print(f"  {n:2d} move refused or failed: {e}")
                if cell.state().get("mode") != "ready":
                    print("  the robot is not ready any more: stopping")
                    break
                continue
            time.sleep(args.settle)
            before = cell.state()
            try:
                jpeg = cell.image(args.camera)
            except (CellError, TimeoutError, OSError) as e:
                print(f"  {n:2d} no photo: {e}")
                continue
            after = cell.state()
            moved = 1000 * math.dist(before["tcp_pose"][:3], after["tcp_pose"][:3])
            if moved > 1.0 or after.get("moving"):
                print(f"  {n:2d} the arm moved {moved:.1f} mm during the photo: not kept")
                continue
            name = f"{args.camera}_{time.strftime('%Y%m%d_%H%M%S')}_{n:03d}"
            (folder / f"{name}.jpg").write_bytes(jpeg)
            meta = {
                "camera": args.camera,
                "time": time.time(),
                "note": args.note,
                "cell": cfg.name,
                "asked": {k: item[k] for k in ("pose", "dx", "dy", "z", "yaw", "tilt")},
                "state_before": before,
                "state_after": after,
            }
            (folder / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
            kept += 1
            print(f"  {n:2d} {name}.jpg")
        cell.move_l(start, speed=args.speed, acceleration=args.acceleration)
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    print(f"{kept} photos in {folder}; the arm back at the start")


if __name__ == "__main__":
    main()
