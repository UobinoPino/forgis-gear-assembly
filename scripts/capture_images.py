"""Take many photos of the table for the parts detector, each with the robot's state at that moment. Moves nothing.

    python scripts/capture_images.py                          # Enter: one photo per camera; q then Enter: stop
    python scripts/capture_images.py --every 2 --count 150    # one every 2 s: move the parts in between
    python scripts/capture_images.py --camera cam2 --note "kit 140, loose, lamp on"

Photos go to data/captures/<session>/ as the cell sends them (JPEG, not encoded again), each with a .json: camera,
time, the note, and the robot's state before and after the photo (tcp_pose: with the calibration, the pixels become
points on the table). Dropped: a photo during which the arm moved (over 1 mm between the two states: the pose would
not be the photo's), and one that looks like the last kept from that camera (the same scene twice teaches nothing).

What makes a useful set: a few hundred photos rather than thousands alike. Vary the camera's height (25-60 cm above the
table) and place, all four kit sizes, layouts like the judges' and assemblies half done, the light, the gripper open
and closed. Hands out of the picture. Moving the arm between photos (freedrive, jogging) is up to you: someone at the
emergency stop, as always. data/ is not in git: pre-label the good ones with prelabel.py into datasets/ to share them.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import cv2
import numpy as np
from cell_api import CellError

from forgis_team import DATA, CellConfig


def moved_mm(a: dict, b: dict) -> float:
    if "tcp_pose" not in a or "tcp_pose" not in b:
        return 0.0
    return 1000 * math.dist(a["tcp_pose"][:3], b["tcp_pose"][:3])


def thumb(jpeg: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if img is None else cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", nargs="+", help="default: CELL_CAMERAS from .env")
    ap.add_argument("--every", type=float, help="seconds between photos; default: one per Enter")
    ap.add_argument("--count", type=int, help="stop after this many kept")
    ap.add_argument("--session", help="the folder's name in data/captures/ (default: the time)")
    ap.add_argument("--note", default="", help="kept with every photo: kit size, layout, light")
    ap.add_argument("--max-motion-mm", type=float, default=1.0)
    ap.add_argument(
        "--min-change",
        type=float,
        default=2.0,
        help="mean grey-level change (0-255) from the last photo kept, below which it is the same scene",
    )
    args = ap.parse_args()

    cfg = CellConfig.load()
    cell = cfg.connect()
    cameras = args.camera or list(cfg.cameras)
    folder = DATA / "captures" / (args.session or time.strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    print(f"cameras {', '.join(cameras)} -> {folder}")
    last: dict[str, np.ndarray] = {}
    kept = 0
    try:
        while args.count is None or kept < args.count:
            if args.every:
                time.sleep(args.every)
            elif input("Enter: photo, q: stop > ").strip().lower() == "q":
                break
            before = cell.state()
            try:
                shots = {cam: cell.image(cam) for cam in cameras}
            except (CellError, TimeoutError, OSError) as e:  # frames not fresh, camera busy, network
                print(f"  no photo: {e}")
                continue
            after = cell.state()
            if moved_mm(before, after) > args.max_motion_mm:
                print(f"  dropped: the arm moved {moved_mm(before, after):.1f} mm during the photo")
                continue
            stamp = time.strftime("%Y%m%d_%H%M%S")
            saved = 0
            for cam, jpeg in shots.items():
                t = thumb(jpeg)
                if t is None:
                    print(f"  {cam}: not a JPEG, dropped")
                    continue
                change = float(np.mean(np.abs(t - last[cam]))) if cam in last else math.inf
                if change < args.min_change:
                    print(f"  {cam}: same scene as the last one ({change:.1f}), dropped")
                    continue
                last[cam] = t
                name = f"{cam}_{stamp}_{kept:04d}"
                (folder / f"{name}.jpg").write_bytes(jpeg)
                meta = {
                    "camera": cam,
                    "time": time.time(),
                    "note": args.note,
                    "cell": cfg.name,
                    "state_before": before,
                    "state_after": after,
                }
                (folder / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
                print(f"  {name}.jpg")
                saved += 1
            if saved:  # at least one camera saw something new
                kept += 1
    except KeyboardInterrupt:
        pass
    print(f"{kept} kept in {folder}")


if __name__ == "__main__":
    main()
