"""Photos from a camera, each saved WITH the robot's pose at that moment: what turns a pixel into a point later.

python scripts/capture_frame.py                 # Enter = one photo, q = done
python scripts/capture_frame.py --freedrive     # the arm guided by hand between photos

Each photo: frames/<camera>_<date>_<time>.png and, beside it, the same name .json (the cell's state(), with
tcp_pose). Kept only if the arm was still and at the same place before and after the photo. Then, for a detection
at pixel (u, v) of that photo:

    python scripts/pixels_to_base.py <detections>.json --state frames/<name>.json --z <height of the part's top, m>

or in code: Calibration.load().pixel_to_base(u, v, state["tcp_pose"], z, width). Moves nothing.
"""

import argparse
import json
import math
import sys
import time

import cv2
import numpy as np
from calibrate_camera import still
from cell_api import CellError

from forgis_team import ROOT, CellConfig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam2")
    p.add_argument("--out", default=str(ROOT / "frames"), help="the folder for the photos")
    p.add_argument("--freedrive", action="store_true", help="the arm guided by hand between the photos")
    args = p.parse_args(argv)
    cell = CellConfig.load().connect()
    folder = ROOT / args.out
    folder.mkdir(parents=True, exist_ok=True)
    if args.freedrive:
        cell.freedrive(True)
        print("freedrive on: guide the arm by hand, let go of it before each photo")
    taken = 0
    try:
        while input(f"[{taken} photos] Enter = photo, q = done: ").strip().lower() != "q":
            before = cell.state()
            if still(before) is False:
                print("  the arm is moving: not taken")
                continue
            jpeg = None
            for _ in range(10):  # a stale frame ("not fresh") is asked again
                try:
                    jpeg = cell.image(args.camera)
                    break
                except CellError as e:
                    print(" ", e)
                    time.sleep(0.3)
            image = None if jpeg is None else cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            after = cell.state()
            if image is None:
                print("  no image: not kept")
            elif still(after) is False or math.dist(before["tcp_pose"][:3], after["tcp_pose"][:3]) > 0.001:
                print("  the arm moved during the photo: not kept")
            else:
                name = f"{args.camera}_{time.strftime('%Y%m%d_%H%M%S')}"
                cv2.imwrite(str(folder / f"{name}.png"), image)
                (folder / f"{name}.json").write_text(json.dumps(after, indent=1))
                taken += 1
                tool = [round(v, 3) for v in after["tcp_pose"][:3]]
                print(f"  kept {name}.png and .json ({image.shape[1]}x{image.shape[0]}, the tool at {tool} m)")
    finally:
        if args.freedrive:
            cell.freedrive(False)
            print("freedrive off")
    return 0


if __name__ == "__main__":
    sys.exit(main())
