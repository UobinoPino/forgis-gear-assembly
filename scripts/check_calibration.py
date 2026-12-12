"""The whole calibration checked at once, on the board: what the camera sees against where the robot is, then the
fingers' tip sent above a corner of the board for you to look at.

python scripts/check_calibration.py                 # numbers only: moves nothing
python scripts/check_calibration.py --point         # then the tip goes 10 mm above a board corner, and back

With the board where locate_board.py (else hand_eye.py) found it, and in the camera's view. Step 1: one photo; each corner found is taken to
the base frame (pixel_to_base: intrinsics, hand-eye, the robot's pose now) and compared with where the hand-eye
calibration says that corner is. A few mm at most; more: the board moved, or the arm since the calibration.
Step 2 (--point, needs calibrate_fingertip.py's result, someone at the emergency stop): the tool keeps its rotation
and goes, slowly, to where the tip should be --above (10 mm) over the seen corner nearest to the tip; look from two
sides how far off the tip is, Enter, and it comes back. That is the error a pick will have.
"""

import argparse
import sys
import time

import cv2
import numpy as np
from calibrate_camera import make_detector, still
from cell_api import CellError

from forgis_team import CellConfig
from forgis_team.calibration import Calibration


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam2")
    p.add_argument("--board", choices=["charuco", "checker"], default="charuco")
    p.add_argument("--size", type=int, nargs=2, default=[5, 7])
    p.add_argument("--square", type=float, default=0.030)
    p.add_argument("--marker", type=float, default=0.022)
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--min-corners", type=int, default=6)
    p.add_argument("--point", action="store_true", help="send the fingers' tip above a corner")
    p.add_argument("--above", type=float, default=0.010, help="how far above the board the tip stops, m")
    p.add_argument("--speed", type=float, default=0.03)
    p.add_argument("--acceleration", type=float, default=0.2)
    args = p.parse_args(argv)
    cal = Calibration.load(args.camera)
    detect = make_detector(args)
    cell = CellConfig.load().connect()

    state = cell.state()
    if state.get("mode") != "ready" or still(state) is False:
        print(f"the robot is {state.get('mode')!r} or moving: the arm must be still and ready")
        return 1
    image = None
    for _ in range(10):  # a frame can be stale ("not fresh"): again
        try:
            image = cell.image_array(args.camera)
            break
        except CellError as e:
            print(" ", e)
            time.sleep(0.2)
    found = None if image is None else detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if found is None:
        print("the board isn't in the image (or too few corners): move the arm so that the camera sees it")
        return 1
    obj, img = found
    expected = (cal.base_T_board @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]  # the corners by the hand-eye calibration
    seen = np.array(
        [cal.pixel_to_base(u, v, state["tcp_pose"], z=x[2], width=image.shape[1]) for (u, v), x in zip(img, expected)]
    )
    err = 1000 * np.linalg.norm(seen - expected, axis=1)
    print(
        f"{len(obj)} corners: the camera against the calibration {np.sqrt(np.mean(err**2)):.1f} mm rms, worst {err.max():.1f} mm"
    )
    print("good: under ~3 mm. Much more: the board moved since hand_eye.py, or the camera did on the tool")
    if not args.point:
        return 0

    tip = cal.tip_in_base(state["tcp_pose"])
    i = int(np.argmin(np.linalg.norm(seen[:, :2] - tip[:2], axis=1)))
    up = cal.base_T_board[:3, 2] if cal.base_T_board[2, 2] > 0 else -cal.base_T_board[:3, 2]
    target = cal.tcp_for_tip(seen[i] + args.above * up, state["tcp_pose"][3:])
    travel = 1000 * np.linalg.norm(np.array(target[:3]) - state["tcp_pose"][:3])
    print(
        f"the tip goes {1000 * args.above:.0f} mm above the corner at {seen[i].round(3).tolist()} m: {travel:.0f} mm from here"
    )
    if input("Someone at the emergency stop? Type yes to move (Ctrl-C stops the arm): ").strip().lower() != "yes":
        return 0
    try:
        cell.move_l(target, speed=args.speed, acceleration=args.acceleration)
        input("Look how far the tip is from the corner (two sides). Enter to go back: ")
        cell.move_l(state["tcp_pose"], speed=args.speed, acceleration=args.acceleration)
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    except CellError as e:  # a refusal (the workspace, ...): said, nothing more sent
        print("not done:", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
