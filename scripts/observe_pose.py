"""The observation pose: one fixed pose of the arm from which the wrist camera looks at the parts, saved once and
gone back to before every photo. Then the camera's place is the same for every photo, and a pixel becomes a point
with the saved pose (no state to keep with each image).

python scripts/observe_pose.py --save --freedrive   # place the arm by hand where the camera sees the work area, Enter
python scripts/observe_pose.py --go                 # the arm goes there in a straight line (someone at the E-stop)
python scripts/observe_pose.py                      # says how far the arm is from it; moves nothing

Saved in calibration/observe_pose.json (in git: the same for the whole team). In code:

    from forgis_team.calibration import Calibration, observe_pose
    cal, pose = Calibration.load(), observe_pose()
    cell.move_l(pose, speed=0.05)                              # then the photo and the detection
    x = cal.pixel_to_base(u, v, pose, z=0.016, width=image.shape[1])

Save it again whenever you choose another place; a photo is only valid for the pose the arm really had.
"""

import argparse
import json
import math
import sys
import time

from cell_api import CellError

from forgis_team import ROOT, CellConfig

PATH = ROOT / "calibration" / "observe_pose.json"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save", action="store_true", help="save where the arm is now as the observation pose")
    p.add_argument("--freedrive", action="store_true", help="with --save: place the arm by hand first")
    p.add_argument("--go", action="store_true", help="move the arm to the saved pose")
    p.add_argument("--speed", type=float, default=0.05, help="m/s")
    p.add_argument("--acceleration", type=float, default=0.2)
    args = p.parse_args(argv)
    cell = CellConfig.load().connect()
    if args.save:
        if args.freedrive:
            cell.freedrive(True)
            try:
                input("freedrive on. Enter when the arm is placed (let go of it first): ")
            finally:
                cell.freedrive(False)
            time.sleep(0.5)
        state = cell.state()
        if state.get("mode") != "ready" or state.get("moving"):
            print(f"the robot is {state.get('mode')!r} or moving: not saved")
            return 1
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_text(json.dumps({"tcp_pose": state["tcp_pose"], "position": state["position"]}, indent=1))
        print("saved", PATH, "- the tool at", [round(v, 4) for v in state["tcp_pose"][:3]], "m")
        return 0
    if not PATH.exists():
        print(f"no {PATH}: save one first with --save")
        return 1
    pose = json.loads(PATH.read_text())["tcp_pose"]
    now = cell.state()["tcp_pose"]
    print(f"the arm is {1000 * math.dist(now[:3], pose[:3]):.1f} mm from the observation pose")
    if not args.go:
        return 0
    if input("Someone at the emergency stop? Type yes to move (Ctrl-C stops the arm): ").strip().lower() != "yes":
        return 0
    try:
        cell.move_l(pose, speed=args.speed, acceleration=args.acceleration)
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    except CellError as e:
        print("not done:", e)
        return 1
    time.sleep(0.5)
    now = cell.state()["tcp_pose"]
    print(f"there: {1000 * math.dist(now[:3], pose[:3]):.2f} mm from the saved pose")
    return 0


if __name__ == "__main__":
    sys.exit(main())
