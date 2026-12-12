"""The whole chain tried on the robot from one laptop: observation pose -> photo -> parts found in the image ->
their place in the robot's base frame -> the fingers' tip sent above one of them. A test, not the team's pipeline.

python scripts/try_pipeline.py --z 0.016                    # from where the arm is now
python scripts/try_pipeline.py --z 0.016 --go               # first to the saved observation pose (observe_pose.py)
python scripts/try_pipeline.py --z 0.016 --sam3             # the parts found by SAM 3 (scripts/localization)
python scripts/try_pipeline.py --z 0.016 --json x_sam3.json --state frames/x.json    # SAM 3's saved detections

--sam3 needs torch, transformers and pillow, and the model facebook/sam3 from Hugging Face (see localization.py);
about 40 s on a CPU, the arm staying still meanwhile.

The parts are found here by colour alone (a stand-in for the segmentation): strongly coloured blobs on the pale
table, away from the image's border and from the bottom of the image, where the gripper is. The photo with the blobs
numbered is saved in data/try/found.jpg: open it to see what each number is. --z: the height (base frame, m) of the
parts' top face: the table (about 0.004 m here) plus the part's thickness. Then you choose a number and, after "yes"
(someone at the emergency stop), the tip goes --above (5 cm) over that part; Enter brings the arm back.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from calibrate_camera import still
from cell_api import CellError

from forgis_team import DATA, CellConfig
from forgis_team.calibration import Calibration, observe_pose


def photo(cell, camera: str):
    for _ in range(10):  # a stale frame ("not fresh") is asked again
        try:
            return cell.image_array(camera)
        except CellError as e:
            print(" ", e)
            time.sleep(0.3)
    return None


def coloured_blobs(image: np.ndarray, args) -> list[dict]:
    """Centres (pixels) of the strongly coloured blobs, biggest first."""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > args.saturation) & (hsv[..., 2] > 50)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c) / (w * h)
        (x, y), radius = cv2.minEnclosingCircle(c)
        border = min(x, y, w - x) < args.border * w or y > args.bottom * h
        round_enough = cv2.contourArea(c) > 0.55 * np.pi * radius**2  # a disc or a gear, not a strip or a frame
        if args.min_area <= area <= args.max_area and not border and round_enough:
            found.append({"id": len(found) + 1, "center": {"x": float(x), "y": float(y)}, "radius": float(radius)})
    return found


def numbered(found) -> list[dict]:
    """Detections as one numbered list: SAM 3's {category: [objects]} or {"objects": [...]}; each with a label."""
    if "objects" in found:
        return [{**o, "label": f"object {o.get('id', i)}", "id": i} for i, o in enumerate(found["objects"], 1)]
    flat = [{**o, "label": f"{category} {o['id']}"} for category, objects in found.items() for o in objects]
    return [{**o, "id": i} for i, o in enumerate(flat, 1)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--z", type=float, required=True, help="height of the parts' top face in the base frame, m")
    p.add_argument("--camera", default="cam2")
    p.add_argument("--go", action="store_true", help="first move to the saved observation pose")
    p.add_argument("--sam3", action="store_true", help="find the parts with SAM 3 instead of by colour")
    p.add_argument("--json", type=Path, help="detections to use instead (objects[].center, as SAM3's)")
    p.add_argument("--state", type=Path, help="with --json: the state saved with that photo (else the arm's pose now)")
    p.add_argument("--above", type=float, default=0.05, help="the tip stops this far above the part, m")
    p.add_argument("--speed", type=float, default=0.03)
    p.add_argument("--acceleration", type=float, default=0.2)
    g = p.add_argument_group("finding the parts by colour")
    g.add_argument("--saturation", type=int, default=90, help="0-255: lower finds paler parts (and more clutter)")
    g.add_argument("--min-area", type=float, default=0.0008, help="smallest blob, share of the image")
    g.add_argument("--max-area", type=float, default=0.15)
    g.add_argument(
        "--border", type=float, default=0.10, help="blobs this near the left, top or right border are left out"
    )
    g.add_argument(
        "--bottom", type=float, default=0.58, help="blobs below this share of the height are left out (gripper)"
    )
    args = p.parse_args(argv)
    cal = Calibration.load(args.camera)
    cell = CellConfig.load().connect()
    out = DATA / "try"
    out.mkdir(parents=True, exist_ok=True)

    try:
        if args.go:
            pose = observe_pose()
            if input("Go to the observation pose? Someone at the emergency stop: type yes: ").strip().lower() != "yes":
                return 0
            cell.move_l(pose, speed=args.speed, acceleration=args.acceleration)
            time.sleep(0.7)
        state = cell.state()
        if state.get("mode") != "ready" or still(state) is False:
            print(f"the robot is {state.get('mode')!r} or moving: it must be ready and still")
            return 1
        start = state["tcp_pose"]

        if args.json:
            data = json.loads(args.json.read_text())
            objects = numbered(data)
            width = data.get("image_size", {}).get("width", cal.width) if "objects" in data else cal.width
            photo_pose = json.loads(args.state.read_text())["tcp_pose"] if args.state else start
        else:
            image = photo(cell, args.camera)
            if image is None:
                print("no image")
                return 1
            width, photo_pose = image.shape[1], start
            cv2.imwrite(str(out / "photo.png"), image)
            (out / "photo.json").write_text(json.dumps(state, indent=1))
            if args.sam3:
                sys.path.insert(0, str(Path(__file__).resolve().parent / "localization"))
                from localization import Localization, draw

                print("running SAM 3 (about 40 s on a CPU): keep the arm still")
                found = Localization().segment(image)
                (out / "found_sam3.json").write_text(json.dumps(found, indent=1))
                objects, image = numbered(found), draw(image, found)
                if math.dist(cell.state()["tcp_pose"][:3], start[:3]) > 0.001:
                    print("the arm moved during SAM 3: the photo's pose is no longer the arm's")
                    return 1
            else:
                objects = coloured_blobs(image, args)
            for o in objects:
                c = (round(o["center"]["x"]), round(o["center"]["y"]))
                if "radius" in o:
                    cv2.circle(image, c, round(o["radius"]), (0, 255, 0), 4)
                cv2.putText(image, str(o["id"]), c, cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 8)
            cv2.imwrite(str(out / "found.jpg"), image)
            print(f"{len(objects)} parts found: see {out / 'found.jpg'} (the big red numbers)")
        if not objects:
            print("nothing found: try a lower --saturation, or look at the photo")
            return 1

        points = {}
        for o in objects:
            u, v = o["center"]["x"], o["center"]["y"]
            try:
                points[str(o["id"])] = x = cal.pixel_to_base(u, v, photo_pose, z=args.z, width=width)
            except ValueError as e:
                print(f"  {o['id']}: {e}")
                continue
            label = f" ({o['label']})" if "label" in o else ""
            print(f"  {o['id']}{label}: pixel ({u:.0f}, {v:.0f}) -> x {x[0]:.4f}  y {x[1]:.4f}  z {x[2]:.4f} m")
        (out / "found.json").write_text(
            json.dumps(
                {"tcp_pose": photo_pose, "z": args.z, "points": {k: v.tolist() for k, v in points.items()}}, indent=1
            )
        )

        while True:
            choice = input("Number of the part to point at (q = done): ").strip().lower()
            if choice == "q":
                return 0
            if choice not in points:
                print("  not one of the numbers above")
                continue
            target = cal.tcp_for_tip(points[choice] + [0.0, 0.0, args.above], start[3:])
            print(
                f"  the tip {100 * args.above:.0f} cm above part {choice}: the tool (TCP) to {[round(v, 3) for v in target[:3]]} m"
            )
            if input("  Someone at the emergency stop? Type yes to move: ").strip().lower() != "yes":
                continue
            try:
                cell.move_l(target, speed=args.speed, acceleration=args.acceleration)
                input("  Look how far the tip is from the part's centre (two sides). Enter to go back: ")
            except CellError as e:
                print("  not done:", e)
            cell.move_l(start, speed=args.speed, acceleration=args.acceleration)
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise


if __name__ == "__main__":
    sys.exit(main())
