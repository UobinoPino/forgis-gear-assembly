"""Detections in a wrist-camera image (pixels) to points in the robot's base frame (metres), with the calibration.

python scripts/pixels_to_base.py detections.json --state photo.json --z 0.016
python scripts/pixels_to_base.py detections.json --live --z 0.016      # the arm hasn't moved since the image

detections.json: {"image_size": {"width": 2048, ...}, "objects": [{"id": 1, "center": {"x": .., "y": ..}}, ...]}.
The tool's pose AT THE MOMENT OF THE IMAGE is needed: save cell.state() with every image you take (--state: that
file, or one of calibrate_camera.py's NNN.json), or --live if the arm is still where it took the image.
--z: the height, in the base frame, of what the pixel shows: the table's z plus the part's top face above it. A pixel
is only a direction, so a wrong z shifts the point sideways (about 1 mm per mm at 45 deg off the camera's axis).
Prints one line per object and writes <detections>.base.json. In your own code: forgis_team.calibration.Calibration.
"""

import argparse
import json
import sys
from pathlib import Path

from forgis_team.calibration import Calibration


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("detections", type=Path)
    p.add_argument("--state", type=Path, help="the cell's state() saved with the image (a JSON with tcp_pose)")
    p.add_argument("--live", action="store_true", help="the robot's pose now instead")
    p.add_argument("--z", type=float, required=True, help="height of the detected surface in the base frame, m")
    p.add_argument("--camera", default="cam2")
    args = p.parse_args(argv)
    if args.live == (args.state is not None):
        p.error("one of --state FILE or --live")
    if args.live:
        from forgis_team import CellConfig

        tcp_pose = CellConfig.load().connect().state()["tcp_pose"]
    else:
        tcp_pose = json.loads(args.state.read_text())["tcp_pose"]
    cal = Calibration.load(args.camera)
    data = json.loads(args.detections.read_text())
    width = data.get("image_size", {}).get("width", cal.width)
    for obj in data["objects"]:
        u, v = obj["center"]["x"], obj["center"]["y"]
        try:
            x = cal.pixel_to_base(u, v, tcp_pose, z=args.z, width=width)
        except ValueError as e:
            print(f"object {obj.get('id')}: {e}")
            continue
        obj["base_xyz_m"] = [round(float(c), 4) for c in x]
        edge = min(u, v, width - u, width * 3 / 4 - v) / width  # near the image's border the lens model is weakest
        note = "  (near the image's edge: less accurate)" if edge < 0.08 else ""
        print(f"object {obj.get('id')}: pixel ({u:.0f}, {v:.0f}) -> x {x[0]:.4f}  y {x[1]:.4f}  z {x[2]:.4f} m{note}")
    out = args.detections.with_suffix(".base.json")
    out.write_text(json.dumps(data, indent=1))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
