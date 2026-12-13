"""The frames of a moving run (scripts/motion_lag_test.py or stream_try.py --pass) as a survey session: each usable
frame with the pose at its stamp (forgis_team.stream), as capture_images.py saves a photo, so that locate_world.py and
paste_real.py take it as they take a survey.

    python scripts/frames_to_captures.py data/captures/motion_20261213_092431 bench_e1
    python scripts/frames_to_captures.py data/captures/stream_20261213_095049 bench_e2 --max-speed 0.07

Writes data/captures/<name>/cam2_<name>_<NNN>.jpg and .json (state_after.tcp_pose: the pose at the frame's stamp;
gripper.width). Frames not usable (no state around the stamp, too fast, the arm speeding up with only straight lines
between states) are left out.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

from forgis_team import DATA
from forgis_team.stream import Camera, PoseLog


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="a folder with frames/, frames.json, states.json")
    ap.add_argument("name", help="the session's name: data/captures/<name>/")
    ap.add_argument("--max-speed", type=float, default=0.07, help="m/s: faster frames left out (smear)")
    args = ap.parse_args()
    meta = json.loads((args.run / "frames.json").read_text())
    states = json.loads((args.run / "states.json").read_text())["states"]
    log = PoseLog()
    for s in sorted((s for s in states if s.get("stamp") and s.get("tcp_pose")), key=lambda s: s["stamp"]):
        log.add(s["stamp"], s["tcp_pose"], s.get("tcp_twist"))
    width = meta.get("gripper_width")
    log.grip = [(log.t[0], width, False), (log.t[-1], width, False)]
    camera = Camera(None, log)
    camera.max_speed = args.max_speed
    out = DATA / "captures" / args.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    kept, why = 0, {}
    for f in meta["frames"]:
        image = cv2.imread(str(args.run / "frames" / f["file"]))
        fr = camera.judge(image, f["stamp"], wait=0)
        if not fr.usable:
            key = fr.why.split(" at ")[0]
            why[key] = why.get(key, 0) + 1
            continue
        stem = f"cam2_{args.name}_{kept:03d}"
        shutil.copyfile(args.run / "frames" / f["file"], out / f"{stem}.jpg")
        (out / f"{stem}.json").write_text(json.dumps({
            "camera": "cam2",
            "time": f["stamp"],
            "note": f"frame {f['file']} of {args.run.name}, the pose at its stamp (forgis_team.stream)",
            "state_after": {"tcp_pose": fr.tcp_pose, "stamp": f["stamp"]},
            "gripper": {"width": width},
            "speed_m_s": round(fr.speed, 4),
        }, indent=1))
        kept += 1
    print(f"{args.run.name}: {kept} of {len(meta['frames'])} frames -> {out}; left out: {why}")


if __name__ == "__main__":
    main()
