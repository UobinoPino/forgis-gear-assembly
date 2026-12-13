"""How late cam2's frames are: the arm passes back and forth over the bench while two threads record, each with the
cell's own clock, the robot's state (as fast as it answers) and the camera's frames (the image reply's "stamp").
scripts/motion_lag.py then compares where the parts appear in the moving frames with where the still ones put them.

    python scripts/motion_lag_test.py --dry-run     # print the moves, move nothing
    python scripts/motion_lag_test.py --yes         # someone at the emergency stop

The moves: from where the arm is to the observation pose (calibration/observe_pose.json), then straight lines at
its height: to x - --dx, still; to x + --dx at --slow, still; back at --slow; there and back at --fast; then the
same along y (--dy) at --fast; back to the observation pose and to where the arm started. Every move keeps the
tool's orientation and height (no move goes lower than where it starts or the observation pose). Still points: the
arm waits --still s for frames taken at rest. Ctrl-C (or any error) stops the arm.

Frames and states go to data/captures/motion_<time>/ (frames/*.jpg, frames.json, states.json).
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time

from cell_api import CellError

from forgis_team import DATA, CellConfig
from forgis_team.calibration import observe_pose


class Recorder(threading.Thread):
    """One connection of its own, asking for the state or a frame again and again, until stop is set."""

    def __init__(self, cfg, what: str, camera: str, stop: threading.Event):
        super().__init__(daemon=True)
        self.cfg, self.what, self.camera, self.stop_ = cfg, what, camera, stop
        self.rows, self.errors = [], []

    def run(self):
        cell = self.cfg.connect(timeout_s=10)
        while not self.stop_.is_set():
            t0 = time.time()
            try:
                if self.what == "state":
                    s = cell.state()
                    self.rows.append({"stamp": s.get("stamp"), "age_s": s.get("age_s"), "tcp_pose": s.get("tcp_pose"),
                                      "moving": s.get("moving"), "laptop": [t0, time.time()]})
                else:
                    frames = cell._exchange("image", camera=self.camera)  # the reply's first frame: the stamp
                    head = json.loads(frames[0].decode())["result"]
                    self.rows.append({"stamp": head.get("stamp"), "laptop": [t0, time.time()], "jpeg": frames[1]})
            except (CellError, OSError, ValueError, KeyError) as e:
                self.errors.append(f"{time.time():.3f} {e}")
                time.sleep(0.05)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", default="cam2")
    ap.add_argument("--dx", type=float, default=0.08, help="half the x pass (m)")
    ap.add_argument("--dy", type=float, default=0.06, help="half the y pass (m)")
    ap.add_argument("--slow", type=float, default=0.03, help="m/s")
    ap.add_argument("--fast", type=float, default=0.06, help="m/s")
    ap.add_argument("--travel", type=float, default=0.05, help="m/s, between the passes")
    ap.add_argument("--still", type=float, default=2.5, help="s at each still point")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="someone is at the emergency stop")
    args = ap.parse_args()

    cfg = CellConfig.load()
    cell = cfg.connect(timeout_s=60)
    s = cell.state()
    start = list(s["tcp_pose"])
    o = list(observe_pose())

    def at(dx=0.0, dy=0.0):
        return [o[0] + dx, o[1] + dy, o[2], *o[3:7]]

    # (target, speed, still after?, label)
    moves = [
        (at(), args.travel, True, "observation pose"),
        (at(-args.dx), args.travel, True, "x-"),
        (at(+args.dx), args.slow, True, f"x+ at {args.slow} m/s"),
        (at(-args.dx), args.slow, True, f"x- at {args.slow} m/s"),
        (at(+args.dx), args.fast, True, f"x+ at {args.fast} m/s"),
        (at(-args.dx), args.fast, True, f"x- at {args.fast} m/s"),
        (at(), args.travel, True, "observation pose"),
        (at(0, -args.dy), args.travel, True, "y-"),
        (at(0, +args.dy), args.fast, True, f"y+ at {args.fast} m/s"),
        (at(0, -args.dy), args.fast, True, f"y- at {args.fast} m/s"),
        (at(), args.travel, False, "observation pose"),
        (start, args.travel, False, "back where it started"),
    ]
    print(f"mode {s.get('mode')}, moving {s.get('moving')}; start TCP {[round(v, 4) for v in start[:3]]}")
    prev = start
    for target, speed, still, label in moves:
        d = math.dist(prev[:3], target[:3])
        print(f"  -> {label:24s} TCP ({target[0]:+.4f}, {target[1]:.4f}, {target[2]:.4f}) {d * 100:5.1f} cm at "
              f"{speed * 100:.0f} cm/s{', still ' + str(args.still) + ' s' if still else ''}")
        prev = target
    if args.dry_run:
        return
    if s.get("moving") or s.get("mode") != "ready":
        raise SystemExit("the arm is not ready and still: nothing moved")
    if not args.yes and input("Someone at the emergency stop? Type yes to start: ").strip().lower() != "yes":
        raise SystemExit("nothing moved")

    width = cell.gripper_state().get("width")
    folder = DATA / "captures" / time.strftime("motion_%Y%m%d_%H%M%S")
    (folder / "frames").mkdir(parents=True)
    stop = threading.Event()
    recs = [Recorder(cfg, "state", args.camera, stop), Recorder(cfg, "image", args.camera, stop)]
    for r in recs:
        r.start()
    log = []
    try:
        time.sleep(1.0)
        for target, speed, still, label in moves:
            print(f"{label} ...", flush=True)
            t0 = time.time()
            here = cell.state()["tcp_pose"]
            cell.move_l(target, speed=speed)
            limit = t0 + math.dist(here[:3], target[:3]) / speed + 15.0
            while True:  # there and still (whether move_l returns at once or at the end)
                st = cell.state()
                if math.dist(st["tcp_pose"][:3], target[:3]) < 0.002 and not st.get("moving"):
                    break
                if time.time() > limit:
                    raise RuntimeError(f"{label}: not there after {limit - t0:.0f} s")
                time.sleep(0.05)
            log.append({"label": label, "target": target, "speed": speed, "laptop": [t0, time.time()]})
            if still:
                time.sleep(args.still)
    except BaseException:
        try:
            cfg.connect(timeout_s=5).stop()
            print("ARM STOPPED")
        finally:
            stop.set()
        raise
    finally:
        stop.set()
        for r in recs:
            r.join(timeout=15)
        states, images = recs[0].rows, recs[1].rows
        frames = []
        for i, row in enumerate(images):
            name = f"{i:04d}.jpg"
            (folder / "frames" / name).write_bytes(row["jpeg"])
            frames.append({"file": name, "stamp": row["stamp"], "laptop": row["laptop"]})
        (folder / "frames.json").write_text(json.dumps({"camera": args.camera, "gripper_width": width, "frames": frames,
                                                         "moves": log, "errors": recs[1].errors}, indent=1))
        (folder / "states.json").write_text(json.dumps({"states": states, "errors": recs[0].errors}))
        rate = len(states) / max(states[-1]["stamp"] - states[0]["stamp"], 1e-6) if len(states) > 1 else 0
        print(f"{len(frames)} frames, {len(states)} states ({rate:.0f}/s), errors: {len(recs[1].errors)} image, "
              f"{len(recs[0].errors)} state -> {folder}")


if __name__ == "__main__":
    main()
