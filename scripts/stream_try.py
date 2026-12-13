"""forgis_team.stream on the cell: frames with the pose at their stamp, looked at in the background.

    python scripts/stream_try.py                    # the arm still: how many frames a second, each with its pose
    python scripts/stream_try.py --pass --dry-run   # print the moves of the pass, move nothing
    python scripts/stream_try.py --pass --yes       # someone at the emergency stop: the arm passes over the bench

Still: the pose log (--rate states a second) and the camera run for --seconds; it prints the frames' rate, their
calls' time, and whether each could be used. --pass: straight up from where the arm is to the observation pose's
height (if it is lower), to the observation pose, still for a few frames, then --passes times there and back along x (+- --dx at --speed, the observation pose's height and turn),
still again, and back where it started (over it, then straight down); a Watcher looks at the frames meanwhile. It prints the parts from every
frame against the parts from the frames at rest alone, and the sightings' distances to those by the arm's speed.
--truth: a second log at 20 states a second, to check the pose interpolated at --rate (it slows the frames).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from forgis_team import DATA, ROOT, CellConfig
from forgis_team.calibration import observe_pose
from forgis_team.stream import Camera, PoseLog, Tracker, Watcher
from forgis_team.world import Locator


def still(args, cfg) -> None:
    poses = PoseLog(cfg, rate=args.rate).start()
    camera = Camera(cfg, poses)
    time.sleep(1.0)
    rows, t0 = [], time.time()
    while time.time() - t0 < args.seconds:
        f = camera.frame()
        rows.append(f)
        age = poses.latest() - f.stamp
        print(f"  frame: call {f.laptop[1] - f.laptop[0]:.2f} s, stamp {f.stamp:.2f} (the latest state {age:+.2f} s "
              f"after it), {'usable' if f.usable else 'NOT usable: ' + f.why}")
    poses.stop()
    span = rows[-1].stamp - rows[0].stamp if len(rows) > 1 else math.nan
    print(f"{len(rows)} frames in {time.time() - t0:.1f} s: {(len(rows) - 1) / span:.2f} a second by their stamps; "
          f"{len(poses.t)} states ({len(poses.t) / max(poses.t[-1] - poses.t[0], 1e-6):.1f}/s); errors {poses.errors[-3:]}")


def passes(args, cfg) -> None:
    cell = cfg.connect(timeout_s=60)
    s = cell.state()
    start = list(s["tcp_pose"])
    o = list(observe_pose())
    xs = [o[0] - args.dx, o[0] + args.dx] * args.passes
    up = max(start[2], o[2])  # straight up first and straight down at the end: never across the bench low
    moves = [([*start[:2], up, *start[3:7]], 0.05, "straight up"), (o, 0.05, "observation pose"),
             *[([x, *o[1:]], args.speed, f"x {x:+.3f}") for x in xs], (o, 0.05, "observation pose"),
             ([*start[:2], up, *start[3:7]], 0.05, "above where it started"), (start, 0.05, "down where it started")]
    print(f"mode {s.get('mode')}, moving {s.get('moving')}; start TCP {[round(v, 4) for v in start[:3]]}")
    prev = start
    for target, speed, label in moves:
        print(f"  -> {label:22s} TCP ({target[0]:+.4f}, {target[1]:.4f}, {target[2]:.4f}) "
              f"{math.dist(prev[:3], target[:3]) * 100:5.1f} cm at {speed * 100:.0f} cm/s")
        prev = target
    if args.dry_run:
        return
    if s.get("moving") or s.get("mode") != "ready":
        raise SystemExit("the arm is not ready and still: nothing moved")
    if not args.yes and input("Someone at the emergency stop? Type yes to start: ").strip().lower() != "yes":
        raise SystemExit("nothing moved")

    poses = PoseLog(cfg, rate=args.rate).start()
    truth = PoseLog(cfg, rate=20.0).start() if args.truth else None
    camera = Camera(cfg, poses)
    folder = DATA / "captures" / time.strftime("stream_%Y%m%d_%H%M%S")
    (folder / "frames").mkdir(parents=True)
    taken = []
    grab = camera.frame

    def frame_kept(wait: float = 1.0):  # every frame to disk, for scripts run later on the same data
        f = grab(wait)
        name = f"{len(taken):04d}.jpg"
        import cv2

        cv2.imwrite(str(folder / "frames" / name), f.image)
        taken.append({"file": name, "stamp": f.stamp, "laptop": list(f.laptop), "usable": f.usable, "why": f.why})
        return f

    camera.frame = frame_kept
    tracker = Tracker(Locator(args.weights), clock=poses.latest)
    watcher = None
    try:
        time.sleep(1.0)
        for k, (target, speed, label) in enumerate(moves):
            print(f"{label} ...", flush=True)
            here = cell.state()["tcp_pose"]
            t0 = time.time()
            cell.move_l(target, speed=speed)
            limit = t0 + math.dist(here[:3], target[:3]) / speed + 15.0
            while True:
                st = cell.state()
                if math.dist(st["tcp_pose"][:3], target[:3]) < 0.002 and not st.get("moving"):
                    break
                if time.time() > limit:
                    raise RuntimeError(f"{label}: not there after {limit - t0:.0f} s")
                time.sleep(0.05)
            if k == 1:  # at the observation pose: the watcher from here, a few frames at rest first
                watcher = Watcher(camera, tracker).start()
                time.sleep(args.still)
            if k == len(moves) - 4:  # the last pass done: a few more frames at rest
                time.sleep(args.still)
                watcher.stop()
    except BaseException:
        try:
            cfg.connect(timeout_s=5).stop()
            print("ARM STOPPED")
        finally:
            if watcher:
                watcher.stop()
        raise
    finally:
        poses.stop()
        if truth:
            truth.stop()

    width = poses.grip[-1][1] if poses.grip else None
    states = [{"stamp": t, "tcp_pose": [*p.tolist(), *q.tolist()], "tcp_twist": [*v.tolist(), *w.tolist()]}
              for t, p, q, v, w in zip(poses.t, poses.p, poses.q, poses.v, poses.w)]
    (folder / "frames.json").write_text(json.dumps({"camera": "cam2", "gripper_width": width, "frames": taken}, indent=1))
    (folder / "states.json").write_text(json.dumps({"states": states}))
    if truth:
        (folder / "states_20hz.json").write_text(json.dumps({"states": [
            {"stamp": t, "tcp_pose": [*p.tolist(), *q.tolist()]} for t, p, q in zip(truth.t, truth.p, truth.q)]}))
    print(f"\nsaved to {folder}")
    print(f"frames: {watcher.taken} taken, {watcher.used} looked at, skipped {watcher.skipped}, errors {watcher.errors[-3:]}")
    print(f"states: {len(poses.t)} ({len(poses.t) / max(poses.t[-1] - poses.t[0], 1e-6):.1f}/s); twist usable: "
          f"{poses._twist_ok}")
    frames = [(st_, v, se) for st_, v, se, _ in tracker.views]
    if len(frames) > 1:
        print(f"frames looked at: {(len(frames) - 1) / (frames[-1][0] - frames[0][0]):.2f} a second")
    if truth:
        errs = []
        for t, p in zip(truth.t, truth.p):
            a = poses.pose_at(t, wait=0)
            if a and a["speed"] > 0.005:
                errs.append(np.linalg.norm(np.array(a["pose"][:3]) - p) * 1000)
        if errs:
            print(f"the pose at {args.rate}/s against the 20/s log, moving: median {np.median(errs):.2f}, "
                  f"p90 {np.percentile(errs, 90):.2f}, max {max(errs):.2f} mm (n {len(errs)})")
    rest = Tracker(tracker.loc)
    speeds = {}
    for st_, v, se in frames:
        a = poses.pose_at(st_, wait=0)
        speeds[st_] = a["speed"] if a else math.nan
        if a and a["speed"] < 0.0005:
            rest.add_views([(v, se)], st_)
    ref, _ = rest.parts()
    got, _ = tracker.parts()
    print(f"parts: {len(got)} from every frame, {len(ref)} from the {len(rest.views)} frames at rest")
    by = {}
    for st_, v, se in frames:
        kind = "at rest" if speeds[st_] < 0.0005 else "moving"
        for s_ in se:
            if s_.whole and not math.isnan(s_.x):
                q = min(ref, key=lambda q: (q.cls != s_.cls, math.hypot(q.x - s_.x, q.y - s_.y)), default=None)
                if q is not None and q.cls == s_.cls and math.hypot(q.x - s_.x, q.y - s_.y) < 0.02:
                    by.setdefault(kind, []).append(math.hypot(q.x - s_.x, q.y - s_.y) * 1000)
    for kind, d in by.items():
        print(f"  sightings {kind}: {len(d)}, from the parts at rest: median {np.median(d):.2f}, "
              f"p90 {np.percentile(d, 90):.2f} mm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rate", type=float, default=5.0, help="states a second in the pose log")
    ap.add_argument("--seconds", type=float, default=10.0, help="still: how long")
    ap.add_argument("--pass", dest="pass_", action="store_true", help="move the arm over the bench")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--dx", type=float, default=0.08)
    ap.add_argument("--speed", type=float, default=0.06)
    ap.add_argument("--truth", action="store_true")
    ap.add_argument("--still", type=float, default=3.0, help="--pass: s at rest before and after the passes")
    ap.add_argument("--weights", default=str(ROOT / "models" / "gears_ortho_v5.pt"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="someone is at the emergency stop")
    args = ap.parse_args()
    cfg = CellConfig.load()
    (passes if args.pass_ else still)(args, cfg)


if __name__ == "__main__":
    main()
