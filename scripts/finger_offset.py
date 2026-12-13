"""How far the fingers land from where the camera puts a gear: measured with the gripper itself.

    python scripts/finger_offset.py --dry-run          # the arm still: the photo, the gears it would use
    python scripts/finger_offset.py --yes              # someone at the emergency stop
    python scripts/finger_offset.py --yes --gears 2 --colour red

Why: on 2026-12-13 the fingers came 2-3 mm off the gears' bores (the gear pushed as they opened) even where the
photo from straight above agreed with the first one: not the photo's slant, an offset between where the camera puts
a part and where the fingers go.

How: a loose gear is seen from straight above (close_look), taken there with the team's pick and place (the closed
fingers into its bore, opened until they hold) and put back down at the same place, then seen from above again.
Opening, the fingers centre the gear along the line they open on, so the gear moved by the camera's error plus the
fingers' own offset along that line: (after - before) along it is the correction a pick needs there. Once with the
tool as in the runs (the fingers opening along base x) and once turned 90 degrees (along y), for each of --gears
loose gears within --reach of the observation pose (the farthest, the nearest, then those between). The gear ends where it began, give or take that correction.
Options after -- go to try_pipeline's pick and place (e.g. -- --touch-force 5).
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
from assembly import auto
from assembly.gears import pick_and_place
from assembly.vision import close_look, photo, world_parts, yolo_weights
from scipy.spatial.transform import Rotation
from try_pipeline import options

from forgis_team import CellConfig
from forgis_team.calibration import Calibration, observe_pose, straight_down


class Replies:
    """try_pipeline's questions answered as its run without an operator does (one yes for the whole script)."""

    def answer(self, prompt: str):
        return next((reply for part, reply in auto.Auto.REPLIES if part in prompt), None)


def turned(quat, degrees: float) -> list[float]:
    return list((Rotation.from_euler("z", degrees, degrees=True) * Rotation.from_quat(quat)).as_quat())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gears", type=int, default=3, help="how many loose gears")
    ap.add_argument("--colour", help="only gears of this colour")
    ap.add_argument("--reach", type=float, default=0.38, help="gears at most this far from the observation pose, m")
    ap.add_argument("--yaws", type=float, nargs="+", default=[0.0, 90.0], help="the fingers' turns, degrees")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="someone is at the emergency stop")
    ours, rest = ap.parse_known_args()
    if any(abs(y) > 120 for y in ours.yaws):
        # 2026-12-13: turned 180 degrees, the move back took the wrist's last joint the long way, to its limit
        # (6.29 rad): a protective stop, and the cell refused every straight move until the robot was restarted
        print("--yaws: at most 120 degrees either way (a half turn can go either way round, to the wrist's limit)")
        return 1
    _, args = options(["--yolo", "--fast", *[a for a in rest if a != "--"]])
    args.imgsz, args.conf = args.imgsz or 1216, args.conf or 0.35  # (as try_pipeline's main, on the orthophoto)
    weights = yolo_weights(args.weights)
    cal = Calibration.load(args.camera)
    cell = CellConfig.load().connect()
    start = observe_pose()
    s = cell.state()
    if s.get("moving") or s.get("mode") != "ready":
        print("the arm is not ready and still: nothing moved")
        return 1
    if not ours.dry_run and not ours.yes:
        print("someone at the emergency stop? Give --yes (or --dry-run)")
        return 1
    auto.AUTO = Replies()

    if not ours.dry_run:
        print("to the observation pose")
        cell.move_l(start, speed=args.speed, acceleration=args.acceleration)
        time.sleep(0.7)
        here = cell.state()["tcp_pose"]
    else:
        here = s["tcp_pose"]
        print("(dry run: the photo from where the arm is)")
    image = photo(cell, args.camera)
    objects, _ = world_parts(image, here, cell.gripper_state().get("width"), weights, args.imgsz, args.conf)
    gears = [o for o in objects if o.get("cls") == "gear" and o.get("role") == "loose"]
    if ours.colour:
        gears = [o for o in gears if o.get("colour") == ours.colour]
    # alone (no other gear within 7 cm: the fingers and the gear's own wobble need room), within --reach of the
    # observation pose (where the runs take gears); the farthest, the nearest, then those between
    def far(g):
        return math.dist(g["base"][:2], start[:2])

    alone = [g for g in gears if all(math.dist(g["base"][:2], o["base"][:2]) > 0.07 for o in gears if o is not g)]
    alone = sorted((g for g in alone if far(g) <= ours.reach), key=far)
    order = [alone[-1], alone[0], *alone[1:-1][::-1]] if len(alone) > 1 else alone
    chosen = order[: ours.gears]
    print(f"{len(gears)} loose gears, {len(alone)} with room around them; using:")
    for g in chosen:
        print(f"  {g['label']} at ({g['base'][0]:.4f}, {g['base'][1]:.4f}), "
              f"{math.dist(g['base'][:2], start[:2]) * 100:.0f} cm from the observation pose")
    if ours.dry_run or not chosen:
        print("dry run: nothing moved" if ours.dry_run else "no gear to use")
        return 0

    quat0 = straight_down(start[3:])
    rows = []
    for g in chosen:
        at = np.array(g["base"])
        for yaw in ours.yaws:
            quat = turned(quat0, yaw)
            along = np.array(Rotation.from_quat(quat).as_matrix()[:, 0])  # the fingers open along the tool's x
            seen = close_look(cell, cal, args, weights, start, at, "gear")
            if not seen:
                print("  not seen from above: next gear")
                break
            before = np.array(seen["base"])
            print(f"\n{g['label']}, fingers opening along ({along[0]:+.2f}, {along[1]:+.2f}): taken and put back at "
                  f"({before[0]:.4f}, {before[1]:.4f})")
            status = pick_and_place(cell, cal, args, before, before.copy(), quat, colour=g.get("colour"))
            print(f"  pick and place: {status}")
            if cell.state().get("mode") != "ready":
                print("  the robot is not ready: stopped here (look at the gear and the fingers)")
                return 1
            if status != "success":
                break
            seen = close_look(cell, cal, args, weights, start, before, "gear")
            if not seen:
                print("  not seen again from above: next gear")
                break
            after = np.array(seen["base"])
            moved = (after - before)[:2] * 1000
            a = float(moved @ along[:2])
            across = float(moved @ np.array([-along[1], along[0]]))
            rows.append((g["label"], yaw, before, moved, a, across))
            print(f"  moved ({moved[0]:+.2f}, {moved[1]:+.2f}) mm: {a:+.2f} along the fingers, {across:+.2f} across")
            at = after
    print("\nthe gear's move as the fingers centred it (= the correction a pick still needs there; with "
          "finger_offset.json applied, what it leaves), mm:")
    for label, yaw, before, moved, a, across in rows:
        print(f"  {label:28s} at ({before[0]:+.3f}, {before[1]:.3f}) fingers {'x' if yaw == 0 else 'y'}: "
              f"along {a:+.2f}, across {across:+.2f}")
    for yaw in ours.yaws:
        m = np.array([r[3] for r in rows if r[1] == yaw])
        if len(m):
            print(f"fingers turned {yaw:.0f} deg: the gears moved x {m[:, 0].mean():+.2f} (spread {m[:, 0].std():.2f}), "
                  f"y {m[:, 1].mean():+.2f} (spread {m[:, 1].std():.2f}) mm, the farthest {np.hypot(*m.T).max():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
