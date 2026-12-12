"""Where the closed fingers' tip is in the tool frame (the frame of state()["tcp_pose"]): the last calibration, by touch.

python scripts/calibrate_fingertip.py --workspace -0.02 0.47 0.06 0.10 0.68 0.15
python scripts/calibrate_fingertip.py --solve          # again from the touches saved, moving nothing

The arm touches the calibration board many times, at different places and with different tilts. The board's plane in
the base frame is known from hand_eye.py (data/calib/<camera>/hand_eye.json: the board must not have moved since), so
each touch says "the tip is on that plane now":

    n . (p_i + R_i t) = d        p_i, R_i: the tool's pose at the touch; n, d: the plane; t: the tip in the tool frame

One equation per touch, three unknowns: least squares. A touch straight down gives the tip's length (t's z), tilted
ones its sideways offset (x, y), so the tilts matter. Because the plane comes from the camera's calibration, the tip
ends up consistent with what the camera measures: a point seen by cam2 and the tip sent there agree.

A touch: from 12 mm above where the tip is expected, the tool goes down in 0.5 mm steps, each a finished move, until
the force (state()["wrench"]) changes by --force newtons against its value just before; then back 1 mm and down again
in 0.1 mm steps: the tool's pose at that contact is the touch. Never deeper than a step past the contact.

Before: close the gripper (the script does), place the tool by hand pointing down, the tip about 1 cm above the middle
of the board. If the cell's workspace keeps the tool too high to reach the board (its z limit), lay a flat, stiff
block of known height on the board and say --block <height in m>.

Use: the tip in the base frame is p + R t; for the tip at X with the tool's rotation R, send the tool to X - R t.
Writes data/calib/tool/touches.json and fingertip.json. Someone at the emergency stop throughout.
"""

import argparse
import json
import math
import sys
import time

import numpy as np
from calibrate_camera import WORKSPACE_REFUSAL, inside, matrix_to_quat, quat_to_matrix, rot

from forgis_team import DATA


class NotReady(RuntimeError):
    """The robot left 'ready' (a protective stop, ...): nothing more is sent."""


def load_plane(args) -> tuple[np.ndarray, float]:
    """The touched surface in the base frame: n (pointing up) and d, with n . x = d on it."""
    if args.plane_z is not None:
        return np.array([0.0, 0.0, 1.0]), args.plane_z + args.block
    path = DATA / "calib" / args.camera / "board.json"  # the board located since (locate_board.py)
    if not path.exists():
        path = DATA / "calib" / args.camera / "hand_eye.json"
    if not path.exists():
        raise SystemExit(f"no {path}: run locate_board.py or hand_eye.py first, or give the height with --plane-z")
    print("the board's plane from", path)
    T = np.array(json.loads(path.read_text())["base_T_board"])
    n = T[:3, 2] if T[2, 2] > 0 else -T[:3, 2]
    return n, float(n @ T[:3, 3]) + args.block


def solve_tip(touches: list, n: np.ndarray, d: float):
    """t, each touch's distance from the plane (m) and the touches kept (one pass without the far ones)."""
    A = np.array([n @ quat_to_matrix(q[3:]) for q in touches])
    b = np.array([d - n @ np.array(q[:3]) for q in touches])
    keep = np.ones(len(touches), bool)
    for _ in range(2):
        t = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
        err = A @ t - b
        limit = max(3 * float(np.median(np.abs(err[keep]))), 0.0005)
        if (np.abs(err) <= limit).sum() < 6 or (np.abs(err[keep]) <= limit).all():
            break
        keep = np.abs(err) <= limit
    return t, err, keep


def report(touches: list, n: np.ndarray, d: float, args) -> int:
    folder = DATA / "calib" / "tool"
    tilts = [math.degrees(math.acos(min(1.0, abs(n @ quat_to_matrix(q[3:])[:, 2])))) for q in touches]
    if len(touches) < 6 or max(tilts) < 10:
        print(f"{len(touches)} touches, the biggest tilt {max(tilts, default=0):.0f} deg: at least 6 and 10 deg needed")
        return 1
    t, err, keep = solve_tip(touches, n, d)
    rms = 1000 * float(np.sqrt(np.mean(err[keep] ** 2)))
    print(f"{int(keep.sum())} touches used of {len(touches)} (tilts up to {max(tilts):.0f} deg)")
    print(f"the fingers' tip in the tool frame: x {1000 * t[0]:.1f}  y {1000 * t[1]:.1f}  z {1000 * t[2]:.1f} mm")
    print(f"the touches against the plane: {rms:.2f} mm rms (worst {1000 * float(np.abs(err[keep]).max()):.2f} mm)")
    print("good: under ~0.5 mm. Worse: the board moved since hand_eye.py, it bends, or --force is too low (noise)")
    result = {
        "tcp_T_tip_xyz": t.tolist(),
        "gripper": "closed",
        "plane_n": n.tolist(),
        "plane_d": d,
        "block_m": args.block,
        "touches": int(keep.sum()),
        "rms_mm": rms,
        "worst_mm": 1000 * float(np.abs(err[keep]).max()),
        "max_tilt_deg": max(tilts),
    }
    (folder / "fingertip.json").write_text(json.dumps(result, indent=1))
    print("saved", folder / "fingertip.json")
    return 0


def force(cell, samples: int) -> np.ndarray:
    """The force on the tool (N), a mean over a few states; NotReady if the robot stopped by itself."""
    out = []
    for _ in range(samples):
        state = cell.state()
        if state.get("mode") != "ready":
            raise NotReady(state.get("mode"))
        out.append(state["wrench"][:3])
        time.sleep(0.02)
    return np.mean(out, axis=0)


def move(cell, pose, speed: float, acceleration: float) -> None:
    """move_l, sent again (twice at most) when the cell doesn't answer in time: a tiny step is sometimes never
    reported done. The client stops the arm before giving up on an unanswered move."""
    from cell_api.client import NoAnswer

    for attempt in range(3):
        try:
            cell.move_l(pose, speed=speed, acceleration=acceleration)
            return
        except NoAnswer as e:
            print(f"  no answer to a move ({e}): sent again" if attempt < 2 else "  no answer to a move, three times")
            if attempt == 2:
                raise


def shifted(pose, n: np.ndarray, up: float) -> list:
    return [*(np.array(pose[:3]) + up * n), *pose[3:]]


def touch(cell, hover, n: np.ndarray, drop: float, args):
    """From hover (reached already) down along -n until contact, at most drop: the tool's pose there (as the robot
    measures it) or None; the tool back at hover either way. CellError (a refused step) passes to the caller."""
    time.sleep(args.settle)
    rest = force(cell, 8)

    def pressed() -> bool:
        time.sleep(0.1)
        return float(np.linalg.norm(force(cell, 3) - rest)) > args.force

    def step_down(start: float, step: float, depth: float):
        """Down from start in steps, at most to depth: how far down the contact came, or None."""
        down = start
        while down < depth - 1e-9:
            down = min(down + step, depth)
            move(cell, shifted(hover, n, -down), args.touch_speed, args.acceleration)
            if pressed():
                return down
        return None

    found = None
    try:
        coarse = step_down(0.0, args.step, drop)
        if coarse is not None:
            back = max(coarse - 2 * args.step, 0.0)
            move(cell, shifted(hover, n, -back), args.touch_speed, args.acceleration)
            if pressed():  # still pressing 1 mm higher: a force that drifted, not a contact
                print("  the force stays after backing off: not kept (try a higher --force)")
            elif step_down(back, args.step / 5, coarse) is not None:
                found = cell.state()["tcp_pose"]
            else:
                print("  no contact found again in small steps: not kept")
    finally:
        move(cell, hover, args.speed, args.acceleration)
    return found


def plan(first, t: np.ndarray, n: np.ndarray, args, rng) -> tuple[list, np.ndarray]:
    """A tilted, turned tool pose whose tip (as estimated: t) would touch a random point of the surface near the
    first touch; and that point."""
    R0 = quat_to_matrix(first[3:])
    u = np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    centre = np.array(first[:3]) + R0 @ np.array([0.0, 0.0, t[2]])
    point = centre + rng.uniform(-args.reach, args.reach) * u + rng.uniform(-args.reach, args.reach) * v
    phi, angle = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(args.min_tilt, args.tilt))
    axis = math.cos(phi) * u + math.sin(phi) * v
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    tilt = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K
    R = tilt @ R0 @ rot("z", rng.uniform(-args.roll, args.roll))
    return [*(point - R @ t), *matrix_to_quat(R)], point


def run(args, n: np.ndarray, d: float) -> list:
    from cell_api import CellError

    from forgis_team import CellConfig

    cell = CellConfig.load().connect()
    cell.move_timeout_s = args.move_timeout  # these moves are short: an unanswered one is noticed soon
    folder = DATA / "calib" / "tool"
    folder.mkdir(parents=True, exist_ok=True)
    box = {}
    if args.workspace:
        box = {axis: (args.workspace[i], args.workspace[i + 3]) for i, axis in enumerate("xyz")}
    if not args.keep_gripper:
        print("closing the gripper (keep fingers clear)")
        cell.gripper_close()
    print("Place the arm by hand: the tool pointing straight down, the tip about 1 cm above the middle of the board.")
    cell.freedrive(True)
    try:
        input("freedrive on. Enter when the arm is placed (let go of it first): ")
    finally:
        cell.freedrive(False)
    time.sleep(0.5)
    state = cell.state()
    if state.get("mode") != "ready":
        raise SystemExit(f"the robot is {state.get('mode')!r}, not 'ready'")
    start = state["tcp_pose"]
    print(
        f"start: the tool (TCP) at x {start[0]:.3f}  y {start[1]:.3f}  z {start[2]:.3f} m; the surface at z {d / n[2]:.3f} m"
    )
    if box and not inside(start, box, margin=0.0):
        raise SystemExit(f"the start is outside the workspace {box}: no move would be accepted from here")
    down = -float(n @ quat_to_matrix(start[3:])[:, 2])
    if down < math.cos(math.radians(10)):
        raise SystemExit(f"the tool is {math.degrees(math.acos(max(-1.0, min(1.0, down)))):.0f} deg off straight down")
    print(
        f"{args.touches} touches: first straight down from here (at most {1000 * args.first_drop:.0f} mm), then within "
        f"{1000 * args.reach:.0f} mm of it, tilted {args.min_tilt:.0f}-{args.tilt:.0f} deg; contact at {args.force:g} N, "
        f"steps of {1000 * args.step:.1f} then {1000 * args.step / 5:.1f} mm."
    )
    if input("Someone at the emergency stop? Type yes to start (Ctrl-C stops the arm): ").strip().lower() != "yes":
        return []
    rng = np.random.default_rng(args.seed)
    touches: list = []

    def learn(e) -> bool:
        limit = WORKSPACE_REFUSAL.search(str(e))
        if limit:
            box[limit[1]] = (float(limit[3]), float(limit[4]))
            print(f"  refused: {e}")
        return bool(limit)

    try:
        print("touch 1: straight down")
        try:
            first = touch(cell, start, n, args.first_drop, args)
        except CellError as e:
            learn(e)
            first = None
        if first is None:
            now = cell.state()["tcp_pose"][2]
            print(
                f"no contact under the start (the tool went from z {start[2]:.3f} m down by at most "
                f"{1000 * args.first_drop:.0f} mm; it is at z {now:.3f} m now): start with the tip nearer the surface; "
                "or, if the cell refused a z under its limit, lay a flat stiff block of known height on the board "
                "and add --block <height in m>"
            )
            return []
        if args.add and (folder / "touches.json").exists():  # an earlier run's touches, same board and block
            touches.extend(json.loads((folder / "touches.json").read_text()))
            print(f"  {len(touches)} touches kept from before")
        touches.append(first)
        t = np.array([0.0, 0.0, (d - n @ np.array(first[:3])) / (n @ quat_to_matrix(first[3:])[:, 2])])
        print(f"  contact: the tip about {1000 * t[2]:.1f} mm along the tool's axis")
        if not -0.05 <= t[2] <= 0.30:
            print("that can't be: the board moved since hand_eye.py, or something else was touched (--block?)")
            return []
        home = shifted(first, n, args.clearance)
        tries = 0
        while len(touches) < args.touches and tries < 6 * args.touches:
            tries += 1
            pose, _ = plan(first, t, n, args, rng)
            hover, lowest = shifted(pose, n, args.clearance), shifted(pose, n, -args.margin)
            if not (inside(hover, box, margin=0.001) and inside(lowest, box, margin=0.001)):
                continue
            print(f"touch {len(touches) + 1}/{args.touches}")
            try:
                move(cell, hover, args.speed, args.acceleration)
                found = touch(cell, hover, n, args.clearance + args.margin, args)
            except CellError as e:
                if not learn(e):
                    print("  move refused or failed:", e)
                    if cell.state().get("mode") != "ready":
                        raise NotReady(cell.state().get("mode")) from None
                found = None
            else:
                if found is None:
                    print("  no contact where expected: not kept")
            move(cell, home, args.speed, args.acceleration)
            if found is not None:
                touches.append(found)
                (folder / "touches.json").write_text(json.dumps(touches))
                if len(touches) >= 6:  # a better guess of the tip: the next touches start nearer the surface
                    t = solve_tip(touches, n, d)[0]
        if tries == 6 * args.touches:
            print("too many poses outside the workspace or without contact: a smaller --tilt or --reach, or --block")
    except NotReady as e:
        print(f"the robot is {e} (not ready): stopped here. Free it at the pendant, then cell.recover()")
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    (folder / "touches.json").write_text(json.dumps(touches))
    return touches


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="cam2", help="whose hand_eye.json gives the board's plane")
    p.add_argument("--plane-z", type=float, help="instead of hand_eye.json: the surface's height in the base frame (m)")
    p.add_argument(
        "--block", type=float, default=0.0, help="height (m) of a flat block lying on the board, touched instead"
    )
    p.add_argument("--solve", action="store_true", help="only solve again from touches.json")
    p.add_argument("--touches", type=int, default=20)
    p.add_argument("--tilt", type=float, default=20.0, help="biggest tilt off straight down, deg")
    p.add_argument("--min-tilt", type=float, default=0.0)
    p.add_argument("--roll", type=float, default=30.0, help="turn about the tool's axis, +- deg")
    p.add_argument("--reach", type=float, default=0.03, help="touches within this of the first one, m")
    p.add_argument("--force", type=float, default=6.0, help="a force change of this much is a contact, N")
    p.add_argument("--step", type=float, default=0.0005, help="the coarse step down, m (the fine one is a fifth)")
    p.add_argument("--first-drop", type=float, default=0.03, help="the first touch goes down at most this far, m")
    p.add_argument("--clearance", type=float, default=0.012, help="each touch starts this far above the surface, m")
    p.add_argument("--margin", type=float, default=0.006, help="and ends at most this far below where expected, m")
    p.add_argument("--workspace", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    p.add_argument("--speed", type=float, default=0.03, help="between touches, m/s")
    p.add_argument("--touch-speed", type=float, default=0.005, help="the steps down, m/s")
    p.add_argument("--acceleration", type=float, default=0.2)
    p.add_argument("--add", action="store_true", help="keep the touches of an earlier run (board and block unchanged)")
    p.add_argument("--settle", type=float, default=0.5)
    p.add_argument("--move-timeout", type=float, default=20.0, help="a move unanswered for this long is sent again, s")
    p.add_argument("--keep-gripper", action="store_true", help="don't close the gripper first")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    n, d = load_plane(args)
    path = DATA / "calib" / "tool" / "touches.json"
    if args.solve:
        if not path.exists():
            print(f"no {path}")
            return 1
        touches = json.loads(path.read_text())
    else:
        touches = run(args, n, d)
    return report(touches, n, d, args) if touches else 1


if __name__ == "__main__":
    sys.exit(main())
