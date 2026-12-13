"""The ring: taken by its wall and lifted, and put over a carrier's four planets by touch (the search itself and
its simulations are in scripts/ring_search.py)."""

import math
import time
from dataclasses import replace

import numpy as np
from cell_api import CellError

from assembly.auto import ask
from assembly.gears import gear_policy
from forgis_team.calibration import quat_to_matrix

CLOSED_WIDTH = 0.015  # what the gripper reports with these fingers closed, m
RING_HEIGHT = 0.016


def ring_pick(cell, cal, args, ring: dict, centre, others, quat, start, place=None) -> str:
    """A ring taken by its wall and lifted: one finger inside, one outside, as a hand takes a cup by its rim.
    The wrist is not turned: the fingers open along one of the tool's axes (--finger-axis), so the wall is taken
    where it crosses that axis, on the side with more room around it. Open fingers down to the table by force
    (or to its known height), 1.5 mm up, closed on the wall, lifted, checked; then put back down where it was.
    ring: {"od", "id", "kit"} in m; centre: its axis and top, base frame; others: [(x, y, diameter)] of the other
    parts; place: a carrier's centre (see ring_place): the lifted ring is put on it instead of back down."""
    axis = quat_to_matrix(quat)[:, 0 if args.finger_axis == "x" else 1][:2]
    axis = axis / np.linalg.norm(axis)
    wall = (ring["od"] - ring["id"]) / 2
    r_mid = (ring["od"] + ring["id"]) / 4
    open_width = CLOSED_WIDTH + wall + args.ring_clearance  # the reading that leaves half the clearance each side
    reach = wall / 2 + args.ring_clearance / 2 + 0.008  # from the wall's middle to a finger's far side
    middle = np.array(centre[:2], float)

    def room(sign):  # the free space around the two fingers on that side, m
        p = middle + sign * r_mid * axis
        return min((math.dist(p, o[:2]) - o[2] / 2 - reach for o in others), default=1.0)

    sides = sorted((1.0, -1.0), key=lambda k: math.dist(middle + k * r_mid * axis, start[:2]))  # the nearer first
    if args.ring_side:
        sides = [1.0 if args.ring_side == "+" else -1.0]
    sign = next((k for k in sides if room(k) > 0.005), max(sides, key=room))
    if place and args.ring_policy and sign < 0:
        # the learned ring policy (deploy/ring_main.py) holds the ring with the fingers on the tool's +x side of
        # its axis (its controlled frame's +y): that side is taken with the wrist turned half a turn
        quat = list(_turned(quat, 180.0))
        axis, sign = -axis, 1.0
        print("  (the ring policy holds the ring on the tool's +x side: taken with the wrist turned 180 deg)")
    if room(sign) <= 0.005:
        print(
            f"  NOTE: another part is {room(sign) * 1000:.0f} mm from where the fingers come down. Move it away first."
        )
    point = np.array([*(middle + sign * r_mid * axis), centre[2]])
    bottom = centre[2] - RING_HEIGHT  # what the ring lies on
    above = cal.tcp_for_tip(point + [0.0, 0.0, args.above], quat)
    near = cal.tcp_for_tip(point + [0.0, 0.0, 0.005], quat)
    down = cal.tcp_for_tip([point[0], point[1], bottom], quat)
    print(
        f"  the {ring['kit']} ring: wall {wall * 1000:.0f} mm, taken at its middle, {r_mid * 1000:.1f} mm from its "
        f"axis along the tool's {'+' if sign > 0 else '-'}{args.finger_axis} (room {min(room(sign), 0.099) * 1000:.0f} mm)\n"
        f"  1. fingers open to {open_width * 1000:.0f} mm ({(open_width - CLOSED_WIDTH) * 1000:.0f} mm between them)\n"
        f"  2. the tool (TCP) above the wall: {[round(float(v), 4) for v in above[:3]]} m\n"
        f"  3. down by force to the table: about z {down[2]:.4f} m, never below {down[2] - 0.003:.4f}\n"
        f"  4. 1.5 mm up, fingers closed on the wall with {args.ring_force:.0f} N\n"
        f"  5. lifted {args.ring_lift * 100:.0f} cm, the grip checked; then "
        + ("carried onto the carrier" if place else "put back down")
    )
    if args.plan_only:
        return "plan only"
    if ask("  Someone at the emergency stop? Type yes to take the ring: ").strip().lower() != "yes":
        return "not started"

    def move(pose, speed=None):
        cell.move_l(list(pose), speed=speed or args.speed, acceleration=args.acceleration)

    def away(open_first=False):  # up from the ring, fingers closed again (the next photo's mask expects them so)
        if open_first:
            cell.gripper_move(open_width, 40.0)
        move(above)
        cell.gripper_move(0.0, 15.0)

    policy = gear_policy(cell, args, down[2])
    from scripts.gear_grasp.cell_helpers import tare_wrench  # gear_policy put the repository on the path

    got = cell.gripper_move(open_width, 40.0)
    if abs(float(got.get("width", open_width)) - open_width) > 0.004:
        return f"not started: the fingers did not open ({float(got.get('width', 0)) * 1000:.1f} mm)"
    move([*above[:2], max(start[2], above[2]), *above[3:]])
    move(above)
    answer = ask("  Look: one finger inside the ring and one outside, the wall between them? Enter = down, n = no: ")
    if answer.strip().lower() == "n":
        cell.gripper_move(0.0, 15.0)
        return (
            "not across the wall: nothing taken (fingers along the wall: --finger-axis y; off to a side: a new photo)"
        )
    move(near)
    baseline, _ = tare_wrench(cell, samples=5, delay_s=0.02)
    touch = policy._run_force_touchdown(down, near[2], down[2] - 0.003, baseline)
    if touch["contact"] and touch["z_contact"] > down[2] + 0.008:  # stopped on the ring's top, not on the table
        away()
        return (
            f"a finger came down on the ring's rim ({(touch['z_contact'] - down[2]) * 1000:.0f} mm above the "
            "table): nothing taken. A new photo, or a wider --ring-clearance"
        )
    if touch["contact"]:
        policy._safe_backoff_z(0.0015, baseline, "Ring backoff")
    else:
        # open, this gripper's fingertips are higher than closed (they swing on their links), so the table may
        # not be felt down to the limit. The fingers are across the wall all the same: taken at the table's known
        # height, 1.5 mm up, where the tips coming down as they close do not press on the table
        print("      Table not felt (open fingertips are higher): closing at its known height")
        move([*down[:2], down[2] + 0.0015, *down[3:]], speed=0.01)
    got = cell.gripper_move(0.0, args.ring_force)
    time.sleep(0.3)
    width = float(cell.gripper_state().get("width", got.get("width", 0.0)))
    if width < CLOSED_WIDTH + 0.004:
        away()
        return f"the fingers closed on nothing ({width * 1000:.1f} mm): the wall was not between them"
    print(f"      Fingers on the wall: {width * 1000:.1f} mm ({(width - CLOSED_WIDTH) * 1000:.0f} mm between them)")
    grasp = list(cell.state()["tcp_pose"])
    move([grasp[0], grasp[1], grasp[2] + args.ring_lift, *grasp[3:]])
    time.sleep(0.3)
    after = float(cell.gripper_state().get("width", 0.0))

    def back():
        """The ring put back where it was taken, by force, slowly: a ring that turned in the fingers hangs lower
        on a side than when it was taken."""
        low = [*grasp[:2], grasp[2] + 0.001, *grasp[3:]]
        move([*grasp[:2], grasp[2] + 0.025, *grasp[3:]])
        time.sleep(0.15)
        baseline, _ = tare_wrench(cell, samples=5, delay_s=0.02)
        before, policy.cfg.touchdown_force_n = policy.cfg.touchdown_force_n, 3.0
        try:
            policy._run_force_touchdown(low, grasp[2] + 0.025, low[2], baseline)
        except RuntimeError as e:
            if "aborted: the arm stopped" not in str(e):
                raise
        finally:
            policy.cfg.touchdown_force_n = before
        away(open_first=True)

    if after < CLOSED_WIDTH + 0.004 or after < width - 0.003:
        if after >= CLOSED_WIDTH + 0.004:  # still between the fingers, by less: not carried, not left in the air
            back()
        return f"slipped at the lift (fingers {width * 1000:.1f} -> {after * 1000:.1f} mm): try a higher --ring-force"
    print(f"      Lifted {args.ring_lift * 100:.0f} cm, still held ({after * 1000:.1f} mm)")
    failed = ""
    if place and args.ring_policy:
        status = ring_by_policy(cell, cal, args, ring, grasp, sign * axis, place, width)
        if status == "success":
            return status
        print(f"      Ring policy: {status}. The search by touch carries on")
        here = cell.state()["tcp_pose"]
        move([*here[:2], max(here[2], grasp[2] + args.ring_lift), *here[3:]], speed=0.03)
    if place:
        rise = place["plate"] - bottom
        try:
            status = ring_place(cell, cal, args, policy, ring, grasp, sign * axis, quat, width, open_width, rise, place)
        except (CellError, RuntimeError) as e:
            still_held = float(cell.gripper_state().get("width", 0.0)) >= CLOSED_WIDTH + 0.004
            if cell.state().get("mode") != "ready" or not still_held:
                raise
            # something went wrong with the ring in the fingers and the arm ready (ring_place lifted it clear):
            # the ring goes back to where it was, it is not left in the air for someone to take
            print(f"      {e}: the ring goes back to where it was")
            status, failed = "back", f" after: {e}"
        if status != "back":
            return status
        move([grasp[0], grasp[1], grasp[2] + args.ring_lift, *grasp[3:]])
    else:
        ask("  The ring is in the air. Look how it hangs. Enter to put it back down: ")
    back()
    return f"put back down{failed}" if place else "success"


def _turned(quat, degrees):
    """The tool's orientation (x, y, z, w) turned about the vertical."""
    h = math.radians(degrees) / 2
    a = np.array([0.0, 0.0, math.sin(h), math.cos(h)])
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = np.asarray(quat, float)
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


POLICY_RADIUS = 0.060  # the ring policy's pinch point from the ring's axis (deploy/ring_main.py RingCfg): the 130 kit
POLICY_ABOVE = 0.030  # the fingertips' ends this far over the planets' top to start (its TCP 25-45 mm, 5 mm higher)
SEAT_BELOW_TOPS = 0.0165  # the ring seated: its bottom this far below the planets' top


def ring_by_policy(cell, cal, args, ring, grasp, direction, place, width) -> str:
    """The held ring put over the planets by the learned ring policy (deploy/ring_main.py: nominal controller +
    residual policy -> md admittance -> IK -> servo). Its start, as in training: the fingers' side over the middle
    of a gap between two planets (the wrist turned the least way), the ring's axis over the carrier's, the
    fingertips POLICY_ABOVE over the planets' top. It lets the ring go itself once it is down between the teeth.
    Returns "success" (let go, the fingers up and closed), or why not (the ring still held, where it is)."""
    import sys
    from pathlib import Path

    from forgis_team.kit import KITS

    kit = KITS[place["carrier"]["kit"]]
    r_mid = (ring["od"] + ring["id"]) / 4
    if abs(r_mid - POLICY_RADIUS) > 0.002:
        return f"not tried: it was trained on the 130 ring (taken {POLICY_RADIUS * 1000:.0f} mm from its axis), this is the {kit.size}"
    centre = np.array(place["base"][:2], float)
    now = math.degrees(math.atan2(direction[1], direction[0]))
    gap = place["carrier"]["yaw"] + 45.0  # the middle of a gap between two planets
    turn = min(((gap + 90.0 * k - now + 180.0) % 360.0 - 180.0 for k in range(4)), key=abs)
    heading = math.radians(now + turn)
    along = np.array([math.cos(heading), math.sin(heading)])  # from the carrier's axis to the fingers
    tops = place["plate"] + SEAT_BELOW_TOPS  # the planets' top
    quat = list(_turned(grasp[3:], turn))
    tip = [*(centre + r_mid * along), tops + POLICY_ABOVE]
    start = cal.tcp_for_tip(tip, quat)
    high = list(start)
    high[2] = max(float(cell.state()["tcp_pose"][2]), start[2] + 0.03)
    print(
        f"  Ring policy: the fingers' side over a gap ({now + turn:.0f} deg from the carrier's axis, the wrist turned "
        f"{turn:+.0f} deg), the planets' top at z {tops:.4f} m, the fingertips {POLICY_ABOVE * 1000:.0f} mm over it"
    )
    if args.plan_only:
        return "plan only"
    cell.move_l(list(high), speed=args.speed, acceleration=args.acceleration)
    cell.move_l(list(start), speed=0.03, acceleration=args.acceleration)
    time.sleep(0.5)  # still, for its tare

    deploy = Path(__file__).resolve().parents[2] / "deploy"
    if str(deploy) not in sys.path:
        sys.path.insert(0, str(deploy))
    import ring_main

    argv = [
        "--centre", f"{centre[0]:.5f}", f"{centre[1]:.5f}", f"{tops:.5f}",
        "--kit-yaw-deg", f"{gap:.2f}",
        "--checkpoint", str(Path(args.ring_policy).resolve()),
        "--rate-hz", f"{args.ring_policy_hz:g}",
        "--seconds", f"{args.ring_policy_seconds:g}",
        "--yes",
    ]  # fmt: skip
    print("  Ring policy: deploy/ring_main.py " + " ".join(argv))
    try:
        ring_main.main(argv)
    except Exception as e:  # noqa: BLE001 - a missing package, a refused start: the search by touch instead
        return f"stopped: {e!r}"
    opened = float(cell.gripper_state().get("width", 0.0))
    if opened < width + 0.010:
        return f"the ring was not let go (fingers {opened * 1000:.0f} mm)"
    here = cell.state()["tcp_pose"]
    cell.move_l([*here[:2], here[2] + 0.06, *here[3:]], speed=0.03, acceleration=args.acceleration)
    cell.gripper_move(0.0, 15.0)
    print(f"      Ring policy: the ring let go between the planets' teeth (fingers {opened * 1000:.0f} mm), up 6 cm")
    return "success"


def ring_place(cell, cal, args, policy, ring, grasp, direction, quat, width, open_width, rise, place) -> str:
    """The held ring put over a carrier's four planets. Its teeth must go down between the teeth of all four at
    once: that needs its axis right within a few tenths of a millimetre, which no photo gives. It is measured by
    touch, with the ring itself (ring_search.py: the search, and its simulations):
    - the ring stays firmly in the fingers all the time, and is lifted clear before every move;
    - how it hangs in the fingers and where the planets' tops are: its wall on each planet in turn;
    - tilted towards one planet and pushed into it, its teeth meet that planet's body: how far it can be pushed
      and still go down is an edge, and the carrier's axis is in the middle between two opposite planets' edges;
    - there, level, it goes down between all four, to the plate. What makes no sense when felt is felt again.
    The fingers open only once the ring is well down between the teeth of all four. Then, closed, they touch its
    rim above the four planets: how high it is all round; pressed down there if a side is still high.
    grasp: the tool's pose when it took the ring; direction: from the ring's axis to the fingers then (unit, base
    frame); rise: how much higher the carrier's plate is than what the ring lay on;
    place: {"base": the carrier's axis, "plate": its plate's height, "carrier": {"yaw", "kit", "sun"}}.
    Returns "success", "back" (not in: lifted again, to be put back where it was), or what is wrong."""
    from ring_search import Gear, Policy, Spent, fit_ring

    from forgis_team.kit import KITS
    from scripts.gear_grasp.cell_helpers import quat_multiply_xyzw, read_wrench_delta, tare_wrench

    kit = KITS[place["carrier"]["kit"]]
    gear = Gear.of(kit.ring_teeth, kit.ring_id, kit.peg_r, kit.gear_d, max(kit.ring_od, ring["od"] * 1000))
    pol = replace(Policy.load(), touch=args.ring_touch, seat=args.ring_seat, push=args.ring_push)
    centre = np.array(place["base"][:2], float)
    r_mid = (ring["od"] + ring["id"]) / 4
    now = math.degrees(math.atan2(direction[1], direction[0]))
    between = [place["carrier"]["yaw"] + 45.0 + 90.0 * k for k in range(4)]
    turn = min(((a - now + 180.0) % 360.0 - 180.0 for a in between), key=abs)  # the smallest turn of the wrist
    heading = math.radians(now + turn)  # where the fingers are, seen from the carrier's axis
    along = np.array([math.cos(heading), math.sin(heading)])  # r: towards the fingers
    across = np.array([-along[1], along[0]])  # t
    # the ring as it was taken: the middle of its bottom, and the tool from there
    tip = cal.tip_in_base(grasp)
    origin = np.array([*(tip[:2] - r_mid * np.asarray(direction[:2], float)), tip[2] - 0.0015])
    arm = np.asarray(grasp[:3], float) - origin
    tops = origin[2] + rise + gear.depth / 1000  # the ring's bottom on the planets' teeth: expected here
    travel = max(grasp[2] + args.ring_lift, grasp[2] + rise + 0.05)

    def about(axis, degrees):
        half = math.radians(degrees) / 2
        return [*(math.sin(half) * np.asarray(axis, float)), math.cos(half)]

    def pose(r, t, turned, lean, side, h):
        """The tool's pose with the ring's axis r, t mm from the carrier's, the ring turned `turned` deg more
        about it, its fingers' side `lean` deg low and its +t side `side` deg low, its bottom's middle h mm
        above where the planets' tops are expected."""
        q = about([0.0, 0.0, 1.0], turn + turned)
        low = lean * along + side * across  # the way the ring leans
        if np.linalg.norm(low) > 1e-9:
            q = quat_multiply_xyzw(about([-low[1], low[0], 0.0] / np.linalg.norm(low), np.linalg.norm(low)), q)
        r, t = r + args.ring_offset[0], t + args.ring_offset[1]  # where earlier runs found the axis to be
        middle = centre + (r * along + t * across) / 1000
        position = np.array([middle[0], middle[1], tops + h / 1000]) + quat_to_matrix(q) @ arm
        return [*(float(v) for v in position), *(float(v) for v in quat_multiply_xyzw(q, grasp[3:]))]

    def go(target, speed=None):
        """There, and checked: a move of a millimetre may not be made at all. Then from 3 mm higher, once more."""
        here = cell.state()["tcp_pose"]
        if math.dist(here[:3], target[:3]) < 0.0002 and abs(float(np.dot(here[3:], target[3:]))) > 0.9999999:
            return  # already there: a move of nothing costs seconds
        for _ in range(2):
            try:
                cell.move_l(list(target), speed=speed or args.ring_speed, acceleration=args.ring_acceleration)
            except CellError as e:
                if "aborted: the arm stopped" not in str(e):
                    raise
            here = cell.state()["tcp_pose"]
            off = math.dist(here[:3], target[:3])
            angle = 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(here[3:], target[3:]))))))
            if off < 0.0008 and angle < 0.15:
                return
            try:
                cell.move_l([here[0], here[1], here[2] + 0.003, *here[3:]], speed=args.speed)
            except CellError as e:
                if "aborted: the arm stopped" not in str(e):
                    raise
        print(f"      (the arm is {off * 1000:.1f} mm and {angle:.1f} deg from where it was sent)")

    last = None  # the last touch: r, t, turned, lean, side, the height it ended at, and the height above which
    # nothing is in the way there (where the search began the touches at that place)
    baseline = None  # the wrench with the ring in the air, where it was last lifted clear

    def probe(r, t, turned, lean, side, top, floor, force, on):
        """One touch, as ring_search.fit_ring asks for it. Before it moves sideways or leans differently the ring
        goes straight up: out of any teeth (to where the touches at the last place began), not higher than needed.
        Then down by force all the way, slowly, so that a contact higher than expected is a stop and not a push.
        on, or the same place again: it goes on from where the search says, between the same teeth, without
        leaving them; then the force is counted from the wrench in the air, and is 0.5 N more than what the last
        stop left if that is more (never over 1 N more than asked)."""
        nonlocal last, baseline
        if args.until is not None and time.monotonic() > args.until - 40.0:
            raise Spent("the run's time is nearly over (--auto-time): no more touches")  # (40 s: to put it back)
        here = (r, t, turned, lean, side)
        again = last is not None and all(abs(a - b) < 1e-6 for a, b in zip(here, last[:5])) and top <= last[6]
        if last is not None and (on or again):
            # on from where the last touch ended, or the same place again from a little higher (is it still
            # in?): only up to there, between the same teeth. The force counted from the air; if the last stop
            # left about that much, a little more, but never over 1 N more than asked (pressed harder, the ring
            # turns in the fingers on a far planet)
            felt_from, out = top, last[6]
            go(pose(*here, top))
            limit = min(max(force, float(read_wrench_delta(cell, baseline)["abs_dfz"]) + 0.5), force + 1.0)
        else:
            felt_from = out = top + 2.5  # (where the search begins a touch, nothing is in the way)
            if last is not None:
                # up only as far as needed: out of any teeth (where the last place's touches began), above
                # where this one begins, and 3 mm more if it leans another way (its low side sweeps round)
                swing = math.hypot(lean - last[3], side - last[4])
                felt_from = max(felt_from + (3.0 if swing > 2.0 else 0.0), last[6])
                go(pose(*last[:5], felt_from))
            go(pose(*here, felt_from))
            time.sleep(0.1)
            baseline, _ = tare_wrench(cell, samples=5, delay_s=0.02)
            limit = force
        target = pose(r, t, turned, lean, side, floor)
        cfg = policy.cfg
        before, slow = cfg.touchdown_force_n, cfg.speed_touchdown_m_s

        def down(speed, newtons):
            cfg.touchdown_force_n, cfg.speed_touchdown_m_s = newtons, speed
            try:
                return bool(policy._run_force_touchdown(target, target[2], target[2], baseline)["contact"])
            except RuntimeError as e:
                if "aborted: the arm stopped" not in str(e):  # (a move of a millimetre may not be made at all)
                    raise
                return False

        try:
            # felt all the way down, slowly: the ring settles a little differently in the fingers each time it is
            # lifted and may meet a planet higher than expected (a fast first descent knocked the carrier away)
            stopped = down(args.ring_touch_speed, limit)
        finally:
            cfg.touchdown_force_n, cfg.speed_touchdown_m_s = before, slow
        h = floor + (float(cell.state()["tcp_pose"][2]) - target[2]) * 1000
        last = (*here, h, out)
        if args.ring_trace:
            print(
                f"        r {r:+.2f} t {t:+.2f} mm, turned {turned:+.2f}, leaning {lean:+.1f} {side:+.1f} deg, "
                f"{limit:.1f} N, {'on from' if on else 'from'} {top:+.1f}: "
                f"{'stopped at' if stopped else 'free down to'} {h:+.2f} mm"
            )
        return h, stopped

    print(
        f"  onto the {kit.size} carrier at x {centre[0]:.4f}  y {centre[1]:.4f}: the wrist turns {turn:+.0f} deg, the "
        f"fingers come down at {math.degrees(heading) % 360:.0f} deg from its axis, between two planets (theirs are "
        f"at {place['carrier']['yaw']:.0f} deg and every 90)\n"
        f"  the ring stays in the fingers; tilted {pol.tilt1:.0f} deg towards each planet in turn it touches with "
        f"{pol.touch:.0f} N: how it hangs, where the planets' tops are, how far it can be pushed into each planet "
        f"(about 55 touches, 3 to 4 minutes); then level, down between all four. If what it feels makes no sense "
        f"it starts over, up to {pol.passes} times and {pol.budget} touches. The fingers open only when it is in"
    )
    if ring["kit"] != kit.size:
        print(f"  NOTE: a {ring['kit']} ring onto a {kit.size} carrier.")
    if ask("  Enter to carry the ring there, n to put it back down: ").strip().lower() == "n":
        return "back"
    carry = max(args.speed, args.ring_speed)
    go([grasp[0], grasp[1], travel, *grasp[3:]], carry)
    over = pose(0.0, 0.0, 0.0, 0.0, 0.0, pol.above)
    go([over[0], over[1], travel, *over[3:]], carry)
    go(over)

    def up():  # straight up, out of the teeth, to where the ring is carried
        here = cell.state()["tcp_pose"]
        go([here[0], here[1], travel, *here[3:]])

    try:
        fit = fit_ring(probe, gear, pol)
    except (CellError, RuntimeError):
        if cell.state().get("mode") == "ready":
            up()
        raise
    held = float(cell.gripper_state().get("width", 0.0))
    if held < CLOSED_WIDTH + 0.004:
        up()
        return f"the ring is no longer in the fingers ({held * 1000:.1f} mm) after {fit.touches} touches"
    if fit.status not in ("seated", "in"):
        why = {
            "reference": "the ring's wall was not felt on the four planets where they should be",
            "edges": "how far the ring can be pushed into each planet was not found",
            "level": "each planet took the ring alone, but not all four together",
        }.get(fit.status, fit.status)
        print(f"      NOT IN after {fit.touches} touches: {why}. The ring goes back to where it was")
        up()
        return "back"
    down = -fit.height
    print(
        f"      IN after {fit.touches} touches: the ring is {down:.1f} mm down between the planets (its height is "
        f"{gear.depth:.0f}), held level. Only now the fingers open"
    )
    cell.gripper_move(open_width, 40.0)  # all four planets' teeth hold it: it cannot slide
    time.sleep(0.3)
    up()
    cell.gripper_move(0.0, 15.0)

    # Where the ring is now: where the fingers held it when it went in. Not where the photo saw the carrier: felt
    # for minutes, the carrier may have slid on the table (13 December: 8 mm, and the rim was then touched beside
    # the ring). Heights from a planet's top, touched first with the same closed fingers: a seated ring's top is
    # as high.
    q_level = [float(v) for v in quat_multiply_xyzw(about([0.0, 0.0, 1.0], turn), grasp[3:])]
    r_in, t_in = fit.pose[0] + args.ring_offset[0], fit.pose[1] + args.ring_offset[1]
    middle = centre + (r_in * along + t_in * across) / 1000
    spokes = [math.radians(place["carrier"]["yaw"] + 90.0 * k) for k in range(4)]

    def feel(radius, a, top, floor, force):
        """The closed fingers' tip down onto the point `radius` (m) from the ring's axis at angle a, by force,
        from height `top` to `floor` (m, base frame). Returns the height it stops at, or None: nothing there."""
        xy = middle + radius * np.array([math.cos(a), math.sin(a)])
        target = cal.tcp_for_tip([xy[0], xy[1], floor], q_level)
        z0 = cal.tcp_for_tip([xy[0], xy[1], top], q_level)[2]
        go([target[0], target[1], z0, *target[3:]])
        time.sleep(0.15)
        baseline, _ = tare_wrench(cell, samples=5, delay_s=0.02)
        before, policy.cfg.touchdown_force_n = policy.cfg.touchdown_force_n, force
        try:
            touch = policy._run_force_touchdown(target, z0, target[2], baseline)
        finally:
            policy.cfg.touchdown_force_n = before
        z = float(cell.state()["tcp_pose"][2])
        go([target[0], target[1], z0, *target[3:]])
        return floor + z - target[2] if touch["contact"] else None

    def done(status):
        go([cell.state()["tcp_pose"][0], cell.state()["tcp_pose"][1], travel, *q_level])
        return status

    if math.hypot(r_in, t_in) > 3.0:
        print(
            f"      (the ring went in {math.hypot(r_in, t_in):.1f} mm from where the photo saw the carrier's axis: "
            f"its rim is touched there)"
        )
    # a planet's top: 10 mm from its peg towards the carrier's axis, on its body (the sun's top is as high)
    unchecked = "the ring is in the teeth of all four planets; its rim could not be touched to see that it is level"
    level = None
    if args.until is not None and time.monotonic() > args.until - 40.0:
        return done("the ring is in the teeth of all four planets; no time left to touch its rim")
    for a in (spokes[0], spokes[2]):
        if level is None:
            level = feel((kit.peg_r - 10.0) / 1000, a, tops + 0.014, tops - 0.008, args.ring_press)
    if level is None:
        print("      No planet's top felt where the ring went in: its rim is not touched")
        return done(unchecked)
    print(f"      A planet's top, touched with the closed fingers: {(level - tops) * 1000:+.1f} mm from expected")

    force, high = args.ring_press, []
    for n in range(args.ring_rounds):
        if args.until is not None and time.monotonic() > args.until - 30.0:
            return done("the ring is in the teeth of all four planets; no time left to touch its rim all round")
        # (a ring in the teeth is at most 10 mm higher than the planets)
        last_high, felt = high, [feel(r_mid, a, level + 0.013, level - 0.003, force) for a in spokes]
        if None in felt:
            print(f"      Rim not felt over {felt.count(None)} of the four planets, down to 3 mm below their tops")
            return done(unchecked)
        high = [(z - level) * 1000 for z in felt]
        print(
            f"      Rim, round {n + 1} ({force:.0f} N): "
            + ", ".join(f"{h:+.1f}" for h in high)
            + " mm above the planets' tops, over the four planets"
        )
        if max(high) - min(high) < 1.5 and max(high) < 2.5:
            return done("success")
        if last_high and sum(high) > sum(last_high) - 1.0:  # nothing went down: harder
            force = min(force + 3.0, args.ring_press_max)
    return done(f"the ring is in the teeth, but {max(high):.0f} mm high on a side after {args.ring_rounds} rounds")
