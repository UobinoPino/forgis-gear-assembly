"""The whole chain tried on the robot from one laptop: observation pose -> photo -> parts found in the image ->
their place in the robot's base frame -> the fingers' tip sent above one of them. A test, not the team's pipeline.

python scripts/try_pipeline.py --z 0.016                    # from where the arm is now
python scripts/try_pipeline.py --z 0.016 --go               # first to the saved observation pose (observe_pose.py)
python scripts/try_pipeline.py --z 0.016 --sam3             # the parts found by SAM 3 (scripts/localization)
python scripts/try_pipeline.py --yolo                       # the parts found by YOLO on the orthophoto (vision-yolo)
python scripts/try_pipeline.py --z 0.016 --yolo --raw --weights runs/gears_v1/weights/old/best.pt   # the first model
python scripts/try_pipeline.py --z 0.016 --json x_sam3.json --state frames/x.json    # SAM 3's saved detections

--sam3 needs torch, transformers and pillow, and the model facebook/sam3 from Hugging Face (see localization.py);
about 40 s on a CPU, the arm staying still meanwhile. --yolo needs ultralytics (pip install ultralytics) and the
trained weights: by default models/gears_ortho_v5.pt, else the newest runs/*/weights/best.pt; a second or two on a
CPU. --yolo is the team's model on orthophotos (forgis_team.world): the photo is rectified onto the table first, and
every part comes with its position, its top's height, its colour and kit, so --z is not needed. found.jpg is then
the orthophoto. --yolo --raw is the first model, on the photo as it is (it needs --z).

The parts are found here by colour alone (a stand-in for the segmentation): strongly coloured blobs on the pale
table, away from the image's border and from the bottom of the image, where the gripper is. The photo with the blobs
numbered is saved in data/try/found.jpg: open it to see what each number is. --z: the height (base frame, m) of the
parts' top face: the table (about 0.004 m here) plus the part's thickness. Then you choose a number and, after "yes"
(someone at the emergency stop), the tip goes --above (5 cm) over that part; Enter brings the arm back.

Pick and place: after the part's number the script asks a second number, where to put it (Enter alone = only point).
With a second number the teammate's inside-out pick and place runs (scripts/gear_grasp, from branch gear_grasp,
unchanged): closed fingers down into the first part's bore until the wrist feels the table, fingers opened until they
hold, lift, over the second part, down until contact, release, up. At that last contact the arm lifts at once until
the force is gone (--unload), so it never waits pressed on a part (that ends in a protective stop). Its plan is
printed first and nothing moves before "yes". After the cycle the arm goes back to where it started, and Enter takes
a new photo for the next part. --place-z: the height of the top of the place (default: --z); --step-confirm asks "go"
before every step; --plan-only prints the plan and moves nothing.

The sun: with --yolo each carrier whose pegs or planets are seen also gives a place "centre of the carrier" (its
axis fitted to them, a magenta cross in found.jpg). Placed there, a gear that stops on the planets' teeth instead of
the plate (16 mm higher) is let go a little (the fingers stay in its bore: it lies flat by its weight and can centre
itself), pushed down gently with the fingers' taper, and if still high held lightly, turned a few degrees and let
go again (--mesh-tries, --mesh-step, --mesh-loosen, --mesh-force, --mesh-side), until it drops in; only then it is
released.

The ring: a part the detector calls a ring is taken by its wall (one finger inside, one outside), lifted, and, if a
carrier's centre is given as its place, put over that carrier's planets (ring_place below; the search for the fit
and its simulations are in ring_search.py). --ring-trace prints every touch of that search.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from calibrate_camera import still
from cell_api import CellError

from forgis_team import DATA, ROOT, CellConfig
from forgis_team.calibration import Calibration, observe_pose, quat_to_matrix, straight_down

CLOSED_WIDTH = 0.015  # what the gripper reports with these fingers closed, m
RING_HEIGHT = 0.016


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


def yolo_weights(path: Path | None) -> Path | None:
    """The given weights, else the team's default (models/gears_ortho_v5.pt, from branch vision-yolo), else the
    newest runs/*/weights/best.pt."""
    if path:
        return path if path.exists() else None
    default = ROOT / "models" / "gears_ortho_v5.pt"
    if default.exists():
        return default
    found = sorted(ROOT.glob("runs/*/weights/best.pt"), key=lambda f: f.stat().st_mtime)
    found = found or sorted(ROOT.glob("models/*.pt"))
    return found[-1] if found else None


def yolo_parts(image: np.ndarray, weights: Path, imgsz: int, conf: float) -> list[dict]:
    """The detector's boxes (as forgis_team.parts.PartsDetector on vision-yolo), most confident first."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    boxes = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0].boxes
    rows = zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int), boxes.conf.cpu().numpy())
    found = []
    for (x0, y0, x1, y1), c, score in sorted(rows, key=lambda r: -r[2]):
        found.append(
            {
                "id": len(found) + 1,
                "label": f"{model.names[int(c)]} {score:.2f}",
                "score": float(score),
                "center": {"x": float(x0 + x1) / 2, "y": float(y0 + y1) / 2},
                "bbox": [float(x0), float(y0), float(x1), float(y1)],
            }
        )
    return found


def gear_policy(cell, args, table_tcp_z: float):
    """The teammate's InsideGearPolicy (branch gear_grasp), set up as its own command line does."""
    import types

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from scripts.gear_grasp.gear_pick_place import InsideGearPolicy, PolicyConfig
    except ImportError as e:
        if e.name != "grasp_helpers":
            raise
        # its helper plugin is not on this computer: the two functions the policy takes from it
        helpers = types.ModuleType("grasp_helpers")

        def verify_grasp(read, empty_closed, open_cmd, tol_frac=0.02):
            width = float(read())
            margin = abs(float(empty_closed) - width)
            return {"grasped": margin > tol_frac * abs(empty_closed - open_cmd), "q_grip": width, "margin": margin}

        helpers.verify_grasp = verify_grasp
        helpers.plan_wrist_yaw = lambda **_: {"prewind_rad": 0.0, "needs_regrasp": False}
        sys.modules["grasp_helpers"] = helpers
        from scripts.gear_grasp.gear_pick_place import InsideGearPolicy, PolicyConfig

    class Gentle(InsideGearPolicy):
        """The same cycle, but the arm never stays pressed on a part: at the contact it lifts at once until the
        force is gone, before anything else (a question to the operator, the fingers). Staying pressed is what
        ends in a protective stop."""

        def _run_force_touchdown(self, target_pose, z_start, z_floor, baseline):
            result = super()._run_force_touchdown(target_pose, z_start, z_floor, baseline)
            mode = self.cell.state().get("mode")
            if mode != "ready":
                raise RuntimeError(f"the robot is {mode!r} after the contact")
            if list(target_pose[:3]) != self.unload_at:  # the pick: its own lift follows at once, and the
                if result["contact"]:  # fingers must stay deep in the bore (they taper: held near the tip, it slips)
                    self.pick_contact_z = float(result["z_contact"])
                return result
            if self.seated_z is not None and result["contact"]:
                result = self.mesh(target_pose, z_start, z_floor, baseline, result)
            for _ in range(3):
                if not result["contact"] or read_wrench_delta(self.cell, baseline)["abs_dfz"] < args.unload_force:
                    break
                self._safe_backoff_z(args.unload, baseline, "Unload")
                time.sleep(0.1)
            return result

        def let_go(self):
            """The fingers closed at once, here, before any lift: firmly, and checked."""
            for force in (args.release_force, 2 * args.release_force):
                width = float(self.cell.gripper_move(0.0, force).get("width", 0.0))
                time.sleep(0.2)
                width = float(self.cell.gripper_state().get("width", width))
                if width < 0.019:  # closed (15 mm): clear of the 22 mm bore
                    print(f"      Fingers closed ({width * 1000:.1f} mm): the gear is let go")
                    return
                print(f"      Fingers still at {width * 1000:.1f} mm with {force:.0f} N: once more, harder")
            raise RuntimeError("the fingers do not close: they are wedged in the gear's bore")

        def mesh(self, target_pose, z_start, z_floor, baseline, result):
            """The sun among the planets: it stopped on their teeth, not on the plate. Held firmly it can neither
            lie flat nor centre itself, so, as a hand does: let it go a little (the fingers stay in the bore, it
            lies on the planets by its weight), push it down gently with the fingers' taper, and if it is still
            high hold it lightly, turn it a few degrees (a planet it has entered turns with it) and let go again.
            Wider turns each time, then also 1 mm to each side. Not seated at the end: held again, not released."""
            if self.pick_contact_z is not None and self.seat_rise is not None:
                # in place, the tool is as high above the plate as it was above the table when it took the gear
                self.seated_z = self.pick_contact_z + self.seat_rise + args.mesh_margin
                print(
                    f"      In place means the tool below Z={self.seated_z * 1000:.2f} mm (it took the gear at "
                    f"{self.pick_contact_z * 1000:.2f}, the plate is {self.seat_rise * 1000:.1f} mm higher)"
                )
                # and no push goes deeper than that: in place, the fingers stop by position, not by ramming the
                # gear (they taper: pressed hard into the bore they wedge in it and lift the gear out again)
                z_floor = max(z_floor, self.pick_contact_z + self.seat_rise - args.mesh_depth)
            held = float(self.cell.gripper_state().get("width", 0.027))
            loose = max(held - args.mesh_loosen, 0.0)
            x, y, quat = target_pose[0], target_pose[1], list(target_pose[3:7])
            sides = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]

            def ready():
                mode = self.cell.state().get("mode")
                if mode != "ready":
                    raise RuntimeError(f"the robot is {mode!r} after the contact")

            for n in range(args.mesh_tries):
                self.cell.gripper_move(loose, self.cfg.release_force_n)  # let go a little: it lies flat
                time.sleep(0.3)
                for _ in range(4):  # never start a guarded descent while pressed: its stop would come too early
                    if read_wrench_delta(self.cell, baseline)["abs_dfz"] < args.unload_force:
                        break
                    self._safe_backoff_z(0.0015, baseline, "Ease")
                    time.sleep(0.1)
                else:
                    raise RuntimeError("still pressed on the part after letting go and lifting 6 mm")
                dx, dy = sides[(n - 1) % 5] if n >= 2 else (0, 0)
                push = [x + dx * args.mesh_side, y + dy * args.mesh_side, target_pose[2], *quat]
                result = super()._run_force_touchdown(push, z_start, z_floor, baseline)  # push it down
                ready()
                here = self.cell.state()["tcp_pose"]
                if here[2] <= self.seated_z:
                    print(f"      Seated at try {n + 1}: Z={here[2] * 1000:.2f} mm (below {self.seated_z * 1000:.2f})")
                    self.let_go()
                    return {**result, "contact": True}
                angle = (n // 2 + 1) * args.mesh_step * (1 if n % 2 == 0 else -1)  # +s, -s, +2s, -2s, ...
                print(f"      Still on the teeth (Z={here[2] * 1000:.2f} mm): try {n + 1}, turning to {angle:+.0f} deg")
                self.cell.gripper_move(held + 0.004, args.mesh_force)  # hold it lightly
                time.sleep(0.2)
                quat = rotate_quat_about_base_z(target_pose[3:7], angle).tolist()
                here = self.cell.state()["tcp_pose"]
                try:
                    self.cell.move_l([*here[:3], *quat], speed=0.02)  # turn it where it lies
                except CellError as e:
                    if "aborted: the arm stopped" not in str(e):
                        raise
                ready()
            print("      [NOT SEATED] still on the planets' teeth: held again, not released")
            self.cell.gripper_move(held + 0.004, self.cfg.grasp_force_n)
            return {**result, "contact": False}

    from scripts.gear_grasp.cell_helpers import read_wrench_delta, rotate_quat_about_base_z

    config = PolicyConfig(
        grasp_mode=args.grasp_mode,
        force_pick_touchdown=True,  # down into the bore until the wrist feels the table, then 2 mm up
        touchdown_search_margin_m=0.020,
        pick_backoff_m=args.pick_backoff,
        touchdown_force_n=args.touch_force,
        speed_touchdown_m_s=args.touch_speed,
        relax_backoff_m=0.001,
        relax_retract_m=args.retract,
        step_confirm=args.step_confirm,
    )
    policy = Gentle(cell, config=config, calibration={"surface_z_m": table_tcp_z})
    policy.unload_at = policy.seated_z = policy.pick_contact_z = policy.seat_rise = None
    return policy


def pick_and_place(cell, cal, args, pick_point, place_point, quat, seated=None, rise=None) -> str:
    """One cycle: the tip into the part at pick_point, the part put down at place_point (tops, base frame).
    seated: for a sun, the tip's height below which it sits on the plate, not on the planets' teeth (a first
    guess); rise: how much higher the plate is than what the gear lies on now (the measure used once it is picked)."""
    pick = cal.tcp_for_tip(pick_point, quat)
    place = cal.tcp_for_tip(place_point, quat)
    table = cal.tcp_for_tip([pick_point[0], pick_point[1], args.table_z], quat)[2]
    policy = gear_policy(cell, args, table)
    policy.unload_at = list(place[:3])
    if seated is not None:
        policy.seated_z = cal.tcp_for_tip([place_point[0], place_point[1], seated], quat)[2]
        policy.seat_rise = rise
        print(
            f"  a sun: turned and tried again (up to {args.mesh_tries} times) until the tool is below z "
            f"{policy.seated_z:.4f} m"
        )
    policy.execute_cycle(pick, place, dry_run=True)  # prints the plan
    print(f"\n  the tool (TCP) with the tip on the table: z {table:.4f} m; it never goes more than 3 mm below")
    if args.plan_only:
        return "plan only"
    if input("  Someone at the emergency stop? Type yes to pick and place: ").strip().lower() != "yes":
        return "not started"
    return policy.execute_cycle(pick, place)["status"]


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
    if input("  Someone at the emergency stop? Type yes to take the ring: ").strip().lower() != "yes":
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
    answer = input("  Look: one finger inside the ring and one outside, the wall between them? Enter = down, n = no: ")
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
    if after < CLOSED_WIDTH + 0.004 or after < width - 0.003:
        return f"slipped at the lift (fingers {width * 1000:.1f} -> {after * 1000:.1f} mm): try a higher --ring-force"
    print(f"      Lifted {args.ring_lift * 100:.0f} cm, still held ({after * 1000:.1f} mm)")
    if place:
        rise = place["plate"] - bottom
        status = ring_place(cell, cal, args, policy, ring, grasp, sign * axis, quat, width, open_width, rise, place)
        if status != "back":
            return status
        move([grasp[0], grasp[1], grasp[2] + args.ring_lift, *grasp[3:]])
    else:
        input("  The ring is in the air. Look how it hangs. Enter to put it back down: ")
    move([*grasp[:2], grasp[2] + 0.004, *grasp[3:]])
    move([*grasp[:2], grasp[2] + 0.001, *grasp[3:]], speed=0.01)
    away(open_first=True)
    return "put back down" if place else "success"


def close_look(cell, cal, args, weights, start, centre, what: str) -> dict | None:
    """A second photo of one part (what: "carrier" or "ring") with the tool straight down and the camera above
    the part's axis: seen from near and without slant, its axis, size and turn are measured much better than in
    the first photo, taken tilted and from afar. Returns the part as world_parts gives it, or None (not reached,
    or not found again)."""
    quat = straight_down(start[3:])
    camera = quat_to_matrix(quat) @ cal.tcp_T_camera[:3, 3]  # the camera from the TCP, base frame
    pose = [centre[0] - camera[0], centre[1] - camera[1], start[2], *quat]
    try:
        cell.move_l(pose, speed=args.speed, acceleration=args.acceleration)
    except CellError as e:
        print(f"  no photo from above the {what} ({e}): the first photo's is used")
        return None
    time.sleep(0.7)
    image = photo(cell, args.camera)
    if image is None:
        return None
    here = cell.state()["tcp_pose"]
    objects, drawn = world_parts(image, here, cell.gripper_state().get("width"), weights, args.imgsz, args.conf)
    cv2.imwrite(str(DATA / "try" / f"found_close_{what}.jpg"), drawn)
    near = [o for o in objects if what in o and math.dist(o["base"][:2], centre[:2]) < 0.03]
    if not near:
        print(f"  the {what} was not found again in the photo from above: the first photo's is used")
        return None
    best = min(near, key=lambda o: math.dist(o["base"][:2], centre[:2]))
    moved = math.dist(best["base"][:2], centre[:2]) * 1000
    more = (
        f"a planet's place at {best['carrier']['yaw']:.1f} deg"
        if what == "carrier"
        else f"it measures {best['d'] * 1000:.1f} mm across: the {best['ring']['kit']} kit"
    )
    print(
        f"  from above: the {what}'s axis at x {best['base'][0]:.4f}  y {best['base'][1]:.4f} "
        f"({moved:.1f} mm from the first photo's), {more}"
    )
    return best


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
    from ring_search import Gear, Policy, fit_ring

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
        middle = centre + (r * along + t * across) / 1000
        position = np.array([middle[0], middle[1], tops + h / 1000]) + quat_to_matrix(q) @ arm
        return [*(float(v) for v in position), *(float(v) for v in quat_multiply_xyzw(q, grasp[3:]))]

    def go(target, speed=None):
        """There, and checked: a move of a millimetre may not be made at all. Then from 3 mm higher, once more."""
        for _ in range(2):
            try:
                cell.move_l(list(target), speed=speed or args.speed, acceleration=args.acceleration)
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

    last = None  # the last touch: r, t, turned, lean, side, the height it ended at, the height it was felt from
    baseline = None  # the wrench with the ring in the air, where it was last lifted clear

    def probe(r, t, turned, lean, side, top, floor, force, on):
        """One touch, as ring_search.fit_ring asks for it. Before it moves sideways or leans differently the ring
        goes straight up, at least to where the last touch was felt from (clear of what stopped it, out of any
        teeth); the last millimetres down to where the search begins the touch are already felt, so that a
        contact higher than expected is a stop and not a push. on: it goes on from where the last touch ended,
        without lifting; then the force is counted from the wrench in the air, and is 1.5 N more than what the
        last stop left if that is more (never over 3 N more than asked)."""
        nonlocal last, baseline
        if on and last is not None:
            felt_from = last[6]
            go(pose(r, t, turned, lean, side, top))
            limit = min(max(force, float(read_wrench_delta(cell, baseline)["abs_dfz"]) + 1.5), force + 3.0)
        else:
            felt_from = top + 2.5
            if last is not None:
                swing = math.hypot(lean - last[3], side - last[4])  # leaning another way: its low side sweeps round
                clear = max(felt_from + (6.0 if swing > 2.0 else 0.0), last[6])
                go(pose(*last[:5], clear))
                go(pose(r, t, turned, lean, side, clear))
            go(pose(r, t, turned, lean, side, felt_from))
            time.sleep(0.15)
            baseline, _ = tare_wrench(cell, samples=5, delay_s=0.02)
            limit = force
        target = pose(r, t, turned, lean, side, floor)
        before, policy.cfg.touchdown_force_n = policy.cfg.touchdown_force_n, limit
        try:
            stopped = bool(policy._run_force_touchdown(target, target[2], target[2], baseline)["contact"])
        except RuntimeError as e:
            if "aborted: the arm stopped" not in str(e):  # (a move of a millimetre may not be made at all)
                raise
            stopped = False
        finally:
            policy.cfg.touchdown_force_n = before
        h = floor + (float(cell.state()["tcp_pose"][2]) - target[2]) * 1000
        last = (r, t, turned, lean, side, h, felt_from)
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
    if input("  Enter to carry the ring there, n to put it back down: ").strip().lower() == "n":
        return "back"
    go([grasp[0], grasp[1], travel, *grasp[3:]])
    over = pose(0.0, 0.0, 0.0, 0.0, 0.0, pol.above)
    go([over[0], over[1], travel, *over[3:]])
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

    # the rim touched from above with the closed fingers, over the four planets (where a push cannot tip it)
    q_level = [float(v) for v in quat_multiply_xyzw(about([0.0, 0.0, 1.0], turn), grasp[3:])]
    rim = tops + fit.top / 1000  # a seated ring's top is as high as the planets' tops, felt there
    start = rim + (gear.depth - down) / 1000 + 0.008

    def press(k, force):
        a = math.radians(place["carrier"]["yaw"] + 90.0 * k)
        xy = centre + r_mid * np.array([math.cos(a), math.sin(a)])
        target = cal.tcp_for_tip([xy[0], xy[1], rim - 0.001], q_level)
        z0 = cal.tcp_for_tip([xy[0], xy[1], start], q_level)[2]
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
        return (z - target[2]) * 1000 - 1.0 if touch["contact"] else -1.0  # mm above where a seated ring's top is

    force, high = args.ring_press, []
    for n in range(args.ring_rounds):
        last_high, high = high, [press(k, force) for k in range(4)]
        print(
            f"      Rim, round {n + 1} ({force:.0f} N): "
            + ", ".join(f"{h:+.1f}" for h in high)
            + " mm above in place, over the four planets"
        )
        if max(high) - min(high) < 1.5 and max(high) < 4.0:
            go([over[0], over[1], travel, *over[3:]])
            return "success"
        if last_high and sum(high) > sum(last_high) - 1.0:  # nothing went down: harder
            force = min(force + 3.0, args.ring_press_max)
    go([over[0], over[1], travel, *over[3:]])
    return f"the ring is in the teeth, but {max(high):.0f} mm high on a side after {args.ring_rounds} rounds"


def world_parts(image: np.ndarray, tcp_pose, gripper_width, weights: Path, imgsz: int, conf: float):
    """The team's detector on the orthophoto (forgis_team.world, from branch vision-yolo): the photo rectified onto
    the table, the boxes turned into each part's axis and top in the base frame. Returns the parts and the
    orthophoto with their boxes."""
    from forgis_team.kit import nearest_kit
    from forgis_team.world import Locator

    locator = Locator(weights, imgsz=imgsz, conf=conf)
    view, seen = locator.look(image, tcp_pose, gripper_width)
    parts, carriers = locator.merge([(view, seen)])
    for part in locator.dropped:
        print(f"  left out: {part.cls} at ({part.x:.3f}, {part.y:.3f}), {part.note}")
    order = {"gear": 0, "peg": 1, "carrier": 2, "ring": 3}
    drawn, found = view.image.copy(), []
    for part in sorted(parts, key=lambda q: (order[q.cls], -q.conf)):
        u0, v0, u1, v1 = (round(float(b)) for b in part.seen[0].box)
        cv2.rectangle(drawn, (u0, v0), (u1, v1), (0, 255, 0), 2)
        role = "" if part.role == "loose" else f", {part.role}"
        found.append(
            {
                "id": len(found) + 1,
                "label": f"{part.cls} {part.colour} {part.kit_size or '?'}, {part.conf:.2f}{role}",
                "score": float(part.conf),
                "center": {"x": (u0 + u1) / 2, "y": (v0 + v1) / 2},
                "base": [float(part.x), float(part.y), float(part.z_top)],
                "floor": float(part.z_top) - 0.016 if part.cls == "gear" else None,  # what a gear lies on
                "d": float(part.d) / 1000,
            }
        )
        if part.cls == "ring":  # its wall, from the kit its measured diameter says
            kit = nearest_kit("ring", part.d)[0]
            found[-1]["ring"] = {"od": kit.ring_od / 1000, "id": kit.ring_id / 1000, "kit": kit.size}
    n, d = locator.ortho.n, locator.ortho.d
    for c in carriers:  # a carrier's axis fitted to its pegs and planets: where the sun goes
        if c.seen < 2:
            continue
        x, y = c.x / 1000, c.y / 1000
        table = float((d - n[0] * x - n[1] * y) / n[2])
        held = sum(q is not None for q in c.planets)
        u, v = (float(t) for t in view.to_pixel(x, y))
        cv2.drawMarker(drawn, (round(u), round(v)), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        found.append(
            {
                "id": len(found) + 1,
                "label": f"centre of the {c.kit.size} carrier, {held}/4 planets{', sun on' if c.sun else ''}: for the sun",
                "center": {"x": u, "y": v},
                "base": [x, y, table + (c.kit.plate_top + 16.0) / 1000],  # the planets' tops: come down from above
                "seated": table + (c.kit.plate_top + 8.0) / 1000,  # the tip below this: the sun is on the plate
                "plate": table + c.kit.plate_top / 1000,
                "carrier": {"yaw": float(c.yaw), "kit": c.kit.size, "sun": c.sun is not None},
            }
        )
    return found, drawn


def numbered(found) -> list[dict]:
    """Detections as one numbered list: SAM 3's {category: [objects]} or {"objects": [...]}; each with a label."""
    if "objects" in found:
        return [{**o, "label": f"object {o.get('id', i)}", "id": i} for i, o in enumerate(found["objects"], 1)]
    flat = [{**o, "label": f"{category} {o['id']}"} for category, objects in found.items() for o in objects]
    return [{**o, "id": i} for i, o in enumerate(flat, 1)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--z", type=float, help="height of the parts' top face in the base frame, m (not for --yolo)")
    p.add_argument("--camera", default="cam2")
    p.add_argument("--go", action="store_true", help="first move to the saved observation pose")
    p.add_argument("--sam3", action="store_true", help="find the parts with SAM 3 instead of by colour")
    p.add_argument("--yolo", action="store_true", help="find the parts with the YOLO detector instead of by colour")
    p.add_argument("--weights", type=Path, help="--yolo: the trained weights (default: models/gears_ortho_v5.pt)")
    p.add_argument("--raw", action="store_true", help="--yolo: weights trained on the photo itself (the first model)")
    p.add_argument("--imgsz", type=int, help="--yolo: the network's input size (default 1216, with --raw 1024)")
    p.add_argument("--conf", type=float, help="--yolo: lowest confidence kept (default 0.35, with --raw 0.3)")
    p.add_argument("--json", type=Path, help="detections to use instead (objects[].center, as SAM3's)")
    p.add_argument("--state", type=Path, help="with --json: the state saved with that photo (else the arm's pose now)")
    p.add_argument(
        "--max-dist", type=float, default=0.5, help="parts further than this from the camera are left out, m"
    )
    p.add_argument("--above", type=float, default=0.05, help="the tip stops this far above the part, m")
    p.add_argument("--keep-tilt", action="store_true", help="point with the photo's tool rotation, not straight down")
    p.add_argument("--place-z", type=float, help="pick and place: height of the top of the place, m (default: --z)")
    p.add_argument("--table-z", type=float, default=0.004, help="pick and place: the table's height, base frame, m")
    p.add_argument("--retract", type=float, default=0.08, help="pick and place: how far up after the release, m")
    p.add_argument("--touch-force", type=float, default=6.0, help="pick and place: contact = this force change, N")
    p.add_argument("--touch-speed", type=float, default=0.004, help="pick and place: speed of the last descent, m/s")
    p.add_argument("--pick-backoff", type=float, default=0.001, help="pick: lift off the table before the grasp, m")
    p.add_argument("--unload", type=float, default=0.0015, help="place: lift at once after the contact, m")
    p.add_argument("--unload-force", type=float, default=2.0, help="... until the force change is below this, N")
    p.add_argument(
        "--mesh-tries", type=int, default=12, help="a sun on the planets' teeth: let go, push, turn; so often"
    )
    p.add_argument("--mesh-step", type=float, default=3.0, help="... turned this much more each second time, degrees")
    p.add_argument("--mesh-loosen", type=float, default=0.0005, help="... the fingers let go by this much, m")
    p.add_argument("--mesh-force", type=float, default=40.0, help="... and hold it with this force to turn it, N")
    p.add_argument("--mesh-side", type=float, default=0.001, help="... from the third try also this far to a side, m")
    p.add_argument("--mesh-depth", type=float, default=0.001, help="... no push deeper than this below in place, m")
    p.add_argument("--release-force", type=float, default=60.0, help="... the fingers close with this force, N")
    p.add_argument("--mesh-margin", type=float, default=0.003, help="... in place: within this of the plate, m")
    p.add_argument("--finger-axis", choices=("x", "y"), default="x", help="ring: the tool axis the fingers open along")
    p.add_argument(
        "--ring-side", choices=("+", "-"), help="ring: which side of it to take (default: the freer, nearer)"
    )
    p.add_argument("--ring-clearance", type=float, default=0.015, help="ring: the open fingers' gap beyond the wall, m")
    p.add_argument("--ring-force", type=float, default=100.0, help="ring: the fingers close on the wall with this, N")
    p.add_argument("--ring-touch", type=float, default=2.0, help="ring: a touch on the planets' teeth is this, N")
    p.add_argument("--ring-seat", type=float, default=4.0, help="ring: in the teeth, it is worked down from this, N")
    p.add_argument("--ring-push", type=float, default=8.0, help="ring: ... up to this, N")
    p.add_argument("--ring-trace", action="store_true", help="ring: print every touch (for looking into a failure)")
    p.add_argument("--ring-rounds", type=int, default=6, help="ring: rounds of touching its rim, once it is in")
    p.add_argument("--ring-press", type=float, default=6.0, help="ring: its rim is touched with this, N")
    p.add_argument("--ring-press-max", type=float, default=15.0, help="ring: ... up to this if a side stays high, N")
    p.add_argument("--ring-kit", type=int, choices=(130, 140, 150, 160), help="ring: its kit, instead of the photo's")
    p.add_argument("--no-close-look", action="store_true", help="ring: no second photo from above the carrier")
    p.add_argument("--ring-lift", type=float, default=0.08, help="ring: how high it is lifted, m")
    p.add_argument("--grasp-mode", choices=("force", "stepped"), default="force", help="as gear_pick_place.py")
    p.add_argument("--step-confirm", action="store_true", help='pick and place: type "go" before every step')
    p.add_argument("--plan-only", action="store_true", help="pick and place: print the plan, move nothing")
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
    if args.sam3 and args.yolo:
        p.error("--sam3 or --yolo, not both")
    ortho = args.yolo and not args.raw  # the parts come with their own height
    if args.z is None and not ortho:
        p.error("--z is needed (the height of the parts' top face), except with --yolo")
    args.imgsz = args.imgsz or (1216 if ortho else 1024)
    args.conf = args.conf or (0.35 if ortho else 0.3)
    weights = yolo_weights(args.weights) if args.yolo else None
    if args.yolo and weights is None:
        print(f"no YOLO weights: {args.weights or ROOT / 'runs' / '<name>' / 'weights' / 'best.pt'} is not there.")
        print("They are not in git: ask who trained the detector for best.pt, or train it (scripts/train_yolo.py).")
        return 1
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
        while True:  # one photo, the parts in it, one part pointed at or moved; then again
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
                elif ortho:
                    print(f"running YOLO on the orthophoto ({weights.name})")
                    width_now = cell.gripper_state().get("width")
                    objects, image = world_parts(image, photo_pose, width_now, weights, args.imgsz, args.conf)
                    (out / "found_yolo.json").write_text(json.dumps({"objects": objects}, indent=1))
                elif args.yolo:
                    print(f"running YOLO ({weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights})")
                    objects = yolo_parts(image, weights, args.imgsz, args.conf)
                    (out / "found_yolo.json").write_text(json.dumps({"objects": objects}, indent=1))
                    for o in objects:
                        x0, y0, x1, y1 = (round(b) for b in o["bbox"])
                        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 3)
                else:
                    objects = coloured_blobs(image, args)
                for o in objects:
                    c = (round(o["center"]["x"]), round(o["center"]["y"]))
                    if "radius" in o:
                        cv2.circle(image, c, round(o["radius"]), (0, 255, 0), 4)
                    k = 0.3 if "base" in o else 1.0  # the orthophoto is small and its parts close together
                    cv2.putText(image, str(o["id"]), c, cv2.FONT_HERSHEY_SIMPLEX, 3 * k, (0, 0, 255), round(8 * k))
                cv2.imwrite(str(out / "found.jpg"), image)
                print(f"{len(objects)} parts found: see {out / 'found.jpg'} (the big red numbers)")
            if not objects:
                print(
                    "nothing found: look at the photo; by colour try a lower --saturation, with --yolo a lower --conf"
                )
                return 1

            points, pixels, labels, seats, floors, plates, rings, sizes = {}, {}, {}, {}, {}, {}, {}, {}
            centres = {}
            for o in objects:
                u, v = o["center"]["x"], o["center"]["y"]
                try:
                    x = np.array(o["base"]) if "base" in o else cal.pixel_to_base(u, v, photo_pose, args.z, width)
                except ValueError as e:
                    print(f"  {o['id']}: {e}")
                    continue
                label = f" ({o['label']})" if "label" in o else ""
                if math.dist(x[:2], photo_pose[:2]) > args.max_dist:  # the gripper in the photo, or beyond the table
                    print(f"  {o['id']}{label}: {math.dist(x[:2], photo_pose[:2]):.2f} m from the camera: left out")
                    continue
                points[str(o["id"])], pixels[str(o["id"])], labels[str(o["id"])] = x, (u, v), label
                seats[str(o["id"])], floors[str(o["id"])], plates[str(o["id"])] = (
                    o.get("seated"),
                    o.get("floor"),
                    o.get("plate"),
                )
                rings[str(o["id"])], sizes[str(o["id"])] = o.get("ring"), o.get("d")
                if "carrier" in o:
                    centres[str(o["id"])] = o
                print(f"  {o['id']}{label}: x {x[0]:.4f}  y {x[1]:.4f}  top at z {x[2]:.4f} m")
            (out / "found.json").write_text(
                json.dumps(
                    {"tcp_pose": photo_pose, "z": args.z, "points": {k: v.tolist() for k, v in points.items()}},
                    indent=1,
                )
            )

            while True:
                choice = input("Number of the part to point at (q = done): ").strip().lower()
                if choice == "q":
                    return 0
                if choice not in points:
                    print("  not one of the numbers above")
                    continue
                quat = start[3:] if args.keep_tilt else straight_down(start[3:])  # the fingers vertical over the part
                ring = rings.get(choice)
                if ring:
                    ask = f"  Number of the carrier's centre to put ring {choice} on (Enter = only lift it, put it back): "
                else:
                    ask = f"  Number where to place part {choice} (Enter = only point at it): "
                where = input(ask).strip().lower()
                if ring and where and where not in centres:
                    print("  not one of the centres above (the lines that say: centre of the ... carrier)")
                    continue
                if ring or where:
                    if ring:  # too wide for the fingers: taken by its wall, lifted, put back
                        others = [(*points[k][:2], sizes[k]) for k in points if k != choice and sizes[k]]
                        try:
                            place, ring_at = centres.get(where), points[choice]
                            if not args.no_close_look and not args.plan_only:
                                ask = "  Someone at the emergency stop? Type yes for the photos from straight above: "
                                if input(ask).strip().lower() != "yes":
                                    continue
                                if place:
                                    place = (
                                        close_look(cell, cal, args, weights, start, place["base"], "carrier") or place
                                    )
                                seen = close_look(cell, cal, args, weights, start, ring_at, "ring")
                                if seen:
                                    ring, ring_at = seen["ring"], np.array(seen["base"])
                            if place and ring["kit"] != place["carrier"]["kit"]:
                                from forgis_team.kit import KITS

                                ours = KITS[place["carrier"]["kit"]]
                                print(
                                    f"  NOTE: the photo says a {ring['kit']} ring, but a diameter measured in a "
                                    f"photo is not exact enough to tell the kits apart. A ring goes on its own "
                                    f"carrier: taken as the {ours.size} ring (--ring-kit to say otherwise)."
                                )
                                ring = {"od": ours.ring_od / 1000, "id": ours.ring_id / 1000, "kit": ours.size}
                            if args.ring_kit:
                                from forgis_team.kit import KITS

                                ours = KITS[args.ring_kit]
                                ring = {"od": ours.ring_od / 1000, "id": ours.ring_id / 1000, "kit": ours.size}
                            status = ring_pick(cell, cal, args, ring, ring_at, others, quat, start, place)
                        except (CellError, RuntimeError, ValueError) as e:
                            status = f"not done: {e}"
                        print(f"  ring: {status}")
                    else:
                        if where not in points or where == choice:
                            print("  not one of the other numbers above")
                            continue
                        if ortho:  # the place's own position and top
                            place_point = points[where].copy()
                            if args.place_z is not None:
                                place_point[2] = args.place_z
                        else:
                            place_z = args.z if args.place_z is None else args.place_z
                            place_point = cal.pixel_to_base(*pixels[where], photo_pose, z=place_z, width=width)
                        print(
                            f"  pick part {choice}{labels[choice]} (top at z {points[choice][2]:.3f} m), "
                            f"place on part {where}{labels[where]} (top at z {place_point[2]:.3f} m)"
                        )
                        if "planet" in labels[choice] or "sun" in labels[choice]:
                            print("  NOTE: that gear already sits on a carrier.")
                        if args.yolo and not (
                            labels[choice].startswith(" (gear") and labels[where].startswith((" (peg", " (centre"))
                        ):
                            print(
                                "  NOTE: that is not a gear onto a peg or a carrier's centre. Look at the two numbers in found.jpg again."
                            )
                        try:
                            both = floors[choice] is not None and plates[where] is not None
                            rise = plates[where] - floors[choice] if both else None
                            status = pick_and_place(
                                cell, cal, args, points[choice], place_point, quat, seats[where], rise
                            )
                        except (CellError, RuntimeError, ValueError) as e:
                            status = f"not done: {e}"
                        print(f"  pick and place: {status}")
                    if status == "plan only" or status.startswith("not started"):
                        continue
                    mode = cell.state().get("mode")
                    if mode != "ready":
                        print(f"  the robot is {mode!r}. Look at the part and the fingers first.")
                        if input("  Type recover to clear the stop (cell.recover()): ").strip().lower() != "recover":
                            return 1
                        print(" ", cell.recover())
                        time.sleep(1.0)
                    holding = status != "success" and cell.gripper_state().get("width", 0.0) > 0.02
                    if holding and ring:
                        if input("  Open the fingers to let the ring go here? yes: ").strip().lower() == "yes":
                            cell.gripper_move(min(cell.gripper_state().get("width", 0.03) + 0.015, 0.06), 40.0)
                    elif (
                        holding and input("  Close the fingers to let the part go here? yes: ").strip().lower() == "yes"
                    ):
                        cell.gripper_move(0.0, 15.0)
                    input("  Enter to go back to where the arm started: ")
                    try:
                        here = cell.state()["tcp_pose"]
                        cell.move_l([*here[:2], start[2], *here[3:]], speed=args.speed, acceleration=args.acceleration)
                        cell.move_l(start, speed=args.speed, acceleration=args.acceleration)
                    except CellError as e:
                        print("  not done:", e)
                        return 1
                    if args.json or input("\nEnter = a new photo and another part, q = done: ").strip().lower() == "q":
                        return 0 if status == "success" else 1
                    time.sleep(0.7)
                    break
                target = cal.tcp_for_tip(points[choice] + [0.0, 0.0, args.above], quat)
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
