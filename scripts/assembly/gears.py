"""A gear picked from inside its bore and placed: the teammate's policy (scripts/gear_grasp), never left pressed
on a part, and the sun worked in among the planets."""

import sys
import time

from cell_api import CellError

from assembly.auto import ask
from forgis_team import ROOT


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
            result = None
            if getattr(args, "quick_descent", False):
                # the descent's first part quicker, the wrench still watched, to --quick-margin above where the
                # first contact is due: the table for a pick (the fingers go through the bore to it), the place's
                # top for a place; then the rest at --touch-speed as before
                pick = list(target_pose[:3]) != self.unload_at
                due = table_tcp_z if pick else float(target_pose[2])
                quick_end = max(due + args.quick_margin, z_floor + 0.002)
                here = float(self.cell.state()["tcp_pose"][2])
                if here > quick_end + 0.002:
                    slow, t0 = self.cfg.speed_touchdown_m_s, time.monotonic()
                    self.cfg.speed_touchdown_m_s = args.quick_speed
                    try:
                        first = self._guarded_touchdown_continuous(target_pose, quick_end, baseline)
                    finally:
                        self.cfg.speed_touchdown_m_s = slow
                    print(
                        f"      Quick descent: Z {here * 1000:.1f} -> {quick_end * 1000:.1f} mm at "
                        f"{args.quick_speed * 1000:.0f} mm/s in {time.monotonic() - t0:.1f} s"
                        + (f": CONTACT already, at {first['z_contact'] * 1000:.1f} mm" if first["contact"] else "")
                    )
                    if first["contact"]:
                        result = first
                    else:
                        z_start = quick_end
            if result is None:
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
        speed_transit_m_s=args.speed_transit,
        speed_approach_m_s=args.speed_approach,
        relax_backoff_m=0.001,
        relax_retract_m=args.retract,
        step_confirm=args.step_confirm,
    )
    policy = Gentle(cell, config=config, calibration={"surface_z_m": table_tcp_z})
    policy.unload_at = policy.seated_z = policy.pick_contact_z = policy.seat_rise = None
    return policy


def finger_correction(quat, args=None, colour: str | None = None):
    """(dx, dy) m to add to a point the camera gives, for the fingers to land on it (calibration/tool/
    finger_offset.json, scripts/finger_offset.py): the gear's colour's (the camera puts yellow gears ~2 mm farther
    than the others), else the file's default; or None: no file, --no-finger-offset, or the fingers turned more
    than its max_turn_deg from the turn it was measured at."""
    import json
    import math

    from scipy.spatial.transform import Rotation

    f = ROOT / "calibration" / "tool" / "finger_offset.json"
    if (args is not None and getattr(args, "no_finger_offset", False)) or not f.exists():
        return None
    c = json.loads(f.read_text())
    x = Rotation.from_quat(quat).as_matrix()[:, 0]  # the fingers open along the tool's x
    yaw = math.degrees(math.atan2(x[1], x[0]))
    turn = abs((yaw - c["fingers_yaw_deg"] + 180) % 360 - 180)  # (turned 180: the same line, not the same offset)
    if turn > c["max_turn_deg"]:
        print(f"  NOTE: the fingers turned {turn:.0f} deg from finger_offset.json's: no correction")
        return None
    mm = c.get("by_colour", {}).get(colour, {}).get("correction_mm", c["correction_mm"])
    return mm[0] / 1000, mm[1] / 1000


def pick_and_place(cell, cal, args, pick_point, place_point, quat, seated=None, rise=None, colour=None) -> str:
    """One cycle: the tip into the part at pick_point, the part put down at place_point (tops, base frame).
    seated: for a sun, the tip's height below which it sits on the plate, not on the planets' teeth (a first
    guess); rise: how much higher the plate is than what the gear lies on now (the measure used once it is picked).
    Both points moved by finger_correction for the gear's colour (the camera's places are where the parts are; the
    fingers land a little off them, and the gear held in them is centred on the fingers; the place is its kit's)."""
    corr = finger_correction(quat, args, colour)
    if corr is not None:
        pick_point, place_point = list(pick_point), list(place_point)
        for p in (pick_point, place_point):
            p[0], p[1] = p[0] + corr[0], p[1] + corr[1]
        print(
            f"  the fingers' correction (finger_offset.json, {colour or 'default'}): x {corr[0] * 1000:+.2f}, "
            f"y {corr[1] * 1000:+.2f} mm"
        )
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
    if ask("  Someone at the emergency stop? Type yes to pick and place: ").strip().lower() != "yes":
        return "not started"
    return policy.execute_cycle(pick, place)["status"]
