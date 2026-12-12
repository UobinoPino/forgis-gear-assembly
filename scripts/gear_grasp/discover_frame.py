"""Discover the cell-api coordinate origin, axes, TCP offset, wrench force sensor, and gripper behavior.

Zero-motion inspection runs by default (--inspect). Every mode that moves the robot
or enters freedrive requires explicit confirmation and someone at the physical E-stop.

Usage (inside `conda activate cell-api`):
    # 1. Read-only check (moves nothing): capabilities, tcp_pose, wrench, gripper
    python discover_frame.py --inspect

    # 2. Hand-guided origin, axis & landmark calibration (hold the arm!)
    python discover_frame.py --freedrive

    # 3. Optional small +/- Cartesian nudges (+X, +Y, +Z) to confirm axis directions
    python discover_frame.py --axis-nudge --step-mm 20 --speed 0.02

    # 4. Optional force-guarded vertical surface-Z probe (requires live wrench)
    python discover_frame.py --probe-z --max-drop-mm 80 --force-threshold 4.0

    # 5. Test inside-out gripper contraction & force-limited outward expansion
    python discover_frame.py --test-gripper --expand-width 0.05 --force 20
"""

from __future__ import annotations

import argparse
import math
import pathlib
import select
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.gear_grasp.cell_helpers import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_HOST,
    DEFAULT_PORT,
    SafeMotionContext,
    calibration_key,
    check_wrench_available,
    confirm_go,
    connect_cell,
    format_pose,
    grasp_helpers,
    load_calibration,
    probe_surface_z,
    quat_normalize_xyzw,
    quat_xyzw_to_rotmat,
    read_wrench_delta,
    require_ready_mode,
    rotmat_to_rpy_deg,
    save_calibration,
    tare_wrench,
    tool_z_axis_in_base,
)


def _deg_list(values: list[float]) -> str:
    return "[" + ", ".join(f"{math.degrees(v):+.1f}" for v in values) + "]"


def _update_cal_entry(
    cal_path: pathlib.Path,
    key: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    data = load_calibration(cal_path)
    entry = dict(data.get(key, {}))
    entry.update(updates)
    entry["updated_at_epoch"] = round(time.time(), 1)
    data[key] = entry
    save_calibration(data, cal_path)
    return entry


def cmd_inspect(cell: Any, host: str, cal_path: pathlib.Path) -> int:
    """Zero-motion diagnostic dump of capabilities, pose, wrench, and gripper."""
    caps = cell.capabilities()
    state = cell.state()
    key = calibration_key(host, caps.get("robot", "unknown"))

    print("=== ROBOT CAPABILITIES ===")
    print(f"  robot:      {caps.get('robot')}")
    print(f"  joints:     {caps.get('joint_names')}")
    print(f"  joint_min:  {_deg_list(caps.get('joint_min', []))} deg")
    print(f"  joint_max:  {_deg_list(caps.get('joint_max', []))} deg")
    print(f"  vel_max:    {[round(v, 2) for v in caps.get('joint_velocity_max', [])]} rad/s")
    print(f"  commands:   {', '.join(caps.get('commands', []))}")
    print(f"  measured:   {', '.join(caps.get('measured', []))}")
    print(
        f"  rates:      state={caps.get('state_rate_hz')} Hz, "
        f"servo={caps.get('servo_rate_hz')} Hz"
    )

    print("\n=== ROBOT STATE (BASE FRAME) ===")
    pose = state["tcp_pose"]
    tz = tool_z_axis_in_base(pose[3:7])
    print(f"  mode:          {state.get('mode')} (speed_scaling={state.get('speed_scaling')})")
    print(f"  joints (deg):  {_deg_list(state['position'])}")
    print(f"  tcp_pose:      {format_pose(pose)}")
    print(f"  quat (xyzw):   {[round(float(v), 5) for v in pose[3:7]]}")
    print(
        f"  tool +Z axis:  [{tz[0]:+.3f}, {tz[1]:+.3f}, {tz[2]:+.3f}] "
        f"({'pointing DOWN (-Z)' if tz[2] < -0.9 else 'pointing UP (+Z)' if tz[2] > 0.9 else 'TILTED'})"
    )

    print("\n=== FORCE / WRENCH SENSOR CHECK ===")
    wrench_ok, wrench_msg = check_wrench_available(caps, state)
    print(f"  wrench:        {'AVAILABLE' if wrench_ok else 'UNAVAILABLE'} — {wrench_msg}")
    if wrench_ok:
        mean_w, std_w = tare_wrench(cell, samples=5, delay_s=0.03)
        print(
            f"  5-sample mean: F=({mean_w[0]:+.2f}, {mean_w[1]:+.2f}, {mean_w[2]:+.2f}) N | "
            f"T=({mean_w[3]:+.3f}, {mean_w[4]:+.3f}, {mean_w[5]:+.3f}) N*m"
        )
        print(
            f"  5-sample std:  F=({std_w[0]:.2f}, {std_w[1]:.2f}, {std_w[2]:.2f}) N "
            f"(recommended touchdown threshold >= {max(4.0, 5.0 * float(std_w[2])):.1f} N)"
        )
    effort_ok = "effort" in (caps.get("measured") or [])
    print(f"  joint effort:  {'measured' if effort_ok else 'not measured'}")

    print("\n=== GRIPPER STATE ===")
    try:
        gstate = cell.gripper_state()
        width = gstate.get("width", float("nan"))
        width_str = f"{width * 1000:.2f} mm" if math.isfinite(width) else "NaN"
        print(f"  width:         {width_str}")
        print(f"  grip_detected: {gstate.get('grip_detected')}")
        print(f"  busy:          {gstate.get('busy')}")
        print(f"  raw dict:      {gstate}")
    except Exception as exc:  # noqa: BLE001
        print(f"  gripper error: {exc}")

    existing = load_calibration(cal_path).get(key)
    print(f"\n=== SAVED CALIBRATION ({cal_path.name} -> {key}) ===")
    if existing:
        for k, v in sorted(existing.items()):
            print(f"  {k}: {v}")
    else:
        print("  (none yet — run --freedrive or --probe-z to populate)")

    return 0


def cmd_freedrive(cell: Any, host: str, cal_path: pathlib.Path) -> int:
    """Hand-guided freedrive with live base-frame coordinate readout & landmark capture."""
    caps = cell.capabilities()
    state = cell.state()
    require_ready_mode(state)
    if "freedrive" not in (caps.get("commands") or []):
        print("ERROR: 'freedrive' is not supported by this cell.", file=sys.stderr)
        return 1

    key = calibration_key(host, caps.get("robot", "unknown"))
    wrench_ok, _ = check_wrench_available(caps, state)

    print("\n=== INTERACTIVE FREEDRIVE ORIGIN & LANDMARK DISCOVERY ===")
    print("Hold the robot arm firmly BEFORE enabling freedrive (the arm goes slack).")
    print("While guiding the arm by hand, watch X/Y/Z (mm) update live to confirm")
    print("the physical directions of +X, +Y, +Z and where (0, 0, 0) lies.")
    print("Commands (type letter + Enter while in freedrive):")
    print("  0  -> zero delta reference at current position")
    print("  t  -> save TABLE SURFACE (touch closed pink tips vertically on table)")
    print("  p  -> save PARK pose (safe elevated rest pose)")
    print("  g  -> save SAMPLE PICK landmark")
    print("  d  -> save SAMPLE PLACE/DEPOSIT landmark")
    print("  q  -> exit freedrive and lock arm")

    if not confirm_go("Ready to hold arm and enable freedrive"):
        print("Aborted (freedrive not enabled).")
        return 0

    saved: dict[str, Any] = {}
    ref_xyz = np.array(state["tcp_pose"][:3], dtype=np.float64)
    freedrive_on = False

    try:
        freedrive_on = True
        print(f"Enabling freedrive: {cell.freedrive(True)}")
        print("Freedrive ACTIVE. Move arm gently; enter command + Enter (or 'q' to finish):\n")

        while True:
            st = cell.state()
            pose = st["tcp_pose"]
            xyz = np.array(pose[:3], dtype=np.float64)
            dxyz = (xyz - ref_xyz) * 1000.0
            tz = tool_z_axis_in_base(pose[3:7])
            r, p, y = rotmat_to_rpy_deg(quat_xyzw_to_rotmat(pose[3:7]))
            fz_str = f"Fz={st['wrench'][2]:+5.1f}N" if wrench_ok else "Fz=N/A"
            line = (
                f"\rTCP(mm): X={xyz[0]*1000:+7.1f} Y={xyz[1]*1000:+7.1f} Z={xyz[2]*1000:+7.1f} | "
                f"d({dxyz[0]:+6.1f},{dxyz[1]:+6.1f},{dxyz[2]:+6.1f}) | "
                f"RPY({r:+5.1f},{p:+5.1f},{y:+5.1f}) | ToolZ={tz[2]:+.2f} | {fz_str}   "
            )
            sys.stdout.write(line)
            sys.stdout.flush()

            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            cmd = sys.stdin.readline().strip().lower()
            sys.stdout.write("\n")

            if cmd == "0":
                ref_xyz = xyz.copy()
                print(f"  [zeroed delta at {xyz[0]*1000:+.1f}, {xyz[1]*1000:+.1f}, {xyz[2]*1000:+.1f} mm]")
            elif cmd == "t":
                q_norm = quat_normalize_xyzw(pose[3:7]).tolist()
                saved["surface_z_m"] = float(pose[2])
                saved["top_down_quat_xyzw"] = q_norm
                saved["table_ref_tcp_pose"] = list(pose)
                print(
                    f"  [SAVED table_surface] surface_z_m={pose[2]:.5f} m "
                    f"({pose[2]*1000:.2f} mm), quat={[round(v, 5) for v in q_norm]}"
                )
                if abs(pose[2]) < 0.05:
                    print("    Note: surface_z is near 0 m -> TCP is likely calibrated near the fingertips.")
                elif pose[2] > 0.12:
                    print(
                        f"    Note: surface_z is +{pose[2]*1000:.1f} mm -> TCP is likely at the UR flange or "
                        "gripper body (calibration automatically accounts for this offset)."
                    )
            elif cmd == "p":
                saved["park_joints_rad"] = [float(v) for v in st["position"]]
                saved["park_tcp_pose"] = [float(v) for v in pose]
                print(f"  [SAVED park] {format_pose(pose)}")
            elif cmd == "g":
                saved["sample_pick_pose"] = [float(v) for v in pose]
                print(f"  [SAVED sample_pick] {format_pose(pose)}")
            elif cmd == "d":
                saved["sample_place_pose"] = [float(v) for v in pose]
                print(f"  [SAVED sample_place] {format_pose(pose)}")
            elif cmd == "q":
                break
            elif cmd:
                print(f"  Unknown command {cmd!r}; use 0, t, p, g, d, or q.")
    except KeyboardInterrupt:
        print("\nInterrupted — disabling freedrive.")
    finally:
        if freedrive_on:
            try:
                print(f"\nDisabling freedrive: {cell.freedrive(False)}")
            except Exception as exc:  # noqa: BLE001
                print(f"\nWARNING: cell.freedrive(False) raised: {exc}", file=sys.stderr)

    if saved:
        saved["wrench_available"] = wrench_ok
        _update_cal_entry(cal_path, key, saved)
        print(f"Updated {cal_path} under key {key!r} with keys: {sorted(saved.keys())}")
    else:
        print("No landmarks captured; calibration file unchanged.")
    return 0


def cmd_axis_nudge(
    cell: Any,
    step_mm: float,
    speed: float,
    cameras: list[str],
    out_dir: pathlib.Path,
) -> int:
    """Executes small +X, +Y, +Z Cartesian nudges (and back) to visually verify base axes."""
    caps = cell.capabilities()
    state = cell.state()
    require_ready_mode(state)
    if "move_l" not in (caps.get("commands") or []):
        print("ERROR: 'move_l' is not supported by this cell.", file=sys.stderr)
        return 1
    if not 1.0 <= step_mm <= 50.0:
        print("Refused: --step-mm must be between 1 and 50 mm for safety.", file=sys.stderr)
        return 2
    if not 0.005 <= speed <= 0.05:
        print("Refused: --speed must be between 0.005 and 0.05 m/s for axis probing.", file=sys.stderr)
        return 2

    step_m = step_mm / 1000.0
    if cameras:
        out_dir.mkdir(parents=True, exist_ok=True)

    def _snap(tag: str) -> None:
        for cam in cameras:
            try:
                jpeg = cell.image(cam)
                p = out_dir / f"{tag}_{cam}.jpg"
                p.write_bytes(jpeg)
                print(f"    saved {p}")
            except Exception as exc:  # noqa: BLE001
                print(f"    camera {cam} skipped ({exc})")

    print(f"\n=== AXIS NUDGE PROBE (+{step_mm:.1f} mm per axis at {speed:.3f} m/s) ===")
    print("Ensure someone is at the physical E-stop and workspace is clear.")
    start_pose = list(state["tcp_pose"])
    print(f"Start pose: {format_pose(start_pose)}")
    _snap("start")

    with SafeMotionContext(cell):
        for idx, axis_name in ((0, "+X"), (1, "+Y"), (2, "+Z")):
            target = list(start_pose)
            target[idx] += step_m
            if not confirm_go(f"Move {axis_name} by +{step_mm:.1f} mm and back"):
                print(f"  Skipped {axis_name}.")
                continue
            print(f"  Moving {axis_name} -> {format_pose(target)}")
            print(f"    out:  {cell.move_l(target, speed=speed)}")
            _snap(f"plus_{axis_name[1]}")
            print(f"    back: {cell.move_l(start_pose, speed=speed)}")
    return 0


def cmd_probe_z(
    cell: Any,
    host: str,
    cal_path: pathlib.Path,
    max_drop_mm: float,
    step_mm: float,
    speed: float,
    force_threshold: float,
) -> int:
    """Force-guarded vertical table-Z probe using workspace-calibration's probe_surface_z."""
    caps = cell.capabilities()
    state = cell.state()
    require_ready_mode(state)
    wrench_ok, wrench_msg = check_wrench_available(caps, state)
    if not wrench_ok:
        print(
            f"REFUSED: Force-guarded Z probe requires live wrench feedback ({wrench_msg}).\n"
            "Do NOT blind-probe a stiff UR12e with 3D-printed pink fingertips — use --freedrive instead.",
            file=sys.stderr,
        )
        return 1

    key = calibration_key(host, caps.get("robot", "unknown"))
    pose = list(state["tcp_pose"])
    z_start = float(pose[2])
    z_min = z_start - abs(max_drop_mm) / 1000.0
    tz = tool_z_axis_in_base(pose[3:7])

    print("\n=== FORCE-GUARDED SURFACE-Z PROBE ===")
    print(f"  Current pose:     {format_pose(pose)}")
    print(f"  Tool +Z axis:     [{tz[0]:+.3f}, {tz[1]:+.3f}, {tz[2]:+.3f}]")
    print(f"  Probe range:      Z = {z_start*1000:.1f} mm down to {z_min*1000:.1f} mm (step {step_mm:.1f} mm)")
    print(f"  Force threshold:  {force_threshold:.1f} N (tared |dFz|)")
    print("  Ensure gripper is over a CLEAR flat patch of the table and someone is at E-stop.")

    if not confirm_go("Close gripper and start force-guarded downward probe"):
        print("Aborted.")
        return 0

    with SafeMotionContext(cell):
        print("  Closing gripper to 0.0 m...")
        print(f"    gripper_move(0.0, 15): {cell.gripper_move(0.0, 15.0)}")
        baseline, std = tare_wrench(cell, samples=6, delay_s=0.03)
        print(
            f"  Tared wrench: F0=({baseline[0]:+.2f}, {baseline[1]:+.2f}, {baseline[2]:+.2f}) N "
            f"(std Fz={std[2]:.2f} N)"
        )

        last_delta: dict[str, Any] = {}

        def _move_z(z_cmd: float) -> None:
            p = list(pose)
            p[2] = float(z_cmd)
            cell.move_l(p, speed=speed)

        def _read_z_fk() -> float:
            return float(cell.state()["tcp_pose"][2])

        def _read_force() -> float:
            nonlocal last_delta
            last_delta = read_wrench_delta(cell, baseline)
            return float(last_delta["abs_dfz"])

        res = probe_surface_z(
            _move_z,
            _read_z_fk,
            z_start=z_start,
            z_min=z_min,
            mode="stiff",
            read_force_fn=_read_force,
            step_m=step_mm / 1000.0,
            force_threshold_n=force_threshold,
            retreat_m=0.04,
        )

    dfz = float(last_delta.get("dfz", 0.0))
    sign = 1 if dfz >= 0.0 else -1
    print("\n=== PROBE RESULT ===")
    print(f"  surface_z:      {res['surface_z']:.5f} m ({res['surface_z']*1000:.2f} mm)")
    print(f"  surface_z_cmd:  {res['surface_z_cmd']:.5f} m")
    print(f"  steps:          {res['steps']}")
    print(f"  contact dFz:    {dfz:+.2f} N (upward contact sign = {'+1' if sign > 0 else '-1'})")

    _update_cal_entry(
        cal_path,
        key,
        {
            "surface_z_m": float(res["surface_z"]),
            "surface_z_cmd_m": float(res["surface_z_cmd"]),
            "top_down_quat_xyzw": quat_normalize_xyzw(pose[3:7]).tolist(),
            "wrench_available": True,
            "wrench_contact_sign": sign,
        },
    )
    print(f"Saved surface_z_m and wrench_contact_sign to {cal_path}.")
    return 0


def cmd_test_gripper(
    cell: Any,
    host: str,
    cal_path: pathlib.Path,
    insert_width: float,
    expand_width: float,
    force: float,
) -> int:
    """Tests contracting to insert_width and force-limited outward expansion to expand_width."""
    caps = cell.capabilities()
    key = calibration_key(host, caps.get("robot", "unknown"))

    print("\n=== INSIDE-OUT GRIPPER TEST ===")
    print(f"  Current state: {cell.gripper_state()}")
    print(f"  Step 1: contract to {insert_width*1000:.1f} mm (force=15 N)")
    print(f"  Step 2: expand outward to {expand_width*1000:.1f} mm (force={force:.1f} N)")
    print(f"  Step 3: contract back to {insert_width*1000:.1f} mm (release)")

    if not confirm_go("Run gripper contract -> expand -> contract test"):
        print("Aborted.")
        return 0

    r_close = cell.gripper_move(insert_width, 15.0)
    st_close = cell.gripper_state()
    print(f"\n  [1] Contract result: {r_close}")
    print(f"      gripper_state(): {st_close}")

    r_expand = cell.gripper_move(expand_width, force)
    st_expand = cell.gripper_state()
    print(f"\n  [2] Expand result:   {r_expand}")
    print(f"      gripper_state(): {st_expand}")

    # Evaluate robotics plugin polarity-agnostic verify_grasp (inverted polarity!)
    if math.isfinite(float(st_expand.get("width", float("nan")))) and expand_width > insert_width:
        check = grasp_helpers.verify_grasp(
            lambda: float(st_expand["width"]),
            empty_closed=expand_width,
            open_cmd=insert_width,
            tol_frac=0.03,
        )
        print(
            f"      verify_grasp (inside-out): grasped={check['grasped']}, "
            f"width={check['q_grip']*1000:.2f} mm, "
            f"margin_short_of_max={check['margin']*1000:.2f} mm"
        )

    time.sleep(0.3)
    r_rel = cell.gripper_move(insert_width, 15.0)
    print(f"\n  [3] Release result:  {r_rel}")

    measured_min = float(st_close.get("width", float("nan")))
    measured_exp = float(st_expand.get("width", float("nan")))
    cal_updates: dict[str, Any] = {
        "gripper_insert_width_m": insert_width,
        "gripper_grasp_force_n": force,
    }
    if math.isfinite(measured_min):
        cal_updates["gripper_measured_closed_m"] = measured_min
    if math.isfinite(measured_exp) and not r_expand.get("holding", False):
        cal_updates["gripper_measured_open_m"] = measured_exp
    cal_updates["gripper_last_outward_holding"] = bool(r_expand.get("holding", False))
    _update_cal_entry(cal_path, key, cal_updates)
    print(f"Updated gripper info in {cal_path}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Discover cell-api coordinate origin, axes, wrench sensor, and gripper behavior."
    )
    p.add_argument("--host", default=DEFAULT_HOST, help=f"Cell IP (default: {DEFAULT_HOST})")
    p.add_argument("--token", default=None, help="Team token (default: $CELL_TOKEN)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Gateway port (default: {DEFAULT_PORT})")
    p.add_argument("--cal-file", type=pathlib.Path, default=DEFAULT_CALIBRATION_PATH)

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true", help="Zero-motion inspection (default)")
    mode.add_argument("--freedrive", action="store_true", help="Hand-guided origin/axis/landmark recorder")
    mode.add_argument("--axis-nudge", action="store_true", help="Small +X/+Y/+Z Cartesian nudges")
    mode.add_argument("--probe-z", action="store_true", help="Force-guarded table surface Z probe")
    mode.add_argument("--test-gripper", action="store_true", help="Test inside-out gripper stroke & stall")

    p.add_argument("--step-mm", type=float, default=20.0, help="Axis nudge displacement in mm (default: 20)")
    p.add_argument("--probe-step-mm", type=float, default=2.0, help="Z-probe step in mm (default: 2)")
    p.add_argument("--max-drop-mm", type=float, default=80.0, help="Max downward Z-probe travel in mm")
    p.add_argument("--speed", type=float, default=0.02, help="Linear probe/nudge speed m/s (default: 0.02)")
    p.add_argument("--force-threshold", type=float, default=4.0, help="Z-probe force threshold N (default: 4.0)")
    p.add_argument("--cameras", nargs="*", default=[], help="Cameras to snapshot during --axis-nudge")
    p.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("origin_probe"))
    p.add_argument("--insert-width", type=float, default=0.0, help="Contracted width m (default: 0.0)")
    p.add_argument("--expand-width", type=float, default=0.05, help="Test expand width m (default: 0.05)")
    p.add_argument("--force", type=float, default=20.0, help="Gripper test force N (default: 20)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cell = connect_cell(host=args.host, token=args.token, port=args.port)

    if args.freedrive:
        return cmd_freedrive(cell, args.host, args.cal_file)
    if args.axis_nudge:
        return cmd_axis_nudge(cell, args.step_mm, args.speed, args.cameras, args.out_dir)
    if args.probe_z:
        return cmd_probe_z(
            cell,
            args.host,
            args.cal_file,
            max_drop_mm=args.max_drop_mm,
            step_mm=args.probe_step_mm,
            speed=args.speed,
            force_threshold=args.force_threshold,
        )
    if args.test_gripper:
        return cmd_test_gripper(
            cell,
            args.host,
            args.cal_file,
            insert_width=args.insert_width,
            expand_width=args.expand_width,
            force=args.force,
        )
    return cmd_inspect(cell, args.host, args.cal_file)


if __name__ == "__main__":
    sys.exit(main())
