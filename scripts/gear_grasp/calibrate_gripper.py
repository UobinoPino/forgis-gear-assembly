"""Fast interactive calibration & test loop for stepped inside-out gear grasping.

Designed for 22 mm center-bore sun/planet gears with the Robotiq 2F-140 + pink fingertips:
  - Enter freedrive ('f'), hand-guide the pink tips into a gear bore
  - Press 'g' to exit freedrive and run stepped outward opening (20 -> 24 -> 28 -> 32 mm),
    stopping on contact/force and tightening +1 step (+2 mm) while keeping the gear held
  - Press 'f' again to lift/move the held gear by hand and feel grip tightness
  - Press 'd' to exit freedrive and drop (contract fingers to 0 mm)
  - Tune probe/hold force or steps live ('pf', 'hf', 'lag', 'steps') and press 's' to save
    into .robot_calibration.json for gear_pick_place.py

Note on freedrive rotation:
  cell-api's cell.freedrive(on) only accepts a boolean and cannot lock wrist rotation in
  hardware. While in freedrive, this tool displays live wrist tilt from vertical, provides
  a 1-key 'l' command to snap the wrist back to calibrated top_down_quat_xyzw at the
  current (x, y, z), and supports zero-rotation XYZ keyboard nudges ('x/y/z <mm>').

Usage (inside `conda activate cell-api`):
    python ./scripts/gear_grasp/calibrate_gripper.py
    python ./scripts/gear_grasp/calibrate_gripper.py --steps-mm 20 24 28 32 --probe-force 10 --hold-force 25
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
    connect_cell,
    expand_until_force,
    format_pose,
    load_calibration,
    quat_normalize_xyzw,
    read_wrench_delta,
    require_ready_mode,
    save_calibration,
    stepped_inside_grasp,
    tare_wrench,
    tilt_from_vertical_deg,
)


def _print_help() -> None:
    print("\nCommands:")
    print("  f                  -> freedrive ON (hold arm! Inside freedrive: Enter=lock, g=lock+grasp, d=lock+drop)")
    print("  g                  -> closed-to-open inside grasp in 4 mm steps until 80 N resistance & HOLD")
    print("  gs                 -> alternative fixed-list stepped grasp (20->22->24->26 mm + 1 step) & HOLD")
    print("  d                  -> drop / contract fingers to 0.0 mm")
    print("  m <mm> [force_N]   -> move gripper to absolute width (0..140 mm) & force (default: grasp_force)")
    print("  l                  -> level wrist to calibrated top_down_quat_xyzw (keeps exact XYZ)")
    print("  x|y|z <mm>         -> zero-rotation Cartesian nudge along base X/Y/Z (max +-30 mm)")
    print("  gf <N>             -> set closed-to-open grasp force in N (default: 80 N)")
    print("  gstep <mm>         -> set closed-to-open step increment in mm (default: 4 mm)")
    print("  gw <mm>            -> set max open width cap in mm (default: 140 mm)")
    print("  pf/hf/lag/wf/steps/extra -> tune stepped-mode ('gs') parameters")
    print("  s                  -> save current parameters to .robot_calibration.json")
    print("  h                  -> show this help")
    print("  q                  -> quit safely (ensures freedrive OFF)")


def _safe_disable_freedrive(cell: Any, host: str, token: str | None, port: int) -> None:
    """Attempts to disable freedrive on existing client, falling back to a fresh client."""
    try:
        res = cell.freedrive(False)
        print(f"\n[freedrive] OFF ({res})")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"\n[freedrive] Primary freedrive(False) failed ({exc}); retrying fresh connection...", file=sys.stderr)
    try:
        fresh = connect_cell(host=host, token=token, port=port)
        res = fresh.freedrive(False)
        print(f"[freedrive] OFF via fresh client ({res})")
    except Exception as exc2:  # noqa: BLE001
        print(f"[freedrive] WARNING: failed to disable freedrive: {exc2}", file=sys.stderr)


def _run_freedrive_session(
    cell: Any,
    host: str,
    token: str | None,
    port: int,
    wrench_ok: bool,
) -> str:
    """Enables freedrive with live readout; returns next action ('', 'g', 'd', or 'q')."""
    ans = input("HOLD THE ARM firmly, then press Enter to enable freedrive (or 'c' to cancel): ").strip().lower()
    if ans == "c":
        print("  Cancelled.")
        return ""

    freedrive_requested = True
    next_cmd = ""
    try:
        res = cell.freedrive(True)
        print(f"[freedrive] ON ({res}). Move arm by hand.")
        print("  Type Enter=lock | g=lock+grasp | d=lock+drop | q=lock+quit:\n")

        while True:
            st = cell.state()
            pose = st["tcp_pose"]
            tilt = tilt_from_vertical_deg(pose[3:7])
            fz_s = f"Fz={st['wrench'][2]:+5.1f}N" if wrench_ok else "Fz=N/A"
            try:
                gw = float(cell.gripper_state().get("width", float("nan")))
                gw_s = f"{gw*1000:5.1f}mm" if math.isfinite(gw) else "  NaN"
            except Exception:  # noqa: BLE001
                gw_s = "  err"

            tilt_flag = "!" if tilt > 3.0 else " "
            line = (
                f"\r[FREEDRIVE] X={pose[0]*1000:+6.1f} Y={pose[1]*1000:+6.1f} Z={pose[2]*1000:+6.1f} mm | "
                f"Tilt={tilt:4.1f}deg{tilt_flag}| {fz_s} | Grip={gw_s}   "
            )
            sys.stdout.write(line)
            sys.stdout.flush()

            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            raw = sys.stdin.readline().strip().lower()
            sys.stdout.write("\n")
            if raw in ("", "g", "d", "q", "l"):
                next_cmd = raw
                break
            print(f"  While in freedrive, use Enter, g, d, l, or q (got {raw!r}).")
    except KeyboardInterrupt:
        print("\nInterrupted in freedrive.")
        next_cmd = ""
    finally:
        if freedrive_requested:
            _safe_disable_freedrive(cell, host, token, port)
    return next_cmd


def _relevel_wrist(cell: Any, top_down_quat: list[float], speed: float = 0.02) -> None:
    st = cell.state()
    pose = list(st["tcp_pose"])
    tilt_before = tilt_from_vertical_deg(pose[3:7])
    target = pose[:3] + quat_normalize_xyzw(top_down_quat).tolist()
    print(f"[level] Straightening wrist from {tilt_before:.1f} deg tilt -> calibrated top-down (same XYZ)...")
    with SafeMotionContext(cell):
        cell.move_l(target, speed=speed)
    tilt_after = tilt_from_vertical_deg(cell.state()["tcp_pose"][3:7])
    print(f"[level] Done (tilt now {tilt_after:.2f} deg).")


def _nudge_xyz(cell: Any, axis: str, delta_mm: float, speed: float = 0.02) -> None:
    if not -30.0 <= delta_mm <= 30.0 or delta_mm == 0.0:
        print("Refused: nudge must be non-zero and within [-30, +30] mm.")
        return
    idx = {"x": 0, "y": 1, "z": 2}[axis]
    pose = list(cell.state()["tcp_pose"])
    pose[idx] += delta_mm / 1000.0
    print(f"[nudge] {axis.upper()} {delta_mm:+.1f} mm -> {format_pose(pose)}")
    with SafeMotionContext(cell):
        cell.move_l(pose, speed=speed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Interactive calibration tool for stepped inside-out gear grasping (20/22/24/26 mm)."
    )
    p.add_argument("--host", default=DEFAULT_HOST, help=f"Cell IP (default: {DEFAULT_HOST})")
    p.add_argument("--token", default=None, help="Team token (default: $CELL_TOKEN)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--cal-file", type=pathlib.Path, default=DEFAULT_CALIBRATION_PATH)

    p.add_argument("--grasp-force", type=float, default=None, help="Closed-to-open target force in N (default: 80.0)")
    p.add_argument("--expand-step-mm", type=float, default=None, help="Closed-to-open step increment in mm (default: 4.0)")
    p.add_argument("--max-width-mm", type=float, default=None, help="Closed-to-open max width cap in mm (default: 140.0)")
    p.add_argument(
        "--steps-mm",
        type=float,
        nargs="+",
        default=None,
        help="Stepped-mode ('gs') outward widths in mm (default: saved in JSON or 20 22 24 26)",
    )
    p.add_argument("--extra-step-mm", type=float, default=None, help="Tighten extra step in mm on contact (default: 2.0)")
    p.add_argument("--max-tight-mm", type=float, default=None, help="Hard max width cap in mm (default: max(steps)+extra)")
    p.add_argument("--probe-force", type=float, default=None, help="Probing force in N during steps (default: 10.0)")
    p.add_argument("--hold-force", type=float, default=None, help="Tighten/hold force in N on +1 step (default: 25.0)")
    p.add_argument("--stall-lag-mm", type=float, default=None, help="Position lag contact threshold in mm (default: 0.8)")
    p.add_argument("--wrench-threshold", type=float, default=None, help="Wrist |dF| contact threshold in N (default: 1.5; 0=off)")
    p.add_argument("--insert-width", type=float, default=0.0, help="Contracted/drop width in m (default: 0.0)")
    p.add_argument("--release-force", type=float, default=15.0, help="Contraction force in N (default: 15.0)")
    p.add_argument(
        "--auto-relevel",
        action="store_true",
        help="Automatically level wrist to calibrated top_down_quat_xyzw before grasping if tilt > 2 deg",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cell = connect_cell(host=args.host, token=args.token, port=args.port)
    caps = cell.capabilities()
    state = cell.state()
    require_ready_mode(state)

    cal_all = load_calibration(args.cal_file)
    cal_key = calibration_key(args.host, caps.get("robot", "unknown"))
    cal_entry = dict(cal_all.get(cal_key, {}))
    wrench_ok, wrench_msg = check_wrench_available(caps, state)

    # Closed-to-open force-limited defaults (primary 'g' command)
    grasp_force_n: float = (
        float(args.grasp_force)
        if args.grasp_force is not None
        else float(cal_entry.get("gripper_expand_force_n", 80.0))
    )
    expand_step_mm: float = (
        float(args.expand_step_mm)
        if args.expand_step_mm is not None
        else float(cal_entry.get("gripper_expand_step_m", 0.004)) * 1000.0
    )
    max_width_mm: float = (
        float(args.max_width_mm)
        if args.max_width_mm is not None
        else float(cal_entry.get("gripper_max_expand_width_m", 0.140)) * 1000.0
    )

    # Stepped-mode defaults (secondary 'gs' command)
    steps_mm: list[float] = (
        list(args.steps_mm)
        if args.steps_mm is not None
        else [round(w * 1000.0, 2) for w in cal_entry.get("gripper_step_widths_m", [0.020, 0.024, 0.028, 0.032])]
    )
    extra_step_mm: float = (
        float(args.extra_step_mm)
        if args.extra_step_mm is not None
        else float(cal_entry.get("gripper_extra_step_m", 0.002)) * 1000.0
    )
    max_tight_mm: float = (
        float(args.max_tight_mm)
        if args.max_tight_mm is not None
        else float(cal_entry.get("gripper_max_tight_width_m", max(steps_mm) / 1000.0 + extra_step_mm / 1000.0)) * 1000.0
    )
    probe_force_n: float = (
        float(args.probe_force)
        if args.probe_force is not None
        else float(cal_entry.get("gripper_probe_force_n", 10.0))
    )
    hold_force_n: float = (
        float(args.hold_force)
        if args.hold_force is not None
        else float(cal_entry.get("gripper_hold_force_n", 25.0))
    )
    stall_lag_mm: float = (
        float(args.stall_lag_mm)
        if args.stall_lag_mm is not None
        else float(cal_entry.get("gripper_stall_lag_m", 0.0008)) * 1000.0
    )
    wrench_thr_n: float = (
        float(args.wrench_threshold)
        if args.wrench_threshold is not None
        else float(cal_entry.get("gripper_wrench_threshold_n", 1.5))
    )

    top_down_quat: list[float] | None = cal_entry.get("top_down_quat_xyzw")
    last_grasp_result: dict[str, Any] | None = None

    print("=== INTERACTIVE INSIDE-OUT GRIPPER CALIBRATION ===")
    print(f"  Robot:          {caps.get('robot')} @ {args.host}")
    print(f"  Current pose:   {format_pose(state['tcp_pose'])}")
    print(f"  Wrench sensor:  {'OK' if wrench_ok else 'UNAVAILABLE'} ({wrench_msg})")
    print(f"  Primary ('g'):  closed -> open by {expand_step_mm:.1f} mm steps up to {max_width_mm:.1f} mm until {grasp_force_n:.1f} N")
    print(f"  Stepped ('gs'): {steps_mm} mm @ {probe_force_n:.1f} N -> +{extra_step_mm:.1f} mm @ {hold_force_n:.1f} N (cap {max_tight_mm:.1f} mm)")
    print("  Note: cell.freedrive() cannot lock wrist rotation in hardware; use 'l' to re-level or 'x/y/z <mm>' for XYZ-only moves.")
    _print_help()

    def _check_tilt_before_grasp() -> None:
        st = cell.state()
        tilt = tilt_from_vertical_deg(st["tcp_pose"][3:7])
        if args.auto_relevel and top_down_quat is not None and tilt > 2.0:
            _relevel_wrist(cell, top_down_quat)
        elif tilt > 5.0:
            print(f"  [WARN] Wrist tilted {tilt:.1f} deg from vertical (press 'l' to re-level if needed).")

    def _do_grasp_force() -> None:
        nonlocal last_grasp_result
        _check_tilt_before_grasp()
        g_now = float(cell.gripper_state().get("width", float("nan")))
        if math.isfinite(g_now) and g_now >= (max_width_mm / 1000.0 - 0.005):
            print(
                f"  Gripper is already at {g_now*1000:.1f} mm. Drop ('d') first to close before expanding."
            )
            return
        print(
            f"\n[grasp] Closed -> open by {expand_step_mm:.1f} mm steps up to {max_width_mm:.1f} mm "
            f"until {grasp_force_n:.1f} N resistance..."
        )
        res = expand_until_force(
            cell,
            insert_width_m=args.insert_width,
            max_width_m=max_width_mm / 1000.0,
            step_m=expand_step_mm / 1000.0,
            force_n=grasp_force_n,
            stall_lag_m=stall_lag_mm / 1000.0,
            settle_s=0.10,
            verbose=True,
        )
        last_grasp_result = res
        if res["grasped"]:
            print(
                f"[grasp] HOLDING gear at {res['final_width_m']*1000:.2f} mm ({grasp_force_n:.1f} N). "
                "Press 'f' to lift/move in freedrive, or 'd' to drop."
            )
        else:
            print("[grasp] Reached max width without resistance (missed). Press 'd' to re-close.")

    def _do_grasp_stepped() -> None:
        nonlocal last_grasp_result
        _check_tilt_before_grasp()
        g_now = float(cell.gripper_state().get("width", float("nan")))
        if math.isfinite(g_now) and g_now >= (min(steps_mm) / 1000.0 - 0.0005):
            print(
                f"  Gripper is already at {g_now*1000:.1f} mm (>= first step {min(steps_mm):.1f} mm). "
                "Drop ('d') first before re-grasping."
            )
            return

        print(
            f"\n[grasp-stepped] Stepping {steps_mm} mm (probe={probe_force_n:.1f} N, "
            f"tighten +{extra_step_mm:.1f} mm @ {hold_force_n:.1f} N, lag>={stall_lag_mm:.2f} mm, "
            f"wrench>={wrench_thr_n:.1f} N)..."
        )
        res = stepped_inside_grasp(
            cell,
            step_widths_m=[w / 1000.0 for w in steps_mm],
            extra_step_m=extra_step_mm / 1000.0,
            max_tight_width_m=max_tight_mm / 1000.0,
            probe_force_n=probe_force_n,
            hold_force_n=hold_force_n,
            stall_lag_m=stall_lag_mm / 1000.0,
            wrench_threshold_n=wrench_thr_n if wrench_thr_n > 0.0 else None,
            settle_s=0.15,
            verbose=True,
        )
        last_grasp_result = res
        if res["grasped"]:
            print(
                f"[grasp-stepped] HOLDING gear! Contact at {res['contact_width_m']*1000:.1f} mm -> "
                f"tightened to {res['hold_cmd_m']*1000:.1f} mm (measured {res['final_width_m']*1000:.2f} mm)."
            )
            print("                Press 'f' to lift/move in freedrive and test grip tightness, or 'd' to drop.")
        else:
            print("[grasp-stepped] No contact detected up to max step. Try 'd' to re-close.")

    def _do_drop() -> None:
        print(f"[drop] Contracting fingers to {args.insert_width*1000:.1f} mm (force={args.release_force:.1f} N)...")
        res = cell.gripper_move(args.insert_width, args.release_force)
        print(f"[drop] Done: {res}")

    def _do_manual_move(width_mm: float, force_n: float) -> None:
        if not 0.0 <= width_mm <= 140.0:
            print("Refused: width_mm must be between 0 and 140 mm.")
            return
        if not 0.0 <= force_n <= 125.0:
            print("Refused: force_N must be between 0 and 125 N.")
            return
        baseline = None
        if wrench_ok:
            try:
                baseline, _ = tare_wrench(cell, samples=3, delay_s=0.015)
            except Exception:  # noqa: BLE001
                baseline = None
        width_m = width_mm / 1000.0
        print(f"[move] gripper_move(width={width_mm:.2f} mm [{width_m:.5f} m], force={force_n:.1f} N)...")
        res = cell.gripper_move(width_m, force_n)
        gstate = cell.gripper_state()
        raw_w = gstate.get("width", res.get("width", float("nan")))
        meas_mm = float(raw_w) * 1000.0 if raw_w is not None and math.isfinite(float(raw_w)) else float("nan")
        lag_mm = width_mm - meas_mm if math.isfinite(meas_mm) else float("nan")
        df_str = "N/A"
        if baseline is not None:
            try:
                wd = read_wrench_delta(cell, baseline)
                df_str = f"{wd['force_norm']:.2f} N (dFz={wd['dfz']:+.2f} N)"
            except Exception:  # noqa: BLE001
                pass
        print(
            f"[move] meas={meas_mm:.2f} mm | lag={lag_mm:+.2f} mm | "
            f"holding={res.get('holding')} | reached={res.get('reached_goal')} | "
            f"grip_detected={gstate.get('grip_detected')} | |dF|={df_str}"
        )

    pending_cmd = ""
    while True:
        try:
            if pending_cmd:
                raw = pending_cmd
                pending_cmd = ""
            else:
                raw = input("\n[cal-grip] cmd (f/g/gs/d/m/l/x/y/z/gf/gstep/gw/s/h/q): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].lower()

        try:
            if cmd == "f":
                pending_cmd = _run_freedrive_session(cell, args.host, args.token, args.port, wrench_ok)
            elif cmd == "g":
                _do_grasp_force()
            elif cmd == "gs":
                _do_grasp_stepped()
            elif cmd == "d":
                _do_drop()
            elif cmd == "m" and len(parts) in (2, 3):
                w_mm = float(parts[1])
                f_n = float(parts[2]) if len(parts) == 3 else grasp_force_n
                _do_manual_move(w_mm, f_n)
            elif cmd == "gf" and len(parts) == 2:
                grasp_force_n = float(parts[1])
                print(f"  grasp_force_n = {grasp_force_n:.1f} N")
            elif cmd == "gstep" and len(parts) == 2:
                expand_step_mm = float(parts[1])
                print(f"  expand_step_mm = {expand_step_mm:.1f} mm")
            elif cmd == "gw" and len(parts) == 2:
                max_width_mm = float(parts[1])
                print(f"  max_width_mm = {max_width_mm:.1f} mm")
            elif cmd == "l":
                if top_down_quat is None:
                    print("No top_down_quat_xyzw in .robot_calibration.json — run discover_frame.py --freedrive ('t') first.")
                else:
                    _relevel_wrist(cell, top_down_quat)
            elif cmd in ("x", "y", "z") and len(parts) == 2:
                _nudge_xyz(cell, cmd, float(parts[1]))
            elif cmd == "pf" and len(parts) == 2:
                probe_force_n = float(parts[1])
                print(f"  probe_force_n = {probe_force_n:.1f} N")
            elif cmd == "hf" and len(parts) == 2:
                hold_force_n = float(parts[1])
                print(f"  hold_force_n = {hold_force_n:.1f} N")
            elif cmd == "lag" and len(parts) == 2:
                stall_lag_mm = float(parts[1])
                print(f"  stall_lag_mm = {stall_lag_mm:.2f} mm")
            elif cmd == "wf" and len(parts) == 2:
                wrench_thr_n = float(parts[1])
                print(f"  wrench_threshold_n = {wrench_thr_n:.2f} N ({'disabled' if wrench_thr_n <= 0 else 'active'})")
            elif cmd == "steps" and len(parts) >= 2:
                steps_mm = [float(v) for v in parts[1:]]
                max_tight_mm = max(max_tight_mm, max(steps_mm) + extra_step_mm)
                print(f"  steps_mm = {steps_mm} (cap {max_tight_mm:.1f} mm)")
            elif cmd == "extra" and len(parts) == 2:
                extra_step_mm = float(parts[1])
                max_tight_mm = max(steps_mm) + extra_step_mm
                print(f"  extra_step_mm = {extra_step_mm:.1f} mm (cap {max_tight_mm:.1f} mm)")
            elif cmd == "s":
                cal_entry.update(
                    {
                        "gripper_grasp_mode": "force",
                        "gripper_expand_force_n": round(grasp_force_n, 2),
                        "gripper_expand_step_m": round(expand_step_mm / 1000.0, 5),
                        "gripper_max_expand_width_m": round(max_width_mm / 1000.0, 5),
                        "gripper_step_widths_m": [round(w / 1000.0, 5) for w in steps_mm],
                        "gripper_extra_step_m": round(extra_step_mm / 1000.0, 5),
                        "gripper_max_tight_width_m": round(max_tight_mm / 1000.0, 5),
                        "gripper_probe_force_n": round(probe_force_n, 2),
                        "gripper_hold_force_n": round(hold_force_n, 2),
                        "gripper_stall_lag_m": round(stall_lag_mm / 1000.0, 5),
                        "gripper_wrench_threshold_n": round(wrench_thr_n, 2),
                        "updated_at_epoch": round(time.time(), 1),
                    }
                )
                if last_grasp_result and last_grasp_result.get("grasped"):
                    if last_grasp_result.get("contact_width_m") is not None:
                        cal_entry["gripper_last_contact_width_m"] = round(
                            float(last_grasp_result["contact_width_m"]), 5
                        )
                    cal_entry["gripper_last_final_width_m"] = round(
                        float(last_grasp_result["final_width_m"]), 5
                    )
                cal_all[cal_key] = cal_entry
                save_calibration(cal_all, args.cal_file)
                print(f"[save] Saved gripper parameters to {args.cal_file} ({cal_key}).")
            elif cmd == "h":
                _print_help()
            elif cmd == "q":
                break
            else:
                print(f"Unknown command: {raw!r} (type 'h' for help)")
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
