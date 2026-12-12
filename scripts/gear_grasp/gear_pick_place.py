"""Motion-planned inside-out gear pick-and-place policy for UR12e + Robotiq 2F-140 over cell-api.

Supports:
  - Inputting Cartesian pick and deposit coordinates in the robot base frame:
      3D:  x y z              (uses calibrated top-down gripper orientation)
      4D:  x y z yaw_deg      (rotates top-down orientation around base +Z)
      7D:  x y z qx qy qz qw  (explicit full quaternion pose)
  - Size-agnostic inside-out grasping: approaches closed, inserts into the gear bore,
    and expands outward with force limit until resistance is met (verified post-expand
    and post-lift with robotics plugin grasp_helpers.verify_grasp).
  - Force-sensed deposit & relax: descends until UR12e wrist wrench detects bottoming
    out on the table/carrier, lifts +1 mm, contracts the fingers to release, retracts
    +20 cm vertically above the deposited part, and stops.

Usage (inside `conda activate cell-api`):
    # Dry-run plan check (moves nothing):
    python gear_pick_place.py --pick 0.35 -0.15 0.015 --place 0.45 0.15 0.015 --dry-run

    # Air test (+5 cm safety offset, step confirmation):
    python gear_pick_place.py --pick 0.35 -0.15 0.015 --place 0.45 0.15 0.015 --air-test --step-confirm

    # Live run with step confirmation and post-action camera snapshots:
    python gear_pick_place.py --pick 0.35 -0.15 0.015 --place 0.45 0.15 0.015 --step-confirm --snapshot

    # Interactive PoC loop:
    python gear_pick_place.py --interactive --step-confirm
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import sys
import threading
import time
from typing import Any, Sequence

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
    expand_until_force,
    format_pose,
    grasp_helpers,
    load_calibration,
    parse_pose_input,
    probe_surface_z,
    quat_normalize_xyzw,
    read_wrench_delta,
    require_ready_mode,
    stepped_inside_grasp,
    tare_wrench,
)


@dataclasses.dataclass
class PolicyConfig:
    """Motion, gripper, and force-sensing parameters for inside-out gear pick-and-place."""

    # Gripper parameters (Robotiq 2F-140 + tapered pink fingertips)
    grasp_mode: str = "force"  # "force" (4 mm steps closed->open until 80 N) or "stepped" (fixed list + tighten)
    insert_width_m: float = 0.0
    max_expand_width_m: float = 0.140
    expand_step_m: float = 0.004
    grasp_force_n: float = 80.0
    release_force_n: float = 15.0
    grasp_tol_frac: float = 0.02
    grasp_settle_s: float = 0.25
    post_lift_slip_tol_m: float = 0.0015
    # Stepped-mode parameters (used when grasp_mode == "stepped")
    step_widths_m: tuple[float, ...] = (0.020, 0.022, 0.024, 0.026)
    extra_step_m: float = 0.002
    max_tight_width_m: float = 0.028
    probe_force_n: float = 10.0
    hold_force_n: float = 25.0
    stall_lag_m: float = 0.0008
    grasp_wrench_threshold_n: float | None = 1.5

    # Cartesian clearances & speeds (SI: m, m/s)
    approach_clearance_m: float = 0.08
    transit_z_m: float | None = None
    speed_transit_m_s: float = 0.08
    speed_approach_m_s: float = 0.03
    speed_touchdown_m_s: float = 0.008

    # Force-sensed pick & deposit touchdown parameters
    force_pick_touchdown: bool = False  # Auto-enabled when pick is 2D (x, y)
    pick_backoff_m: float = 0.002       # +2 mm upward after pick bottom-out before grasping
    z_search_start_m: float | None = None  # Search start Z for 2D (x, y) inputs
    z_search_floor_m: float | None = None  # Hard safety floor Z for 2D (x, y) inputs
    use_force_touchdown: bool = True
    continuous_force_stop: bool = True  # Default: 100 Hz smooth move_l + cell.stop()
    touchdown_poll_s: float = 0.01      # ~100 Hz wrench polling during continuous descent
    pre_touchdown_offset_m: float = 0.015
    touchdown_search_margin_m: float = 0.008
    touchdown_step_m: float = 0.0015
    touchdown_force_n: float = 10.0     # 10 N ignores light bore-chamfer brush while catching bottom-out
    relax_backoff_m: float = 0.002   # +2 mm upward after deposit bottom-out
    relax_retract_m: float = 0.200   # +20 cm upward above deposited part, then stop
    release_without_contact: bool = False

    # Safety guards
    floor_margin_m: float = 0.003
    allow_below_surface: bool = False
    air_test_offset_m: float = 0.0
    step_confirm: bool = False
    snapshot_cameras: tuple[str, ...] = ()
    snapshot_dir: pathlib.Path = pathlib.Path("runs")


@dataclasses.dataclass
class PlannedCycle:
    """Resolved 7D Cartesian poses and preflight diagnostics for one pick-deposit-relax cycle."""

    pick_pose: list[float]
    place_pose: list[float]
    above_pick: list[float]
    above_place: list[float]
    pre_pick_touchdown: list[float]
    pre_touchdown: list[float]
    z_transit: float
    z_pick_floor: float
    z_touchdown_floor: float
    use_force_pick: bool
    pick_z_unknown: bool
    place_z_unknown: bool
    pick_yaw_deg: float | None
    place_yaw_deg: float | None
    wrist_plan: dict[str, Any] | None
    surface_z_m: float | None
    wrench_available: bool
    wrench_note: str


class InsideGearPolicy:
    """Motion-planned Cartesian policy for inside-out gear picking and force-sensed deposit/relax."""

    def __init__(
        self,
        cell: Any,
        config: PolicyConfig | None = None,
        calibration: dict[str, Any] | None = None,
    ) -> None:
        self.cell = cell
        self.cfg = config or PolicyConfig()
        self.cal = dict(calibration or {})
        self.caps = self.cell.capabilities()

    def _default_orientation(self, state: dict[str, Any]) -> np.ndarray:
        if "top_down_quat_xyzw" in self.cal:
            return quat_normalize_xyzw(self.cal["top_down_quat_xyzw"])
        return quat_normalize_xyzw(state["tcp_pose"][3:7])

    def plan_cycle(
        self,
        pick_coords: Sequence[float],
        place_coords: Sequence[float],
    ) -> PlannedCycle:
        """Resolves poses (2D/3D/4D/7D), checks safety guards, wrist limits, and wrench readiness."""
        state = self.cell.state()
        default_q = self._default_orientation(state)
        surface_z = self.cal.get("surface_z_m")

        pick_z_unknown = len(pick_coords) == 2
        place_z_unknown = len(place_coords) == 2
        use_force_pick = bool(pick_z_unknown or self.cfg.force_pick_touchdown)

        # Search envelope when Z is unknown (2D x, y from vision)
        if self.cfg.z_search_start_m is not None:
            z_search_start = float(self.cfg.z_search_start_m)
        elif surface_z is not None:
            z_search_start = float(surface_z) + 0.045
        else:
            z_search_start = 0.080

        if self.cfg.z_search_floor_m is not None:
            z_search_floor = float(self.cfg.z_search_floor_m)
        elif surface_z is not None and not self.cfg.allow_below_surface:
            z_search_floor = float(surface_z) - max(self.cfg.floor_margin_m, 0.005)
        else:
            z_search_floor = 0.000

        pick_pose, pick_yaw = parse_pose_input(pick_coords, default_q, default_z=z_search_start)
        place_pose, place_yaw = parse_pose_input(place_coords, default_q, default_z=z_search_start)

        # Apply optional air-test Z safety offset
        if self.cfg.air_test_offset_m > 0.0:
            pick_pose[2] += self.cfg.air_test_offset_m
            place_pose[2] += self.cfg.air_test_offset_m

        # Table floor guard (applies to explicit Z inputs)
        if surface_z is not None and not self.cfg.allow_below_surface:
            min_allowed_z = float(surface_z) - self.cfg.floor_margin_m
            if not pick_z_unknown and pick_pose[2] < min_allowed_z:
                raise ValueError(
                    f"Pick Z ({pick_pose[2]:.4f} m) is below calibrated surface floor "
                    f"({min_allowed_z:.4f} m = surface_z {surface_z:.4f} - {self.cfg.floor_margin_m:.4f}). "
                    "Pass --allow-below-surface only if intentional."
                )
            if not place_z_unknown and place_pose[2] < min_allowed_z:
                raise ValueError(
                    f"Place Z ({place_pose[2]:.4f} m) is below calibrated surface floor "
                    f"({min_allowed_z:.4f} m = surface_z {surface_z:.4f} - {self.cfg.floor_margin_m:.4f})."
                )

        # Compute wrist yaw pre-wind check using robotics plugin grasp_helpers.plan_wrist_yaw
        wrist_plan: dict[str, Any] | None = None
        if pick_yaw is not None and place_yaw is not None:
            q_min = self.caps.get("joint_min") or []
            q_max = self.caps.get("joint_max") or []
            q_now = state.get("position") or []
            if q_min and q_max and q_now:
                w_min = float(q_min[-1])
                w_max = float(q_max[-1])
                if math.isfinite(w_min) and math.isfinite(w_max):
                    wrist_plan = grasp_helpers.plan_wrist_yaw(
                        q_wrist_grasp=float(q_now[-1]),
                        delta_yaw=math.radians(place_yaw - pick_yaw),
                        q_min=w_min,
                        q_max=w_max,
                        symmetric_jaw=True,
                    )
                    if wrist_plan.get("prewind_rad", 0.0) != 0.0:
                        prewind_deg = math.degrees(wrist_plan["prewind_rad"])
                        pick_pose, pick_yaw = parse_pose_input(
                            [pick_pose[0], pick_pose[1], pick_pose[2], pick_yaw + prewind_deg],
                            default_q,
                        )
                        place_pose, place_yaw = parse_pose_input(
                            [place_pose[0], place_pose[1], place_pose[2], place_yaw + prewind_deg],
                            default_q,
                        )

        z_transit = (
            float(self.cfg.transit_z_m)
            if self.cfg.transit_z_m is not None
            else max(pick_pose[2], place_pose[2]) + self.cfg.approach_clearance_m
        )
        if z_transit <= max(pick_pose[2], place_pose[2]) + 0.005:
            raise ValueError(
                f"Transit Z ({z_transit:.4f} m) must be safely above both pick Z "
                f"({pick_pose[2]:.4f} m) and place Z ({place_pose[2]:.4f} m)."
            )

        above_pick = list(pick_pose)
        above_pick[2] = z_transit

        above_place = list(place_pose)
        above_place[2] = z_transit

        # Pick force-touchdown envelope
        pre_pick_touchdown = list(pick_pose)
        if pick_z_unknown:
            pre_pick_touchdown[2] = min(z_transit, z_search_start + self.cfg.air_test_offset_m)
            z_pick_floor = z_search_floor
        else:
            pre_pick_touchdown[2] = min(z_transit, pick_pose[2] + self.cfg.pre_touchdown_offset_m)
            z_pick_floor = pick_pose[2] - self.cfg.touchdown_search_margin_m
            if surface_z is not None and not self.cfg.allow_below_surface:
                z_pick_floor = max(z_pick_floor, float(surface_z) - self.cfg.floor_margin_m)
        if z_pick_floor >= pre_pick_touchdown[2]:
            z_pick_floor = pre_pick_touchdown[2] - max(0.004, self.cfg.touchdown_step_m * 2.0)

        # Place force-touchdown envelope
        pre_touchdown = list(place_pose)
        if place_z_unknown:
            pre_touchdown[2] = min(z_transit, z_search_start + self.cfg.air_test_offset_m)
            z_touchdown_floor = z_search_floor
        else:
            pre_touchdown[2] = min(z_transit, place_pose[2] + self.cfg.pre_touchdown_offset_m)
            z_touchdown_floor = place_pose[2] - self.cfg.touchdown_search_margin_m
            if surface_z is not None and not self.cfg.allow_below_surface:
                z_touchdown_floor = max(z_touchdown_floor, float(surface_z) - self.cfg.floor_margin_m)
        if z_touchdown_floor >= pre_touchdown[2]:
            z_touchdown_floor = pre_touchdown[2] - max(0.004, self.cfg.touchdown_step_m * 2.0)

        wrench_ok, wrench_note = check_wrench_available(self.caps, state)

        return PlannedCycle(
            pick_pose=pick_pose,
            place_pose=place_pose,
            above_pick=above_pick,
            above_place=above_place,
            pre_pick_touchdown=pre_pick_touchdown,
            pre_touchdown=pre_touchdown,
            z_transit=z_transit,
            z_pick_floor=z_pick_floor,
            z_touchdown_floor=z_touchdown_floor,
            use_force_pick=use_force_pick,
            pick_z_unknown=pick_z_unknown,
            place_z_unknown=place_z_unknown,
            pick_yaw_deg=pick_yaw,
            place_yaw_deg=place_yaw,
            wrist_plan=wrist_plan,
            surface_z_m=float(surface_z) if surface_z is not None else None,
            wrench_available=wrench_ok,
            wrench_note=wrench_note,
        )

    def print_plan(self, plan: PlannedCycle) -> None:
        print("\n=== PLANNED INSIDE-OUT GEAR PICK-AND-PLACE CYCLE ===")
        print(f"  1. Pre-close gripper:  width={self.cfg.insert_width_m*1000:.1f} mm, force={self.cfg.release_force_n:.1f} N")
        print(f"  2. Hover pick:         {format_pose(plan.above_pick)} @ {self.cfg.speed_transit_m_s:.3f} m/s")
        if plan.use_force_pick:
            mode_label = (
                "continuous move_l + cell.stop()"
                if self.cfg.continuous_force_stop
                else f"stepped probe_surface_z ({self.cfg.touchdown_step_m*1000:.1f} mm)"
            )
            print(
                f"  3. Force pick insert:  {mode_label} from Z={plan.pre_pick_touchdown[2]*1000:.1f} mm "
                f"down to Z>={plan.z_pick_floor*1000:.1f} mm until |dFz|>={self.cfg.touchdown_force_n:.1f} N "
                f"-> +{self.cfg.pick_backoff_m*1000:.1f} mm backoff"
            )
        else:
            print(f"  3. Insert into bore:   {format_pose(plan.pick_pose)} @ {self.cfg.speed_approach_m_s:.3f} m/s")
        if self.cfg.grasp_mode == "stepped":
            steps_s = "/".join(f"{w*1000:.0f}" for w in self.cfg.step_widths_m)
            print(
                f"  4. Inside-out grasp:   stepped [{steps_s}] mm @ {self.cfg.probe_force_n:.1f} N -> "
                f"+{self.cfg.extra_step_m*1000:.1f} mm tighten @ {self.cfg.hold_force_n:.1f} N "
                f"(cap {self.cfg.max_tight_width_m*1000:.1f} mm)"
            )
        else:
            print(
                f"  4. Inside-out grasp:   closed -> open by {self.cfg.expand_step_m*1000:.1f} mm steps up to "
                f"{self.cfg.max_expand_width_m*1000:.1f} mm until {self.cfg.grasp_force_n:.1f} N resistance"
            )
        print(f"  5. Vertical lift:      {format_pose(plan.above_pick)} @ {self.cfg.speed_approach_m_s:.3f} m/s + verify_grasp")
        print(f"  6. Transit to deposit: {format_pose(plan.above_place)} @ {self.cfg.speed_transit_m_s:.3f} m/s")
        print(f"  7. Pre-touchdown:      {format_pose(plan.pre_touchdown)} @ {self.cfg.speed_approach_m_s:.3f} m/s")
        if self.cfg.use_force_touchdown:
            mode_label = "continuous move_l + cell.stop()" if self.cfg.continuous_force_stop else f"stepped probe_surface_z ({self.cfg.touchdown_step_m*1000:.1f} mm)"
            print(
                f"  8. Force touchdown:    {mode_label} down to Z>={plan.z_touchdown_floor*1000:.1f} mm "
                f"until |dFz|>={self.cfg.touchdown_force_n:.1f} N"
            )
        else:
            print(f"  8. Position deposit:   {format_pose(plan.place_pose)} (force touchdown disabled)")
        print(
            f"  9. Relax sequence:     +{self.cfg.relax_backoff_m*1000:.1f} mm backoff -> "
            f"contract fingers ({self.cfg.insert_width_m*1000:.1f} mm) -> "
            f"+{self.cfg.relax_retract_m*1000:.0f} mm vertical retract -> STOP"
        )
        print(
            f"  Diagnostics:           wrench={'OK' if plan.wrench_available else 'UNAVAILABLE'} ({plan.wrench_note}); "
            f"surface_z={'%.4f m' % plan.surface_z_m if plan.surface_z_m is not None else 'uncalibrated'}"
        )
        if plan.wrist_plan is not None:
            print(
                f"  Wrist yaw check:       prewind={math.degrees(plan.wrist_plan['prewind_rad']):+.1f} deg, "
                f"needs_regrasp={plan.wrist_plan['needs_regrasp']}"
            )
        if self.cfg.air_test_offset_m > 0.0:
            print(f"  AIR-TEST MODE:         pick & place shifted +{self.cfg.air_test_offset_m*1000:.0f} mm in Z")

    def _gate(self, label: str) -> None:
        if self.cfg.step_confirm and not confirm_go(label):
            raise KeyboardInterrupt(f"Operator skipped/aborted at: {label}")

    def _snapshot(self, tag: str) -> None:
        if not self.cfg.snapshot_cameras:
            return
        self.cfg.snapshot_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        for cam in self.cfg.snapshot_cameras:
            try:
                jpeg = self.cell.image(cam)
                p = self.cfg.snapshot_dir / f"{ts}_{tag}_{cam}.jpg"
                p.write_bytes(jpeg)
                print(f"    [snapshot] {p}")
            except Exception as exc:  # noqa: BLE001
                print(f"    [snapshot] {cam} failed: {exc}")

    def _verify_inside_grasp(self, move_result: dict[str, Any] | None = None) -> dict[str, Any]:
        """Verifies inside-out grasp using polarity-inverted grasp_helpers.verify_grasp."""
        gstate = self.cell.gripper_state()
        width = float(gstate.get("width", float("nan")))
        driver_holding = bool(
            (move_result or {}).get("holding", False) or gstate.get("grip_detected", False)
        )
        if not math.isfinite(width):
            return {
                "grasped": driver_holding,
                "q_grip": width,
                "margin": float("nan"),
                "driver_holding": driver_holding,
            }
        # Polarity-inverted: empty/missed state = full expansion (max_expand_width_m);
        # released state = insert_width_m. Stall short of max_expand_width_m => grasped!
        check = grasp_helpers.verify_grasp(
            lambda: width,
            empty_closed=self.cfg.max_expand_width_m,
            open_cmd=self.cfg.insert_width_m,
            tol_frac=self.cfg.grasp_tol_frac,
        )
        check["driver_holding"] = driver_holding
        # In air-test mode, the gripper intentionally expands in free air with no gear.
        if self.cfg.air_test_offset_m > 0.0:
            check["grasped_raw"] = check["grasped"]
            check["grasped"] = True
        return check

    def _verify_post_lift_stepped(self, post_expand: dict[str, Any]) -> dict[str, Any]:
        """Verifies gear stayed held after vertical lift in stepped grasp mode."""
        gstate = self.cell.gripper_state()
        w_lift = float(gstate.get("width", float("nan")))
        driver_holding = bool(gstate.get("grip_detected", False))
        w_prev = float(post_expand.get("final_width_m", float("nan")))
        hold_cmd = float(post_expand.get("hold_cmd_m", float("nan")))

        if self.cfg.air_test_offset_m > 0.0:
            return {"grasped": True, "q_grip": w_lift, "driver_holding": driver_holding}

        if math.isfinite(w_lift) and math.isfinite(w_prev):
            drift_out = w_lift - w_prev
            slipped_drift = drift_out > self.cfg.post_lift_slip_tol_m
            snapped_to_cmd = (
                math.isfinite(hold_cmd)
                and (hold_cmd - w_prev) > 0.0005
                and w_lift >= (hold_cmd - 0.0002)
                and not driver_holding
            )
            grasped = not (slipped_drift or snapped_to_cmd)
            return {
                "grasped": grasped,
                "q_grip": w_lift,
                "drift_out_m": drift_out,
                "driver_holding": driver_holding,
            }
        return {"grasped": driver_holding, "q_grip": w_lift, "driver_holding": driver_holding}

    def _guarded_touchdown_stepped(
        self,
        target_pose: Sequence[float],
        z_start: float,
        z_floor: float,
        baseline: np.ndarray,
    ) -> dict[str, Any]:
        """Stepped force-guarded descent using workspace-calibration's probe_surface_z."""
        last_delta: dict[str, Any] = {"dfz": 0.0, "abs_dfz": 0.0}

        def _move_z(z_cmd: float) -> None:
            p = list(target_pose)
            p[2] = float(z_cmd)
            self.cell.move_l(p, speed=self.cfg.speed_touchdown_m_s)

        def _read_z_fk() -> float:
            return float(self.cell.state()["tcp_pose"][2])

        def _read_force() -> float:
            nonlocal last_delta
            last_delta = read_wrench_delta(self.cell, baseline)
            return float(last_delta["abs_dfz"])

        try:
            res = probe_surface_z(
                _move_z,
                _read_z_fk,
                z_start=float(z_start),
                z_min=float(z_floor),
                mode="stiff",
                read_force_fn=_read_force,
                step_m=self.cfg.touchdown_step_m,
                force_threshold_n=self.cfg.touchdown_force_n,
                retreat_m=0.0,  # Caller performs explicit backoff & retract
            )
            return {
                "contact": True,
                "z_contact": float(res["surface_z"]),
                "dfz_n": float(last_delta["dfz"]),
                "abs_dfz_n": float(last_delta["abs_dfz"]),
                "steps": int(res["steps"]),
            }
        except RuntimeError:
            z_now = float(self.cell.state()["tcp_pose"][2])
            return {
                "contact": False,
                "z_contact": z_now,
                "dfz_n": float(last_delta["dfz"]),
                "abs_dfz_n": float(last_delta["abs_dfz"]),
                "steps": -1,
            }

    def _guarded_touchdown_continuous(
        self,
        target_pose: Sequence[float],
        z_floor: float,
        baseline: np.ndarray,
    ) -> dict[str, Any]:
        """Smooth slow move_l with a concurrent wrench-polling thread calling cell.stop()."""
        target = list(target_pose)
        target[2] = float(z_floor)

        done_evt = threading.Event()
        contact_evt = threading.Event()
        trigger_info: dict[str, float] = {"dfz": 0.0, "abs_dfz": 0.0}

        def _monitor() -> None:
            poll_s = max(0.005, float(self.cfg.touchdown_poll_s))
            while not done_evt.is_set():
                try:
                    d = read_wrench_delta(self.cell, baseline)
                except Exception:  # noqa: BLE001
                    time.sleep(poll_s)
                    continue
                # Single-sample trip at touchdown_force_n (default 10 N >> ~0.12 N sensor noise)
                if d["abs_dfz"] >= self.cfg.touchdown_force_n:
                    trigger_info["dfz"] = float(d["dfz"])
                    trigger_info["abs_dfz"] = float(d["abs_dfz"])
                    contact_evt.set()
                    try:
                        self.cell.stop()
                    except Exception:  # noqa: BLE001
                        pass
                    return
                time.sleep(poll_s)

        mon = threading.Thread(target=_monitor, daemon=True)
        mon.start()
        try:
            self.cell.move_l(target, speed=self.cfg.speed_touchdown_m_s)
        except Exception as exc:  # noqa: BLE001
            if not contact_evt.is_set():
                done_evt.set()
                mon.join(timeout=2.0)
                raise RuntimeError(f"move_l failed during continuous touchdown: {exc}") from exc
        finally:
            done_evt.set()
            mon.join(timeout=2.0)

        time.sleep(0.05)
        z_now = float(self.cell.state()["tcp_pose"][2])
        if not contact_evt.is_set():
            final_d = read_wrench_delta(self.cell, baseline)
            trigger_info["dfz"] = float(final_d["dfz"])
            trigger_info["abs_dfz"] = float(final_d["abs_dfz"])
            if final_d["abs_dfz"] >= self.cfg.touchdown_force_n:
                contact_evt.set()

        return {
            "contact": contact_evt.is_set(),
            "z_contact": z_now,
            "dfz_n": trigger_info["dfz"],
            "abs_dfz_n": trigger_info["abs_dfz"],
            "steps": 0,
        }

    def _run_force_touchdown(
        self,
        target_pose: Sequence[float],
        z_start: float,
        z_floor: float,
        baseline: np.ndarray,
    ) -> dict[str, Any]:
        if self.cfg.continuous_force_stop:
            return self._guarded_touchdown_continuous(target_pose, z_floor, baseline)
        return self._guarded_touchdown_stepped(target_pose, z_start, z_floor, baseline)

    def _safe_backoff_z(
        self,
        backoff_m: float,
        baseline: np.ndarray | None,
        label: str,
    ) -> list[float]:
        """Lifts vertically by backoff_m from live tcp_pose, tolerating UR tiny-move arrival deadband."""
        cur_pose = list(self.cell.state()["tcp_pose"])
        z_start = float(cur_pose[2])
        target = list(cur_pose)
        target[2] = z_start + float(backoff_m)
        lift_speed = max(float(self.cfg.speed_touchdown_m_s), 0.02)
        print(
            f"      {label}: backing up +{backoff_m*1000:.1f} mm "
            f"(Z={z_start*1000:.2f} -> {target[2]*1000:.2f} mm)..."
        )
        try:
            self.cell.move_l(target, speed=lift_speed)
            return target
        except Exception as exc:  # noqa: BLE001
            if "aborted: the arm stopped" not in str(exc):
                raise
            z_after = float(self.cell.state()["tcp_pose"][2])
            unloaded = False
            dfz_msg = ""
            if baseline is not None:
                try:
                    d = read_wrench_delta(self.cell, baseline)
                    dfz_msg = f", dFz={d['dfz']:+.2f} N"
                    unloaded = d["abs_dfz"] < min(3.0, 0.4 * self.cfg.touchdown_force_n)
                except Exception:  # noqa: BLE001
                    pass
            if unloaded or (z_after >= z_start + 0.3 * float(backoff_m)):
                print(
                    f"      [backoff] Minor arrival tolerance ({exc}); "
                    f"cleared at Z={z_after*1000:.2f} mm{dfz_msg} — continuing."
                )
                cur_after = list(self.cell.state()["tcp_pose"])
                return cur_after
            # Still preloaded: retry once with an extra +2 mm to break free cleanly
            retry_target = list(self.cell.state()["tcp_pose"])
            retry_target[2] = z_after + float(backoff_m) + 0.002
            print(
                f"      [backoff] Still loaded ({exc}{dfz_msg}); retrying lift to "
                f"Z={retry_target[2]*1000:.2f} mm..."
            )
            self.cell.move_l(retry_target, speed=lift_speed)
            return retry_target

    def execute_cycle(
        self,
        pick_coords: Sequence[float],
        place_coords: Sequence[float],
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Plans and executes one inside-out gear pick, deposit, and force-sensed relax cycle."""
        plan = self.plan_cycle(pick_coords, place_coords)
        self.print_plan(plan)

        if dry_run:
            return {"status": "dry_run", "plan": plan}

        # Verify robot state & required commands before moving anything
        state = self.cell.state()
        require_ready_mode(state)
        if "move_l" not in (self.caps.get("commands") or []):
            raise RuntimeError("This cell does not support 'move_l'.")
        if (self.cfg.use_force_touchdown or plan.use_force_pick) and not plan.wrench_available:
            raise RuntimeError(
                f"Force-sensed touchdown requested, but wrench is unavailable ({plan.wrench_note}). "
                "Run `python discover_frame.py --inspect` to check measured fields, or pass "
                "--no-force-touchdown (and explicit Z) to fall back to calibrated Z positioning."
            )

        with SafeMotionContext(self.cell):
            # 1. Pre-close gripper for inside insertion
            self._gate("Step 1/8: Contract gripper for bore insertion")
            print(f"[1/8] Contracting gripper to {self.cfg.insert_width_m*1000:.1f} mm...")
            self.cell.gripper_move(self.cfg.insert_width_m, self.cfg.release_force_n)
            time.sleep(self.cfg.grasp_settle_s)

            # 2. Hover above pick
            self._gate("Step 2/8: Move above pick coordinate")
            print(f"[2/8] Moving to hover pick: {format_pose(plan.above_pick)}")
            self.cell.move_l(plan.above_pick, speed=self.cfg.speed_transit_m_s)

            # 3. Insert into bore (force-sensed bottom-out + 2 mm backoff when Z unknown or enabled)
            pick_td: dict[str, Any] | None = None
            if plan.use_force_pick and self.cfg.air_test_offset_m == 0.0:
                self._gate("Step 3/8: Force-sensed descent into bore -> bottom out -> +2 mm backoff")
                print(f"[3/8] Approaching pre-pick search height: {format_pose(plan.pre_pick_touchdown)}")
                self.cell.move_l(plan.pre_pick_touchdown, speed=self.cfg.speed_approach_m_s)
                pick_baseline, pick_std = tare_wrench(self.cell, samples=5, delay_s=0.02)
                print(
                    f"      Wrench tared: Fz0={pick_baseline[2]:+.2f} N (std={pick_std[2]:.2f} N); "
                    f"descending until |dFz|>={self.cfg.touchdown_force_n:.1f} N..."
                )
                pick_td = self._run_force_touchdown(
                    plan.pick_pose,
                    plan.pre_pick_touchdown[2],
                    plan.z_pick_floor,
                    pick_baseline,
                )
                print(
                    f"      Pick touchdown: contact={pick_td['contact']}, "
                    f"z_contact={pick_td['z_contact']*1000:.2f} mm, dFz={pick_td['dfz_n']:+.2f} N"
                )
                if not pick_td["contact"]:
                    print(
                        "      [ABORT] No bottom-out force detected during pick descent — "
                        "retreating vertically without grasping!"
                    )
                    self.cell.move_l(plan.above_pick, speed=self.cfg.speed_approach_m_s)
                    return {
                        "status": "no_pick_touchdown_contact",
                        "pick_touchdown": pick_td,
                    }
                self._safe_backoff_z(
                    self.cfg.pick_backoff_m,
                    pick_baseline,
                    "Pick backoff",
                )
            else:
                self._gate("Step 3/8: Descend vertically into gear bore")
                print(f"[3/8] Descending into bore: {format_pose(plan.pick_pose)}")
                self.cell.move_l(plan.pick_pose, speed=self.cfg.speed_approach_m_s)

            # 4. Inside-out grasp (closed -> open until 80 N by default, or stepped)
            self._gate("Step 4/8: Expand gripper outward until resistance (inside grasp)")
            if self.cfg.grasp_mode == "stepped":
                steps_mm_str = ", ".join(f"{w*1000:.0f}" for w in self.cfg.step_widths_m)
                print(
                    f"[4/8] Stepped inside-out grasp [{steps_mm_str}] mm "
                    f"(probe={self.cfg.probe_force_n:.1f} N, hold={self.cfg.hold_force_n:.1f} N)..."
                )
                v_post_expand = stepped_inside_grasp(
                    self.cell,
                    step_widths_m=self.cfg.step_widths_m,
                    extra_step_m=self.cfg.extra_step_m,
                    max_tight_width_m=self.cfg.max_tight_width_m,
                    probe_force_n=self.cfg.probe_force_n,
                    hold_force_n=self.cfg.hold_force_n,
                    stall_lag_m=self.cfg.stall_lag_m,
                    wrench_threshold_n=self.cfg.grasp_wrench_threshold_n,
                    settle_s=self.cfg.grasp_settle_s,
                    verbose=True,
                    air_test=(self.cfg.air_test_offset_m > 0.0),
                )
            else:
                print(
                    f"[4/8] Expanding closed -> open by {self.cfg.expand_step_m*1000:.1f} mm steps up to "
                    f"{self.cfg.max_expand_width_m*1000:.1f} mm until {self.cfg.grasp_force_n:.1f} N resistance..."
                )
                v_post_expand = expand_until_force(
                    self.cell,
                    insert_width_m=self.cfg.insert_width_m,
                    max_width_m=self.cfg.max_expand_width_m,
                    step_m=self.cfg.expand_step_m,
                    force_n=self.cfg.grasp_force_n,
                    tol_frac=self.cfg.grasp_tol_frac,
                    settle_s=min(self.cfg.grasp_settle_s, 0.10),
                    verbose=True,
                    air_test=(self.cfg.air_test_offset_m > 0.0),
                )

            print(
                f"      Post-expand check: grasped={v_post_expand['grasped']}, "
                f"width={v_post_expand['q_grip']*1000:.2f} mm, "
                f"driver_holding={v_post_expand['driver_holding']}"
            )
            if not v_post_expand["grasped"]:
                print("      [ABORT] Inside grasp missed — contracting and retreating vertically!")
                self.cell.gripper_move(self.cfg.insert_width_m, self.cfg.release_force_n)
                self.cell.move_l(plan.above_pick, speed=self.cfg.speed_approach_m_s)
                return {
                    "status": "missed_grasp",
                    "stage": "post_expand",
                    "verify": v_post_expand,
                }

            # 5. Vertical lift clear of table & second grasp check
            self._gate("Step 5/8: Lift gear vertically to transit height")
            print(f"[5/8] Lifting vertically to {format_pose(plan.above_pick)}")
            self.cell.move_l(plan.above_pick, speed=self.cfg.speed_approach_m_s)
            self._snapshot("post_lift")

            v_post_lift = self._verify_post_lift_stepped(v_post_expand)
            print(
                f"      Post-lift check:   grasped={v_post_lift['grasped']}, "
                f"width={v_post_lift['q_grip']*1000:.2f} mm"
            )
            if not v_post_lift["grasped"]:
                print("      [ABORT] Gear slipped during lift — contracting gripper and stopping at hover!")
                self.cell.gripper_move(self.cfg.insert_width_m, self.cfg.release_force_n)
                return {
                    "status": "slipped_on_lift",
                    "stage": "post_lift",
                    "verify": v_post_lift,
                }

            # 6. Transit to hover above deposit
            self._gate("Step 6/8: Transit horizontally above deposit coordinate")
            print(f"[6/8] Transiting to hover place: {format_pose(plan.above_place)}")
            self.cell.move_l(plan.above_place, speed=self.cfg.speed_transit_m_s)

            # 7. Deposit descent with force-sensed bottom-out check
            place_baseline: np.ndarray | None = None
            if self.cfg.use_force_touchdown and self.cfg.air_test_offset_m == 0.0:
                self._gate("Step 7/8: Approach pre-touchdown and descend until bottom-out force")
                print(f"[7/8] Approaching pre-touchdown: {format_pose(plan.pre_touchdown)}")
                self.cell.move_l(plan.pre_touchdown, speed=self.cfg.speed_approach_m_s)
                place_baseline, std = tare_wrench(self.cell, samples=5, delay_s=0.02)
                print(
                    f"      Wrench tared: Fz0={place_baseline[2]:+.2f} N (std={std[2]:.2f} N); "
                    f"descending until |dFz|>={self.cfg.touchdown_force_n:.1f} N..."
                )
                td = self._run_force_touchdown(
                    plan.place_pose,
                    plan.pre_touchdown[2],
                    plan.z_touchdown_floor,
                    place_baseline,
                )

                print(
                    f"      Touchdown result: contact={td['contact']}, "
                    f"z_contact={td['z_contact']*1000:.2f} mm, dFz={td['dfz_n']:+.2f} N"
                )
                if not td["contact"] and not self.cfg.release_without_contact:
                    print(
                        "      [ABORT] No bottom-out force detected before floor limit — "
                        "refusing mid-air release; retreating vertically while holding part!"
                    )
                    self.cell.move_l(plan.above_place, speed=self.cfg.speed_approach_m_s)
                    return {
                        "status": "no_touchdown_contact",
                        "touchdown": td,
                    }
                z_contact = float(td["z_contact"])
            else:
                self._gate("Step 7/8: Descend to deposit height (position mode)")
                print(f"[7/8] Descending to deposit pose: {format_pose(plan.place_pose)}")
                self.cell.move_l(plan.place_pose, speed=self.cfg.speed_approach_m_s)
                z_contact = float(self.cell.state()["tcp_pose"][2])
                td = {"contact": False, "z_contact": z_contact, "dfz_n": 0.0, "steps": 0}

            # 8. Exact Relax Sequence: backoff -> contract fingers -> +20 cm vertical retract -> stop
            self._gate("Step 8/8: Relax (backoff -> contract fingers -> +20 cm up -> stop)")
            print("[8/8] Relaxing...")
            self._safe_backoff_z(self.cfg.relax_backoff_m, place_baseline, "Relax backoff")

            print(f"      Contracting fingers to {self.cfg.insert_width_m*1000:.1f} mm...")
            self.cell.gripper_move(self.cfg.insert_width_m, self.cfg.release_force_n)
            time.sleep(self.cfg.grasp_settle_s)

            retract_pose = list(plan.place_pose)
            retract_pose[2] = z_contact + self.cfg.relax_retract_m
            print(
                f"      Retracting +{self.cfg.relax_retract_m*1000:.0f} mm vertically above deposit "
                f"(Z={retract_pose[2]*1000:.2f} mm) and stopping..."
            )
            self.cell.move_l(retract_pose, speed=self.cfg.speed_approach_m_s)
            self._snapshot("post_deposit")

        print("[DONE] Gear picked, deposited, relaxed (+1 mm / contract / +20 cm), and stopped.")
        return {
            "status": "success",
            "grasp_width_m": float(v_post_expand["q_grip"]),
            "pick_touchdown": pick_td,
            "touchdown": td,
            "final_pose": retract_pose,
        }


# ---------------------------------------------------------------------------
# Mock Cell (for offline --mock --dry-run inspection)
# ---------------------------------------------------------------------------
class _OfflineMockCell:
    def capabilities(self) -> dict[str, Any]:
        return {
            "robot": "ur12e-mock",
            "joint_names": [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
            "joint_min": [-2 * math.pi] * 6,
            "joint_max": [2 * math.pi] * 6,
            "joint_velocity_max": [3.14] * 6,
            "commands": ["move_j", "move_l", "freedrive", "stop"],
            "measured": ["position", "velocity", "effort", "tcp_pose", "wrench"],
        }

    def state(self) -> dict[str, Any]:
        return {
            "mode": "ready",
            "position": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
            "tcp_pose": [0.35, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0],
            "wrench": [0.0, 0.0, -1.2, 0.0, 0.0, 0.0],
        }

    def gripper_state(self) -> dict[str, Any]:
        return {"width": 0.0, "busy": False, "grip_detected": False}


def _parse_interactive_pose(prompt: str) -> list[float] | None:
    raw = input(prompt).strip()
    if not raw or raw.lower() in ("q", "quit", "exit"):
        return None
    return [float(tok) for tok in raw.replace(",", " ").split()]


def _resolve_cal_entry(
    cal_all: dict[str, Any],
    host: str,
    robot: str,
) -> tuple[str | None, dict[str, Any]]:
    """Looks up calibration for robot@host, falling back to a lone entry when mocking/testing."""
    exact = calibration_key(host, robot)
    if exact in cal_all:
        return exact, cal_all[exact]
    if len(cal_all) == 1:
        only_key = next(iter(cal_all))
        print(f"[cal] Key {exact!r} not found; using sole calibration entry {only_key!r}.")
        return only_key, cal_all[only_key]
    return None, {}


def _resolve_from_cal_poses(
    cal_entry: dict[str, Any],
    pick_arg: list[float] | None,
    place_arg: list[float] | None,
    full_pose: bool = False,
) -> tuple[list[float], list[float]]:
    """Fills missing --pick / --place from sample_pick_pose / sample_place_pose in calibration."""
    if pick_arg is None:
        raw_pick = cal_entry.get("sample_pick_pose")
        if not raw_pick or len(raw_pick) < 3:
            raise ValueError(
                "Calibration file has no 'sample_pick_pose'. "
                "Record it with `discover_frame.py --freedrive` (key 'g') or pass --pick."
            )
        pick_arg = list(raw_pick[:7] if full_pose and len(raw_pick) >= 7 else raw_pick[:3])
    if place_arg is None:
        raw_place = cal_entry.get("sample_place_pose")
        if not raw_place or len(raw_place) < 3:
            raise ValueError(
                "Calibration file has no 'sample_place_pose'. "
                "Record it with `discover_frame.py --freedrive` (key 'd') or pass --place."
            )
        place_arg = list(raw_place[:7] if full_pose and len(raw_place) >= 7 else raw_place[:3])
    return pick_arg, place_arg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inside-out gear pick-and-place PoC policy for UR12e + Robotiq 2F-140 over cell-api."
    )
    p.add_argument("--host", default=DEFAULT_HOST, help=f"Cell IP (default: {DEFAULT_HOST})")
    p.add_argument("--token", default=None, help="Team token (default: $CELL_TOKEN)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--cal-file", type=pathlib.Path, default=DEFAULT_CALIBRATION_PATH)
    p.add_argument("--mock", action="store_true", help="Use offline mock cell (only valid with --dry-run)")

    # Coordinates (2D: x y | 3D: x y z | 4D: x y z yaw_deg | 7D: x y z qx qy qz qw)
    p.add_argument(
        "--pick",
        type=float,
        nargs="+",
        help="Pick pose in base frame: x y (force-sensed Z), x y z [yaw_deg], or 7D pose (metres)",
    )
    p.add_argument(
        "--place",
        type=float,
        nargs="+",
        help="Deposit pose in base frame: x y (force-sensed Z), x y z [yaw_deg], or 7D pose (metres)",
    )
    p.add_argument(
        "--from-cal",
        action="store_true",
        help="Read sample_pick_pose and sample_place_pose from --cal-file (.robot_calibration.json)",
    )
    p.add_argument(
        "--from-cal-full-pose",
        action="store_true",
        help="With --from-cal, keep full 7D recorded quaternions instead of calibrated top_down_quat_xyzw",
    )
    p.add_argument("--interactive", action="store_true", help="Loop prompting for pick & place coordinates")

    # Gripper & force tuning
    p.add_argument(
        "--grasp-mode",
        choices=("force", "stepped"),
        default=None,
        help="Inside-out grasp strategy: 'force' (closed->open until 80 N, default) or 'stepped' (20/22/24/26 mm)",
    )
    p.add_argument("--insert-width", type=float, default=0.0, help="Contracted width m (default: 0.0)")
    p.add_argument(
        "--max-expand-width",
        type=float,
        default=None,
        help="Force-mode max outward expansion width m (default: saved in JSON or 0.140)",
    )
    p.add_argument(
        "--expand-step-mm",
        type=float,
        default=None,
        help="Force-mode outward step increment in mm (default: saved in JSON or 4.0)",
    )
    p.add_argument(
        "--grasp-force",
        type=float,
        default=None,
        help="Force-mode outward grip force N (default: saved in JSON or 80.0)",
    )
    p.add_argument(
        "--grasp-steps-mm",
        type=float,
        nargs="+",
        default=None,
        help="Stepped-mode outward widths in mm (default: saved in JSON or 20 22 24 26)",
    )
    p.add_argument("--grasp-extra-step-mm", type=float, default=None, help="Tighten extra step mm on contact (default: 2.0)")
    p.add_argument("--grasp-max-tight-mm", type=float, default=None, help="Hard max width cap mm (default: max(steps)+extra)")
    p.add_argument("--probe-force", type=float, default=None, help="Stepped-mode probing force N (default: 10)")
    p.add_argument("--hold-force", type=float, default=None, help="Stepped-mode tighten/hold force N (default: 25)")
    p.add_argument("--stall-lag-mm", type=float, default=None, help="Stepped-mode lag threshold mm (default: 0.8)")
    p.add_argument("--grasp-wrench-n", type=float, default=None, help="Stepped-mode wrist |dF| trigger N (default: 1.5; 0=off)")
    p.add_argument(
        "--force-pick-touchdown",
        action="store_true",
        help="Force bottom-out + 2 mm backoff on pick even when explicit Z is passed (automatic for 2D x y)",
    )
    p.add_argument("--pick-backoff-mm", type=float, default=2.0, help="Upward backoff after pick bottom-out mm (default: 2.0)")
    p.add_argument("--z-search-start", type=float, default=None, help="Start Z (m) for 2D (x, y) force-sensed descent")
    p.add_argument("--z-search-floor", type=float, default=None, help="Hard floor Z (m) for 2D (x, y) force-sensed descent")
    p.add_argument("--touchdown-force", type=float, default=10.0, help="Bottom-out |dFz| threshold N (default: 10.0)")
    p.add_argument("--touchdown-step-mm", type=float, default=1.5, help="Stepped touchdown increment mm (default: 1.5)")
    p.add_argument(
        "--touchdown-search-mm",
        type=float,
        default=20.0,
        help="Max search travel below nominal place Z in mm (default: 20.0, clamped by calibrated surface_z)",
    )
    p.add_argument(
        "--stepped-touchdown",
        action="store_true",
        help="Use stepped probe_surface_z instead of the default 100 Hz continuous force-stop move_l",
    )
    p.add_argument(
        "--continuous-force-stop",
        action="store_true",
        help="(Default) Use smooth slow move_l + 100 Hz wrench thread calling cell.stop()",
    )
    p.add_argument(
        "--no-force-touchdown",
        action="store_true",
        help="Disable wrench bottom-out detection and use nominal place Z directly",
    )
    p.add_argument(
        "--release-without-contact",
        action="store_true",
        help="Allow release even if touchdown force threshold is not triggered",
    )

    # Speeds & clearances
    p.add_argument("--approach-clearance", type=float, default=0.08, help="Transit clearance above max Z in m (default: 0.08)")
    p.add_argument("--transit-z", type=float, default=None, help="Explicit absolute transit Z in m")
    p.add_argument("--speed-transit", type=float, default=0.08, help="Horizontal transit speed m/s (default: 0.08)")
    p.add_argument("--speed-approach", type=float, default=0.03, help="Vertical approach/lift speed m/s (default: 0.03)")
    p.add_argument("--speed-touchdown", type=float, default=0.008, help="Touchdown speed m/s (default: 0.008)")
    p.add_argument("--relax-backoff-mm", type=float, default=1.0, help="Upward backoff before contracting fingers mm (default: 1.0)")
    p.add_argument("--relax-retract-cm", type=float, default=20.0, help="Final vertical retract above deposit cm (default: 20.0)")

    # Execution & safety modes
    p.add_argument("--dry-run", action="store_true", help="Print planned waypoints & checks without moving robot")
    p.add_argument("--air-test", action="store_true", help="Offset pick & place +5 cm upward to test safely in free air")
    p.add_argument("--step-confirm", action="store_true", help='Require typing "go" before each motion stage')
    p.add_argument("--allow-below-surface", action="store_true", help="Disable calibrated surface_z floor guard")
    p.add_argument("--snapshot", action="store_true", help="Save cam1 & cam2 snapshots post-lift and post-deposit")
    p.add_argument("--cameras", nargs="*", default=["cam1", "cam2"], help="Camera names for --snapshot")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mock and not args.dry_run:
        print("Error: --mock can only be used together with --dry-run.", file=sys.stderr)
        return 2
    if not args.interactive and not args.from_cal and (args.pick is None or args.place is None):
        print("Error: specify both --pick and --place, use --from-cal, or use --interactive.", file=sys.stderr)
        return 2

    cell = _OfflineMockCell() if args.mock else connect_cell(host=args.host, token=args.token, port=args.port)
    caps = cell.capabilities()
    cal_all = load_calibration(args.cal_file)
    cal_key_used, cal_entry = _resolve_cal_entry(cal_all, args.host, caps.get("robot", "unknown"))
    if cal_key_used:
        print(f"[cal] Loaded calibration {cal_key_used!r} from {args.cal_file}")

    pick_coords = args.pick
    place_coords = args.place
    if args.from_cal:
        try:
            pick_coords, place_coords = _resolve_from_cal_poses(
                cal_entry,
                pick_coords,
                place_coords,
                full_pose=args.from_cal_full_pose,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    grasp_mode = args.grasp_mode or str(cal_entry.get("gripper_grasp_mode", "force"))
    max_expand_width_m = (
        float(args.max_expand_width)
        if args.max_expand_width is not None
        else float(cal_entry.get("gripper_max_expand_width_m", 0.140))
    )
    expand_step_m = (
        args.expand_step_mm / 1000.0
        if args.expand_step_mm is not None
        else float(cal_entry.get("gripper_expand_step_m", 0.004))
    )
    grasp_force_n = (
        float(args.grasp_force)
        if args.grasp_force is not None
        else float(cal_entry.get("gripper_expand_force_n", 80.0))
    )
    step_widths_m = (
        tuple(w / 1000.0 for w in args.grasp_steps_mm)
        if args.grasp_steps_mm is not None
        else tuple(float(w) for w in cal_entry.get("gripper_step_widths_m", (0.020, 0.022, 0.024, 0.026)))
    )
    extra_step_m = (
        args.grasp_extra_step_mm / 1000.0
        if args.grasp_extra_step_mm is not None
        else float(cal_entry.get("gripper_extra_step_m", 0.002))
    )
    max_tight_width_m = (
        args.grasp_max_tight_mm / 1000.0
        if args.grasp_max_tight_mm is not None
        else float(cal_entry.get("gripper_max_tight_width_m", max(step_widths_m) + extra_step_m))
    )
    probe_force_n = (
        float(args.probe_force)
        if args.probe_force is not None
        else float(cal_entry.get("gripper_probe_force_n", 10.0))
    )
    hold_force_n = (
        float(args.hold_force)
        if args.hold_force is not None
        else float(cal_entry.get("gripper_hold_force_n", 25.0))
    )
    stall_lag_m = (
        args.stall_lag_mm / 1000.0
        if args.stall_lag_mm is not None
        else float(cal_entry.get("gripper_stall_lag_m", 0.0008))
    )
    raw_wrench_n = (
        float(args.grasp_wrench_n)
        if args.grasp_wrench_n is not None
        else float(cal_entry.get("gripper_wrench_threshold_n", 1.5))
    )
    grasp_wrench_threshold_n = raw_wrench_n if raw_wrench_n > 0.0 else None

    cfg = PolicyConfig(
        grasp_mode=grasp_mode,
        insert_width_m=args.insert_width,
        max_expand_width_m=max_expand_width_m,
        expand_step_m=expand_step_m,
        grasp_force_n=grasp_force_n,
        step_widths_m=step_widths_m,
        extra_step_m=extra_step_m,
        max_tight_width_m=max_tight_width_m,
        probe_force_n=probe_force_n,
        hold_force_n=hold_force_n,
        stall_lag_m=stall_lag_m,
        grasp_wrench_threshold_n=grasp_wrench_threshold_n,
        approach_clearance_m=args.approach_clearance,
        transit_z_m=args.transit_z,
        speed_transit_m_s=args.speed_transit,
        speed_approach_m_s=args.speed_approach,
        speed_touchdown_m_s=args.speed_touchdown,
        force_pick_touchdown=args.force_pick_touchdown,
        pick_backoff_m=args.pick_backoff_mm / 1000.0,
        z_search_start_m=args.z_search_start,
        z_search_floor_m=args.z_search_floor,
        use_force_touchdown=not args.no_force_touchdown,
        continuous_force_stop=not args.stepped_touchdown,
        touchdown_step_m=args.touchdown_step_mm / 1000.0,
        touchdown_search_margin_m=args.touchdown_search_mm / 1000.0,
        touchdown_force_n=args.touchdown_force,
        relax_backoff_m=args.relax_backoff_mm / 1000.0,
        relax_retract_m=args.relax_retract_cm / 100.0,
        release_without_contact=args.release_without_contact or args.air_test,
        allow_below_surface=args.allow_below_surface,
        air_test_offset_m=0.05 if args.air_test else 0.0,
        step_confirm=args.step_confirm,
        snapshot_cameras=tuple(args.cameras) if args.snapshot else (),
    )

    policy = InsideGearPolicy(cell, config=cfg, calibration=cal_entry)

    if args.interactive:
        print("Interactive Inside-Out Gear Pick-and-Place PoC")
        print("Enter coordinates in metres in robot base frame: 'x y' (force Z), 'x y z', or 'x y z yaw_deg' (or 'q' to quit).")
        while True:
            try:
                pick = _parse_interactive_pose("\nPick  (x y [z [yaw_deg]]): ")
                if pick is None:
                    break
                place = _parse_interactive_pose("Place (x y [z [yaw_deg]]): ")
                if place is None:
                    break
                res = policy.execute_cycle(pick, place, dry_run=args.dry_run)
                print(f"Cycle outcome: {res['status']}")
            except KeyboardInterrupt:
                print("\nAborted by user.")
                break
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR: {exc}", file=sys.stderr)
        return 0

    res = policy.execute_cycle(pick_coords, place_coords, dry_run=args.dry_run)
    return 0 if res["status"] in ("success", "dry_run") else 1


if __name__ == "__main__":
    sys.exit(main())
