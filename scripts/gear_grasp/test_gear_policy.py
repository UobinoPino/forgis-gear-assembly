"""Offline unit tests for cell_helpers, discover_frame, and gear_pick_place.

Runs completely offline using a physics-aware MockCell — touches no network or robot.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time
import unittest
from typing import Any

import numpy as np

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.gear_grasp.cell_helpers import (
    parse_pose_input,
    quat_xyzw_to_rotmat,
    rotate_quat_about_base_z,
    rotmat_to_quat_xyzw,
    stepped_inside_grasp,
    tilt_from_vertical_deg,
    tool_z_axis_in_base,
)
from scripts.gear_grasp.gear_pick_place import InsideGearPolicy, PolicyConfig


class MockCell:
    """Simulates a UR12e + Robotiq 2F-140 cell with configurable bore stall & table contact."""

    def __init__(
        self,
        *,
        bore_stall_width_m: float | None = 0.021,
        report_holding_on_outward: bool = True,
        wrench_spike_at_width_m: float | None = None,
        slip_on_lift: bool = False,
        table_contact_z_m: float | None = 0.018,
        wrench_available: bool = True,
        wrench_bias_fz: float = -4.3,
        wrist_angle_rad: float = 0.0,
        wrist_limits: tuple[float, float] = (-2 * math.pi, 2 * math.pi),
        slow_move_delay_s: float = 0.0,
        abort_short_on_tiny_backoff: bool = False,
    ) -> None:
        self.bore_stall_width_m = bore_stall_width_m
        self.report_holding_on_outward = report_holding_on_outward
        self.wrench_spike_at_width_m = wrench_spike_at_width_m
        self.slip_on_lift = slip_on_lift
        self.table_contact_z_m = table_contact_z_m
        self.wrench_available = wrench_available
        self.wrench_bias_fz = wrench_bias_fz
        self.wrist_limits = wrist_limits
        self.slow_move_delay_s = slow_move_delay_s
        self.abort_short_on_tiny_backoff = abort_short_on_tiny_backoff

        self.pose = [0.30, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0]  # top-down (tool Z = -Z)
        self.joints = [0.0, -1.57, 1.57, -1.57, -1.57, wrist_angle_rad]
        self.width = 0.0159
        self.holding = False
        self.stopped = False
        self.log: list[tuple[str, Any]] = []

    def capabilities(self) -> dict[str, Any]:
        measured = ["position", "velocity", "effort", "tcp_pose"]
        if self.wrench_available:
            measured.append("wrench")
        return {
            "robot": "ur12e-mock",
            "joint_names": ["j1", "j2", "j3", "j4", "j5", "j6"],
            "joint_min": [-2 * math.pi] * 5 + [self.wrist_limits[0]],
            "joint_max": [2 * math.pi] * 5 + [self.wrist_limits[1]],
            "joint_velocity_max": [3.14] * 6,
            "commands": ["move_j", "move_l", "freedrive", "stop"],
            "measured": measured,
        }

    def state(self) -> dict[str, Any]:
        if self.wrench_available:
            fx = 0.1
            fz = self.wrench_bias_fz
            if self.table_contact_z_m is not None and self.pose[2] <= self.table_contact_z_m:
                # Simulate stiff upward table reaction force
                penetration = self.table_contact_z_m - self.pose[2]
                fz += 8.0 + 2000.0 * penetration
            if self.wrench_spike_at_width_m is not None and self.width >= self.wrench_spike_at_width_m:
                fx += 2.4
            wrench = [fx, -0.2, fz, 0.0, 0.0, 0.0]
        else:
            wrench = [float("nan")] * 6
        return {
            "mode": "ready",
            "position": list(self.joints),
            "tcp_pose": list(self.pose),
            "wrench": wrench,
            "speed_scaling": 1.0,
        }

    def gripper_state(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "busy": False,
            "grip_detected": self.holding,
        }

    def gripper_move(self, width: float, force: float) -> dict[str, Any]:
        self.log.append(("gripper_move", round(float(width), 5), float(force)))
        if width > self.width and self.bore_stall_width_m is not None:
            if width > self.bore_stall_width_m:
                self.width = self.bore_stall_width_m
                self.holding = bool(self.report_holding_on_outward)
                return {
                    "width": self.width,
                    "holding": self.holding,
                    "reached_goal": not self.report_holding_on_outward,
                }
        self.width = float(width)
        self.holding = False
        return {"width": self.width, "holding": False, "reached_goal": True}

    def move_l(self, pose: list[float], speed: float = 0.0, acceleration: float = 0.0) -> str:
        self.stopped = False
        start_z = self.pose[2]
        target_z = float(pose[2])
        self.log.append(("move_l", [round(float(v), 5) for v in pose], float(speed)))

        if self.abort_short_on_tiny_backoff and 0.0 < (target_z - start_z) <= 0.0025:
            # Simulate UR moving partway up (clearing table contact) then raising gateway arrival tolerance error
            self.pose = [float(pose[0]), float(pose[1]), target_z - 0.001, *[float(v) for v in pose[3:7]]]
            raise RuntimeError("aborted: the arm stopped 0.0010 from the target")

        if self.slow_move_delay_s > 0.0 and target_z < start_z:
            # Interpolate smoothly downward so continuous force-monitor thread can stop mid-move
            steps = 20
            for i in range(1, steps + 1):
                if self.stopped:
                    raise RuntimeError("stopped by cell.stop()")
                frac = i / steps
                self.pose = [
                    self.pose[0] + (float(pose[0]) - self.pose[0]) * frac if i == 1 else float(pose[0]),
                    float(pose[1]),
                    start_z + (target_z - start_z) * frac,
                    *[float(v) for v in pose[3:7]],
                ]
                time.sleep(self.slow_move_delay_s / steps)
            if self.stopped:
                raise RuntimeError("stopped by cell.stop()")
        else:
            # Simulate lift slip if configured
            if self.slip_on_lift and self.width > 0.018 and target_z > start_z + 0.03:
                self.width = 0.026
                self.holding = False
            self.pose = [float(v) for v in pose]
        return "ok"

    def stop(self) -> str:
        self.stopped = True
        self.log.append(("stop",))
        return "stopped"


class TestPoseAndQuaternionMath(unittest.TestCase):
    def test_top_down_round_trip_and_base_z_yaw(self) -> None:
        q_top = np.array([1.0, 0.0, 0.0, 0.0])  # 180 deg about X -> tool +Z points along base -Z
        tz = tool_z_axis_in_base(q_top)
        np.testing.assert_allclose(tz, [0.0, 0.0, -1.0], atol=1e-9)

        # Rotate +90 deg around base +Z: tool +Z must stay [0, 0, -1], tool +X becomes [0, 1, 0]
        q_rot = rotate_quat_about_base_z(q_top, 90.0)
        rot = quat_xyzw_to_rotmat(q_rot)
        np.testing.assert_allclose(rot[:, 2], [0.0, 0.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(rot[:, 0], [0.0, 1.0, 0.0], atol=1e-9)

        # Round-trip rotmat -> quat -> rotmat
        q_rt = rotmat_to_quat_xyzw(rot)
        np.testing.assert_allclose(quat_xyzw_to_rotmat(q_rt), rot, atol=1e-9)

    def test_parse_pose_3d_4d_7d(self) -> None:
        default_q = [1.0, 0.0, 0.0, 0.0]
        p3, yaw3 = parse_pose_input([0.3, -0.1, 0.02], default_q)
        self.assertEqual(len(p3), 7)
        self.assertEqual(yaw3, 0.0)

        p4, yaw4 = parse_pose_input([0.3, -0.1, 0.02, 45.0], default_q)
        self.assertEqual(len(p4), 7)
        self.assertEqual(yaw4, 45.0)
        np.testing.assert_allclose(tool_z_axis_in_base(p4[3:]), [0.0, 0.0, -1.0], atol=1e-9)

        p7, yaw7 = parse_pose_input([0.3, -0.1, 0.02, 0.0, 1.0, 0.0, 0.0], default_q)
        self.assertIsNone(yaw7)
        self.assertAlmostEqual(float(np.linalg.norm(p7[3:])), 1.0, places=9)


class TestInsideGearPolicy(unittest.TestCase):
    def _fast_cfg(self, **overrides: Any) -> PolicyConfig:
        base = dict(
            grasp_settle_s=0.0,
            continuous_force_stop=False,
            touchdown_step_m=0.002,
            touchdown_force_n=10.0,
            relax_backoff_m=0.001,
            relax_retract_m=0.200,
        )
        base.update(overrides)
        return PolicyConfig(**base)

    def test_success_small_bore_force_80n_and_exact_relax_sequence(self) -> None:
        # Default force mode: closed (0 mm) -> open (140 mm) until 80 N resistance (stalls at 21.0 mm)
        cell = MockCell(bore_stall_width_m=0.021, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg(), calibration={"surface_z_m": 0.010})

        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["grasp_width_m"], 0.021, places=5)
        self.assertTrue(res["touchdown"]["contact"])

        grip_cmds = [entry for entry in cell.log if entry[0] == "gripper_move"]
        self.assertEqual(
            grip_cmds[:7],
            [
                ("gripper_move", 0.0, 15.0),
                ("gripper_move", 0.004, 80.0),
                ("gripper_move", 0.008, 80.0),
                ("gripper_move", 0.012, 80.0),
                ("gripper_move", 0.016, 80.0),
                ("gripper_move", 0.02, 80.0),
                ("gripper_move", 0.024, 80.0),
            ],
        )

        z_contact = res["touchdown"]["z_contact"]
        self.assertLessEqual(z_contact, 0.018 + 1e-6)

        # Verify exact final 3 commands are: +1 mm backoff -> contract to 0.0 -> +200 mm retract
        tail = cell.log[-3:]
        self.assertEqual(tail[0][0], "move_l")
        self.assertAlmostEqual(tail[0][1][2], z_contact + 0.001, places=5)
        self.assertEqual(tail[1], ("gripper_move", 0.0, 15.0))
        self.assertEqual(tail[2][0], "move_l")
        self.assertAlmostEqual(tail[2][1][2], z_contact + 0.200, places=5)

    def test_stepped_mode_small_bore_tightens_plus_one_step(self) -> None:
        cell = MockCell(bore_stall_width_m=0.021, table_contact_z_m=0.018)
        policy = InsideGearPolicy(
            cell,
            config=self._fast_cfg(grasp_mode="stepped"),
            calibration={"surface_z_m": 0.010},
        )
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "success")
        grip_cmds = [entry for entry in cell.log if entry[0] == "gripper_move"]
        self.assertEqual(
            grip_cmds[:4],
            [
                ("gripper_move", 0.0, 15.0),
                ("gripper_move", 0.02, 10.0),
                ("gripper_move", 0.022, 10.0),
                ("gripper_move", 0.024, 25.0),
            ],
        )

    def test_stepped_grasp_lag_only_and_wrench_triggers(self) -> None:
        # Case A: driver returns holding=False & reached_goal=True, but jaw stalls at 21.0 mm on 22.0 mm cmd (1.0 mm lag)
        cell_lag = MockCell(bore_stall_width_m=0.021, report_holding_on_outward=False)
        res_lag = stepped_inside_grasp(cell_lag, settle_s=0.0, verbose=False)
        self.assertTrue(res_lag["grasped"])
        self.assertEqual(res_lag["reasons"], ["lag"])
        self.assertAlmostEqual(res_lag["contact_width_m"], 0.022, places=5)
        self.assertAlmostEqual(res_lag["hold_cmd_m"], 0.024, places=5)

        # Case B: no stall lag, but wrist wrench spikes at 22 mm -> triggers tighten +1 step
        cell_w = MockCell(bore_stall_width_m=None, wrench_spike_at_width_m=0.022)
        res_w = stepped_inside_grasp(cell_w, settle_s=0.0, verbose=False)
        self.assertTrue(res_w["grasped"])
        self.assertEqual(res_w["reasons"], ["wrench"])
        self.assertAlmostEqual(res_w["contact_width_m"], 0.022, places=5)
        self.assertAlmostEqual(res_w["hold_cmd_m"], 0.024, places=5)

    def test_size_agnostic_ring_gear_internal_grasp_force_80n(self) -> None:
        # 116 mm ring gear stalling at 110 mm with the exact same default force=80 N mode
        cell = MockCell(bore_stall_width_m=0.110, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["grasp_width_m"], 0.110, places=5)

    def test_missed_grasp_force_mode_aborts_and_retreats(self) -> None:
        # bore_stall_width_m=None -> expands freely to 140 mm with no resistance -> aborts & retreats
        cell = MockCell(bore_stall_width_m=None, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "missed_grasp")
        self.assertEqual(cell.width, 0.0)
        self.assertAlmostEqual(cell.pose[2], 0.100, places=5)

    def test_missed_grasp_stepped_mode_capped_at_26mm(self) -> None:
        cell = MockCell(bore_stall_width_m=None, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg(grasp_mode="stepped"))
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "missed_grasp")
        max_cmd = max(entry[1] for entry in cell.log if entry[0] == "gripper_move")
        self.assertLessEqual(max_cmd, 0.026 + 1e-6)
        self.assertEqual(cell.width, 0.0)

    def test_slip_on_lift_aborts_before_transit(self) -> None:
        cell = MockCell(bore_stall_width_m=0.021, slip_on_lift=True, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "slipped_on_lift")
        self.assertEqual(cell.width, 0.0)
        self.assertAlmostEqual(cell.pose[0], 0.35, places=4)  # did NOT transit to place X=0.45

    def test_no_touchdown_refuses_midair_drop(self) -> None:
        # No table contact anywhere -> must refuse releasing mid-air and retreat holding part
        cell = MockCell(bore_stall_width_m=0.021, table_contact_z_m=None)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "no_touchdown_contact")
        self.assertTrue(cell.holding)
        self.assertAlmostEqual(cell.pose[2], 0.100, places=5)  # retreated safely above place

    def test_continuous_force_stop_default_10n_and_backoff_tolerance(self) -> None:
        # Tests default continuous_force_stop=True at 10 N + graceful recovery from UR tiny-move arrival abort
        cell = MockCell(
            bore_stall_width_m=0.021,
            table_contact_z_m=0.020,
            slow_move_delay_s=0.25,
            abort_short_on_tiny_backoff=True,
        )
        policy = InsideGearPolicy(
            cell,
            config=self._fast_cfg(
                continuous_force_stop=True,
                touchdown_force_n=10.0,
                z_search_start_m=0.040,
                z_search_floor_m=0.005,
                pick_backoff_m=0.002,
                relax_backoff_m=0.002,
            ),
            calibration={},
        )
        res = policy.execute_cycle([0.25, 0.62], [0.22, 0.70])
        self.assertEqual(res["status"], "success")
        self.assertTrue(res["pick_touchdown"]["contact"])
        self.assertTrue(res["touchdown"]["contact"])
        self.assertIn(("stop",), cell.log)

    def test_tilt_from_vertical_deg(self) -> None:
        self.assertAlmostEqual(tilt_from_vertical_deg([1.0, 0.0, 0.0, 0.0]), 0.0, places=5)
        self.assertAlmostEqual(tilt_from_vertical_deg([0.0, 0.0, 0.0, 1.0]), 180.0, places=5)

    def test_2d_xy_only_pick_and_place_force_bottom_out_without_calibration(self) -> None:
        # Pure 2D (x, y) from vision with NO calibration dict at all:
        # Pick bottoms out via wrench -> backs up +2 mm -> grasps -> lifts -> place bottoms out -> relaxes!
        cell = MockCell(bore_stall_width_m=0.021, table_contact_z_m=0.018)
        policy = InsideGearPolicy(
            cell,
            config=self._fast_cfg(
                z_search_start_m=0.040,
                z_search_floor_m=0.000,
                pick_backoff_m=0.002,
            ),
            calibration={},
        )
        res = policy.execute_cycle([0.25, 0.62], [0.22, 0.70])
        self.assertEqual(res["status"], "success")
        self.assertIsNotNone(res["pick_touchdown"])
        self.assertTrue(res["pick_touchdown"]["contact"])
        self.assertTrue(res["touchdown"]["contact"])

        z_pick_contact = res["pick_touchdown"]["z_contact"]
        # Find the first outward grasp step (0.004 m) and check the move_l right before it was z_pick_contact + 2 mm
        first_expand_idx = next(
            i for i, e in enumerate(cell.log) if e[0] == "gripper_move" and e[1] > 0.0
        )
        move_before_grasp = cell.log[first_expand_idx - 1]
        self.assertEqual(move_before_grasp[0], "move_l")
        self.assertAlmostEqual(move_before_grasp[1][2], z_pick_contact + 0.002, places=5)

    def test_2d_xy_pick_aborts_if_no_bottom_out_contact(self) -> None:
        cell = MockCell(bore_stall_width_m=0.021, table_contact_z_m=None)
        policy = InsideGearPolicy(
            cell,
            config=self._fast_cfg(z_search_start_m=0.040, z_search_floor_m=0.010),
            calibration={},
        )
        res = policy.execute_cycle([0.25, 0.62], [0.22, 0.70])
        self.assertEqual(res["status"], "no_pick_touchdown_contact")
        # Never attempted outward grasp
        expand_cmds = [e for e in cell.log if e[0] == "gripper_move" and e[1] > 0.0]
        self.assertEqual(expand_cmds, [])

    def test_missing_wrench_raises_clear_error(self) -> None:
        cell = MockCell(wrench_available=False)
        policy = InsideGearPolicy(cell, config=self._fast_cfg(use_force_touchdown=True))
        with self.assertRaisesRegex(RuntimeError, "wrench is unavailable"):
            policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])

    def test_floor_guard_rejects_below_surface(self) -> None:
        cell = MockCell()
        policy = InsideGearPolicy(cell, config=self._fast_cfg(), calibration={"surface_z_m": 0.050})
        with self.assertRaisesRegex(ValueError, "below calibrated surface floor"):
            policy.plan_cycle([0.35, -0.15, 0.040], [0.45, 0.15, 0.055])

    def test_wrist_yaw_prewind(self) -> None:
        # Wrist currently at +2.6 rad with limit [-3.14, +3.14]; asking +120 deg (+2.09 rad) exceeds +3.14
        # Symmetric jaw should pre-wind by -pi (-180 deg) so both grasp and place stay in limits!
        cell = MockCell(wrist_angle_rad=2.6, wrist_limits=(-math.pi, math.pi))
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        plan = policy.plan_cycle([0.35, -0.15, 0.020, 0.0], [0.45, 0.15, 0.020, 120.0])
        self.assertIsNotNone(plan.wrist_plan)
        self.assertAlmostEqual(plan.wrist_plan["prewind_rad"], -math.pi, places=5)


if __name__ == "__main__":
    unittest.main()
