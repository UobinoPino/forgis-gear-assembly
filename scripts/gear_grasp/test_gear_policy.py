"""Offline unit tests for cell_helpers, discover_frame, and gear_pick_place.

Runs completely offline using a physics-aware MockCell — touches no network or robot.
"""

from __future__ import annotations

import math
import time
import unittest
from typing import Any

import numpy as np

from scripts.gear_grasp.cell_helpers import (
    parse_pose_input,
    quat_xyzw_to_rotmat,
    rotate_quat_about_base_z,
    rotmat_to_quat_xyzw,
    tool_z_axis_in_base,
)
from scripts.gear_grasp.gear_pick_place import InsideGearPolicy, PolicyConfig


class MockCell:
    """Simulates a UR12e + Robotiq 2F-140 cell with configurable bore stall & table contact."""

    def __init__(
        self,
        *,
        bore_stall_width_m: float | None = 0.014,
        slip_on_lift: bool = False,
        table_contact_z_m: float | None = 0.018,
        wrench_available: bool = True,
        wrench_bias_fz: float = -4.3,
        wrist_angle_rad: float = 0.0,
        wrist_limits: tuple[float, float] = (-2 * math.pi, 2 * math.pi),
        slow_move_delay_s: float = 0.0,
    ) -> None:
        self.bore_stall_width_m = bore_stall_width_m
        self.slip_on_lift = slip_on_lift
        self.table_contact_z_m = table_contact_z_m
        self.wrench_available = wrench_available
        self.wrench_bias_fz = wrench_bias_fz
        self.wrist_limits = wrist_limits
        self.slow_move_delay_s = slow_move_delay_s

        self.pose = [0.30, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0]  # top-down (tool Z = -Z)
        self.joints = [0.0, -1.57, 1.57, -1.57, -1.57, wrist_angle_rad]
        self.width = 0.0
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
            fz = self.wrench_bias_fz
            if self.table_contact_z_m is not None and self.pose[2] <= self.table_contact_z_m:
                # Simulate stiff upward table reaction force
                penetration = self.table_contact_z_m - self.pose[2]
                fz += 8.0 + 2000.0 * penetration
            wrench = [0.1, -0.2, fz, 0.0, 0.0, 0.0]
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
                self.holding = True
                return {"width": self.width, "holding": True, "reached_goal": False}
        self.width = float(width)
        self.holding = False
        return {"width": self.width, "holding": False, "reached_goal": True}

    def move_l(self, pose: list[float], speed: float = 0.0, acceleration: float = 0.0) -> str:
        self.stopped = False
        start_z = self.pose[2]
        target_z = float(pose[2])
        self.log.append(("move_l", [round(float(v), 5) for v in pose], float(speed)))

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
            if self.slip_on_lift and self.holding and target_z > start_z + 0.03:
                self.width = 0.140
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
            touchdown_step_m=0.002,
            touchdown_force_n=5.0,
            relax_backoff_m=0.001,
            relax_retract_m=0.200,
        )
        base.update(overrides)
        return PolicyConfig(**base)

    def test_success_small_bore_and_exact_relax_sequence(self) -> None:
        # 22 mm sun/planet gear bore stalling at 14 mm, table contact at Z = 0.018 m
        cell = MockCell(bore_stall_width_m=0.014, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg(), calibration={"surface_z_m": 0.010})

        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["grasp_width_m"], 0.014, places=5)
        self.assertTrue(res["touchdown"]["contact"])

        z_contact = res["touchdown"]["z_contact"]
        self.assertLessEqual(z_contact, 0.018 + 1e-6)

        # Verify exact final 3 commands are: +1 mm backoff -> contract to 0.0 -> +200 mm retract
        tail = cell.log[-3:]
        self.assertEqual(tail[0][0], "move_l")
        self.assertAlmostEqual(tail[0][1][2], z_contact + 0.001, places=5)
        self.assertEqual(tail[1], ("gripper_move", 0.0, 15.0))
        self.assertEqual(tail[2][0], "move_l")
        self.assertAlmostEqual(tail[2][1][2], z_contact + 0.200, places=5)

    def test_size_agnostic_ring_gear_internal_grasp(self) -> None:
        # 116 mm ring gear stalling at 110 mm with the exact same default max_expand_width=0.140 m
        cell = MockCell(bore_stall_width_m=0.110, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["grasp_width_m"], 0.110, places=5)

    def test_missed_grasp_aborts_contracts_and_retreats(self) -> None:
        # bore_stall_width_m=None -> expands freely to 0.140 m -> missed!
        cell = MockCell(bore_stall_width_m=None, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "missed_grasp")
        self.assertEqual(cell.width, 0.0)
        self.assertAlmostEqual(cell.pose[2], 0.100, places=5)  # retreated to above_pick (0.02 + 0.08)

    def test_slip_on_lift_aborts_before_transit(self) -> None:
        cell = MockCell(bore_stall_width_m=0.014, slip_on_lift=True, table_contact_z_m=0.018)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "slipped_on_lift")
        self.assertEqual(cell.width, 0.0)
        self.assertAlmostEqual(cell.pose[0], 0.35, places=4)  # did NOT transit to place X=0.45

    def test_no_touchdown_refuses_midair_drop(self) -> None:
        # No table contact anywhere -> must refuse releasing mid-air and retreat holding part
        cell = MockCell(bore_stall_width_m=0.014, table_contact_z_m=None)
        policy = InsideGearPolicy(cell, config=self._fast_cfg())
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "no_touchdown_contact")
        self.assertTrue(cell.holding)
        self.assertAlmostEqual(cell.pose[2], 0.100, places=5)  # retreated safely above place

    def test_continuous_force_stop_mode(self) -> None:
        cell = MockCell(bore_stall_width_m=0.014, table_contact_z_m=0.020, slow_move_delay_s=0.3)
        policy = InsideGearPolicy(cell, config=self._fast_cfg(continuous_force_stop=True))
        res = policy.execute_cycle([0.35, -0.15, 0.020], [0.45, 0.15, 0.020])
        self.assertEqual(res["status"], "success")
        self.assertTrue(res["touchdown"]["contact"])
        self.assertIn(("stop",), cell.log)
        z_contact = res["touchdown"]["z_contact"]
        self.assertAlmostEqual(res["final_pose"][2], z_contact + 0.200, places=4)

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
