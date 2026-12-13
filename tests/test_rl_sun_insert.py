"""Offline unit tests for scripts/rl_sun_insert.py (kinematics, obs history, force clamps, IK)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import rl_sun_insert as rsi  # noqa: E402


def test_ur12e_fk_and_jacobian_against_observe_pose():
    data = json.loads((ROOT / "calibration" / "observe_pose.json").read_text())
    q = np.array(data["position"], dtype=np.float64)
    tcp = np.array(data["tcp_pose"], dtype=np.float64)

    kin = rsi.UR12eKinematics()
    T_ft = kin.calibrate_tcp_from_state(q, tcp)
    # Flange-to-TCP should be ~238 mm along +Z with near-identity rotation
    assert abs(T_ft[2, 3] - 0.238) < 0.015
    assert np.linalg.norm(T_ft[:3, :3] - np.eye(3)) < 0.05

    p0, q0, J = kin.tcp_fk_and_jacobian(q)
    assert np.allclose(p0, tcp[:3], atol=1e-9)

    # Verify 6x6 geometric Jacobian against central finite differences
    eps = 1e-6
    J_fd = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        qp = q.copy()
        qm = q.copy()
        qp[i] += eps
        qm[i] -= eps
        pp, q_p, _ = kin.tcp_fk_and_jacobian(qp)
        pm, q_m, _ = kin.tcp_fk_and_jacobian(qm)
        J_fd[:3, i] = (pp - pm) / (2.0 * eps)
        dq_rot = rsi.quat_mul_xyzw(q_p, rsi.quat_conj_xyzw(q_m))
        J_fd[3:, i] = rsi.axis_angle_from_quat_xyzw(dq_rot) / (2.0 * eps)

    assert np.allclose(J, J_fd, atol=1e-5)


def test_obs_history_term_major_layout():
    buf = rsi.ObsHistoryBuffer(history_length=8)
    terms0 = {
        "tcp_pos_rel_est": np.array([1.0, 2.0, 3.0]),
        "wrist_yaw_rel_sincos": np.array([0.0, 1.0]),
        "tcp_lin_vel": np.array([0.1, 0.2, 0.3]),
        "tcp_ang_vel": np.array([0.4, 0.5, 0.6]),
        "wrench_tared_ema": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "last_servo_action": np.array([0.0, 0.0, 0.0, 0.0]),
    }
    obs0 = buf.push_and_flatten(terms0)
    assert obs0.shape == (168,)
    assert obs0.dtype == np.float32
    # First 24 entries are 8 copies of tcp_pos_rel_est (3)
    assert np.allclose(obs0[:24], np.tile([1.0, 2.0, 3.0], 8))

    terms1 = {**terms0, "tcp_pos_rel_est": np.array([9.0, 8.0, 7.0])}
    obs1 = buf.push_and_flatten(terms1)
    # Newest frame is at the end of term 0's 8-slot slice [21:24]
    assert np.allclose(obs1[21:24], [9.0, 8.0, 7.0])
    assert np.allclose(obs1[0:3], [1.0, 2.0, 3.0])


def test_force_ceiling_and_workspace_clamp():
    cfg = rsi.RLInsertConfig()
    inserter = object.__new__(rsi.SunGearRLInserter)
    inserter.cfg = cfg

    p_goal = np.array([0.1, 0.5, 0.020])
    cur_pos = np.array([0.1, 0.5, 0.030])
    base_down = np.array([1.0, 0.0, 0.0, 0.0])

    # Pushing down with Fz = 26 N (> 18 N ceiling) must block downward dz and back off upward
    p_des, _, clamped = inserter.compute_safe_target(
        action=np.array([0.0, 0.0, -1.0, 0.0]),
        cur_tcp_pos=cur_pos,
        cur_yaw=0.0,
        base_down_quat=base_down,
        wrench_ema=np.array([0.0, 0.0, 26.0, 0.0, 0.0, 0.0]),
        p_goal_est=p_goal,
    )
    assert clamped is True
    assert p_des[2] > cur_pos[2]

    # Workspace XY clamp keeps target within +/- 18 mm of p_goal
    p_des_xy, _, _ = inserter.compute_safe_target(
        action=np.array([1.0, 0.0, 0.0, 0.0]),
        cur_tcp_pos=p_goal + np.array([0.025, 0.0, 0.010]),
        cur_yaw=0.0,
        base_down_quat=base_down,
        wrench_ema=np.zeros(6),
        p_goal_est=p_goal,
    )
    assert math.isclose(p_des_xy[0], p_goal[0] + cfg.workspace_xy_limit_m, abs_tol=1e-9)


def test_resolve_policy_path_finds_sun_gear_export():
    resolved = rsi.resolve_policy_path(ROOT / "rl_models" / "sun_gear")
    assert resolved.is_file()
    assert resolved.name in ("policy.pt", "policy.onnx") or resolved.name.startswith("model_")


def test_base_rot_tare_cancels_rotating_wrist_bias():
    # Simulate a UR12e wrist F/T sensor with 4.5 N lateral bias in tool frame + 10 N vertical gravity
    q0 = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])  # straight down
    R0 = rsi.quat_to_matrix(q0)
    bias_tool = np.array([4.5, 0.0, 0.0])
    gravity_base = np.array([0.0, 0.0, -10.0])

    w0 = np.concatenate([R0 @ bias_tool + gravity_base, np.zeros(3)])
    tare_tool_f = R0.T @ w0[:3]
    tare_tool_t = R0.T @ w0[3:6]

    # Rotate wrist +90 deg in free air
    q1 = rsi.quat_mul_xyzw(rsi.quat_from_yaw_xyzw(math.pi / 2.0), q0)
    R1 = rsi.quat_to_matrix(q1)
    w1 = np.concatenate([R1 @ bias_tool + gravity_base, np.zeros(3)])

    # Static base tare leaks ~6.36 N fake lateral force; base_rot_tare cancels it to 0 N
    f_static = rsi.tare_wrench_in_frame(w1, w0, q1, tare_tool_f, tare_tool_t, "base")[:3]
    f_rot = rsi.tare_wrench_in_frame(w1, w0, q1, tare_tool_f, tare_tool_t, "base_rot_tare")[:3]
    assert np.linalg.norm(f_static[:2]) > 6.0
    assert np.allclose(f_rot, 0.0, atol=1e-12)
