"""Offline unit tests for scripts/rl_ring_insert.py (concentric ring-center kinematics & clamps)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import rl_ring_insert as rri  # noqa: E402


def test_ring_kit_geometry():
    r130, w130 = rri.ring_kit_geometry(130)
    r140, w140 = rri.ring_kit_geometry(140)
    assert math.isclose(r130, 0.060, abs_tol=1e-6)
    assert math.isclose(w130, 0.010, abs_tol=1e-6)
    assert math.isclose(r140, 0.064, abs_tol=1e-6)
    assert math.isclose(w140, 0.012, abs_tol=1e-6)


def test_concentric_yaw_rotates_tcp_around_ring_center():
    cfg = rri.RingRLInsertConfig()
    inserter = object.__new__(rri.RingGearRLInserter)
    inserter.cfg = cfg

    r_mid = 0.064
    ring_center = np.array([0.10, 0.50, 0.030])
    cur_tcp = ring_center + np.array([r_mid, 0.0, 0.0])  # pinched on +X side of ring
    p_goal = np.array([0.10, 0.50, 0.010])
    base_down = np.array([1.0, 0.0, 0.0, 0.0])

    p_tcp_des, _, p_ring_des, clamped = inserter.compute_safe_tcp_target(
        action=np.array([0.0, 0.0, 0.0, 1.0]),  # pure +1.5 deg yaw
        cur_tcp_pos=cur_tcp,
        cur_ring_center=ring_center,
        cur_yaw=0.0,
        base_down_quat=base_down,
        wrench_ema=np.zeros(6),
        p_goal_est=p_goal,
    )
    assert clamped is False
    # Ring center must NOT move during pure yaw
    assert np.allclose(p_ring_des, ring_center, atol=1e-9)
    # Rim TCP must stay at exact radius r_mid and rotate by +yaw_scale_rad
    rel = p_tcp_des - ring_center
    assert math.isclose(float(np.linalg.norm(rel[:2])), r_mid, abs_tol=1e-9)
    assert math.isclose(math.atan2(rel[1], rel[0]), cfg.yaw_scale_rad, abs_tol=1e-9)


def test_ring_force_ceiling_and_workspace_clamp():
    cfg = rri.RingRLInsertConfig()
    inserter = object.__new__(rri.RingGearRLInserter)
    inserter.cfg = cfg

    r_mid = 0.064
    p_goal = np.array([0.10, 0.50, 0.010])
    ring_center = np.array([0.10, 0.50, 0.025])
    cur_tcp = ring_center + np.array([r_mid, 0.0, 0.0])
    base_down = np.array([1.0, 0.0, 0.0, 0.0])

    # Pushing down with Fz = 22 N (> 15 N ceiling) backs off upward
    p_tcp_des, _, p_ring_des, clamped = inserter.compute_safe_tcp_target(
        action=np.array([0.0, 0.0, -1.0, 0.0]),
        cur_tcp_pos=cur_tcp,
        cur_ring_center=ring_center,
        cur_yaw=0.0,
        base_down_quat=base_down,
        wrench_ema=np.array([0.0, 0.0, 22.0, 0.0, 0.0, 0.0]),
        p_goal_est=p_goal,
    )
    assert clamped is True
    assert p_ring_des[2] > ring_center[2]
    assert p_tcp_des[2] > cur_tcp[2]

    # Workspace XY clamp keeps ring center within +/- 20 mm of p_goal
    _, _, p_ring_xy, _ = inserter.compute_safe_tcp_target(
        action=np.array([1.0, 0.0, 0.0, 0.0]),
        cur_tcp_pos=cur_tcp + np.array([0.030, 0.0, 0.0]),
        cur_ring_center=ring_center + np.array([0.030, 0.0, 0.0]),
        cur_yaw=0.0,
        base_down_quat=base_down,
        wrench_ema=np.zeros(6),
        p_goal_est=p_goal,
    )
    assert math.isclose(p_ring_xy[0], p_goal[0] + cfg.workspace_xy_limit_m, abs_tol=1e-9)


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Offline unit tests for scripts/rl_ring_insert.py (kit geometry, concentric yaw "
            "kinematics around ring center, force ceilings, and workspace clamps).\n\n"
            "Run directly:\n"
            "  python tests/test_rl_ring_insert.py\n"
            "Or with pytest:\n"
            "  python -m pytest tests/test_rl_ring_insert.py -v"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.parse_args()

    tests = [
        test_ring_kit_geometry,
        test_concentric_yaw_rotates_tcp_around_ring_center,
        test_ring_force_ceiling_and_workspace_clamp,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
