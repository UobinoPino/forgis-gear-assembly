"""Standalone RL ring-gear insertion controller and manual-grasp test CLI (UR12e + cell.servo).

Mirrors the Isaac Lab ``forgis_ring_gear_ppo`` environment 1-to-1:
  - 20 Hz control loop (dt = 0.05 s)
  - 21-dim actor observation stacked over 8 steps in term-major order (168-dim):
      ring_pos_rel_est (3), ring_yaw_rel_sincos (2), tcp_lin_vel (3),
      tcp_ang_vel (3), wrench_tared_ema (6), last_servo_action (4)
  - 4-DoF concentric ring-center Cartesian delta [-1, 1]^4:
      xy +-1.0 mm, z [-1.5, +1.2] mm, yaw +-1.5 deg
    -> force ceilings + backoff -> ring-center workspace box
    -> concentric rim-TCP mapping (rotates lever arm r_pinch around ring center!)
    -> 1-step DLS differential IK -> cell.servo()

Usage (someone at the emergency stop):
  # 1. Read-only FK & live wrench-frame/twist check:
  python scripts/rl_ring_insert.py --check-fk

  # 2. Policy air test (+5 cm in free air, 0.3x action scale):
  python scripts/rl_ring_insert.py --policy rl_models/ring_gear --kit 140 --air-test 0.05

  # 3. Interactive ring grasp + freedrive to carrier + RL insertion + open-to-release:
  python scripts/rl_ring_insert.py --policy rl_models/ring_gear --kit 140 --manual --grasp-ring --freedrive --release

  # 4. Already holding the ring in hover position above carrier:
  python scripts/rl_ring_insert.py --policy rl_models/ring_gear --kit 140 --manual --hover-mm 5.0 --release
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from forgis_team import DATA, CellConfig  # noqa: E402
from forgis_team.calibration import quat_to_matrix, straight_down  # noqa: E402
from forgis_team.kit import KITS  # noqa: E402

import rl_sun_insert as rsi  # noqa: E402

DEFAULT_RING_MODEL_DIR = ROOT / "rl_models" / "ring_gear"
CLOSED_WIDTH_M = 0.015  # what the Robotiq 2F-140 reports with pink fingertips closed


def quat_apply_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector v by unit XYZW quaternion q."""
    qv = q[:3]
    qw = float(q[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def ring_kit_geometry(kit_size: int) -> tuple[float, float]:
    """Return (r_mid_m, wall_m) for a gear kit (130, 140, 150, or 160)."""
    kit = KITS[kit_size]
    r_mid_m = (kit.ring_od + kit.ring_id) / 4000.0
    wall_m = (kit.ring_od - kit.ring_id) / 2000.0
    return r_mid_m, wall_m


def compute_pinch_vector_world(
    tcp_quat: Sequence[float],
    r_mid_m: float,
    finger_axis: str = "x",
    ring_side: str = "+",
) -> np.ndarray:
    """3D horizontal vector from ring center -> rim TCP in base frame.

    When the gripper holds the ring wall on the '+x' side of the ring center
    (ring_side='+'), ring_center = tcp_pos - r_pinch_w.
    """
    R = quat_to_matrix(tcp_quat)
    col = 0 if finger_axis == "x" else 1
    axis_xy = R[:2, col].astype(np.float64)
    norm = float(np.linalg.norm(axis_xy))
    if norm < 1.0e-6:
        raise ValueError("Selected finger_axis is vertical; cannot project onto table plane")
    axis_xy /= norm
    sign = 1.0 if ring_side == "+" else -1.0
    return np.array([sign * r_mid_m * axis_xy[0], sign * r_mid_m * axis_xy[1], 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Ring RL Insertion Controller (reusable by manual CLI and try_pipeline.py)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class RingRLInsertConfig:
    """Parameters matching RingCartesianServoActionCfg + RingGearRuntimeState."""

    # Control loop
    control_hz: float = 20.0
    max_duration_s: float = 30.0
    servo_horizon_s: float = 0.25
    servo_points: int = 4

    # Tighter per-step ring-center scales (0.50 mm radial clearance, +-0.24-0.30 deg window)
    xy_scale_m: float = 0.0010
    z_down_scale_m: float = 0.0015
    z_up_scale_m: float = 0.0012
    yaw_scale_rad: float = math.radians(1.5)
    action_scale: float = 1.0  # e.g. 0.3 for air-test

    # Wrench filtering, frame, & safety ceilings
    wrench_ema_alpha: float = 0.30
    wrench_sign: float = 1.0
    wrench_frame: str = "base_rot_tare"
    fz_max_n: float = 15.0
    fxy_max_n: float = 8.0
    backoff_gain_m_per_n: float = 0.00025
    max_backoff_m: float = 0.0012
    force_abort_n: float = 45.0

    # Workspace box on ring center relative to p_goal_est (carrier seat center)
    workspace_xy_limit_m: float = 0.020
    workspace_z_below_goal_m: float = 0.0030
    workspace_z_above_goal_m: float = 0.0390

    # DLS IK & joint safety caps
    ik_damping: float = 0.05
    max_joint_vel_rad_s: float = 0.35
    max_joint_lead_rad: float = 0.08
    joint_limit_margin_rad: float = 0.05

    # Seating detection (ring center Z <= seated_z for 5 steps with low Fz)
    seated_tol_m: float = 0.0025
    seated_hold_steps: int = 5
    seated_max_fz_n: float = 12.0

    # Telemetry
    log_dir: Path | None = DATA / "try" / "rl_ring_logs"


class RingGearRLInserter:
    """Closed-loop 20 Hz concentric ring-center RL insertion controller over cell.servo()."""

    def __init__(self, policy_path: Path | str | None = None, config: RingRLInsertConfig | None = None) -> None:
        self.cfg = config or RingRLInsertConfig()
        self.policy = rsi.SunGearPolicyRunner(policy_path or DEFAULT_RING_MODEL_DIR)
        self.kin = rsi.UR12eKinematics()
        self.obs_buf = rsi.ObsHistoryBuffer(history_length=8)

    def compute_safe_tcp_target(
        self,
        action: np.ndarray,
        cur_tcp_pos: np.ndarray,
        cur_ring_center: np.ndarray,
        cur_yaw: float,
        base_down_quat: np.ndarray,
        wrench_ema: np.ndarray,
        p_goal_est: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Apply 4-DoF delta concentrically at ring center and map back to rim TCP.

        Mirrors RingCartesianServoAction.process_actions() in ring_actions.py.
        Returns (p_tcp_des, q_tcp_des, p_ring_des, force_clamped).
        """
        cfg = self.cfg
        a = np.clip(action, -1.0, 1.0) * cfg.action_scale

        dx = float(a[0]) * cfg.xy_scale_m
        dy = float(a[1]) * cfg.xy_scale_m
        dz = float(a[2]) * (cfg.z_up_scale_m if a[2] >= 0.0 else cfg.z_down_scale_m)
        dyaw = float(a[3]) * cfg.yaw_scale_rad

        # Axial force ceiling (+Fz = upward reaction on wrist)
        fz_excess = max(0.0, float(wrench_ema[2]) - cfg.fz_max_n)
        fz_clamped = fz_excess > 0.0
        dz_safe = (max(0.0, dz) if fz_clamped else dz) + min(cfg.max_backoff_m, cfg.backoff_gain_m_per_n * fz_excess)

        # Lateral force ceiling
        fxy = wrench_ema[:2]
        fxy_norm = float(np.linalg.norm(fxy))
        fxy_excess = max(0.0, fxy_norm - cfg.fxy_max_n)
        fxy_clamped = fxy_excess > 0.0
        dxy = np.array([dx, dy], dtype=np.float64)
        if fxy_clamped and fxy_norm > 1.0e-6:
            f_hat = fxy / fxy_norm
            proj = float(np.dot(dxy, f_hat))
            dxy_stripped = dxy - proj * f_hat if proj < 0.0 else dxy
            backoff_xy = min(cfg.max_backoff_m, 0.5 * cfg.backoff_gain_m_per_n * fxy_excess)
            dxy_safe = dxy_stripped + backoff_xy * f_hat
        else:
            dxy_safe = dxy

        # Concentric ring-center target clamped to workspace box around p_goal_est
        p_ring_des = cur_ring_center + np.array([dxy_safe[0], dxy_safe[1], dz_safe], dtype=np.float64)
        p_ring_des[0] = float(
            np.clip(p_ring_des[0], p_goal_est[0] - cfg.workspace_xy_limit_m, p_goal_est[0] + cfg.workspace_xy_limit_m)
        )
        p_ring_des[1] = float(
            np.clip(p_ring_des[1], p_goal_est[1] - cfg.workspace_xy_limit_m, p_goal_est[1] + cfg.workspace_xy_limit_m)
        )
        p_ring_des[2] = float(
            np.clip(
                p_ring_des[2],
                p_goal_est[2] - cfg.workspace_z_below_goal_m,
                p_goal_est[2] + cfg.workspace_z_above_goal_m,
            )
        )

        # Rotate the rim lever arm (cur_tcp - cur_ring_center) by dyaw so ring spins purely concentrically
        r_pinch_w = cur_tcp_pos - cur_ring_center
        p_tcp_des = p_ring_des + quat_apply_xyzw(rsi.quat_from_yaw_xyzw(dyaw), r_pinch_w)
        q_tcp_des = rsi.quat_mul_xyzw(rsi.quat_from_yaw_xyzw(cur_yaw + dyaw), base_down_quat)
        q_tcp_des /= np.linalg.norm(q_tcp_des)
        return p_tcp_des, q_tcp_des, p_ring_des, (fz_clamped or fxy_clamped)

    def solve_ik_step(
        self,
        q_curr: np.ndarray,
        p_tcp_des: np.ndarray,
        q_tcp_des: np.ndarray,
        dt: float,
        q_min: np.ndarray,
        q_max: np.ndarray,
    ) -> np.ndarray:
        """1-step DLS differential IK at the rim TCP with velocity & limit clamps."""
        cfg = self.cfg
        p_fk, q_fk, J = self.kin.tcp_fk_and_jacobian(q_curr)
        pos_err = p_tcp_des - p_fk
        rot_err = rsi.axis_angle_from_quat_xyzw(rsi.quat_mul_xyzw(q_tcp_des, rsi.quat_conj_xyzw(q_fk)))
        dq = rsi.dls_ik_step(J, np.concatenate([pos_err, rot_err]), damping=cfg.ik_damping)
        max_dq = min(cfg.max_joint_vel_rad_s * dt, cfg.max_joint_lead_rad)
        dq = np.clip(dq, -max_dq, max_dq)
        return np.clip(q_curr + dq, q_min, q_max)

    def insert(
        self,
        cell: Any,
        p_goal_est: Sequence[float],
        r_pinch_init_w: Sequence[float],
        seated_z: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run closed-loop RL ring-gear insertion from the arm's current hover pose.

        Args:
            cell: Connected cell_api.Cell client holding the ring rim 3-8 mm above planets.
            p_goal_est: Estimated carrier seat center [x, y, z] in base frame (m), in the same
                Z reference as ``cur_tcp_pos - r_pinch_w`` (ring center).
            r_pinch_init_w: 3D vector (ring_center -> rim TCP) in base frame at start pose (m).
            seated_z: Ring-center Z height below which the ring is seated (default: p_goal_est[2] + seated_tol_m).
            dry_run: If True, runs inference and logs without commanding servo.
        """
        cfg = self.cfg
        dt = 1.0 / cfg.control_hz
        p_goal = np.asarray(p_goal_est, dtype=np.float64).reshape(3)
        r_pinch_0 = np.asarray(r_pinch_init_w, dtype=np.float64).reshape(3)
        z_seat_thresh = float(seated_z) if seated_z is not None else float(p_goal[2] + cfg.seated_tol_m)

        caps = cell.capabilities()
        if not dry_run and "servo" not in caps.get("commands", []):
            raise RuntimeError("This cell does not support 'servo'")

        q_min_raw = caps.get("joint_min") or [-2.0 * math.pi] * 6
        q_max_raw = caps.get("joint_max") or [2.0 * math.pi] * 6
        q_min = np.array([v + cfg.joint_limit_margin_rad if math.isfinite(v) else -6.0 for v in q_min_raw], float)
        q_max = np.array([v - cfg.joint_limit_margin_rad if math.isfinite(v) else 6.0 for v in q_max_raw], float)

        warmup_s = self.policy.warmup(168)
        print(f"  [RL-RING] Loaded {self.policy.backend} (warmup {warmup_s * 1000:.1f} ms)")

        st0 = cell.state()
        if st0.get("mode") != "ready":
            raise RuntimeError(f"Robot must be 'ready' before RL insertion (got {st0.get('mode')!r})")

        q0 = np.asarray(st0["position"], dtype=np.float64)
        tcp0 = np.asarray(st0["tcp_pose"], dtype=np.float64)
        self.kin.calibrate_tcp_from_state(q0, tcp0)

        down0 = np.asarray(straight_down(tcp0[3:7]), dtype=np.float64)
        yaw_init = rsi.yaw_from_quat_xyzw(down0)
        base_down_quat = rsi.quat_mul_xyzw(rsi.quat_from_yaw_xyzw(-yaw_init), down0)
        base_down_quat /= np.linalg.norm(base_down_quat)

        # Tare wrench in free air right above the planets
        w_samples = []
        for _ in range(10):
            w = np.asarray(cell.state().get("wrench") or [0.0] * 6, dtype=np.float64)
            w = np.where(np.isfinite(w), w, 0.0)
            w_samples.append(w)
            time.sleep(0.015)
        wrench_tare = np.mean(w_samples, axis=0)
        R0 = quat_to_matrix(tcp0[3:7])
        tare_tool_f = R0.T @ wrench_tare[:3]
        tare_tool_t = R0.T @ wrench_tare[3:6]
        wrench_ema = np.zeros(6, dtype=np.float64)
        last_action = np.zeros(4, dtype=np.float64)
        self.obs_buf.reset()

        ring_c0 = tcp0[:3] - r_pinch_0
        print(
            f"  [RL-RING] Start TCP={[round(v, 4) for v in tcp0[:3]]}, "
            f"ring_center={[round(v, 4) for v in ring_c0]}, "
            f"carrier_goal={[round(v, 4) for v in p_goal]}, seated_z<={z_seat_thresh:.4f} m, "
            f"r_pinch={np.linalg.norm(r_pinch_0[:2]) * 1000:.1f} mm"
        )

        log_rows: list[dict[str, Any]] = []
        status = "timeout"
        reason = f"max duration ({cfg.max_duration_s:.1f} s) reached"
        seated_count = 0
        prev_tcp_pos = tcp0[:3].copy()
        prev_t = time.monotonic()

        if not dry_run:
            cell.servo_start()
            cell.servo([1.5], [q0.tolist()])

        t_start = time.monotonic()
        step = 0
        try:
            while True:
                tick_t0 = time.monotonic()
                elapsed = tick_t0 - t_start
                if elapsed >= cfg.max_duration_s:
                    break

                st = cell.state()
                if st.get("mode") != "ready":
                    status = "aborted"
                    reason = f"robot entered mode {st.get('mode')!r}"
                    break

                q_curr = np.asarray(st["position"], dtype=np.float64)
                tcp = np.asarray(st["tcp_pose"], dtype=np.float64)
                cur_tcp_pos = tcp[:3]
                cur_quat = tcp[3:7]
                cur_yaw = rsi.yaw_from_quat_xyzw(cur_quat)
                dyaw_rel = cur_yaw - yaw_init

                # Ring center estimated purely from live TCP + rotated rim grasp lever arm
                r_pinch_w = quat_apply_xyzw(rsi.quat_from_yaw_xyzw(dyaw_rel), r_pinch_0)
                cur_ring_center = cur_tcp_pos - r_pinch_w

                # TCP linear & angular velocity
                twist = st.get("tcp_twist")
                now_t = time.monotonic()
                dt_meas = max(now_t - prev_t, 1.0e-3)
                if twist is not None and len(twist) == 6 and all(math.isfinite(v) for v in twist):
                    lin_vel = np.asarray(twist[:3], dtype=np.float64)
                    ang_vel = np.asarray(twist[3:6], dtype=np.float64)
                else:
                    lin_vel = (cur_tcp_pos - prev_tcp_pos) / dt_meas
                    ang_vel = np.zeros(3, dtype=np.float64)
                prev_tcp_pos = cur_tcp_pos.copy()
                prev_t = now_t

                # Tared EMA wrench in world/base frame
                w_raw = np.asarray(st.get("wrench") or [0.0] * 6, dtype=np.float64)
                w_raw = np.where(np.isfinite(w_raw), w_raw, wrench_tare)
                w_tared = rsi.tare_wrench_in_frame(
                    w_raw, wrench_tare, cur_quat, tare_tool_f, tare_tool_t, cfg.wrench_frame, cfg.wrench_sign
                )
                wrench_ema = cfg.wrench_ema_alpha * w_tared + (1.0 - cfg.wrench_ema_alpha) * wrench_ema

                f_norm = float(np.linalg.norm(w_tared[:3]))
                if f_norm > cfg.force_abort_n:
                    status = "force_abort"
                    reason = f"|F|={f_norm:.1f} N exceeded {cfg.force_abort_n:.1f} N"
                    break

                # Check seating condition
                if cur_ring_center[2] <= z_seat_thresh and abs(float(wrench_ema[2])) <= cfg.seated_max_fz_n:
                    seated_count += 1
                    if seated_count >= cfg.seated_hold_steps:
                        status = "success"
                        reason = (
                            f"seated at Z={cur_ring_center[2]:.4f} m (<= {z_seat_thresh:.4f} m) "
                            f"for {seated_count} steps"
                        )
                        break
                else:
                    seated_count = 0

                # Build 21-dim actor observation matching RingObservationsCfg
                terms = {
                    "tcp_pos_rel_est": np.clip((cur_ring_center - p_goal) / 0.020, -5.0, 5.0),
                    "wrist_yaw_rel_sincos": np.array([math.sin(dyaw_rel), math.cos(dyaw_rel)], dtype=np.float64),
                    "tcp_lin_vel": np.clip(lin_vel / 0.05, -5.0, 5.0),
                    "tcp_ang_vel": np.clip(ang_vel / 1.0, -5.0, 5.0),
                    "wrench_tared_ema": np.clip(wrench_ema / rsi.WRENCH_NORM_SCALES, -2.5, 2.5),
                    "last_servo_action": last_action,
                }
                obs_168 = self.obs_buf.push_and_flatten(terms)

                # Policy inference -> concentric ring target -> rim TCP target -> 1-step DLS IK
                action = self.policy.act(obs_168)
                last_action = action.copy()
                w_safety = np.where(np.abs(w_tared) > np.abs(wrench_ema), w_tared, wrench_ema)
                p_tcp_des, q_tcp_des, p_ring_des, force_clamped = self.compute_safe_tcp_target(
                    action, cur_tcp_pos, cur_ring_center, cur_yaw, base_down_quat, w_safety, p_goal
                )
                q_target = self.solve_ik_step(q_curr, p_tcp_des, q_tcp_des, dt, q_min, q_max)

                late = time.monotonic() - tick_t0
                if not dry_run:
                    n_pts = max(2, cfg.servo_points)
                    times_out: list[float] = []
                    pos_out: list[list[float]] = []
                    for k in range(1, n_pts + 1):
                        frac = k / n_pts
                        t_ahead = max(dt, frac * cfg.servo_horizon_s) - late
                        if t_ahead > 0.02:
                            q_interp = q_curr + frac * (q_target - q_curr)
                            times_out.append(float(t_ahead))
                            pos_out.append(q_interp.tolist())
                    if not times_out:
                        times_out = [max(0.05, dt)]
                        pos_out = [q_target.tolist()]
                    cell.servo(times_out, pos_out)

                log_rows.append(
                    {
                        "t": elapsed,
                        "late": late,
                        "tcp_pos": cur_tcp_pos.copy(),
                        "ring_center": cur_ring_center.copy(),
                        "p_ring_des": p_ring_des.copy(),
                        "p_tcp_des": p_tcp_des.copy(),
                        "wrench_ema": wrench_ema.copy(),
                        "action": action.copy(),
                        "force_clamped": force_clamped,
                    }
                )
                if step % 10 == 0:
                    print(
                        f"    t={elapsed:4.2f}s  dz={(cur_ring_center[2] - p_goal[2]) * 1000:+5.1f}mm  "
                        f"F=[{wrench_ema[0]:+4.1f},{wrench_ema[1]:+4.1f},{wrench_ema[2]:+5.1f}]N  "
                        f"a=[{action[0]:+.2f},{action[1]:+.2f},{action[2]:+.2f},{action[3]:+.2f}]"
                        + (" [CLAMP]" if force_clamped else "")
                    )

                step += 1
                sleep_s = dt - (time.monotonic() - tick_t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            status = "interrupted"
            reason = "Ctrl-C"
            raise
        finally:
            if not dry_run:
                try:
                    cell.servo_stop()
                except Exception as exc:
                    print(f"  [RL-RING] warning: servo_stop failed: {exc}")

        log_path = self._save_log(log_rows, status, reason)
        print(f"  [RL-RING] Finished: {status} ({reason}), {step} steps" + (f", log: {log_path}" if log_path else ""))
        return {"status": status, "reason": reason, "steps": step, "log_path": str(log_path) if log_path else None}

    def _save_log(self, rows: list[dict[str, Any]], status: str, reason: str) -> Path | None:
        if not rows or self.cfg.log_dir is None:
            return None
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = self.cfg.log_dir / f"rl_ring_{stamp}_{status}.npz"
        np.savez(
            out,
            t=np.array([r["t"] for r in rows]),
            late=np.array([r["late"] for r in rows]),
            tcp_pos=np.array([r["tcp_pos"] for r in rows]),
            ring_center=np.array([r["ring_center"] for r in rows]),
            p_ring_des=np.array([r["p_ring_des"] for r in rows]),
            p_tcp_des=np.array([r["p_tcp_des"] for r in rows]),
            wrench_ema=np.array([r["wrench_ema"] for r in rows]),
            action=np.array([r["action"] for r in rows]),
            force_clamped=np.array([r["force_clamped"] for r in rows]),
            status=status,
            reason=reason,
        )
        return out


# ---------------------------------------------------------------------------
# Interactive ring grasp helper & standalone CLI
# ---------------------------------------------------------------------------
def interactive_grasp_ring(cell: Any, wall_m: float, clearance_m: float, ring_force_n: float) -> float:
    """Open gripper, enable freedrive to position onto the ring wall, lock, close & verify grasp."""
    open_width = min(CLOSED_WIDTH_M + wall_m + clearance_m, 0.140)
    print(f"Opening gripper to {open_width * 1000:.1f} mm (wall {wall_m * 1000:.1f} mm + clearance {clearance_m * 1000:.1f} mm)...")
    cell.gripper_move(open_width, 40.0)
    time.sleep(0.3)

    print("Enabling freedrive: position the open gripper onto the ring wall (one finger inside, one outside).")
    cell.freedrive(True)
    try:
        input("Press Enter once the ring wall is between the fingers to lock and close: ")
    finally:
        cell.freedrive(False)
    time.sleep(0.3)

    print(f"Closing gripper on the ring wall with {ring_force_n:.0f} N...")
    got = cell.gripper_move(0.0, ring_force_n)
    time.sleep(0.3)
    width = float(cell.gripper_state().get("width", got.get("width", 0.0)))
    if width < CLOSED_WIDTH_M + 0.004:
        raise RuntimeError(
            f"Fingers closed to {width * 1000:.1f} mm (empty): ring wall was not caught between the fingers."
        )
    print(f"Ring grasped! Gripper width = {width * 1000:.1f} mm ({(width - CLOSED_WIDTH_M) * 1000:.1f} mm wall held).")
    return open_width


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, default=DEFAULT_RING_MODEL_DIR, help="Path to run dir, policy.pt, .onnx, or model_*.pt")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-fk", action="store_true", help="Read-only FK calibration & live wrench-frame/twist check")
    mode.add_argument("--air-test", type=float, metavar="OFFSET_M", help="Run policy in free air (e.g. 0.05 = +5 cm) with 0.3x action scale")
    mode.add_argument("--manual", action="store_true", help="Run RL ring insertion from manually positioned hover pose")

    # Ring geometry & grasp staging
    p.add_argument("--kit", type=int, choices=(130, 140, 150, 160), default=140, help="Gear kit size in mm (default 140)")
    p.add_argument("--finger-axis", choices=("x", "y"), default="x", help="Tool axis the fingers open along (default x)")
    p.add_argument(
        "--ring-side",
        choices=("+", "-"),
        default="+",
        help="Which side of the ring center the fingers pinch along --finger-axis (default +: ring center is at TCP - r_mid*axis)",
    )
    p.add_argument("--grasp-ring", action="store_true", help="Open gripper, enable freedrive to place onto the ring rim, then lock and close")
    p.add_argument("--ring-clearance-mm", type=float, default=15.0, help="Open-finger clearance beyond ring wall in mm (default 15)")
    p.add_argument("--ring-force", type=float, default=140.0, help="Gripper closing force on ring wall in N (default 140)")
    p.add_argument("--freedrive", action="store_true", help="--manual: enable freedrive so you can move the grasped ring over the carrier")

    # Goal & hover parameters
    p.add_argument("--hover-mm", type=float, default=5.0, help="--manual: how many mm above planets' tops the ring bottom starts (default 5)")
    p.add_argument("--gear-height-mm", type=float, default=16.0, help="Ring gear height in mm (default 16)")
    p.add_argument("--carrier-xy", type=float, nargs=2, metavar=("X", "Y"), help="Optional explicit carrier center XY in base frame (m)")
    p.add_argument("--seated-z", type=float, default=None, help="Optional explicit seated TCP/ring-center Z in base frame (m)")

    # Policy / safety tuning
    p.add_argument("--action-scale", type=float, default=None, help="Override action scale (default 0.3 for --air-test, 1.0 for --manual)")
    p.add_argument("--wrench-sign", type=float, choices=(1.0, -1.0), default=1.0, help="Flip to -1.0 if upward push gives -Fz")
    p.add_argument(
        "--wrench-frame",
        choices=("base_rot_tare", "base", "tool"),
        default="base_rot_tare",
        help="Wrench frame & tare mode (default: base_rot_tare)",
    )
    p.add_argument("--duration", type=float, default=30.0, help="Max insertion duration in seconds (default 30.0)")
    p.add_argument("--fz-max", type=float, default=15.0, help="Axial force ceiling in N (default 15.0)")
    p.add_argument("--fxy-max", type=float, default=8.0, help="Lateral force ceiling in N (default 8.0)")
    p.add_argument("--dry-run", action="store_true", help="Run policy inference and log without commanding servo")
    p.add_argument("--release", action="store_true", help="Open fingers to release ring if insertion succeeds, then retract")
    args = p.parse_args(argv)

    cell = CellConfig.load().connect()
    if args.check_fk:
        return rsi._run_check_fk(cell)

    r_mid_m, wall_m = ring_kit_geometry(args.kit)
    open_width = min(CLOSED_WIDTH_M + wall_m + args.ring_clearance_mm / 1000.0, 0.140)

    if args.grasp_ring:
        open_width = interactive_grasp_ring(cell, wall_m, args.ring_clearance_mm / 1000.0, args.ring_force)

    if args.manual and args.freedrive:
        print(
            "Enabling freedrive: move the grasped ring 3-8 mm above the 4 planets, straight down, "
            "with the fingers in a 45-deg corridor between two planets."
        )
        cell.freedrive(True)
        try:
            input("Press Enter once positioned over the carrier to lock the arm: ")
        finally:
            cell.freedrive(False)
        time.sleep(0.3)

    st = cell.state()
    tcp0 = np.asarray(st["tcp_pose"], dtype=np.float64)
    r_pinch_0 = compute_pinch_vector_world(tcp0[3:7], r_mid_m, args.finger_axis, args.ring_side)
    ring_center_0 = tcp0[:3] - r_pinch_0
    drop_m = (args.gear_height_mm + args.hover_mm) / 1000.0

    goal_x = args.carrier_xy[0] if args.carrier_xy is not None else float(ring_center_0[0])
    goal_y = args.carrier_xy[1] if args.carrier_xy is not None else float(ring_center_0[1])
    goal_z = float(args.seated_z) if args.seated_z is not None else float(ring_center_0[2] - drop_m)
    p_goal_est = np.array([goal_x, goal_y, goal_z], dtype=np.float64)

    if args.air_test is not None:
        action_scale = 0.3 if args.action_scale is None else args.action_scale
        print(
            f"AIR TEST mode (kit={args.kit} mm, r_mid={r_mid_m * 1000:.1f} mm, action_scale={action_scale}, "
            f"ring_center={[round(v, 4) for v in ring_center_0]} -> goal={[round(v, 4) for v in p_goal_est]})."
        )
    else:
        action_scale = 1.0 if args.action_scale is None else args.action_scale
        print(
            f"MANUAL RING INSERTION mode (kit={args.kit} mm, r_mid={r_mid_m * 1000:.1f} mm, "
            f"ring_center={[round(v, 4) for v in ring_center_0]} -> carrier_goal={[round(v, 4) for v in p_goal_est]})."
        )

    cfg = RingRLInsertConfig(
        max_duration_s=args.duration,
        action_scale=action_scale,
        wrench_sign=args.wrench_sign,
        wrench_frame=args.wrench_frame,
        fz_max_n=args.fz_max,
        fxy_max_n=args.fxy_max,
    )
    inserter = RingGearRLInserter(args.policy, config=cfg)

    if not args.dry_run:
        if input("Someone at the emergency stop? Type yes to start RL ring servo: ").strip().lower() != "yes":
            print("Cancelled.")
            return 0

    result = inserter.insert(cell, p_goal_est=p_goal_est, r_pinch_init_w=r_pinch_0, dry_run=args.dry_run)

    if result["status"] == "success" and args.release and not args.dry_run:
        print(f"Seated! Opening fingers to {open_width * 1000:.1f} mm to release ring gear...")
        cell.gripper_move(open_width, 40.0)
        time.sleep(0.3)
        here = cell.state()["tcp_pose"]
        cell.move_l([here[0], here[1], here[2] + 0.08, *here[3:]], speed=0.03, acceleration=0.2)
        cell.gripper_move(0.0, 15.0)
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
