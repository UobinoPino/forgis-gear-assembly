"""Standalone RL sun-gear insertion controller and manual-positioning test CLI (UR12e + cell.servo).

Mirrors the Isaac Lab ``forgis_sun_gear_ppo`` environment 1-to-1:
  - 20 Hz control loop (dt = 0.05 s)
  - 21-dim actor observation stacked over 8 steps in term-major order (168-dim):
      tcp_pos_rel_est (3), wrist_yaw_rel_sincos (2), tcp_lin_vel (3),
      tcp_ang_vel (3), wrench_tared_ema (6), last_servo_action (4)
  - 4-DoF Cartesian delta action [-1, 1]^4 -> force ceilings + backoff -> workspace box
    -> 1-step DLS differential IK (pure-NumPy UR12e FK + geometric Jacobian) -> cell.servo()

Supports loading:
  - Run directory (auto-selects exported/policy.pt -> exported/policy.onnx -> newest model_*.pt)
  - TorchScript actor (exported/policy.pt)
  - ONNX actor (exported/policy.onnx)
  - Raw RSL-RL checkpoint (model_*.pt, including obs_normalizer + [256, 256, 128] ELU MLP)

Usage (manual positioning, someone at the emergency stop):
  # 1. Read-only FK & live wrench sign check (moves nothing):
  python scripts/rl_sun_insert.py --check-fk

  # 2. Policy air test (+5 cm above current pose, 0.3x action scale; tap fingertips gently):
  python scripts/rl_sun_insert.py --air-test 0.05

  # 3. Manual hover insertion (place grasped sun gear 3-8 mm above the 4 planets first):
  python scripts/rl_sun_insert.py --manual --hover-mm 5.0

  # 4. Manual hover + automatic finger release once seated:
  python scripts/rl_sun_insert.py --manual --hover-mm 5.0 --release
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from forgis_team import DATA, CellConfig  # noqa: E402
from forgis_team.calibration import quat_to_matrix, straight_down  # noqa: E402

# ---------------------------------------------------------------------------
# Standard UR12e / UR10e DH kinematics (verified against calibration/observe_pose.json)
# ---------------------------------------------------------------------------
UR12E_DH_D = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
UR12E_DH_A = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
UR12E_DH_ALPHA = (math.pi / 2.0, 0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0)

DEFAULT_MODEL_DIR = ROOT / "rl_models" / "sun_gear"


def _dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """Convert cell-api [x, y, z, qx, qy, qz, qw] to 4x4 homogeneous matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_matrix(pose[3:7])
    T[:3, 3] = np.asarray(pose[:3], dtype=np.float64)
    return T


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_from_yaw_xyzw(yaw: float) -> np.ndarray:
    half = 0.5 * yaw
    return np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)


def yaw_from_quat_xyzw(q: Sequence[float]) -> float:
    """Extract base-frame Z yaw [rad] from XYZW unit quaternion (mirrors d6_mount.py)."""
    x, y, z, w = np.asarray(q, dtype=np.float64)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def axis_angle_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    """Convert unit XYZW quaternion to shortest-arc 3D rotation vector [rad]."""
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    w = float(np.clip(q[3], -1.0, 1.0))
    sin_half = float(np.linalg.norm(v))
    if sin_half > 1.0e-8:
        angle = 2.0 * math.atan2(sin_half, w)
        return v * (angle / sin_half)
    return 2.0 * v


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit XYZW quaternion."""
    trace = float(R[0, 0] + R[1, 1] + R[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = np.array(
            [
                (R[2, 1] - R[1, 2]) / s,
                (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array(
            [
                0.25 * s,
                (R[0, 1] + R[1, 0]) / s,
                (R[0, 2] + R[2, 0]) / s,
                (R[2, 1] - R[1, 2]) / s,
            ],
            dtype=np.float64,
        )
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array(
            [
                (R[0, 1] + R[1, 0]) / s,
                0.25 * s,
                (R[1, 2] + R[2, 1]) / s,
                (R[0, 2] - R[2, 0]) / s,
            ],
            dtype=np.float64,
        )
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array(
            [
                (R[0, 2] + R[2, 0]) / s,
                (R[1, 2] + R[2, 1]) / s,
                0.25 * s,
                (R[1, 0] - R[0, 1]) / s,
            ],
            dtype=np.float64,
        )
    return q / np.linalg.norm(q)


class UR12eKinematics:
    """Pure-NumPy UR12e FK and 6x6 geometric Jacobian with auto-calibrated flange->TCP offset."""

    def __init__(self, flange_T_tcp: np.ndarray | None = None) -> None:
        self.flange_T_tcp = np.eye(4, dtype=np.float64) if flange_T_tcp is None else np.asarray(flange_T_tcp, float)

    def flange_fk(self, q: Sequence[float]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return (T_base_flange, joint_frame_transforms [T0..T6])."""
        T = np.eye(4, dtype=np.float64)
        frames = [T.copy()]
        for th, d, a, alpha in zip(q, UR12E_DH_D, UR12E_DH_A, UR12E_DH_ALPHA):
            T = T @ _dh_matrix(float(th), d, a, alpha)
            frames.append(T.copy())
        return T, frames

    def calibrate_tcp_from_state(self, q: Sequence[float], tcp_pose: Sequence[float]) -> np.ndarray:
        """Fit exact T_flange_tcp from a live (position, tcp_pose) pair."""
        T_flange, _ = self.flange_fk(q)
        T_tcp = pose_to_matrix(tcp_pose)
        self.flange_T_tcp = np.linalg.inv(T_flange) @ T_tcp
        return self.flange_T_tcp

    def tcp_fk_and_jacobian(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (tcp_pos (3,), tcp_quat_xyzw (4,), J_tcp (6, 6)) in base frame."""
        T_flange, frames = self.flange_fk(q)
        T_tcp = T_flange @ self.flange_T_tcp
        p_tcp = T_tcp[:3, 3]
        q_tcp = matrix_to_quat_xyzw(T_tcp[:3, :3])

        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            z_i = frames[i][:3, 2]
            p_i = frames[i][:3, 3]
            J[:3, i] = np.cross(z_i, p_tcp - p_i)
            J[3:, i] = z_i
        return p_tcp, q_tcp, J


def dls_ik_step(J: np.ndarray, error_6d: np.ndarray, damping: float = 0.05) -> np.ndarray:
    """1-step damped least-squares differential IK: dq = J^T (J J^T + lambda^2 I)^-1 e."""
    A = J @ J.T + (damping**2) * np.eye(6, dtype=np.float64)
    return J.T @ np.linalg.solve(A, error_6d)


# ---------------------------------------------------------------------------
# Policy loading (TorchScript exported/policy.pt, ONNX, or raw RSL-RL model_*.pt)
# ---------------------------------------------------------------------------
def resolve_policy_path(path: Path | str | None = None) -> Path:
    """Resolve a file or run directory to a loadable policy artifact."""
    if path is None:
        base = DEFAULT_MODEL_DIR
    else:
        base = Path(path)
        if not base.is_absolute():
            cand = ROOT / base
            if cand.exists():
                base = cand
    if base.is_file():
        return base
    if not base.is_dir():
        raise FileNotFoundError(f"Policy path not found: {base}")

    # If pointing at rl_models/sun_gear, descend into newest timestamped run dir
    run_dirs = sorted(
        [d for d in base.iterdir() if d.is_dir() and ((d / "exported").is_dir() or list(d.glob("model_*.pt")))],
        key=lambda d: d.name,
    )
    target_dir = run_dirs[-1] if run_dirs and not (base / "exported").is_dir() and not list(base.glob("model_*.pt")) else base

    for rel in ("exported/policy.pt", "exported/policy.onnx"):
        candidate = target_dir / rel
        if candidate.is_file():
            return candidate

    ckpts = list(target_dir.glob("model_*.pt"))
    if ckpts:
        def _step_num(p: Path) -> int:
            m = re.search(r"model_(\d+)\.pt$", p.name)
            return int(m.group(1)) if m else -1

        return max(ckpts, key=_step_num)

    raise FileNotFoundError(f"No policy.pt, policy.onnx, or model_*.pt found in {target_dir}")


class SunGearPolicyRunner:
    """CPU policy wrapper returning 4-DoF action in [-1, 1] from a 168-dim float32 observation."""

    def __init__(self, policy_path: Path | str) -> None:
        self.path = resolve_policy_path(policy_path)
        self.backend = ""
        self._infer_fn: Callable[[np.ndarray], np.ndarray]

        if self.path.suffix == ".onnx":
            self._load_onnx(self.path)
        else:
            self._load_torch(self.path)

    def _load_onnx(self, path: Path) -> None:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        self.backend = f"onnxruntime ({path.name})"

        def _run(obs: np.ndarray) -> np.ndarray:
            x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
            out = sess.run([out_name], {in_name: x})[0]
            return np.asarray(out, dtype=np.float64).reshape(-1)

        self._infer_fn = _run

    def _load_torch(self, path: Path) -> None:
        import torch

        # 1. Try TorchScript first (exported/policy.pt)
        try:
            scripted = torch.jit.load(str(path), map_location="cpu")
            scripted.eval()
            self.backend = f"torchscript ({path.name})"

            def _run_ts(obs: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    x = torch.from_numpy(np.asarray(obs, dtype=np.float32).reshape(1, -1))
                    y = scripted(x)
                return y.cpu().numpy().astype(np.float64).reshape(-1)

            self._infer_fn = _run_ts
            return
        except RuntimeError:
            pass

        # 2. Fallback: raw RSL-RL checkpoint (model_*.pt)
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        state = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
        if state is None:
            raise RuntimeError(f"Unsupported checkpoint format in {path}: keys={list(ckpt.keys())}")

        # Extract optional empirical obs normalizer
        mean_t = state.get("obs_normalizer._mean")
        std_t = state.get("obs_normalizer._std")
        eps = 1.0e-2
        if mean_t is None and "obs_norm_state_dict" in ckpt:
            ns = ckpt["obs_norm_state_dict"]
            mean_t = ns.get("_mean")
            std_t = ns.get("_std")
            eps = float(ns.get("eps", 1.0e-2))

        # Reconstruct MLP linear layers in index order (matching [256, 256, 128] ELU MLP)
        weight_keys = sorted(
            [k for k in state if k.endswith(".weight") and ("mlp" in k or "actor" in k)],
            key=lambda k: [int(n) for n in re.findall(r"\d+", k)],
        )
        if not weight_keys:
            raise RuntimeError(f"Could not find actor MLP weights in {path}; keys={list(state.keys())}")

        layers = []
        for wk in weight_keys:
            bk = wk[:-7] + ".bias"
            layers.append((state[wk].float(), state[bk].float()))

        mean_np = mean_t.float().reshape(-1) if mean_t is not None else None
        std_np = std_t.float().reshape(-1) if std_t is not None else None
        self.backend = f"rsl_rl_ckpt ({path.name}, norm={'yes' if mean_np is not None else 'no'})"

        def _run_ckpt(obs: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                x = torch.from_numpy(np.asarray(obs, dtype=np.float32).reshape(-1))
                if mean_np is not None and std_np is not None:
                    x = (x - mean_np) / (std_np + eps)
                for idx, (w, b) in enumerate(layers):
                    x = torch.nn.functional.linear(x, w, b)
                    if idx < len(layers) - 1:
                        x = torch.nn.functional.elu(x)
            return x.cpu().numpy().astype(np.float64).reshape(-1)

        self._infer_fn = _run_ckpt

    def warmup(self, obs_dim: int = 168) -> float:
        """Run one dummy inference before servo_start() to avoid JIT/runtime startup lag."""
        t0 = time.monotonic()
        _ = self.act(np.zeros(obs_dim, dtype=np.float32))
        return time.monotonic() - t0

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(self._infer_fn(obs), -1.0, 1.0)


# ---------------------------------------------------------------------------
# Observation history builder (exact Isaac Lab ObservationManager layout)
# ---------------------------------------------------------------------------
TERM_DIMS = (
    ("tcp_pos_rel_est", 3),
    ("wrist_yaw_rel_sincos", 2),
    ("tcp_lin_vel", 3),
    ("tcp_ang_vel", 3),
    ("wrench_tared_ema", 6),
    ("last_servo_action", 4),
)
WRENCH_NORM_SCALES = np.array([10.0, 10.0, 20.0, 1.5, 1.5, 1.5], dtype=np.float64)


class ObsHistoryBuffer:
    """Term-major 8-step observation history matching Isaac Lab flatten_history_dim=True.

    Isaac Lab's ObservationManager maintains a (history_length, term_dim) circular buffer
    *per term* and concatenates the flattened buffers across terms:
        [term_0(t-7..t0), term_1(t-7..t0), ..., term_5(t-7..t0)]  -> 168 floats.
    On reset, the first observation is replicated across all 8 history slots.
    """

    def __init__(self, history_length: int = 8) -> None:
        self.history_length = int(history_length)
        self._buffers: dict[str, collections.deque[np.ndarray]] = {
            name: collections.deque(maxlen=self.history_length) for name, _ in TERM_DIMS
        }
        self._initialized = False

    def reset(self) -> None:
        for buf in self._buffers.values():
            buf.clear()
        self._initialized = False

    def push_and_flatten(self, terms: dict[str, np.ndarray]) -> np.ndarray:
        if not self._initialized:
            for name, dim in TERM_DIMS:
                v = np.asarray(terms[name], dtype=np.float32).reshape(dim)
                for _ in range(self.history_length):
                    self._buffers[name].append(v.copy())
            self._initialized = True
        else:
            for name, dim in TERM_DIMS:
                v = np.asarray(terms[name], dtype=np.float32).reshape(dim)
                self._buffers[name].append(v.copy())

        parts = [np.concatenate(list(self._buffers[name]), axis=0) for name, _ in TERM_DIMS]
        return np.concatenate(parts, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# RL Insertion Controller (reusable by manual CLI AND try_pipeline.py)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class RLInsertConfig:
    """Parameters matching CartesianServoActionCfg + SunGearRuntimeState."""

    # Control loop
    control_hz: float = 20.0
    max_duration_s: float = 30.0
    servo_horizon_s: float = 0.25
    servo_points: int = 4

    # Action scaling (at 20 Hz)
    xy_scale_m: float = 0.0015
    z_down_scale_m: float = 0.0020
    z_up_scale_m: float = 0.0015
    yaw_scale_rad: float = math.radians(4.5)
    action_scale: float = 1.0  # e.g. 0.3 for cautious air-test

    # Wrench filtering & sign (sim expects +Fz when pushing down on planets)
    wrench_ema_alpha: float = 0.30
    wrench_sign: float = 1.0  # set to -1.0 if live cell wrench has opposite sign
    wrench_frame: str = "base_rot_tare"  # "base_rot_tare" (UR default), "base", or "tool"
    fz_max_n: float = 15.0
    fxy_max_n: float = 8.0
    backoff_gain_m_per_n: float = 0.00025
    max_backoff_m: float = 0.0015
    force_abort_n: float = 45.0

    # Workspace safety box relative to p_goal_est (calibrated-TCP-offset invariant)
    workspace_xy_limit_m: float = 0.018
    workspace_z_below_goal_m: float = 0.0035  # goal_z - 3.5 mm (= table + 11 mm)
    workspace_z_above_goal_m: float = 0.0375  # goal_z + 37.5 mm (= table + 52 mm)

    # DLS IK & joint safety caps
    ik_damping: float = 0.05
    max_joint_vel_rad_s: float = 0.35
    max_joint_lead_rad: float = 0.08
    joint_limit_margin_rad: float = 0.05

    # Seating detection
    seated_tol_m: float = 0.0025  # TCP within 2.5 mm of seated_z
    seated_hold_steps: int = 5
    seated_max_fz_n: float = 12.0

    # Telemetry
    log_dir: Path | None = DATA / "try" / "rl_sun_logs"


class SunGearRLInserter:
    """Closed-loop 20 Hz RL sun-gear insertion controller over cell.servo()."""

    def __init__(self, policy_path: Path | str | None = None, config: RLInsertConfig | None = None) -> None:
        self.cfg = config or RLInsertConfig()
        self.policy = SunGearPolicyRunner(policy_path)
        self.kin = UR12eKinematics()
        self.obs_buf = ObsHistoryBuffer(history_length=8)

    def compute_safe_target(
        self,
        action: np.ndarray,
        cur_tcp_pos: np.ndarray,
        cur_yaw: float,
        base_down_quat: np.ndarray,
        wrench_ema: np.ndarray,
        p_goal_est: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Map 4-DoF action + wrench to safe (p_des, q_des, force_clamped). Mirrors actions.py."""
        cfg = self.cfg
        a = np.clip(action, -1.0, 1.0) * cfg.action_scale

        dx = float(a[0]) * cfg.xy_scale_m
        dy = float(a[1]) * cfg.xy_scale_m
        dz = float(a[2]) * (cfg.z_up_scale_m if a[2] >= 0.0 else cfg.z_down_scale_m)
        dyaw = float(a[3]) * cfg.yaw_scale_rad

        # Axial force ceiling (+Fz = upward reaction force on wrist)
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

        p_des = cur_tcp_pos + np.array([dxy_safe[0], dxy_safe[1], dz_safe], dtype=np.float64)
        p_des[0] = float(np.clip(p_des[0], p_goal_est[0] - cfg.workspace_xy_limit_m, p_goal_est[0] + cfg.workspace_xy_limit_m))
        p_des[1] = float(np.clip(p_des[1], p_goal_est[1] - cfg.workspace_xy_limit_m, p_goal_est[1] + cfg.workspace_xy_limit_m))
        p_des[2] = float(
            np.clip(
                p_des[2],
                p_goal_est[2] - cfg.workspace_z_below_goal_m,
                p_goal_est[2] + cfg.workspace_z_above_goal_m,
            )
        )

        # Maintain straight-down roll/pitch, apply incremental yaw around base +Z
        q_des = quat_mul_xyzw(quat_from_yaw_xyzw(cur_yaw + dyaw), base_down_quat)
        q_des /= np.linalg.norm(q_des)
        return p_des, q_des, (fz_clamped or fxy_clamped)

    def solve_ik_step(
        self,
        q_curr: np.ndarray,
        p_des: np.ndarray,
        q_des: np.ndarray,
        dt: float,
        q_min: np.ndarray,
        q_max: np.ndarray,
    ) -> np.ndarray:
        """1-step DLS differential IK with joint velocity, lead, and limit clamps."""
        cfg = self.cfg
        p_fk, q_fk, J = self.kin.tcp_fk_and_jacobian(q_curr)
        pos_err = p_des - p_fk
        rot_err = axis_angle_from_quat_xyzw(quat_mul_xyzw(q_des, quat_conj_xyzw(q_fk)))
        dq = dls_ik_step(J, np.concatenate([pos_err, rot_err]), damping=cfg.ik_damping)
        max_dq = min(cfg.max_joint_vel_rad_s * dt, cfg.max_joint_lead_rad)
        dq = np.clip(dq, -max_dq, max_dq)
        return np.clip(q_curr + dq, q_min, q_max)

    def insert(
        self,
        cell: Any,
        p_goal_est: Sequence[float],
        seated_z: float | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run closed-loop RL sun-gear insertion from the arm's current hover pose.

        Args:
            cell: Connected cell_api.Cell client (must be in 'ready' mode, hovering 3-8 mm above planets).
            p_goal_est: Estimated seated TCP position [x, y, z] in base frame (m), in the same TCP
                convention as cell.state()["tcp_pose"].
            seated_z: TCP Z height below which the sun gear is considered seated (default: p_goal_est[2] + seated_tol_m).
            dry_run: If True, reads state and runs policy inference without calling servo_start/servo.
        """
        cfg = self.cfg
        dt = 1.0 / cfg.control_hz
        p_goal = np.asarray(p_goal_est, dtype=np.float64).reshape(3)
        z_seat_thresh = float(seated_z) if seated_z is not None else float(p_goal[2] + cfg.seated_tol_m)

        caps = cell.capabilities()
        if not dry_run and "servo" not in caps.get("commands", []):
            raise RuntimeError("This cell does not support 'servo'")

        q_min_raw = caps.get("joint_min") or [-2.0 * math.pi] * 6
        q_max_raw = caps.get("joint_max") or [2.0 * math.pi] * 6
        q_min = np.array([v + cfg.joint_limit_margin_rad if math.isfinite(v) else -6.0 for v in q_min_raw], float)
        q_max = np.array([v - cfg.joint_limit_margin_rad if math.isfinite(v) else 6.0 for v in q_max_raw], float)

        # Warm up policy BEFORE servo_start() so 1 s watchdog is never hit
        warmup_s = self.policy.warmup(168)
        print(f"  [RL] Loaded {self.policy.backend} (warmup {warmup_s * 1000:.1f} ms)")

        # Read initial state & calibrate exact flange->TCP offset
        st0 = cell.state()
        if st0.get("mode") != "ready":
            raise RuntimeError(f"Robot must be 'ready' before RL insertion (got {st0.get('mode')!r})")

        q0 = np.asarray(st0["position"], dtype=np.float64)
        tcp0 = np.asarray(st0["tcp_pose"], dtype=np.float64)
        self.kin.calibrate_tcp_from_state(q0, tcp0)

        # Reference straight-down orientation (yaw=0 base orientation so q_des = Rz(yaw) * base_down_quat)
        down0 = np.asarray(straight_down(tcp0[3:7]), dtype=np.float64)
        yaw_init = yaw_from_quat_xyzw(down0)
        base_down_quat = quat_mul_xyzw(quat_from_yaw_xyzw(-yaw_init), down0)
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

        print(
            f"  [RL] Start TCP={[round(v, 4) for v in tcp0[:3]]}, "
            f"p_goal_est={[round(v, 4) for v in p_goal]}, seated_z<={z_seat_thresh:.4f} m, "
            f"tare_F={[round(v, 2) for v in wrench_tare[:3]]} N"
        )

        # Telemetry log buffers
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
                cur_pos = tcp[:3]
                cur_quat = tcp[3:7]
                cur_yaw = yaw_from_quat_xyzw(cur_quat)

                # TCP linear & angular velocity (use tcp_twist if finite, else finite-diff)
                twist = st.get("tcp_twist")
                now_t = time.monotonic()
                dt_meas = max(now_t - prev_t, 1.0e-3)
                if twist is not None and len(twist) == 6 and all(math.isfinite(v) for v in twist):
                    lin_vel = np.asarray(twist[:3], dtype=np.float64)
                    ang_vel = np.asarray(twist[3:6], dtype=np.float64)
                else:
                    lin_vel = (cur_pos - prev_tcp_pos) / dt_meas
                    ang_vel = np.zeros(3, dtype=np.float64)
                prev_tcp_pos = cur_pos.copy()
                prev_t = now_t

                # Tared EMA wrench (in world/base frame)
                w_raw = np.asarray(st.get("wrench") or [0.0] * 6, dtype=np.float64)
                w_raw = np.where(np.isfinite(w_raw), w_raw, wrench_tare)
                w_tared = tare_wrench_in_frame(
                    w_raw, wrench_tare, cur_quat, tare_tool_f, tare_tool_t, cfg.wrench_frame, cfg.wrench_sign
                )
                wrench_ema = cfg.wrench_ema_alpha * w_tared + (1.0 - cfg.wrench_ema_alpha) * wrench_ema

                f_norm = float(np.linalg.norm(w_tared[:3]))
                if f_norm > cfg.force_abort_n:
                    status = "force_abort"
                    reason = f"|F|={f_norm:.1f} N exceeded {cfg.force_abort_n:.1f} N"
                    break

                # Check seating condition
                if cur_pos[2] <= z_seat_thresh and abs(float(wrench_ema[2])) <= cfg.seated_max_fz_n:
                    seated_count += 1
                    if seated_count >= cfg.seated_hold_steps:
                        status = "success"
                        reason = f"seated at Z={cur_pos[2]:.4f} m (<= {z_seat_thresh:.4f} m) for {seated_count} steps"
                        break
                else:
                    seated_count = 0

                # Build 21-dim observation terms matching observations.py
                dyaw_rel = cur_yaw - yaw_init
                terms = {
                    "tcp_pos_rel_est": np.clip((cur_pos - p_goal) / 0.020, -5.0, 5.0),
                    "wrist_yaw_rel_sincos": np.array([math.sin(dyaw_rel), math.cos(dyaw_rel)], dtype=np.float64),
                    "tcp_lin_vel": np.clip(lin_vel / 0.05, -5.0, 5.0),
                    "tcp_ang_vel": np.clip(ang_vel / 1.0, -5.0, 5.0),
                    "wrench_tared_ema": np.clip(wrench_ema / WRENCH_NORM_SCALES, -2.5, 2.5),
                    "last_servo_action": last_action,
                }
                obs_168 = self.obs_buf.push_and_flatten(terms)

                # Policy inference -> safe Cartesian target -> 1-step DLS IK
                # Use max(EMA, instantaneous) for the safety force ceiling so sudden tooth impacts
                # are clamped immediately rather than lagging behind the EMA filter.
                action = self.policy.act(obs_168)
                last_action = action.copy()
                w_safety = np.where(np.abs(w_tared) > np.abs(wrench_ema), w_tared, wrench_ema)
                p_des, q_des, force_clamped = self.compute_safe_target(
                    action, cur_pos, cur_yaw, base_down_quat, w_safety, p_goal
                )
                q_target = self.solve_ik_step(q_curr, p_des, q_des, dt, q_min, q_max)

                # Stream micro-batch ramp to cell.servo()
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
                        "tcp_pos": cur_pos.copy(),
                        "wrench_ema": wrench_ema.copy(),
                        "action": action.copy(),
                        "p_des": p_des.copy(),
                        "force_clamped": force_clamped,
                    }
                )
                if step % 10 == 0:
                    print(
                        f"    t={elapsed:4.2f}s  dz={(cur_pos[2] - p_goal[2]) * 1000:+5.1f}mm  "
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
                    print(f"  [RL] warning: servo_stop failed: {exc}")

        log_path = self._save_log(log_rows, status, reason)
        print(f"  [RL] Finished: {status} ({reason}), {step} steps" + (f", log: {log_path}" if log_path else ""))
        return {"status": status, "reason": reason, "steps": step, "log_path": str(log_path) if log_path else None}

    def _save_log(self, rows: list[dict[str, Any]], status: str, reason: str) -> Path | None:
        if not rows or self.cfg.log_dir is None:
            return None
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = self.cfg.log_dir / f"rl_sun_{stamp}_{status}.npz"
        np.savez(
            out,
            t=np.array([r["t"] for r in rows]),
            late=np.array([r["late"] for r in rows]),
            tcp_pos=np.array([r["tcp_pos"] for r in rows]),
            wrench_ema=np.array([r["wrench_ema"] for r in rows]),
            action=np.array([r["action"] for r in rows]),
            p_des=np.array([r["p_des"] for r in rows]),
            force_clamped=np.array([r["force_clamped"] for r in rows]),
            status=status,
            reason=reason,
        )
        return out


def tare_wrench_in_frame(
    w_raw: np.ndarray,
    wrench_tare: np.ndarray,
    cur_quat: Sequence[float],
    tare_tool_f: np.ndarray,
    tare_tool_t: np.ndarray,
    wrench_frame: str = "base_rot_tare",
    wrench_sign: float = 1.0,
) -> np.ndarray:
    """Compute world/base-frame tared 6D wrench compensating for wrist rotation.

    - 'base_rot_tare': UR actual_TCP_force is reported in base frame, while raw wrist F/T bias
      rotates with wrist_3. Rotating the tare vector with R_base_tool cancels both vertical
      gravity and rotating wrist bias.
    - 'base': static base-frame subtraction (w_raw - wrench_tare).
    - 'tool': w_raw is in tool frame; tare in tool frame then rotate into base frame.
    """
    if wrench_frame == "base":
        w_tared = w_raw - wrench_tare
    elif wrench_frame == "base_rot_tare":
        R_t = quat_to_matrix(cur_quat)
        w_tared = np.concatenate([w_raw[:3] - R_t @ tare_tool_f, w_raw[3:6] - R_t @ tare_tool_t])
    elif wrench_frame == "tool":
        R_t = quat_to_matrix(cur_quat)
        dw = w_raw - wrench_tare
        w_tared = np.concatenate([R_t @ dw[:3], R_t @ dw[3:6]])
    else:
        raise ValueError(f"Unknown wrench_frame={wrench_frame!r}")
    return wrench_sign * w_tared


# ---------------------------------------------------------------------------
# Standalone CLI for FK/wrench check, air test, and manual-hover insertion
# ---------------------------------------------------------------------------
def _run_check_fk(cell: Any) -> int:
    kin = UR12eKinematics()
    st = cell.state()
    q = np.asarray(st["position"], dtype=np.float64)
    tcp = np.asarray(st["tcp_pose"], dtype=np.float64)
    T_ft = kin.calibrate_tcp_from_state(q, tcp)
    print(f"Connected: mode={st.get('mode')!r}, servo={'servo' in cell.capabilities().get('commands', [])}")
    print(f"Calibrated flange->TCP xyz (m): {np.round(T_ft[:3, 3], 5)}")
    print(f"Calibrated flange->TCP R:\n{np.round(T_ft[:3, :3], 4)}")
    print("\nTaring wrench for 0.5 s... push UP (+Z) and sideways (+X) on the fingertips to check frame & sign:")
    samples = [np.asarray(cell.state().get("wrench") or [0.0] * 6, dtype=np.float64) for _ in range(10)]
    tare = np.mean(samples, axis=0)
    R0 = quat_to_matrix(tcp[3:7])
    tare_tool_f, tare_tool_t = R0.T @ tare[:3], R0.T @ tare[3:6]
    print(f"  Raw tare F={np.round(tare[:3], 2)} N, T={np.round(tare[3:6], 3)} Nm")
    try:
        for _ in range(20):
            s = cell.state()
            w = np.asarray(s.get("wrench") or [0.0] * 6, dtype=np.float64)
            q_cur = s["tcp_pose"][3:7]
            fb = tare_wrench_in_frame(w, tare, q_cur, tare_tool_f, tare_tool_t, "base")[:3]
            fr = tare_wrench_in_frame(w, tare, q_cur, tare_tool_f, tare_tool_t, "base_rot_tare")[:3]
            ft = tare_wrench_in_frame(w, tare, q_cur, tare_tool_f, tare_tool_t, "tool")[:3]
            print(
                f"  base=[{fb[0]:+5.1f},{fb[1]:+5.1f},{fb[2]:+5.1f}]  "
                f"rot_tare=[{fr[0]:+5.1f},{fr[1]:+5.1f},{fr[2]:+5.1f}]  "
                f"tool->base=[{ft[0]:+5.1f},{ft[1]:+5.1f},{ft[2]:+5.1f}] N"
            )
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 0

    ans = input("\nRun free-air +45 deg wrist twist check to see which mode stays ~0 N? Type yes: ").strip().lower()
    if ans == "yes":
        q_start = list(cell.state()["position"])
        q_twist = list(q_start)
        q_twist[5] += math.radians(45.0)
        try:
            cell.move_j(q_twist, speed=0.3, acceleration=0.5)
            time.sleep(0.4)
            s = cell.state()
            w = np.asarray(s.get("wrench") or [0.0] * 6, dtype=np.float64)
            q_cur = s["tcp_pose"][3:7]
            for mode_name in ("base", "base_rot_tare", "tool"):
                f = tare_wrench_in_frame(w, tare, q_cur, tare_tool_f, tare_tool_t, mode_name)[:3]
                print(f"  At +45 deg, {mode_name:14s}: dF=[{f[0]:+5.2f}, {f[1]:+5.2f}, {f[2]:+5.2f}] N (|Fxy|={np.linalg.norm(f[:2]):.2f} N)")
        finally:
            cell.move_j(q_start, speed=0.3, acceleration=0.5)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", type=Path, default=DEFAULT_MODEL_DIR, help="Path to run dir, policy.pt, .onnx, or model_*.pt")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-fk", action="store_true", help="Read-only FK calibration & live wrench sign check")
    mode.add_argument("--air-test", type=float, metavar="OFFSET_M", help="Run policy in free air (e.g. 0.05 = +5 cm) with 0.3x action scale")
    mode.add_argument("--manual", action="store_true", help="Run RL insertion from current manually positioned hover pose")
    p.add_argument("--hover-mm", type=float, default=5.0, help="--manual: how many mm above planets' tops the sun bottom starts (default 5 mm)")
    p.add_argument("--gear-height-mm", type=float, default=16.0, help="Sun gear height in mm (default 16 mm)")
    p.add_argument("--action-scale", type=float, default=None, help="Override action scale (default 0.3 for --air-test, 1.0 for --manual)")
    p.add_argument("--wrench-sign", type=float, choices=(1.0, -1.0), default=1.0, help="Flip to -1.0 if upward push gives -Fz")
    p.add_argument(
        "--wrench-frame",
        choices=("base_rot_tare", "base", "tool"),
        default="base_rot_tare",
        help="Wrench frame & tare mode (default: base_rot_tare, cancels rotating wrist F/T bias)",
    )
    p.add_argument("--duration", type=float, default=30.0, help="Max insertion duration in seconds (default 30.0)")
    p.add_argument("--fz-max", type=float, default=15.0, help="Axial force ceiling in N (default 15.0)")
    p.add_argument("--fxy-max", type=float, default=8.0, help="Lateral force ceiling in N (default 8.0)")
    p.add_argument("--dry-run", action="store_true", help="Run policy inference and log without commanding servo")
    p.add_argument("--release", action="store_true", help="Close fingers to release sun gear if insertion succeeds")
    p.add_argument("--freedrive", action="store_true", help="--manual: enable freedrive so you can position the arm by hand first")
    args = p.parse_args(argv)

    cell = CellConfig.load().connect()
    if args.check_fk:
        return _run_check_fk(cell)

    if args.manual and args.freedrive:
        print("Enabling freedrive: position the grasped sun gear 3-8 mm above the 4 planets, straight down.")
        cell.freedrive(True)
        try:
            input("Press Enter once positioned to lock the arm: ")
        finally:
            cell.freedrive(False)
        time.sleep(0.3)

    st = cell.state()
    tcp0 = np.asarray(st["tcp_pose"], dtype=np.float64)
    drop_m = (args.gear_height_mm + args.hover_mm) / 1000.0

    if args.air_test is not None:
        # Target is shifted up so the arm stays safely in free air
        p_goal_est = np.array([tcp0[0], tcp0[1], tcp0[2] - drop_m], dtype=np.float64)
        action_scale = 0.3 if args.action_scale is None else args.action_scale
        print(f"AIR TEST mode (action_scale={action_scale}, target drop={drop_m * 1000:.1f} mm from current air pose).")
    else:
        p_goal_est = np.array([tcp0[0], tcp0[1], tcp0[2] - drop_m], dtype=np.float64)
        action_scale = 1.0 if args.action_scale is None else args.action_scale
        print(f"MANUAL INSERTION mode (hover={args.hover_mm:.1f} mm -> expected seated TCP Z={p_goal_est[2]:.4f} m).")

    cfg = RLInsertConfig(
        max_duration_s=args.duration,
        action_scale=action_scale,
        wrench_sign=args.wrench_sign,
        wrench_frame=args.wrench_frame,
        fz_max_n=args.fz_max,
        fxy_max_n=args.fxy_max,
    )
    inserter = SunGearRLInserter(args.policy, config=cfg)

    if not args.dry_run:
        if input("Someone at the emergency stop? Type yes to start RL servo: ").strip().lower() != "yes":
            print("Cancelled.")
            return 0

    result = inserter.insert(cell, p_goal_est=p_goal_est, dry_run=args.dry_run)

    if result["status"] == "success" and args.release and not args.dry_run:
        print("Seated! Closing fingers to release sun gear...")
        cell.gripper_move(0.0, 60.0)
        time.sleep(0.25)
        here = cell.state()["tcp_pose"]
        cell.move_l([here[0], here[1], here[2] + 0.08, *here[3:]], speed=0.03, acceleration=0.2)
    return 0 if result["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
