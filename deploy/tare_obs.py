"""Everything between the cell's readings and the policy's 24 inputs: frames, F/T tare, force filter, velocities,
the observation vector.  Same conventions as the simulation the policy was trained in (IsaacLab branch
forge-gearmesh-lbr, task Isaac-Forge-GearMesh-LBR-UR-Direct-v0, forge_env.py ForgeEnv._get_observations and
ForgeUREnv._ft_frame / _ft_update).

Frames
------
  cell base   the frame of state()["tcp_pose"] (the UR controller's base frame)
  world       the frame the policy reads and acts in: the simulation's world = the sim UR's base_link = the UR DH base
              turned 180 deg about z (checked: DH FK of the sim's reset joints, turned 180 deg, gives the sim's TCP
              (0.620, 0, z)).  world = Rz(180 deg - base_yaw) x cell base, base_yaw = the cell base -> DH base yaw
              that main.py finds at the start (0 when the cell reports in the DH base).
  tool        the controlled frame: the closed fingers' tip (calibration/tool/fingertip.json, in the tcp_pose frame),
              its axes the tcp_pose frame's turned --tool-yaw-deg about z.  The sim's tool frame has z out of the
              flange (pointing down when the hand is down) and the jaws closing along y: set --tool-yaw-deg so that
              the real jaws close along the frame's y.

Run alone: python deploy/tare_obs.py --tare   reads the cell (moves nothing), tares the F/T with the gear held still
in the air, saves the bias to calibration/tool/ft_bias.json (main.py tares by itself at its start too).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ======================================================================================== quaternions (wxyz, as Isaac)
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat_quat(R):
    """Rotation matrix -> unit quaternion wxyz, w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def axis_angle(q):
    """Rotation vector of q (isaaclab.utils.math.axis_angle_from_quat: the shortest rotation)."""
    q = q if q[0] >= 0 else -q
    n = float(np.linalg.norm(q[1:]))
    angle = 2.0 * math.atan2(n, q[0])
    k = math.sin(0.5 * angle) / angle if abs(angle) > 1e-6 else 0.5 - angle * angle / 48.0
    return q[1:] / k


def rot_err(Rt, R):
    """Rotation vector of Rt R^T: the rotation taking R to Rt (forge_env._rot_err)."""
    return axis_angle(mat_quat(Rt @ R.T))


def quat_from_euler_xyz(roll, pitch, yaw):
    """isaacsim.core.utils.torch.quat_from_euler_xyz, wxyz."""
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return np.array([
        cy * cr * cp + sy * sr * sp,
        cy * sr * cp - sy * cr * sp,
        cy * cr * sp + sy * sr * cp,
        sy * cr * cp - cy * sr * sp,
    ])


def euler_xyz(q):
    """isaacsim.core.utils.torch.get_euler_xyz: roll, pitch, yaw, each in [0, 2 pi)."""
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), w * w - x * x - y * y + z * z)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z)
    tau = 2.0 * math.pi
    return roll % tau, pitch % tau, yaw % tau


def wrap_yaw(a):
    """factory_utils.wrap_yaw: yaw on [-125, 235] deg."""
    return a - 2.0 * math.pi if a > math.radians(235.0) else a


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose_to_T(pose_xyzw):
    """The cell's [x, y, z, qx, qy, qz, qw] -> 4x4."""
    T = np.eye(4)
    T[:3, 3] = pose_xyzw[:3]
    qx, qy, qz, qw = pose_xyzw[3:7]
    T[:3, :3] = qmat(np.array([qw, qx, qy, qz]) / np.linalg.norm([qw, qx, qy, qz]))
    return T


def T_to_pose(T):
    w, x, y, z = mat_quat(T[:3, :3])
    return [*T[:3, 3].tolist(), x, y, z, w]


# ============================================================================================================ frames
class TaskFrame:
    """cell base <-> world (the policy's frame): world = Rz(pi - base_yaw) x cell base."""

    def __init__(self, base_yaw: float = 0.0):
        self.T = np.eye(4)
        self.T[:3, :3] = Rz(math.pi - base_yaw)
        self.Ti = np.linalg.inv(self.T)

    def to_world(self, T_cell):
        return self.T @ T_cell

    def to_cell(self, T_world):
        return self.Ti @ T_world

    def vec_to_world(self, v):
        return self.T[:3, :3] @ v

    def point_to_world(self, p):
        return self.T[:3, :3] @ np.asarray(p, float) + self.T[:3, 3]

    def point_to_cell(self, p):
        return self.Ti[:3, :3] @ np.asarray(p, float) + self.Ti[:3, 3]


def load_tool(path: Path, yaw_deg: float):
    """tcp_pose frame -> the controlled frame: fingertip.json's tip, the axes turned yaw_deg about the tool z."""
    T = np.eye(4)
    T[:3, :3] = Rz(math.radians(yaw_deg))
    if path.exists():
        T[:3, 3] = json.loads(path.read_text())["tcp_T_tip_xyz"]
    else:
        print(f"no {path}: the controlled point is the tcp_pose point itself")
    return T


# ============================================================================================================ F/T
class FTTare:
    """The cell's wrench -> the contact force ON the tool and the contact torque about the fingertip (world).

    The wrench is first expressed in the tool frame (wrench_frame "base": rotated by the tool's orientation;
    "tool": as read), times wrench_sign (+1: the reading is the force ON the tool; measure it with main.py --check).
    The tare is the mean of that, in the tool frame, with the gear held still in the air: the gripper + gear weight
    is then constant in the tool frame for as long as the hand stays pointing down (only yaw changes in this task),
    as the sim's payload compensation + tare (ForgeUREnv._ft_tare) leaves only the contact wrench."""

    def __init__(self, wrench_frame: str = "base", wrench_sign: float = 1.0):
        self.wrench_frame, self.sign = wrench_frame, float(wrench_sign)
        self.bias = np.zeros(6)  # tool frame, about the tcp_pose point

    def _tool(self, w, R_tcp_cell):
        w = self.sign * np.asarray(w, float)
        f, t = w[:3], w[3:]
        if self.wrench_frame == "base":
            f, t = R_tcp_cell.T @ f, R_tcp_cell.T @ t
        return np.concatenate((f, t))

    def tare(self, samples):
        """samples: list of (wrench, R_tcp_cell). Returns the bias and the noise (std), tool frame."""
        ws = np.array([self._tool(w, R) for w, R in samples])
        self.bias = np.nanmean(ws, axis=0)
        return self.bias, np.nanstd(ws, axis=0)

    def save(self, path: Path, noise=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"bias_tool_frame": self.bias.tolist(), "noise_std": None if noise is None else
                                    np.asarray(noise).tolist(), "wrench_frame": self.wrench_frame,
                                    "wrench_sign": self.sign, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))

    def load(self, path: Path):
        d = json.loads(path.read_text())
        self.bias = np.asarray(d["bias_tool_frame"], float)
        return d

    def contact(self, w, T_tcp_cell, T_tip_cell, frame: TaskFrame):
        """Contact force ON the tool and torque about the fingertip, both in world (md_admittance's inputs)."""
        if not np.isfinite(w).all():
            return np.zeros(3), np.zeros(3)
        R = T_tcp_cell[:3, :3]
        e = self._tool(w, R) - self.bias
        f_c, t_c = R @ e[:3], R @ e[3:]  # cell base, torque about the tcp_pose point
        t_tip = t_c - np.cross(T_tip_cell[:3, 3] - T_tcp_cell[:3, 3], f_c)
        return frame.vec_to_world(f_c), frame.vec_to_world(t_tip)


def obs_force(f_contact_world, R_tip_world):
    """The policy's F/T input before filtering: minus the contact force on the tool, in the tool axes
    (ForgeUREnv._ft_frame returns -e[0:3], e = the compensated contact wrench in the sensor = tool axes)."""
    return -(R_tip_world.T @ f_contact_world)


class ForceFilter:
    """Forge's force smoothing: x <- 0.25 x_new + 0.75 x at every 120 Hz physics step (ft_smoothing_factor 0.25),
    i.e. a first-order filter of time constant (1/120) / -ln(0.75) = 29 ms; applied here at the real sample rate."""

    def __init__(self, alpha_120hz: float = 0.25, physics_dt: float = 1.0 / 120.0):
        self.tau = physics_dt / -math.log(1.0 - alpha_120hz)
        self.x = np.zeros(3)

    def reset(self, x=None):
        self.x = np.zeros(3) if x is None else np.asarray(x, float).copy()

    def step(self, x, dt):
        a = 1.0 - math.exp(-dt / self.tau)
        self.x = self.x + a * (np.asarray(x, float) - self.x)
        return self.x


class Velocity:
    """The fingertip's linear velocity and yaw rate (world), finite differences of the measured pose (the sim's
    ee_linvel_fd / ee_angvel_fd, roll and pitch rates zeroed as Forge does)."""

    def __init__(self):
        self.p, self.q = None, None
        self.v, self.w = np.zeros(3), np.zeros(3)

    def reset(self, p, q):
        self.p, self.q = np.asarray(p, float).copy(), np.asarray(q, float).copy()
        self.v, self.w = np.zeros(3), np.zeros(3)

    def step(self, p, q, dt):
        if self.p is None or dt <= 0:
            self.reset(p, q)
            return self.v, self.w
        self.v = (np.asarray(p) - self.p) / dt
        d = qmul(q, qconj(self.q))
        d = d * (1.0 if d[0] >= 0 else -1.0)
        self.w = axis_angle(d) / dt
        self.w[0:2] = 0.0
        self.p, self.q = np.asarray(p, float).copy(), np.asarray(q, float).copy()
        return self.v, self.w


# ======================================================================================================= observation
OBS_ORDER = ("fingertip_pos_rel_fixed", "fingertip_quat", "ee_linvel", "ee_angvel", "ft_force", "force_threshold",
             "prev_actions")  # ForgeEnvCfg.obs_order + prev_actions: 3 + 4 + 3 + 3 + 3 + 1 + 7 = 24


def build_obs(tip_pos, tip_quat, fixed_pos, linvel, angvel, ft_force, force_threshold, actions, quat_sign=1.0):
    """The actor's 24 inputs (ForgeEnv._get_observations), all in world:
      fingertip_pos_rel_fixed  tip - the action frame (the shaft's top)                      (3)
      fingertip_quat           the tip's quaternion wxyz with w and z set to 0, x quat_sign (the sim draws the sign
                               per episode, so either works)                                  (4)
      ee_linvel, ee_angvel     Velocity (angular: z only)                                     (3 + 3)
      ft_force                 ForceFilter(obs_force(...))                                    (3)
      force_threshold          the contact penalty's threshold, drawn U(5, 10) N per episode in training (1)
      prev_actions             the EMA-smoothed actions (ForgeActionMap.actions), [3:5] set to 0 (7)
    """
    q = np.asarray(tip_quat, float).copy()
    q[[0, 3]] = 0.0
    prev = np.asarray(actions, float).copy()
    prev[3:5] = 0.0
    o = np.concatenate((np.asarray(tip_pos) - np.asarray(fixed_pos), q * quat_sign, linvel, angvel, ft_force,
                        [float(force_threshold)], prev)).astype(np.float32)
    assert o.shape == (24,)
    return o


# ============================================================================================================== CLI
def _tare_cli(argv=None) -> int:
    import argparse
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    p = argparse.ArgumentParser(description="Tare the F/T: gear held still in the air, nothing touching it. Moves nothing.")
    p.add_argument("--tare", action="store_true", required=True)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--wrench-frame", choices=("base", "tool"), default="base")
    p.add_argument("--wrench-sign", type=float, default=1.0)
    p.add_argument("--out", default="calibration/tool/ft_bias.json")
    a = p.parse_args(argv)
    from forgis_team.config import CellConfig

    cell = CellConfig.load().connect(timeout_s=5.0)
    ft = FTTare(a.wrench_frame, a.wrench_sign)
    samples = []
    for _ in range(a.samples):
        s = cell.state()
        samples.append((np.asarray(s.get("wrench", [np.nan] * 6), float), pose_to_T(np.asarray(s["tcp_pose"], float))[:3, :3]))
        time.sleep(0.005)
    bias, noise = ft.tare(samples)
    ft.save(ROOT / a.out, noise)
    print(f"bias (tool frame) F {np.round(bias[:3], 2)} N, T {np.round(bias[3:], 3)} Nm; noise std {np.round(noise, 3)}")
    print(f"saved {ROOT / a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_tare_cli())
