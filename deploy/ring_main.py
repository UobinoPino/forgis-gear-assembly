"""The planetary ring policy, standalone: nominal controller + residual policy -> target pose -> controller.

Trained in forgis-planetary-gear (branch setup), task Forgis-PlanetaryRing-URImp-Direct-v0: the UR + 2F-140 holds the
ring by one side of its rim and lowers it over the carrier's planets.  This file carries everything between the robot's
readings and the pose to command, with no simulator behind it (RingCore, numpy):

  F/T        contact wrench ON the tool (tared) -> the mount's reading convention (minus it, tool axes, torque about
             the flange origin, flange_to_tcp_m above the TCP) -> clip +-50 N / Nm -> first-order filter (0.25 per
             120 Hz step = 29 ms) -> force (3) and torque (3) inputs
  inputs     23: TCP - the given kit centre (3), TCP quaternion wxyz with w and z set to 0 (4), linear and angular
             velocity (3 + 3, ZERO: in training the env overwrote its finite differences with (noisy - clean
             position) / dt, i.e. noise around zero, so zero is the training value), force (3), torque (3), the 4
             EMA-smoothed previous actions
  policy     rl_games checkpoint (.pth), LSTM, deterministic (RingPolicy, rl_games' own player), 15 Hz
  actions    4 (dx, dy, dz, dyaw) in [-1, 1], EMA 0.0625 (training U(0.025, 0.1)), x 20 mm / 0.097 rad, ADDED to the
             nominal controller's target
  nominal    the env's controller, every control tick: wait for the ring's axis to be over the centre, down at 5 mm/s
             until 2 N, press 3 N, spiral to 5 mm + yaw oscillation +-8 deg, cone tilt 1.5 deg, ring-centre tracking,
             insert, release
  release    training opens the gripper on the simulator's ground truth (ring within 1 mm of its seat).  Here
             ("height"): the ring's bottom centre (from the measured TCP pose, so the cone's tilt cancels) has been
             release_depth_m below the planets' top for release_dwell_s.  "gt" is only for the Isaac check, "off" never releases.

Two controllers under that target:
  md    the cell's mass-damper admittance (md_admittance.py v1.2.0, 100 Hz) -> IK (UR DH) -> cell.servo(): the real
        cell, --dry-run, and --isaac --mode md
  imp   the impedance law the policy was trained with.  A UR cannot run it (it needs joint torques), so it exists only
        in Isaac Lab (--isaac --mode imp): the check that this file reproduces the training's success rate.

    python deploy/ring_main.py --dry-run [--dry-seat]            # simulated cell, nothing is sent
    python deploy/ring_main.py --check --seconds 20              # real cell, read only (main.py's check)
    python deploy/ring_main.py --centre X Y Z --policy hold      # real cell: controller only, stays in place
    python deploy/ring_main.py --centre X Y Z --policy nominal   # real cell: nominal controller alone
    python deploy/ring_main.py --centre X Y Z                    # real cell: nominal + policy
    <isaaclab python> deploy/ring_main.py --isaac --mode imp --drive core --num-envs 512 --headless
    <isaaclab python> deploy/ring_main.py --isaac --mode imp --drive env --shadow --num-envs 64 --headless

--centre: the kit's centre in the cell base frame (m); Z = the top of the planets (table + 0.3 mm foot + 22.5 mm).
Start state, as in training: the ring pinched on one side of its rim (one fingertip inside, one outside, its bottom
level with the fingertips' ends), hand pointing down, the pinched side over one of the 4 gaps between the planets, the
ring's axis within 20 mm of the centre, the TCP 25-45 mm above the planets' top, the arm still, nothing touching.
The tool frame's +y must point from the ring's centre to the pinch point (the start check catches the other sign).

Someone at the emergency stop every time the arm moves.  Ctrl-C stops the servo: the arm stops where it is.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

OBS_DIM, ACTION_DIM = 23, 4
PHASES = ("down", "press", "spiral", "insert", "released")
# The training run's network (its params/agent.yaml); --agent gives another run's file.
NETWORK_PARAMS = {
    "seed": 0,
    "algo": {"name": "a2c_continuous"},
    "model": {"name": "continuous_a2c_logstd"},
    "network": {
        "name": "actor_critic",
        "separate": False,
        "space": {"continuous": {
            "mu_activation": "None", "sigma_activation": "None", "mu_init": {"name": "default"},
            "sigma_init": {"name": "const_initializer", "val": 0}, "fixed_sigma": False}},
        "mlp": {"units": [512, 128, 64], "activation": "elu", "d2rl": False, "initializer": {"name": "default"},
                "regularizer": {"name": "None"}},
        "rnn": {"name": "lstm", "units": 1024, "layers": 2, "before_mlp": True, "concat_input": True,
                "layer_norm": True},
    },
    "config": {"name": "Forge", "env_name": "rlgpu", "ppo": True, "normalize_input": True, "normalize_value": True,
               "clip_actions": 1.0, "reward_shaper": {"scale_value": 1.0}},
}


# ================================================================================ quaternions, batched (n, 4) wxyz
def bq_mul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), -1)


def bq_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(q.shape[:-1] + (3, 3))


def bq_yaw(q):
    """isaacsim get_euler_xyz yaw, in [0, 2 pi)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z) % (2.0 * math.pi)


def bq_down_yaw(yaw):
    """quat_from_euler_xyz(roll pi, pitch 0, yaw): the hand pointing down, turned yaw about the world z."""
    cr, sr = math.cos(0.5 * math.pi), math.sin(0.5 * math.pi)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.stack((cy * cr, cy * sr, sy * sr, sy * cr), -1)


def bq_angle_axis(angle, axis):
    q = np.concatenate((np.cos(0.5 * angle)[..., None], axis * np.sin(0.5 * angle)[..., None]), -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotv(R, v):
    return (R @ v[..., None])[..., 0]


# ================================================================================================== the settings
@dataclass
class RingCfg:
    """Run 16's values (forgis-planetary-gear logs/rl_games/Forge/pg_r16_*/params/env.yaml).  Where training drew a
    value per episode, the middle of its range."""

    policy_hz: float = 15.0  # sim dt 1/120 x decimation 8
    ema_factor: float = 0.0625  # ctrl.ema_factor_range (0.025, 0.1)
    pos_action_threshold: float = 0.02  # m per unit action; training x or / U(1, 1.25)
    rot_action_threshold: float = 0.097  # rad per unit action; training x or / U(1, 1.29)
    ft_clip: float = 50.0  # N, Nm, before the filter
    ft_alpha_120hz: float = 0.25  # ft_smoothing_factor per 120 Hz step
    ft_gain: float = 1.0  # actor's force gain, training U(0.3, 1.7)
    tq_gain: float = 1.0  # actor's torque gain, training U(0.3, 1.7)
    flange_to_tcp_m: float = 0.2283  # swap.tcp_offset_flange_m: the torque input is about the flange origin
    grasp_radius_m: float = 0.060  # the TCP (pinch point) from the ring's axis
    # nominal controller (env_cfg.NominalCfg)
    align_speed_mps: float = 0.005
    down_speed_mps: float = 0.005
    contact_force_n: float = 2.0
    press_force_n: float = 3.0
    press_gain_nspm: float = 1500.0
    press_speed_max_mps: float = 0.002
    settle_band_n: float = 1.5
    settle_s: float = 0.5
    spiral_pitch_m: float = 0.0015
    spiral_radius_m: float = 0.005
    spiral_speed_mps: float = 0.004
    spiral_ease_s: float = 1.0
    spiral_passes: int = 1
    yaw_values_deg: tuple = (0.0, 4.0, 8.0, 4.0, 0.0, -4.0, -8.0, -4.0)
    yaw_step_s: float = 0.75
    track_enabled: bool = True
    track_kp: float = 0.5
    track_ki: float = 1.0
    track_max_m: float = 0.004
    track_max_yaw_rad: float = 0.10
    cone_deg: float = 1.5
    cone_period_s: float = 3.0  # training U(2, 4) per episode
    press_cone_turns: int = 1
    cone_tau_s: float = 0.3
    sink_m: float = 0.010
    tcp_above_ring_bottom_m: float = 0.005
    # release: "height" (depth of the ring's bottom centre, see the module docstring), "gt" (a seated flag given to
    # control(): Isaac only), "off"
    release: str = "height"
    release_depth_m: float = 0.0155  # the seat is 16.5 mm below the planets' top
    release_dwell_s: float = 0.3


# ================================================================================================ the platform-free core
class RingCore:
    """Everything between the readings and the TCP target, for n robots (the real cell: n = 1).  World frame = the
    simulation's (z up).  Per tick: sense(); at the policy's rate observe() -> policy -> act(); control()."""

    def __init__(self, n: int = 1, cfg: RingCfg | None = None, seed: int = 0):
        self.n, self.cfg = n, cfg or RingCfg()
        c = self.cfg
        self.rng = np.random.default_rng(seed)
        col = lambda v: np.full((n, 1), float(v))  # noqa: E731
        vec = lambda v: np.full((n,), float(v))  # noqa: E731
        # per robot, so the Isaac check can give each env its episode's draw
        self.ema, self.ft_gain, self.tq_gain = col(c.ema_factor), col(c.ft_gain), col(c.tq_gain)
        self.pos_thr = np.full((n, 3), float(c.pos_action_threshold))
        self.rot_thr = vec(c.rot_action_threshold)
        self.quat_sign = vec(1.0)
        self.cone_period = vec(c.cone_period_s)
        self.nominal_on = True  # False: the target stays at the start pose (+ the actions)
        self.reset(np.zeros((n, 3)), bq_down_yaw(np.zeros(n)), np.zeros((n, 3)))

    # ------------------------------------------------------------------------------------------------ episode start
    def reset(self, tip_pos, tip_quat, centre):
        """tip_pos / tip_quat: the TCP now.  centre (n, 3): the kit's centre x, y and the planets' top z (world)."""
        c, n = self.cfg, self.n
        self.tip_pos, self.tip_quat = np.array(tip_pos, float), np.array(tip_quat, float)
        self.centre = np.array(centre, float).reshape(n, 3)
        self.f_w, self.ft_smooth = np.zeros((n, 3)), np.zeros((n, 6))
        self.actions = np.zeros((n, ACTION_DIM))
        z1 = lambda: np.zeros(n)  # noqa: E731
        self.phase = np.zeros(n, dtype=int)
        self.yaw0 = bq_yaw(self.tip_quat)
        self.pos0, self.z = self.tip_pos.copy(), self.tip_pos[:, 2].copy()
        self.z_expect = self.centre[:, 2] + c.tcp_above_ring_bottom_m  # TCP height at which the ring meets the planets' top
        self.contact_z = self.z_expect.copy()
        self.off, self.trk_i, self.trk_out = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
        self.dyaw, self.settle_t, self.t, self.s, self.sunk, self.time = z1(), z1(), z1(), z1(), z1(), z1()
        self.trk_iy, self.trk_outy, self.cone_t, self.cone_a, self.deep_t = z1(), z1(), z1(), z1(), z1()
        self.released = np.zeros(n, dtype=bool)
        self.t_phase = np.zeros((n, 5))
        axis = self.tip_pos[:, 0:2] - self._rim(self.yaw0)
        self.t_align = 1.2 * np.linalg.norm(axis - self.centre[:, 0:2], axis=-1) / c.align_speed_mps + 0.5
        self.target_pos, self.target_quat = self.tip_pos.copy(), self.tip_quat.copy()

    def depth(self):
        """(n,) how far the ring's bottom centre is below the planets' top (seated: 16.5 mm), from the measured TCP
        pose: the bottom centre is grasp_radius_m along the tool's -y and tcp_above_ring_bottom_m along its +z.  The
        TCP's own height moves +-1.6 mm with the cone's tilt (it is 60 mm off the ring's axis); this point does not."""
        c = self.cfg
        b = self.tip_pos + rotv(bq_mat(self.tip_quat), np.array([0.0, -c.grasp_radius_m, c.tcp_above_ring_bottom_m]))
        return self.centre[:, 2] - b[:, 2]

    def _rim(self, yaw):
        """(n, 2): the TCP (pinch point on the rim) relative to the ring's axis for a hand yaw."""
        return self.cfg.grasp_radius_m * np.stack((np.sin(yaw), -np.cos(yaw)), -1)

    # ------------------------------------------------------------------------------------------------------ readings
    def sense(self, tip_pos, tip_quat, f_w, tau_w, dt):
        """f_w: contact force ON the tool, world; tau_w: contact torque on the tool about the TCP, world (tared)."""
        c = self.cfg
        self.tip_pos, self.tip_quat = np.array(tip_pos, float), np.array(tip_quat, float)
        self.f_w = np.array(f_w, float)
        Rt = np.swapaxes(bq_mat(self.tip_quat), -1, -2)
        e_f, e_t = rotv(Rt, self.f_w), rotv(Rt, np.asarray(tau_w, float))  # tool axes, about the TCP
        po = np.array([0.0, 0.0, c.flange_to_tcp_m])  # the TCP in the mount (flange) frame
        raw = np.concatenate((-e_f, -(e_t + np.cross(po, e_f))), -1)  # the mount's incoming joint wrench
        raw = np.clip(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), -c.ft_clip, c.ft_clip)
        a = 1.0 - (1.0 - c.ft_alpha_120hz) ** (dt * 120.0)
        self.ft_smooth = self.ft_smooth + a * (raw - self.ft_smooth)

    def observe(self):
        """The actor's 23 inputs (n, 23) float32."""
        q = self.tip_quat.copy()
        q[:, [0, 3]] = 0.0
        q = q * self.quat_sign[:, None]
        o = np.concatenate((self.tip_pos - self.centre, q, np.zeros((self.n, 6)), self.ft_gain * self.ft_smooth[:, 0:3],
                            self.tq_gain * self.ft_smooth[:, 3:6], self.actions), -1)
        return np.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def act(self, raw):
        """The policy's raw actions (n, 4) -> the EMA-smoothed actions the target uses and the next inputs show."""
        raw = np.clip(np.asarray(raw, float).reshape(self.n, ACTION_DIM), -1.0, 1.0)
        self.actions = self.ema * raw + (1.0 - self.ema) * self.actions

    # -------------------------------------------------------------------------------------------- nominal controller
    def _nominal(self, dt, seated):
        c, W = self.cfg, np.where
        tcp, fz = self.tip_pos, self.f_w[:, 2]  # force on the tool: pressing down on the kit gives +z
        ph = self.phase.copy()
        self.time = self.time + dt
        down = ph == 0
        self.z = W(down & (self.time >= self.t_align), self.z - c.down_speed_mps * dt, self.z)
        touch = down & (fz > c.contact_force_n)
        self.contact_z = W(touch, tcp[:, 2], self.contact_z)
        self.z = W(touch, tcp[:, 2], self.z)
        ph = W(touch, 1, ph)
        press = (ph >= 1) & (ph <= 3)
        vz = np.clip((fz - c.press_force_n) / c.press_gain_nspm, -c.press_speed_max_mps, c.press_speed_max_mps)
        self.z = W(press, self.z + vz * dt, self.z)
        in_band = np.abs(fz - c.press_force_n) < c.settle_band_n
        self.settle_t = W((ph == 1) & in_band, self.settle_t + dt, 0.0)
        go = (self.settle_t >= c.settle_s) | (self.cone_t >= c.press_cone_turns * self.cone_period)
        ph = W((ph == 1) & go, 2, ph)
        sp = ph == 2
        self.t = W(sp, self.t + dt, self.t)
        self.s = W(sp, self.s + c.spiral_speed_mps * np.minimum(self.t / c.spiral_ease_s, 1.0) * dt, self.s)
        s_out = math.pi * c.spiral_radius_m ** 2 / c.spiral_pitch_m  # path length of one way out
        k = np.floor(self.s / (2.0 * s_out))
        searching = sp & (k < c.spiral_passes)
        u = self.s - 2.0 * s_out * k
        u = W(u > s_out, 2.0 * s_out - u, u)
        theta = np.sqrt(4.0 * math.pi * np.maximum(u, 0.0) / c.spiral_pitch_m)
        r = c.spiral_pitch_m * theta / (2.0 * math.pi)
        self.off = W(searching[:, None], np.stack((r * np.cos(theta), r * np.sin(theta)), -1), self.off)
        vals = np.deg2rad(np.array(c.yaw_values_deg))
        x = self.t / c.yaw_step_s
        i0 = np.floor(x).astype(int) % len(vals)
        w = 0.5 - 0.5 * np.cos(math.pi * (x - np.floor(x)))
        self.dyaw = W(searching, vals[i0] + (vals[(i0 + 1) % len(vals)] - vals[i0]) * w, self.dyaw)
        self.sunk = W(ph >= 1, np.maximum(self.contact_z, self.z_expect) - tcp[:, 2], 0.0)
        ph = W(((ph == 1) | (ph == 2)) & (self.sunk >= c.sink_m), 3, ph)
        if c.release != "off":
            held = (ph >= 1) & (ph <= 3)
            if c.release == "gt":
                rel = held & np.asarray(seated, bool)
            else:
                deep = held & (self.depth() >= c.release_depth_m)
                self.deep_t = W(deep, self.deep_t + dt, 0.0)
                rel = held & (self.deep_t >= c.release_dwell_s)
            self.released |= rel
            self.z = W(rel, tcp[:, 2], self.z)  # the arm holds where it is
            ph = W(rel, 4, ph)
        entered = ph != self.phase
        self.t_phase[entered, ph[entered]] = self.time[entered]
        self.phase = ph
        yaw = self.yaw0 + self.dyaw
        return np.concatenate((self.centre[:, 0:2] + self.off + self._rim(yaw), self.z[:, None]), -1), yaw

    def _track(self, target_pos, target_yaw, dt):
        """Ring-centre tracking: PI on the ring centre estimated from the measured TCP and yaw."""
        c, W = self.cfg, np.where
        yaw_m = bq_yaw(self.tip_quat)
        want = target_pos[:, 0:2] - self._rim(target_yaw)
        e = want - (self.tip_pos[:, 0:2] - self._rim(yaw_m))
        ey = np.remainder(target_yaw - yaw_m + math.pi, 2.0 * math.pi) - math.pi
        on = (self.phase == 1) | (self.phase == 2)
        lim, limy = c.track_max_m, c.track_max_yaw_rad
        self.trk_i = W(on[:, None], np.clip(self.trk_i + c.track_ki * dt * e, -lim, lim), self.trk_i)
        self.trk_iy = W(on, np.clip(self.trk_iy + c.track_ki * dt * ey, -limy, limy), self.trk_iy)
        self.trk_out = W(on[:, None], np.clip(c.track_kp * e + self.trk_i, -lim, lim), self.trk_out)
        self.trk_outy = W(on, np.clip(c.track_kp * ey + self.trk_iy, -limy, limy), self.trk_outy)
        used = self.phase >= 1
        xy = W(used[:, None], want + self.trk_out + self._rim(yaw_m), target_pos[:, 0:2])
        return np.concatenate((xy, target_pos[:, 2:3]), -1), target_yaw + W(used, self.trk_outy, 0.0)

    def _cone(self, target_pos, target_yaw, dt):
        """The ring tilted cone_deg towards a turning direction, about its bottom centre."""
        c = self.cfg
        on = (self.phase == 1) | (self.phase == 2)
        self.cone_t = np.where(on, self.cone_t + dt, self.cone_t)
        goal = on * math.radians(c.cone_deg)
        self.cone_a = self.cone_a + (goal - self.cone_a) * min(1.0, dt / c.cone_tau_s)
        phi = 2.0 * math.pi * self.cone_t / self.cone_period
        q = bq_angle_axis(self.cone_a, np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), -1))
        pivot = np.concatenate((target_pos[:, 0:2] - self._rim(target_yaw),
                                target_pos[:, 2:3] - c.tcp_above_ring_bottom_m), -1)
        return pivot + rotv(bq_mat(q), target_pos - pivot), q

    def control(self, dt, seated=None):
        """One control tick: the TCP target (pos (n, 3), quat (n, 4) wxyz, world) and the release flags (n,)."""
        c = self.cfg
        if self.nominal_on:
            base_pos, base_yaw = self._nominal(dt, seated)
        else:
            base_pos, base_yaw = self.pos0, self.yaw0
        pos = base_pos + self.actions[:, 0:3] * self.pos_thr
        yaw = base_yaw + self.actions[:, 3] * self.rot_thr
        q_tilt = None
        if self.nominal_on and c.track_enabled:
            pos, yaw = self._track(pos, yaw, dt)
        if self.nominal_on and c.cone_deg > 0.0:
            pos, q_tilt = self._cone(pos, yaw, dt)
        quat = bq_down_yaw(yaw)
        if q_tilt is not None:
            quat = bq_mul(q_tilt, quat)
        self.target_pos, self.target_quat = pos, quat
        return pos, quat, self.released.copy()


# ======================================================================================================= the network
class RingPolicy:
    """rl_games' PpoPlayerContinuous (as policy.RLGamesPolicy): obs (n, 23) -> deterministic actions (n, 4) in
    [-1, 1].  The LSTM state carries over between calls; reset() zeroes it (the start of an episode)."""

    def __init__(self, checkpoint, n: int = 1, device: str = "cpu", agent_yaml=None):
        import gym  # rl_games' own dependency
        import torch
        from rl_games.algos_torch.players import PpoPlayerContinuous

        self.torch, self.n, self.device = torch, n, device
        if agent_yaml:
            import yaml

            params = deepcopy(yaml.safe_load(Path(agent_yaml).expanduser().read_text())["params"])
        else:
            params = deepcopy(NETWORK_PARAMS)
        cfg = params["config"]
        cfg.update({"device_name": device, "device": device, "num_actors": n, "env_name": "robot_deploy"})
        cfg.setdefault("player", {})
        cfg["player"].update({"deterministic": True, "games_num": 1, "render": False, "use_vecenv": False})
        cfg["env_info"] = {
            "observation_space": gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32),
            "action_space": gym.spaces.Box(-np.ones(ACTION_DIM, np.float32), np.ones(ACTION_DIM, np.float32), dtype=np.float32),
            "agents": 1,
            "value_size": 1,
        }
        self.player = PpoPlayerContinuous(params)
        self.player.restore(str(Path(checkpoint).expanduser()))
        self.player.has_batch_dimension = True
        self.reset()

    def reset(self):
        self.player.batch_size = self.n
        self.player.reset()  # init_rnn: zero LSTM state

    def act(self, obs):
        torch = self.torch
        with torch.inference_mode():
            o = torch.as_tensor(np.asarray(obs, np.float32).reshape(self.n, OBS_DIM), device=self.device)
            a = self.player.get_action(o, is_deterministic=True)
            return torch.clamp(a, -1.0, 1.0).reshape(self.n, ACTION_DIM).cpu().numpy().astype(np.float64)


# ============================================================================================ the cell (real or fake)
def run_cell(args) -> int:
    from main import ARM_JOINTS, CellIO, FakeCell, UR12eKinematics, check, find_base  # noqa: F401
    from md_admittance import MDAdmittance, MDConfig
    from tare_obs import FTTare, TaskFrame, load_tool, mat_quat, qmat, rot_err

    if args.mode != "md":
        print("refused: the impedance law needs joint torques, which the UR cell does not take; --mode imp runs only "
              "with --isaac (the check against training). On the cell: --mode md.")
        return 1
    cfg = RingCfg(release=args.release, release_depth_m=1e-3 * args.release_depth_mm)
    if args.ema is not None:
        cfg.ema_factor = args.ema
    tcp_T_ctrl = load_tool(ROOT / args.fingertip, args.tool_yaw_deg)
    tcp_T_ctrl[:3, 3] -= tcp_T_ctrl[:3, :3] @ np.array([0.0, 0.0, 1e-3 * args.tcp_above_tip_mm])  # the pinch point

    if args.dry_run:
        class DryCell(FakeCell):
            def gripper_open(self):
                return "gripper open (fake)"

        q0 = np.array([-0.2846, -1.6054, 2.1231, -2.0885, -1.5708, -0.2846])  # the sim's reset joints
        tcp_off = np.eye(4)
        tcp_off[:3, 3] = (0.0, 0.0, 0.20)
        tip0 = (UR12eKinematics().flange(q0) @ tcp_off @ tcp_T_ctrl)[:3, 3]
        top = tip0[2] - args.dry_above  # the planets' top
        table = top + cfg.tcp_above_ring_bottom_m - (0.0165 if args.dry_seat else 0.0)  # where the TCP is stopped
        cell = DryCell(q0, tcp_off, tcp_T_ctrl[:3, 3], table_z=table, seed=args.seed)
    else:
        from forgis_team.config import CellConfig

        cell = CellConfig.load().connect(timeout_s=5.0)
    io = CellIO(cell, tcp_T_ctrl)
    caps = cell.capabilities()
    print(f"{caps.get('robot')}: joints {io.names}, servo {caps.get('servo_rate_hz')} Hz")

    base_yaw, flange_T_tcp = find_base(io)
    if args.base_yaw_deg is not None:
        base_yaw = math.radians(args.base_yaw_deg)
        flange_T_tcp = np.linalg.inv(UR12eKinematics(base_yaw).flange(io.read()[1])) @ io.read()[2]
    off = float(np.linalg.norm(flange_T_tcp[:3, 3]))
    print(f"base yaw {math.degrees(base_yaw):.0f} deg, flange->tcp {off * 1000:.0f} mm")
    if off > 0.4:
        print("refused: no base yaw gives a tool-sized offset (> 0.4 m): the DH model or the joint order is wrong")
        return 1
    kin = UR12eKinematics(base_yaw, flange_T_tcp @ tcp_T_ctrl)
    frame = TaskFrame(base_yaw)

    def fk_error(q, T_tcp):
        T = kin.flange(q) @ flange_T_tcp
        return float(np.linalg.norm(T[:3, 3] - T_tcp[:3, 3])), float(np.linalg.norm(rot_err(T_tcp[:3, :3], T[:3, :3])))

    # ---- tare: the ring held still in the air, nothing touching it
    ft = FTTare(args.wrench_frame, args.wrench_sign)
    if args.bias:
        ft.load(ROOT / args.bias)
        print(f"F/T bias loaded from {args.bias}")
    else:
        samples = []
        for _ in range(100):
            _, _, T_tcp, _, w = io.read()
            samples.append((w, T_tcp[:3, :3]))
            time.sleep(0.005)
        bias, noise = ft.tare(samples)
        print(f"F/T tare (tool frame): F {np.round(bias[:3], 2)} N, T {np.round(bias[3:], 3)} Nm; noise {np.round(noise, 3)}")

    s, q, T_tcp, T_tip, w = io.read()
    if args.check:
        return check(io, ft, frame, fk_error, args)

    Tw = frame.to_world(T_tip)
    tip_p, tip_q = Tw[:3, 3], mat_quat(Tw[:3, :3])
    yaw0 = float(bq_yaw(tip_q[None])[0])
    rim0 = cfg.grasp_radius_m * np.array([math.sin(yaw0), -math.cos(yaw0)])
    if args.centre:
        centre = frame.point_to_world(np.asarray(args.centre, float))
    elif args.dry_run:
        centre = np.array([*(tip_p[:2] - rim0 + np.asarray(args.dry_offset, float)), tip_p[2] - args.dry_above])
    else:
        print("refused: --centre X Y Z (the kit's centre, Z = the planets' top, cell base frame, m) is needed on the real cell")
        return 1
    # ---- the training's start region
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -Tw[2, 2]))))
    axis_off = float(np.linalg.norm(tip_p[:2] - rim0 - centre[:2]))
    height = float(tip_p[2] - centre[2])
    print(f"kit centre (world) {np.round(centre, 4)} | TCP {height * 1000:.1f} mm above the planets' top (training 25-45) | "
          f"ring axis {axis_off * 1000:.1f} mm from the centre (training <= 20, + <= 5 camera error) | hand {tilt:.2f} deg "
          f"off straight down | hand yaw {math.degrees(yaw0):.1f} deg (world)")
    bad = []
    if not 0.020 <= height <= 0.050:
        bad.append("height")
    if axis_off > 0.030:
        bad.append("ring axis off the centre (> 30 mm: if ~120 mm, the tool frame's y points the wrong way, turn "
                   "--tool-yaw-deg by 180)")
    if tilt > 3.0:
        bad.append("hand not pointing down")
    if args.kit_yaw_deg is not None:
        frame_yaw = math.degrees(math.atan2(frame.T[1, 0], frame.T[0, 0]))
        d = (math.degrees(yaw0) - (args.kit_yaw_deg + frame_yaw) + 45.0) % 90.0 - 45.0
        print(f"pinched side {d:+.1f} deg from the middle of a gap between planets (training +-4, touch-free +-15)")
        if abs(d) > 10.0:
            bad.append("pinched side not over a gap")
    if bad and not args.any_start:
        print("refused: not in the training's start region: " + "; ".join(bad) + " (--any-start to override)")
        return 1

    core = RingCore(1, cfg, seed=args.seed)
    core.nominal_on = args.policy != "hold"
    core.reset(tip_p[None], tip_q[None], centre[None])
    pol = RingPolicy(HERE / args.checkpoint, 1, args.device, args.agent) if args.policy == "rl" else None
    md = MDAdmittance(MDConfig(mode=args.md_mode), 1)
    md.reset(tip_p[None], tip_q[None])
    box_lo, box_hi = tip_p - args.box, tip_p + args.box
    box_lo[2] = centre[2] + cfg.tcp_above_ring_bottom_m - 0.0165 - args.box_below_seat  # the seated TCP height
    box_hi[2] = tip_p[2] + 0.02
    print(f"targets kept within +-{args.box * 100:.0f} cm of the start, >= {args.box_below_seat * 1000:.0f} mm below the "
          f"seated height; md mode {args.md_mode}; policy: {args.policy}; release: {cfg.release}"
          + (f" ({cfg.release_depth_m * 1000:.1f} mm for {cfg.release_dwell_s} s)" if cfg.release == "height" else ""))
    if not args.dry_run and not args.yes and input("someone at the e-stop? type go: ").strip().lower() != "go":
        print("nothing moved")
        return 0

    dt = 1.0 / args.rate_hz
    q_cmd = q.copy()
    raw = np.zeros(ACTION_DIM)
    log = {k: [] for k in ("t", "tip", "yaw_m", "target", "yaw_t", "cmd", "dev", "force", "torque", "obs_ft", "action",
                           "ema_action", "phase", "sunk", "depth", "q_cmd", "q", "fk_err", "ik_err", "call_ms", "policy_ms")}
    reason, pol_ms, released = "time up", 0.0, False
    print(cell.servo_start())
    t0 = time.perf_counter()
    t_prev, next_pol, k = t0, 0.0, 0
    try:
        while True:
            now = time.perf_counter()
            t = now - t0
            if t >= args.seconds:
                break
            tick_dt = max(now - t_prev, 1e-4) if k > 0 else dt
            t_prev = now
            s, q, T_tcp, T_tip, w = io.read()
            if s.get("mode") not in (None, "ready"):
                reason = f"robot mode {s.get('mode')}"
                break
            fk_e = fk_error(q, T_tcp)
            if fk_e[0] > args.fk_tol_m or fk_e[1] > math.radians(args.fk_tol_deg):
                reason = f"FK vs tcp_pose {fk_e[0] * 1000:.1f} mm / {math.degrees(fk_e[1]):.2f} deg: the model is off"
                break
            Tw = frame.to_world(T_tip)
            tip_p, tip_q = Tw[:3, 3], mat_quat(Tw[:3, :3])
            f, tau = ft.contact(w, T_tcp, T_tip, frame)
            if np.linalg.norm(f) > args.max_force:
                reason = f"force {np.linalg.norm(f):.1f} N > {args.max_force:g} N"
                break
            core.sense(tip_p[None], tip_q[None], f[None], tau[None], tick_dt)
            if t >= next_pol:  # the policy's step (15 Hz)
                next_pol += 1.0 / cfg.policy_hz
                if pol is not None:
                    c0 = time.perf_counter()
                    raw = pol.act(core.observe())[0]
                    pol_ms = (time.perf_counter() - c0) * 1000
                core.act(raw[None])
            tp, tq, rel = core.control(tick_dt)
            target_p, target_q = np.clip(tp[0], box_lo, box_hi), tq[0]
            if rel[0]:
                released, reason = True, "released"
                break
            cp, cq = md.step(target_p[None], target_q[None], f[None], tau[None], tip_pos=tip_p[None], dt=dt,
                             tip_quat=tip_q[None])
            cmd_p, cmd_q = np.asarray(cp)[0], np.asarray(cq)[0]
            Tc = np.eye(4)
            Tc[:3, :3], Tc[:3, 3] = qmat(cmd_q), cmd_p
            Tc = frame.to_cell(Tc)
            q_new, ik_e = kin.ik(Tc[:3, 3], mat_quat(Tc[:3, :3]), q_cmd, iters=3)
            gap = float(np.abs(q_new - q).max())
            if gap > args.max_joint_gap:
                reason = f"joint target {gap:.3f} rad from the arm (> {args.max_joint_gap:g})"
                break
            q_cmd = q_new
            cell.servo([dt], [io.to_cell(q_cmd)])
            for key, val in (("t", t), ("tip", tip_p), ("yaw_m", bq_yaw(tip_q[None])[0]), ("target", target_p),
                             ("yaw_t", bq_yaw(target_q[None])[0]), ("cmd", cmd_p), ("dev", cmd_p - target_p),
                             ("force", f), ("torque", tau), ("obs_ft", core.ft_smooth[0]), ("action", raw),
                             ("ema_action", core.actions[0]), ("phase", core.phase[0]), ("sunk", core.sunk[0]),
                             ("depth", core.depth()[0]), ("q_cmd", q_cmd), ("q", q), ("fk_err", fk_e),
                             ("ik_err", ik_e), ("call_ms", (time.perf_counter() - now) * 1000), ("policy_ms", pol_ms)):
                log[key].append(np.array(val, float))
            k += 1
            sleep = t0 + k * dt - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt:
        reason = "Ctrl-C"
    except Exception as e:  # a refused servo, a lost connection: stop, then report
        reason = f"error: {e!r}"
    finally:
        try:
            print("servo_stop:", cell.servo_stop())
        except Exception as e:  # noqa: BLE001
            print(f"servo_stop failed ({e!r}): stop()")
            cell.stop()
    if released:  # the arm holds where it is (as the env's nominal controller), then the jaws open
        try:
            print("release:", cell.gripper_open())
        except Exception as e:  # noqa: BLE001
            print(f"gripper_open failed: {e!r}")
    return report(log, reason, centre, cfg, args)


def report(log, reason, centre, cfg, args) -> int:
    n = len(log["t"])
    print(f"ended: {reason} after {n} ticks")
    if n == 0:
        return 1
    L = {k: np.array(v) for k, v in log.items()}
    dts = np.diff(L["t"]) * 1000
    pm = L["policy_ms"][L["policy_ms"] > 0]
    print(f"tick {np.median(dts):.1f} ms median, {np.percentile(dts, 99):.1f} ms p99; policy {np.median(pm) if len(pm) else 0:.1f} ms median")
    print(f"md deviation max {np.linalg.norm(L['dev'], axis=1).max() * 1000:.1f} mm; |F| max {np.linalg.norm(L['force'], axis=1).max():.1f} N; "
          f"FK vs tcp_pose max {L['fk_err'][:, 0].max() * 1000:.2f} mm; IK miss max {L['ik_err'][:, 0].max() * 1000:.3f} mm")
    ph = L["phase"].astype(int)
    times = {PHASES[p]: float(L["t"][ph == p][0]) for p in range(5) if (ph == p).any()}
    print("phases entered at (s): " + ", ".join(f"{k} {v:.1f}" for k, v in times.items()) + f" | final: {PHASES[ph[-1]]}")
    print(f"ring bottom centre below the planets' top: end {L['depth'][-1] * 1000:.1f} mm, max "
          f"{L['depth'].max() * 1000:.1f} mm (seated = 16.5 mm, release at {cfg.release_depth_m * 1000:.1f} mm)")
    out = ROOT / "data" / "deploy"
    out.mkdir(parents=True, exist_ok=True)
    stem = "ring_" + time.strftime("%Y%m%d_%H%M%S") + ("_dry" if args.dry_run else "")
    np.savez(out / f"{stem}.npz", reason=reason, centre=centre, **L)
    print(f"log: {out / (stem + '.npz')}")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(6, 1, figsize=(10, 15), sharex=True)
        for i, lab in enumerate("xyz"):
            ax[0].plot(L["t"], (L["target"][:, i] - centre[i]) * 1000, "--", lw=0.8, label=f"target {lab}")
            ax[0].plot(L["t"], (L["tip"][:, i] - centre[i]) * 1000, lw=1.2, label=f"TCP {lab}")
        ax[0].set_ylabel("- kit centre (mm, world)")
        ax[0].legend(ncol=3, fontsize=7)
        ax[1].plot(L["t"], L["dev"] * 1000, lw=1)
        ax[1].set_ylabel("md deviation (mm)")
        ax[2].plot(L["t"], L["force"], lw=1)
        ax[2].axhline(cfg.press_force_n, color="k", lw=0.5, ls="--")
        ax[2].set_ylabel("contact force on tool (N, world)")
        ax[3].plot(L["t"], np.degrees(np.unwrap(L["yaw_t"])), "--", lw=0.8, label="target")
        ax[3].plot(L["t"], np.degrees(np.unwrap(L["yaw_m"])), lw=1.2, label="measured")
        ax[3].set_ylabel("yaw (deg, world)")
        ax[3].legend(fontsize=7)
        ax[4].plot(L["t"], L["ema_action"], lw=1)
        ax[4].set_ylabel("EMA actions dx dy dz dyaw")
        ax[5].plot(L["t"], L["depth"] * 1000, lw=1.2, label="ring bottom centre below the planets' top (mm)")
        ax[5].plot(L["t"], ph * 4.0, lw=0.8, label="phase x 4 (0 down, 1 press, 2 spiral, 3 insert)")
        ax[5].axhline(cfg.release_depth_m * 1000, color="k", lw=0.5, ls="--")
        ax[5].set_xlabel("t (s)")
        ax[5].legend(fontsize=7)
        fig.suptitle(f"planetary ring {stem} ({args.policy}): {reason}")
        fig.tight_layout()
        fig.savefig(out / f"{stem}_plot.png", dpi=110)
        print(f"plot: {out / (stem + '_plot.png')}")
    except ImportError:
        pass
    return 0 if reason in ("time up", "released") else 1


# ================================================================================================ the Isaac Lab check
def run_isaac(args, launcher_args) -> int:
    """The training env as the robot.  --drive env: the env's own nominal controller and observations (the training
    setup; the policy is loaded by RingPolicy).  --drive core: RingCore's observations and targets; the env only runs
    the controller under the target (--mode imp: the impedance law; md: its md admittance + IK; md with --own-md:
    this file's md admittance + DH IK, joint targets to the env's joint servo, as on the cell).  --shadow (with
    --drive env): observation noise off, RingCore given each env's per-episode draws, and its observations and
    targets compared with the env's at every step."""
    import threading
    import traceback

    from isaaclab.app import AppLauncher

    app = AppLauncher(launcher_args).app
    code = 0
    try:
        import gymnasium as gym
        import torch

        sys.path.insert(0, str(Path(args.pg_repo).expanduser()))
        import planetary_gear  # noqa: F401  (registers the tasks)
        from planetary_gear.env_cfg import PlanetaryRingURCfg, PlanetaryRingURImpCfg

        P = lambda *a: print("[ring]", *a, flush=True)  # noqa: E731
        imp = args.mode == "imp"
        cfg = (PlanetaryRingURImpCfg if imp else PlanetaryRingURCfg)()
        cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
        cfg.episode_length_s = args.seconds + 10.0  # no time-out reset inside the run
        cfg.solver_iterations = args.iters
        cfg.succ_term.enabled = False  # every env runs once to the end
        if args.shadow:
            cfg.obs_rand.fingertip_pos, cfg.obs_rand.fingertip_rot_deg, cfg.obs_rand.ft_force = 0.0, 0.0, 0.0
            cfg.obs_torque_noise_nm = 0.0
        env = gym.make("Forgis-PlanetaryRing-URImp-Direct-v0" if imp else "Forgis-PlanetaryRing-UR-Direct-v0", cfg=cfg)
        e = env.unwrapped
        n, dev = e.num_envs, e.device
        N = lambda x: x.detach().cpu().numpy().astype(np.float64)  # noqa: E731
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
        core_drives = args.drive == "core"
        rc = RingCfg(release=args.release if core_drives else "gt", release_depth_m=1e-3 * args.release_depth_mm)
        core = RingCore(n, rc, seed=args.seed)
        thr = e.cfg.nominal.release_gt_seat_m / e.cfg_task.fixed_asset_cfg.height
        seated_gt = lambda: N(e._get_curr_successes(success_threshold=thr)) > 0.5  # noqa: E731
        diff = {"target pos mm": 0.0, "target quat": 0.0}
        live = {"on": False}

        # the readings, at every state update of the env (once per physics step)
        civ = e._compute_intermediate_values

        def compute(dt):
            civ(dt)
            if live["on"]:
                core.sense(N(e.fingertip_midpoint_pos), N(e.fingertip_midpoint_quat), N(e._tool_force_w()),
                           N(e._tool_torque_w()), dt)

        e._compute_intermediate_values = compute

        def cap(pos):  # the env's 15 N cap on the impedance command (l-bracket hard_cap_b_n), not part of the cell's path
            if e.imp_on and e.cfg.swap.imp_force_cap_n > 0.0:
                lim = e.cfg.swap.imp_force_cap_n / e.imp_k[:, 0:3]
                tcp = e.fingertip_midpoint_pos
                pos = tcp + torch.maximum(torch.minimum(pos - tcp, lim), -lim)
            return pos

        if core_drives:
            def apply_action():
                if e.last_update_timestamp < e._robot._data._sim_timestamp:
                    e._compute_intermediate_values(dt=e.physics_dt)
                e.delta_pos = e.actions[:, 0:3] * e.pos_threshold
                e.delta_yaw = e.actions[:, 5] * e.rot_threshold[:, 2]
                tp, tq, rel = core.control(e.physics_dt, seated_gt() if rc.release == "gt" else None)
                e.nom_released[:] = torch.as_tensor(rel, device=dev)  # the jaws open, the rigid grasp link goes
                e.nom_phase[:] = torch.as_tensor(core.phase, device=dev)
                e.lb_in_policy_ctrl = True
                e.generate_ctrl_signals(ctrl_target_fingertip_midpoint_pos=cap(T(tp)),
                                        ctrl_target_fingertip_midpoint_quat=T(tq), ctrl_target_gripper_dof_pos=0.0)
                e.lb_in_policy_ctrl = False

            e._apply_action = apply_action
        elif args.shadow:
            gcs, seen = e.generate_ctrl_signals, {}

            def generate(**kw):
                if e.lb_in_policy_ctrl:
                    seen.update(kw)
                return gcs(**kw)

            e.generate_ctrl_signals = generate
            env_apply = e._apply_action

            def apply_action():
                env_apply()
                if not live["on"]:
                    return
                tp, tq, _ = core.control(e.physics_dt, seated_gt())
                dq = N(seen["ctrl_target_fingertip_midpoint_quat"])
                diff["target pos mm"] = max(diff["target pos mm"], 1e3 * float(np.abs(N(cap(T(tp))) - N(seen["ctrl_target_fingertip_midpoint_pos"])).max()))
                diff["target quat"] = max(diff["target quat"], float(np.minimum(np.abs(tq - dq).max(-1), np.abs(tq + dq).max(-1)).max()))

            e._apply_action = apply_action

        own = None
        if args.own_md:
            if imp:
                raise SystemExit("--own-md is the md path (--mode md)")
            from main import UR12eKinematics
            from md_admittance import CellLatency, MDAdmittance, MDConfig
            from tare_obs import mat_quat, qmat

            own = {"md": None, "fk_mm": 0.0, "ik_mm": 0.0}

            def md_tick(first, target_pos, target_quat, tick):
                tip, tipq = N(e.fingertip_midpoint_pos), N(e.fingertip_midpoint_quat)
                f, tau = N(e._tool_force_w()), N(e._tool_torque_w())
                qj = N(e.joint_pos[:, e.arm_ids])
                if own["md"] is None:
                    # world = the DH base turned 180 deg about z; flange -> TCP found as main.find_base does on the cell
                    k0 = UR12eKinematics(base_yaw=math.pi)
                    Ts = []
                    for i in range(n):
                        Tm = np.eye(4)
                        Tm[:3, :3], Tm[:3, 3] = qmat(tipq[i]), tip[i]
                        Ts.append(np.linalg.inv(k0.flange(qj[i])) @ Tm)
                    own["kin"] = UR12eKinematics(math.pi, Ts[0])
                    P(f"own md: DH flange -> sim TCP {np.round(Ts[0][:3, 3] * 1e3, 2)} mm, spread over {n} envs "
                      f"{1e3 * float(np.std([t[:3, 3] for t in Ts], axis=0).max()):.3f} mm")
                    own["md"] = MDAdmittance(MDConfig(mode=e.cfg.swap.md_mode), n)
                    own["md"].reset(tip, tipq)
                    own["lat"] = CellLatency(n, tick, e.cfg.swap.md_delay_s, e.cfg.swap.md_lag_s)
                    own["lat"].reset(tip, tipq)
                    own["q"] = N(e.q_cmd)
                kin = own["kin"]
                own["fk_mm"] = max(own["fk_mm"], 1e3 * max(float(np.linalg.norm(kin.fk(qj[i])[:3, 3] - tip[i])) for i in range(n)))
                cp, cq = own["md"].step(N(target_pos), N(target_quat), f, tau, tip_pos=tip, dt=tick, tip_quat=tipq)
                cp, cq = own["lat"].step(cp, cq)
                for i in range(n):
                    own["q"][i], err = kin.ik(cp[i], cq[i], own["q"][i], iters=3)
                    own["ik_mm"] = max(own["ik_mm"], 1e3 * err[0])
                e.q_cmd = T(own["q"])
                e.adm_x, e.adm_quat = T(cp), T(cq)
                e.adm_v = torch.zeros_like(e.adm_x)
                e.adm_spring = T(f)
                e.applied_wrench = torch.cat((T(f), T(tau)), dim=-1)

            e._md_tick = md_tick

        obs, _ = env.reset()
        centre = N(e.fixed_pos_obs_frame + e.init_fixed_pos_obs_noise)  # what the camera gives on the cell
        if args.shadow:  # each env's draws for this episode
            core.ema, core.pos_thr, core.rot_thr = N(e.ema_factor), N(e.pos_threshold), N(e.rot_threshold[:, 2])
            core.cone_period, core.quat_sign = N(e.nom_cone_period), N(e.flip_quats)
            core.ft_gain, core.tq_gain = N(e.lb_ft_gain), N(e.pg_tq_gain)
        core.reset(N(e.fingertip_midpoint_pos), N(e.fingertip_midpoint_quat), centre)
        live["on"] = True
        pol = None
        if args.policy == "rl":
            pol = RingPolicy(Path(args.checkpoint) if os.path.isabs(args.checkpoint) else HERE / args.checkpoint, n,
                             args.device or str(dev), args.agent)
        steps = int(args.seconds / e.step_dt)
        P(f"mode {args.mode}{' (own md + DH IK)' if own else ''} | drive {args.drive}{' + shadow' if args.shadow else ''} | policy {args.policy} "
          f"{args.checkpoint if pol else ''} | release {rc.release}"
          + (f" ({rc.release_depth_m * 1e3:.1f} mm, {rc.release_dwell_s} s)" if rc.release == "height" else "")
          + f" | envs {n} | {args.seconds:.0f} s = {steps} policy steps | solver iterations {args.iters or 'assets own'} | seed {args.seed}")
        P(f"core values: EMA {'env draws' if args.shadow else rc.ema_factor} | residual range {'env draws' if args.shadow else (rc.pos_action_threshold, rc.rot_action_threshold)} "
          f"| F/T gains {'env draws' if args.shadow else (rc.ft_gain, rc.tq_gain)} | env draws: EMA {float(e.ema_factor.min()):.3f}-{float(e.ema_factor.max()):.3f}, "
          f"F/T gain {float(e.lb_ft_gain.min()):.2f}-{float(e.lb_ft_gain.max()):.2f}, centre error mm max {1e3 * float(e.init_fixed_pos_obs_noise[:, 0:2].norm(dim=-1).max()):.1f}")
        blocks = {"pos": slice(0, 3), "quat": slice(3, 7), "linvel": slice(7, 10), "angvel": slice(10, 13),
                  "force": slice(13, 16), "torque": slice(16, 19), "prev actions": slice(19, 23)}
        odiff, odiff0 = {k: 0.0 for k in blocks}, {k: 0.0 for k in blocks}
        seat_t = np.full(n, np.nan)
        depth_at_seat = np.full(n, np.nan)
        rel_t = np.full(n, np.nan)
        rel_unseated = np.zeros(n, bool)
        f_peak, depth_max = np.zeros(n), np.full(n, -1.0)
        raw = np.zeros((n, ACTION_DIM))
        t_wall = time.time()
        P("step / steps | t s | envs in phase: down press spiral insert released | seated now | seated at some time | "
          "released | released unseated | kit moved mm mean | wall s per step")
        for k in range(steps):
            o_env, o_core = N(obs["policy"]), core.observe()
            if args.shadow:
                for name, sl in blocks.items():
                    d_ = float(np.abs(o_env[:, sl] - o_core[:, sl]).max())
                    if k == 0:  # the env's first observation after a reset is stale (pre-tare force, last quaternion sign)
                        odiff0[name] = d_
                    else:
                        odiff[name] = max(odiff[name], d_)
            if pol is not None:
                raw = pol.act(o_core if core_drives else o_env)
            core.act(raw)
            obs, rew, term, trunc, info = env.step(T(raw))
            t = (k + 1) * e.step_dt
            ok = N(e._get_curr_successes(success_threshold=e.cfg_task.success_threshold)) > 0.5
            depth = core.depth()
            new = ok & np.isnan(seat_t)
            seat_t[new], depth_at_seat[new] = t, depth[new]
            rel = N(e.nom_released) > 0.5
            newr = rel & np.isnan(rel_t)
            rel_t[newr] = t
            f_peak = np.maximum(f_peak, np.linalg.norm(core.f_w, axis=-1))
            depth_max = np.where(np.isnan(seat_t), np.maximum(depth_max, depth), depth_max)
            rel_unseated = rel & np.isnan(seat_t)
            if k % 30 == 29 or k == steps - 1:
                ph = N(e.nom_phase).astype(int)
                cnt = [int((ph == i).sum()) for i in range(5)]
                P(f"step {k + 1}/{steps} | {t:5.1f} | {cnt[0]:3d} {cnt[1]:3d} {cnt[2]:3d} {cnt[3]:3d} {cnt[4]:3d} | {int(ok.sum())}/{n} | "
                  f"{int((~np.isnan(seat_t)).sum())}/{n} | {int(rel.sum())} | {int(rel_unseated.sum())} | {1e3 * float(e.kit_move.mean()):.2f} | "
                  f"{(time.time() - t_wall) / (k + 1):.2f}")
        first = ~np.isnan(seat_t)
        ok = N(e._get_curr_successes(success_threshold=e.cfg_task.success_threshold)) > 0.5
        rel = ~np.isnan(rel_t)
        P(f"RESULT mode {args.mode}{' own-md' if own else ''} | drive {args.drive} | policy {args.policy} | release {rc.release} || envs {n} | "
          f"seated at some time {int(first.sum())} ({100 * first.mean():.1f} %) | seated at the end {int(ok.sum())} ({100 * ok.mean():.1f} %) | "
          f"released {int(rel.sum())} | released unseated {int(rel_unseated.sum())} | seated but not released {int((ok & ~rel).sum())} | "
          f"time to seated s mean {np.nanmean(seat_t) if first.any() else float('nan'):.1f} | kit moved mm mean {1e3 * float(e.kit_move.mean()):.2f} "
          f"max {1e3 * float(e.kit_move.max()):.2f} | peak |F| N mean {f_peak.mean():.1f} max {f_peak.max():.1f}")
        if first.any():
            d = 1e3 * depth_at_seat[first]
            P(f"ring bottom centre below the planets' top when first seated (mm): min {d.min():.2f} | 1 % {np.percentile(d, 1):.2f} | "
              f"median {np.median(d):.2f} | 99 % {np.percentile(d, 99):.2f} | max {d.max():.2f}   (the release rule's input)")
        dn = 1e3 * depth_max[~first]
        if len(dn):
            P(f"the same, largest value reached by each of the {len(dn)} envs never seated (mm): " + " ".join(f"{v:.1f}" for v in np.sort(dn)[::-1][:20]))
        if args.shadow:
            P("SHADOW largest |core - env| per input block, steps 1..end: " + " | ".join(f"{k} {v:.2e}" for k, v in odiff.items()))
            P("SHADOW the same at step 0 (the env's first observation after a reset still holds the pre-tare force and "
              "the last episode's quaternion sign): " + " | ".join(f"{k} {v:.2e}" for k, v in odiff0.items()))
            P(f"SHADOW largest |core - env| target: pos {diff['target pos mm']:.4f} mm | quat {diff['target quat']:.2e}")
        if own:
            P(f"own md: DH FK vs the sim's TCP max {own['fk_mm']:.3f} mm | IK miss max {own['ik_mm']:.3f} mm")
        P("done")
    except Exception:
        traceback.print_exc()
        print("[ring] FAILED", flush=True)
        code = 1
    threading.Timer(20.0, lambda: os._exit(code)).start()  # app.close() can hang
    app.close()
    os._exit(code)


# ============================================================================================================== CLI
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=("md", "imp"), default="md", help="controller under the target; imp only with --isaac")
    p.add_argument("--policy", choices=("rl", "nominal", "hold"), default="rl",
                   help="rl: nominal controller + policy; nominal: the nominal controller alone; hold: stay in place")
    p.add_argument("--checkpoint", default="checkpoints/ring_r16.pth", help="relative to deploy/, or absolute")
    p.add_argument("--agent", default=None, help="another run's params/agent.yaml (default: run 16's network, built in)")
    p.add_argument("--device", default=None, help="cpu or cuda:0 (default: cpu on the cell, the sim's device in Isaac)")
    p.add_argument("--release", choices=("height", "off", "gt"), default="height", help="gt: Isaac only (ground truth)")
    p.add_argument("--release-depth-mm", type=float, default=15.5, help="height release: the ring's bottom centre below the planets' top")
    p.add_argument("--seconds", type=float, default=30.0, help="the training episode is 30 s")
    p.add_argument("--seed", type=int, default=0)
    # the cell
    p.add_argument("--dry-run", action="store_true", help="a simulated cell (FakeCell): nothing is sent anywhere")
    p.add_argument("--check", action="store_true", help="read only: FK vs tcp_pose, the tared wrench, for --seconds")
    p.add_argument("--yes", action="store_true", help="no 'go' prompt (only with someone at the e-stop)")
    p.add_argument("--centre", type=float, nargs=3, default=None, help="kit centre x y, planets' top z, cell base (m)")
    p.add_argument("--kit-yaw-deg", type=float, default=None, help="the carrier's yaw in the cell base frame: checks the pinched side is over a gap")
    p.add_argument("--ema", type=float, default=None, help="action EMA (default 0.0625; training draws 0.025-0.1)")
    p.add_argument("--md-mode", default="track", help="md_admittance mode (training: track)")
    p.add_argument("--rate-hz", type=float, default=100.0, help="control tick (the md admittance's 100 Hz)")
    p.add_argument("--fingertip", default="calibration/tool/fingertip.json")
    p.add_argument("--tcp-above-tip-mm", type=float, default=5.0, help="the TCP (pinch point) above the fingertips' ends")
    p.add_argument("--tool-yaw-deg", type=float, default=-90.0, help="controlled frame = tcp_pose frame turned this about z")
    p.add_argument("--base-yaw-deg", type=float, default=None, help="the cell base vs DH base, 0 or 180 (default: found)")
    p.add_argument("--wrench-frame", choices=("base", "tool"), default="base", help="the frame of state()['wrench']")
    p.add_argument("--wrench-sign", type=float, default=1.0, help="+1: the wrench is the force ON the tool")
    p.add_argument("--bias", default=None, help="a saved tare (tare_obs.py --tare) instead of taring at the start")
    p.add_argument("--max-force", type=float, default=40.0, help="stop above this contact force (N)")
    p.add_argument("--box", type=float, default=0.06, help="targets within this of the start in x / y (m)")
    p.add_argument("--box-below-seat", type=float, default=0.005, help="targets at most this below the seated TCP height (m)")
    p.add_argument("--max-joint-gap", type=float, default=0.08, help="stop if a joint target is this far (rad; cell refuses 0.1)")
    p.add_argument("--fk-tol-m", type=float, default=0.005)
    p.add_argument("--fk-tol-deg", type=float, default=2.0)
    p.add_argument("--any-start", action="store_true", help="skip the start-region check")
    p.add_argument("--dry-above", type=float, default=0.035, help="--dry-run: the planets' top this far under the TCP (m)")
    p.add_argument("--dry-offset", type=float, nargs=2, default=(0.010, 0.005), help="--dry-run: the ring's axis from the centre, x y (m)")
    p.add_argument("--dry-seat", action="store_true", help="--dry-run: nothing under the ring until its seat (tests the release)")
    # the Isaac Lab check
    p.add_argument("--isaac", action="store_true", help="run on the training env (needs the Isaac Lab python)")
    p.add_argument("--drive", choices=("core", "env"), default="core")
    p.add_argument("--shadow", action="store_true", help="with --drive env: compare RingCore with the env at every step")
    p.add_argument("--own-md", action="store_true", help="--isaac --mode md: this file's md admittance + DH IK (slow: few envs)")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--iters", type=int, default=64, help="solver position iterations (run 16 trained with 64)")
    p.add_argument("--pg-repo", default=str(ROOT.parent / "forgis-planetary-gear"))
    args, rest = p.parse_known_args(argv)
    if args.isaac:
        from isaaclab.app import AppLauncher

        lp = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(lp)
        return run_isaac(args, lp.parse_args(rest))
    if rest:
        p.error(f"unknown arguments {rest}")
    if args.release == "gt":
        p.error("--release gt needs the simulator's ground truth (--isaac)")
    args.device = args.device or "cpu"
    return run_cell(args)


if __name__ == "__main__":
    sys.exit(main())
