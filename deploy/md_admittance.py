"""
md_admittance.py  -  standalone mass-damper admittance controller (x, y, z + yaw), v1.2.0
=========================================================================================================

SAVE THIS WHOLE TEXT AS  md_admittance.py   (needs numpy; torch optional)
    python md_admittance.py           runs the self-tests
    python md_admittance.py demo      random x, y, z, yaw targets on a simulated table (add --torch, --envs 256 ...)
    from md_admittance import MDAdmittance, MDConfig, CellLatency

Built and tuned on the UR12e cell (EPFL x Forgis x NVIDIA hackathon, 12 Dec 2026), as the "md" mode of
adm_controller.py, for the Forge gear-mesh policy. It contains no robot, no IK and no simulator: it works on top of
whatever controller turns a pose (or a velocity) into joint motion.


1. WHAT IT DOES
---------------
Each control tick it takes
    target pose   where the policy / random actions / a planner wants the tool      (N, 3) + (N, 4) wxyz
    wrench        the force and torque ON the tool, at the controlled point         (N, 3) + (N, 3)
    measured pose the tool's measured position                                       (N, 3)
and returns the pose to command (N, 3) + (N, 4) wxyz, which you give to your IK / OSC / joint controller.
Also available: the commanded linear velocity (cmd_vel) and yaw rate (cmd_yaw_rate) for velocity-level controllers.

Behaviour:
  * free space: follows the target (critically damped, speed-capped);
  * a push on the tool (hand, contact) moves it along the push at ~F / D - a mass-damper with NO spring, so a
    steady push keeps it moving for as long as it lasts; released, it stops;
  * pressing into something: the target tracking that pushes against the measured force fades out as that force
    nears force_cap_n (15 N) per axis, so a target 3 cm inside a table presses at ~15 N, not 100s of N;
  * the damping adapts per axis to the stiffness felt (hand ~1e3-1e4 N/m, table ~4e4): fast and light in free
    space, stiff and stable in contact - no table heights or positions are learned;
  * yaw (rotation about base z) the same, from the torque about z; roll and pitch follow the target (tool kept
    pointing down, as in the gear-mesh task).
Batched over N environments; numpy arrays or torch tensors (CPU / GPU) in, the same kind out. 1024 envs: ~0.8 ms
per step on a laptop CPU in torch.


2. QUICK START
--------------
    from md_admittance import MDAdmittance, MDConfig

    adm = MDAdmittance(MDConfig(), num_envs=N)        # "track" mode: policy targets + admittance on top
    adm.reset(tip_pos, tip_quat)                       # at start; adm.reset(pos, quat, env_ids=ids) per episode
    every control step (dt = the control period, e.g. physics dt x decimation):
        cmd_pos, cmd_quat = adm.step(target_pos, target_quat, force, torque, tip_pos, dt)
        joint_targets = your_ik(cmd_pos, cmd_quat)     # or your OSC / differential IK / anything

    hand guiding (no policy):  MDAdmittance(MDConfig(mode="hold"), N), target = the start pose, kept constant.
    other robot / simulator:   MDConfig.for_robot(delay_s=..., lag_s=..., surface_stiffness_npm=..., noise_n=...,
                                                  max_touch_force_n=15)


3. CONVENTIONS  (get these right first - a wrong sign makes positive feedback)
-------------------------------------------------------------------------------
  * Frame: everything in the robot BASE frame (positions, forces, torques, quaternions).
  * Quaternions: wxyz (Isaac Lab order). The real cell's tcp_pose is [x, y, z, qx, qy, qz, qw]: reorder.
  * Force sign: the force acting ON the tool. Push the tool by hand toward +x -> force x > 0. If your simulator
    gives the force the tool applies on the world (reaction), set MDConfig(force_sign=-1). Check: a +x push must
    make the tool move +x.
  * Controlled point: the fingertip / TCP you command. The torque must be about that point.
  * Yaw: extrinsic xyz Euler yaw (about base z), as isaaclab get_euler_xyz.
  * dt: seconds between step() calls (the control period), not the physics step.
  * The real UR12e cell reports the wrench in BASE orientation (checked by freedrive calibration and confirmed by
    UR's own URScript example: get_tcp_force() = flange wrench in base orientation): force map x, y, z, no flips.


4. THE CONTROL LAW
------------------
Per env, per tick (dt), with f = force_sign * force - bias:

  4.1 drift      if |f| < 0.3 deadband and |v_cmd| < 1 mm/s:  bias += dt / bias_tau_s * f   (|bias| <= 3 N)
                 (FallFlow/AdmittanceControl_UR12E "ExternalForceComp")
  4.2 deadband   smooth, on |f| (UniversalRobots/URScript_Examples adm_smooth_dead_single_dim_scale):
                   |f| <= d          : F = 0
                   d < |f| <= d + s  : F = f * 0.5 (|f| - d)^2 / (s |f|)
                   |f| > d + s       : F = f * (|f| - d - s/2) / |f|          d = 2.8 N, s = 2 N
  4.3 stiffness  per axis, from the tool's own motion over k_lag_ticks (4 ticks ~ 47 ms):
                   dx = x(t) - x(t - 4 ticks), df = f(t) - f(t - 4 ticks)
                   Sfx <- (1-a) Sfx + a (-df dx),  Sxx <- (1-a) Sxx + a dx^2,   a = dt / k_tau_s (0.25 s)
                   k = max(Sfx / Sxx, 0), updated only while sqrt(Sxx) > k_excite_m (0.15 mm), else held
                 (a hand moving with the tool: df ~ 0 -> k ~ 0; a wall or a stiff grip: big -df per dx)
  4.4 impact     on the axis carrying the LARGEST force (friction, mu < 1, never is), if the force changed against
                 the commanded motion by more than impact_df_n (3.6 N) within impact_window_s (40 ms) while moving
                 > 1 mm/s: the command snaps to the measured tool (drops what is still in the latency pipeline),
                 velocity 0, k >= contact_damping / k_gain
  4.5 damping    D_target = clip(k_gain * k, damping, damping_max) = clip(0.21 k, 400, 20000) N s/m
                 D rises at once, decays toward D_target with time constant decay_s (0.6 s)
                 (fzi cartesian_force_controller: less gain in stiff contact; adaptive_admittance_controller: ramps)
  4.6 admittance M dv_f/dt + D v_f = F, implicit:  v_f = (v_f + dt F / M) / (1 + dt D / M),  |v_f| <= 0.1 m/s
                 K = 0: no spring. M = 8 kg (M / D = 20 ms in free space)
  4.7 tracking   critically damped toward the target (kp 565, zeta 1, as the Forge task), |a| <= 0.5 m/s^2,
                 |v_t| <= track_speed_mps (5 mm/s)
                   "track": per axis, v_t against the force is scaled by clip(1 - |f| / force_cap_n, 0, 1)
                   "hold" : v_t = 0 while a push is felt; the target is offset by where the push left the tool
  4.8 command    x_cmd += (v_f + v_t) dt        (open loop: integrates the command, not the measured pose -
                 aitor-ibarguren adaptive_admittance_controller "open_loop": no sensor latency fed back)
                 optional box clip (workspace)
  4.9 yaw        tau_z through a smooth deadband (0.2 Nm + 0.15 Nm), w_f = tau / rot_damping (2 Nm s/rad),
                 |w| <= 0.785 rad/s; tracking toward the target yaw (sqrt(28)/2 per s, <= 0.5 rad/s), guarded by
                 torque_cap_nm (2 Nm) in "track"; cmd_quat = Rz(yaw_cmd - yaw_target) * target_quat (the
                 target's roll / pitch, the admittance's yaw)
  4.10 yaw, adaptive (v1.1.0, when step() gets tip_quat, the measured orientation):
                 drift: tau bias follows the reading while |tau_z| < 0.3 x rot deadband and |w_cmd| < 0.01 rad/s
                   (|bias| <= 0.3 Nm)
                 stiffness: dpsi, dtau over k_lag_ticks, k_rot = max(<-dtau dpsi> / <dpsi^2>, 0) averaged over
                   k_tau_s, updated only while rms dpsi > rot_k_excite_rad (0.003 rad), else held
                 impact: |w_cmd| > 0.01 rad/s, tau_z changed against the turn by > 0.4 Nm within 40 ms AND now opposes
                   the turn (a release is not an impact): yaw command snaps to the measured yaw, w = 0,
                   k_rot >= rot_contact_damping / k_gain (180: a 500 Nm/rad tooth x 0.18 s / 0.5, as contact_damping)
                 damping: D_rot = clip(k_gain x k_rot, 2, 200) Nm s/rad, up at once, down over decay_s
                 tracking (v1.2.0, "track"): the yaw tracking speed cap is rot_track_speed x rot_damping / D_rot,
                   so the pull into a stiff contact slows as D_rot rises (free space: unchanged)
                 admittance: I dw_f/dt + D_rot w_f = tau, implicit, I = 0.04 kg m^2 (I / D = 20 ms free)
                 Without tip_quat: D_rot stays rot_damping (2), the inertia and drift terms still apply.


5. WHY THESE NUMBERS  (identified on the real UR12e cell from logs, identify.py)
---------------------------------------------------------------------------------
  Robot response to a pose command (through the cell's ZeroMQ servo API, ~85 Hz loop):
      pure delay 0.104 s  +  first-order lag 0.075 s   (~0.18 s total)
  Force sensor noise 0.4-0.55 N per axis (p99 tick-to-tick 1.26 N)        -> deadband 2.8 N, impact_df 3.6 N
  Stiffest surface (the table) 4.36e4 N/m
  Stability: v = F / D through a robot with delay Td and lag tau against a stiffness k pushing back:
      loop L(s) = k / (D s) * e^(-s Td) / (tau s + 1)
      45 deg phase margin: crossover w with  w Td + atan(w tau) = 45 deg  ->  w = 4.5 rad/s for the cell
      D >= k / (w sqrt(1 + (w tau)^2)) = 0.21 k        (damping_per_stiffness(0.104, 0.075) = 0.213)
      the oscillation limit (0 deg margin) is ~0.09 k: with D = 400 a firm grip (~5500 N/m) rings at ~1.5 Hz -
      exactly what the real logs showed (+-50 N at 1.7 Hz) with a fixed damping, hence the adaptive damping.
  Contact damping 15600 N s/m = table k x 0.18 s / 0.5.
  Impact (meeting a surface at speed v): the robot keeps going before any controller can react:
      peak ~ k v t_eff,  t_eff = 0.075 s measured on the cell (5 mm/s onto the table -> 16.4 N)
          approach 2 mm/s ~ 7 N | 4.5 mm/s ~ 15 N | 5 mm/s 16 N (measured) | 1 cm/s ~ 33 N | 2 cm/s ~ 65 N
      -> track_speed_mps 5 mm/s by default: the fastest an unknown surface can be met without ~>15 N peaks.
      To go faster: know roughly where the surface is (the policy does), a softer contact (peak scales with k),
      or lower latency.
  Real robot results (same law, adm_controller.py --adm-mode md + its push / slide sequences):
      slide -z x: touchdown 5 mm/s peak 16.4 N, then 5 cm along x and back at 5 mm/s holding Fz 10.0 +- 0.4-0.8 N,
                  friction 5-8 N (mu ~0.7), 300 s run without a stop.
  Simulation with the cell's latency (demo below): random x/y/z/yaw targets 3 cm into a table at 5 mm/s:
      mean 14.6 N on the table (cap 15), peak 32 N, no runaway; free space: damping stays 400.


6. PARAMETERS  (MDConfig; defaults = the UR12e cell)
-----------------------------------------------------
  mode              "track"   "track": targets + admittance summed (policies); "hold": hand guiding
  mass              8.0       kg
  damping           400       N s/m in free space (10 N above the deadband -> 2.5 cm/s)
  deadband_n        2.8       N (~5x the sensor noise)          smooth_n 2.0 N ramp above it
  speed_max_mps     0.10      the admittance's own speed limit
  k_gain            0.21      D >= k_gain x stiffness (s)       damping_max 20000
  k_tau_s 0.25, k_lag_ticks 4, k_excite_m 1.5e-4, decay_s 0.6
  contact_damping   15600     N s/m after an impact
  impact_df_n       3.6       N within impact_window_s 0.04 s, impact_min_speed_mps 0.001
  bias_tau_s 4.0, bias_max_n 3.0
  release_s         0.3       "hold": a push counts as over this long after the force drops
  kp 565, zeta 1.0, acc_max_mps2 0.5          target tracking
  track_speed_mps   0.005     tracking speed cap (see impacts above)
  force_cap_n       15.0      "track": tracking against a force stops at this force, per axis
  rot_damping 2.0 Nm s/rad, rot_deadband_nm 0.2, rot_smooth_nm 0.15, rot_speed_max 0.785, rot_kp 28,
  rot_track_speed 0.5 rad/s, torque_cap_nm 2.0
  rot_inertia 0.04 kg m^2, rot_damping_max 200, rot_k_excite_rad 0.003, rot_contact_damping 180,
  rot_impact_dtau_nm 0.4, rot_impact_min_speed 0.01 rad/s, rot_still_rps 0.01, rot_bias_max_nm 0.3   (v1.1.0)
  rot_track_scale True: "track" yaw tracking speed x rot_damping / D_rot                              (v1.2.0)
  box               None      ((x,y,z) low, (x,y,z) high) clip of the command
  force_sign        1.0       -1 if your wrench is the reaction (force by the tool)
  MDConfig.for_robot(delay_s, lag_s, surface_stiffness_npm, noise_n, max_touch_force_n, **overrides)
      recomputes k_gain, contact_damping, impact_df_n, deadband_n (and track_speed_mps) for another robot.
      A simulator with NO latency (1 control tick): damping_per_stiffness(0.008, 0) ~ 0.01 -> the defaults are
      very conservative there; use CellLatency (below) to train with the real robot's latency instead.


7. USING IT IN RL SIMULATION (Isaac Lab Forge gear mesh, any other)
-------------------------------------------------------------------
  Where: between the action map and the IK.
      action (N, 7) -> your action map (EMA, bounds around the fixed frame, yaw mapping) -> target pose
      -> adm.step(target, wrench, measured tip) -> [CellLatency] -> your IK / differential IK / OSC -> joints
  Wrench: from the wrist F/T joint (Isaac Lab: articulation.root_physx_view.get_link_incoming_joint_force() of the
      wrist link, or a ContactSensor on the fingertip / held gear), expressed in the base frame, moved to the
      fingertip (torque = tau_sensor + r x f), gravity of the tool removed (or zeroed at reset; the drift term also
      absorbs a slow offset). Check the sign (section 3).
  dt: env.step_dt (physics dt x decimation). Call reset(..., env_ids) in _reset_idx.
  torch: pass tensors on the sim device; step() runs under torch.no_grad(). State lives on the same device.
  Sim-to-real: wrap the output in CellLatency(N, dt, delay_s=0.104, lag_s=0.075) so the policy trains against the
      latency it will meet. Randomise per episode for robustness: delay 0.08-0.13 s, lag 0.05-0.10 s, force noise
      0.3-0.6 N (add to the wrench), surface stiffness 2e4-7e4 N/m, force_cap_n 10-20 N.
  Observations: consider giving the policy the commanded pose (or cmd - measured) and the force: what the
      admittance did is then visible to it.
  Velocity controllers: use adm.cmd_vel (N, 3) and adm.cmd_yaw_rate (N,) instead of the pose.
  Hand guiding / teleop in sim: MDConfig(mode="hold") with the target held at the start pose.


8. API
------
  MDAdmittance(cfg=MDConfig(), num_envs=1)
      .reset(tip_pos, tip_quat, env_ids=None)
      .step(target_pos, target_quat, force, torque, tip_pos=None, dt=1/85, tip_quat=None) -> (cmd_pos, cmd_quat)
      .cmd_vel (N, 3)  .cmd_yaw_rate (N,)  .pushing (N,) bool
      .info() -> {"damping": (N,3), "stiffness": (N,3), "bias": (N,3), "impacts": (N,3) counts,
                  "rot_damping": (N,), "rot_stiffness": (N,), "tau_bias": (N,), "rot_impacts": (N,) counts}
  CellLatency(num_envs, dt, delay_s=0.104, lag_s=0.075): .reset(pos, quat, env_ids=None), .step(pos, quat)
  damping_per_stiffness(delay_s, lag_s, margin_deg=45) -> D / k
  impact_peak_n(stiffness_npm, speed_mps, impact_time_s=0.075) -> N


9. SOURCES OF THE IDEAS
-----------------------
  github.com/UniversalRobots/URScript_Examples (admittance-control): M-D law with K = 0, smooth deadband, base
      orientation of get_tcp_force(); runs at 500 Hz inside the controller (here: 0.18 s latency -> much more D).
  github.com/FallFlow/AdmittanceControl_UR12E: velocity admittance on a UR12e, sensor drift compensation.
  github.com/fzi-forschungszentrum-informatik/cartesian_controllers: force controller, lower gain in stiff contact.
  github.com/aitor-ibarguren/adaptive_admittance_controller: open-loop integration, ramped parameter changes.
  github.com/jadenvc/force_control: safety procedure (one axis first, damping up if it shakes).
  ros2_controllers admittance_controller: M, D, K per axis (K = 0 here).


10. LIMITS
----------
  * Latency sets the physics: no setting avoids ~k v 0.075 s at an unknown surface. Slow down or know the surface.
  * The stiffness estimate needs motion (>= 0.15 mm per 47 ms); it is held when still.
  * The deadband means a push below ~2.8 N does nothing, and a press held by the admittance alone settles
    ~2.5-3.5 N short of the applied force (the "track" mode's force cap does not have this).
  * Roll / pitch are not compliant (by design for the gear mesh: tool kept down).
  * Yaw meeting a tooth at the full yaw tracking speed (0.5 rad/s) still peaks at ~k v 0.075 s on the first touch
    (built-in sim, k 500 Nm/rad: 27 Nm); after it, "track" settles (torque std <= 0.015 Nm, k 50-500). A lower
    rot_track_speed lowers that first peak.
  * Single-point contact model: one wrench at the controlled point.
"""

from __future__ import annotations

import argparse
import math
import sys

from dataclasses import dataclass, field

import numpy as np

try:  # torch is optional
    import torch
except ImportError:  # pragma: no cover
    torch = None

__version__ = "1.2.0"
__all__ = ["MDAdmittance", "MDConfig", "CellLatency", "damping_per_stiffness", "impact_peak_n"]


def damping_per_stiffness(delay_s: float, lag_s: float, margin_deg: float = 45.0) -> float:
    """D / k (s) that gives `margin_deg` of phase margin to the loop  force -> v = F / D -> robot (pure delay delay_s,
    then a first-order lag lag_s) -> stiffness k pushing back. The UR12e cell (0.104 s + 0.075 s): 0.21."""
    target = math.radians(90.0 - margin_deg)  # the integrator takes 90 deg, the robot the rest at crossover
    lo, hi = 1e-4, 1e4
    for _ in range(200):  # the crossover w: w delay + atan(w lag) = target
        w = math.sqrt(lo * hi)
        lo, hi = (w, hi) if w * delay_s + math.atan(w * lag_s) < target else (lo, w)
    w = math.sqrt(lo * hi)
    return 1.0 / (w * math.sqrt(1.0 + (w * lag_s) ** 2))


IMPACT_TIME_S = 0.075  # the UR12e cell, measured: 5 mm/s onto the table (4.36e4 N/m) peaked at 16.4 N


def impact_peak_n(stiffness_npm: float, speed_mps: float, impact_time_s: float = IMPACT_TIME_S) -> float:
    """The force peak when meeting a surface of this stiffness at this speed: the robot keeps going for part of its
    latency before any controller can react; impact_time_s is that part (the cell: 0.075 s of its 0.18 s)."""
    return stiffness_npm * speed_mps * impact_time_s


@dataclass
class MDConfig:
    mode: str = "track"  # "track": targets + admittance (policies / random actions); "hold": hand guiding
    # translation
    mass: float = 8.0  # kg (M / D = 20 ms: smooths the start of a push)
    damping: float = 400.0  # N s/m while free: 10 N above the deadband -> 2.5 cm/s
    deadband_n: float = 2.8  # robot_tuning.json follow_deadband_n (~5x the sensor noise)
    smooth_n: float = 2.0
    speed_max_mps: float = 0.10  # the admittance's own speed limit
    k_gain: float = 0.21  # D >= k_gain x stiffness (s): 45 deg margin at 0.18 s latency
    k_tau_s: float = 0.25
    k_lag_ticks: int = 4
    k_excite_m: float = 1.5e-4
    damping_max: float = 20000.0
    decay_s: float = 0.6
    contact_damping: float = 15600.0  # robot_tuning.json: the table (4.4e4 N/m) x 0.18 s / 0.5
    impact_df_n: float = 3.6  # robot_tuning.json obst_df_n (3 x the p99 tick-to-tick noise)
    impact_window_s: float = 0.04
    impact_min_speed_mps: float = 0.001
    bias_tau_s: float = 4.0
    bias_max_n: float = 3.0
    release_s: float = 0.3  # "hold": the push counts as over this long after the force drops
    # target tracking (critically damped toward the target, as the Forge task's gains)
    kp: float = 565.0
    zeta: float = 1.0
    acc_max_mps2: float = 0.5
    track_speed_mps: float = 0.005  # a surface met at v peaks at ~ k v 0.18 s (the table: 5 mm/s -> ~40 N)
    force_cap_n: float = 15.0  # "track": the tracking pushing against a force stops at this force, per axis
    # yaw (about base z)
    rot_damping: float = 2.0  # Nm s/rad: 1 Nm above the deadband -> 0.5 rad/s
    rot_deadband_nm: float = 0.2
    rot_smooth_nm: float = 0.15
    rot_speed_max: float = 0.785  # rad/s
    rot_kp: float = 28.0
    rot_track_speed: float = 0.5  # rad/s toward the target yaw
    torque_cap_nm: float = 2.0  # "track": the yaw tracking against a torque stops at this torque
    # yaw, adaptive (v1.1.0; needs tip_quat in step(), else the yaw damping stays rot_damping)
    rot_inertia: float = 0.04  # kg m^2: I dw/dt + D_rot w = tau (I / D = 20 ms in free space)
    rot_damping_max: float = 200.0  # Nm s/rad: D_rot = clip(k_gain x k_rot, rot_damping, rot_damping_max)
    rot_k_excite_rad: float = 0.003  # the rotational stiffness is updated only while the rms turn per window > this
    rot_contact_damping: float = 180.0  # Nm s/rad after a yaw impact: a 500 Nm/rad tooth x 0.18 s / 0.5 (as contact_damping)
    rot_impact_dtau_nm: float = 0.4  # yaw impact: tau_z changed against the commanded turn by this within impact_window_s
    rot_impact_min_speed: float = 0.01  # rad/s
    rot_still_rps: float = 0.01  # rad/s: below this the yaw counts as still (torque drift bias)
    rot_bias_max_nm: float = 0.3
    rot_track_scale: bool = True  # v1.2.0, "track": yaw tracking speed x rot_damping / D_rot (free: unchanged)
    # optional box for the command (base frame), e.g. a workspace: ((x, y, z) low, (x, y, z) high)
    box: tuple | None = None
    force_sign: float = 1.0  # set -1 if your simulator reports the force the tool applies (not the one ON it)

    @classmethod
    def for_robot(cls, delay_s: float = 0.104, lag_s: float = 0.075, surface_stiffness_npm: float = 4.36e4,
                  noise_n: float = 0.5, max_touch_force_n: float | None = None, **kw) -> "MDConfig":
        """The gains for another robot / simulator from its latency, its stiffest surface and its force noise
        (the defaults are the UR12e cell's, measured by identify.py): k_gain, contact_damping, impact_df_n,
        deadband_n, and track_speed_mps so that meeting that surface peaks at max_touch_force_n (if given)."""
        g = damping_per_stiffness(delay_s, lag_s)
        out = dict(k_gain=g, contact_damping=surface_stiffness_npm * (delay_s + lag_s) / 0.5,
                   impact_df_n=max(2.0, 3.0 * 2.4 * noise_n),
                   deadband_n=max(1.0, 5.5 * noise_n))
        if max_touch_force_n is not None:
            out["track_speed_mps"] = max_touch_force_n / (surface_stiffness_npm * IMPACT_TIME_S * (delay_s + lag_s)
                                                           / 0.179)
        out.update(kw)
        return cls(**out)


class _Ops:
    """The few array functions used, for numpy or torch alike."""

    def __init__(self, like):
        self.t = torch is not None and isinstance(like, torch.Tensor)
        if self.t:
            self.dev, self.dt = like.device, like.dtype if like.is_floating_point() else torch.float32

    def arr(self, x):
        if self.t:
            return torch.as_tensor(x, device=self.dev, dtype=self.dt)
        return np.asarray(x, dtype=float)

    def zeros(self, *shape):
        return torch.zeros(*shape, device=self.dev, dtype=self.dt) if self.t else np.zeros(shape)

    def full(self, shape, v):
        return torch.full(shape, float(v), device=self.dev, dtype=self.dt) if self.t else np.full(shape, float(v))

    def norm(self, x):  # over the last axis, kept
        return torch.linalg.norm(x, dim=-1, keepdim=True) if self.t else np.linalg.norm(x, axis=-1, keepdims=True)

    def clip(self, x, lo, hi):
        if self.t:
            return torch.clamp(x, min=self.arr(lo), max=self.arr(hi))
        return np.clip(x, lo, hi)

    def where(self, c, a, b):
        if self.t:
            return torch.where(c, self.arr(a), self.arr(b))
        return np.where(c, a, b)

    def maximum(self, a, b):
        return torch.maximum(self.arr(a), self.arr(b)) if self.t else np.maximum(a, b)

    def abs(self, x):
        return x.abs() if self.t else np.abs(x)

    def sign(self, x):
        return torch.sign(x) if self.t else np.sign(x)

    def atan2(self, y, x):
        return torch.atan2(y, x) if self.t else np.arctan2(y, x)

    def sin(self, x):
        return torch.sin(x) if self.t else np.sin(x)

    def cos(self, x):
        return torch.cos(x) if self.t else np.cos(x)

    def stack(self, xs, axis=-1):
        return torch.stack(xs, dim=axis) if self.t else np.stack(xs, axis=axis)

    def copy(self, x):
        return x.clone() if self.t else np.array(x, copy=True)

    def wrap(self, a):  # to (-pi, pi]
        return self.atan2(self.sin(a), self.cos(a))


def _yaw(q, o):
    """Yaw (extrinsic xyz Euler, about base z) of wxyz quaternions (..., 4)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return o.atan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z)


def _rotz_mul(a, q, o):
    """Rz(a) * q: q turned by a about base z (wxyz)."""
    c, s = o.cos(0.5 * a), o.sin(0.5 * a)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return o.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])


def _smooth_deadband(v, dead, smooth, o):
    """URScript_Examples adm_smooth_dead_single_dim_scale on the norm of v (..., n): the scaled v."""
    n = o.norm(v)
    nn = o.maximum(n, 1e-9)
    ramp = 0.5 * (n - dead) ** 2 / max(smooth, 1e-9) / nn
    full = (n - dead - 0.5 * smooth) / nn
    sc = o.where(n <= dead, 0.0, o.where(n > dead + smooth, full, ramp))
    return v * sc, n


class MDAdmittance:
    def __init__(self, cfg: MDConfig | None = None, num_envs: int = 1):
        self.c = cfg or MDConfig()
        self.n = num_envs
        self.o = None

    # ---------------------------------------------------------------------------------------------------------- state
    def reset(self, tip_pos, tip_quat, env_ids=None):
        """Start (or restart env_ids of) the controller at the measured pose: (N, 3), (N, 4) wxyz."""
        if self.o is None or env_ids is None:
            o = self.o = _Ops(tip_pos)
            N = tip_pos.shape[0]
            z3 = lambda: o.zeros(N, 3)  # noqa: E731
            self.ref, self.vf, self.vt = o.copy(o.arr(tip_pos)), z3(), z3()
            self.bias, self.Sfx, self.Sxx, self.k = z3(), z3(), z3(), z3()
            self.D = o.full((N, 3), self.c.damping)
            self.yaw = _yaw(o.arr(tip_quat), o)
            self.wf, self.wt = o.zeros(N), o.zeros(N)
            self.hold = o.zeros(N)
            self.off, self.yaw_off = z3(), o.zeros(N)  # "hold": where pushes left the tool, relative to the target
            self.hist_x, self.hist_f, self.win_f = [], [], []
            self.impacts = o.zeros(N, 3)  # count per env and axis (for logs)
            # yaw, adaptive: stiffness felt, its sums, damping in use, torque bias, impacts; histories
            self.k_rot, self.Str, self.Spp = o.zeros(N), o.zeros(N), o.zeros(N)
            self.Dr = o.full((N,), self.c.rot_damping)
            self.tau_bias, self.rot_impacts = o.zeros(N), o.zeros(N)
            self.hist_psi, self.hist_tau, self.win_tau = [], [], []
            return
        o, i = self.o, env_ids
        self.ref[i] = o.arr(tip_pos)[i] if tip_pos.shape[0] == self.ref.shape[0] else o.arr(tip_pos)
        for a in (self.vf, self.vt, self.Sfx, self.Sxx, self.k, self.impacts):
            a[i] = 0.0
        self.D[i] = self.c.damping
        q = o.arr(tip_quat)
        self.yaw[i] = _yaw(q[i] if q.shape[0] == self.yaw.shape[0] else q, o)
        self.wf[i], self.wt[i], self.hold[i] = 0.0, 0.0, 0.0
        self.off[i], self.yaw_off[i] = 0.0, 0.0
        self.k_rot[i], self.Str[i], self.Spp[i], self.rot_impacts[i] = 0.0, 0.0, 0.0, 0.0
        self.Dr[i] = self.c.rot_damping
        self.hist_x, self.hist_f, self.win_f = [], [], []  # (the stiffness estimate waits k_lag_ticks again)
        self.hist_psi, self.hist_tau, self.win_tau = [], [], []

    @property
    def cmd_vel(self):
        """(N, 3) the commanded linear velocity (m/s, base frame) of the last step: for velocity-level controllers
        (operational space, resolved-rate, speedl). Integrate it yourself or use step()'s pose."""
        return self.vf + self.vt

    @property
    def cmd_yaw_rate(self):
        """(N,) the commanded yaw rate about base z (rad/s) of the last step."""
        return self.wf + self.wt

    @property
    def pushing(self):
        """(N,) bool: a push / twist is being felt ("hold" mode: re-anchor the target to the tool when it ends)."""
        return self.hold > 0.0

    # ----------------------------------------------------------------------------------------------------------- step
    def step(self, target_pos, target_quat, force, torque, tip_pos=None, dt=1.0 / 85.0, tip_quat=None):
        """One tick. Returns (cmd_pos (N, 3), cmd_quat (N, 4) wxyz) to give your IK.

        target_pos (N, 3), target_quat (N, 4) wxyz: where the policy wants the tool (base frame);
        force, torque (N, 3): the wrench ON the tool at the controlled point, base frame (N, Nm);
        tip_pos (N, 3): the measured tool position (needed for the stiffness estimate and impacts; None skips both);
        dt: seconds since the last step (the control period, not the physics step);
        tip_quat (N, 4) wxyz: the measured tool orientation (base frame), for the adaptive yaw damping and yaw
        impacts; None keeps the yaw damping at rot_damping."""
        if torch is not None and isinstance(force, torch.Tensor):
            with torch.no_grad():
                return self._step(target_pos, target_quat, force, torque, tip_pos, dt, tip_quat)
        return self._step(target_pos, target_quat, force, torque, tip_pos, dt, tip_quat)

    def _step(self, target_pos, target_quat, force, torque, tip_pos, dt, tip_quat=None):
        c, o = self.c, self.o
        tp, tq = o.arr(target_pos), o.arr(target_quat)
        f = c.force_sign * o.arr(force) - self.bias
        tau_z = c.force_sign * o.arr(torque)[..., 2]
        # drift: nothing pushes, the command is still -> the bias follows the reading slowly
        still = (o.norm(f) < 0.3 * c.deadband_n) & (o.norm(self.vf + self.vt) < 1e-3)
        self.bias = o.clip(self.bias + o.where(still, dt / c.bias_tau_s * f, 0.0), -c.bias_max_n, c.bias_max_n)
        F, fn = _smooth_deadband(f, c.deadband_n, c.smooth_n, o)
        self.hold = o.where(fn[..., 0] > c.deadband_n, c.release_s, o.maximum(self.hold - dt, 0.0))
        # stiffness of what pushes back, per axis (only while the tool moves enough to tell)
        if tip_pos is not None:
            x = o.arr(tip_pos)
            self.hist_x.append(o.copy(x))
            self.hist_f.append(o.copy(f))
            if len(self.hist_x) > c.k_lag_ticks + 1:
                self.hist_x.pop(0), self.hist_f.pop(0)
            if len(self.hist_x) == c.k_lag_ticks + 1:
                dx, df = x - self.hist_x[0], f - self.hist_f[0]
                a = min(1.0, dt / c.k_tau_s)
                self.Sfx = (1 - a) * self.Sfx + a * (-df * dx)
                self.Sxx = (1 - a) * self.Sxx + a * dx * dx
                k_new = o.maximum(self.Sfx / o.maximum(self.Sxx, 1e-12), 0.0)
                self.k = o.where(self.Sxx > c.k_excite_m ** 2, k_new, self.k)
            # impact: the force jumps against the commanded motion
            self.win_f.append(o.copy(f))
            nwin = max(2, int(round(c.impact_window_s / dt)) + 1)
            while len(self.win_f) > nwin:
                self.win_f.pop(0)
            v = self.vf + self.vt
            hit = (v.abs() if o.t else np.abs(v)) > c.impact_min_speed_mps
            hit = hit & ((f - self.win_f[0]) * o.sign(v) < -c.impact_df_n)
            fa = f.abs() if o.t else np.abs(f)  # only the axis with the largest force: friction across a contact
            fmax = fa.max(dim=-1, keepdim=True).values if o.t else fa.max(axis=-1, keepdims=True)
            hit = hit & (fa >= fmax)               # (mu < 1) never is, a slide reversing is not an impact
            self.ref = o.where(hit, x, self.ref)
            self.vf, self.vt = o.where(hit, 0.0, self.vf), o.where(hit, 0.0, self.vt)
            self.k = o.where(hit, o.maximum(self.k, c.contact_damping / c.k_gain), self.k)
            self.impacts = self.impacts + hit
        # damping per axis: up at once, down ramped
        Dt = o.clip(c.k_gain * self.k, c.damping, c.damping_max)
        self.D = o.where(Dt > self.D, Dt, self.D + (Dt - self.D) * min(1.0, dt / c.decay_s))
        # M dv/dt + D v = F (implicit)
        self.vf = o.clip((self.vf + dt * F / c.mass) / (1.0 + dt * self.D / c.mass), -c.speed_max_mps, c.speed_max_mps)
        # tracking toward the target (critically damped, speed / acceleration capped); "hold": toward the target
        # plus where the pushes left the tool (no spring back, later target changes still followed)
        push = self.hold[..., None] > 0.0
        if c.mode == "hold":
            self.off = o.where(push, self.ref - tp, self.off)
            tp = tp + self.off
        w = math.sqrt(c.kp)
        acc = o.clip(c.kp * (tp - self.ref) - 2.0 * c.zeta * w * self.vt, -c.acc_max_mps2, c.acc_max_mps2)
        vt = o.clip(self.vt + acc * dt, -c.track_speed_mps, c.track_speed_mps)
        if c.mode == "hold":  # the push alone moves it; otherwise only the tracking
            self.vt = o.where(push, 0.0, vt)
            self.vf = o.where(push, self.vf, 0.0)
        else:  # tracking against a force fades out as that force nears force_cap_n
            guard = o.clip(1.0 - (f.abs() if o.t else np.abs(f)) / c.force_cap_n, 0.0, 1.0)
            self.vt = o.where(vt * f < 0.0, vt * guard, vt)
        self.ref = self.ref + (self.vf + self.vt) * dt
        if c.box is not None:
            lo, hi = o.arr(c.box[0]), o.arr(c.box[1])
            out = (self.ref < lo) | (self.ref > hi)
            self.ref = o.clip(self.ref, lo, hi)
            self.vf, self.vt = o.where(out, 0.0, self.vf), o.where(out, 0.0, self.vt)
        # yaw: the same, about base z
        # drift: no torque, the yaw still -> the torque bias follows the reading slowly
        tau_z = tau_z - self.tau_bias
        w_cmd = self.wf + self.wt
        still_r = (o.abs(tau_z) < 0.3 * c.rot_deadband_nm) & (o.abs(w_cmd) < c.rot_still_rps)
        self.tau_bias = o.clip(self.tau_bias + o.where(still_r, dt / c.bias_tau_s * tau_z, 0.0),
                               -c.rot_bias_max_nm, c.rot_bias_max_nm)
        if tip_quat is not None:
            # rotational stiffness of what pushes back, from the measured yaw (only while it turns enough to tell)
            psi = _yaw(o.arr(tip_quat), o)
            self.hist_psi.append(o.copy(psi))
            self.hist_tau.append(o.copy(tau_z))
            if len(self.hist_psi) > c.k_lag_ticks + 1:
                self.hist_psi.pop(0), self.hist_tau.pop(0)
            if len(self.hist_psi) == c.k_lag_ticks + 1:
                dpsi, dtau = o.wrap(psi - self.hist_psi[0]), tau_z - self.hist_tau[0]
                a = min(1.0, dt / c.k_tau_s)
                self.Str = (1 - a) * self.Str + a * (-dtau * dpsi)
                self.Spp = (1 - a) * self.Spp + a * dpsi * dpsi
                k_new = o.maximum(self.Str / o.maximum(self.Spp, 1e-12), 0.0)
                self.k_rot = o.where(self.Spp > c.rot_k_excite_rad ** 2, k_new, self.k_rot)
            # yaw impact: the torque jumps against the commanded turn -> the command snaps to the measured yaw
            self.win_tau.append(o.copy(tau_z))
            nwin = max(2, int(round(c.impact_window_s / dt)) + 1)
            while len(self.win_tau) > nwin:
                self.win_tau.pop(0)
            hit_r = (o.abs(w_cmd) > c.rot_impact_min_speed) & ((tau_z - self.win_tau[0]) * o.sign(w_cmd)
                                                              < -c.rot_impact_dtau_nm)
            hit_r = hit_r & (tau_z * o.sign(w_cmd) < 0.0)  # the torque now opposes the turn (a release does not)
            self.yaw = o.where(hit_r, psi, self.yaw)
            self.wf, self.wt = o.where(hit_r, 0.0, self.wf), o.where(hit_r, 0.0, self.wt)
            self.k_rot = o.where(hit_r, o.maximum(self.k_rot, c.rot_contact_damping / c.k_gain), self.k_rot)
            self.rot_impacts = self.rot_impacts + hit_r
            # yaw damping: up at once, down ramped
            Dt_r = o.clip(c.k_gain * self.k_rot, c.rot_damping, c.rot_damping_max)
            self.Dr = o.where(Dt_r > self.Dr, Dt_r, self.Dr + (Dt_r - self.Dr) * min(1.0, dt / c.decay_s))
        tdrive, tn = _smooth_deadband(tau_z[..., None], c.rot_deadband_nm, c.rot_smooth_nm, o)
        twist = tn[..., 0] > c.rot_deadband_nm
        # I dw/dt + D_rot w = tau (implicit)
        self.wf = o.clip((self.wf + dt * tdrive[..., 0] / c.rot_inertia) / (1.0 + dt * self.Dr / c.rot_inertia),
                         -c.rot_speed_max, c.rot_speed_max)
        yaw_t = _yaw(tq, o)
        if c.mode == "hold":
            self.yaw_off = o.where(twist, o.wrap(self.yaw - yaw_t), self.yaw_off)
        e = o.wrap(yaw_t + self.yaw_off - self.yaw)
        vmax_r = c.rot_track_speed
        if c.rot_track_scale and c.mode != "hold":  # v1.2.0: the pull into a stiff contact slows as D_rot rises
            vmax_r = c.rot_track_speed * c.rot_damping / self.Dr
        wt = o.clip(math.sqrt(c.rot_kp) / 2.0 * e, -vmax_r, vmax_r)
        if c.mode == "hold":
            wt = o.where(twist, 0.0, wt)
            self.wf = o.where(twist, self.wf, 0.0)
        else:
            gr = o.clip(1.0 - (tau_z.abs() if o.t else np.abs(tau_z)) / c.torque_cap_nm, 0.0, 1.0)
            wt = o.where(wt * tau_z < 0.0, wt * gr, wt)
        self.wt = wt
        self.yaw = o.wrap(self.yaw + (self.wf + self.wt) * dt)
        cmd_q = _rotz_mul(o.wrap(self.yaw - yaw_t), tq, o)  # the target's roll / pitch, the admittance's yaw
        return o.copy(self.ref), cmd_q

    def info(self):
        """Per env: the damping in use (N, 3), the stiffness felt (N, 3), the force bias tracked (N, 3)."""
        return {"damping": self.D, "stiffness": self.k, "bias": self.bias, "impacts": self.impacts,
                "rot_damping": self.Dr, "rot_stiffness": self.k_rot, "tau_bias": self.tau_bias,
                "rot_impacts": self.rot_impacts}


class CellLatency:
    """Makes a simulated robot answer like the real cell: a command reaches the tool after a pure delay, then a
    first-order lag (the UR12e cell: 0.104 s + 0.075 s; measured by identify.py). Put it between the admittance and
    your IK target in simulation so the policy trains with the latency it will meet on the robot:

        lat = CellLatency(num_envs, dt=control_dt)          # once
        lat.reset(tip_pos, tip_quat, env_ids)                # at episode start
        pos, quat = lat.step(cmd_pos, cmd_quat)              # every control step -> your IK

    numpy or torch; the quaternion goes through the same delay and a normalised lerp for the lag."""

    def __init__(self, num_envs: int, dt: float, delay_s: float = 0.104, lag_s: float = 0.075):
        self.n_delay = max(0, int(round(delay_s / dt)))
        self.a = min(1.0, dt / max(lag_s, 1e-9))
        self.o = None

    def reset(self, pos, quat, env_ids=None):
        if self.o is None or env_ids is None:
            self.o = _Ops(pos)
            p, q = self.o.arr(pos), self.o.arr(quat)
            self.buf = [(self.o.copy(p), self.o.copy(q)) for _ in range(self.n_delay)]
            self.p, self.q = self.o.copy(p), self.o.copy(q)
            return
        p, q = self.o.arr(pos), self.o.arr(quat)
        pi = p[env_ids] if p.shape[0] == self.p.shape[0] else p
        qi = q[env_ids] if q.shape[0] == self.q.shape[0] else q
        for bp, bq in self.buf:
            bp[env_ids], bq[env_ids] = pi, qi
        self.p[env_ids], self.q[env_ids] = pi, qi

    def step(self, pos, quat):
        o = self.o
        self.buf.append((o.copy(o.arr(pos)), o.copy(o.arr(quat))))
        up, uq = self.buf.pop(0)
        self.p = self.p + (up - self.p) * self.a
        dot = (self.q * uq).sum(-1, keepdim=True) if o.t else (self.q * uq).sum(-1, keepdims=True)
        uq = o.where(dot < 0.0, -uq, uq)  # the short way round
        q = self.q + (uq - self.q) * self.a
        self.q = q / o.norm(q)
        return o.copy(self.p), o.copy(self.q)


# =========================================================================================================== demo
# A stand-in robot with the UR12e cell's latency / noise / table, and random x, y, z, yaw targets (as a policy's).
# In your simulation: RandomTargets -> your action map, Plant -> your IK + simulator step.

def quat_down_yaw(yaw):
    """wxyz of the tool pointing down (180 deg about x), then turned by yaw about base z. yaw: (N,)."""
    c, s = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    # Rz(yaw) * Rx(pi): Rx(pi) = (0, 1, 0, 0)
    return np.stack([np.zeros_like(yaw), c, s, np.zeros_like(yaw)], axis=-1)


class RandomTargets:
    """Smooth random targets (Ornstein-Uhlenbeck) around a centre: amp_m in x, y, z, yaw_amp in yaw, at policy_hz;
    the centre push_m below the start (to press on what is there)."""

    def __init__(self, start_pos, start_yaw, amp_m=0.01, yaw_amp_deg=10.0, tau_s=1.0, push_m=0.03, policy_hz=15.0,
                 seed=0):
        self.c = start_pos + np.array([0.0, 0.0, -push_m])
        self.y0 = start_yaw
        self.std = np.array([amp_m, amp_m, amp_m, math.radians(yaw_amp_deg)])
        self.r = math.exp(-1.0 / (policy_hz * tau_s))
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros((len(start_pos), 4))

    def next(self):
        self.x = self.r * self.x + math.sqrt(1 - self.r ** 2) * self.std * self.rng.standard_normal(self.x.shape)
        return self.c + self.x[:, :3], quat_down_yaw(self.y0 + self.x[:, 3])


class Plant:
    """Stand-in robot + world: command -> 0.104 s delay -> 0.075 s lag -> fingertip; a table at table_z (stiff spring
    + Coulomb friction mu); force sensor = the force ON the tool + noise. Yaw: the same delay / lag."""

    def __init__(self, pos, yaw, dt, table_z, k=4.36e4, mu=0.6, noise=0.5, delay=0.104, lag=0.075, seed=1):
        self.x, self.yaw, self.dt, self.tz, self.k, self.mu, self.noise = pos.copy(), yaw.copy(), dt, table_z, k, mu, noise
        n = int(round(delay / dt))
        self.pipe = [(pos.copy(), yaw.copy())] * (n + 1)
        self.a = dt / lag
        self.rng = np.random.default_rng(seed)
        self.v = np.zeros_like(pos)

    def step(self, cmd_pos, cmd_yaw):
        self.pipe.append((cmd_pos.copy(), cmd_yaw.copy()))
        u, uy = self.pipe.pop(0)
        x_old = self.x.copy()
        self.x = self.x + (u - self.x) * self.a
        self.yaw = self.yaw + np.angle(np.exp(1j * (uy - self.yaw))) * self.a
        self.v = (self.x - x_old) / self.dt
        pen = np.maximum(self.tz - self.x[:, 2], 0.0)
        fz = self.k * pen
        f = np.zeros_like(self.x)
        f[:, 2] = fz
        sl = self.v[:, :2]
        f[:, :2] = -self.mu * fz[:, None] * np.tanh(sl / 0.005)  # friction against the slide
        meas = f + self.rng.normal(0, self.noise, f.shape)
        return self.x.copy(), self.yaw.copy(), meas, f


def demo(argv=None):
    p = argparse.ArgumentParser(description="md_admittance demo: random x, y, z, yaw targets on a simulated table")
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--hz", type=float, default=85.0, help="control rate (the cell's loop: ~85 Hz)")
    p.add_argument("--push", type=float, default=0.03, help="random centre this far below the start (m)")
    p.add_argument("--table", type=float, default=0.02, help="the table this far below the start (m)")
    p.add_argument("--amp", type=float, default=0.01)
    p.add_argument("--yaw-amp-deg", type=float, default=10.0)
    p.add_argument("--track-speed", type=float, default=0.005)
    p.add_argument("--torch", action="store_true", help="run the admittance on torch tensors")
    args = p.parse_args(argv)

    N, dt = args.envs, 1.0 / args.hz
    start = np.tile([0.4, 0.3, 0.2], (N, 1))
    yaw0 = np.full(N, math.radians(200.0))
    targets = RandomTargets(start, yaw0, args.amp, args.yaw_amp_deg, push_m=args.push)
    plant = Plant(start, yaw0, dt, table_z=start[0, 2] - args.table)

    cfg = MDConfig(track_speed_mps=args.track_speed)
    adm = MDAdmittance(cfg, num_envs=N)
    if args.torch:
        import torch

        T = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
        N_ = lambda a: a.detach().cpu().numpy()  # noqa: E731
    else:
        T = N_ = lambda a: a  # noqa: E731
    adm.reset(T(start), T(quat_down_yaw(yaw0)))

    x, yaw, f_meas = start.copy(), yaw0.copy(), np.zeros((N, 3))
    tgt_p, tgt_q = targets.next()
    every = max(1, int(round(args.hz / 15.0)))  # targets at 15 Hz, like the policy
    log = []
    for i in range(int(args.seconds / dt)):
        if i % every == 0:
            tgt_p, tgt_q = targets.next()
        # ---- the admittance: target + measured wrench + measured pose -> pose to command (give it to your IK)
        cmd_p, cmd_q = adm.step(T(tgt_p), T(tgt_q), T(f_meas), T(np.zeros((N, 3))), tip_pos=T(x), dt=dt)
        cmd_p, cmd_q = N_(cmd_p), N_(cmd_q)
        cmd_yaw = np.arctan2(cmd_q[:, 2], cmd_q[:, 1]) * 2.0  # this toy plant takes yaw; your IK takes cmd_q
        # ---- the robot (your IK + simulator)
        x, yaw, f_meas, f_true = plant.step(cmd_p, cmd_yaw)
        log.append((i * dt, x.copy(), f_true.copy(), tgt_p.copy(), yaw.copy(), np.angle(np.exp(1j * (cmd_yaw))),
                    N_(adm.info()["damping"]).copy()))

    t = np.array([r[0] for r in log])
    X = np.stack([r[1] for r in log])
    F = np.stack([r[2] for r in log])
    TP = np.stack([r[3] for r in log])
    D = np.stack([r[6] for r in log])
    touch = F[:, :, 2] > 1.0
    print(f"{N} envs, {args.seconds:g} s at {args.hz:g} Hz, {'torch' if args.torch else 'numpy'}; table "
          f"{1000 * args.table:.0f} mm under the start, targets centred {1000 * args.push:.0f} mm under it")
    if touch.any():
        print(f"  in contact {100 * touch.mean():.0f}% of the time; force on the table: max {F[:, :, 2].max():.1f} N, "
              f"while touching {F[:, :, 2][touch].mean():.1f} +- {F[:, :, 2][touch].std():.1f} N "
              f"(cap {cfg.force_cap_n:g} N)")
    else:
        print("  never touched the table")
    late = t > 5.0
    fz = F[late][:, :, 2]
    print(f"  after 5 s: max {fz.max():.1f} N, 99th percentile {np.percentile(fz, 99):.1f} N; friction max "
          f"{np.abs(F[late][:, :, :2]).max():.1f} N")
    free = ~touch
    err = np.linalg.norm((X - TP)[:, :, :2], axis=-1)
    print(f"  x/y tracking error {1000 * np.median(err):.1f} mm median (targets move ~{1000 * args.amp:.0f} mm, "
          f"limited to {1000 * args.track_speed:.0f} mm/s); damping in use {np.median(D):.0f} median, "
          f"{D.max():.0f} max N s/m; impacts x/y/z {np.asarray(N_(adm.info()['impacts'])).sum(0).astype(int)}")




# ====================================================================================================== self-tests
DOWN = np.array([[0.0, 1.0, 0.0, 0.0]])  # wxyz: tool pointing down


def _loop(cfg, force_fn, T=4.0, dt=1 / 85, n=1, target_fn=None, plant_latency=True):
    adm = MDAdmittance(cfg, n)
    x = np.tile([0.4, 0.3, 0.2], (n, 1))
    q = np.repeat(DOWN, n, 0)
    adm.reset(x, q)
    lat = CellLatency(n, dt) if plant_latency else None
    if lat:
        lat.reset(x, q)
    xs = []
    for i in range(int(T / dt)):
        t = i * dt
        tgt = x * 0 + np.array([0.4, 0.3, 0.2]) if target_fn is None else target_fn(t)
        cp, cq = adm.step(tgt, q, force_fn(t, x), np.zeros((n, 3)), tip_pos=x, dt=dt)
        x = lat.step(cp, cq)[0] if lat else cp
        xs.append(x.copy())
    return adm, np.array(xs)


def test_gain_formula_matches_the_cell():
    assert abs(damping_per_stiffness(0.104, 0.075) - 0.213) < 0.005
    assert abs(impact_peak_n(43615, 0.005) - 16.4) < 0.5
    c = MDConfig.for_robot(max_touch_force_n=15.0)
    assert 0.0045 < c.track_speed_mps < 0.0047


def test_steady_push_keeps_moving_and_stays_where_released():
    cfg = MDConfig(mode="hold")
    _, xs = _loop(cfg, lambda t, x: np.array([[10.0 if t < 3 else 0.0, 0, 0]]), T=5)
    v = (xs[int(2.5 * 85), 0, 0] - xs[int(1.5 * 85), 0, 0]) / 1.0
    assert 0.012 < v < 0.02  # ~ (10 - 2.8 - 1) / 400 = 15.5 mm/s
    assert abs(xs[-1, 0, 0] - xs[int(3.6 * 85), 0, 0]) < 5e-4  # released: no spring back, no coasting


def test_track_mode_presses_a_table_near_the_cap():
    k, z_table = 4.36e4, 0.19

    def table(t, x):
        return np.stack([np.zeros(len(x)), np.zeros(len(x)), k * np.maximum(z_table - x[:, 2], 0.0)], -1)

    cfg = MDConfig()  # track mode, 5 mm/s
    _, xs = _loop(cfg, table, T=12, target_fn=lambda t: np.array([[0.4, 0.3, 0.17]]))
    fz = k * np.maximum(z_table - xs[:, 0, 2], 0.0)
    assert fz.max() < 40.0
    assert 8.0 < fz[-170:].mean() < 16.0  # settles at about the 15 N cap


def test_yaw_twist_turns_and_roll_pitch_follow_the_target():
    adm = MDAdmittance(MDConfig(mode="hold"), 1)
    x = np.array([[0.4, 0.3, 0.2]])
    adm.reset(x, DOWN)
    for _ in range(85):
        _, cq = adm.step(x, DOWN, np.zeros((1, 3)), np.array([[0.0, 0.0, 1.2]]), tip_pos=x, dt=1 / 85)
    yaw = 2 * math.atan2(cq[0, 2], cq[0, 1])
    assert 0.3 < yaw < 0.6  # (1.2 - 0.2 - 0.075) / 2 rad/s for 1 s
    assert abs(cq[0, 0]) < 1e-6 and abs(cq[0, 3]) < 1e-6  # still pointing down


def test_torch_matches_numpy():
    try:
        import torch
    except ImportError:
        return
    rng = np.random.default_rng(0)
    F = rng.normal(0, 4, (200, 8, 3))
    x0 = np.tile([0.4, 0.3, 0.2], (8, 1))
    q0 = np.repeat(DOWN, 8, 0)
    an, at = MDAdmittance(MDConfig(), 8), MDAdmittance(MDConfig(), 8)
    an.reset(x0, q0)
    at.reset(torch.tensor(x0, dtype=torch.float64), torch.tensor(q0, dtype=torch.float64))
    qm = quat_down_yaw(rng.normal(0, 0.05, (200, 8)))  # measured orientation: noisy yaw, pointing down
    for f, qq in zip(F, qm):
        pn, qn = an.step(x0 + 0.01, q0, f, f * 0.1, tip_pos=x0, dt=1 / 85, tip_quat=qq)
        pt, qt = at.step(torch.tensor(x0 + 0.01), torch.tensor(q0), torch.tensor(f), torch.tensor(f * 0.1),
                         tip_pos=torch.tensor(x0), dt=1 / 85, tip_quat=torch.tensor(qq))
    assert np.allclose(pn, pt.numpy(), atol=1e-9) and np.allclose(qn, qt.numpy(), atol=1e-9)
    assert np.allclose(an.Dr, at.Dr.numpy(), atol=1e-9) and np.allclose(an.k_rot, at.k_rot.numpy(), atol=1e-6)


def _yaw_loop(cfg, hand_fn, k_wall=0.0, wall=None, T=6.0, adaptive=True, dt=1 / 85):
    """Yaw only, with the cell's latency: a hand torque hand_fn(t) about z and, past the yaw `wall`, a rotational
    spring k_wall (a gear tooth) pushing back. Returns the measured yaw, the wall torque, the yaw damping used."""
    adm = MDAdmittance(cfg, 1)
    x = np.array([[0.4, 0.3, 0.2]])
    q = quat_down_yaw(np.zeros(1))
    adm.reset(x, q)
    lat = CellLatency(1, dt)
    lat.reset(x, q)
    qm = q.copy()
    ys, tws, ds = [], [], []
    for i in range(int(T / dt)):
        psi = 2.0 * math.atan2(qm[0, 2], qm[0, 1])
        tw = -k_wall * (psi - wall) if (wall is not None and psi > wall) else 0.0
        _, cq = adm.step(x, q, np.zeros((1, 3)), np.array([[0.0, 0.0, hand_fn(i * dt) + tw]]), tip_pos=x, dt=dt,
                         tip_quat=qm if adaptive else None)
        qm = lat.step(x, cq)[1]
        ys.append(psi), tws.append(tw), ds.append(float(adm.Dr[0]))
    return np.array(ys), np.array(tws), np.array(ds)


def test_yaw_free_twist_keeps_speed_and_light_damping():
    dt = 1 / 85
    for adaptive in (False, True):
        y, _, d = _yaw_loop(MDConfig(mode="hold"), lambda t: 1.2 if t < 2 else 0.0, T=3, adaptive=adaptive)
        rate = y[int(1.8 / dt)] - y[int(0.8 / dt)]
        assert 0.42 < rate < 0.50  # (1.2 - 0.2 - 0.075) / 2 = 0.46 rad/s
        assert d.max() < 2.5  # free: k_rot ~ 0, the release is not an impact


def test_yaw_stiff_contact_rings_with_fixed_damping_not_adaptive():
    dt = 1 / 85
    for k in (50.0, 150.0, 500.0):  # a hand twisting 1.2 Nm into a gear tooth 0.05 rad away
        _, tw_fixed, _ = _yaw_loop(MDConfig(mode="hold"), lambda t: 1.2, k_wall=k, wall=0.05, T=8, adaptive=False)
        _, tw_adapt, d = _yaw_loop(MDConfig(mode="hold"), lambda t: 1.2, k_wall=k, wall=0.05, T=8, adaptive=True)
        assert tw_fixed[int(4 / dt):].std() > 1.0  # 1.6-10.6 Nm: rings at D_rot = 2
        assert tw_adapt[int(4 / dt):].std() < 0.1  # 0.000-0.04 Nm
        assert d[-1] > 5.0  # D_rot rose with the stiffness felt (9.9 / 18.7 / 50)


def test_yaw_impact_peak_lower_with_adaptive():
    for k in (150.0, 240.0, 500.0):
        _, tw_fixed, _ = _yaw_loop(MDConfig(mode="hold"), lambda t: 1.2, k_wall=k, wall=0.05, T=4, adaptive=False)
        _, tw_adapt, _ = _yaw_loop(MDConfig(mode="hold"), lambda t: 1.2, k_wall=k, wall=0.05, T=4, adaptive=True)
        assert tw_adapt.min() > tw_fixed.min()  # peak torque (negative): 10.4 -> 8.8, 16.1 -> 12.8, 31.2 -> 26.6 Nm


def test_yaw_track_mode_into_a_tooth_settles():
    dt = 1 / 85
    for k in (50.0, 150.0, 500.0):  # the policy's target 0.25 rad past a tooth: tracking pushes into it
        adm = MDAdmittance(MDConfig(), 1)
        x = np.array([[0.4, 0.3, 0.2]])
        q0, tq = quat_down_yaw(np.zeros(1)), quat_down_yaw(np.array([0.3]))
        adm.reset(x, q0)
        lat = CellLatency(1, dt)
        lat.reset(x, q0)
        qm, tws = q0.copy(), []
        for i in range(int(12 / dt)):
            psi = 2.0 * math.atan2(qm[0, 2], qm[0, 1])
            tw = -k * (psi - 0.05) if psi > 0.05 else 0.0
            _, cq = adm.step(x, tq, np.zeros((1, 3)), np.array([[0.0, 0.0, tw]]), tip_pos=x, dt=dt, tip_quat=qm)
            qm = lat.step(x, cq)[1]
            tws.append(tw)
        late = np.array(tws[int(8 / dt):])
        assert late.std() < 0.1  # v1.1.0: 0.000 / 2.19 / 7.98 Nm; v1.2.0: 0.000 / 0.000 / 0.015
        assert -1.5 < late.mean() < -0.3  # pressing on the tooth, below the 2 Nm torque cap (~0.85 Nm)


def test_partial_reset():
    adm = MDAdmittance(MDConfig(), 4)
    x = np.tile([0.4, 0.3, 0.2], (4, 1))
    q = np.repeat(DOWN, 4, 0)
    adm.reset(x, q)
    for _ in range(50):
        adm.step(x + 0.02, q, np.ones((4, 3)) * 6, np.zeros((4, 3)), tip_pos=x, dt=1 / 85)
    adm.reset(x[[1, 3]], q[[1, 3]], env_ids=np.array([1, 3]))
    assert np.allclose(adm.ref[[1, 3]], x[[1, 3]]) and not np.allclose(adm.ref[0], x[0])




def selftest():
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all self-tests passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo(sys.argv[2:])
    else:
        selftest()
