"""The gear-mesh policy: rl_games checkpoint -> 7 actions -> the fingertip's target pose (world).

RLGamesPolicy     loads the rl_games checkpoint with rl_games' own player (as Deploy_RL's doosan_rl_deploy_direct.py
                  RLGamesPolicy), deterministic actions, LSTM state kept between calls; obs (24) -> actions (7) in [-1, 1]
ForgeActionMap    ForgeEnv._apply_action / _pre_physics_step for one robot: EMA of the actions, then
                    position = the shaft's top + a[0:3] x 5 cm      ("the deltas": delta_pos = a[0:3] x 5 cm)
                    yaw      = -180 deg + 270 deg x (a[5] + 1) / 2, hand pointing down (roll pi), a[3:5] unused
                  clipped to 2 cm / 0.097 rad (yaw) around the measured fingertip, as in training.
                  a[6] is the policy's own success prediction ((a6 + 1) / 2 in [0, 1]): logged, not acted on.

python deploy/policy.py --strip IN.pth OUT.pth       keep only the weights + input normaliser (213 MB -> 53 MB)
python deploy/policy.py --test OUT.pth               load it, run 30 steps on a fixed input, print the actions
"""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tare_obs import euler_xyz, qmul, quat_from_euler_xyz, wrap_yaw  # noqa: E402

HERE = Path(__file__).resolve().parent
OBS_DIM, ACTION_DIM = 24, 7


# ============================================================================================ the policy's settings
@dataclass
class PolicyCfg:
    """Forge's action chain (the run's params/env.yaml, ctrl.*)."""

    policy_hz: float = 15.0  # sim dt 1/120 x decimation 8
    ema_factor: float = 0.2  # ctrl.ema_factor; training draws it per episode in [0.025, 0.3]
    pos_action_bounds: tuple = (0.05, 0.05, 0.05)
    rot_action_bounds: tuple = (1.0, 1.0, 1.0)
    pos_action_threshold: tuple = (0.02, 0.02, 0.02)
    rot_action_threshold: tuple = (0.097, 0.097, 0.097)
    force_threshold_n: float = 5.0  # the policy's force_threshold input; training draws U(5, 10) per episode


# ======================================================================================================= the network
class RLGamesPolicy:
    """rl_games' PpoPlayerContinuous on one robot: obs (24,) -> deterministic actions (7,) clipped to [-1, 1].
    The LSTM's state carries over between calls; reset() zeroes it (the start of an episode)."""

    def __init__(self, agent_yaml: str | Path, checkpoint: str | Path, device: str = "cpu"):
        import gym  # rl_games' own dependency
        import torch
        import yaml
        from rl_games.algos_torch.players import PpoPlayerContinuous

        self.torch = torch
        params = deepcopy(yaml.safe_load(Path(agent_yaml).expanduser().read_text())["params"])
        cfg = params["config"]
        cfg["device_name"] = device
        cfg["device"] = device
        cfg["num_actors"] = 1
        cfg["env_name"] = "robot_deploy"
        cfg.setdefault("player", {})
        cfg["player"].update({"deterministic": True, "games_num": 1, "render": False, "use_vecenv": False})
        cfg["env_info"] = {
            "observation_space": gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32),
            "action_space": gym.spaces.Box(-np.ones(ACTION_DIM, np.float32), np.ones(ACTION_DIM, np.float32), dtype=np.float32),
            "agents": 1,
            "value_size": 1,
        }
        self.device = device
        self.player = PpoPlayerContinuous(params)
        self.player.restore(str(Path(checkpoint).expanduser()))
        self.player.has_batch_dimension = True
        self.reset()

    def reset(self):
        self.player.batch_size = 1
        self.player.reset()  # init_rnn: zero LSTM state

    def act(self, obs: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            o = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, OBS_DIM), device=self.device)
            a = self.player.get_action(o, is_deterministic=True)
            return torch.clamp(a, -1.0, 1.0).reshape(ACTION_DIM).cpu().numpy().astype(np.float64)


def strip_checkpoint(src: str | Path, dst: str | Path):
    """Keep what the player loads (the model: weights + input normaliser); drop the optimiser and the critic's
    stats. The actions are unchanged (same tensors)."""
    import torch

    c = torch.load(str(src), map_location="cpu", weights_only=False)
    out = {"model": c["model"]}
    for k in ("running_mean_std", "env_state"):
        if k in c:
            out[k] = c[k]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(dst))
    return Path(dst).stat().st_size


# ========================================================================================= actions -> target pose
class ForgeActionMap:
    """ForgeEnv._apply_action for one robot: the policy's raw action -> the fingertip's target pose (world), clipped
    around the measured fingertip.  fixed_pos = the action frame (world): the top of the shaft the gear goes on."""

    Q180 = quat_from_euler_xyz(math.pi, 0.0, 0.0)
    UNROT = quat_from_euler_xyz(-math.pi, 0.0, 0.0)

    def __init__(self, cfg: PolicyCfg, fixed_pos):
        self.cfg = cfg
        self.fixed_pos = np.asarray(fixed_pos, float)
        self.actions = np.zeros(ACTION_DIM)  # the EMA-smoothed actions (the policy's prev_actions input)
        self.bounds = np.asarray(cfg.pos_action_bounds)
        self.delta_pos = np.zeros(3)

    def hold_action(self, tip_pos, tip_quat):
        """The action that keeps the fingertip where it is (ForgeEnv._reset_idx's first actions)."""
        a = np.zeros(ACTION_DIM)
        a[0:3] = (np.asarray(tip_pos) - self.fixed_pos) / self.bounds
        yaw = euler_xyz(qmul(self.UNROT, tip_quat))[2]
        yaw = yaw - 2 * math.pi if yaw > math.pi / 2 else yaw
        yaw = yaw + 2 * math.pi if yaw < -math.pi else yaw
        a[5] = (yaw + math.pi) / math.radians(270.0) * 2.0 - 1.0
        a[6] = -1.0
        return a

    def reset(self, tip_pos, tip_quat):
        self.actions = self.hold_action(tip_pos, tip_quat)

    def target(self, raw, tip_pos, tip_quat):
        c = self.cfg
        raw = np.clip(np.asarray(raw, float), -1.0, 1.0)
        self.actions = c.ema_factor * raw + (1.0 - c.ema_factor) * self.actions
        a = self.actions
        self.delta_pos = a[0:3] * self.bounds  # the target relative to the shaft's top, before clipping
        pos_pre = self.fixed_pos + self.delta_pos
        rot = a[3:6] * np.asarray(c.rot_action_bounds)
        yaw_a = -math.pi + math.radians(270.0) * (rot[2] + 1.0) / 2.0  # roll and pitch actions are zeroed
        q_pre = qmul(self.Q180, quat_from_euler_xyz(0.0, 0.0, yaw_a))
        thr = np.asarray(c.pos_action_threshold)
        pos = np.asarray(tip_pos) + np.clip(pos_pre - tip_pos, -thr, thr)
        rthr = c.rot_action_threshold
        cr, cp, cy = euler_xyz(tip_quat)
        dr, dp, dy = euler_xyz(q_pre)
        cy, dy = wrap_yaw(cy), wrap_yaw(dy)
        yaw = cy + float(np.clip(dy - cy, -rthr[2], rthr[2]))
        dr = dr + 2 * math.pi if dr < 0 else dr
        dp = dp + 2 * math.pi if dp < 0 else dp
        roll = cr + float(np.clip(dr - cr, -rthr[0], rthr[0]))
        cp = cp - 2 * math.pi if cp > math.pi else cp
        dp = dp - 2 * math.pi if dp > math.pi else dp
        pitch = cp + float(np.clip(dp - cp, -rthr[1], rthr[1]))
        return pos, quat_from_euler_xyz(roll, pitch, yaw)

    @property
    def success_prediction(self):
        return (self.actions[6] + 1.0) / 2.0


def _cli(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--strip", nargs=2, metavar=("IN", "OUT"))
    p.add_argument("--test", metavar="CKPT")
    p.add_argument("--agent", default=str(HERE / "agent.yaml"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    if a.strip:
        n = strip_checkpoint(*a.strip)
        print(f"wrote {a.strip[1]} ({n / 1e6:.1f} MB)")
    if a.test:
        pol = RLGamesPolicy(a.agent, a.test, a.device)
        o = np.zeros(OBS_DIM, np.float32)
        o[2] = 0.035  # 35 mm above the shaft, hand down, at rest
        o[4] = 1.0
        o[15] = 5.0
        o[22] = -1.0
        for k in range(30):
            act = pol.act(o)
        print("action after 30 steps:", np.round(act, 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
