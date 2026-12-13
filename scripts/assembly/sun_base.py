"""The scripted sun insertion of the real pipeline (scripts/assembly/gears.py, ``mesh``) as a 4-DoF servo action.

Pure torch, no Isaac Lab import: the same file runs in simulation (as the base of the residual policy) and on the
real robot (scripts/assembly/sun_base.py is a copy). Everything it uses is observable on the real cell.

What the real pipeline does with the sun, step by step, here as one function of the current state:
  - over the centre found from above: move there, half the remaining error each step;
  - down at 20 mm/s in free air, 6 mm/s from 5 mm above the teeth;
  - touching: pressed with about 7 N, no more (down while the force is below, up when above: never left
    pressed), and moved sideways the way the part pushes the fingers (2 N of dead band): the photo's centre is
    off by a few mm, the teeth know where the real one is. This is what loosening the fingers does in the
    scripted mesh, done by the arm;
  - on the planets' tooth tops (touching, less than a quarter of the way in): the sun turned a few degrees each
    way, as the scripted mesh does (+-3 deg, +-6 deg after 2.4 s, +-9 deg after 4.8 s, 2.4 s a sweep), and after
    2 s also moved in a small circle (the scripted 1 mm side pushes);
  - on the seat (touching, within 4 mm of it): no push, no turn.
"""

from __future__ import annotations

import math

import torch

XY_SCALE = 0.0015  # m per unit action (CartesianServoActionCfg)
YAW_SCALE = math.radians(4.5)
CONTACT_N, PRESS_N = 3.0, 7.0
SIDE_DEADBAND_N, SIDE_N_PER_UNIT = 2.0, 8.0
NEAR_TEETH_M = 0.021  # the planets' teeth stop the sun 16 mm above its seat: slow down 5 mm before
ENGAGED_M = 0.012  # a quarter of the way in: the teeth are between each other, no more turning
ON_TEETH_M = 0.004  # the goal height is known to +-2.5 mm
FAR_M = 0.006  # further than this from the photo's centre: pulled back towards it harder


def base_action(e: torch.Tensor, f: torch.Tensor, yaw: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """e (N, 3): tool minus the goal (the tool once the sun is seated), m; f (N, 6): tared wrench, N and N m,
    +z when pressing down, x and y the way the part pushes the wrist; yaw (N,): wrist turn since the start, rad;
    k (N,): control step (20 Hz) since the start. Returns (N, 4) actions in [-1, 1]: dx, dy, dz, dyaw."""
    fz = f[:, 2]
    contact = fz > CONTACT_N
    on_teeth = contact & (e[:, 2] > ON_TEETH_M)
    on_tops = on_teeth & (e[:, 2] > ENGAGED_M)
    seated = contact & ~on_teeth

    pull = (-e[:, :2] * 0.5 / XY_SCALE).clamp(-1.0, 1.0)
    side = f[:, :2]
    side_n = torch.linalg.norm(side, dim=-1, keepdim=True)
    follow = (side * (1.0 - SIDE_DEADBAND_N / side_n.clamp(min=1.0e-6)).clamp(min=0.0) / SIDE_N_PER_UNIT).clamp(
        -0.5, 0.5
    )
    circle = 0.1 * torch.stack((torch.cos(0.6 * k), torch.sin(0.6 * k)), dim=-1)
    circle = torch.where((on_tops & (k > 40)).unsqueeze(-1), circle, torch.zeros_like(circle))
    far = torch.linalg.norm(e[:, :2], dim=-1, keepdim=True) > FAR_M
    touching = follow + circle + torch.where(far, 0.3 * pull, 0.2 * pull)
    a_xy = torch.where(contact.unsqueeze(-1), touching, pull)

    free = torch.where(e[:, 2] > NEAR_TEETH_M, torch.full_like(fz, -0.5), torch.full_like(fz, -0.15))
    press = ((fz - PRESS_N) / 16.0).clamp(-0.25, 0.5)
    a_z = torch.where(contact, press, free)
    a_z = torch.where(seated, press.clamp(min=0.0), a_z)

    amp = torch.full_like(k, math.radians(3.0))
    amp = torch.where(k > 48, torch.full_like(k, math.radians(6.0)), amp)
    amp = torch.where(k > 96, torch.full_like(k, math.radians(9.0)), amp)  # half a tooth pitch: every phase met
    yaw_goal = amp * torch.sin(2.0 * math.pi * k / 48.0)  # slow enough for the wrist at 0.25 rad/s
    # no faster than the wrist can turn in a step (0.25 rad/s): asked for more, the arm's joints are cut one by
    # one and the tool drifts sideways
    a_yaw = ((yaw_goal - yaw) / YAW_SCALE).clamp(-0.15, 0.15)
    a_yaw = torch.where(on_tops, a_yaw, torch.zeros_like(a_yaw))

    return torch.stack((a_xy[:, 0], a_xy[:, 1], a_z, a_yaw), dim=-1)
