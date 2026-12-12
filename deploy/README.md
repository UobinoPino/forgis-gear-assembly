# Gear-mesh policy on the UR12e cell

Runs the gear-mesh RL policy, trained in Isaac Lab (Forge), on the real cell.
- The policy gives a target pose 15 times a second.
- The cell's mass-damper admittance (`md_admittance.py`) turns the target and the measured contact force into the pose to command, 100 times a second.
- The UR's kinematics (DH model) turns that pose into joint targets for `cell.servo()`.

The simulation it was trained in is IsaacLab branch `forge-gearmesh-lbr`, task `Isaac-Forge-GearMesh-LBR-UR-Direct-v0`. It uses the same `md_admittance.py` (v1.2.0) at 100 Hz.

## Files

| File | What it does |
|---|---|
| `policy.py` | Loads the rl_games checkpoint (`RLGamesPolicy`, rl_games' own player as in Deploy_RL) and maps its 7 actions to a target pose (`ForgeActionMap`). It also strips a training checkpoint down to the weights. |
| `md_admittance.py` | The cell's mass-damper admittance, x, y, z and yaw, unchanged (v1.2.0). It takes the target, the contact force and torque, and the measured pose. It returns the pose to command, which is target + deviation. |
| `tare_obs.py` | Everything between the cell's readings and the policy's 24 inputs: frames, F/T tare, force filter, velocities, the observation vector. Run alone (`--tare`) it saves an F/T tare. |
| `main.py` | The loop: read the cell → observation → policy → target → md admittance → IK → `servo()`. It also has the safety stops, `--dry-run` (simulated cell), `--check` (read only), a log and a plot. |
| `agent.yaml` | The training run's rl_games config (network: LSTM 2 × 1024, MLP 512-128-64). |
| `checkpoints/` | The weights. Not in git (53 MB); see Setup. |

## What happens every 10 ms

1. **Read** the cell: joints, `tcp_pose`, wrench. Check FK(joints) against `tcp_pose` (stop if > 5 mm / 2°). Stop on a robot mode other than `ready`, or if the contact force is above 40 N.
2. **Fingertip pose** in *world* (frames below). The contact force and torque come from the tared F/T. The velocities are finite differences of the pose.
3. **Every 1/15 s, the policy step:**
   - Build the 24 inputs (`tare_obs.build_obs`), run the policy and get 7 actions.
   - EMA the actions (0.2).
   - Target position = shaft top + a[0:3] × 5 cm (the *deltas*).
   - Target yaw = −180° + 270° × (a[5] + 1) / 2, with the hand pointing down.
   - Clip the target to 2 cm / 0.097 rad around the fingertip, as in training.
   - a[6] is the policy's own success prediction. It is logged, not acted on.
4. **md admittance** (mode `track`): target + contact force → command = target + deviation.
   - Free space: it tracks the target at up to 5 mm/s.
   - Contact: it yields along the contact force and presses at most ~15 N.
5. **IK** (UR10e/UR12e DH, seeded with the last solution) → one joint target for the next 10 ms → `cell.servo([0.01], [q])`.

## The policy's inputs (24, world frame, as in the simulation)

| Input | Size | On the robot |
|---|---|---|
| fingertip − shaft top | 3 | the fingertip (calibrated) − `--fixed`, both in world |
| fingertip quaternion (w, x, y, z), with w and z set to 0 | 4 | from `tcp_pose` × `fingertip.json` × the tool yaw |
| linear velocity | 3 | finite difference of the fingertip position |
| angular velocity, z only | 3 | finite difference of the orientation (x and y set to 0) |
| F/T force | 3 | −(contact force on the tool) in the tool axes, then a 29 ms first-order filter (Forge's 0.25 per 120 Hz step) |
| force threshold | 1 | `--force-threshold`, default 5 N (training draws 5–10 N per episode) |
| previous actions | 7 | the EMA-smoothed actions, with [3:5] set to 0 |

No input is clipped, as in training (`clip_observations` unset).

## Frames

- **cell base:** the frame of `state()["tcp_pose"]`.
- **world:** the frame the policy reads and acts in. It is the simulation's world, which is the UR DH base turned 180° about z (checked: the DH FK of the sim's reset joints, turned 180°, gives the sim's TCP at (0.620, 0, z)). `main.py` finds whether the cell base is the DH base (yaw 0) or turned 180°, and prints it.
- **tool:** the closed fingers' tip (`calibration/tool/fingertip.json`). Its axes are the `tcp_pose` frame turned `--tool-yaw-deg` (default −90°) about z. That is the sim's tool frame relative to the UR flange, so the sim's reset joints read yaw 0 (training starts the yaw within ±45°). This holds when the cell's TCP has no rotation, and the start printout shows that rotation.
- **F/T:** the wrench is expressed in the tool frame and tared there, with the gear held still in the air. The gripper and gear weight is then constant in the tool frame while the hand points down (this task only turns about z). This plays the role of the sim's payload compensation + tare. `--wrench-frame` (base / tool) and `--wrench-sign` must be measured once with `--check`, because cell_api does not document them.

## Setup (Jetson or PC)

```bash
pip install torch numpy pyyaml gym rl-games==1.6.1    # Jetson: torch from NVIDIA's JetPack wheel
pip install -e .                                       # this repo: cell-api, forgis_team
# the weights: strip the training checkpoint (213 MB, optimiser included) to what the player loads (53 MB)
python deploy/policy.py --strip <IsaacLab>/logs/rl_games/Forge/gearmesh_lbr_400ep_2026-12-12/nn/Forge.pth \
       deploy/checkpoints/gearmesh_lbr_e363.pth
python deploy/policy.py --test deploy/checkpoints/gearmesh_lbr_e363.pth   # loads it, prints an action
```

For a newer checkpoint, strip it the same way and pass `--checkpoint checkpoints/<name>.pth`. The inputs and actions are the same for every gear-mesh UR run.

## On the cell, in this order

Someone stands at the emergency stop every time the arm moves. Ctrl-C stops the servo and the arm stops where it is.

```bash
python deploy/main.py --dry-run                       # 1. simulated cell (table, no shaft): nothing is sent
python deploy/main.py --check --seconds 30            # 2. read only: FK vs tcp_pose; push the gear up / +x / +y
                                                      #    (world): the force must read + along the push
python deploy/tare_obs.py --tare                      # 3. optional: save a tare (main.py tares at its start anyway)
python deploy/main.py --fixed X Y Z --hold            # 4. controller only: the hold action, gentle pushes by hand
python deploy/main.py --fixed X Y Z --seconds 20      # 5. the policy (one 20 s episode, as in training)
```

- `X Y Z` is the shaft's top in the cell base frame, in metres (vision or a touch-off).
- Start state, as in training:
  - the gear closed in the gripper;
  - the hand pointing down 2.5–4.5 cm above the shaft top, within 2 cm sideways;
  - the arm still, and nothing touching the gear (for the tare).
- `main.py` refuses other starts unless given `--any-start`.

Each run writes `data/deploy/<time>.npz` and `<time>_plot.png`: fingertip vs target, md deviation, contact force, yaw, actions and success prediction. The printout ends with the fingertip's height above the shaft top. In the sim, "seated" means the gear within 2.5 mm sideways and within 5 % of the shaft height of its seat.

## Safety stops in `main.py`

| Stop | Default |
|---|---|
| FK(joints) vs `tcp_pose` | 5 mm / 2° |
| Contact force | 40 N |
| A joint target far from the arm | 0.08 rad (the cell refuses 0.1) |
| Targets kept within ±6 cm of the start, at most 3 cm below the shaft top | `--box`, `--box-below-shaft` |
| Robot mode not `ready` | |
| Start not in the training's start region | `--any-start` overrides |

## Known differences from training

- **Gripper and parts:** the sim holds the Factory gear-mesh gear in a Robotiq 2F-85. The cell has a 2F-140 and the red planetary kit. The policy has not seen either.
- **Latency:** the sim added the cell's measured 0.104 s delay + 0.075 s lag behind md. On the cell the real latency applies instead.
- **F/T:** the cell's wrench frame and sign are undocumented. Measure them with `--check` before the first contact.
- **Force threshold and EMA:** training draws them per episode (5–10 N, 0.025–0.3). Here they are fixed at 5 N and 0.2.

## The checkpoint in the current training setup (simulation)

`gearmesh_lbr_e363` was trained on the Franka (Forge's own controller, L-bracket randomisation). It is tested here unchanged on the UR + md admittance + the cell's latency + 192 solver iterations, with 64 environments, seed 7.

| Measure | Value |
|---|---|
| Gear seated and held 1 s, first try | 55 % and 56 % (two 20 s windows) |
| Successes per 128 environment-windows | 77 |
| Time to seat | 12.7–14.4 s (the md admittance tracks at 5 mm/s) |
| Seated at the end of a 20 s episode, no success termination | 64 % (one window) |

## Checks done (13 Dec 2026)

- **Deploy code vs the simulation.** Task `Isaac-Forge-GearMesh-LBR-UR-Direct-v0`, observation noise off, 4 environments × 150 policy steps, this checkpoint.

  | Part | Result |
  |---|---|
  | 24 inputs (`build_obs` from the sim's fingertip pose, shaft top, velocities, filtered force, actions) | identical except the quaternion's sign at step 0: the sim redraws that random sign after its first observation, and training covers both signs |
  | F/T input (`obs_force` from the sim's contact force in world) | the sim's reading to within 0.15 N, sim forces up to 27 N |
  | Action → target (`ForgeActionMap`, with each sim episode's clip limits) | 0.00003 mm, quaternion 2.5e-7. Training draws those limits per episode, scaled up or down by up to 1.25× (position) and 1.29× (yaw); here they are fixed at the nominal 2 cm / 0.097 rad. |
  | Policy (`RLGamesPolicy` on the stripped checkpoint vs the sim's rl_games player) | largest action difference 0.0008 over 150 steps (LSTM state carried over) |

- **`main.py --dry-run`** (simulated cell, 15 s):
  - 100 Hz loop: 10.0 ms median, 10.2 ms at the 99th percentile;
  - policy call 5 ms on a laptop CPU;
  - it went down 35 mm to the table and pressed at most 14.1 N, under md's 15 N cap;
  - FK vs `tcp_pose` 0.00 mm.
- **Not yet run on the real cell.**
