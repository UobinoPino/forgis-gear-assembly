"""The sun put in among the planets by a learned policy: the PPO actor trained in Isaac Lab on the team's
Forgis-Balance-Sun-Gear task (forgis/, Loic), or the residual one (Forgis-Sun-Residual, forgis/src/forgis/tasks/
residual: a correction learned on top of the scripted strategy in sun_base.py, half its size at most), run on the
real arm through the cell's servo. Which of the two it is, the checkpoint says (168 or 208 inputs).

It sees what it saw in simulation, built the same way from cell.state() (21 numbers, the last 8 steps, oldest
first, 168 in all): the tool relative to where the sun sits once in place, the wrist's turn since the start, the
tool's speed and turn rate, the wrist force and torque (tared at the start, smoothed), and its own last action.
Every 50 ms (20 Hz) it answers 4 numbers in [-1, 1]: the tool by up to 1.5 mm in x and y, 2 mm down or 1.5 mm
up, and turned up to 4.5 degrees, which become joint targets (a damped least-squares step on the UR12e's
kinematics) sent to cell.servo(). The same guards as in simulation: no further down above 18 N, away from a
side force above 8 N, the tool kept within 18 mm of the goal and 11 to 52 mm over the table; and here also a
stop above 35 N, a stop when the kinematics and the arm disagree by 3 mm, and a time limit. Whatever goes wrong,
it stops the servo and says why: the scripted method (gears.py's mesh) takes over.

    python scripts/assembly/sun_policy.py --probe models/sun_policy.pt     (nothing moves)
    python scripts/try_pipeline.py --demo --sun-policy runs/sun/model_1499.pt
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

STEP_S = 0.05  # 20 Hz, the simulation's control rate (dt 1/120 s, decimation 6)
HISTORY = 8
XY_SCALE, Z_DOWN, Z_UP, YAW_SCALE = 0.0015, 0.0020, 0.0015, math.radians(4.5)
FZ_MAX, FXY_MAX, BACKOFF_GAIN, MAX_BACKOFF = 18.0, 8.0, 0.00025, 0.0015
BOX_XY, BOX_Z_MIN, BOX_Z_MAX = 0.018, 0.011, 0.052  # around the goal; over the table
SEAT_OVER_TABLE = 0.0145  # the goal's height over the table, as in simulation (the tool once the sun is in)
MAX_DQ = min(0.35 * STEP_S, 0.08)  # rad per step
# The cell's servo follows a target slowly (on the robot, about a tenth of the step in 50 ms): a target taken from
# where the arm is each step then moves it ten times slower than in simulation. So the steps add up on the last
# target sent instead, which may run at most this far ahead of the measured tool (and LEAD_Q per joint).
LEAD, LEAD_Q = 0.0025, 0.03
IK_DAMPING = 0.05
WRENCH_SCALES = np.array([10.0, 10.0, 20.0, 1.5, 1.5, 1.5])
EMA = 0.30
ABORT_FORCE = 35.0
SEATED_FORCE, SEATED_STEPS = 12.0, 5
KINEMATICS_TOL = 0.003
# the residual policy (forgis.tasks.residual, Forgis-Sun-Residual): 26 numbers a step, 8 steps
RESIDUAL_INPUTS, RESIDUAL_SCALE = 208, 0.5

# UR12e (the same as the UR10e): standard DH, metres
DH_D = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
DH_A = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
DH_ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)


class Abort(RuntimeError):
    """The policy stopped: the reason, for the log; the scripted method takes over."""


# ----- the arm's kinematics
def _dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])


def frames(q) -> list[np.ndarray]:
    """The base, then each joint's frame up to the flange (7 matrices, base frame)."""
    out = [np.eye(4)]
    for i in range(6):
        out.append(out[-1] @ _dh(float(q[i]), DH_D[i], DH_A[i], DH_ALPHA[i]))
    return out


def pose_matrix(pose) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] as a 4x4."""
    x, y, z, w = (float(v) for v in pose[3:7])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = [float(v) for v in pose[:3]]
    return m


def rotvec(r: np.ndarray) -> np.ndarray:
    """A rotation matrix as axis times angle."""
    c = max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    angle = math.acos(c)
    if angle < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if math.pi - angle < 1e-4:  # near half a turn the formula above vanishes
        w, vecs = np.linalg.eigh((r + r.T) / 2)
        return vecs[:, int(np.argmax(w))] * angle
    return v / (2.0 * math.sin(angle)) * angle


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(r: np.ndarray) -> float:
    """The tool's turn about the base's vertical (its x axis seen from above)."""
    return math.atan2(r[1, 0], r[0, 0])


class Arm:
    """The kinematics with the cell's own tool (TCP) fixed to the flange, measured once from cell.state()."""

    def __init__(self, q, tcp):
        tcp = np.asarray(tcp, float)
        self.tool = np.linalg.inv(frames(q)[-1]) @ (tcp if tcp.shape == (4, 4) else pose_matrix(tcp))

    def tcp(self, q) -> np.ndarray:
        return frames(q)[-1] @ self.tool

    def jacobian(self, q) -> np.ndarray:
        fs = frames(q)
        p = (fs[-1] @ self.tool)[:3, 3]
        j = np.zeros((6, 6))
        for i in range(6):
            z, o = fs[i][:3, 2], fs[i][:3, 3]
            j[:3, i] = np.cross(z, p - o)
            j[3:, i] = z
        return j

    def step(self, q, dp: np.ndarray, drot: np.ndarray, max_dq: float = MAX_DQ) -> np.ndarray:
        """Joint targets one damped least-squares step towards the tool moved by dp and turned by drot."""
        j = self.jacobian(q)
        e = np.concatenate([dp, drot])
        dq = j.T @ np.linalg.solve(j @ j.T + IK_DAMPING**2 * np.eye(6), e)
        return np.asarray(q, dtype=float) + np.clip(dq, -max_dq, max_dq)


# ----- the trained actor
class Actor:
    """The PPO actor from an rsl_rl checkpoint (model_*.pt as saved during training: its observation normaliser and
    its MLP, ELU between layers; the action is the mean, as when played), or a TorchScript export (policy.pt)."""

    def __init__(self, path: str | Path):
        import torch

        self.torch = torch
        self.jit = None
        try:
            self.jit = torch.jit.load(str(path), map_location="cpu").eval()
            self.jit_inputs = next(n for n in (RESIDUAL_INPUTS, 168) if self._accepts(n))
            return
        except RuntimeError:  # not TorchScript: a training checkpoint
            self.jit = None
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = ckpt.get("actor_state_dict", ckpt.get("model_state_dict", ckpt))
        mean = next((v for k, v in sd.items() if k.endswith("obs_normalizer._mean")), None)
        std = next((v for k, v in sd.items() if k.endswith("obs_normalizer._std")), None)
        layers = sorted(
            (int(k.split(".")[-2]), k[: -len("weight")])
            for k, v in sd.items()
            if k.endswith(".weight") and v.dim() == 2 and ("mlp." in k or "actor." in k)
        )
        if not layers:
            raise ValueError(f"{path}: no MLP layers found among {list(sd)[:12]}")
        self.weights = [(sd[p + "weight"].float(), sd[p + "bias"].float()) for _, p in layers]
        n_in = self.weights[0][0].shape[1]
        self.mean = mean.reshape(-1).float() if mean is not None else torch.zeros(n_in)
        self.std = std.reshape(-1).float() if std is not None else torch.ones(n_in) - 0.01

    def _accepts(self, n: int) -> bool:
        try:
            self.jit(self.torch.zeros(1, n))
        except RuntimeError:
            return False
        return True

    @property
    def n_in(self) -> int:
        return self.jit_inputs if self.jit is not None else self.weights[0][0].shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            if self.jit is not None:
                return self.jit(x).reshape(-1).numpy().astype(float)
            x = (x - self.mean) / (self.std + 0.01)  # rsl_rl's EmpiricalNormalization
            for i, (w, b) in enumerate(self.weights):
                x = x @ w.T + b
                if i < len(self.weights) - 1:
                    x = torch.nn.functional.elu(x)
        return x.reshape(-1).numpy().astype(float)


class History:
    """Isaac Lab's observation history: each term's last 8 values, oldest first, the first one repeated at the
    start; the terms one after the other."""

    def __init__(self, sizes):
        self.sizes, self.buf = sizes, None

    def push(self, terms) -> np.ndarray:
        if self.buf is None:
            self.buf = [[np.asarray(t, float)] * HISTORY for t in terms]
        else:
            self.buf = [b[1:] + [np.asarray(t, float)] for b, t in zip(self.buf, terms, strict=True)]
        return np.concatenate([np.concatenate(b) for b in self.buf])


class Sender:
    """cell.servo() from a thread of its own (the client opens a socket per call, so this is safe): the loop does
    not wait for the cell's answer to a target before reading the next state. Only the newest target is sent.
    The cell ends the servo when no target comes for 1 s: if the thread's call has hung for STALE_S, the loop sends
    the target itself, and a servo the cell ended is started again (up to RESTARTS times) instead of stopping."""

    STALE_S, RESTARTS = 0.6, 3

    def __init__(self, cell, log=print):
        import threading

        self.cell, self.log, self.batch, self.error = cell, log, None, None
        self.sent = self.direct = self.restarts = 0
        self.last_ok = time.monotonic()
        self.wake, self.lock, self.running = threading.Event(), threading.Lock(), True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            self.wake.wait(0.5)
            self.wake.clear()
            with self.lock:
                batch, self.batch = self.batch, None
            if batch is None or not self.running:
                continue
            try:
                self.cell.servo(*batch)
                self.sent += 1
                self.last_ok = time.monotonic()
            except Exception as e:  # noqa: BLE001 - handed to the loop
                self.error = e

    def _restart(self, err, times, positions):
        if "servo" not in str(err) or self.restarts >= self.RESTARTS:
            raise Abort(f"the cell refused a servo target: {err}")
        self.restarts += 1
        self.log(
            f"      the cell had ended the servo ({str(err)[:60]}): started again ({self.restarts}/{self.RESTARTS})"
        )
        self.cell.servo_start()
        self._direct(times, positions, retry=False)

    def _direct(self, times, positions, retry=True):
        with self.lock:
            self.batch = None  # this one is newer than anything waiting
        try:
            self.cell.servo(times, positions)
        except Exception as e:
            if not retry:
                raise Abort(f"the cell refused a servo target: {e}") from e
            self._restart(e, times, positions)
            return
        self.sent += 1
        self.direct += 1
        self.last_ok = time.monotonic()

    def send(self, times, positions):
        if self.error is not None:
            err, self.error = self.error, None
            self._restart(err, times, positions)
            return
        if time.monotonic() - self.last_ok > self.STALE_S:  # the thread's call hangs: sent from here
            self._direct(times, positions)
            return
        with self.lock:
            self.batch = (times, positions)
        self.wake.set()

    def close(self):
        self.running = False
        self.wake.set()
        self.thread.join(2.0)


# ----- one insertion
def read(cell) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Joints, tool pose matrix, wrench (6) and the sample's time."""
    s = cell.state()
    mode = s.get("mode")
    if mode not in (None, "ready"):
        raise Abort(f"the robot is {mode!r}")
    w = s.get("wrench")
    if not w or len(w) < 6 or not all(math.isfinite(float(v)) for v in w[:6]):
        raise Abort(f"no wrench from the cell: {w!r}")
    stamp = s.get("stamp")
    stamp = float(stamp) if isinstance(stamp, (int, float)) and math.isfinite(stamp) else time.monotonic()
    return np.array(s["position"][:6], float), pose_matrix(s["tcp_pose"]), np.array(w[:6], float), stamp


def insert(
    cell,
    goal,
    seated_z: float,
    actor: Actor,
    sign: float = 1.0,
    steps: int = 160,
    log=print,
    scale: float | None = None,
    step_s: float = STEP_S,
    lead: float = LEAD,
    episode: int | None = None,
) -> str:
    """The sun, held over the planets 3-8 mm above their teeth, worked into place by the policy.
    goal: the tool's [x, y, z] once the sun is in (x, y from the photo, z the plate's seat); seated_z: the tool
    below this (with little force, 5 steps in a row) means in place. sign: +1 when pressing down reads as a
    positive vertical force (as in simulation), -1 if the cell gives the opposite. scale: how much of the action the
    residual policy's correction may be (as trained: env.actions.cartesian_servo.residual_scale; 0.5 if not given).
    step_s: the control step the policy was trained at (0.05 s; 0.1 s for Forgis-Sun-Residual-10Hz), with steps the
    length of its episode (160; 120). episode: that length, when steps gives it more time than in training (its
    clock, an input of the residual policy, then stays at the end). lead: how far, m, the commanded tool may run ahead of the measured one
    (0: every step starts from where the arm is, as in simulation). Returns "seated", or raises
    Abort with the reason. The arm is left still, the servo stopped."""
    goal = np.asarray(goal, float)
    table_z = goal[2] - SEAT_OVER_TABLE
    q, t_mat, _, _ = read(cell)
    arm = Arm(q, t_mat)
    tare = np.mean([read(cell)[2] for _ in range(5)], axis=0)
    yaw0 = yaw_of(t_mat[:3, :3])
    residual = actor.n_in == RESIDUAL_INPUTS  # the residual policy: a correction on top of sun_base.py
    if residual:
        import torch

        from assembly.sun_base import base_action
    max_dq = 0.25 * step_s if residual else min(0.35 * step_s, 0.08)  # the joint speed limits of its training
    scale = RESIDUAL_SCALE if scale is None else scale
    hist = History((3, 2, 3, 3, 6, 4, 4, 1) if residual else (3, 2, 3, 3, 6, 4))
    ema = np.zeros(6)
    last = np.zeros(4)
    prev_t, prev_stamp = t_mat, None
    seated = n = 0
    q_cmd = np.asarray(q, float).copy()
    period = step_s  # the loop's own period, smoothed: over the network a step can take longer than 50 ms
    log(
        f"      Learned policy: goal x {goal[0]:.4f} y {goal[1]:.4f} z {goal[2]:.4f} m, in place below "
        f"z {seated_z:.4f}; starts {1000 * (t_mat[2, 3] - goal[2]):.1f} mm above it"
    )
    cell.servo_start()
    sender = Sender(cell, log)
    try:
        cell.servo([step_s], [q.tolist()])
        for n in range(steps):
            t0 = time.monotonic()
            q, t_mat, w, stamp = read(cell)
            off = np.linalg.norm(arm.tcp(q)[:3, 3] - t_mat[:3, 3])
            if off > KINEMATICS_TOL:
                raise Abort(f"the kinematics and the arm disagree by {off * 1000:.1f} mm")
            dt = max(stamp - prev_stamp, 1e-3) if prev_stamp is not None else step_s
            prev_stamp = stamp
            pos = t_mat[:3, 3]
            lin_vel = (pos - prev_t[:3, 3]) / dt if n else np.zeros(3)
            ang_vel = rotvec(t_mat[:3, :3] @ prev_t[:3, :3].T) / dt if n else np.zeros(3)
            prev_t = t_mat
            ema = (1 - EMA) * ema + EMA * sign * (w - tare)
            force = float(np.linalg.norm(ema[:3]))
            if force > ABORT_FORCE:
                raise Abort(f"{force:.0f} N on the wrist (above {ABORT_FORCE:.0f})")
            seated = seated + 1 if pos[2] <= seated_z and force < SEATED_FORCE else 0
            if seated >= SEATED_STEPS:
                log(f"      Learned policy: in place at step {n + 1} ({(n + 1) * step_s:.1f} s), z {pos[2]:.4f} m")
                return "seated"
            dyaw_total = yaw_of(t_mat[:3, :3]) - yaw0
            terms = [
                np.clip((pos - goal) / 0.020, -5, 5),
                [math.sin(dyaw_total), math.cos(dyaw_total)],
                np.clip(lin_vel / 0.05, -5, 5),
                np.clip(ang_vel, -5, 5),
                np.clip(ema / WRENCH_SCALES, -2.5, 2.5),
                last,
            ]
            if residual:
                yaw = math.atan2(math.sin(dyaw_total), math.cos(dyaw_total))
                base = base_action(
                    torch.as_tensor(np.array([pos - goal])),
                    torch.as_tensor(np.array([ema])),
                    torch.tensor([yaw]),
                    torch.tensor([float(n)]),
                )[0].numpy()
                terms += [base, [min(n / (episode or steps), 1.0)]]
            obs = hist.push(terms)
            if obs.size != actor.n_in:
                raise Abort(f"the policy takes {actor.n_in} numbers, this gives {obs.size}")
            raw = actor(obs)
            last = raw
            a = np.clip(base + scale * np.clip(raw, -1.0, 1.0), -1.0, 1.0) if residual else np.clip(raw, -1, 1)
            # the simulation's action, guards included (CartesianServoAction)
            dx, dy = a[0] * XY_SCALE, a[1] * XY_SCALE
            dz = a[2] * (Z_UP if a[2] >= 0 else Z_DOWN)
            fz_excess = max(ema[2] - FZ_MAX, 0.0)
            if fz_excess > 0:
                dz = max(dz, 0.0) + min(BACKOFF_GAIN * fz_excess, MAX_BACKOFF)
            dxy = np.array([dx, dy])
            fxy = ema[:2]
            fxy_norm = float(np.linalg.norm(fxy))
            if fxy_norm > FXY_MAX:
                f_hat = fxy / fxy_norm
                proj = float(dxy @ f_hat)
                if proj < 0:
                    dxy = dxy - proj * f_hat
                dxy = dxy + min(0.5 * BACKOFF_GAIN * (fxy_norm - FXY_MAX), MAX_BACKOFF) * f_hat
            target = pos + np.array([dxy[0], dxy[1], dz])
            target[:2] = np.clip(target[:2], goal[:2] - BOX_XY, goal[:2] + BOX_XY)
            target[2] = np.clip(target[2], table_z + BOX_Z_MIN, table_z + BOX_Z_MAX)
            drot = rotvec(rot_z(a[3] * YAW_SCALE))
            if lead > 0 and fz_excess <= 0 and fxy_norm <= FXY_MAX:  # on from the last target, a bounded lead
                p_cmd = arm.tcp(q_cmd)[:3, 3]
                ahead = np.clip(p_cmd + (target - pos) - pos, -lead, lead)
                q_next = arm.step(q_cmd, pos + ahead - p_cmd, drot, max_dq)
                q_next = q + np.clip(q_next - q, -LEAD_Q, LEAD_Q)
            else:  # as in simulation (and always when a force ceiling is hit: back from where the arm is)
                q_next = arm.step(q, target - pos, drot, max_dq)
            q_cmd = q_next
            # the arm reaches the target as the next one comes, not before: a smooth motion, not stop and go
            sender.send([max(step_s, 1.2 * period)], [q_next.tolist()])
            if n % 10 == 0:
                log(
                    f"      step {n:3d}: dz {1000 * (pos[2] - goal[2]):6.1f} mm, dxy "
                    f"{1000 * float(np.linalg.norm(pos[:2] - goal[:2])):4.1f} mm, F {force:5.1f} N, "
                    f"a [{', '.join(f'{v:+.2f}' for v in a)}]"
                )
            time.sleep(max(0.0, step_s - (time.monotonic() - t0)))
            period = 0.8 * period + 0.2 * (time.monotonic() - t0)
        raise Abort(f"not in place after {steps} steps ({steps * step_s:.0f} s)")
    finally:
        sender.close()
        log(
            f"      (the loop ran at {1 / max(period, 1e-3):.0f} Hz; {sender.sent} targets sent in {n + 1} steps, "
            f"{sender.direct} from the loop, servo started again {sender.restarts} times)"
        )
        try:
            cell.servo_stop()
        except Exception as e:  # noqa: BLE001 - the servo may have ended already; the arm holds still either way
            log(f"      (servo stop: {e})")


def probe(cell, path: str | None) -> None:
    """Nothing moves: what the cell gives, the kinematics checked against it, the policy's first answer."""
    caps = cell.capabilities()
    print("joints:", caps.get("joint_names"))
    print("measured:", caps.get("measured"), " state rate:", caps.get("state_rate", caps.get("rate")))
    s = cell.state()
    print("state keys:", sorted(s))
    print("wrench:", s.get("wrench"))
    q, t_mat, _, _ = read(cell)
    arm = Arm(q, t_mat)
    print("tool from the flange (m):", np.round(arm.tool[:3, 3], 4), " (about 0.2-0.3 along z is expected)")
    t = []
    for _ in range(20):
        t0 = time.monotonic()
        cell.state()
        t.append(time.monotonic() - t0)
    print(
        f"state() round trip: median {1000 * float(np.median(t)):.1f} ms, worst {1000 * max(t):.1f} ms (a step "
        "is a state() and a servo(): above 25 ms the loop runs below 20 Hz, the targets stretched to match)"
    )
    if path:
        actor = Actor(path)
        terms = [np.zeros(3), [0.0, 1.0], np.zeros(3), np.zeros(3), np.zeros(6), np.zeros(4)]
        if actor.n_in == RESIDUAL_INPUTS:
            terms += [np.zeros(4), [0.0]]
        obs = History(tuple(len(t) for t in terms)).push(terms)
        print(f"policy: {actor.n_in} inputs; at the goal, still, no force it answers {np.round(actor(obs), 3)}")


if __name__ == "__main__":
    import argparse

    from forgis_team import CellConfig

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--probe", metavar="CHECKPOINT", nargs="?", const="", help="check the cell and the policy; no motion"
    )
    a = p.parse_args()
    probe(CellConfig.load().connect(), a.probe or None)
