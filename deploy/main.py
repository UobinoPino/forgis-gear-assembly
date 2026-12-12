"""The gear-mesh policy on the UR12e cell: policy (15 Hz) -> target pose -> md admittance (100 Hz) -> IK -> cell.servo.

Each 10 ms tick:
  1. read the cell (joints, tcp_pose, wrench); check FK(joints) against tcp_pose; stop on any limit
  2. the fingertip's pose in world (tare_obs.TaskFrame), the contact force / torque (tare_obs.FTTare, tared at the
     start), the policy's filtered force input, the velocities
  3. every 1/15 s: the 24 inputs (tare_obs.build_obs) -> policy (policy.RLGamesPolicy) -> 7 actions -> target pose
     (policy.ForgeActionMap: shaft top + a[0:3] x 5 cm, yaw from a[5], clipped 2 cm / 0.097 rad around the tip)
  4. md_admittance.MDAdmittance (the cell's mass-damper admittance, mode "track", unchanged): target + contact
     force -> the pose to command = target + deviation
  5. IK (UR10e/UR12e DH, seeded with the last solution) -> one servo() joint target for the next 10 ms

Start state (as the simulation's episode start): the gear closed in the 2F-140, the hand pointing down 2-4.5 cm
above the shaft's top and within 2 cm of it sideways, the arm still, nothing touching the gear (the tare).

    python deploy/main.py --dry-run                       # a simulated cell (table, no shaft): nothing is sent
    python deploy/main.py --check --seconds 20            # real cell, read only: FK vs tcp_pose, wrench frame/sign
    python deploy/main.py --fixed X Y Z --seconds 20      # real cell: the policy; X Y Z = the shaft's top, cell base (m)
    python deploy/main.py --fixed X Y Z --hold            # real cell: the hold action only (controller test, no policy)

Someone at the emergency stop every time the arm moves.  Ctrl-C stops the servo: the arm stops where it is.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from md_admittance import MDAdmittance, MDConfig  # noqa: E402
from policy import ForgeActionMap, PolicyCfg, RLGamesPolicy  # noqa: E402
from tare_obs import (  # noqa: E402
    FTTare, ForceFilter, Rz, TaskFrame, T_to_pose, Velocity, build_obs, euler_xyz, load_tool, mat_quat, obs_force,
    pose_to_T, qmat, rot_err,
)

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


# ======================================================================================================= kinematics
class UR12eKinematics:
    """UR's DH table for the UR10e/UR12e (universal-robots.com DH parameters; the simulation's UR10e has the same
    geometry). base = the cell base -> DH base (Rz(base_yaw)); flange_T_ctrl = DH flange -> controlled frame."""

    D = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
    A = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
    ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)

    def __init__(self, base_yaw: float = 0.0, flange_T_ctrl=np.eye(4)):
        self.base = np.eye(4)
        self.base[:3, :3] = Rz(base_yaw)
        self.flange_T_ctrl = np.asarray(flange_T_ctrl, float)

    def frames(self, q):
        T = self.base.copy()
        out = [T]
        for i in range(6):
            ct, st = math.cos(q[i]), math.sin(q[i])
            ca, sa = math.cos(self.ALPHA[i]), math.sin(self.ALPHA[i])
            T = T @ np.array([[ct, -st * ca, st * sa, self.A[i] * ct], [st, ct * ca, -ct * sa, self.A[i] * st],
                              [0.0, sa, ca, self.D[i]], [0.0, 0.0, 0.0, 1.0]])
            out.append(T)
        return out

    def flange(self, q):
        return self.frames(q)[-1]

    def fk(self, q):
        return self.flange(q) @ self.flange_T_ctrl

    def ik(self, pos, quat, q_seed, iters=3, damping=1e-4, max_step=0.2):
        """Damped Newton from q_seed (forge_env.solve_ik), each step <= max_step rad; a miss of 1 mm / 0.01 rad
        returns the seed. pos / quat: the controlled frame in the cell base."""
        Rt = qmat(quat)
        q = np.array(q_seed, float)
        for _ in range(iters):
            fr = self.frames(q)
            Te = fr[-1] @ self.flange_T_ctrl
            e = np.concatenate((pos - Te[:3, 3], rot_err(Rt, Te[:3, :3])))
            J = np.zeros((6, 6))
            for i in range(6):
                z, p = fr[i][:3, 2], fr[i][:3, 3]
                J[:3, i] = np.cross(z, Te[:3, 3] - p)
                J[3:, i] = z
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            q = q + dq * min(1.0, max_step / max(float(np.linalg.norm(dq)), 1e-12))
        Te = self.fk(q)
        err = (float(np.linalg.norm(pos - Te[:3, 3])), float(np.linalg.norm(rot_err(Rt, Te[:3, :3]))))
        if err[0] > 1e-3 or err[1] > 1e-2 or not np.isfinite(q).all():
            return np.array(q_seed, float), err
        return q, err


# ================================================================================================ the simulated cell
class FakeCell:
    """--dry-run: cell_api.Cell's calls used here. The arm follows the servo targets with the cell's limits
    (0.5 rad/s per joint, ~0.1 s smoothing); a stiff table at table_z pushes up on the fingertip (wrench = force ON
    the tool, base frame, torque about the tcp_pose point, + noise). Nothing is sent anywhere."""

    def __init__(self, q0, tcp_offset, tip_in_tcp, table_z, k_table=4.36e4, noise_n=0.2, seed=0):
        self.kin = UR12eKinematics()
        self.tcp_offset, self.tip = np.asarray(tcp_offset), np.asarray(tip_in_tcp)
        self.q = np.array(q0, float)
        self.q_tgt = self.q.copy()
        self.table_z, self.k_table, self.noise = table_z, k_table, noise_n
        self.rng = np.random.default_rng(seed)
        self.plan, self.t_last, self.servo_on = None, time.monotonic(), False

    def capabilities(self):
        return {"robot": "FakeUR12e", "joint_names": [n + "_joint" for n in ARM_JOINTS], "servo_rate_hz": 125.0,
                "state_rate_hz": 500.0}

    def _advance(self):
        now = time.monotonic()
        dt, self.t_last = now - self.t_last, now
        if self.plan is not None:
            t0, times, pos, start = self.plan
            s = now - t0
            k = int(np.searchsorted(times, s))
            if k >= len(times):
                self.q_tgt = pos[-1]
            else:
                ta, qa = (0.0, start) if k == 0 else (times[k - 1], pos[k - 1])
                self.q_tgt = qa + (s - ta) / max(times[k] - ta, 1e-9) * (pos[k] - qa)
        v = np.clip((self.q_tgt - self.q) / 0.05, -0.5, 0.5)
        self.q = self.q + v * min(dt, 0.05)

    def state(self):
        self._advance()
        T = self.kin.flange(self.q) @ self.tcp_offset
        tip = T[:3, :3] @ self.tip + T[:3, 3]
        f = np.array([0.0, 0.0, self.k_table * max(self.table_z - tip[2], 0.0)]) + self.noise * self.rng.standard_normal(3)
        tau = np.cross(tip - T[:3, 3], f)
        return {"position": self.q.tolist(), "tcp_pose": T_to_pose(T), "wrench": [*f, *tau], "mode": "ready",
                "stamp": time.monotonic(), "age_s": 0.001}

    def servo_start(self):
        self._advance()
        self.servo_on, self.plan = True, None
        return "servo started (fake)"

    def servo(self, times, positions):
        if not self.servo_on:
            raise RuntimeError("refused: no servo running")
        self._advance()
        p = np.asarray(positions, float)
        if np.abs(p[0] - self.q).max() > 0.1 + 1e-9:
            raise RuntimeError("refused: target more than 0.1 rad from the arm")
        self.plan = (time.monotonic(), np.asarray(times, float), p, self.q_tgt.copy())
        return "ok"

    def servo_stop(self):
        self._advance()
        self.servo_on, self.plan, self.q_tgt = False, None, self.q.copy()
        return "servo stopped (fake)"

    def stop(self):
        return self.servo_stop()


# ================================================================================================ reading the cell
class CellIO:
    """The cell's state in DH joint order, the tcp_pose and fingertip 4x4s (cell base), the raw wrench."""

    def __init__(self, cell, tcp_T_ctrl):
        self.cell = cell
        names = list(cell.capabilities()["joint_names"])
        try:
            self.order = [next(i for i, n in enumerate(names) if n.startswith(j)) for j in ARM_JOINTS]
        except StopIteration:
            raise SystemExit(f"unexpected joint names {names}: expected {ARM_JOINTS}") from None
        self.names, self.tcp_T_ctrl = names, np.asarray(tcp_T_ctrl, float)

    def to_cell(self, q_dh):
        out = [0.0] * len(self.names)
        for k, i in enumerate(self.order):
            out[i] = float(q_dh[k])
        return out

    def read(self):
        s = self.cell.state()
        q = np.array([s["position"][i] for i in self.order], float)
        T_tcp = pose_to_T(np.asarray(s["tcp_pose"], float))
        return s, q, T_tcp, T_tcp @ self.tcp_T_ctrl, np.asarray(s.get("wrench", [np.nan] * 6), float)


def find_base(io: CellIO, samples=20):
    """The cell base vs the DH base (yaw 0 or pi) and flange -> tcp_pose: the right yaw gives a tool-sized offset."""
    Ts = {}
    for yaw in (0.0, math.pi):
        k = UR12eKinematics(base_yaw=yaw)
        Ts[yaw] = []
        for _ in range(samples):
            _, q, T_tcp, _, _ = io.read()
            Ts[yaw].append(np.linalg.inv(k.flange(q)) @ T_tcp)
            time.sleep(0.005)
    for yaw, lst in Ts.items():
        t = np.array([T[:3, 3] for T in lst]).mean(0)
        print(f"  base yaw {math.degrees(yaw):3.0f} deg: flange->tcp {np.round(t * 1000, 1)} mm (|t| {np.linalg.norm(t) * 1000:.0f} mm)")
    yaw = min(Ts, key=lambda y: np.linalg.norm(np.mean([T[:3, 3] for T in Ts[y]], axis=0)))
    return yaw, Ts[yaw][-1]


# ======================================================================================================== the loop
def run(args) -> int:
    pcfg = PolicyCfg()
    if args.ema is not None:
        pcfg.ema_factor = args.ema
    pcfg.force_threshold_n = args.force_threshold
    tcp_T_ctrl = load_tool(ROOT / args.fingertip, args.tool_yaw_deg)

    if args.dry_run:
        q0 = np.array([-0.2846, -1.4162, 2.2571, -2.4117, -1.5708, -0.2846])  # the sim's reset joints (hover)
        tcp_off = np.eye(4)
        tcp_off[:3, 3] = (0.0, 0.0, 0.20)
        tip0 = (UR12eKinematics().flange(q0) @ tcp_off @ tcp_T_ctrl)[:3, 3]
        cell = FakeCell(q0, tcp_off, tcp_T_ctrl[:3, 3], table_z=tip0[2] - args.dry_gap, seed=args.seed)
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
    rot_deg = math.degrees(float(np.linalg.norm(rot_err(np.eye(3), flange_T_tcp[:3, :3]))))
    print(f"base yaw {math.degrees(base_yaw):.0f} deg, flange->tcp {off * 1000:.0f} mm, rotation {rot_deg:.1f} deg"
          + ("" if rot_deg < 1.0 else "  <- the cell's TCP is rotated: set --tool-yaw-deg so the frame matches the sim's"))
    if off > 0.4:
        print("refused: no base yaw gives a tool-sized offset (> 0.4 m): the DH model or the joint order is wrong")
        return 1
    kin = UR12eKinematics(base_yaw, flange_T_tcp @ tcp_T_ctrl)
    frame = TaskFrame(base_yaw)

    def fk_error(q, T_tcp):
        T = kin.flange(q) @ flange_T_tcp
        return float(np.linalg.norm(T[:3, 3] - T_tcp[:3, 3])), float(np.linalg.norm(rot_err(T_tcp[:3, :3], T[:3, :3])))

    # ---- tare: the gear held still in the air
    ft = FTTare(args.wrench_frame, args.wrench_sign)
    if args.bias:
        ft.load(ROOT / args.bias)
        print(f"F/T bias loaded from {args.bias}")
    else:
        samples = []
        for _ in range(100):
            s, _, T_tcp, _, w = io.read()
            samples.append((w, T_tcp[:3, :3]))
            time.sleep(0.005)
        bias, noise = ft.tare(samples)
        print(f"F/T tare (tool frame): F {np.round(bias[:3], 2)} N, T {np.round(bias[3:], 3)} Nm; noise {np.round(noise, 3)}")

    s, q, T_tcp, T_tip, w = io.read()
    if args.check:
        return check(io, ft, frame, fk_error, args)

    Tw = frame.to_world(T_tip)
    tip_p, tip_q = Tw[:3, 3], mat_quat(Tw[:3, :3])
    fixed_cell = np.asarray(args.fixed, float) if args.fixed else T_tip[:3, 3] - np.array([0.0, 0.0, args.dry_above])
    if not args.fixed and not args.dry_run:
        print("refused: --fixed X Y Z (the shaft's top in the cell base frame, m) is needed on the real cell")
        return 1
    fixed = frame.point_to_world(fixed_cell)
    rel = tip_p - fixed
    print(f"shaft top (world) {np.round(fixed, 4)}; fingertip - shaft top {np.round(rel * 1000, 1)} mm "
          f"(training starts: z 25-45 mm, x / y within +-20 mm); yaw {math.degrees(euler_xyz(tip_q)[2]):.1f} deg (world; training "
          f"starts within +-45 deg)")
    yaw0 = math.degrees(euler_xyz(tip_q)[2])
    yaw0 = yaw0 - 360.0 if yaw0 > 180.0 else yaw0
    if not (0.015 <= rel[2] <= 0.06 and np.abs(rel[:2]).max() <= 0.03 and abs(yaw0) <= 50.0) and not args.any_start:
        print("refused: the fingertip is not in the training's start region (height, side, yaw; --any-start to override)")
        return 1

    amap = ForgeActionMap(pcfg, fixed)
    amap.reset(tip_p, tip_q)
    pol = None if args.hold else RLGamesPolicy(HERE / args.agent, HERE / args.checkpoint, args.device)
    md = MDAdmittance(MDConfig(mode=args.md_mode), 1)
    md.reset(tip_p[None], tip_q[None])
    ffilt, vel = ForceFilter(), Velocity()
    vel.reset(tip_p, tip_q)
    box_lo, box_hi = tip_p - args.box, tip_p + args.box
    box_lo[2] = fixed[2] - args.box_below_shaft
    print(f"targets kept in +-{args.box * 100:.0f} cm of the start, >= {args.box_below_shaft * 1000:.0f} mm below the "
          f"shaft top; md mode {args.md_mode}; {'HOLD action (no policy)' if args.hold else 'policy ' + args.checkpoint}")
    if not args.dry_run and not args.yes and input("someone at the e-stop? type go: ").strip().lower() != "go":
        print("nothing moved")
        return 0

    dt = 1.0 / args.rate_hz
    q_cmd = q.copy()
    target_p, target_q = tip_p.copy(), tip_q.copy()
    raw = amap.actions.copy()
    log = {k: [] for k in ("t", "tip", "yaw_m", "target", "yaw_t", "cmd", "dev", "force", "torque", "obs_force",
                           "action", "ema_action", "pred", "q_cmd", "q", "fk_err", "ik_err", "call_ms", "policy_ms")}
    reason, pol_ms = "time up", 0.0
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
            of = ffilt.step(obs_force(f, Tw[:3, :3]), tick_dt)
            lv, av = vel.step(tip_p, tip_q, tick_dt)
            if t >= next_pol:  # the policy's step (15 Hz)
                next_pol += 1.0 / pcfg.policy_hz
                if pol is not None:
                    obs = build_obs(tip_p, tip_q, fixed, lv, av, of, pcfg.force_threshold_n, amap.actions)
                    c0 = time.perf_counter()
                    raw = pol.act(obs)
                    pol_ms = (time.perf_counter() - c0) * 1000
                else:
                    raw = amap.actions.copy()
                target_p, target_q = amap.target(raw, tip_p, tip_q)
                target_p = np.clip(target_p, box_lo, box_hi)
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
            for key, val in (("t", t), ("tip", tip_p), ("yaw_m", euler_xyz(tip_q)[2]), ("target", target_p),
                             ("yaw_t", euler_xyz(target_q)[2]), ("cmd", cmd_p), ("dev", cmd_p - target_p),
                             ("force", f), ("torque", tau), ("obs_force", of), ("action", raw),
                             ("ema_action", amap.actions), ("pred", amap.success_prediction), ("q_cmd", q_cmd),
                             ("q", q), ("fk_err", fk_e), ("ik_err", ik_e),
                             ("call_ms", (time.perf_counter() - now) * 1000), ("policy_ms", pol_ms)):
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
    return report(log, reason, fixed, args)


def check(io, ft, frame, fk_error, args) -> int:
    """Read only: FK vs tcp_pose and the tared contact force / torque (world) for --seconds. Push the gear up (+z
    world) and along +x / +y world: the force ON the tool must read + along the push (else --wrench-sign -1, or
    --wrench-frame tool)."""
    print(f"check for {args.seconds:g} s (world = the DH base turned 180 deg about z, z up)")
    t0, nxt, errs = time.perf_counter(), 0.0, []
    while (t := time.perf_counter() - t0) < args.seconds:
        s, q, T_tcp, T_tip, w = io.read()
        errs.append(fk_error(q, T_tcp))
        if t >= nxt:
            f, tau = ft.contact(w, T_tcp, T_tip, frame)
            print(f"  t {t:5.1f} s  FK err {errs[-1][0] * 1000:5.2f} mm  F world {np.round(f, 1)} N  "
                  f"tau tip {np.round(tau, 2)} Nm  raw {np.round(w, 1)}")
            nxt += 0.5
        time.sleep(0.01)
    errs = np.array(errs)
    print(f"FK vs tcp_pose: max {errs[:, 0].max() * 1000:.2f} mm, {math.degrees(errs[:, 1].max()):.2f} deg")
    return 0


def report(log, reason, fixed, args) -> int:
    n = len(log["t"])
    print(f"ended: {reason} after {n} ticks")
    if n == 0:
        return 1
    L = {k: np.array(v) for k, v in log.items()}
    dts = np.diff(L["t"]) * 1000
    print(f"tick {np.median(dts):.1f} ms median, {np.percentile(dts, 99):.1f} ms p99; policy "
          f"{np.median(L['policy_ms'][L['policy_ms'] > 0]) if (L['policy_ms'] > 0).any() else 0:.1f} ms median")
    print(f"deviation (md command - target) max {np.linalg.norm(L['dev'], axis=1).max() * 1000:.1f} mm; |F| max "
          f"{np.linalg.norm(L['force'], axis=1).max():.1f} N; FK vs tcp_pose max {L['fk_err'][:, 0].max() * 1000:.2f} mm")
    h = (L["tip"][:, 2] - fixed[2]) * 1000
    print(f"fingertip height above the shaft top: start {h[0]:.1f} mm, end {h[-1]:.1f} mm, min {h.min():.1f} mm; "
          f"lateral at end {np.linalg.norm(L['tip'][-1, :2] - fixed[:2]) * 1000:.1f} mm; success prediction at end "
          f"{L['pred'][-1]:.2f}")
    out = ROOT / "data" / "deploy"
    out.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + ("_dry" if args.dry_run else "")
    np.savez(out / f"{stem}.npz", reason=reason, fixed=fixed, **L)
    print(f"log: {out / (stem + '.npz')}")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(5, 1, figsize=(10, 13), sharex=True)
        for i, lab in enumerate("xyz"):
            ax[0].plot(L["t"], (L["target"][:, i] - fixed[i]) * 1000, "--", lw=0.8, label=f"target {lab}")
            ax[0].plot(L["t"], (L["tip"][:, i] - fixed[i]) * 1000, lw=1.2, label=f"fingertip {lab}")
        ax[0].set_ylabel("- shaft top (mm, world)")
        ax[0].legend(ncol=3, fontsize=7)
        ax[1].plot(L["t"], L["dev"] * 1000, lw=1)
        ax[1].set_ylabel("md deviation (mm)")
        ax[2].plot(L["t"], L["force"], lw=1)
        ax[2].axhline(15, color="k", lw=0.5, ls="--")
        ax[2].set_ylabel("contact force on tool (N, world)")
        ax[3].plot(L["t"], np.degrees(np.unwrap(L["yaw_t"])), "--", lw=0.8, label="target")
        ax[3].plot(L["t"], np.degrees(np.unwrap(L["yaw_m"])), lw=1.2, label="measured")
        ax[3].set_ylabel("yaw (deg, world)")
        ax[3].legend(fontsize=7)
        ax[4].plot(L["t"], L["ema_action"][:, [0, 1, 2, 5]], lw=1)
        ax[4].plot(L["t"], L["pred"], "k", lw=1, label="success prediction")
        ax[4].set_ylabel("EMA actions 0 1 2 5")
        ax[4].set_xlabel("t (s)")
        ax[4].legend(fontsize=7)
        fig.suptitle(f"gear-mesh policy {stem}: {reason}")
        fig.tight_layout()
        fig.savefig(out / f"{stem}_plot.png", dpi=110)
        print(f"plot: {out / (stem + '_plot.png')}")
    except ImportError:
        pass
    return 0 if reason == "time up" else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true", help="a simulated cell (FakeCell): nothing is sent anywhere")
    p.add_argument("--check", action="store_true", help="read only: FK vs tcp_pose, the tared wrench, for --seconds")
    p.add_argument("--seconds", type=float, default=20.0, help="the training episode is 20 s")
    p.add_argument("--yes", action="store_true", help="no 'go' prompt (only with someone at the e-stop)")
    p.add_argument("--fixed", type=float, nargs=3, default=None, help="the shaft's top, cell base frame (m)")
    p.add_argument("--hold", action="store_true", help="the hold action instead of the policy (controller test)")
    p.add_argument("--checkpoint", default="checkpoints/gearmesh_lbr_e363.pth", help="relative to deploy/")
    p.add_argument("--agent", default="agent.yaml", help="the run's params/agent.yaml, relative to deploy/")
    p.add_argument("--device", default="cpu", help="cpu or cuda:0 (Jetson)")
    p.add_argument("--ema", type=float, default=None, help="action EMA (default 0.2; training draws 0.025-0.3)")
    p.add_argument("--force-threshold", type=float, default=5.0, help="the policy's force_threshold input (N, 5-10)")
    p.add_argument("--md-mode", default="track", help="md_admittance mode (training: track)")
    p.add_argument("--rate-hz", type=float, default=100.0, help="control tick (training: 100 Hz)")
    p.add_argument("--fingertip", default="calibration/tool/fingertip.json")
    p.add_argument("--tool-yaw-deg", type=float, default=-90.0,
                   help="the controlled frame = the tcp_pose frame turned this about z: -90 = the sim's tool frame vs the "
                        "UR flange (sim reset pose), valid when the cell's TCP has no rotation (printed at the start)")
    p.add_argument("--base-yaw-deg", type=float, default=None, help="the cell base vs DH base, 0 or 180 (default: found)")
    p.add_argument("--wrench-frame", choices=("base", "tool"), default="base", help="the frame of state()['wrench']")
    p.add_argument("--wrench-sign", type=float, default=1.0, help="+1: the wrench is the force ON the tool")
    p.add_argument("--bias", default=None, help="a saved tare (tare_obs.py --tare) instead of taring at the start")
    p.add_argument("--max-force", type=float, default=40.0, help="stop above this contact force (N)")
    p.add_argument("--box", type=float, default=0.06, help="targets within this of the start, x / y / up (m)")
    p.add_argument("--box-below-shaft", type=float, default=0.03, help="targets at most this below the shaft top (m)")
    p.add_argument("--max-joint-gap", type=float, default=0.08, help="stop if a joint target is this far (rad; cell refuses 0.1)")
    p.add_argument("--fk-tol-m", type=float, default=0.005)
    p.add_argument("--fk-tol-deg", type=float, default=2.0)
    p.add_argument("--any-start", action="store_true", help="skip the start-region check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-gap", type=float, default=0.035, help="--dry-run: the table this far under the fingertip (m)")
    p.add_argument("--dry-above", type=float, default=0.035, help="--dry-run: the shaft top this far under the fingertip (m)")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
