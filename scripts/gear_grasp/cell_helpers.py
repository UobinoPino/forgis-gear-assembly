"""Shared cell-api connection, SE(3) quaternion math, force-sensing, safety, and robotics-plugin bridge.

All poses follow the cell-api convention:
    [x, y, z, qx, qy, qz, qw]
with metres in the robot base frame and w-last unit quaternions (matching SciPy).
"""

from __future__ import annotations

import math
import os
import pathlib
import signal
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Robotics plugin imports (pick-and-place + workspace-calibration)
# ---------------------------------------------------------------------------
PLUGIN_SKILLS_ROOT = pathlib.Path(
    os.environ.get(
        "ROBOTICS_PLUGIN_SKILLS",
        "/home/loic/.gemini/config/plugins/robotics/skills",
    )
)
_PICK_PLACE_SCRIPTS = PLUGIN_SKILLS_ROOT / "pick-and-place" / "scripts"
_CALIBRATION_SCRIPTS = PLUGIN_SKILLS_ROOT / "workspace-calibration" / "scripts"

for _script_dir in (_PICK_PLACE_SCRIPTS, _CALIBRATION_SCRIPTS):
    _s = str(_script_dir)
    if _script_dir.is_dir() and _s not in sys.path:
        sys.path.insert(0, _s)

import grasp_helpers  # type: ignore[import-not-found]  # noqa: E402

try:
    import calibration as _plugin_calibration  # type: ignore[import-not-found]  # noqa: E402
except ImportError:
    _plugin_calibration = None


# ---------------------------------------------------------------------------
# Calibration helpers (delegates to robotics plugin workspace-calibration)
# ---------------------------------------------------------------------------
DEFAULT_HOST = "192.168.252.33"
DEFAULT_PORT = 5560
DEFAULT_CALIBRATION_PATH = pathlib.Path(__file__).resolve().parent / ".robot_calibration.json"

MODE_ADVICE = {
    "disabled": "cell.enable() powers the arm and releases its brakes",
    "protective_stop": "clear obstruction, then call cell.recover()",
    "emergency_stop": "physical E-stop is pressed: release at the cell, then cell.enable()",
    "freedrive": "arm is in freedrive: call cell.freedrive(False) to hold position",
    "error": "try cell.recover(); if it persists, contact organisers",
}


def load_calibration(path: str | pathlib.Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    """Loads .robot_calibration.json using the robotics plugin calibration module."""
    if _plugin_calibration is not None:
        return _plugin_calibration.load_calibration(path)
    import json

    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def save_calibration(
    data: dict[str, Any],
    path: str | pathlib.Path = DEFAULT_CALIBRATION_PATH,
) -> pathlib.Path:
    """Saves .robot_calibration.json using the robotics plugin calibration module."""
    if _plugin_calibration is not None:
        return _plugin_calibration.save_calibration(path, data)
    import json

    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(dict(data), indent=2, sort_keys=True, default=_default),
        encoding="utf-8",
    )
    return p


def probe_surface_z(
    move_z_fn: Callable[[float], None],
    read_z_fk_fn: Callable[[], float],
    z_start: float,
    z_min: float,
    *,
    mode: str = "stiff",
    read_force_fn: Callable[[], float] | None = None,
    step_m: float | None = None,
    min_upward_err_m: float | None = None,
    force_threshold_n: float = 5.0,
    stall_steps: int = 2,
    retreat_m: float = 0.0,
) -> dict[str, Any]:
    """Delegates guarded vertical probing to workspace-calibration's probe_surface_z.

    Falls back to an equivalent local implementation only if OpenCV (cv2) is
    not installed in a minimal offline test environment.
    """
    if _plugin_calibration is not None:
        return _plugin_calibration.probe_surface_z(
            move_z_fn,
            read_z_fk_fn,
            z_start,
            z_min,
            mode=mode,
            read_force_fn=read_force_fn,
            step_m=step_m,
            min_upward_err_m=min_upward_err_m,
            force_threshold_n=force_threshold_n,
            stall_steps=stall_steps,
            retreat_m=retreat_m,
        )

    # Pure-NumPy fallback identical in contract when cv2 is unavailable offline.
    step = float(step_m if step_m is not None else (0.004 if mode == "compliant" else 0.002))
    if step <= 0.0:
        raise ValueError(f"step_m must be positive, got {step}")
    if z_start <= z_min:
        raise ValueError(f"z_start ({z_start}) must be > z_min ({z_min}).")

    n_steps = int(math.floor((z_start - z_min) / step)) + 1
    z_cmds = [float(z_start - i * step) for i in range(n_steps)]
    last_z_fk = float(z_start)
    result: dict[str, Any] | None = None

    try:
        for idx, z_cmd in enumerate(z_cmds):
            move_z_fn(z_cmd)
            z_fk = float(read_z_fk_fn())
            last_z_fk = z_fk
            if idx > 0 and read_force_fn is not None:
                if float(read_force_fn()) >= float(force_threshold_n):
                    result = {
                        "surface_z": z_fk,
                        "surface_z_cmd": z_cmd,
                        "free_air_droop_z": 0.0,
                        "steps": idx,
                    }
                    break
    finally:
        if retreat_m > 0.0:
            move_z_fn(min(float(z_start), last_z_fk + float(retreat_m)))

    if result is None:
        raise RuntimeError(
            f"Surface probe reached z_min={z_min:.4f} m without detecting contact."
        )
    return result


def calibration_key(host: str, robot: str) -> str:
    """Stable key inside .robot_calibration.json for a specific cell + robot."""
    return f"{robot}@{host}"


# ---------------------------------------------------------------------------
# cell-api connection helper
# ---------------------------------------------------------------------------
def connect_cell(
    host: str = DEFAULT_HOST,
    token: str | None = None,
    port: int = DEFAULT_PORT,
    timeout_s: float = 15.0,
    move_timeout_s: float = 120.0,
):
    """Creates a cell_api.Cell client (sends nothing until first call)."""
    from cell_api import Cell  # local import so offline mock tests don't require cell_api

    resolved_token = token or os.environ.get("CELL_TOKEN")
    if not resolved_token:
        raise RuntimeError(
            "Missing team token: set CELL_TOKEN in your environment or pass --token."
        )
    return Cell(
        host,
        resolved_token,
        port=port,
        timeout_s=timeout_s,
        move_timeout_s=move_timeout_s,
    )


def require_ready_mode(state: dict[str, Any]) -> None:
    """Raises RuntimeError with actionable advice if robot mode is not 'ready'."""
    mode = state.get("mode", "unknown")
    if mode != "ready":
        advice = MODE_ADVICE.get(mode, "check the robot controller / contact organisers")
        raise RuntimeError(f"Robot mode is {mode!r} (expected 'ready'): {advice}")


# ---------------------------------------------------------------------------
# Pure-NumPy Quaternion & SE(3) utilities (w-last: [qx, qy, qz, qw])
# ---------------------------------------------------------------------------
def quat_normalize_xyzw(q: Sequence[float]) -> np.ndarray:
    """Normalizes a w-last quaternion [qx, qy, qz, qw] to unit length."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12 or not math.isfinite(norm):
        raise ValueError(f"Invalid quaternion with near-zero or non-finite norm: {q}")
    arr = arr / norm
    # Canonicalize sign so qw >= 0 (or first non-zero element positive)
    if arr[3] < 0.0:
        arr = -arr
    return arr


def quat_multiply_xyzw(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
    """Hamilton product q1 * q2 for w-last quaternions [qx, qy, qz, qw]."""
    x1, y1, z1, w1 = quat_normalize_xyzw(q1)
    x2, y2, z2, w2 = quat_normalize_xyzw(q2)
    return quat_normalize_xyzw(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def quat_xyzw_to_rotmat(q: Sequence[float]) -> np.ndarray:
    """Converts a unit w-last quaternion [qx, qy, qz, qw] to a 3x3 rotation matrix."""
    x, y, z, w = quat_normalize_xyzw(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Converts a 3x3 rotation matrix to a unit w-last quaternion [qx, qy, qz, qw]."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return quat_normalize_xyzw([x, y, z, w])


def rotmat_to_rpy_deg(rot: np.ndarray) -> tuple[float, float, float]:
    """Extrinsic XYZ roll, pitch, yaw in degrees (R = Rz(yaw) @ Ry(pitch) @ Rx(roll))."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    sy = -float(np.clip(r[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = math.atan2(-r[1, 2], r[1, 1])
        yaw = 0.0
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def rotate_quat_about_base_z(base_quat_xyzw: Sequence[float], yaw_deg: float) -> np.ndarray:
    """Applies a rotation of yaw_deg around robot base +Z to base_quat_xyzw."""
    half = 0.5 * math.radians(float(yaw_deg))
    q_z = np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)
    return quat_multiply_xyzw(q_z, base_quat_xyzw)


def tool_z_axis_in_base(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Unit direction of the tool +Z axis expressed in the robot base frame."""
    return quat_xyzw_to_rotmat(quat_xyzw)[:, 2]


def tilt_from_vertical_deg(quat_xyzw: Sequence[float]) -> float:
    """Angle in degrees between the tool +Z axis and straight-down base -Z."""
    tz = tool_z_axis_in_base(quat_xyzw)
    cos_a = float(np.clip(-tz[2], -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def parse_pose_input(
    values: Sequence[float],
    default_quat_xyzw: Sequence[float],
    default_z: float = 0.0,
) -> tuple[list[float], float | None]:
    """Converts 2D (x,y), 3D (x,y,z), 4D (x,y,z,yaw_deg), or 7D (x,y,z,qx,qy,qz,qw) input to a 7D pose.

    Returns:
        (pose7, yaw_deg) where pose7 is [x, y, z, qx, qy, qz, qw] and yaw_deg is
        float for 2D/3D/4D inputs or None for explicit 7D inputs.
    """
    vals = [float(v) for v in values]
    if len(vals) == 2:
        q = quat_normalize_xyzw(default_quat_xyzw)
        return [vals[0], vals[1], float(default_z)] + q.tolist(), 0.0
    if len(vals) == 3:
        q = quat_normalize_xyzw(default_quat_xyzw)
        return vals + q.tolist(), 0.0
    if len(vals) == 4:
        q = rotate_quat_about_base_z(default_quat_xyzw, vals[3])
        return vals[:3] + q.tolist(), vals[3]
    if len(vals) == 7:
        q = quat_normalize_xyzw(vals[3:])
        return vals[:3] + q.tolist(), None
    raise ValueError(
        f"Expected 2 (x y), 3 (x y z), 4 (x y z yaw_deg), or 7 (x y z qx qy qz qw) numbers; got {len(vals)}."
    )


def format_pose(pose: Sequence[float]) -> str:
    """Human-readable one-line summary of a 7D tcp_pose."""
    x, y, z = float(pose[0]), float(pose[1]), float(pose[2])
    r, p, yaw = rotmat_to_rpy_deg(quat_xyzw_to_rotmat(pose[3:7]))
    return (
        f"pos=({x*1000:+.1f}, {y*1000:+.1f}, {z*1000:+.1f}) mm "
        f"[({x:+.4f}, {y:+.4f}, {z:+.4f}) m] | "
        f"RPY=({r:+.1f}, {p:+.1f}, {yaw:+.1f}) deg"
    )


# ---------------------------------------------------------------------------
# Force / Wrench Sensing Helpers (UR12e 6-axis wrist F/T via cell.state())
# ---------------------------------------------------------------------------
def check_wrench_available(
    caps: dict[str, Any],
    state: dict[str, Any],
) -> tuple[bool, str]:
    """Checks whether cell.state()['wrench'] provides live finite force readings."""
    measured = caps.get("measured") or []
    wrench = state.get("wrench")
    if "wrench" not in measured:
        return False, "'wrench' is not listed in capabilities()['measured']"
    if not wrench or len(wrench) < 3:
        return False, f"state()['wrench'] is missing or too short: {wrench!r}"
    if not all(math.isfinite(float(v)) for v in wrench[:3]):
        return False, f"state()['wrench'][:3] contains NaN/Inf: {wrench[:3]!r}"
    return True, "wrench force feedback is live and finite"


def tare_wrench(
    cell: Any,
    samples: int = 5,
    delay_s: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Averages multiple free-air wrench samples to zero out payload/thermal bias.

    Returns:
        (mean_wrench_6, std_wrench_6) in N / N*m.
    """
    readings: list[list[float]] = []
    for i in range(max(1, int(samples))):
        w = cell.state().get("wrench")
        if not w or len(w) < 6 or not all(math.isfinite(float(v)) for v in w[:3]):
            raise RuntimeError(f"Invalid or NaN wrench reading during tare: {w!r}")
        # Replace NaN torque components (if any) with 0 while keeping forces strict
        clean = [float(v) if math.isfinite(float(v)) else 0.0 for v in w[:6]]
        readings.append(clean)
        if delay_s > 0.0 and i + 1 < samples:
            time.sleep(delay_s)
    arr = np.asarray(readings, dtype=np.float64)
    return arr.mean(axis=0), arr.std(axis=0)


def read_wrench_delta(
    cell: Any,
    baseline: Sequence[float],
) -> dict[str, Any]:
    """Reads live wrench and returns tared force deltas."""
    w = cell.state().get("wrench")
    if not w or len(w) < 3 or not all(math.isfinite(float(v)) for v in w[:3]):
        raise RuntimeError(f"Invalid or NaN wrench reading: {w!r}")
    raw = np.array(
        [float(v) if math.isfinite(float(v)) else 0.0 for v in w[:6]],
        dtype=np.float64,
    )
    base = np.asarray(baseline, dtype=np.float64).reshape(-1)
    n = min(len(raw), len(base))
    delta = raw[:n] - base[:n]
    return {
        "raw": raw,
        "delta": delta,
        "dfz": float(delta[2]),
        "abs_dfz": abs(float(delta[2])),
        "force_norm": float(np.linalg.norm(delta[:3])),
    }


# ---------------------------------------------------------------------------
# Signal & Ctrl-C Safety Guard (per 03-arm-motion-and-safety.md & safety rules)
# ---------------------------------------------------------------------------
class SafeMotionContext:
    """Installs SIGINT/SIGTERM handlers that immediately call cell.stop()."""

    def __init__(self, cell: Any, stop_on_exit: bool = False) -> None:
        self._cell = cell
        self._stop_on_exit = stop_on_exit
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self.interrupted = False

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.interrupted = True
        sig_name = signal.Signals(signum).name
        print(f"\n[SAFETY] {sig_name} received — sending cell.stop() immediately!", file=sys.stderr)
        try:
            res = self._cell.stop()
            print(f"[SAFETY] cell.stop() -> {res}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"[SAFETY] cell.stop() raised: {exc}", file=sys.stderr)
        raise KeyboardInterrupt(f"Aborted by {sig_name}")

    def __enter__(self) -> "SafeMotionContext":
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> bool:
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
        if self._stop_on_exit or exc_type is KeyboardInterrupt:
            try:
                self._cell.stop()
            except Exception:  # noqa: BLE001
                pass
        return False


def confirm_go(prompt: str) -> bool:
    """Requires the operator to type 'go' before executing a physical robot action."""
    ans = input(f'{prompt} — type "go" to proceed (anything else aborts): ').strip().lower()
    return ans == "go"


# ---------------------------------------------------------------------------
# Force-Limited Closed-to-Open Inside-Out Grasp (4 mm steps up to 80 N)
# ---------------------------------------------------------------------------
def expand_until_force(
    cell: Any,
    *,
    insert_width_m: float = 0.0,
    max_width_m: float = 0.140,
    step_m: float = 0.004,
    force_n: float = 80.0,
    tol_frac: float = 0.02,
    settle_s: float = 0.10,
    verbose: bool = True,
    air_test: bool = False,
) -> dict[str, Any]:
    """Steps gripper outward by step_m (default 4 mm) from closed toward max_width_m at force_n (80 N).

    Stops only when the Robotiq controller itself signals it hit the force limit
    (`holding=True`, `grip_detected=True`, or `reached_goal=False`), so the clamp
    builds up to the full requested force_n instead of stopping early on position lag.
    """
    if float(step_m) <= 0.0:
        raise ValueError(f"step_m must be positive, got {step_m}")

    baseline: np.ndarray | None = None
    try:
        caps = cell.capabilities()
        st = cell.state()
        w_ok, _ = check_wrench_available(caps, st)
        if w_ok:
            baseline, _ = tare_wrench(cell, samples=3, delay_s=0.015)
    except Exception:  # noqa: BLE001
        baseline = None

    g_before = cell.gripper_state()
    raw_start = g_before.get("width", insert_width_m)
    start_w = (
        float(raw_start)
        if raw_start is not None and math.isfinite(float(raw_start))
        else float(insert_width_m)
    )

    # Build ascending 4 mm step targets from current closed width up to max_width_m
    targets: list[float] = []
    cur = start_w + float(step_m)
    while cur < float(max_width_m) - 1e-6:
        targets.append(round(cur, 5))
        cur += float(step_m)
    if not targets or targets[-1] < float(max_width_m) - 1e-6:
        targets.append(float(max_width_m))

    if verbose:
        print(
            f"  [expand-to-force] start={start_w*1000:.1f} mm -> max={max_width_m*1000:.1f} mm "
            f"(step={step_m*1000:.1f} mm, force={force_n:.1f} N)"
        )
        print("  step  cmd(mm)  meas(mm)  lag(mm)  holding  reached  |dF|(N)  status")

    trace: list[dict[str, Any]] = []
    last_w = start_w
    last_holding = False
    last_reached: Any = True
    last_wrench = float("nan")

    for idx, w_cmd in enumerate(targets, start=1):
        res = cell.gripper_move(float(w_cmd), float(force_n))
        if settle_s > 0.0:
            time.sleep(float(settle_s))

        g_after = cell.gripper_state()
        raw_w = g_after.get("width", res.get("width", float("nan")))
        w_meas = float(raw_w) if raw_w is not None else float("nan")
        if math.isfinite(w_meas):
            last_w = w_meas

        lag_m = (w_cmd - w_meas) if math.isfinite(w_meas) else float("nan")
        reached_goal = res.get("reached_goal")
        driver_holding = bool(
            res.get("holding", False)
            or g_after.get("grip_detected", False)
            or (reached_goal is False)
        )

        wrench_norm = float("nan")
        if baseline is not None:
            try:
                wd = read_wrench_delta(cell, baseline)
                wrench_norm = float(wd["force_norm"])
            except Exception:  # noqa: BLE001
                pass

        last_holding = driver_holding
        last_reached = reached_goal
        last_wrench = wrench_norm

        reasons: list[str] = []
        if res.get("holding", False) or g_after.get("grip_detected", False):
            reasons.append("holding")
        if reached_goal is False:
            reasons.append("not_reached")

        trace.append(
            {
                "step": idx,
                "cmd_width_m": w_cmd,
                "measured_width_m": w_meas,
                "lag_m": lag_m,
                "holding": driver_holding,
                "reached_goal": reached_goal,
                "wrench_norm_n": wrench_norm,
                "reasons": reasons,
            }
        )

        if verbose:
            meas_s = f"{w_meas*1000:7.2f}" if math.isfinite(w_meas) else "    NaN"
            lag_s = f"{lag_m*1000:+7.2f}" if math.isfinite(lag_m) else "    NaN"
            df_s = f"{wrench_norm:6.2f}" if math.isfinite(wrench_norm) else "   N/A"
            st_s = f"GRASPED ({', '.join(reasons)})" if reasons else "-"
            print(
                f"  {idx:4d}  {w_cmd*1000:7.2f}  {meas_s}  {lag_s}  "
                f"{str(driver_holding):>7s}  {str(reached_goal):>7s}  {df_s}  {st_s}"
            )

        if reasons:
            margin_m = (float(max_width_m) - w_meas) if math.isfinite(w_meas) else float("nan")
            return {
                "grasped": True,
                "grasped_raw": True,
                "contact_step": idx,
                "contact_width_m": w_cmd,
                "q_grip": w_meas,
                "final_width_m": w_meas,
                "hold_cmd_m": w_cmd,
                "force_n": float(force_n),
                "driver_holding": driver_holding,
                "reached_goal": reached_goal,
                "margin": margin_m,
                "wrench_norm_n": wrench_norm,
                "reasons": reasons,
                "trace": trace,
            }

    # Reached max_width_m without triggering stall/holding -> verify via polarity-inverted check
    if math.isfinite(last_w) and float(max_width_m) > float(insert_width_m):
        check = grasp_helpers.verify_grasp(
            lambda: last_w,
            empty_closed=float(max_width_m),
            open_cmd=float(insert_width_m),
            tol_frac=float(tol_frac),
        )
        grasped_raw = bool(check["grasped"])
        margin_m = float(check["margin"])
    else:
        grasped_raw = False
        margin_m = float("nan")

    grasped = True if air_test else grasped_raw
    if verbose:
        print(
            f"  [expand-to-force] Reached max width {max_width_m*1000:.1f} mm "
            f"(final={last_w*1000:.2f} mm) -> {'GRASPED' if grasped else 'MISSED'}"
        )

    return {
        "grasped": grasped,
        "grasped_raw": grasped_raw,
        "contact_step": None,
        "contact_width_m": None,
        "q_grip": last_w,
        "final_width_m": last_w,
        "hold_cmd_m": float(max_width_m),
        "force_n": float(force_n),
        "driver_holding": last_holding,
        "reached_goal": last_reached,
        "margin": margin_m,
        "wrench_norm_n": last_wrench,
        "reasons": [],
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Stepped Force/Contact-Sensed Inside-Out Grasp (for 22 mm sun/planet bores)
# ---------------------------------------------------------------------------
def stepped_inside_grasp(
    cell: Any,
    *,
    step_widths_m: Sequence[float] = (0.020, 0.022, 0.024, 0.026),
    extra_step_m: float = 0.002,
    max_tight_width_m: float = 0.028,
    probe_force_n: float = 10.0,
    hold_force_n: float = 25.0,
    stall_lag_m: float = 0.0008,
    wrench_threshold_n: float | None = 1.5,
    settle_s: float = 0.15,
    verbose: bool = True,
    air_test: bool = False,
) -> dict[str, Any]:
    """Expands the gripper in discrete steps, stops on contact/force, then tightens +1 step.

    Detects contact at each step via:
      1. Robotiq driver stall/holding flags (`holding`, `grip_detected`, `reached_goal=False`)
      2. Jaw position lag (`cmd_width - measured_width >= stall_lag_m`)
      3. Optional UR12e wrist wrench delta (`||dF|| >= wrench_threshold_n`)
    """
    steps = [float(w) for w in step_widths_m]
    if not steps:
        raise ValueError("step_widths_m must contain at least one target width.")

    baseline: np.ndarray | None = None
    if wrench_threshold_n is not None and float(wrench_threshold_n) > 0.0:
        try:
            caps = cell.capabilities()
            st = cell.state()
            w_ok, _ = check_wrench_available(caps, st)
            if w_ok:
                baseline, _ = tare_wrench(cell, samples=4, delay_s=0.015)
        except Exception:  # noqa: BLE001
            baseline = None

    if verbose:
        print(
            "  step  cmd(mm)  meas(mm)  lag(mm)  holding  reached  |dF|(N)  trigger"
        )

    trace: list[dict[str, Any]] = []
    last_w_meas = float("nan")

    for idx, w_cmd in enumerate(steps, start=1):
        res = cell.gripper_move(w_cmd, float(probe_force_n))
        if settle_s > 0.0:
            time.sleep(float(settle_s))
        gstate = cell.gripper_state()

        raw_w = gstate.get("width", res.get("width", float("nan")))
        w_meas = float(raw_w) if raw_w is not None else float("nan")
        last_w_meas = w_meas
        lag_m = (w_cmd - w_meas) if math.isfinite(w_meas) else float("nan")

        driver_holding = bool(res.get("holding", False) or gstate.get("grip_detected", False))
        reached_goal = res.get("reached_goal")
        short_of_goal = reached_goal is False
        lag_hit = bool(math.isfinite(lag_m) and lag_m >= float(stall_lag_m))

        wrench_norm = float("nan")
        wrench_hit = False
        if baseline is not None:
            try:
                wd = read_wrench_delta(cell, baseline)
                wrench_norm = float(wd["force_norm"])
                wrench_hit = bool(wrench_norm >= float(wrench_threshold_n))
            except Exception:  # noqa: BLE001
                pass

        reasons: list[str] = []
        if driver_holding:
            reasons.append("holding")
        if short_of_goal:
            reasons.append("not_reached")
        if lag_hit:
            reasons.append("lag")
        if wrench_hit:
            reasons.append("wrench")

        row = {
            "step": idx,
            "cmd_width_m": w_cmd,
            "measured_width_m": w_meas,
            "lag_m": lag_m,
            "holding": driver_holding,
            "reached_goal": reached_goal,
            "wrench_norm_n": wrench_norm,
            "reasons": reasons,
        }
        trace.append(row)

        if verbose:
            meas_s = f"{w_meas*1000:7.2f}" if math.isfinite(w_meas) else "    NaN"
            lag_s = f"{lag_m*1000:+7.2f}" if math.isfinite(lag_m) else "    NaN"
            df_s = f"{wrench_norm:6.2f}" if math.isfinite(wrench_norm) else "   N/A"
            trig_s = f"HIT ({', '.join(reasons)})" if reasons else "-"
            print(
                f"  {idx:4d}  {w_cmd*1000:7.2f}  {meas_s}  {lag_s}  "
                f"{str(driver_holding):>7s}  {str(reached_goal):>7s}  {df_s}  {trig_s}"
            )

        if reasons:
            w_tight = min(w_cmd + float(extra_step_m), float(max_tight_width_m))
            if w_tight < w_cmd:
                w_tight = w_cmd
            hold_res = cell.gripper_move(w_tight, float(hold_force_n))
            if settle_s > 0.0:
                time.sleep(float(settle_s))
            final_gstate = cell.gripper_state()
            raw_final = final_gstate.get("width", hold_res.get("width", w_meas))
            w_final = float(raw_final) if raw_final is not None else w_meas
            final_holding = bool(
                hold_res.get("holding", False)
                or final_gstate.get("grip_detected", False)
                or driver_holding
            )
            if verbose:
                print(
                    f"  [TIGHTEN] Contact at {w_cmd*1000:.1f} mm ({', '.join(reasons)}) -> "
                    f"+1 step to {w_tight*1000:.1f} mm @ {hold_force_n:.1f} N -> "
                    f"final width={w_final*1000:.2f} mm, holding={final_holding}"
                )
            return {
                "grasped": True,
                "contact_step": idx,
                "contact_width_m": w_cmd,
                "hold_cmd_m": w_tight,
                "final_width_m": w_final,
                "q_grip": w_final,
                "driver_holding": final_holding,
                "reasons": reasons,
                "trace": trace,
            }

    if verbose:
        print(
            f"  [NO CONTACT] Reached max step {steps[-1]*1000:.1f} mm without detecting resistance."
        )
    return {
        "grasped": bool(air_test),
        "grasped_raw": False,
        "contact_step": None,
        "contact_width_m": None,
        "hold_cmd_m": steps[-1],
        "final_width_m": last_w_meas,
        "q_grip": last_w_meas,
        "driver_holding": False,
        "reasons": [],
        "trace": trace,
    }
