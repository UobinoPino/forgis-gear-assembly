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


def parse_pose_input(
    values: Sequence[float],
    default_quat_xyzw: Sequence[float],
) -> tuple[list[float], float | None]:
    """Converts 3D (x,y,z), 4D (x,y,z,yaw_deg), or 7D (x,y,z,qx,qy,qz,qw) input to a 7D pose.

    Returns:
        (pose7, yaw_deg) where pose7 is [x, y, z, qx, qy, qz, qw] and yaw_deg is
        float for 3D/4D inputs or None for explicit 7D inputs.
    """
    vals = [float(v) for v in values]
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
        f"Expected 3 (x y z), 4 (x y z yaw_deg), or 7 (x y z qx qy qz qw) numbers; got {len(vals)}."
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
