"""Geometric configuration and validation for the UR12e + Robotiq 2F-140 Isaac Sim environment.

Coordinate convention (world frame, right-handed, Z-up, units in meters):
- Origin (0, 0, 0): center of the UR12e robot base (bottom mounting face of base_link).
- +X: right (lateral axis).
- +Y: forward toward the 2m x 2m worktable (plateau).
- +Z: upward.

Geometry summary:
- Base plate (carré de base): 0.40 m x 0.40 m x 0.020 m (20 mm thick), centered under the robot
  with its top surface at z = 0.000 m and bottom surface at z = -0.020 m.
- Plateau (plan de travail): 2.00 m x 2.00 m, centered in X (x in [-1.0, +1.0]), located in the
  +Y direction starting at the +Y edge of the base plate (y_min = +0.20 m + y_gap,
  y_max = +2.20 m + y_gap), with its top surface at z = +0.005 m (5 mm above robot base).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Tuple


# Candidate NVIDIA Isaac Sim Nucleus / S3 relative paths (probed in order at runtime).
# Note: Universal Robots UR12e is mechanically and kinematically identical to UR10e
# (same 1300 mm reach, Ø190 mm base, and DH parameters; UR rebranded the 12.5 kg UR10e as UR12e).
DEFAULT_UR12E_USD_CANDIDATES: Tuple[str, ...] = (
    "/Isaac/Robots/UniversalRobots/ur12e/ur12e.usd",
    "/Isaac/Robots/UniversalRobots/UR12e/ur12e.usd",
    "/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd",
    "/Isaac/Robots/UniversalRobots/UR10e/ur10e.usd",
)

DEFAULT_ROBOTIQ_2F140_USD_CANDIDATES: Tuple[str, ...] = (
    "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd",
    "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_config.usd",
    "/Isaac/Robots/Robotiq/2F-140/2f140_instanceable.usd",
    "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140.usd",
    "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_base.usd",
)

# Default ready/park joint angles (rad) facing the +Y plateau (from calibrated cell pose).
DEFAULT_UR12E_INIT_JOINTS_RAD: Tuple[float, ...] = (
    1.5708,   # shoulder_pan_joint  (+90 deg -> facing +Y plateau)
    -1.5708,  # shoulder_lift_joint (-90 deg)
    -1.5708,  # elbow_joint         (-90 deg)
    -1.5708,  # wrist_1_joint       (-90 deg -> tool pointing straight down -Z)
    1.5708,   # wrist_2_joint       (+90 deg)
    0.0,      # wrist_3_joint
)


def yaw_deg_to_quat_wxyz(yaw_deg: float) -> Tuple[float, float, float, float]:
    """Convert a rotation around +Z (degrees) to a unit quaternion (w, x, y, z)."""
    half = math.radians(yaw_deg) * 0.5
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def euler_xyz_deg_to_quat_wxyz(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> Tuple[float, float, float, float]:
    """Convert intrinsic/extrinsic XYZ Euler angles (degrees) to a unit quaternion (w, x, y, z)."""
    rx = math.radians(roll_deg) * 0.5
    ry = math.radians(pitch_deg) * 0.5
    rz = math.radians(yaw_deg) * 0.5
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return (w, x, y, z)


@dataclasses.dataclass(frozen=True)
class BasePlateSpec:
    """Square mounting plate under the robot base (top surface at z = 0)."""

    size_x: float = 0.40       # 0.4 m
    size_y: float = 0.40       # 0.4 m
    thickness_z: float = 0.020  # 20 mm
    top_z: float = 0.000       # robot base sits at (0, 0, 0)
    color_rgb: Tuple[float, float, float] = (0.22, 0.24, 0.27)

    @property
    def bottom_z(self) -> float:
        return self.top_z - self.thickness_z

    @property
    def center(self) -> Tuple[float, float, float]:
        return (0.0, 0.0, self.top_z - 0.5 * self.thickness_z)

    @property
    def scale(self) -> Tuple[float, float, float]:
        return (self.size_x, self.size_y, self.thickness_z)

    @property
    def bounds_x(self) -> Tuple[float, float]:
        return (-0.5 * self.size_x, 0.5 * self.size_x)

    @property
    def bounds_y(self) -> Tuple[float, float]:
        return (-0.5 * self.size_y, 0.5 * self.size_y)

    @property
    def bounds_z(self) -> Tuple[float, float]:
        return (self.bottom_z, self.top_z)


@dataclasses.dataclass(frozen=True)
class PlateauSpec:
    """2m x 2m worktable in the +Y direction, 5 mm higher than the robot base."""

    size_x: float = 2.00        # 2.0 m
    size_y: float = 2.00        # 2.0 m
    top_z: float = 0.005        # +5 mm above robot base (z = 0)
    thickness_z: float = 0.025  # 25 mm -> bottom flush with base plate at z = -0.020 m
    y_start: float = 0.200      # starts at +Y edge of the 0.40 m base plate (x/y in [-0.2, +0.2])
    y_gap: float = 0.000        # optional physical gap between base plate and plateau
    center_x: float = 0.000     # centered in X
    color_rgb: Tuple[float, float, float] = (0.72, 0.74, 0.76)

    @property
    def y_min(self) -> float:
        return self.y_start + self.y_gap

    @property
    def y_max(self) -> float:
        return self.y_min + self.size_y

    @property
    def bottom_z(self) -> float:
        return self.top_z - self.thickness_z

    @property
    def center(self) -> Tuple[float, float, float]:
        return (
            self.center_x,
            self.y_min + 0.5 * self.size_y,
            self.top_z - 0.5 * self.thickness_z,
        )

    @property
    def scale(self) -> Tuple[float, float, float]:
        return (self.size_x, self.size_y, self.thickness_z)

    @property
    def bounds_x(self) -> Tuple[float, float]:
        return (self.center_x - 0.5 * self.size_x, self.center_x + 0.5 * self.size_x)

    @property
    def bounds_y(self) -> Tuple[float, float]:
        return (self.y_min, self.y_max)

    @property
    def bounds_z(self) -> Tuple[float, float]:
        return (self.bottom_z, self.top_z)


@dataclasses.dataclass(frozen=True)
class RobotSpec:
    """UR12e robot + Robotiq 2F-140 gripper configuration."""

    prim_path: str = "/World/UR12e"
    gripper_prim_path: str = "/World/Robotiq_2F_140"
    base_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_yaw_deg: float = 0.0
    ur_usd_override: str | None = None
    gripper_usd_override: str | None = None
    # Extra user-adjustable mount offset/rotation between UR tool flange and Robotiq base link
    gripper_offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper_euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    init_arm_joints_rad: Tuple[float, ...] = DEFAULT_UR12E_INIT_JOINTS_RAD
    # PhysX solver iterations tuned for stable Robotiq 2F-140 linkage simulation
    solver_position_iterations: int = 64
    solver_velocity_iterations: int = 4

    @property
    def base_orientation_wxyz(self) -> Tuple[float, float, float, float]:
        return yaw_deg_to_quat_wxyz(self.base_yaw_deg)

    @property
    def gripper_extra_quat_wxyz(self) -> Tuple[float, float, float, float]:
        return euler_xyz_deg_to_quat_wxyz(*self.gripper_euler_deg)


@dataclasses.dataclass(frozen=True)
class EnvConfig:
    """Complete environment specification for the UR12e + Robotiq 2F-140 cell."""

    base_plate: BasePlateSpec = dataclasses.field(default_factory=BasePlateSpec)
    plateau: PlateauSpec = dataclasses.field(default_factory=PlateauSpec)
    robot: RobotSpec = dataclasses.field(default_factory=RobotSpec)
    add_ground_plane: bool = True
    ground_plane_z: float | None = None  # None -> automatically flush with min(base_plate.bottom_z, plateau.bottom_z)
    show_origin_axes: bool = True
    physics_dt: float = 1.0 / 120.0
    rendering_dt: float = 1.0 / 60.0

    @property
    def resolved_ground_z(self) -> float:
        if self.ground_plane_z is not None:
            return self.ground_plane_z
        return min(self.base_plate.bottom_z, self.plateau.bottom_z)

    def validate(self) -> None:
        """Raise ValueError if any geometric invariant is violated."""
        if self.base_plate.size_x <= 0 or self.base_plate.size_y <= 0 or self.base_plate.thickness_z <= 0:
            raise ValueError("Base plate dimensions must be strictly positive.")
        if self.plateau.size_x <= 0 or self.plateau.size_y <= 0 or self.plateau.thickness_z <= 0:
            raise ValueError("Plateau dimensions must be strictly positive.")
        if self.plateau.y_min < self.base_plate.bounds_y[1] - 1e-9:
            raise ValueError(
                f"Plateau y_min ({self.plateau.y_min:.4f} m) overlaps base plate "
                f"y_max ({self.base_plate.bounds_y[1]:.4f} m)."
            )
        if abs(self.robot.base_position[2] - self.base_plate.top_z) > 1e-9:
            raise ValueError(
                f"Robot base Z ({self.robot.base_position[2]:.4f} m) must rest on "
                f"base plate top Z ({self.base_plate.top_z:.4f} m)."
            )
        if self.resolved_ground_z > min(self.base_plate.bottom_z, self.plateau.bottom_z) + 1e-9:
            raise ValueError(
                f"Ground plane Z ({self.resolved_ground_z:.4f} m) intersects base plate or plateau."
            )

    def format_summary(self) -> str:
        """Return a human-readable summary of the environment geometry."""
        bp = self.base_plate
        pl = self.plateau
        rb = self.robot

        def _f3(v: Tuple[float, float, float]) -> str:
            return f"({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})"

        def _f2(v: Tuple[float, float]) -> str:
            return f"[{v[0]:.4f}, {v[1]:.4f}]"

        return (
            "=== UR12e + Robotiq 2F-140 Isaac Sim Environment ===\n"
            f"  Robot base (origin) : pos={_f3(rb.base_position)} m, yaw={rb.base_yaw_deg:.1f} deg\n"
            f"  Base plate (square) : size={_f3(bp.scale)} m, center={_f3(bp.center)} m\n"
            f"                        X={_f2(bp.bounds_x)}, Y={_f2(bp.bounds_y)}, Z={_f2(bp.bounds_z)}\n"
            f"  Plateau (+Y table)  : size={_f3(pl.scale)} m, center={_f3(pl.center)} m\n"
            f"                        X={_f2(pl.bounds_x)}, Y={_f2(pl.bounds_y)}, Z={_f2(pl.bounds_z)}\n"
            f"  Height diff (plat-rb): {(pl.top_z - rb.base_position[2]) * 1000.0:+.1f} mm\n"
            f"  Ground plane Z      : {self.resolved_ground_z:.4f} m\n"
            "===================================================="
        )
