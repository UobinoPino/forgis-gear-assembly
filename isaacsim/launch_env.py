#!/usr/bin/env python3
"""Launch the UR12e + Robotiq 2F-140 Isaac Sim environment.

Examples:
    # Interactive GUI (from Isaac Sim's python.sh or an Isaac Sim Python env):
    ./python.sh isaacsim/launch_env.py

    # Headless smoke test + save assembled USD stage:
    ./python.sh isaacsim/launch_env.py --headless --steps 60 --save-usd isaacsim/scenes/ur12e_robotiq_2f140_env.usd

    # Custom plateau gap or local USD assets:
    ./python.sh isaacsim/launch_env.py --plateau-y-gap 0.02 --ur-usd /path/to/ur12e.usd
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys
from typing import Sequence

# Ensure this folder is importable while never shadowing NVIDIA's `isaacsim` package.
_THIS_DIR = pathlib.Path(__file__).resolve().parent


def _sanitize_sys_path() -> None:
    this_resolved = _THIS_DIR.resolve()
    cleaned: list[str] = []
    for entry in sys.path:
        base = pathlib.Path(entry if entry else os.getcwd()).resolve()
        try:
            if (base / "isaacsim").resolve() == this_resolved:
                continue
        except OSError:
            pass
        cleaned.append(entry)
    sys.path[:] = cleaned
    if str(this_resolved) not in sys.path:
        sys.path.insert(0, str(this_resolved))


_sanitize_sys_path()

from env_config import BasePlateSpec, EnvConfig, PlateauSpec, RobotSpec  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create and launch the UR12e + Robotiq 2F-140 environment in NVIDIA Isaac Sim."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Isaac Sim without GUI (useful on headless GPU servers or CI).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Number of physics steps to execute before exiting (0 = run until window closes).",
    )
    parser.add_argument(
        "--save-usd",
        type=str,
        default=None,
        help="Optional output path to save the assembled USD stage (e.g. isaacsim/scenes/ur12e_env.usd).",
    )
    parser.add_argument(
        "--ur-usd",
        type=str,
        default=None,
        help="Optional override USD path/URL for the UR12e / UR10e arm.",
    )
    parser.add_argument(
        "--gripper-usd",
        type=str,
        default=None,
        help="Optional override USD path/URL for the Robotiq 2F-140 gripper.",
    )
    parser.add_argument(
        "--robot-yaw-deg",
        type=float,
        default=0.0,
        help="Rotation of the UR12e base around +Z in degrees (default: 0.0).",
    )
    parser.add_argument(
        "--gripper-offset",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="Extra XYZ translation offset (m) from UR tool flange to Robotiq base link.",
    )
    parser.add_argument(
        "--gripper-euler-deg",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("ROLL", "PITCH", "YAW"),
        help="Extra XYZ Euler rotation (deg) from UR tool flange to Robotiq base link.",
    )
    parser.add_argument(
        "--plateau-y-gap",
        type=float,
        default=0.0,
        help="Gap (m) in +Y between the 0.4m base plate edge (y=+0.2m) and the 2m plateau (default: 0.0).",
    )
    parser.add_argument(
        "--plateau-thickness",
        type=float,
        default=0.025,
        help="Thickness (m) of the 2m x 2m plateau (top remains fixed at z=+0.005 m; default: 0.025).",
    )
    parser.add_argument(
        "--no-ground-plane",
        action="store_true",
        help="Do not spawn the background ground plane underneath the base plate and plateau.",
    )
    parser.add_argument(
        "--no-axis-gizmo",
        action="store_true",
        help="Hide the visual XYZ origin axes gizmo at (0, 0, 0).",
    )
    parser.add_argument(
        "--print-config-only",
        action="store_true",
        help="Validate and print the geometric configuration without launching Isaac Sim.",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> EnvConfig:
    base_plate = BasePlateSpec()
    plateau = PlateauSpec(
        thickness_z=args.plateau_thickness,
        y_start=base_plate.bounds_y[1],
        y_gap=args.plateau_y_gap,
    )
    robot = RobotSpec(
        base_yaw_deg=args.robot_yaw_deg,
        ur_usd_override=args.ur_usd,
        gripper_usd_override=args.gripper_usd,
        gripper_offset_xyz=tuple(args.gripper_offset),
        gripper_euler_deg=tuple(args.gripper_euler_deg),
    )
    cfg = EnvConfig(
        base_plate=base_plate,
        plateau=plateau,
        robot=robot,
        add_ground_plane=not args.no_ground_plane,
        show_origin_axes=not args.no_axis_gizmo,
    )
    cfg.validate()
    return cfg


def _start_simulation_app(headless: bool):
    _sanitize_sys_path()
    try:
        from isaacsim import SimulationApp
    except ImportError:
        try:
            from omni.isaac.kit import SimulationApp  # type: ignore[no-redef]
        except ImportError as exc:
            raise SystemExit(
                "NVIDIA Isaac Sim is not installed in this Python interpreter.\n"
                "Run this script using Isaac Sim's Python environment, e.g.:\n"
                "  /path/to/isaac-sim/python.sh isaacsim/launch_env.py\n"
                "or in a Python 3.10/3.11 venv with `pip install isaacsim`."
            ) from exc
    return SimulationApp({"headless": headless})


def _enable_assembler_extension() -> None:
    for mod_name, ext_name in (
        ("isaacsim.core.utils.extensions", "isaacsim.robot_setup.assembler"),
        ("omni.isaac.core.utils.extensions", "omni.isaac.robot_assembler"),
    ):
        try:
            mod = __import__(mod_name, fromlist=["enable_extension"])
            mod.enable_extension(ext_name)
            return
        except Exception:
            continue


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    config = build_config_from_args(args)

    if args.print_config_only:
        print(config.format_summary())
        return 0

    simulation_app = _start_simulation_app(headless=args.headless)
    try:
        _enable_assembler_extension()
        from ur12e_env import UR12eRobotiqEnv

        env = UR12eRobotiqEnv(config=config).build()

        if args.save_usd:
            env.save_stage(args.save_usd)

        if args.steps > 0:
            for _ in range(args.steps):
                if not simulation_app.is_running():
                    break
                env.step(render=not args.headless)
        elif not args.headless:
            while simulation_app.is_running():
                env.step(render=True)
        else:
            # Headless with --steps 0: run a brief 10-step settle check
            for _ in range(10):
                env.step(render=False)
    finally:
        simulation_app.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
