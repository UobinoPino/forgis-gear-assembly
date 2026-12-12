"""Offline unit tests verifying the UR12e + Robotiq 2F-140 Isaac Sim environment.

Runnable via either:
    python3 -m unittest isaacsim/test_geometry.py -v
    pytest isaacsim/test_geometry.py -v
"""

from __future__ import annotations

import math
import pathlib
import sys
import unittest
from unittest import mock

_ISAACSIM_DIR = pathlib.Path(__file__).resolve().parent
if str(_ISAACSIM_DIR) not in sys.path:
    sys.path.insert(0, str(_ISAACSIM_DIR))

from env_config import EnvConfig, PlateauSpec, RobotSpec, yaw_deg_to_quat_wxyz
from launch_env import build_config_from_args, parse_args
from ur12e_env import UR12eRobotiqEnv, sanitize_sys_path_for_isaacsim


class TestEnvironmentGeometry(unittest.TestCase):
    def test_default_geometry_matches_user_specification(self) -> None:
        cfg = EnvConfig()
        cfg.validate()

        # 1. Origin (0, 0, 0) is at the robot base
        self.assertEqual(cfg.robot.base_position, (0.0, 0.0, 0.0))
        for a, b in zip(cfg.robot.base_orientation_wxyz, (1.0, 0.0, 0.0, 0.0)):
            self.assertAlmostEqual(a, b, places=9)

        # 2. Robot sits at the center of a 0.4m x 0.4m square, 20 mm thick
        bp = cfg.base_plate
        for a, b in zip(bp.scale, (0.40, 0.40, 0.020)):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(bp.center, (0.0, 0.0, -0.010)):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(bp.bounds_x[0], -0.20, places=9)
        self.assertAlmostEqual(bp.bounds_x[1], 0.20, places=9)
        self.assertAlmostEqual(bp.bounds_y[0], -0.20, places=9)
        self.assertAlmostEqual(bp.bounds_y[1], 0.20, places=9)
        self.assertAlmostEqual(bp.top_z, 0.000, places=9)
        self.assertAlmostEqual(bp.bottom_z, -0.020, places=9)

        # 3. Plateau in +Y direction, 2m x 2m, centered in X, 5 mm higher than robot base
        pl = cfg.plateau
        self.assertAlmostEqual(pl.size_x, 2.00, places=9)
        self.assertAlmostEqual(pl.size_y, 2.00, places=9)
        self.assertAlmostEqual(pl.center_x, 0.0, places=9)
        self.assertAlmostEqual(pl.bounds_x[0], -1.00, places=9)
        self.assertAlmostEqual(pl.bounds_x[1], 1.00, places=9)
        self.assertAlmostEqual(pl.bounds_y[0], 0.20, places=9)
        self.assertAlmostEqual(pl.bounds_y[1], 2.20, places=9)
        for a, b in zip(pl.center, (0.0, 1.20, -0.0075)):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(pl.top_z, 0.005, places=9)
        self.assertAlmostEqual(pl.top_z - cfg.robot.base_position[2], 0.005, places=9)
        self.assertAlmostEqual(pl.bottom_z, -0.020, places=9)

        # 4. No overlap between base plate and plateau; ground plane flush underneath
        self.assertGreaterEqual(pl.y_min, bp.bounds_y[1])
        self.assertAlmostEqual(cfg.resolved_ground_z, -0.020, places=9)

    def test_validation_rejects_overlap_between_base_plate_and_plateau(self) -> None:
        cfg = EnvConfig(plateau=PlateauSpec(y_start=0.10))
        with self.assertRaisesRegex(ValueError, "overlaps base plate"):
            cfg.validate()

    def test_validation_rejects_robot_floating_above_base_plate(self) -> None:
        cfg = EnvConfig(robot=RobotSpec(base_position=(0.0, 0.0, 0.05)))
        with self.assertRaisesRegex(ValueError, "must rest on"):
            cfg.validate()

    def test_cli_args_build_valid_config(self) -> None:
        args = parse_args(["--plateau-y-gap", "0.05", "--plateau-thickness", "0.04", "--robot-yaw-deg", "90"])
        cfg = build_config_from_args(args)
        self.assertAlmostEqual(cfg.plateau.y_min, 0.25, places=9)
        self.assertAlmostEqual(cfg.plateau.y_max, 2.25, places=9)
        self.assertAlmostEqual(cfg.plateau.top_z, 0.005, places=9)
        self.assertAlmostEqual(cfg.plateau.bottom_z, -0.035, places=9)
        self.assertAlmostEqual(cfg.resolved_ground_z, -0.035, places=9)
        expected_q = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
        for a, b in zip(cfg.robot.base_orientation_wxyz, expected_q):
            self.assertAlmostEqual(a, b, places=9)
        self.assertEqual(cfg.robot.base_orientation_wxyz, yaw_deg_to_quat_wxyz(90.0))

    def test_sys_path_sanitization_prevents_isaacsim_package_shadowing(self) -> None:
        repo_root = str(_ISAACSIM_DIR.parent)
        fake_site_packages = "/opt/isaacsim/site-packages"
        test_path = [repo_root, "", fake_site_packages]
        cleaned = sanitize_sys_path_for_isaacsim(test_path)
        self.assertNotIn(repo_root, cleaned)
        self.assertIn(fake_site_packages, cleaned)
        self.assertIn(str(_ISAACSIM_DIR), cleaned)


class TestBuilderWithMockedIsaacSim(unittest.TestCase):
    def test_build_places_base_plate_plateau_and_assembles_gripper(self) -> None:
        """Smoke test UR12eRobotiqEnv.build() with mocked Isaac Sim / USD APIs."""
        added_objects: dict[str, dict] = {}
        assembled_calls: list[dict] = []

        class FakePrim:
            def __init__(self, path: str, children: list["FakePrim"] | None = None) -> None:
                self._path = path
                self._children = children or []
                self._vsets = mock.MagicMock()
                self._vsets.GetNames.return_value = []

            def GetPath(self) -> str:
                return self._path

            def GetName(self) -> str:
                return self._path.rsplit("/", 1)[-1]

            def IsValid(self) -> bool:
                return True

            def GetChildren(self) -> list["FakePrim"]:
                return self._children

            def GetVariantSets(self):
                return self._vsets

            def HasAPI(self, _api) -> bool:
                return False

        tool0_prim = FakePrim("/World/UR12e/wrist_3_link/tool0")
        wrist_prim = FakePrim("/World/UR12e/wrist_3_link", [tool0_prim])
        ur_prim = FakePrim("/World/UR12e", [wrist_prim])
        gripper_base_prim = FakePrim("/World/Robotiq_2F_140/robotiq_arg2f_base_link")
        gripper_root_prim = FakePrim("/World/Robotiq_2F_140", [gripper_base_prim])
        prims = {
            "/World/UR12e": ur_prim,
            "/World/Robotiq_2F_140": gripper_root_prim,
            "/World/Environment/BasePlate": FakePrim("/World/Environment/BasePlate"),
            "/World/Environment/Plateau": FakePrim("/World/Environment/Plateau"),
        }

        stage = mock.MagicMock()
        stage.GetPrimAtPath.side_effect = lambda p: prims.get(str(p), FakePrim(str(p)))

        omni_usd = mock.MagicMock()
        omni_usd.get_context.return_value.get_stage.return_value = stage

        omni_client = mock.MagicMock()
        omni_client.Result.OK = "OK"
        omni_client.stat.side_effect = lambda url: (
            ("OK", None)
            if ("ur10e/ur10e.usd" in url or "Robotiq_2F_140_physics_edit.usd" in url)
            else ("ERR", None)
        )

        class FakeScene:
            def add_default_ground_plane(self, **kwargs):
                added_objects["GroundPlane"] = kwargs

            def add(self, obj):
                if isinstance(obj, dict) and "prim_path" in obj:
                    added_objects[obj["prim_path"]] = obj
                return obj

        class FakeWorld:
            def __init__(self, **_kwargs):
                self.scene = FakeScene()

            def reset(self):
                pass

            def step(self, render=True):
                pass

        def fake_fixed_cuboid(**kwargs):
            return kwargs

        def fake_visual_cuboid(**kwargs):
            return kwargs

        class FakeArticulation:
            def __init__(self, prim_path: str, name: str):
                self.prim_path = prim_path
                self.name = name
                self.dof_names = [
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                    "finger_joint",
                ]
                self.positions = [0.0] * len(self.dof_names)

            def get_joint_positions(self):
                return self.positions

            def set_joint_positions(self, pos):
                self.positions = list(pos)

            def set_joints_default_state(self, positions):
                self.default_positions = list(positions)

        class FakeRobotAssembler:
            def assemble_articulations(self, **kwargs):
                assembled_calls.append(kwargs)
                return mock.MagicMock()

        # Mock Gf/UsdGeom transform helpers
        fake_mat = mock.MagicMock()
        fake_mat.GetInverse.return_value = fake_mat
        fake_mat.__mul__.return_value = fake_mat
        fake_mat.ExtractTranslation.return_value = (0.0, 0.0, 0.0)
        fake_quat = mock.MagicMock()
        fake_quat.GetReal.return_value = 1.0
        fake_quat.GetImaginary.return_value = (0.0, 0.0, 0.0)
        fake_mat.ExtractRotationQuat.return_value = fake_quat

        usd_geom = mock.MagicMock()
        usd_geom.XformCache.return_value.GetLocalToWorldTransform.return_value = fake_mat

        fake_isaac = {
            "carb": mock.MagicMock(),
            "omni_client": omni_client,
            "omni_usd": omni_usd,
            "Gf": mock.MagicMock(),
            "PhysxSchema": mock.MagicMock(),
            "Sdf": mock.MagicMock(),
            "Usd": mock.MagicMock(),
            "UsdGeom": usd_geom,
            "UsdLux": mock.MagicMock(),
            "UsdPhysics": mock.MagicMock(),
            "UsdShade": mock.MagicMock(),
            "World": FakeWorld,
            "FixedCuboid": fake_fixed_cuboid,
            "VisualCuboid": fake_visual_cuboid,
            "Articulation": FakeArticulation,
            "add_reference_to_stage": mock.MagicMock(),
            "get_assets_root_path": lambda: "https://assets.example/Isaac/5.0",
            "set_camera_view": mock.MagicMock(),
            "RobotAssembler": FakeRobotAssembler,
        }

        with mock.patch("ur12e_env._import_isaac_modules", return_value=fake_isaac):
            env = UR12eRobotiqEnv().build()

        self.assertEqual(env.ur_usd_url, "https://assets.example/Isaac/5.0/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd")
        self.assertEqual(
            env.gripper_usd_url,
            "https://assets.example/Isaac/5.0/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd",
        )

        # Verify BasePlate FixedCuboid geometry
        bp = added_objects["/World/Environment/BasePlate"]
        self.assertEqual(bp["size"], 1.0)
        self.assertEqual(list(bp["position"]), [0.0, 0.0, -0.01])
        self.assertEqual(list(bp["scale"]), [0.4, 0.4, 0.02])

        # Verify Plateau FixedCuboid geometry
        pl = added_objects["/World/Environment/Plateau"]
        self.assertEqual(pl["size"], 1.0)
        self.assertAlmostEqual(float(pl["position"][0]), 0.0, places=9)
        self.assertAlmostEqual(float(pl["position"][1]), 1.2, places=9)
        self.assertAlmostEqual(float(pl["position"][2]), -0.0075, places=9)
        self.assertEqual(list(pl["scale"]), [2.0, 2.0, 0.025])

        # Verify GroundPlane flush at z = -0.020 m
        self.assertAlmostEqual(added_objects["GroundPlane"]["z_position"], -0.020, places=9)

        # Verify Robotiq 2F-140 assembly onto wrist_3_link as single articulation
        self.assertEqual(len(assembled_calls), 1)
        call = assembled_calls[0]
        self.assertEqual(call["base_robot_path"], "/World/UR12e")
        self.assertEqual(call["attach_robot_path"], "/World/Robotiq_2F_140")
        self.assertEqual(call["base_robot_mount_frame"], "/wrist_3_link")
        self.assertEqual(call["attach_robot_mount_frame"], "/robotiq_arg2f_base_link")
        self.assertTrue(call["single_robot"])
        self.assertTrue(call["mask_all_collisions"])


if __name__ == "__main__":
    unittest.main()
