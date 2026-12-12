"""Isaac Sim scene builder for a UR12e manipulator with a Robotiq 2F-140 gripper.

This module must be imported *after* ``SimulationApp`` has been instantiated when
running standalone scripts, or directly inside an active Isaac Sim session.

Import-shadowing note:
Because this folder is named ``isaacsim/``, :func:`sanitize_sys_path_for_isaacsim`
removes the parent repository root from the front of ``sys.path`` before importing
NVIDIA's ``isaacsim`` package so the local folder never shadows it.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
from typing import Any, Sequence, Tuple

import numpy as np

# Ensure sibling modules in this folder (env_config.py) are directly importable
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from env_config import (  # noqa: E402
    DEFAULT_ROBOTIQ_2F140_USD_CANDIDATES,
    DEFAULT_UR12E_USD_CANDIDATES,
    EnvConfig,
)

LOGGER = logging.getLogger("ur12e_isaacsim_env")


def sanitize_sys_path_for_isaacsim(sys_path: list[str] | None = None) -> list[str]:
    """Prevent the local ``<repo>/isaacsim`` folder from shadowing NVIDIA's ``isaacsim`` package.

    Any ``sys.path`` entry whose ``isaacsim`` subdirectory resolves to ``_THIS_DIR``
    is removed from ``sys.path`` so ``import isaacsim`` resolves to NVIDIA's installed
    package instead of this workspace directory.
    """
    target_path = sys.path if sys_path is None else sys_path
    this_resolved = _THIS_DIR.resolve()
    cleaned: list[str] = []
    for entry in target_path:
        candidate_base = pathlib.Path(entry if entry else os.getcwd()).resolve()
        try:
            shadow_dir = (candidate_base / "isaacsim").resolve()
        except OSError:
            shadow_dir = None
        if shadow_dir == this_resolved:
            continue
        cleaned.append(entry)
    target_path[:] = cleaned
    if str(this_resolved) not in target_path:
        target_path.insert(0, str(this_resolved))
    return target_path


# ---------------------------------------------------------------------------
# Isaac Sim 4.5/5.x + legacy 4.2 compatibility imports (loaded lazily after SimulationApp)
# ---------------------------------------------------------------------------

def _import_isaac_modules() -> dict[str, Any]:
    """Import Isaac Sim / USD modules with automatic 4.5+/5.x -> 4.2 fallback."""
    sanitize_sys_path_for_isaacsim()

    import carb
    import omni.client
    import omni.usd
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    # World & Objects
    try:
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
        from isaacsim.core.prims import SingleArticulation as ArticulationCls
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.storage.native import get_assets_root_path
    except ImportError:
        from omni.isaac.core import World  # type: ignore[no-redef]
        from omni.isaac.core.articulations import Articulation as ArticulationCls  # type: ignore[no-redef]
        from omni.isaac.core.objects import FixedCuboid, VisualCuboid  # type: ignore[no-redef]
        from omni.isaac.core.utils.nucleus import get_assets_root_path  # type: ignore[no-redef]
        from omni.isaac.core.utils.stage import add_reference_to_stage  # type: ignore[no-redef]

    # Optional viewport camera helper
    set_camera_view = None
    for mod_name in ("isaacsim.core.utils.viewports", "omni.isaac.core.utils.viewports"):
        try:
            mod = __import__(mod_name, fromlist=["set_camera_view"])
            set_camera_view = getattr(mod, "set_camera_view", None)
            if set_camera_view is not None:
                break
        except ImportError:
            continue

    # Optional RobotAssembler
    robot_assembler_cls = None
    for mod_name in ("isaacsim.robot_setup.assembler", "omni.isaac.robot_assembler"):
        try:
            mod = __import__(mod_name, fromlist=["RobotAssembler"])
            robot_assembler_cls = getattr(mod, "RobotAssembler", None)
            if robot_assembler_cls is not None:
                break
        except ImportError:
            continue

    return {
        "carb": carb,
        "omni_client": omni.client,
        "omni_usd": omni.usd,
        "Gf": Gf,
        "PhysxSchema": PhysxSchema,
        "Sdf": Sdf,
        "Usd": Usd,
        "UsdGeom": UsdGeom,
        "UsdLux": UsdLux,
        "UsdPhysics": UsdPhysics,
        "UsdShade": UsdShade,
        "World": World,
        "FixedCuboid": FixedCuboid,
        "VisualCuboid": VisualCuboid,
        "Articulation": ArticulationCls,
        "add_reference_to_stage": add_reference_to_stage,
        "get_assets_root_path": get_assets_root_path,
        "set_camera_view": set_camera_view,
        "RobotAssembler": robot_assembler_cls,
    }


def _url_exists(omni_client: Any, url: str) -> bool:
    """Return True if a local file path or Omniverse/S3 URL exists."""
    if os.path.isfile(url):
        return True
    try:
        result, _ = omni_client.stat(url)
        return result == omni_client.Result.OK
    except Exception:
        return False


def resolve_asset_url(
    isaac: dict[str, Any],
    override: str | None,
    relative_candidates: Sequence[str],
    label: str,
) -> str:
    """Resolve an asset USD URL from a user override or Isaac Sim's official asset root."""
    omni_client = isaac["omni_client"]
    if override:
        expanded = os.path.abspath(os.path.expanduser(override)) if "://" not in override else override
        if _url_exists(omni_client, expanded):
            LOGGER.info("Using %s override asset: %s", label, expanded)
            return expanded
        LOGGER.warning("Override %s asset could not be stat'd (%s); attempting to load anyway.", label, expanded)
        return expanded

    assets_root = isaac["get_assets_root_path"]()
    if not assets_root:
        raise RuntimeError(
            f"Could not find Isaac Sim assets root path to load {label}. "
            "Verify your Nucleus / S3 asset configuration or pass --ur-usd / --gripper-usd."
        )

    assets_root = assets_root.rstrip("/")
    probed: list[str] = []
    for rel in relative_candidates:
        url = f"{assets_root}/{rel.lstrip('/')}"
        probed.append(url)
        if _url_exists(omni_client, url):
            LOGGER.info("Resolved %s asset: %s", label, url)
            return url

    raise FileNotFoundError(
        f"Could not locate {label} USD asset under '{assets_root}'. Tried:\n  - "
        + "\n  - ".join(probed)
        + "\nPass a local/custom USD path via --ur-usd or --gripper-usd."
    )


def _find_descendant_prim_by_name(stage: Any, root_path: str, candidate_names: Sequence[str]) -> Any | None:
    """Search under ``root_path`` for the first prim whose name matches any name in ``candidate_names``."""
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return None
    name_to_prim: dict[str, Any] = {}
    stack = [root]
    while stack:
        prim = stack.pop()
        pname = prim.GetName()
        if pname not in name_to_prim:
            name_to_prim[pname] = prim
        stack.extend(prim.GetChildren())
    for target in candidate_names:
        if target in name_to_prim:
            return name_to_prim[target]
    return None


def _create_pbr_material(
    stage: Any,
    isaac: dict[str, Any],
    mat_path: str,
    color_rgb: Tuple[float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
) -> Any:
    """Create and return a clean UsdPreviewSurface material."""
    UsdShade = isaac["UsdShade"]
    Sdf = isaac["Sdf"]
    Gf = isaac["Gf"]

    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _set_xform_pose(
    prim: Any,
    isaac: dict[str, Any],
    position: Tuple[float, float, float],
    quat_wxyz: Tuple[float, float, float, float],
) -> None:
    """Set world-local translate & orient on an Xformable prim safely."""
    UsdGeom = isaac["UsdGeom"]
    Gf = isaac["Gf"]

    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    t_op = xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    t_op.Set(Gf.Vec3d(*[float(v) for v in position]))
    w, x, y, z = [float(v) for v in quat_wxyz]
    r_op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    r_op.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))


def _gf_quat_multiply_wxyz(
    q1: Tuple[float, float, float, float],
    q2: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    """Hamilton product q1 * q2 in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _compute_relative_pose(
    stage: Any,
    isaac: dict[str, Any],
    parent_prim: Any,
    child_prim: Any,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """Return (translation_xyz, quat_wxyz) of ``child_prim`` expressed in ``parent_prim`` frame."""
    UsdGeom = isaac["UsdGeom"]
    Usd = isaac["Usd"]

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    m_parent = cache.GetLocalToWorldTransform(parent_prim)
    m_child = cache.GetLocalToWorldTransform(child_prim)
    # In USD row-vector convention: p_world = p_local * M => M_child_in_parent = M_child * inv(M_parent)
    m_rel = m_child * m_parent.GetInverse()
    t = m_rel.ExtractTranslation()
    q = m_rel.ExtractRotationQuat()
    imag = q.GetImaginary()
    return (
        (float(t[0]), float(t[1]), float(t[2])),
        (float(q.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])),
    )


def _strip_articulation_root_apis(stage: Any, root_path: str, isaac: dict[str, Any]) -> None:
    """Remove UsdPhysics.ArticulationRootAPI (and PhysxArticulationAPI) under ``root_path``."""
    UsdPhysics = isaac["UsdPhysics"]
    PhysxSchema = isaac["PhysxSchema"]

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return
    stack = [root]
    while stack:
        prim = stack.pop()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        stack.extend(prim.GetChildren())


def _tune_articulation_solver(
    stage: Any,
    root_path: str,
    isaac: dict[str, Any],
    pos_iters: int,
    vel_iters: int,
) -> None:
    """Configure PhysX solver iterations on the robot articulation for stable Robotiq grasping."""
    UsdPhysics = isaac["UsdPhysics"]
    PhysxSchema = isaac["PhysxSchema"]

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return

    art_prim = None
    stack = [root]
    while stack:
        prim = stack.pop()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_prim = prim
            break
        stack.extend(prim.GetChildren())

    if art_prim is None:
        art_prim = root
        UsdPhysics.ArticulationRootAPI.Apply(art_prim)

    physx_art = PhysxSchema.PhysxArticulationAPI.Apply(art_prim)
    physx_art.CreateSolverPositionIterationCountAttr().Set(int(pos_iters))
    physx_art.CreateSolverVelocityIterationCountAttr().Set(int(vel_iters))
    physx_art.CreateEnabledSelfCollisionsAttr().Set(False)


class UR12eRobotiqEnv:
    """Isaac Sim environment with a UR12e + Robotiq 2F-140, 0.4x0.4m base plate, and +Y 2x2m plateau."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()
        self.config.validate()
        self.isaac = _import_isaac_modules()
        self.world: Any = None
        self.stage: Any = None
        self.robot: Any = None
        self.assembled_robot: Any = None
        self.base_plate: Any = None
        self.plateau: Any = None
        self.ur_usd_url: str | None = None
        self.gripper_usd_url: str | None = None

    def build(self) -> "UR12eRobotiqEnv":
        """Create the Isaac Sim World, environment geometry, lighting, and UR12e + Robotiq 2F-140."""
        World = self.isaac["World"]
        UsdGeom = self.isaac["UsdGeom"]
        UsdLux = self.isaac["UsdLux"]
        Gf = self.isaac["Gf"]

        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.config.physics_dt,
            rendering_dt=self.config.rendering_dt,
        )
        self.stage = self.isaac["omni_usd"].get_context().get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)

        # Lighting
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Lights/DomeLight")
        dome.CreateIntensityAttr(1000.0)
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Lights/KeyLight")
        sun.CreateIntensityAttr(2000.0)
        sun_xf = UsdGeom.Xformable(sun.GetPrim())
        sun_xf.AddRotateXYZOp().Set(Gf.Vec3f(45.0, -30.0, 20.0))

        # Ground plane flush under the base plate & plateau
        if self.config.add_ground_plane:
            self.world.scene.add_default_ground_plane(
                z_position=float(self.config.resolved_ground_z),
                name="default_ground_plane",
                prim_path="/World/Environment/GroundPlane",
            )

        # Base mounting square (0.40 x 0.40 x 0.020 m, top at z = 0) & +Y plateau (2.0 x 2.0 m, top at z = +0.005 m)
        self._build_workspace_geometry()

        if self.config.show_origin_axes:
            self._build_origin_axes_gizmo()

        # Robot UR12e + Robotiq 2F-140 gripper
        self._build_robot_and_gripper()

        # Initialize physics & set safe initial joint posture facing +Y plateau
        self.world.reset()
        self._apply_initial_joint_pose()

        # Frame the viewport camera nicely on the robot and +Y plateau
        self._configure_camera()

        LOGGER.info("\n%s", self.config.format_summary())
        return self

    def _build_workspace_geometry(self) -> None:
        FixedCuboid = self.isaac["FixedCuboid"]
        UsdShade = self.isaac["UsdShade"]

        bp = self.config.base_plate
        pl = self.config.plateau

        self.base_plate = self.world.scene.add(
            FixedCuboid(
                prim_path="/World/Environment/BasePlate",
                name="robot_base_plate",
                position=np.array(bp.center, dtype=np.float64),
                scale=np.array(bp.scale, dtype=np.float64),
                size=1.0,
                color=np.array(bp.color_rgb, dtype=np.float64),
            )
        )
        bp_mat = _create_pbr_material(
            self.stage,
            self.isaac,
            "/World/Materials/BasePlateSteel",
            color_rgb=bp.color_rgb,
            roughness=0.35,
            metallic=0.7,
        )
        UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath("/World/Environment/BasePlate")).Bind(bp_mat)

        self.plateau = self.world.scene.add(
            FixedCuboid(
                prim_path="/World/Environment/Plateau",
                name="worktable_plateau",
                position=np.array(pl.center, dtype=np.float64),
                scale=np.array(pl.scale, dtype=np.float64),
                size=1.0,
                color=np.array(pl.color_rgb, dtype=np.float64),
            )
        )
        pl_mat = _create_pbr_material(
            self.stage,
            self.isaac,
            "/World/Materials/PlateauSurface",
            color_rgb=pl.color_rgb,
            roughness=0.55,
            metallic=0.1,
        )
        UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath("/World/Environment/Plateau")).Bind(pl_mat)

    def _build_origin_axes_gizmo(self) -> None:
        """Add visual-only RGB axes at (0, 0, 0) showing +X (red), +Y (green), +Z (blue)."""
        VisualCuboid = self.isaac["VisualCuboid"]
        axis_len = 0.22
        axis_thick = 0.004
        # Slightly raised (+0.002 m) on Z so X/Y bars stay visible above the base plate top face
        z_vis = 0.002
        axes = (
            ("AxisX", (0.5 * axis_len, 0.0, z_vis), (axis_len, axis_thick, axis_thick), (0.9, 0.15, 0.15)),
            ("AxisY", (0.0, 0.5 * axis_len, z_vis), (axis_thick, axis_len, axis_thick), (0.15, 0.85, 0.2)),
            ("AxisZ", (0.0, 0.0, 0.5 * axis_len), (axis_thick, axis_thick, axis_len), (0.15, 0.35, 0.95)),
        )
        for name, pos, scale, rgb in axes:
            self.world.scene.add(
                VisualCuboid(
                    prim_path=f"/World/Environment/OriginAxes/{name}",
                    name=f"origin_{name.lower()}",
                    position=np.array(pos, dtype=np.float64),
                    scale=np.array(scale, dtype=np.float64),
                    size=1.0,
                    color=np.array(rgb, dtype=np.float64),
                )
            )

    def _try_select_builtin_gripper_variant(self, robot_prim: Any) -> bool:
        """If the loaded UR USD already exposes a Robotiq 2F-140 USD variant, activate it."""
        if self.config.robot.gripper_usd_override:
            return False
        vsets = robot_prim.GetVariantSets()
        for set_name in vsets.GetNames():
            if "grip" not in set_name.lower() and "tool" not in set_name.lower():
                continue
            vset = vsets.GetVariantSet(set_name)
            for vname in vset.GetVariantNames():
                norm = vname.lower().replace("-", "").replace("_", "")
                if "robotiq" in norm and "140" in norm:
                    vset.SetVariantSelection(vname)
                    LOGGER.info("Selected built-in USD variant %s=%s on %s", set_name, vname, robot_prim.GetPath())
                    return True
        return False

    def _build_robot_and_gripper(self) -> None:
        rb = self.config.robot
        add_ref = self.isaac["add_reference_to_stage"]
        Articulation = self.isaac["Articulation"]

        # 1. Load UR12e (UR10e mechanical/kinematic USD unless overridden)
        self.ur_usd_url = resolve_asset_url(
            self.isaac,
            rb.ur_usd_override,
            DEFAULT_UR12E_USD_CANDIDATES,
            label="UR12e/UR10e",
        )
        add_ref(usd_path=self.ur_usd_url, prim_path=rb.prim_path)
        ur_prim = self.stage.GetPrimAtPath(rb.prim_path)
        _set_xform_pose(ur_prim, self.isaac, rb.base_position, rb.base_orientation_wxyz)

        # 2. Attach Robotiq 2F-140 gripper
        used_builtin_variant = self._try_select_builtin_gripper_variant(ur_prim)
        if not used_builtin_variant:
            self.gripper_usd_url = resolve_asset_url(
                self.isaac,
                rb.gripper_usd_override,
                DEFAULT_ROBOTIQ_2F140_USD_CANDIDATES,
                label="Robotiq 2F-140",
            )
            add_ref(usd_path=self.gripper_usd_url, prim_path=rb.gripper_prim_path)
            self._attach_gripper_to_arm()

        # 3. Tune PhysX articulation solver iterations for stable closed-loop gripper physics
        _tune_articulation_solver(
            self.stage,
            rb.prim_path,
            self.isaac,
            pos_iters=rb.solver_position_iterations,
            vel_iters=rb.solver_velocity_iterations,
        )

        # 4. Register single merged articulation with World scene
        self.robot = self.world.scene.add(
            Articulation(prim_path=rb.prim_path, name="ur12e_robotiq_2f140")
        )

    def _attach_gripper_to_arm(self) -> None:
        """Mount the Robotiq 2F-140 onto the UR12e wrist_3_link (at tool0 flange frame)."""
        rb = self.config.robot
        wrist_prim = _find_descendant_prim_by_name(
            self.stage, rb.prim_path, ("wrist_3_link", "ee_link", "tool0")
        )
        if wrist_prim is None:
            raise RuntimeError(f"Could not find wrist_3_link under {rb.prim_path}.")

        tool0_prim = _find_descendant_prim_by_name(self.stage, rb.prim_path, ("tool0", "flange"))
        gripper_base_prim = _find_descendant_prim_by_name(
            self.stage,
            rb.gripper_prim_path,
            ("robotiq_arg2f_base_link", "robotiq_base_link", "base_link"),
        )
        if gripper_base_prim is None:
            raise RuntimeError(f"Could not find Robotiq base link under {rb.gripper_prim_path}.")

        # Compute flange transform relative to wrist_3_link (automatically aligns with ISO tool0 frame)
        if tool0_prim is not None and tool0_prim.GetPath() != wrist_prim.GetPath():
            rel_pos, rel_quat = _compute_relative_pose(self.stage, self.isaac, wrist_prim, tool0_prim)
        else:
            rel_pos, rel_quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)

        offset = np.array(rel_pos, dtype=np.float64) + np.array(rb.gripper_offset_xyz, dtype=np.float64)
        orient = np.array(
            _gf_quat_multiply_wxyz(rel_quat, rb.gripper_extra_quat_wxyz), dtype=np.float64
        )

        wrist_rel_path = str(wrist_prim.GetPath()).removeprefix(rb.prim_path)
        gripper_rel_path = str(gripper_base_prim.GetPath()).removeprefix(rb.gripper_prim_path)

        RobotAssembler = self.isaac["RobotAssembler"]
        if RobotAssembler is not None:
            try:
                assembler = RobotAssembler()
                self.assembled_robot = assembler.assemble_articulations(
                    base_robot_path=rb.prim_path,
                    attach_robot_path=rb.gripper_prim_path,
                    base_robot_mount_frame=wrist_rel_path,
                    attach_robot_mount_frame=gripper_rel_path,
                    fixed_joint_offset=offset,
                    fixed_joint_orient=orient,
                    mask_all_collisions=True,
                    single_robot=True,
                )
                LOGGER.info(
                    "Assembled %s (%s) onto %s (%s) via RobotAssembler.",
                    rb.gripper_prim_path,
                    gripper_rel_path,
                    rb.prim_path,
                    wrist_rel_path,
                )
                return
            except Exception as exc:
                LOGGER.warning(
                    "RobotAssembler failed (%s); falling back to USD PhysicsFixedJoint attachment.", exc
                )

        # Fallback: strip duplicate ArticulationRootAPI on gripper and bind via UsdPhysics.FixedJoint
        self._attach_via_usd_fixed_joint(wrist_prim, gripper_base_prim, tuple(offset), tuple(orient))

    def _attach_via_usd_fixed_joint(
        self,
        wrist_prim: Any,
        gripper_base_prim: Any,
        offset_xyz: Tuple[float, float, float],
        orient_wxyz: Tuple[float, float, float, float],
    ) -> None:
        rb = self.config.robot
        UsdPhysics = self.isaac["UsdPhysics"]
        UsdGeom = self.isaac["UsdGeom"]
        Usd = self.isaac["Usd"]
        Gf = self.isaac["Gf"]

        _strip_articulation_root_apis(self.stage, rb.gripper_prim_path, self.isaac)

        # Place gripper world pose at wrist_3_link * T_mount so initial state has zero joint error
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        m_wrist = cache.GetLocalToWorldTransform(wrist_prim)
        w, x, y, z = orient_wxyz
        m_local = Gf.Matrix4d(1.0)
        m_local.SetTransform(Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z))), Gf.Vec3d(*offset_xyz))
        m_world = m_local * m_wrist
        t_w = m_world.ExtractTranslation()
        q_w = m_world.ExtractRotationQuat()
        qi = q_w.GetImaginary()

        gripper_root_prim = self.stage.GetPrimAtPath(rb.gripper_prim_path)
        _set_xform_pose(
            gripper_root_prim,
            self.isaac,
            (float(t_w[0]), float(t_w[1]), float(t_w[2])),
            (float(q_w.GetReal()), float(qi[0]), float(qi[1]), float(qi[2])),
        )

        joint_path = f"{wrist_prim.GetPath()}/robotiq_2f140_mount_joint"
        fixed_joint = UsdPhysics.FixedJoint.Define(self.stage, joint_path)
        fixed_joint.CreateBody0Rel().SetTargets([wrist_prim.GetPath()])
        fixed_joint.CreateBody1Rel().SetTargets([gripper_base_prim.GetPath()])
        fixed_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in offset_xyz]))
        fixed_joint.CreateLocalRot0Attr().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        fixed_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        fixed_joint.CreateExcludeFromArticulationAttr().Set(False)
        LOGGER.info("Attached %s to %s via %s.", gripper_base_prim.GetPath(), wrist_prim.GetPath(), joint_path)

    def _apply_initial_joint_pose(self) -> None:
        """Move the 6 UR arm joints to the configured ready pose facing +Y."""
        if self.robot is None:
            return
        dof_names = list(self.robot.dof_names or [])
        if not dof_names:
            return
        ur_joint_names = (
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        )
        current = self.robot.get_joint_positions()
        if current is None:
            return
        target = np.array(current, dtype=np.float64)
        for jname, val in zip(ur_joint_names, self.config.robot.init_arm_joints_rad):
            if jname in dof_names:
                target[dof_names.index(jname)] = val
        self.robot.set_joint_positions(target)
        try:
            self.robot.set_joints_default_state(positions=target)
        except Exception:
            pass

    def _configure_camera(self) -> None:
        set_camera_view = self.isaac.get("set_camera_view")
        if set_camera_view is None:
            return
        try:
            set_camera_view(
                eye=np.array([2.2, -1.2, 1.5], dtype=np.float64),
                target=np.array([0.0, 0.8, 0.25], dtype=np.float64),
                camera_prim_path="/OmniverseKit_Persp",
            )
        except Exception as exc:
            LOGGER.debug("Could not set viewport camera: %s", exc)

    def save_stage(self, output_path: str | pathlib.Path) -> pathlib.Path:
        """Export the assembled stage to a USD / USDA file."""
        out = pathlib.Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.isaac["omni_usd"].get_context().save_as_stage(str(out))
        LOGGER.info("Saved Isaac Sim stage to: %s", out)
        return out

    def step(self, render: bool = True) -> None:
        self.world.step(render=render)

    def reset(self) -> None:
        self.world.reset()
        self._apply_initial_joint_pose()
