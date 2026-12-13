"""The cell's calibration in use: a pixel of the wrist camera to a point in the robot's base frame, and where to send
the tool so that the fingers' tip is at a point.

    from forgis_team.calibration import Calibration

    cal = Calibration.load()                        # calibration/cam2/*.json, calibration/tool/fingertip.json
    state = cell.state()                            # as near the photo as possible, the arm still
    image = cell.image_array("cam2")
    x = cal.pixel_to_base(u, v, state["tcp_pose"], z=0.016, width=image.shape[1])   # the pixel's point at height z
    cell.move_l(cal.tcp_for_tip(x + [0, 0, 0.02], state["tcp_pose"][3:]))           # the tip 2 cm above it

A pixel is only a direction: pixel_to_base needs the height z (base frame, m) of the surface the pixel shows.
Poses are the cell's: [x, y, z, qx, qy, qz, qw], metres, base frame. The files come from scripts/calibrate_camera.py,
hand_eye.py and calibrate_fingertip.py (see the README); they hold for this cell's camera and fingers as mounted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from forgis_team.config import DATA, ROOT


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_to_matrix(pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_matrix(pose[3:]), pose[:3]
    return T


def straight_down(quat) -> list[float]:
    """The rotation nearest to quat with the tool pointing straight down (its z axis along the base's -z): the
    same turn about the vertical, the tilt removed. For a grasp from above: tcp_for_tip(point, straight_down(q))."""
    R = quat_to_matrix(quat)
    z = np.array([0.0, 0.0, -1.0])
    x = R[:, 0] - (R[:, 0] @ z) * z  # the tool's x axis, laid flat
    if np.linalg.norm(x) < 1e-6:  # the tool's x was vertical: its y axis instead
        x = np.cross(R[:, 1] - (R[:, 1] @ z) * z, z)
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        q = [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    else:  # a half turn (the usual case, the tool pointing down): the axis from the diagonal
        q = [np.sqrt(max(0.0, (1 + R[i, i]) / 2)) for i in range(3)] + [0.0]
        k = int(np.argmax(q[:3]))
        q = [q[i] if i == k else np.copysign(q[i], R[i, k]) for i in range(3)] + [0.0]
    q = np.array(q) / np.linalg.norm(q)
    return [float(v) for v in (q if q @ np.asarray(quat, float) >= 0 else -q)]


def find(relative: str) -> Path:
    """The shared file (calibration/, in git) or else the one just computed (data/calib/)."""
    for folder in (ROOT / "calibration", DATA / "calib"):
        if (folder / relative).exists():
            return folder / relative
    raise FileNotFoundError(f"no calibration/{relative} (nor data/calib/{relative}): see the README's calibration")


def observe_pose() -> list[float]:
    """The team's fixed observation pose [x, y, z, qx, qy, qz, qw] (scripts/observe_pose.py --save): send the arm
    there before a photo, and use it as that photo's tcp_pose."""
    return json.loads(find("observe_pose.json").read_text())["tcp_pose"]


@dataclass(frozen=True)
class Calibration:
    K: np.ndarray  # the fisheye model's matrix, for images `width` wide
    D: np.ndarray  # its 4 distortion coefficients
    width: int
    tcp_T_camera: np.ndarray  # 4x4: the camera in the tool frame
    base_T_board: np.ndarray  # 4x4: the board, as located last (locate_board.py, else hand_eye.py)
    tip: np.ndarray | None  # the closed fingers' tip in the tool frame (m); None before calibrate_fingertip.py

    @classmethod
    def load(cls, camera: str = "cam2", refined: bool = True) -> Calibration:
        """The board's calibration (intrinsics.json, hand_eye.json), or where there is a refined.json
        (scripts/selfcal_hand_eye.py: refined on survey photos of parts that stood still) its tcp_T_camera, K, D.
        refined=False: the board's, whatever there is."""
        intrinsics = json.loads(find(f"{camera}/intrinsics.json").read_text())
        hand_eye = json.loads(find(f"{camera}/hand_eye.json").read_text())
        better = {}
        if refined:
            try:
                better = json.loads(find(f"{camera}/refined.json").read_text())
            except FileNotFoundError:
                pass
        try:
            tip = np.array(json.loads(find("tool/fingertip.json").read_text())["tcp_T_tip_xyz"])
        except FileNotFoundError:
            tip = None
        return cls(
            K=np.array(better.get("K", intrinsics["fisheye"]["K"])),
            D=np.array(better.get("D", intrinsics["fisheye"]["dist"])),
            width=int(intrinsics["image_size"][0]),
            tcp_T_camera=np.array(better.get("tcp_T_camera", hand_eye["tcp_T_camera"])),
            base_T_board=np.array(json.loads(board.read_text())["base_T_board"])
            if (board := DATA / "calib" / camera / "board.json").exists()  # the board located since (locate_board.py)
            else np.array(hand_eye["base_T_board"]),
            tip=tip,
        )

    def pixel_to_ray(self, u: float, v: float, width: int | None = None) -> np.ndarray:
        """The pixel's direction in the camera frame, [x, y, 1]. width: the image's, when it isn't the calibration's
        (the cell's cameras also give half-size, binned images: the same view)."""
        import cv2

        scale = self.width / (width or self.width)
        p = np.array([[[(u + 0.5) * scale - 0.5, (v + 0.5) * scale - 0.5]]], np.float64)
        x, y = cv2.fisheye.undistortPoints(p, self.K, self.D)[0, 0]
        return np.array([x, y, 1.0])

    def undistort_points(self, points, width: int | None = None) -> np.ndarray:
        """Pixels of the camera's image (N x 2) as pixels of the same view without the lens's distortion (an ideal
        pinhole camera with the same K, see undistort_image): there, straight things are straight. For a line or a
        contour, undistort its points (many along it), never just its two ends' equation: it is curved in the image."""
        import cv2

        scale = self.width / (width or self.width)
        p = (np.asarray(points, np.float64).reshape(-1, 1, 2) + 0.5) * scale - 0.5
        out = cv2.fisheye.undistortPoints(p, self.K, self.D, P=self.K).reshape(-1, 2)
        return (out + 0.5) / scale - 0.5

    def undistort_image(self, image: np.ndarray) -> np.ndarray:
        """The image without the lens's distortion, same size (its far corners are lost: the lens sees wider than
        a flat image can hold). Pixels of this image match undistort_points()."""
        import cv2

        scale = image.shape[1] / self.width
        K = self.K.copy()
        K[:2] = (K[:2] + [[0, 0, 0.5]] * 2) * scale - [[0, 0, 0.5]] * 2  # the same lens at this image's size
        return cv2.fisheye.undistortImage(image, K, self.D, Knew=K)

    def pixel_to_base(self, u: float, v: float, tcp_pose, z: float, width: int | None = None) -> np.ndarray:
        """The point of the horizontal plane at height z (base frame, m) that the pixel shows, with the tool at
        tcp_pose when the image was taken."""
        base_T_camera = pose_to_matrix(tcp_pose) @ self.tcp_T_camera
        origin, ray = base_T_camera[:3, 3], base_T_camera[:3, :3] @ self.pixel_to_ray(u, v, width)
        if abs(ray[2]) < 1e-9 or (z - origin[2]) / ray[2] <= 0:
            raise ValueError("the pixel doesn't look at that height (a ray level with the plane, or away from it)")
        return origin + (z - origin[2]) / ray[2] * ray

    def camera_to_base(self, point, tcp_pose) -> np.ndarray:
        """A point in the camera frame (m: from a depth, a PnP, ...) in the base frame."""
        return (pose_to_matrix(tcp_pose) @ self.tcp_T_camera @ np.append(np.asarray(point, float), 1.0))[:3]

    def tip_in_base(self, tcp_pose) -> np.ndarray:
        """Where the closed fingers' tip is with the tool at tcp_pose."""
        return np.asarray(tcp_pose[:3], float) + quat_to_matrix(tcp_pose[3:]) @ self._tip()

    def tcp_for_tip(self, point, quat) -> list[float]:
        """The pose to send (move_l) for the fingers' tip at point (base frame), the tool turned as quat."""
        position = np.asarray(point, float) - quat_to_matrix(quat) @ self._tip()
        return [*position.tolist(), *(float(v) for v in quat)]

    def _tip(self) -> np.ndarray:
        if self.tip is None:
            raise FileNotFoundError("no tool/fingertip.json yet: run scripts/calibrate_fingertip.py")
        return self.tip


@dataclass(frozen=True)
class FixedCamera:
    """A camera fixed in the cell (scripts/fixed_camera.py): FixedCamera.load("cam1").pixel_to_base(u, v, z)."""

    K: np.ndarray
    D: np.ndarray
    fisheye: bool
    width: int
    base_T_camera: np.ndarray

    @classmethod
    def load(cls, camera: str = "cam1") -> FixedCamera:
        intrinsics = json.loads(find(f"{camera}/intrinsics.json").read_text())
        model = intrinsics.get("best", "fisheye")
        return cls(
            K=np.array(intrinsics[model]["K"]),
            D=np.array(intrinsics[model]["dist"]),
            fisheye=model == "fisheye",
            width=int(intrinsics["image_size"][0]),
            base_T_camera=np.array(json.loads(find(f"{camera}/extrinsics.json").read_text())["base_T_camera"]),
        )

    def pixel_to_base(self, u: float, v: float, z: float, width: int | None = None) -> np.ndarray:
        """The point of the horizontal plane at height z (base frame, m) that the pixel shows."""
        import cv2

        scale = self.width / (width or self.width)
        p = np.array([[[(u + 0.5) * scale - 0.5, (v + 0.5) * scale - 0.5]]], np.float64)
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        x, y = undistort(p, self.K, self.D)[0, 0]
        origin, ray = self.base_T_camera[:3, 3], self.base_T_camera[:3, :3] @ np.array([x, y, 1.0])
        if abs(ray[2]) < 1e-9 or (z - origin[2]) / ray[2] <= 0:
            raise ValueError("the pixel doesn't look at that height")
        return origin + (z - origin[2]) / ray[2] * ray
