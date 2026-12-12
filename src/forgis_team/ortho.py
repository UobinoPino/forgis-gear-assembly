"""The table seen straight from above: a wrist-camera photo rectified onto the table's plane (an orthophoto).

    from forgis_team.ortho import Ortho

    ortho = Ortho.load()                                   # cam2's calibration, calibration/table.json, the gripper
    view = ortho.rectify(image, state["tcp_pose"])         # view.image: 1 px per mm, x right, y away from the robot
    x, y = view.to_base(u, v)                              # an orthophoto pixel -> base frame (m)
    x, y = view.unparallax(x, y, height=0.016)             # where a part 16 mm tall really is (see below)

Every pixel of the orthophoto is a point of a window of the table (base frame), so a box's centre is a position and
its size a size, in mm, wherever the part was in the photo: the lens's distortion and the perspective are gone. What
remains is the parts' height: the photo is mapped at `z_map` above the table, and a point h above the table shows up
shifted away from the camera's foot by (h - z_map) * tan(its view angle). A part's outline from above spans its top
and its bottom, so its box's centre is about its mid-height's: `unparallax` takes it back to the true position.
Pixels the camera didn't see (out of its view, behind the gripper) are grey (128) and False in `view.valid`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from forgis_team.calibration import Calibration, pose_to_matrix
from forgis_team.config import ROOT

GREY = 128


def table_plane() -> tuple[np.ndarray, float]:
    """The table's plane, touched by the fingertip (calibration/tool/fingertip.json): n . p = d, n up."""
    f = json.loads((ROOT / "calibration" / "tool" / "fingertip.json").read_text())
    return np.array(f["plane_n"], float), float(f["plane_d"])


@dataclass
class View:
    image: np.ndarray  # the orthophoto (BGR)
    valid: np.ndarray  # bool: seen by the camera
    window: tuple[float, float, float, float]  # x0, x1, y0, y1 (m, base frame)
    ppm: float  # px per mm
    camera: np.ndarray  # the camera's position (base frame, m)
    table_z: float  # the table's height under the camera (m): the parallax goes by the camera's height above it
    z_map: float  # the height above the table the photo was mapped at (m)

    def to_base(self, u, v):
        """Orthophoto pixel(s) -> base frame x, y (m), at the mapping height."""
        x0, _, _, y1 = self.window
        return x0 + (np.asarray(u) + 0.5) / (1000 * self.ppm), y1 - (np.asarray(v) + 0.5) / (1000 * self.ppm)

    def to_pixel(self, x, y):
        x0, _, _, y1 = self.window
        return (np.asarray(x) - x0) * 1000 * self.ppm - 0.5, (y1 - np.asarray(y)) * 1000 * self.ppm - 0.5

    def unparallax(self, x, y, height: float):
        """Where a point seen at (x, y) on the orthophoto really is, if it is `height` above the table (m)."""
        cx, cy, cz = self.camera
        k = (cz - self.table_z - height) / (cz - self.table_z - self.z_map)
        return cx + (np.asarray(x) - cx) * k, cy + (np.asarray(y) - cy) * k

    def view_tan(self, x, y):
        """tan of the view angle (from the vertical) at a point of the table: how much heights shift there."""
        cx, cy, cz = self.camera
        return np.hypot(np.asarray(x) - cx, np.asarray(y) - cy) / (cz - self.table_z)


class Ortho:
    def __init__(
        self, cal: Calibration, window, ppm: float = 1.0, z_map: float = 0.010, grippers=None, supersample: int = 1
    ):
        """supersample: sample the photo s x s times a pixel and average (anti-aliasing: near the camera's foot a
        photo has ~2.5 pixels a mm, the orthophoto 1)."""
        self.cal, self.window, self.ppm, self.z_map = cal, tuple(window), ppm, z_map
        self.n, self.d = table_plane()
        self.grippers = grippers or {}  # state -> alpha mask at the camera's full size (uint8)
        self.ss = max(1, int(supersample))
        x0, x1, y0, y1 = self.window
        self.size = (round((x1 - x0) * 1000 * ppm), round((y1 - y0) * 1000 * ppm))  # w, h
        w, h = self.size[0] * self.ss, self.size[1] * self.ss
        fine = ppm * self.ss
        gx, gy = np.meshgrid(x0 + (np.arange(w) + 0.5) / (1000 * fine), y1 - (np.arange(h) + 0.5) / (1000 * fine))
        gz = (self.d - self.n[0] * gx - self.n[1] * gy) / self.n[2] + z_map
        self.points = np.stack([gx, gy, gz], -1).reshape(-1, 3)
        self.table_z = float((self.d - self.n[0] * (x0 + x1) / 2 - self.n[1] * (y0 + y1) / 2) / self.n[2])

    @classmethod
    def load(
        cls,
        camera: str = "cam2",
        ppm: float = 1.0,
        z_map: float = 0.010,
        margin: float = 0.01,
        near_y: float = 0.35,
        supersample: int = 1,
    ) -> Ortho:
        """The window: the table (calibration/table.json) less a margin, from near_y (closer, the gripper hides it)."""
        import cv2

        table = json.loads((ROOT / "calibration" / "table.json").read_text())
        c = np.array(table["corners"])[:, :2]
        window = tuple(
            round(float(v), 4)
            for v in (
                c[:, 0].min() + margin,
                c[:, 0].max() - margin,
                max(c[:, 1].min() + margin, near_y),
                c[:, 1].max() - margin,
            )
        )
        grippers = {}
        for f in sorted((ROOT / "calibration" / camera).glob("gripper_*.png")):
            grippers[f.stem.removeprefix("gripper_")] = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)[..., 3]
        return cls(Calibration.load(camera), window, ppm, z_map, grippers, supersample)

    def gripper_mask(self, width_m: float | None):
        """The gripper's mask for an opening (closed under 5 cm), or all the masks together if it is unknown."""
        if not self.grippers:
            return None
        if width_m is not None:
            state = "closed" if width_m < 0.05 else "open"
            if state in self.grippers:
                return self.grippers[state]
        return np.maximum.reduce(list(self.grippers.values()))

    def maps(self, tcp_pose, image_size):
        """cv2.remap's maps from the photo to the orthophoto, the camera's position, and what it sees."""
        import cv2

        wi, hi = image_size
        T = pose_to_matrix(tcp_pose) @ self.cal.tcp_T_camera
        cam_T_base = np.linalg.inv(T)
        pc = self.points @ cam_T_base[:3, :3].T + cam_T_base[:3, 3]
        front = pc[:, 2] > 0.02
        uv, _ = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.cal.K, self.cal.D)
        uv = uv.reshape(-1, 2) * (wi / self.cal.width)
        inside = front & (uv[:, 0] >= 0) & (uv[:, 0] <= wi - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= hi - 1)
        uv[~inside] = -10
        w, h = self.size[0] * self.ss, self.size[1] * self.ss
        return uv[:, 0].reshape(h, w).astype(np.float32), uv[:, 1].reshape(h, w).astype(np.float32), T[:3, 3]

    def rectify(self, image: np.ndarray, tcp_pose, gripper_width: float | None = None) -> View:
        import cv2

        hi, wi = image.shape[:2]
        mx, my, cam = self.maps(tcp_pose, (wi, hi))
        out = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(GREY,) * 3)
        valid = self.seen(mx, my, (wi, hi), gripper_width)
        if self.ss > 1:  # the mean of s x s samples a pixel; seen where most of them were
            out = cv2.resize(out, self.size, interpolation=cv2.INTER_AREA)
            valid = cv2.resize(valid.astype(np.float32), self.size, interpolation=cv2.INTER_AREA) >= 0.75
        out[~valid] = GREY
        table_z = float((self.d - self.n[0] * cam[0] - self.n[1] * cam[1]) / self.n[2])
        return View(out, valid, self.window, self.ppm, cam, table_z, self.z_map)

    def seen(self, mx, my, image_size, gripper_width: float | None = None) -> np.ndarray:
        """What the camera saw of the window (maps from maps()): in its view and not behind the gripper."""
        import cv2

        wi, hi = image_size
        valid = mx >= 0
        grip = self.gripper_mask(gripper_width)
        if grip is not None:
            g = grip if grip.shape[:2] == (hi, wi) else cv2.resize(grip, (wi, hi), interpolation=cv2.INTER_NEAREST)
            valid &= cv2.remap(g, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255) < 128
        return valid


def load_photo(path: Path):
    """A photo saved by capture_images.py / survey_images.py and its tool pose (state after the photo)."""
    import cv2

    meta = json.loads(Path(path).with_suffix(".json").read_text())
    state = meta.get("state_after") or meta.get("state_before")
    width = (meta.get("gripper") or {}).get("width")
    return cv2.imread(str(path)), state["tcp_pose"], width
