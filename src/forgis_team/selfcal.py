"""cam2's calibration refined from photos of parts that stood still: in every photo each part must come out at the
same place.

    from forgis_team.selfcal import observations, refine, spread

    obs = observations(parts, views, poses, cal, ortho)        # each part's whole sightings: the pixel it was seen at
    fit = refine(obs, poses, cal, ortho)                        # fit.tcp_T_camera (fit.K, fit.D with intrinsics=True)
    spread(obs, poses, fit.tcp_T_camera, ortho, fit.K, fit.D)   # each sighting's distance from its part's mean (mm)

calibration/cam2 comes from a calibration board (scripts/calibrate_camera.py, hand_eye.py). On the bench a part found
from one photo to the next moves by ~1.4 mm (rms), and the more the further it is from the camera's axis (~0.9 mm
near it, ~2 mm past 45 degrees): the board's photos say little about the fisheye's edges. A sighting is a pixel: the
part's axis, at its mid height, where the photo shows it. refine() looks for the small change of the calibration --
the camera's turn and shift on the tool, and (intrinsics=True) the lens's focal length, centre and 4 distortion
coefficients -- that brings each part's sightings together on the table's plane; the parts' places are their
sightings' weighted means. Robust (a wrong box weighs little), weak priors keeping the change small.

What it cannot see: anything that moves every part alike in every photo. An absolute check (the fingertip over a
part) is still needed after.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forgis_team.calibration import pose_to_matrix
from forgis_team.kit import GEAR_THICKNESS, KITS
from forgis_team.ortho import Ortho

RING_H = 16.0


def mid_height(cls: str, base_mm: float, kit_size: int | None) -> float:
    """The middle of the cylinder whose outline the photo shows (m above the table)."""
    k = KITS.get(kit_size) if kit_size else KITS[140]
    if cls == "carrier":
        return k.plate_top / 2000
    if cls == "peg":
        return (k.plate_top + k.peg_top) / 2000
    h = GEAR_THICKNESS if cls == "gear" else RING_H
    return (base_mm + h / 2) / 1000


@dataclass
class Obs:
    """The sightings, as arrays (N of them)."""

    photo: np.ndarray  # index into the poses
    part: np.ndarray  # index of the part, 0..parts-1
    uv: np.ndarray  # (N, 2) the pixel, cam2's full size
    z: np.ndarray  # the point's height above the table (m)
    w: np.ndarray  # weight

    def subset(self, keep: np.ndarray) -> Obs:
        part = self.part[keep]
        _, part = np.unique(part, return_inverse=True)
        return Obs(self.photo[keep], part, self.uv[keep], self.z[keep], self.w[keep])


def observations(parts, views, poses, cal, ortho: Ortho, classes=("carrier", "ring", "gear", "peg")) -> Obs:
    """Every whole sighting of every part (forgis_team.world's merged parts and their .seen) as the pixel where its
    photo shows the part's axis at mid height. views: each photo's View, in the order of poses."""
    import cv2

    index = {id(v): i for i, v in enumerate(views)}
    photo, part, pts, z, w = [], [], [], [], []
    for k, p in enumerate(parts):
        if p.cls not in classes:
            continue
        for s in p.seen:
            if not s.whole or s.view is None or id(s.view) not in index:
                continue
            i = index[id(s.view)]
            h = mid_height(p.cls, s.base, p.kit_size)
            table_z = (ortho.d - ortho.n[0] * s.x - ortho.n[1] * s.y) / ortho.n[2]
            T = pose_to_matrix(poses[i]) @ cal.tcp_T_camera
            pc = np.linalg.inv(T) @ np.array([s.x, s.y, table_z + h, 1.0])
            photo.append(i)
            part.append(k)
            pts.append(pc[:3])
            z.append(h)
            w.append(s.weight)
    pts = np.array(pts).reshape(-1, 1, 3)
    uv, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), cal.K, cal.D)
    _, part = np.unique(np.array(part), return_inverse=True)
    return Obs(np.array(photo), part, uv.reshape(-1, 2), np.array(z), np.array(w))


def perturbed(tcp_T_camera, turn, shift) -> np.ndarray:
    """The camera turned (rotation vector, rad) and shifted (m), both in its own frame."""
    from scipy.spatial.transform import Rotation

    D = np.eye(4)
    D[:3, :3] = Rotation.from_rotvec(turn).as_matrix()
    D[:3, 3] = shift
    return tcp_T_camera @ D


def project(obs: Obs, poses, tcp_T_camera, ortho: Ortho, K, D) -> np.ndarray:
    """Each sighting's point on the table's plane at its height, with this calibration (N x 2, m)."""
    import cv2

    rays = cv2.fisheye.undistortPoints(obs.uv.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
    rays = np.c_[rays, np.ones(len(rays))]
    B = np.array([pose_to_matrix(p) for p in poses]) @ tcp_T_camera  # base_T_camera, a photo each
    R, c = B[obs.photo, :3, :3], B[obs.photo, :3, 3]
    r = np.einsum("nij,nj->ni", R, rays)
    n, d = ortho.n, ortho.d
    s = (d + n[2] * obs.z - c @ n) / (r @ n)
    return (c + s[:, None] * r)[:, :2]


def deviations(obs: Obs, xy: np.ndarray) -> np.ndarray:
    """Each sighting's offset from its part's weighted mean (N x 2)."""
    k = obs.part.max() + 1
    sw = np.bincount(obs.part, obs.w, k)
    mx = np.bincount(obs.part, obs.w * xy[:, 0], k) / sw
    my = np.bincount(obs.part, obs.w * xy[:, 1], k) / sw
    return xy - np.c_[mx, my][obs.part]


def spread(obs: Obs, poses, tcp_T_camera, ortho: Ortho, K, D) -> tuple[float, float]:
    """How far the sightings are from their part's mean (mm): rms and 90th percentile, parts seen 2+ times."""
    counts = np.bincount(obs.part)
    keep = counts[obs.part] >= 2
    dev = np.linalg.norm(deviations(obs, project(obs, poses, tcp_T_camera, ortho, K, D)), axis=1)[keep] * 1000
    return float(np.sqrt(np.mean(dev**2))), float(np.percentile(dev, 90))


@dataclass
class Fit:
    tcp_T_camera: np.ndarray
    K: np.ndarray
    D: np.ndarray
    turn_deg: np.ndarray  # the change: the camera's turn (deg) and shift (mm), in its own frame
    shift_mm: np.ndarray
    focal: float  # the focal length's relative change
    centre_px: np.ndarray  # the principal point's change (px)
    dist: np.ndarray  # the distortion coefficients' change
    rms_before: float  # the sightings' spread (mm), before and after
    rms_after: float


def refine(obs: Obs, poses, cal, ortho: Ortho, intrinsics: bool = False, scale_mm: float = 1.0) -> Fit:
    """The calibration's change that brings each part's sightings together (see the module's doc)."""
    from scipy.optimize import least_squares

    T0, K0, D0 = cal.tcp_T_camera, np.asarray(cal.K, float), np.asarray(cal.D, float).ravel()
    sw = np.sqrt(obs.w)
    counts = np.bincount(obs.part)
    use = counts[obs.part] >= 2
    n = 13 if intrinsics else 6
    prior = np.r_[[0.5] * 3, [3.0] * 3, [0.01], [5.0] * 2, [0.01] * 4][:n]  # deg, mm, focal share, px, coefficient

    def unpack(x):
        T = perturbed(T0, np.radians(x[:3]), x[3:6] / 1000)
        K, D = K0.copy(), D0.copy()
        if intrinsics:
            K[0, 0] *= 1 + x[6]
            K[1, 1] *= 1 + x[6]
            K[0, 2] += x[7]
            K[1, 2] += x[8]
            D = D0 + x[9:13]
        return T, K, D

    def residuals(x):
        T, K, D = unpack(x)
        dev = deviations(obs, project(obs, poses, T, ortho, K, D))[use] * 1000 * sw[use, None]
        return np.r_[dev.ravel(), x / prior]

    fit = least_squares(residuals, np.zeros(n), loss="soft_l1", f_scale=scale_mm)
    T, K, D = unpack(fit.x)
    x = np.r_[fit.x, np.zeros(13 - n)]
    return Fit(
        T,
        K,
        D,
        x[:3],
        x[3:6],
        float(x[6]),
        x[7:9],
        x[9:13],
        spread(obs, poses, T0, ortho, K0, D0)[0],
        spread(obs, poses, T, ortho, K, D)[0],
    )
