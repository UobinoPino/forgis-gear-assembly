"""A close look at one part: where to put the tool so that cam2 sees the part from near, and its axis refined there.

    from forgis_team.closeup import closeup_pose, refine

    look = closeup_pose(ortho, (x, y), radius=0.07)       # look.pose: the TCP pose to send; look.clear: nothing hides it
    image, state = ..., cell.state()                      # the photo, taken there
    r = refine(image, state["tcp_pose"], "carrier", (x, y), ortho, kit=KITS[130])
    r.x, r.y, r.d, r.rms, r.coverage                      # the axis (base frame, m), diameter (mm), fit quality

Why: in the survey (orthophotos at 1 px/mm) a part can be 30-50 cm from the camera's foot, the view slanted (tan up
to 1.7), and every error is multiplied by that slant: a millimetre wrong on the part's height, the hand-eye
calibration's turn. Seen from ~31 cm (TCP 16 cm above the table) with the part just in front of the fingers, the
slant is ~0.25 and there are ~2.6 px per mm. The part cannot sit on the optical axis itself: the closed fingertips
are there (the gripper's mask starts 23 px under the principal point), so closeup_pose puts it right above them in
the image, centred left-right.

refine(): a window around the part rectified at 2.5 px/mm, on the plane at the part's mid-height; the part's pixels
(not the white table, not grey) taken apart, its outline's points on its convex hull kept (a gear's tooth tips, a
ring's or carrier's rim; not where the grey or the window cut it), and the part fitted to them as what the photo
shows: its top disc on the far side, its foot's on the near side, each scaled by its parallax about the camera's
foot (the model forgis_team.world solves boxes with: the outline is the top disc's wherever it reaches further). Robust to stray points; coverage says how much of the outline
was seen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from forgis_team.calibration import pose_to_matrix, quat_to_matrix
from forgis_team.kit import GEAR_THICKNESS, KITS, Kit
from forgis_team.ortho import Ortho, View

TOOL_DOWN = (-0.99975, 0.0137, 0.0157, 0.0084)  # the tool pointing down, as the arm holds it over the bench
RING_H = 16.0
HOLE_D = 21.8  # mm: a carrier's centre hole, every kit (CAD)


def heights(cls: str, kit: Kit | None = None, base_mm: float = 0.0) -> tuple[float, float]:
    """The cylinder whose outline the photo shows (m above the table): a carrier's plate, a gear, a ring, a peg."""
    k = kit or KITS[140]
    if cls == "carrier":
        return 0.0, k.plate_top / 1000
    if cls == "peg":
        return k.plate_top / 1000, k.peg_top / 1000
    top = GEAR_THICKNESS if cls == "gear" else RING_H
    return base_mm / 1000, (base_mm + top) / 1000


@dataclass
class Look:
    pose: list  # TCP pose to send: x, y, z, qx, qy, qz, qw
    pixel: tuple  # where the part's axis lands in the photo (u, v)
    radius_px: float
    px_per_mm: float
    camera_height: float  # m above the table
    clear: bool  # the whole part in the photo, off the gripper


def project(ortho: Ortho, tcp_pose, points) -> np.ndarray:
    """Base-frame points (N x 3) to cam2's pixels with the tool at tcp_pose (nan where behind the camera)."""
    import cv2

    cal = ortho.cal
    cam_T_base = np.linalg.inv(pose_to_matrix(tcp_pose) @ cal.tcp_T_camera)
    pc = np.asarray(points, float) @ cam_T_base[:3, :3].T + cam_T_base[:3, 3]
    uv, _ = cv2.fisheye.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cal.K, cal.D)
    uv = uv.reshape(-1, 2)
    uv[pc[:, 2] <= 0.01] = np.nan
    return uv


def closeup_pose(
    ortho: Ortho,
    target,
    radius: float,
    tcp_z: float = 0.16,
    quat=TOOL_DOWN,
    margin_px: float = 40.0,
    mid_height: float = 0.008,
) -> Look:
    """The TCP pose (tool turned as quat, TCP at tcp_z, base frame) that shows the part whose axis is at target (m)
    and whose radius is `radius` (m) just above the fingers in cam2's photo, centred left-right."""
    cal = ortho.cal
    R = quat_to_matrix(quat)
    R_cam = R @ cal.tcp_T_camera[:3, :3]
    off = R @ cal.tcp_T_camera[:3, 3]  # the camera from the TCP, base frame
    n, d = ortho.n, ortho.d
    table_z = (d - n[0] * target[0] - n[1] * target[1]) / n[2]
    z = table_z + mid_height
    cam_z = tcp_z + off[2]
    w, h = cal.width, round(cal.width * 3 / 4)
    u = float(cal.K[0, 2])
    grip = ortho.gripper_mask(None)
    top = h
    if grip is not None:
        g = grip if grip.shape[:2] == (h, w) else None
        if g is not None and (g[:, round(u)] >= 128).any():
            top = int(np.argmax(g[:, round(u)] >= 128))
    f = float(cal.K[0, 0])
    rng = cam_z - z
    for _ in range(4):  # the part's size in pixels depends on its range, which depends on where it lands
        r_px = radius * f / rng
        v = top - margin_px - r_px
        ray = R_cam @ cal.pixel_to_ray(u, v)
        s = (z - cam_z) / ray[2]
        rng = s * float(np.linalg.norm(ray))
    cam_xy = np.asarray(target[:2], float) - s * ray[:2]
    pose = [*(cam_xy - off[:2]).tolist(), float(tcp_z), *(float(q) for q in quat)]
    # check: the part's outline (top and foot) inside the photo and off the gripper's mask
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = [
        (target[0] + radius * np.cos(t), target[1] + radius * np.sin(t), table_z + zz)
        for t in a
        for zz in (0.0, 2 * mid_height)
    ]
    uv = project(ortho, pose, ring)
    ok = np.isfinite(uv).all() and (uv[:, 0] >= 0).all() and (uv[:, 0] < w).all() and (uv[:, 1] >= 0).all()
    if ok and grip is not None and grip.shape[:2] == (h, w):
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        ok = bool((grip[vi, ui] < 128).all())
    return Look(pose, (u, float(v)), float(r_px), f / (rng * 1000), float(cam_z - table_z), bool(ok))


@dataclass
class Refined:
    x: float  # the part's axis, base frame (m)
    y: float
    d: float  # its diameter (mm), as the outline says
    rms: float  # the outline's distance from the fitted part (mm, rms)
    points: int  # outline points used
    coverage: float  # share of the outline's directions seen (0-1)
    tan: float  # the view's slant at the part
    view: View  # the window's orthophoto
    outline: np.ndarray  # the points used (window px)
    hole: tuple | None = None  # a carrier's centre hole: x, y (m), diameter (mm), fit rms (mm), coverage
    hole_outline: np.ndarray | None = None


def refine(
    image,
    tcp_pose,
    cls: str,
    guess,
    ortho: Ortho,
    kit: Kit | None = None,
    base_mm: float = 0.0,
    ppm: float = 2.5,
    margin: float = 0.03,
    gripper_width: float | None = None,
) -> Refined | None:
    """The part's axis from a photo that sees it from near (see the module's doc); guess: where it is (m), within
    a few cm. None when its outline is not there."""
    import cv2

    zb, zt = heights(cls, kit, base_mm)
    r0 = (kit or KITS[140]).diameter(cls) / 2000
    gx, gy = guess[:2]
    half = r0 + margin
    window = (gx - half, gx + half, gy - half, gy + half)
    zm = (zb + zt) / 2
    o = Ortho(ortho.cal, window, ppm, zm, ortho.grippers)
    view = o.rectify(image, tcp_pose, gripper_width)
    hsv = cv2.cvtColor(view.image, cv2.COLOR_BGR2HSV)
    # "partness": saturated (a colour) or dark (black), the white table neither; the threshold half-way between the
    # table and the parts in this window (Otsu), so that a blurred edge splits at its middle, not inside or outside
    partness = np.maximum(hsv[..., 1], 255 - hsv[..., 2])
    if not view.valid.any():
        return None
    t, _ = cv2.threshold(partness[view.valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    part = (view.valid & (partness > max(t, 70))).astype(np.uint8)
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # no opening: it eats tooth tips
    n, labels, stats, cents = cv2.connectedComponentsWithStats(part)
    if n < 2:
        return None
    gu, gv = view.to_pixel(gx, gy)
    expected = math.pi * (r0 * 1000 * ppm) ** 2
    best, best_d = None, None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.15 * expected:
            continue
        dist = math.hypot(cents[i][0] - gu, cents[i][1] - gv)
        if best is None or dist < best_d:
            best, best_d = i, dist
    if best is None or best_d > r0 * 1000 * ppm:
        return None
    comp = (labels == best).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len).reshape(-1, 2)
    hull = cv2.convexHull(contour)
    on_hull = np.array(
        [cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) < 0.75 for p in contour]
    )  # on the hull: 0, inside: > 0
    blocked = (~view.valid).astype(np.uint8)
    blocked[[0, -1], :] = 1
    blocked[:, [0, -1]] = 1
    blocked = cv2.dilate(blocked, np.ones((9, 9), np.uint8))
    keep = on_hull & (blocked[contour[:, 1], contour[:, 0]] == 0)
    pts = contour[keep].astype(float)
    if len(pts) < 20:
        return None
    qx, qy = view.to_base(pts[:, 0], pts[:, 1])
    q = np.stack([qx, qy], 1)

    foot = np.asarray(view.camera[:2], float)
    H = view.camera[2] - view.table_z
    x, y, r, rms, coverage = fit_discs(q, foot, H, zm, zb, zt, hole=False)
    hole, hole_pts = None, None
    if cls == "carrier":  # its centre hole: the table, white, seen through the plate
        filled = comp.copy()
        cv2.drawContours(filled, [contour.reshape(-1, 1, 2)], -1, 1, -1)
        inner = ((filled == 1) & (comp == 0) & view.valid).astype(np.uint8)
        nh, hl, hs, hc = cv2.connectedComponentsWithStats(inner)
        cu, cv_ = view.to_pixel(x, y)
        want = math.pi * (HOLE_D / 2 * ppm) ** 2
        cand = [
            i
            for i in range(1, nh)
            if 0.3 * want < hs[i, cv2.CC_STAT_AREA] < 2.0 * want and math.hypot(hc[i][0] - cu, hc[i][1] - cv_) < 8 * ppm
        ]
        if cand:
            i = min(cand, key=lambda i: math.hypot(hc[i][0] - cu, hc[i][1] - cv_))
            hcont, _ = cv2.findContours((hl == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hp = max(hcont, key=len).reshape(-1, 2)
            hp = hp[blocked[hp[:, 1], hp[:, 0]] == 0].astype(float)
            if len(hp) >= 15:
                hx, hy = view.to_base(hp[:, 0], hp[:, 1])
                fx, fy, fr, frms, fcov = fit_discs(np.stack([hx, hy], 1), foot, H, zm, 0.0, zt, hole=True)
                if fcov >= 0.6:
                    hole, hole_pts = (fx, fy, 2 * fr * 1000, frms, fcov), hp
    return Refined(
        float(x),
        float(y),
        float(2 * r * 1000),
        rms,
        len(q),
        coverage,
        float(np.hypot(x - foot[0], y - foot[1]) / H),
        view,
        pts,
        hole,
        hole_pts,
    )


def fit_discs(q: np.ndarray, foot, H: float, zm: float, zb: float, zt: float, hole: bool = False):
    """An upright cylinder (z from zb to zt above the table) fitted to outline points q (base frame, m, seen on the
    plane zm above the table from a camera H above it at foot): each point on the top's or the foot's circle, each
    scaled by its parallax about the foot. A rim (hole=False) is where the two discs together reach further: the
    top's wherever e.(axis - foot) > -r; a hole seen through (hole=True) is where both are open: the foot's there.
    Returns x, y, radius (m), rms (mm), coverage (0-1)."""
    from scipy.optimize import least_squares

    A = np.c_[2 * q, np.ones(len(q))]
    cx, cy, c = np.linalg.lstsq(A, (q**2).sum(1), rcond=None)[0]
    rc = math.sqrt(max(c + cx**2 + cy**2, 1e-9))
    mb, mt = (H - zm) / (H - zb), (H - zm) / (H - zt)

    def residual(p):
        axis, r = p[:2], p[2]
        d = q - axis
        e = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        reach = e @ (axis - foot) > -r
        m = np.where(reach != hole, mt, mb)[:, None]
        centre = foot + m * (axis - foot)
        return np.linalg.norm(q - centre, axis=1) - m[:, 0] * r

    fit = least_squares(residual, [cx, cy, rc], loss="soft_l1", f_scale=0.0007)
    x, y, r = fit.x
    res = residual(fit.x)
    ang = np.arctan2(q[:, 1] - y, q[:, 0] - x)
    coverage = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 36).astype(int))) / 36
    return float(x), float(y), float(r), float(np.sqrt(np.mean(res**2)) * 1000), float(coverage)
