"""Synthetic orthophotos of the bench, with YOLO labels: the parts detector's training data, as the robot uses it now.

On the robot each wrist-camera photo is rectified onto the table (forgis_team.ortho: 1 px per mm, x right, y away
from the robot, the lens and the perspective gone, grey where the camera saw nothing or the gripper). These images go
the same way. The parts (the organisers' CAD, rendered from above by synth_topdown.py into data/sprites/) are laid
out on the table window of calibration/table.json; a camera is put where the arm puts cam2 (its calibration, the tool
pointing down, turned, tilted, 26 to 60 cm above the table); the scene is drawn as that camera sees it, so with its
parallax (a part's top is pushed away from the camera's foot and its wall facing the camera shows, more the further
from the foot); it is photographed (a 2048x1536 fisheye photo: its resolution, exposure, vignetting, blur, noise,
JPEG); and the photo is rectified by forgis_team.ortho with the real gripper's mask, exactly as a real one is.

Classes as before: 0 carrier, 1 ring, 2 gear (planet or sun), 3 peg (a carrier's peg with no gear on it). A box is
the part as the orthophoto shows it, wall included, and whole where another part or the grey hides some of it.
Colours: the kits' real ones (black, red, green as measured on cam2's photos; yellow guessed) and random ones; which
colour is which size is random here: YOLO tells the type, the pixels the colour, forgis_team.kit the kit.
gt/<split>/<name>.json: every part's kit, colour, centre in the base frame (m), the camera: to measure the
localisation in millimetres, not only the boxes.

    python scripts/synth_ortho.py --preview 6          # datasets/gears_ortho_v2/preview.jpg
    python scripts/synth_ortho.py                      # 2400 train, 300 val, 300 test (~1 s an image a worker)
    python scripts/train_yolo.py --data datasets/gears_ortho_v2/data.yaml --imgsz 1216 --device 0 --epochs 100 \\
        --name gears_ortho_v2

The same seed gives the same images.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from synth_topdown import CLASSES, charuco_sheet, hsv_bgr, load_sprites, smooth_noise

from forgis_team.calibration import pose_to_matrix
from forgis_team.config import DATA, ROOT
from forgis_team.kit import KITS, N_PLANETS, PEG_D, Kit
from forgis_team.ortho import Ortho

SPPM = 2.0  # the scene's px per mm: drawn finer than the orthophotos (1 px/mm), then photographed
Z_MAP = 10.0  # mm: the plane the orthophotos are mapped on (forgis_team.ortho's z_map; set from it at the start)
DRAW_ORDER = {"carrier": 0, "gear": 1, "ring": 2}
TOOL_DOWN = Rotation.from_quat([-0.99975, 0.0137, 0.0157, 0.0084])  # the tool pointing down over the bench
# BGR as cam2 shows them from ~30 cm (measured on the bench photos); higher up the exposure rises and the light
# colours clip toward white (the green goes pale, the red stays red); yellow was not on the bench: a guess
PALETTE = {
    "black": (0.085, 0.075, 0.075),
    "red": (0.06, 0.04, 0.42),
    "green": (0.50, 0.95, 0.50),
    "yellow": (0.06, 0.80, 0.95),
}


@dataclass
class Piece:
    cls: str
    kit: Kit
    colour: str  # a PALETTE name, or "random"
    x: float  # mm in the window, from its far-left corner: x right, y toward the robot (as the image)
    y: float
    rot: float  # degrees, as cv2 turns an image
    base: float  # mm above the table
    on: str = "table"  # table | peg | centre (the sun) | carrier (the ring)
    carrier: int = -1


def peg_xy(kit: Kit, c: Piece) -> np.ndarray:
    a = np.radians(-c.rot + 90.0 * np.arange(N_PLANETS))
    return np.stack([c.x + kit.peg_r * np.cos(a), c.y + kit.peg_r * np.sin(a)], 1)


# ---------------------------------------------------------------- the layout


def place(rng, discs, r, size, gap):
    for _ in range(300):
        x, y = rng.uniform(r + 5, size[0] - r - 5), rng.uniform(r + 5, size[1] - r - 5)
        if all(math.hypot(x - a, y - b) >= r + rr + gap for a, b, rr in discs):
            discs.append((x, y, r))
            return x, y
    return None


def sample_layout(rng, size):
    """One to four kits, each its own colour and size, mostly loose as the judges lay them out, sometimes half built."""
    n = rng.choice([1, 2, 3, 4], p=[0.3, 0.3, 0.28, 0.12])
    sizes = rng.choice(list(KITS), n, replace=False)
    names = list(rng.choice(list(PALETTE), n, replace=False))
    names = [c if rng.random() > 0.2 else "random" for c in names]
    gap = rng.uniform(3.0, 60.0)
    pieces, discs = [], []
    for size_mm, colour in zip(sizes, names):
        kit = KITS[int(size_mm)]
        loose, ring_on = 5, False
        if rng.random() < 0.92 and (spot := place(rng, discs, kit.carrier_d / 2, size, gap)):
            ci = len(pieces)
            pieces.append(Piece("carrier", kit, colour, *spot, rng.uniform(0, 360), 0.0))
            if rng.random() < 0.35:  # an assembly in progress: planets, then the sun, then the ring
                mounted = rng.choice(N_PLANETS, size=rng.integers(1, N_PLANETS + 1), replace=False)
                for k in mounted:
                    px, py = peg_xy(kit, pieces[ci])[k]
                    pieces.append(Piece("gear", kit, colour, px, py, rng.uniform(0, 360), kit.plate_top, "peg", ci))
                loose -= len(mounted)
                if len(mounted) == N_PLANETS and rng.random() < 0.6:
                    pieces.append(Piece("gear", kit, colour, *spot, rng.uniform(0, 360), kit.plate_top, "centre", ci))
                    loose -= 1
                    if rng.random() < 0.5:
                        pieces.append(
                            Piece("ring", kit, colour, *spot, rng.uniform(0, 360), kit.plate_top, "carrier", ci)
                        )
                        ring_on = True
        if not ring_on and rng.random() < 0.9 and (spot := place(rng, discs, kit.ring_od / 2, size, gap)):
            pieces.append(Piece("ring", kit, colour, *spot, rng.uniform(0, 360), 0.0))
        for _ in range(loose):
            if rng.random() < 0.9 and (spot := place(rng, discs, kit.gear_d / 2, size, gap)):
                pieces.append(Piece("gear", kit, colour, *spot, rng.uniform(0, 360), 0.0))
    return pieces


def sample_camera(rng, pieces, ortho):
    """A tool pose as the arm takes photos: over the parts, tool down, turned any way, tilted a little."""
    x0, x1, _, y1 = ortho.window
    if pieces and rng.random() < 0.7:
        p = pieces[rng.integers(len(pieces))]
        x, y = x0 + p.x / 1000 + rng.normal(0, 0.15), y1 - p.y / 1000 + rng.normal(0, 0.15)
    else:
        x, y = rng.uniform(x0 + 0.1, x1 - 0.1), rng.uniform(0.40, 0.90)
    x, y = float(np.clip(x, x0 + 0.05, x1 - 0.05)), float(np.clip(y, 0.38, 0.95))
    z = rng.uniform(0.10, 0.45)
    r = (
        Rotation.from_euler("z", rng.uniform(-180, 180), degrees=True)
        * TOOL_DOWN
        * Rotation.from_euler("xy", rng.uniform(-12, 12, 2), degrees=True)
    )
    return [x, y, z, *r.as_quat()]


# ---------------------------------------------------------------- the scene as the camera sees it, on the z_map plane


def lit(levels, rot, light, ambient, rng):
    """The part turned by rot at SPPM: top height (mm), alpha, the top's light, and its walls' light by their facing."""
    sprite = min((lv for lv in levels if lv.ppm >= SPPM), key=lambda lv: lv.ppm, default=levels[0])
    n0 = sprite.alpha.shape[0]
    a = np.maximum(sprite.alpha, 1e-6)
    nx, ny, nz, height = (sprite.maps[..., i] / a for i in range(4))
    t = math.radians(rot)
    c, si = math.cos(t), math.sin(t)
    lx, ly, lz = light  # the light into the sprite's frame (cv2 turns by [[c, s], [-s, c]])
    lam = (nx * (c * lx - si * ly) + ny * (si * lx + c * ly) + nz * lz) / (np.sqrt(nx**2 + ny**2 + nz**2) + 1e-6)
    shade = ambient + (1 - ambient) * np.clip(lam, 0, 1)
    shade *= 1 + rng.uniform(0, 0.06) * smooth_noise(rng, shade.shape, 6)
    k = SPPM / sprite.ppm
    n1 = math.ceil(n0 * k) | 1
    M = cv2.getRotationMatrix2D(((n0 - 1) / 2, (n0 - 1) / 2), rot, k)
    M[:, 2] += (n1 - 1) / 2 - (n0 - 1) / 2
    src = np.dstack([height * sprite.alpha, shade * sprite.alpha, sprite.alpha]).astype(np.float32)
    out = cv2.warpAffine(src, M, (n1, n1), flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = out[..., 2]
    am = np.maximum(alpha, 1e-6)
    return out[..., 0] / am, alpha, out[..., 1] / am


def wall_light(mask, light, ambient):
    """A wall's light from the outline's facing (horizontal normals): the teeth's flanks catch it differently."""
    g = cv2.GaussianBlur(mask, (0, 0), 1.2)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    norm = np.sqrt(gx**2 + gy**2) + 1e-6
    lam = (-gx * light[0] - gy * light[1]) / norm  # the outward normal is down the gradient
    return 0.6 * ambient + (1 - ambient) * np.clip(lam, 0, 1)


class Scene:
    def __init__(self, rgb):
        self.rgb = rgb
        h, w = rgb.shape[:2]
        self.ident = np.full((h, w), -1, np.int16)


def table(rng, shape):
    h, w = shape
    base = rng.uniform(1.0, 1.35) * rng.uniform(0.985, 1.015, 3).astype(np.float32)  # white: clips in most photos
    img = np.ones((h, w, 3), np.float32) * base
    img *= (1 + rng.uniform(0.03, 0.12) * smooth_noise(rng, (h, w), 3))[..., None]  # the ceiling lights, unevenly
    img *= (1 + rng.uniform(0.0, 0.02) * smooth_noise(rng, (h, w), 40))[..., None]
    if rng.random() < 0.4:  # a broad shadow: the arm, someone leaning over
        blob = np.clip(smooth_noise(rng, (h, w), 2) - rng.uniform(0.3, 1.2), 0, None)
        img *= (1 - rng.uniform(0.1, 0.35) * np.clip(blob, 0, 1))[..., None]
    return img


def room_edges(scene, rng):
    """Where the real table ends a little inside the measured window: its edge, the room beyond."""
    w = scene.rgb.shape[1]
    for side in ("left", "right", "top"):
        if rng.random() < 0.35:
            d = int(rng.uniform(2, 30) * SPPM)
            colour = np.float32(rng.uniform(0.1, 0.6)) * rng.uniform(0.8, 1.2, 3).astype(np.float32)
            sl = {"left": np.s_[:, :d], "right": np.s_[:, w - d :], "top": np.s_[:d, :]}[side]
            scene.rgb[sl] = colour * (1 + 0.3 * smooth_noise(rng, scene.rgb[sl].shape[:2], 8))[..., None]


def distractors(scene, rng, sheet):
    h, w = scene.rgb.shape[:2]
    if rng.random() < 0.2:  # the calibration sheet
        k = rng.uniform(25, 45) * SPPM / 84.0  # 84 px a square in the generated sheet
        M = cv2.getRotationMatrix2D((250, 350), rng.uniform(0, 360), k)
        M[:, 2] = np.array((rng.uniform(0, w), rng.uniform(0, h))) - M[:, :2] @ np.array((250.0, 350.0))
        warped = cv2.warpAffine(sheet, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
        m = cv2.warpAffine(np.ones_like(sheet), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
        scene.rgb[:] = scene.rgb * (1 - m) + warped * rng.uniform(0.9, 1.1) * m
    for _ in range(rng.poisson(0.4)):  # tape
        mask = np.zeros((h, w), np.uint8)
        p = rng.uniform((0, 0), (w, h), (2, 2)).astype(int)
        cv2.line(mask, tuple(map(int, p[0])), tuple(map(int, p[1])), 255, int(rng.uniform(15, 50) * SPPM))
        m = (mask.astype(np.float32) / 255 * rng.uniform(0.5, 1.0))[..., None]
        scene.rgb[:] = scene.rgb * (1 - m) + hsv_bgr(rng.random(), rng.uniform(0, 0.8), rng.uniform(0.3, 1.0)) * m
    for _ in range(rng.poisson(0.4)):  # cables
        mask = np.zeros((h, w), np.uint8)
        ctrl = rng.uniform((-100, -100), (w + 100, h + 100), (4, 2))
        t = np.linspace(0, 1, 80)[:, None]
        curve = (1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1] + 3 * (1 - t) * t**2 * ctrl[2] + t**3 * ctrl[3]
        cv2.polylines(mask, [curve.astype(np.int32)], False, 255, int(rng.uniform(4, 10) * SPPM), cv2.LINE_AA)
        m = (mask.astype(np.float32) / 255)[..., None]
        scene.rgb[:] = scene.rgb * (1 - m) + np.float32(rng.uniform(0.03, 0.5)) * m
    for _ in range(rng.poisson(0.3)):  # something dark lying there: a phone, a tool
        mask = np.zeros((h, w), np.uint8)
        c = rng.uniform((0, 0), (w, h))
        size = rng.uniform(30, 160, 2) * SPPM
        box = cv2.boxPoints(((float(c[0]), float(c[1])), (float(size[0]), float(size[1] * 0.5)), rng.uniform(0, 180)))
        cv2.fillConvexPoly(mask, box.astype(np.int32), 255, cv2.LINE_AA)
        m = (mask.astype(np.float32) / 255)[..., None]
        scene.rgb[:] = scene.rgb * (1 - m) + np.float32(rng.uniform(0.03, 0.3)) * m


def render(rng, pieces, sprites, foot, cam_h, light, ambient, scene):
    """Every part as the camera sees it: layer by layer from the table up, each height pushed away from the camera's
    foot by the parallax (a homothety about the foot), so that the higher layers cover the lower ones as they do in
    the photo. Returns each part's silhouette: its box (scene px) and area, and the free pegs."""
    h, w = scene.rgb.shape[:2]

    def m(z):  # the parallax: a point z mm above the table seen on the Z_MAP plane, scaled about the foot
        return (cam_h - Z_MAP) / (cam_h - z)

    cu, cv = foot
    drawn, sil = [], {}
    colours = {}
    for i, p in enumerate(pieces):
        key = (p.kit.size, p.colour)
        if key not in colours:
            if p.colour == "random":
                colours[key] = hsv_bgr(rng.random(), rng.uniform(0.2, 1.0), rng.uniform(0.15, 1.0)) * rng.uniform(
                    0.8, 1.3
                )
            else:
                colours[key] = np.float32(PALETTE[p.colour]) * rng.uniform(0.8, 1.2) * rng.uniform(0.95, 1.05, 3)
        colour = (colours[key] * rng.uniform(0.95, 1.05)).astype(np.float32)
        top, alpha, shade = lit(sprites[p.kit.size, p.cls], p.rot, light, ambient, rng)
        hz = np.where(alpha > 0.01, top + p.base, -1.0).astype(np.float32)
        n1 = alpha.shape[0]
        u, v = p.x * SPPM - 0.5, p.y * SPPM - 0.5
        r = math.hypot(u - cu, v - cv)
        zmax = float(hz.max())
        span = (r + n1 / 2) * (m(zmax) - m(p.base))
        layers = max(3, math.ceil(span / 2.0) + 1)  # at most 2 scene px (1 orthophoto px) from a layer to the next
        zs = np.linspace(p.base, zmax, layers)
        for j, z in enumerate(zs):
            drawn.append((float(z), DRAW_ORDER[p.cls], i, j))
        # the box of every layer together: the lowest and the highest layer's
        corners = []
        for z in (p.base, zmax):
            s = m(z)
            cx, cy = cu + s * (u - cu), cv + s * (v - cv)
            half = s * n1 / 2 + 2
            corners += [(cx - half, cy - half), (cx + half, cy + half)]
        c = np.array(corners)
        X0, Y0 = int(max(math.floor(c[:, 0].min()), 0)), int(max(math.floor(c[:, 1].min()), 0))
        X1, Y1 = int(min(math.ceil(c[:, 0].max()), w)), int(min(math.ceil(c[:, 1].max()), h))
        sil[i] = {
            "win": (X0, Y0, X1, Y1),
            "acc": np.zeros((max(Y1 - Y0, 1), max(X1 - X0, 1)), np.float32),
            "alpha": alpha,
            "hz": hz,
            "u": u,
            "v": v,
            "zs": zs,
            "walls": {},
            "colour": colour,
            "top": colour * shade[..., None],
            "wall_k": rng.uniform(0.45, 0.85),
        }
    # painter's order: by height, then carrier, gear, ring
    for z, _, i, j in sorted(drawn):
        p, P = pieces[i], sil[i]
        X0, Y0, X1, Y1 = P["win"]
        alpha, hz, zs, walls = P["alpha"], P["hz"], P["zs"], P["walls"]
        n1 = alpha.shape[0]
        s = m(z)
        ccx, ccy = cu + s * (P["u"] - cu), cv + s * (P["v"] - cv)
        half = s * n1 / 2 + 2
        lx0, ly0 = max(int(ccx - half), X0), max(int(ccy - half), Y0)
        lx1, ly1 = min(int(ccx + half) + 2, X1), min(int(ccy + half) + 2, Y1)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        step = zs[1] - zs[0]
        cut = hz >= z - 1e-3
        mask = alpha * cut
        area = float(cut.sum())  # the outline changes with the height (a carrier's plate, then its pegs)
        key = min(walls, key=lambda a: abs(a - area)) if walls else None
        if key is None or abs(key - area) > 0.02 * area:
            walls[area] = P["colour"] * wall_light(mask, light, ambient)[..., None]
            key = area
        rise = (z - p.base) / max(zs[-1] - p.base, 1e-3)
        wall = walls[key] * np.float32(P["wall_k"] * (0.75 + 0.25 * rise))
        col = np.where((hz < z + step - 1e-3)[..., None], P["top"], wall)
        src = np.dstack([col * mask[..., None], mask]).astype(np.float32)
        M = np.float32([[s, 0, ccx - s * (n1 - 1) / 2 - lx0], [0, s, ccy - s * (n1 - 1) / 2 - ly0]])
        out = cv2.warpAffine(src, M, (lx1 - lx0, ly1 - ly0), flags=cv2.INTER_LINEAR, borderValue=0)
        a = out[..., 3:4]
        rgb = scene.rgb[ly0:ly1, lx0:lx1]
        rgb[:] = rgb * (1 - a) + out[..., :3]
        scene.ident[ly0:ly1, lx0:lx1][a[..., 0] > 0.5] = i
        acc = P["acc"][ly0 - Y0 : ly1 - Y0, lx0 - X0 : lx1 - X0]
        np.maximum(acc, a[..., 0], out=acc)
    boxes = {}
    for i, s in sil.items():
        X0, Y0, X1, Y1 = s["win"]
        ys, xs = np.nonzero(s["acc"] > 0.5)
        if len(xs) == 0:
            boxes[i] = None
            continue
        boxes[i] = (X0 + xs.min(), Y0 + ys.min(), X0 + xs.max() + 1, Y0 + ys.max() + 1, len(xs))
    return boxes, m


def shadows(scene, rng, pieces, sprites, foot, m, light):
    """Soft shadows on the table, before the parts: the lights are many and above."""
    h, w = scene.rgb.shape[:2]
    lx, ly, lz = light
    horiz = math.hypot(lx, ly)
    reach = rng.uniform(0.1, 0.6) / max(lz, 0.3)  # mm of shadow per mm of height
    dx, dy = (-lx / horiz, -ly / horiz) if horiz > 0.05 else (0.0, 0.0)
    shade = np.zeros((h, w), np.float32)
    cu, cv = foot
    for p in pieces:
        if p.base > 0:
            continue
        sprite = sprites[p.kit.size, p.cls][-1]  # the coarsest: a shadow is blurred anyway
        n0 = sprite.alpha.shape[0]
        k = SPPM / sprite.ppm * m(0.0)
        tall = 16.0 if p.cls != "carrier" else p.kit.plate_top
        u = cu + m(0.0) * (p.x * SPPM - 0.5 - cu) + dx * tall * reach * SPPM
        v = cv + m(0.0) * (p.y * SPPM - 0.5 - cv) + dy * tall * reach * SPPM
        M = cv2.getRotationMatrix2D(((n0 - 1) / 2, (n0 - 1) / 2), p.rot, k)
        M[0, 2] += u - (n0 - 1) / 2
        M[1, 2] += v - (n0 - 1) / 2
        np.maximum(shade, cv2.warpAffine(sprite.alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0), out=shade)
    shade = cv2.GaussianBlur(shade, (0, 0), rng.uniform(2.0, 8.0) * SPPM)
    scene.rgb *= (1 - rng.uniform(0.08, 0.35) * shade)[..., None]


# ---------------------------------------------------------------- the photo, then the orthophoto


class Camera:
    """cam2: every pixel's ray (camera frame), once; a scene on the Z_MAP plane photographed from a tool pose."""

    def __init__(self, ortho: Ortho):
        cal = ortho.cal
        self.ortho, self.cal = ortho, cal
        self.w, self.h = cal.width, round(cal.width * 3 / 4)
        uu, vv = np.meshgrid(np.arange(self.w, dtype=np.float64), np.arange(self.h, dtype=np.float64))
        pts = np.stack([uu, vv], -1).reshape(-1, 1, 2)
        und = cv2.fisheye.undistortPoints(pts, cal.K, cal.D).reshape(self.h, self.w, 2)
        self.rays = np.dstack([und, np.ones((self.h, self.w))]).astype(np.float32)
        r2 = ((uu - cal.K[0, 2]) ** 2 + (vv - cal.K[1, 2]) ** 2) / (self.w / 2) ** 2
        self.r2 = r2.astype(np.float32)
        self.coarse = Ortho(cal, ortho.window, 0.05, ortho.z_map, ortho.grippers)  # 1 px per 2 cm: what a pose sees

    def where(self, tcp_pose):
        """The camera's position (base frame, m) and its height above the table (mm) under it."""
        T = pose_to_matrix(tcp_pose) @ self.cal.tcp_T_camera
        o = T[:3, 3]
        n, d = self.ortho.n, self.ortho.d
        table_z = (d - n[0] * o[0] - n[1] * o[1]) / n[2]
        return T, o, (o[2] - table_z) * 1000

    def photo(self, scene_rgb, tcp_pose, rng, room):
        T, o, _ = self.where(tcp_pose)
        R = T[:3, :3].astype(np.float32)
        n = self.ortho.n.astype(np.float32)
        d = self.rays @ R.T
        nd = d @ n
        s = (self.ortho.d + n[2] * self.ortho.z_map - float(n @ o)) / np.where(np.abs(nd) > 1e-6, nd, 1e-6)
        x0, _, _, y1 = self.ortho.window
        X = o[0] + s * d[..., 0]
        Y = o[1] + s * d[..., 1]
        mu = ((X - x0) * 1000 * SPPM - 0.5).astype(np.float32)
        mv = ((y1 - Y) * 1000 * SPPM - 0.5).astype(np.float32)
        mu[s <= 0] = -1e4
        img = cv2.remap(scene_rgb, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=room)
        return img

    def expose(self, img, rng, gain):
        """The camera: exposure, white balance, vignetting, blur, a tone curve whose shoulder washes the light colours
        out toward white without flattening them (the green goes pale, the red stays red), noise."""
        img = img * (gain * rng.uniform(0.94, 1.06, 3)).astype(np.float32)
        img *= (1 - rng.uniform(0.1, 0.45) * self.r2)[..., None]
        sigma = rng.uniform(0.3, 1.6)
        img = cv2.GaussianBlur(img, (0, 0), sigma)
        knee = np.float32(rng.uniform(0.65, 0.9))
        img = np.where(img > knee, knee + (1 - knee) * np.tanh((img - knee) / (1 - knee)), img)
        img = img * 255 + rng.standard_normal(img.shape, dtype=np.float32) * np.float32(rng.uniform(0.5, 5))
        img = np.clip(img, 0, 255).astype(np.uint8)
        gamma = rng.uniform(0.85, 1.15)
        img = cv2.LUT(img, (255 * (np.arange(256) / 255) ** gamma).astype(np.uint8))
        _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(75, 96))])
        return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def make_image(rng, sprites, sheet, camera: Camera, pieces=None):
    """One orthophoto of a layout (a new one, or `pieces`: the same parts seen again from another pose)."""
    ortho = camera.ortho
    W, H = ortho.size
    size_mm = (W / ortho.ppm, H / ortho.ppm)
    if pieces is None:
        pieces = sample_layout(rng, size_mm)
    for _ in range(20):  # a view that shows a fair share of the table, not mostly gripper and room
        tcp = sample_camera(rng, pieces, ortho)
        _, o, cam_h = camera.where(tcp)
        mx, my, _ = camera.coarse.maps(tcp, (camera.w, camera.h))
        if cam_h > 150 and camera.coarse.seen(mx, my, (camera.w, camera.h)).mean() > 0.3:
            break
    x0, _, _, y1 = ortho.window
    foot = ((o[0] - x0) * 1000 * SPPM - 0.5, (y1 - o[1]) * 1000 * SPPM - 0.5)
    k = round(SPPM / ortho.ppm)
    scene = Scene(table(rng, (H * k, W * k)))
    room_edges(scene, rng)
    distractors(scene, rng, sheet)
    az, el = rng.uniform(0, 2 * np.pi), math.radians(rng.uniform(50, 90))
    light = (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
    ambient = rng.uniform(0.45, 0.8)

    def m(z):
        return (cam_h - Z_MAP) / (cam_h - z)

    shadows(scene, rng, pieces, sprites, foot, m, light)
    boxes, _ = render(rng, pieces, sprites, foot, cam_h, light, ambient, scene)

    room = tuple(float(v) for v in rng.uniform(0.05, 0.5, 3))
    photo = camera.photo(scene.rgb, tcp, rng, room)
    # the exposure rises with the camera (more dark room in its view): ~1 at 30 cm, ~2 at 50 cm (the bench photos)
    gain = float(np.clip(1.0 + 4.0 * (cam_h / 1000 - 0.32), 0.75, 2.2) * math.exp(rng.normal(0, 0.15)))
    photo = camera.expose(photo, rng, gain)
    view = ortho.rectify(photo, tcp)
    labels, gt = annotate(pieces, boxes, scene, view, foot, cam_h, ortho)
    gt.update(
        {"tcp_pose": [float(v) for v in tcp], "camera": [float(v) for v in o], "camera_height_mm": cam_h, "gain": gain}
    )
    _, jpg = cv2.imencode(".jpg", view.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return jpg, labels, gt


# ---------------------------------------------------------------- labels


def yolo_line(c, box, W, H):
    x0, y0, x1, y1 = box
    return f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def clip(box, W, H):
    x0, y0, x1, y1 = box
    c = [max(x0, 0.0), max(y0, 0.0), min(x1, W), min(y1, H)]
    inside = max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1]) / max((x1 - x0) * (y1 - y0), 1e-6)
    return c, inside


def annotate(pieces, boxes, scene, view, foot, cam_h, ortho):
    W, H = ortho.size
    k = round(SPPM / ortho.ppm)  # scene px per orthophoto px
    seen = view.valid.repeat(k, 0).repeat(k, 1)
    visible_px = np.bincount(scene.ident[seen & (scene.ident >= 0)].ravel(), minlength=len(pieces))
    x0, _, _, y1 = ortho.window
    gt = {
        "window": list(ortho.window),
        "ppm": ortho.ppm,
        "z_map_mm": Z_MAP,
        "size": [W, H],
        "instances": [],
        "pegs": [],
        "valid_share": round(float(view.valid.mean()), 3),
    }
    lines, labelled = [], []
    for i, p in enumerate(pieces):
        b = boxes.get(i)
        if b is None:
            box, inside, vis = [0, 0, 0, 0], 0.0, 0.0
        else:
            box, inside = clip([b[0] / k, b[1] / k, b[2] / k, b[3] / k], W, H)
            vis = float(visible_px[i] / max(b[4], 1))
        ok = inside >= 0.4 and vis >= 0.3
        labelled.append(ok)
        gt["instances"].append(
            {
                "cls": p.cls,
                "kit": int(p.kit.size),
                "colour": p.colour,
                "x": round(x0 + p.x / 1000, 5),
                "y": round(y1 - p.y / 1000, 5),  # base frame, m: the part's axis
                "yaw_deg": round(p.rot % 90 if p.cls == "carrier" else p.rot % 360, 2),
                "base_mm": p.base,
                "on": p.on,
                "carrier": p.carrier,
                "visible": round(vis, 3),
                "inside": round(inside, 3),
                "box": [round(float(v), 1) for v in box],
            }
        )
    for i, p in enumerate(pieces):  # a carrier under its ring: there when the ring is
        if p.cls == "ring" and p.on == "carrier" and labelled[i]:
            labelled[p.carrier] = gt["instances"][p.carrier]["inside"] >= 0.4
    for i, p in enumerate(pieces):
        gt["instances"][i]["labelled"] = bool(labelled[i])
        if labelled[i]:
            lines.append(yolo_line(CLASSES.index(p.cls), gt["instances"][i]["box"], W, H))
    cu, cv = foot

    def m(z):
        return (cam_h - Z_MAP) / (cam_h - z)

    for ci, c in enumerate(pieces):  # the free pegs: a box from the peg's foot on the plate to its top
        if c.cls != "carrier":
            continue
        mounted = {tuple(np.round((g.x, g.y), 3)) for g in pieces if g.on == "peg" and g.carrier == ci}
        for px, py in peg_xy(c.kit, c):
            on = (round(px, 3), round(py, 3)) in mounted
            u, v = px * SPPM - 0.5, py * SPPM - 0.5
            ext = []
            for z in (c.kit.plate_top, c.kit.peg_top):
                s = m(z)
                cx, cy, r = cu + s * (u - cu), cv + s * (v - cv), s * PEG_D / 2 * SPPM
                ext.append((cx - r, cy - r, cx + r, cy + r))
            e = np.array(ext)
            box, inside = clip(
                [
                    (e[:, 0].min() + 0.5) / k,
                    (e[:, 1].min() + 0.5) / k,
                    (e[:, 2].max() + 0.5) / k,
                    (e[:, 3].max() + 0.5) / k,
                ],
                W,
                H,
            )
            s = m(c.kit.peg_top)
            tx, ty, r = cu + s * (u - cu), cv + s * (v - cv), s * PEG_D / 2 * SPPM * 0.8
            yy, xx = np.ogrid[: scene.ident.shape[0], : scene.ident.shape[1]]
            X0, X1 = max(int(tx - r), 0), min(int(tx + r) + 2, scene.ident.shape[1])
            Y0, Y1 = max(int(ty - r), 0), min(int(ty + r) + 2, scene.ident.shape[0])
            frac = 0.0
            if X1 > X0 and Y1 > Y0:
                disc = (xx[:, X0:X1] - tx) ** 2 + (yy[Y0:Y1] - ty) ** 2 <= r * r
                if disc.any():
                    frac = float(((scene.ident[Y0:Y1, X0:X1] == ci) & seen[Y0:Y1, X0:X1])[disc].mean())
            ok = (not on) and inside >= 0.6 and frac >= 0.6 and labelled[ci]
            gt["pegs"].append(
                {
                    "carrier": ci,
                    "x": round(x0 + px / 1000, 5),
                    "y": round(y1 - py / 1000, 5),
                    "mounted": bool(on),
                    "visible": round(frac, 3),
                    "inside": round(inside, 3),
                    "box": [round(float(b), 1) for b in box],
                    "labelled": bool(ok),
                }
            )
            if ok:
                lines.append(yolo_line(CLASSES.index("peg"), box, W, H))
    return lines, gt


# ---------------------------------------------------------------- dataset

_WORKER = {}


def _init_worker(cache):
    global Z_MAP
    cv2.setNumThreads(1)
    ortho = Ortho.load()
    Z_MAP = ortho.z_map * 1000
    if abs(SPPM / ortho.ppm - round(SPPM / ortho.ppm)) > 1e-9:
        raise SystemExit(f"the scene's {SPPM} px/mm must be a whole multiple of the orthophotos' {ortho.ppm}")
    _WORKER["sprites"] = load_sprites(Path(cache))
    _WORKER["sheet"] = charuco_sheet()
    _WORKER["camera"] = Camera(ortho)


def _make_chunk(job):
    out, split, start, stop, seed = job
    rng = np.random.default_rng([seed, start])
    for i in range(start, stop):
        jpg, lines, gt = make_image(rng, _WORKER["sprites"], _WORKER["sheet"], _WORKER["camera"])
        name = f"{split}_{i:05d}"
        (out / "images" / split / f"{name}.jpg").write_bytes(jpg.tobytes())
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), newline="\n")
        (out / "gt" / split / f"{name}.json").write_text(json.dumps(gt))
    return stop - start


def write_split(out, split, n, seed, cache, workers):
    from concurrent.futures import ProcessPoolExecutor

    for d in ("images", "labels", "gt"):
        (out / d / split).mkdir(parents=True, exist_ok=True)
    jobs = [(out, split, a, min(a + 10, n), seed) for a in range(0, n, 10)]
    done = 0
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(cache),)) as ex:
        for k in ex.map(_make_chunk, jobs):
            done += k
            if done % 100 < k or done == n:
                print(f"  {split}: {done}/{n}", flush=True)


def _make_layout(job):
    out, layout, views, seed = job
    rng = np.random.default_rng([seed, layout])
    camera = _WORKER["camera"]
    W, H = camera.ortho.size
    pieces = sample_layout(rng, (W / camera.ortho.ppm, H / camera.ortho.ppm))
    for v in range(views):
        jpg, lines, gt = make_image(rng, _WORKER["sprites"], _WORKER["sheet"], camera, pieces=pieces)
        gt["layout"] = layout
        name = f"test_{layout:04d}_{v:02d}"
        (out / "images" / "test" / f"{name}.jpg").write_bytes(jpg.tobytes())
        (out / "labels" / "test" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), newline="\n")
        (out / "gt" / "test" / f"{name}.json").write_text(json.dumps(gt))
    return views


def write_multiview(out, layouts, views, seed, cache, workers):
    """Layouts each seen from several poses (the same parts, the photos as in a survey): scripts/eval_world.py
    --multiview merges each layout's photos and measures the merged parts."""
    from concurrent.futures import ProcessPoolExecutor

    for d in ("images", "labels", "gt"):
        (out / d / "test").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(cache),)) as ex:
        done = 0
        for k in ex.map(_make_layout, [(out, i, views, seed) for i in range(layouts)]):
            done += k
            print(f"  {done}/{layouts * views}", flush=True)


def preview(out, n, seed, cache):
    import time

    _init_worker(str(cache))
    rng = np.random.default_rng(seed)
    colours = [(60, 180, 75), (230, 50, 50), (0, 200, 255), (255, 0, 255)]
    tiles = []
    for _ in range(n):
        t = time.time()
        jpg, lines, gt = make_image(rng, _WORKER["sprites"], _WORKER["sheet"], _WORKER["camera"])
        img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        for line in lines:
            c, x, y, w, h = map(float, line.split())
            p0 = (int((x - w / 2) * W), int((y - h / 2) * H))
            p1 = (int((x + w / 2) * W), int((y + h / 2) * H))
            cv2.rectangle(img, p0, p1, colours[int(c)], 2)
        cu = (gt["camera"][0] - gt["window"][0]) * 1000
        cv = (gt["window"][3] - gt["camera"][1]) * 1000
        cv2.drawMarker(img, (int(cu), int(cv)), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(
            img,
            f"cam {gt['camera_height_mm']:.0f} mm, gain {gt['gain']:.2f}, {len(lines)} boxes",
            (10, H - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(img)
        print(f"  {time.time() - t:.1f} s, {len(lines)} boxes, camera {gt['camera_height_mm']:.0f} mm up")
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", out / "preview.jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "gears_ortho_v2")
    ap.add_argument("--train", type=int, default=2400)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0, help="only write preview.jpg with this many samples")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--multiview",
        type=int,
        default=0,
        help="instead: this many layouts, each photographed from --views poses (to test merging photos), in --out",
    )
    ap.add_argument("--views", type=int, default=6)
    args = ap.parse_args()
    cache = DATA / "sprites"
    load_sprites(cache)  # renders the sprites once, if needed, before the workers start
    if args.preview:
        preview(args.out, args.preview, args.seed + 99, cache)
        return
    if args.multiview:
        write_multiview(args.out, args.multiview, args.views, args.seed + 7, cache, args.workers)
        return
    for k, (split, n) in enumerate((("train", args.train), ("val", args.val), ("test", args.test))):
        write_split(args.out, split, n, args.seed * 10 + k, cache, args.workers)
    (args.out / "data.yaml").write_text(  # no path: Ultralytics then takes this file's folder, on any machine
        "train: images/train\nval: images/val\ntest: images/test\n"
        + "names:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        newline="\n",
    )
    print("wrote", args.out / "data.yaml")


if __name__ == "__main__":
    main()
