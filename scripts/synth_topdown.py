"""Synthetic top-down images of the gear kits with YOLO labels: training data for the parts detector.

Orthographic renders of the organisers' CAD seen from above (no perspective, no lens distortion yet), composed on
random tables: loose parts as the judges might lay them out, assemblies in progress, sometimes a second kit,
distractors (a ChArUco sheet, cables, tape) and the gripper's fingers in the view. Colours, light, shadows, blur,
noise and JPEG quality are random (domain randomisation): the real parts' colours and the cell's light vary.

Classes: 0 carrier, 1 ring, 2 gear (planets and sun are one part), 3 peg (a carrier's peg with no gear on it).
Next to each image's label file, gt/<split>/<name>.json holds the ground truth in pixels and millimetres (scale,
centres, kit sizes, carriers' turn), to measure the localisation error and not only the detection score.

    python scripts/synth_topdown.py --train 1200 --val 200 --test 200    # datasets/gears_synth_v1/
    python scripts/synth_topdown.py --preview 12      # only preview.jpg: a mosaic of samples with their boxes

It reads the organisers' STL files (TEAM_CAD_DIR in .env, else data/cad/) and keeps the parts' renders in
data/sprites/. The same seed gives the same images.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from forgis_team.config import DATA, ROOT
from forgis_team.kit import KITS, N_PLANETS, PEG_D, Kit

CLASSES = ("carrier", "ring", "gear", "peg")
W, H = 640, 480
SPRITE_PPM = 6.0  # the sprites' resolution, px per mm (scenes use at most SCALE_RANGE[1])
SCALE_RANGE = (0.5, 3.0)  # px per mm: from the whole table (cam2 high up) to a close look at one part
TABLE_MM = (900.0, 650.0)  # where the parts lie
DRAW_ORDER = {"carrier": 0, "gear": 1, "ring": 2}
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
R2 = ((XX - W / 2) ** 2 + (YY - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)  # for the lens' vignetting


# ---------------------------------------------------------------- sprites: the parts seen from above


def load_stl(path):
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        vals = [
            list(map(float, line.split()[1:4]))
            for line in data.decode("ascii", "ignore").splitlines()
            if line.strip().startswith("vertex")
        ]
        return np.array(vals, float).reshape(-1, 3, 3)
    n = int.from_bytes(data[80:84], "little")
    rec = np.frombuffer(data[84 : 84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


@dataclass
class Sprite:
    maps: np.ndarray  # (n, n, 4) float32, times alpha: the top surface's normal (x right, y down, z up), its height
    alpha: np.ndarray  # (n, n) float32; the part's axis is at the centre pixel
    ppm: float = SPRITE_PPM

    def halved(self):
        n = max(5, (self.alpha.shape[0] + 1) // 2)
        k = n / self.alpha.shape[0]
        return Sprite(
            cv2.resize(self.maps, (n, n), interpolation=cv2.INTER_AREA),
            cv2.resize(self.alpha, (n, n), interpolation=cv2.INTER_AREA),
            self.ppm * k,
        )


def render_sprite(path, ppm=SPRITE_PPM):
    tri = load_stl(path)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = np.abs(n[:, 2]) > 0.02  # vertical walls are lines from above
    tri, n = tri[keep], n[keep] * np.sign(n[keep, 2:3])  # seen from above, whatever the file's winding
    order = np.argsort(tri[:, :, 2].mean(1))  # painter's order: the highest faces last
    tri, n = tri[order], n[order]
    size = math.ceil(2 * (np.abs(tri[:, :, :2]).max() + 2.0) * ppm) | 1
    c = (size - 1) / 2
    shift = 4
    uv = np.stack([c + tri[..., 0] * ppm, c - tri[..., 1] * ppm], -1)  # image y points down
    pts = np.round(uv * (1 << shift)).astype(np.int32)
    maps = np.zeros((size, size, 4), np.float32)
    mask = np.zeros((size, size), np.uint8)
    for p, nn, z in zip(pts, n, tri[:, :, 2].mean(1)):
        cv2.fillConvexPoly(maps, p, (float(nn[0]), float(-nn[1]), float(nn[2]), float(z)), cv2.LINE_8, shift)
        cv2.fillConvexPoly(mask, p, 255, cv2.LINE_8, shift)
    return Sprite(maps, (mask > 0).astype(np.float32))


def load_sprites(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    sprites = {}
    for kit in KITS.values():
        for part in ("carrier", "ring", "gear"):
            f = cache / f"{kit.size}_{part}_{SPRITE_PPM:g}.npz"
            if not f.exists():
                s = render_sprite(kit.stl(part))
                np.savez_compressed(f, maps=s.maps, alpha=s.alpha)
            z = np.load(f)
            levels = [Sprite(z["maps"], z["alpha"])]  # a pyramid: resizing from close above is cheap
            while levels[-1].ppm / 2 >= SCALE_RANGE[0] * 0.9:
                levels.append(levels[-1].halved())
            sprites[kit.size, part] = levels
    return sprites


# ---------------------------------------------------------------- the layout on the table (mm, x right, y down)


@dataclass
class Inst:
    cls: str
    kit: Kit
    x: float
    y: float
    rot: float  # degrees, as cv2 turns an image (counter-clockwise on screen)
    base: float  # mm above the table
    on: str  # table | peg | centre (the sun) | carrier (the ring)
    carrier: int = -1  # the carrier it is mounted on


def peg_xy(kit: Kit, carrier: Inst):
    """The carrier's 4 pegs, table frame: at angles -rot + 90 k (image axes, y down)."""
    a = np.radians(-carrier.rot + 90.0 * np.arange(N_PLANETS))
    return np.stack([carrier.x + kit.peg_r * np.cos(a), carrier.y + kit.peg_r * np.sin(a)], 1)


def place_disc(rng, discs, r, gap):
    for _ in range(300):
        x, y = rng.uniform(r, TABLE_MM[0] - r), rng.uniform(r, TABLE_MM[1] - r)
        if all(math.hypot(x - a, y - b) >= r + rr + gap for a, b, rr in discs):
            discs.append((x, y, r))
            return x, y
    return None


def sample_layout(rng):
    sizes = list(KITS)
    kits = [KITS[sizes[rng.integers(len(sizes))]]]
    if rng.random() < 0.15:
        kits.append(KITS[rng.choice([s for s in sizes if s != kits[0].size])])
    gap = rng.uniform(0.0, 30.0)
    insts, discs = [], []
    for kit in kits:
        spot = place_disc(rng, discs, kit.carrier_d / 2, gap)
        if spot is None:
            continue
        ci = len(insts)
        insts.append(Inst("carrier", kit, *spot, rng.uniform(0, 360), 0.0, "table"))
        loose_gears, ring_on = 5, False
        if rng.random() < 0.5:  # an assembly in progress
            mounted = rng.choice(N_PLANETS, size=rng.integers(0, N_PLANETS + 1), replace=False)
            pegs = peg_xy(kit, insts[ci])
            for k in mounted:
                insts.append(Inst("gear", kit, *pegs[k], rng.uniform(0, 360), kit.plate_top, "peg", ci))
            loose_gears -= len(mounted)
            if len(mounted) == N_PLANETS and rng.random() < 0.6:
                insts.append(Inst("gear", kit, *spot, rng.uniform(0, 360), kit.plate_top, "centre", ci))
                loose_gears -= 1
                if rng.random() < 0.5:
                    insts.append(Inst("ring", kit, *spot, rng.uniform(0, 360), kit.plate_top, "carrier", ci))
                    ring_on = True
        hole = None
        if not ring_on:
            rs = place_disc(rng, discs, kit.ring_od / 2, gap)
            if rs is not None:
                insts.append(Inst("ring", kit, *rs, rng.uniform(0, 360), 0.0, "table"))
                hole = rs
        for _ in range(loose_gears):
            if hole is not None and rng.random() < 0.15:  # a gear lying inside the ring
                room = kit.ring_id / 2 - kit.gear_d / 2 - 1.0
                a, d = rng.uniform(0, 2 * np.pi), room * math.sqrt(rng.random())
                insts.append(
                    Inst(
                        "gear",
                        kit,
                        hole[0] + d * math.cos(a),
                        hole[1] + d * math.sin(a),
                        rng.uniform(0, 360),
                        0.0,
                        "table",
                    )
                )
                hole = None
                continue
            gs = place_disc(rng, discs, kit.gear_d / 2, gap)
            if gs is not None:
                insts.append(Inst("gear", kit, *gs, rng.uniform(0, 360), 0.0, "table"))
    return insts


# ---------------------------------------------------------------- drawing


def hsv_bgr(h, s, v):
    px = np.uint8([[[int(h * 180) % 180, int(s * 255), int(v * 255)]]])
    return cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


def random_colour(rng):
    if rng.random() < 0.3:  # white, grey or black filament
        return np.full(3, rng.uniform(0.06, 0.95), np.float32) * rng.uniform(0.95, 1.05, 3).astype(np.float32)
    return hsv_bgr(rng.random(), rng.uniform(0.3, 1.0), rng.uniform(0.35, 1.0))


def smooth_noise(rng, shape, cells):
    small = rng.normal(0, 1, (max(2, cells * shape[0] // max(shape)), max(2, cells * shape[1] // max(shape))))
    return cv2.resize(small.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def background(rng):
    kind = rng.choice(["wood", "plain", "mottled"], p=[0.45, 0.25, 0.30])
    if kind == "wood":
        base = hsv_bgr(rng.uniform(0.04, 0.12), rng.uniform(0.2, 0.65), rng.uniform(0.4, 0.92))
    else:
        base = random_colour(rng) * rng.uniform(0.6, 1.0)
    img = np.ones((H, W, 3), np.float32) * base
    img *= (1 + rng.uniform(0.02, 0.12) * smooth_noise(rng, (H, W), 5))[..., None]
    if kind == "wood":
        phi = rng.uniform(0, np.pi)
        warp = smooth_noise(rng, (H, W), 4) * rng.uniform(5, 40)
        u = XX * math.cos(phi) + YY * math.sin(phi) + warp
        grain = (0.5 + 0.5 * np.sin(2 * np.pi * u / rng.uniform(4, 30))) ** 3
        img *= (1 - rng.uniform(0.04, 0.18) * grain)[..., None]
    if kind == "mottled":
        img *= (1 + rng.uniform(0.03, 0.10) * smooth_noise(rng, (H, W), 40))[..., None]
    return img


def charuco_sheet():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((5, 7), 0.03, 0.022, d)
    return board.generateImage((500, 700), marginSize=40, borderBits=1).astype(np.float32) / 255


def paste(canvas, img, mask, M):
    """Warp a picture onto the table (under the parts): img (h, w) grey or (h, w, 3), mask (h, w)."""
    warped = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
    if warped.ndim == 2:
        warped = warped[..., None]
    canvas.rgb[:] = canvas.rgb * (1 - m) + warped * m


def distractors(canvas, rng, s, sheet):
    if rng.random() < 0.3:  # the calibration sheet lying on the table
        k = rng.uniform(12, 32) * s / 84.0  # 84 px a square in the generated sheet
        M = cv2.getRotationMatrix2D((250, 350), rng.uniform(0, 360), k)
        M[:, 2] = np.array((rng.uniform(0, W), rng.uniform(0, H))) - M[:, :2] @ np.array((250.0, 350.0))
        paste(canvas, sheet * rng.uniform(0.8, 1.0), np.ones_like(sheet), M)
    for _ in range(rng.poisson(0.5)):  # tape
        mask = np.zeros((H, W), np.uint8)
        p = rng.uniform((0, 0), (W, H), (2, 2)).astype(int)
        cv2.line(mask, tuple(map(int, p[0])), tuple(map(int, p[1])), 255, int(max(2, rng.uniform(10, 40) * s)))
        m = (mask.astype(np.float32) / 255 * rng.uniform(0.7, 1.0))[..., None]
        canvas.rgb[:] = canvas.rgb * (1 - m) + random_colour(rng) * m
    for _ in range(rng.poisson(0.6)):  # cables
        mask = np.zeros((H, W), np.uint8)
        ctrl = rng.uniform((-50, -50), (W + 50, H + 50), (4, 2))
        t = np.linspace(0, 1, 60)[:, None]
        curve = (1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1] + 3 * (1 - t) * t**2 * ctrl[2] + t**3 * ctrl[3]
        cv2.polylines(mask, [curve.astype(np.int32)], False, 255, int(max(2, rng.uniform(3, 9) * s)), cv2.LINE_AA)
        m = (mask.astype(np.float32) / 255)[..., None]
        canvas.rgb[:] = canvas.rgb * (1 - m) + random_colour(rng) * rng.uniform(0.2, 0.8) * m


class Canvas:
    def __init__(self, rgb):
        self.rgb = rgb
        self.height = np.zeros((H, W), np.float32)
        self.ident = np.full((H, W), -2, np.int16)  # -2 table, -1 occluder, i: instance i on top


def stamp(canvas, levels, s, u, v, rot, base, colour, light, ambient, inst, rng):
    """Draw one part with its axis at pixel (u, v); returns its area in pixels (whether in the image or not)."""
    sprite = min((lv for lv in levels if lv.ppm >= s), key=lambda lv: lv.ppm, default=levels[0])
    n0 = sprite.alpha.shape[0]
    n1 = max(5, round(n0 * s / sprite.ppm))
    rest = s / sprite.ppm * n0 / n1  # what the resize missed, done by the warp
    maps = cv2.resize(sprite.maps, (n1, n1), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(sprite.alpha, (n1, n1), interpolation=cv2.INTER_AREA)
    a = np.maximum(alpha, 1e-6)
    nx, ny, nz, height = (maps[..., i] / a for i in range(4))
    t = math.radians(rot)
    c, si = math.cos(t), math.sin(t)
    lx, ly, lz = light  # into the sprite's frame (cv2 turns by R = [[c, s], [-s, c]])
    lam = (nx * (c * lx - si * ly) + ny * (si * lx + c * ly) + nz * lz) / (np.sqrt(nx**2 + ny**2 + nz**2) + 1e-6)
    shade = ambient + (1 - ambient) * np.clip(lam, 0, 1)
    shade *= 1 + rng.uniform(0, 0.08) * smooth_noise(rng, shade.shape, 6)
    full = float((alpha > 0.5).sum()) * rest**2

    half = n1 * rest / 2 + 2
    X0, Y0 = max(math.floor(u - half), 0), max(math.floor(v - half), 0)
    X1, Y1 = min(math.ceil(u + half), W), min(math.ceil(v + half), H)
    if X0 >= X1 or Y0 >= Y1:
        return full
    cs = (n1 - 1) / 2
    M = cv2.getRotationMatrix2D((cs, cs), rot, rest)
    M[0, 2] += u - cs - X0
    M[1, 2] += v - cs - Y0
    src = np.dstack([shade * alpha, height * alpha, alpha]).astype(np.float32)
    out = cv2.warpAffine(src, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR, borderValue=0)
    aw = out[..., 2]
    am = np.maximum(aw, 1e-6)
    col = colour * (out[..., 0] / am)[..., None]
    hz = base + out[..., 1] / am
    rgb, hc, idc = (x[Y0:Y1, X0:X1] for x in (canvas.rgb, canvas.height, canvas.ident))
    top = (aw > 0.02) & (hz >= hc - 0.3)
    b = np.where(top, aw, 0)[..., None]
    rgb[:] = rgb * (1 - b) + col * b
    solid = top & (aw > 0.5)
    hc[solid] = hz[solid]
    idc[solid] = inst
    return full


def shadows(canvas, light, s, rng):
    lx, ly, lz = light
    horiz = math.hypot(lx, ly)
    if horiz < 0.05:
        return
    dx, dy = -lx / horiz, -ly / horiz  # shadows fall away from the light
    slope = lz / horiz  # height lost per mm travelled
    reach = min(60.0, 25.0 / slope)
    shade = np.zeros((H, W), np.float32)
    for i in range(1, 9):
        d = reach * i / 8
        M = np.float32([[1, 0, dx * d * s], [0, 1, dy * d * s]])
        caster = cv2.warpAffine(canvas.height, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        shade = np.maximum(shade, (caster - d * slope > canvas.height + 0.5).astype(np.float32))
    shade = cv2.GaussianBlur(shade, (0, 0), max(0.5, rng.uniform(0.5, 4.0) * s))
    canvas.rgb *= (1 - rng.uniform(0.1, 0.5) * shade)[..., None]


def contact_shadows(canvas, s, rng):
    """Darker next to anything taller (a peg on the plate, a gear on the table): from above, without perspective,
    the walls themselves are invisible and this is what shows the edges in a photo."""
    r = max(1, round(rng.uniform(1.5, 4.0) * s))
    taller = cv2.dilate(canvas.height, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    occ = np.clip((taller - canvas.height) / 8.0, 0, 1)
    occ = cv2.GaussianBlur(occ, (0, 0), max(0.5, r / 2))
    canvas.rgb *= (1 - rng.uniform(0.15, 0.55) * occ)[..., None]


def gripper(canvas, rng):
    """cam2 sees the gripper's fingers in the lower half of its image."""
    cx, top = rng.uniform(0.3, 0.7) * W, rng.uniform(0.45, 0.9) * H
    wt, wb = rng.uniform(0.12, 0.4) * W, rng.uniform(0.3, 0.9) * W
    poly = np.array([[cx - wt / 2, top], [cx + wt / 2, top], [cx + wb / 2, H], [cx - wb / 2, H]], np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    tip = random_colour(rng) if rng.random() < 0.5 else hsv_bgr(0.92, 0.5, 0.9)  # the fingertips' pads
    for side in (-1, 1):
        x = cx + side * wt * rng.uniform(0.2, 0.45)
        cv2.rectangle(mask, (int(x - 0.03 * W), int(top - 0.04 * H)), (int(x + 0.03 * W), int(top + 0.05 * H)), 128, -1)
    body = np.float32(rng.uniform(0.05, 0.35)) * np.linspace(0.8, 1.2, H, dtype=np.float32)[:, None, None]
    m = mask > 0
    canvas.rgb[m] = np.broadcast_to(body, (H, W, 3))[m]
    canvas.rgb[mask == 128] = tip
    canvas.ident[m] = -1


def camera(rgb, rng):
    img = rgb * (rng.uniform(0.92, 1.08, 3) * rng.uniform(0.75, 1.2) * 255).astype(np.float32)
    img *= (1 - rng.uniform(0, 0.35) * R2)[..., None]
    sigma = rng.uniform(0, 1.3)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.standard_normal(img.shape, dtype=np.float32) * np.float32(rng.uniform(0, 6.5))
    img = np.clip(img, 0, 255).astype(np.uint8)
    gamma = rng.uniform(0.8, 1.25)
    img = cv2.LUT(img, (255 * (np.arange(256) / 255) ** gamma).astype(np.uint8))
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(55, 96))])
    return jpg


# ---------------------------------------------------------------- one image with its labels


def make_image(rng, sprites, sheet):
    s = math.exp(rng.uniform(*np.log(SCALE_RANGE)))
    insts = sample_layout(rng)
    fw, fh = W / s, H / s
    if insts and rng.random() < 0.6:  # often a closer look at some part
        t = insts[rng.integers(len(insts))]
        cx, cy = t.x + rng.uniform(-0.35, 0.35) * fw, t.y + rng.uniform(-0.35, 0.35) * fh
    else:
        cx, cy = rng.uniform(0, TABLE_MM[0]), rng.uniform(0, TABLE_MM[1])
    x0, y0 = cx - fw / 2, cy - fh / 2

    canvas = Canvas(background(rng))
    distractors(canvas, rng, s, sheet)
    az, el = rng.uniform(0, 2 * np.pi), math.radians(rng.uniform(35, 90))
    light = (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))
    ambient = rng.uniform(0.3, 0.7)
    one_colour = rng.random() < 0.4
    colours = {}
    for t in insts:
        key = (t.kit.size,) if one_colour else (t.kit.size, t.cls)
        if key not in colours:
            colours[key] = random_colour(rng)
    full = {}
    for i in sorted(range(len(insts)), key=lambda i: (insts[i].base, DRAW_ORDER[insts[i].cls])):
        t = insts[i]
        key = (t.kit.size,) if one_colour else (t.kit.size, t.cls)
        colour = colours[key] * rng.uniform(0.93, 1.07)
        full[i] = stamp(
            canvas,
            sprites[t.kit.size, t.cls],
            s,
            (t.x - x0) * s,
            (t.y - y0) * s,
            t.rot,
            t.base,
            colour,
            light,
            ambient,
            i,
            rng,
        )
    contact_shadows(canvas, s, rng)
    shadows(canvas, light, s, rng)
    if rng.random() < 0.35:
        gripper(canvas, rng)
    jpg = camera(canvas.rgb, rng)
    labels, gt = annotate(insts, full, canvas.ident, s, x0, y0)
    return jpg, labels, gt


def clip_box(u, v, r):
    box = [max(u - r, 0), max(v - r, 0), min(u + r, W), min(v + r, H)]
    inside = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) / (2 * r) ** 2
    return box, inside


def annotate(insts, full, ident, s, x0, y0):
    seen = np.bincount(ident[ident >= 0].ravel(), minlength=len(insts))
    gt = {"scale_px_per_mm": s, "window_mm": [x0, y0], "size": [W, H], "instances": [], "pegs": []}
    labelled = []
    for i, t in enumerate(insts):
        u, v, r = (t.x - x0) * s, (t.y - y0) * s, t.kit.diameter(t.cls) * s / 2
        box, inside = clip_box(u, v, r)
        visible = float(seen[i] / max(full.get(i, 1.0), 1.0))
        labelled.append(inside >= 0.4 and visible >= 0.25)
        gt["instances"].append(
            {
                "cls": t.cls,
                "kit": int(t.kit.size),
                "u": float(u),
                "v": float(v),
                "d_px": float(2 * r),
                "rot": float(t.rot % 360),
                "on": t.on,
                "carrier": int(t.carrier),
                "visible": round(visible, 3),
                "inside": round(float(inside), 3),
                "box": [float(b) for b in box],
            }
        )
    for i, t in enumerate(insts):  # a carrier under its ring: there when the ring is
        if t.cls == "ring" and t.on == "carrier" and labelled[i]:
            labelled[t.carrier] = gt["instances"][t.carrier]["inside"] >= 0.4
    lines = []
    for i, t in enumerate(insts):
        gt["instances"][i]["labelled"] = bool(labelled[i])
        if labelled[i]:
            lines.append(yolo_line(CLASSES.index(t.cls), gt["instances"][i]["box"]))
    for ci, t in enumerate(insts):
        if t.cls != "carrier":
            continue
        mounted = {tuple(np.round((g.x, g.y), 3)) for g in insts if g.on == "peg" and g.carrier == ci}
        for p in peg_xy(t.kit, t):
            u, v, r = (p[0] - x0) * s, (p[1] - y0) * s, PEG_D * s / 2
            box, inside = clip_box(u, v, r)
            on = tuple(np.round(p, 3)) in mounted
            frac = 0.0
            if inside > 0:
                mask = np.zeros((H, W), np.uint8)
                cv2.circle(mask, (round(u), round(v)), max(1, int(r)), 1, -1)
                frac = float((ident[mask > 0] == ci).mean()) if mask.any() else 0.0
            ok = (not on) and inside >= 0.6 and frac >= 0.6
            gt["pegs"].append(
                {
                    "carrier": ci,
                    "u": float(u),
                    "v": float(v),
                    "d_px": float(2 * r),
                    "mounted": bool(on),
                    "visible": round(frac, 3),
                    "inside": round(float(inside), 3),
                    "box": [float(b) for b in box],
                    "labelled": bool(ok),
                }
            )
            if ok:
                lines.append(yolo_line(CLASSES.index("peg"), box))
    return lines, gt


def yolo_line(c, box):
    x0, y0, x1, y1 = box
    return f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


# ---------------------------------------------------------------- dataset

_WORKER = {}


def _init_worker(cache):
    _WORKER["sprites"] = load_sprites(Path(cache))
    _WORKER["sheet"] = charuco_sheet()


def _make_chunk(job):
    out, split, start, stop, seed = job
    rng = np.random.default_rng([seed, start])
    for i in range(start, stop):
        jpg, lines, gt = make_image(rng, _WORKER["sprites"], _WORKER["sheet"])
        name = f"{split}_{i:05d}"
        (out / "images" / split / f"{name}.jpg").write_bytes(jpg.tobytes())
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), newline="\n")
        (out / "gt" / split / f"{name}.json").write_text(json.dumps(gt))
    return stop - start


def write_split(out, split, n, seed, cache, workers):
    from concurrent.futures import ProcessPoolExecutor

    for d in ("images", "labels", "gt"):
        (out / d / split).mkdir(parents=True, exist_ok=True)
    jobs = [(out, split, a, min(a + 25, n), seed) for a in range(0, n, 25)]
    done = 0
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(cache),)) as ex:
        for k in ex.map(_make_chunk, jobs):
            done += k
            if done % 200 < k or done == n:
                print(f"  {split}: {done}/{n}", flush=True)


def preview(out, n, seed, sprites, sheet):
    rng = np.random.default_rng(seed)
    colours = [(60, 180, 75), (230, 50, 50), (0, 200, 255), (255, 0, 255)]
    tiles = []
    for _ in range(n):
        jpg, lines, gt = make_image(rng, sprites, sheet)
        img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        for line in lines:
            c, x, y, w, h = map(float, line.split())
            p0 = (int((x - w / 2) * W), int((y - h / 2) * H))
            p1 = (int((x + w / 2) * W), int((y + h / 2) * H))
            cv2.rectangle(img, p0, p1, colours[int(c)], 2)
            cv2.putText(
                img,
                CLASSES[int(c)],
                (p0[0] + 2, p0[1] + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colours[int(c)],
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            img,
            f"{gt['scale_px_per_mm']:.2f} px/mm",
            (8, H - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "preview.jpg"), grid)
    print("wrote", out / "preview.jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "gears_synth_v1")
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0, help="only write preview.jpg with this many samples")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cache = DATA / "sprites"
    sprites = load_sprites(cache)
    if args.preview:
        preview(args.out, args.preview, args.seed + 99, sprites, charuco_sheet())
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
