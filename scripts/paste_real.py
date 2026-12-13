"""Real parts pasted into real orthophotos: many more layouts from the photos we have, labelled by the same geometry.

    python scripts/paste_real.py --preview 6                           # datasets/real_paste_v1/preview.jpg
    python scripts/paste_real.py                                       # datasets/real_paste_v1, 10 variants a photo

Each session (data/captures/<s>/ with its merged parts, data/world/<s>/parts.json from locate_world.py) gives its
photos, rectified (forgis_team.ortho), and its parts in the base frame. From every photo, every part -- or carrier with
what sits on it -- that the photo saw whole and apart from the others is cut out: its silhouette as the geometry gives
it (forgis_team.world.silhouette_box's two discs, its top's and its foot's), less the table inside it (a gear's bore,
a ring's middle), with where it stood from the camera's foot. Then every photo again, --variants times: its own parts
as they are, and a few cut-outs from the photos of the same exposure pasted onto its free table, each where this
camera sees it as its own camera did (the same distance from the camera's foot for the camera's height, turned about
the foot: its wall still faces the camera), its brightness matched to the table there. Every box -- the photo's own
parts and the pasted ones -- is the silhouette the geometry gives, as in real_ortho_v*.

The sessions of an exposure go together (--new: cam2's gain at 0 dB; --old: before, the table saturated); the
validation layout (bench_3c, real_ortho_v3_val) is used only with --with-val, for the final model:

    python scripts/paste_real.py --with-val --new bench_3a bench_3b bench_3c --old --only bench_3c \
        --variants 20 --remove 0.35 --paste 4 12 --out datasets/real_paste_c --seed 2
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from forgis_team.config import DATA, ROOT
from forgis_team.kit import GEAR_THICKNESS, KITS, PEG_D
from forgis_team.ortho import GREY, Ortho, View, load_photo
from forgis_team.parts import CLASSES
from forgis_team.world import mask_region, silhouette_box, whole_in

RING_H = 16.0


@dataclass
class Item:
    """A part in the base frame: what its box is made from."""

    cls: str
    x: float
    y: float
    r: float  # m
    zb: float  # its outline's cylinder, m above the table
    zt: float


def geometry(cls: str, kit, base_mm: float) -> tuple[float, float, float]:
    if cls == "carrier":
        return kit.carrier_d / 2000, 0.0, kit.plate_top / 1000
    if cls == "peg":
        return PEG_D / 2000, kit.plate_top / 1000, kit.peg_top / 1000
    h = GEAR_THICKNESS if cls == "gear" else RING_H
    return kit.diameter(cls) / 2000, base_mm / 1000, (base_mm + h) / 1000


def session_items(name: str) -> list[Item]:
    rec = json.loads((DATA / "world" / name / "parts.json").read_text())
    items = []
    for p in rec["parts"]:
        if p["cls"] == "peg" or not p.get("kit") or p.get("mask"):
            continue
        r, zb, zt = geometry(p["cls"], KITS[p["kit"]], p.get("base_mm") or 0.0)
        items.append(Item(p["cls"], p["x"], p["y"], r, zb, zt))
    for c in rec["carriers"]:
        if not c.get("pegs"):
            continue
        r, zb, zt = geometry("peg", KITS[c["kit"]], 0.0)
        for (px, py), held in zip(c["pegs"], c["planets"]):
            if not held:
                items.append(Item("peg", px, py, r, zb, zt))
    return items


def groups(items: list[Item]) -> list[list[Item]]:
    """What is cut out together: a carrier with everything on it (planets, sun, ring, free pegs), or a loose part."""
    out, taken = [], set()
    for c in (it for it in items if it.cls == "carrier"):
        g = [c] + [
            it
            for it in items
            if it is not c and it.cls != "carrier" and math.hypot(it.x - c.x, it.y - c.y) < c.r - 0.004
        ]
        taken.update(id(it) for it in g)
        out.append(g)
    out += [[it] for it in items if id(it) not in taken and it.cls in ("gear", "ring")]
    return out


def box_of(view: View, it: Item):
    return silhouette_box(view, it.x, it.y, it.r, it.zb, it.zt)


def labels(view: View, items: list[Item]) -> list[tuple[Item, tuple]]:
    """The items' boxes in this orthophoto (clipped), as locate_world --labels keeps them."""
    H, W = view.valid.shape
    out = []
    for it in items:
        u0, v0, u1, v1 = box_of(view, it)
        a0, b0, a1, b1 = max(u0, 0.0), max(v0, 0.0), min(u1, W), min(v1, H)
        if a1 <= a0 or b1 <= b0:
            continue
        inside = (a1 - a0) * (b1 - b0) / ((u1 - u0) * (v1 - v0))
        seen = view.valid[int(b0) : math.ceil(b1), int(a0) : math.ceil(a1)].mean()
        if inside >= 0.4 and seen >= 0.3:
            out.append((it, (a0, b0, a1, b1)))
    return out


def silhouette_mask(view: View, it: Item, shape, origin) -> np.ndarray:
    """The item's silhouette (the hull of its top's and foot's discs) in a crop at origin (px)."""
    cx, cy, _ = view.camera
    H = view.camera[2] - view.table_z
    pts = []
    for z in (it.zb, it.zt):
        m = (H - view.z_map) / (H - z)
        px, py, r = cx + m * (it.x - cx), cy + m * (it.y - cy), m * it.r
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        u, v = view.to_pixel(px + r * np.cos(a), py + r * np.sin(a))
        pts.append(np.stack([u - origin[0], v - origin[1]], 1))
    hull = cv2.convexHull(np.concatenate(pts).astype(np.float32))
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
    return mask


def table_colour(image: np.ndarray, valid: np.ndarray, keep_out: np.ndarray) -> np.ndarray | None:
    """The table's colour (median BGR) among the valid pixels outside keep_out."""
    sel = valid & (keep_out == 0)
    if sel.sum() < 50:
        return None
    return np.median(image[sel].reshape(-1, 3), axis=0).astype(np.float32)


@dataclass
class Patch:
    rgb: np.ndarray
    alpha: np.ndarray
    axis_px: tuple  # the anchor's axis in the crop (px)
    members: list  # (Item, dx, dy): the group, from the anchor (m)
    dist: float  # the anchor's distance from the camera's foot / the camera's height
    angle: float  # its direction from the foot (rad, base frame)
    table: np.ndarray  # the table's BGR around it
    source: str = ""


@dataclass
class Scene:
    name: str
    view: View
    items: list = field(default_factory=list)


def cut(view: View, items: list[Item], group: list[Item], name: str) -> Patch | None:
    """The group cut out of this orthophoto, if it saw it whole and apart from the others."""
    H, W = view.valid.shape
    bs = [box_of(view, it) for it in group]
    u0, v0 = min(b[0] for b in bs) - 8, min(b[1] for b in bs) - 8
    u1, v1 = max(b[2] for b in bs) + 8, max(b[3] for b in bs) + 8
    if u0 < 4 or v0 < 4 or u1 > W - 4 or v1 > H - 4:
        return None
    if not all(whole_in(view, b, margin=4) for b in bs):
        return None
    for it in items:  # alone: nothing else in its box
        if any(it is g for g in group):
            continue
        b = box_of(view, it)
        if b[0] < u1 and b[2] > u0 and b[1] < v1 and b[3] > v0:
            return None
    x0, y0, x1, y1 = int(u0), int(v0), math.ceil(u1), math.ceil(v1)
    rgb = view.image[y0:y1, x0:x1].copy()
    shape = rgb.shape[:2]
    geo = np.zeros(shape, np.uint8)
    for it in group:
        geo |= silhouette_mask(view, it, shape, (x0, y0))
    around = cv2.dilate(geo, np.ones((7, 7), np.uint8))
    table = table_colour(rgb, view.valid[y0:y1, x0:x1], around)
    if table is None:
        return None
    hsv_v = rgb.max(axis=2).astype(np.float32)
    chroma = hsv_v - rgb.min(axis=2).astype(np.float32)
    table_like = (chroma < np.maximum(18, hsv_v / 4)) & (hsv_v > 0.75 * float(table.max()))
    alpha = (geo.astype(bool) & ~table_like).astype(np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.8) * geo
    anchor = group[0]
    ax, ay = view.to_pixel(anchor.x, anchor.y)
    cx, cy, cz = view.camera
    Hc = cz - view.table_z
    return Patch(
        rgb,
        alpha.astype(np.float32),
        (float(ax) - x0, float(ay) - y0),
        [(it, it.x - anchor.x, it.y - anchor.y) for it in group],
        math.hypot(anchor.x - cx, anchor.y - cy) / Hc,
        math.atan2(anchor.y - cy, anchor.x - cx),
        table,
        name,
    )


def paste(scene: Scene, image: np.ndarray, taken: list, patch: Patch, rng) -> list[tuple[Item, tuple]] | None:
    """The patch into this scene's orthophoto, where its camera sees it as the patch's did; its boxes, or None."""
    view = scene.view
    H, W = view.valid.shape
    cx, cy, cz = view.camera
    Hc = cz - view.table_z
    d = patch.dist * Hc
    phi = rng.uniform(0, 2 * np.pi)
    turn = phi - patch.angle
    qx, qy = cx + d * math.cos(phi), cy + d * math.sin(phi)
    c, s = math.cos(turn), math.sin(turn)
    moved = []
    for it, dx, dy in patch.members:
        moved.append(Item(it.cls, qx + c * dx - s * dy, qy + s * dx + c * dy, it.r, it.zb, it.zt))
    boxes = [box_of(view, it) for it in moved]
    for b in boxes:
        if b[0] < 20 or b[1] < 20 or b[2] > W - 20 or b[3] > H - 20 or not whole_in(view, b, margin=4):
            return None
        for t in taken:
            if b[0] < t[2] + 6 and b[2] > t[0] - 6 and b[1] < t[3] + 6 and b[3] > t[1] - 6:
                return None
    au, av = view.to_pixel(qx, qy)
    M = cv2.getRotationMatrix2D(patch.axis_px, math.degrees(turn), 1.0)
    M[:, 2] += (float(au) - patch.axis_px[0], float(av) - patch.axis_px[1])
    rgb = cv2.warpAffine(patch.rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
    alpha = cv2.warpAffine(patch.alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
    ring = np.zeros((H, W), np.uint8)
    u0, v0 = int(min(b[0] for b in boxes)) - 14, int(min(b[1] for b in boxes)) - 14
    u1, v1 = int(max(b[2] for b in boxes)) + 14, int(max(b[3] for b in boxes)) + 14
    ring[max(v0, 0) : v1, max(u0, 0) : u1] = 1
    ring[max(v0 + 10, 0) : v1 - 10, max(u0 + 10, 0) : u1 - 10] = 0
    here = table_colour(image, view.valid & (ring == 1), np.zeros((H, W), np.uint8))
    gain = np.clip(here / np.maximum(patch.table, 1.0), 0.6, 1.6) if here is not None else np.ones(3, np.float32)
    image[:] = np.clip(image * (1 - alpha) + rgb * gain * alpha, 0, 255).astype(np.uint8)
    taken.extend(boxes)
    return labels(view, moved)


def yolo(boxes, W, H) -> list[str]:
    out = []
    for it, (a0, b0, a1, b1) in boxes:
        out.append(
            f"{CLASSES.index(it.cls)} {(a0 + a1) / 2 / W:.6f} {(b0 + b1) / 2 / H:.6f} {(a1 - a0) / W:.6f} {(b1 - b0) / H:.6f}"
        )
    return out


def load_scenes(names: list[str], ortho: Ortho) -> list[Scene]:
    scenes = []
    for name in names:
        rec = json.loads((DATA / "world" / name / "parts.json").read_text())
        items = session_items(name)
        masked = [p for p in rec["parts"] if p.get("mask")]  # never seen whole nor placeable: greyed, unseen
        for photo in rec["photos"]:
            image, pose, width = load_photo(ROOT / photo)
            view = ortho.rectify(image, pose, width)
            for p in masked:
                kit = KITS[p.get("kit") or 140]
                r, zb, zt = geometry(p["cls"], kit, p.get("base_mm") or 0.0)
                u0, v0, u1, v1 = mask_region(view, p["x"], p["y"], r, zb, zt)
                view.image[v0:v1, u0:u1] = GREY
                view.valid[v0:v1, u0:u1] = False
            scenes.append(Scene(f"{name}_{Path(photo).stem}", view, items))
        print(f"  {name}: {len(rec['photos'])} photos, {len(items)} parts")
    return scenes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", nargs="*", default=["bench_3a", "bench_3b"], help="sessions at the new exposure")
    ap.add_argument("--old", nargs="*", default=["bench_1", "bench_2_low"], help="sessions before it")
    ap.add_argument("--variants", type=int, default=10, help="pasted versions of each photo (and the photo itself)")
    ap.add_argument("--paste", type=int, nargs=2, default=(3, 8), help="how many cut-outs to try to paste, min max")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "real_paste_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--remove", type=float, default=0.0, help="the chance of taking each of a photo's own parts away")
    ap.add_argument("--skip-original", action="store_true", help="only the pasted versions, not the photos themselves")
    ap.add_argument("--variants-old", type=int, default=None, help="--variants for the old exposure's photos")
    ap.add_argument("--with-val", action="store_true", help="let bench_3c (the validation layout) in: the final model")
    ap.add_argument("--only", nargs="*", default=None, help="write only these sessions' photos (cut-outs from all)")
    args = ap.parse_args()
    if "bench_3c" in args.new + args.old and not args.with_val:
        raise SystemExit("bench_3c is the validation layout: not used here (--with-val for the final model)")
    rng = np.random.default_rng(args.seed)
    ortho = Ortho.load()
    (args.out / "images" / "train").mkdir(parents=True, exist_ok=True)
    (args.out / "labels" / "train").mkdir(parents=True, exist_ok=True)
    written, pasted_total, removed_total, tiles = 0, 0, 0, []
    for group_name, names in (("new", args.new), ("old", args.old)):
        if not names:
            continue
        print(f"{group_name} exposure:")
        scenes = load_scenes(names, ortho)
        pool, removable = [], {}
        for sc in scenes:
            H, W = sc.view.valid.shape
            for g in groups(sc.items):
                p = cut(sc.view, sc.items, g, sc.name)
                if p is not None:
                    pool.append(p)
                    mask = np.zeros((H, W), np.uint8)
                    for it in g:
                        mask |= silhouette_mask(sc.view, it, (H, W), (0, 0))
                    removable.setdefault(sc.name, []).append((g, cv2.dilate(mask, np.ones((9, 9), np.uint8))))
        kinds = {}
        for p in pool:
            kinds[p.members[0][0].cls] = kinds.get(p.members[0][0].cls, 0) + 1
        print(f"  {len(pool)} cut-outs: {kinds}")
        variants = args.variants if group_name == "new" or args.variants_old is None else args.variants_old
        for sc in scenes:
            if args.only is not None and not any(sc.name.startswith(f"{o}_") for o in args.only):
                continue
            H, W = sc.view.valid.shape
            for k in range(1 if args.skip_original else 0, variants + 1):
                image = sc.view.image.copy()
                gone = []  # some of the photo's own parts taken away (the table filled in): other backgrounds
                if k > 0 and args.remove > 0:
                    hole = np.zeros((H, W), np.uint8)
                    for g, mask in removable.get(sc.name, []):
                        if rng.random() < args.remove:
                            gone += g
                            hole |= mask
                    if gone:
                        image = cv2.inpaint(image, hole, 7, cv2.INPAINT_TELEA)
                        image[~sc.view.valid] = 128
                own = labels(sc.view, [it for it in sc.items if not any(it is g for g in gone)])
                boxes = list(own)
                taken = [b for _, b in own]
                n = 0
                removed_total += len(gone)
                if k > 0:
                    want = int(rng.integers(args.paste[0], args.paste[1] + 1))
                    for _ in range(40 + 10 * want):
                        if n >= want:
                            break
                        patch = pool[int(rng.integers(len(pool)))]
                        if patch.source == sc.name:
                            continue
                        got = paste(sc, image, taken, patch, rng)
                        if got is not None:
                            boxes += got
                            n += 1
                pasted_total += n
                name = f"{sc.name}_{k:02d}"
                if args.preview:
                    if k == 0 or len(tiles) >= args.preview:
                        continue
                    vis = image.copy()
                    colours = {
                        "carrier": (60, 180, 75),
                        "ring": (230, 50, 50),
                        "gear": (0, 200, 255),
                        "peg": (255, 0, 255),
                    }
                    for it, (a0, b0, a1, b1) in boxes:
                        cv2.rectangle(vis, (round(a0), round(b0)), (round(a1), round(b1)), colours[it.cls], 2)
                    cv2.putText(
                        vis,
                        f"{name}: {len(gone)} removed, {n} pasted",
                        (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    tiles.append(vis)
                    continue
                cv2.imwrite(str(args.out / "images" / "train" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (args.out / "labels" / "train" / f"{name}.txt").write_text(
                    "\n".join(yolo(boxes, W, H)) + "\n", newline="\n"
                )
                written += 1
        if args.preview and len(tiles) >= args.preview:
            break
    if args.preview:
        cols = 2
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(args.out / "preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("wrote", args.out / "preview.jpg")
        return
    (args.out / "data.yaml").write_text(
        "train: images/train\nval: ../real_ortho_v3_val/images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        newline="\n",
    )
    print(f"{written} images, {removed_total} parts taken away, {pasted_total} cut-outs pasted, in {args.out}")


if __name__ == "__main__":
    main()
