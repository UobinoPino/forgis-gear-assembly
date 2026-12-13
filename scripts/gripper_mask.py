"""cam2's view of the gripper: the pixels it covers and what it looks like, from photos taken at different places.

    python scripts/gripper_mask.py data/captures/bench_1 data/captures/first_look --state closed

The gripper is fixed to the camera, so in every photo it covers the same pixels; only the fingers change, with the
opening (hence one file per state: closed, open). Over photos taken from different places, the per-pixel median shows
the gripper sharp and washes out everything else; its dark links are what stays the same from photo to photo (their
grey level's spread small for their brightness: the exposure changes a bright pixel more) without being the white
table, kept where they join the image's bottom edge. The fingers' bright faces and pink pads are as white and as
pink as the table and the parts can be, so the mask is the links' convex hull with the pads above them: the gaps
between the links go with it (a part seen through one is half hidden, and the links' edges look like teeth).

Writes calibration/cam2/gripper_<state>.png: RGBA at the camera's full size, colour = the gripper as the median shows
it (black elsewhere), alpha = the mask (soft edge). forgis_team.ortho leaves it out of the orthophotos (grey: no data), and so does
synth_ortho.py on the synthetic ones. Also data/gripper_<state>_check.jpg, to look at it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from forgis_team.config import DATA, ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", type=Path, nargs="+", help="photos of one gripper state, from different places")
    ap.add_argument("--camera", default="cam2")
    ap.add_argument("--state", default="closed", help="closed or open: the file's name")
    ap.add_argument("--still", type=float, default=0.2, help="the gripper: grey std / (median grey + 20) below this")
    args = ap.parse_args()

    files = sorted(  # the photos, with their .json: not the pictures made from them (_fit, _ortho, ...)
        f for d in args.folders for f in d.glob(f"{args.camera}_*.jpg") if f.with_suffix(".json").exists()
    )
    images = [cv2.imread(str(f)) for f in files]
    size = images[0].shape[:2]
    images = [im for im in images if im is not None and im.shape[:2] == size]
    if len(images) < 8:
        raise SystemExit(f"{len(images)} photos of the same size: take at least 8, from different places")
    print(f"{len(images)} photos, {size[1]}x{size[0]}")
    stack = np.stack(images)
    median = np.median(stack, axis=0).astype(np.uint8)
    grey = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]).astype(np.float32)
    m_grey = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    still = grey.std(axis=0) / (m_grey.astype(np.float32) + 20) < args.still
    dark = (grey < 120).mean(axis=0) > 0.85  # the links in (nearly) every photo, whatever the exposure did
    mask = ((still & (m_grey < 240)) | dark).astype(np.uint8)

    h, w = size
    k = max(3, w // 200) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(n, bool)
    for i in range(1, n):  # the gripper comes in from the bottom edge
        _, y, _, hh, area = stats[i]
        keep[i] = y + hh >= h - 2 and area > 0.002 * h * w
    mask = keep[labels].astype(np.uint8)
    if not mask.any():
        raise SystemExit("no gripper found: are these photos from the wrist camera, the arm at different places?")
    ys, xs = np.nonzero(mask)
    hsv = cv2.cvtColor(median, cv2.COLOR_BGR2HSV)  # the fingers' pads: pink, just above the links' top
    pink = ((hsv[..., 0] >= 140) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 100)).astype(np.uint8)
    near = np.zeros_like(pink)
    near[max(0, ys.min() - h // 6) :, xs.min() : xs.max() + 1] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pink & near)
    pads = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.0005 * h * w]
    for i in pads:
        mask[labels == i] = 1
    hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    print(f"links + {len(pads)} pad(s), convex hull")
    mask = cv2.dilate(mask, np.ones((2 * k, 2 * k), np.uint8))  # a margin: the links' lit edges are mid-grey
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), k / 2)
    alpha = np.clip(alpha * 1.5, 0, 1)

    out = ROOT / "calibration" / args.camera / f"gripper_{args.state}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    colour = median.copy()
    colour[alpha < 0.01] = 0  # the gripper only: not the room around it (nor whoever stood there)
    rgba = np.dstack([colour, (alpha * 255).astype(np.uint8)])
    cv2.imwrite(str(out), rgba, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"{out}: {100 * alpha.mean():.0f} % of the image")
    check = images[len(images) // 2].copy()
    tint = check.copy()
    tint[alpha > 0.5] = (0.5 * tint[alpha > 0.5] + (0, 0, 127)).astype(np.uint8)
    DATA.mkdir(exist_ok=True)
    cv2.imwrite(str(DATA / f"gripper_{args.state}_check.jpg"), np.hstack([median, tint])[::2, ::2])
    print("check:", DATA / f"gripper_{args.state}_check.jpg")


if __name__ == "__main__":
    main()
