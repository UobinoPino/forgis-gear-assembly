"""Pre-label photos with the parts detector, so that people correct boxes instead of drawing every one.

    python scripts/prelabel.py data/captures/20261212_153000                    # -> datasets/20261212_153000/
    python scripts/prelabel.py data/captures/a data/captures/b --name real_v1   # several sessions into one dataset

The output is a dataset in Ultralytics' format, like the synthetic one: images/{train,val}/, labels/{train,val}/ (a
.txt per image, a line per box: class cx cy w h, 0-1 of the image's size), data.yaml and classes.txt. CVAT (import as
"Ultralytics YOLO Detection 1.0"), Label Studio and Roboflow read it: correct the boxes there, export them in the same
format over labels/, and the folder trains with train_yolo.py (alone, or after the synthetic set). The guesses drawn
on the photos go to data/prelabel/<name>/ to look at quickly. Classes: carrier, ring, gear (planets and the sun),
peg (a carrier's peg with no gear on it); a box is the part's whole outline, even where something hides a bit of it.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2

from forgis_team.config import DATA, ROOT
from forgis_team.parts import CLASSES, PartsDetector, draw

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", type=Path, nargs="+", help="photos, or folders of them (data/captures/<session>)")
    ap.add_argument("--name", help="the dataset's folder in datasets/ (default: the first input's name)")
    ap.add_argument("--weights", type=Path, default=ROOT / "runs" / "gears_v1" / "weights" / "best.pt")
    ap.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help="the network's input (photos are larger than the "
        "synthetic images: parts must keep about their size in pixels)",
    )
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--val", type=float, default=0.2, help="share of the photos kept for validation")
    args = ap.parse_args()

    files = []
    for p in args.inputs:
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES) if p.is_dir() else [p]
    if not files:
        raise SystemExit("no photos found")
    name = args.name or args.inputs[0].stem
    out = ROOT / "datasets" / name
    looks = DATA / "prelabel" / name
    looks.mkdir(parents=True, exist_ok=True)
    random.Random(0).shuffle(files)
    n_val = round(args.val * len(files))
    detector = PartsDetector(args.weights, args.imgsz, args.conf)
    seen = set()
    for i, (f, parts) in enumerate(zip(files, detector.detect([str(f) for f in files]))):
        split = "val" if i < n_val else "train"
        stem = f.stem if f.stem not in seen else f"{f.parent.name}_{f.stem}"
        seen.add(stem)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out / "images" / split / f"{stem}{f.suffix.lower()}")
        image = cv2.imread(str(f))
        h, w = image.shape[:2]
        lines = [f"{CLASSES.index(p.cls)} {p.u / w:.6f} {p.v / h:.6f} {p.w / w:.6f} {p.h / h:.6f}" for p in parts]
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), newline="\n")
        cv2.imwrite(str(looks / f"{stem}.jpg"), draw(image, parts, [], lambda x, y: (x, y)))
        print(f"{split:5s} {stem}: {len(parts)} boxes")
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", newline="\n")
    val = "images/val" if n_val else "images/train"  # too few photos to keep some apart: check on the training ones
    (out / "data.yaml").write_text(  # no path: Ultralytics takes this file's folder
        f"train: images/train\nval: {val}\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        newline="\n",
    )
    print(f"{len(files)} photos -> {out} ({n_val} for validation); the guesses drawn: {looks}")
    print("Correct the boxes before training on them: a wrong box taught is worse than none.")


if __name__ == "__main__":
    main()
