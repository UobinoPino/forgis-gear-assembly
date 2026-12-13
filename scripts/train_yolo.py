"""Train the parts detector (YOLO, Ultralytics) on the synthetic top-down images, and later on real ones too.

    python scripts/train_yolo.py                                  # datasets/gears_ortho_v2 (synthetic orthophotos), CPU
    python scripts/train_yolo.py --epochs 12 --imgsz 512          # what the first model got on a laptop CPU
    python scripts/train_yolo.py --device 0 --epochs 100          # on a GPU (Brev)
    python scripts/train_yolo.py --data datasets/real_v1/data.yaml --model runs/gears_v1/weights/best.pt

The weights end up in runs/<name>/weights/best.pt (runs/ is not in git), with Ultralytics' plots (losses, mAP,
confusion matrix) next to them. On a laptop CPU an epoch of 1200 images takes ~8 minutes; on a GPU, seconds.
Ultralytics is AGPL-3.0: fine for the hackathon; a closed product would need their commercial licence.
"""

from __future__ import annotations

import argparse

from forgis_team.config import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "datasets" / "gears_ortho_v2" / "data.yaml"))
    ap.add_argument("--model", default="yolo26n.pt", help="starting weights (COCO-pretrained), or a .pt to go on from")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="cpu, or 0 for the first GPU")
    ap.add_argument("--fraction", type=float, default=1.0, help="use only this share of the training images")
    ap.add_argument(
        "--scale", type=float, default=0.5, help="random zoom +-this share (0.2 for orthophotos: always 1 px per mm)"
    )
    ap.add_argument("--project", default=str(ROOT / "runs"))
    ap.add_argument("--name", default="gears_v1")
    args = ap.parse_args()

    from ultralytics import YOLO

    YOLO(args.model).train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=0,
        # seen from above, upside down is as valid as mirrored; the generator already turns the parts
        flipud=0.5,
        fliplr=0.5,
        scale=args.scale,
        degrees=0.0,
        mosaic=1.0,
        close_mosaic=min(5, max(1, args.epochs // 4)),
        warmup_epochs=min(3, max(1, args.epochs // 10)),
        patience=20,
        plots=True,
    )


if __name__ == "__main__":  # needed on Windows: the data loaders start new processes
    main()
