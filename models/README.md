# models: the team's trained weights

- `gears_ortho_v2.pt`: the parts detector on orthophotos (YOLO26n, 4 classes: carrier, ring, gear, peg), trained on
  `datasets/gears_ortho_v2` with `data_realval.yaml` on a Brev L40S on 2026-12-12 (imgsz 1216, best at epoch 50 of
  70, ~20 min). On the real bench (`datasets/real_ortho_v1`): mAP50 0.97, mAP50-95 0.77, recall 0.95.
  `gears_ortho_v2_results.png`: its losses and metrics, epoch by epoch.

`scripts/locate_world.py` uses `gears_ortho_v2.pt` when there is no `runs/gears_ortho_v2/weights/best.pt` of your
own. A new model that does better goes here under a new name (`gears_ortho_v3.pt`), with a line in this file.
