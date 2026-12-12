# models: the team's trained weights

- `gears_ortho_v2.pt`: the parts detector on orthophotos (YOLO26n, 4 classes: carrier, ring, gear, peg), trained on
  `datasets/gears_ortho_v2` with `data_realval.yaml` on a Brev L40S on 2026-12-12 (imgsz 1216, best at epoch 50 of
  70, ~20 min). On the real bench (`datasets/real_ortho_v1`): mAP50 0.97, mAP50-95 0.77, recall 0.95.
  `gears_ortho_v2_results.png`: its losses and metrics, epoch by epoch.

- `gears_ortho_v3.pt` (the default now): gears_ortho_v2 fine-tuned 40 epochs on the synthetic images plus the 50 real
  orthophotos of `datasets/real_ortho_v2` (`data_finetune.yaml`), Brev L40S, 2026-12-12 night. On bench_1 (another
  session): mAP50 0.969, mAP50-95 0.805 (v2 0.773), recall 0.960; carriers 0.96, rings 0.975, pegs 0.54 (v2 0.45).
  Merged over bench_1's 28 photos a part's spread is 0.60 mm (median), 0.90 mm (p90) (v2: 0.70, 1.33), and the
  diameters come nearer the kits' (black gears 42.9 mm for 43.0, the pale green carrier 131.0 for 130; v2: 126.9).
  `gears_ortho_v3_results.png`: its curves.

`scripts/locate_world.py`, `eval_world.py` and `selfcal_hand_eye.py` use the newest model here by default. A new model that does better goes here under a new name (`gears_ortho_v3.pt`), with a line in this file.
