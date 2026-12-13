# models: the team's trained weights

- `gears_ortho_v2.pt`: the parts detector on orthophotos (YOLO26n, 4 classes: carrier, ring, gear, peg), trained on
  `datasets/gears_ortho_v2` with `data_realval.yaml` on a Brev L40S on 2026-12-12 (imgsz 1216, best at epoch 50 of
  70, ~20 min). On the real bench (`datasets/real_ortho_v1`): mAP50 0.97, mAP50-95 0.77, recall 0.95.
  `gears_ortho_v2_results.png`: its losses and metrics, epoch by epoch.

- `gears_ortho_v3.pt`: gears_ortho_v2 fine-tuned 40 epochs on the synthetic images plus the 50 real
  orthophotos of `datasets/real_ortho_v2` (`data_finetune.yaml`), Brev L40S, 2026-12-12 night. On bench_1 (another
  session): mAP50 0.969, mAP50-95 0.805 (v2 0.773), recall 0.960; carriers 0.96, rings 0.975, pegs 0.54 (v2 0.45).
  Merged over bench_1's 28 photos a part's spread is 0.60 mm (median), 0.90 mm (p90) (v2: 0.70, 1.33), and the
  diameters come nearer the kits' (black gears 42.9 mm for 43.0, the pale green carrier 131.0 for 130; v2: 126.9).
  `gears_ortho_v3_results.png`: its curves.

- `gears_ortho_v4.pt`: gears_ortho_v3 fine-tuned on the synthetic images plus the real orthophotos
  at both exposures (`data_finetune_v4.yaml`: real_ortho_v2 and the new exposure's real_ortho_v3, layouts A and B),
  Brev L40S, 2026-12-13 night. On layout C (`real_ortho_v3_val`, never trained on, labels corrected after it was
  trained): P 0.980, R 0.995, mAP50 0.997, mAP50-95 0.922 (v3 0.781); carriers 0.996, rings 0.876, gears 0.960,
  pegs 0.857. Its training labels made the green 130 ring a 140 one: it draws that ring's box ~10 mm too big
  (`locate_world` puts it right by its green pixels).

- `gears_ortho_v5.pt` (the default now): gears_ortho_v4 fine-tuned 30 epochs on `real_paste_v2/data_mix2.yaml`
  (real_paste_v2 + real_paste_v1, relabelled: the green ring 130; and the synthetic images), `--scale 0.2`, Brev L40S,
  2026-12-13 night. On layout C (held out): P 0.986, R 0.991, mAP50 0.995, mAP50-95 0.956 (v4 0.922; v4b, v4's
  recipe on the corrected labels, 0.946); carriers 1.000, rings 1.000, gears 0.960, pegs 0.864 (v4b 0.827). Merged
  over layout C's 25 photos a part's spread is 0.30 mm (median), 0.70 mm (p90), 1.4 mm at most (v4 0.40 / 1.06 /
  3.1; v4b 0.40 / 0.92 / 1.9); the green ring reads 130.0 mm from its boxes (v4 139), the other diameters at the
  kits' (carriers 140.4, 130.4, 130.4, 148.5; rings 130.1, 149.2; gears 43.1, 41.3, 41.4, 47.1). On bench_1 0.30 /
  0.40 mm, but bench_1's photos are in real_paste_v1: not a held-out measure. `gears_ortho_v5_results.png`: its curves.
 Merged over layout C's 25 photos
  a part's spread is 0.40 mm (median), 1.00 mm (p90) (v3: 1.00, 1.93); diameters at the kits' (carriers 140.3,
  130.3, 130.3, 148.7; gears 43.0, 41.2-41.3, 47.1). On bench_1 (old exposure) 0.60 / 1.00 mm, as v3: it has not
  forgotten the old photos. `gears_ortho_v4_results.png`: its curves.

- `gears_ortho_v5s.pt` (a candidate, not the default): YOLO26s (9.5 M parameters, 4x v5's), from COCO weights, on
  v5's data and recipe (`data_mix2.yaml`, `--scale 0.2`), 60 epochs, stopped early at 56 (best at 36), Brev L40S.
  On layout C (held out): mAP50-95 0.963 (v5 0.959 on the same laptop check), pegs 0.884 (v5 0.877), gears 0.967;
  spread 0.30 / 0.60 / 1.2 mm median / p90 / max (v5 0.30 / 0.70 / 1.4); green ring 129.9 mm. 264 ms an
  orthophoto on the laptop's CPU (v5 113 ms): a little better, 2.3 times slower.

- `gears_ortho_v5_final.pt` (a candidate, not the default): v5's recipe (from gears_ortho_v4, 30 epochs, `--scale
  0.2`) on `datasets/final/final_mix.yaml`, which adds layout C (`real_paste_c`, the C photos). Layout C is in its
  training now, so its 0.996 there measures nothing: it is to be compared with v5 on a new layout before it becomes
  the default.

`scripts/locate_world.py`, `eval_world.py` and `selfcal_hand_eye.py` use the newest model here by default. A new model that does better goes here under a new name (`gears_ortho_v6.pt`, or `gears_ortho_final.pt`), with a line in this file.
