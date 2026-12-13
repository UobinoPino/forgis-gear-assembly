# real_ortho_v3_val: the bench with cam2's new exposure, layout C, consensus labels

25 cam2 photos (`data/captures/bench_3c`, 2026-12-12 night, camera ~34 cm, the wrist turned up to ±60 degrees) of a
third layout of all four kits, taken with cam2's gain fixed at 0 dB; labelled as `real_ortho_v3` (518 boxes) but
never trained on: the validation set for models meant for the new exposure (`data_finetune_v4.yaml`).

Labels made again on 2026-12-13 with gears_ortho_v4 and every part's kit from its colour: the green ring is 130, not
140 (the earlier labels drew it from the detector's oversized boxes, its shadow in them), and placed by its green
pixels (6-7 mm from where the boxes put it). 518 boxes.
