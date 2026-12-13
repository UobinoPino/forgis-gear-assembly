# real_ortho_v3: the bench with cam2's new exposure, two layouts, consensus labels

57 cam2 photos taken after cam2's gain was fixed at 0 dB (2026-12-12 23:08): layout A (`data/captures/bench_3a`,
25 photos, camera ~31 cm) and layout B (`bench_3b`, 32 photos, ~38 cm), the parts moved by hand in between; the
wrist turned up to ±60 degrees and tilted ±10. All four kits each time (one carrier, ring and 5 gears per colour:
black 140, red and green 130, yellow 150), loose and half built.

Each layout's photos rectified onto the table (`forgis_team.ortho`, calibration refined on five sessions) and
labelled by what they agree on (`scripts/locate_world.py data/captures/bench_3a --labels datasets/real_ortho_v3`,
then bench_3b; detector `models/gears_ortho_v3.pt`): 1266 boxes. Its sibling `real_ortho_v3_val` (layout C) is kept
apart to validate on. `gears_ortho_v2/data_finetune_v4.yaml` trains on these (listed eight times).

Labels made again on 2026-12-13 with gears_ortho_v4 and every part's kit from its colour: the green ring is 130, not
140 (the earlier labels drew it from the detector's oversized boxes, its shadow in them), and placed by its green
pixels (6-7 mm from where the boxes put it). 1266 boxes.
