# real_paste_v1: real parts pasted into real orthophotos

1485 images made by `scripts/paste_real.py` (seed 0) from the real survey photos: the new exposure's layouts A and B
(`data/captures/bench_3a`, `bench_3b`: 57 photos) and the old exposure's bench_1 and bench_2_low (78), each photo
as it is plus 10 versions with 3-8 cut-outs pasted onto its free table, cut-outs only from photos of the same
exposure. 1073 cut-outs (parts, or carriers with what sits on them, that a photo saw whole and alone), 6407 pasted:
each where the new photo's camera sees it as its own camera did (the same distance from the camera's foot for the
camera's height, turned about the foot: its wall still faces the camera), its brightness matched to the table there.
Every box -- the photo's own parts and the pasted ones -- is the silhouette the geometry gives
(`forgis_team.world.silhouette_box`) from the parts merged over each layout's photos (`data/world/<session>/
parts.json`, calibration refined on five sessions): 36 837 boxes (2971 carriers, 2876 rings, 22 765 gears, 8225
pegs). Made again on 2026-12-13 after layouts A and B were relabelled (detector gears_ortho_v4, every kit by its
colour: the green ring 130, not 140).

Not used: layout C (`bench_3c`, `real_ortho_v3_val`), kept to validate on. The pasted parts have no shadows of their
own, and the cut-outs keep the colour of their exposure.

`data_mix.yaml`: these with the synthetic images (gears_ortho_v2's train); `data.yaml`: these alone; both validate on
real_ortho_v3_val.
