# real_paste_v1: real parts pasted into real orthophotos

1485 images made by `scripts/paste_real.py` (seed 0) from the real survey photos: the new exposure's layouts A and B
(`data/captures/bench_3a`, `bench_3b`: 57 photos) and the old exposure's bench_1 and bench_2_low (78), each photo
as it is plus 10 versions with 3-8 cut-outs pasted onto its free table, cut-outs only from photos of the same
exposure. 1060 cut-outs (parts, or carriers with what sits on them, that a photo saw whole and alone), 5290 pasted:
each where the new photo's camera sees it as its own camera did (the same distance from the camera's foot for the
camera's height, turned about the foot: its wall still faces the camera), its brightness matched to the table there.
Every box -- the photo's own parts and the pasted ones -- is the silhouette the geometry gives
(`forgis_team.world.silhouette_box`) from the parts merged over each layout's photos (`data/world/<session>/
parts.json`, calibration refined on five sessions, detector gears_ortho_v3): 35 699 boxes (2966 carriers, 2879 rings,
21 631 gears, 8223 pegs).

Not used: layout C (`bench_3c`, `real_ortho_v3_val`), kept to validate on. The pasted parts have no shadows of their
own, and the cut-outs keep the colour of their exposure.

`data_mix.yaml`: these with the synthetic images (gears_ortho_v2's train); `data.yaml`: these alone; both validate on
real_ortho_v3_val.
