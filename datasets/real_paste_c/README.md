# real_paste_c: layout C's photos, pasted: for the final model only

Layout C (`data/captures/bench_3c`, 25 photos) is the held-out validation set (`real_ortho_v3_val`) until a recipe
is chosen: this set trains on it, so use it only for the final model (`datasets/final/`), never in a run whose layout
C score is meant to measure something.

525 images by `scripts/paste_real.py --with-val --new bench_3a bench_3b bench_3c --old --only bench_3c --variants 20
--remove 0.35 --paste 4 12 --out datasets/real_paste_c --seed 2`: each of layout C's photos as it is and 20 times with
each of its own parts taken away with a chance of 0.35 (filled in from the table around it) and 4-12 cut-outs pasted,
the cut-outs from layouts A, B and C (587: 88 carriers, 40 rings, 459 gears), as in real_paste_v1/v2; parts merged
with gears_ortho_v4, every kit by its colour. 1832 parts taken away, 3779 cut-outs pasted; 13 057 boxes (1139
carriers, 787 rings, 8371 gears, 2760 pegs). A big part taken away leaves a soft grey smudge (the inpainting), and its
shadow: no part there, no label.
