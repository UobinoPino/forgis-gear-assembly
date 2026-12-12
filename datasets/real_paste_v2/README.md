# real_paste_v2: more real-based images, with some of each photo's own parts taken away

Made by `scripts/paste_real.py --remove 0.35 --paste 6 12 --skip-original --variants 10 --variants-old 5 --seed 1`
from the same photos as real_paste_v1 (the new exposure's bench_3a/3b, the old exposure's bench_1/bench_2_low; never
bench_3c, the validation layout): each new-exposure photo 10 times, each old one 5 times, none as it is. In each
version every part of the photo's own that it saw whole and alone is taken away with a chance of 0.35 (its silhouette
filled in from the table around it, cv2.inpaint; its shadow stays: a place where there is no part), then 6-12
cut-outs are tried, pasted as in real_paste_v1. So the backgrounds differ from version to version, and the scenes
are denser. Boxes from the geometry, as everywhere.

960 images, 4137 parts taken away, 7738 cut-outs pasted; boxes: carrier 1689, ring 1719, gear 16025, peg 4621.

`data_mix2.yaml`: this, real_paste_v1 and the synthetic images, validated on real_ortho_v3_val.
