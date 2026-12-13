# real_paste_v4: real_paste_v2's recipe on the relabelled layouts, D added (v6)

    python scripts/paste_real.py --new bench_3a bench_3b bench_4 --old bench_1 bench_2_low --remove 0.35 \
        --paste 6 12 --skip-original --variants 10 --variants-old 5 --seed 1 --out datasets/real_paste_v4

As real_paste_v2 (parts taken away with a chance of 0.35, 6-12 cut-outs pasted, no photo as it is), from the same
relabelled sessions as real_paste_v3 (layout D added; masked parts greyed). 1210 images, 4216 parts taken away,
10011 cut-outs pasted, 30283 boxes. `datasets/v6/data_v6.yaml` trains on this, real_paste_v3 and the synthetic set.
