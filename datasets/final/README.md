# final: the data for the model the demo runs, layout C included

Until a recipe is chosen, layout C (`data/captures/bench_3c`, `real_ortho_v3_val`) is the held-out validation set.
The final model trains on it too: 25 more photos of another layout, ~500 boxes. Once trained on, layout C measures
nothing any more: the `val` in these files is only a check that nothing broke. So: choose the recipe first, on the
held-out runs (v4b, v5, v5s, and maybe the real-only `real_paste_v2/data_real2.yaml`), then train once with the
matching file here.

- `final_mix.yaml` (recipe v5, v5s): real_paste_v2, real_paste_v1, `real_paste_c` and the synthetic images.
- `final_finetune.yaml` (recipe v4b): the synthetic images, real_ortho_v2 five times, real_ortho_v3 and
  real_ortho_v3_val (layout C's photos as they are) eight times each.
- `final_real.yaml` (real only): real_paste_v2, v1 and c, no synthetic images.

`real_paste_c` (525 images, 13 057 boxes): layout C's photos, each as it is and 20 times with some of its parts taken away (chance 0.35) and 4-12
cut-outs pasted, cut-outs from layouts A, B and C (`scripts/paste_real.py --with-val --new bench_3a bench_3b bench_3c
--old --only bench_3c --variants 20 --remove 0.35 --paste 4 12 --out datasets/real_paste_c --seed 2`).

Training (Brev), from the winner's weights, a short fine-tune:

    # v5 won:
    python scripts/train_yolo.py --data datasets/final/final_mix.yaml --model runs/gears_ortho_v5/weights/best.pt \
        --imgsz 1216 --device 0 --epochs 15 --scale 0.2 --name gears_ortho_final
    # v5s won: the same with --model runs/gears_ortho_v5s/weights/best.pt --epochs 20
    # v4b won:
    python scripts/train_yolo.py --data datasets/final/final_finetune.yaml --model runs/gears_ortho_v4b/weights/best.pt \
        --imgsz 1216 --device 0 --epochs 15 --name gears_ortho_final
    # real only won: --data datasets/final/final_real.yaml, from that run's best.pt, --scale 0.2

Then `models/gears_ortho_final.pt` (or the next number), checked on the bench with `scripts/locate_world.py --measure`
on a new survey: the spread of each part over the photos, the diameters against the kits.
