# real_ortho_v4: layouts A, B and D relabelled, for training (v6)

Layouts A (`data/captures/bench_3a`, 25 photos), B (`bench_3b`, 32) and D (`bench_4`, 25), cam2 at 0 dB gain,
rectified onto the table and labelled by what the photos agree on:

    python scripts/locate_world.py data/captures/<session> --pixels --labels datasets/real_ortho_v4

(detector gears_ortho_v5, kits by colour, cut boxes solved from their uncut sides). New in v4, `--pixels`
(`world.place_by_pixels`, 2026-12-13):
- a loose red, green or yellow gear is placed by its colour's pixels: v5's yellow boxes stop ~4 mm short of the
  gear on the robot's side (the robot found it too, scripts/finger_offset.py); yellow gears moved 1.6-3.9 mm,
  red and green 0.5-2 mm;
- a coloured ring or carrier never seen whole (cut by the window's near edge) is placed by its pixels too: the red
  ring of A, B, C moved ~31 mm (its boxes had been stretched by labels made from the old merge), D's yellow ring 30;
- a part never seen whole that its colour cannot place (the black edge ring; A's green edge carrier, its pixels
  51 mm off) is left out and greyed in every photo (parts.json: "mask").

82 orthophotos, 1709 boxes. `real_ortho_v4_val` (layout C) and `real_ortho_e` (layout E) are labelled the same way.
