# gears_synth_v1: synthetic top-down images of the gear kits

1600 images, 640 x 480, made by `scripts/synth_topdown.py --train 1200 --val 200 --test 200` (seed 0) from the
organisers' CAD of the four kits (130, 140, 150, 160 mm). `preview.jpg` shows 12 of them with their boxes.

- **Classes** (`data.yaml`): 0 carrier, 1 ring, 2 gear (planets and the sun are the same part), 3 peg (a carrier's peg
  with no gear on it). A box is the part's whole outline, cut at the image's border. A part hidden for more than 75 %,
  or less than 40 % inside the image, has no box.
- **Scenes**: the parts lying loose as the judges might lay them out (sometimes a gear inside the ring), or an
  assembly in progress (0 to 4 planets, then the sun, then the ring); sometimes a second kit. Distractors: a ChArUco
  sheet, cables, tape, and in a third of the images the gripper's fingers covering the lower part, as cam2 sees them.
- **Randomised**: the scale (0.5 to 3 px per mm: from the whole table to a close look at one part), the parts'
  colours (one colour per kit or per part), the table (wood, plain, mottled), the light's direction and its shadows,
  blur, noise, vignetting, JPEG quality.
- **Ground truth** in `gt/<split>/<image>.json`: the scale, every part's centre and diameter in pixels, its kit,
  turn and where it sits (table, peg, centre, carrier), how much of it is visible; and every peg. `locate_parts.py
  --eval` uses it to give the error in millimetres, not only the detection score.

What it does **not** have yet, and the real cam2 photos do: the fisheye lens and the perspective (the renders are
orthographic, as if from infinitely far above), a white table under strong light, the gripper filling the lower half
of every image, and the cell's viewing height, where the parts are only a few tens of pixels wide unless the photo
goes to the network at full size (`--imgsz`).
