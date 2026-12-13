# gears_ortho_v2: synthetic orthophotos of the bench

3000 images, 1190 x 635 (1 px per mm over the table window of `calibration/table.json`), made by
`scripts/synth_ortho.py` (seed 0: 2400 train, 300 val, 300 test) from the organisers' CAD of the four kits. They are
what the robot's detector sees: a cam2 photo rectified onto the table by `forgis_team.ortho`, x right, y away from the
robot, grey (128) where the camera saw nothing or the gripper. `preview.jpg` shows 6 of them with their boxes and the
camera's foot (red cross).

- **Classes** (`data.yaml`): 0 carrier, 1 ring, 2 gear (planets and the sun are the same part), 3 peg (a carrier's peg
  with no gear on it). A box is the part as the orthophoto shows it, its wall included (the parallax: the further from
  the camera's foot, the more of the wall facing the camera shows), and whole where another part or the grey hides
  some of it. A part less than 30 % visible, or less than 40 % inside the image, has no box.
- **How they are made**: one to four kits, each its own size and colour, laid out loose as the judges might, or half
  built (planets on the pegs, then the sun, then the ring); a ChArUco sheet, tape, cables, dark objects; the table's
  edge and the room beyond it at times. A tool pose as the arm takes photos (over the parts, tool down, turned any
  way, tilted up to 12 degrees, the camera 26 to 60 cm above the table); the scene drawn as cam2 sees it from there,
  layer by layer from the table up; photographed as a 2048 x 1536 fisheye photo with cam2's calibration (resolution,
  exposure rising with the height as on the bench photos, a tone curve that washes the light colours out, white
  balance, vignetting, blur, noise, JPEG); rectified by the same code as the real photos, the real gripper's mask
  (`calibration/cam2/gripper_closed.png`) included.
- **Colours**: the kits' real ones as cam2 shows them (black, red, green measured on the bench; yellow guessed) in
  80 % of the kits, random ones otherwise. Which colour is which size is random: the detector tells the type, the
  pixels the colour (`forgis_team.world.colour_of`), the size and `forgis_team.kit.COLOUR_KIT` the kit.
- **Ground truth** in `gt/<split>/<image>.json`: the window, the tool pose and the camera's position and height, the
  exposure; every part's kit, colour, axis in the base frame (m), turn, height of its base, where it sits (table, peg,
  centre, carrier), how much of it is visible, its box; every peg. To measure `forgis_team.world`'s positions in
  millimetres, not only the boxes.

Train (on a GPU; the orthophotos go to the network at about full size):

```bash
python scripts/train_yolo.py --data datasets/gears_ortho_v2/data.yaml --imgsz 1216 --device 0 --epochs 100 --name gears_ortho_v2
```

What it does **not** have: the parts' real material (the CAD's surfaces lit by a simple model, no specular glints),
people's hands, the gripper open (only its closed mask exists so far), parts lying on each other or tipped over.
