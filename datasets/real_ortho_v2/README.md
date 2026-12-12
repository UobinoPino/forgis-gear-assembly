# real_ortho_v2: the bench from a low survey, real orthophotos with consensus labels

50 cam2 photos of the bench (`survey_images.py --centre -0.06 0.70 --heights 0.15 0.22`, session bench_2_low on
2026-12-12 evening: the camera ~31 and ~38 cm above the table, the wrist turned up to ±60 degrees, tilted ±10; all
four kits' parts: black 140, red and green 130, yellow 150, loose and half built), each rectified onto the table by
`forgis_team.ortho` (1190 x 635, 1 px per mm) with the calibration refined on bench_1 and bench_2_low
(`calibration/cam2/refined.json`).

The labels are what the 50 photos agree on (`scripts/locate_world.py data/captures/bench_2_low --labels
datasets/real_ortho_v2`, detector `models/gears_ortho_v2.pt`): the parts merged in the base frame, each given its kit's
size, drawn back into every photo as the box its silhouette makes there when at least 30 % of the box was seen.
Dropped: things past the table's edge (less than half a part's radius on the table) and parts that fewer than a
quarter of the photos seeing their place found (planets black on a black carrier, mostly). 825 boxes.

Exposure: cam2's auto exposure sits at its 48 ms cap and its gain climbs (the dark gripper fills 39 % of the frame),
so the white table is saturated in 98-99 % of its pixels at both heights; the yellow parts come out pale (saturation
~90-160 of 255) but every whole view still reads them as yellow.

All in `val`: `gears_ortho_v2/data_finetune.yaml` trains on it (listed ten times) with the synthetic images and
validates on `real_ortho_v1` (another session, another layout).
