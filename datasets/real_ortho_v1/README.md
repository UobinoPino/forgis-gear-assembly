# real_ortho_v1: the bench, real orthophotos with consensus labels

28 cam2 photos of the bench (`survey_images.py`, session bench_1 on 2026-12-12: black, red and green parts loose, a
black carrier with planets on it), each rectified onto the table by `forgis_team.ortho` (1190 x 635, 1 px per mm,
grey where the camera saw nothing or the gripper).

The labels are what all 28 photos agree on: `scripts/locate_world.py data/captures/bench_1 --labels
datasets/real_ortho_v1` ran the detector (gears_v1) on every orthophoto, merged the parts in the base frame, gave
each its kit's size, and drew every part back into every photo as the box its silhouette makes there (its height's
parallax included, as in gears_ortho_v2), when at least 30 % of the box was seen. A part no photo's detector found
has no box; the black carrier's middle gear is taken for a sun.

All images are in `val`: it is a test set for models trained on synthetic images (`gears_ortho_v2/data_realval.yaml`
validates on it). gears_v1 scores mAP50 0.86, mAP50-95 0.62 here.
