# real_ortho_e: layout E, the runs' height (2026-12-13), held out

The frames of two passes over the bench at the observation pose's height (TCP z 0.30, as the assembly runs see it):
`data/captures/motion_20261213_092431` (scripts/motion_lag_test.py) and `stream_20261213_095049` (stream_try.py
--pass), each frame with the robot's pose at its own stamp (forgis_team.stream; a frame shows its stamp + 5 ms),
turned into sessions by

    python scripts/frames_to_captures.py data/captures/motion_20261213_092431 bench_e1     # 24 of 35 frames
    python scripts/frames_to_captures.py data/captures/stream_20261213_095049 bench_e2     # 14 of 14

(frames over 7 cm/s, or taken while the arm sped up with only straight lines between states, left out), and
labelled as `real_ortho_v4` (`locate_world.py --pixels`): 38 orthophotos, 1544 boxes. Some frames were taken while
the arm moved (up to 6 cm/s, cam2's exposure up to 48 ms: ~3 mm of smear). The second check of v6, besides layout C.
Its labels come from gears_ortho_v5's own boxes (corrected): a model like v5 has a small head start here.
