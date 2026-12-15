# Forgis x NVIDIA: planetary gear assembly

Challenge 1 of the Forgis x NVIDIA Physical AI Hackathon: an autonomous **UR12e + Robotiq 2F-140** robotic cell that
locates, grasps, and assembles planetary gearboxes (carrier, 4 planets, sun gear, and ring gear) across multiple kit
sizes (`130 mm`, `140 mm`, `150 mm`).

## Capabilities & Tasks

1. **Calibration & Bench Self-Calibration** (`src/forgis_team/calibration.py`, `selfcal.py`, `calibration/`)
   - Wrist camera (`cam2`) and fixed camera (`cam1`) intrinsics, hand-eye calibration, and force-touch fingertip calibration.
   - Multi-session bench self-calibration (`calibration/cam2/refined.json`) achieving ~0.6 mm median cross-view repeatability.
2. **Orthophoto Vision & 3D Part Localization** (`src/forgis_team/ortho.py`, `world.py`, `parts.py`, `closeup.py`, `models/`)
   - Rectifies wrist-camera frames onto the table at `1 px/mm` in the robot base frame.
   - Runs a custom YOLO detector (`models/gears_ortho_v5.pt`, trained on synthetic + real orthophotos) to detect **carriers, rings, gears, and empty pegs**, solve exact height parallax, classify kits by colour/size, merge multi-view detections, and refine part centres from close-up views (with optional SAM 3 fallback).
3. **End-to-End Autonomous Assembly** (`scripts/try_pipeline.py`, `scripts/assembly/`, `scripts/gear_grasp/`)
   - Full pipeline (`--auto` / `--demo`): workspace survey → carrier & part inventory → inside-out pick-and-place of the **4 planets** onto carrier pegs → compliant **sun-gear** meshing (scripted search or learned residual PPO policy via `--sun-policy`) → **ring-gear** wall grasp and compliant search placement over the meshed planets.
   - Force-guarded contact handling with automatic unload and support for kits with or without rings.
4. **RL Insertion Policies & Sim-to-Real Deployment** (`deploy/`, `scripts/rl_sun_insert.py`, `scripts/rl_ring_insert.py`, `scripts/assembly/sun_policy.py`)
   - **Forge Gear-Mesh RL + Admittance** (`deploy/`, see [deploy/README.md](deploy/README.md)): 15 Hz `rl_games` policy paired with a 100 Hz mass-damper admittance controller (`md_admittance.py`), UR12e DH IK, and F/T taring.
   - **Isaac Lab RSL-RL Insertion Controllers**: real-robot controllers for sun-gear (`scripts/rl_sun_insert.py`), ring-gear (`scripts/rl_ring_insert.py`), and residual PPO sun insertion (`scripts/assembly/sun_policy.py`).
5. **Operator Web HMI** (`ui/`, see [ui/README.md](ui/README.md))
   - Live undistorted camera stream, click-to-select assembly plate, **Start / Pause / Stop** controls (hard-stopping the arm via `cell.stop()`), digital twin progress, and live force/torque telemetry.

### Quick Run (Demo with HMI)

```bash
# Terminal 1: start the HMI web server (http://127.0.0.1:8000/)
python ui/server.py

# Terminal 2: start the autonomous assembly demo controlled from the HMI
python scripts/try_pipeline.py --demo
# Or with the learned residual PPO policy for sun-gear insertion:
python scripts/try_pipeline.py --demo --sun-policy models/sun_policy.pt
```

## What you need

- Python 3.10 or newer (`python --version` on Windows, `python3 --version` on macOS and Linux)
- git
- from the organisers: the **team token** and the **cell's address**; for episodes also `team_key.json`
- to download episodes: `gcloud` ([install](https://cloud.google.com/sdk/docs/install))

## 1. Clone

```bash
git clone https://github.com/UobinoPino/forgis-gear-assembly.git
cd forgis-gear-assembly
```

Every command below runs from this folder. In PyCharm: **File → Open** the folder, then the **Terminal** tab
(Alt+F12) opens there.

## 2. Create the environment and install

Windows (PowerShell, the default terminal in PyCharm):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,episodes]"
```

If PowerShell says *running scripts is disabled*, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
then activate again.

macOS and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,episodes]"
```

This installs `cell-api` 0.4.0 (the version the cells run), NumPy, OpenCV, the MCAP readers and pytest. In PyCharm,
set the interpreter to this environment: **Settings → Project → Python Interpreter → Add Interpreter → Existing** and
pick `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python`. New terminals then activate it by themselves.

Offline check, no cell network needed:

```bash
python -m pytest
```

## 3. Configure the cell

```powershell
Copy-Item .env.example .env      # Windows
```

```bash
cp .env.example .env             # macOS and Linux
```

Open `.env`, write the team token in `CELL_TOKEN` and check `CELL_HOST`. `.env` is in `.gitignore`, so the token never
goes into git (`git check-ignore .env` prints `.env`). Never paste it into tracked files, issues or chats.

| Cell | Event Wi-Fi | Cable into the cell's switch |
| --- | --- | --- |
| UR12e_1 | 192.168.252.33 | 192.168.13.30 |
| UR12e_2 | 192.168.252.41 | 192.168.12.30 |

The addresses come from the cells' configuration in the
[Jetson repository](https://github.com/ForgisX/Hackathon-NvidiaxForgis-December) (`cells/UR12e_*/cell.yaml`); the
Wi-Fi ones are given by DHCP, so the organisers' word wins. Gateway port: 5560.

## 4. Reach the cell

Join the event Wi-Fi, then:

```powershell
Test-NetConnection 192.168.252.33 -Port 5560     # Windows: must say TcpTestSucceeded : True
```

```bash
nc -zv 192.168.252.33 5560                       # macOS and Linux: must say succeeded or open
```

If it fails: another Wi-Fi using the same addresses, a VPN, or the gateway is down (ask the organisers).

## 5. Talk to the cell (nothing moves)

```bash
python scripts/hello_cell.py        # robot, joints, commands, mode, position, state() latency
python scripts/fetch_examples.py    # downloads the official cell-api examples into examples/cell_api/
python scripts/check_cell.py        # checks robot, gripper, cameras, recording, jogging
python scripts/check_cell.py --save # also saves one image per camera in data/check/
```

Camera intrinsics (focal length, centre, distortion), with a calibration board on the table and someone at the
emergency stop: `python scripts/calibrate_camera.py --camera cam2 --freedrive` (Enter for each of ~20 photos, `q` to
finish; `--help` for the board's size). Result in `data/calib/cam2/intrinsics.json`. With `--auto` the arm moves by
itself to ~40 poses around where you place it (try `--auto --dry-run` first: it prints the poses and moves nothing).
Then `python scripts/hand_eye.py --camera cam2` gives where the camera is in the tool frame, from the same photos
(`data/calib/cam2/hand_eye.json`); it moves nothing.
Last, `python scripts/calibrate_fingertip.py --workspace -0.02 0.47 0.06 0.10 0.68 0.15` gives where the closed
fingers' tip is in the tool frame (`data/calib/tool/fingertip.json`): the arm touches the board ~20 times with
different tilts, feeling the contact with its force sensor. The board must not have moved since `hand_eye.py`.
The results the team shares are in `calibration/` (copy `data/calib/tool/fingertip.json` to `calibration/tool/`).
`python scripts/check_calibration.py` checks the whole chain on the board (moves nothing; `--point` then sends the
fingers' tip 10 mm above a board corner, to look at). In your code, `forgis_team.calibration.Calibration.load()`
gives `pixel_to_base(u, v, tcp_pose, z)` and `tcp_for_tip(point, quat)`: see the module's first lines.
A camera fixed in the cell (cam1): `python scripts/fixed_camera.py --help` (its lens with `calibrate_camera.py
--camera cam1`, then where it is from photo pairs with the wrist camera); in code, `FixedCamera.load("cam1")`.

From a photo to the robot: `python scripts/observe_pose.py --go` sends the arm to the team's observation pose
(`calibration/observe_pose.json`; `--save --freedrive` to choose another), `python scripts/capture_frame.py` saves a
photo WITH the robot's pose, and `python scripts/try_pipeline.py --z 0.016 --sam3` does the whole chain: photo, the
parts found by SAM 3 (`scripts/localization/localization.py`; without `--sam3`, by colour), their place in the base
frame, the fingers' tip sent 5 cm above the one you choose. `--z` is the height of the part's top face in the base
frame (the table is at about 0.004 m). SAM 3 needs, once:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers pillow
hf auth login        # a Hugging Face token, after accepting the licence on the facebook/sam3 page
```

`hello_cell.py` must print 6 joints and `mode: ready`. If the mode is another one, `check_cell.py` says what to do.

Before moving the arm (`examples/cell_api/first_steps.py`) someone must always stand at the emergency stop.

## 6. Recorded episodes (optional)

Put `team_key.json` in `secrets/` (ignored by git). Then:

```powershell
$env:CLOUDSDK_CONFIG = "$HOME\.cell-gcloud"
gcloud auth activate-service-account --key-file secrets\team_key.json
gcloud storage ls gs://<bucket>/<cell>/
gcloud storage cp -r gs://<bucket>/<cell>/<episode> data\episodes\
```

```bash
export CLOUDSDK_CONFIG=~/.cell-gcloud
gcloud auth activate-service-account --key-file secrets/team_key.json
gcloud storage ls gs://<bucket>/<cell>/
gcloud storage cp -r gs://<bucket>/<cell>/<episode> data/episodes/
```

`cell.record_status()["uploads"]` prints the bucket and the path. `data/` is ignored by git.

## 7. GPU on NVIDIA Brev (training only)

The team's GPU credits live in a Brev organisation. The GPU instance is for training only: it cannot reach the cell,
which is on the event Wi-Fi.

Everyone, once:

1. Open the invite link the team captain shared and create your Brev account.
2. Install the Brev CLI. On Windows, use WSL (Ubuntu); on macOS, `brew install brevdev/homebrew-brev/brev` instead of
   the first line below.

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh)"
brev --version
brev login          # if no browser opens (WSL), copy the link into your browser
brev ls             # the team's instances (empty until one is created)
```

If you are in more than one Brev organisation, pick the team's one: `brev org set <organisation>`.

Once the captain has created an instance and shared it with you (Compute → instance → **Share SSH Access**; for
Jupyter, **HTTP Ports** → Share):

```bash
brev shell <instance>                          # a terminal on the GPU machine
brev open <instance>                           # VS Code on it (needs the Remote - SSH extension)
brev port-forward <instance> --port 8888:8888  # Jupyter at http://localhost:8888
```

Rules for the shared instance:

- Everyone with access sees all its files: no cell token on it. Clone this repository with a GitHub token limited to
  this repository only.
- One folder or branch per person, so nobody overwrites anyone else's work.
- It uses credits while running: stop it when nobody is training.

## 8. Finding the parts (YOLO)

A detector for the parts seen from above: carrier, ring, gear (planets and the sun are the same part) and peg (a
carrier's peg with nothing on it). It learns from synthetic images made from the organisers' CAD; then
`forgis_team.parts.interpret` turns its boxes into millimetres, the kit size, each carrier's centre and turn (fitted to
its pegs) and what already sits on it. The kits' measures are in `forgis_team.kit`.

```bash
pip install -e ".[vision]"                                     # Ultralytics (YOLO) and SciPy
python scripts/synth_topdown.py                                # datasets/gears_synth_v1 (needs the CAD folder)
python scripts/train_yolo.py --data datasets/gears_synth_v1/data.yaml --epochs 12 --imgsz 512  # CPU: ~8 min an epoch
python scripts/locate_parts.py --eval datasets/gears_synth_v1  # error in mm on the synthetic test images
python scripts/locate_parts.py --images frames/ --imgsz 1024   # photos: overlays in runs/gears_v1/located/
```

- `datasets/gears_synth_v1/`: 1600 images with boxes and ground truth, the first top-down set, superseded by the
  orthophotos (`gears_ortho_v2`) and no longer in git (its last version: commit 92234cb3).
  `python scripts/synth_topdown.py` makes them again or a new set; it needs the organisers' CAD folder (`TEAM_CAD_DIR`
  in `.env`, else `data/cad/`).
- On a GPU (Brev): `python scripts/train_yolo.py --data datasets/gears_synth_v1/data.yaml --device 0 --epochs 100`.
- Real photos, to train on them too: `python scripts/capture_images.py` (moves nothing: Enter for each photo, saved
  with the robot's pose in `data/captures/`), then `python scripts/prelabel.py data/captures/<session> --name real_v1`
  writes `datasets/real_v1/` with the detector's boxes: correct them in CVAT, Label Studio or Roboflow, then train.
- Or the arm takes them by itself: `python scripts/survey_images.py --dry-run` prints ~27 poses above where it starts
  (3 heights, shifted, turned, tilted; 5 cm/s, the TCP never below 12 cm), then without `--dry-run` it visits them
  with a cam2 photo at each and comes back. Someone at the emergency stop.
- Photos larger than the training images (cam2 gives 2048 x 1536) need a larger `--imgsz` (1024 or more), so that the
  parts keep about the size in pixels they had in training.
- On the robot, `to_mm` comes from the calibration: `Calibration.pixel_to_base(u, v, tcp_pose, z)` at the parts'
  height, times 1000.

## 9. The parts in the robot's base frame (orthophotos)

The datasets' images, labels and ground truth are not in git (15 000 files): they are in the GitHub release
`datasets-1`, one .tar per dataset; git keeps each dataset's README and yaml files, and `datasets/manifest.json`.
After cloning (and on Brev, after `git pull`), get them back:

```bash
python scripts/get_datasets.py                       # all (~425 MB); or name some: real_paste_v2 real_ortho_v3_val
# without the GitHub CLI logged in (Brev): read -s GITHUB_TOKEN && export GITHUB_TOKEN   (a token with repo access)
python scripts/pack_datasets.py --tag datasets-2 real_paste_v3   # a new or remade dataset: pack it, then
gh release create datasets-2 ../dataset_release/real_paste_v3.tar --title "datasets-2"   # (or gh release upload)
```

On the robot each cam2 photo is first rectified onto the table (`forgis_team.ortho`): an orthophoto at 1 px per mm,
x right and y away from the robot, the lens and the perspective gone, grey where the camera saw nothing or the
gripper. The detector runs on it, and `forgis_team.world` turns every box into the part's axis in the base frame (the
parallax of the part's height solved exactly), with its colour, diameter and kit; the photos' parts are then merged.

```bash
python scripts/gripper_mask.py data/captures/bench_1 data/captures/first_look   # once: calibration/cam2/gripper_closed.png
python scripts/measure_table.py data/captures/bench_1                           # once: calibration/table.json
python scripts/synth_ortho.py --preview 6                 # a look at the synthetic orthophotos
python scripts/synth_ortho.py                             # datasets/gears_ortho_v2 (~25 min on a laptop)
python scripts/train_yolo.py --data datasets/gears_ortho_v2/data_realval.yaml --imgsz 1216 --device 0 --epochs 80 --name gears_ortho_v2
python scripts/locate_world.py data/captures/bench_1      # photos -> data/world/bench_1/parts.json
python scripts/bench_scene.py data/world/bench_1/parts.json --kit red   # inventory, CAD on the photos, 3D scene
```

- `bench_scene.py` (`forgis_team.scene`, `pip install -e ".[scene]"`) checks the survey against reality: every
  part's CAD (the organisers' STL, `TEAM_CAD_DIR` in `.env`) placed where the survey found it, its outline drawn
  over each photo (`data/world/<session>/cad/*_cad.jpg`: it should sit on its part) and in a 3D scene with the
  table's photo and the survey's cameras (`scene.rrd`: `rerun data/world/<session>/scene.rrd`). It counts the parts
  by colour and says whether a colour's kit (1 carrier, 5 gears, 1 ring) can be assembled, with which parts and
  where, or what is missing (and the same-size parts of other colours). In code: `Bench.from_world(*loc.merge(views))`
  then `bench.kit_for("red")`. A carrier is turned by its pegs; a gear's or a ring's turn is not measured (0).

- `data_realval.yaml` trains on the synthetic images and validates on `datasets/real_ortho_v1`: 28 real orthophotos
  of the bench labelled by what all of them agree on (`locate_world.py --labels`: the merged parts drawn back into
  each photo), so the best weights are picked on real images. `data.yaml` validates on the synthetic val split.
- On it, gears_v1 scores mAP50 0.86, mAP50-95 0.62, recall 0.79; gears_ortho_v2 (YOLO26n, 2026-12-12 on a Brev
  L40S: 18 s an epoch, best at epoch 50, stopped at 70) mAP50 0.97, mAP50-95 0.77, recall 0.95 (carriers 0.93 and
  rings 0.96 mAP50-95). With it the bench's diameters land on the kits': black carrier 140.4 mm, red 130.3, black
  ring 140.5, loose black gears 43.0-43.3; a part's position agrees across photos within 1-3 mm.
- On a Brev instance `pip install -e ".[vision]"` can fail (an old pip, no editable install): `pip install ultralytics
  scipy`, then run with `PYTHONPATH=src` and the Python that pip installed for (`/usr/bin/python3` if `python` is a
  venv's). The weights land in `runs/` (not in git): copy `best.pt` back by hand; the team's current one is
  `models/gears_ortho_v2.pt`, which `locate_world.py` uses by default.
- `python scripts/eval_world.py` measures the whole chain in millimetres on the synthetic test split (300 images,
  one photo each, ground truth known). gears_ortho_v2: found 98.7-100 % of the parts; axis error median 0.22 mm
  (gears), 0.40 (rings), 0.45 (pegs), 0.57 (carriers); for the parts seen whole (what a merged position is made
  of) the 90th percentile is 0.67 mm (gears), 0.75 (rings), 0.95 (pegs), 1.06 (carriers). Partly hidden or cut
  parts are worse (p90 2-3 mm: the box is a guess there), and so are the gears whose carrier the photo does not show
  (taken as on the table, up to 14 mm off). Merging photos fixes both: on synthetic layouts seen from 6 poses each
  (`synth_ortho.py --multiview 40 --views 6 --out data/synth_multiview`) the merged parts are 0.18 mm off (median),
  0.46 mm (p90). On the robot the calibration adds its own error on top (next point).
- cam2's calibration refined on the bench (`scripts/selfcal_hand_eye.py data/captures/bench_1 --intrinsics --write`,
  `forgis_team.selfcal`): parts that stood still must come out at the same place in every photo; the camera's turn
  and shift on the tool and the lens's focal, centre and distortion are changed a little to make them. On synthetic
  layouts it finds a known error put into the calibration (0.3 deg, 1.5 mm, 0.4 % focal, 3 px) back exactly. On the
  bench, fitted on half the photos, the other half's spread goes from 1.5 to 1.0 mm rms (p90 2.1 to 1.3); both
  halves find the same change (focal +1.7 %, the camera 6 mm further back along its axis, 0.2 deg). The result is
  `calibration/cam2/refined.json`, which `Calibration.load()` uses (delete it to go back to the board's). With it a
  part's spread across the bench photos is 0.60 mm (median; 1.15 before), the diameters stay within 1 % of the
  kits'. What it cannot see is a shift of everything alike: the fingertip check on the robot says that.
  Checked across sessions (each folder's parts merged on their own: they moved in between): fitted on bench_1, the
  evening's bench_2_low spread goes from 2.25 to 1.58 mm rms; fitted on bench_2_low, bench_1's from 1.46 to 1.03.
  `refined.json` is now the fit on all five sessions (bench_1, bench_2_low, bench_3a/b/c): fitted on any one of
  them, the others' spread drops 30-45 % (e.g. 1.84 -> 0.99 mm rms); all together 1.86 -> 1.05 mm (focal +1.7 %,
  the camera 6.3 mm further back along its axis, 0.4 deg).
  Fitted again on 2026-12-13 with gears_ortho_v5's boxes on all six sessions (bench_4 = layout D added): the same
  calibration within 0.02 deg, 0.05 mm and 0.02 % of focal (spread 1.64 -> 0.53 mm rms, v3's boxes gave 1.05);
  fitted on the five older ones it does no better than refined.json on layout D, which neither saw (0.60 / 1.20 mm
  median / p90): refined.json kept. The camera has not moved since (layout D's own fit agrees).
- cam2's exposure (read on /cameras/settings and /cameras/cam2/stats through the Foxglove bridge): auto exposure
  at its 48 ms cap (cell.yaml's ExposureAutoUpperLimit), auto gain climbing (12.4 dB at the node's start): the
  black gripper is 39 % of the frame, so the white table is saturated in 98-99 % of its pixels, from 31 cm as from
  38 cm. Light colours come out pale; every part is still read as its colour. The teams' gateway cannot change it:
  it takes the cell's profile on the Jetson (`~/cell/cells/UR12e_1/cell.yaml`, cam2's settings) and a cell restart.
  **Changed on 2026-12-12 at 23:08 (agreed with the organisers):** cam2's settings are now `<<: *lucid`,
  `GainAuto: "Off"`, `Gain: 0.0` (auto exposure kept, capped at 48 ms); cam1 untouched. The table went from
  98-99 % saturated to a median of 184 (28 % at 255, the hot spot), the yellow and green parts came back full
  coloured. The original is `~/cell/cells/UR12e_1/cell.yaml.bak-20261212-gearfitters` on the Jetson: copy it back
  and `systemctl --user restart cell` to undo. Photos taken before that look different (data/captures/bench_1,
  bench_2_low): a model fine-tuned on them should see new-exposure photos too.
- Fine-tuning on real photos: `datasets/real_ortho_v2` (the evening's 50-photo survey, consensus labels) and
  `datasets/gears_ortho_v2/data_finetune.yaml` (the synthetic images plus the real ones listed ten times, validated
  on bench_1's `real_ortho_v1`): `python scripts/train_yolo.py --data datasets/gears_ortho_v2/data_finetune.yaml
  --model models/gears_ortho_v2.pt --imgsz 1216 --device 0 --epochs 40 --name gears_ortho_v3`. With the new
  exposure: `datasets/real_ortho_v3` (layouts A and B, 57 photos) and `real_ortho_v3_val` (layout C, 25),
  `data_finetune_v4.yaml`, from `models/gears_ortho_v3.pt`, `--name gears_ortho_v4`: on layout C mAP50-95 0.922
  with the corrected labels (v3 0.781), a part's spread over its 25 photos 0.40 mm median, 1.00 mm p90 (v3 1.00,
  1.93).
- `gears_ortho_v5` (the default now): v4 fine-tuned on `real_paste_v2/data_mix2.yaml` (real-based copy-paste images
  plus the synthetic ones) with `--scale 0.2`: on layout C mAP50-95 0.956, spread 0.30 mm median, 0.70 mm p90; the
  final model's data, layout C included, is in `datasets/final/`.
- Every part takes its kit from its colour (`kit.COLOUR_KIT`); a ring's or carrier's measured size only checks it.
  At the new exposure the green 130 ring read 135 mm (v3: its shadow in the box), the labels of layouts A-C made it
  a 140 ring from that, and v4, trained on them, read 139: a ruler says 130, and so do its green pixels. When a
  ring's or carrier's size disagrees with its colour's kit by more than 5 mm, `locate_world` now takes its place and
  size from its own colour's pixels (`world.colour_box`; not for black): the green ring moved 6-7 mm, back to 130 mm.
  real_ortho_v3, real_ortho_v3_val and both real_paste sets were made again with that.
- `locate_world.py` drops a part whose axis is off the table, or that fewer than a quarter of the photos that saw
  its place found (a glint, the table's edge).
- A close look before acting (`forgis_team.closeup`, `scripts/closeup.py`, nothing moves yet): `closeup_pose` puts
  cam2 ~31 cm above the table with the part just in front of the closed fingers (they sit on the optical axis),
  2.7 px/mm, slant ~0.25; `refine` fits the part's outline (tooth tips, rims) as its top and foot discs with their
  parallax. On the goto_ring hover photo (camera 24 cm up, 61 % of the black ring's rim seen) the fit's rms is
  0.15 mm and its centre is 0.6 mm from the survey's; on the survey photos that see a part from near, a part's
  centre repeats within ~1 mm. Its diameters read 2-3 mm small (a lit rim looks like table): the kit comes from
  the detector's. A carrier's centre hole (21.8 mm, the table seen through) is fitted too, as the two circles' common
  part: on the red carrier, 13 photos, it lands 0.2 mm from the rim's centre; a sun on the carrier hides it. The
  ~0.9 mm a part's centre moves from photo to photo is the same for both fits: it comes from the photos' poses and
  the calibration, not from the fitting. Planets on a carrier of their colour, and pegs, are not refined yet.
- On the robot (2026-12-12, `scripts/closeup_try.py`): overview from TCP 0.30 m, close look at the red carrier from
  TCP 0.16 m (rim and hole centres 0.2 mm apart, both fits under 0.2 mm rms, 1.6 mm from the overview's), turn from
  its 4 pegs, then the fingertip 2 cm above a peg: centred by eye, ~1 mm one way and 2-3 mm the other, read off
  phone photos with a ruler (±1-2 mm). Enough to grasp; to put a planet on a peg (0.5 mm play) the last
  millimetres need a measurement nearer the peg or a compliant, searching insertion.

- `locate_world.py` prints every part: type, colour, kit, `x`, `y` (its axis) and `z_top` (its top) in metres in the
  base frame, its diameter, in how many photos it was seen and how far apart those were; then each carrier's centre,
  turn and pegs, which hold a planet, whether the sun and the ring are on. It needs the photos' `.json` (tool pose):
  `capture_images.py` and `survey_images.py` write them.
- The synthetic orthophotos are made the way real ones are: the parts laid out on the measured table, photographed
  by a camera placed as the arm places cam2 (its calibration, the real gripper's mask), with their parallax (the
  further from the camera's foot, the more of a part's wall shows), exposure, blur and noise, then rectified by the
  same code. A box is the part as it shows, wall included.
- The colours: `forgis_team.kit.COLOUR_KIT`, measured on the bench (`locate_world.py --measure` and the carriers'
  peg spacing): black 140, red 130, green 130, yellow 150. A ring's or carrier's kit comes from its size
  (10 mm from kit to kit), a gear's from its colour, or from the rings and carriers of its colour on the bench.

## Layout

```
src/forgis_team/config.py   reads .env, paths relative to the repository, opens the Cell
src/forgis_team/calibration.py  intrinsics, hand-eye, fingertip calibration, pixel_to_base & tcp_for_tip
src/forgis_team/selfcal.py  multi-session bench self-calibration for cam2
src/forgis_team/kit.py      the gear kits' measures and colour-to-kit mapping (from the CAD)
src/forgis_team/parts.py    the parts detector's boxes -> parts in mm, kit size, carriers and what sits on them
src/forgis_team/ortho.py    a cam2 photo rectified onto the table: the orthophoto, 1 px per mm, base frame
src/forgis_team/world.py    orthophotos' boxes -> parts in the base frame: axis, top, colour, kit; photos merged
src/forgis_team/closeup.py  close-up rim & carrier-hole refinement
src/forgis_team/scene.py    3D bench inventory & CAD overlay / Rerun scene export
scripts/try_pipeline.py     main entry point for interactive, --auto, and --demo full assembly runs
scripts/assembly/           modular assembly logic: auto.py, gears.py, ring.py, sun_base.py, sun_policy.py, vision.py, hmi_link.py
scripts/gear_grasp/         inside-out gear pick-and-place and force-guarded cell helpers
scripts/rl_sun_insert.py    RSL-RL PPO sun-gear insertion controller on the real cell
scripts/rl_ring_insert.py   RSL-RL PPO ring-gear insertion controller on the real cell
scripts/                    hello_cell, check_cell, fetch_examples; get_datasets, pack_datasets; synth_topdown,
                            synth_ortho, train_yolo, locate_parts, locate_world, eval_world, closeup, closeup_try,
                            selfcal_hand_eye, capture_images, survey_images, prelabel, gripper_mask, measure_table
deploy/                     Forge gear-mesh RL policy + 100 Hz mass-damper admittance deployment (see deploy/README.md)
ui/                         Operator Web HMI server, frontend, and robot signal bridge (see ui/README.md)
calibration/                shared camera, hand-eye, fingertip, table, and observation-pose calibrations
datasets/                   datasets: READMEs, yaml, manifest.json in git; images/labels in a release
models/                     the trained weights the team uses (gears_ortho_v5.pt, v4, v3, v2), in git
rl_models/                  downloaded RL policy checkpoints (ignored by git)
runs/                       training runs and weights (ignored by git)
tests/                      offline unit checks of setup, vision, and RL controllers
examples/cell_api/          official examples, downloaded (ignored by git)
data/                       images, episodes, outputs (ignored by git)
secrets/                    team_key.json and the like (ignored by git)
```

## Team rules

- No secrets in git: tokens and keys only in `.env` and `secrets/`.
- One branch per task, then a pull request into `main`.
- Paths always relative to the repository (`forgis_team.ROOT`, `forgis_team.DATA`), never `C:\Users\...`.

## References

- [cell_api guide](https://cell-api.readthedocs.io/en/latest/)
- [cell-api](https://github.com/corentinplumet/cell-api), the Python client
- [API walkthrough](https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI)
- [Jetson Orin Nano repository](https://github.com/ForgisX/Hackathon-NvidiaxForgis-December): the cells'
  configuration, read only
