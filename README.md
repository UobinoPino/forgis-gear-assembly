# Forgis x NVIDIA: planetary gear assembly

Challenge 1 of the Forgis x NVIDIA Physical AI Hackathon: a UR12e with a Robotiq 2F-140 assembles a carrier, four
planets, a sun and a ring. For now this repository holds the setup only: the Python environment, the connection to the
cell through `cell_api`, and checks.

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

## Layout

```
src/forgis_team/config.py   reads .env, paths relative to the repository, opens the Cell
scripts/                    hello_cell, check_cell, fetch_examples
tests/                      offline checks of the setup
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
