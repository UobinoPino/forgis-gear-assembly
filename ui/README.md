# HMI for the UR12e planetary gear cell

A web page to run the gear assembly: the operator picks the assembly plate in the camera image and presses
Start, Pause or Stop; the robot task reports its progress, force and torque back to the page.

| File | What it is |
|---|---|
| `server.py` | the local server: serves the page, camera frames, and passes commands and signals on |
| `index.html` | the page: tab **Operation** (camera, digital twin, steps, force chart, runs) and tab **How it works** |
| `hmi_task.py` | for the robot task: wait for Start, pause and continue, exit on Stop, send signals |
| `test.py` | `python test.py`: a simulated assembly. It waits for Start on the page http://127.0.0.1:8000/, then assembles 4 planets, the sun and the ring gear, sending every signal, and follows Pause and Stop. The simulated task never moves the robot; with `server.py` running, Pause and Stop still send a stop to the real arm, as always |
| `checks.py` | `python checks.py`: automatic checks of the server and `hmi_task.py` with a fake robot (port 8002), about 20 s |
| `image.png` | the original mock-up |

## How to run it

1. The cell's address and token must be in `src/forgis_team/config.json` of this repository
   (`CELL_ADDR`, `TOKEN`; git ignores that file). Python needs `cell_api`, `opencv-python` and `numpy`.
2. In this folder:
   ```
   python server.py
   ```
3. Open **http://127.0.0.1:8000/** in a browser.
4. Start your robot task (it uses `hmi_task.py`, see below).

Without the cell, the page shows the newest saved frame from the repository's `frames/` and says so in the
camera panel's title. The camera is set by `CAMERA = "cam2"` and the port by `PORT = 8000` at the top of
`server.py`. The server only listens on this computer (`127.0.0.1`); for a robot task on another computer,
change it to `0.0.0.0` on the last line of `server.py`.

## Using the page

1. The camera panel shows the live image. **Click the assembly plate**: the frame freezes and an orange marker
   shows the selected point. Click again to move it; **New frame** clears it and goes live again.
2. **Start** sends `start` with the selected point (without a selected point it asks you to click the plate first).
   Pause becomes available once the system has started.
3. **Pause** stops the arm at once; the task stays in its pipeline and waits. **Start** after a pause continues
   the task (the interrupted move is made again to the same target).
4. **Stop** stops the arm at once and the task exits. The steps are cleared, the selected point is removed,
   the camera goes live again and Start is ready for the next run.

The steps, digital twin, force chart and Today's run change only when the robot task sends signals.

## Sent from the UI

The page sends commands to the server (`POST /command`); the server passes them on to every subscriber of
`GET /events`, the robot task included.

| Command | Sent when | Values |
|---|---|---|
| `start` | Start pressed (no pause) | `plate`: `{"u", "v"}` the selected point in pixels of the full-size frame; `frame_size`: `[width, height]`; `tcp_pose`: the robot's tool pose `[x, y, z, qx, qy, qz, qw]` (metres, unit quaternion, robot base frame) when that frame was taken, or `null` if the frame is from before a restart of the server; `camera`; `source` (the camera, or the saved frame used); `time` |
| `pause` | Pause pressed | `time`. The server also stops the arm (`cell.stop()`) |
| `resume` | Start pressed after Pause | `time` |
| `stop` | Stop pressed | `time`. The server also stops the arm (`cell.stop()`) |

Example `start`:
```json
{"command": "start", "time": 1797123815.6, "camera": "cam2", "source": "cam2",
 "frame_size": [2048, 1536], "plate": {"u": 1012.4, "v": 700.2},
 "tcp_pose": [0.144, 0.541, 0.037, 0.998, 0.059, 0.0, 0.0002]}
```

The last command is also at **http://127.0.0.1:8000/latest**.

## Sent to the UI

The robot task sends signals as JSON to `POST http://127.0.0.1:8000/signal`. Anything else is refused with
`400 {"error": "unknown signal"}`.

| Signal | Message | What the page does |
|---|---|---|
| planet | `{"signal": "planet", "state": "placing"}` | the next planet turns orange |
| | `{"signal": "planet", "state": "placed"}` | one more planet placed (up to 4/4), green |
| sun | `{"signal": "sun", "state": "placing"}` or `"placed"` | the sun turns orange or green |
| ring | `{"signal": "ring", "state": "placing"}` or `"placed"` | the ring gear turns orange or green; `placed` ends the run and fills in the test certificate |
| force / torque | `{"signal": "wrench", "fz": -6.5, "tz": 0.12}` | the chart: Fz in N, Tz in Nm, last 30 s |
| attempt | `{"signal": "start_picking"}` | Today's run: picking attempts + 1 |
| success | `{"signal": "successful"}` | Today's run: planets + sun succeeded + 1 |

- planet, sun and ring may carry `"note": "text"`, shown under the step.
- planet, sun and ring count only after Start was pressed; wrench, start_picking and successful always count.
- The counts and the run live in the page: reloading the page resets them.

## In the robot task

With `hmi_task.py` (no extra packages):

```python
from hmi_task import Hmi, Stopped

hmi = Hmi()                                    # http://127.0.0.1:8000 by default
while True:
    start = hmi.wait_for_start()               # blocks until Start
    u, v = start["plate"]["u"], start["plate"]["v"]
    try:
        for i in range(4):
            hmi.start_picking()
            hmi.signal("planet", "placing")
            hmi.move(cell.move_l, pick_pose, speed=0.1)    # every robot motion through hmi.move
            hmi.checkpoint()                               # waits if paused, exits if stopped
            cell.gripper_close()
            hmi.move(cell.move_l, place_pose, speed=0.1)
            hmi.signal("planet", "placed")
            hmi.successful()
        ...
        hmi.signal("ring", "placed")
    except Stopped:
        print("Stop pressed: task exited")
```

| Call | Does |
|---|---|
| `hmi.wait_for_start()` | waits for Start; returns the `start` message |
| `hmi.move(motion, *args, **kwargs)` | makes the move; after Pause it waits, and after Start makes the same move again; after Stop raises `Stopped` |
| `hmi.checkpoint()` | returns while running, waits while paused, raises `Stopped` after Stop |
| `hmi.signal(part, state, note="")` | `part` `"planet"`, `"sun"` or `"ring"`; `state` `"placing"` or `"placed"` |
| `hmi.start_picking()`, `hmi.successful()` | the attempt and success counts |
| `hmi.wrench(fz, tz)` | a force and torque reading for the chart |

Pause and Stop stop the arm, not a gripper action already running: call `hmi.checkpoint()` before gripper calls.
A robot error that is not from Pause or Stop (a protective stop, for instance) is raised as it is.

Without `hmi_task.py`, any program can do the same over HTTP:

```python
import json, requests

requests.post("http://127.0.0.1:8000/signal", json={"signal": "planet", "state": "placed"})

for line in requests.get("http://127.0.0.1:8000/events", stream=True).iter_lines(chunk_size=1):  # each message at once
    if line.startswith(b"data: "):
        msg = json.loads(line[6:])
        if msg.get("command") == "start":            # signals pass through here too: they have no "command"
            print(msg["plate"]["u"], msg["plate"]["v"], msg["tcp_pose"])
```

## Server endpoints

| Endpoint | |
|---|---|
| `GET /` | the page |
| `GET /frame` | a new camera frame (JPEG); headers `X-Frame-Id`, `X-Frame-Source` |
| `POST /command` | `start`, `pause`, `resume`, `stop` (from the page) |
| `POST /signal` | the signals above (from the robot task) |
| `GET /events` | every command and signal as a Server-Sent Events stream, one JSON message per `data:` line |
| `GET /latest` | the last command |

The server never moves the robot: it reads images and the robot's state, and stops the arm on Pause and Stop.
