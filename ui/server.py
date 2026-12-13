"""Local server for the HMI page: python server.py, then open http://127.0.0.1:8000/

GET  /frame    a new camera frame (JPEG). Headers: X-Frame-Id, X-Frame-Source.
POST /command  {"command": "start" | "pause" | "resume" | "stop", "frame_id": ..., "plate": {"u": .., "v": ..}}
               publishes the command to every subscriber. "pause" and "stop" also stop the arm at once (cell.stop()):
               the task (see hmi_task.py) waits after "pause" and goes on after "resume"; after "stop" it exits.
POST /signal   from the robot, passed on to the page (and every /events subscriber):
                 {"signal": "planet", "state": "placing" | "placed"}   each "placed" adds one planet (up to 4)
                 {"signal": "sun",    "state": "placing" | "placed"}
                 {"signal": "ring",   "state": "placing" | "placed"}   "placed" ends the run
                 {"signal": "wrench", "fz": 6.8, "tz": 0.12}            force z in N, torque z in Nm
                 {"signal": "start_picking"}                           one more picking attempt (Today's run)
                 {"signal": "successful"}                              one more successful attempt (Today's run)
               a part signal may carry "note": "text to show under the step".
GET  /events   the published commands and signals, as a Server-Sent Events stream (one JSON message per event).
GET  /latest   the last published command, as JSON.

A start message carries the selected plate's position in image coordinates (pixels of the full-size frame),
the frame's size, the camera and the robot's tcp_pose when the frame was taken.

The server never moves the robot: it reads images and state, and stops the arm on pause and stop. If the cell can't be reached,
/frame serves the newest saved frame in the repository's frames/ instead, and says so in X-Frame-Source.
The cell's address and token come from src/forgis_team/config.json (git ignores it).
"""

import json
import queue
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

CAMERA = "cam2"
PORT = 8000
HERE = Path(__file__).resolve().parent
REPO = HERE.parent  # the repository: ui/ is at its root
FRAMES = REPO / "frames"

try:
    from cell_api import Cell

    config = json.loads((REPO / "src" / "forgis_team" / "config.json").read_text(encoding="utf-8"))
    cell = Cell(config["CELL_ADDR"], config["TOKEN"], timeout_s=5.0)
except Exception as e:
    print("no cell:", type(e).__name__)
    cell = None

frames = {}  # frame id -> {"size": [w, h], "tcp_pose": ..., "source": ...}; the last 50 frames
next_id = 0
subscribers = []  # one queue per /events connection
latest = None
lock = threading.Lock()


cell_down_until = 0.0  # after a failure, the cell is tried again only 10 s later


def grab():
    """A JPEG from the camera with the robot's state, or the newest saved frame if the cell can't be reached."""
    global cell_down_until
    if cell is not None and time.time() > cell_down_until:
        try:
            jpeg = cell.image(CAMERA)
            pose = cell.state().get("tcp_pose")
            return jpeg, pose, CAMERA
        except Exception as e:
            print("no image from the cell:", type(e).__name__)
            cell_down_until = time.time() + 10
    saved = sorted(FRAMES.glob("[0-9][0-9][0-9].jpg"))
    if not saved:
        return None, None, None
    path = saved[-1]
    state = path.with_suffix(".json")
    pose = json.loads(state.read_text(encoding="utf-8")).get("tcp_pose") if state.exists() else None
    return path.read_bytes(), pose, f"saved frame {path.name}"


def publish(message):
    global latest
    with lock:
        if "command" in message:
            latest = message
        for q in subscribers:
            q.put(message)
    if message.get("signal") != "wrench":  # force readings come too often to print
        print("published:", json.dumps(message))


def stop_robot():
    """Stops the arm; a move running ends with a CellError. What the cell answered, or why it could not."""
    if cell is None:
        return "no cell configured"
    try:
        answer = cell.stop()
        print("robot stopped:", answer)
        return "stopped"
    except Exception as e:
        print("robot NOT stopped:", e)
        return f"NOT stopped: {e}"


def check_signal(body):
    """The signal as it is passed on, or None if it is not one of the signals above."""
    kind = body.get("signal")
    if kind == "wrench":
        try:
            return {"signal": "wrench", "fz": float(body["fz"]), "tz": float(body["tz"]), "time": time.time()}
        except (KeyError, TypeError, ValueError):
            return None
    if kind in ("start_picking", "successful"):
        return {"signal": kind, "time": time.time()}
    if kind in ("planet", "sun", "ring") and body.get("state") in ("placing", "placed"):
        return {"signal": kind, "state": body["state"], "note": str(body.get("note", "")), "time": time.time()}
    return None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global next_id
        if self.path.startswith("/frame"):
            jpeg, pose, source = grab()
            if jpeg is None:
                return self.send_json({"error": "no camera and no saved frame"}, 503)
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            with lock:
                fid = next_id
                next_id += 1
                frames[fid] = {"size": [image.shape[1], image.shape[0]], "tcp_pose": pose, "source": source}
                frames.pop(fid - 500, None)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Id", str(fid))
            self.send_header("X-Frame-Source", source)
            self.end_headers()
            self.wfile.write(jpeg)
        elif self.path == "/latest":
            self.send_json(latest)
        elif self.path == "/events":
            q = queue.Queue()
            with lock:
                subscribers.append(q)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    try:
                        self.wfile.write(f"data: {json.dumps(q.get(timeout=15))}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                with lock:
                    subscribers.remove(q)
        else:
            super().do_GET()

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            return self.send_json({"error": "not JSON"}, 400)
        if self.path == "/signal":
            message = check_signal(body)
            if message is None:
                return self.send_json({"error": "unknown signal"}, 400)
            publish(message)
            return self.send_json({"ok": True})
        if self.path != "/command":
            return self.send_json({"error": "not found"}, 404)
        command = body.get("command")
        if command not in ("start", "pause", "resume", "stop"):
            return self.send_json({"error": "unknown command"}, 400)
        message = {"command": command, "time": time.time()}
        if command == "start":
            plate = body.get("plate")
            if not plate:
                return self.send_json({"error": "select the plate in the image first"}, 400)
            # a frame from before a restart of the server is not known any more: its pose is then unknown (None)
            frame = frames.get(body.get("frame_id")) or {"source": "frame not known to the server", "tcp_pose": None,
                                                         "size": body.get("frame_size")}
            message.update(camera=CAMERA, source=frame["source"], frame_size=frame["size"],
                           tcp_pose=frame["tcp_pose"], plate={"u": round(plate["u"], 1), "v": round(plate["v"], 1)})
        publish(message)  # first, so the task knows why its move is about to end
        if command in ("pause", "stop"):
            message["robot"] = stop_robot()
        self.send_json(message)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"HMI on http://127.0.0.1:{PORT}/  (camera {CAMERA}, cell {'connected' if cell else 'not configured'})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
