"""Local server for the HMI page: python server.py, then open http://127.0.0.1:8000/

GET  /frame    a new camera frame (JPEG), undistorted with the camera's fisheye calibration (calibration/<camera>/,
               as Calibration.undistort_image; /frame?raw=1 for the image as it is). Headers: X-Frame-Id,
               X-Frame-Source, X-Frame-Undistorted (1 or 0).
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
                 {"signal": "kit", "colour": "green", "kit": 140}     a new kit begins: its steps start from nothing
                 {"signal": "end"}                                     the task's run is over, whatever is placed
               a part, kit or end signal may carry "note": "text to show under the step".
GET  /events   the published commands and signals, as a Server-Sent Events stream (one JSON message per event).
GET  /latest   the last published command, as JSON.

A start message carries the selected plate's position in image coordinates (pixels of the camera's own full-size
frame, distorted as the camera sees it: the click in the undistorted view is converted back; plate_undistorted
is the click itself), the frame's size, the camera and the robot's tcp_pose when the frame was taken.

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

try:  # the camera's lens (calibration/<camera>/), for the undistorted view
    from forgis_team.calibration import Calibration

    lens = Calibration.load(CAMERA)
except Exception as e:
    print("no lens calibration, the camera's image is shown as it is:", type(e).__name__, e)
    lens = None
maps = {}  # (w, h) -> (K at that size, map1, map2): the warp, made once per image size


def lens_at(w, h):
    """The lens's K at this image size (the cameras also give half-size images of the same view), and its warp."""
    if (w, h) not in maps:
        scale = w / lens.width
        K = lens.K.copy()
        K[:2] = (K[:2] + [[0, 0, 0.5]] * 2) * scale - [[0, 0, 0.5]] * 2  # as Calibration.undistort_image
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, lens.D, np.eye(3), K, (w, h), cv2.CV_16SC2)
        maps[(w, h)] = (K, m1, m2)
    return maps[(w, h)]


def undistort(image):
    """The image without the lens's distortion, same size and K (as Calibration.undistort_image, faster)."""
    _, m1, m2 = lens_at(image.shape[1], image.shape[0])
    return cv2.remap(image, m1, m2, cv2.INTER_LINEAR)


def to_camera_pixels(u, v, w, h):
    """A pixel of the undistorted image as the same point's pixel in the camera's own image."""
    K, _, _ = lens_at(w, h)
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    p = cv2.fisheye.distortPoints(np.array([[[x, y]]], np.float64), K, lens.D)[0, 0]
    return float(p[0]), float(p[1])


frames = {}  # frame id -> {"size": [w, h], "tcp_pose": ..., "source": ..., "undistorted": bool}; the last 500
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
    if kind == "kit" and isinstance(body.get("colour"), str) and body["colour"]:
        size = body.get("kit")
        if size is not None and not isinstance(size, int):
            return None
        return {"signal": "kit", "colour": body["colour"], "kit": size, "note": str(body.get("note", "")),
                "time": time.time()}
    if kind == "end":
        return {"signal": "end", "note": str(body.get("note", "")), "time": time.time()}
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
            flat = lens is not None and "raw=1" not in self.path  # /frame?raw=1: the camera's image as it is
            if flat:
                jpeg = cv2.imencode(".jpg", undistort(image), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            with lock:
                fid = next_id
                next_id += 1
                frames[fid] = {"size": [image.shape[1], image.shape[0]], "tcp_pose": pose, "source": source,
                               "undistorted": flat}
                frames.pop(fid - 500, None)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Id", str(fid))
            self.send_header("X-Frame-Source", source + (" (undistorted)" if flat else ""))
            self.send_header("X-Frame-Undistorted", "1" if flat else "0")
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
            u, v = plate["u"], plate["v"]
            if frame.get("undistorted"):  # clicked in the undistorted view: the camera's own pixel, as before
                message["plate_undistorted"] = {"u": round(u, 1), "v": round(v, 1)}
                u, v = to_camera_pixels(u, v, *frame["size"])
            message.update(camera=CAMERA, source=frame["source"], frame_size=frame["size"],
                           tcp_pose=frame["tcp_pose"], plate={"u": round(u, 1), "v": round(v, 1)})
        publish(message)  # first, so the task knows why its move is about to end
        if command in ("pause", "stop"):
            message["robot"] = stop_robot()
        self.send_json(message)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"HMI on http://127.0.0.1:{PORT}/  (camera {CAMERA}, cell {'connected' if cell else 'not configured'})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
