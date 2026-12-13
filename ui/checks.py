"""Automatic checks of the HMI: python checks.py (in this folder), about 20 s.

A private copy of the server on port 8002 with a fake robot, so the real arm is never stopped or moved and the cell
is not needed. Checks every endpoint, command and signal (good and bad ones), and hmi_task.py: wait for Start,
pause and continue, stop, a real robot error. Prints PASS or FAIL for each check.
"""

import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import server
from cell_api import CellError
from hmi_task import Hmi, Stopped

TEST = "http://127.0.0.1:8002"
POSE = [0.1, 0.5, 0.04, 1.0, 0.0, 0.0, 0.0]
failed = []


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would share the port with a test left running, silently


def serve(port):
    """A private copy of the HMI server on this port, in the background; stops with a clear error if the port is taken."""
    try:
        httpd = Server(("127.0.0.1", port), server.Handler)
    except OSError:
        raise SystemExit(f"port {port} is in use: is another test.py still running? Close it and try again.")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"   ({detail})"))
    if not ok:
        failed.append(name)


def request(url, body=None, raw=None):
    """(status, headers, body bytes) of a GET, or of a POST of body (as JSON) or raw bytes."""
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, method="POST" if data else "GET"), timeout=10) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def post(path, body, base=TEST):
    status, _, data = request(base + path, body)
    return status, json.loads(data)

class FakeCell:
    """Stands in for the cell: a grey camera frame, a fixed pose, and stop() remembered."""

    def __init__(self):
        self.stops = 0
        self.stopped = threading.Event()
        self.broken = False  # True: the camera and stop() fail

    def image(self, camera):
        if self.broken:
            raise OSError("camera down")
        return cv2.imencode(".jpg", np.full((1536, 2048, 3), 90, np.uint8))[1].tobytes()

    def state(self):
        return {"tcp_pose": POSE}

    def stop(self):
        if self.broken:
            raise OSError("cell not answering")
        self.stops += 1
        self.stopped.set()
        return "stopped"


class Listener:
    """Collects every message of /events."""

    def __init__(self, base):
        self.messages = []
        threading.Thread(target=self._run, args=(base,), daemon=True).start()
        time.sleep(0.5)

    def _run(self, base):
        with urllib.request.urlopen(base + "/events", timeout=60) as stream:
            for line in stream:
                if line.startswith(b"data: "):
                    self.messages.append(json.loads(line[6:]))

    def last(self, wait=1.0):
        time.sleep(wait)
        return self.messages[-1] if self.messages else None


def part1():  # the checks
    print("=== automatic checks (private server on port 8002, fake robot) ===")
    fake = FakeCell()
    server.cell = fake
    serve(8002)
    events = Listener(TEST)

    # the page and the camera
    status, _, page = request(TEST + "/")
    check("GET / serves the page", status == 200 and b"UR12e Cell" in page, status)
    status, headers, jpeg = request(TEST + "/frame")
    frame_id = int(headers.get("X-Frame-Id", -1))
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if status == 200 else None
    check("GET /frame gives a camera frame", status == 200 and image is not None and image.shape[:2] == (1536, 2048), status)
    check("  with its id and source", frame_id >= 0 and headers.get("X-Frame-Source", "").startswith(server.CAMERA), dict(headers))
    flat = server.lens is not None
    check("  undistorted with the lens calibration", headers.get("X-Frame-Undistorted") == ("1" if flat else "0"), dict(headers))
    status, headers, _ = request(TEST + "/frame?raw=1")
    check("GET /frame?raw=1 gives the camera's image as it is", status == 200 and headers.get("X-Frame-Undistorted") == "0", dict(headers))
    status, headers, _ = request(TEST + "/frame")
    frame_id = int(headers.get("X-Frame-Id", -1))  # an undistorted one again, for start below
    if flat:  # a point of the camera's image -> undistorted (the team's Calibration) -> back: the same point
        for w, h, u, v in ((2048, 1536, 300.0, 250.0), (2048, 1536, 1024.0, 768.0), (1024, 768, 900.0, 600.0)):
            fu, fv = server.lens.undistort_points([[u, v]], width=w)[0]
            back = server.to_camera_pixels(fu, fv, w, h)
            check(f"  a click at ({fu:.0f}, {fv:.0f}) undistorted is ({u:.0f}, {v:.0f}) in the camera's image ({w} wide)",
                  abs(back[0] - u) < 0.5 and abs(back[1] - v) < 0.5, back)

    # start
    status, answer = post("/command", {"command": "start", "frame_id": frame_id})
    check("start without a plate is refused", status == 400, answer)
    status, answer = post("/command", {"command": "start", "frame_id": 99999, "plate": {"u": 1, "v": 2}, "frame_size": [2048, 1536]})
    check("start with a frame from before a server restart still starts (pose unknown)", status == 200
          and answer.get("tcp_pose") is None and answer.get("frame_size") == [2048, 1536], answer)
    status, start = post("/command", {"command": "start", "frame_id": frame_id, "plate": {"u": 1012.44, "v": 700.26}})
    check("start is published", status == 200 and events.last() == start, start)
    if flat:
        cu, cv = server.to_camera_pixels(1012.44, 700.26, 2048, 1536)
        check("  with the plate in the camera's pixels, and as clicked", start.get("plate") == {"u": round(cu, 1), "v": round(cv, 1)}
              and start.get("plate_undistorted") == {"u": 1012.4, "v": 700.3}, start)
    else:
        check("  with the plate in pixels", start.get("plate") == {"u": 1012.4, "v": 700.3}, start.get("plate"))
    check("  the frame size, camera and pose", start.get("frame_size") == [2048, 1536] and start.get("camera") == server.CAMERA
          and start.get("tcp_pose") == POSE, start)
    check("start does not stop the robot", fake.stops == 0, fake.stops)
    status, _, latest = request(TEST + "/latest")
    check("GET /latest gives the last command", json.loads(latest) == start, latest)

    # pause, resume, stop
    for command, stops in (("pause", 1), ("resume", 1), ("stop", 2)):
        status, answer = post("/command", {"command": command})
        check(f"{command} is published", status == 200 and events.last()["command"] == command, answer)
        check(f"  {command} {'stops' if command != 'resume' else 'does not stop'} the robot", fake.stops == stops, fake.stops)
    check("  pause/stop answer robot: stopped", answer.get("robot") == "stopped", answer)

    # bad commands
    check("an unknown command is refused", post("/command", {"command": "jump"})[0] == 400)
    check("a message that is not JSON is refused", request(TEST + "/command", raw=b"{nope")[0] == 400)
    check("an unknown address is refused", post("/nothing", {})[0] == 404)

    # signals to the page
    good = [{"signal": "planet", "state": "placing"}, {"signal": "planet", "state": "placed", "note": "planet 1 seated"},
            {"signal": "sun", "state": "placing"}, {"signal": "sun", "state": "placed"},
            {"signal": "ring", "state": "placing"}, {"signal": "ring", "state": "placed"},
            {"signal": "wrench", "fz": -6.5, "tz": 0.12}, {"signal": "start_picking"}, {"signal": "successful"},
            {"signal": "kit", "colour": "green", "kit": 140, "note": "next kit"}, {"signal": "kit", "colour": "yellow"},
            {"signal": "end", "note": "the time is over"}]
    for signal in good:
        status, answer = post("/signal", signal)
        got = events.last(0.3)
        same = got is not None and all(got.get(k) == v for k, v in signal.items())
        check(f"signal {json.dumps(signal)} is passed on", status == 200 and same, (status, got))
    before = len(events.messages)
    bad = [{"signal": "planet", "state": "flying"}, {"signal": "planet"}, {"signal": "wrench", "fz": 1},
           {"signal": "wrench", "fz": "x", "tz": 0}, {"signal": "gear"}, {},
           {"signal": "kit"}, {"signal": "kit", "colour": ""}, {"signal": "kit", "colour": "green", "kit": "big"}]
    for signal in bad:
        check(f"bad signal {json.dumps(signal)} is refused", post("/signal", signal)[0] == 400)
    check("  and none of them is passed on", len(events.messages) == before, events.messages[before:])
    check("/latest still gives the last command, not a signal", json.loads(request(TEST + "/latest")[2])["command"] == "stop")

    # the robot not answering, and no cell
    fake.broken = True
    status, answer = post("/command", {"command": "pause"})
    check("pause with the cell not answering says NOT stopped", answer.get("robot", "").startswith("NOT stopped"), answer)
    with tempfile.TemporaryDirectory() as folder:
        saved = Path(folder)
        (saved / "007.jpg").write_bytes(cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes())
        (saved / "007.json").write_text(json.dumps({"tcp_pose": POSE}))
        frames, server.FRAMES = server.FRAMES, saved
        status, headers, _ = request(TEST + "/frame")
        check("without the camera, /frame gives the newest saved frame", status == 200
              and headers.get("X-Frame-Source", "").startswith("saved frame 007.jpg"), (status, headers.get("X-Frame-Source")))
        server.FRAMES = frames
    fake.broken = False
    server.cell_down_until = 0.0
    server.cell = None
    check("pause with no cell configured says so", post("/command", {"command": "pause"})[1].get("robot") == "no cell configured")
    server.cell = fake

    # hmi_task.py: the robot task's side
    print("--- hmi_task.py (about 10 s) ---")
    hmi = Hmi(TEST)
    time.sleep(0.5)
    moves = []

    def move(name):  # a 1.5 s move that ends with a CellError when the arm is stopped
        fake.stopped.clear()
        moves.append(name + " begun")
        for _ in range(15):
            time.sleep(0.1)
            if fake.stopped.is_set():
                moves.append(name + " interrupted")
                raise CellError("stopped")
        moves.append(name + " done")

    def later(seconds, command, **extra):
        threading.Timer(seconds, post, ("/command", {"command": command, **extra})).start()

    later(0.5, "start", frame_id=frame_id, plate={"u": 10, "v": 20})
    later(1.5, "pause")
    later(3.0, "resume")
    later(5.3, "stop")
    got = hmi.wait_for_start()
    clicked = got.get("plate_undistorted", got["plate"])  # (the undistorted view's click; plate: the camera's pixel)
    check("hmi.wait_for_start() returns the start message", clicked == {"u": 10, "v": 20}, got)
    try:
        hmi.move(move, "A")
        hmi.move(move, "B")
        hmi.move(move, "C")
        exited = False
    except Stopped:
        exited = True
    check("pause interrupts the move and the task waits", moves[:2] == ["A begun", "A interrupted"], moves)
    check("start after pause makes the same move again", moves[2:4] == ["A begun", "A done"], moves)
    check("stop interrupts the move and raises Stopped", exited and moves[4:] == ["B begun", "B interrupted"], moves)

    later(0.3, "start", frame_id=frame_id, plate={"u": 1, "v": 1})
    hmi.wait_for_start()
    hmi.checkpoint()
    check("a new start after stop runs again; checkpoint() returns while running", True)
    try:
        hmi.move(lambda: (_ for _ in ()).throw(CellError("protective stop")))
        check("a real robot error is raised as it is", False, "nothing raised")
    except CellError:
        check("a real robot error is raised as it is", True)
    post("/command", {"command": "stop"})
    time.sleep(0.3)
    try:
        hmi.checkpoint()
        check("checkpoint() raises Stopped after stop", False, "returned")
    except Stopped:
        check("checkpoint() raises Stopped after stop", True)

    sent = [(hmi.signal, ("sun", "placed", "seated")), (hmi.start_picking, ()), (hmi.successful, ()), (hmi.wrench, (-3.0, 0.05))]
    for call, args in sent:
        call(*args)
        got = events.last(0.3)
        check(f"hmi.{call.__name__}{args} reaches the page", got is not None and got.get("signal") in ("sun", "start_picking", "successful", "wrench"), got)
    for call, args, kind in ((hmi.kit, ("green", 140), "kit"), (hmi.end, ("done",), "end")):
        call(*args)
        got = events.last(0.3)
        check(f"hmi.{call.__name__}{args} reaches the page", got is not None and got.get("signal") == kind, got)

    # the automatic run's cell (scripts/assembly/hmi_link.py's HmiCell): try_pipeline.py --demo
    print("--- try_pipeline.py --demo's cell (about 8 s) ---")
    import sys

    sys.path[:0] = [str(server.REPO / "scripts"), str(server.REPO / "src")]
    from assembly.hmi_link import HmiCell

    class MovingCell:  # a 1.5 s move_l that ends with a CellError when the arm is stopped (by the server or itself)
        def __init__(self):
            self.log = []

        def move_l(self, pose, speed=0.0):
            fake.stopped.clear()
            self.log.append(f"{pose} begun")
            for _ in range(15):
                time.sleep(0.1)
                if fake.stopped.is_set():
                    self.log.append(f"{pose} interrupted")
                    raise CellError("aborted: the arm stopped")
            self.log.append(f"{pose} done")

        def gripper_move(self, width, force):
            self.log.append(f"gripper {width}")

        def stop(self):
            return fake.stop()

        def state(self):
            return {"mode": "ready"}

    moving = MovingCell()
    cell = HmiCell(moving, hmi)
    resumed = []
    hmi.on_resume.append(resumed.append)
    later(0.3, "start", frame_id=frame_id, plate={"u": 1, "v": 1})
    hmi.wait_for_start()
    check("the HmiCell passes other calls through", cell.state() == {"mode": "ready"})
    later(0.5, "pause")
    later(1.5, "resume")
    cell.move_l("A")
    check("pause cuts a move short; after Start it is made again", moving.log == ["A begun", "A interrupted", "A begun", "A done"], moving.log)
    check("  and the pause's length is passed on (the run's time limit)", len(resumed) == 1 and 0.7 < resumed[0] < 1.5, resumed)
    moving.log.clear()
    threading.Timer(0.4, cell.stop).start()  # the run's own stop (a force descent found its contact)
    try:
        cell.move_l("B")
        check("the run's own stop is raised to it, not made again", False, moving.log)
    except CellError:
        check("the run's own stop is raised to it, not made again", moving.log == ["B begun", "B interrupted"], moving.log)
    post("/command", {"command": "pause"})
    time.sleep(0.3)
    later(0.8, "resume")
    began = time.monotonic()
    cell.gripper_move(0.01, 15.0)
    check("no gripper action begins while paused", time.monotonic() - began > 0.6, time.monotonic() - began)
    later(0.5, "stop")
    try:
        cell.move_l("C")
        check("stop cuts the move short and raises Stopped", False, moving.log)
    except Stopped:
        check("stop cuts the move short and raises Stopped", moving.log[-2:] == ["C begun", "C interrupted"], moving.log)
    try:
        try:
            cell.move_l("D")
        except Exception:  # noqa: BLE001 (a robot policy's catch-all must not swallow Stop)
            check("Stopped passes through code that catches every Exception", False, "caught as an Exception")
    except Stopped:
        check("Stopped passes through code that catches every Exception", True)



if __name__ == "__main__":
    part1()
    print(f"\n{len(failed)} check(s) failed: {failed}" if failed else "\nall checks passed")
