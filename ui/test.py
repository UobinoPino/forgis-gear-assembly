"""Simulated assembly, run from the page: python test.py (in this folder).

Waits until Start is pressed on the page http://127.0.0.1:8000/, then a simulated task assembles 4 planets, the sun
and the ring gear and sends every signal (steps, force and torque, attempts, successes). Pause: the simulated arm
stops and the task waits; Start continues it (the interrupted move is made again); Stop ends the task, and the next
Start begins a new assembly. Ctrl+C to end.

The simulated task never moves the robot. If server.py is running, the page is that one, and its Pause and Stop
also send a stop to the real arm, as always. If it is not running, test.py starts the page itself with a simulated
robot: then nothing reaches the cell except camera images (read only).

The automatic checks of the server and hmi_task.py are in checks.py.
"""

import json
import math
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import server
from cell_api import CellError
from hmi_task import Hmi, Stopped

PAGE = "http://127.0.0.1:8000"
REAL_CELL = server.cell  # the real cell, for camera images only


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would share the port with a test left running, silently


def serve(port):
    """A private copy of the HMI server on this port, in the background; stops with a clear error if the port is taken."""
    try:
        httpd = Server(("127.0.0.1", port), server.Handler)
    except OSError:
        raise SystemExit(f"port {port} is in use: is another test.py still running? Close it and try again.")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


def request(url, body=None, raw=None):
    """(status, headers, body bytes) of a GET, or of a POST of body (as JSON) or raw bytes."""
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, method="POST" if data else "GET"), timeout=10) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


class SimCell:
    """The simulated robot: the real camera (read only) if the cell answers, and a stop() that only
    stops the simulated moves. If the camera can't be read, the server shows the newest saved frame."""

    def __init__(self, real):
        self.real = real
        self.stopped = threading.Event()

    def image(self, camera):
        if self.real is None:
            raise OSError("no cell")
        return self.real.image(camera)

    def state(self):
        return self.real.state() if self.real is not None else {"tcp_pose": None}

    def stop(self):
        self.stopped.set()
        return "simulated arm stopped"


def part2():
    print(f"=== simulated assembly, run from the page {PAGE}/ ===")
    try:
        request(PAGE + "/latest")
        print("server.py is running: using its page.")
    except OSError:
        server.cell = SimCell(REAL_CELL)
        serve(8000)
        print("server.py is not running: test.py serves the page, with a simulated robot.")
    hmi = Hmi(PAGE)
    print(f"Open {PAGE}/ , click the plate and press Start. Waiting for Start ... (Ctrl+C to end)")

    def move(name, seconds, fz):
        """A simulated move: force and torque sent at 10 Hz; ends with a CellError when Pause or Stop is pressed."""
        print(f"  {name} ...")
        for i in range(int(seconds * 10)):
            if hmi.state in ("paused", "stopped"):
                print(f"  {name}: interrupted")
                raise CellError("stopped")
            hmi.wrench(fz + 0.6 * math.sin(i / 2), 0.05 * math.cos(i / 3))
            time.sleep(0.1)
        print(f"  {name}: done")

    def part(kind, label, succeed=True):
        hmi.start_picking()
        hmi.move(move, f"pick {label}", 2.0, -1.0)
        hmi.signal(kind, "placing", f"inserting {label}")
        hmi.move(move, f"insert {label}", 3.0, -7.0)
        hmi.signal(kind, "placed", f"{label} seated")
        if succeed:
            hmi.successful()

    while True:
        start = hmi.wait_for_start()
        print(f"Start: plate at ({start['plate']['u']}, {start['plate']['v']}) px")
        try:
            for i in range(4):
                part("planet", f"planet {i + 1}")
            part("sun", "sun")
            hmi.start_picking()
            hmi.move(move, "pick ring gear", 2.0, -1.0)
            hmi.signal("ring", "placing", "lowering the ring gear")
            hmi.move(move, "place ring gear", 3.0, -5.0)
            hmi.signal("ring", "placed")               # ends the run on the page
            print("assembly finished; waiting for the next Start")
        except Stopped:
            print("Stop: task exited; waiting for the next Start")



if __name__ == "__main__":
    try:
        part2()
    except KeyboardInterrupt:
        print("ended")
