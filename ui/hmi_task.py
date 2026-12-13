"""The robot task's side of the HMI: wait for Start, pause and go on, exit on Stop, send signals to the page.

    from hmi_task import Hmi, Stopped

    hmi = Hmi()                                   # the server (server.py) must be running
    while True:
        start = hmi.wait_for_start()              # blocks until Start is pressed
        u, v = start["plate"]["u"], start["plate"]["v"]
        try:
            for i in range(4):
                hmi.start_picking()                   # counts an attempt on the page
                hmi.signal("planet", "placing")
                hmi.move(cell.move_l, pick_pose, speed=0.1)   # every robot motion through hmi.move
                hmi.move(cell.move_l, place_pose, speed=0.1)
                hmi.signal("planet", "placed")
                hmi.successful()                      # counts a successful attempt
            ...
            hmi.signal("ring", "placed")          # ends the run on the page
        except Stopped:
            print("Stop pressed: task exited")

Pause:  the server stops the arm (cell.stop()), so the move running ends with a CellError. hmi.move catches it,
        waits until Start is pressed again, then makes the same move again (to the same target) and goes on.
Stop:   the server stops the arm, and hmi.move (or hmi.checkpoint) raises Stopped: the task leaves its pipeline.

Between moves, call hmi.checkpoint() at places where the task may wait (before a grip, for instance):
it returns at once while running, waits while paused, raises Stopped after Stop.
"""

import json
import threading
import time
import urllib.request

from cell_api import CellError


class Stopped(BaseException):
    """Stop was pressed: leave the task. A BaseException (as KeyboardInterrupt), so that code catching every
    Exception on its way (a robot policy's own error handling) does not turn it into an ordinary error."""


class Hmi:
    def __init__(self, url="http://127.0.0.1:8000"):
        self.url = url
        self.state = "idle"  # idle, running, paused, stopped
        self.start_message = None
        self.changed = threading.Condition()
        self.paused_at = None  # (time.monotonic) when the pause running began
        self.paused_total = 0.0  # s spent paused since this Hmi was made
        self.on_resume = []  # called with the pause's length, s, when Start continues after Pause
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        while True:
            try:
                with urllib.request.urlopen(self.url + "/events", timeout=60) as stream:
                    for line in stream:
                        if line.startswith(b"data: "):
                            self._on(json.loads(line[6:]))
            except OSError as e:
                print("HMI not reachable, retrying:", e)
                time.sleep(2)

    def _on(self, message):
        state = {"start": "running", "resume": "running", "pause": "paused", "stop": "stopped"}.get(message.get("command"))
        if state is None:
            return
        paused_for = None
        with self.changed:
            if message["command"] == "start":
                self.start_message = message
            if state == "paused" and self.paused_at is None:
                self.paused_at = time.monotonic()
            elif state != "paused" and self.paused_at is not None:
                paused_for = time.monotonic() - self.paused_at
                self.paused_total += paused_for
                self.paused_at = None
            self.state = state
            self.changed.notify_all()
        print("HMI:", message["command"])
        if paused_for is not None and state == "running":
            for call in self.on_resume:
                call(paused_for)

    def wait_for_start(self):
        """Blocks until Start is pressed; the start message (plate position, frame size, tcp_pose)."""
        with self.changed:
            self.start_message = None
            self.changed.wait_for(lambda: self.start_message is not None)
            return self.start_message

    def checkpoint(self):
        """Returns while running; waits while paused; raises Stopped after Stop."""
        with self.changed:
            self.changed.wait_for(lambda: self.state != "paused")
            if self.state == "stopped":
                raise Stopped()

    def interrupted(self, timeout=0.0):
        """True if Pause or Stop was pressed (waiting up to timeout s for it): why a move just ended."""
        with self.changed:
            return self.changed.wait_for(lambda: self.state in ("paused", "stopped"), timeout=timeout)

    def move(self, motion, *args, **kwargs):
        """motion(*args, **kwargs), e.g. hmi.move(cell.move_l, pose, speed=0.1); made again after a pause."""
        while True:
            self.checkpoint()
            try:
                return motion(*args, **kwargs)
            except CellError:
                # stopped by Pause or Stop? The command reaches us before the arm stops; give it a moment anyway
                if not self.interrupted(timeout=1.0):
                    raise  # a real error, not the HMI
                # loop: checkpoint() waits for Start (then the move is made again) or raises Stopped

    def signal(self, part, state, note=""):
        """Tells the page: part "planet", "sun" or "ring"; state "placing" or "placed"."""
        self._post({"signal": part, "state": state, "note": note})

    def start_picking(self):
        """Counts one picking attempt on the page (Today's run)."""
        self._post({"signal": "start_picking"})

    def successful(self):
        """Counts one successful attempt on the page (planets + sun succeeded)."""
        self._post({"signal": "successful"})

    def wrench(self, fz, tz):
        """Sends a force (N) and torque (Nm) reading to the page's chart."""
        self._post({"signal": "wrench", "fz": fz, "tz": tz})

    def kit(self, colour, size=None, note=""):
        """Tells the page a new kit begins (its steps start again from nothing): colour, size (130, 140, ...)."""
        self._post({"signal": "kit", "colour": colour, "kit": size, "note": note})

    def end(self, note=""):
        """Tells the page the task's run is over (and why), whatever is placed."""
        self._post({"signal": "end", "note": note})

    def _post(self, message):
        request = urllib.request.Request(self.url + "/signal", json.dumps(message).encode(), method="POST")
        try:
            urllib.request.urlopen(request, timeout=2).read()
        except OSError as e:
            print("signal not sent:", e)
