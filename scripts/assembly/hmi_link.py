"""The HMI page (ui/) for an automatic run (try_pipeline.py --demo, or --auto --hmi): Start, Pause and Stop from the
page, and the run's progress back to it.

Start  the run begins when Start is pressed on the page (instead of "yes" at the keyboard). Pressing it says that
       someone is at the emergency stop, as the "yes" did.
Pause  the server stops the arm at once (cell.stop()). The run's cell is a HmiCell: a move cut short by the pause
       is made again to the same target once Start is pressed, so the step goes on where it was; no new move and
       no gripper action begins while paused. The pause does not count against --auto-time.
Stop   the server stops the arm; the run ends (hmi_task.Stopped) and the fingers stay as they are.

To the page (ui/server.py's POST /signal): a kit when the run begins work on it (the steps start from nothing),
"placing" when a step is chosen, "placed" when a part is known to be in place (from the step itself or the next
photo), start_picking and successful for each planet and sun, the wrist's force and torque four times a second,
and end with how the run ended.
"""

import sys
import threading
import time

from cell_api import CellError

from forgis_team import ROOT

if str(ROOT / "ui") not in sys.path:
    sys.path.insert(0, str(ROOT / "ui"))
from hmi_task import Hmi, Stopped  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8000"
MOTIONS = ("move_l", "move_j")  # made again after a pause
ACTIONS = ("gripper_move", "servo_start", "servo")  # never begun while paused


class HmiCell:
    """The cell, as the run sees it, with the HMI's Pause and Stop in every motion. Everything else passes through."""

    def __init__(self, cell, hmi: Hmi):
        self._cell, self._hmi = cell, hmi
        self._own_stop = 0.0  # (time.monotonic) when the run itself last called stop() (a contact found, Ctrl-C)

    def __getattr__(self, name):
        attr = getattr(self._cell, name)
        if name in MOTIONS:
            return lambda *a, **k: self._motion(attr, *a, **k)
        if name in ACTIONS:
            return lambda *a, **k: (self._hmi.checkpoint(), attr(*a, **k))[1]
        return attr

    def stop(self):
        self._own_stop = time.monotonic()
        return self._cell.stop()

    def _motion(self, motion, *args, **kwargs):
        while True:
            self._hmi.checkpoint()  # waits while paused, raises Stopped after Stop
            try:
                return motion(*args, **kwargs)
            except CellError:
                if time.monotonic() - self._own_stop < 1.0:
                    raise  # the run stopped it itself (a force descent found its contact): not the HMI
                # the server publishes Pause and Stop before it stops the arm: the reason is known, or comes at once
                if not self._hmi.interrupted(timeout=1.0):
                    raise  # a real robot error (a protective stop, ...)
                print("  [HMI] the move was cut short from the page (after Pause: made again on Start)")


class WrenchFeed:
    """The wrist's force Fz (N) and torque Tz (Nm) to the page's chart, on a connection of its own."""

    def __init__(self, connect, hmi: Hmi, period: float = 0.25):
        self.hmi, self.period, self.done = hmi, period, threading.Event()
        try:
            self.cell = connect()
        except Exception as e:  # noqa: BLE001 (the chart is not worth stopping the run for)
            print("  [HMI] no force chart:", e)
            return
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.done.wait(self.period):
            try:
                w = self.cell.state().get("wrench")
                if w and len(w) >= 6:
                    self.hmi.wrench(float(w[2]), float(w[5]))
            except Exception:  # noqa: BLE001
                time.sleep(1.0)

    def close(self):
        self.done.set()


class Progress:
    """What the page shows of the automatic run (assembly/auto.py's Auto calls it): one kit at a time."""

    def __init__(self, hmi: Hmi):
        self.hmi = hmi
        self.kit = None  # the colour the page shows now
        self.shown = {"planets": 0, "sun": False, "ring": False}  # what the page shows of it

    def show_kit(self, colour: str, k: dict, note: str = "") -> None:
        if colour == self.kit:
            return
        self.kit, self.shown = colour, {"planets": 0, "sun": False, "ring": False}
        self.hmi.kit(colour, k.get("kit"), note)

    def sync(self, colour: str, k: dict) -> None:
        """The page brought up to what the run knows of the kit it shows: each part newly in place, in order."""
        if colour != self.kit:
            return
        while self.shown["planets"] < k["planets"]:
            self.shown["planets"] += 1
            self.hmi.signal("planet", "placed", f"{self.shown['planets']}/4 on their pegs")
        for part in ("sun", "ring"):  # (the ring last: on the page it ends the kit)
            if k[part] and not self.shown[part]:
                self.shown[part] = True
                self.hmi.signal(part, "placed", k.get("last", ""))

    def begin(self, colour: str, k: dict, stage: str, words: str) -> None:
        """A step chosen: its kit on the page, the parts already in place, the part now being placed."""
        self.show_kit(colour, k, words)
        self.sync(colour, k)
        if stage in ("planet", "sun"):
            self.hmi.start_picking()
        self.hmi.signal(stage, "placing", words)

    def heard(self, colour: str, k: dict, stage: str, status: str, done: bool) -> None:
        """How a step ended, as the step says: in place, or (still "placing") why not."""
        if done and stage in ("planet", "sun"):
            self.hmi.successful()
        if not done:
            why = status if status.startswith("not") else f"not done: {status}"
            self.hmi.signal(stage, "placing", f"{why} (tried again from the next photo)")
        self.sync(colour, k)

    def end(self, why: str) -> None:
        self.hmi.end(why)


def connect(url: str, args, auto):
    """The HMI for an automatic run: waits for Start on the page. Returns (hmi, progress); pauses lengthen the run's
    time (auto.AUTO.until and args.until, read by the ring's search)."""
    hmi = Hmi(url)
    print(f"Waiting for Start on the HMI page {url}/ (select the plate, then Start). Ctrl-C to give up.")
    hmi.wait_for_start()

    def lengthen(paused_for: float) -> None:
        if auto.AUTO is not None and auto.AUTO.until is not None:
            auto.AUTO.until += paused_for
            args.until = auto.AUTO.until
        print(f"  [HMI] continued after a pause of {paused_for:.0f} s")

    hmi.on_resume.append(lengthen)
    return hmi, Progress(hmi)


__all__ = ["DEFAULT_URL", "HmiCell", "Progress", "Stopped", "WrenchFeed", "connect"]
