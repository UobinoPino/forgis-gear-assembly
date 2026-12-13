"""Photos with the pose the camera had when it took them, at rest or while the arm moves, and the parts on the table
from every photo so far.

    from forgis_team import CellConfig
    from forgis_team.stream import Camera, PoseLog, Tracker, Watcher
    from forgis_team.world import Locator

    cfg = CellConfig.load()
    poses = PoseLog(cfg).start()                  # the robot's state 5 times a second, in the background
    camera = Camera(cfg, poses)                   # cam2's frames, each with the pose at its own stamp
    tracker = Tracker(Locator("models/gears_ortho_v5.pt"), clock=poses.latest)
    tracker.add(camera.frame())                   # a frame at rest: no need to wait for the picture to settle
    watcher = Watcher(camera, tracker).start()    # and while the arm works, frames looked at in the background,
    ...                                           # each merged with the rest at once (the task moves the arm)
    parts, carriers, version = tracker.latest()   # the estimate with every frame so far, without waiting
    watcher.holding = 130.0                       # a part of 130 mm in the fingers: the frames don't take it as one
    tracker.forget(x, y)                          # a part was taken from there: what older frames saw there goes
    watcher.stop(); poses.stop()

Why it works: the image reply carries the frame's stamp on the cell's clock (the one state() stamps with), and
measured in motion (scripts/motion_lag.py, 2026-12-13, 3 to 6 cm/s) the frame was taken at its stamp within ~10 ms:
with the pose at the stamp the parts seen while the arm moved landed 0.2-0.8 mm (median) from where the frames at
rest put them. The pose at the time of the request is not that: the frame returned can be older (on 2026-12-13 a
"stale" frame put a ring 22 mm off, the arm having moved since).

The pose at a stamp comes from the two states around it: the position by a cubic through their positions and
velocities (tcp_twist: right through a move's acceleration; straight lines if the twist does not match the
positions), the turn by slerp. A frame is not used when no state follows it within PoseLog.max_gap, when the TCP went
faster than Camera.max_speed (cam2's exposure is up to 48 ms: 6 cm/s smear 3 mm, which the boxes' centres don't mind
but their sizes do a little), turned faster than Camera.max_turn, or the gripper was moving (its mask unknown);
and, where the twist cannot be used, while the arm sped up or slowed down: at 5 states a second straight lines
between them were up to 4 mm off there (2026-12-13's run; 0.05 mm median elsewhere).
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from forgis_team.ortho import GREY


@dataclass
class Frame:
    image: np.ndarray | None  # BGR
    stamp: float  # the cell's clock (s)
    tcp_pose: list | None  # [x, y, z, qx, qy, qz, qw] at the stamp
    speed: float = math.nan  # the TCP's, m/s
    turn: float = math.nan  # deg/s
    gripper_width: float | None = None
    usable: bool = False
    why: str = ""  # why not usable
    laptop: tuple = field(default=(math.nan, math.nan), repr=False)  # the call's start and end (laptop clock)


class PoseLog:
    """The robot's state, asked for `rate` times a second on a connection of its own, with the cell's stamps: the
    TCP's pose and twist, and every `gripper_every` s the gripper's width. pose_at(stamp) interpolates."""

    max_gap = 0.6  # s: two states farther apart than this say nothing of the time between them

    def __init__(self, cfg=None, rate: float = 5.0, keep_s: float = 900.0, gripper_every: float = 1.0):
        self.cfg, self.rate, self.keep_s, self.gripper_every = cfg, rate, keep_s, gripper_every
        self.t, self.p, self.v, self.w = [], [], [], []  # stamps; positions, linear (m/s), angular (rad/s)
        self.q = []  # quaternions
        self.grip = []  # (stamp, width, busy)
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._twist_ok = None  # the twist agrees with the positions (checked once the arm has moved)

    def start(self) -> PoseLog:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def add(self, stamp, tcp_pose, tcp_twist=None) -> None:
        """A state (also for runs recorded earlier)."""
        tw = tcp_twist if tcp_twist is not None and len(tcp_twist) == 6 else [math.nan] * 6
        with self._lock:
            if self.t and stamp <= self.t[-1]:
                return
            self.t.append(float(stamp))
            self.p.append(np.asarray(tcp_pose[:3], float))
            self.q.append(np.asarray(tcp_pose[3:7], float))
            self.v.append(np.asarray(tw[:3], float))
            self.w.append(np.asarray(tw[3:6], float))
            while self.t and self.t[-1] - self.t[0] > self.keep_s:
                for a in (self.t, self.p, self.q, self.v, self.w):
                    a.pop(0)

    def _run(self) -> None:
        cell, last_grip = None, 0.0
        while not self._stop.is_set():
            t0 = time.time()
            try:
                cell = cell or self.cfg.connect(timeout_s=5)
                s = cell.state()
                if s.get("stamp") and s.get("tcp_pose"):
                    self.add(s["stamp"], s["tcp_pose"], s.get("tcp_twist"))
                if t0 - last_grip >= self.gripper_every:
                    g = cell.gripper_state()
                    with self._lock:
                        self.grip.append((float(g.get("stamp") or s["stamp"]), g.get("width"), bool(g.get("busy"))))
                        self.grip = self.grip[-int(self.keep_s / self.gripper_every) - 1 :]
                    last_grip = t0
            except Exception as e:  # noqa: BLE001 (the log goes on; a new connection next time)
                self.errors.append(f"{t0:.3f} {e}")
                self.errors = self.errors[-50:]
                cell = None
                time.sleep(0.2)
            self._stop.wait(max(0.0, 1.0 / self.rate - (time.time() - t0)))

    def latest(self) -> float:
        with self._lock:
            return self.t[-1] if self.t else -math.inf

    def _check_twist(self) -> bool | None:
        """Whether tcp_twist's linear part is the positions' rate of change, in the base frame (checked where the
        TCP went faster than 1 cm/s); None until it has moved."""
        if self._twist_ok is not None:
            return self._twist_ok
        t, p, v = np.array(self.t), np.array(self.p), np.array(self.v)
        if len(t) < 3 or np.isnan(v).any(axis=1).all():
            return None if len(t) < 3 else False
        fd = (p[2:] - p[:-2]) / (t[2:] - t[:-2])[:, None]
        sel = np.linalg.norm(fd, axis=1) > 0.01
        if sel.sum() < 5:
            return None
        rel = np.linalg.norm(v[1:-1][sel] - fd[sel], axis=1) / np.linalg.norm(fd[sel], axis=1)
        self._twist_ok = bool(np.nanmedian(rel) < 0.25)
        return self._twist_ok

    def pose_at(self, stamp: float, wait: float = 1.0) -> dict | None:
        """{"pose": [x, y, z, qx, qy, qz, qw], "speed": m/s, "turn": deg/s, "steady": bool or None, "cubic": bool}
        at the stamp, or None: no state after it within `wait` s, or the states around it more than max_gap apart.
        steady: the TCP's velocity the same (within 5 mm/s) over the state before, the two around the stamp and the
        one after (None if those are not there): where straight lines between states are right."""
        from scipy.spatial.transform import Rotation, Slerp

        end = time.time() + wait
        while self.latest() < stamp + 1.2 / self.rate and time.time() < end:  # a state after the next one, if it comes
            time.sleep(0.02)
        with self._lock:
            if not self.t or not (self.t[0] <= stamp <= self.t[-1]):
                return None
            i = max(0, int(np.searchsorted(self.t, stamp, side="right")) - 1)
            j = min(i + 1, len(self.t) - 1)
            t0, t1 = self.t[i], self.t[j]
            if t1 - t0 > self.max_gap:
                return None
            p0, p1, v0, v1 = self.p[i], self.p[j], self.v[i], self.v[j]
            q0, q1 = self.q[i], self.q[j]
            twist_ok = self._check_twist()
            steady = None
            if i >= 1 and j + 1 < len(self.t) and j > i:
                chords = [(self.p[k + 1] - self.p[k]) / max(self.t[k + 1] - self.t[k], 1e-6) for k in (i - 1, i, j)]
                steady = bool(max(np.linalg.norm(chords[0] - chords[1]), np.linalg.norm(chords[2] - chords[1])) < 0.005)
        h = t1 - t0
        if h <= 0:
            return {"pose": [*p0.tolist(), *q0.tolist()], "speed": float(np.linalg.norm(v0)), "turn": 0.0,
                    "steady": steady, "cubic": False}
        s = (stamp - t0) / h
        chord = (p1 - p0) / h
        cubic = bool(twist_ok and not (np.isnan(v0).any() or np.isnan(v1).any()))
        if cubic:  # Hermite
            h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
            p = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1
            vel = (1 - s) * v0 + s * v1
        else:
            p, vel = p0 + s * (p1 - p0), chord
        rot = Rotation.from_quat([q0, q1])
        q = Slerp([0.0, 1.0], rot)([s]).as_quat()[0]
        if q @ q0 < 0:
            q = -q
        turn = math.degrees((rot[0].inv() * rot[1]).magnitude()) / h
        return {"pose": [*map(float, p), *map(float, q)], "speed": float(np.linalg.norm(vel)), "turn": turn,
                "steady": steady, "cubic": cubic}

    def gripper_at(self, stamp: float, around: float = 0.6) -> tuple[float | None, bool]:
        """The gripper's width at the stamp (the latest reading before it) and whether it moved within `around` s."""
        with self._lock:
            g = list(self.grip)
        if not g:
            return None, False
        before = [x for x in g if x[0] <= stamp] or g[:1]
        near = [x for x in g if abs(x[0] - stamp) <= around]
        widths = [x[1] for x in near if x[1] is not None]
        moving = any(x[2] for x in near) or (len(widths) > 1 and max(widths) - min(widths) > 0.002)
        return before[-1][1], moving


class Camera:
    """cam2's frames, each with the pose at its stamp (PoseLog), on a connection of its own."""

    max_speed = 0.08  # m/s
    max_turn = 3.0  # deg/s
    # s: the moment a frame shows is its stamp plus this (2026-12-13: -0.025..+0.040 s over 16 frames at 3-6 cm/s,
    # median +0.005 by scripts/motion_lag.py; 0.002-0.006 over 4 frames at 6 cm/s, cubic poses: ~0.3 mm at 6 cm/s)
    offset = 0.005

    def __init__(self, cfg, poses: PoseLog, camera: str = "cam2"):
        self.cfg, self.poses, self.camera = cfg, poses, camera
        self.cell = None

    def frame(self, wait: float = 1.0) -> Frame:
        import cv2

        t0 = time.time()
        self.cell = self.cell or self.cfg.connect(timeout_s=10)
        reply = self.cell._exchange("image", camera=self.camera)  # its first frame carries the stamp
        stamp = float(json.loads(reply[0].decode())["result"]["stamp"])
        image = cv2.imdecode(np.frombuffer(reply[1], np.uint8), cv2.IMREAD_COLOR)
        return self.judge(image, stamp, wait, (t0, time.time()))

    def judge(self, image, stamp: float, wait: float = 1.0, laptop=(math.nan, math.nan)) -> Frame:
        """The frame with its pose, and whether it can be used."""
        at = self.poses.pose_at(stamp + self.offset, wait)
        width, gripper_moving = self.poses.gripper_at(stamp)
        f = Frame(image, stamp, None, gripper_width=width, laptop=laptop)
        if at is None:
            f.why = "no robot state around its stamp"
            return f
        f.tcp_pose, f.speed, f.turn = at["pose"], at["speed"], at["turn"]
        if f.speed > self.max_speed:
            f.why = f"the TCP at {f.speed * 100:.0f} cm/s"
        elif f.turn > self.max_turn:
            f.why = f"the tool turning {f.turn:.1f} deg/s"
        elif not at["cubic"] and f.speed > 0.002 and not at["steady"]:  # straight lines between states: not here
            f.why = "the arm speeding up or slowing down"
        elif gripper_moving:
            f.why = "the gripper moving"
        else:
            f.usable = True
        return f


def held_region(view, tcp_pose, diameter_mm: float, below_mm: float = 40.0, above_mm: float = 60.0) -> np.ndarray:
    """The orthophoto's pixels where a part held in the fingers can show (it moves with the camera, so it would be
    taken for a part on the table somewhere else): a cylinder a little wider than the part about the tool's axis at
    the fingertips (the TCP), from below_mm under them to above_mm over them, its points mapped along the camera's
    rays down to the plane the orthophoto was mapped at. A bool mask, True where the part can be."""
    import cv2
    from scipy.spatial.transform import Rotation

    R = Rotation.from_quat(tcp_pose[3:7]).as_matrix()
    r = (diameter_mm / 2 + 15.0) / 1000
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    pts = []
    for z in (-above_mm / 1000, below_mm / 1000):  # the tool's z points out of the fingertips
        ring = np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z)], axis=1)
        pts.append(np.asarray(tcp_pose[:3]) + ring @ R.T)
    pts = np.concatenate(pts)
    cam = np.asarray(view.camera, float)
    plane = view.table_z + view.z_map
    k = (cam[2] - plane) / np.maximum(cam[2] - pts[:, 2], 1e-3)  # along each ray from the camera to the plane
    on = cam[:2] + (pts[:, :2] - cam[:2]) * k[:, None]
    u, v = view.to_pixel(on[:, 0], on[:, 1])
    hull = cv2.convexHull(np.stack([u, v], axis=1).astype(np.float32)).astype(np.int32)
    mask = np.zeros(view.valid.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


class Tracker:
    """The parts on the table from every frame so far (forgis_team.world's merge of all their sightings), updated
    as frames come. Thread safe: a Watcher adds frames (and merges them) while the task reads latest().
    clock: the cell's time now (PoseLog.latest), for forget()."""

    def __init__(self, locator, max_views: int = 150, clock=None):
        self.loc, self.max_views, self.clock = locator, max_views, clock
        self.views: list[tuple] = []  # (stamp, view, seen, kept: a survey view, never dropped)
        self.version = 0  # one more at every change of the views
        self._forgets: list[tuple] = []  # (x, y, radius, before)
        self._lock = threading.Lock()
        self._cache = None
        self._latest = None  # (parts, carriers, version)

    def add_views(self, views, stamp: float = -math.inf) -> None:
        """Views already looked at (look()'s (view, seen), e.g. the survey's): kept however many frames come."""
        with self._lock:
            self.views += [(stamp, v, s, True) for v, s in views]
            self._changed()

    def add(self, frame: Frame, holding: float | None = None) -> int:
        """Look at a usable frame; holding: the diameter (mm) of a part in the fingers, kept out. Returns the number
        of sightings it added (0 if the frame was not usable)."""
        if frame is None or not frame.usable:
            return 0
        view = self.loc.ortho.rectify(frame.image, frame.tcp_pose, frame.gripper_width)
        if holding:
            m = held_region(view, frame.tcp_pose, holding)
            view.image[m] = GREY
            view.valid &= ~m
        found = self.loc.detector.detect([view.image])[0]
        seen = self.loc.place(view, found)
        with self._lock:
            for x, y, r, before in self._forgets:  # a frame taken before a change there, looked at after it
                if frame.stamp < before:
                    _blind(view, seen, x, y, r)
            self.views.append((frame.stamp, view, seen, False))
            moving = [i for i, x in enumerate(self.views) if not x[3]]
            while len(moving) > self.max_views:
                self.views.pop(moving.pop(0))
                moving = [i - 1 for i in moving]
            self._changed()
        return len(seen)

    def forget(self, x: float, y: float, radius: float = 0.09, before: float | None = None) -> None:
        """Something changed there (a part taken, or put down): the frames taken before `before` (the cell's clock;
        default: now by the clock, else the newest frame's stamp) no longer say anything about that disc, neither
        what they saw there nor that they saw it empty; also those still being looked at."""
        if before is None:
            before = self.clock() if self.clock else max((v[0] for v in self.views), default=math.inf) + 1e-3
        with self._lock:
            self._forgets.append((x, y, radius, before))
            for stamp, view, seen, _ in self.views:
                if stamp < before:
                    _blind(view, seen, x, y, radius)
            self._changed()

    def _changed(self) -> None:
        self._cache = None
        self.version += 1

    def parts(self):
        """(parts, carriers) as Locator.merge gives them, over every view so far (merged now if a frame came since
        the last merge: up to ~1 s with 150 views on the laptop's CPU)."""
        with self._lock:
            if self._cache is None:
                self._cache = self.loc.merge([(v, s) for _, v, s, _ in self.views])
                self._latest = (*self._cache, self.version)
            return self._cache

    def latest(self):
        """(parts, carriers, version) of the last merge, at once (a Watcher merges after every frame); None before
        the first. The version says whether it changed since the last read."""
        return self._latest


def _blind(view, seen: list, x: float, y: float, radius: float) -> None:
    """A view no longer says anything about the disc: its sightings there dropped, the disc unseen."""
    seen[:] = [s for s in seen if math.isnan(s.x) or math.hypot(s.x - x, s.y - y) > radius]
    u, v = view.to_pixel(x, y)
    rr = radius * 1000 * view.ppm
    hh, ww = view.valid.shape
    yy, xx = np.ogrid[:hh, :ww]
    view.valid &= (xx - float(u)) ** 2 + (yy - float(v)) ** 2 > rr**2


class Watcher:
    """Frames taken and looked at in the background, one after the other, while the task works: each usable one
    added to the tracker and merged with the rest at once (merge=True), so that tracker.latest() is always the
    estimate with every frame so far; on_update(parts, carriers) is called after each. holding: set it to a held
    part's diameter (mm) while the fingers hold one, None after."""

    def __init__(self, camera: Camera, tracker: Tracker, pause: float = 0.0, merge: bool = True, on_update=None):
        self.camera, self.tracker, self.pause, self.merge, self.on_update = camera, tracker, pause, merge, on_update
        self.holding: float | None = None
        self.taken = self.used = self.updates = 0
        self.skipped: dict[str, int] = {}
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> Watcher:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                before = self.holding
                f = self.camera.frame()
                self.taken += 1
                if f.usable:  # a part taken or let go during the frame: the larger one kept out
                    held = [h for h in (before, self.holding) if h]
                    self.tracker.add(f, holding=max(held) if held else None)
                    self.used += 1
                    if self.merge:
                        parts, carriers = self.tracker.parts()
                        self.updates += 1
                        if self.on_update:
                            self.on_update(parts, carriers)
                else:
                    key = f.why.split(" at ")[0]
                    self.skipped[key] = self.skipped.get(key, 0) + 1
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{time.time():.3f} {e}")
                self.errors = self.errors[-50:]
                self.camera.cell = None
                time.sleep(0.3)
            self._stop.wait(self.pause)
