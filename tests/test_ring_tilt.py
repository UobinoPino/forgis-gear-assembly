"""Offline checks of the tilted ring placing (scripts/assembly/ring_tilt.py): its geometry, and whole runs of it on a
model of the bench (a geometric one, not a physics engine: it shows that the moves are what they should be and that
the steps follow each other as meant, not that the real teeth behave like it)."""

import math
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from assembly.ring_tilt import Frame, Hold, Move, Spent, Tilted, angle_between

from forgis_team.calibration import quat_to_matrix
from forgis_team.kit import BORE_D, KITS

DOWN = np.array([1.0, 0.0, 0.0, 0.0])  # the tool pointing straight down


def frame(kit=140, a=90.0, turn=45.0) -> Frame:
    k = KITS[kit]
    r_mid = (k.ring_od + k.ring_id) / 4000
    return Frame(
        centre=np.array([-0.10, 0.70]),
        tops=k.plate_top / 1000 + 0.016,
        R=k.ring_teeth / 1000,
        outer=k.ring_od / 2000,
        tip=k.ring_id / 2000,
        a=a,
        arm=np.array([r_mid, 0.0, 0.008]),  # the fingertips on the wall, 8 mm above the ring's bottom
        quat=DOWN.copy(),
        turn=turn,
        peg=k.peg_r / 1000,
        planet=k.gear_d / 2000,
    )


def in_tool(f: Frame, h: Hold, degrees: float, radius: float) -> np.ndarray:
    """A point of the ring's bottom, in the tool's frame: the same whatever the hold (the ring is rigid in it)."""
    pose = f.pose(h)
    return quat_to_matrix(pose[3:]).T @ (f.point(h, degrees, radius) - np.asarray(pose[:3]))


def test_level_hold_puts_the_ring_on_the_carrier_axis():
    f = frame()
    pose = f.pose(Hold(depth=5.0))
    bottom = f.point(Hold(depth=5.0), 0.0, 0.0)  # the middle of the ring's bottom
    assert bottom == pytest.approx([-0.10, 0.70, f.tops - 0.005])
    turned = quat_to_matrix([0.0, 0.0, math.sin(math.radians(22.5)), math.cos(math.radians(22.5))])
    assert np.asarray(pose[:3]) == pytest.approx(bottom + turned @ f.arm)  # the arm turned 45 deg
    assert angle_between(pose[3:], DOWN) == pytest.approx(45.0)


@pytest.mark.parametrize(
    "h",
    [
        Hold(depth=3.0, tilt=8.0),
        Hold(depth=6.0, out=0.7, side=-0.4, tilt=5.0, rock=2.0, yaw=1.5),
        Hold(depth=-4.0, tilt=10.0, rock=-3.0, yaw=-2.0),
    ],
)
def test_the_ring_is_rigid_in_the_fingers(h):
    f = frame()
    for degrees, radius in ((0.0, f.R), (77.0, f.outer), (200.0, f.tip)):
        assert in_tool(f, h, degrees, radius) == pytest.approx(in_tool(f, Hold(), degrees, radius), abs=1e-9)


def test_turns_about_the_pivot_leave_it_in_place():
    f = frame()
    base = Hold(depth=7.0, out=0.5, tilt=8.0)
    for h in (replace(base, tilt=3.0), replace(base, rock=2.5), replace(base, yaw=-1.7)):
        assert f.point(h, f.a, f.R) == pytest.approx(f.pivot(base), abs=1e-9)
    assert f.pivot(base)[2] == pytest.approx(f.tops - 0.007)


def test_heights_over_the_planets():
    f = frame()
    R, tilt = f.R * 1000, 8.0
    hs = f.heights(Hold(depth=7.0, tilt=tilt))
    s = R * math.sin(math.radians(tilt))
    assert hs["A"] == pytest.approx(-7.0)
    assert hs["B"] == pytest.approx(s - 7.0) and hs["D"] == pytest.approx(s - 7.0)
    assert hs["C"] == pytest.approx(2 * s - 7.0)
    rocked = f.heights(Hold(depth=7.0, tilt=tilt, rock=2.0))
    assert rocked["B"] < hs["B"] < rocked["D"]  # rock +: B's side low


def test_yaw_moves_the_axis_along_a_tangent():
    f = frame()
    yaw = 1.0
    moved = f.point(Hold(yaw=yaw), 0.0, 0.0) - f.point(Hold(), 0.0, 0.0)
    R = f.R
    assert moved @ f.v == pytest.approx(-R * math.sin(math.radians(yaw)))
    assert moved @ f.u == pytest.approx(-R * (math.cos(math.radians(yaw)) - 1))


def test_levelling_about_b_and_d_leaves_them_in_place():
    f = frame()
    h = Hold(depth=6.0, out=0.3, tilt=7.0, rock=0.0, yaw=0.4)
    g = f.about_line(h, 2.0)
    assert g.tilt == 2.0
    for k in (1, 3):  # B and D
        assert f.point(g, f.a + 90 * k, f.R) == pytest.approx(f.point(h, f.a + 90 * k, f.R), abs=2e-5)
    hs, gs = f.heights(h), f.heights(g)
    assert gs["A"] > hs["A"] and gs["C"] < hs["C"]  # A's side up, C's down


def test_tilted_ring_touches_a_first():
    f = frame()
    h = Hold(depth=-10.0, out=-8.0, tilt=8.0)
    over = f.over_a(h)
    assert math.isfinite(over) and over < 10.0  # its wall over A's top, below the pivot
    hs = f.heights(Hold(depth=-1.0, out=0.5, tilt=8.0))
    assert hs["A"] < min(hs["B"], hs["C"], hs["D"])


# ----- a model of the bench, and whole runs on it


def slerp(q0, q1, t):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    w = math.acos(d)
    return (math.sin((1 - t) * w) * q0 + math.sin(t * w) * q1) / math.sin(w)


def wrap(v, pitch=2 * math.pi):
    return (v + pitch / 2) % pitch - pitch / 2


class Model:
    """The bench the moves do not know: the carrier `err` mm (x, y) from where the photo said, the planets' tops `dz`
    mm higher; the ring rigid in the fingers. Over a planet's top, the ring's wall and the planet's body are solid; the
    ring's teeth go down between the planet's teeth if the ring is not pushed into it (radially, beyond the tips'
    clearance) and, once a planet has turned the gear train to the ring, if they are in step with it (tangentially,
    within `tol` mm). `tip`: the first planet the ring meets is tooth on tooth when the ring's teeth are within 1 mm
    of this (mm along its tangent). Contact force: 3 N per mm."""

    def __init__(self, f: Frame, err=(0.0, 0.0), dz=0.0, tol=0.35, tip=None):
        self.f, self.tol, self.tip = f, tol, tip
        self.centre = f.centre + np.asarray(err, float) / 1000
        self.tops = f.tops + dz / 1000
        pose = f.pose(Hold())
        self.p0, self.M0 = np.asarray(pose[:3]), quat_to_matrix(pose[3:])
        R, root = f.R, f.R + 0.0025
        bottom = np.array([*f.centre, f.tops])
        a = np.radians(np.arange(0.0, 360.0, 1.0))
        radii = [f.tip, R - 0.001, R, R + 0.001, R + 0.002, root + 0.0005, (root + f.outer) / 2, f.outer]
        pts = np.array([bottom + [r * math.cos(x), r * math.sin(x), 0.0] for r in radii for x in a])
        self.local = (pts - self.p0) @ self.M0  # in the tool's frame
        self.wall = np.array([r > root for r in radii for _ in a])
        self.planets = []
        for k in range(4):
            g = math.radians(f.a + 90 * k)
            u, t = np.array([math.cos(g), math.sin(g)]), np.array([-math.sin(g), math.cos(g)])
            pitch = (bottom + [R * u[0], R * u[1], 0.0] - self.p0) @ self.M0  # the ring's tooth there, tool frame
            self.planets.append((self.centre + f.peg * u, u, t, pitch))
        self.train = None  # the tangential place of the train's teeth, once a planet turned it to the ring

    def world(self, pose, local):
        return np.asarray(pose[:3]) + local @ quat_to_matrix(pose[3:]).T

    def mesh(self, pose, k):
        """How far the ring is out of mesh with planet k (mm, negative: pushed into it), and along its tangent."""
        _, u, t, pitch = self.planets[k]
        p = self.world(pose, pitch)[:2] - (self.centre + self.f.R * u)
        return float(p @ u) * 1000, float(p @ t) * 1000

    def takes(self, pose, k) -> bool:
        out, along = self.mesh(pose, k)
        if out < -0.5:
            return False
        if self.train is None:
            return self.tip is None or abs(wrap(along - self.tip)) > 1.0
        return abs(wrap(along - self.train)) <= self.tol

    def depths(self, pose):
        """Per planet: how far below its top the ring goes where it may not (solid), and where its teeth are in."""
        pts = self.world(pose, self.local)
        out = []
        for k, (c, u, t, _) in enumerate(self.planets):
            dist = np.linalg.norm(pts[:, :2] - c, axis=1)
            over = (dist > BORE_D / 2000 + 0.001) & (dist <= self.f.planet)
            below = self.tops - pts[:, 2]
            teeth = over & ~self.wall & (dist >= self.f.planet - 0.0043)
            solid = over & ~teeth
            if not self.takes(pose, k):
                solid = over
            out.append((max(0.0, float(below[solid].max())) if solid.any() else 0.0, teeth & (below > 0.0002)))
        plate = max(0.0, float((self.tops - 0.016 - pts[:, 2]).max()))
        return out, plate

    def force(self, pose) -> np.ndarray:
        planets, plate = self.depths(pose)
        return np.array([0.0, 0.0, 3000.0 * max(plate, *(d for d, _ in planets))])

    def update(self, pose) -> None:
        planets, _ = self.depths(pose)
        engaged = [k for k, (_, teeth) in enumerate(planets) if teeth.any() and self.takes(pose, k)]
        if not engaged:
            self.train = None
        elif self.train is None:
            self.train = self.mesh(pose, engaged[0])[1]

    def centred(self, pose) -> float:
        """How far the ring's axis is from the carrier's, mm."""
        bottom = np.array([*self.f.centre, self.f.tops])
        axis = self.world(pose, (bottom - self.p0) @ self.M0)
        return float(np.linalg.norm(axis[:2] - self.centre)) * 1000


class FakeArm:
    """Arm's interface on the model: moves in 0.1 mm / 0.05 deg steps, a guarded one stopped at the first step
    whose force reaches its limit. A free move that presses (more than 5 N) is counted as a crash."""

    def __init__(self, model: Model, pose):
        self.m, self.pose, self.base = model, list(pose), np.zeros(3)
        self.width_m, self.crashes = 0.025, 0
        model.update(self.pose)

    def tcp(self):
        return list(self.pose)

    def state(self):
        return {"mode": "ready", "tcp_pose": list(self.pose)}

    def force(self):
        return self.m.force(self.pose) - self.base

    def wrench(self, samples=5):
        return self.m.force(self.pose)

    def ready(self):
        pass

    def width(self):
        return self.width_m

    def fingers(self, width, force):
        self.width_m = max(0.015, width)

    def path(self, target):
        start = self.pose
        n = max(2, int(math.dist(start[:3], target[:3]) / 0.0001), int(angle_between(start[3:], target[3:]) / 0.05))
        for i in range(1, n + 1):
            s = i / n
            yield (
                s,
                [*(np.asarray(start[:3]) + s * (np.asarray(target[:3]) - start[:3])), *slerp(start[3:], target[3:], s)],
            )

    def go(self, target, speed=None):
        for _, p in self.path(target):
            if self.m.force(p)[2] > 5.0:
                self.crashes += 1
            self.m.update(p)
        self.pose = list(target)

    def guarded(self, target, limit, speed=None):
        for s, p in self.path(target):
            f = self.m.force(p) - self.base
            if np.linalg.norm(f) >= limit:
                self.pose = p
                return Move(True, f, s, p)
            self.m.update(p)
        self.pose = list(target)
        return Move(False, self.m.force(self.pose) - self.base, 1.0, self.pose)


OPTIONS = {  # try_pipeline.py's defaults for --ring-method tilt
    "tilt_angle": 8.0, "tilt_first": "near", "tilt_side": "+", "tilt_meet": 5.0, "tilt_out": 0.5, "tilt_rock": 0.0,
    "tilt_retries": 4, "tilt_step": 0.5, "tilt_bd": 1.0, "tilt_rock_test": 2.0, "tilt_scan": 0.5,
    "tilt_scan_by": "along", "tilt_grid": 0.35, "tilt_wide": 2.5, "tilt_touch": 2.5, "tilt_seat": 5.0,
    "tilt_push": 8.0, "tilt_in": 6.0, "tilt_speed": 0.004, "tilt_budget": 400, "tilt_no_ref": False,
    "tilt_manual": False, "until": None,
}  # fmt: skip


def options(**over):
    return Namespace(**{**OPTIONS, **over})


def run(kit=140, err=(0.0, 0.0), dz=0.0, tip=None, **over):
    f = frame(kit)
    model = Model(f, err, dz, tip=tip)
    arm = FakeArm(model, f.pose(Hold(depth=-25.0)))
    t = Tilted(arm, f, options(**over))
    status = t.place(open_width=0.035)
    return status, t, model, arm


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    import assembly.ring_tilt as rt

    monkeypatch.setattr(rt.time, "sleep", lambda s: None)


@pytest.mark.parametrize("kit", [130, 140, 150])
def test_on_the_model_the_ring_goes_in(kit):
    status, _, model, arm = run(kit, err=(0.0, 0.0))
    assert status == "success"
    assert arm.crashes == 0
    assert model.centred(arm.pose) < 0.5


@pytest.mark.parametrize("err", [(0.8, -0.6), (-1.2, 0.4), (0.3, 1.5)])
def test_on_the_model_a_carrier_off_from_the_photo_is_found(err):
    status, t, model, arm = run(140, err=err, dz=1.5)
    assert status == "success", status
    assert arm.crashes == 0
    assert model.centred(arm.pose) < 0.6
    assert t.moves < 300


def test_on_the_model_tooth_on_tooth_at_a_is_tried_again():
    f = frame(140)
    pose = f.pose(Hold(depth=5.0, out=OPTIONS["tilt_out"], tilt=8.0))
    status, t, _, _ = run(140, tip=Model(f).mesh(pose, 0)[1])  # A's teeth right under the ring's at first
    downs = [m for m in t.log if m["why"] == "down into A's teeth"]
    assert downs[0]["stopped"] and not downs[1]["stopped"]  # half a tooth turned: A takes it
    assert status == "success"


def test_on_the_model_a_carrier_far_off_gives_up():
    try:
        status = run(140, err=(3.5, 3.5), tilt_budget=150)[0]
    except Spent:
        status = "spent"
    assert status in ("back", "spent")
