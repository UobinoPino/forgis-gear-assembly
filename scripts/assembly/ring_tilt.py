"""The ring over a carrier's four planets, the tilted way (branch ring-tilt: an experiment).

The ring is taken at half its height (--ring-grip 0.008), carried over the carrier and held tilted, its low side over
one planet (A). Lowered there, its teeth go down between A's teeth while the rest of it stays above the other
planets. Then it is levelled about that side: turned about a point that does not move A's teeth, so A keeps it
while the two planets beside A (B and D) come down into its teeth. Whenever they stop it, it is lifted a little
(still in A's teeth), moved by a fraction of a millimetre (turned about the pivot: its axis along A's tangent; or
in/out of A's mesh) and lowered again, the places tried growing outwards, until it goes past. In A's, B's and D's
teeth the ring is centred (their teeth leave it no other place), and the one across (C) is then in step by itself:
the rest of the levelling is about the line through B and D (they stay as they are, A's side comes up a little,
C's down). Level, it is pressed down onto the plate, and only then do the fingers open.

The pivot is where the ring's pitch circle meets its bottom face on A's side: turned about it, the ring's teeth stay
where they are in A's teeth. Planets: A (the first), B (90 deg counterclockwise from A, seen from above), C (across),
D (90 deg clockwise). Heights in mm from the planets' tops (negative: below them, in their teeth).

Every move near the planets is watched by force (all three components, from the wrench in the air) and stopped at
--tilt-touch N; nothing ever presses harder than --tilt-push. Each move is printed, and all of them are written to
data/try/ring_tilt_<time>.json. --tilt-manual: after A's top has been felt, the moves are typed (the idea tried by
hand, through the robot): see MANUAL.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
from cell_api import CellError

from assembly.auto import ask
from forgis_team import DATA
from forgis_team.calibration import quat_to_matrix
from forgis_team.kit import BORE_D, GEAR_THICKNESS, KITS

CLOSED_WIDTH = 0.015  # what the gripper reports with these fingers closed, m (as ring.py)
Z = np.array([0.0, 0.0, 1.0])
NAMES = "ABCD"
MANUAL = """  Moves, typed one at a time (each watched by force; a number alone repeats the last key with it):
    t -0.5   tilt: less (-) or more (+), deg, about the pivot (A's side stays where it is)
    y 0.3    turned about the vertical through the pivot, deg (the ring's axis goes along A's tangent)
    r 1      rocked about the line from the axis to A, deg (+: B's side lower, D's higher)
    d 1      down (+) or up (-), mm
    e -0.3   out of A's mesh (+) or into it (-), mm
    s 1.6    turned about its own axis, deg
    f 3      the force a move stops at, N          v 4    the speed of a move, mm/s
    auto     on by itself from here (levelled, then pressed down)
    seat     pressed down level from here          open   fingers opened here (asks first)
    p        where it is                            q      out of the teeth, and put back where it was taken"""


def qaxis(axis, degrees: float) -> np.ndarray:
    """The rotation of `degrees` about a unit axis, [x, y, z, w]."""
    half = math.radians(degrees) / 2
    return np.array([*(math.sin(half) * np.asarray(axis, float)), math.cos(half)])


def qmul(q1, q2) -> np.ndarray:
    """q1 * q2 (q2 first, then q1), [x, y, z, w], with w >= 0."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    q = np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def angle_between(q1, q2) -> float:
    """Degrees between two orientations."""
    return 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(q1, q2))))))


def stopped_short(e: Exception) -> bool:
    """A move's error that only says it ended before its target (stopped, or a short move not made)."""
    return "arm stopped" in str(e) or "tool stopped" in str(e)


@dataclass(frozen=True)
class Hold:
    """How the ring is held over the carrier (mm, deg)."""

    depth: float = 0.0  # the pivot this far below the planets' tops (negative: above them)
    out: float = 0.0  # the pivot this far out of mesh with A, radially (negative: into A)
    side: float = 0.0  # ... and this far along A's tangent (towards B)
    tilt: float = 0.0  # tilted this much, A's side low (about A's tangent through the pivot)
    rock: float = 0.0  # rocked this much, B's side low and D's high (about the line from the axis to A)
    yaw: float = 0.0  # turned this much about the vertical through the pivot (counterclockwise, from above)
    spin: float = 0.0  # turned this much about its own axis

    def text(self) -> str:
        return (
            f"tilt {self.tilt:+5.2f} rock {self.rock:+4.1f} yaw {self.yaw:+5.2f} spin {self.spin:+4.1f} deg, "
            f"out {self.out:+5.2f} side {self.side:+4.1f} depth {self.depth:+5.1f} mm"
        )


@dataclass
class Frame:
    """The carrier and the held ring: where the tool must be for the ring to be held as a Hold says."""

    centre: np.ndarray  # the carrier's axis (x, y), base frame, m
    tops: float  # the planets' tops (z), m: depth 0
    R: float  # the ring's pitch radius, m
    outer: float  # its outside radius, m
    tip: float  # its teeth's tips radius, m
    a: float  # where A is, seen from the carrier's axis, deg (base frame)
    arm: np.ndarray  # from the middle of the ring's bottom to the tool (TCP), as it was taken, m
    quat: np.ndarray  # the tool's orientation then
    turn: float  # the wrist turned this much about the vertical before anything else, deg
    peg: float  # the planets' axes from the carrier's, m
    planet: float  # a planet's tips radius, m

    @property
    def u(self) -> np.ndarray:  # from the carrier's axis towards A
        return np.array([math.cos(math.radians(self.a)), math.sin(math.radians(self.a)), 0.0])

    @property
    def v(self) -> np.ndarray:  # A's tangent, towards B
        return np.array([-math.sin(math.radians(self.a)), math.cos(math.radians(self.a)), 0.0])

    def rotation(self, h: Hold) -> np.ndarray:
        """The ring's rotation from level, as a quaternion: rocked, then tilted, then turned, about the pivot."""
        return qmul(qaxis(Z, h.yaw), qmul(qaxis(self.v, h.tilt), qaxis(self.u, -h.rock)))

    def pivot(self, h: Hold) -> np.ndarray:
        xy = self.centre + ((self.R * 1000 + h.out) * self.u[:2] + h.side * self.v[:2]) / 1000
        return np.array([*xy, self.tops - h.depth / 1000])

    def pose(self, h: Hold) -> list[float]:
        """The tool's pose [x, y, z, qx, qy, qz, qw] that holds the ring so."""
        spin = qaxis(Z, self.turn + h.spin)
        arm = quat_to_matrix(spin) @ self.arm  # level, turned: from the bottom's middle to the tool
        q = self.rotation(h)
        position = self.pivot(h) + quat_to_matrix(q) @ (arm - self.R * self.u)
        return [*(float(x) for x in position), *(float(x) for x in qmul(q, qmul(spin, self.quat)))]

    def points(self, h: Hold, degrees, radius) -> np.ndarray:
        """Where the ring's bottom is at these angles (seen from its axis, base frame, as if level) and radii (m):
        one row per point."""
        a = np.radians(np.asarray(degrees, float))
        r = np.broadcast_to(np.asarray(radius, float), a.shape)
        local = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)], axis=-1) - self.R * self.u
        return self.pivot(h) + local @ quat_to_matrix(self.rotation(h)).T

    def point(self, h: Hold, degrees: float, radius: float) -> np.ndarray:
        return self.points(h, [degrees], radius)[0]

    def about_line(self, h: Hold, tilt: float) -> Hold:
        """The ring levelled (or tilted) to `tilt` about the line through B's and D's meshes (its bottom's
        diameter across A): they stay where they are, A's side comes up, C's goes down."""
        M = quat_to_matrix(self.rotation(h))
        P = self.pivot(h)
        O = P - M @ (self.R * self.u)  # the middle of the ring's bottom: on that line
        k = M @ self.v
        a = math.radians(tilt - h.tilt)  # (about v: + lowers A's side)
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        turn = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
        new = O + turn @ (P - O)  # the pivot, moved with the ring
        p = new - np.array([*self.centre, 0.0])
        return replace(
            h,
            tilt=tilt,
            out=float(p @ self.u) * 1000 - self.R * 1000,
            side=float(p @ self.v) * 1000,
            depth=(self.tops - float(new[2])) * 1000,
        )

    def heights(self, h: Hold) -> dict[str, float]:
        """The ring's bottom over each planet's mesh, mm above its top (negative: down in its teeth)."""
        z = self.points(h, [self.a + 90 * k for k in range(4)], self.R)[:, 2]
        return {n: float((zk - self.tops) * 1000) for n, zk in zip(NAMES, z)}

    def lowest(self, h: Hold) -> float:
        """The lowest point of the ring's bottom, mm above the planets' tops."""
        d = np.arange(0.0, 360.0, 2.0)
        z = min(self.points(h, d, self.tip)[:, 2].min(), self.points(h, d, self.outer)[:, 2].min())
        return float((z - self.tops) * 1000)

    def over_a(self, h: Hold) -> float:
        """The lowest point of the ring's bottom over A's top face, mm above the planets' tops: where a touch on
        A's top stops it."""
        return self.over(h, "A")

    def over(self, h: Hold, name: str) -> float:
        """The lowest point of the ring's bottom over that planet's top face (teeth and body, not its bore), mm
        above the planets' tops (tilted, the ring meets a planet first on its side nearest the low side)."""
        a = self.a + 90.0 * NAMES.index(name)
        d, r = np.meshgrid(np.arange(a - 45.0, a + 45.1, 0.5), np.linspace(self.tip, self.outer, 15))
        p = self.points(h, d.ravel(), r.ravel())
        g = math.radians(a)
        centre = self.centre + self.peg * np.array([math.cos(g), math.sin(g)])
        dist = np.linalg.norm(p[:, :2] - centre, axis=1)
        on = (dist > BORE_D / 2000 + 0.001) & (dist <= self.planet)
        return float((p[on, 2].min() - self.tops) * 1000) if on.any() else math.inf


@dataclass
class Move:
    stopped: bool  # by the force
    force: np.ndarray  # what stopped it, or the force at the end (N, base frame, from the air)
    share: float  # how much of the way was done (0-1)
    pose: list  # where the tool is


class Arm:
    """The robot as the tilted placing uses it: moves watched by force, the wrench taken in the air."""

    def __init__(self, cell, speed: float, touch_speed: float, acceleration: float):
        self.cell, self.speed, self.touch_speed, self.acceleration = cell, speed, touch_speed, acceleration
        self.base = np.zeros(3)

    def state(self) -> dict:
        return self.cell.state()

    def tcp(self) -> list[float]:
        return list(self.state()["tcp_pose"])

    def force(self) -> np.ndarray:
        return np.asarray(self.state()["wrench"][:3], float) - self.base

    def wrench(self, samples: int = 5) -> np.ndarray:
        """The wrench's force, averaged (in the air: what forces are counted from)."""
        read = []
        for _ in range(samples):
            read.append(np.asarray(self.state()["wrench"][:3], float))
            time.sleep(0.02)
        return np.mean(read, axis=0)

    def ready(self) -> None:
        mode = self.state().get("mode")
        if mode != "ready":
            raise RuntimeError(f"the robot is {mode!r}")

    def width(self) -> float:
        return float(self.cell.gripper_state().get("width", 0.0))

    def fingers(self, width: float, force: float) -> None:
        self.cell.gripper_move(width, force)

    def go(self, target, speed: float | None = None) -> None:
        """There, not watched by force (free moves, above everything), and checked: a short move may not be made
        at all; then from 3 mm higher, once more (as ring.py)."""
        here = self.tcp()
        if math.dist(here[:3], target[:3]) < 0.0002 and angle_between(here[3:], target[3:]) < 0.02:
            return
        for _ in range(2):
            try:
                self.cell.move_l(list(target), speed=speed or self.speed, acceleration=self.acceleration)
            except CellError as e:
                if not stopped_short(e):
                    raise
            here = self.tcp()
            if math.dist(here[:3], target[:3]) < 0.0008 and angle_between(here[3:], target[3:]) < 0.15:
                return
            try:
                self.cell.move_l([here[0], here[1], here[2] + 0.003, *here[3:]], speed=self.speed)
            except CellError as e:
                if not stopped_short(e):
                    raise
        self.ready()
        print(f"      (the arm is {math.dist(here[:3], target[:3]) * 1000:.1f} mm from where it was sent)")

    def guarded(self, target, limit: float, speed: float | None = None) -> Move:
        """The tool to target in a straight line, stopped as soon as the force on it reaches `limit` N (counted
        from `base`). A short move that was not made is sent again once."""
        start = self.tcp()
        now = start
        hit = {}
        for attempt in range(2):
            done = threading.Event()

            def watch(done=done):
                while not done.is_set():
                    try:
                        f = self.force()
                    except Exception:  # noqa: BLE001 (a reading that failed: the next one)
                        time.sleep(0.01)
                        continue
                    if np.all(np.isfinite(f)) and float(np.linalg.norm(f)) >= limit:
                        hit["force"] = f
                        for _ in range(3):  # (a stop that did not get through: at once, again)
                            try:
                                self.cell.stop()
                                break
                            except Exception as e:  # noqa: BLE001
                                print(f"      (stop not sent: {e}; again)")
                        return
                    time.sleep(0.005)

            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            try:
                self.cell.move_l(list(target), speed=speed or self.touch_speed, acceleration=self.acceleration)
            except CellError as e:
                if not hit and not stopped_short(e) and "stopped" not in str(e):
                    raise
            finally:
                done.set()
                watcher.join(timeout=2.0)
            self.ready()
            now = self.tcp()
            arrived = math.dist(now[:3], target[:3]) < 0.0008 and angle_between(now[3:], target[3:]) < 0.2
            if hit or arrived or attempt:
                break
        way = np.asarray(target[:3]) - np.asarray(start[:3])
        if np.linalg.norm(way) > 0.0002:
            share = float(np.dot(np.asarray(now[:3]) - np.asarray(start[:3]), way) / np.dot(way, way))
        else:
            turn = angle_between(start[3:], target[3:])
            share = angle_between(start[3:], now[3:]) / turn if turn > 0.01 else 1.0
        force = hit.get("force")
        return Move(bool(hit), self.force() if force is None else force, min(1.0, max(0.0, share)), now)


class Spent(Exception):
    """No more moves, or no more time, or nothing tried got the ring in: out of the teeth, and back."""


def ring_tilt_place(cell, cal, args, policy, ring, grasp, direction, quat, width, open_width, rise, place) -> str:
    """ring_place's job (ring.py, the same arguments), the tilted way. Returns "success", "the ring is in the teeth
    of all four planets ..." (fingers opened, not down on the plate), "back" (lifted out, to be put back where it
    was taken) or what is wrong."""
    kit = KITS[place["carrier"]["kit"]]
    frame = frame_for(cal, args, ring, grasp, direction, rise, place)
    tilt0 = args.tilt_angle
    if not 0.0 < args.tilt_meet < tilt0 - 1.0:  # (try_pipeline.py checks it before anything moves)
        raise RuntimeError(f"--tilt-meet must be between 0 and --tilt-angle less 1 deg ({tilt0 - 1.0:.1f})")
    engaged = kit.ring_teeth * math.sin(math.radians(args.tilt_meet))
    where = "near the fingers" if args.tilt_first == "near" else "across from the fingers"
    print(
        f"  onto the {kit.size} carrier at x {frame.centre[0]:.4f}  y {frame.centre[1]:.4f}: the ring tilted "
        f"{tilt0:.0f} deg, its low side on planet A ({frame.a % 360:.0f} deg from the carrier's axis, {where}); the "
        f"wrist turns {frame.turn:+.0f} deg, the fingers come down between two planets\n"
        f"  1. A's top felt (the ring's wall on it), then the ring down {engaged:.1f} mm into A's teeth (B and D "
        f"then meet theirs when it is levelled to {args.tilt_meet:.0f} deg)\n"
        f"  2. levelled about A, {args.tilt_step:.1f} deg at a time: when B, D or C stop it, lifted a little, moved "
        f"(up to {args.tilt_wide:.1f} mm, {args.tilt_grid:.2f} mm apart) and lowered again; then about the line "
        f"through B and D\n"
        f"  3. level, pressed down onto the plate ({args.tilt_seat:.0f} N, at most {args.tilt_push:.0f}); the fingers "
        f"open only when it is {args.tilt_in:.0f} mm or more down between all four\n"
        f"  every move near the planets stops at {args.tilt_touch:.1f} N; at most {args.tilt_budget} moves"
    )
    if ring["kit"] != kit.size:
        print(f"  NOTE: a {ring['kit']} ring onto a {kit.size} carrier.")
    if ask("  Enter to carry the ring there, n to put it back down: ").strip().lower() == "n":
        return "back"
    arm = Arm(cell, max(args.speed, args.ring_speed), args.tilt_speed, args.ring_acceleration)
    travel = max(grasp[2] + args.ring_lift, grasp[2] + rise + 0.05)
    run = Tilted(arm, frame, args)
    status = "back"
    try:
        above = frame.pose(run.h)
        arm.go([grasp[0], grasp[1], travel, *grasp[3:]])
        arm.go([above[0], above[1], travel, *above[3:]])
        arm.go(above)
        status = run.place(open_width)
    except (CellError, RuntimeError, Spent) as e:
        if arm.state().get("mode") != "ready":
            raise
        print(f"      {e}: out of the teeth; the ring goes back to where it was")
        run.out()
        status = "back"
    finally:
        run.save(kit.size)
    here = arm.tcp()
    arm.go([here[0], here[1], max(here[2], travel), *here[3:]])
    return status


def frame_for(cal, args, ring, grasp, direction, rise, place) -> Frame:
    """Where everything is: the carrier (the photo's, moved by --ring-offset), the planets' tops, the ring as the
    fingers hold it (taken --ring-grip above its bottom), the wrist's turn (the smallest that puts the fingers
    between two planets) and which planet is A (--tilt-first, --tilt-side)."""
    kit = KITS[place["carrier"]["kit"]]
    r_mid = (ring["od"] + ring["id"]) / 4
    now = math.degrees(math.atan2(direction[1], direction[0]))
    yaw = place["carrier"]["yaw"]
    turn = min(((yaw + 45.0 + 90.0 * k - now + 180.0) % 360.0 - 180.0 for k in range(4)), key=abs)
    heading = now + turn  # the fingers, seen from the carrier's axis: between two planets
    side = -1.0 if args.tilt_side == "-" else 1.0
    first = heading + side * (45.0 if args.tilt_first == "near" else 135.0)
    tip = cal.tip_in_base(grasp)
    origin = np.array([*(tip[:2] - r_mid * np.asarray(direction[:2], float)), tip[2] - args.ring_grip])
    along = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    across = np.array([-along[1], along[0]])
    centre = np.array(place["base"][:2], float) + (args.ring_offset[0] * along + args.ring_offset[1] * across) / 1000
    return Frame(
        centre=centre,
        tops=float(origin[2] + rise + GEAR_THICKNESS / 1000),
        R=kit.ring_teeth / 1000,
        outer=max(kit.ring_od, ring["od"] * 1000) / 2000,
        tip=kit.ring_id / 2000,
        a=first,
        arm=np.asarray(grasp[:3], float) - origin,
        quat=np.asarray(grasp[3:], float),
        turn=turn,
        peg=kit.peg_r / 1000,
        planet=kit.gear_d / 2000,
    )


class Tilted:
    """The moves themselves (on the robot through Arm, or on a model of it in the tests)."""

    def __init__(self, arm, frame: Frame, args):
        self.arm, self.frame, self.args = arm, frame, args
        self.h = Hold(depth=-25.0)  # how the ring is held now: level, high over the carrier
        self.moves = 0
        self.log = []
        self.base_level = self.base_tilted = None

    def say(self, line: str) -> None:
        print(f"      {line}")

    def heights(self, h: Hold) -> str:
        return " ".join(f"{n} {z:+5.1f}" for n, z in self.frame.heights(h).items())

    def save(self, kit: int) -> None:
        out = DATA / "try"
        out.mkdir(parents=True, exist_ok=True)
        name = out / f"ring_tilt_{time.strftime('%Y%m%d_%H%M%S')}.json"
        f = self.frame
        name.write_text(
            json.dumps(
                {
                    "kit": kit,
                    "a_deg": f.a,
                    "turn_deg": f.turn,
                    "centre": f.centre.tolist(),
                    "tops": f.tops,
                    "args": {k: v for k, v in vars(self.args).items() if k.startswith(("tilt_", "ring_"))},
                    "moves": self.log,
                },
                indent=1,
                default=float,
            )
        )
        print(f"      (every move: {name})")

    def to(self, h: Hold, limit: float | None = None, speed: float | None = None, why: str = "") -> Move:
        """One move, watched by force (limit N); the hold where it ended (along the way, if stopped) is kept.
        speed: mm/s (None: --tilt-speed)."""
        args = self.args
        if self.moves >= args.tilt_budget:
            raise Spent(f"the {args.tilt_budget} moves allowed are used up")
        if args.until is not None and time.monotonic() > args.until - 40.0:
            raise Spent("the run's time is nearly over (--auto-time)")
        if h.tilt > 0.5 and self.frame.lowest(h) < -GEAR_THICKNESS + 0.5:  # (level, it is meant to reach it)
            raise RuntimeError(f"that would put the ring's edge on the plate ({h.text()})")
        self.moves += 1
        self.base_for(h)
        m = self.arm.guarded(self.frame.pose(h), limit or args.tilt_touch, speed / 1000 if speed else None)
        was = self.h
        self.h = self.between(was, h, m.share) if m.stopped else h
        f = float(np.linalg.norm(m.force))
        print(
            f"        [{self.moves:3d}] {self.h.text()} | {self.heights(self.h)} | "
            + (f"STOPPED {f:.1f} N (z {m.force[2]:+.1f})" if m.stopped else f"free ({f:.1f} N)")
            + (f"  {why}" if why else "")
        )
        self.log.append(
            {
                "hold": asdict(self.h),
                "target": asdict(h),
                "stopped": m.stopped,
                "force": [float(x) for x in m.force],
                "share": m.share,
                "pose": [float(x) for x in m.pose],
                "why": why,
            }
        )
        return m

    @staticmethod
    def between(a: Hold, b: Hold, share: float) -> Hold:
        return Hold(*(x + share * (y - x) for x, y in zip(asdict(a).values(), asdict(b).values())))

    def base_for(self, h: Hold) -> None:
        """Forces are counted from the wrench in the air at about this tilt (taken level and tilted, in between
        in proportion): the gripper's weight reads a little differently as the tool tilts."""
        if self.base_level is None or self.base_tilted is None:
            return
        k = max(0.0, min(1.0, h.tilt / self.args.tilt_angle)) if self.args.tilt_angle else 0.0
        self.arm.base = self.base_level + k * (self.base_tilted - self.base_level)

    def lift(self, h: Hold, why: str) -> Move:
        """Back to h, away from what pressed: the move may start pressed, so its own limit is above that."""
        now = float(np.linalg.norm(self.arm.force()))
        return self.to(h, min(self.args.tilt_push + 4.0, max(2 * self.args.tilt_touch, now + 2.0)), why=why)

    def place(self, open_width: float) -> str:
        args, f = self.args, self.frame
        tilt0 = args.tilt_angle
        time.sleep(0.2)
        self.base_level = self.arm.wrench()  # level, in the air
        self.h = Hold(depth=-12.0, out=args.tilt_out, tilt=tilt0, rock=args.tilt_rock)
        self.arm.go(f.pose(self.h))
        time.sleep(0.2)
        self.base_tilted = self.arm.wrench()  # tilted, in the air
        self.say(
            f"In the air, the wrench's force: level {np.round(self.base_level, 2).tolist()} N, tilted "
            f"{np.round(self.base_tilted, 2).tolist()} N"
        )
        if not args.tilt_no_ref:
            self.top_of_a()
        if args.tilt_manual:
            self.to(
                Hold(depth=-4.0, out=args.tilt_out, tilt=tilt0, rock=args.tilt_rock),
                args.tilt_push,
                10.0,
                "over A, at its teeth",
            )
            return self.manual(open_width)
        if not self.into_a():
            self.lift(replace(self.h, depth=-4.0), "up, out of A's teeth")
            return "back"
        return self.level_and_seat(open_width)

    def top_of_a(self) -> None:
        """A's top felt: the ring tilted towards A, 8 mm into it, so that its wall comes down on A's top. The
        planets' tops are then where that says (all depths are from there)."""
        args, f = self.args, self.frame
        start = Hold(depth=-10.0, out=-8.0, tilt=args.tilt_angle, rock=args.tilt_rock)
        self.to(start, args.tilt_push, speed=10.0, why="over A, its wall over A's top")
        m = self.to(replace(start, depth=12.0), args.tilt_touch, why="down onto A's top")
        if not m.stopped:
            raise RuntimeError("nothing felt over planet A down to 12 mm below where its top should be")
        off = f.over_a(self.h)  # where the ring's bottom met A's top, from the tops expected
        f.tops += off / 1000
        self.h = replace(self.h, depth=self.h.depth + off)
        self.say(f"A's top felt {off:+.1f} mm from where it was expected: heights are from there now")
        self.lift(replace(start, depth=-4.0), "up")

    def into_a(self) -> bool:
        """The ring's low side down between A's teeth, so deep that B and D meet their tops only once it is
        levelled to --tilt-meet: tilted, the ring's footprint is shorter along A's line by R (1 - cos tilt), which
        moves B's and D's teeth sideways in theirs (0.6 mm at 8 deg, 0.2 at 5 deg on the 140 ring), more than the
        teeth leave. Stopped at A's top (teeth on teeth, or the ring too far into A): half a tooth turned, or a
        little further out, and again."""
        args, f = self.args, self.frame
        R = f.R * 1000
        engaged = R * math.sin(math.radians(args.tilt_meet))
        half = 180.0 / round(R)  # half a tooth, deg
        tries = [(0.0, 0.0), (half, 0.0), (0.0, 0.6), (-half, 0.6), (half / 2, 1.2), (0.0, -0.4)]
        for n, (spin, more) in enumerate(tries[: args.tilt_retries + 1]):
            h = Hold(depth=-4.0, out=args.tilt_out + more, tilt=args.tilt_angle, rock=args.tilt_rock, spin=spin)
            if n:
                self.lift(replace(self.h, depth=-4.0), "up, out of A's teeth")
            self.to(h, args.tilt_push, speed=10.0, why="over A" if not n else f"over A again (try {n + 1})")
            time.sleep(0.15)
            self.base_tilted = self.arm.wrench()  # just above A, nothing touched
            m = self.to(replace(h, depth=engaged), why="down into A's teeth")
            if not m.stopped:
                self.say(f"In A's teeth: the pivot {engaged:.1f} mm below A's top")
                return True
            if self.h.depth > 2.5:  # below A's top: in A's teeth, stopped by B or D (the ring hangs to that side)
                self.say(f"In A's teeth {self.h.depth:.1f} mm down, stopped by another planet: levelled from here")
                return True
            self.say(f"Stopped at A's top ({self.h.depth:+.1f} mm): its teeth on A's teeth")
        self.say("A never took the ring")
        return False

    def level_and_seat(self, open_width: float) -> str:
        args, f = self.args, self.frame
        step = args.tilt_step

        def about_a(h: Hold, tilt: float) -> Hold:
            return replace(h, tilt=tilt)

        # 2. about A's side (the pivot): B and D come down into their teeth
        while self.h.tilt > 1e-6:
            hs = f.heights(self.h)
            if max(hs["B"], hs["D"]) <= -args.tilt_bd:
                break
            m = self.to(about_a(self.h, max(0.0, self.h.tilt - step)), why="levelled about A")
            if m.stopped and self.search(self.h, about_a, "B or D") is None:
                raise Spent("nothing tried got the ring past B and D")
        self.say(f"B and D take the ring ({self.heights(self.h)}): levelled about the line through them now")
        # 3. about the line through B and D: A's side up a little, C's down
        while self.h.tilt > 1e-6:
            m = self.to(f.about_line(self.h, max(0.0, self.h.tilt - step)), why="levelled about B-D")
            if m.stopped and self.search(self.h, f.about_line, "C") is None:
                raise Spent("nothing tried got the ring past C")
        return self.seat(open_width)

    def tilt_for(self, h: Hold, name: str, height: float, lowest: bool = False) -> float:
        """The tilt (about A) at which planet `name`'s mesh (lowest: the ring's lowest point over its top) is
        `height` mm above its top, the rest of h kept."""
        f = self.frame

        def z(tilt):
            g = replace(h, tilt=tilt)
            return f.over(g, name) if lowest else f.heights(g)[name]

        lo, hi = 0.0, max(h.tilt, self.args.tilt_angle) + 6.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if z(mid) > height:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    def one_by_one(self, blocked: Hold) -> Hold | None:
        """B and D one at a time, as a hand does: the ring rocked so that one of them is lower than the other, and
        moved until that one takes it: in/out of A's mesh (along B's and D's teeth: their phase changes, how deep
        they are in mesh does not), then, if that found nothing, along A's tangent (--tilt-scan-by: only one of the
        two). Relative to the gear train that A has set, B's teeth are in step where (out + along - rocked) is
        right and D's where (out - along + rocked) is, so the place both take follows from the two. Tilted, the
        ring's footprint is shorter along A's line by R (1 - cos tilt): its middle sits that much nearer A, as if
        it were that much further out; and rocked while tilted, B's and D's teeth both move along by
        R sin(rock) sin(tilt). Both are taken at the tilt where the planet took the ring."""
        args, f = self.args, self.frame
        R = f.R * 1000
        s, wide = args.tilt_scan, args.tilt_wide
        steps = [0.0] + [k * s * sign for k in range(1, int(wide / s) + 1) for sign in (1.0, -1.0)]
        ways = ("out", "along") if args.tilt_scan_by == "both" else (args.tilt_scan_by,)

        def short(tilt):  # the footprint's shortening along A's line at this tilt, mm
            return R * (1.0 - math.cos(math.radians(tilt)))

        def meets(h, name):  # the tilt at which that planet decides: between first touch and its mesh at its top
            return (self.tilt_for(h, name, 0.0, lowest=True) + self.tilt_for(h, name, 0.0)) / 2

        found = {}
        for name, sign in (("B", 1.0), ("D", -1.0)):
            base = replace(blocked, rock=blocked.rock + sign * args.tilt_rock_test)
            high = replace(base, tilt=self.tilt_for(base, name, 1.0, lowest=True))  # the ring 1 mm above it
            low = self.tilt_for(base, name, -1.0)  # its mesh 1 mm below its top: it takes the ring
            meet = meets(base, name)
            self.lift(replace(self.h, tilt=max(self.h.tilt, high.tilt + 0.5)), f"up, to rock {name}'s side down")
            for way in ways:
                for k in steps:
                    if way == "out":
                        spot, what = replace(high, out=high.out + k), f"{k:+.2f} out of A"
                    else:
                        spot, what = replace(high, yaw=high.yaw - math.degrees(k / R)), f"{k:+.2f} along A's tangent"
                    m = self.to(spot, args.tilt_touch, speed=10.0, why=f"{name} alone: {what}")
                    if m.stopped:  # A (or that planet) does not let it go there
                        self.lift(replace(high, tilt=high.tilt + 0.5), "back")
                        continue
                    m = self.to(replace(spot, tilt=low), why=f"down onto {name}")
                    self.lift(spot, "up")
                    if not m.stopped:
                        rocked = R * math.sin(math.radians(base.rock - blocked.rock)) * math.sin(math.radians(meet))
                        found[name] = (spot.out + short(meet), 0.0 if way == "out" else k, rocked)
                        self.say(f"{name} takes the ring {what}")
                        break
                if name in found:
                    break
            if name not in found:
                self.say(f"{name} never took the ring alone ({wide:.1f} mm each way)")
                return None
        (eb, ab, rb), (ed, ad, rd) = found["B"], found["D"]
        along = (eb - ed + ab + ad - rb - rd) / 2  # the ring's axis along A's tangent (towards B), from blocked
        out = (eb + ed + ab - ad - rb + rd) / 2  # how far out of A, as if level
        level = replace(blocked, yaw=blocked.yaw - math.degrees(along / R))
        level = replace(level, out=out - short(max(meets(level, n) for n in "BD")))
        self.say(f"Both: {along:+.2f} mm along A's tangent, {level.out - blocked.out:+.2f} mm out of A")
        high = replace(level, tilt=max(self.tilt_for(level, n, 1.0, lowest=True) for n in "BD"))
        m = self.to(replace(high, tilt=high.tilt + 0.5), args.tilt_touch, speed=10.0, why="there, for B and D both")
        if m.stopped:
            return None
        bd = min(self.tilt_for(level, n, -args.tilt_bd) for n in "BD")
        m = self.to(replace(high, tilt=max(0.0, bd)), why="down onto B and D")
        if m.stopped:
            self.lift(high, "up")
            return None
        return self.h

    def search(self, blocked: Hold, lower, who: str) -> Hold | None:
        """Stopped at `blocked` while lowered by `lower(hold, tilt)`: lifted a little (A still holds it), moved,
        lowered past. Places tried: the ring's axis moved along A's tangent (turned about the pivot) and in/out of
        A's mesh, on a net growing outwards; finer when it is C (B and D then leave the ring little room). The net:
        squares standing on a corner, `grid` apart along each line. B takes the ring where the two moves' sum is
        small, D where their difference is: what both take is a square standing on a corner too, and any such
        square `grid` wide holds a place of the net."""
        args, f = self.args, self.frame
        R = f.R * 1000
        late = who == "C"
        if not late and args.tilt_rock_test > 0:
            found = self.one_by_one(blocked)
            if found is not None:
                return found
            self.say("One by one found nothing: the net of places instead")
        grid, wide = (args.tilt_grid / 2, args.tilt_wide / 2) if late else (args.tilt_grid, args.tilt_wide)
        n = math.ceil(wide / grid)
        spots = [
            (i * grid, j * grid)
            for i in range(-n, n + 1)
            for j in range(-n, n + 1)
            if (i or j) and (i + j) % 2 == 0 and math.hypot(i, j) * grid <= wide + 1e-6
        ]
        spots.sort(key=lambda p: (round(math.hypot(*p), 3), abs(p[1]), p))
        up = math.degrees(math.asin(min(1.0, 1.5 / R)))  # what stopped it 1.5 mm higher (A still holds it)
        lifted = lower(blocked, blocked.tilt + up)
        self.say(
            f"Stopped by {who} at tilt {blocked.tilt:.2f} deg ({self.heights(blocked)}): up to {len(spots)} places "
            f"tried, {grid:.2f} mm apart"
        )
        self.lift(lifted, "up a little")
        for along, out in spots:
            spot = replace(lifted, yaw=lifted.yaw - math.degrees(along / R), out=lifted.out + out)
            m = self.to(spot, args.tilt_touch, speed=10.0, why=f"moved {along:+.2f} along A's tangent, {out:+.2f} out")
            if m.stopped:  # A (or B, D) does not let it move so: back, next
                self.lift(lifted, "back")
                continue
            m = self.to(lower(spot, max(0.0, blocked.tilt - 1.0)), why="lowered past")
            if not m.stopped:
                self.say(f"Past it: {along:+.2f} mm along A's tangent, {out:+.2f} mm out of A")
                return self.h
            self.lift(spot, "up")
        return None

    def seat(self, open_width: float) -> str:
        """Level: pressed down onto the plate, harder a little at a time if it rubs; then the fingers open."""
        args = self.args
        force = args.tilt_seat
        for n in range(4):
            m = self.to(replace(self.h, depth=GEAR_THICKNESS + 0.5), force, why=f"pressed down ({force:.0f} N)")
            if not m.stopped or self.h.depth >= GEAR_THICKNESS - 1.0 or n == 3:
                break
            self.lift(replace(self.h, depth=self.h.depth - 1.0), "up 1 mm")
            turn = (0.15 if n % 2 == 0 else -0.15) * (n // 2 + 1)
            self.to(replace(self.h, yaw=self.h.yaw + turn), args.tilt_seat, speed=5.0, why="turned a hair")
            force = min(args.tilt_push, force + 1.5)
        down = self.h.depth
        held = self.arm.width()
        if held < CLOSED_WIDTH + 0.004:
            raise RuntimeError(f"the ring is no longer in the fingers ({held * 1000:.1f} mm)")
        if down < args.tilt_in:
            raise Spent(f"level, the ring stops {down:.1f} mm down: not in")
        self.say(
            f"IN: level, {down:.1f} mm down between the planets (the plate is at {GEAR_THICKNESS:.0f}). The fingers open"
        )
        self.arm.fingers(open_width, 40.0)
        time.sleep(0.3)
        here = self.arm.tcp()
        self.arm.go([here[0], here[1], here[2] + 0.03, *here[3:]])
        self.arm.fingers(0.0, 15.0)
        if down >= GEAR_THICKNESS - 1.0:
            return "success"
        return f"the ring is in the teeth of all four planets, {down:.1f} mm down (not on the plate)"

    def out(self) -> None:
        """Out of the teeth along the ring's own axis (its teeth slide along themselves), watched by force."""
        n = quat_to_matrix(self.frame.rotation(self.h)) @ Z
        way = max(0.0, self.h.depth) / 1000 + 0.012
        here = self.arm.tcp()
        target = [*(np.asarray(here[:3]) + way * n), *here[3:]]
        now = float(np.linalg.norm(self.arm.force()))
        m = self.arm.guarded(target, max(12.0, now + 4.0), 0.01)
        if m.stopped:
            print(f"      (pulled out with {float(np.linalg.norm(m.force)):.1f} N: stopped; straight up instead)")
        self.h = replace(self.h, depth=self.h.depth - way * 1000 * m.share)

    def manual(self, open_width: float) -> str:
        """The moves typed, from over A (MANUAL)."""
        args = self.args
        print(MANUAL)
        limit, speed, last = args.tilt_touch, args.tilt_speed * 1000, "d"
        keys = {"t": "tilt", "y": "yaw", "r": "rock", "d": "depth", "e": "out", "s": "spin"}
        while True:
            line = ask(f"  tilt [{self.heights(self.h)}]> ").strip().lower().split()
            if not line:
                continue
            if line[0] in ("q", "quit"):
                self.out()
                return "back"
            if line[0] == "p":
                print(
                    f"        {self.h.text()} | {self.heights(self.h)} | force {np.round(self.arm.force(), 2).tolist()} N"
                )
                continue
            if line[0] == "auto":
                return self.level_and_seat(open_width)
            if line[0] == "seat":
                return self.seat(open_width)
            if line[0] == "open":
                if ask("  Open the fingers here, the ring left where it is? yes: ").strip().lower() == "yes":
                    self.arm.fingers(open_width, 40.0)
                    time.sleep(0.3)
                    here = self.arm.tcp()
                    self.arm.go([here[0], here[1], here[2] + 0.03, *here[3:]])
                    self.arm.fingers(0.0, 15.0)
                    return f"let go by hand, {self.h.depth:.1f} mm down ({self.h.text()})"
                continue
            try:
                key, value = (last, float(line[0])) if len(line) == 1 else (line[0], float(line[1]))
            except ValueError:
                print("        ?  (p: where it is; q: out)")
                continue
            if key == "f":
                limit = value
                continue
            if key == "v":
                speed = value
                continue
            if key not in keys:
                print("        ?  (p: where it is; q: out)")
                continue
            last = key
            name = keys[key]
            try:
                self.to(replace(self.h, **{name: getattr(self.h, name) + value}), limit, speed, f"{name} {value:+g}")
            except RuntimeError as e:
                print(f"        not done: {e}")
