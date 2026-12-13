"""The ring onto the four planets: how its place is found by touch, and thousands of simulated tries of it.

python scripts/ring_search.py                # every case simulated, in parallel: all must pass (a few minutes)
python scripts/ring_search.py --one 3        # one simulated try (seed 3), printed as the robot prints it, with the truth
python scripts/ring_search.py --case robot   # only the cases whose name has "robot" in it (--one takes it too)
python scripts/ring_search.py --optimise     # settings of the search compared, the best written to
                                             # data/ring_policy.json (try_pipeline.py reads it if it is there)
python scripts/ring_search.py --trials 3000  # more tries per case

What the robot showed (13 December, black 140 kit: 46 touches, not in), and what follows from it.
- The ring does not hang level in the fingers: about 2 deg low across from them, and several degrees to one side.
  The planets' tops were 3 mm lower than computed. So no height computed from the geometry can be trusted: the
  search then looked 3 mm below where it expected a planet's teeth, found nothing, and took that for a fit.
  Now every height that matters is felt first, on a place that cannot let the ring pass.
- A planet alone takes the ring at most turns: the gear train turns to let the teeth in. "The turn at which a
  planet takes the ring" is therefore no measurement. All four together do not take it: the ring's axis was
  2 mm or more from the carrier's. That, the axis, is what has to be measured, and it can be:
- pushed sideways into a planet, the ring's teeth meet the planet's body (tips on roots): it stops whatever
  the turn. How far it can be pushed and still go down is a hard edge, the same for all four planets.

What the second run showed (13 December, 169 touches, not in), and what was changed for it.
- The grip is far softer than was simulated, and not the same twice: a stop on a far planet reads 3 to 5 mm
  differently when felt again (1 to 2 mm on a near one), pressed with 4 N instead of 2 the far side gives 1.6 mm,
  and level the ring stops 2.5 mm above the tops computed from the tilted touches. The search took each of
  these for an error and began again, and never got to step 4. Now none of them stops it: readings are put
  together over the rounds, a pair of planets that says something impossible is left out (the near planet
  alone, with the depth the teeth have), and "in" is judged from where the ring, level, was really stopped.
- The ring was several mm off the carrier's axis (the old detector's box). Edges are looked for 8 mm each way.
What the third run showed (green 130 kit): pressed with 4 N on a far planet, the ring turned about 4 deg in
the fingers (the far side up: it is the torque about the fingers that the grip does not hold). So the ring is
not pressed on a far planet to feel what the grip gives (1 mm per N is assumed), a touch is never more than
3 N, and level the near side leads by 2 deg, so that what the 4 N press meets first is near the fingers. Teeth
that need more than that to slide in are the price: those cases below pass less often than before.
What the fourth run showed (green 130, refined calibration): the same tilted touch, felt again, reads up to 2.5
mm differently on the near planets too: lifted and lowered, the ring settles a little differently in the fingers
each time. Readings are put together over the rounds; a level touch that is stopped right where it began
(the ring hangs lower than it did, e.g. turned by a press) has how the ring hangs felt again before going on;
and before the fingers open, the ring is lifted 2 mm and lowered again as a new touch: only a ring that
is in the teeth comes down as low again.

The search (fit_ring). The fingers hold the ring between two planets ("near"), two are across ("far"). Positions
are in mm from where the photo says the carrier's axis is: `r` towards the fingers, `t` across.
1. How it hangs. Tilted 7 deg towards one planet and pushed 8 mm into it, the ring's wall is over that planet:
   it must stop there. The four heights (one per planet) say how the ring hangs (two opposite planets: the same
   height if it is level along their line) and where the planets' tops are. The tool leans to make up for it,
   and the four are felt again, up to three rounds; the rounds after the first count together. Then, level, its
   wall over a far planet: where it stops there (the tilted touches say it lower than it is).
2. Each planet's edge. Tilted towards one planet, only that planet can stop the ring. Between a place where it
   goes down 3.5 mm between that planet's teeth and one where it does not, the place is halved until the edge is
   known to 0.4 mm. A "no" is believed only after three turns a third of a tooth apart (a tooth on a tooth also
   stops it); the ring is lifted clear before every move.
3. The axis. Two opposite planets' edges are as far from the true axis: their middle is the axis along that
   line, however deep the edge itself is. If the depth they give is none the teeth can have, the far planet is
   not believed: the near one's edge, with the depth the other pair gives or the teeth's own.
4. There, level, the near side two degrees ahead, down between all four and to the plate. If not at once: the
   places around it on a net that gets denser, out to 2.5 mm, each at two turns; where the teeth rub, pressed
   harder without lifting out. "In" is only said well below what the grip gives; then levelled and worked
   down to the plate, and it stays "in" only if it never comes back up.
If the ring is not in: all of it once more from how it hangs, up to four times and 360 touches in all, with 1 N
more on the touches (never more than 3) and on the press (teeth that did not let the ring's in). A pass whose axis no pair of
planets agrees on tries only a few places before the next. The fingers are never opened unless the ring is
between the teeth of all four.
The same code runs on the robot (try_pipeline.py gives `probe` the arm) and here (`probe` is a model).

The model (Bench): the ring's bottom (teeth, then wall) over each planet's top (teeth, then body), as circles;
where teeth are over teeth, the ring passes if a common turn of the train exists for the planets already in and
this one (backlash, wider out of mesh, 20 deg flanks), the first ones turning the train by up to a share of a
tooth. Unknown to the search: the axis error, how the ring hangs (both ways), the tops' height, the backlash,
how willingly the train turns, the planets' angle and play, how soft the grip is (a far contact reads lower,
and not the same twice), noise on every height, stops that are none, teeth that rub, teeth that need force to let the first in, the ring
creeping in the fingers or turning in them when pressed hard, the carrier sliding under the touches or pushed
once. A geometric model, not a physics engine: it shows that the search is complete and how long it takes under
each of these, not that the real teeth behave like it. Starting a touch below a contact counts as a failure
("crash"), and so does saying "in" when the ring is not.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

PITCH = 2.0 * math.pi  # one tooth at the pitch circle, mm (module 2)
TAN20 = math.tan(math.radians(20.0))
S45 = math.sqrt(0.5)
PLANETS = (-45.0, 45.0, 135.0, -135.0)  # where the planets are, deg from the fingers' direction: near, near, far, far
NAMES = ("near, -t side", "near, +t side", "far, +t side", "far, -t side")
POLICY_FILE = Path(__file__).resolve().parents[1] / "data" / "ring_policy.json"
PROBE_S = 3.2  # seconds a touch takes on the robot (lift clear, move, tare, slow descent), for the time estimates


@dataclass(frozen=True)
class Gear:
    """What the search needs of a kit, mm."""

    R: float  # the ring's pitch radius
    tip: float  # ... the tips of its teeth
    outer: float  # ... its outside
    peg: float  # the planets' axes from the carrier's
    planet: float  # a planet's tip radius
    depth: float = 16.0  # the ring's and the planets' thickness

    @classmethod
    def of(cls, ring_teeth: int, ring_id: float, peg_r: float, gear_d: float, ring_od: float | None = None) -> Gear:
        return cls(float(ring_teeth), ring_id / 2.0, (ring_od or ring_id + 24.0) / 2.0, float(peg_r), gear_d / 2.0)

    @property
    def root(self) -> float:  # the bottom of the ring's tooth gaps: its wall begins here
        return self.R + 2.5

    @property
    def body(self) -> float:  # a planet below its teeth
        return self.planet - 4.3

    @property
    def lens(self) -> float:  # half the angle over which a planet's teeth and the ring's overlap, deg
        tip, g = self.tip, self.planet
        return math.degrees(math.acos((tip * tip + self.peg * self.peg - g * g) / (2.0 * tip * self.peg)))

    @property
    def near(self) -> float:  # the ring's bottom at the near planets, below its middle, per unit of sin(lean)
        return self.R * math.cos(math.radians(45.0 - self.lens))

    @property
    def far(self) -> float:  # the same at the far planets' nearest teeth, above its middle
        return self.R * math.cos(math.radians(45.0 + self.lens))


GEARS = {
    130: Gear.of(57, 110.0, 38.0, 41.2, 130.0),
    140: Gear.of(60, 116.0, 40.0, 43.0, 140.0),
    150: Gear.of(66, 128.0, 44.0, 47.0, 149.0),
    160: Gear.of(72, 140.0, 48.0, 51.0, 160.0),
}


@dataclass(frozen=True)
class Policy:
    """The settings of the search. The defaults are what --optimise found best over the cases below."""

    tilt1: float = 7.0  # the ring is tilted this much towards one planet to try it alone, deg
    under: float = 8.0  # how it hangs: the ring pushed this far into a planet, its wall over it, mm
    level: float = 0.6  # ... the four heights felt again until they say less than this, deg
    rounds: int = 3  # ... at most this often (readings that differ each time: the later rounds together)
    margin: float = 0.8  # where a planet's edge is looked for first: this far into mesh, mm
    res: float = 0.4  # an edge is halved down to this, mm
    turns: int = 3  # a "no" is believed after this many turns, evenly over a tooth
    out: float = 8.0  # an edge is not looked for further out of mesh than this, mm
    grid: float = 0.25  # level: the places tried around the axis found end up this far apart, mm
    wide: float = 2.5  # ... out to this far from it, mm
    tries: int = 2  # ... each at this many turns
    lead: float = 2.0  # ... the near side this much ahead, deg (the near planets set the train, the far follow)
    touch: float = 2.0  # a touch is this force, N
    seat: float = 4.0  # working the ring down once it is in the teeth: from this force, N
    push: float = 8.0  # ... up to this
    lift: float = 2.5  # a touch starts this far above the highest the ring can be stopped there, mm
    drop: float = 3.5  # tilted: a yes is looked for down to this below where a no stops, mm
    sink: float = 6.0  # level: a yes is the ring this far down between the planets, mm
    above: float = 24.0  # the first touches start this far above where the planets' tops are expected, mm
    below: float = 15.0  # ... and give up this far below (13 December: a ring hanging 5 deg met them 9 lower)
    recheck: int = 12  # ... after so many places, the planets' tops are felt again (is the ring held as before?)
    sense: float = 0.25  # a planet that takes the ring less far into mesh than this is not believed, mm
    deepest: float = 1.8  # ... nor one that takes it further than this
    give: float = 1.0  # what the grip is taken to give when a far planet stops the ring, mm per N
    feel_give: bool = False  # ... or felt: pressed there with `seat` (on the robot that press turned the ring)
    press: int = 999  # level: a ring stopped below the near planets' tops is pressed with `seat` at so many places
    relevel: bool = False  # ... and after a press that did not get it in, how it hangs is felt again
    twice: bool = False  # tilted, a planet that takes the ring is believed only if it does so twice running
    cap: float = 99.0  # ... and never further into mesh than `deepest` plus this, mm (the teeth's tips on its roots)
    photo: bool = False  # the axis as the photo says, no edges felt: only the level net around it
    firm: float = 3.0  # a touch is never more than this, N (more turns the ring in the fingers on a far planet)
    slack: float = 0.9  # tilted: a yes is the ring within this of as far down as it is let, mm
    passes: int = 4  # if the ring is not in after all that: all of it once more, so many times in all
    early: int = 45  # ... and in all but the last of them, level, no more than so many places are tried
    budget: int = 360  # touches in all

    @classmethod
    def load(cls, path: Path = POLICY_FILE) -> Policy:
        if not path.exists():
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in json.loads(path.read_text()).items() if k in known})


@dataclass
class Fit:
    status: str  # "seated", "in" (in the teeth of all four, not down on the plate), or which step failed
    height: float = 0.0  # the ring's bottom above the planets' tops at the end, mm (negative: between them)
    top: float = 0.0  # where the planets' tops were felt, in the heights `probe` uses, mm
    touches: int = 0
    r: float = 0.0  # where the carrier's axis was found, mm from where the photo said
    t: float = 0.0
    lean: float = 0.0  # what the tool leans to hold the ring level, deg (fingers' side low, +t side low)
    side: float = 0.0
    margin: float = 0.0  # how far into a planet the ring can be pushed and still pass, mm
    odd: float = 0.0  # by how much the two pairs of planets disagree on that, mm
    soft: float = 0.0  # how much the grip gives when a far planet stops the ring, mm per N
    place: int = 0  # level, the place at which the ring went in (0: the axis found, then further and further)
    pose: tuple = ()  # (r, t, turn in deg, lean, side) of the last touch


class _Spent(Exception):
    """The touches allowed are used up. A probe may raise it too, with its reason (its time is over): the search
    ends there as it does when the touches are used up."""


Spent = _Spent


class _Again(Exception):
    """What was felt makes no sense (the ring turned in the fingers, a stop that was none): all of it once more."""

    def __init__(self, why: str, moved: bool = False):
        super().__init__(why)
        self.moved = moved  # pressed hard, the ring turned in the fingers: not pressed hard again


def wrap(v: float) -> float:
    """A turn and a turn plus one tooth are the same: brought to within half a tooth of zero."""
    return (v + PITCH / 2) % PITCH - PITCH / 2


def fit_ring(probe, gear: Gear, pol: Policy, say=print) -> Fit:
    """The search described above.
    probe(r, t, turn, lean, side, top, floor, force, on) -> (height, stopped): the held ring is brought to r, t
    (mm), turned `turn` deg about its axis, tilted so that the fingers' side is `lean` deg low and the +t side
    `side` deg low, its bottom's middle `top` mm above where the planets' tops are expected; then it is lowered
    until `force` N is felt or `floor` is reached. Returns the height it reached and whether the force stopped
    it. on: the touch goes on where the last one ended (the same place and turn, from about the height it stopped
    at: pressed harder, or levelled between the teeth), without lifting the ring clear first.
    A touch is never started lower than the ring can be stopped at that place."""
    fit = Fit("reference")
    mind = {"gently": False, "feel": pol.touch, "seat": pol.seat}  # what a pass learns for the next ones
    try:
        for left in range(pol.passes - 1, -1, -1):
            try:
                _fit(probe, gear, pol, say, fit, mind, pol.early if left else 0)
            except _Again as why:
                mind["gently"] = mind["gently"] or why.moved
                say(f"      Touch {fit.touches}: {why}")
            if fit.status in ("seated", "in") or not left:
                break
            if fit.status == "level":  # the axis found was not it, or teeth that did not let the ring's in
                mind["feel"] = min(pol.seat, pol.firm, mind["feel"] + 1.0)
                mind["seat"] = min(pol.push - 2.0, mind["seat"] + 1.0)
            say(
                f"      Touch {fit.touches}: all of it once more, from how the ring hangs, touches with {mind['feel']:.0f} N"
            )
    except _Spent as why:
        reason = why.args[0] if why.args else f"the {pol.budget} touches allowed are used up"
        say(f"      Touch {fit.touches}: {reason} ({fit.status})")
    return fit


def _fit(probe, gear: Gear, pol: Policy, say, fit: Fit, mind: dict, few: int) -> None:
    """One pass of the search. mind: what the passes before learnt (gently: a ring that may be stopped is not
    pressed hard; feel: the force of a touch). few: level, no more than so many places are tried (0: as many as
    the touches allow)."""
    fit.status = "reference"
    tau = pol.tilt1
    sin_t, cos_t = math.sin(math.radians(tau)), math.cos(math.radians(tau))
    ways = [(math.cos(math.radians(b)), math.sin(math.radians(b))) for b in PLANETS]
    comp = [0.0, 0.0]  # what the tool leans (fingers' side low, +t side low) so that the ring is level
    feel = mind["feel"]  # the force of a touch (more, if the planets' teeth do not let the ring's in with less)
    seat = mind["seat"]  # ... and of the press on a ring that is below the planets' tops, level

    def touch(r, t, v, lean, side, top, floor, force, resting=False):
        """One touch. resting: it begins where the last one ended, on what stopped it or between the teeth.
        Otherwise a stop right where it began is not believed (nothing can be there): felt once more."""
        for _ in range(2):
            if fit.touches >= pol.budget:
                raise _Spent
            fit.touches += 1
            fit.pose = (r, t, math.degrees(wrap(v) / gear.R), lean, side)
            h, hit = probe(*fit.pose, top, floor, force, resting)
            if resting or not hit or h < top - 0.8:
                break
        return h, hit

    def tilted(i, x, v, top, floor):
        """A touch with the ring tilted towards planet i and x mm out of mesh there (negative: pushed into it)."""
        c, s = ways[i]
        return touch(x * c, x * s, v, tau * c + comp[0], tau * s + comp[1], top, floor, feel)

    # 1. how the ring hangs, and the planets' tops: the ring's wall on each planet in turn
    reach = min(gear.outer, gear.peg + gear.planet + pol.under)  # where on the ring a planet pushed under it ends
    high = [0.0] * 4

    def wall():  # where the ring's wall stops on a planet once the ring is level
        return fit.top + reach * sin_t

    def hangs(start, rounds, keep=False):
        """The ring's wall on each planet in turn, the tool leaning further until the four heights agree. Returns
        how far from level the ring was found at first, deg (None: a planet was not felt). keep: only that."""
        found, said = None, []  # said: what each round says the ring hangs with the tool level, and the tops
        for _ in range(rounds):
            for i in (0, 2, 1, 3):
                hit = False
                if start < pol.above:
                    high[i], hit = tilted(i, -pol.under, 0.0, start, wall() - 5.0)
                if not hit:
                    high[i], hit = tilted(i, -pol.under, 0.0, pol.above, -pol.below)
                if not hit:
                    say(
                        f"      Touch {fit.touches}: nothing felt over the planet ({NAMES[i]}) down to {-pol.below:.0f} mm"
                    )
                    return None
            e0, e1 = (
                math.degrees(math.asin(max(-0.5, min(0.5, (high[a] - high[b]) / (2 * reach * cos_t)))))
                for a, b in ((0, 2), (1, 3))
            )
            lean, side = (e0 + e1) * S45, (e1 - e0) * S45
            heights = ", ".join(f"{h:+.1f}" for h in high)
            twisted = abs(high[0] + high[2] - high[1] - high[3]) / 2  # a flat ring on flat tops: none of this
            if math.hypot(lean, side) > 9.0 or twisted > 2.0:  # no ring hangs like that: a stop that was none
                say(
                    f"      Touch {fit.touches}: the ring's wall stops on the four planets at {heights} mm: not believed"
                )
                start = pol.above
                continue
            if found is None:
                found = max(abs(e0), abs(e1))
            if keep:
                return found
            # readings that are not the same twice (a soft grip): the rounds after the first one, together
            said.append((lean - comp[0], side - comp[1], sum(high) / 4 - reach * sin_t))
            use = said[1:] or said
            fit.top = sum(u[2] for u in use) / len(use)
            lean, side = (sum(u[k] for u in use) / len(use) + comp[k] for k in (0, 1))
            comp[0], comp[1] = comp[0] - lean, comp[1] - side
            fit.lean, fit.side = comp
            # leaning that much differently, no planet stops it higher than the highest did, plus this
            start = max(high) + reach * math.sin(math.radians(math.hypot(lean, side))) + 3.0 + fit.soft * feel
            say(
                f"      Touch {fit.touches}: the ring's wall stops on the four planets at {heights} mm: it hangs "
                f"{lean:+.1f} deg towards the fingers and {side:+.1f} deg towards +t more than the tool leans; the "
                f"planets' tops are at {fit.top:+.1f} mm. The tool now leans {comp[0]:+.1f} and {comp[1]:+.1f} deg"
            )
            if max(abs(e0), abs(e1)) <= pol.level:
                return found
        say(f"      (after {rounds} rounds the four heights still differ: going on with these)")
        return found

    hardest = seat  # the most a ring that may be stopped is pressed with (more, if the grip proves stiff)
    level = [None]  # where the ring, level, was stopped by the planets' tops

    def level_on(i, top):
        """Level, the ring's wall over planet i: where it stops (None: nowhere near the planets' tops)."""
        c, s = ways[i]
        at = (-pol.under * c, -pol.under * s, 0.0, comp[0], comp[1])
        h, hit = touch(*at, top, fit.top - 4.0, feel)
        return at, h if hit and abs(h - fit.top) <= 3.0 else None, h

    def check():
        """The planets' tops felt once more, the ring level, its wall over a far planet: it must stop where step 1
        says. Then pressed harder there: how much the grip gives (a ring that is stopped must not look like one
        that goes down), and whether the ring is still held the same after it."""
        nonlocal hardest
        above = fit.top + gear.outer * math.sin(math.radians(1.5)) + 3.0
        at, h, felt = level_on(2, above)
        if h is None:
            h = felt
        low, told = h, f"it gave {fit.soft:.2f} mm per N when pressed"
        if not pol.feel_give:
            fit.soft, told = pol.give, f"the grip is taken to give {pol.give:.1f} mm per N"
        elif feel < seat:
            low, _ = touch(*at, h, fit.top - pol.sink, seat, resting=True)
            fit.soft = max(0.0, h - low) / (seat - feel)
            told = f"with {seat:.0f} N instead of {feel:.0f} it gives {h - low:.1f} mm"
        # pressed harder only if the grip is stiff enough for that to tell a ring that is stopped from one going in
        hardest = max(seat, min(pol.push, math.floor((gear.depth - 8.5) / (fit.soft + 0.15))))
        level[0] = h
        say(
            f"      Touch {fit.touches}: level, the ring stops at {h:+.1f} mm (the planets' tops: {fit.top:+.1f}); {told}"
        )
        return True

    if hangs(pol.above, pol.rounds) is None:
        return
    check()
    top = fit.top

    # 2. each planet's edge: how far into it the ring can be pushed and still go down between its teeth
    fit.status = "edges"
    teeth = top + (gear.tip + 2.0) * sin_t  # where a tooth on a tooth stops the ring
    free = (gear.tip + 2.0) * sin_t - gear.root * sin_t * math.sin(math.radians(gear.lens)) - 0.8
    drop = min(pol.drop, free)  # further down the planets next to this one would be touched
    seen = [{} for _ in PLANETS]
    stops = [{-pol.under: max(wall(), h)} for h in high]  # per planet: where it was pushed to: where it stopped
    turn_in = [0.0] * 4  # the turn at which each planet last took the ring
    last_in = None  # (planet, r, t, turn) of the last time a planet took it: the train is turned to that

    def enters(i, x):
        nonlocal last_in
        key = round(x, 2)
        if x < -(pol.deepest + pol.cap):  # tips on roots: no ring passes there, whatever is felt
            return False
        if key not in seen[i]:
            seen[i][key] = False
            # the ring cannot be stopped higher here than at the nearest place where it was pushed further into
            # this planet (a soft grip reads a stop lower than the first contact: hence the highest felt there)
            start = stops[i][max(xb for xb in stops[i] if xb <= x + 1e-9)] + pol.lift + fit.soft * feel
            # where this planet's teeth stop the ring: from where this planet itself stopped the ring's wall (the
            # grip gives the same there), and from all four
            here = (teeth + high[i] - (reach - gear.tip - 2.0) * sin_t) / 2
            for k in range(pol.turns):
                v = turn_in[i] + PITCH * k / pol.turns
                h, _ = tilted(i, x, v, max(start, here + pol.lift), here - drop)
                if h <= here - drop + pol.slack and pol.twice:
                    h, _ = tilted(i, x, v, max(start, here + pol.lift), here - drop)
                if h <= here - drop + pol.slack:
                    seen[i][key], turn_in[i] = True, wrap(v)
                    last_in = (i, x * ways[i][0], x * ways[i][1], wrap(v))
                    break
                stops[i][x] = max(h, stops[i].get(x, h))
        return seen[i][key]

    def edge(i, guess, spread):
        lo, hi, x = -pol.under, None, max(guess + spread, -pol.under + 1.0)
        while hi is None:  # a place where it goes in ...
            if x > pol.out:
                return None
            if enters(i, x):
                hi = x
            else:
                lo, x = x, x + 2 * spread
        if hi <= -pol.under + 1.0:  # its wall over the planet, and not stopped: nothing to be learnt here
            return None
        x = hi - 2 * spread
        while x > lo + pol.res:  # ... one where it does not ...
            if enters(i, x):
                hi, x = x, x - 2 * spread
            else:
                lo = x
        while hi - lo > pol.res:  # ... and halved between them
            mid = (lo + hi) / 2
            if enters(i, mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    def report(i, x):
        if x is None:
            say(f"      Touch {fit.touches}: the planet ({NAMES[i]}) never takes the ring, up to {pol.out:.0f} mm out")
        else:
            say(f"      Touch {fit.touches}: the planet ({NAMES[i]}) takes the ring up to {-x:+.2f} mm into mesh")

    def edges():
        x = [None] * 4
        x[0] = edge(0, -pol.margin, 1.5)
        report(0, x[0])
        x[2] = edge(2, -pol.margin if x[0] is None else -2 * pol.margin - x[0], 1.5 if x[0] is None else 0.9)
        report(2, x[2])
        first = None if None in (x[0], x[2]) else -(x[0] + x[2]) / 2
        guess = pol.margin if first is None else first
        x[1] = edge(1, -guess, 1.5)
        report(1, x[1])
        sure = x[1] is not None and first is not None
        x[3] = edge(3, -guess if x[1] is None else -2 * guess - x[1], 0.5 if sure else 1.5 if x[1] is None else 0.9)
        report(3, x[3])
        return x, {a: -(x[a] + x[b]) / 2 for a, b in ((0, 2), (1, 3)) if None not in (x[a], x[b])}

    # 3. the axis: in the middle between two opposite planets' edges
    x, depths = ([None] * 4, {}) if pol.photo else edges()
    # teeth's tips on the others' roots stop the ring about 1 mm into mesh, the same at all four planets. A pair
    # of opposite planets that says otherwise: the far one is not believed (the ring is held by its near side:
    # what the far side feels is soft), the near one with the depth the others give, or the teeth's own
    good = [d for d in depths.values() if pol.sense <= d <= pol.deepest]
    depth = sum(good) / len(good) if good else pol.margin
    fit.odd = abs(good[0] - good[1]) if len(good) == 2 else 0.0

    def between(near, far):
        d = depths.get(near)
        if d is not None and pol.sense <= d <= pol.deepest:
            return (x[far] - x[near]) / 2
        if x[near] is not None:
            return -depth - x[near]
        return 0.0 if x[far] is None else depth + x[far]  # (neither: as the photo says, along this line)

    if (
        not pol.photo and sum(v is None for v in x) >= 2 and feel < min(seat, pol.firm) and few
    ):  # teeth that do not let the ring's in with this
        mind["feel"] = feel + 1.0
        raise _Again(f"two planets or more never took the ring: touches now with {feel + 1:.0f} N")
    a, b = between(0, 2), between(1, 3)
    r0, t0 = -(a + b) * S45, (a - b) * S45
    fit.r, fit.t, fit.margin = r0, t0, depth
    say(
        f"      The carrier's axis is {r0:+.2f} mm along r and {t0:+.2f} mm along t from where the photo said. A planet "
        f"takes the ring up to {depth:.2f} mm into mesh"
        + (f" (the two pairs of planets differ by {fit.odd:.2f} mm on that)" if len(good) == 2 else "")
        + (
            ""
            if len(good) == 2
            else f" ({2 - len(good)} of the two pairs of planets not believed: the near planet alone)"
        )
    )

    # 4. level there, the near side a little ahead: down between all four
    fit.status = "level"
    ahead = gear.near * math.sin(math.radians(pol.lead))  # the near planets are met this much above the tops
    behind = gear.far * math.sin(math.radians(pol.lead))  # ... the far ones this much below
    # level, the ring was stopped at level[0]: begun above the higher of that and the tops felt tilted, and "in"
    # only well below the lower, and below what the grip gives when a ring stopped on the far planets is pressed
    felt = top if level[0] is None else level[0]
    start = max(top, felt) + gear.outer * math.sin(math.radians(pol.lead + 1.0)) + 1.0
    top = min(top, felt)
    sink = min(max(pol.sink, fit.soft * (hardest - feel) + behind + 2.5), gear.depth - 4.0)
    deep, plate = top - sink + 0.3, top - gear.depth

    pressed = False  # a ring that was stopped has been pressed hard

    moved = [0]  # how often the ring was found hanging differently, level

    def goes_in(r, t, v, may=True):
        """The height the ring reaches if all four planets take it there, else None."""
        nonlocal pressed, start
        at = (r, t, v, comp[0] + pol.lead, comp[1])
        h, hit = touch(*at, start, top - sink, feel)
        if hit and h >= start - 0.8 and moved[0] < 6:  # stopped where it began: it hangs lower than it did
            moved[0] += 1
            say(f"      Touch {fit.touches}: level, the ring is stopped where the touch began: how it hangs, again")
            if hangs(max(high) + 6.0 + fit.soft * feel, 1) is None:
                raise _Again("a planet was not felt where it was")
            start = max(start, fit.top + gear.outer * math.sin(math.radians(pol.lead + 1.0)) + 1.0)
            at = (r, t, v, comp[0] + pol.lead, comp[1])
            h, hit = touch(*at, start, top - sink, feel)
        if deep < h <= top + ahead - 0.45 and feel < seat and may:  # below the near planets' tops and stopped
            was = h  # teeth that rub? harder, from where it is
            h, _ = touch(*at, h, top - sink, seat, resting=True)
            pressed = pressed or (pol.relevel and h > deep)
            # stopped on the far planets it would only give as the grip gives, and be about `behind` below the
            # tops: further than that, it slides between teeth. Then harder still
            slides = h <= was - fit.soft * (seat - feel) - 0.6 or h <= top - behind - fit.soft * seat - 1.0
            if h > deep and slides and hardest > seat:
                pressed = True
                h, _ = touch(*at, h, top - sink, hardest, resting=True)
        return h if h <= deep else None

    def turn_for(r, t):
        if last_in is None:
            return 0.0
        i, ri, ti, v = last_in  # the train is turned to the ring as it was then
        return v + (-(ri - r) * ways[i][1] + (ti - t) * ways[i][0])

    def net():
        """Places around the axis found: a net of squares standing on a corner (the ring passes where the two
        coordinates' errors together are small, not each alone), half a millimetre apart out to `wide`; the
        places between them come 0.8 mm later, and close to the axis the net is twice as dense again."""
        fine, n = pol.grid / 2, int(pol.wide / pol.grid * 2) + 2
        spots = []
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                dr, dt = fine * (i + j), fine * (i - j)
                rho = math.hypot(dr, dt)
                rank = 0 if i % 4 == 0 and j % 4 == 0 else 1 if i % 2 == 0 and j % 2 == 0 else 2
                if rho <= (pol.wide, pol.wide, 2 * pol.grid)[rank] + 1e-6:
                    spots.append((rho + (0.0, 0.8, 1.6)[rank], dr, dt))
        return [(dr, dt) for _, dr, dt in sorted(spots)]

    places = net()
    if few:  # an axis that no pair of opposite planets agrees on: not many places tried around it
        places = places[: few if pol.photo else min(few, (12, 30, few)[len(good)])]
    for k, (dr, dt) in enumerate(places):
        if k and k % pol.recheck == 0 and level_on(k // pol.recheck % 4, top + 4.5)[1] is None:
            raise _Again("the ring is no longer held as it was felt")
        r, t = r0 + dr, t0 + dt
        tries = pol.tries + (k < 3)
        for j in range(tries):
            v = turn_for(r, t) + PITCH * (j + 0.5 * (k % 2)) / tries
            h = goes_in(r, t, v, k < pol.press)
            if h is None:
                if pressed:  # pressed and not in: is it still held the same?
                    pressed = False
                    turned = hangs(max(high) + 6.0 + fit.soft * feel, 1, keep=not pol.relevel)
                    if turned is None or (turned > 2 * pol.level and not pol.relevel):
                        raise _Again("pressed, the ring turned in the fingers: it is not pressed that hard again", True)
                continue
            fit.place = k
            say(
                f"      Touch {fit.touches}: all four planets take the ring, {math.hypot(dr, dt):.2f} mm from the "
                f"axis found: down {top - h:.1f} mm"
            )

            def sure(h, r=r, t=t, v=v):
                """Lifted 2 mm (still deep in the teeth) and lowered again as a new touch: a ring that only hung
                low (it settles differently each time) comes down higher now, one in the teeth as low again."""
                again, _ = touch(r, t, v, comp[0], comp[1], h + 2.0, plate - 0.5, seat)
                if again <= deep - 1.0:
                    return True
                say(f"      Touch {fit.touches}: felt again, it is at {top - again:.1f} mm down: it was not in")
                return False

            lows = []  # level now, and to the plate; if the teeth rub, a little harder each time
            for step in range(8):
                press = min(seat + step, pol.push)
                h, _ = touch(r, t, v, comp[0], comp[1], h + (1.5 if step else 0.0), plate - 0.5, press, resting=True)
                lows.append(h)
                if h > deep + 1.0:
                    break
                if h <= plate + 2.5:
                    if not sure(h):
                        break
                    fit.r, fit.t, fit.height, fit.status = r, t, h - top, "seated"
                    return
                say(f"      Worked down with {press:.0f} N: {top - h:.1f} mm of {gear.depth:.0f}")
            # not on the plate: in only if, level, it never came back up and was well down every time at the end
            if len(lows) == 8 and max(lows[-3:]) <= deep - 1.0 and sure(h):
                fit.r, fit.t, fit.height, fit.status = r, t, h - top, "in"
                return
            say(f"      Touch {fit.touches}: level, it is at {top - h:.1f} mm down: it was not in. Going on")
    say(f"      Touch {fit.touches}: all four planets together did not take the ring at {len(places)} places")


class Bench:
    """A carrier with its planets and sun, and a ring held over it: what a touch would give."""

    def __init__(
        self,
        gear: Gear,
        rng: random.Random,
        centre=2.5,  # the ring's axis is up to this far from the carrier's, mm
        hang=3.0,  # the ring hangs up to this much in the fingers, each way, deg
        height=4.0,  # the planets' tops are up to this far from where expected, mm
        slack=(0.15, 0.6),  # half the backlash in mesh, with what the rounded edges forgive, mm
        cam=(0.5, 0.9),  # the share of a tooth over which the first teeth in turn the train to themselves
        yaw=2.0,  # the planets are not where the photo says, deg (standard deviation)
        noise=0.2,  # on every height felt, mm
        soft=0.8,  # the grip gives: a stop on a far planet reads up to this much too low at 2 N, mm
        rub=4.0,  # the force the teeth of all four planets need to slide into each other, N, up to
        slip=0.01,  # the ring turns this much in the fingers at each stop, deg
        creep=0.0,  # ... and slides this much, mm
        nudge=0.05,  # the train turns this much each time the ring is lifted out, mm
        ghost=0.0,  # the share of touches stopped by nothing (a force that was none)
        far=0.2,  # tilted towards a far planet the ring gives sideways up to this, mm
        slide=0.0,  # stopped by a planet's teeth, the carrier slides away on the table by up to this, mm
        first=0.0,  # the force the first teeth need to turn the train to themselves, N, up to
        twist=0.0,  # pressed with 5 N or more on what stops it, the ring turns in the fingers by up to this, deg
        knock=0.0,  # once, at some touch, the carrier is pushed this far, mm
        tender=0.0,  # a press of this many N at the far planets (less nearer the fingers: it is the torque) turns the
        # ring in the fingers, the pressed side up, by up to `twist` (0: any press of 5 N, either way)
        wobble=0.0,  # at each touch the ring hangs up to this much differently, each way, and back (a pivot), deg
        unsure=0.0,  # the same stop, felt again, reads up to this much higher or lower on a far planet, mm
        truth=None,  # {"r", "t", "lean", "side", "top"}: these as given instead of drawn
    ):
        g = self.gear = gear
        self.rng = rng
        truth = truth or {}
        angle, radius = rng.uniform(0, 2 * math.pi), centre * math.sqrt(rng.random())
        self.cr = truth.get("r", radius * math.cos(angle))  # the ring's axis from the carrier's at r = t = 0
        self.ct = truth.get("t", radius * math.sin(angle))
        self.lean = truth.get("lean", rng.uniform(-hang, hang))  # the ring's fingers' side low with the tool level
        self.side = truth.get("side", rng.uniform(-hang, hang))  # ... its +t side
        self.top = truth.get("top", rng.uniform(-height, height))
        self.w0, self.cam = rng.uniform(*slack), rng.uniform(*cam)
        self.phase = rng.uniform(0, PITCH)  # the gear train's turn
        self.own = [rng.gauss(0, min(0.05, 0.3 * self.w0)) for _ in PLANETS]  # each planet's own turn on its peg
        self.noise, self.slip, self.creep, self.nudge, self.ghost = noise, slip, creep, nudge, ghost
        soft = soft if isinstance(soft, tuple) else (0.0, soft)
        self.soft, self.rub, self.give = rng.uniform(*soft), rng.uniform(0.3, rub), rng.uniform(0, far)
        self.unsure, self.tender, self.wobble = unsure, tender, wobble
        self.hung = (self.lean, self.side)
        self.slide, self.first, self.twist = slide, rng.uniform(0, first), twist
        self.knock, self.knock_at, self.count = knock, rng.randrange(6, 70), 0
        turned = max(-2.5 * yaw, min(2.5 * yaw, rng.gauss(0, yaw)))
        play = rng.uniform(0.05, 0.3)  # pushed, a planet gives this much on its peg
        self.planets = []
        for beta in PLANETS:
            a = math.radians(beta + turned)
            ux, uy = math.cos(a), math.sin(a)
            peg = g.peg - play - rng.gauss(0, 0.04)
            points = [  # its top: (x, y, part of its body rather than of its teeth)
                (
                    peg * ux + q * math.cos(a + math.radians(15.0 * k)),
                    peg * uy + q * math.sin(a + math.radians(15.0 * k)),
                    q <= g.body,
                )
                for q in (g.planet, g.planet - 1.4, g.planet - 2.8, g.body, g.body - 2.2, g.body - 4.7, g.body - 7.7)
                for k in range(-6, 7)
            ]
            self.planets.append((peg * ux, peg * uy, ux, uy, points))
        self.held = None  # the last touch: where, how deep, which planets' teeth the ring was between
        self.inside = 0.0
        self.crashes = 0

    def probe(self, r, t, turn, lean, side, top, floor, force, on=False):
        g, rng = self.gear, self.rng
        self.count += 1
        if self.knock and self.count == self.knock_at:
            way = rng.uniform(0, 2 * math.pi)
            self.cr += self.knock * math.cos(way)
            self.ct += self.knock * math.sin(way)
        cx, cy = self.cr + r + rng.gauss(0, 0.03), self.ct + t + rng.gauss(0, 0.03)
        if not on:  # lifted clear and lowered again: it settles in the fingers a little differently each time
            self.w_lean, self.w_side = (rng.uniform(-self.wobble, self.wobble) for _ in range(2))
        lean, side = lean + getattr(self, "w_lean", 0.0), side + getattr(self, "w_side", 0.0)
        sr, ss = math.sin(math.radians(lean + self.lean)), math.sin(math.radians(side + self.side))
        tilt = math.hypot(lean + self.lean, side + self.side)
        u = g.R * math.radians(turn)
        top, floor = top - self.top, floor - self.top  # from the true tops
        tip2, root2, outer2 = g.tip**2, g.root**2, g.outer**2
        finger = g.outer - 6.0
        events, mesh, levers = [], {}, {}  # (height, 0 solid / 1 teeth on teeth, planet)
        for i, (px, py, ux, uy, points) in enumerate(self.planets):
            ex, ey = cx, cy
            if i >= 2 and tilt > 3.0:  # far from the fingers the ring gives way sideways
                ex, ey = cx + self.give * ux, cy + self.give * uy
            solid = teeth = None
            for x, y, body in points:
                dx, dy = x - ex, y - ey
                rho2 = dx * dx + dy * dy
                if rho2 < tip2 or rho2 > outer2:
                    continue
                h = dx * sr + dy * ss
                if body or rho2 >= root2:
                    if solid is None or h > solid:
                        solid, levers[(0, i)] = h, math.hypot(dx - finger, dy)
                elif teeth is None or h > teeth:
                    teeth, levers[(1, i)] = h, math.hypot(dx - finger, dy)
            out = g.peg - math.hypot(px - ex, py - ey)  # the ring further out of mesh here (+) or deeper (-)
            width = self.w0 + TAN20 * out - 2.0 * abs(-sr * uy + ss * ux)  # tilted along the teeth: less room
            if solid is not None:
                events.append((solid, 0, i))
            if teeth is not None:
                events.append((teeth, 1 if width > 0 else 0, i))
                mesh[i] = (wrap(u - ex * uy + ey * ux - self.phase - self.own[i]), width, teeth)
        events.append((-g.depth + g.outer * math.hypot(sr, ss), 0, -1))  # the plate
        events.sort(reverse=True)

        held, engaged, room, resting = self.held, set(), None, False
        same = held and abs(held[0] - r) < 0.06 and abs(held[1] - t) < 0.06 and abs(held[2] - turn) < 0.02
        if same and top <= held[3] + 3.0:  # the same place, not lifted out: still between those teeth
            resting = top <= held[3] + 0.6  # ... and still on what stopped it
            engaged = {i for i in held[4] if i in mesh and (resting or mesh[i][2] > top + 0.3)}
            room = held[5] if engaged else None
        if not engaged:
            self.phase += rng.gauss(0, self.nudge)
        moved, stop, lever, k = 0.0, None, 0.0, 0
        while stop is None:
            h, kind, i = events[k]
            if i in engaged and kind == 1:
                k += 1
                continue
            if h > top + 2.5 and not resting and not on:  # (a press goes on from where the ring is)
                give = self.soft * (levers.get((kind, i), 0.0) / 110.0) ** 2  # what the grip gives there at 2 N
                if h - top > 2.8 + 0.75 * give:  # started below a contact, pressing on it
                    self.crashes += 1
                    stop = top
                    break
            if kind == 0:
                stop, lever = h, levers.get((0, i), levers.get((1, i), 0.0)) if i >= 0 else 0.0
                break
            m, w, _ = mesh[i]
            m -= moved
            if room is None:  # the first teeth: with those met within a third of a mm, they turn the train
                group = [i]
                while (
                    k + len(group) < len(events)
                    and events[k + len(group)][1] == 1
                    and events[k + len(group)][0] > h - 0.35
                ):
                    group.append(events[k + len(group)][2])
                lo, hi = m - w, m + w
                for j in group[1:]:
                    mj = m + wrap(mesh[j][0] - moved - m)
                    lo, hi = max(lo, mj - mesh[j][1]), min(hi, mj + mesh[j][1])
                cams = force >= self.first and abs((lo + hi) / 2) <= self.cam * PITCH / 2
                if lo <= hi and (lo <= 0.0 <= hi or cams):
                    shift = min(max(0.0, lo), hi)
                    moved, room = moved + shift, (lo - shift, hi - shift)
                    engaged.update(group)
                    k += len(group)
                else:
                    stop, lever = h, levers[(1, i)]
            else:  # the train is held by the teeth already in: only its play is left
                mid = (room[0] + room[1]) / 2
                m = mid + wrap(m - mid)
                lo, hi = max(room[0], m - w), min(room[1], m + w)
                if lo <= hi:
                    shift = min(max(0.0, lo), hi)
                    moved, room = moved + shift, (lo - shift, hi - shift)
                    engaged.add(i)
                    k += 1
                else:
                    stop, lever = h, levers[(1, i)]
        self.phase += moved
        blocked = stop
        inside = sorted((min(top, mesh[i][2]) for i in engaged), reverse=True)
        for count, h in enumerate(inside, 1):  # the teeth rub, more with every planet: it stops a little way in
            if force < self.rub * count / 4:
                rubbed = h - rng.uniform(0.5, 2.0)
                if rubbed > stop:
                    stop, lever = rubbed, 0.0
                break
        stopped = stop >= floor
        reached = max(stop, floor)
        if stopped:
            reached = max(floor, reached - min(8.0, self.soft * force / 2 * (lever / 110.0) ** 2))
            reached = max(floor, reached + rng.uniform(-self.unsure, self.unsure) * lever / 110.0)
            if rng.random() < self.ghost:
                reached = rng.uniform(reached, top)
            reached += rng.gauss(0, self.noise)
            if stop == blocked and lever:  # pushed against a planet: the ring gives a little in the fingers
                self.lean += rng.gauss(0, self.slip)
                self.side += rng.gauss(0, self.slip)
                self.cr += rng.gauss(0, self.creep)
                self.ct += rng.gauss(0, self.creep)
                if self.tender and self.twist:
                    if i >= 0 and force * lever / 110.0 >= self.tender:
                        turn = rng.uniform(0.3, 1.0) * self.twist
                        self.lean -= turn * self.planets[i][2]
                        self.side -= turn * self.planets[i][3]
                        # held by the fingers, it turns only so far from how it first hung (it would fall out)
                        far = math.hypot(self.lean - self.hung[0], self.side - self.hung[1])
                        if far > 1.5 * self.twist:
                            k = 1.5 * self.twist / far
                            self.lean = self.hung[0] + (self.lean - self.hung[0]) * k
                            self.side = self.hung[1] + (self.side - self.hung[1]) * k
                elif force >= 5.0 and self.twist:
                    self.lean += rng.uniform(-self.twist, self.twist)
                    self.side += rng.uniform(-self.twist, self.twist)
                if self.slide and i >= 0 and not resting:  # the carrier gives way: this planet further from the ring
                    away = rng.uniform(0, self.slide) * (1.0 if kind else 0.3)
                    self.cr += away * self.planets[i][2]
                    self.ct += away * self.planets[i][3]
        elif rng.random() < self.ghost:
            stopped, reached = True, rng.uniform(reached, top)
        engaged = {i for i in engaged if mesh[i][2] > reached + 0.3}
        self.held = (r, t, turn, reached, engaged, room)
        self.inside = -reached if len(engaged) == 4 else 0.0  # how far down between all four planets' teeth
        return reached + self.top, stopped


ROBOT = {"r": -1.8, "t": 1.8, "lean": -2.0, "side": 3.9, "top": -3.2}  # as read from the robot's 46 touches
# the second run (120 touches): the same stop felt again reads 3 to 5 mm differently on a far planet and 1 to 2
# on a near one; pressed, the far side gives 0.75 mm per N; an edge found twice is 1.5 mm apart
SOFT = {"soft": (1.2, 1.8), "unsure": 2.5, "creep": 0.04, "slide": 0.08}
CASES = [  # name, what differs from Bench's defaults, the share of tries that must end with the ring in
    ("expected: 2.5 mm off, hangs 3 deg, tops 4 mm off", {}, 0.99),
    ("as on the robot, 13 December", {"truth": ROBOT}, 0.99),
    ("as on the robot, tight teeth", {"truth": ROBOT, "slack": (0.1, 0.2)}, 0.98),
    ("as on the robot, second run: a soft, unsure grip", {"truth": ROBOT, **SOFT}, 0.95),
    (
        "as on the robot, third run: 4 N on a far planet turns the ring 4 deg",
        {"truth": ROBOT, **SOFT, "twist": 4.0, "tender": 3.5},
        0.90,
    ),
    (
        "as on the robot, fourth run: it also settles 1.2 deg differently at each touch",
        {"truth": ROBOT, **SOFT, "twist": 4.0, "tender": 3.5, "wobble": 1.2},
        0.85,
    ),
    (
        "fourth run at its worst: settles up to 2.5 deg differently, axis up to 2.5 mm off",
        {**SOFT, "twist": 4.0, "tender": 3.5, "wobble": 2.5, "centre": 2.5},
        0.55,
    ),
    ("soft, unsure grip, axis up to 6 mm off", {"centre": 6.0, **SOFT}, 0.93),
    ("soft, unsure grip, tight teeth", {**SOFT, "slack": (0.1, 0.25)}, 0.78),
    ("soft, unsure grip, teeth that rub", {**SOFT, "rub": 6.0}, 0.75),
    ("axis up to 4 mm off", {"centre": 4.0}, 0.98),
    ("hangs up to 5 deg each way", {"hang": 5.0}, 0.98),
    ("tops up to 6 mm off", {"height": 6.0}, 0.99),
    ("tight teeth: backlash 0.10 to 0.20", {"slack": (0.10, 0.20)}, 0.98),
    ("loose teeth: backlash 0.5 to 0.9", {"slack": (0.5, 0.9)}, 0.99),
    ("a train that hardly turns to the teeth", {"cam": (0.34, 0.5)}, 0.98),
    ("planets 4 deg from where the photo says", {"yaw": 4.0}, 0.98),
    ("noisy heights: 0.5 mm", {"noise": 0.5}, 0.98),
    ("soft grip: far stops read 2 mm low", {"soft": 2.0}, 0.98),
    ("teeth that rub (up to 7 N)", {"rub": 7.0}, 0.80),
    ("the ring creeps in the fingers", {"slip": 0.05, "creep": 0.02}, 0.97),
    ("the train moves when the ring is lifted", {"nudge": 0.4}, 0.98),
    ("3% of the stops are none", {"ghost": 0.03}, 0.95),
    ("far side gives 0.6 mm sideways", {"far": 0.6}, 0.98),
    ("the carrier slides 0.1 mm at each stop on teeth", {"slide": 0.1}, 0.98),
    ("the carrier is pushed 1.5 mm once", {"knock": 1.5}, 0.98),
    ("teeth that need up to 3.5 N to let the first in", {"first": 3.5}, 0.90),
    ("pressed hard, the ring turns 2 deg in the fingers", {"twist": 2.0}, 0.97),
    ("as on the robot, soft grip and noisy heights", {"truth": ROBOT, "soft": 2.0, "noise": 0.4}, 0.98),
    (
        "as on the robot, teeth that rub and hardly turn",
        {"truth": ROBOT, "rub": 7.0, "cam": (0.34, 0.5), "first": 3.0},
        0.80,
    ),
    ("as on the robot, the carrier slides and is pushed", {"truth": ROBOT, "slide": 0.1, "knock": 1.0}, 0.97),
    (
        "all of it at once (stress)",
        {
            "centre": 3.5,
            "hang": 4.0,
            "height": 5.0,
            "slack": (0.12, 0.35),
            "cam": (0.4, 0.7),
            "noise": 0.35,
            "soft": 1.5,
            "ghost": 0.01,
            "creep": 0.01,
        },
        0.95,
    ),
    (
        "beyond what is expected: all at once, at its worst",
        {
            "centre": 4.0,
            "hang": 5.0,
            "height": 6.0,
            "slack": (0.1, 0.3),
            "cam": (0.34, 0.6),
            "yaw": 3.0,
            "noise": 0.4,
            "soft": 2.0,
            "rub": 6.0,
            "ghost": 0.02,
            "creep": 0.01,
            "slip": 0.03,
            "nudge": 0.2,
            "far": 0.4,
            "slide": 0.05,
            "first": 3.0,
            "twist": 1.0,
            "knock": 1.0,
        },
        0.80,
    ),
]


def one(args) -> tuple[str, int]:
    kit, pol, world, seed = args
    bench = Bench(GEARS[kit], random.Random(seed), **world)

    def quiet(*_):
        pass

    fit = fit_ring(bench.probe, GEARS[kit], pol, quiet)
    if bench.crashes:
        return "crash", fit.touches
    if fit.status in ("seated", "in"):  # the fingers open: the ring must be well between all four planets' teeth
        return ("in" if bench.inside >= 4.0 else "said in, is not"), fit.touches
    return fit.status, fit.touches


def run(pool, kit, pol, world, trials, seed=0) -> dict:
    jobs = [(kit, pol, world, seed * 1_000_003 + n) for n in range(trials)]
    results = pool.map(one, jobs, chunksize=max(1, trials // 32)) if pool else list(map(one, jobs))
    touches = sorted(n for _, n in results)
    fails = [s for s, _ in results if s != "in"]
    return {
        "ok": 1 - len(fails) / trials,
        "median": statistics.median(touches),
        "p95": touches[int(0.95 * (trials - 1))],
        "worst": touches[-1],
        "fails": {s: fails.count(s) for s in sorted(set(fails))},
    }


def row(name, res, need=None) -> str:
    verdict = "" if need is None else ("  PASS" if res["ok"] >= need else f"  FAIL (needs {need:.0%})")
    fails = ("  [" + ", ".join(f"{k}: {v}" for k, v in res["fails"].items()) + "]") if res["fails"] else ""
    return (
        f"  {name:<48} in {res['ok']:7.2%}   touches: median {res['median']:4.0f}, 95% under {res['p95']:4.0f}, "
        f"worst {res['worst']:4.0f}   time: median {res['median'] * PROBE_S / 60:4.1f} min, 95% under "
        f"{res['p95'] * PROBE_S / 60:4.1f} min{verdict}{fails}"
    )


def optimise(pool, kit, trials) -> Policy:
    """One setting changed at a time, kept if every case still passes and the search gets shorter."""
    design = [c for c in CASES if "stress" not in c[0] and "beyond" not in c[0]]

    def cost(pol):
        total = 0.0
        for _, world, need in design:
            res = run(pool, kit, pol, world, trials, seed=7)
            if res["ok"] < need - 0.01:  # (few tries each: a little slack here, none in the final check)
                return None
            total += res["p95"] + 0.5 * res["median"] + 2000 * (1 - res["ok"])
        return total

    best = Policy()
    best_cost = cost(best)
    print(f"  as it is: {'fails a case' if best_cost is None else f'cost {best_cost:.0f}'}")
    choices = {
        "tilt1": (6.0, 7.0, 8.0),
        "res": (0.3, 0.4, 0.6),
        "turns": (2, 3),
        "grid": (0.25, 0.3, 0.4),
        "tries": (2, 3),
        "lead": (0.0, 1.0, 1.5),
        "drop": (3.0, 3.5, 4.0),
    }
    for name, values in choices.items():
        for value in values:
            if value == getattr(best, name):
                continue
            pol = replace(best, **{name: value})
            c = cost(pol)
            print(f"  {name} = {value}: {'fails a case' if c is None else f'cost {c:.0f}'}")
            if c is not None and (best_cost is None or c < best_cost):
                best, best_cost = pol, c
    return best


def main(argv=None) -> int:
    from multiprocessing import Pool

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kit", type=int, choices=sorted(GEARS), default=140)
    p.add_argument("--trials", type=int, default=1000, help="simulated tries per case")
    p.add_argument("--case", default="", help="only the cases whose name contains this")
    p.add_argument("--optimise", action="store_true", help="compare settings first, write the best to data/")
    p.add_argument("--one", type=int, help="show one simulated try, with this seed, as the robot would print it")
    p.add_argument("--no-pool", action="store_true", help="one process only")
    args = p.parse_args(argv)
    pol = Policy.load()
    cases = [c for c in CASES if args.case.lower() in c[0].lower()]
    if args.one is not None:
        name, world, _ = cases[0]
        bench = Bench(GEARS[args.kit], random.Random(args.one), **world)
        print(
            f"{name}. The truth: the ring's axis {bench.cr:+.2f}, {bench.ct:+.2f} mm off; it hangs {bench.lean:+.1f} deg "
            f"towards the fingers and {bench.side:+.1f} deg towards +t; the planets' tops at {bench.top:+.1f} mm; "
            f"backlash {bench.w0:.2f} mm"
        )

        def probe(r, t, turn, lean, side, top, floor, force, on):
            h, hit = bench.probe(r, t, turn, lean, side, top, floor, force, on)
            print(
                f"        r {r:+.2f} t {t:+.2f} mm, turned {turn:+.2f}, leaning {lean:+.1f} {side:+.1f} deg, "
                f"{force:.1f} N, {'on from' if on else 'from'} {top:+.1f}: "
                f"{'stopped at' if hit else 'free down to'} {h:+.2f} mm"
            )
            return h, hit

        fit = fit_ring(probe, GEARS[args.kit], pol)
        print(
            fit,
            f"\nreally {bench.inside:.1f} mm down between all four; touches started below a contact: {bench.crashes}",
        )
        return 0
    began = time.time()
    with Pool() if not args.no_pool else _NoPool() as pool:
        if args.optimise:
            print("Settings compared (300 tries per case each):")
            pol = optimise(pool, args.kit, 300)
            POLICY_FILE.parent.mkdir(parents=True, exist_ok=True)
            POLICY_FILE.write_text(json.dumps(asdict(pol), indent=1))
            print(f"  the best is written to {POLICY_FILE}\n")
        print(f"The search on the {args.kit} kit, {args.trials} simulated tries per case:")
        passed = True
        for name, world, need in cases:
            res = run(pool, args.kit, pol, world, args.trials)
            passed &= res["ok"] >= need
            print(row(name, res, need), flush=True)
        if not args.case:
            print("\nThe other kits, expected case:")
            for kit in (k for k in sorted(GEARS) if k != args.kit):
                res = run(pool, kit, pol, {}, args.trials)
                passed &= res["ok"] >= 0.99
                print(row(f"kit {kit}", res, 0.99), flush=True)
    print(f"\n{'ALL PASS' if passed else 'SOME FAIL'} ({time.time() - began:.0f} s)")
    return 0 if passed else 1


class _NoPool:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False


if __name__ == "__main__":
    sys.exit(main())
