"""The run without an operator (try_pipeline.py --auto), and the questions to the operator that it answers."""

import json
import math
import time
from pathlib import Path

AUTO_NEEDS = {"planet": 25.0, "sun": 25.0, "ring": 90.0}  # --auto: no step begun with less time left than this, s
AUTO = None  # the run without an operator (--auto): it answers this script's questions. None: the keyboard does


def ask(prompt: str) -> str:
    """A question to the operator. In a run without one (--auto) the run itself answers and its answer is printed;
    what it has no answer for still goes to the keyboard."""
    reply = None if AUTO is None else AUTO.answer(prompt)
    if reply is None:
        return input(prompt)
    print(f"{prompt}[auto] {reply or 'Enter'}")
    return reply


class Auto:
    """The run without an operator (--auto): one "yes" at its start, then no key is pressed. After every photo the
    next step is chosen here from what the detector sees, and the questions this script asks are answered here.
    For each carrier, in the challenge's order (a stage counts only after the ones before it): a loose gear of its
    colour onto each bare peg, then one onto its centre (the sun), then its ring over the planets. The next photo
    says what is done; a step that changed nothing is tried again, --auto-tries times in a row, then that kit is
    left. The run ends when every kit is complete or left, or when its time is over (--auto-time; the ring's
    search is cut short so that the ring is back on the table by then). What it does and what it sees is written
    to data/try/auto.json after every step, for a screen to show."""

    REPLIES = (  # the questions (a part of each) and the run's answer
        ("ype yes", "yes"),  # someone is at the emergency stop: said once, at the run's start
        ("Enter = down", ""),
        ("Enter to carry the ring", ""),
        ("Enter to put it back down", ""),
        ("to let the ring go here", "yes"),
        ("to let the part go here", "yes"),
        ("Enter to go back", ""),
        ("Enter = a new photo", ""),
    )

    def __init__(self, colours, limit: float, tries: int, recovers: int, out: Path, ring: bool = True):
        self.colours, self.limit, self.tries, self.recovers = list(colours), limit, tries, recovers
        self.ring = ring  # False (--auto-no-ring): a kit is complete with its four planets and its sun
        self.no_ring = set()  # (--auto-no-ring-for) colours whose kit is complete without its ring
        self.file = out / "auto.json"
        self.began = time.monotonic()
        self.until = self.began + limit if limit else None  # (time.monotonic) the run's last moment, or None
        self.kits = {}  # colour -> what is known of that kit
        self.step = None  # the step chosen from the last photo: (part, place, stage, words, colour, score then)
        self.asked = self.blank = 0
        self.doing, self.over, self.lines, self.closed = "the first photo", "", [], False
        self.progress = None  # the HMI page (assembly/hmi_link.py's Progress), told of every step; None: no page

    def left(self) -> float | None:
        return None if self.until is None else self.until - time.monotonic()

    def clock(self) -> str:
        def minutes(t):
            return f"{int(t) // 60}:{int(t) % 60:02d}"

        t = time.monotonic() - self.began
        return f"{minutes(t)} of {minutes(self.limit)}" if self.limit else minutes(t)

    def say(self, text: str) -> None:
        print(f"[auto {self.clock()}] {text}")
        self.lines.append([round(time.monotonic() - self.began, 1), text])
        self.write()

    def write(self) -> None:
        state = {
            "running": not self.closed,
            "elapsed_s": round(time.monotonic() - self.began, 1),
            "limit_s": self.limit or None,
            "doing": self.doing,
            "ended": self.over,
            "kits": self.kits,
            "log": self.lines[-60:],
        }
        try:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1))
            tmp.replace(self.file)
        except OSError:
            pass  # (a screen reading the file just then: the next write will do)

    @staticmethod
    def score(k: dict) -> int:
        return k["planets"] + k["sun"] + k["ring"]

    def complete(self, k: dict, colour: str | None = None) -> bool:
        ring = self.ring and colour not in self.no_ring
        return bool(k["ring"] or (not ring and k["sun"] and k["planets"] >= 4))

    @staticmethod
    def bare(c: dict, seen: list) -> list:
        """The pegs the detector sees on this carrier with no planet on them."""
        from forgis_team.kit import KITS

        car, centre = c["carrier"], c["base"]
        pegs = [o for o in seen if o.get("cls") == "peg"]
        if car.get("free") is not None:
            free = [o for o in pegs if any(math.dist(o["base"][:2], f) < 0.012 for f in car["free"])]
            return free
        peg_r = KITS[car["kit"]].peg_r
        return [o for o in pegs if abs(math.dist(o["base"][:2], centre[:2]) * 1000 - peg_r) < 10.0]

    def choose(self, colour: str, c: dict, seen: list):
        """One kit's next step: (the part's number, its place's number, the stage, in words), or why none."""
        from forgis_team.kit import KITS

        k, kit = self.kits[colour], KITS[c["carrier"]["kit"]]

        def far(a, b):
            return math.dist(a["base"][:2], b["base"][:2])

        gears = [o for o in seen if o.get("cls") == "gear" and o.get("colour") == colour and o.get("role") == "loose"]
        if k["planets"] < 4:
            pegs = self.bare(c, seen)
            if not pegs:
                return "no bare peg seen on its carrier"
            if not gears:
                return "no loose gear seen"
            gear, peg = min(((g, q) for g in gears for q in pegs), key=lambda pair: far(*pair))
            return str(gear["id"]), str(peg["id"]), "planet", f"gear {gear['id']} onto peg {peg['id']}"
        if not k["sun"]:
            if not gears:
                return "no loose gear seen for the sun"
            gear = min(gears, key=lambda g: far(g, c))
            return str(gear["id"]), str(c["id"]), "sun", f"gear {gear['id']} onto the carrier's centre (the sun)"
        rings = [o for o in seen if o.get("cls") == "ring" and o.get("colour") == colour and o.get("role") == "loose"]
        if not rings:
            return "no ring seen"
        ring = max(rings, key=lambda o: o.get("score", 0.0))
        if far(ring, c) * 1000 < (kit.ring_od + kit.carrier_d) / 2 - 15.0:
            return "its ring lies on the carrier, not in the teeth: it is not taken from there"
        return str(ring["id"]), str(c["id"]), "ring", f"ring {ring['id']} over the planets"

    def look(self, objects: list, points: dict) -> str:
        """What the photo shows of each kit, and from it the next step. Returns "act" (a step is chosen: the
        questions that follow are answered with it), "again" (nothing to do in this photo: a new one) or "end"."""
        if self.over:
            return "end"
        seen = [o for o in objects if str(o["id"]) in points]
        centres = {}
        for o in seen:
            if "carrier" in o and o["carrier"].get("colour"):
                centres.setdefault(o["carrier"]["colour"], o)
        was, self.step, self.asked = self.step, None, 0
        for colour, c in centres.items():
            car = c["carrier"]
            k = self.kits.setdefault(colour, {"planets": 0, "sun": False, "ring": False, "fails": 0, "last": ""})
            k["kit"] = car["kit"]
            # the photo, and what the steps themselves said: a planet hidden by the ring or the arm's shadow is
            # still there, but a peg seen bare has no planet
            k["planets"] = min(max(car["planets"], k["planets"]), 4 - len(self.bare(c, seen)))
            k["sun"], k["ring"] = bool(k["sun"] or car["sun"]), bool(k["ring"] or car["ring"])
            k["seen"] = f"{car['planets']}/4 planets{', sun' if car['sun'] else ''}{', ring' if car['ring'] else ''}"
            if was and was[4] == colour:
                k["fails"] = 0 if self.score(k) > was[5] else k["fails"] + 1
            if self.progress is not None:
                self.progress.sync(colour, k)  # the photo may show more in place than the steps said
        order = self.colours or sorted(
            set(centres) | set(self.kits), key=lambda col: (-self.score(self.kits[col]), col)
        )
        left, notes, open_kits, short = self.left(), [], 0, False
        for colour in order:
            k = self.kits.setdefault(colour, {"planets": 0, "sun": False, "ring": False, "fails": 0, "last": ""})
            state = f"{colour} {k.get('kit', '')}: {k['planets']}/4 planets, {'sun on' if k['sun'] else 'no sun'}, "
            state += "ring on" if k["ring"] else "no ring"
            if self.complete(k, colour):
                notes.append(f"{state}: complete")
                continue
            if k["fails"] >= self.tries:
                notes.append(f"{state}: left as it is after {k['fails']} tries that changed nothing")
                continue
            c = centres.get(colour)
            step = self.choose(colour, c, seen) if c else "its carrier's centre is not in the photo"
            if isinstance(step, str):
                k["fails"] += 1
                open_kits += k["fails"] < self.tries
                notes.append(f"{state}: {step}")
                continue
            if left is not None and left < AUTO_NEEDS[step[2]]:
                notes.append(f"{state}: {max(left, 0.0):.0f} s left, too little for a {step[2]}")
                short = True
                continue
            for note in notes:
                self.say(note)
            self.step, self.blank = (*step, colour, self.score(k)), 0
            self.doing = f"{colour} {k['kit']}: {step[3]}"
            self.say(f"{state}. Next: {step[3]}")
            if self.progress is not None:
                self.progress.begin(colour, k, step[2], step[3])
            return "act"
        for note in notes:
            self.say(note)
        self.blank += 1
        if short or (left is not None and left <= 0):
            self.over = "the time is over, or too short for the next step"
        elif order and not open_kits:
            self.over = "nothing more to do"
        elif self.blank >= self.tries:
            self.over = f"{self.blank} photos in a row with nothing to do in them"
        else:
            return "again"
        return "end"

    def retry(self, why: str) -> bool:
        """Something that may pass by itself (no image, the arm not yet still): once more? Not for ever."""
        self.blank += 1
        self.say(f"{why}: {'once more' if self.blank < self.tries + 2 else 'given up'}")
        time.sleep(1.0)
        return self.blank < self.tries + 2

    def answer(self, prompt: str) -> str | None:
        if "Number of the part" in prompt:
            self.asked += 1  # asked twice for one photo: the step chosen was not begun; never the same again
            return self.step[0] if self.step and self.asked == 1 else "q"
        if "Number of the carrier" in prompt or "Number where to place" in prompt:
            return self.step[1] if self.step else ""
        if "Type recover" in prompt:
            if self.recovers <= 0:
                return None  # a protective stop: a person looks and decides, at the keyboard
            self.recovers -= 1
            self.say("a protective stop: cleared by the run itself (--auto-recover)")
            return "recover"
        return next((reply for part, reply in self.REPLIES if part in prompt), None)

    def heard(self, status: str) -> None:
        """How the step chosen ended, as the step itself says."""
        if self.step is None:
            return
        stage, colour = self.step[2], self.step[4]
        k = self.kits[colour]
        k["last"] = f"{stage}: {status}"
        done = status == "success" or (stage == "ring" and status.startswith("the ring is in the teeth"))
        if stage == "planet" and done:
            k["planets"] = min(4, k["planets"] + 1)
        elif stage == "sun" and done:
            k["sun"] = True
        elif stage == "ring" and done:
            k["ring"] = True  # the fingers opened with the ring between the teeth of all four planets
        if status == "plan only":
            self.over = "only the plan was asked for (--plan-only)"
        self.doing = f"{colour} {k.get('kit', '')} {stage}: {status}"
        self.say(self.doing)
        if self.progress is not None:
            self.progress.heard(colour, k, stage, status, done)

    def end(self, why: str = "") -> int:
        """The run's last words. Returns 0 if every kit it worked on is complete, else 1."""
        if not self.closed:
            self.over, self.closed, self.doing = why or self.over or "ended", True, "ended"
            self.say(f"The run ends: {self.over}")
            for colour, k in self.kits.items():
                print(
                    f"  {colour} {k.get('kit', '')}: {k['planets']}/4 planets, {'sun on' if k['sun'] else 'no sun'}, "
                    f"{'ring on' if k['ring'] else 'no ring'}" + (f" (last: {k['last']})" if k["last"] else "")
                )
            self.write()
            if self.progress is not None:
                self.progress.end(self.over)
        asked = [(self.kits.get(colour), colour) for colour in self.colours] or [(k, c) for c, k in self.kits.items()]
        return 0 if asked and all(k and self.complete(k, colour) for k, colour in asked) else 1
