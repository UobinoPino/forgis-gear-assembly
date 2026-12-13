"""The whole chain tried on the robot from one laptop: observation pose -> photo -> parts found in the image ->
their place in the robot's base frame -> the fingers' tip sent above one of them. A test, not the team's pipeline.

python scripts/try_pipeline.py --z 0.016                    # from where the arm is now
python scripts/try_pipeline.py --z 0.016 --go               # first to the saved observation pose (observe_pose.py)
python scripts/try_pipeline.py --z 0.016 --sam3             # the parts found by SAM 3 (scripts/localization)
python scripts/try_pipeline.py --yolo                       # the parts found by YOLO on the orthophoto (vision-yolo)
python scripts/try_pipeline.py --z 0.016 --yolo --raw --weights runs/gears_v1/weights/old/best.pt   # the first model
python scripts/try_pipeline.py --z 0.016 --json x_sam3.json --state frames/x.json    # SAM 3's saved detections
python scripts/try_pipeline.py --auto --go --fast           # the whole assembly, no key pressed (see assembly/auto.py)
python scripts/try_pipeline.py --auto green --auto-time 0   # only the green kit, without a time limit
python scripts/try_pipeline.py --demo                       # the demonstration: yellow, then green, 10 minutes
python scripts/try_pipeline.py --demo --sun-policy models/sun_policy.pt   # the sun by the learned policy
python scripts/try_pipeline.py --demo --no-hmi              # the demonstration, started with "yes" at the keyboard

--demo is run from the HMI page (ui/: python ui/server.py first, then open http://127.0.0.1:8000/): it begins when
Start is pressed there, Pause stops the arm and the run waits (Start goes on, the move cut short made again), Stop
ends it; the page is told of each kit, part, attempt, the force and torque, and the run's end (assembly/hmi_link.py).
--auto --hmi does the same for any automatic run; --hmi URL for a server elsewhere.

--sam3 needs torch, transformers and pillow, and the model facebook/sam3 from Hugging Face (see localization.py);
about 40 s on a CPU, the arm staying still meanwhile. --yolo needs ultralytics (pip install ultralytics) and the
trained weights: by default models/gears_ortho_v5.pt, else the newest runs/*/weights/best.pt; a second or two on a
CPU. --yolo is the team's model on orthophotos (forgis_team.world): the photo is rectified onto the table first, and
every part comes with its position, its top's height, its colour and kit, so --z is not needed. found.jpg is then
the orthophoto. --yolo --raw is the first model, on the photo as it is (it needs --z).

The parts are found here by colour alone (a stand-in for the segmentation): strongly coloured blobs on the pale
table, away from the image's border and from the bottom of the image, where the gripper is. The photo with the blobs
numbered is saved in data/try/found.jpg: open it to see what each number is. --z: the height (base frame, m) of the
parts' top face: the table (about 0.004 m here) plus the part's thickness. Then you choose a number and, after "yes"
(someone at the emergency stop), the tip goes --above (5 cm) over that part; Enter brings the arm back.

Pick and place: after the part's number the script asks a second number, where to put it (Enter alone = only point).
With a second number the teammate's inside-out pick and place runs (scripts/gear_grasp, from branch gear_grasp,
unchanged): closed fingers down into the first part's bore until the wrist feels the table, fingers opened until they
hold, lift, over the second part, down until contact, release, up. At that last contact the arm lifts at once until
the force is gone (--unload), so it never waits pressed on a part (that ends in a protective stop). Its plan is
printed first and nothing moves before "yes". After the cycle the arm goes back to where it started, and Enter takes
a new photo for the next part. --place-z: the height of the top of the place (default: --z); --step-confirm asks "go"
before every step; --plan-only prints the plan and moves nothing.

The sun: with --yolo each carrier whose pegs or planets are seen also gives a place "centre of the carrier" (its
axis fitted to them, a magenta cross in found.jpg). Placed there, a gear that stops on the planets' teeth instead of
the plate (16 mm higher) is let go a little (the fingers stay in its bore: it lies flat by its weight and can centre
itself), pushed down gently with the fingers' taper, and if still high held lightly, turned a few degrees and let
go again (--mesh-tries, --mesh-step, --mesh-loosen, --mesh-force, --mesh-side), until it drops in; only then it is
released.

The ring: a part the detector calls a ring is taken by its wall (one finger inside, one outside), lifted, and, if a
carrier's centre is given as its place, put over that carrier's planets (ring_place below; the search for the fit
and its simulations are in ring_search.py). --ring-trace prints every touch of that search.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from assembly import auto
from assembly.auto import ask
from assembly.gears import pick_and_place
from assembly.hmi_link import DEFAULT_URL, HmiCell, Stopped, WrenchFeed
from assembly.ring import ring_pick
from assembly.vision import (
    close_look,
    coloured_blobs,
    numbered,
    photo,
    survey_photos,
    world_parts,
    yolo_parts,
    yolo_weights,
)
from calibrate_camera import still
from cell_api import CellError

from forgis_team import DATA, ROOT, CellConfig
from forgis_team.calibration import Calibration, observe_pose, straight_down


def options(argv=None):
    """The parser and the parsed options, the speeds filled in (--fast or not): main's, and other scripts' that
    run the same pick and place (scripts/finger_offset.py)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--auto",
        nargs="*",
        metavar="COLOUR",
        help="the whole assembly without an operator (with --yolo's parts): one yes at the start, then for each "
        "carrier seen (or only those of the colours given, in that order) its four planets, its sun, its ring",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="the demonstration: --auto yellow green --fast (the yellow kit, then the green one; --auto-time applies)",
    )
    p.add_argument(
        "--hmi",
        nargs="?",
        const=DEFAULT_URL,
        metavar="URL",
        help=f"--auto: run it from the HMI page (ui/server.py): Start, Pause, Stop there, progress shown there "
        f"({DEFAULT_URL} if no URL; --demo does this unless --no-hmi)",
    )
    p.add_argument("--no-hmi", action="store_true", help="--demo without the HMI page: yes at the keyboard")
    p.add_argument("--auto-time", type=float, default=600.0, help="--auto: the run ends after this, s (0: no limit)")
    p.add_argument("--auto-no-ring", action="store_true", help="--auto: the four planets and the sun only, no ring")
    p.add_argument(
        "--auto-no-ring-for",
        nargs="*",
        metavar="COLOUR",
        help="--auto: these kits without their ring (--demo: yellow; give it with nothing to ring every kit)",
    )
    p.add_argument(
        "--ring-policy",
        metavar="CHECKPOINT",
        help="ring: put over the planets by the learned ring policy (deploy/ring_main.py, e.g. "
        "deploy/checkpoints/ring_r16.pth; 130 kit only); the search by touch if it does not let the ring go",
    )
    p.add_argument(
        "--ring-policy-hz", type=float, default=25.0, help="... its control rate (100 on a wired cell PC or Jetson)"
    )
    p.add_argument("--ring-policy-seconds", type=float, default=30.0, help="... at most this long (as trained)")
    p.add_argument(
        "--auto-tries",
        type=int,
        default=3,
        help="--auto: a kit is left after so many steps in a row that changed nothing",
    )
    p.add_argument(
        "--auto-recover",
        type=int,
        default=0,
        help="--auto: so many protective stops are cleared by the run itself (default: none, the keyboard is asked)",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="the free moves faster: --speed 0.20, --acceleration 0.5, --speed-transit 0.20, --speed-approach 0.06; "
        "a gear's descents by force from 8 mm above (--pre-touch 0.008); the ring's "
        "search as it is",
    )
    p.add_argument("--speed-transit", type=float, help="pick and place: from the pick to the place, m/s (0.08)")
    p.add_argument("--speed-approach", type=float, help="pick and place: down to a part and up from it, m/s (0.03)")
    p.add_argument("--z", type=float, help="height of the parts' top face in the base frame, m (not for --yolo)")
    p.add_argument("--camera", default="cam2")
    p.add_argument("--go", action="store_true", help="first move to the saved observation pose")
    p.add_argument("--sam3", action="store_true", help="find the parts with SAM 3 instead of by colour")
    p.add_argument("--yolo", action="store_true", help="find the parts with the YOLO detector instead of by colour")
    p.add_argument("--weights", type=Path, help="--yolo: the trained weights (default: models/gears_ortho_v5.pt)")
    p.add_argument("--raw", action="store_true", help="--yolo: weights trained on the photo itself (the first model)")
    p.add_argument("--imgsz", type=int, help="--yolo: the network's input size (default 1216, with --raw 1024)")
    p.add_argument("--conf", type=float, help="--yolo: lowest confidence kept (default 0.35, with --raw 0.3)")
    p.add_argument("--json", type=Path, help="detections to use instead (objects[].center, as SAM3's)")
    p.add_argument("--state", type=Path, help="with --json: the state saved with that photo (else the arm's pose now)")
    p.add_argument(
        "--max-dist", type=float, default=0.5, help="parts further than this from the camera are left out, m"
    )
    p.add_argument("--above", type=float, default=0.05, help="the tip stops this far above the part, m")
    p.add_argument("--keep-tilt", action="store_true", help="point with the photo's tool rotation, not straight down")
    p.add_argument("--place-z", type=float, help="pick and place: height of the top of the place, m (default: --z)")
    p.add_argument("--table-z", type=float, default=0.004, help="pick and place: the table's height, base frame, m")
    p.add_argument("--retract", type=float, default=0.08, help="pick and place: how far up after the release, m")
    p.add_argument("--touch-force", type=float, default=6.0, help="pick and place: contact = this force change, N")
    p.add_argument("--touch-speed", type=float, help="pick and place: speed of the last descent, m/s (0.002)")
    p.add_argument(
        "--pre-touch",
        type=float,
        help="pick and place: that descent begins this far above the part, m (0.015; --fast 0.008)",
    )
    p.add_argument(
        "--peg-side", type=float, default=0.0015, help="a planet on its peg's top: pushed this far to the sides, m"
    )
    p.add_argument(
        "--centre-turn",
        action="store_true",
        help="pick: also centre the gear across the fingers (wrist turned 90 deg, fingers opened once)",
    )
    p.add_argument("--centre-width", type=float, default=0.032, help="... the fingers opened to at most this, m")
    p.add_argument("--centre-force", type=float, default=40.0, help="... with this force, N")
    p.add_argument("--pick-backoff", type=float, default=0.001, help="pick: lift off the table before the grasp, m")
    p.add_argument("--unload", type=float, default=0.0015, help="place: lift at once after the contact, m")
    p.add_argument("--unload-force", type=float, default=2.0, help="... until the force change is below this, N")
    p.add_argument(
        "--mesh-tries", type=int, default=12, help="a sun on the planets' teeth: let go, push, turn; so often"
    )
    p.add_argument("--mesh-step", type=float, default=3.0, help="... turned this much more each second time, degrees")
    p.add_argument("--mesh-loosen", type=float, default=0.0005, help="... the fingers let go by this much, m")
    p.add_argument("--mesh-force", type=float, default=40.0, help="... and hold it with this force to turn it, N")
    p.add_argument("--mesh-side", type=float, default=0.001, help="... from the third try also this far to a side, m")
    p.add_argument("--mesh-depth", type=float, default=0.001, help="... no push deeper than this below in place, m")
    p.add_argument("--release-force", type=float, default=60.0, help="... the fingers close with this force, N")
    p.add_argument("--mesh-margin", type=float, default=0.003, help="... in place: within this of the plate, m")
    p.add_argument(
        "--rl-sun", type=Path, help="sun: use RL insertion policy (run dir, policy.pt, .onnx, or model_*.pt)"
    )
    p.add_argument("--rl-hover-mm", type=float, default=5.0, help="sun RL: hover height above planets before servo, mm")
    p.add_argument(
        "--rl-wrench-sign", type=float, choices=(1.0, -1.0), default=1.0, help="sun RL: wrench sign (+1 or -1)"
    )
    p.add_argument(
        "--rl-wrench-frame",
        choices=("base_rot_tare", "base", "tool"),
        default="base_rot_tare",
        help="sun RL: wrench tare/frame mode",
    )
    p.add_argument(
        "--rl-action-scale", type=float, default=1.0, help="sun RL: action scale factor (e.g. 0.5 for cautious test)"
    )
    p.add_argument(
        "--rl-duration", type=float, default=30.0, help="sun RL: max insertion duration in seconds (default 30.0)"
    )
    p.add_argument(
        "--release-wiggle",
        type=float,
        nargs="?",
        const=6.0,
        default=0.0,
        metavar="DEGREES",
        help="a sun in place, the fingers closed: the wrist turns this much each way (6 if no number is given) while "
        "the tool rises, until the fingers are out of its bore, so that it does not come up with them",
    )
    p.add_argument(
        "--sun-policy",
        metavar="CHECKPOINT",
        help="the sun put in by the learned policy (Isaac Lab PPO, a model_*.pt or policy.pt); the scripted way if it stops",
    )
    p.add_argument(
        "--policy-steps", type=int, default=160, help="... its episode in steps, as trained (160; 120 at 10 Hz)"
    )
    p.add_argument(
        "--policy-extra-steps",
        type=int,
        default=0,
        help="... this many steps more than its episode before the scripted way takes over (its clock stays at the end)",
    )
    p.add_argument(
        "--policy-lead",
        type=float,
        default=0.0025,
        help="... how far, m, its target may run ahead of the arm (the servo lags; 0: from where the arm is)",
    )
    p.add_argument("--policy-step", type=float, default=0.05, help="... its control step, s, as trained (0.1 at 10 Hz)")
    p.add_argument("--policy-scale", type=float, help="... a residual policy's share of the action, as trained (0.5)")
    p.add_argument("--policy-hover", type=float, default=0.005, help="... it starts this far above the teeth, m")
    p.add_argument("--wrench-sign", type=float, default=1.0, help="... +1 if a press reads as +Fz (used if unclear)")
    p.add_argument("--finger-axis", choices=("x", "y"), default="x", help="ring: the tool axis the fingers open along")
    p.add_argument(
        "--ring-side", choices=("+", "-"), help="ring: which side of it to take (default: the freer, nearer)"
    )
    p.add_argument("--ring-clearance", type=float, default=0.015, help="ring: the open fingers' gap beyond the wall, m")
    p.add_argument("--ring-force", type=float, default=100.0, help="ring: the fingers close on the wall with this, N")
    p.add_argument("--ring-touch", type=float, default=2.0, help="ring: a touch on the planets' teeth is this, N")
    p.add_argument("--ring-seat", type=float, default=4.0, help="ring: in the teeth, it is worked down from this, N")
    p.add_argument("--ring-push", type=float, default=8.0, help="ring: ... up to this, N")
    p.add_argument("--ring-trace", action="store_true", help="ring: print every touch (for looking into a failure)")
    p.add_argument(
        "--ring-offset",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("R", "T"),
        help="ring: start the search this far from where the photo says the carrier's axis is, mm along r (towards "
        "the fingers) and t (across): where earlier runs found it (the search prints 'The carrier's axis is ...')",
    )
    p.add_argument("--ring-speed", type=float, default=0.06, help="ring: the moves between touches, m/s")
    p.add_argument("--ring-acceleration", type=float, default=0.3, help="ring: ... and their acceleration, m/s2")
    p.add_argument("--ring-touch-speed", type=float, default=0.006, help="ring: a touch comes down at this, m/s")
    p.add_argument("--ring-rounds", type=int, default=6, help="ring: rounds of touching its rim, once it is in")
    p.add_argument("--ring-press", type=float, default=6.0, help="ring: its rim is touched with this, N")
    p.add_argument("--ring-press-max", type=float, default=15.0, help="ring: ... up to this if a side stays high, N")
    p.add_argument("--ring-kit", type=int, choices=(130, 140, 150, 160), help="ring: its kit, instead of the photo's")
    p.add_argument(
        "--quick-descent",
        action="store_true",
        help="pick and place: the force-watched descents quicker (--quick-speed) down to --quick-margin above the "
        "first contact due (the table for a pick, the place's top for a place), then --touch-speed",
    )
    p.add_argument("--quick-speed", type=float, default=0.015, help="--quick-descent: its speed, m/s")
    p.add_argument("--quick-margin", type=float, default=0.008, help="--quick-descent: it ends this far above, m")
    p.add_argument("--no-times", action="store_true", help="no time (s from the start) in front of each line")
    p.add_argument(
        "--plan-once",
        action="store_true",
        help="--auto: after a step that worked, the next one from the same photo, without going back to where the "
        "arm started for a new one (back and a new photo only after a step that failed, and at the end)",
    )
    p.add_argument(
        "--survey",
        action="store_true",
        help="--auto --go: the first photo, and one after a step that failed or a photo with nothing to do in it, with "
        "two more from beside the observation pose, merged into one estimate: the parts at the table's sides too",
    )
    p.add_argument(
        "--place-look-first",
        action="store_true",
        help="pick and place: the photo from above the place's carrier before the gear's, not after it: the arm, over "
        "the carrier after a step, goes to the gear once, not twice",
    )
    p.add_argument(
        "--photo-by-stamp",
        action="store_true",
        help="a photo is the first frame stamped --photo-settle s after the arm was seen still, instead of waiting "
        "for two frames that look the same",
    )
    p.add_argument("--photo-settle", type=float, default=0.15, help="--photo-by-stamp: s past the arm still")
    p.add_argument(
        "--no-finger-offset",
        action="store_true",
        help="pick and place: the camera's places as they are, without calibration/tool/finger_offset.json",
    )
    p.add_argument(
        "--no-close-look",
        action="store_true",
        help="no second photo from straight above: of the carrier and the ring (ring), of the gear before it is "
        "taken and of the carrier's centre before a sun is put on it (gears)",
    )
    p.add_argument("--ring-lift", type=float, default=0.08, help="ring: how high it is lifted, m")
    p.add_argument("--grasp-mode", choices=("force", "stepped"), default="force", help="as gear_pick_place.py")
    p.add_argument("--step-confirm", action="store_true", help='pick and place: type "go" before every step')
    p.add_argument("--plan-only", action="store_true", help="pick and place: print the plan, move nothing")
    p.add_argument("--speed", type=float, help="the free moves, m/s (0.03; --fast 0.20)")
    p.add_argument("--acceleration", type=float, help="... and their acceleration, m/s2 (0.2; --fast 0.5)")
    g = p.add_argument_group("finding the parts by colour")
    g.add_argument("--saturation", type=int, default=90, help="0-255: lower finds paler parts (and more clutter)")
    g.add_argument("--min-area", type=float, default=0.0008, help="smallest blob, share of the image")
    g.add_argument("--max-area", type=float, default=0.15)
    g.add_argument(
        "--border", type=float, default=0.10, help="blobs this near the left, top or right border are left out"
    )
    g.add_argument(
        "--bottom", type=float, default=0.58, help="blobs below this share of the height are left out (gripper)"
    )
    args = p.parse_args(argv)
    if args.demo:  # the demonstration: the yellow kit, then the green one, at the faster free moves, in 10 minutes
        args.auto, args.fast = ["yellow", "green"], True
        if args.auto_no_ring_for is None:
            args.auto_no_ring_for = ["yellow"]  # the yellow kit without its ring, the green one with it
        if args.hmi is None and not args.no_hmi:
            args.hmi = DEFAULT_URL
    if args.no_hmi:
        args.hmi = None
    if args.hmi and args.auto is None:
        p.error("--hmi is for an automatic run: with --auto or --demo")
    if not 0.0 <= args.release_wiggle <= 20.0:
        p.error("--release-wiggle: from 0 (off) to 20 degrees")
    for name, slow, fast in (
        ("speed", 0.03, 0.20),
        ("acceleration", 0.2, 0.5),
        ("speed_transit", 0.08, 0.20),
        ("speed_approach", 0.03, 0.06),
        # (8 mm/s stopped too late on the table: a protective stop; 4 mm/s pressed the fingers on it at 26-80 N
        # when state(), the wrench, took 150-400 ms over the Wi-Fi, 2026-12-13 afternoon)
        ("touch_speed", 0.002, 0.002),
        ("pre_touch", 0.015, 0.008),
    ):
        if getattr(args, name) is None:
            setattr(args, name, fast if args.fast else slow)
    args.until = None  # (time.monotonic) when an automatic run's time is over
    from assembly import vision

    vision.PHOTO_BY_STAMP, vision.PHOTO_SETTLE_S = args.photo_by_stamp, args.photo_settle
    return p, args


class Timed:
    """stdout with the time since the start (s) in front of each line: where a run spends its time."""

    def __init__(self, out):
        self.out, self.t0, self.fresh = out, time.monotonic(), True

    def write(self, text: str) -> int:
        for piece in text.splitlines(keepends=True):
            if self.fresh:
                self.out.write(f"{time.monotonic() - self.t0:7.2f} ")
            self.out.write(piece)
            self.fresh = piece.endswith("\n")
        return len(text)

    def flush(self) -> None:
        self.out.flush()

    def __getattr__(self, name):
        return getattr(self.out, name)


def look_at_gear(cell, cal, args, weights, start, choice: str, points: dict, floors: dict) -> bool:
    """The gear seen again from straight above before the fingers go into its bore: points and floors get what that
    photo says. False: not agreed to (the operator's answer)."""
    question = "  Someone at the emergency stop? Type yes for the photos from straight above: "
    if ask(question).strip().lower() != "yes":
        return False
    seen = close_look(cell, cal, args, weights, start, points[choice], "gear")
    if seen:
        points[choice], floors[choice] = np.array(seen["base"]), seen.get("floor")
    return True


def look_at_place(cell, cal, args, weights, start, centres: dict, label: str, place_point: np.ndarray) -> None:
    """The place seen again from straight above its carrier, place_point's x, y moved to it: seen from afar and
    aslant, a peg or a carrier's centre can be some mm off (13 December: every yellow planet was let go 7 mm from its
    peg and stayed on its edge)."""
    from forgis_team.kit import KITS

    peg = label.startswith(" (peg")

    def owner_off(c):
        d = math.dist(c["base"][:2], place_point[:2]) * 1000
        return abs(d - KITS[c["carrier"]["kit"]].peg_r) if peg else d

    owner = min(centres.values(), key=owner_off)
    question = "  Someone at the emergency stop? Type yes for the photo from straight above: "
    if owner_off(owner) >= 12.0 or ask(question).strip().lower() != "yes":
        return
    seen = close_look(cell, cal, args, weights, start, owner["base"], "carrier")
    new = None
    if seen and peg:  # the peg itself as seen from above; else where the fit puts it
        near = seen.get("seen_pegs") or seen["carrier"].get("pegs") or []
        if near:
            new = min(near, key=lambda q: math.dist(q, place_point[:2]))
    elif seen:
        new = seen["base"][:2]
    if new is not None and math.dist(new, place_point[:2]) < 0.012:
        print(
            f"  from above the {'peg' if peg else 'centre'} is at x {new[0]:.4f}  y {new[1]:.4f}: "
            f"{math.dist(new, place_point[:2]) * 1000:.1f} mm from the first photo's; the part goes there"
        )
        place_point[:2] = new
    elif new is not None:
        print("  from above it is more than 12 mm from the first photo's: not believed")


def main(argv=None) -> int:
    p, args = options(argv)
    if not args.no_times and not isinstance(sys.stdout, Timed):
        sys.stdout = Timed(sys.stdout)
    if args.auto is not None:
        if args.sam3 or args.raw or args.json:
            p.error("--auto works on --yolo's parts (the orthophoto): not with --sam3, --raw or --json")
        args.yolo = True
    if args.survey and (args.auto is None or not args.go):
        p.error("--survey goes with --auto and --go (its photos are beside the observation pose)")
    if args.sam3 and args.yolo:
        p.error("--sam3 or --yolo, not both")
    ortho = args.yolo and not args.raw  # the parts come with their own height
    if args.z is None and not ortho:
        p.error("--z is needed (the height of the parts' top face), except with --yolo")
    args.imgsz = args.imgsz or (1216 if ortho else 1024)
    args.conf = args.conf or (0.35 if ortho else 0.3)
    weights = yolo_weights(args.weights) if args.yolo else None
    if args.yolo and weights is None:
        print(f"no YOLO weights: {args.weights or ROOT / 'runs' / '<name>' / 'weights' / 'best.pt'} is not there.")
        print("They are not in git: ask who trained the detector for best.pt, or train it (scripts/train_yolo.py).")
        return 1
    cal = Calibration.load(args.camera)
    cell = CellConfig.load().connect()
    out = DATA / "try"
    out.mkdir(parents=True, exist_ok=True)
    hmi = feed = None

    try:
        if args.auto is not None:
            limit = f"at most {args.auto_time / 60:.0f} min" if args.auto_time else "no time limit"
            print(
                f"Automatic run ({limit}): photo, parts, then "
                f"{'the ' + ', '.join(args.auto) + ' kit' if args.auto else 'every kit seen'}: four planets, the sun"
                + ("" if args.auto_no_ring else ", the ring")
                + ". No key is pressed after this one; Ctrl-C stops the arm. A protective stop is "
                + ("cleared by the run." if args.auto_recover else "asked about at the keyboard.")
            )
            if args.hmi:  # Start on the page says someone is at the emergency stop, as "yes" does
                from assembly import hmi_link

                print("Someone must be at the emergency stop for the whole run.")
                hmi, progress = hmi_link.connect(args.hmi, args, auto)
                cell = HmiCell(cell, hmi)  # Pause and Stop in every motion of the run
                feed = WrenchFeed(lambda: CellConfig.load().connect(), hmi)
            elif input("Someone at the emergency stop for the whole run? Type yes: ").strip().lower() != "yes":
                return 0
            auto.AUTO = auto.Auto(
                args.auto, args.auto_time, args.auto_tries, args.auto_recover, out, ring=not args.auto_no_ring
            )
            auto.AUTO.no_ring = set(args.auto_no_ring_for or [])
            if hmi is not None:
                auto.AUTO.progress = progress
            args.until = auto.AUTO.until
        if args.go:
            pose = observe_pose()
            if ask("Go to the observation pose? Someone at the emergency stop: type yes: ").strip().lower() != "yes":
                return 0
            cell.move_l(pose, speed=args.speed, acceleration=args.acceleration)
            time.sleep(0.7)
        survey_next = args.survey  # the next photo with two more from beside it
        while True:  # one photo, the parts in it, one part pointed at or moved; then again
            if hmi is not None:
                hmi.checkpoint()  # paused: the next photo waits for Start; stopped: the run ends
            state = cell.state()
            if state.get("mode") != "ready" or still(state) is False:
                if (
                    auto.AUTO is not None
                    and state.get("mode") == "ready"
                    and auto.AUTO.retry("the arm is not still yet")
                ):
                    continue
                print(f"the robot is {state.get('mode')!r} or moving: it must be ready and still")
                return 1
            start = state["tcp_pose"]
            more = []  # --survey: the other photos of this scene; the arm is then at the last one, not at start

            if args.json:
                data = json.loads(args.json.read_text())
                objects = numbered(data)
                width = data.get("image_size", {}).get("width", cal.width) if "objects" in data else cal.width
                photo_pose = json.loads(args.state.read_text())["tcp_pose"] if args.state else start
            else:
                image = photo(cell, args.camera)
                if image is None:
                    if auto.AUTO is not None and auto.AUTO.retry("no image from the camera"):
                        continue
                    print("no image")
                    return 1
                width, photo_pose = image.shape[1], start
                cv2.imwrite(str(out / "photo.png"), image)
                (out / "photo.json").write_text(json.dumps(state, indent=1))
                if args.sam3:
                    sys.path.insert(0, str(Path(__file__).resolve().parent / "localization"))
                    from localization import Localization, draw

                    print("running SAM 3 (about 40 s on a CPU): keep the arm still")
                    found = Localization().segment(image)
                    (out / "found_sam3.json").write_text(json.dumps(found, indent=1))
                    objects, image = numbered(found), draw(image, found)
                    if math.dist(cell.state()["tcp_pose"][:3], start[:3]) > 0.001:
                        print("the arm moved during SAM 3: the photo's pose is no longer the arm's")
                        return 1
                elif ortho:
                    width_now = cell.gripper_state().get("width")
                    if survey_next:
                        survey_next = False
                        try:
                            more = survey_photos(cell, args, start)
                        except RuntimeError as e:  # a protective stop: a person looks
                            print(f"  {e}")
                            return auto.AUTO.end(str(e))
                    print(f"running YOLO on the orthophoto ({weights.name})")
                    objects, image = world_parts(image, photo_pose, width_now, weights, args.imgsz, args.conf, more)
                    (out / "found_yolo.json").write_text(json.dumps({"objects": objects}, indent=1))
                elif args.yolo:
                    print(f"running YOLO ({weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights})")
                    objects = yolo_parts(image, weights, args.imgsz, args.conf)
                    (out / "found_yolo.json").write_text(json.dumps({"objects": objects}, indent=1))
                    for o in objects:
                        x0, y0, x1, y1 = (round(b) for b in o["bbox"])
                        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 3)
                else:
                    objects = coloured_blobs(image, args)
                for o in objects:
                    c = (round(o["center"]["x"]), round(o["center"]["y"]))
                    if "radius" in o:
                        cv2.circle(image, c, round(o["radius"]), (0, 255, 0), 4)
                    k = 0.3 if "base" in o else 1.0  # the orthophoto is small and its parts close together
                    cv2.putText(image, str(o["id"]), c, cv2.FONT_HERSHEY_SIMPLEX, 3 * k, (0, 0, 255), round(8 * k))
                cv2.imwrite(str(out / "found.jpg"), image)
                print(f"{len(objects)} parts found: see {out / 'found.jpg'} (the big red numbers)")
            if not objects and auto.AUTO is None:
                print(
                    "nothing found: look at the photo; by colour try a lower --saturation, with --yolo a lower --conf"
                )
                return 1

            points, pixels, labels, seats, floors, plates, rings, sizes = {}, {}, {}, {}, {}, {}, {}, {}
            colours = {}
            centres = {}
            for o in objects:
                u, v = o["center"]["x"], o["center"]["y"]
                try:
                    x = np.array(o["base"]) if "base" in o else cal.pixel_to_base(u, v, photo_pose, args.z, width)
                except ValueError as e:
                    print(f"  {o['id']}: {e}")
                    continue
                label = f" ({o['label']})" if "label" in o else ""
                far = min(math.dist(x[:2], at[:2]) for at in (photo_pose, *(shot[1] for shot in more)))
                if far > args.max_dist:  # the gripper in the photo, or beyond the table
                    print(f"  {o['id']}{label}: {far:.2f} m from the camera: left out")
                    continue
                points[str(o["id"])], pixels[str(o["id"])], labels[str(o["id"])] = x, (u, v), label
                seats[str(o["id"])], floors[str(o["id"])], plates[str(o["id"])] = (
                    o.get("seated"),
                    o.get("floor"),
                    o.get("plate"),
                )
                rings[str(o["id"])], sizes[str(o["id"])] = o.get("ring"), o.get("d")
                colours[str(o["id"])] = o.get("colour")
                if "carrier" in o:
                    centres[str(o["id"])] = o
                print(f"  {o['id']}{label}: x {x[0]:.4f}  y {x[1]:.4f}  top at z {x[2]:.4f} m")
            (out / "found.json").write_text(
                json.dumps(
                    {"tcp_pose": photo_pose, "z": args.z, "points": {k: v.tolist() for k, v in points.items()}},
                    indent=1,
                )
            )

            if auto.AUTO is not None:
                step = auto.AUTO.look(objects, points)
                if step != "act" and more:  # no step from here: back to where the photos are taken from
                    cell.move_l(list(start), speed=args.speed, acceleration=args.acceleration)
                if step == "again":
                    survey_next = args.survey
                    time.sleep(1.0)
                    continue
                if step == "end":
                    return auto.AUTO.end()
            while True:
                choice = ask("Number of the part to point at (q = done): ").strip().lower()
                if choice == "q":
                    return 0 if auto.AUTO is None else auto.AUTO.end("the step chosen could not be begun")
                if choice not in points:
                    print("  not one of the numbers above")
                    continue
                quat = start[3:] if args.keep_tilt else straight_down(start[3:])  # the fingers vertical over the part
                ring = rings.get(choice)
                if ring:
                    question = f"  Number of the carrier's centre to put ring {choice} on (Enter = only lift it, put it back): "
                else:
                    question = f"  Number where to place part {choice} (Enter = only point at it): "
                where = ask(question).strip().lower()
                if ring and where and where not in centres:
                    print("  not one of the centres above (the lines that say: centre of the ... carrier)")
                    continue
                if ring or where:
                    if ring:  # too wide for the fingers: taken by its wall, lifted, put back
                        others = [(*points[k][:2], sizes[k]) for k in points if k != choice and sizes[k]]
                        try:
                            place, ring_at = centres.get(where), points[choice]
                            if not args.no_close_look and not args.plan_only:
                                question = (
                                    "  Someone at the emergency stop? Type yes for the photos from straight above: "
                                )
                                if ask(question).strip().lower() != "yes":
                                    continue
                                if place:
                                    place = (
                                        close_look(cell, cal, args, weights, start, place["base"], "carrier") or place
                                    )
                                seen = close_look(cell, cal, args, weights, start, ring_at, "ring")
                                if seen:
                                    ring, ring_at = seen["ring"], np.array(seen["base"])
                            if place and ring["kit"] != place["carrier"]["kit"]:
                                from forgis_team.kit import KITS

                                ours = KITS[place["carrier"]["kit"]]
                                print(
                                    f"  NOTE: the photo says a {ring['kit']} ring, but a diameter measured in a "
                                    f"photo is not exact enough to tell the kits apart. A ring goes on its own "
                                    f"carrier: taken as the {ours.size} ring (--ring-kit to say otherwise)."
                                )
                                ring = {"od": ours.ring_od / 1000, "id": ours.ring_id / 1000, "kit": ours.size}
                            if args.ring_kit:
                                from forgis_team.kit import KITS

                                ours = KITS[args.ring_kit]
                                ring = {"od": ours.ring_od / 1000, "id": ours.ring_id / 1000, "kit": ours.size}
                            status = ring_pick(cell, cal, args, ring, ring_at, others, quat, start, place)
                        except (CellError, RuntimeError, ValueError) as e:
                            status = f"not done: {e}"
                        print(f"  ring: {status}")
                    else:
                        if where not in points or where == choice:
                            print("  not one of the other numbers above")
                            continue
                        if ortho:  # the place's own position and top
                            place_point = points[where].copy()
                            if args.place_z is not None:
                                place_point[2] = args.place_z
                        else:
                            place_z = args.z if args.place_z is None else args.place_z
                            place_point = cal.pixel_to_base(*pixels[where], photo_pose, z=place_z, width=width)
                        print(
                            f"  pick part {choice}{labels[choice]} (top at z {points[choice][2]:.3f} m), "
                            f"place on part {where}{labels[where]} (top at z {place_point[2]:.3f} m)"
                        )
                        if "planet" in labels[choice] or "sun" in labels[choice]:
                            print("  NOTE: that gear already sits on a carrier.")
                        if args.yolo and not (
                            labels[choice].startswith(" (gear") and labels[where].startswith((" (peg", " (centre"))
                        ):
                            print(
                                "  NOTE: that is not a gear onto a peg or a carrier's centre. Look at the two numbers in found.jpg again."
                            )
                        if ortho and not args.no_close_look and not args.plan_only:
                            # the first photo is tilted and from afar: the gear and its place seen again from straight
                            # above. --place-look-first: the place first (after a step the arm is over the carrier
                            # already), then the gear, which is taken from there: no way back to the carrier between
                            order = ("place", "gear") if args.place_look_first else ("gear", "place")
                            agreed = True
                            for what in order:
                                if what == "gear" and "gear" in labels[choice]:
                                    agreed = look_at_gear(cell, cal, args, weights, start, choice, points, floors)
                                elif what == "place" and centres:
                                    look_at_place(cell, cal, args, weights, start, centres, labels[where], place_point)
                                if not agreed:
                                    break
                            if not agreed:
                                continue
                        try:
                            both = floors[choice] is not None and plates[where] is not None
                            rise = plates[where] - floors[choice] if both else None
                            status = pick_and_place(
                                cell,
                                cal,
                                args,
                                points[choice],
                                place_point,
                                quat,
                                seats[where],
                                rise,
                                peg=labels[where].startswith(" (peg"),
                                colour=colours[choice],
                            )
                        except (CellError, RuntimeError, ValueError) as e:
                            status = f"not done: {e}"
                        print(f"  pick and place: {status}")
                    if auto.AUTO is not None:
                        auto.AUTO.heard(status)
                        if status == "plan only":
                            return auto.AUTO.end("only the plan was asked for (--plan-only)")
                    elif status == "plan only" or status.startswith("not started"):
                        continue
                    mode = cell.state().get("mode")
                    if mode != "ready":
                        print(f"  the robot is {mode!r}. Look at the part and the fingers first.")
                        if ask("  Type recover to clear the stop (cell.recover()): ").strip().lower() != "recover":
                            return 1
                        print(" ", cell.recover())
                        time.sleep(1.0)
                    holding = status != "success" and cell.gripper_state().get("width", 0.0) > 0.02
                    if holding and ring:
                        if ask("  Open the fingers to let the ring go here? yes: ").strip().lower() == "yes":
                            cell.gripper_move(min(cell.gripper_state().get("width", 0.03) + 0.015, 0.06), 40.0)
                    elif holding and ask("  Close the fingers to let the part go here? yes: ").strip().lower() == "yes":
                        cell.gripper_move(0.0, 15.0)
                    survey_next = args.survey and status != "success"
                    if args.plan_once and auto.AUTO is not None and status == "success" and not ring:
                        # --plan-once: no way back and no new photo after a step that worked: the first photo's
                        # parts go on, less the gear just taken and the peg it went on; the next step from what is
                        # left (each gear and its place are still seen from above before it is taken and put)
                        points.pop(choice, None)
                        if where not in centres:
                            points.pop(where, None)
                        print("  --plan-once: the next step from the same photo, no way back to where the arm started")
                        step = auto.AUTO.look(objects, points)
                        if step == "act":
                            continue
                        survey_next = args.survey and step == "again"
                        # nothing more from that photo (or the end): back and a new photo, as without --plan-once
                    ask("  Enter to go back to where the arm started: ")
                    try:
                        here = cell.state()["tcp_pose"]
                        for target in ([*here[:2], start[2], *here[3:]], start):
                            here = cell.state()["tcp_pose"]
                            same = abs(float(np.dot(here[3:], target[3:]))) > 0.9999999
                            if math.dist(here[:3], target[:3]) < 0.0005 and same:
                                continue  # (already there: a move of nothing is refused)
                            cell.move_l(list(target), speed=args.speed, acceleration=args.acceleration)
                    except CellError as e:
                        print("  not done:", e)
                        return 1
                    if args.json or ask("\nEnter = a new photo and another part, q = done: ").strip().lower() == "q":
                        return 0 if status == "success" else 1
                    time.sleep(0.7)
                    break
                target = cal.tcp_for_tip(points[choice] + [0.0, 0.0, args.above], quat)
                print(
                    f"  the tip {100 * args.above:.0f} cm above part {choice}: the tool (TCP) to {[round(v, 3) for v in target[:3]]} m"
                )
                if ask("  Someone at the emergency stop? Type yes to move: ").strip().lower() != "yes":
                    continue
                try:
                    cell.move_l(target, speed=args.speed, acceleration=args.acceleration)
                    ask("  Look how far the tip is from the part's centre (two sides). Enter to go back: ")
                except CellError as e:
                    print("  not done:", e)
                cell.move_l(start, speed=args.speed, acceleration=args.acceleration)
    except Stopped:  # Stop on the HMI page: the server has stopped the arm already
        print("Stop pressed on the HMI page: the run ends here (the fingers are left as they are)")
        if auto.AUTO is not None:
            auto.AUTO.end("Stop pressed on the HMI page")
        return 1
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    finally:
        if auto.AUTO is not None:
            auto.AUTO.end("stopped before its end")  # (says nothing if the run already said how it ended)
            auto.AUTO = None
        if feed is not None:
            feed.close()


if __name__ == "__main__":
    sys.exit(main())
