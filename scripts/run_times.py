"""Where a run spent its time: a try_pipeline.py log with the time in front of each line (its default since
2026-12-13; --no-times to leave it out), the time between a phase's first line and the next phase's, summed.

    python scripts/try_pipeline.py --auto yellow --auto-no-ring --go --fast > data/try/run.log
    python scripts/run_times.py data/try/run.log
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

# a line containing this starts that phase (the first that matches)
PHASES = (
    ("the camera's picture still changes", "photo: waiting for a still picture"),
    ("too early (try", "photo: waiting for a still picture"),
    ("survey: ", "survey: two more photos"),
    ("running YOLO on the orthophoto", "photo: YOLO and the merge"),
    ("parts found", "choosing the step"),
    ("Type yes for the photos from straight above", "close look: to above the part, photo, YOLO"),
    ("Type yes for the photo from straight above", "close look: to above the part, photo, YOLO"),
    ("from above: the carrier", "close look: to above the part, photo, YOLO"),
    ("Type yes to pick and place", "pick and place: the plan"),
    ("[1/8]", "pick: fingers closed"),
    ("[2/8]", "pick: to above the gear"),
    ("[3/8]", "pick: down to the search height"),
    ("Quick descent", "descent: the slow part"),
    ("Wrench tared", "descent: quick part, or all of it slow"),
    ("Pick touchdown", "pick: back off"),
    ("[4/8]", "pick: opening the fingers"),
    ("[5/8]", "pick: lift"),
    ("[6/8]", "transit"),
    ("[7/8]", "place: down to the search height"),
    ("Still on the teeth", "sun: meshing tries"),
    ("Release wiggle", "sun: shaken off the fingers"),
    ("Touchdown result", "place: after the contact"),
    ("[8/8]", "place: let go and retract"),
    ("pick and place:", "after the step"),
    ("Enter to go back", "back to where the arm started"),
    ("Enter = a new photo", "the next photo"),
    ("Go to the observation pose", "to the observation pose"),
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path)
    args = ap.parse_args()
    lines = []
    for raw in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(\d+\.\d+) (.*)", raw)
        if m:
            lines.append((float(m.group(1)), m.group(2)))
    if len(lines) < 2:
        raise SystemExit("no times in that log (a run before 2026-12-13, or --no-times)")
    totals: dict[str, float] = {}
    phase, since = "start", lines[0][0]
    for t, text in lines:
        new = next((name for key, name in PHASES if key in text), None)
        if new is None:
            continue
        totals[phase] = totals.get(phase, 0.0) + t - since
        phase, since = new, t
    totals[phase] = totals.get(phase, 0.0) + lines[-1][0] - since
    whole = lines[-1][0] - lines[0][0]
    print(f"{args.log.name}: {whole:.0f} s in all")
    for name, s in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {s:6.1f} s  {100 * s / whole:4.1f} %  {name}")


if __name__ == "__main__":
    main()
