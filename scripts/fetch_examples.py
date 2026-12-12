"""Download the official cell-api examples into examples/cell_api/ (git ignores them), pinned to one commit.

    python scripts/fetch_examples.py

check_cell.py: is the cell ready (moves nothing). first_steps.py: the first motion. record_freedrive.py: a
demonstration by hand. read_episode.py: an episode as arrays. servo_wave.py and policy_loop.py: the servo and a policy
driving the arm. Pinned so every teammate runs the same files; they work with cell-api 0.4.0, the cells' version.
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "examples" / "cell_api"
PIN = "be198739c39955ba875cc9cb535009996e20aaed"  # corentinplumet/cell-api main, 2026-12-12
FILES = ("check_cell.py", "first_steps.py", "record_freedrive.py", "read_episode.py", "servo_wave.py", "policy_loop.py")
URL = "https://raw.githubusercontent.com/corentinplumet/cell-api/{pin}/examples/{name}"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        with urllib.request.urlopen(URL.format(pin=PIN, name=name), timeout=30) as r:
            (DEST / name).write_bytes(r.read())
        print(f"ok  {(DEST / name).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
