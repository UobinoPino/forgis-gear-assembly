"""First contact with the cell, from .env: what the robot is, where it is, how long a call takes. Moves nothing.

python scripts/hello_cell.py
"""

import statistics
import sys
import time

from forgis_team import CellConfig


def main() -> int:
    cfg = CellConfig.load()
    print(f"cell {cfg.name or '?'} at {cfg.host}:{cfg.port}")
    cell = cfg.connect()
    caps = cell.capabilities()
    print("robot:   ", caps["robot"])
    print("joints:  ", caps["joint_names"])
    print("commands:", caps["commands"])
    state = cell.state()
    print("mode:    ", state["mode"])
    print("position:", [round(q, 4) for q in state["position"]])
    if "tcp_pose" in state:
        print("tool at: ", [round(v, 4) for v in state["tcp_pose"][:3]], "m")
    took = []
    for _ in range(20):
        t0 = time.perf_counter()
        cell.state()
        took.append(1000 * (time.perf_counter() - t0))
    print(f"state(): median {statistics.median(took):.1f} ms, worst {max(took):.1f} ms over 20 calls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
