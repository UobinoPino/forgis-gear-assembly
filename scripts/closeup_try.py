"""Point 3 on the robot: a close look at a carrier, then the fingertip 2 cm above one of its pegs, to see the error.

    python scripts/closeup_try.py --dry-run            # reads the robot's state, prints every move; nothing moves
    python scripts/closeup_try.py --colour red --yes   # moves (someone at the emergency stop)
    python scripts/closeup_try.py --up --yes           # afterwards: the TCP straight up to --safe-z

1. The TCP straight up to --safe-z (0.30 m), then level to the overview (--overview x y): a photo there, the parts
   found in it (forgis_team.world, models/gears_ortho_v2.pt), the carrier of --colour picked.
2. Level, at --safe-z, above the close look's pose (forgis_team.closeup: the carrier just in front of the fingers),
   down to TCP 0.16 m: a photo; the carrier refined there (its rim and centre hole) and its turn from the pegs the
   detector finds in that photo.
3. Level at TCP 0.16 m until the fingertip is above a free peg, then down until it is 2 cm above the peg's top.
   The script stops there and the arm stays: look from two sides how far off the fingertip is, then --up.

Straight moves at 5 cm/s (down at 3, the last approach at 2), the tool turned as it is now (no wrist turn). Photos
and their .json go to data/captures/closeup_<time>/, the plan and the results to plan.json there. Ctrl-C stops.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from forgis_team import DATA, CellConfig
from forgis_team.calibration import Calibration
from forgis_team.closeup import closeup_pose, refine
from forgis_team.config import ROOT
from forgis_team.kit import KITS
from forgis_team.ortho import Ortho


def still_photo(cell, folder: Path, tag: str, note: str, cfg_name: str):
    """A cam2 photo with the robot's state before and after; None if the arm moved meanwhile."""
    import cv2

    time.sleep(1.0)
    before = cell.state()
    jpeg = cell.image("cam2")
    after = cell.state()
    if 1000 * math.dist(before["tcp_pose"][:3], after["tcp_pose"][:3]) > 1.0 or after.get("moving"):
        print("  the arm moved during the photo")
        return None
    name = f"cam2_{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    (folder / f"{name}.jpg").write_bytes(jpeg)
    meta = {
        "camera": "cam2",
        "time": time.time(),
        "note": note,
        "cell": cfg_name,
        "state_before": before,
        "state_after": after,
    }
    (folder / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"  photo {name}.jpg")
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return image, after["tcp_pose"]


def go(cell, pose, speed):
    """A straight move; a refusal (outside the cell's workspace) or a failure ends the script, the arm where it is."""
    from cell_api import CellError

    try:
        cell.move_l(pose, speed=speed, acceleration=0.2)
    except CellError as e:
        raise SystemExit(f"move to {[round(v, 4) for v in pose[:3]]} refused or failed: {e}") from e


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="move: someone is at the emergency stop")
    ap.add_argument("--up", action="store_true", help="only take the TCP straight up to --safe-z")
    ap.add_argument("--colour", default="red", help="the carrier to look at")
    ap.add_argument("--safe-z", type=float, default=0.30)
    ap.add_argument("--overview", type=float, nargs=2, default=(0.0, 0.65))
    ap.add_argument("--closeup-z", type=float, default=0.16)
    ap.add_argument("--above-peg", type=float, default=0.020, help="the fingertip above the peg's top (m)")
    args = ap.parse_args()

    cfg = CellConfig.load()
    cell = cfg.connect()
    start = cell.state()["tcp_pose"]
    quat = start[3:7]
    up = [start[0], start[1], args.safe_z, *quat]
    over = [args.overview[0], args.overview[1], args.safe_z, *quat]
    print(f"now: TCP {np.round(start[:3], 4).tolist()}, tool turned {np.round(quat, 4).tolist()} (kept)")
    if args.up:
        print(f"up: TCP to z {args.safe_z}")
        if args.yes and not args.dry_run:
            go(cell, up, 0.05)
        return

    ortho = Ortho.load()
    cal = Calibration.load()
    print(f"1. up to z {args.safe_z}, then level to the overview {np.round(over[:3], 3).tolist()}; photo")
    if args.dry_run:  # a preview from this morning's parts: where the close look would go
        record = json.loads((DATA / "world" / "bench_1" / "parts.json").read_text())
        c = next((p for p in record["parts"] if p["cls"] == "carrier" and p["colour"] == args.colour), None)
        if c:
            kit = KITS[c["kit"] or 130]
            look = closeup_pose(ortho, (c["x"], c["y"]), kit.carrier_d / 2000, args.closeup_z, quat)
            print(
                f"2. (if the {args.colour} carrier is still at {c['x']:.3f}, {c['y']:.3f}) level at z {args.safe_z} to "
                f"{np.round(look.pose[:2], 3).tolist()}, down to TCP z {args.closeup_z}; photo "
                f"({look.px_per_mm:.1f} px/mm, part clear of the gripper: {look.clear})"
            )
            ang = math.radians(66.3)
            peg = (c["x"] + kit.peg_r / 1000 * math.cos(ang), c["y"] + kit.peg_r / 1000 * math.sin(ang))
            tip = [peg[0], peg[1], ortho.table_z + (kit.peg_top / 1000) + args.above_peg]
            hover = cal.tcp_for_tip(tip, quat)
            print(
                f"3. level at TCP z {args.closeup_z} to above a peg (~{np.round(peg, 3).tolist()}), down to TCP z "
                f"{hover[2]:.3f}: the fingertip {args.above_peg * 100:.0f} cm above the peg's top; stop there"
            )
        print("dry run: nothing moved")
        return
    if not args.yes:
        raise SystemExit("add --yes to move (someone at the emergency stop)")

    from forgis_team.world import Locator

    folder = DATA / "captures" / f"closeup_{time.strftime('%Y%m%d_%H%M%S')}"
    folder.mkdir(parents=True, exist_ok=True)
    log = {"start": start}
    loc = Locator(ROOT / "models" / "gears_ortho_v2.pt", ortho)
    try:
        go(cell, up, 0.05)
        go(cell, over, 0.05)
        shot = still_photo(cell, folder, "overview", "closeup_try overview", cfg.name)
        if shot is None:
            return
        view, seen = loc.look(*shot)
        parts, _ = loc.merge([(view, seen)])
        carriers_seen = [p for p in parts if p.cls == "carrier"]
        for p in carriers_seen:
            print(f"  carrier {p.colour} {p.kit_size} at ({p.x:.4f}, {p.y:.4f}), d {p.d:.1f} mm, conf {p.conf:.2f}")
        target = next((p for p in carriers_seen if p.colour == args.colour), None)
        if target is None:
            print(f"no {args.colour} carrier in the overview: the arm stays here")
            return
        kit = KITS[target.kit_size or 130]
        look = closeup_pose(ortho, (target.x, target.y), kit.carrier_d / 2000, args.closeup_z, quat)
        log["overview"] = {"x": target.x, "y": target.y, "kit": kit.size}
        print(f"2. close look from {np.round(look.pose[:3], 4).tolist()} ({look.px_per_mm:.1f} px/mm)")
        go(cell, [look.pose[0], look.pose[1], args.safe_z, *quat], 0.05)
        go(cell, look.pose, 0.03)
        shot = still_photo(cell, folder, "closeup", f"closeup_try: {args.colour} carrier", cfg.name)
        if shot is None:
            return
        r = refine(shot[0], shot[1], "carrier", (target.x, target.y), ortho, kit)
        if r is None:
            print("  the carrier's outline was not found in the close look: the arm stays here")
            return
        if r.hole:
            cx, cy = (r.x + r.hole[0]) / 2, (r.y + r.hole[1]) / 2
        else:
            cx, cy = r.x, r.y
        print(
            f"  refined: rim ({r.x:.4f}, {r.y:.4f}) rms {r.rms:.2f} mm"
            + (f", hole ({r.hole[0]:.4f}, {r.hole[1]:.4f}) rms {r.hole[3]:.2f} mm" if r.hole else ", no hole")
            + f"; {math.hypot(cx - target.x, cy - target.y) * 1000:.1f} mm from the overview's"
        )
        _, near = loc.look(*shot)
        pegs = [s for s in near if s.cls == "peg" and abs(math.hypot(s.x - cx, s.y - cy) * 1000 - kit.peg_r) < 8]
        gears = [s for s in near if s.cls == "gear" and abs(math.hypot(s.x - cx, s.y - cy) * 1000 - kit.peg_r) < 8]
        if not pegs:
            print("  no free peg found in the close look: the arm stays here")
            return
        a = np.array([math.atan2(s.y - cy, s.x - cx) for s in pegs + gears])
        yaw = float(np.angle(np.exp(4j * a).sum()) / 4)
        free = [yaw + k * math.pi / 2 for k in range(4)]
        free = [
            t
            for t in free
            if min(abs(math.remainder(t - math.atan2(s.y - cy, s.x - cx), 2 * math.pi)) for s in pegs) < 0.3
        ]
        t = min(
            free,
            key=lambda t: math.hypot(
                cx + kit.peg_r / 1000 * math.cos(t) - shot[1][0], cy + kit.peg_r / 1000 * math.sin(t) - shot[1][1]
            ),
        )
        peg = (cx + kit.peg_r / 1000 * math.cos(t), cy + kit.peg_r / 1000 * math.sin(t))
        n, d = ortho.n, ortho.d
        table_z = (d - n[0] * peg[0] - n[1] * peg[1]) / n[2]
        tip = [peg[0], peg[1], table_z + kit.peg_top / 1000 + args.above_peg]
        hover = cal.tcp_for_tip(tip, quat)
        log.update(
            {
                "closeup_pose": look.pose,
                "rim": [r.x, r.y, r.d, r.rms],
                "hole": list(r.hole) if r.hole else None,
                "centre": [cx, cy],
                "yaw_deg": math.degrees(yaw) % 90,
                "pegs_seen": len(pegs),
                "peg": list(peg),
                "tip_goal": tip,
                "tcp_hover": hover,
            }
        )
        (folder / "plan.json").write_text(json.dumps(log, indent=1))
        print(
            f"3. the fingertip 2 cm above the peg at ({peg[0]:.4f}, {peg[1]:.4f}): carrier turn {math.degrees(yaw) % 90:.1f} deg "
            f"from {len(pegs)} pegs and {len(gears)} planets"
        )
        if hover[2] < 0.06 or math.dist(hover[:2], shot[1][:2]) > 0.25:
            raise SystemExit(f"the hover pose {np.round(hover[:3], 4).tolist()} looks wrong: not going there")
        go(cell, [hover[0], hover[1], args.closeup_z, *quat], 0.05)
        go(cell, [hover[0], hover[1], hover[2] + 0.03, *quat], 0.03)
        go(cell, hover, 0.02)
        still_photo(cell, folder, "hover", "closeup_try: fingertip above the peg", cfg.name)
        print(
            f"  stopped with the fingertip {args.above_peg * 100:.0f} cm above the peg: look from two sides, then "
            "python scripts/closeup_try.py --up --yes"
        )
    except KeyboardInterrupt:
        cell.stop()
        print("stopped")
        raise
    print(f"photos and plan.json in {folder}")


if __name__ == "__main__":
    main()
