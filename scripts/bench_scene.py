"""The bench after the survey, to check it against reality: the parts' CAD where they were found, drawn over the
survey's photos and in 3D, the inventory by colour, and whether a colour's kit can be assembled. Moves nothing.

    python scripts/locate_world.py data/captures/bench_1                     # first: data/world/bench_1/parts.json
    python scripts/bench_scene.py data/world/bench_1/parts.json              # inventory, CAD on the photos, 3D scene
    python scripts/bench_scene.py data/world/bench_1/parts.json --kit red    # + can the red kit be assembled, how
    python scripts/bench_scene.py data/world/bench_1/parts.json --view       # + opens the 3D scene

Writes next to parts.json:
- cad/<photo>_cad.jpg: each survey photo with every part's CAD outline where the survey put it (carriers green,
  rings blue, gears orange; pegs seen: magenta crosses). On a right estimate each outline sits on its part; a gear's
  teeth are turned anyhow (their turn is not measured).
- scene.rrd: the 3D scene, for the Rerun viewer that comes with rerun-sdk (`rerun data/world/bench_1/scene.rrd`):
  the table with the photo of it (the survey's orthophotos put together, each pixel from the photo taken nearest
  above it), every part's CAD in its colour, the pegs seen, the camera at each photo (the timeline "photo"; its
  image is the photo with the CAD's outlines), and the inventory as a text panel.
- inventory.json: the counts by colour and the kit plans.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from forgis_team.config import ROOT
from forgis_team.ortho import Ortho, load_photo
from forgis_team.scene import Bench, table_corners


def mosaic(views):
    """The survey's orthophotos as one: each pixel from the photo whose camera was nearest above it."""
    H, W = views[0].image.shape[:2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x, y = views[0].to_base(u, v)
    out = np.full((H, W, 3), 128, np.uint8)
    best = np.full((H, W), np.inf)
    for view in views:
        d = np.hypot(x - view.camera[0], y - view.camera[1])
        m = view.valid & (d < best)
        out[m], best[m] = view.image[m], d[m]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parts", type=Path, help="parts.json from scripts/locate_world.py")
    ap.add_argument("--kit", nargs="*", default=None, help="colours whose kit to check (default: every colour seen)")
    ap.add_argument("--no-photos", action="store_true", help="no CAD on the photos, no photo of the table (faster)")
    ap.add_argument("--view", action="store_true", help="open the Rerun viewer on the scene")
    args = ap.parse_args()

    bench = Bench.load(args.parts)
    out = args.parts.parent
    print(bench.inventory_text())
    colours = args.kit if args.kit is not None else [c for c in bench.colours() if c != "unknown"]
    plans = [bench.kit_for(c) for c in colours]
    print()
    for plan in plans:
        print(plan.message)

    import rerun as rr

    rr.init("forgis_bench", spawn=False)
    rr.save(str(out / "scene.rrd"))
    photos = [] if args.no_photos else [ROOT / p for p in bench.photos if (ROOT / p).exists()]
    mos = None
    if photos:
        ortho = Ortho.load()
        cad_dir = out / "cad"
        cad_dir.mkdir(exist_ok=True)
        views, path = [], []
        for i, f in enumerate(photos):
            image, pose, width = load_photo(f)
            views.append(ortho.rectify(image, pose, width))
            drawn = bench.draw_cad(image, pose, ortho.cal)
            small = cv2.resize(
                drawn, (1024, round(1024 * drawn.shape[0] / drawn.shape[1])), interpolation=cv2.INTER_AREA
            )
            cv2.imwrite(str(cad_dir / f"{f.stem}_cad.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
            # the camera at this photo, on the timeline "photo": its frustum and the photo with the CAD drawn
            T = pose_to_camera(pose, ortho.cal)
            path.append(T[:3, 3])
            s = 512 / image.shape[1]
            K = ortho.cal.K * (image.shape[1] / ortho.cal.width) * s
            K[2, 2] = 1.0
            rr.set_time("photo", sequence=i)
            rr.log("world/cam2", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
            rr.log(
                "world/cam2",
                rr.Pinhole(
                    image_from_camera=K,
                    resolution=[512, round(image.shape[0] * s)],
                    camera_xyz=rr.ViewCoordinates.RDF,
                    image_plane_distance=0.08,
                ),
            )
            jpeg = cv2.imencode(".jpg", cv2.resize(small, (512, round(512 * small.shape[0] / small.shape[1]))))[1]
            rr.log("world/cam2/image", rr.EncodedImage(contents=jpeg.tobytes(), media_type="image/jpeg"))
            print(f"\r{i + 1}/{len(photos)} photos", end="", flush=True)
        print()
        rr.log("world/survey", rr.LineStrips3D([np.array(path)], colors=(90, 90, 255), radii=0.001), static=True)
        mos = (mosaic(views), views[0].window, (ortho.n, ortho.d))
        cv2.imwrite(str(out / "table_photo.jpg"), mos[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
    bench.log_rerun(table_corners(), mos, plans)

    (out / "inventory.json").write_text(
        json.dumps(
            {
                "inventory": bench.inventory(),
                "kits": [
                    {
                        "colour": p.colour,
                        "kit": p.kit,
                        "ok": p.ok,
                        "assembled": p.assembled,
                        "missing": p.missing,
                        "carrier": None if p.carrier is None else p.carrier.id,
                        "gears": [g.id for g in p.gears],
                        "ring": None if p.ring is None else p.ring.id,
                        "message": p.message,
                    }
                    for p in plans
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rel = lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
    print(f"\n3D scene: {rel(out / 'scene.rrd')} (open it: rerun {rel(out / 'scene.rrd')})")
    if photos:
        print(f"CAD on the photos: {rel(out / 'cad')}/*_cad.jpg; the table's photo: {rel(out / 'table_photo.jpg')}")
    if args.view:
        import subprocess
        import sys

        exe = Path(sys.executable).with_name("rerun.exe" if sys.platform == "win32" else "rerun")
        subprocess.Popen([str(exe) if exe.exists() else "rerun", str(out / "scene.rrd")])


def pose_to_camera(tcp_pose, cal) -> np.ndarray:
    """cam2's pose in the base frame (4 x 4; OpenCV axes: x right, y down, z forward)."""
    from forgis_team.calibration import pose_to_matrix

    return pose_to_matrix(tcp_pose) @ cal.tcp_T_camera


if __name__ == "__main__":
    main()
