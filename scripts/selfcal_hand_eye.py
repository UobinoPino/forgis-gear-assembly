"""Refine the camera's place on the tool (hand-eye) from survey photos of parts that stood still (forgis_team.selfcal).

    python scripts/selfcal_hand_eye.py data/captures/bench_1            # fit, checked on photos it did not use
    python scripts/selfcal_hand_eye.py data/captures/bench_1 data/captures/bench_2_low --intrinsics --write
    python scripts/selfcal_hand_eye.py --synthetic data/synth_multiview # the method checked on synthetic layouts: a
                                                                        #   known error put into the calibration, found?

The photos need their .json (tool pose); the parts must not have moved between them. The check: the photos split in
two (every other one), the correction fitted on one half, and the other half's spread (how far each part's sightings
are from their mean, mm) measured with the old and the new calibration; then the other way round. Only if the spread
drops on photos the fit never saw is the correction real. Calibration.load() uses hand_eye_refined.json when it is
there (delete it to go back to the board's calibration).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from forgis_team.calibration import Calibration
from forgis_team.config import ROOT
from forgis_team.ortho import Ortho, View, load_photo
from forgis_team.parts import PartsDetector
from forgis_team.selfcal import observations, perturbed, project, refine, spread
from forgis_team.world import Locator


def locate(loc: Locator, items):
    """items: (view, found boxes) per photo; returns the merged parts and the views."""
    views = [(v, loc.place(v, found)) for v, found in items]
    parts, _ = loc.merge(views)
    return parts, [v for v, _ in views]


def halves_check(obs, poses, cal, ortho, intrinsics):
    """Fit on every other photo, measure the spread on the others (and the other way round)."""
    for keep in (0, 1):
        fit = refine(obs.subset(obs.photo % 2 == keep), poses, cal, ortho, intrinsics)
        test = obs.subset(obs.photo % 2 != keep)
        b = spread(test, poses, cal.tcp_T_camera, ortho, cal.K, cal.D)
        a = spread(test, poses, fit.tcp_T_camera, ortho, fit.K, fit.D)
        print(
            f"  fit on the {'even' if keep == 0 else 'odd'} photos: {describe(fit, intrinsics)}; on the other photos the "
            f"spread goes from {b[0]:.2f} (p90 {b[1]:.2f}) to {a[0]:.2f} (p90 {a[1]:.2f}) mm"
        )


def describe(fit, intrinsics):
    out = f"turn {np.round(fit.turn_deg, 3).tolist()} deg, shift {np.round(fit.shift_mm, 2).tolist()} mm"
    if intrinsics:
        out += (
            f", focal {fit.focal * 100:+.2f} %, centre {np.round(fit.centre_px, 1).tolist()} px, "
            f"distortion {np.round(fit.dist, 4).tolist()}"
        )
    return out


def real(args):
    from forgis_team.selfcal import Obs

    cal = Calibration.load(refined=False)  # always from the board's calibration
    ortho = Ortho.load()
    ortho.cal = cal
    loc = Locator(args.weights, ortho)
    sessions, poses, files = [], [], []
    for folder in args.photos:  # each folder a session: its parts merged on their own (they may have moved since)
        fs = sorted(f for f in Path(folder).glob("cam2_*.jpg") if f.with_suffix(".json").exists())
        items, ps = [], []
        for f in fs:
            image, pose, width = load_photo(f)
            view = ortho.rectify(image, pose, width)
            items.append((view, loc.detector.detect([view.image])[0]))
            ps.append(pose)
        parts, views = locate(loc, items)
        o = observations(parts, views, ps, cal, ortho)
        sessions.append((Path(folder).name, o, len(poses)))
        poses += ps
        files += fs
        print(f"{Path(folder).name}: {len(fs)} photos, {len(parts)} parts, {len(o.w)} whole sightings")
    photo, part, uv, z, w, which = [], [], [], [], [], []
    base = 0
    for k, (_, o, first) in enumerate(sessions):
        photo.append(o.photo + first)
        part.append(o.part + base)
        uv.append(o.uv)
        z.append(o.z)
        w.append(o.w)
        which.append(np.full(len(o.w), k))
        base += o.part.max() + 1
    obs = Obs(*(np.concatenate(a) for a in (photo, part, uv, z, w)))
    which = np.concatenate(which)
    if len(sessions) > 1:  # the real check: fitted on one session, measured on the others
        for k, (name, _, _) in enumerate(sessions):
            fit = refine(obs.subset(which == k), poses, cal, ortho, args.intrinsics)
            test = obs.subset(which != k)
            b = spread(test, poses, cal.tcp_T_camera, ortho, cal.K, cal.D)
            a = spread(test, poses, fit.tcp_T_camera, ortho, fit.K, fit.D)
            print(
                f"  fit on {name}: {describe(fit, args.intrinsics)}; on the other session(s) the spread goes from "
                f"{b[0]:.2f} (p90 {b[1]:.2f}) to {a[0]:.2f} (p90 {a[1]:.2f}) mm"
            )
    else:
        halves_check(obs, poses, cal, ortho, args.intrinsics)
    fit = refine(obs, poses, cal, ortho, args.intrinsics)
    print(f"all photos: {describe(fit, args.intrinsics)}; spread {fit.rms_before:.2f} -> {fit.rms_after:.2f} mm (rms)")
    if args.write:
        out = ROOT / "calibration" / "cam2" / "refined.json"
        record = {
            "from": "calibration/cam2/hand_eye.json and intrinsics.json, refined by scripts/selfcal_hand_eye.py",
            "photos": [str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f) for f in files],
            "tcp_T_camera": fit.tcp_T_camera.tolist(),
            "turn_deg": fit.turn_deg.tolist(),
            "shift_mm": fit.shift_mm.tolist(),
            "spread_mm": [fit.rms_before, fit.rms_after],
            "time": time.strftime("%Y-%m-%d %H:%M"),
        }
        if args.intrinsics:
            record.update({"K": fit.K.tolist(), "D": fit.D.ravel().tolist()})
        out.write_text(json.dumps(record, indent=1))
        print("wrote", out)


def synthetic(args):
    """Layouts seen from several poses (synth_ortho.py --multiview), photographed with calibration/cam2: the fit
    starts from it put wrong on purpose and should find its way back."""
    from types import SimpleNamespace

    ortho = Ortho.load()
    cal = Calibration.load(refined=False)  # the calibration the synthetic photos were made with
    ortho.cal = cal
    loc = Locator.__new__(Locator)
    loc.ortho = ortho
    loc.kits_by_colour = False  # the synthetic kits' colours are random
    loc.detector = PartsDetector(args.weights, imgsz=1216, conf=0.35)
    folder = Path(args.synthetic)
    groups = {}
    for f in sorted((folder / "gt" / "test").glob("*.json")):
        groups.setdefault(json.loads(f.read_text())["layout"], []).append(f)
    all_obs, poses = [], []
    for gts in groups.values():
        items = []
        for g in gts:
            gt = json.loads(g.read_text())
            image = cv2.imread(str(folder / "images" / "test" / f"{g.stem}.jpg"))
            valid = ~(np.abs(image.astype(int) - 128) <= 4).all(axis=2)
            cam = np.array(gt["camera"])
            view = View(
                image,
                valid,
                tuple(gt["window"]),
                gt["ppm"],
                cam,
                cam[2] - gt["camera_height_mm"] / 1000,
                gt["z_map_mm"] / 1000,
            )
            items.append((view, loc.detector.detect([image])[0]))
        parts, views = locate(loc, items)
        layout_poses = [json.loads(g.read_text())["tcp_pose"] for g in gts]
        o = observations(parts, views, layout_poses, cal, ortho)
        gt0 = json.loads(gts[0].read_text())
        all_obs.append((o, len(poses), parts, gt0))
        poses += layout_poses
    # one Obs over every layout: photos and parts renumbered
    from forgis_team.selfcal import Obs

    photo, part, uv, z, w = [], [], [], [], []
    part_base = 0
    for o, photo_base, parts, gt0 in all_obs:
        photo.append(o.photo + photo_base)
        part.append(o.part + part_base)
        uv.append(o.uv)
        z.append(o.z)
        w.append(o.w)
        part_base += o.part.max() + 1 if len(o.part) else 0
    obs = Obs(np.concatenate(photo), np.concatenate(part), np.concatenate(uv), np.concatenate(z), np.concatenate(w))
    print(f"{len(groups)} layouts, {len(poses)} photos, {len(obs.w)} whole sightings")

    def merged_error(c):
        """The parts' merged places (their sightings' weighted mean) against the truth: median and p90 (mm). A
        merged part's truth: the nearest true part, if the sightings' mean with the true calibration is near one."""
        xy = project(obs, poses, c.tcp_T_camera, ortho, c.K, c.D)
        k = obs.part.max() + 1
        sw = np.bincount(obs.part, obs.w, k)
        m = np.c_[np.bincount(obs.part, obs.w * xy[:, 0], k), np.bincount(obs.part, obs.w * xy[:, 1], k)] / sw[:, None]
        errs = []
        for j in range(k):
            t = truth_of[j]
            if t is not None:
                errs.append(math.hypot(m[j, 0] - t[0], m[j, 1] - t[1]) * 1000)
        errs = np.array(errs)
        return np.median(errs), np.percentile(errs, 90), len(errs)

    # each part's truth: the true part nearest to its merged place (true calibration)
    xy_true = project(obs, poses, cal.tcp_T_camera, ortho, cal.K, cal.D)
    k = obs.part.max() + 1
    sw = np.bincount(obs.part, obs.w, k)
    mt = np.c_[np.bincount(obs.part, obs.w * xy_true[:, 0], k), np.bincount(obs.part, obs.w * xy_true[:, 1], k)]
    mt = mt / sw[:, None]
    truth_of = [None] * k
    part_base = 0
    for o, photo_base, parts, gt0 in all_obs:
        if not len(o.part):
            continue
        true = [(i["x"], i["y"]) for i in gt0["instances"]] + [(q["x"], q["y"]) for q in gt0["pegs"]]
        for j in range(o.part.max() + 1):
            g = part_base + j
            best = min(true, key=lambda t: math.hypot(t[0] - mt[g, 0], t[1] - mt[g, 1]))
            if math.hypot(best[0] - mt[g, 0], best[1] - mt[g, 1]) < 0.01:
                truth_of[g] = best
        part_base += o.part.max() + 1

    med, p90, n = merged_error(cal)
    print(f"merged parts against the truth (median, p90 mm), {n} parts:")
    print(f"  true calibration:    {med:.2f}  {p90:.2f}")
    turn, shift = np.radians([0.30, -0.20, 0.25]), np.array([1.0, -0.8, 1.5]) / 1000
    K_wrong = np.array(cal.K, float).copy()
    D_wrong = np.asarray(cal.D, float).ravel().copy()
    if args.intrinsics:
        K_wrong[0, 0] *= 1.004
        K_wrong[1, 1] *= 1.004
        K_wrong[0, 2] += 3.0
        D_wrong += np.array([0.004, -0.004, 0.003, -0.002])
    wrong = SimpleNamespace(tcp_T_camera=perturbed(cal.tcp_T_camera, turn, shift), K=K_wrong, D=D_wrong)
    med, p90, _ = merged_error(wrong)
    print(f"  wrong calibration:   {med:.2f}  {p90:.2f}")
    fit = refine(obs, poses, wrong, ortho, args.intrinsics)
    med, p90, _ = merged_error(fit)
    print(f"  refined from wrong:  {med:.2f}  {p90:.2f}   ({describe(fit, args.intrinsics)})")
    print(f"  spread {fit.rms_before:.2f} -> {fit.rms_after:.2f} mm; halves check from the wrong calibration:")
    halves_check(obs, poses, wrong, ortho, args.intrinsics)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photos", nargs="*", help="folders of survey photos (with their .json)")
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / "gears_ortho_v4.pt")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--intrinsics", action="store_true", help="refine the lens's focal, centre and distortion too")
    ap.add_argument("--synthetic", type=Path)
    args = ap.parse_args()
    if args.synthetic:
        synthetic(args)
    elif args.photos:
        real(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
