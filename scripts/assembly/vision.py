"""The photo and the parts in it: a frame of the scene at rest, the parts by colour, by YOLO on the photo, by the
team's detector on the orthophoto (their place in the base frame), and a second look from straight above."""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from cell_api import CellError

from forgis_team import DATA, ROOT
from forgis_team.calibration import quat_to_matrix, straight_down

LOCATORS = {}  # world_parts' detectors, by weights and settings
# --photo-by-stamp (try_pipeline): a frame is taken when its own stamp says it was made after the arm was still,
# instead of waiting for two frames that look the same (set by the scripts' options; off: as before)
PHOTO_BY_STAMP = False
PHOTO_SETTLE_S = 0.15  # s after the arm was seen still: what a frame's stamp must be past (the arm's last sway)


def photo_by_stamp(cell, camera: str, settle: float | None = None, tries: int = 12):
    """A frame of the scene at rest, by the stamps: the arm seen still (state(): not moving; its stamp), then the
    first frame whose stamp (the image reply's, the same clock: scripts/motion_lag.py found a frame shows its stamp
    + ~5 ms) is past that by settle. One frame's download (0.2-0.5 s) instead of two or more frames 0.4 s apart that
    look alike, which the people at the table's edge keep apart (52 tries in the yellow run of 2026-12-13)."""
    settle = PHOTO_SETTLE_S if settle is None else settle
    end = time.monotonic() + 15.0
    while True:
        s = cell.state()
        if not s.get("moving") or time.monotonic() > end:
            break
        time.sleep(0.05)
    still = float(s["stamp"])
    image = None
    for n in range(tries):
        try:
            reply = cell._exchange("image", camera=camera)
        except CellError as e:  # a stale frame ("not fresh") is asked again
            print(" ", e)
            time.sleep(0.2)
            continue
        stamp = float(json.loads(reply[0].decode())["result"]["stamp"])
        image = cv2.imdecode(np.frombuffer(reply[1], np.uint8), cv2.IMREAD_COLOR)
        if stamp >= still + settle:
            return image
        print(f"  a frame from {still + settle - stamp:.2f} s too early (try {n + 1}): another")
        time.sleep(max(0.0, min(0.3, still + settle - stamp)))
    print("  NOTE: no frame stamped after the arm was still: the last one is used")
    return image


def photo(cell, camera: str):
    """A frame of the scene at rest. The camera's stream can lag: a frame the cell calls fresh may still show what
    the camera saw a second ago, while the arm was moving (13 December: a ring measured 22 mm from where it lay,
    and the fingers came down beside its wall). So: two frames in a row, 0.4 s apart, that show the same; only
    then the arm, as the camera sees it, has stopped. The second is returned. With PHOTO_BY_STAMP (--photo-by-stamp):
    photo_by_stamp instead."""
    if PHOTO_BY_STAMP:
        return photo_by_stamp(cell, camera)

    def small(image):
        grey = cv2.cvtColor(cv2.resize(image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(grey, (5, 5), 0).astype(np.float32)

    image = last = None
    for n in range(14):
        try:
            image = cell.image_array(camera)
        except CellError as e:  # a stale frame ("not fresh") is asked again
            print(" ", e)
            last = None
            time.sleep(0.3)
            continue
        now = small(image)
        if last is not None and last.shape == now.shape:
            changed = float((np.abs(now - last) > 12).mean()) * 100  # (a shift of 1 px: 0.35 %; none: 0)
            if changed < 0.2:
                return image
            print(f"  the camera's picture still changes ({changed:.1f} % of it, try {n + 1}): waiting")
        last = now
        time.sleep(0.4)
    if image is not None:
        print("  NOTE: the camera's picture never came to rest: this frame may show the scene from elsewhere")
    return image


def coloured_blobs(image: np.ndarray, args) -> list[dict]:
    """Centres (pixels) of the strongly coloured blobs, biggest first."""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > args.saturation) & (hsv[..., 2] > 50)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c) / (w * h)
        (x, y), radius = cv2.minEnclosingCircle(c)
        border = min(x, y, w - x) < args.border * w or y > args.bottom * h
        round_enough = cv2.contourArea(c) > 0.55 * np.pi * radius**2  # a disc or a gear, not a strip or a frame
        if args.min_area <= area <= args.max_area and not border and round_enough:
            found.append({"id": len(found) + 1, "center": {"x": float(x), "y": float(y)}, "radius": float(radius)})
    return found


def yolo_weights(path: Path | None) -> Path | None:
    """The given weights, else the team's default (models/gears_ortho_v5.pt, from branch vision-yolo), else the
    newest runs/*/weights/best.pt."""
    if path:
        return path if path.exists() else None
    default = ROOT / "models" / "gears_ortho_v5.pt"
    if default.exists():
        return default
    found = sorted(ROOT.glob("runs/*/weights/best.pt"), key=lambda f: f.stat().st_mtime)
    found = found or sorted(ROOT.glob("models/*.pt"))
    return found[-1] if found else None


def yolo_parts(image: np.ndarray, weights: Path, imgsz: int, conf: float) -> list[dict]:
    """The detector's boxes (as forgis_team.parts.PartsDetector on vision-yolo), most confident first."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    boxes = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0].boxes
    rows = zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int), boxes.conf.cpu().numpy())
    found = []
    for (x0, y0, x1, y1), c, score in sorted(rows, key=lambda r: -r[2]):
        found.append(
            {
                "id": len(found) + 1,
                "label": f"{model.names[int(c)]} {score:.2f}",
                "score": float(score),
                "center": {"x": float(x0 + x1) / 2, "y": float(y0 + y1) / 2},
                "bbox": [float(x0), float(y0), float(x1), float(y1)],
            }
        )
    return found


# --survey: where the tool goes for two more photos, x, y (base frame, m), at the observation pose's height and turn.
# With the one from the observation pose they see whole 159 of the 166 parts of six layouts (the pose alone 154); the
# other 7 lie across the table's near edge: a survey of 25 photos does not see them whole either (2026-12-13)
SURVEY_AT = ((0.06, 0.53), (-0.30, 0.42))


def survey_photos(cell, args, pose) -> list[tuple]:
    """Two more photos, beside the observation pose: [(image, tcp_pose, gripper width)], for world_parts' more. A place
    the cell refuses is left out. The arm stays at the last one."""
    shots = []
    print(f"survey: {len(SURVEY_AT)} more photos, at x, y {', '.join(f'({x:+.2f}, {y:.2f})' for x, y in SURVEY_AT)} m")
    for n, (x, y) in enumerate(SURVEY_AT, 1):
        try:
            cell.move_l([x, y, *pose[2:]], speed=args.speed, acceleration=args.acceleration)
        except CellError as e:
            print(f"  survey: not photographed from ({x:+.2f}, {y:.2f}): {e}")
            mode = cell.state().get("mode")
            if mode != "ready":
                raise RuntimeError(f"the robot is {mode!r} during the survey") from e
            continue
        image = photo(cell, args.camera)
        if image is None:
            print(f"  survey: no image from ({x:+.2f}, {y:.2f})")
            continue
        shots.append((image, cell.state()["tcp_pose"], cell.gripper_state().get("width")))
        cv2.imwrite(str(DATA / "try" / f"survey_{n}.jpg"), image)
    return shots


def world_parts(image: np.ndarray, tcp_pose, gripper_width, weights: Path, imgsz: int, conf: float, more=()):
    """The team's detector on the orthophoto (forgis_team.world, from branch vision-yolo): the photo rectified onto
    the table, the boxes turned into each part's axis and top in the base frame. Returns the parts and the
    orthophoto with their boxes. more: other photos of the same scene (image, tcp_pose, gripper width), merged with
    it into one estimate; the orthophoto is then filled from them where this photo did not see the table."""
    from forgis_team.kit import KITS, nearest_kit
    from forgis_team.world import Locator

    key = (str(weights), imgsz, conf)
    if key not in LOCATORS:  # (loading the model takes as long as a photo: once)
        LOCATORS[key] = Locator(weights, imgsz=imgsz, conf=conf)
    locator = LOCATORS[key]
    views = [locator.look(*shot) for shot in ((image, tcp_pose, gripper_width), *more)]
    parts, carriers = locator.merge(views)
    view = views[0][0]
    for part in locator.dropped:
        print(f"  left out: {part.cls} at ({part.x:.3f}, {part.y:.3f}), {part.note}")
    order = {"gear": 0, "peg": 1, "carrier": 2, "ring": 3}
    drawn, found, covered = view.image.copy(), [], view.valid.copy()
    for other, _ in views[1:]:
        new = other.valid & ~covered
        drawn[new], covered = other.image[new], covered | new
    for part in sorted(parts, key=lambda q: (order[q.cls], -q.conf)):
        u0, v0, u1, v1 = (round(float(b)) for b in part.seen[0].box)
        cv2.rectangle(drawn, (u0, v0), (u1, v1), (0, 255, 0), 2)
        role = "" if part.role == "loose" else f", {part.role}"
        found.append(
            {
                "id": len(found) + 1,
                "label": f"{part.cls} {part.colour} {part.kit_size or '?'}, {part.conf:.2f}{role}",
                "score": float(part.conf),
                "center": {"x": (u0 + u1) / 2, "y": (v0 + v1) / 2},
                "base": [float(part.x), float(part.y), float(part.z_top)],
                "floor": float(part.z_top) - 0.016 if part.cls == "gear" else None,  # what a gear lies on
                "d": float(part.d) / 1000,
                "cls": part.cls,
                "colour": part.colour,
                "role": part.role,
            }
        )
        if part.cls == "peg" and part.kit_size in KITS:  # a planet put on it: where it is in place
            plane = locator.ortho
            table = float((plane.d - plane.n[0] * part.x - plane.n[1] * part.y) / plane.n[2])
            kit = KITS[part.kit_size]
            found[-1]["plate"] = table + kit.plate_top / 1000
            found[-1]["seated"] = table + (kit.plate_top + 8.0) / 1000  # the tip below this: on the plate
        if part.cls == "ring":  # its wall, from the kit its measured diameter says
            kit = nearest_kit("ring", part.d)[0]
            found[-1]["ring"] = {"od": kit.ring_od / 1000, "id": kit.ring_id / 1000, "kit": kit.size}
    n, d = locator.ortho.n, locator.ortho.d
    for c in carriers:  # a carrier's axis fitted to its pegs and planets: where the sun goes
        if c.seen < 2:
            continue
        x, y = c.x / 1000, c.y / 1000
        table = float((d - n[0] * x - n[1] * y) / n[2])
        held = sum(q is not None for q in c.planets)
        u, v = (float(t) for t in view.to_pixel(x, y))
        own = min(  # the carrier this centre was fitted for: its colour
            (q for q in parts if q.cls == "carrier"),
            key=lambda q: math.hypot(q.x * 1000 - c.part.x, q.y * 1000 - c.part.y),
        )
        free = None  # its pegs with no planet on them, m
        if c.pegs is not None:
            free = [[float(a) / 1000, float(b) / 1000] for (a, b), q in zip(c.pegs, c.planets) if q is None]
        cv2.drawMarker(drawn, (round(u), round(v)), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        found.append(
            {
                "id": len(found) + 1,
                "label": f"centre of the {c.kit.size} carrier, {held}/4 planets{', sun on' if c.sun else ''}: for the sun",
                "center": {"x": u, "y": v},
                "base": [x, y, table + (c.kit.plate_top + 16.0) / 1000],  # the planets' tops: come down from above
                "seated": table + (c.kit.plate_top + 8.0) / 1000,  # the tip below this: the sun is on the plate
                "plate": table + c.kit.plate_top / 1000,
                "carrier": {
                    "yaw": float(c.yaw),
                    "kit": c.kit.size,
                    "sun": c.sun is not None,
                    "colour": own.colour,
                    "planets": held,
                    "ring": c.ring is not None,
                    "free": free,
                    "pegs": None if c.pegs is None else [[float(a) / 1000, float(b) / 1000] for a, b in c.pegs],
                },
            }
        )
    return found, drawn


def numbered(found) -> list[dict]:
    """Detections as one numbered list: SAM 3's {category: [objects]} or {"objects": [...]}; each with a label."""
    if "objects" in found:
        return [{**o, "label": f"object {o.get('id', i)}", "id": i} for i, o in enumerate(found["objects"], 1)]
    flat = [{**o, "label": f"{category} {o['id']}"} for category, objects in found.items() for o in objects]
    return [{**o, "id": i} for i, o in enumerate(flat, 1)]


def close_look(cell, cal, args, weights, start, centre, what: str) -> dict | None:
    """A second photo of one part (what: "carrier", "ring" or "gear") with the tool straight down and the camera
    above the part's axis: seen from near and without slant, its axis, size and turn are measured much better than
    in the first photo, taken tilted and from afar (2026-12-13: gears 2-3 mm off from the first photo, the yellow
    ones far from the camera most, the fingers pushing them as they opened in the bore). Returns the part as
    world_parts gives it, or None (not reached, or not found again)."""

    def is_it(o):  # a carrier's centre and a ring carry their own key; a gear its class
        return what in o if what in ("carrier", "ring") else o.get("cls") == what

    quat = straight_down(start[3:])
    camera = quat_to_matrix(quat) @ cal.tcp_T_camera[:3, 3]  # the camera from the TCP, base frame
    pose = [centre[0] - camera[0], centre[1] - camera[1], start[2], *quat]
    try:
        cell.move_l(pose, speed=args.speed, acceleration=args.acceleration)
    except CellError as e:
        print(f"  no photo from above the {what} ({e}): the first photo's is used")
        return None
    time.sleep(0.5)
    best = None
    for _ in range(3):
        image = photo(cell, args.camera)
        if image is None:
            return None
        here = cell.state()["tcp_pose"]
        objects, drawn = world_parts(image, here, cell.gripper_state().get("width"), weights, args.imgsz, args.conf)
        cv2.imwrite(str(DATA / "try" / f"found_close_{what}.jpg"), drawn)
        reach = 0.02 if what == "gear" else 0.03  # (a gear's neighbours can be 5 cm away)
        near = [o for o in objects if is_it(o) and math.dist(o["base"][:2], centre[:2]) < reach]
        if not near:
            print(f"  the {what} was not found again in the photo from above: the first photo's is used")
            return None
        found = min(near, key=lambda o: math.dist(o["base"][:2], centre[:2]))
        moved = math.dist(found["base"][:2], centre[:2]) * 1000
        # the two photos agree within 3 mm when both are right. More: looked at once more, and believed only if
        # two photos from above say the same (a part that really was moved since the first photo)
        if moved < 4.0 or (best is not None and math.dist(found["base"][:2], best["base"][:2]) < 0.0015):
            best = found
            break
        print(f"  from above the {what} is {moved:.1f} mm from the first photo's: looked at once more")
        best = found
        time.sleep(0.8)
    else:
        print(f"  the photos from above do not agree on the {what}: the first photo's is used")
        return None
    best = {**best, "seen_pegs": [o["base"][:2] for o in objects if o.get("cls") == "peg"]}  # bare pegs, seen
    if what == "carrier":
        more = f"a planet's place at {best['carrier']['yaw']:.1f} deg"
    elif what == "ring":
        more = f"it measures {best['d'] * 1000:.1f} mm across: the {best['ring']['kit']} kit"
    else:
        more = f"({best['label']})"
    dx, dy = (best["base"][0] - centre[0]) * 1000, (best["base"][1] - centre[1]) * 1000
    print(
        f"  from above: the {what}'s axis at x {best['base'][0]:.4f}  y {best['base'][1]:.4f} "
        f"({moved:.1f} mm from the first photo's: dx {dx:+.1f}, dy {dy:+.1f}), {more}"
    )
    return best
