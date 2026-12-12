"""SAM 3 on a saved cam2 frame: the planet gears, the ring gear, the assembly component, its mounting pins and the
ring gear's inner opening. Press q to quit.

python scripts/localization/localization.py

SAM 3 runs once: the image is analysed once and all the prompts go through the model together, boxes only (no
masks). The model (facebook/sam3) downloads from Hugging Face the first time.

return: JSON of the objects found, each with id, score, bbox, center and size (pixels); a component not in the
scene has an empty list:
    {
        planet_gears: []
        ring_gear: []
        assembly_component: []
        mounting_pins: []       the pins on the assembly component
        ring_gear_opening: []   the inner circular opening of the ring gear
    }
The ring gear (when its opening is found too) also has mid_point, a point halfway between its outer and inner
circles, right of its centre, and mid_point_distance, that point's distance to the ring gear's centre (pixels).
Saved with the frame, its boxes drawn, in a new folder each run: frames/localization/scene_0001, scene_0002, ...
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

# ---------------------------------------------------------------------------------------------------------------
# PROMPTS: one per category, no colours (tested on cam2_20261212_114531.png: "ring", "ring gear", "disc" and
# "plate with pins" found nothing; "gear" also finds the ring gear, "circular plate" also the ring gear)
PROMPTS = {
    "planet_gears": "gear",
    "ring_gear": "large circular ring with inward-facing gear teeth",
    "assembly_component": "circular plate",
    # "pin", "cylindrical pin", "peg", "stud", "knob" found nothing; "button" finds the pins, and keyboard keys too
    "mounting_pins": "cylindrical mounting pins on a circular plate",  # the pins on the assembly component
    # "inner circle" finds the ring gear's opening, and the holes of the plate and the planet gears too
    "ring_gear_opening": "inner circle",
}
# ---------------------------------------------------------------------------------------------------------------

# A part ON another: kept only where its centre lies inside that other's box (its most confident match)
INSIDE = {"mounting_pins": "assembly_component", "ring_gear_opening": "ring_gear"}
SAME = 0.5  # boxes of two categories overlapping more than this (intersection over union) are one object

THRESHOLD = 0.5  # objects scoring lower are left out
FRAMES = Path(__file__).resolve().parents[2] / "frames"
# FRAME_PATH = FRAMES / "cam2_20261212_114531.png"  # the frame to analyze
FRAME_PATH = FRAMES / "000.jpg"  # the frame to analyze


class Localization:
    def __init__(self):
        print("loading SAM 3...")
        self.model = Sam3Model.from_pretrained("facebook/sam3").eval()  # all in RAM: no device_map="auto" (disk)
        self.processor = Sam3Processor.from_pretrained("facebook/sam3")

    def segment(self, frame, prompts: dict[str, str] = PROMPTS) -> dict[str, list[dict]]:
        """SAM 3 run once with all the prompts: the image analysed once, every prompt through the model together.
        The JSON: each category's list holds the objects its prompt found ([] if none), the most confident first."""
        image = self.processor(images=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), return_tensors="pt")
        text = self.processor(text=list(prompts.values()), return_tensors="pt")
        n = len(prompts)
        with torch.inference_mode():
            vision = self.model.get_vision_features(pixel_values=image.pixel_values)  # the slow part, once
            outputs = self.model(
                vision_embeds=repeat(vision, n), input_ids=text.input_ids, attention_mask=text.attention_mask
            )
        results = self.processor.post_process_object_detection(  # boxes only: no masks to compute
            outputs, threshold=THRESHOLD, target_sizes=image["original_sizes"].tolist() * n
        )
        found = {}
        for category, prompt, result in zip(prompts, prompts.values(), results):
            found[category] = to_objects(result["boxes"].tolist(), result["scores"].tolist())
        for part, parent in INSIDE.items():  # the pins on the plate, the opening in the ring gear
            if part in found:
                found[part] = inside(found[part], found.get(parent, [])[:1])
        found = one_label(found)  # an object found by several prompts: only its best-scoring label
        if found.get("ring_gear") and found.get("ring_gear_opening"):  # a point on the ring itself
            add_mid_point(found["ring_gear"][0], found["ring_gear_opening"][0])
        for category, prompt in prompts.items():
            print(f'  {category} ("{prompt}"): {len(found[category])} found')
        return found


def repeat(vision, n: int):
    """The image's analysis once per prompt (a view, not a copy), so all the prompts go through together."""
    rep = lambda x: x.expand(n, *x.shape[1:]) if torch.is_tensor(x) else x
    return type(vision)(**{k: tuple(map(rep, v)) if isinstance(v, tuple) else rep(v) for k, v in vision.items()})


def one_label(found: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Each object under one category only: where boxes of two categories overlap (more than SAME), the one with the
    higher score stays. A part and the one it lies on (INSIDE: a pin and the plate) are two objects, never compared."""
    pairs = sorted(((o["score"], c, o) for c, objects in found.items() for o in objects), key=lambda p: -p[0])
    kept = []
    for _, category, o in pairs:
        if not any(
            c != category and INSIDE.get(c) != category and INSIDE.get(category) != c and overlap(o, k) > SAME
            for c, k in kept
        ):
            kept.append((category, o))
    result = {c: [o for k, o in kept if k == c] for c in found}
    for objects in result.values():
        for i, o in enumerate(objects, 1):
            o["id"] = i
    return result


def overlap(a: dict, b: dict) -> float:
    """How much two boxes overlap: intersection over union, 0 (apart) to 1 (the same box)."""
    ax, bx = a["bbox"], b["bbox"]
    w = min(ax["x2"], bx["x2"]) - max(ax["x1"], bx["x1"])
    h = min(ax["y2"], bx["y2"]) - max(ax["y1"], bx["y1"])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a["size"]["width"] * a["size"]["height"] + b["size"]["width"] * b["size"]["height"] - inter)


def inside(objects: list[dict], parents: list[dict]) -> list[dict]:
    """The objects whose centre lies inside one of the parents' boxes, numbered again; [] if there is no parent."""
    kept = [
        o for o in objects
        if any(p["bbox"]["x1"] <= o["center"]["x"] <= p["bbox"]["x2"] and p["bbox"]["y1"] <= o["center"]["y"] <= p["bbox"]["y2"]
               for p in parents)
    ]
    for i, o in enumerate(kept, 1):
        o["id"] = i
    return kept


def add_mid_point(ring: dict, opening: dict) -> None:
    """Adds to the ring gear a point on the circle halfway between its outer edge (its box) and its inner edge (the
    opening's box), to the right of its centre (+x), and that point's distance to the centre, in pixels."""
    outer = ring["size"]["width"] / 2  # the ring's outer radius
    inner = opening["size"]["width"] / 2  # the opening's radius
    distance = (outer + inner) / 2  # the middle circle's radius
    ring["mid_point"] = {"x": ring["center"]["x"] + distance, "y": ring["center"]["y"]}
    ring["mid_point_distance"] = distance


def to_objects(boxes, scores) -> list[dict]:
    """Boxes as JSON objects, in the image's pixel coordinates (origin at the top-left corner, x to the right, y
    down), the most confident first."""
    objects = []
    for i, (box, score) in enumerate(sorted(zip(boxes, scores), key=lambda bs: -bs[1]), 1):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        objects.append({
            "id": i,
            "score": round(score, 3),
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},  # top-left and bottom-right corners
            "center": {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2},
            "size": {"width": x2 - x1, "height": y2 - y1},
        })
    return objects


COLORS = {  # BGR
    "planet_gears": (0, 255, 0),
    "ring_gear": (255, 160, 0),
    "assembly_component": (0, 0, 255),
    "mounting_pins": (0, 200, 255),
    "ring_gear_opening": (255, 0, 255),
}


def draw(frame, found: dict[str, list[dict]]):
    """The frame with each object's box, centre, category and id."""
    out = frame.copy()
    for category, objects in found.items():
        color = COLORS.get(category, (255, 255, 255))
        for o in objects:
            b, c = o["bbox"], o["center"]
            cv2.rectangle(out, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, 3)
            cv2.circle(out, (int(c["x"]), int(c["y"])), 6, color, -1)
            cv2.putText(out, f"{category} {o['id']}: {o['score']:.2f}", (b["x1"], max(b["y1"] - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            if "mid_point" in o:  # the ring gear's point between its outer and inner circles
                m = (int(o["mid_point"]["x"]), int(o["mid_point"]["y"]))
                cv2.line(out, (int(c["x"]), int(c["y"])), m, (255, 255, 255), 2)
                cv2.circle(out, m, 8, (255, 255, 255), -1)
    return out


if __name__ == "__main__":
    if not FRAME_PATH.exists():
        raise SystemExit(f"no image at {FRAME_PATH}")
    # not cv2.imread: it can't read paths with "ö" or "ä"
    frame = cv2.imdecode(np.frombuffer(FRAME_PATH.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    print(f"opened {FRAME_PATH.name}")
    localization = Localization()
    print("running SAM 3 (about 40 s on the CPU)...")
    found = localization.segment(frame)
    print(json.dumps(found, indent=2))
    out = draw(frame, found)

    # Each run's results in a new folder, never over an earlier one: frames/localization/scene_0001, scene_0002, ...
    results = FRAMES / "localization"
    results.mkdir(parents=True, exist_ok=True)
    n = 1 + max((int(d.name[6:]) for d in results.glob("scene_[0-9][0-9][0-9][0-9]") if d.is_dir()), default=0)
    scene = results / f"scene_{n:04d}"
    scene.mkdir()
    (scene / f"{FRAME_PATH.stem}_sam3.png").write_bytes(cv2.imencode(".png", out)[1].tobytes())  # imwrite fails on "ö"
    (scene / f"{FRAME_PATH.stem}_sam3.json").write_text(json.dumps(found, indent=2), encoding="utf-8")
    print(f"saved to {scene}")

    window = "localization (q: quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 800, 600)
    cv2.imshow(window, out)
    while cv2.waitKey(30) & 0xFF != ord("q"):
        pass
    cv2.destroyAllWindows()
