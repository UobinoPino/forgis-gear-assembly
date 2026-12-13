"""The planetary gear kits of challenge 1, measured from the organisers' CAD (millimetres).

Every kit: a carrier with four pegs, four planets, a sun (the same part as a planet) and a ring. All sizes share the
tooth size (module 2 mm), the gears' thickness (16 mm), their bore (22 mm, 0.8 mm chamfer on both faces, so a gear
looks the same either face up) and the pegs (21.5 mm, 1 mm chamfer on top). The ring sits on the carrier's plate,
around the planets; the sun sits on the plate in the middle.

    from forgis_team.kit import KITS, nearest_kit

    kit = KITS[140]
    kit.peg_r                         # 40.0: the pegs' distance from the carrier's axis
    nearest_kit("ring", 148.2)        # (the 150 kit, -0.8): the kit a measured diameter says, and how far off
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from forgis_team.config import DATA, ROOT, load_env

MODULE = 2.0
GEAR_THICKNESS = 16.0
BORE_D = 22.0
PEG_D = 21.5
N_PLANETS = 4
PARTS = ("carrier", "ring", "gear")  # the sun is a gear: the CAD's sun and planet files are the same shape


def cad_dir() -> Path:
    """The organisers' Challenge_1_Gear_assembly folder (Gearbox_1_130mm/... STL files): TEAM_CAD_DIR, else data/cad/."""
    value = load_env().get("TEAM_CAD_DIR", "")
    path = Path(value).expanduser() if value else DATA / "cad"
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class Kit:
    size: int  # the kit's name: its ring's nominal outer diameter
    folder: str
    teeth: int  # planets and sun
    gear_d: float  # their tip diameter
    ring_teeth: int
    ring_od: float
    ring_id: float  # the ring's inner tip diameter
    carrier_d: float
    peg_r: float  # the pegs' distance from the carrier's axis (= the planets' pitch diameter)
    plate_top: float  # the carrier plate's top face above the table: where planets, sun and ring sit
    peg_top: float

    def stl(self, part: str) -> Path:
        name = {"carrier": "carrier", "ring": "ring_gear", "gear": "planet_gear_x4"}[part]
        return cad_dir() / self.folder / f"gearbox_{self.size}mm_{name}.stl"

    def diameter(self, part: str) -> float:
        return {"carrier": self.carrier_d, "ring": self.ring_od, "gear": self.gear_d, "peg": PEG_D}[part]


KITS = {
    k.size: k
    for k in (
        Kit(130, "Gearbox_1_130mm", 19, 41.2, 57, 130.0, 110.0, 130.0, 38.0, 6.0, 14.5),
        Kit(140, "Gearbox_2_140mm", 20, 43.0, 60, 140.0, 116.0, 140.0, 40.0, 6.0, 14.5),
        Kit(150, "Gearbox_3_150mm", 22, 47.0, 66, 149.0, 128.0, 149.0, 44.0, 7.0, 15.5),
        Kit(160, "Gearbox_4_160mm", 24, 51.0, 72, 160.0, 140.0, 160.0, 48.0, 7.0, 15.5),
    )
}


# Which colour is which kit on this cell's bench, measured on 28 photos (scripts/locate_world.py --measure, model
# gears_ortho_v2): black carrier 140.4 mm, ring 140.5, loose gears 43.0-43.3 (140); red carrier 130.3, gears 40.5
# (130); green ring 131.7, carrier 126.7 (washed out), gears 40.0 (130). Two colours, one size; the carriers' peg
# spacing says the same (red 54.6, green 54.4 mm; 53.7 in the 130 kit, 56.6 in the 140). Yellow (the evening's
# survey, data/captures/bench_2_low): ring 148 mm, two adjacent pegs 62.6 mm apart: 150 (149 and 62.2). A gear's kit
# comes from its colour (its sizes are only 2 to 4 mm apart from kit to kit). Rings and carriers too (world.kit_of):
# measured with a ruler on 2026-12-13, rings green 130, black 140, red 130, yellow 149-150, though the detector
# read the green one 139 at the new exposure (its shadow in the box; its green pixels say 130).
COLOUR_KIT = {"black": 140, "red": 130, "green": 130, "yellow": 150}


def nearest_kit(part: str, diameter_mm: float) -> tuple[Kit, float]:
    """The kit whose `part` is closest to a measured diameter, and how far off it is (mm)."""
    kit = min(KITS.values(), key=lambda k: abs(k.diameter(part) - diameter_mm))
    return kit, diameter_mm - kit.diameter(part)
