"""Offline checks of the bench's inventory and kit plans (forgis_team.scene), on made-up parts."""

import json
import math

import numpy as np
import pytest

from forgis_team.kit import KITS, cad_dir
from forgis_team.scene import Bench, Item


def part(cls, colour, x, y, kit=130, role="loose", z_top=0.02):
    return Item(f"{cls}_{colour}_{x}_{y}", cls, colour, kit, x, y, z_top, views=10, role=role)


def red_kit(gears=5, ring=True):
    items = [part("carrier", "red", 0.0, 0.6)]
    items += [part("gear", "red", 0.1 + 0.05 * i, 0.5) for i in range(gears)]
    if ring:
        items.append(part("ring", "red", -0.2, 0.5))
    return items


def test_a_whole_kit_is_ready_with_its_parts():
    plan = Bench(red_kit()).kit_for("red")
    assert plan.ok and plan.kit == 130 and not plan.missing
    assert plan.carrier.cls == "carrier" and len(plan.gears) == 5 and plan.ring is not None
    assert plan.message.startswith("red kit (130 mm): ready")


def test_missing_parts_are_counted_and_same_size_parts_of_other_colours_offered():
    items = red_kit(gears=3, ring=False) + [part("ring", "green", 0.3, 0.7), part("gear", "black", 0.3, 0.6, kit=140)]
    plan = Bench(items).kit_for("red")
    assert not plan.ok
    assert plan.missing == {"gear": 2, "ring": 1}
    assert [i.colour for i in plan.substitutes["ring"]] == ["green"]
    assert "gear" not in plan.substitutes  # a black gear is a 140's: not a substitute
    assert "NOT enough parts" in plan.message


def test_gears_on_the_carrier_count_and_the_nearest_loose_ones_come_next():
    items = red_kit(gears=0)
    items += [part("gear", "red", 0.038, 0.6, role="planet 0"), part("gear", "red", 0.0, 0.6, role="sun")]
    items += [
        part("gear", "red", 0.5, 0.5),
        part("gear", "red", 0.1, 0.6),
        part("gear", "red", 0.2, 0.6),
        part("gear", "red", 0.3, 0.6),
    ]
    plan = Bench(items).kit_for("red")
    assert plan.ok
    assert [g.role for g in plan.gears[:2]] == ["planet 0", "sun"]
    assert [round(g.x, 2) for g in plan.gears[2:]] == [0.1, 0.2, 0.3]  # the far one (0.5) left out


def test_gears_on_another_carrier_of_the_colour_are_not_free():
    items = red_kit(gears=4) + [part("carrier", "red", 0.5, 0.9)]
    items[0].views = 20  # the most seen carrier is the one taken
    items.append(part("gear", "red", 0.5, 0.9, role="sun"))
    plan = Bench(items).kit_for("red")
    assert plan.carrier.x == 0.0 and plan.missing == {"gear": 1}
    assert "another carrier" in plan.message


def test_no_carrier_of_that_colour():
    plan = Bench(red_kit()).kit_for("yellow")
    assert not plan.ok and plan.missing["carrier"] == 1 and plan.kit == 150


def test_inventory_counts_by_colour():
    items = red_kit() + [part("peg", "red", 0.038, 0.6), part("gear", "green", 0.4, 0.4, role="planet 1")]
    inv = Bench(items).inventory()
    assert inv["red"] == {
        "kit": 130,
        "carrier": 1,
        "ring": 1,
        "gear": 5,
        "gear_mounted": 0,
        "whole_kit": True,
        "assembled": False,
    }
    assert inv["green"]["gear_mounted"] == 1 and not inv["green"]["whole_kit"]


def test_a_kit_already_assembled_says_so():
    items = [part("carrier", "red", 0.27, 0.43), part("ring", "red", 0.27, 0.43, role="ring on carrier")]
    items += [part("gear", "red", 0.27, 0.43, role="sun")]
    items += [
        part("gear", "red", 0.27 + 0.038 * c, 0.43 + 0.038 * s, role=f"planet {i}")
        for i, (c, s) in enumerate([(1, 0), (0, 1), (-1, 0), (0, -1)])
    ]
    bench = Bench(items)
    plan = bench.kit_for("red")
    assert plan.ok and plan.assembled
    assert (
        plan.message == "red kit (130 mm): already assembled at (0.270, 0.430) (5 gears and the ring on its carrier)."
    )
    assert bench.inventory()["red"]["assembled"]
    assert "assembled" in bench.inventory_text()


def test_parts_json_carriers_take_their_pegs_fit(tmp_path):
    record = {
        "photos": [],
        "parts": [
            {"cls": "carrier", "colour": "red", "kit": 130, "x": 0.1455, "y": 0.7016, "z_top": 0.021, "views": 28},
            {"cls": "gear", "colour": "red", "kit": 130, "x": 0.06, "y": 0.80, "z_top": 0.022, "role": "loose"},
        ],
        "carriers": [{"kit": 130, "x": 0.14482, "y": 0.70086, "yaw_deg": 66.6}],
    }
    path = tmp_path / "parts.json"
    path.write_text(json.dumps(record))
    carrier = Bench.load(path).of("carrier")[0]
    assert (carrier.x, carrier.y, carrier.yaw_deg) == (0.14482, 0.70086, 66.6)


@pytest.mark.skipif(
    not (cad_dir() / KITS[130].folder).exists(), reason="the organisers' CAD is not here (TEAM_CAD_DIR)"
)
def test_cad_is_placed_on_its_support_and_turned_by_the_carrier_yaw():
    carrier = part("carrier", "red", 0.1, 0.6, z_top=0.0205)
    carrier.yaw_deg = 30.0
    tri = Bench([carrier]).placed(carrier)
    assert math.isclose(tri[..., 2].min(), 0.0205 - KITS[130].peg_top / 1000, abs_tol=1e-6)  # bottom on the table
    top = tri.reshape(-1, 3)
    top = top[top[:, 2] > top[:, 2].max() - 1e-4]  # the pegs' tops: at yaw + k 90 deg, peg_r from the axis
    angles = np.degrees(np.arctan2(top[:, 1] - 0.6, top[:, 0] - 0.1))
    assert np.isclose(np.degrees(np.angle(np.exp(4j * np.radians(angles)).mean())) / 4, 30.0, atol=0.5)
