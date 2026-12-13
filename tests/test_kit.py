"""Offline checks of the kits' geometry (measured from the CAD) and of reading parts from detector boxes."""

import math

import pytest

from forgis_team.kit import KITS, MODULE, N_PLANETS, nearest_kit
from forgis_team.parts import Part, interpret


@pytest.mark.parametrize("kit", KITS.values(), ids=lambda k: str(k.size))
def test_kits_are_planetary_sets(kit):
    assert kit.ring_teeth == 3 * kit.teeth  # sun = planet: ring = sun + 2 planets
    assert kit.peg_r == MODULE * kit.teeth  # a planet's axis is (sun + planet) / 2 modules from the sun's
    assert kit.ring_id == pytest.approx(MODULE * (kit.ring_teeth - 2))  # the ring's tips
    assert (kit.teeth + kit.ring_teeth) % N_PLANETS == 0  # four planets fit evenly


def test_nearest_kit():
    assert nearest_kit("ring", 148.2)[0].size == 150
    assert nearest_kit("carrier", 131)[0].size == 130
    kit, off = nearest_kit("gear", 42.6)
    assert (kit.size, round(off, 1)) == (140, -0.4)


def ring_of(kit, cx, cy, yaw_deg, cls="peg"):
    out = []
    for k in range(N_PLANETS):
        a = math.radians(yaw_deg + 90 * k)
        d = 21.5 if cls == "peg" else kit.gear_d
        out.append(Part(cls, cx + kit.peg_r * math.cos(a), cy + kit.peg_r * math.sin(a), d, d, 0.9))
    return out


def test_carrier_fitted_to_its_pegs_and_planets():
    kit = KITS[140]
    cx, cy, yaw = 300.0, 200.0, 25.0  # mm; to_mm below is the identity
    carrier = Part("carrier", cx + 3, cy - 2, kit.carrier_d, kit.carrier_d, 0.9)  # its box 3.6 mm off
    pegs = ring_of(kit, cx, cy, yaw)
    planet = Part("gear", pegs[3].u, pegs[3].v, kit.gear_d, kit.gear_d, 0.9)
    loose = Part("gear", 600.0, 400.0, kit.gear_d, kit.gear_d, 0.9)
    found, carriers = interpret([carrier, *pegs[:3], planet, loose], lambda u, v: (u, v))
    assert found.size == 140
    (c,) = carriers
    assert (c.x, c.y, c.yaw) == (pytest.approx(cx), pytest.approx(cy), pytest.approx(yaw))
    assert c.seen == 4
    assert c.planets == [None, None, None, planet]
    assert c.sun is None and loose.role == "loose"


def test_sun_and_ring_on_a_carrier():
    kit = KITS[160]
    carrier = Part("carrier", 500.0, 300.0, kit.carrier_d, kit.carrier_d, 0.9)
    planets = ring_of(kit, 500.0, 300.0, 70.0, cls="gear")
    sun = Part("gear", 500.5, 299.0, kit.gear_d, kit.gear_d, 0.9)
    ring = Part("ring", 501.0, 300.0, kit.ring_od, kit.ring_od, 0.9)
    found, (c,) = interpret([carrier, *planets, sun, ring], lambda u, v: (u, v))
    assert found.size == 160
    assert all(p is not None for p in c.planets)
    assert c.sun is sun and c.ring is ring
    assert c.yaw == pytest.approx(70.0)


def test_a_box_far_from_every_kit_is_no_carrier():
    small = Part("carrier", 100.0, 100.0, 45.0, 45.0, 0.4)  # a gear taken for a carrier
    assert interpret([small], lambda u, v: (u, v)) == (None, [])
