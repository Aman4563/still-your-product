"""Colour differences, and new colours a known difference away."""

import itertools

import numpy as np
import pytest

from render.colour import difference, from_lab, new_colours, to_lab

# From Sharma, Wu and Dalal, "The CIEDE2000 color-difference formula: implementation notes,
# supplementary test data, and mathematical observations", 2005. Two colours and their difference.
PUBLISHED = """
50.0000 2.6772 -79.7751 50.0000 0.0000 -82.7485 2.0425
50.0000 3.1571 -77.2803 50.0000 0.0000 -82.7485 2.8615
50.0000 2.8361 -74.0200 50.0000 0.0000 -82.7485 3.4412
50.0000 -1.3802 -84.2814 50.0000 0.0000 -82.7485 1.0000
50.0000 -1.1848 -84.8006 50.0000 0.0000 -82.7485 1.0000
50.0000 -0.9009 -85.5211 50.0000 0.0000 -82.7485 1.0000
50.0000 0.0000 0.0000 50.0000 -1.0000 2.0000 2.3669
50.0000 -1.0000 2.0000 50.0000 0.0000 0.0000 2.3669
50.0000 2.4900 -0.0010 50.0000 -2.4900 0.0009 7.1792
50.0000 2.4900 -0.0010 50.0000 -2.4900 0.0010 7.1792
50.0000 2.4900 -0.0010 50.0000 -2.4900 0.0011 7.2195
50.0000 2.4900 -0.0010 50.0000 -2.4900 0.0012 7.2195
50.0000 -0.0010 2.4900 50.0000 0.0009 -2.4900 4.8045
50.0000 -0.0010 2.4900 50.0000 0.0010 -2.4900 4.8045
50.0000 -0.0010 2.4900 50.0000 0.0011 -2.4900 4.7461
50.0000 2.5000 0.0000 50.0000 0.0000 -2.5000 4.3065
50.0000 2.5000 0.0000 73.0000 25.0000 -18.0000 27.1492
50.0000 2.5000 0.0000 61.0000 -5.0000 29.0000 22.8977
50.0000 2.5000 0.0000 56.0000 -27.0000 -3.0000 31.9030
50.0000 2.5000 0.0000 58.0000 24.0000 15.0000 19.4535
50.0000 2.5000 0.0000 50.0000 3.1736 0.5854 1.0000
50.0000 2.5000 0.0000 50.0000 3.2972 0.0000 1.0000
50.0000 2.5000 0.0000 50.0000 1.8634 0.5757 1.0000
50.0000 2.5000 0.0000 50.0000 3.2592 0.3350 1.0000
60.2574 -34.0099 36.2677 60.4626 -34.1751 39.4387 1.2644
63.0109 -31.0961 -5.8663 62.8187 -29.7946 -4.0864 1.2630
61.2901 3.7196 -5.3901 61.4292 2.2480 -4.9620 1.8731
35.0831 -44.1164 3.7933 35.0232 -40.0716 1.5901 1.8645
22.7233 20.0904 -46.6940 23.0331 14.9730 -42.5619 2.0373
36.4612 47.8580 18.3852 36.2715 50.5065 21.2231 1.4146
90.8027 -2.0831 1.4410 91.1528 -1.6435 0.0447 1.4441
90.9257 -0.5406 -0.9208 88.6381 -0.8985 -0.7239 1.5381
6.7747 -0.2908 -2.4247 5.8714 -0.0985 -2.2286 0.6377
2.0776 0.0795 -1.1350 0.9033 -0.0636 -0.5514 0.9082
"""
TABLE = np.array([[float(x) for x in line.split()] for line in PUBLISHED.split("\n") if line])
BASES = [
    *((240, 179, 35), (255, 255, 255), (247, 246, 240)),
    *((35, 31, 32), (15, 74, 70), (90, 190, 60)),
]


def test_the_published_pairs() -> None:
    found = difference(TABLE[:, :3], TABLE[:, 3:6])
    assert len(found) == 34
    assert found == pytest.approx(TABLE[:, 6], abs=0.00006)
    assert difference(TABLE[:, 3:6], TABLE[:, :3]) == pytest.approx(TABLE[:, 6], abs=0.00006)


def test_known_colours() -> None:
    lab = to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0], [119, 119, 119]]))
    assert lab[0] == pytest.approx([100, 0, 0], abs=0.02)
    assert lab[1] == pytest.approx([0, 0, 0], abs=0.001)
    assert lab[2] == pytest.approx([53.24, 80.09, 67.20], abs=0.05)
    assert lab[3] == pytest.approx([50.03, 0, 0], abs=0.02)


def test_there_and_back() -> None:
    grid = np.array(list(itertools.product(range(0, 256, 15), repeat=3)))
    assert from_lab(to_lab(grid)) == pytest.approx(grid, abs=0.01)


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("target", [3, 6, 10, 20])
def test_new_colours_are_as_far_away_as_asked(base: tuple[int, int, int], target: float) -> None:
    one, two = new_colours(base, target, key="a product")
    labs = to_lab(np.array([base, one, two]))
    assert difference(labs[0], labs[1:]) == pytest.approx(target, abs=0.1)
    # The two don't go the same way.
    assert float(difference(labs[1], labs[2])) >= target
    assert new_colours(base, target, key="a product") == (one, two)
    assert new_colours(base, target, key="another product") != (one, two)
