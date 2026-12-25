"""The search for places that a logo can move to."""

import math
import random

import numpy as np
import pytest

from render.shift import spread, two_ways


def sheet() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ink = np.zeros((200, 300), dtype=bool)
    ink[80:120, 100:200] = True
    return ink, np.zeros_like(ink), np.ones_like(ink)


def test_two_directions_are_apart_and_the_seed_decides() -> None:
    found = {two_ways(*sheet(), 20.0, random.Random(seed)) for seed in range(20)}
    assert len(found) > 10
    for one, two in found:
        assert math.hypot(*one) == pytest.approx(1, abs=1e-5)
        turn = math.degrees(math.acos(min(1, one[0] * two[0] + one[1] * two[1])))
        assert turn > 29


def test_a_logo_moves_away_from_other_print() -> None:
    ink, busy, allowed = sheet()
    busy[122:] = True
    for seed in range(20):
        for _, down in two_ways(ink, busy, allowed, 20.0, random.Random(seed)):
            assert down <= 0.1


def test_the_second_direction_covers_as_little_as_it_can() -> None:
    ink, busy, allowed = sheet()
    busy[:, 202:] = busy[:78] = busy[125:] = True
    for seed in range(10):
        one, two = two_ways(ink, busy, allowed, 20.0, random.Random(seed))
        assert one == (-1.0, 0.0) or one[0] < -0.9
        assert two[0] < 0


def test_two_free_directions_side_by_side_are_better_than_one_over_print() -> None:
    ink, busy, allowed = sheet()
    busy[:80] = busy[126:] = busy[:, :99] = True
    for seed in range(10):
        ways = two_ways(ink, busy, allowed, 20.0, random.Random(seed))
        turns = sorted(math.degrees(math.atan2(down, right)) for right, down in ways)
        assert turns == pytest.approx([0, 15], abs=0.1)


def test_a_logo_stays_where_it_is_allowed() -> None:
    ink, busy, allowed = sheet()
    allowed[:, :95] = False
    for seed in range(20):
        for right, _ in two_ways(ink, busy, allowed, 20.0, random.Random(seed)):
            assert right * 20 > -6
    allowed[:] = ink
    with pytest.raises(ValueError, match="no room"):
        two_ways(ink, busy, allowed, 20.0, random.Random(0))


def test_an_area_spreads_on_every_side() -> None:
    area = np.zeros((9, 9), dtype=bool)
    area[4, 4] = True
    wide = spread(area, 2)
    assert wide.sum() == 13 and wide[2, 4] and wide[4, 6] and not wide[2, 2]
    assert area.sum() == 1
