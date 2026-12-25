"""Where a logo can be shifted to without running into other print."""

import math
import random

import numpy as np

from render.scene import Bools

LOGO_SHIFT = 0.05
"""How far a logo is shifted, as a share of the pack's width from the front."""
TURNS = 24
"""Directions that are tried, all the way round."""
APART = 2
"""The two directions are at least this many of them apart."""

Way = tuple[float, float]


def spread(area: Bools, by: int) -> Bools:
    """The same area, larger by some pixels on every side."""
    wide: Bools = area.copy()
    for _ in range(by):
        grown = wide.copy()
        grown[1:] |= wide[:-1]
        grown[:-1] |= wide[1:]
        grown[:, 1:] |= wide[:, :-1]
        grown[:, :-1] |= wide[:, 1:]
        wide = grown
    return wide


def two_ways(
    ink: Bools, busy: Bools, allowed: Bools, step: float, rng: random.Random
) -> tuple[Way, Way]:
    """Two directions, right and down, in which ``ink`` stays in the allowed area and covers the
    least of what is busy. They are next to each other only if one would cover more otherwise.
    ``step`` is the length of the shift in pixels."""
    rows, columns = np.nonzero(ink)
    covered = {}
    for turn in range(TURNS):
        angle = 2 * math.pi * turn / TURNS
        way = (round(math.cos(angle), 6), round(math.sin(angle), 6))
        r, c = rows + round(way[1] * step), columns + round(way[0] * step)
        if min(r.min(), c.min()) < 0 or r.max() >= ink.shape[0] or c.max() >= ink.shape[1]:
            continue
        if allowed[r, c].all():
            covered[turn] = (float(busy[r, c].mean()), way)
    found: list[int] = []
    for _ in range(2):
        free: list[int] = []
        least = math.inf
        for apart in range(APART, 0, -1):
            left = {
                turn: share
                for turn, (share, _way) in covered.items()
                if all(apart <= (turn - other) % TURNS <= TURNS - apart for other in found)
            }
            if left and min(left.values()) < least - 0.001:
                least = min(left.values())
                free = [turn for turn, share in left.items() if share <= least + 0.001]
        if not free:
            raise ValueError("the logo has no room to move")
        found.append(rng.choice(free))
    return covered[found[0]][1], covered[found[1]][1]
