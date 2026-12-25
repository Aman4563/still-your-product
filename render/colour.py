"""Colours in the CIE Lab space, the difference between two, and new ones a known step away.

Colours are sRGB levels from 0 to 255, seen under daylight (D65).
"""

import json
import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from render.scene import Floats

WHITE = np.array([0.95047, 1.0, 1.08883])
TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
FROM_XYZ = np.linalg.inv(TO_XYZ)
EDGE = 6 / 29
NEAR_ENOUGH = 0.1
"""A new colour must come this close to the difference that was asked for."""

Rgb = tuple[int, int, int]


def to_lab(rgb: ArrayLike) -> Floats:
    level = np.asarray(rgb, dtype=np.float64) / 255
    linear = np.where(level <= 0.04045, level / 12.92, ((level + 0.055) / 1.055) ** 2.4)
    xyz = linear @ TO_XYZ.T / WHITE
    f = np.where(xyz > EDGE**3, np.cbrt(xyz), xyz / (3 * EDGE**2) + 4 / 29)
    lab: Floats = np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1
    )
    return lab


def from_lab(lab: ArrayLike) -> Floats:
    """May fall outside 0 to 255: such a colour can't be shown."""
    lab = np.asarray(lab, dtype=np.float64)
    y = (lab[..., 0] + 16) / 116
    f = np.stack([y + lab[..., 1] / 500, y, y - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > EDGE, f**3, 3 * EDGE**2 * (f - 4 / 29)) * WHITE
    linear = xyz @ FROM_XYZ.T
    curved = 1.055 * np.maximum(linear, 0.0031308) ** (1 / 2.4) - 0.055
    found: Floats = np.where(linear <= 0.0031308, linear * 12.92, curved) * 255
    return found


def difference(one: ArrayLike, two: ArrayLike) -> Floats:
    """CIEDE2000, written ΔE00, between colours in Lab. 1 can just about be seen side by side."""
    one, two = np.asarray(one, dtype=np.float64), np.asarray(two, dtype=np.float64)
    mean = (np.hypot(one[..., 1], one[..., 2]) + np.hypot(two[..., 1], two[..., 2])) / 2
    grow = 1.5 - 0.5 * np.sqrt(mean**7 / (mean**7 + 25.0**7))
    a1, a2 = one[..., 1] * grow, two[..., 1] * grow
    c1, c2 = np.hypot(a1, one[..., 2]), np.hypot(a2, two[..., 2])
    h1 = np.degrees(np.arctan2(one[..., 2], a1)) % 360
    h2 = np.degrees(np.arctan2(two[..., 2], a2)) % 360
    grey = c1 * c2 == 0
    turn = np.where(grey, 0, (h2 - h1 + 180) % 360 - 180)
    # Exactly opposite hues: the published pairs take the turn as positive from the smaller one.
    turn = np.where((turn == -180) & (h2 > h1), 180, turn)
    light = two[..., 0] - one[..., 0]
    chroma = c2 - c1
    hue = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(turn / 2))
    l_mean, c_mean = (one[..., 0] + two[..., 0]) / 2, (c1 + c2) / 2
    h_sum = h1 + h2
    far = np.abs(h1 - h2) > 180
    h_mean = np.where(far, np.where(h_sum < 360, h_sum + 360, h_sum - 360), h_sum) / 2
    h_mean = np.where(grey, h_sum, h_mean)
    t = (
        1
        - 0.17 * np.cos(np.radians(h_mean - 30))
        + 0.24 * np.cos(np.radians(2 * h_mean))
        + 0.32 * np.cos(np.radians(3 * h_mean + 6))
        - 0.20 * np.cos(np.radians(4 * h_mean - 63))
    )
    s_l = 1 + 0.015 * (l_mean - 50) ** 2 / np.sqrt(20 + (l_mean - 50) ** 2)
    s_c, s_h = 1 + 0.045 * c_mean, 1 + 0.015 * c_mean * t
    bend = 60 * np.exp(-(((h_mean - 275) / 25) ** 2))
    r_t = -2 * np.sqrt(c_mean**7 / (c_mean**7 + 25.0**7)) * np.sin(np.radians(bend))
    l_part, c_part, h_part = light / s_l, chroma / s_c, hue / s_h
    total = l_part**2 + c_part**2 + h_part**2 + r_t * c_part * h_part
    found: Floats = np.sqrt(np.maximum(total, 0))
    return found


def step(base: ArrayLike, way: ArrayLike, target: float) -> Floats:
    """The step in Lab, in one direction, that leads ``target`` away from ``base``."""
    way = np.asarray(way, dtype=np.float64)
    low, high = 0.0, 200.0 / float(np.linalg.norm(way))
    for _ in range(50):
        middle = (low + high) / 2
        if difference(base, base + middle * way) < target:
            low = middle
        else:
            high = middle
    found: Floats = high * way
    return found


def _at(base: Floats, way: Floats, target: float) -> Rgb | None:
    """The colour ``target`` away from ``base`` in one direction, if it can be shown."""
    exact = from_lab(base + step(base, way, target))
    if exact.min() < 0 or exact.max() > 255:
        return None
    # Whole levels move the colour a little. Take the nearest that is as far away as asked.
    steps = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3), axis=-1).reshape(-1, 3)
    near = np.clip(np.rint(exact) + steps, 0, 255)
    off = np.abs(difference(base, to_lab(near)) - target)
    red, green, blue = (int(x) for x in near[int(np.argmin(off))])
    return (red, green, blue) if off.min() <= NEAR_ENOUGH else None


def new_colours(base: Sequence[int], target: float, *, key: object) -> tuple[Rgb, Rgb]:
    """Two colours ``target`` away from ``base``, and at least as far away from each other.

    ``key`` decides which: the same key always gives the same two.
    """
    rng = random.Random(json.dumps([key, target]))  # noqa: S311
    start = to_lab(base)
    found: list[Rgb] = []
    for _ in range(2000):
        way = np.array([rng.gauss(0, 1) for _ in range(3)])
        colour = _at(start, way / np.linalg.norm(way), target)
        if colour is None:
            continue
        found.append(colour)
        for other in found[:-1]:
            if difference(to_lab(other), to_lab(colour)) >= target:
                return other, colour
    raise ValueError(f"no two colours are {target} away from {tuple(base)} and from each other")
