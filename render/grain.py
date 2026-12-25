"""The fine unevenness of a background, for places where print hid it.

The colour of what print hid can be carried in from its edges, but that leaves a spot as smooth as
no paper and no metal is. So noise is added there that varies like the plain background close by:
as much, and with the same streaks if the metal is brushed.
"""

import math

import numpy as np

from render.scene import Bools, Bytes, Singles

FINEST, COARSEST = 3, 12
"""Grain is what is finer than this many pixels: next to small print, and where much was hidden."""
NEAR, FAR = 40, 160
"""The background within this many pixels shows what its grain is like, or a little more of it."""
ALIKE = 20
"""It is the same background if no channel differs by more levels than this."""
ENOUGH = 400
"""So many pixels of plain background have to be seen."""


def most(values: Singles, by: float) -> Singles:
    """The greatest of the values within this many pixels. None may be negative."""
    height, width = values.shape
    found, steps = values.copy(), math.floor(by)
    # The greatest of 1, 2, 4 and so on pixels in a row, from each one to the right.
    runs = [np.pad(values, steps)]
    while 2 ** len(runs) <= 2 * steps + 1:
        last, half = runs[-1], 2 ** (len(runs) - 1)
        runs.append(np.maximum(last[:, :-half], last[:, half:]))
    for down in range(-steps, steps + 1):
        # A row of the disc is covered by two runs that overlap.
        reach = math.floor(math.sqrt(by * by - down * down))
        k = (2 * reach + 1).bit_length() - 1
        row = runs[k][steps + down : steps + down + height]
        for start in (steps - reach, steps + reach + 1 - 2**k):
            np.maximum(found, row[:, start : start + width], out=found)
    return found


def mean(values: Singles, by: int) -> Singles:
    """Averages over squares that reach this far to all sides, taken twice for soft edges."""
    for axis in (0, 1, 0, 1):
        length = values.shape[axis]
        rows = np.moveaxis(values, axis, 0)
        sums = np.zeros((length + 1, *rows.shape[1:]))
        np.cumsum(rows, axis=0, out=sums[1:])
        low = np.maximum(np.arange(length) - by, 0)
        high = np.minimum(np.arange(length) + by + 1, length)
        count = (high - low).reshape(-1, *[1] * (rows.ndim - 1))
        values = np.moveaxis((sums[high] - sums[low]) / count, 0, axis).astype(np.float32)
    return values


def _near(area: Bools, by: int) -> Bools:
    return most(area.astype(np.float32), by) > 0


def _depth(hole: Bools) -> int:
    """About how far the middle of a hole is from its edge, in pixels."""
    free = np.pad(~hole, 1, constant_values=True)
    depth = 0
    while not free.all():
        # The steps grow with the depth, which needn't be exact.
        by = 1 + depth // 4
        free = _near(free, by)
        depth += by
    return depth


def _plain(power: Singles, free: Bools, fine: int) -> Bools:
    """Where a background is as even as most of it. Next to print it seems less so."""
    low = float(np.percentile(power[free], 10))
    usual = float(np.median(power[free & (power <= 4 * low + 0.5)]))
    return free & ~_near(free & (power > 2.5 * usual + 0.3), fine)


def grain(texture: Bytes, plate: Singles, left: int, top: int, hole: Bools) -> Singles:
    """Noise for a hole in the background, whose corner is at ``left``, ``top``. ``plate`` is the
    smooth colour there. 0 if too little can be seen of the background."""
    none = np.zeros((*hole.shape, 3), dtype=np.float32)
    if not hole.any():
        return none
    depth, (height, width) = _depth(hole), hole.shape
    fine = min(max(depth // 8, FINEST), COARSEST)
    reach = min(NEAR + 2 * depth, FAR)
    up, back = min(top, reach), min(left, reach)
    part = texture[top - up : top + height + reach, left - back : left + width + reach]
    values = part.astype(np.float32)
    level = mean(values, fine)
    rest = values - level
    printed: Bools = np.zeros(rest.shape[:2], dtype=bool)
    printed[up : up + height, back : back + width] = hole
    low, high = np.percentile(plate[hole], (2, 98), axis=0)
    same = ((level > low - ALIKE) & (level < high + ALIKE)).all(axis=2)
    free = same & ~_near(printed, 2 * fine + 1)
    if free.sum() < ENOUGH:
        return none
    rough: Singles = (rest**2).mean(axis=2, dtype=np.float32)
    plain = _plain(mean(rough, fine), free, fine)
    if plain.sum() < ENOUGH:
        return none
    # White noise, seen through what the plain background looks like, has all of its patterns.
    white = np.random.default_rng([left, top, height, width]).standard_normal(
        plain.shape, np.float32
    )
    waves = np.fft.rfft2(white / math.sqrt(float(plain.sum())))
    seen = (rest - rest[plain].mean(axis=0)) * plain[..., None]
    for channel in range(3):
        noise = np.fft.irfft2(waves * np.fft.rfft2(seen[..., channel]), plain.shape)
        none[..., channel] = noise[:height, :width]
    return none * hole[..., None]
