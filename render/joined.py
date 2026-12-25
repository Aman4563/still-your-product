"""One whole piece of texture for the front of a scan.

The texture of a scan is cut into pieces. On a few packs a cut runs through the logo or through
words, and nothing there could be moved on the texture. Their front is laid out flat, as one more
piece below the others, and the faces of the front show that piece from then on. A box is laid out
as it is seen straight from the front, a round pack is unrolled.
"""

import math

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bytes = NDArray[np.uint8]

LEAST = 0.35
"""A face belongs to the front if it faces forward at least this much. 1 is straight on."""
ROUND = math.radians(80)
"""A round pack is unrolled this far to both sides."""
BEHIND = 0.004
"""A face this much further back than what covers it lies inside the pack, in metres. Closer behind
it is a fold of the front, and its rim can be seen."""
INNER = 0.003
"""A steep face this far inside the front, in metres, is a crease in it and not the pack's edge."""
RIM = 8
"""Empty rows between the old pieces and the new one. The new one is spread into them, so that no
other colour shows at its edges."""


def _flat(corners: Floats, *, rolled: bool) -> tuple[Floats, Floats, Floats]:
    """Places on the laid-out front, to the right and down, and how far back each corner is. In
    metres. And how much each face faces forward: 1 is straight on, less than 0 is away."""
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-18)
    x, y, down = corners[..., 0], corners[..., 1], -corners[..., 2]
    if not rolled:
        return np.stack([x, down], axis=-1), y, -normals[:, 1]
    far = np.hypot(x, y)
    middle = np.arctan2(x.mean(axis=1), -y.mean(axis=1))
    # The corners of a face lie close together, also where the angle jumps by a whole turn.
    turn = np.arctan2(x, -y) - middle[:, None]
    turn = middle[:, None] + np.remainder(turn + math.pi, 2 * math.pi) - math.pi
    outward = normals[:, 0] * np.sin(middle) - normals[:, 1] * np.cos(middle)
    forward = np.where(np.abs(turn).max(axis=1) < ROUND, outward, -1)
    return np.stack([turn * far.max(), down], axis=-1), -far, forward


def _well_inside(known: NDArray[np.bool_], by: int) -> NDArray[np.bool_]:
    """The pixels that have known ones on all four sides, also this many pixels further on."""
    found = np.ones_like(known)
    for axis in (0, 1):
        for way in (1, -1):
            rows = np.moveaxis(known, axis, 0)[::way]
            before = np.maximum.accumulate(rows, axis=0)
            here = np.zeros_like(rows)
            here[by:] = before[: len(rows) - by]
            found &= np.moveaxis(here[::way], 0, axis)
    return found


def _draw(
    places: Floats, back: Floats, spots: Floats, width: int, height: int
) -> tuple[Floats, Floats, Ints]:
    """What lies at each pixel of the new piece: a place on the old texture, how far back, and the
    number of the face. Of two faces, the one in front counts."""
    found = np.zeros((height, width, 2))
    depth = np.full((height, width), np.inf)
    owner = np.full((height, width), -1)
    one, two = places[:, 1] - places[:, 0], places[:, 2] - places[:, 0]
    areas = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    low = np.clip(np.floor(places.min(axis=1)), 0, [width, height]).astype(int)
    high = np.clip(np.ceil(places.max(axis=1)), 0, [width, height]).astype(int)
    for i in np.flatnonzero((np.abs(areas) > 1e-9) & (high > low).all(axis=1)):
        (x0, y0), (x1, y1) = low[i], high[i]
        x = np.arange(x0, x1) + 0.5 - places[i, 0, 0]
        y = (np.arange(y0, y1) + 0.5 - places[i, 0, 1])[:, None]
        b = (x * two[i, 1] - y * two[i, 0]) / areas[i]
        c = (y * one[i, 0] - x * one[i, 1]) / areas[i]
        weights = np.stack([1 - b - c, b, c], axis=-1)
        z = weights @ back[i]
        window = np.s_[y0:y1, x0:x1]
        nearer = (weights.min(axis=-1) >= -1e-9) & (z < depth[window])
        depth[window][nearer] = z[nearer]
        found[window][nearer] = weights[nearer] @ spots[i]
        owner[window][nearer] = i
    return found, depth, owner


def _between(texture: Bytes, spots: Floats) -> Floats:
    """The colours at places between the pixels of a texture."""
    place = spots - 0.5
    whole = np.floor(place).astype(int)
    part = (place - whole)[..., None]
    found = np.zeros((*spots.shape[:-1], 3))
    for down in (0, 1):
        for right in (0, 1):
            weight = np.abs(1 - down - part[..., 1, :]) * np.abs(1 - right - part[..., 0, :])
            row = np.clip(whole[..., 1] + down, 0, texture.shape[0] - 1)
            column = np.clip(whole[..., 0] + right, 0, texture.shape[1] - 1)
            found += weight * texture[row, column]
    return found


def _spread(colours: Floats, known: NDArray[np.bool_]) -> Floats:
    """Carry the colours at the edges some pixels outward."""
    colours, known = colours.copy(), known.copy()
    for _ in range(RIM // 2):
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            beside, there = np.roll(colours, step, axis), np.roll(known, step, axis)
            new = there & ~known
            colours[new] = beside[new]
            known |= new
    return colours


def join_front(
    vertices: Floats, faces: Ints, uv: Floats, texture: Bytes, *, rolled: bool
) -> tuple[Floats, Bytes]:
    """New texture positions for the corners of all faces, and the new texture.

    The front faces -y. ``rolled`` is for round packs. Texture positions are parts of the width and
    height."""
    height, width = texture.shape[:2]
    spots = uv * [width, height]
    places, back, forward = _flat(vertices[faces], rolled=rolled)
    front = forward > LEAST
    one, two = spots[:, 1] - spots[:, 0], spots[:, 2] - spots[:, 0]
    a, b = places[:, 1] - places[:, 0], places[:, 2] - places[:, 0]
    pixels = np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0])[front].sum()
    metres = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[front].sum()
    # As many pixels as the front had before, and a rim around it.
    scale = math.sqrt(pixels / metres)
    places = (places - places[front].min(axis=(0, 1))) * scale + RIM / 2
    wide, tall = (math.ceil(end + RIM / 2) for end in places[front].max(axis=(0, 1)))
    kept = np.flatnonzero(front)
    drawn, depth, owner = _draw(places[kept], back[kept], spots[kept], wide, tall)

    def uncovered(some: Ints) -> NDArray[np.bool_]:
        """Whether nothing lies far in front of the middle of some faces."""
        column, row = places[some].mean(axis=1).astype(int).T
        found: NDArray[np.bool_] = back[some].mean(axis=1) <= depth[row, column] + BEHIND
        return found

    steep = np.flatnonzero((forward > 0) & ~front)
    column, row = np.clip(places[steep].astype(int), 0, [wide - 1, tall - 1]).transpose(2, 0, 1)
    inner = _well_inside(np.isfinite(depth), round(INNER * scale))[row, column].all(axis=1)
    creases = steep[inner][uncovered(steep[inner])]
    kept = np.concatenate([kept, creases])
    if len(creases):
        drawn, depth, owner = _draw(places[kept], back[kept], spots[kept], wide, tall)
    known = np.isfinite(depth)
    piece = _spread(_between(texture, drawn), known)
    # A face inside the pack keeps its old piece, unless a part of it can be seen.
    shown = kept[np.isin(np.arange(len(kept)), owner) | uncovered(kept)]
    whole = np.zeros((height + tall, max(width, wide), 3), dtype=np.uint8)
    whole[:height, :width] = texture
    whole[height:, :wide] = np.clip(np.rint(piece), 0, 255)
    spots[shown] = places[shown] + [0, height]
    return spots / [whole.shape[1], whole.shape[0]], whole
