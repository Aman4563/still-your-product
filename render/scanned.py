"""Known changes to the scanned labels, made on the texture.

Print is lifted off its background and set down again. New letters are copies of letters on the same
label, so they have its print and its wear. What was removed is filled from the background beside
it. A sham lifts the same print and puts it back where it was. ``render/regions`` says where it is.

An outline or a shadow beneath the letters runs from one letter to the next, so it can't be copied
letter by letter. It is drawn anew around the new letters.

Lengths are pixels of the texture.
"""

import hashlib
import math
import random
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from render import invented
from render.colour import Rgb, from_lab, new_colours, step, to_lab
from render.grain import grain, most
from render.invented import COLOUR_STEPS, REACH, SQUEEZE
from render.marks import (
    Glow,
    Glyph,
    MarkedColour,
    MarkedLine,
    MarkedPattern,
    Marks,
    Spot,
    load_marks,
)
from render.scene import (
    TORN,
    Altered,
    Bools,
    Bytes,
    Floats,
    Ints,
    Letter,
    Outline,
    Scene,
    Singles,
    scan_front,
)
from render.shift import LOGO_SHIFT, Way, spread, two_ways
from render.wording import Front, Line, Sign, rewrite, within_reach
from stillyourproduct.products import load_products
from stillyourproduct.types import Change

Back = Callable[[Floats, Floats], tuple[Floats, Floats]]
"""From a place in the changed texture to the place that its print comes from."""

GROW = 3
"""Print reaches this far out of what is plainly ink. Its edges are soft."""
SOFT = 2
"""Over this many more pixels a change fades out."""
EDGE = GROW + SOFT + 1
SPECK = 2
"""Background is trusted where it is more than twice this wide."""
BESIDE = 4
"""The edge of a part of the background can be this far from where it is marked."""
FULL = 0.9
"""Print hides its background where it stands out by this share of the most nearby."""
STRAIGHT = 0.3
"""Print is copied pixel by pixel if its direction changes by less than this, in degrees."""
EVEN = 0.005
"""And if its size changes by less than this share."""
GAPS = (-0.03, 0.05)
"""How far the gaps between letters may shrink and grow in a new word, in heights of a capital."""
NEARBY = 0.05
"""Letters are close where they are next to each other at heights that differ by less than this."""
RANGE = (5, 95)
"""New letters come no closer to each other than the closest of a line. They leave no more air than
the furthest, if letters of the line go beneath others. A few don't count at either end, in percent.
"""
LEAST_SPACE = 0.85
"""The space between two words may shrink to this share, if the new words need more room."""
LEVEL = 0.25
"""Lines are level with each other if they differ by less than this, in heights of a capital."""
PARALLEL = 3.0
"""Lines run the same way if their directions differ by no more than this, in degrees."""
ODD = 0.06
"""A capital isn't copied if its height differs from that of its line by more than this share."""
SAME_SIZE = 0.03
"""Letters are copied only between lines whose capitals differ by less than this."""
THIN = 0.02
"""A line up to about twice as wide as this isn't part of a letter, in heights of a capital."""
SLIVER = 0.06
"""So close to a cut print can belong to the letter behind it; in heights of a capital."""
SURE = 0.9
"""Print that hides at least this share of its background is no soft edge."""
SPARE = 4
"""The soft edge of a letter ends this far above and below its ink."""
PALE = 0.25
"""A pale part of a letter has at least this share of its colour."""
BLURS = (3, 6, 12)
"""Light is scattered as by blurs of these widths, in standard deviations."""
BRIGHT = np.array([0.299, 0.587, 0.114], dtype=np.float32)
"""What red, green and blue add to the brightness, as pictures keep it that hold it apart from their
colours."""
NAME_SIZES = tuple(round(0.9**k, 3) for k in range(12))
"""A new brand name is this large, as a share of what fits into the old logo's place."""
MIXED = 7
"""The edges of print on the main colour are mixed colours over up to this many pixels."""
THIRD = 0.5, 45
"""A pixel is no mixture of two colours if it differs from every one by more than this share of what
they differ by, and by more than this many levels."""
NEXT = 4
"""So many rounds of averaging do for the background that close to where it is seen."""
TALLEST = 1024
"""No letter is taller than this."""
TILE = 1024
"""Colours are changed in squares of this size, to save memory."""


# Lifting print off its background


def _inside(corners: Sequence[Spot], left: int, top: int, shape: tuple[int, int]) -> Bools:
    """The pixels of a part of the texture whose middles lie in an outline."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
    x, y = x + left, y + top
    found: Bools = np.zeros(shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(corners, [*corners[1:], corners[0]], strict=True):
        if y0 != y1:
            crossed = (y >= min(y0, y1)) & (y < max(y0, y1))
            found ^= crossed & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return found


def _double(small: Singles) -> Singles:
    """Twice as many rows and columns, with smooth steps between them."""
    for axis in (0, 1):
        small = np.moveaxis(small, axis, 0)
        edge = np.concatenate([small[:1], small, small[-1:]])
        rows = np.empty((2 * len(small), *small.shape[1:]), dtype=np.float32)
        rows[0::2] = 0.75 * small + 0.25 * edge[:-2]
        rows[1::2] = 0.75 * small + 0.25 * edge[2:]
        small = np.moveaxis(rows, 0, axis)
    return small


def _fill_in(picture: Singles, known: Bools, rounds: int = 12) -> Singles:
    """Carry the known colours smoothly into the rest. A few ``rounds`` do next to what is known."""
    height, width = known.shape
    weight = known.astype(np.float32)[..., None]
    if min(height, width) < 2 or known.all():
        mean = (picture * weight).sum(axis=(0, 1)) / max(float(weight.sum()), 1.0)
        return np.where(known[..., None], picture, mean).astype(np.float32)
    # The same at half the size, where each pixel is the mean of what is known of four.
    wide = ((0, height % 2), (0, width % 2), (0, 0))
    total, count = (
        np.add.reduceat(
            np.add.reduceat(np.pad(part, wide), range(0, height, 2)), range(0, width, 2), 1
        )
        for part in (picture * weight, weight)
    )
    small = _fill_in((total / np.maximum(count, 1)).astype(np.float32), count[..., 0] > 0)
    found = np.where(known[..., None], picture, _double(small)[:height, :width])
    # Averaging takes away the steps of the smaller picture.
    for _ in range(rounds):
        edge = np.pad(found, ((1, 1), (1, 1), (0, 0)), mode="edge")
        mean = (edge[2:, 1:-1] + edge[:-2, 1:-1] + edge[1:-1, 2:] + edge[1:-1, :-2]) / 4
        found = np.where(known[..., None], picture, mean)
    return found.astype(np.float32)


def _reached(start: Bools, free: Bools) -> Bools:
    """Everything that can be reached from some places where the way is free."""
    found: Bools = start & free
    count = 0
    while count < (count := int(found.sum())):
        # Go down, up, right and left as far as the way is free.
        for turn in (np.s_[:, :], np.s_[::-1, :]):
            for here, way in ((found[turn], free[turn]), (found.T[turn], free.T[turn])):
                for i in range(1, len(here)):
                    here[i] |= here[i - 1] & way[i]
    return found


def _closed(area: Bools) -> Bools:
    """An area with its holes, which are what can't be reached from outside."""
    free = np.pad(~area, 1, constant_values=True)
    rim = np.ones_like(free)
    rim[1:-1, 1:-1] = False
    found: Bools = ~_reached(rim, free)[1:-1, 1:-1]
    return found


def _shine(print_: Singles, glow: Glow) -> Singles:
    """The light that some print scatters around it. It is given as what it adds to its ground."""
    height, width = (length + 3 * max(BLURS) for length in print_.shape[:2])
    waves = np.fft.fftfreq(height)[:, None] ** 2 + np.fft.rfftfreq(width) ** 2
    bright, tint = (np.zeros(waves.shape, dtype=np.float32) for _ in range(2))
    for size, one, two in zip(BLURS, glow[:3], glow[3:], strict=True):
        blur = np.exp(-2 * (math.pi * size) ** 2 * waves).astype(np.float32)
        bright += one * blur
        tint += two * blur
    parts = np.fft.rfft2(print_, (height, width), axes=(0, 1))
    grey = parts @ BRIGHT
    parts = parts * tint[..., None] + (grey * (bright - tint))[..., None]
    light = np.fft.irfft2(parts, (height, width), axes=(0, 1))
    return light[: print_.shape[0], : print_.shape[1]].astype(np.float32)


@dataclass(frozen=True)
class _Lifted:
    """A part of the texture, with its print apart from its background."""

    left: int
    top: int
    picture: Singles
    plate: Singles
    """The background without this print, but still with the light that it scatters."""
    dark: Singles
    """The background without that light."""
    ink: Bools
    cover: Singles
    """1 on this print and close around it, then fading to 0."""
    cells: Ints
    """Which piece of print each pixel belongs to, or -1."""
    share: Singles
    """How much of its background each pixel of print hides, from 0 to 1."""
    layer: Singles
    """What the print adds to the part of the background that it doesn't hide."""
    brings: Bools
    """Where print that is set elsewhere brings its own surroundings along, with their grain."""
    glow: Glow


def _softly(area: Bools, times: int) -> Singles:
    """1 in an area and 0 outside, with an edge that is averaged a few times."""
    found = area.astype(np.float32)
    for _ in range(times):
        edge = np.pad(found, 1, mode="edge")
        found = 0.5 * edge[1:-1] + 0.25 * (edge[2:] + edge[:-2])
        found = 0.5 * found[:, 1:-1] + 0.25 * (found[:, 2:] + found[:, :-2])
    return found


def _mixture(picture: Singles, one: Singles, other: Singles) -> Singles:
    """How much of the other of two colours is in each pixel, which is a mixture of both."""
    way = other - one
    part = ((picture - one) * way).sum(axis=2) / np.maximum((way**2).sum(axis=2), 1)
    found: Singles = np.clip(part, 0, 1)
    return found


def _lift(
    texture: Bytes,
    cells: Sequence[Sequence[Spot]],
    contrast: float,
    margin: int,
    grounds: Sequence[Sequence[Spot]] = (),
    glow: Glow = (0, 0, 0, 0, 0, 0),
    hidden: Callable[[Singles], Bools] | None = None,
    solid: Sequence[Sequence[Spot]] = (),
) -> _Lifted:
    """Lift the print in some outlines, which lie side by side on plain background. Each part of the
    background in ``grounds`` is filled by itself, if anything of it can be seen there or near.
    ``hidden`` tells where the background isn't plain, although it may look so. What lies in
    ``solid`` is print in any case."""
    corners = np.array([corner for cell in cells for corner in cell])
    left, top = (max(0, math.floor(low) - margin) for low in corners.min(axis=0))
    right, bottom = (math.ceil(high) + margin for high in corners.max(axis=0))
    picture = texture[top:bottom, left:right].astype(np.float32)
    shape = (picture.shape[0], picture.shape[1])
    number: Ints = np.full(shape, -1, dtype=np.int64)
    for i, cell in enumerate(cells):
        number[_inside(cell, left, top, shape)] = i
    area = number >= 0
    whole: Bools = np.zeros(shape, dtype=bool)
    for outline in solid:
        whole |= _inside(outline, left, top, shape)
    free = area & ~whole & ~hidden(picture) if hidden else area & ~whole
    # Start from the rim of the outlines, then use everything that isn't ink.
    known = free & spread(~area, 3)
    parts = [_inside(ground, left, top, shape) for ground in grounds]
    edges = [spread(part, BESIDE) & spread(~part, BESIDE) for part in parts]
    clear, light = picture, np.zeros_like(picture)
    # Without the light of the print its background looks a little different. So does the light, if
    # the background does.
    for more in reversed(range(4 if any(glow) else 3)):
        plate = _fill_in(clear, known & ~np.logical_or.reduce([~area, *parts, *edges]))
        least = np.full(shape, np.inf, dtype=np.float32)
        for part, edge in zip(parts, edges, strict=True):
            plain = part & ~edge
            seen = known & plain
            if not seen.any():
                seen = (free if hidden else ~area) & plain
            if seen.any():
                inner = _fill_in(clear, seen)
                # No edge is quite as sharp as it is marked, or quite in its place.
                mixed = plate + (inner - plate) * _mixture(clear, plate, inner)[..., None]
                least[edge] = np.minimum(least, np.linalg.norm(clear - mixed, axis=2))[edge]
                plate += (inner - plate) * _softly(part, SOFT)[..., None]
        away = np.minimum(np.linalg.norm(clear - plate, axis=2), least)
        ink = area & (whole | (away > contrast))
        # A speck of what looks like background between letters is more likely part of the print.
        known = free & ~spread(ink & (free | whole), EDGE)
        known &= spread(~spread(~known, SPECK), SPECK)
        if not (known.any() or grounds):
            raise ValueError("no background can be seen around the print")
        if more and any(glow):
            light = _shine((picture - plate) * spread(ink, GROW)[..., None], glow)
            clear = picture - light
    cover = np.zeros(shape, dtype=np.float32)
    wide = spread(ink, GROW)
    for _ in range(SOFT + 1):
        cover += wide
        wide = spread(wide, 1)
    cover = (cover * area / (SOFT + 1)).astype(np.float32)
    share = cover * np.clip(away / np.maximum(FULL * most(away * ink, EDGE), 1), 0, 1)
    share[whole & area] = 1
    dark, plate = plate, plate + light
    layer = picture - (picture + (plate - picture) * cover[..., None]) * (1 - share[..., None])
    rest = share, layer, cover > 0, glow
    return _Lifted(left, top, picture, plate, dark, ink, cover, number, *rest)


def _sample(values: Singles, x: Floats, y: Floats) -> Singles:
    """Values between pixels. Nothing outside. ``x`` and ``y`` are counted in whole pixels."""
    height, width = values.shape[:2]
    column, row = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - column).astype(np.float32), (y - row).astype(np.float32)
    found = np.zeros((*x.shape, *values.shape[2:]), dtype=np.float32)
    for down, right, part in (
        *((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx)),
        *((1, 0, fy * (1 - fx)), (1, 1, fy * fx)),
    ):
        r, c = row + down, column + right
        inside = (r >= 0) & (r < height) & (c >= 0) & (c < width) & (part > 0)
        weight = part[inside]
        found[inside] += values[r[inside], c[inside]] * (
            weight[:, None] if values.ndim == 3 else weight
        )
    return found


class _Canvas:
    """A part of the texture that loses some print, and the print that is set there anew.

    ``clear``, ``light`` and ``write`` work on a copy of the texture. Lines can be so close that new
    letters of one reach to where another was. So each step is taken for all of them before the next
    one: the old print goes, then its light, and then the new print is set."""

    def __init__(self, lifted: _Lifted, gone: Iterable[int]) -> None:
        self.left, self.top = lifted.left, lifted.top
        self.plate, self.dark, self.glow = lifted.plate, lifted.dark, lifted.glow
        goes = np.isin(lifted.cells, list(gone))
        self.cover = lifted.cover * goes
        self.old = (lifted.layer - lifted.share[..., None] * lifted.dark) * goes[..., None]
        """What the old print added to its background."""
        self.layer = np.zeros_like(lifted.picture)
        self.share = np.zeros_like(lifted.cover)
        """How much of what was here before the new print hides."""
        self.kept = np.zeros_like(lifted.cover)
        """1 where the new print brings its own surroundings along."""

    @property
    def window(self) -> tuple[slice, slice]:
        height, width = self.cover.shape
        return np.s_[self.top : self.top + height, self.left : self.left + width]

    def clear(self, page: Singles, changed: Bools) -> None:
        """Take the old print away."""
        here = page[self.window]
        here += (self.plate - here) * self.cover[..., None]
        changed[self.window] |= self.cover > 0

    def light(self, page: Singles, changed: Bools) -> None:
        """Take away the light that the old print scattered, and add that of the new print."""
        if any(self.glow):
            new = self.layer - self.share[..., None] * self.dark
            more = _shine(new - self.old, self.glow)
            page[self.window] += more
            changed[self.window] |= np.abs(more).max(axis=2) > 0.5

    def roughen(self, page: Singles, texture: Bytes) -> None:
        """Give the background its grain where the old print hid it."""
        bare = self.cover * (1 - self.kept)
        if bare.any():
            noise = grain(texture, self.plate, self.left, self.top, bare > 0)
            page[self.window] += noise * bare[..., None]

    def add(self, lifted: _Lifted, part: Bools, back: Back, where: Singles | None = None) -> None:
        """Set a part of some print on top of what is set already. Only a share of it is set, if
        ``where`` is given."""
        layer, share = lifted.layer * part[..., None], lifted.share * part
        self._set(layer, share, lifted.brings & part, (lifted.left, lifted.top), back, where)

    def paint(self, colour: Singles, cover: Singles, back: Back) -> None:
        """Set print of a colour of its own."""
        self._set(colour * cover[..., None], cover, cover > 0, (0, 0), back)

    def _set(
        self,
        layer: Singles,
        share: Singles,
        brings: Bools,
        corner: tuple[int, int],
        back: Back,
        where: Singles | None = None,
    ) -> None:
        rows, columns = np.mgrid[0 : self.cover.shape[0], 0 : self.cover.shape[1]]
        x, y = back(columns + self.left + 0.5, rows + self.top + 0.5)
        x, y = x - corner[0] - 0.5, y - corner[1] - 0.5
        near = (x > -1) & (x < share.shape[1]) & (y > -1) & (y < share.shape[0])
        here = np.ones(int(near.sum()), dtype=np.float32) if where is None else where[near]
        hides = _sample(share, x[near], y[near]) * here
        self.layer[near] *= 1 - hides[:, None]
        self.layer[near] += _sample(layer, x[near], y[near]) * here[:, None]
        self.share[near] += (1 - self.share[near]) * hides
        kept = _sample(brings.astype(np.float32), x[near], y[near])
        self.kept[near] = np.maximum(self.kept[near], kept)

    def write(self, page: Singles, changed: Bools) -> None:
        """Put the new print on what is on the page by now."""
        here = page[self.window]
        here *= 1 - self.share[..., None]
        here += self.layer
        changed[self.window] |= self.share > 0


def _printed(texture: Bytes, canvases: Sequence[_Canvas]) -> tuple[Bytes, Bools, Bools]:
    """The texture with all new print in place of the old, where it changed, and in which of these
    places only because of the light that print scatters."""
    page = texture.astype(np.float32)
    print_, light = (np.zeros(texture.shape[:2], dtype=bool) for _ in range(2))
    for canvas in canvases:
        canvas.clear(page, print_)
    for canvas in canvases:
        canvas.light(page, light)
    for canvas in canvases:
        canvas.roughen(page, texture)
    for canvas in canvases:
        canvas.write(page, print_)
    found, changed = texture.copy(), print_ | light
    found[changed] = np.clip(np.rint(page[changed]), 0, 255).astype(np.uint8)
    return found, changed, light & ~print_


# Words


class _Frame(NamedTuple):
    """How print lies on the texture at one place. The parts are explained at ``Glyph``."""

    turn: float
    wide: float
    tall: float
    lean: float

    def spot[Place: (float, Floats)](self, along: Place, high: Place) -> tuple[Place, Place]:
        """How far to the right and down a place of the print is, from the start of a letter."""
        turn = math.radians(self.turn)
        along = along * self.wide + high * self.tall * math.tan(math.radians(self.lean))
        high = high * self.tall
        cos, sin = math.cos(turn), math.sin(turn)
        return along * cos + high * sin, along * sin - high * cos

    def of[Place: (float, Floats)](self, x: Place, y: Place) -> tuple[Place, Place]:
        """The other way round: how far along the base line and above it a place is."""
        turn = math.radians(self.turn)
        high = x * math.sin(turn) - y * math.cos(turn)
        along = x * math.cos(turn) + y * math.sin(turn)
        aside = high * math.tan(math.radians(self.lean))
        return (along - aside) / self.wide, high / self.tall

    def like(self, other: "_Frame") -> bool:
        """Whether print can be copied between the two pixel by pixel."""
        turned = math.remainder(self.turn - other.turn, 360), self.lean - other.lean
        sizes = self.wide / other.wide, self.tall / other.tall
        return max(map(abs, turned)) < STRAIGHT and all(abs(size - 1) < EVEN for size in sizes)


def _frame(glyph: Glyph) -> _Frame:
    return _Frame(glyph.turn, glyph.wide, glyph.tall, glyph.lean)


class _BaseLine:
    """The line on which the letters of a marked line stand. It may bend."""

    def __init__(self, letters: Sequence[Glyph]) -> None:
        x, y, wide = np.array([[g.x, g.y, g.wide] for g in letters]).T
        steps = np.hypot(np.diff(x), np.diff(y)) / ((wide[1:] + wide[:-1]) / 2)
        self.left: Floats = np.concatenate([[0], np.cumsum(steps)])
        """How far along the line the ink of each letter starts."""
        last = letters[-1]
        turn, length = math.radians(last.turn), last.width * last.wide
        self.along = np.append(self.left, self.left[-1] + last.width)
        self.x = np.append(x, last.x + length * math.cos(turn))
        self.y = np.append(y, last.y + length * math.sin(turn))
        self.middles = self.left + [g.width / 2 for g in letters]
        frames = np.array([_frame(g) for g in letters])
        frames[:, 0] = np.degrees(np.unwrap(np.radians(frames[:, 0])))
        self.frames = frames

    def at(self, along: float, up: float = 0) -> Spot:
        """A place above the line. Beyond its ends the line goes straight on."""
        over = along - float(np.clip(along, self.along[0], self.along[-1]))
        x, y = (float(np.interp(along, self.along, ends)) for ends in (self.x, self.y))
        right, down = self.frame(along).spot(over, up)
        return x + right, y + down

    def frame(self, along: float) -> _Frame:
        """How print lies on the texture at a place of the line."""
        parts = (np.interp(along, self.middles, part) for part in self.frames.T)
        return _Frame(*(float(part) for part in parts))

    def outline(self, start: float, stop: float, high: float, low: float) -> list[Spot]:
        """Around a piece of the line."""
        bends = not _Frame(*self.frames.min(axis=0)).like(_Frame(*self.frames.max(axis=0)))
        inner = [a for a in self.along if start < a < stop] if bends else []
        spots = [start, *inner, stop]
        return [self.at(a, high) for a in spots] + [self.at(a, -low) for a in reversed(spots)]


def _spots(text: str) -> dict[int, int]:
    """Which of a line's letters stands at each place of its text."""
    return {place: i for i, place in enumerate(p for p, char in enumerate(text) if char != " ")}


def _usual(line: MarkedLine, i: int) -> bool:
    """Whether a letter looks like the others of its line, so that it can be copied.

    Light and wear change the ink of some. A capital or a figure can be larger or smaller than the
    others, as at the ends of a line that is drawn in perspective."""
    glyph = line.letters[i]
    for alike in (str.isupper, str.isdigit):
        if alike(glyph.char):
            plain = [g for g in line.letters if alike(g.char) and _plain(g.char)]
            high = float(np.median([g.high for g in plain or [glyph]]))
            if _plain(glyph.char) and abs(glyph.high - high) > max(ODD * line.cap, 1.5):
                return False
    return i not in line.worn


def _plain(char: str) -> bool:
    """Whether a letter has no accent."""
    return len(unicodedata.normalize("NFD", char)) == 1


@cache
def front(product_id: str) -> Front:
    """The marked words. A letter can be copied to every line of the same print."""
    marks = load_marks(product_id)
    lines: list[tuple[Sign | None, ...]] = []
    copied: list[list[Sign]] = []
    for number, line in enumerate(marks.lines):
        left = _BaseLine(line.letters).left
        signs: list[Sign | None] = [None] * len(line.text)
        copied.append([])
        for place, i in _spots(line.text).items():
            glyph = line.letters[i]
            free = i not in line.fused and i + 1 not in line.fused
            sign = Sign(
                *(glyph.char, glyph.width, float(left[i]), glyph.high, glyph.low, free),
                source=(number, place),
            )
            signs[place] = sign
            if free and glyph.char.isalnum() and _usual(line, i):
                copied[number].append(sign)
        lines.append(tuple(signs))
    found = []
    for line, signs_here in zip(marks.lines, lines, strict=True):
        up, down = line.room or (math.inf, math.inf)
        pool = [
            sign
            for other, there in zip(marks.lines, copied, strict=True)
            if other.print == line.print and abs(other.cap / line.cap - 1) < SAME_SIZE
            for sign in there
            if sign.high <= up and sign.low <= down
        ]
        near = within_reach(pool, signs_here, REACH * line.cap)
        found.append(Line(signs_here, line.cap, near, line.print))
    return Front(tuple(found), marks.wide, marks.tall)


# Where new letters stand


@dataclass(frozen=True)
class _Word:
    begin: int
    """Which of the line's letters it starts with."""
    old: Sequence[Glyph]
    new: Sequence[Glyph]
    ends: Sequence[tuple[float, float]] = ()
    """The smallest and the largest gap that the shapes of two new letters allow."""


def _shape(lifted: _Lifted, cell: int, glyph: Glyph) -> tuple[Floats, Floats]:
    """How far the ink of a letter is from its left end and from its right end, at each height."""
    y, x = np.argwhere((lifted.cells == cell) & (lifted.share > 0.5)).T + 0.5
    along, high = _frame(glyph).of(x + lifted.left - glyph.x, y + lifted.top - glyph.y)
    height = np.rint(high).astype(int) + TALLEST
    left, right = (np.full(2 * TALLEST, np.inf) for _ in range(2))
    np.minimum.at(left, height, along - 0.5)
    np.minimum.at(right, height, glyph.width - along - 0.5)
    return left, right


def _apart(one: tuple[Floats, Floats], two: tuple[Floats, Floats], slack: int) -> float:
    """How far two letters are from each other where they are closest, if one starts where the other
    ends. ``slack`` is how much higher or lower the closest place of the second may be."""
    moves = range(-slack, slack + 1)
    return min(float((one[1] + np.roll(two[0], move)).min()) for move in moves)


def _gaps(
    total: float, ends: Sequence[tuple[float, float]], low: float, high: float
) -> list[float]:
    """Gaps that add up to a total, as even as the shapes of the letters allow."""

    def row(even: float) -> list[float]:
        return [min(max(even, least), most) for least, most in ends]

    for _ in range(40):
        even = (low + high) / 2
        low, high = (even, high) if sum(row(even)) < total else (low, even)
    return row(high)


def _side(marks: Marks, number: int) -> str:
    """Whether a line is level with others at its left, at its right or in its middle."""
    mine = marks.lines[number]
    turn = math.radians(float(np.mean([glyph.turn for glyph in mine.letters])))
    cos, sin = math.cos(turn), math.sin(turn)

    def ends(line: MarkedLine) -> tuple[float, float]:
        start, last = line.letters[0], line.letters[-1]
        stop = last.x * cos + last.y * sin + last.width * last.wide
        return start.x * cos + start.y * sin, stop

    left, right = ends(mine)
    votes = {"left": 0, "right": 0, "middle": 0}
    for i, other in enumerate(marks.lines):
        turned = math.remainder(other.letters[0].turn - mine.letters[0].turn, 360)
        if i == number or abs(turned) > PARALLEL:
            continue
        a, b = ends(other)
        slack = LEVEL * min(mine.cap, other.cap)
        votes["left"] += abs(a - left) < slack
        votes["right"] += abs(b - right) < slack
        votes["middle"] += abs(a + b - left - right) / 2 < slack
    return max(votes, key=lambda side: votes[side]) if any(votes.values()) else "middle"


def _places(
    base: _BaseLine, cap: float, words: Sequence[_Word], side: str
) -> list[tuple[list[float], Sequence[Glyph]]]:
    """Where along the line the letters of new words start.

    Letters and words keep their gaps. Words that follow each other move together, so that the line
    stays level with others at one side. New words between two old ones stay between them."""
    runs: list[list[_Word]] = []
    for word in words:
        if runs and runs[-1][-1].begin + len(runs[-1][-1].old) == word.begin:
            runs[-1].append(word)
        else:
            runs.append([word])
    found: list[tuple[list[float], Sequence[Glyph]]] = []
    for run in runs:
        rows, ends, wide = [], [], []
        for word in run:
            count = len(word.old) - 1
            start = float(base.left[word.begin])
            stop = float(base.left[word.begin + count]) + word.old[-1].width
            ends.append((start, stop))
            if list(word.new) == list(word.old):
                rows.append([float(base.left[word.begin + i]) - start for i in range(count + 1)])
                wide.append(stop - start)
                continue
            was, ink = (sum(glyph.width for glyph in part) for part in (word.old, word.new))
            gap = (stop - start - was) / max(count, 1)
            low, high = (gap + part * cap for part in GAPS)
            row = [0.0]
            gaps = _gaps(stop - start - ink, word.ends or [(low, high)] * count, low, high)
            for glyph, gap in zip(word.new, gaps, strict=False):
                row.append(row[-1] + glyph.width + gap)
            rows.append(row)
            wide.append(row[-1] + word.new[-1].width)
        spaces = [b[0] - a[1] for a, b in pairwise(ends)]
        room = ends[-1][1] - ends[0][0]
        if sum(wide) + sum(spaces) > room and spaces:
            share = max(LEAST_SPACE, (room - sum(wide)) / sum(spaces))
            spaces = [space * share for space in spaces]
        between = run[0].begin > 0 and run[-1].begin + len(run[-1].old) < len(base.left)
        aside = {"left": 0.0, "middle": 0.5, "right": 1.0}["middle" if between else side]
        along = ends[0][0] + aside * (room - sum(wide) - sum(spaces))
        for word, row, length, space in zip(run, rows, wide, [*spaces, 0.0], strict=True):
            found.append(([along + x for x in row], word.new))
            along += length + space
    return found


# New words


def _reach(line: MarkedLine) -> float:
    """How far from the letters of a line an outline or a shadow can end."""
    ends = (under.grow + math.hypot(under.right, under.down) + under.soft for under in line.under)
    return max(ends, default=0.0)


def _trace(line: MarkedLine) -> float:
    """How far from the letters the last of it can be seen."""
    return _reach(line) + line.fade


def _cut_off(cell: Sequence[Spot], glyph: Glyph, height: float, *, above: bool) -> list[Spot]:
    """What is left of an outline without everything above or below a height over the base line."""
    side = 1 if above else -1

    def over(x: float, y: float) -> float:
        return (_frame(glyph).of(x - glyph.x, y - glyph.y)[1] - height) * side

    found = []
    for one, two in zip(cell, [*cell[1:], cell[0]], strict=True):
        a, b = over(*one), over(*two)
        if a <= 0:
            found.append(one)
        if a * b < 0:
            part = a / (a - b)
            found.append((one[0] + part * (two[0] - one[0]), one[1] + part * (two[1] - one[1])))
    return found


def _cells(line: MarkedLine) -> list[list[Spot]]:
    """The outline around each letter in which there is no other print."""
    found = []
    for glyph, (before, after) in zip(line.letters, pairwise(line.cuts), strict=True):
        cell = [*after, *reversed(before)]
        if glyph.above is not None:
            cell = _cut_off(cell, glyph, glyph.above, above=True)
        if glyph.below is not None:
            cell = _cut_off(cell, glyph, -glyph.below, above=False)
        found.append(cell)
    return found


def _lift_line(texture: Bytes, line: MarkedLine) -> _Lifted:
    # New words can be a little longer than the old ones.
    margin = 4 * EDGE + math.ceil(_trace(line) + 0.5 * line.cap) + _halo(line.glow)
    lifted = _lift(
        *(texture, _cells(line), line.contrast, margin, line.grounds, line.glow),
        partial(_shaded, line, line.face) if line.face else None,
    )
    if line.face:
        # An outline runs from one letter to the next. What comes over a cut is found without it.
        return lifted
    whose = _whose(lifted.cells, lifted.share, _sliver(line))
    return replace(lifted, cells=np.where(whose >= 0, whose, lifted.cells))


def _solid(line: MarkedLine, core: Bools) -> Bools:
    """What is wide enough to be part of a letter."""
    thin = int(THIN * line.cap)
    return spread(~spread(~core, thin), thin)


def _shaded(line: MarkedLine, face: MarkedColour, picture: Singles) -> Bools:
    """Where the background can't be seen, because of what is printed beneath the letters."""
    letters = _solid(line, _near(face, picture)[0])
    near: Bools = most(letters.astype(np.float32), _trace(line)) > 0
    return near


def _halo(glow: Glow) -> int:
    """How far the scattered light of print can be seen."""
    return max((3 * size for size, part in zip(BLURS * 2, glow, strict=True) if part), default=0)


def _sliver(line: MarkedLine) -> int:
    return max(GROW, round(SLIVER * line.cap))


def _grown(labels: Ints, free: Bools, by: int) -> Ints:
    """Labels carried a few pixels further where the way is free. Those below 0 are none."""
    found = labels.copy()
    for _ in range(by):
        last = found.copy()
        for axis in (0, 1):
            for way in (1, -1):
                beside = np.roll(last, way, axis)
                take = (found < 0) & free & (beside >= 0)
                found[take] = beside[take]
    return found


def _whose(cells: Ints, share: Singles, sliver: int) -> Ints:
    """Which letter each pixel of print belongs to, or -1 if that isn't known.

    A letter can come a little way over a cut, and its soft edge even more so. It ends where the
    print is palest between it and the next one."""
    cut = np.logical_or.reduce([cells != np.roll(cells, 1, axis) for axis in (0, 1)])
    plain = (share > SURE) & (cells >= 0)
    sure = plain & ~spread(cut, sliver)
    # A whole letter can be as thin as that.
    sure |= plain & ~cut & np.isin(cells, np.unique(cells[sure]), invert=True)
    found: Ints = np.where(sure, cells, -1)
    for least in range(9, 0, -1):
        found = _grown(found, share >= least / 10, 2 * sliver)
    return found


def _letters_only(lifted: _Lifted, line: MarkedLine) -> _Lifted:
    """The letters themselves, so that they can be set elsewhere. Without the outline and the shadow
    beneath them, and without anything of the letters beside them."""
    share, layer = lifted.share, lifted.layer
    if line.face:
        core, share = _near(line.face, lifted.picture)
        share = share * (lifted.cells >= 0)
        # Something beside the letters can be of nearly the same colour, such as a stripe.
        share = share * spread(_reached(_solid(line, core), share > PALE), SOFT)
        letters, face = core & (share > 0), _fill_in(lifted.picture, core)
        # Their soft edge is a mixture with what lies beneath them, which depends on where it ends.
        for _ in range(2):
            edge = spread(letters | (share > 0.5), GROW) & ~letters & (lifted.cells >= 0)
            beneath = _beneath(lifted.plate, line, share)
            share[edge] = _mixture(lifted.picture, beneath, face)[edge]
        layer = face * share[..., None]
    whose = _whose(lifted.cells, share, _sliver(line))
    # The last of its soft edge is too pale to tell whose it is.
    own = (whose >= 0) | (_grown(whose, whose < 0, SOFT) == lifted.cells) & (lifted.cells >= 0)
    cells = np.where(whose >= 0, whose, lifted.cells)
    # Above and below a letter there can be a speck.
    rows, columns = np.nonzero(own & (share > 0))
    number = cells[rows, columns]
    for i, glyph in enumerate(line.letters):
        y, x = rows[number == i], columns[number == i]
        spot = x + 0.5 + lifted.left - glyph.x, y + 0.5 + lifted.top - glyph.y
        high = _frame(glyph).of(*spot)[1]
        own[y, x] = (high < glyph.high + SPARE) & (high > -glyph.low - SPARE)
    # What is drawn anew around letters with something beneath them has no grain.
    brings = own & (share > 0) if line.face else own & lifted.brings
    share, layer = share * own, layer * own[..., None]
    return replace(lifted, cells=cells, share=share, layer=layer, brings=brings)


def _beneath(ground: Singles, line: MarkedLine, letters: Singles) -> Singles:
    """A background with everything that is printed beneath letters. They are given as shares."""
    ground = ground.copy()
    turn = math.radians(float(np.mean([glyph.turn for glyph in line.letters])))
    cos, sin = math.cos(turn), math.sin(turn)
    for under in line.under:
        right = round(under.right * cos - under.down * sin)
        down = round(under.right * sin + under.down * cos)
        # Print ends well before the edge, so nothing comes round from the other side.
        share = most(letters, under.grow)
        if under.full:
            share = np.where(_closed(share > 0.5), 1, share).astype(np.float32)
        share = np.roll(share, (down, right), axis=(0, 1))
        for _ in range(under.soft):
            for axis in (0, 1):
                beside = np.roll(share, 1, axis) + np.roll(share, -1, axis)
                share = 0.5 * share + 0.25 * beside
        colour: Singles = np.array(under.colour, dtype=np.float32)
        ground += (colour - ground) * share[..., None]
    return ground


class _Layered(_Canvas):
    """For letters with something printed beneath them. That is drawn when all letters stand."""

    def __init__(self, whole: _Lifted, letters: _Lifted, line: MarkedLine, gone: list[int]) -> None:
        whole = replace(whole, cells=letters.cells)
        super().__init__(whole, gone)
        self.line = line
        self.stays: Bools = (whole.cells >= 0) & ~np.isin(whole.cells, gone)
        self.gone = letters.share * ~self.stays
        self.near: Bools = self.stays & (most(self.gone, _reach(line) + GROW) > 0)
        """Around the old letters, as far as anything of them could be seen. Where they stood the
        shade that is too pale to be ink is only looked for if the marks tell of it."""
        if line.fade:
            around = most(self.gone, _trace(line) + GROW) > 0
            self.near |= around & (whole.cells >= 0) & ~self.stays
        self.old_share = letters.share * self.stays
        self.old_layer = letters.layer * self.stays[..., None]

    def write(self, page: Singles, changed: Bools) -> None:
        here = page[self.window]
        shows = 1 - self.share[..., None]
        share = 1 - (1 - self.old_share) * shows[..., 0]
        layer = self.layer + self.old_layer * shows
        # What lies beneath letters is known only from the background beside them.
        plain = np.where((self.stays | self.near)[..., None], self.plate, here)
        ground, before, own = (
            _beneath(plain, self.line, part)
            for part in (share, self.old_share + self.gone, self.old_share)
        )
        new = (np.abs(ground - before).max(axis=2) > 0.5) | (self.share > 0)
        # No outline is quite as it is marked. Around an old letter all of it goes, but not what is
        # beneath its neighbours.
        new |= self.near & (~self.stays | (np.abs(own - plain).max(axis=2) <= 0.5))
        cover = np.zeros_like(share)
        for _ in range(SOFT + 1):
            cover += new
            new = spread(new, 1)
        cover = np.maximum(cover / (SOFT + 1), self.cover)
        here += (ground * (1 - share[..., None]) + layer - here) * cover[..., None]
        changed[self.window] |= cover > 0


def _set_down(
    canvas: _Canvas, lifted: _Lifted, cell: int, glyph: Glyph, spot: Spot, there: _Frame
) -> None:
    """Copy one letter to a place on a base line, so that it lies on the texture as print does
    there."""
    here = _frame(glyph)
    if here.like(there):
        dx, dy = round(glyph.x - spot[0]), round(glyph.y - spot[1])

        def back(x: Floats, y: Floats) -> tuple[Floats, Floats]:
            return x + dx, y + dy
    else:

        def back(x: Floats, y: Floats) -> tuple[Floats, Floats]:
            right, down = here.spot(*there.of(x - spot[0], y - spot[1]))
            return glyph.x + right, glyph.y + down

    canvas.add(lifted, lifted.cells == cell, back)


def _further(lifted: _Lifted, line: MarkedLine) -> float:
    """How far around a letter of the line its print is lifted, beyond where its ink ends by the
    marks. A faint edge or a thin shadow goes on for some pixels."""
    found = 0.0
    for i, glyph in enumerate(line.letters):
        y, x = np.nonzero((lifted.cells == i) & (lifted.cover > 0))
        if x.size:
            right, down = x + lifted.left + 0.5 - glyph.x, y + lifted.top + 0.5 - glyph.y
            along, high = _frame(glyph).of(right, down)
            ends = -along.min(), along.max() - glyph.width, high.max() - glyph.high
            found = max(found, *map(float, ends), float(-high.min() - glyph.low))
    return found


def _reworded(product_id: str, change: Change, scene: Scene) -> Altered:
    marks, words = load_marks(product_id), rewrite(front(product_id), change, product_id)
    canvases: list[_Canvas] = []
    lifted: dict[int, _Lifted] = {}
    letters: dict[int, _Lifted] = {}

    def lift(number: int) -> _Lifted:
        if number not in lifted:
            lifted[number] = _lift_line(scene.texture, marks.lines[number])
        return lifted[number]

    def loose(number: int) -> _Lifted:
        """The letters of a line, to be set elsewhere. A sham puts back all of the print."""
        if change.sham:
            return lift(number)
        if number not in letters:
            letters[number] = _letters_only(lift(number), marks.lines[number])
        return letters[number]

    @cache
    def shape(number: int, i: int) -> tuple[Floats, Floats]:
        return _shape(loose(number), i, marks.lines[number].letters[i])

    @cache
    def further(number: int) -> float:
        return _further(lift(number), marks.lines[number])

    def apart(number: int, base: _BaseLine) -> tuple[float, float, float]:
        """How close the letters of a line come to each other, how far apart they are, and how far
        the last one goes beneath the one before it, at most: that gap is negative."""
        line = marks.lines[number]
        spots = _spots(line.text)
        pairs = [(i, i + 1) for place, i in spots.items() if place + 1 in spots]
        pairs = [(a, b) for a, b in pairs if b not in line.fused]
        if not pairs:
            return 0.0, math.inf, 0.0
        gaps = [float(base.left[b] - base.left[a]) - line.letters[a].width for a, b in pairs]
        found = [
            gap + _apart(shape(number, a), shape(number, b), round(NEARBY * line.cap))
            for gap, (a, b) in zip(gaps, pairs, strict=True)
        ]
        near, far = np.percentile(found, RANGE)
        return float(near), float(far), min(gaps)

    boxes, capital = [], (0.0, (0.0, 0.0), (0.0, 0.0))
    for number in dict.fromkeys(word.line for word in words):
        line, here = marks.lines[number], [word for word in words if word.line == number]
        spots, base = _spots(line.text), _BaseLine(line.letters)
        gone = [spots[p] for word in here for p in range(word.start, word.stop)]
        canvas = (
            _Canvas(lift(number), gone)
            if change.sham or not line.under
            else _Layered(lift(number), loose(number), line, gone)
        )
        found, sources = [], []
        near, far, least = apart(number, base)
        for word in here:
            begin = spots[word.start]
            old = line.letters[begin : begin + word.stop - word.start]
            new = [(number, begin + i) for i in range(len(old))]
            for i, sign in enumerate(word.signs):
                if sign and sign.source:
                    other, place = sign.source
                    new[i] = other, _spots(marks.lines[other].text)[place]
            glyphs = [marks.lines[n].letters[i] for n, i in new]
            touch = [
                _apart(shape(*a), shape(*b), round(NEARBY * line.cap)) for a, b in pairwise(new)
            ]
            limits = [(near - x, max(far - x, near - x, least)) for x in touch]
            found.append(_Word(begin, old, glyphs, limits))
            sources.append(new)
        ends: list[tuple[float, float, float, float]] = []
        most_ = max(further(n) for n in {number, *(n for new in sources for n, _ in new)})
        edge = max(_trace(line) + EDGE, most_ + 1)
        side = "middle" if change.size == 1 else _side(marks, number)
        rows = _places(base, line.cap, found, side)
        for part, (row, signs), new in zip(found, rows, sources, strict=True):
            for along, glyph, (n, i) in zip(row, signs, new, strict=True):
                there = base.frame(along + glyph.width / 2)
                _set_down(canvas, loose(n), i, glyph, base.at(along), there)
                ends.append((along, along + glyph.width, glyph.high, glyph.low))
            left = base.left[part.begin : part.begin + len(part.old)]
            ends += [(a, a + g.width, g.high, g.low) for a, g in zip(left, part.old, strict=True)]
            if change.size < 3 or part is found[-1]:
                low, high = np.min(ends, axis=0), np.max(ends, axis=0)
                around = low[0] - edge, high[1] + edge, high[2] + edge, high[3] + edge
                boxes.append(base.outline(*(float(end) for end in around)))
                ends = []
            if line.cap > capital[0]:
                middle = float(left[0] + left[-1] + part.old[-1].width) / 2
                capital = line.cap, base.at(middle, line.cap), base.at(middle)
        canvases.append(canvas)
    texture, changed, light = _printed(scene.texture, canvases)
    height, width = changed.shape
    _, (x0, y0), (x1, y1) = capital
    letter = Letter(x0 / width, y0 / height, y1 / height, (x1 - x0) / width)
    return Altered(texture, scene.mesh, changed, _outlines(boxes, changed), letter, light)


def _outlines(boxes: Iterable[Sequence[Spot]], changed: Bools) -> tuple[Outline, ...]:
    height, width = changed.shape
    return tuple(Outline(tuple((x / width, y / height) for x, y in box)) for box in boxes)


# The logo


class _Axes:
    """Places along the direction of a logo, u, and across it, v, from the middle of its ink."""

    def __init__(self, lifted: _Lifted, turn: float) -> None:
        self.cos, self.sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        self.x, self.y = 0.0, 0.0
        y, x = np.argwhere(lifted.ink).T + 0.5
        u, v = self.of(x + lifted.left, y + lifted.top)
        self.wide, self.tall = float(np.ptp(u)) + 1, float(np.ptp(v)) + 1
        middle = float(u.min() + u.max()) / 2, float(v.min() + v.max()) / 2
        self.x, self.y = self.spot(*middle)

    def of(self, x: Floats, y: Floats) -> tuple[Floats, Floats]:
        x, y = x - self.x, y - self.y
        return x * self.cos + y * self.sin, y * self.cos - x * self.sin

    def spots(self, u: Floats, v: Floats) -> tuple[Floats, Floats]:
        return self.x + u * self.cos - v * self.sin, self.y + u * self.sin + v * self.cos

    def spot(self, u: float, v: float) -> Spot:
        return self.x + u * self.cos - v * self.sin, self.y + u * self.sin + v * self.cos

    def back(self, change: Callable[[Floats, Floats], tuple[Floats, Floats]]) -> Back:
        """A change of u and v, as a change of places on the texture."""

        def moved(x: Floats, y: Floats) -> tuple[Floats, Floats]:
            return self.spots(*change(*self.of(x, y)))

        return moved

    def outline(self, u: float = 0, v: float = 0) -> list[Spot]:
        """A box around the ink, or around the ink after a shift."""
        a, b = self.wide / 2 + EDGE, self.tall / 2 + EDGE
        return [self.spot(u + x * a, v + y * b) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _steps(values: Singles) -> Singles:
    """How much a grainy picture changes from place to place, looking at means of 3 by 3 pixels."""
    edge = np.pad(values, 1, mode="edge")
    rows = edge[2:] + edge[1:-1] + edge[:-2]
    mean = (rows[:, 2:] + rows[:, 1:-1] + rows[:, :-2]) / 9
    found = np.zeros(values.shape, dtype=np.float32)
    found[2:] = np.abs(mean[2:] - mean[:-2])
    found[:, 2:] = np.maximum(found[:, 2:], np.abs(mean[:, 2:] - mean[:, :-2]))
    return found


def _taken(marks: Marks, lifted: _Lifted) -> Bools:
    """Where other print is close to the logo, and a little around it."""
    busy = (_steps(lifted.picture.mean(axis=2)) > 14) & (lifted.cells < 0)
    return spread(busy, round(0.01 * marks.wide))


def _ways(marks: Marks, lifted: _Lifted, key: str) -> tuple[Way, Way]:
    """The two directions in which the logo is shifted."""
    shape = (lifted.ink.shape[0], lifted.ink.shape[1])
    allowed = _inside(marks.logo.room, lifted.left, lifted.top, shape)
    rng = random.Random(key)  # noqa: S311
    step = LOGO_SHIFT * marks.wide
    return two_ways(lifted.ink, _taken(marks, lifted), allowed, step, rng)


def _main_ink(lifted: _Lifted) -> Singles:
    """The colour that most of a piece of print has, of what stands out plainly."""
    away = np.linalg.norm(lifted.picture - lifted.plate, axis=2)
    plain = lifted.ink & (away > 0.5 * np.percentile(away[lifted.ink], 95))
    colours = lifted.picture[plain & ~spread(~plain, 1)]
    if len(colours) < 50:
        colours = lifted.picture[plain]
    coarse = (colours // 32).astype(int) @ [64, 8, 1]
    found: Singles = np.median(colours[coarse == np.bincount(coarse).argmax()], axis=0)
    return found


@cache
def _part(product_id: str) -> str:
    return next(product.part for product in load_products() if product.id == product_id)


def _other_name(
    product_id: str, change: Change, axes: _Axes, taken: Callable[[Floats, Floats], bool]
) -> tuple[Singles, float, float]:
    """The brand name of an invented product of the same part: 1 where ink is, and how far its
    middle is from that of the old logo. It is as large as the old logo's place allows without
    running into what is ``taken``."""
    ids = [p.id for p in load_products() if p.origin == "invented" and p.part == _part(product_id)]
    two = random.Random(f"{change.seed} {product_id}").sample(ids, 2)  # noqa: S311
    found = []
    for rows in (1, 2):
        for share in NAME_SIZES:
            name = two[change.variant - 1]
            shape = invented.wordmark(name, rows, share * axes.wide, share * axes.tall)
            v, u = (np.argwhere(shape > 0.02)[::5] + 0.5 - np.array(shape.shape) / 2).T
            free = (axes.wide - shape.shape[1]) / 2, (axes.tall - shape.shape[0]) / 2
            sides = ((r * free[0], d * free[1]) for r in (0, -1, 1) for d in (0, -1, 1))
            clear = (side for side in sides if not taken(*axes.spots(u + side[0], v + side[1])))
            if aside := next(clear, None):
                found.append((shape, *aside))
                break
    if found:
        return max(found, key=lambda one: one[0].size)
    raise ValueError(f"a new name has no room on {product_id}")


def _go_on(texture: Bytes, pattern: MarkedPattern, contrast: float, canvas: _Canvas) -> None:
    """Set part of a pattern where the old logo hid it, from where it is the same."""
    turn = math.radians(pattern.turn)
    cos, sin, (x0, y0) = math.cos(turn), math.sin(turn), pattern.middle

    def there(x: Floats, y: Floats) -> tuple[Floats, Floats]:
        return x0 + (x - x0) * cos - (y - y0) * sin, y0 + (x - x0) * sin + (y - y0) * cos

    x, y = there(*np.array(pattern.outline).T)
    seen = _lift(texture, [list(zip(x.tolist(), y.tolist(), strict=True))], contrast, 4 * EDGE)
    canvas.add(seen, seen.cells >= 0, there, where=canvas.cover)


def _relogoed(product_id: str, change: Change, scene: Scene) -> Altered:
    marks = load_marks(product_id)
    logo, far = marks.logo, LOGO_SHIFT * marks.wide
    lifted = _lift(
        scene.texture,
        [logo.outline],
        logo.contrast,
        math.ceil(far) + 4 * EDGE + _halo(logo.glow),
        logo.grounds,
        logo.glow,
        solid=logo.solid,
    )
    axes, canvas = _Axes(lifted, logo.turn), _Canvas(lifted, [0])
    boxes = [axes.outline()]

    def move(back: Back) -> None:
        canvas.add(lifted, lifted.cells >= 0, back)

    if not change.sham:
        for pattern in logo.patterns:
            _go_on(scene.texture, pattern, logo.contrast, canvas)
    if change.sham:
        move(lambda x, y: (x, y))
    elif change.size == 1:
        way = _ways(marks, lifted, f"{change.seed} {product_id}")[change.variant - 1]
        dx, dy = (round(part * far) for part in way)
        move(lambda x, y: (x - dx, y - dy))
        u, v = dx * axes.cos + dy * axes.sin, dy * axes.cos - dx * axes.sin
        a, b = axes.wide / 2 + EDGE, axes.tall / 2 + EDGE
        ends = (min(0, u) - a, min(0, v) - b), (max(0, u) + a, max(0, v) + b)
        (left, top), (right, bottom) = ends
        corners = ((left, top), (right, top), (right, bottom), (left, bottom))
        boxes = [[axes.spot(*corner) for corner in corners]]
    elif change.size == 2:
        by = -1.0 if change.variant == 1 else 1 / SQUEEZE
        move(axes.back(lambda u, v: (u * by, v)))
    elif change.size == 3:
        near = _taken(marks, lifted)

        def taken(x: Floats, y: Floats) -> bool:
            row, column = np.floor(y).astype(int) - lifted.top, np.floor(x).astype(int)
            return bool(near[row, column - lifted.left].any())

        shape, right, down = _other_name(product_id, change, axes, taken)
        height, width = shape.shape

        def back(x: Floats, y: Floats) -> tuple[Floats, Floats]:
            u, v = axes.of(x, y)
            return u - right + width / 2, v - down + height / 2

        canvas.paint(_main_ink(lifted), shape, back)
    texture, changed, light = _printed(scene.texture, [canvas])
    return Altered(texture, scene.mesh, changed, _outlines(boxes, changed), light=light)


# The main colour


def main_colours(product_id: str, change: Change) -> tuple[Rgb, Rgb]:
    """The label's main colour, and the new one."""
    red, green, blue = (round(level) for level in load_marks(product_id).base.colour)
    old = (red, green, blue)
    if change.sham:
        return old, old
    pair = new_colours(old, COLOUR_STEPS[change.size], key=[change.seed, product_id])
    return old, pair[change.variant - 1]


def _near(marked: MarkedColour, part: Singles) -> tuple[Bools, Singles]:
    """Which pixels are plainly of a colour, and how close to it each one is, from 0 to 1."""
    away = np.linalg.norm((to_lab(part) - to_lab(marked.colour)) * [0.5, 1, 1], axis=2)
    share = np.clip((marked.far - away) / (marked.far - marked.near), 0, 1).astype(np.float32)
    return away < marked.near, share


def _different(part: Bytes) -> tuple[Singles, Ints]:
    """The different colours of a picture, and which of them each pixel has."""
    red, green, blue = np.moveaxis(part.astype(np.int64), 2, 0)
    found, which = np.unique((red << 16) + (green << 8) + blue, return_inverse=True)
    colours = np.stack([found >> 16, found >> 8 & 255, found & 255], axis=1)
    return colours.astype(np.float32), which.reshape(red.shape)


class _Mixture(NamedTuple):
    """How much of one colour each pixel of a picture has."""

    colours: Singles
    """The different colours of the picture."""
    which: NDArray[np.int32]
    """Which of them each pixel has."""
    core: Bools
    """Where the picture is plainly of the one colour."""
    share: Singles
    """How much of a pixel is of it, from 0 to 1."""
    beside: Singles
    """For each pixel that is only partly of it, what the colour is there."""


def _mixture_with(marked: MarkedColour, part: Bytes) -> _Mixture:
    colours, which = _different(part)
    core, share = (found[0][which] for found in _near(marked, colours[None]))
    picture = part.astype(np.float32)
    main = _fill_in(picture, core, NEXT) if core.any() else picture
    other = share == 0
    if core.any() and other.any():
        # A pixel at the edge of print is a mixture. Compare it with the colours on both sides, and
        # with those that are seen the furthest from the edge. Thin print has only an edge.
        rest = _fill_in(picture, other, NEXT)
        for depth in (2, 4, MIXED):
            apart = other & ~spread(core, depth)
            if apart.any():
                near = spread(apart, depth + 1)
                rest[near] = _fill_in(picture, apart, NEXT)[near]
        edge = spread(core, MIXED) & ~core
        here = main[edge]
        away, across = picture[edge] - here, rest[edge] - here
        wide = np.maximum((across**2).sum(1), 1)
        mixed = np.clip((away * across).sum(1) / wide, 0, 1)
        aside = np.linalg.norm(away - mixed[:, None] * across, axis=1)
        limit = np.maximum(THIRD[0] * np.sqrt(wide), THIRD[1])
        share[edge] = np.where(aside < limit, 1 - mixed, share[edge])
    beside = main[(share > 0) & ~core]
    return _Mixture(colours, which.astype(np.int32), core, share, beside)


def _moved(part: Bytes, mixture: _Mixture, move: Floats) -> tuple[Bytes, Bools]:
    """A picture with one of its colours moved by a step in Lab, and which pixels have any of it."""
    colours, which, core, share, beside = mixture
    touched = share > 0
    if not touched.any():
        return part, touched
    # Only what is this colour in a pixel moves. The rest of the mixture stays.
    found = np.where(touched[..., None], from_lab(to_lab(colours) + move)[which], part)
    some = touched & ~core
    new = from_lab(to_lab(beside) + move)
    found[some] = part[some] + share[some, None] * (new - beside)
    return np.clip(np.rint(found), 0, 255).astype(np.uint8), touched


class _Tile(NamedTuple):
    window: tuple[slice, slice]
    """A piece of the texture, with some of what is around it."""
    inner: tuple[slice, slice]
    """The piece itself, within that window."""
    outer: tuple[slice, slice]
    """The same on the texture."""


def _tiles(height: int, width: int) -> Iterator[_Tile]:
    margin = 2 * MIXED
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            up, back = max(0, top - margin), max(0, left - margin)
            yield _Tile(
                np.s_[up : top + TILE + margin, back : left + TILE + margin],
                np.s_[top - up : top - up + TILE, left - back : left - back + TILE],
                np.s_[top : top + TILE, left : left + TILE],
            )


_last: list[tuple[Bytes, MarkedColour, list[_Mixture]]] = []


def _mixtures(marked: MarkedColour, texture: Bytes) -> list[_Mixture]:
    """What each tile of a texture has of its main colour. It is the same for every new colour, so
    it is kept until another texture comes."""
    if not (_last and _last[0][0] is texture and _last[0][1] == marked):
        _last.clear()
        found = [_mixture_with(marked, texture[t.window]) for t in _tiles(*texture.shape[:2])]
        _last.append((texture, marked, found))
    return _last[0][2]


def _recoloured(product_id: str, change: Change, scene: Scene) -> Altered:
    base = load_marks(product_id).base
    old, new = main_colours(product_id, change)
    start = to_lab(base.colour)
    way = to_lab(new) - to_lab(old)
    move = way if change.sham else step(start, way, COLOUR_STEPS[change.size])
    texture, changed = scene.texture.copy(), np.zeros(scene.texture.shape[:2], dtype=bool)
    tiles = _tiles(*changed.shape)
    for tile, mixture in zip(tiles, _mixtures(base, scene.texture), strict=True):
        moved, touched = _moved(scene.texture[tile.window], mixture, move)
        texture[tile.outer], changed[tile.outer] = moved[tile.inner], touched[tile.inner]
    return Altered(texture, scene.mesh, changed, None)


# All kinds


def fingerprint(product_id: str) -> str:
    """Changes whenever the marks on a label do, or which side of the pack is its front."""
    body = (
        f"{scan_front(product_id)} {product_id in TORN} {load_marks(product_id).model_dump_json()}"
    )
    return hashlib.sha256(body.encode()).hexdigest()


def alter(product_id: str, change: Change, scene: Scene) -> Altered:
    """Make a change of text, logo or colour."""
    make = {"text": _reworded, "logo": _relogoed, "colour": _recoloured}[change.kind]
    return make(product_id, change, scene)
