"""Known changes to the labels of invented products, made in the drawing itself.

A changed word is hidden where it stands and set again in the same font, as wide as before. Nothing
else in the drawing moves. Lengths are millimetres on the flat label.
"""

import copy
import hashlib
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from xml.etree import ElementTree

import numpy as np

from render.colour import new_colours
from render.scene import Altered, Bools, Box, Floats, Letter, Scene, Singles, label_texture
from render.shift import LOGO_SHIFT, Way, spread, two_ways
from render.wording import Front, Line, Sign, choose, rewrite, within_reach
from stillyourproduct.labels import Label, draw_label, load_labels
from stillyourproduct.types import Change

Element = ElementTree.Element
Area = tuple[float, float, float, float]
"""Left, top, right and bottom."""

NAMESPACE = "http://www.w3.org/2000/svg"
ElementTree.register_namespace("", NAMESPACE)
TEXT, SPAN, GROUP = (f"{{{NAMESPACE}}}{name}" for name in ("text", "tspan", "g"))
CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
RARE = "JQXZjqxz"
"""Not used in new words, which look more like words without them."""
REACH = 0.03
"""A new letter may stand out from its line by this much more than the old ones, in font sizes."""
FINE = 16.0
"""Pixels per millimetre when a place is measured."""
COLOUR_STEPS: dict[int, float] = {1: 3.0, 2: 6.0, 3: 10.0, 4: 20.0}
"""How far the main colour moves for each size, as CIEDE2000."""
NAMES = 12
"""Made-up names that are compared for a new logo."""
CLEARANCE = 1.0
"""A shifted logo keeps this far from other print where it can."""
SQUEEZE = 0.78
"""Width of a logo that is reshaped, as a share of what it was."""


def label_size(label: Label) -> tuple[float, float]:
    """Width and height of the flat label."""
    size = label.size
    if label.shape == "box":
        return 2 * size["depth"] + size["width"], size["depth"] + size["height"]
    around = 2 * size["flat_width"] if label.shape == "tube" else math.pi * size["diameter"]
    return around, size["label_height"]


def front_width(label: Label) -> float:
    """Of the pack, seen from the front."""
    size = label.size
    return size.get("width") or size.get("diameter") or size["flat_width"]


def front_area(label: Label) -> Area:
    """The part of the label that faces the reference camera at under 60 degrees."""
    size = label.size
    if label.shape == "box":
        deep = size["depth"]
        return deep, deep, deep + size["width"], deep + size["height"]
    around, down = label_size(label)
    # A tube is flat along most of its height, so more of it faces the camera.
    half = around * (0.225 if label.shape == "tube" else 0.16)
    return around / 2 - half, 0, around / 2 + half, down


# Drawing parts of a label


def _tree(label: Label) -> Element:
    return ElementTree.fromstring(label.path().read_text(encoding="utf-8"))  # noqa: S314


def _svg(root: Element) -> str:
    return ElementTree.tostring(root, encoding="unicode")


def _group(root: Element, name: str) -> Element:
    return next(group for group in root.iter(GROUP) if group.get("id") == name)


def _alone(root: Element, shown: Iterable[Element]) -> Element:
    """The same drawing with nothing visible but some of its parts."""
    marks = {id(part) for part in shown}
    whole = copy.deepcopy(root)
    for old, new in zip(root.iter(), whole.iter(), strict=True):
        if id(old) in marks:
            new.set("visibility", "visible")
    whole.set("visibility", "hidden")
    return whole


def _codes(label: Label, root: Element, coded: Sequence[Element], area: Area) -> list[Area | None]:
    """How far the ink of each part reaches, or None for one that shows no ink.

    Every part is drawn in a colour of its own, without soft edges.
    """
    whole = _alone(root, coded)
    order = {id(part): number for number, part in enumerate(coded, 1)}
    for old, new in zip(root.iter(), whole.iter(), strict=True):
        for name in ("opacity", "fill-opacity", "stroke-opacity", "clip-path"):
            new.attrib.pop(name, None)
        if id(old) in order:
            for part in new.iter():
                colour = f"#{order[id(old)]:06X}"
                part.set("fill", colour)
                if part is new and part.tag in (TEXT, SPAN):
                    # The outline of a letter would cover its neighbours.
                    part.set("stroke", "none")
                elif part.get("stroke"):
                    part.set("stroke", colour)
    whole.set("text-rendering", "optimizeSpeed")
    whole.set("shape-rendering", "crispEdges")
    left, top, right, bottom = area
    whole.set("viewBox", f"{left} {top} {right - left} {bottom - top}")
    whole.set("width", f"{right - left}mm")
    whole.set("height", f"{bottom - top}mm")
    drawn = draw_label(label, math.ceil((right - left) * FINE), svg=_svg(whole))
    pixels = np.asarray(drawn).astype(np.int64)
    fine = drawn.width / (right - left)
    code = (pixels[..., 0] << 16) + (pixels[..., 1] << 8) + pixels[..., 2]
    code[pixels[..., 3] == 0] = 0
    rows, columns = np.nonzero(code)
    found = code[rows, columns]
    low, high = np.full((len(coded) + 1, 2), np.inf), np.full((len(coded) + 1, 2), -np.inf)
    for axis, places in enumerate((columns, rows)):
        np.minimum.at(low[:, axis], found, places)
        np.maximum.at(high[:, axis], found, places + 1)
    ends = np.concatenate([low[1:], high[1:]], axis=1) / fine + [left, top, left, top]
    # A part without ink still has the infinite ends that it started with.
    return [(a, b, c, d) if a < c else None for a, b, c, d in ends.tolist()]


def _wider(area: Area, by: float) -> Area:
    return area[0] - by, area[1] - by, area[2] + by, area[3] + by


def _outline(line: Element) -> float:
    """How far the outline of a line's letters reaches out of them."""
    return float(line.get("stroke-width", 1)) / 2 if line.get("stroke") else 0


def _around(areas: Iterable[Area | None]) -> Area:
    left, top, right, bottom = zip(*(area for area in areas if area), strict=True)
    return min(left), min(top), max(right), max(bottom)


# Text


def _split(line: Element, spans: Sequence[tuple[int, int]]) -> list[Element]:
    """Put parts of a line into elements of their own. The line keeps its look and its places."""
    text, line.text = line.text or "", ""
    parts: list[Element] = []
    end = 0
    for start, stop in spans:
        if parts:
            parts[-1].tail = text[end:start]
        else:
            line.text = text[:start]
        part = ElementTree.SubElement(line, SPAN)
        part.text = text[start:stop]
        parts.append(part)
        end = stop
    if parts:
        parts[-1].tail = text[end:]
    else:
        line.text = text
    return parts


@dataclass(frozen=True)
class Printed:
    """A line of text on the front of a label."""

    place: int
    """Which of the text elements in the file, from 0."""
    text: str
    ink: tuple[Area | None, ...]
    """Of each character."""


@cache
def _printed(label_id: str) -> tuple[Printed, ...]:
    label = _label(label_id)
    root = _tree(label)
    wanted = [
        text for name in ("name", "small") for text in _group(root, name).iter(TEXT) if text.text
    ]
    every = list(root.iter(TEXT))
    texts = [line.text or "" for line in wanted]
    letters = [_split(line, [(i, i + 1) for i in range(len(line.text or ""))]) for line in wanted]
    width, height = label_size(label)
    ink = iter(_codes(label, root, [c for line in letters for c in line], (0, 0, width, height)))
    left, top, right, bottom = front_area(label)
    found = []
    for line, text, parts in zip(wanted, texts, letters, strict=True):
        areas = tuple(next(ink) for _ in parts)
        if not any(areas):
            continue
        a, b, c, d = _around(areas)
        if a >= left and c <= right and b >= top and d <= bottom:
            found.append((b, Printed(every.index(line), text, areas)))
    return tuple(line for _, line in sorted(found, key=lambda item: item[0]))


@cache
def _label(label_id: str) -> Label:
    return next(label for label in load_labels() if label.id == label_id)


@cache
def _alphabet(label_id: str, font: tuple[tuple[str, str], ...]) -> dict[str, Area]:
    """The ink of each letter and figure of a font at size 1, from its start and base line."""
    root = Element(f"{{{NAMESPACE}}}svg")
    letters = []
    for i, char in enumerate(CHARACTERS):
        row, column = divmod(i, 16)
        place = {"x": str(2 * column + 0.5), "y": str(2 * row + 1.4), "font-size": "1"}
        letters.append(ElementTree.SubElement(root, TEXT, dict(font) | place))
        letters[-1].text = char
    size = 8.0
    for letter in letters:
        letter.set("x", str(float(letter.get("x", 0)) * size))
        letter.set("y", str(float(letter.get("y", 0)) * size))
        letter.set("font-size", str(size))
    ink = _codes(_label(label_id), root, letters, (0, 0, 32 * size, 8 * size))
    found = {}
    for i, (char, area) in enumerate(zip(CHARACTERS, ink, strict=True)):
        if area is None:
            raise ValueError(f"{dict(font)} of {label_id} has no {char}")
        row, column = divmod(i, 16)
        x, y = 2 * column + 0.5, 2 * row + 1.4
        a, b, c, d = (value / size for value in area)
        found[char] = (a - x, b - y, c - x, d - y)
    return found


def _signs(text: str, ink: Iterable[Area | None]) -> tuple[Sign | None, ...]:
    """The letters of a line. One without ink of its own is hidden, or part of its neighbour."""
    found: list[Sign | None] = []
    for char, area in zip(text, ink, strict=True):
        if char == " ":
            found.append(None)
        elif area:
            found.append(Sign(char, area[2] - area[0], area[0]))
        else:
            found.append(Sign(char, 0, free=False))
    return tuple(found)


def _letters(alphabet: dict[str, Area], text: str, size: float) -> tuple[Sign, ...]:
    """The letters that could stand in a line of text."""

    def sign(char: str) -> Sign:
        left, top, right, bottom = alphabet[char]
        return Sign(char, (right - left) * size, high=-top * size, low=bottom * size)

    pool = [sign(char) for char in alphabet if char not in RARE]
    here = [sign(char) for char in text if char in alphabet]
    return within_reach(pool, here, REACH * size)


def _font(line: Element) -> tuple[tuple[str, str], ...]:
    names = ("font-family", "font-weight", "font-style")
    return tuple((name, line.attrib[name]) for name in names if name in line.attrib)


@cache
def front(label_id: str) -> Front:
    """The words on the front, for choosing what changes. The brand mark isn't among them."""
    label = _label(label_id)
    every = list(_tree(label).iter(TEXT))
    lines = []
    for printed in _printed(label_id):
        element = every[printed.place]
        size = float(element.attrib["font-size"])
        alphabet = _alphabet(label_id, _font(element))
        lines.append(
            Line(
                signs=_signs(printed.text, printed.ink),
                cap=-alphabet["H"][1] * size,
                pool=_letters(alphabet, printed.text, size),
                print=f"{_font(element)} {size}",
            )
        )
    return Front(tuple(lines), front_width(label), label.size["height"])


@dataclass(frozen=True)
class _Word:
    place: int
    """Which of the text elements in the file, from 0."""
    start: int
    stop: int
    text: str
    """What it says now."""
    ink: Area
    """Of the old word."""


@dataclass(frozen=True)
class _Redrawn:
    """A changed drawing."""

    old: list[Element]
    """What was hidden."""
    new: list[Element]
    """What was added."""
    areas: list[Area]
    """How far each separate change reaches, before and after."""


def _fit(element: Element, word: _Word, got: Area) -> Area:
    """Move a new word, and spread its letters, so that its ink covers what the old one covered.

    A single letter goes to the middle of the old one's place instead."""
    x, count = float(element.attrib["x"]), len(word.text)
    left, right = word.ink[0], word.ink[2]
    if count == 1:
        shift = (left + right - got[0] - got[2]) / 2
        element.set("x", f"{x + shift:.5f}")
        return got[0] + shift, got[1], got[2] + shift, got[3]
    spread = ((right - left) - (got[2] - got[0])) / (count - 1)
    spacing = float(element.get("letter-spacing", 0)) + spread
    element.set("letter-spacing", f"{spacing:.5f}")
    element.set("x", f"{x + left - got[0]:.5f}")
    return left, got[1], right, got[3]


def _set_words(label: Label, root: Element, words: Sequence[_Word]) -> _Redrawn:
    """Hide words, and set new ones in their places. Words of one line come in order."""
    every = list(root.iter(TEXT))
    parents = {child: parent for parent in root.iter() for child in parent}
    old: list[Element] = []
    new: list[Element] = []
    made: list[int] = []
    for place in dict.fromkeys(word.place for word in words):
        line, here = every[place], [word for word in words if word.place == place]
        before, parent = copy.deepcopy(line), parents[line]
        text, spot = line.text or "", list(parent).index(line) + 1
        look = {k: v for k, v in line.attrib.items() if k not in ("id", "text-anchor")}
        old += _split(line, [(word.start, word.stop) for word in here])
        for number, word in enumerate(here):
            if word.text == text[word.start : word.stop]:
                # Nothing changes: the same line again, with nothing visible but this word.
                added = copy.deepcopy(before)
                added.set("visibility", "hidden")
                new += _split(added, [(word.start, word.stop)])
                new[-1].set("visibility", "visible")
            else:
                added = Element(TEXT, look | {"x": f"{word.ink[0]:.5f}"})
                added.text = word.text
                made.append(len(new))
                new.append(added)
            parent.insert(spot + number, added)
    for part in old:
        part.set("visibility", "hidden")
    areas = [word.ink for word in words]
    if made:
        around = _around(words[i].ink for i in made)
        within = _wider(around, 0.35 * (around[2] - around[0]) + 6)
        found = _codes(label, root, [new[i] for i in made], within)
        for i, got in zip(made, found, strict=True):
            if got is None:
                raise ValueError(f"{words[i].text!r} shows no ink")
            areas[i] = _around([words[i].ink, _fit(new[i], words[i], got)])
    outlines = [_outline(every[word.place]) for word in words]
    return _Redrawn(old, new, [_wider(a, by) for a, by in zip(areas, outlines, strict=True)])


def _reworded(label: Label, root: Element, change: Change) -> tuple[_Redrawn, Letter]:
    """New words on the front, and a capital of the tallest line that changed."""
    here = front(label.id)
    printed = _printed(label.id)
    found = rewrite(here, change, label.id)
    words = [
        _Word(
            place=printed[new.line].place,
            start=new.start,
            stop=new.stop,
            text=new.text(here),
            ink=_around(printed[new.line].ink[new.start : new.stop]),
        )
        for new in found
    ]
    drawn = _set_words(label, root, words)
    if change.size > 2:
        # The words of a line are one place.
        lines = dict.fromkeys(new.line for new in found)
        areas = [
            _around(a for a, new in zip(drawn.areas, found, strict=True) if new.line == line)
            for line in lines
        ]
        drawn = _Redrawn(drawn.old, drawn.new, areas)
    tallest = max(range(len(found)), key=lambda i: here.lines[found[i].line].cap)
    line = list(_tree(label).iter(TEXT))[words[tallest].place]
    across, down = label_size(label)
    base, cap = float(line.attrib["y"]), here.lines[found[tallest].line].cap
    middle = (words[tallest].ink[0] + words[tallest].ink[2]) / 2
    return drawn, Letter(u=middle / across, top=(base - cap) / down, bottom=base / down)


# The logo


@dataclass(frozen=True)
class _Mark:
    """How far the ink of a brand mark reaches."""

    whole: Area
    symbol: Area
    spare: Area
    """The spare symbol, drawn around the place (0, 0)."""
    place: int
    """Which of the text elements in the file is the brand's name, from 0."""
    name: tuple[Area | None, ...]
    """Of each letter of the name."""


@cache
def _mark(label_id: str) -> _Mark:
    label = _label(label_id)
    root = _tree(label)
    mark, spare = _group(root, "mark"), _group(root, "spare-mark")
    within = front_area(label)
    whole = _codes(label, root, [mark], within)[0]
    every = list(root.iter(TEXT))
    line = max(mark.iter(TEXT), key=lambda text: float(text.attrib["font-size"]))
    letters = _split(line, [(i, i + 1) for i in range(len(line.text or ""))])
    symbol, *name = _codes(label, root, [_group(mark, "symbol"), *letters], within)
    # The spare symbol is never shown, so it is drawn by itself.
    trial = Element(root.tag)
    trial.append(copy.deepcopy(spare))
    other = _codes(label, trial, list(trial), (-60, -60, 60, 60))[0]
    if whole is None or symbol is None or other is None:
        raise ValueError(f"the logo of {label_id} shows no ink")
    return _Mark(whole, symbol, other, every.index(line), tuple(name))


def _middle(area: Area) -> tuple[float, float]:
    return (area[0] + area[2]) / 2, (area[1] + area[3]) / 2


def _replaced(label: Label, root: Element, new: Element, rng: random.Random) -> Area:
    """Put the spare symbol in the place of the old one, as large as fits, and set another name."""
    old = _mark(label.id)
    one, two = old.symbol, old.spare
    size = min((one[2] - one[0]) / (two[2] - two[0]), (one[3] - one[1]) / (two[3] - two[1]))
    (x, y), (u, v) = _middle(one), _middle(two)
    symbol = _group(new, "symbol")
    for part in list(symbol):
        symbol.remove(part)
    symbol.set("transform", f"translate({x} {y}) scale({size}) translate({-u} {-v})")
    symbol.extend(copy.deepcopy(list(_group(root, "spare-mark"))))

    every = list(root.iter(TEXT))
    line = max(new.iter(TEXT), key=lambda text: float(text.attrib["font-size"]))
    text, ink = line.text or "", _around(old.name)
    name = _new_name(label, line, _signs(text, old.name), ink[2] - ink[0], rng)
    word = _Word(every.index(line), 0, len(text), name, ink)
    return _around([old.whole, *_set_words(label, root, [word]).areas])


def _new_name(
    label: Label, line: Element, old: Sequence[Sign | None], wide: float, rng: random.Random
) -> str:
    """Another name in the same letters. Of a few, take the one that needs the least squeezing."""
    text, size = line.text or "", float(line.attrib["font-size"])
    pool = _letters(_alphabet(label.id, _font(line)), text, size)
    look = {k: v for k, v in line.attrib.items() if k != "text-anchor"} | {"x": "0"}
    trial = Element(f"{{{NAMESPACE}}}svg")
    for row in range(NAMES):
        signs = choose(old, pool, rng)
        if signs is None:
            raise ValueError(f"the brand name of {label.id} can't change")
        name = ElementTree.SubElement(trial, TEXT, look | {"y": str(2 * size * (row + 1))})
        name.text = "".join(s.char if s else c for s, c in zip(signs, text, strict=True))
    within = (-size, 0, 1.6 * wide, 2 * size * (NAMES + 1))
    widths = [a[2] - a[0] if a else 0 for a in _codes(label, trial, list(trial), within)]
    return trial[min(range(NAMES), key=lambda i: abs(widths[i] - wide))].text or ""


def wordmark(label_id: str, rows: int, wide: float, tall: float) -> Singles:
    """The brand name of a label by itself, in one or two rows with a small margin, as large as
    fits: 1 where ink is."""
    label = _label(label_id)
    root = _tree(label)
    line = list(root.iter(TEXT))[_mark(label_id).place]
    text, size = line.text or "", float(line.attrib["font-size"])
    half = len(text) - len(text) // rows if rows == 2 else 0
    look = {k: v for k, v in line.attrib.items() if k not in ("text-anchor", "stroke")}
    trial = Element(f"{{{NAMESPACE}}}svg")
    for row, part in enumerate([text[:half], text[half:]] if half else [text]):
        place = {"x": "0", "y": str(size * (1 + 0.95 * row)), "fill": "#000000"}
        ElementTree.SubElement(trial, TEXT, look | place).text = part
    ink = _around(_codes(label, trial, list(trial), (-size, -size, 12 * size, 4 * size)))
    # Soft edges reach further than the crisp ones that were measured.
    left, top, right, bottom = _wider(ink, 4 / FINE)
    scale = min(wide / (right - left), tall / (bottom - top))
    trial.set("viewBox", f"{left} {top} {right - left} {bottom - top}")
    # A size is rounded to whole pixels before it is scaled. A large one keeps its proportions.
    trial.set("width", str(100 * (right - left)))
    trial.set("height", str(100 * (bottom - top)))
    drawn = draw_label(label, max(1, math.floor((right - left) * scale)), svg=_svg(trial))
    found: Singles = (np.asarray(drawn)[..., 3] / 255).astype(np.float32)
    return found


@cache
def _ways(label_id: str, seed: int) -> tuple[Way, Way]:
    """The two directions in which the logo is shifted."""
    label = _label(label_id)
    root = _tree(label)
    mark = _group(root, "mark")
    fine, (width, _) = 4.0, label_size(label)
    alone = draw_label(label, round(width * fine), svg=_svg(_alone(root, [mark])))
    ink = np.asarray(alone)[..., 3] > 0
    mark.set("visibility", "hidden")
    rest = label_texture(label, round(width * fine), svg=_svg(root)).astype(int)
    busy = np.zeros(ink.shape, dtype=bool)
    busy[1:] |= np.abs(np.diff(rest, axis=0)).max(axis=2) > 12
    busy[:, 1:] |= np.abs(np.diff(rest, axis=1)).max(axis=2) > 12
    allowed = np.zeros(ink.shape, dtype=bool)
    left, top, right, bottom = (round(edge * fine) for edge in front_area(label))
    allowed[top:bottom, left:right] = True
    step = LOGO_SHIFT * front_width(label) * fine
    rng = random.Random(f"{seed} {label_id}")  # noqa: S311
    return two_ways(ink, spread(busy, round(CLEARANCE * fine)), allowed, step, rng)


def _relogoed(label: Label, root: Element, change: Change) -> _Redrawn:
    mark, before = _group(root, "mark"), _mark(label.id).whole
    parent = next(part for part in root.iter() if mark in list(part))
    new = copy.deepcopy(mark)
    mark.set("visibility", "hidden")
    if change.size == 4 and not change.sham:
        return _Redrawn([mark], [], [before])
    parent.insert(list(parent).index(mark) + 1, new)
    after, (middle, _) = before, _middle(before)
    if change.sham:
        new.set("transform", "translate(0 0)")
    elif change.size == 1:
        way = _ways(label.id, change.seed)[change.variant - 1]
        x, y = (part * LOGO_SHIFT * front_width(label) for part in way)
        new.set("transform", f"translate({x} {y})")
        after = (before[0] + x, before[1] + y, before[2] + x, before[3] + y)
    elif change.size == 2 and change.variant == 1:
        new.set("transform", f"translate({2 * middle} 0) scale(-1 1)")
    elif change.size == 2:
        new.set("transform", f"translate({middle * (1 - SQUEEZE)} 0) scale({SQUEEZE} 1)")
    else:
        key = f"{change.seed} {label.id} {change.variant}"
        after = _replaced(label, root, new, random.Random(key))  # noqa: S311
    return _Redrawn([mark], [new], [_around([before, after])])


# All kinds


def _hex(colour: Sequence[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*colour)


def _main(root: Element) -> Element:
    return next(part for part in root.iter() if part.get("class") == "main")


@lru_cache(maxsize=4)
def main_share(label_id: str, width: int) -> Floats:
    """How much of each pixel is the main colour, from 0 to 1. The rest is print on top of it."""
    label = _label(label_id)
    ends = []
    for colour in ("#000000", "#FFFFFF"):
        root = _tree(label)
        _main(root).set("fill", colour)
        ends.append(label_texture(label, width, svg=_svg(root)).astype(float))
    found: Floats = (ends[1] - ends[0]).max(axis=2) / 255
    return found


def main_colours(label: Label, change: Change) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The label's main colour, and the new one."""
    text = label.main_colour
    old = (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))
    if change.sham:
        return old, old
    pair = new_colours(old, COLOUR_STEPS[change.size], key=[change.seed, label.id])
    return old, pair[change.variant - 1]


def fingerprint(label_id: str) -> str:
    """Changes whenever the drawing or the description of a label does."""
    label = _label(label_id)
    body = label.path().read_bytes() + label.model_dump_json().encode()
    return hashlib.sha256(body).hexdigest()


def alter(label_id: str, change: Change, scene: Scene) -> Altered:
    """Make a change of text, logo or colour. ``scene`` gives the size of the texture."""
    label = _label(label_id)
    root = _tree(label)
    height, width = scene.texture.shape[:2]
    if change.kind == "colour":
        _, new = main_colours(label, change)
        _main(root).set("fill", _hex(new))
        texture = label_texture(label, width, svg=_svg(root))
        return Altered(texture, scene.mesh, main_share(label.id, width) > 0, None)
    letter = None
    if change.kind == "text":
        drawn, letter = _reworded(label, root, change)
    else:
        drawn = _relogoed(label, root, change)
    texture = label_texture(label, width, svg=_svg(root))
    shown = draw_label(label, width, svg=_svg(_alone(root, drawn.old + drawn.new)))
    changed: Bools = np.asarray(shown)[..., 3] > 0
    across, down = label_size(label)
    # A soft edge can reach into the next pixel.
    dx, dy = 1.5 / width, 1.5 / height
    boxes = tuple(
        Box(
            max(0, left / across - dx),
            max(0, top / down - dy),
            min(1, right / across + dx),
            min(1, bottom / down + dy),
        )
        for left, top, right, bottom in drawn.areas
    )
    return Altered(texture, scene.mesh, changed, boxes, letter)
