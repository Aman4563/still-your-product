"""Which words of a label change, and which letters take the place of the old ones.

It works the same for invented labels and for scans, on nothing but the letters and their widths.
A new word is made up. It keeps the places of capitals, vowels and figures, so that it still looks
like a word, and it is about as wide as the old one.
"""

import hashlib
import json
import math
import random
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from render.render import LEAST_AREA, LEAST_LETTER
from render.scene import SIZE
from stillyourproduct.types import Change

LOOK_ALIKE = (
    *("OQDCG0", "UVWY", "MNH", "EF", "PRB8", "IJ1", "SZ"),
    *("ceo0", "nhmr", "uvwy", "iljtf1", "bdpqg", "sz", "kx"),
    *("0689", "38", "17", "25"),
)
"""A reader could miss it if one of these took the place of another in the same group."""
RUDE = frozenset(Path(__file__).with_name("rude-words.txt").read_text(encoding="utf-8").split())
"""The start of the SHA-256 of words that chance must not print, 3 to 7 letters long."""
TRIES = 400
"""Made-up words that are compared, to find one that is as wide as the old word."""
FEW_TRIES = 20
"""Made-up words that are tried, to see which can be made at all."""
MOST = 0.75
"""A word or a line counts as changed if at least this share of its letters and figures is new."""
MIDDLE = 0.6
"""The middle height of a pack, as a share of the picture's."""


@dataclass(frozen=True)
class Sign:
    """One printed letter, figure or other sign."""

    char: str
    width: float
    """Of its ink, along the line."""
    left: float = 0
    """Where its ink starts, along the line."""
    high: float = 0
    """How far the ink reaches above the base line."""
    low: float = 0
    """How far the ink reaches below the base line. Negative if it ends above it."""
    free: bool = True
    """Whether nothing touches it, so that it can be moved by itself."""
    source: tuple[int, int] | None = None
    """On a scan: the line, and the place in it, where this sign can be copied from."""


@dataclass(frozen=True)
class Line:
    signs: tuple[Sign | None, ...]
    """None for a space."""
    cap: float
    """Height of a capital."""
    pool: tuple[Sign, ...]
    """Everything that could be printed here in the same letters."""
    print: str
    """Lines of one kind of print look alike."""

    def words(self) -> list[tuple[int, int]]:
        """Where each word that has letters or figures starts and stops."""
        ends = [i for i, sign in enumerate(self.signs) if sign is None]
        found = zip([-1, *ends], [*ends, len(self.signs)], strict=True)
        return [(a + 1, b) for a, b in found if any(_kind(s) for s in self.signs[a + 1 : b])]

    def width(self, start: int, stop: int) -> float:
        """How far the ink of these places reaches."""
        ink = [sign for sign in self.signs[start:stop] if sign and sign.width]
        return max(s.left + s.width for s in ink) - min(s.left for s in ink) if ink else 0


@dataclass(frozen=True)
class Front:
    """The printed lines of a pack's front, from the top. All lengths are in the same unit."""

    lines: tuple[Line, ...]
    wide: float
    tall: float
    """The size of the whole pack, seen from the front."""


def _kind(sign: Sign | None) -> str:
    """Empty for a sign that is neither a letter nor a figure."""
    if sign is None:
        return ""
    plain = unicodedata.normalize("NFD", sign.char)[0]
    if plain.isdigit():
        return "figure"
    if not plain.isalpha():
        return ""
    sound = "vowel" if plain.lower() in "aeiou" else "consonant"
    return f"{'capital' if plain.isupper() else 'small'} {sound}"


def _alike(old: str, new: str) -> bool:
    old, new = (unicodedata.normalize("NFD", c)[0] for c in (old, new))
    return old.lower() == new.lower() or any(old in g and new in g for g in LOOK_ALIKE)


def fits(old: str, new: str) -> bool:
    """Whether one character may take the place of another: the same kind, and plainly different."""
    kind = _kind(Sign(old, 0))
    return kind != "" and kind == _kind(Sign(new, 0)) and not _alike(old, new)


def _options(old: Sign | None, pool: Sequence[Sign]) -> list[Sign]:
    """The signs that may take this place. Another letter of the same case will do if there is no
    other vowel or consonant."""
    kind = _kind(old)
    if old is None or not kind:
        return []
    usable = [new for new in pool if new.free and not _alike(old.char, new.char)]
    return [new for new in usable if _kind(new) == kind] or [
        new for new in usable if _kind(new).split(" ")[0] == kind.split(" ")[0]
    ]


def _case(char: str) -> str:
    return "figure" if char.isdigit() else "capital" if char.isupper() else "small"


def within_reach(
    pool: Iterable[Sign], line: Iterable[Sign | None], slack: float
) -> tuple[Sign, ...]:
    """The signs of a pool that reach no further up or down than those of a line do already.

    Signs are compared within their case. A new word then can't run into the next line."""
    ends: dict[str, tuple[float, float]] = {}
    for sign in line:
        if sign and sign.width:
            high, low = ends.get(_case(sign.char), (sign.high, sign.low))
            ends[_case(sign.char)] = (max(high, sign.high), max(low, sign.low))
    found = []
    for sign in pool:
        high, low = ends.get(_case(sign.char), (-math.inf, -math.inf))
        if sign.high <= high + slack and sign.low <= low + slack:
            found.append(sign)
    return tuple(found)


def rude(word: str) -> bool:
    """Whether some part of a made-up word is a word that nobody should have to read."""
    small = word.lower()
    parts = (small[i : i + n] for n in range(3, 8) for i in range(len(small) - n + 1))
    return any(hashlib.sha256(part.encode()).hexdigest()[:10] in RUDE for part in parts)


def _tried(
    old: Sequence[Sign | None], pool: Sequence[Sign], rng: random.Random, tries: int
) -> Iterator[tuple[str, list[Sign | None]]]:
    """Made-up words for one place, and their signs. None if it can't change. A place that stays as
    it is has None."""
    options = [_options(sign, pool) for sign in old]
    # A sign that stays must be free, or it would be cut off from what it touches.
    stuck = any(s and not s.free and not some for s, some in zip(old, options, strict=True))
    if stuck or not any(options):
        return
    for _ in range(tries):
        new = [rng.choice(some) if some else None for some in options]
        text = "".join(n.char if n else o.char if o else " " for n, o in zip(new, old, strict=True))
        small = text.lower()
        if any(a == b == c for a, b, c in zip(small, small[1:], small[2:], strict=False)):
            continue
        if not rude(text):
            yield text, new


def choose(
    old: Sequence[Sign | None], pool: Sequence[Sign], rng: random.Random, taken: str = ""
) -> list[Sign | None] | None:
    """New signs for one word, or None if it can't change. A place that stays as it is has None.

    ``taken`` is a word that comes out only if there is no other."""
    closest: tuple[float, list[Sign | None]] | None = None
    for text, new in _tried(old, pool, rng, TRIES):
        gone = [o for n, o in zip(new, old, strict=True) if n and o]
        wanted = sum(sign.width for sign in gone)
        off = abs(sum(sign.width for sign in new if sign) - wanted) / wanted
        # A word with more double letters than before looks less like a word.
        used = {sign.char for sign in new if sign}
        off += 0.02 * max(0, len({s.char for s in gone}) - len(used)) + 1000 * (text == taken)
        if closest is None or off < closest[0]:
            closest = (off, new)
    return closest[1] if closest else None


def spans(front: Front, region: str) -> list[tuple[int, int, int]]:
    """The places that a region names: line, start and stop.

    ``all``, or a line, or ``line.word`` or ``line.word.letter``, counted from 0. ``0+1`` is two
    lines. A letter is counted within its word.
    """
    if region == "all":
        return [(i, 0, len(line.signs)) for i, line in enumerate(front.lines)]
    if "+" in region or "." not in region:
        return [(i, 0, len(front.lines[i].signs)) for i in map(int, region.split("+"))]
    line, word, *letter = map(int, region.split("."))
    start, stop = front.lines[line].words()[word]
    return [(line, start + letter[0], start + letter[0] + 1)] if letter else [(line, start, stop)]


def _made(line: Line, start: int, stop: int) -> set[str]:
    """Some of the words that can be made at a place."""
    rng = random.Random(0)  # noqa: S311
    return {text for text, _ in _tried(line.signs[start:stop], line.pool, rng, FEW_TRIES)}


def _two_ways(front: Front, region: str) -> bool:
    """Whether what is printed at a place can change in more than one way."""
    return any(
        len(_made(front.lines[i], a, b)) > 1
        for i, start, stop in spans(front, region)
        for a, b in front.lines[i].words()
        if start <= a and b <= stop
    )


def _changeable(line: Line, words: Iterable[tuple[int, int]]) -> bool:
    """Whether most of the letters in some words can change."""
    letters, can = 0, 0
    for start, stop in words:
        signs = line.signs[start:stop]
        letters += sum(1 for sign in signs if _kind(sign))
        if _made(line, start, stop):
            can += sum(1 for sign in signs if _options(sign, line.pool))
    return can >= 2 and can >= MOST * letters


def _candidates(front: Front, size: int) -> Iterator[str]:
    """Every region of this size that can change."""
    paired: set[int] = set()
    whole: list[int] = []
    for i, line in enumerate(front.lines):
        words = line.words()
        can = [j for j, word in enumerate(words) if _changeable(line, [word])]
        if size < 3:
            for j in can:
                start, stop = words[j]
                if size == 2:
                    yield f"{i}.{j}"
                    continue
                for k, sign in enumerate(line.signs[start:stop]):
                    if sign and sign.free and _nearby(sign, line.pool):
                        yield f"{i}.{j}.{k}"
            continue
        # A name with one word on each line: two such lines count as one.
        if not _changeable(line, words):
            continue
        if whole and whole[-1] == i - 1:
            above = front.lines[i - 1]
            if above.print == line.print and len(above.words()) == len(words) == 1:
                paired |= {i - 1, i}
                yield f"{i - 1}+{i}"
        whole.append(i)
    yield from (f"{i}" for i in whole if i not in paired)


@dataclass(frozen=True)
class NewWord:
    line: int
    start: int
    stop: int
    signs: tuple[Sign | None, ...]
    """What is printed at each place from ``start`` on. None where the old sign stays."""

    def text(self, front: Front) -> str:
        """The whole word as it reads now."""
        old = front.lines[self.line].signs[self.start : self.stop]
        return "".join(
            (new or was or Sign(" ", 0)).char for new, was in zip(self.signs, old, strict=True)
        )


def rewrite(front: Front, change: Change, product_id: str) -> list[NewWord]:
    """The new words of a text change. A sham sets the old ones again."""
    key = [change.seed, product_id, change.size, change.variant, change.region]
    rng = random.Random(json.dumps(key))  # noqa: S311
    taken = {}
    if change.variant == 2 and not change.sham:
        # The same place can change in both ways. A label with few letters needs care to differ.
        other = rewrite(front, change.model_copy(update={"variant": 1}), product_id)
        taken = {(word.line, word.start): word.text(front) for word in other}
    found = []
    for i, start, stop in spans(front, change.region):
        line = front.lines[i]
        if change.sham:
            words = [w for w in line.words() if w[0] < stop and w[1] > start]
            for a, b in words:
                a, b = max(a, start), min(b, stop)
                found.append(NewWord(i, a, b, line.signs[a:b]))
        elif change.size == 1:
            near = _nearby(line.signs[start], line.pool)
            if not near:
                raise ValueError(f"no letter fits at {change.region}")
            others = [sign for sign in near if sign.char != taken.get((i, start))]
            found.append(NewWord(i, start, stop, (rng.choice(others or near),)))
        else:
            for a, b in line.words():
                if a < start or b > stop:
                    continue
                new = choose(line.signs[a:b], line.pool, rng, taken.get((i, a), ""))
                if new:
                    found.append(NewWord(i, a, b, tuple(new)))
    if not found:
        raise ValueError(f"no word can change at {change.region}")
    return found


def _nearby(old: Sign | None, pool: Sequence[Sign]) -> list[Sign]:
    """The signs that fit into the place of one letter without squeezing its neighbours."""
    if old is None:
        return []
    narrow, wide = 0.75 * old.width, 1.15 * old.width
    return [new for new in _options(old, pool) if narrow <= new.width <= wide]


def _large(front: Front, region: str) -> bool:
    """Whether a change here is large enough to count as clear in a picture of middle size."""
    area, cap = 0.0, 0.0
    for i, start, stop in spans(front, region):
        line = front.lines[i]
        area += line.cap * line.width(start, stop)
        cap = max(cap, line.cap)
    tall_enough = cap / front.tall * MIDDLE * SIZE >= LEAST_LETTER
    return tall_enough and area >= LEAST_AREA * front.wide * front.tall


def places(front: Front, size: int, key: object) -> tuple[str, str]:
    """Where the two variants of a text change of this size are made.

    ``key`` decides. Places that are large enough to count as clear come before the others, and
    after those the tallest print. A single letter never counts as clear, so for one it is the word
    around it that must be large enough. A line of several words comes before a line of one word,
    which would change no more than a change of a word. The two places are different wherever the
    label allows it. A word that can change in one way only is a last resort, because the two
    changes of one size must differ.
    """
    if size == 4:
        return "all", "all"
    found = list(_candidates(front, size))
    if not found:
        raise ValueError(f"no text on this front can change in size {size}")
    varied = [region for region in found if _two_ways(front, region)] if size > 1 else []
    found = varied or found

    def tallest(regions: Sequence[str]) -> list[str]:
        cap = [max(front.lines[i].cap for i, *_ in spans(front, region)) for region in regions]
        return [region for region, c in zip(regions, cap, strict=True) if c >= 0.999 * max(cap)]

    word = [region.rsplit(".", 1)[0] if size == 1 else region for region in found]
    large = [region for region, around in zip(found, word, strict=True) if _large(front, around)]
    large = large or tallest(found)
    if size == 3:
        count = [sum(len(front.lines[i].words()) for i, *_ in spans(front, r)) for r in large]
        large = [region for region, n in zip(large, count, strict=True) if n > 1] or large
    rng = random.Random(json.dumps([key, size]))  # noqa: S311
    if len(large) == 1 < len(found) and not varied:
        large.append(rng.choice(tallest([region for region in found if region != large[0]])))
    rng.shuffle(large)
    return large[0], large[-1]
