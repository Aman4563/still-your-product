"""Where the words, the logo and the main colour of a scanned label are.

One file for each product in ``render/regions``, marked by looking at the texture. All places are
pixels of the texture, counted from its top left corner. Print can stand at any angle there. The
texture of a round pack can be stretched here and there. The sizes of letters are pixels of the
texture as if it weren't, so that the same letter has the same size everywhere.
"""

from functools import cache
from pathlib import Path
from typing import Annotated, NamedTuple

from pydantic import AfterValidator, Field, model_validator

from stillyourproduct.products import Model, Text

REGIONS = Path(__file__).parent / "regions"

Length = Annotated[float, Field(gt=0)]
Share = Annotated[float, Field(ge=0, le=1)]
MOST_SCATTERED = 0.6
"""Print scatters no more than this share of its brightness, or of its colour."""


def _mostly_kept(glow: tuple[float, ...]) -> tuple[float, ...]:
    if max(sum(glow[:3]), sum(glow[3:])) > MOST_SCATTERED + 0.002:
        raise ValueError("no print scatters so much of its light")
    return glow


Glow = Annotated[tuple[Share, Share, Share, Share, Share, Share], AfterValidator(_mostly_kept)]
"""How much of the light of some print is scattered around it: of its brightness narrowly, further
and widely, then the same of its colour. These are shares of what the print adds to its background
as it is seen. A scan that isn't quite sharp shows it, most of all where the background is dark.
Pictures often keep colours less sharp than brightness, so they can reach further."""


class Glyph(NamedTuple):
    """One printed letter, figure or other sign."""

    char: str
    x: float
    y: float
    """Where its ink starts, on the base line."""
    turn: float
    """Direction of the base line, in degrees clockwise. 0 for print that runs to the right."""
    width: float
    """Of its ink, along the base line."""
    high: float
    """How far its ink reaches above the base line."""
    low: float
    """How far its ink reaches below the base line. Negative if it ends above it."""
    above: float | None = None
    """How far there is no other print above the base line. None: as far as the cuts beside it."""
    below: float | None = None
    """The same below the base line."""
    wide: float = 1
    """How many pixels of the texture one pixel of print is here, along the base line."""
    tall: float = 1
    """The same upwards, at right angles to the base line."""
    lean: float = 0
    """How far the stem of an upright letter leans to the right here, in degrees: because the
    texture is slanted, or because the base line bends and the letters don't turn with it."""


Spot = tuple[float, float]


class MarkedColour(Model):
    """One colour of a label, and what counts as that colour. Distances are measured in CIELAB, with
    half the weight on lightness, which varies most over a scan."""

    colour: tuple[float, float, float]
    """Its mean, in sRGB levels."""
    near: Length
    """Everything this close to it is this colour."""
    far: Length
    """Everything further away than this is other print."""


class Under(Model):
    """An outline or a shadow that is printed beneath the letters of a line."""

    colour: tuple[float, float, float]
    grow: float = Field(ge=0)
    """How far it reaches out of the letters on every side."""
    right: float = 0
    """How far it is moved along the line."""
    down: float = 0
    """How far it is moved towards the foot of the letters."""
    soft: int = Field(default=1, ge=0)
    """How soft its edge is: how often it is averaged with the pixels around."""
    full: bool = False
    """Whether it fills the holes that it closes in, such as the middle of an O."""


class MarkedLine(Model):
    text: Text
    print: Text
    """Lines of one kind of print share their letters, their size and their colours."""
    cap: Length
    """Height of a capital."""
    contrast: Length
    """What differs from the background by more than this is print, in levels of 255."""
    face: MarkedColour | None = None
    """The letters themselves, if something is printed beneath them."""
    under: tuple[Under, ...] = ()
    """What is printed beneath the letters, from the lowest."""
    fade: float = Field(default=0, ge=0)
    """How much further than ``under`` says a last trace of it can be seen."""
    glow: Glow = (0, 0, 0, 0, 0, 0)
    room: tuple[float, float] | None = None
    """How far new letters may reach above and below the base line, if other print is close."""
    grounds: tuple[tuple[Spot, ...], ...] = ()
    """Outlines of parts of the background that end behind the letters, such as a stripe. Where a
    letter goes, each is filled from its own side."""
    letters: tuple[Glyph, ...]
    """All signs but the spaces."""
    cuts: tuple[Annotated[tuple[Spot, ...], Field(min_length=2)], ...]
    """One before each letter and one after the last, from the top down. Each is a line of two or
    more places. Between two of them there is no other print than their letter, up to their ends
    or as far as the letter says."""
    fused: tuple[int, ...] = ()
    """The cuts that run through ink, because two letters touch."""
    worn: tuple[int, ...] = ()
    """The letters whose ink light or wear has changed. They aren't copied. Counted from 0."""

    @model_validator(mode="after")
    def _complete(self) -> "MarkedLine":
        signs = "".join(self.text.split(" "))
        if "".join(glyph.char for glyph in self.letters) != signs:
            raise ValueError(f"the letters of {self.text!r} differ from its text")
        if len(self.cuts) != len(signs) + 1:
            raise ValueError(f"{self.text!r} needs one more cut than it has letters")
        if any(not 0 < cut < len(signs) for cut in self.fused):
            raise ValueError(f"{self.text!r} has a cut through ink that isn't between two letters")
        if any(not 0 <= letter < len(signs) for letter in self.worn):
            raise ValueError(f"{self.text!r} has no such letter that could be worn")
        if (self.face is None) != (not self.under):
            raise ValueError(f"{self.text!r} needs both a face and what is beneath it, or neither")
        if self.under and any(self.glow):
            raise ValueError(f"{self.text!r} can't have a glow around what is beneath it")
        return self


class MarkedPattern(Model):
    """Part of a pattern that goes round a middle, where the logo hides it."""

    outline: tuple[Spot, ...] = Field(min_length=3)
    middle: Spot
    turn: float
    """The pattern looks the same this many degrees further, clockwise, and can be seen there."""


class MarkedLogo(Model):
    outline: tuple[Spot, ...] = Field(min_length=3)
    """Around the logo, over plain background."""
    room: tuple[Spot, ...] = Field(min_length=3)
    """Around the part of the front in which it can be moved."""
    solid: tuple[tuple[Spot, ...], ...] = ()
    """Parts of the logo that hide everything beneath them, such as a badge. All inside belongs to
    the logo, also what looks like the background around it."""
    grounds: tuple[tuple[Spot, ...], ...] = ()
    """The same as for a line: parts of the background that end behind the logo."""
    patterns: tuple[MarkedPattern, ...] = ()
    turn: float = 0
    contrast: Length
    glow: Glow = (0, 0, 0, 0, 0, 0)


class Marks(Model):
    wide: Length
    tall: Length
    """The size of the pack from the front."""
    lines: tuple[MarkedLine, ...] = Field(min_length=1)
    """From the top."""
    logo: MarkedLogo
    base: MarkedColour
    """The main colour of the label."""

    @model_validator(mode="after")
    def _alike(self) -> "Marks":
        for line in self.lines:
            if any(o.print == line.print and bool(o.under) != bool(line.under) for o in self.lines):
                raise ValueError(f"only some lines of {line.print!r} have print beneath them")
        return self


@cache
def load_marks(product_id: str) -> Marks:
    path = REGIONS / f"{product_id}.json"
    return Marks.model_validate_json(path.read_text(encoding="utf-8"))
