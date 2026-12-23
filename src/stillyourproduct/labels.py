"""The labels of the invented products: what is on each one, and how to draw it flat.

A label is an SVG in millimetres. Its layers are separate groups, so that one thing can be changed
and nothing else moves. All text is live text in a bundled font.
"""

import io
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import resvg_py
from PIL import Image
from pydantic import Field, TypeAdapter

from stillyourproduct.products import ROOT, Model, Shape, Text

INVENTED = ROOT / "products" / "invented"
FONTS = INVENTED / "fonts"
LAYERS = ("base", "art", "mark", "name", "small")
"""From the back to the front: main colour, pictures, brand mark, product name, small text."""

Colour = Annotated[str, Field(pattern=r"^#[0-9A-F]{6}$")]
Millimetres = Annotated[float, Field(gt=0)]


class NameLine(Model):
    """The largest line of the product's name, for measuring how tall its capitals come out."""

    text: Text
    x: float
    """A place within the line, from the left edge of the label."""
    baseline: float
    cap_height: Millimetres


class Pack(Model):
    """The parts of the pack that the label doesn't cover."""

    finish: Literal["paper", "plastic", "glass", "metal"]
    body_colour: Colour
    cap_colour: Colour


class Label(Model):
    id: str = Field(pattern=r"^[a-z]+$")
    brand: Text
    product: Text
    shape: Shape
    size: dict[
        Literal["width", "height", "depth", "diameter", "flat_width", "label_height"], Millimetres
    ]
    """The size of the pack. A box label unfolds to its left, front and right, with the top above.
    Every other label goes once around the pack, with the middle at the front. ``flat_width`` is
    the width of a tube at its flat end."""
    main_colour: Colour
    name_line: NameLine
    pack: Pack
    fonts: list[str] = Field(min_length=1)
    """Font files, below the fonts folder."""

    def path(self) -> Path:
        return INVENTED / f"{self.id}.svg"

    def font_files(self) -> list[Path]:
        return [FONTS / name for name in self.fonts]


class Search(Model):
    where: Text
    words: Text


class Name(Model):
    """What was found for an invented name, and whether it was kept."""

    name: Text
    trade: Text
    kept: bool
    searched_on: date
    searches: list[Search]
    found: Text


def load_labels() -> list[Label]:
    body = (INVENTED / "labels.json").read_bytes()
    return TypeAdapter(list[Label]).validate_json(body)


def load_names() -> list[Name]:
    body = (INVENTED / "names.json").read_bytes()
    return TypeAdapter(list[Name]).validate_json(body)


def draw_label(label: Label, width: int, *, svg: str | None = None) -> Image.Image:
    """The flat label, ``width`` pixels wide, as RGBA. ``svg`` replaces the label's own drawing.

    Only the fonts that the label lists are loaded, never those of the computer.
    """
    if svg is None:
        svg = label.path().read_text(encoding="utf-8")
    body = resvg_py.svg_to_bytes(
        svg_string=svg,
        width=width,
        dpi=96,
        skip_system_fonts=True,
        font_files=[str(path) for path in label.font_files()],
    )
    with Image.open(io.BytesIO(bytes(body))) as picture:
        return picture.convert("RGBA")
