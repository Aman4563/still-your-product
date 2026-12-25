"""Sheets to look at: the known changes of the development products, each beside the original.

Usage: uv run python -m render.sheets invented|scanned [--flat]

The scanned products are real brands, so everything stays in .cache. Of the products that are kept
for the final test nothing is ever drawn here. A run ends after 40 minutes, or above 3 GB of memory.
Start it again and it goes on from there.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render.blender import BlenderEngine
from render.change import KINDS, SIZES, KnownChange, changes, picture_id, shams, truth
from render.render import Engine, FlatEngine, RenderResult, render
from render.scene import SIZE, Bools, Bytes, Scene, Shot, camera_shots, load_scene, reference_shot
from stillyourproduct.products import ROOT, Product, load_products
from stillyourproduct.types import Change

SHEETS = ROOT / ".cache" / "sheets"
SECONDS = 40 * 60
MEMORY = 3 * 1024**3
AROUND = 24
"""What is shown around a change, in pixels."""
CELL, GAP = 240, 6
"""The largest side of a picture on a sheet, and the space between two."""
HEAD, LEFT = 24, 130
"""Room for the words above and beside the pictures."""
PAGE = 1500
"""Pages with pictures at their full size are no wider or higher than this."""

Window = tuple[int, int, int, int]
"""Left, top, right and bottom, in pixels."""


def development(origin: str) -> list[Product]:
    """The products that may be looked at."""
    return [product for product in load_products("dev") if product.origin == origin]


def crop_of(changed: Bools) -> Window:
    """The part of a picture that shows a change and some of what is around it."""
    rows, columns = np.nonzero(changed)
    if not rows.size:
        return 0, 0, SIZE, SIZE
    left, top = max(0, int(columns.min()) - AROUND), max(0, int(rows.min()) - AROUND)
    right, bottom = int(columns.max()) + 1 + AROUND, int(rows.max()) + 1 + AROUND
    return left, top, min(SIZE, right), min(SIZE, bottom)


def pair(one: Bytes, two: Bytes, where: Window, most: int = SIZE) -> Image.Image:
    """The same part of two pictures, side by side. Shrunk only if a side is longer than ``most``.
    Two wide parts at full size are set one above the other."""
    crops = [Image.fromarray(picture).crop(where) for picture in (one, two)]
    width, height = crops[0].size
    factor = min(1.0, most / max(width, height))
    if factor < 1:
        width, height = round(width * factor), round(height * factor)
        crops = [crop.resize((width, height), Image.Resampling.LANCZOS) for crop in crops]
    beside = 2 * width + GAP <= PAGE
    size = (2 * width + GAP, height) if beside else (width, 2 * height + GAP)
    found = Image.new("RGB", size, "white")
    found.paste(crops[0], (0, 0))
    found.paste(crops[1], (width + GAP, 0) if beside else (0, height + GAP))
    return found


@dataclass(frozen=True)
class Picture:
    file: Path
    change: Change | None
    shot: Shot
    original: "Picture | None"
    """The same shot of the unchanged product."""
    where: Window
    """The part that shows the change."""
    told: str
    """What a scorer knows about it, in a few words."""

    def pixels(self) -> Bytes:
        with Image.open(self.file) as picture:
            return np.asarray(picture.convert("RGB"))


def _told(change: Change | None, result: RenderResult) -> str:
    known = truth("sheet", change, result)
    if change is None:
        return "unchanged"
    parts = [f"{change.kind} {change.size}.{change.variant}"]
    parts += ["sham"] if change.sham else []
    parts += [f"{known.letter_height:.0f} px"] if change.kind == "text" else []
    parts += [f"seen {known.share_of_reference:.0%}", f"area {result.changed_area:.1%}"]
    parts += [f"box {known.box_area:.1%}"] if known.box_area is not None else []
    return ", ".join([*parts, "clear" if known.clear else "not clear"])


class Sheets:
    """Draws the pictures, keeps them in a folder, and sets them side by side."""

    def __init__(
        self,
        folder: Path,
        engine: Engine,
        *,
        load: Callable[[Product], Scene] = load_scene,
        seconds: float = SECONDS,
        memory: int = MEMORY,
    ) -> None:
        self.folder, self.engine, self.load = folder, engine, load
        self.memory, self.end = memory, time.monotonic() + seconds
        self.kept = folder / engine.name.split(",")[0].replace(" ", "-")

    def _wanted(self, product: Product) -> Iterator[tuple[Change | None, Shot]]:
        """Variant 1 of each change in the shot of the reference, variant 2 in another one."""
        if product.part != "dev":
            raise ValueError(f"{product.id} is kept for the final test")
        shots = reference_shot(product), camera_shots(product, 1)[0]
        yield from ((None, shot) for shot in shots)
        for change in (*changes(product), *shams(product)):
            yield change, shots[change.variant - 1]

    def _file(self, product: Product, change: Change | None, shot: Shot) -> Path:
        return self.kept / f"{picture_id(product, change, shot)}.jpg"

    def _held(self) -> int:
        """Most bytes of memory held so far, by this program and by the one that draws."""
        own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        own = own if sys.platform == "darwin" else own * 1024
        return own + (0 if isinstance(self.engine, FlatEngine) else self.engine.peak_memory())

    def draw(self, product: Product) -> bool:
        """Draw what isn't there yet. False if the time was over before the last picture."""
        scene = None
        for change, shot in self._wanted(product):
            file = self._file(product, change, shot)
            if file.with_suffix(".json").is_file():
                continue
            if time.monotonic() >= self.end:
                return False
            scene = scene or self.load(product)
            known = KnownChange(product, change) if change else None
            result = render(product, shot, known, engine=self.engine, scene=scene)
            about = {"where": crop_of(result.changed), "told": _told(change, result)}
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(result.picture)
            # This file says that the picture is complete.
            file.with_suffix(".json").write_text(json.dumps(about), encoding="utf-8")
            if self._held() > self.memory:
                raise MemoryError(f"{self._held() / 1024**3:.2f} GB after {about['told']}")
        return True

    def pictures(self, product: Product) -> list[Picture]:
        """Everything that was drawn of a product, the unchanged pictures at the start."""
        found: list[Picture] = []
        originals: dict[Shot, Picture] = {}
        for change, shot in self._wanted(product):
            file = self._file(product, change, shot)
            about = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
            left, top, right, bottom = about["where"]
            where = left, top, right, bottom
            made = Picture(file, change, shot, originals.get(shot), where, about["told"])
            originals.setdefault(shot, made)
            found.append(made)
        return found

    def sheet(self, products: Sequence[Product], name: str) -> Path:
        """One row for each product and kind, one column for each size: the original, then the
        changed picture."""
        step, font = CELL + GAP, ImageFont.load_default(13)
        size = LEFT + 2 * len(SIZES) * step, HEAD + len(products) * len(KINDS) * step
        page = Image.new("RGB", size, "white")
        write = ImageDraw.Draw(page)
        for size_ in SIZES:
            write.text((LEFT + 2 * (size_ - 1) * step, 4), f"size {size_}", "black", font)
        for i, product in enumerate(products):
            for picture in self.pictures(product):
                change, original = picture.change, picture.original
                if change is None or original is None or change.sham or change.variant != 1:
                    continue
                left = LEFT + 2 * (change.size - 1) * step
                top = HEAD + (i * len(KINDS) + KINDS.index(change.kind)) * step
                both = pair(original.pixels(), picture.pixels(), picture.where, CELL)
                page.paste(both, (left, top))
                if change.size == 1:
                    label = "\n".join([*product.id.replace("-", "_").split("_"), "", change.kind])
                    write.text((4, top), label, "black", font)
        file = self.folder / f"{name}.png"
        page.save(file)
        return file

    def pages(self, product: Product) -> list[Path]:
        """All changes of a product at their full size, on as few pages as it takes."""
        font, tiles = ImageFont.load_default(13), []
        for picture in self.pictures(product):
            if picture.original is None:
                continue
            both = pair(picture.original.pixels(), picture.pixels(), picture.where)
            width = max(both.width, _long(picture.told, font))
            tile = Image.new("RGB", (width, both.height + HEAD), "white")
            tile.paste(both, (0, HEAD))
            ImageDraw.Draw(tile).text((2, 4), picture.told, "black", font)
            tiles.append(tile)
        files = []
        for n, page in enumerate(_packed(tiles)):
            files.append(self.folder / product.id / f"{n}.png")
            files[-1].parent.mkdir(parents=True, exist_ok=True)
            page.save(files[-1])
        return files


def _long(text: str, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> int:
    return round(font.getlength(text)) + 4


def _packed(tiles: Sequence[Image.Image]) -> list[Image.Image]:
    """Set pictures in rows on pages, the highest at the top."""
    pages: list[list[list[Image.Image]]] = [[]]
    for tile in sorted(tiles, key=lambda tile: -tile.height):
        for page in pages:
            row = next(
                (r for r in page if sum(t.width + GAP for t in r) + tile.width <= PAGE), None
            )
            if row is not None:
                row.append(tile)
                break
            if sum(r[0].height + GAP for r in page) + tile.height <= PAGE or not page:
                page.append([tile])
                break
        else:
            pages.append([[tile]])
    found = []
    for page in pages:
        if not page:
            continue
        width = max(sum(tile.width + GAP for tile in row) for row in page)
        whole = Image.new("RGB", (width, sum(row[0].height + GAP for row in page)), "white")
        top = 0
        for row in page:
            left = 0
            for tile in row:
                whole.paste(tile, (left, top))
                left += tile.width + GAP
            top += row[0].height + GAP
        found.append(whole)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", choices=("invented", "scanned"))
    parser.add_argument("--flat", action="store_true", help="draw without Blender, for a trial")
    chosen = parser.parse_args()
    products = development(chosen.origin)
    with nullcontext(FlatEngine()) if chosen.flat else BlenderEngine("paths") as engine:
        made = Sheets(SHEETS, engine)
        for product in products:
            start = time.monotonic()
            if not made.draw(product):
                print("The time is over. Start this again to go on.")
                return 3
            for page in made.pages(product):
                print(page)
            print(f"{product.id}: {time.monotonic() - start:.0f} s", flush=True)
        print(made.sheet(products, chosen.origin))
    return 0


if __name__ == "__main__":
    sys.exit(main())
