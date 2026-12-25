"""The marks on the scanned labels, checked by numbers.

Most scans are kept for the final test, and nobody may look at their changed pictures before. So
whatever could go wrong with a mark is measured here: a cut through print, a letter that isn't on
one piece of the texture, a new word that runs into something else, a trace of the old one. The
scans themselves are not in this repository. Without them, only what the marks alone can tell is
tested.

``uv run pytest -m scans`` runs the checks that need them, one product after the other. It takes
about an hour and 1 GB of memory. Nothing it makes is written to a file.
"""

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pytest

from render import joined, scanned
from render.change import KnownChange, changes, shams
from render.marks import Marks, Spot, load_marks
from render.scene import SCANS, Altered, Bools, Floats, Ints, Scene, load_scene, scan_front
from render.shift import spread
from render.wording import rewrite
from stillyourproduct.products import Product, load_products
from stillyourproduct.types import Change

SCANNED = [product for product in load_products() if product.origin == "scanned"]
every_scan = pytest.mark.parametrize("product", SCANNED, ids=lambda product: product.id)

ALIKE = 0.12
"""The same letters differ by no more than this in width and height, in heights of a capital."""
MOST_CUT = 0.002
"""No more of any print than this share may touch the outline around it."""
MOST_BESIDE = 0.005
"""No more of any new print than this share may lie on something else than plain background."""


# What is known from the marks


@every_scan
def test_every_scan_is_marked_and_its_front_is_known(product: Product) -> None:
    marks = load_marks(product.id)
    assert len(marks.lines) >= 2
    assert scan_front(product.id) in range(360)


@every_scan
def test_letters_of_one_print_are_alike(product: Product) -> None:
    sizes: dict[tuple[str, str], list[tuple[float, ...]]] = defaultdict(list)
    for line in load_marks(product.id).lines:
        for i, glyph in enumerate(line.letters):
            if scanned._usual(line, i) and i not in line.fused and i + 1 not in line.fused:
                ends = glyph.width, glyph.high, glyph.low
                sizes[line.print, glyph.char].append(tuple(end / line.cap for end in ends))
    odd = {}
    for letter, found in sizes.items():
        ends = np.array(found)
        if (np.abs(ends - np.median(ends, axis=0)) > ALIKE).any():
            odd[letter] = ends.round(2).tolist()
    assert odd == {}


@every_scan
def test_lines_do_not_share_a_place(product: Product) -> None:
    """Print that is lifted twice would be put back twice."""
    lines = load_marks(product.id).lines
    cells = [[np.array(cell) for cell in scanned._cells(line)] for line in lines]
    size = math.ceil(max(cell.max() for row in cells for cell in row))
    taken: Ints = np.full((size, size), -1, dtype=np.int64)
    for number, row in enumerate(cells):
        for glyph, cell in zip(lines[number].letters, row, strict=True):
            left, top = (math.floor(low) for low in cell.min(axis=0))
            right, bottom = (math.ceil(high) for high in cell.max(axis=0))
            inside = scanned._inside(cell, left, top, (bottom - top, right - left))
            part = taken[top:bottom, left:right]
            others = {lines[n].text for n in np.unique(part[inside]) if n not in (-1, number)}
            assert others == set(), (lines[number].text, glyph.char)
            part[inside] = number


# What takes a scan to see


@dataclass
class Scan:
    product: Product
    scene: Scene
    marks: Marks

    def make(self, change: Change) -> tuple[Altered, list[scanned._Canvas]]:
        """A change, and the pieces of print that were set for it."""
        kept: list[scanned._Canvas] = []
        printed = scanned._printed

        def keep(
            texture: np.ndarray, canvases: Sequence[scanned._Canvas]
        ) -> tuple[np.ndarray, Bools]:
            kept.extend(canvases)
            return printed(texture, canvases)

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(scanned, "_printed", keep)
            return KnownChange(self.product, change).apply(self.scene), kept


@pytest.fixture(scope="module", params=SCANNED, ids=lambda product: product.id)
def scan(request: pytest.FixtureRequest) -> Iterator[Scan]:
    if not (SCANS / request.param.id).is_dir():
        pytest.skip("the scans are not in this repository")
    yield Scan(request.param, load_scene(request.param), load_marks(request.param.id))


def places(scene: Scene, left: int, top: int, shape: tuple[int, int]) -> tuple[Floats, Bools]:
    """Which place on the front of the pack each pixel of a part of the texture shows, and which
    pixels show one."""
    mesh = scene.mesh
    front = mesh.normals[:, 1] < -0.2
    corners = mesh.vertices[mesh.faces[front]]
    height, width = scene.texture.shape[:2]
    spots = mesh.uv[front] * [width, height] - [left, top]
    found, depth = joined._draw(spots, corners[..., 1], corners[..., [0, 2]], shape[1], shape[0])
    known = np.isfinite(depth)
    return np.dstack([found, np.where(known, depth, 0)]), known


def torn(scene: Scene, outline: Sequence[Spot]) -> tuple[int, int]:
    """How many pixels within an outline show nothing of the front, and at how many the texture
    jumps from one place of the pack to another."""
    spots = np.array(outline)
    left, top = (int(edge) for edge in np.floor(spots.min(axis=0)) - 1)
    right, bottom = (int(edge) for edge in np.ceil(spots.max(axis=0)) + 1)
    shape = (bottom - top, right - left)
    area = scanned._inside(outline, left, top, shape)
    place, known = places(scene, left, top, shape)
    steps = []
    for axis in (0, 1):
        ends = (range(shape[axis] - 1), range(1, shape[axis]))
        both = np.logical_and(*(np.take(area & known, end, axis) for end in ends))
        steps.append(np.linalg.norm(np.diff(place, axis=axis), axis=2)[both])
    usual = max((float(np.median(found)) for found in steps if found.size), default=0.0)
    jumps = sum(int((found > 4 * usual).sum()) for found in steps)
    return int((area & ~known).sum()), jumps


def cut_off(scan: Scan) -> dict[str, float]:
    """How much of each line's print, and of the logo, touches the outlines around it."""
    logo, texture = scan.marks.logo, scan.scene.texture
    lifted = {line.text: scanned._lift_line(texture, line) for line in scan.marks.lines}
    lifted["the logo"] = scanned._lift(
        texture, [logo.outline], logo.contrast, 24, logo.grounds, logo.glow
    )
    return {
        name: float((part.ink & spread(part.cells < 0, 1)).sum() / part.ink.sum())
        for name, part in lifted.items()
    }


def landed(scan: Scan, change: Change, canvases: Sequence[scanned._Canvas]) -> dict[str, float]:
    """How much of the new print of each line lies on something else than plain background, after
    all old print of the change has gone."""
    page = scan.scene.texture.astype(np.float32)
    gone = np.zeros(page.shape[:2], dtype=bool)
    for canvas in canvases:
        canvas.clear(page, gone)
    if change.kind == "text":
        words = rewrite(scanned.front(scan.product.id), change, scan.product.id)
        lines = [scan.marks.lines[number] for number in dict.fromkeys(w.line for w in words)]
        parts = [(line.text, line.contrast) for line in lines]
    else:
        parts = [("the logo", scan.marks.logo.contrast)]
    found = {}
    for (name, contrast), canvas in zip(parts, canvases, strict=True):
        new = canvas.share > 0.5
        away = np.linalg.norm(page[canvas.window] - canvas.plate, axis=2)
        found[name] = float((away[new] > contrast).mean()) if new.any() else 0.0
    return found


@pytest.mark.scans
def test_every_mark_lies_on_one_piece_of_the_texture(scan: Scan) -> None:
    for line in scan.marks.lines:
        for glyph, cell in zip(line.letters, scanned._cells(line), strict=True):
            assert torn(scan.scene, cell) == (0, 0), (line.text, glyph.char)
    assert torn(scan.scene, scan.marks.logo.outline) == (0, 0), "the logo"


@pytest.mark.scans
def test_no_print_is_cut_by_the_outlines_around_it(scan: Scan) -> None:
    assert {name: part for name, part in cut_off(scan).items() if part > MOST_CUT} == {}


@pytest.mark.scans
@pytest.mark.parametrize("kind", ["text", "logo"])
def test_new_print_lies_on_plain_background(scan: Scan, kind: str) -> None:
    for change in changes(scan.product):
        if change.kind == kind:
            found, canvases = scan.make(change)
            same = found.texture == scan.scene.texture
            assert same[~found.changed].all(), change
            off = {k: v for k, v in landed(scan, change, canvases).items() if v > MOST_BESIDE}
            assert off == {}, change


@pytest.mark.scans
def test_a_sham_leaves_a_scan_as_it_was(scan: Scan) -> None:
    for sham in shams(scan.product):
        found, _ = scan.make(sham)
        off = np.abs(found.texture.astype(np.int16) - scan.scene.texture)
        assert off.max() <= 2, sham
