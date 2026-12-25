"""The marks on the scanned labels, and the changes made with them, checked by numbers.

Most scans are kept for the final test, and nobody may look at their changed pictures before. So
whatever could go wrong with a mark is measured here: a cut through print, a letter that isn't on
one piece of the texture, a new word that runs into something else, a trace of the old one. The
scans themselves are not in this repository. Without them, only what the marks alone can tell is
tested.

``uv run pytest -m scans`` runs the checks that need them, one product after the other. It takes a
few minutes for each and 1.5 GB of memory. The numbers are kept in .cache, so that a run goes on
where it was stopped. No picture is kept, or drawn at all.
"""

import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from render import joined, scanned
from render.change import RENDERER, KnownChange, changes, shams
from render.colour import difference, to_lab
from render.grain import most
from render.invented import COLOUR_STEPS
from render.marks import Marks, Spot, load_marks
from render.render import _pixels, look, render
from render.scene import (
    SCANS,
    SIZE,
    Altered,
    Bools,
    Bytes,
    Camera,
    Floats,
    Ints,
    Scene,
    Shot,
    aim,
    load_scene,
    reference_shot,
    scan_front,
)
from render.shift import spread
from render.wording import rewrite
from stillyourproduct.products import ROOT, Product, load_products
from stillyourproduct.types import Change

SCANNED = [product for product in load_products() if product.origin == "scanned"]
every_scan = pytest.mark.parametrize("product", SCANNED, ids=lambda product: product.id)
KEPT = ROOT / ".cache" / "changes"
"""The numbers of each scan."""
CODE = ("change", "colour", "grain", "invented", "joined", "marks", "render", "scanned", "scene")
"""What the numbers depend on, with ``shift``, ``wording`` and this file."""

ALIKE = 0.12
"""The same letters differ by no more than this in width and height, in heights of a capital."""
LOOKED_AT = {("Marc_Anthony_Skip_Professional_Oil_of_Morocco_Conditioner_with_Argan_Oil", "i")}
"""Letters that do differ more on the pack: the dot of one i stands higher than those of others."""
MOST_CUT = 0.002
"""No more of any print than this share may touch the outline around it."""
MOST_BESIDE = 0.005
"""No more of any new print than this share may lie on something else than plain background."""
MOST_LEFT = 0.005
"""No more of any old print than this share may still be seen where no new print is."""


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
            whole = i not in line.fused and i + 1 not in line.fused
            if whole and scanned._usual(line, i) and glyph.char.isalnum():
                ends = glyph.width, glyph.high, glyph.low
                sizes[line.print, glyph.char].append(tuple(end / line.cap for end in ends))
    odd = {}
    for letter, found in sizes.items():
        ends = np.array(found)
        alike = (np.abs(ends - np.median(ends, axis=0)) <= ALIKE).all()
        if not alike and (product.id, letter[1]) not in LOOKED_AT:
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


class Blank:
    """An engine that draws nothing. What a scorer is told can be worked out without a picture, and
    of most scans nobody may make one."""

    name = "blank"

    def draw(self, scene: Scene, camera: Camera, shot: Shot) -> Bytes:
        return np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

    def peak_memory(self) -> int:
        return 0


@dataclass(frozen=True)
class Made:
    """A change that was made, and the pieces of print that were set for it."""

    altered: Altered
    canvases: list[scanned._Canvas]

    @cached_property
    def new(self) -> Bools:
        """Where new print is, or close to it."""
        found: Bools = np.zeros(self.altered.changed.shape, dtype=bool)
        for canvas in self.canvases:
            line = getattr(canvas, "line", None)
            reach = scanned._trace(line) if line else 0
            found[canvas.window] |= spread(most(canvas.share, reach) > 0.02, scanned.EDGE)
        return found


@dataclass
class Scan:
    product: Product

    @cached_property
    def scene(self) -> Scene:
        return load_scene(self.product)

    @cached_property
    def marks(self) -> Marks:
        return load_marks(self.product.id)

    def make(self, change: Change, seen: Callable[[Made], dict[str, Any]]) -> dict[str, Any]:
        """Make one change, and tell what a scorer would know about it, and what ``seen`` finds."""
        kept: list[Any] = []
        canvases: list[scanned._Canvas] = []
        printed, known = scanned._printed, KnownChange(self.product, change)

        def keep(texture: Bytes, pieces: Sequence[scanned._Canvas]) -> tuple[Bytes, Bools, Bools]:
            canvases.extend(pieces)
            return printed(texture, pieces)

        class Keeping:
            def apply(self, scene: Scene) -> Altered:
                kept.append(known.apply(scene))
                return kept[-1]

        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(scanned, "_printed", keep)
            told = render(
                *(self.product, reference_shot(self.product), Keeping()),
                engine=Blank(),
                scene=self.scene,
            )
        assert told.share is not None
        return {
            **{key: getattr(change, key) for key in ("kind", "size", "variant", "region", "sham")},
            "letter": told.letter_height if change.kind == "text" else None,
            "seen": told.share.of_reference,
            "area": told.changed_area,
            "box": told.box_area,
            **seen(Made(kept[0], canvases)),
        }

    @cached_property
    def numbers(self) -> dict[str, Any]:
        """All that is measured of a scan. It is kept as long as nothing changes that it depends
        on."""
        code = [ROOT / "render" / f"{name}.py" for name in (*CODE, "shift", "wording")]
        texts = [file.read_text() for file in (*code, Path(__file__))]
        parts = [scanned.fingerprint(self.product.id), RENDERER, *texts]
        key, file = hashlib.sha256("".join(parts).encode()).hexdigest(), KEPT / self.product.id
        file = file.with_name(f"{file.name}.json")
        if file.is_file() and (known := json.loads(file.read_text()))["key"] == key:
            return dict(known)
        if not (SCANS / self.product.id).is_dir():
            pytest.skip("the scans are not in this repository")
        start = time.monotonic()
        found = {"key": key, **measured(self)}
        found["seconds"] = round(time.monotonic() - start)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(found, indent=1, ensure_ascii=False))
        return found


@pytest.fixture(scope="module", params=SCANNED, ids=lambda product: product.id)
def scan(request: pytest.FixtureRequest) -> Scan:
    return Scan(request.param)


def places(scene: Scene, left: int, top: int, shape: tuple[int, int]) -> tuple[Floats, Bools]:
    """Which place on the front of the pack each pixel of a part of the texture shows, and which
    pixels show one."""
    mesh = scene.mesh
    front = mesh.normals[:, 1] < -0.2
    corners = mesh.vertices[mesh.faces[front]]
    height, width = scene.texture.shape[:2]
    spots = mesh.uv[front] * [width, height] - [left, top]
    found, depth, _ = joined._draw(spots, corners[..., 1], corners[..., [0, 2]], shape[1], shape[0])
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


def ground_taken_for_letters(scan: Scan) -> dict[str, float]:
    """How much of the plain background of each line with an outline has the colour of its letters.
    Such a line is taken apart by that colour."""
    found = {}
    for line in scan.marks.lines:
        if line.face:
            lifted = scanned._lift_line(scan.scene.texture, line)
            share = scanned._near(line.face, lifted.plate)[1][spread(lifted.cells >= 0, 1)]
            found[line.text] = float(share.mean())
    return found


def names(scan: Scan, change: Change) -> list[tuple[str, float]]:
    """What each piece of print is called that a change sets anew, and its contrast."""
    if change.kind == "logo":
        return [("the logo", scan.marks.logo.contrast)]
    words = rewrite(scanned.front(scan.product.id), change, scan.product.id)
    lines = [scan.marks.lines[number] for number in dict.fromkeys(word.line for word in words)]
    return [(line.text, line.contrast) for line in lines]


def beside(scan: Scan, change: Change, made: Made) -> dict[str, float]:
    """How much of the new print lies on something else than plain background, once all old print of
    the change is gone."""
    page = scan.scene.texture.astype(np.float32)
    gone = np.zeros(page.shape[:2], dtype=bool)
    for canvas in made.canvases:
        canvas.clear(page, gone)
    found = {}
    for (name, contrast), canvas in zip(names(scan, change), made.canvases, strict=True):
        new = canvas.share > 0.5
        away = np.linalg.norm(page[canvas.window] - canvas.plate, axis=2)
        found[name] = float((away[new] > contrast).mean()) if new.any() else 0.0
    return found


def left(scan: Scan, change: Change, made: Made) -> dict[str, float]:
    """How much of the old print can still be seen where no new print is."""
    found = {}
    for (name, contrast), canvas in zip(names(scan, change), made.canvases, strict=True):
        old = np.linalg.norm(canvas.old, axis=2) > contrast
        bare = old & ~made.new[canvas.window]
        here = made.altered.texture[canvas.window].astype(np.float32)
        off = [np.linalg.norm(here - ground, axis=2) for ground in (canvas.plate, canvas.dark)]
        found[name] = float((np.minimum(*off)[bare] > contrast).sum() / max(old.sum(), 1))
    return found


def distance(scan: Scan, made: Made) -> float:
    """How far the main colour of the front moved, in CIEDE2000, on the texture as it was
    written."""
    mesh = scan.scene.mesh
    seen = look(mesh, aim(mesh, reference_shot(scan.product)))
    shown = seen.uv[seen.mask & mesh.label_faces()[seen.face]]
    old, new = (
        texture[_pixels(shown, texture.shape)].astype(np.float32)
        for texture in (scan.scene.texture, made.altered.texture)
    )
    core = scanned._near(scan.marks.base, old[None])[0][0]
    return difference(*(to_lab(part[core].mean(axis=0, dtype=float)) for part in (old, new)))


def measured(scan: Scan) -> dict[str, Any]:
    marks, texture = scan.marks, scan.scene.texture

    def seen(change: Change, made: Made) -> dict[str, Any]:
        if change.kind == "shape":
            tall = [np.ptp(m.vertices[:, 2]) for m in (scan.scene.mesh, made.altered.mesh)]
            return {"taller": float(tall[1] / tall[0] - 1)}
        if change.kind == "colour":
            return {"distance": distance(scan, made)}
        if change.sham:
            return {"off": int(np.abs(made.altered.texture.astype(np.int16) - texture).max())}
        return {"beside": beside(scan, change, made), "left": left(scan, change, made)}

    pieces = [
        (f"{line.text}: {glyph.char}", cell)
        for line in marks.lines
        for glyph, cell in zip(line.letters, scanned._cells(line), strict=True)
    ]
    return {
        "torn": {
            name: found
            for name, cell in [*pieces, ("the logo", marks.logo.outline)]
            if (found := torn(scan.scene, cell)) != (0, 0)
        },
        "cut": cut_off(scan),
        "ground": ground_taken_for_letters(scan),
        "changes": [
            scan.make(change, lambda made, change=change: seen(change, made))
            for change in (*changes(scan.product), *shams(scan.product))
        ],
    }


@pytest.mark.scans
def test_every_mark_lies_on_one_piece_of_the_texture(scan: Scan) -> None:
    assert scan.numbers["torn"] == {}


@pytest.mark.scans
def test_no_print_is_cut_by_the_outlines_around_it(scan: Scan) -> None:
    assert {name: part for name, part in scan.numbers["cut"].items() if part > MOST_CUT} == {}


@pytest.mark.scans
def test_letters_with_an_outline_are_told_from_their_background(scan: Scan) -> None:
    assert {name: part for name, part in scan.numbers["ground"].items() if part > 0.01} == {}


def odd(scan: Scan, measure: str, most_: float) -> dict[str, dict[str, float]]:
    """The changes for which a measure is above its limit."""
    found = {}
    for one in scan.numbers["changes"]:
        if above := {name: part for name, part in one.get(measure, {}).items() if part > most_}:
            found[f"{one['kind']} {one['size']}.{one['variant']}"] = above
    return found


@pytest.mark.scans
def test_new_print_lies_on_plain_background(scan: Scan) -> None:
    assert odd(scan, "beside", MOST_BESIDE) == {}


@pytest.mark.scans
def test_nothing_is_left_of_the_old_print(scan: Scan) -> None:
    assert odd(scan, "left", MOST_LEFT) == {}


@pytest.mark.scans
def test_a_sham_leaves_a_scan_as_it_was(scan: Scan) -> None:
    found = [one["off"] for one in scan.numbers["changes"] if one["sham"]]
    assert len(found) == 2 and max(found) <= 2


@pytest.mark.scans
def test_colours_and_shapes_change_as_far_as_asked(scan: Scan) -> None:
    for one in scan.numbers["changes"]:
        if one["kind"] == "colour":
            assert one["distance"] == pytest.approx(COLOUR_STEPS[one["size"]], abs=0.3), one
        if one["kind"] == "shape":
            assert one["taller"] == pytest.approx(0.01 * 2 ** one["size"], abs=0.002), one


@pytest.mark.scans
def test_every_change_can_be_seen_in_the_reference_shot(scan: Scan) -> None:
    """That shot shows the front. A change that isn't on it couldn't be found by anybody."""
    for one in scan.numbers["changes"]:
        assert one["seen"] >= 0.95, one
        assert one["area"] > 0, one
        assert one["kind"] != "text" or one["letter"] > 0, one
