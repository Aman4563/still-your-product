"""The sheets of changed products that a person looks at."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from render import sheets
from render.change import KnownChange, changes, shams
from render.render import Engine, FlatEngine, RenderResult, Share
from render.scene import SIZE, Mesh, Scene, Shot, load_scene
from render.sheets import Sheets, crop_of, development, pair
from stillyourproduct.products import ROOT, Product, load_products
from stillyourproduct.types import Change

PRODUCT = development("invented")[0]


class Quick(FlatEngine):
    """Draws nothing but a grey square with a brighter one, and counts. Gives up after some."""

    name = "quick"

    def __init__(self, most: int = 10**6) -> None:
        self.asked: list[tuple[Change | None, Shot]] = []
        self.most = most

    def render(
        self,
        product: Product,
        shot: Shot,
        change: KnownChange | None = None,
        *,
        engine: Engine,
        scene: Scene,
    ) -> RenderResult:
        if len(self.asked) == self.most:
            raise KeyboardInterrupt
        self.asked.append((change.change if change else None, shot))
        picture, body = np.full((SIZE, SIZE, 3), 90, dtype=np.uint8), io.BytesIO()
        changed = np.zeros((SIZE, SIZE), dtype=bool)
        if change:
            size = 40 * change.change.size
            changed[500 : 500 + size, 500 : 500 + size] = True
            picture[changed] = 220
        Image.fromarray(picture).save(body, "JPEG", quality=95)
        whole = np.ones((SIZE, SIZE), dtype=bool)
        share = Share(1, 1) if change else None
        return RenderResult(body.getvalue(), whole, changed, share, 0.1, 0.1, 30, 1, 1, self.name)


SCENE = Scene(Mesh(*(np.zeros((0, 3)),) * 3, np.zeros(0), ()), np.zeros((1, 1, 3), dtype=np.uint8))


def quick(folder: Path, engine: Quick, monkeypatch: pytest.MonkeyPatch, **limits: float) -> Sheets:
    monkeypatch.setattr(sheets, "render", engine.render)
    return Sheets(folder, engine, load=lambda product: SCENE, **limits)


@pytest.fixture
def drawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sheets:
    """All pictures of one product."""
    made = quick(tmp_path, Quick(), monkeypatch)
    assert made.draw(PRODUCT)
    return made


@pytest.mark.parametrize("origin", ["invented", "scanned"])
def test_only_products_of_the_development_part_are_on_a_sheet(origin: str) -> None:
    found = development(origin)
    assert len(found) == {"invented": 8, "scanned": 14}[origin]
    assert {(product.part, product.origin) for product in found} == {("dev", origin)}


def test_no_picture_of_a_test_product_is_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = Quick()
    made = quick(tmp_path, engine, monkeypatch)
    for product in load_products("test"):
        for attempt in (made.draw, made.pictures, made.pages):
            with pytest.raises(ValueError, match="kept for the final test"):
                attempt(product)
    assert engine.asked == [] and list(tmp_path.iterdir()) == []


def test_sheets_stay_in_the_cache() -> None:
    """They show real brands."""
    assert sheets.SHEETS.is_relative_to(ROOT / ".cache")


def test_drawing_goes_on_where_it_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(KeyboardInterrupt):
        quick(tmp_path, Quick(most=5), monkeypatch).draw(PRODUCT)
    second, third = Quick(), Quick()
    assert quick(tmp_path, second, monkeypatch).draw(PRODUCT)
    # Two originals, 32 changes and two shams. The sixth was the one that stopped.
    assert len(second.asked) == 36 - 5
    assert quick(tmp_path, third, monkeypatch).draw(PRODUCT)
    assert third.asked == []


def test_drawing_stops_when_the_time_is_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = Quick()
    assert not quick(tmp_path, engine, monkeypatch, seconds=0).draw(PRODUCT)
    assert engine.asked == []


def test_drawing_stops_when_it_holds_too_much_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = Quick()
    with pytest.raises(MemoryError):
        quick(tmp_path, engine, monkeypatch, memory=1).draw(PRODUCT)
    assert len(engine.asked) == 1


def test_every_change_is_shown_beside_the_original_in_the_same_shot(drawn: Sheets) -> None:
    found = drawn.pictures(PRODUCT)
    kinds = ("text", "logo", "colour", "shape")
    asked = [(k, s, v) for k in kinds for s in (1, 2, 3, 4) for v in (1, 2)]
    changed = [p for p in found if p.change]
    assert [(p.change.kind, p.change.size, p.change.variant) for p in changed[:32]] == asked
    assert [(p.change.kind, p.change.sham) for p in changed[32:]] == [
        ("text", True),
        ("logo", True),
    ]
    for picture in changed:
        assert picture.shot == picture.original.shot and picture.original.change is None
        assert picture.file != picture.original.file
        side = 40 * picture.change.size
        ends = 500 - sheets.AROUND, 500 + side + sheets.AROUND
        assert picture.where == (ends[0], ends[0], ends[1], ends[1])


def test_the_real_renderer_draws_a_sheet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    few = tuple(c for c in changes(PRODUCT) if c.variant == 1 and c.size == 4)
    monkeypatch.setattr(sheets, "changes", lambda product: few)
    monkeypatch.setattr(sheets, "shams", lambda product: ())
    made = Sheets(tmp_path, FlatEngine(), load=lambda product: load_scene(product, width=512))
    assert made.draw(PRODUCT)
    for picture in made.pictures(PRODUCT)[2:]:
        left, top, right, bottom = picture.where
        off = np.abs(picture.pixels().astype(int) - picture.original.pixels()).max(axis=2) > 40
        assert off.any()
        off[top:bottom, left:right] = False
        assert not off.any(), picture.told
    assert made.sheet([PRODUCT], "one").is_file()


def test_a_crop_shows_all_that_changed_and_some_of_what_is_around_it() -> None:
    changed = np.zeros((SIZE, SIZE), dtype=bool)
    changed[300:340, 1000:1020] = True
    left, top, right, bottom = crop_of(changed)
    assert (left, right) == (1000 - sheets.AROUND, SIZE)
    assert (top, bottom) == (300 - sheets.AROUND, 340 + sheets.AROUND)


def test_a_pair_shows_both_pictures_at_the_same_size() -> None:
    one = np.full((SIZE, SIZE, 3), 10, dtype=np.uint8)
    two = np.full((SIZE, SIZE, 3), 200, dtype=np.uint8)
    small_pair = np.asarray(pair(one, two, (100, 100, 150, 160), most=240))
    assert small_pair.shape == (60, 50 + sheets.GAP + 50, 3)
    large = np.asarray(pair(one, two, (0, 0, SIZE, SIZE // 2), most=240))
    assert large.shape == (120, 240 + sheets.GAP + 240, 3)
    assert (large[:, :240] == 10).all() and (large[:, -240:] == 200).all()


def test_the_sheet_has_a_row_for_each_product_and_kind(drawn: Sheets) -> None:
    with Image.open(drawn.sheet([PRODUCT], "one")) as picture:
        pixels = np.asarray(picture.convert("RGB"))
    # Something is shown in each of the four rows and each of the eight columns.
    for row in np.array_split(pixels[sheets.HEAD :], 4):
        assert all(np.ptp(column) > 100 for column in np.array_split(row, 8, axis=1))


def test_the_pages_show_every_change_once_at_its_full_size(drawn: Sheets) -> None:
    area = 0
    for file in drawn.pages(PRODUCT):
        assert file.is_relative_to(drawn.folder)
        with Image.open(file) as picture:
            pixels = np.asarray(picture.convert("L")).astype(int)
        assert max(pixels.shape) <= sheets.PAGE
        area += int((np.abs(pixels - 220) < 6).sum())
    sizes = [change.size for change in (*changes(PRODUCT), *shams(PRODUCT))]
    assert area == pytest.approx(sum((40 * size) ** 2 for size in sizes), rel=0.02)
