"""The known changes to the invented products, and what holds for the changes of every product."""

import math
from dataclasses import replace

import numpy as np
import pytest

from render import change as changes_module
from render import invented
from render.change import KnownChange, changes, front, picture_id, shams, truth
from render.colour import difference, to_lab
from render.invented import COLOUR_STEPS, front_width, label_size, main_share
from render.render import FlatEngine, RenderResult, Share, render
from render.scene import SIZE, Altered, Box, aim, camera_shots, load_scene, reference_shot
from render.wording import rewrite, spans
from stillyourproduct.labels import load_labels
from stillyourproduct.products import Product, load_products
from stillyourproduct.types import Change

LABELS = {label.id: label for label in load_labels()}
INVENTED = [product for product in load_products() if product.origin == "invented"]
WIDTH = 1024
"""The rules hold at any size. A small texture is drawn faster."""


class Drawn:
    """One invented product and its changes. Each is drawn once for all the tests."""

    def __init__(self, product: Product) -> None:
        self.product = product
        self.label = LABELS[product.id]
        self.scene = load_scene(product, width=WIDTH)
        self.found: dict[Change, Altered] = {}

    def make(self, change: Change) -> Altered:
        if change not in self.found:
            self.found[change] = KnownChange(self.product, change).apply(self.scene)
        return self.found[change]

    def get(self, kind: str, size: int, variant: int = 1) -> Altered:
        return self.make(picked(self.product, kind, size, variant))

    def differs(self, found: Altered) -> np.ndarray:
        return np.abs(self.scene.texture.astype(int) - found.texture).max(axis=2)


@pytest.fixture(scope="module", params=INVENTED, ids=lambda product: product.id)
def drawn(request: pytest.FixtureRequest) -> Drawn:
    return Drawn(request.param)


@pytest.fixture(scope="module")
def box() -> Drawn:
    return Drawn(next(product for product in INVENTED if product.shape == "box"))


def picked(product: Product, kind: str, size: int, variant: int = 1) -> Change:
    wanted = (kind, size, variant)
    return next(c for c in changes(product) if (c.kind, c.size, c.variant) == wanted)


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("label_id", LABELS)
def test_a_brand_name_by_itself_is_whole(label_id: str, rows: int) -> None:
    name = invented.wordmark(label_id, rows, 600, 300)
    assert name.shape[0] <= 300 and name.shape[1] <= 600
    assert name.max() > 0.9
    # Ink on the outermost pixels would be the start of a letter that is cut off.
    assert max(edge.max() for edge in (name[0], name[-1], name[:, 0], name[:, -1])) < 0.02


# Which changes there are


@pytest.mark.parametrize("product", load_products(), ids=lambda product: product.id)
def test_every_product_has_two_changes_of_every_kind_and_size(product: Product) -> None:
    found = [(c.kind, c.size, c.variant) for c in changes(product)]
    kinds = ("text", "logo", "colour", "shape")
    assert found == [(k, s, v) for k in kinds for s in (1, 2, 3, 4) for v in (1, 2)]
    assert not any(change.sham for change in changes(product))
    assert [(c.kind, c.sham) for c in shams(product)] == [("text", True), ("logo", True)]


@pytest.mark.parametrize("product", load_products(), ids=lambda product: product.id)
def test_a_text_change_always_alters_the_words_that_were_asked_for(product: Product) -> None:
    label = front(product)
    for change in changes(product):
        if change.kind != "text":
            continue
        new = [
            (word, i, sign.char)
            for word in rewrite(label, change, product.id)
            for i, sign in enumerate(word.signs, word.start)
            if sign
        ]
        old = [label.lines[word.line].signs[i] for word, i, _ in new]
        assert all(
            was and was.char.lower() != now.lower()
            for was, (_, _, now) in zip(old, new, strict=True)
        )
        places = {(word.line, i) for word, i, _ in new}
        asked = {(n, i) for n, a, b in spans(label, change.region) for i in range(a, b)}
        assert places <= asked
        printed = {
            (n, i) for n, i in asked if (sign := label.lines[n].signs[i]) and sign.char.isalnum()
        }
        words = {(word.line, word.start) for word, _, _ in new}
        if change.size == 1:
            assert len(places) == 1
        elif change.size == 2:
            assert len(words) == 1 and len(places) >= 0.75 * len(printed) and len(places) > 1
        else:
            assert len(places) >= 0.75 * len(printed)
        if change.size == 4:
            assert {n for n, _ in places} == set(range(len(label.lines)))


def test_the_two_ways_of_changing_a_word_differ() -> None:
    for product in load_products():
        for size in (1, 2, 3, 4):
            one, two = (
                [(w.line, w.start, w.text(front(product))) for w in found]
                for found in (
                    rewrite(front(product), picked(product, "text", size, v), product.id)
                    for v in (1, 2)
                )
            )
            assert one != two, (product.id, size)


# What is drawn


def test_the_map_shows_what_differs_and_the_boxes_hold_it(drawn: Drawn) -> None:
    covered = {}
    for change in changes(drawn.product):
        if change.kind == "shape":
            continue
        found = drawn.make(change)
        where = (change.kind, change.size, change.variant)
        assert found.mesh is drawn.scene.mesh
        assert np.array_equal(found.changed, drawn.differs(found) > 0), where
        # Letters have soft edges. Most of what is marked must be plain to see all the same.
        plain = 1 if change.kind == "colour" else 24
        assert (drawn.differs(found) >= plain).sum() > 0.5 * found.changed.sum() > 0, where
        assert (found.boxes is None) == (change.kind == "colour")
        for box in found.boxes or []:
            # A box is as tight as the letters allow.
            boxed = np.zeros(found.changed.shape, dtype=bool)
            box.cover(boxed)
            assert (boxed & found.changed).sum() > 0.05 * boxed.sum(), where
        covered[where] = found.changed.sum()
    for variant in (1, 2):
        letter, word, line, every = (covered["text", size, variant] for size in (1, 2, 3, 4))
        # A long word in large print can cover more than a line of small print.
        assert letter < 0.6 * min(word, line) and max(word, line) < every


def test_a_change_that_goes_astray_is_refused(box: Drawn, monkeypatch: pytest.MonkeyPatch) -> None:
    change = picked(box.product, "text", 2)
    made = invented.alter(box.product.id, change, box.scene)
    known = KnownChange(box.product, change)
    sham = KnownChange(box.product, change.model_copy(update={"sham": True}))

    def give(texture: np.ndarray, changed: np.ndarray) -> None:
        wrong = replace(made, texture=texture, changed=changed)
        monkeypatch.setattr(invented, "alter", lambda *_: wrong)

    stray = made.texture.copy()
    stray[0, 0, 1] ^= 1
    give(stray, made.changed)
    with pytest.raises(ValueError, match="outside"):
        known.apply(box.scene)
    give(box.scene.texture.copy(), made.changed)
    with pytest.raises(ValueError, match="as it was"):
        known.apply(box.scene)
    assert sham.apply(box.scene).changed is made.changed
    third = box.scene.texture.astype(int)
    third[made.changed] += np.where(third[made.changed] > 100, -3, 3)
    give(third.astype(np.uint8), made.changed)
    with pytest.raises(ValueError, match="sham"):
        sham.apply(box.scene)


def test_a_sham_puts_back_what_was_there(drawn: Drawn) -> None:
    for sham in shams(drawn.product):
        found = drawn.make(sham)
        assert found.texture is not drawn.scene.texture
        assert drawn.differs(found).max() <= 2
        assert found.mesh is drawn.scene.mesh
        # It is worked on just where the real change is.
        real = drawn.get(sham.kind, sham.size)
        both = (found.changed & real.changed).sum()
        assert both > 0.5 * min(found.changed.sum(), real.changed.sum()) > 0


def test_the_main_colour_moves_as_far_as_asked(drawn: Drawn) -> None:
    pure = main_share(drawn.product.id, WIDTH) == 1
    assert pure.sum() > 0.05 * pure.size
    before = to_lab(drawn.scene.texture[pure].mean(axis=0))
    for size, target in COLOUR_STEPS.items():
        one, two = (
            to_lab(drawn.get("colour", size, variant).texture[pure].mean(axis=0))
            for variant in (1, 2)
        )
        assert difference(before, one) == pytest.approx(target, abs=0.3)
        assert difference(before, two) == pytest.approx(target, abs=0.3)
        assert difference(one, two) >= target - 0.3


def test_a_stretch_is_as_large_as_asked(drawn: Drawn) -> None:
    low, high = (end(drawn.scene.mesh.vertices, axis=0) for end in (np.min, np.max))
    for size, percent in {1: 2, 2: 4, 3: 8, 4: 16}.items():
        for variant in (1, 2):
            found = drawn.get("shape", size, variant)
            tall = found.mesh.vertices[:, 2]
            assert 100 * (np.ptp(tall) / (high - low)[2] - 1) == pytest.approx(percent, abs=0.2)
            assert tall.min() == pytest.approx(low[2], abs=1e-9)
            assert np.array_equal(found.mesh.vertices[:, :2], drawn.scene.mesh.vertices[:, :2])
            assert found.texture is drawn.scene.texture
            assert found.changed.all() and found.boxes is None


def extent(found: Altered) -> tuple[float, float, float, float]:
    assert found.boxes is not None and len(found.boxes) == 1
    box = found.boxes[0]
    assert isinstance(box, Box)
    return box.left, box.top, box.right, box.bottom


def test_a_logo_moves_by_a_twentieth_of_the_width(drawn: Drawn) -> None:
    across, down = label_size(drawn.label)
    before = drawn.get("logo", 4).changed
    ways = set()
    for variant in (1, 2):
        # The old place and the new one, so the ink of the new one is what the old one lacks.
        both = drawn.get("logo", 1, variant)
        shifts = {}
        for axis, size in ((0, across), (1, down)):
            ends = [np.flatnonzero(area.any(axis=axis)) for area in (before, both.changed)]
            low, high = (
                end[1] - end[0] for end in zip(*[(e[0], e[-1]) for e in ends], strict=True)
            )
            shifts[axis] = (low + high) / before.shape[1 - axis] * size
        assert math.hypot(*shifts.values()) == pytest.approx(
            0.05 * front_width(drawn.label), abs=1.5 * across / WIDTH
        )
        ways.add(tuple(round(shift, 1) for shift in shifts.values()))
    assert len(ways) == 2


def test_other_changes_of_a_logo_stay_where_it_was(drawn: Drawn) -> None:
    left, top, right, bottom = extent(drawn.get("logo", 4))
    wide, tall = right - left, bottom - top
    for size, variant in ((2, 1), (2, 2), (3, 1), (3, 2)):
        a, b, c, d = extent(drawn.get("logo", size, variant))
        assert max(left - a, c - right) < 0.05 * wide, (size, variant)
        assert max(top - b, d - bottom) < 0.1 * tall, (size, variant)


def test_a_changed_word_keeps_its_place_and_width(drawn: Drawn) -> None:
    label = front(drawn.product)
    for variant in (1, 2):
        change = picked(drawn.product, "text", 2, variant)
        line, start, stop = spans(label, change.region)[0]
        left, _, right, _ = extent(drawn.make(change))
        across, _ = label_size(drawn.label)
        # A box reaches out of the letters by an outline and about two pixels on each side.
        spare = (right - left) * across - label.lines[line].width(start, stop)
        assert 0 <= spare <= 1 + 4 * across / WIDTH


def test_a_colour_sham_and_a_shape_sham_change_nothing(box: Drawn) -> None:
    for kind in ("colour", "shape"):
        found = box.make(picked(box.product, kind, 4).model_copy(update={"sham": True}))
        assert box.differs(found).max() <= 2
        assert np.array_equal(found.mesh.vertices, box.scene.mesh.vertices)


def test_the_same_values_give_the_same_change_and_another_seed_another(box: Drawn) -> None:
    change = picked(box.product, "text", 3)
    again = KnownChange(box.product, change).apply(box.scene)
    other = box.make(change.model_copy(update={"seed": change.seed + 1}))
    assert np.array_equal(box.make(change).texture, again.texture)
    assert not np.array_equal(again.texture, other.texture)


# In a picture


def test_what_differs_in_a_picture_is_what_the_map_says(box: Drawn) -> None:
    engine, shot = FlatEngine(), reference_shot(box.product)
    camera = aim(box.scene.mesh, shot)
    plain = engine.draw(box.scene, camera, shot).astype(int)
    for kind in ("text", "logo"):
        change = KnownChange(box.product, picked(box.product, kind, 3))
        found = render(box.product, shot, change, engine=engine, scene=box.scene)
        after = engine.draw(box.scene.with_change(change.apply(box.scene)), camera, shot)
        off = np.abs(after - plain).max(axis=2)
        near = found.changed.copy()
        for _ in range(2):
            near[1:-1, 1:-1] |= near[2:, 1:-1] | near[:-2, 1:-1] | near[1:-1, 2:] | near[1:-1, :-2]
        assert off[~near].max() == 0
        assert (off[found.changed] > 20).mean() > 0.3


def test_a_picture_reports_the_height_of_the_words_that_changed(box: Drawn) -> None:
    label, shot, heights = front(box.product), reference_shot(box.product), []
    for line in range(len(label.lines)):
        change = picked(box.product, "text", 3).model_copy(update={"region": str(line)})
        known = KnownChange(box.product, change)
        found = render(box.product, shot, known, engine=FlatEngine(), scene=box.scene)
        heights.append(found.letter_height)
    wanted = [line.cap / label.tall * shot.scale * SIZE for line in label.lines]
    assert heights == pytest.approx(wanted, rel=0.03)


# Names and answers


def test_a_picture_is_known_by_everything_that_decides_it(monkeypatch: pytest.MonkeyPatch) -> None:
    product, other = INVENTED[0], INVENTED[1]
    change, shot = changes(product)[0], camera_shots(product, 2)[0]
    name = picture_id(product, change, shot)
    assert len(name) == 64 and name == picture_id(product, change.model_copy(), shot.model_copy())
    others = {
        picture_id(product, None, shot),
        picture_id(product, changes(product)[1], shot),
        picture_id(product, change.model_copy(update={"seed": 1}), shot),
        picture_id(product, change.model_copy(update={"sham": True}), shot),
        picture_id(product, change, camera_shots(product, 2)[1]),
        picture_id(product, change, shot.model_copy(update={"jpeg_quality": 71})),
        picture_id(other, change, shot.model_copy(update={"product_id": other.id})),
    }
    monkeypatch.setattr(changes_module, "RENDERER", "another")
    others.add(picture_id(product, change, shot))
    assert len(others) == 8 and name not in others


def result(**values: object) -> RenderResult:
    empty = np.zeros((2, 2), dtype=bool)
    base = RenderResult(
        picture=b"",
        mask=empty,
        changed=empty,
        share=Share(whole=0.3, of_reference=0.9),
        changed_area=0.02,
        box_area=0.03,
        letter_height=25.0,
        seconds=0,
        peak_memory=0,
        engine="flat",
    )
    return replace(base, **values)


def test_a_change_is_clear_only_if_it_is_large_and_well_in_view() -> None:
    product = INVENTED[0]

    def clear(kind: str, size: int, **values: object) -> bool:
        return truth("pair", picked(product, kind, size), result(**values)).clear

    assert [clear("text", size) for size in (1, 2, 3, 4)] == [False, True, True, True]
    assert [clear("logo", size) for size in (1, 2, 3, 4)] == [False, False, True, True]
    for kind in ("colour", "shape"):
        found = [clear(kind, size, box_area=None) for size in (1, 2, 3, 4)]
        assert found == [False, False, True, True]
    assert not clear("text", 3, letter_height=19.9)
    assert clear("logo", 3, letter_height=19.9)
    assert not clear("text", 3, share=Share(whole=0.9, of_reference=0.79))
    assert not clear("logo", 4, box_area=0.009)
    assert not clear("colour", 4, box_area=None, changed_area=0.009)


def test_a_truth_holds_what_was_measured_and_nothing_is_clear_without_a_change() -> None:
    product = INVENTED[0]
    found = truth("pair", picked(product, "text", 2), result())
    assert (found.share_of_reference, found.share_of_whole) == (0.9, 0.3)
    assert (found.changed_area, found.box_area, found.letter_height) == (0.02, 0.03, 25.0)
    assert not truth("pair", shams(product)[0], result()).clear
    same = truth("pair", None, result(share=None, changed_area=0.0, box_area=None))
    assert same.change is None and not same.clear and same.share_of_reference is None
