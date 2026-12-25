"""Changes made on a scanned texture, tried on a scan that isn't one.

No scan may be in this repository. So the front of an invented label is drawn at an angle, with the
uneven light and the noise of a scan. Its letters are marked where they are known to be, and what
a change should look like is known as well: it can be made in the drawing itself.
"""

import itertools
import math
import resource
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np
import pytest
from PIL import Image, ImageFilter

from render import invented, scanned
from render.change import KnownChange, changes, front, shams
from render.colour import difference, to_lab
from render.grain import mean, most
from render.invented import COLOUR_STEPS
from render.marks import Glyph, MarkedColour, MarkedLine, MarkedLogo, MarkedPattern, Marks, Under
from render.render import FlatEngine, _box_mask, render
from render.scene import Altered, Material, Mesh, Outline, Scene, reference_shot
from render.wording import NewWord, rewrite
from stillyourproduct.labels import draw_label, load_labels
from stillyourproduct.products import load_products
from stillyourproduct.types import Change

LABEL = next(label for label in load_labels() if label.id == "glimskog")
DENSE = 12.0
"""Pixels per millimetre."""
TURN = 97.0
SIZE = 1600
PRODUCT = next(product for product in load_products("dev") if product.origin == "scanned")
MOST_MEMORY = 1.5
"""What these tests may hold at most, all together, in GB."""


def most_memory() -> float:
    """The most memory that this process has held so far, in GB."""
    most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return most / (1e9 if sys.platform == "darwin" else 1e6)


@pytest.fixture(autouse=True)
def little_memory() -> Iterator[None]:
    """Fail at the test that needs too much. What other files needed before doesn't count."""
    before = most_memory()
    yield
    assert most_memory() <= max(before, MOST_MEMORY), f"{most_memory():.2f} GB held"


def place(x: float, y: float) -> tuple[float, float]:
    """Where a millimetre of the label comes to lie on the texture."""
    left, top, right, bottom = invented.front_area(LABEL)
    u, v = (x - (left + right) / 2) * DENSE, (y - (top + bottom) / 2) * DENSE
    a = math.radians(TURN)
    return (
        SIZE / 2 + u * math.cos(a) - v * math.sin(a),
        SIZE / 2 + u * math.sin(a) + v * math.cos(a),
    )


def photograph(root: ElementTree.Element) -> np.ndarray:
    """The label as a scan would show it."""
    across, _ = invented.label_size(LABEL)
    svg = ElementTree.tostring(root, encoding="unicode")
    flat = draw_label(LABEL, round(across * 24), svg=svg).convert("RGB")
    left, top, right, bottom = invented.front_area(LABEL)
    a, k = math.radians(TURN), 24 / DENSE
    cos, sin = math.cos(a) * k, math.sin(a) * k
    x, y = (left + right) * 12, (top + bottom) * 12
    middle = SIZE / 2
    matrix = (cos, sin, x - (cos + sin) * middle, -sin, cos, y - (cos - sin) * middle)
    turned = flat.transform((SIZE, SIZE), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    small = np.asarray(turned).astype(float)
    light = 1 + 0.04 * (np.arange(SIZE) / SIZE - 0.5)
    noise = np.random.default_rng(1).normal(0, 1.2, small.shape)
    return np.clip(np.rint(small * light[:, None, None] + noise), 0, 255).astype(np.uint8)


def marks() -> Marks:
    texts = list(invented._tree(LABEL).iter(invented.TEXT))
    here = invented.front(LABEL.id)
    lines = []
    for printed, line in zip(invented._printed(LABEL.id), here.lines, strict=True):
        base = float(texts[printed.place].attrib["y"])
        ink = [area for char, area in zip(printed.text, printed.ink, strict=True) if char != " "]
        high = max(base - area[1] for area in ink) + 0.15 * line.cap
        low = max(area[3] - base for area in ink) + 0.15 * line.cap
        edges = [ink[0][0] - 0.2 * line.cap]
        edges += [(a[2] + b[0]) / 2 for a, b in itertools.pairwise(ink)]
        edges += [ink[-1][2] + 0.2 * line.cap]
        lines.append(
            MarkedLine(
                text=printed.text,
                print=str(texts[printed.place].get("font-size")),
                cap=line.cap * DENSE,
                contrast=60,
                letters=tuple(
                    Glyph(
                        *(char, *place(area[0], base), TURN, (area[2] - area[0]) * DENSE),
                        *((base - area[1]) * DENSE, (area[3] - base) * DENSE),
                    )
                    for char, area in zip(printed.text.replace(" ", ""), ink, strict=True)
                ),
                cuts=tuple(
                    (place(x, base - high), place(x, base), place(x, base + low)) for x in edges
                ),
            )
        )
    left, top, right, bottom = invented._mark(LABEL.id).whole
    logo = [(left, top), (right, top), (right, bottom), (left, bottom)]
    ends = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    a, b, c, d = invented.front_area(LABEL)
    room = [(a + 1.5, b + 1.5), (c - 1.5, b + 1.5), (c - 1.5, d - 1.5), (a + 1.5, d - 1.5)]
    main = LABEL.main_colour
    return Marks(
        wide=(c - a) * DENSE,
        tall=(d - b) * DENSE,
        lines=tuple(lines),
        logo=MarkedLogo(
            outline=tuple(
                place(x + 1.2 * e, y + 1.2 * f) for (x, y), (e, f) in zip(logo, ends, strict=True)
            ),
            room=tuple(place(*corner) for corner in room),
            turn=TURN,
            contrast=60,
        ),
        base=MarkedColour(
            colour=(int(main[1:3], 16), int(main[3:5], 16), int(main[5:7], 16)), near=8, far=20
        ),
    )


def flat_pack() -> Mesh:
    """The front as a board that stands upright."""
    left, top, right, bottom = invented.front_area(LABEL)
    x, z = (right - left) / 2000, (bottom - top) / 1000
    uv = np.array([place(*spot) for spot in ((left, top), (right, top), (right, bottom))])
    corner = np.array(place(left, bottom))
    return Mesh(
        vertices=np.array([[-x, 0, z], [x, 0, z], [x, 0, 0], [-x, 0, 0]]),
        faces=np.array([[0, 3, 2], [0, 2, 1]]),
        uv=np.stack([[uv[0], corner, uv[2]], [uv[0], uv[2], uv[1]]]) / SIZE,
        material=np.zeros(2, dtype=int),
        materials=(Material("paper"),),
    )


@dataclass
class Scan:
    scene: Scene
    marks: Marks

    def make(self, change: Change) -> Altered:
        return KnownChange(PRODUCT, change).apply(self.scene)

    def get(self, kind: str, size: int, variant: int = 1) -> tuple[Change, Altered]:
        wanted = (kind, size, variant)
        change = next(c for c in changes(PRODUCT) if (c.kind, c.size, c.variant) == wanted)
        return change, self.make(change)

    def off(self, found: Altered) -> np.ndarray:
        return np.abs(found.texture.astype(int) - self.scene.texture).max(axis=2)

    def truth(self, edit: Callable[[ElementTree.Element], None]) -> np.ndarray:
        """The same scan, had the label been printed with the change."""
        root = invented._tree(LABEL)
        edit(root)
        return photograph(root).astype(int)


@pytest.fixture(scope="module")
def pretend() -> tuple[Scene, Marks]:
    return Scene(flat_pack(), photograph(invented._tree(LABEL))), marks()


@pytest.fixture
def scan(pretend: tuple[Scene, Marks], monkeypatch: pytest.MonkeyPatch) -> Scan:
    monkeypatch.setattr(scanned, "load_marks", lambda _: pretend[1])
    for made in (scanned.front, changes):
        made.cache_clear()
        monkeypatch.setattr(made, "cache_clear", made.cache_clear)
    yield Scan(*pretend)
    scanned.front.cache_clear()
    changes.cache_clear()


def patch(
    texture: np.ndarray, x: float, y: float, turn: float, wide: float, cap: float
) -> np.ndarray:
    """An upright cut-out: from the left end of a letter on the base line."""
    a = math.radians(turn)
    s, t = np.meshgrid(np.arange(-2, wide + 2), np.arange(-3, cap + 3))
    columns = np.rint(x + s * math.cos(a) + t * math.sin(a) - 0.5).astype(int)
    rows = np.rint(y + s * math.sin(a) - t * math.cos(a) - 0.5).astype(int)
    return texture[rows, columns].astype(float)


def test_a_sham_leaves_the_texture_as_it_was(scan: Scan) -> None:
    for sham in shams(PRODUCT):
        found = scan.make(sham)
        assert scan.off(found).max() <= 1
        assert found.changed.sum() > 10_000


def test_a_new_letter_is_a_copy_of_one_on_the_label(scan: Scan) -> None:
    for variant in (1, 2):
        change, found = scan.get("text", 1, variant)
        (word,) = rewrite(front(PRODUCT), change, PRODUCT.id)
        sign = word.signs[0]
        assert sign is not None and sign.source is not None
        line, spot = sign.source
        source = scan.marks.lines[line]
        old = scan.marks.lines[word.line]
        new = source.letters[len(source.text[:spot].replace(" ", ""))]
        was = old.letters[len(old.text[: word.start].replace(" ", ""))]
        assert new.char == sign.char and new.char != was.char
        a = math.radians(TURN)
        # The new letter stands in the middle of the old one's place.
        aside = (was.width - new.width) / 2
        x, y = was.x + aside * math.cos(a), was.y + aside * math.sin(a)
        wanted = patch(scan.scene.texture, new.x, new.y, TURN, new.width, old.cap)
        got = patch(found.texture, x, y, TURN, new.width, old.cap)
        before = patch(scan.scene.texture, x, y, TURN, new.width, old.cap)
        assert np.abs(got - wanted).mean() < 8 < 20 < np.abs(before - wanted).mean()


def test_a_new_word_fills_the_place_of_the_old_one(scan: Scan) -> None:
    for size in (2, 3, 4):
        for variant in (1, 2):
            change, found = scan.get("text", size, variant)
            a = math.radians(TURN)
            for word in rewrite(front(PRODUCT), change, PRODUCT.id):
                line = scan.marks.lines[word.line]
                spots = [i for i, char in enumerate(line.text) if char != " "]
                start, stop = (line.letters[spots.index(i)] for i in (word.start, word.stop - 1))
                wide = math.hypot(stop.x - start.x, stop.y - start.y) + stop.width
                strip = patch(found.texture, start.x, start.y, TURN, wide, 0.9 * line.cap)
                back = found.texture[
                    int(start.y - 0.1 * line.cap * math.sin(a)),
                    int(start.x - 0.1 * line.cap * math.cos(a)),
                ].astype(float)
                ink = np.flatnonzero((np.abs(strip - back).max(axis=2) > 60).any(axis=0))
                assert ink[0] <= 6 and ink[-1] >= strip.shape[1] - 7


def test_new_letters_stay_out_of_print_that_is_close(
    scan: Scan, monkeypatch: pytest.MonkeyPatch
) -> None:
    deep = [max(glyph.low for glyph in line.letters) / line.cap for line in scan.marks.lines]
    i = int(np.argmax(deep))
    line = scan.marks.lines[i]
    pool, least = scanned.front(PRODUCT.id).lines[i].pool, 0.05 * line.cap
    assert max(sign.low for sign in pool) > 0.1 * line.cap
    lines = list(scan.marks.lines)
    lines[i] = line.model_copy(update={"room": (2 * line.cap, least)})
    known = scan.marks.model_copy(update={"lines": tuple(lines)})
    monkeypatch.setattr(scanned, "load_marks", lambda _: known)
    scanned.front.cache_clear()
    left = scanned.front(PRODUCT.id).lines[i].pool
    assert left == tuple(sign for sign in pool if sign.low <= least)
    assert 0 < len(left) < len(pool)


def test_an_odd_or_a_worn_letter_is_not_copied(scan: Scan, monkeypatch: pytest.MonkeyPatch) -> None:
    line = scan.marks.lines[0]
    assert line.text.isupper()
    large = tuple(
        glyph._replace(high=1.1 * line.cap) if i == 0 else glyph
        for i, glyph in enumerate(line.letters)
    )
    before = scanned.front(PRODUCT.id).lines[0].pool
    for update in ({"letters": large}, {"worn": (0,)}):
        lines = (line.model_copy(update=update), *scan.marks.lines[1:])
        known = scan.marks.model_copy(update={"lines": lines})
        monkeypatch.setattr(scanned, "load_marks", lambda _, known=known: known)
        scanned.front.cache_clear()
        after = scanned.front(PRODUCT.id).lines[0].pool
        assert [sign.source for sign in after] == [sign.source for sign in before][1:]


def test_what_was_removed_leaves_plain_background(scan: Scan) -> None:
    _, found = scan.get("logo", 4)

    def remove(root: ElementTree.Element) -> None:
        invented._group(root, "mark").set("visibility", "hidden")

    off = np.abs(found.texture - scan.truth(remove))[found.changed]
    assert off.mean() < 2 and np.percentile(off, 99.9) < 8


def test_a_shifted_logo_is_where_it_should_be(scan: Scan) -> None:
    hidden = scan.get("logo", 4)[1].texture.astype(int)
    before = np.abs(scan.scene.texture - hidden).max(axis=2) > 40
    middle = np.argwhere(before).mean(axis=0)
    ways = []
    for variant in (1, 2):
        _, found = scan.get("logo", 1, variant)
        after = np.abs(found.texture - hidden).max(axis=2) > 40
        assert after.sum() == pytest.approx(before.sum(), rel=0.02)
        down, right = np.argwhere(after).mean(axis=0) - middle
        assert math.hypot(down, right) == pytest.approx(0.05 * scan.marks.wide, abs=0.8)
        ways.append(math.degrees(math.atan2(down, right)))
    assert abs((ways[1] - ways[0] + 180) % 360 - 180) > 29


def test_a_mirrored_and_a_squeezed_logo_match_the_drawing(scan: Scan) -> None:
    left, _, right, _ = invented._mark(LABEL.id).whole
    middle = (left + right) / 2
    for variant, moved in (
        (1, f"translate({2 * middle} 0) scale(-1 1)"),
        (2, f"translate({middle * 0.22} 0) scale(0.78 1)"),
    ):
        _, found = scan.get("logo", 2, variant)

        def move(root: ElementTree.Element, by: str = moved) -> None:
            invented._group(root, "mark").set("transform", by)

        truth = scan.truth(move)
        off = np.abs(found.texture - truth).max(axis=2)
        change = np.abs(scan.scene.texture - truth).max(axis=2)
        # Half a pixel along the edges of the print is all that may be left.
        assert off[change > 40].mean() < 0.12 * change[change > 40].mean()


def test_a_replaced_logo_is_another_one_in_the_same_ink(scan: Scan) -> None:
    hidden = scan.get("logo", 4)[1].texture.astype(int)
    old = np.abs(scan.scene.texture - hidden).max(axis=2) > 40
    shapes = []
    for variant in (1, 2):
        _, found = scan.get("logo", 3, variant)
        new = np.abs(found.texture - hidden).max(axis=2) > 40
        place = np.zeros_like(new)
        Outline(tuple((x / SIZE, y / SIZE) for x, y in scan.marks.logo.outline)).cover(place)
        assert not (new & ~place).any()
        assert (new & old).sum() < 0.6 * min(new.sum(), old.sum())
        assert new.sum() > 0.1 * old.sum()
        white = found.texture[new & ~old].astype(float)
        assert np.median(white, axis=0) == pytest.approx([255, 255, 255], abs=8)
        shapes.append(new)
    assert (shapes[0] ^ shapes[1]).sum() > 0.3 * shapes[0].sum()


def test_the_main_colour_moves_as_far_as_asked_without_a_fringe(scan: Scan) -> None:
    base = scan.marks.base
    for size, target in COLOUR_STEPS.items():
        for variant in (1, 2):
            change, found = scan.get("colour", size, variant)
            distance = np.linalg.norm(
                (to_lab(scan.scene.texture) - to_lab(base.colour)) * [0.5, 1, 1], axis=2
            )
            core = distance < base.near
            before, after = (
                to_lab(texture[core].mean(axis=0))
                for texture in (scan.scene.texture, found.texture)
            )
            assert difference(before, after) == pytest.approx(target, abs=0.3)
            new = scanned.main_colours(PRODUCT.id, change)[1]

            def recolour(root: ElementTree.Element, colour: tuple[int, int, int] = new) -> None:
                invented._main(root).set("fill", invented._hex(colour))

            off = np.abs(found.texture - scan.truth(recolour)).max(axis=2)
            assert off.mean() < 1.5
            # An edge that is mixed wrongly would show as a fringe around the print.
            assert np.percentile(off, 99.5) < 0.35 * np.abs(np.subtract(new, base.colour)).max() + 6


def test_a_soft_edge_of_print_takes_its_share_of_a_new_colour(scan: Scan) -> None:
    def soft(texture: np.ndarray) -> np.ndarray:
        sharp = Image.fromarray(np.clip(np.rint(texture), 0, 255).astype(np.uint8))
        return np.asarray(sharp.filter(ImageFilter.GaussianBlur(2.5)))

    change = next(c for c in changes(PRODUCT) if (c.kind, c.size, c.variant) == ("colour", 4, 1))
    new = scanned.main_colours(PRODUCT.id, change)[1]

    def recolour(root: ElementTree.Element) -> None:
        invented._main(root).set("fill", invented._hex(new))

    scene = Scene(scan.scene.mesh, soft(scan.scene.texture))
    found = KnownChange(PRODUCT, change).apply(scene).texture.astype(int)
    off = np.abs(found - soft(scan.truth(recolour))).max(axis=2)
    step = np.abs(np.subtract(new, scan.marks.base.colour)).max()
    # A rim in the old colour would be left around all letters.
    assert step > 60 and (off > step / 4 + 3).mean() < 0.005


def test_words_at_an_angle_are_measured_in_a_picture(scan: Scan) -> None:
    shot = reference_shot(PRODUCT)
    for size in (1, 2, 3, 4):
        change, found = scan.get("text", size)
        seen = render(
            PRODUCT, shot, KnownChange(PRODUCT, change), engine=FlatEngine(), scene=scan.scene
        )
        lines = {word.line for word in rewrite(front(PRODUCT), change, PRODUCT.id)}
        cap = max(scan.marks.lines[i].cap for i in lines)
        assert seen.letter_height == pytest.approx(cap / scan.marks.tall * 0.7 * 1024, rel=0.03)
        assert seen.share is not None and seen.share.of_reference == 1
        assert seen.box_area is not None and seen.box_area > seen.changed_area > 0
        assert found.boxes is not None


def test_the_box_holds_print_that_reaches_further_than_its_marks(
    scan: Scan, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The faint edge of a letter, or a thin shadow, can go on for some pixels."""

    def shorter(line: MarkedLine) -> MarkedLine:
        letters = [glyph._replace(high=glyph.high - 5, low=glyph.low - 5) for glyph in line.letters]
        return line.model_copy(update={"letters": tuple(letters)})

    short = scan.marks.model_copy(update={"lines": tuple(map(shorter, scan.marks.lines))})
    monkeypatch.setattr(scanned, "load_marks", lambda _: short)
    for size in (1, 4):
        change, _ = scan.get("text", size)
        found = scan.make(change)
        box = _box_mask(found)
        assert box is not None and box.sum() < 3 * found.changed.sum()


def test_a_picture_is_known_by_the_marks_too(scan: Scan, monkeypatch: pytest.MonkeyPatch) -> None:
    before = scanned.fingerprint(PRODUCT.id)
    assert before == scanned.fingerprint(PRODUCT.id)
    wider = scan.marks.model_copy(update={"wide": scan.marks.wide + 1})
    monkeypatch.setattr(scanned, "load_marks", lambda _: wider)
    assert before != scanned.fingerprint(PRODUCT.id)


def test_a_stripe_goes_on_where_a_logo_was() -> None:
    texture = np.full((300, 400, 3), (200, 160, 40), dtype=np.uint8)
    texture[170:] = (40, 60, 160)
    texture[90:210, 100:300] = (220, 40, 40)
    outline = [(85, 75), (315, 75), (315, 225), (85, 225)]
    stripe = [(0, 170), (400, 170), (400, 300), (0, 300)]
    lifted = scanned._lift(texture, [outline], 30, 10, [stripe])
    there = np.s_[lifted.top : lifted.top + len(lifted.plate), lifted.left :][:1]
    assert lifted.ink.sum() == 120 * 200
    plain = texture.copy()
    plain[90:170, 100:300], plain[170:210, 100:300] = (200, 160, 40), (40, 60, 160)
    wide = lifted.plate.shape[1]
    # It gets an edge that is about as soft as those of a scan.
    beside = np.abs(np.arange(300)[there[0]] + 0.5 - 170) > 3

    def off(plate: np.ndarray) -> np.ndarray:
        return np.abs(plate - plain[there][:, lifted.left : lifted.left + wide]).max(axis=(1, 2))

    assert off(lifted.plate)[beside].max() < 1
    assert off(lifted.plate).max() < 0.4 * 160
    # Without knowing about the stripe, both colours run into each other.
    lifted = scanned._lift(texture, [outline], 30, 10)
    assert off(lifted.plate)[beside].max() > 30


def ellipse(x: float, y: float, wide: float, tall: float) -> list[tuple[float, float]]:
    turns = np.arange(48) * math.pi / 24
    return [(x + wide * math.cos(turn), y + tall * math.sin(turn)) for turn in turns]


def test_a_badge_goes_and_comes_as_a_whole() -> None:
    # The middle of the badge is almost the colour of the label. There is a leaf to its right.
    rows, columns = np.mgrid[0:300, 0:420] + 0.5
    plain = np.full((300, 420, 3), (196, 208, 226), dtype=np.uint8)
    plain[:, 320:] = (90, 160, 40)

    def stamped(x: int) -> np.ndarray:
        page, away = plain.copy(), np.hypot((columns - x) / 110, (rows - 150) / 60)
        page[away < 1], page[away < 0.9] = (70, 180, 60), (206, 214, 228)
        page[140:160, x - 50 : x + 50] = (30, 30, 60)
        return page

    texture, wanted = stamped(180), stamped(240)
    around, inside = ellipse(180, 150, 125, 75), ellipse(180, 150, 105, 57)
    left = []
    for solid in ([inside], []):
        lifted = scanned._lift(texture, [around], 30, 80, solid=solid)
        canvas = scanned._Canvas(lifted, [0])
        canvas.add(lifted, lifted.cells >= 0, lambda x, y: (x - 60, y))
        page, *_ = scanned._printed(texture, [canvas])
        off = np.abs(page.astype(int) - wanted).max(axis=2)
        left.append(int((off > 3).sum()))
    # A few pixels at its rim are mixed colours. Otherwise the leaf and the old middle would show.
    assert left[0] < 150 < 5000 < left[1]


def brushed(height: int, width: int, long: int) -> np.ndarray:
    """Metal with fine streaks that run across, or grain without a direction."""
    noise = np.random.default_rng(3).normal(0, 1, (height, width + long - 1))
    sums = np.cumsum(np.pad(noise, ((0, 0), (1, 0))), axis=1)
    streaks = (sums[:, long:] - sums[:, :-long]) / math.sqrt(long)
    page = np.array([90, 140, 200]) + 8 * streaks[..., None] * [1, 0.9, 0.6]
    return np.clip(np.rint(page + np.linspace(-15, 15, width)[None, :, None]), 0, 255)


@pytest.mark.parametrize("long", [1, 60])
def test_the_background_keeps_its_grain_where_print_was(long: int) -> None:
    ground = brushed(420, 700, long).astype(np.uint8)
    rows, columns = np.mgrid[0:420, 0:700] + 0.5
    away = np.hypot(columns - 240, rows - 210)
    texture = ground.copy()
    texture[away < 100] = (210, 30, 40)
    texture[40:380, 520:560] = (240, 240, 240)  # Other print, which mustn't show up again.
    lifted = scanned._lift(texture, [ellipse(240, 210, 118, 118)], 60, 30)
    page, changed, _ = scanned._printed(texture, [scanned._Canvas(lifted, [0])])
    assert not changed[away > 112].any()
    here, there = away < 90, (columns > 380) & (columns < 500)
    fine = page.astype(float) - np.linspace(-15, 15, 700)[None, :, None]
    for area in (fine, fine[1:] - fine[:-1], fine[:, 1:] - fine[:, :-1]):
        height, width = area.shape[:2]
        found, wanted = area[here[:height, :width]], area[there[:height, :width]]
        assert found.std(axis=0) == pytest.approx(wanted.std(axis=0), rel=0.25)
        # Neither a seam between two pieces nor a trace of the other print.
        far, usual = np.abs(found - wanted.mean(axis=0)), np.abs(wanted - wanted.mean(axis=0))
        assert np.percentile(far, 99.9) < 1.3 * np.percentile(usual, 99.9)
        assert far.max() < 1.8 * usual.max()


def test_print_that_goes_back_brings_its_surroundings_along() -> None:
    texture = brushed(200, 300, 1).astype(np.uint8)
    texture[60:140, 100:200] = (210, 30, 40)
    lifted = scanned._lift(texture, [ellipse(150, 100, 90, 70)], 60, 24)
    # Some of the ground beside the print looks just as it was filled in.
    same = (lifted.cover > 0) & ~lifted.ink
    same[::2] = same[:, ::3] = False
    even = np.rint(lifted.plate[same])
    for values, level in ((lifted.picture, even), (lifted.plate, even), (lifted.layer, 0)):
        values[same] = level
    lifted.share[same] = 0
    height, width = same.shape
    window = np.s_[lifted.top : lifted.top + height, lifted.left : lifted.left + width]
    texture[window][same] = even
    canvas = scanned._Canvas(lifted, [0])
    canvas.add(lifted, lifted.cells == 0, lambda x, y: (x, y))
    found, changed, _ = scanned._printed(texture, [canvas])
    assert changed[window][same].all() and same.sum() > 100
    assert np.abs(found.astype(int) - texture).max() <= 1


def test_a_pattern_goes_on_where_a_logo_hid_it(
    pretend: tuple[Scene, Marks], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three rings of dots, the same again every 12 degrees, on a label that gets darker downwards.
    rows, columns = np.mgrid[0:500, 0:700] + 0.5
    ground = (210 - 0.1 * rows)[..., None] * [0.8, 0.9, 1]
    ink = np.zeros(rows.shape)
    for ring, size in ((150, 7), (175, 5), (198, 3)):
        for turn in np.radians(np.arange(0, 360, 12) + ring):
            x, y = 350 + ring * math.cos(turn), 120 + ring * math.sin(turn)
            ink = np.maximum(ink, np.clip(size + 0.5 - np.hypot(columns - x, rows - y), 0, 1))
    wanted = ground + (np.array([220, 70, 40]) - ground) * ink[..., None]
    badge = [(310, 220), (390, 220), (420, 450), (280, 450)]
    hidden = [(306, 216), (394, 216), (408, 330), (292, 330)]
    texture = np.rint(wanted).astype(np.uint8)
    texture[scanned._inside(badge, 0, 0, texture.shape[:2])] = (30, 30, 30)
    logo = MarkedLogo(
        outline=[(303, 213), (397, 213), (430, 460), (270, 460)],
        room=[(5, 5), (695, 5), (695, 495), (5, 495)],
        patterns=[MarkedPattern(outline=hidden, middle=(350, 120), turn=-48)],
        contrast=30,
    )
    marked = pretend[1].model_copy(update={"logo": logo, "wide": 700, "tall": 500})
    monkeypatch.setattr(scanned, "load_marks", lambda _: marked)
    scene = Scene(flat_pack(), texture)
    for change in changes(PRODUCT):
        if (change.kind, change.size) == ("logo", 4):
            found = scanned._relogoed(PRODUCT.id, change, scene)
            off = np.abs(found.texture - wanted).max(axis=2)
            # Without the dots a tenth of it would be off by more than 60.
            assert (off[found.changed] > 60).mean() < 0.002
    sham = next(change for change in shams(PRODUCT) if change.kind == "logo")
    same = scanned._relogoed(PRODUCT.id, sham, scene).texture.astype(int)
    assert np.abs(same - texture).max() <= 1


def test_marks_have_to_show_the_background() -> None:
    texture = np.full((200, 300, 3), 220, dtype=np.uint8)
    texture[60:140, 60:240] = 30
    for around, enough in ((6, False), (16, True)):
        low, high = 60 - around, 140 + around
        outline = [(low, low), (240 + around, low), (240 + around, high), (low, high)]
        if enough:
            assert np.abs(scanned._lift(texture, [outline], 30, 20).plate - 220).max() < 1
        else:
            with pytest.raises(ValueError, match="background"):
                scanned._lift(texture, [outline], 30, 20)


def test_a_new_name_stays_clear_of_other_print(
    pretend: tuple[Scene, Marks], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The old logo has a high letter at its left end. Other print is in the corner above the rest.
    texture = np.full((400, 700, 3), (230, 225, 210), dtype=np.uint8)
    texture[60:300, 80:140] = texture[180:300, 170:620] = (180, 30, 30)
    texture[80:150, 300:600] = (20, 60, 120)
    corners = [(60, 40), (160, 40), (160, 165), (640, 165), (640, 320), (60, 320)]
    room = [(5, 5), (695, 5), (695, 395), (5, 395)]
    logo = MarkedLogo(outline=corners, room=room, contrast=40)
    marked = pretend[1].model_copy(update={"logo": logo, "wide": 700, "tall": 400})
    monkeypatch.setattr(scanned, "load_marks", lambda _: marked)
    names = [c for c in changes(PRODUCT) if (c.kind, c.size) == ("logo", 3)]
    for change in names:
        found = scanned._relogoed(PRODUCT.id, change, Scene(flat_pack(), texture))
        ink = np.abs(found.texture.astype(int) - (180, 30, 30)).max(axis=2) < 60
        assert ink.sum() > 6000
        assert not ink[74:156, 294:606].any()
        assert (found.texture[80:150, 300:600] == (20, 60, 120)).all()


@pytest.mark.parametrize("aside", [0, 1.5])
def test_the_edge_of_a_stripe_is_no_print(aside: float) -> None:
    # A slanting stripe with soft edges, marked a little beside its place. One stem stands on its
    # edge and one far from it.
    def edge(y: float) -> float:
        return 90 + 0.2 * y

    rows, columns = np.mgrid[0:160, 0:240] + 0.5
    inside = Image.fromarray((255.0 * (columns > edge(rows))).astype(np.uint8))
    share = np.asarray(inside.filter(ImageFilter.GaussianBlur(1.2)))[..., None] / 255
    plain = np.rint(np.array([210, 160, 30]) * (1 - share) + np.array([50, 130, 60]) * share)
    texture = plain.astype(np.uint8)
    texture[50:110, 40:52] = texture[50:110, 100:114] = 235
    stripe = [(edge(0) + aside, 0), (240, 0), (240, 160), (edge(160) + aside, 160)]
    cells = [[(x, 25), (x + 45, 25), (x + 45, 135), (x, 135)] for x in (24, 84)]
    lifted = scanned._lift(texture, cells, 25, 12, [stripe])
    ink = np.zeros(texture.shape[:2], dtype=bool)
    height, width = lifted.ink.shape
    ink[lifted.top : lifted.top + height, lifted.left : lifted.left + width] = lifted.ink
    assert ink.sum() == 60 * (12 + 14)
    page, changed, _ = scanned._printed(texture, [scanned._Canvas(lifted, [0, 1])])
    assert not changed[25:44, 80:130].any() and not changed[116:135, 80:130].any()
    # The stripe goes on behind the stem, with an edge as soft as elsewhere.
    off = np.abs(page.astype(int) - plain).max(axis=2)
    assert off[50:110, 95:120].max() < (90 if aside else 25)
    steps = np.abs(np.diff(page[60:100].astype(int), axis=1)).max(axis=2).max(axis=1)
    assert steps.max() < 1.3 * np.abs(np.diff(plain[60:100], axis=1)).max()


# Print with the ground showing at its edges, on grounds that differ


def only_text() -> np.ndarray:
    """How much of each pixel of the pretend scan is lettering, from 0 to 1."""
    root = invented._tree(LABEL)
    words = [part for name in ("name", "small") for part in invented._group(root, name)]
    texts = [text for word in words for text in word.iter(invented.TEXT)]
    across, _ = invented.label_size(LABEL)
    for text in root.iter(invented.TEXT):
        text.set("fill", "#FFFFFF")
    svg = ElementTree.tostring(invented._alone(root, texts), encoding="unicode")
    alpha = draw_label(LABEL, round(across * 24), svg=svg).getchannel("A")
    flat = Image.merge("RGB", [alpha] * 3)
    left, top, right, bottom = invented.front_area(LABEL)
    a, k = math.radians(TURN), 24 / DENSE
    cos, sin = math.cos(a) * k, math.sin(a) * k
    x, y, middle = (left + right) * 12, (top + bottom) * 12, SIZE / 2
    matrix = (cos, sin, x - (cos + sin) * middle, -sin, cos, y - (cos - sin) * middle)
    turned = flat.transform((SIZE, SIZE), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    return np.asarray(turned)[..., 0] / 255


def printed(
    ground: np.ndarray, share: np.ndarray, layers: list[tuple[tuple[int, int, int], np.ndarray]]
) -> np.ndarray:
    """Lettering of the last colour on a ground, with the other layers beneath it."""
    found = ground.astype(float)
    for colour, cover in [*layers[:-1], (layers[-1][0], share)]:
        found = found * (1 - cover[..., None]) + np.array(colour) * cover[..., None]
    return np.clip(np.rint(found), 0, 255).astype(np.uint8)


def disc(share: np.ndarray, by: int) -> np.ndarray:
    steps = range(-by, by + 1)
    moves = [(x, y) for x in steps for y in steps if x * x + y * y <= by * by]
    return np.max([np.roll(share, move, axis=(0, 1)) for move in moves], axis=0)


@pytest.fixture(scope="module")
def lettering() -> np.ndarray:
    return only_text()


def test_print_keeps_its_colour_on_a_ground_that_changes(scan: Scan, lettering: np.ndarray) -> None:
    ramp = np.linspace(0, 1, SIZE)[:, None, None]
    ground = np.array([30, 60, 150]) * (1 - ramp) + np.array([150, 190, 240]) * ramp
    ground = np.broadcast_to(ground, (SIZE, SIZE, 3))
    white = [((235, 235, 235), lettering)]
    plain = Scene(scan.scene.mesh, np.repeat((lettering * 255)[..., None], 3, 2).astype(np.uint8))
    scene = Scene(scan.scene.mesh, printed(ground, lettering, white))
    for size in (1, 2, 3, 4):
        change, _ = scan.get("text", size)
        share = KnownChange(PRODUCT, change).apply(plain).texture[..., 0] / 255
        found = KnownChange(PRODUCT, change).apply(scene)
        off = np.abs(found.texture - printed(ground, share, white).astype(int)).max(axis=2)
        assert off[found.changed].mean() < 3
        assert np.percentile(off[found.changed], 99.5) < 30


def tone(picture: np.ndarray) -> np.ndarray:
    """The brightness of each pixel, as a picture without colours."""
    return np.repeat((picture @ np.array([0.299, 0.587, 0.114]))[..., None], 3, axis=2)


def scattered(texture: np.ndarray, shares: tuple[float, ...]) -> np.ndarray:
    """The same scan through a lens that scatters some of the light. The colours can be scattered
    more than the brightness, as in every picture that keeps them at half the size."""
    clear = Image.fromarray(texture)
    found = np.zeros(texture.shape)
    bright, tint = shares[:3], shares[3:]
    stay = (0, 1 - sum(bright), 1 - sum(tint))
    for size, one, two in (stay, *zip(scanned.BLURS, bright, tint, strict=True)):
        part = np.asarray(clear.filter(ImageFilter.GaussianBlur(size))).astype(float)
        found += one * tone(part) + two * (part - tone(part))
    return np.clip(np.rint(found), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("shares", "kinds"),
    [
        (
            (0.05, 0.1, 0.15, 0.05, 0.1, 0.15),
            (("text", 1), ("text", 3), ("text", 4), ("logo", 1), ("logo", 4)),
        ),
        ((0, 0, 0.05, 0, 0.2, 0.3), (("logo", 1), ("logo", 4))),
    ],
    ids=["alike", "colours further"],
)
def test_the_light_that_print_scatters_goes_with_it(
    scan: Scan, shares: tuple[float, ...], kinds: tuple[tuple[str, int], ...]
) -> None:
    texture = scattered(scan.scene.texture, shares)
    # The marks tell shares of what the print adds as it is seen there. It has lost some light.
    lifted = scanned._lift_line(scan.scene.texture, scan.marks.lines[0])
    ink = lifted.ink & ~scanned.spread(~lifted.ink, 3)
    height, width = ink.shape
    seen = texture[lifted.top : lifted.top + height, lifted.left : lifted.left + width]
    added = [(part - lifted.plate)[ink].astype(float)[None] for part in (lifted.picture, seen)]
    lost = []
    for clear, faded in (map(tone, added), (part - tone(part) for part in added)):
        lost += [np.linalg.norm(clear, axis=2).mean() / np.linalg.norm(faded, axis=2).mean()] * 3
    assert all(1.02 < part < 2 for part in lost)
    glow = tuple(share * part for share, part in zip(shares, lost, strict=True))
    lines = tuple(line.model_copy(update={"glow": glow}) for line in scan.marks.lines)
    logo = scan.marks.logo.model_copy(update={"glow": glow})
    known = scan.marks.model_copy(update={"lines": lines, "logo": logo})
    scene = Scene(scan.scene.mesh, texture)
    for kind, size in kinds:
        change, plain = scan.get(kind, size)
        wanted = scattered(plain.texture, shares).astype(int)
        without = KnownChange(PRODUCT, change).apply(scene)
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(scanned, "load_marks", lambda _: known)
            found = KnownChange(PRODUCT, change).apply(scene)
            sham = KnownChange(PRODUCT, next(s for s in shams(PRODUCT) if s.kind == kind))
            same = sham.apply(scene).texture.astype(int)
        # The boxes stay around the print, however far its light reaches.
        boxes = [_box_mask(altered) for altered in (found, plain)]
        assert not (boxes[0] & ~scanned.spread(boxes[1], 3)).any()
        # Close to where the old print was and the new one isn't.
        ground = (plain.changed & (np.abs(plain.texture - wanted).max(axis=2) < 40)) & (
            np.abs(plain.texture.astype(int) - scan.scene.texture).max(axis=2) > 60
        )
        # Light is smooth. The fine grain of the ground needn't be what it would have been there.
        off, before = (
            np.abs(mean((texture - wanted).astype(np.float32), 2)).max(axis=2)
            for texture in (found.texture, without.texture)
        )
        assert ground.sum() > 200
        assert np.percentile(off[ground], 95) < 3 < 6 < np.percentile(before[ground], 95)
        assert np.percentile(off, 99.9) < 12
        assert np.abs(same - scene.texture).max() <= 1


class Stretched:
    """The pretend scan on a texture that is stretched unevenly and slants, like that of a jar."""

    along, up, slant = 0.2, -0.12, 0.12
    """What is added to the scale and to the slant at the edge of the texture."""

    @classmethod
    def spot(cls, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where a place of the even scan is on the stretched one."""
        a, k, middle = math.radians(TURN), 2 / SIZE, SIZE / 2
        cos, sin = math.cos(a), math.sin(a)
        s = (x - middle) * cos + (y - middle) * sin
        h = (x - middle) * sin - (y - middle) * cos
        s, h = s + k * s * (cls.along * s / 2 + cls.slant * h), h * (1 + cls.up * k * s)
        return middle + s * cos + h * sin, middle + s * sin - h * cos

    @classmethod
    def picture(cls, even: np.ndarray) -> np.ndarray:
        down, right = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) + np.float32(0.5)
        x, y = right, down
        for _ in range(12):
            there = cls.spot(x, y)
            x, y = x + (right - there[0]), y + (down - there[1])
        found = scanned._sample(even.astype(np.float32), x - 0.5, y - 0.5)
        return np.clip(np.rint(found), 0, 255).astype(np.uint8)

    @classmethod
    def line(cls, line: MarkedLine, *, even: bool) -> MarkedLine:
        """The marks of a line there. ``even`` leaves out how the texture is stretched."""
        letters = []
        for glyph in line.letters:
            t = math.radians(glyph.turn)
            x, y = glyph.x + glyph.width / 2 * math.cos(t), glyph.y + glyph.width / 2 * math.sin(t)
            (left, right), (foot, top) = (
                [np.array(cls.spot(x + e * dx, y + e * dy)) for e in (-8, 8)]
                for dx, dy in ((math.cos(t), math.sin(t)), (math.sin(t), -math.cos(t)))
            )
            across, above = (right - left) / 16, (top - foot) / 16
            turn = math.atan2(across[1], across[0])
            tall = above[0] * math.sin(turn) - above[1] * math.cos(turn)
            aside = above[0] * math.cos(turn) + above[1] * math.sin(turn)
            start = [float(v) for v in cls.spot(glyph.x, glyph.y)]
            there = glyph._replace(x=start[0], y=start[1], turn=math.degrees(turn))
            if not even:
                there = there._replace(
                    wide=float(np.hypot(*across)),
                    tall=float(tall),
                    lean=math.degrees(math.atan2(aside, tall)),
                )
            letters.append(there)
        cuts = tuple(tuple(tuple(map(float, cls.spot(*spot))) for spot in cut) for cut in line.cuts)
        return line.model_copy(update={"letters": tuple(letters), "cuts": cuts})


def test_new_letters_follow_a_texture_that_is_stretched(scan: Scan) -> None:
    scene = Scene(scan.scene.mesh, Stretched.picture(scan.scene.texture))
    off = {}
    for even in (False, True):
        lines = tuple(Stretched.line(line, even=even) for line in scan.marks.lines)
        known = scan.marks.model_copy(update={"lines": lines})
        if not even:
            stretch = [g.wide for line in lines for g in line.letters]
            assert max(stretch) / min(stretch) > 1.15
            assert np.ptp([g.lean for g in lines[0].letters]) > 2
        for size in (2, 4):
            change, plain = scan.get("text", size)
            wanted = Stretched.picture(plain.texture).astype(int)
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr(scanned, "load_marks", lambda _, known=known: known)
                scanned.front.cache_clear()
                found = KnownChange(PRODUCT, change).apply(scene)
            scanned.front.cache_clear()
            wrong = np.abs(found.texture - wanted).max(axis=2)[found.changed] > 60
            off[size, even] = float(wrong.mean())
    for size in (2, 4):
        assert off[size, False] < 0.02 < 0.05 < off[size, True], off


def test_an_outline_and_a_shadow_follow_the_new_letters(scan: Scan, lettering: np.ndarray) -> None:
    a = math.radians(TURN)
    right, down = 5.0, 6.0
    move = (
        round(right * math.sin(a) + down * math.cos(a)),
        round(right * math.cos(a) - down * math.sin(a)),
    )
    dark, light, yellow = (45, 50, 60), (165, 175, 150), (215, 200, 40)

    def layers(share: np.ndarray) -> list[tuple[tuple[int, int, int], np.ndarray]]:
        return [(dark, np.roll(share, move, axis=(0, 1))), (light, disc(share, 2)), (yellow, share)]

    ground = np.full((SIZE, SIZE, 3), (105, 98, 112))
    face = MarkedColour(colour=yellow, near=14, far=75)
    under = (
        Under(colour=dark, grow=0, right=right, down=down, soft=0),
        Under(colour=light, grow=2, soft=0),
    )
    lines = tuple(
        line.model_copy(update={"face": face, "under": under, "contrast": 22.0})
        for line in scan.marks.lines
    )
    known = scan.marks.model_copy(update={"lines": lines})
    plain = Scene(scan.scene.mesh, np.repeat((lettering * 255)[..., None], 3, 2).astype(np.uint8))
    scene = Scene(scan.scene.mesh, printed(ground, lettering, layers(lettering)))
    for size in (1, 2, 3):
        change, _ = scan.get("text", size)
        share = KnownChange(PRODUCT, change).apply(plain).texture[..., 0] / 255
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(scanned, "load_marks", lambda _: known)
            found = KnownChange(PRODUCT, change).apply(scene)
            sham = KnownChange(PRODUCT, shams(PRODUCT)[0]).apply(scene)
        assert np.abs(sham.texture.astype(int) - scene.texture).max() <= 1
        wanted = printed(ground, share, layers(share)).astype(int)
        off = np.abs(found.texture - wanted).max(axis=2)
        was = np.abs(scene.texture - wanted).max(axis=2)
        assert off[was > 20].mean() < 0.12 * was[was > 20].mean()
        assert np.percentile(off, 99.9) < 40


def test_an_outline_can_close_its_holes(scan: Scan) -> None:
    # A ring with a hole of 40 pixels, open to the right, and the same ring closed by a stem.
    share = np.zeros((160, 200), dtype=np.float32)
    share[30:130, 30:130] = 1
    share[50:110, 50:130] = 0
    outside = np.zeros_like(share, dtype=bool)
    outside[:20], outside[:, :20], outside[140:], outside[:, 180:] = True, True, True, True
    hole = np.s_[70:90, 70:110]
    line = scan.marks.lines[0].model_copy(
        update={"letters": tuple(g._replace(turn=0) for g in scan.marks.lines[0].letters)}
    )
    for full, closed, filled in (
        (True, False, False),
        (True, True, True),
        (False, True, False),
    ):
        letters = share.copy()
        letters[30:130, 140:160] = 1 if closed else 0
        under = (Under(colour=(0, 0, 0), grow=6, soft=0, full=full),)
        ground = np.full((*share.shape, 3), 200, dtype=np.float32)
        found = scanned._beneath(ground, line.model_copy(update={"under": under}), letters)
        assert (found[hole] == (0 if filled else 200)).all(), (full, closed)
        assert (found[outside] == 200).all()


@pytest.mark.parametrize(("soft", "wider"), [(0, 2), (4, 0)])
def test_the_outline_of_an_old_letter_goes_from_its_neighbour_too(soft: int, wider: int) -> None:
    # Two stems, close to each other. The one on the right gets short. Their outline has a soft
    # edge, or it is a little wider than it is marked.
    under = Under(colour=(195, 50, 45), grow=12, soft=soft)
    line = MarkedLine(
        text="ll",
        print="text",
        cap=80,
        contrast=30,
        face=MarkedColour(colour=(90, 90, 90), near=8, far=30),
        under=(under,),
        letters=(Glyph("l", 50, 120, 0, 20, 80, 0), Glyph("l", 90, 120, 0, 20, 100, 0)),
        cuts=tuple(((x, 2.0), (x, 150.0)) for x in (32, 86, 128)),
    )

    def picture(top: int) -> np.ndarray:
        stems = np.zeros((160, 200), dtype=np.float32)
        stems[40:120, 50:70] = stems[top:120, 90:110] = 1
        ground = np.full((160, 200, 3), 220, dtype=np.float32)
        drawn = under.model_copy(update={"grow": 12 + wider})
        found = scanned._beneath(ground, line.model_copy(update={"under": (drawn,)}), stems)
        found[stems > 0] = 90
        return np.rint(found).astype(np.uint8)

    texture, wanted = picture(20), picture(90)
    lifted = scanned._lift_line(texture, line)
    letters = scanned._letters_only(lifted, line)
    canvas = scanned._Layered(lifted, letters, line, [1])
    short = np.zeros((160, 200), dtype=np.float32)
    short[90:120, 90:110] = 1
    canvas.paint(np.float32([90, 90, 90]), short, lambda x, y: (x, y))
    found, changed, _ = scanned._printed(texture, [canvas])
    beside = np.s_[2 : 60 if soft else 26, 70:86]
    assert np.abs(texture[beside].astype(int) - wanted[beside]).max() > 100
    assert np.abs(found[beside].astype(int) - wanted[beside]).max() < 6
    assert (found[30:, :60] == texture[30:, :60]).all()
    assert not changed[30:, :60].any()


def test_a_letter_with_an_outline_is_copied_whole() -> None:
    # Two strokes with soft edges that follow a cut with a bend. The left one comes close to it.
    # Their outlines touch, so between them there is nothing but print.
    rows, columns = np.mgrid[0:240, 0:240] + 0.5
    bend = np.interp(rows, [60, 140], [70, 130])
    one = (columns > bend - 32) & (columns < bend - 4) & (rows > 40) & (rows < 200)
    two = (columns > bend + 12) & (columns < bend + 40) & (rows > 40) & (rows < 200)
    line = MarkedLine(
        text="ll",
        print="text",
        cap=200,
        contrast=15,
        face=MarkedColour(colour=(230, 230, 230), near=8, far=30),
        under=(Under(colour=(195, 50, 45), grow=12, soft=0),),
        letters=(Glyph("l", 38, 200, 0, 88, 160, 0), Glyph("l", 82, 200, 0, 88, 160, 0)),
        cuts=(
            ((15.0, 10.0), (15.0, 60.0), (75.0, 140.0), (75.0, 230.0)),
            ((70.0, 10.0), (70.0, 60.0), (130.0, 140.0), (130.0, 230.0)),
            ((125.0, 10.0), (125.0, 60.0), (190.0, 140.0), (190.0, 230.0)),
        ),
    )
    ground = np.full((240, 240, 3), (205, 160, 40), dtype=np.float32)
    drawn = scanned._beneath(ground, line, (one | two).astype(np.float32))
    strokes = [
        np.asarray(Image.fromarray(part).convert("L").filter(ImageFilter.GaussianBlur(1.2))) / 255
        for part in (one, two)
    ]
    drawn += (230 - drawn) * (strokes[0] + strokes[1])[..., None]
    letters = scanned._letters_only(scanned._lift_line(np.rint(drawn).astype(np.uint8), line), line)
    side = (np.abs(columns - bend) < 30) & (rows > 60) & (rows < 180)
    for cell, wanted in enumerate(strokes):
        found = np.zeros((240, 240), dtype=np.float32)
        height, width = letters.share.shape
        found[letters.top : letters.top + height, letters.left : letters.left + width] = (
            letters.share * (letters.cells == cell)
        )
        assert np.abs(found - wanted)[side].max() < 0.15, cell


def test_dots_go_on_behind_an_old_letter() -> None:
    # Pale dots on pink. An L with a white outline hides half of one, all of another and nothing of
    # the third. They are marked as one part of the background, joined by lines without a width.
    dots = [(60.0, 60.0, 13.0), (96.0, 92.0, 8.0), (134.0, 56.0, 12.0)]
    corners: list[tuple[float, float]] = []
    for x, y, radius in dots:
        turns = np.linspace(0, 2 * math.pi, 25)
        corners += [(x + radius * math.cos(t), y + radius * math.sin(t)) for t in turns]
    corners += [corners[25 * i] for i in reversed(range(len(dots)))]
    rows, columns = np.mgrid[0:150, 0:190] + 0.5
    inside = np.zeros((150, 190))
    for x, y, radius in dots:
        inside[(columns - x) ** 2 + (rows - y) ** 2 < radius**2] = 255
    dotted = Image.fromarray(inside.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    share = np.asarray(dotted)[..., None].astype(np.float32) / 255
    ground = np.float32([190, 150, 155]) * (1 - share) + np.float32([180, 200, 215]) * share
    letter = np.zeros((150, 190), dtype=np.float32)
    letter[40:100, 64:74] = letter[88:98, 64:110] = 1
    line = MarkedLine(
        text="L",
        print="text",
        cap=60,
        contrast=15,
        face=MarkedColour(colour=(24, 25, 24), near=8, far=26),
        under=(Under(colour=(230, 232, 235), grow=5, soft=1),),
        grounds=(tuple(corners),),
        letters=(Glyph("L", 64, 100, 0, 46, 60, 0),),
        cuts=(((20.0, 15.0), (20.0, 135.0)), ((170.0, 15.0), (170.0, 135.0))),
    )
    drawn = scanned._beneath(ground, line, letter)
    drawn[letter > 0] = 24
    texture = np.rint(drawn).astype(np.uint8)
    lifted = scanned._lift_line(texture, line)
    canvas = scanned._Layered(lifted, scanned._letters_only(lifted, line), line, [0])
    found, changed, _ = scanned._printed(texture, [canvas])
    off = np.abs(found - ground).max(axis=2)
    assert off.max() < 25 and off[changed].mean() < 3
    assert not changed[40:72, 118:150].any()


def test_the_soft_edge_of_a_letter_is_a_mixture_with_its_outline() -> None:
    # Black stems with soft edges on a white outline that is thin. The letters' colour is marked so
    # narrowly that only the darker half of an edge is counted as it.
    white = Under(colour=(212, 219, 227), grow=5, soft=1)
    sharp = np.zeros((120, 200))
    sharp[30:90, 50:62] = sharp[30:90, 120:126] = 1
    blurred = Image.fromarray((255 * sharp).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))
    soft = np.asarray(blurred).astype(np.float32) / 255
    line = MarkedLine(
        text="ll",
        print="text",
        cap=60,
        contrast=15,
        face=MarkedColour(colour=(24, 25, 24), near=8, far=26),
        under=(white,),
        letters=(Glyph("l", 50, 90, 0, 12, 60, 0), Glyph("l", 120, 90, 0, 6, 60, 0)),
        cuts=tuple(((x, 5.0), (x, 115.0)) for x in (25, 92, 160)),
    )
    ground = np.full((120, 200, 3), (178, 170, 177), dtype=np.float32)
    texture = scanned._beneath(ground, line, sharp.astype(np.float32))
    texture += (24 - texture) * soft[..., None]
    lifted = scanned._lift_line(np.rint(texture).astype(np.uint8), line)
    letters = scanned._letters_only(lifted, line)
    height, width = letters.share.shape
    true = soft[lifted.top : lifted.top + height, lifted.left : lifted.left + width]
    edge = (true > 0.02) & (true < 0.98)
    assert np.abs(letters.share - true)[edge].mean() < 0.04
    assert np.abs(letters.share - true).max() < 0.12


def test_nothing_of_an_old_outline_is_left() -> None:
    # Two stems with a red outline and a shade around it, on a ground that gets lighter. The shade
    # is wider than it is marked, and its end is much paler than what counts as print.
    red = Under(colour=(195, 50, 45), grow=10, soft=1)
    shade = Under(colour=(170, 130, 40), grow=14, soft=2)
    wide = shade.model_copy(update={"grow": 18, "soft": 100})
    ground = np.empty((220, 400, 3), dtype=np.float32)
    ground[...] = (205, 160, 40) + np.linspace(0, 30, 400)[None, :, None]
    line = MarkedLine(
        text="ll",
        print="text",
        cap=80,
        contrast=15,
        face=MarkedColour(colour=(230, 230, 230), near=8, far=30),
        under=(shade, red),
        letters=(Glyph("l", 90, 150, 0, 20, 80, 0), Glyph("l", 290, 150, 0, 20, 80, 0)),
        cuts=tuple(((x, 5.0), (x, 215.0)) for x in (10, 200, 390)),
    )
    stems = np.zeros((220, 400), dtype=np.float32)
    stems[70:150, 90:110] = stems[70:150, 290:310] = 1
    drawn = scanned._beneath(ground, line.model_copy(update={"under": (wide, red)}), stems)
    drawn[stems > 0] = 230
    texture = np.rint(drawn).astype(np.uint8)
    faint = np.abs(texture - ground).max(axis=2)[:, :200]
    assert ((faint > 2) & (faint < 12)).sum() > 500
    left = {}
    for fade in (0, 24):
        marked = line.model_copy(update={"fade": fade})
        lifted = scanned._lift_line(texture, marked)
        letters = scanned._letters_only(lifted, marked)
        canvas = scanned._Layered(lifted, letters, marked, [0])
        found, *_ = scanned._printed(texture, [canvas])
        left[fade] = float(np.abs(found - ground).max(axis=2)[:, :200].max())
        assert np.array_equal(found[:, 205:], texture[:, 205:])
    assert left[24] < 3 < 5 < left[0]


def test_what_is_no_letter_stays_out_of_a_layered_one() -> None:
    # A white stem with a red outline. Its lower half is pale. Beside it are a stripe that is nearly
    # as light and a thin white line, as where print doesn't quite meet the next colour.
    texture = np.full((140, 200, 3), (205, 160, 40), dtype=np.uint8)
    texture[30:110, 40:90] = (195, 50, 45)
    texture[40:70, 50:80] = 210
    texture[70:100, 50:80] = (206, 154, 152)
    texture[20:120, 120:140] = (190, 200, 160)
    texture[20:120, 100:102] = 210
    line = MarkedLine(
        text="l",
        print="text",
        cap=60,
        contrast=15,
        face=MarkedColour(colour=(210, 210, 210), near=8, far=45),
        under=(Under(colour=(195, 50, 45), grow=10),),
        letters=(Glyph("l", 50, 100, 0, 30, 60, 0),),
        cuts=(((20, 15), (20, 125)), ((160, 15), (160, 125))),
    )
    lifted = scanned._lift_line(texture, line)
    letters = scanned._letters_only(lifted, line)
    solid, pale, beside = (
        np.s_[top - lifted.top : foot - lifted.top, left - lifted.left : right - lifted.left]
        for top, foot, left, right in ((40, 70, 50, 80), (72, 100, 50, 80), (15, 125, 95, 145))
    )
    assert lifted.share[beside].max() > 0.5
    assert (letters.share[solid] == 1).all()
    assert letters.share[pale].min() > 0.3
    assert letters.share[beside].max() == 0


def test_each_letter_has_room_of_its_own() -> None:
    # A letter that ends on the base line, one that reaches below it, and print below the former.
    texture = np.full((140, 160, 3), 220, dtype=np.uint8)
    texture[40:80, 40:60] = texture[50:102, 80:100] = 30
    texture[90:110, 20:70] = 60
    letters = (Glyph("a", 40, 80, 0, 20, 40, 0, 46, 5), Glyph("p", 80, 80, 0, 20, 30, 22, 40, 30))
    line = MarkedLine(
        text="ap",
        print="text",
        cap=40,
        contrast=40,
        letters=letters,
        cuts=tuple(((x, 20.0), (x, 125.0)) for x in (32, 70, 110)),
    )
    lifted = scanned._lift_line(texture, line)
    found = np.zeros(texture.shape[:2], dtype=bool)
    height, width = lifted.ink.shape
    found[lifted.top : lifted.top + height, lifted.left : lifted.left + width] = lifted.ink
    wanted = np.zeros_like(found)
    wanted[40:80, 40:60] = wanted[50:102, 80:100] = True
    assert (found == wanted).all()
    assert (lifted.cells == 1).sum() == pytest.approx(40 * 70, abs=80)
    # Without heights of their own, letters reach as far as the cuts.
    line = line.model_copy(update={"letters": tuple(Glyph(*glyph[:7]) for glyph in letters)})
    assert (scanned._lift_line(texture, line).cells == 1).sum() == pytest.approx(40 * 105, abs=1)


def test_all_old_print_goes_before_any_new_print_is_set(
    scan: Scan, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The p moves to the place of the a. There it reaches down to where the b was.
    texture = np.full((180, 160, 3), 220, dtype=np.uint8)
    texture[40:80, 40:60] = texture[50:108, 80:100] = 30
    texture[109:150, 40:60] = texture[118:150, 80:100] = 30
    rows = (
        (80, "ap", ((40, 0, 46, 5), (30, 28, 40, 34))),
        (150, "bn", ((41, 0, 50, 8), (32, 0, 36, 8))),
    )
    lines = tuple(
        MarkedLine(
            text=text,
            print=text,
            cap=40,
            contrast=40,
            letters=tuple(
                Glyph(char, 40 + 40 * i, foot, 0, 20, *heights)
                for i, (char, heights) in enumerate(zip(text, letters, strict=True))
            ),
            cuts=tuple(((x, foot - 60.0), (x, foot + 60.0)) for x in (32, 70, 108)),
        )
        for foot, text, letters in rows
    )
    known = scan.marks.model_copy(update={"lines": lines})
    monkeypatch.setattr(scanned, "load_marks", lambda _: known)
    swapped = [
        NewWord(n, 0, 2, tuple(reversed(line.signs)))
        for n, line in enumerate(scanned.front(PRODUCT.id).lines)
    ]
    monkeypatch.setattr(scanned, "rewrite", lambda *_: swapped)
    change = next(c for c in changes(PRODUCT) if (c.kind, c.size) == ("text", 4))
    found = KnownChange(PRODUCT, change).apply(Scene(scan.scene.mesh, texture)).texture
    wanted = np.full_like(texture, 220)
    wanted[50:108, 40:60] = wanted[40:80, 80:100] = 30
    wanted[118:150, 40:60] = wanted[109:150, 80:100] = 30
    assert np.abs(found.astype(int) - wanted).max() <= 1


def close_letters() -> tuple[np.ndarray, MarkedLine]:
    """The cut after the o runs through its edge. The dot of the i is a piece of its own, and the l
    is so thin that it is nowhere far from a cut."""
    texture = np.full((120, 200, 3), 220, dtype=np.uint8)
    texture[40:80, 30:62] = texture[50:80, 90:100] = texture[36:44, 90:100] = 40
    texture[40:80, 112:115] = 40
    line = MarkedLine(
        text="oil",
        print="text",
        cap=40,
        contrast=40,
        letters=(
            Glyph("o", 30, 80, 0, 32, 40, 0),
            Glyph("i", 90, 80, 0, 10, 44, 0),
            Glyph("l", 112, 80, 0, 3, 40, 0),
        ),
        cuts=tuple(((x, 20.0), (x, 100.0)) for x in (18, 60, 110, 117)),
    )
    return texture, line


def test_what_reaches_over_a_cut_goes_with_its_own_letter() -> None:
    texture, line = close_letters()
    lifted = scanned._lift_line(texture, line)
    for gone, there in ((0, np.s_[30:90, 25:75]), (1, np.s_[30:90, 85:105])):
        page, changed, _ = scanned._printed(texture, [scanned._Canvas(lifted, [gone])])
        assert (page[there] == 220).all()
        other = np.ones(changed.shape, dtype=bool)
        other[there] = False
        assert np.array_equal(page[other], texture[other])


def test_a_letter_carries_nothing_of_its_old_neighbours() -> None:
    texture, line = close_letters()
    lifted = scanned._lift_line(texture, line)
    letters = scanned._letters_only(lifted, line)

    def ink(cell: int) -> list[int]:
        rows, columns = np.nonzero((letters.cells == cell) & (letters.share > 0.5))
        return [int(v) for v in (columns.min(), columns.max() + 1, rows.min(), rows.max() + 1)]

    left, top = lifted.left, lifted.top
    assert ink(0) == [30 - left, 62 - left, 40 - top, 80 - top]
    assert ink(1) == [90 - left, 100 - left, 36 - top, 80 - top]
    assert ink(2) == [112 - left, 115 - left, 40 - top, 80 - top]
    assert (np.abs(letters.layer).max(axis=2) <= 255 * letters.share + 1).all()
    before, _ = scanned._shape(letters, 1, line.letters[1])
    assert np.nanmin(before) == pytest.approx(0, abs=0.6)


def test_a_letter_leaves_soft_edges_and_specks_behind() -> None:
    # The cut runs through the edge of the o, so that its soft rim is in the cell of the letter
    # beside it. That one has a serif close by. Below it there is a bright speck.
    sharp = np.zeros((120, 160))
    sharp[40:80, 30:62] = sharp[40:80, 70:90] = sharp[40:46, 64:90] = 1
    soft = np.asarray(
        Image.fromarray((255 * sharp).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.9))
    )
    soft = soft / 255
    soft[92:97, 80:85] = 0.8
    texture = np.rint(90 + 130 * soft[..., None]).astype(np.uint8).repeat(3, axis=2)
    line = MarkedLine(
        text="or",
        print="text",
        cap=40,
        contrast=30,
        letters=(Glyph("o", 30, 80, 0, 32, 40, 0), Glyph("r", 64, 80, 0, 26, 40, 0)),
        cuts=tuple(((x, 20.0), (x, 110.0)) for x in (18, 61, 110)),
    )
    lifted = scanned._lift_line(texture, line)
    found = scanned._letters_only(lifted, line)
    share = np.zeros(sharp.shape)
    height, width = found.share.shape
    inside = np.s_[lifted.top : lifted.top + height, lifted.left : lifted.left + width]
    share[inside] = found.share * (found.cells == 1)
    whole = np.zeros(sharp.shape)
    whole[inside] = lifted.share
    rim, speck = np.s_[50:78, 61:65], np.s_[90:99, 78:87]
    assert whole[rim].max() > 0.7 and whole[speck].max() > 0.9
    assert share[rim].max() < 0.1 and share[speck].max() == 0
    # Its own soft edges are all there.
    own = np.zeros(sharp.shape, dtype=bool)
    own[37:83, 67:93] = True
    assert np.array_equal(share[own], whole[own])


def test_letters_carry_nothing_of_their_old_ground() -> None:
    noise = np.random.default_rng(3).normal(0, 2, (120, 120, 3))
    texture = np.clip(np.rint(200 + noise), 0, 255).astype(np.uint8)
    texture[40:80, 40:80] = 40
    lifted = scanned._lift(texture, [[(20, 20), (100, 20), (100, 100), (20, 100)]], 30, 10)
    letter = np.zeros((120, 120), dtype=bool)
    letter[40:80, 40:80] = True
    letter = letter[lifted.top : lifted.top + 100, lifted.left : lifted.left + 100]
    assert (lifted.cover > 0).sum() > letter.sum() + 600
    assert lifted.share[letter].min() > 0.99
    assert lifted.share[~letter].max() < 0.1


def test_upright_letters_stay_upright_on_a_base_line_that_bends() -> None:
    # An L on a base line that rises by 10 degrees, with its stem straight up.
    texture = np.full((160, 300, 3), 200, dtype=np.uint8)
    for column in range(40, 90):
        foot = 120 - round((column - 40) * math.tan(math.radians(10)))
        texture[foot - 10 : foot, column] = 40
    texture[50:120, 40:50] = 40
    cells = [[(20, 20), (130, 20), (130, 140), (20, 140)]]
    lifted = scanned._lift(texture, cells, 30, 10)
    turned = Glyph("L", 40, 120, -10, 50, 70, 0)
    sheared = turned._replace(lean=10, tall=math.cos(math.radians(10)))
    for upright, glyph in ((True, sheared), (False, turned)):
        canvas = scanned._Canvas(lifted, [0])
        scanned._set_down(canvas, lifted, 0, glyph, (45.0, 118.0), scanned._Frame(0, 1, 1, 0))
        ink = scanned._printed(texture, [canvas])[0].mean(axis=2) < 100
        stem = [np.flatnonzero(ink[y])[0] for y in (60, 105)]
        assert abs(stem[0] - stem[1]) <= 1 if upright else stem[0] - stem[1] > 5
        # The foot is level now, in both cases.
        lower = [np.flatnonzero(ink[:, x])[-1] for x in (60, 85)]
        assert abs(lower[0] - lower[1]) <= 1
    # Its stem is as long as before, and starts right at its left end.
    left, _ = scanned._shape(lifted, 0, sheared)
    assert left[scanned.TALLEST : scanned.TALLEST + 60] == pytest.approx(0, abs=1.5)
    left, _ = scanned._shape(lifted, 0, turned)
    assert left[scanned.TALLEST + 60] > 8


def test_the_greatest_value_nearby_is_found_in_a_disc() -> None:
    values = np.random.default_rng(5).random((23, 31)).astype(np.float32) ** 8
    rows, columns = np.mgrid[0:23, 0:31]
    for by in (0.5, 1, 2.5, 4.5, 6, 25):
        wanted = np.zeros_like(values)
        for row, column in np.ndindex(values.shape):
            near = (rows - row) ** 2 + (columns - column) ** 2 <= by * by
            wanted[row, column] = values[near].max()
        assert (most(values, by) == wanted).all(), by


def test_letters_that_overlap_make_no_dark_spot() -> None:
    texture = np.full((120, 260, 3), 200, dtype=np.uint8)
    texture[30:90, 30:80] = texture[30:90, 130:180] = 40
    cells = [[(20, 20), (105, 20), (105, 100), (20, 100)], [(105, 20), (190, 20), (190, 100)]]
    cells[1].append((105, 100))
    lifted = scanned._lift(texture, cells, 30, 10)
    canvas = scanned._Canvas(lifted, [0, 1])
    for cell, start in ((0, 60.0), (1, 95.0)):
        glyph = Glyph("x", 30 + 100 * cell, 90, 0, 50, 60, 0)
        scanned._set_down(canvas, lifted, cell, glyph, (start, 90.0), scanned._frame(glyph))
    found, *_ = scanned._printed(texture, [canvas])
    assert found[32:88, 62:143] == pytest.approx(40, abs=1)


# Where new letters stand


def signs(widths: str, start: float = 0) -> list[Glyph]:
    """Letters of these widths, 3 apart, with 20 between words."""
    found, x = [], start
    for char in widths:
        if char == " ":
            x += 17
            continue
        found.append(Glyph("n", x, 0, 0, int(char) * 10, 50, 0))
        x += int(char) * 10 + 3
    return found


def test_new_letters_keep_the_gaps_of_the_old_ones() -> None:
    old = signs("333 4444 22")
    base = scanned._BaseLine(old)
    words = [
        scanned._Word(0, old[:3], signs("243")),
        scanned._Word(3, old[3:7], signs("4543")),
        scanned._Word(7, old[7:], signs("31")),
    ]
    for side, end in (("left", 0), ("right", -1), ("middle", None)):
        found = scanned._places(base, 50, words, side)
        inks = [[(x, x + g.width) for x, g in zip(*w, strict=True)] for w in found]
        for ink in inks:
            gaps = [b[0] - a[1] for a, b in itertools.pairwise(ink)]
            assert all(1.4 < gap < 5.6 for gap in gaps)
        spaces = [b[0][0] - a[-1][1] for a, b in itertools.pairwise(inks)]
        assert spaces == pytest.approx([20, 20], abs=0.01)
        before, after = (base.left[0], base.along[-1]), (inks[0][0][0], inks[-1][-1][1])
        if end is None:
            assert sum(before) == pytest.approx(sum(after))
        else:
            assert before[end] == pytest.approx(after[end])


def test_letters_that_need_more_room_get_it_from_the_others() -> None:
    old = signs("44444")
    base = scanned._BaseLine(old)
    new = [glyph._replace(char="m") for glyph in old]
    free = (-9, math.inf)

    def gaps(second: tuple[float, float]) -> list[float]:
        word = scanned._Word(0, old, new, ends=(free, second, free, free))
        ((places, _),) = scanned._places(base, 100, [word], "left")
        assert places[-1] == pytest.approx(base.left[-1])
        return [b - a - 40 for a, b in itertools.pairwise(places)]

    assert gaps((8, 20)) == pytest.approx([4 / 3, 8, 4 / 3, 4 / 3])
    # A small letter goes under the bar of a tall one, if letters do that on this line.
    assert gaps((-20, -9)) == pytest.approx([7, -9, 7, 7])


def test_letters_are_kept_apart_by_their_shapes() -> None:
    texture = np.full((140, 330, 3), 220, dtype=np.uint8)
    # A slash that leans to the right, a stem, and a foot that reaches to the right.
    for row in range(20, 100):
        texture[row, 30 + (100 - row) : 40 + (100 - row)] = 20
        texture[row, 160:170] = 20
        texture[row, 220:230] = 20
    texture[90:100, 220:270] = 20
    ends = (10, 140), (140, 200), (200, 300)
    cells = [[(a, 5), (b, 5), (b, 120), (a, 120)] for a, b in ends]
    lifted = scanned._lift(texture, cells, 60, 10)
    slash, stem, foot = (
        scanned._shape(lifted, i, Glyph("x", x, 100, 0, wide, 80, 0))
        for i, (x, wide) in enumerate([(30, 90), (160, 10), (220, 50)])
    )
    # Beside a stem, it is the furthest reach that counts.
    assert scanned._apart(slash, stem, 2) == pytest.approx(0, abs=2)
    assert scanned._apart(foot, stem, 2) == pytest.approx(0, abs=2)
    # The foot goes far under the slash, but the slash starts where the foot ends.
    assert scanned._apart(foot, slash, 2) == pytest.approx(0, abs=4)
    # A stem's top is far from the foot of the slash, which can go under nothing.
    assert scanned._apart(slash, foot, 2) == pytest.approx(0, abs=2)
    assert scanned._apart(slash, slash, 2) == pytest.approx(80, abs=4)


def test_a_space_between_words_stays_plain_to_see() -> None:
    old = signs("333 333")
    base = scanned._BaseLine(old)
    words = [scanned._Word(i, old[i : i + 3], signs("444")) for i in (0, 3)]
    one, two = (row for row, _ in scanned._places(base, 50, words, "left"))
    assert 0.8 * 20 < two[0] - one[-1] - 40 < 20


def test_a_stripe_goes_on_where_a_letter_was() -> None:
    texture = np.full((140, 160, 3), (200, 160, 40), dtype=np.uint8)
    texture[90:] = (40, 60, 160)
    plain = texture.copy()
    texture[40:100, 50:80] = 240
    line = MarkedLine(
        text="l",
        print="text",
        cap=60,
        contrast=30,
        letters=(Glyph("l", 50, 100, 0, 30, 60, 0),),
        cuts=(((38, 20), (38, 120)), ((92, 20), (92, 120))),
        grounds=(((0, 90), (160, 90), (160, 140), (0, 140)),),
    )
    beside = np.abs(np.arange(140) + 0.5 - 90) > 3
    for grounds in (line.grounds, ()):
        lifted = scanned._lift_line(texture, line.model_copy(update={"grounds": grounds}))
        found, *_ = scanned._printed(texture, [scanned._Canvas(lifted, [0])])
        off = np.abs(found.astype(int) - plain).max(axis=(1, 2))
        assert off[beside].max() <= 1 if grounds else off[beside].max() > 30


def test_a_stripe_that_print_hides_is_filled_like_where_it_is_seen() -> None:
    texture = np.full((120, 120, 3), (200, 160, 40), dtype=np.uint8)
    texture[:, 50:70] = (40, 60, 160)
    texture[22:98, 40:80] = 240
    cell = [(20, 20), (100, 20), (100, 100), (20, 100)]
    stripe = [(50, 0), (70, 0), (70, 120), (50, 120)]
    lifted = scanned._lift(texture, [cell], 30, 10, [stripe])
    wanted = np.full_like(lifted.plate, (200, 160, 40))
    wanted[:, 50 - lifted.left : 70 - lifted.left] = (40, 60, 160)
    # Next to the edges of the stripe the colours are mixed.
    places = np.arange(wanted.shape[1]) + lifted.left + 0.5
    beside = np.abs(np.abs(places - 60) - 10) > 3
    assert np.abs(lifted.plate - wanted)[:, beside].max() < 1
    # If nothing of it can be seen, not even near, it is filled like the rest.
    hidden = [(50, 50), (70, 50), (70, 70), (50, 70)]
    lifted = scanned._lift(texture, [cell], 30, 10, [hidden])
    assert np.abs(lifted.plate - (200, 160, 40)).max() < 1


def test_a_new_word_stays_between_its_neighbours() -> None:
    old = signs("333 44 222")
    base = scanned._BaseLine(old)
    for new in ("45", "33"):
        ((places, glyphs),) = scanned._places(
            base, 50, [scanned._Word(3, old[3:5], signs(new))], "left"
        )
        ends = places[0], places[-1] + glyphs[-1].width
        assert sum(ends) == pytest.approx(base.left[3] + base.left[4] + old[4].width)


def test_letters_that_stay_are_put_back_where_they_were() -> None:
    old = signs("35 442")
    base = scanned._BaseLine(old)
    words = [scanned._Word(0, old[:2], old[:2]), scanned._Word(2, old[2:], old[2:])]
    for side in ("left", "right", "middle"):
        found = scanned._places(base, 50, words, side)
        assert [x for places, _ in found for x in places] == list(base.left)


def test_the_side_on_which_lines_are_level_is_found(scan: Scan) -> None:
    def pack(*lines: tuple[float, str]) -> Marks:
        base = scan.marks.lines[0]
        rows = []
        for row, (start, widths) in enumerate(lines):
            letters = [g._replace(y=100 * row) for g in signs(widths, start)]
            cuts = [((0, 0), (0, 1))] * (len(letters) + 1)
            text = "n" * len(letters)
            rows.append(
                base.model_copy(
                    update={"text": text, "cap": 50, "letters": tuple(letters), "cuts": cuts}
                )
            )
        return scan.marks.model_copy(update={"lines": tuple(rows)})

    level = pack((0, "333"), (2, "5555"), (0, "22"), (400, "4"))
    assert [scanned._side(level, i) for i in range(4)] == ["left", "left", "left", "middle"]
    level = pack((104, "333"), (0, "55554"), (70, "4322"))
    ends = [line.letters[-1].x + line.letters[-1].width for line in level.lines]
    shift = [max(ends) - end for end in ends]
    level = pack((104 + shift[0], "333"), (shift[1], "55554"), (70 + shift[2], "4322"))
    assert [scanned._side(level, i) for i in range(3)] == ["right"] * 3
    level = pack((50, "333"), (0, "3333 22"))
    wide = level.lines[1].letters[-1].x + level.lines[1].letters[-1].width
    level = pack((wide / 2 - 48, "333"), (0, "3333 22"))
    assert [scanned._side(level, i) for i in range(2)] == ["middle", "middle"]
