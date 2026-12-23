import hashlib
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree

import pytest
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from stillyourproduct.labels import (
    FONTS,
    INVENTED,
    LAYERS,
    Label,
    draw_label,
    load_labels,
    load_names,
)
from stillyourproduct.products import ROOT, assign_parts, load_products, read_lock

SVG = "{http://www.w3.org/2000/svg}"
LABELS = load_labels()
each_label = pytest.mark.parametrize("label", LABELS, ids=lambda label: label.id)


def tree(label: Label) -> ElementTree.Element:
    return ElementTree.fromstring(label.path().read_text(encoding="utf-8"))  # noqa: S314


def group(root: ElementTree.Element, name: str) -> ElementTree.Element:
    found = [g for g in root.iter(f"{SVG}g") if g.get("id") == name]
    assert len(found) == 1, name
    return found[0]


def face(label: Label, text: ElementTree.Element) -> TTFont:
    """The bundled font that a piece of text asks for. Fail if the label doesn't list it."""
    wanted = (text.get("font-family"), int(text.get("font-weight", "400")))
    for path in label.font_files():
        font = TTFont(path)
        italic = bool(font["OS/2"].fsSelection & 1)
        names = {font["name"].getDebugName(1), font["name"].getBestFamilyName()}
        weight = font["OS/2"].usWeightClass
        style = text.get("font-style") == "italic"
        if wanted[0] in names and weight == wanted[1] and italic == style:
            return font
    raise AssertionError(f"{label.id} has no font for {wanted}")


def cap_height(font: TTFont) -> float:
    glyphs = font.getGlyphSet()
    pen = BoundsPen(glyphs)
    glyphs[font.getBestCmap()[ord("H")]].draw(pen)
    return float(pen.bounds[3] / font["head"].unitsPerEm)


def test_twenty_four_labels_of_different_brands_on_five_shapes() -> None:
    assert len(LABELS) == 24
    assert len({label.brand for label in LABELS}) == 24
    assert len({label.main_colour for label in LABELS}) == 24
    shapes = Counter(label.shape for label in LABELS)
    assert shapes == {"box": 6, "bottle": 5, "jar": 5, "can": 4, "tube": 4}


@each_label
def test_layers(label: Label) -> None:
    root = tree(label)
    order = [g.get("id") for g in root.findall(f"{SVG}g")]
    assert order == list(LAYERS)
    for name in ("mark", "name", "small"):
        assert "".join(group(root, name).itertext()).strip(), name
    group(root, "symbol")
    assert len(group(root, "spare-mark")) > 0


@each_label
def test_one_flat_main_colour(label: Label) -> None:
    main = [e for e in tree(label).iter() if e.get("class") == "main"]
    assert [e.get("fill") for e in main] == [label.main_colour]
    assert list(group(tree(label), "base")) != []


@each_label
def test_label_uses_nothing_from_outside(label: Label) -> None:
    text = label.path().read_text(encoding="utf-8")
    assert not re.search(r"<(image|script|style|foreignObject|use)\b|url\((?!#)", text)
    assert set(re.findall(r'href="(.)', text)) <= {"#"}


@each_label
def test_every_letter_is_in_a_bundled_font(label: Label) -> None:
    for text in tree(label).iter(f"{SVG}text"):
        written = "".join(text.itertext())
        assert written.strip()
        missing = {c for c in written if ord(c) not in face(label, text).getBestCmap()}
        assert not missing, written


@each_label
def test_name_is_large_enough_to_read_in_a_picture(label: Label) -> None:
    """20 px capitals in a 1024 px picture where the product fills 60% of the height."""
    lines = {
        "".join(text.itertext()): float(text.get("font-size", "0")) * cap_height(face(label, text))
        for text in group(tree(label), "name").iter(f"{SVG}text")
    }
    assert max(lines.values()) / label.size["height"] >= 20 / (0.6 * 1024)
    assert label.name_line.cap_height == pytest.approx(max(lines.values()), abs=0.01)
    assert label.name_line.cap_height == pytest.approx(lines[label.name_line.text], abs=0.01)


@each_label
def test_fonts_have_their_licence(label: Label) -> None:
    for path in label.font_files():
        assert path.is_relative_to(FONTS)
        assert "SIL OPEN FONT LICENSE Version 1.1" in (path.parent / "OFL.txt").read_text(
            encoding="utf-8"
        )


@each_label
def test_every_listed_font_is_used(label: Label) -> None:
    used = {face(label, text).reader.file.name for text in tree(label).iter(f"{SVG}text")}
    assert used == {str(path) for path in label.font_files()}


def test_no_font_is_left_over() -> None:
    used = {path for label in LABELS for path in label.font_files()}
    assert {path for path in FONTS.rglob("*") if path.suffix == ".ttf"} == used


@each_label
def test_the_number_under_the_bars_belongs_to_no_product(label: Label) -> None:
    """The last digit of a real 13-digit number is a check digit. Ours is always wrong."""
    text = label.path().read_text(encoding="utf-8")
    numbers = re.findall(r">(\d) (\d{6}) (\d{6})<", text)
    assert len(numbers) == 1
    digits = [int(d) for d in "".join(numbers[0])]
    total = sum(d * (3 if i % 2 else 1) for i, d in enumerate(digits[:12]))
    assert (total + digits[12]) % 10 != 0


@each_label
def test_label_is_locked_and_listed(label: Label) -> None:
    listed = {p.id: p for p in load_products() if p.origin == "invented"}
    product = listed[label.id]
    assert (product.brand, product.shape) == (label.brand, label.shape)
    assert product.source.link == label.path().relative_to(ROOT).as_posix()
    body = label.path().read_bytes()
    assert product.source.bytes == len(body)


def test_repository_files_match_the_lock() -> None:
    locked = {name: value for name, value in read_lock().items() if "://" not in name}
    for name, value in locked.items():
        body = (ROOT / name).read_bytes()
        assert (hashlib.sha256(body).hexdigest(), len(body)) == value, name
    fonts = {path.relative_to(ROOT).as_posix() for path in FONTS.rglob("*") if path.is_file()}
    assert fonts <= set(locked)


def test_the_seed_gives_the_split() -> None:
    parts = {p.brand: p.part for p in load_products() if p.origin == "invented"}
    assert Counter(parts.values()) == {"dev": 8, "test": 16}
    assert parts == assign_parts([(label.brand, label.shape) for label in LABELS], 8)


def test_every_name_was_searched_for() -> None:
    names = load_names()
    assert {name.name for name in names if name.kept} == {label.brand for label in LABELS}
    for name in names:
        assert len(name.searches) >= (2 if name.kept else 1)
        assert name.found
    assert len({name.name for name in names}) == len(names)


def test_drawing_has_the_size_asked_for_and_repeats() -> None:
    label = next(label for label in LABELS if label.id == "hivernook")
    picture = draw_label(label, width=600)
    assert picture.size == (600, 148)
    assert picture.tobytes() == draw_label(label, width=600).tobytes()


def test_drawing_uses_the_bundled_fonts(tmp_path: Path) -> None:
    """Without its fonts the same label comes out different, so no system font stood in."""
    label = next(label for label in LABELS if label.id == "hivernook")
    svg = label.path().read_text(encoding="utf-8")
    other = svg.replace('font-family="Berkshire Swash"', 'font-family="Helvetica"')
    assert draw_label(label, 600, svg=other).tobytes() != draw_label(label, 600).tobytes()


def test_corners_of_a_box_label_are_empty() -> None:
    label = next(label for label in LABELS if label.shape == "box")
    picture = draw_label(label, width=300)
    assert [picture.getpixel((x, 0))[3] for x in (0, 299)] == [0, 0]


def test_names_are_sorted_out_by_case() -> None:
    ids = [label.id for label in LABELS]
    assert all(a != b for a, b in pairwise(sorted(ids)))
    assert ids == [label.brand.lower() for label in LABELS]
    assert INVENTED.is_dir()
