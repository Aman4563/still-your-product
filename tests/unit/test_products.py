import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from stillyourproduct.products import (
    MOST_PER_BRAND,
    ROOT,
    assign_parts,
    load_exclusions,
    load_products,
)

LISTED = 339
"""Items of the dataset in the four categories that hold packaging."""


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "products", tmp_path / "products")
    shutil.copy(ROOT / "sources.lock", tmp_path)
    return tmp_path


def read(root: Path) -> Any:
    return json.loads((root / "products/products.json").read_text(encoding="utf-8"))


def write(root: Path, data: Any) -> None:
    """Save a changed list and lock it, so that a check other than the hash must catch it."""
    path = root / "products/products.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    body = path.read_bytes()
    lock = root / "sources.lock"
    lines = lock.read_text().splitlines()
    lines = [line for line in lines if not line.endswith(" products/products.json")]
    lines.append(f"{hashlib.sha256(body).hexdigest()} {len(body)} products/products.json")
    lock.write_text("\n".join(lines) + "\n")


def test_counts() -> None:
    scanned = [p for p in load_products() if p.origin == "scanned"]
    assert len(scanned) == 42
    assert Counter(p.part for p in scanned) == {"dev": 14, "test": 28}
    assert [p for p in load_products("dev") if p.part != "dev"] == []
    assert len(load_products("dev")) + len(load_products("test")) == len(load_products())


def test_brands() -> None:
    dev = {p.brand for p in load_products("dev")}
    test = {p.brand for p in load_products("test")}
    assert not dev & test
    assert max(Counter(p.brand for p in load_products()).values()) <= MOST_PER_BRAND


def test_the_locked_split_is_the_one_the_seed_gives() -> None:
    products = [p for p in load_products() if p.origin == "scanned"]
    assert assign_parts([(p.brand, p.shape) for p in products], 14) == {
        p.brand: p.part for p in products
    }


def test_every_listed_item_is_chosen_or_left_out_once() -> None:
    chosen = {p.id for p in load_products() if p.origin == "scanned"}
    left_out = [e.id for e in load_exclusions()]
    assert len(left_out) == len(set(left_out))
    assert not chosen & set(left_out)
    assert len(chosen) + len(left_out) == LISTED


def test_unchanged_copy_loads(copy: Path) -> None:
    write(copy, read(copy))
    assert len(load_products(root=copy)) == 42 + 24


@pytest.mark.parametrize("field", ["licence", "credit", "sha256", "bytes", "link", "read_on"])
def test_missing_source_field_fails(copy: Path, field: str) -> None:
    data = read(copy)
    del data[0]["source"][field]
    write(copy, data)
    with pytest.raises(ValueError, match=field):
        load_products(root=copy)


@pytest.mark.parametrize("field", ["licence", "credit", "sha256"])
def test_empty_source_field_fails(copy: Path, field: str) -> None:
    data = read(copy)
    data[0]["source"][field] = ""
    write(copy, data)
    with pytest.raises(ValueError, match=field):
        load_products(root=copy)


@pytest.mark.parametrize("name", ["products/products.json", "products/exclusions.json"])
def test_changed_list_fails(copy: Path, name: str) -> None:
    path = copy / name
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        load_products(root=copy)


def test_source_that_differs_from_the_lock_fails(copy: Path) -> None:
    data = read(copy)
    data[0]["source"]["sha256"] = "0" * 64
    write(copy, data)
    with pytest.raises(ValueError, match="lock"):
        load_products(root=copy)


def test_changed_label_fails(copy: Path) -> None:
    label = next((copy / "products/invented").glob("*.svg"))
    label.write_text(label.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        load_products(root=copy)


def test_excluded_item_fails(copy: Path) -> None:
    data = read(copy)
    data[0]["id"] = load_exclusions(copy)[0].id
    write(copy, data)
    with pytest.raises(ValueError, match="left out"):
        load_products(root=copy)


def test_brand_in_both_parts_fails(copy: Path) -> None:
    data = read(copy)
    data[0]["part"] = "test" if data[0]["part"] == "dev" else "dev"
    data[1]["brand"] = data[0]["brand"]
    data[1]["part"] = "test" if data[0]["part"] == "dev" else "dev"
    write(copy, data)
    with pytest.raises(ValueError, match="both parts"):
        load_products(root=copy)


def test_fifth_product_of_a_brand_fails(copy: Path) -> None:
    data = read(copy)
    for product in data[:5]:
        product["brand"] = "One"
        product["part"] = "test"
    write(copy, data)
    with pytest.raises(ValueError, match="more than 4"):
        load_products(root=copy)


def test_a_doubtful_exclusion_says_so() -> None:
    notes = {e.id: e.note for e in load_exclusions() if e.note}
    assert notes["Hasbro_Trivial_Pursuit_Family_Edition_Game"] == (
        "possible, too blurred to rule out"
    )


def test_repeated_id_fails(copy: Path) -> None:
    data = read(copy)
    data.append(data[0])
    write(copy, data)
    with pytest.raises(ValueError, match="twice"):
        load_products(root=copy)


def test_split_is_exact_and_repeatable() -> None:
    items = [(f"brand {n % 9}", "box") for n in range(30)]
    parts = assign_parts(items, 10)
    assert parts == assign_parts(list(reversed(items)), 10)
    assert sum(parts[brand] == "dev" for brand, _ in items) == 10


def test_split_puts_a_shape_with_two_brands_in_both_parts() -> None:
    items = [(f"box {n}", "box") for n in range(10)] + [("a", "can"), ("b", "can")]
    parts = assign_parts(items, 4)
    assert {parts["a"], parts["b"]} == {"dev", "test"}


def test_impossible_split_fails() -> None:
    with pytest.raises(ValueError, match="no split"):
        assign_parts([("a", "box")] * 4 + [("b", "box")] * 4, 3)
