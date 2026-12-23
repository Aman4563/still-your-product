"""The products of the test: which ones, where each came from, and which part each belongs to."""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from datetime import date
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261223
MOST_PER_BRAND = 4

Part = Literal["dev", "test"]
Shape = Literal["box", "bottle", "jar", "can", "tube"]
Text = Annotated[str, Field(min_length=1)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(Model):
    """Where a file came from, under what terms, and what it must be byte for byte."""

    link: str = Field(pattern=r"^(https://|products/invented/)")
    """A web address, or the path of the label in this repository for an invented product."""
    licence: Text
    credit: Text
    sha256: Sha256
    bytes: int = Field(gt=0)
    read_on: date
    """When the item's page and terms were read. For an invented product, the day it was drawn."""


class Product(Model):
    id: str = Field(pattern=r"^\w+$")
    """For a scanned product, the item's name in the dataset."""
    origin: Literal["invented", "scanned"]
    brand: Text
    """The house brand, read from the pack. Lines of one house count as one brand.

    Packs of one brand aren't independent: group by this field when working out uncertainty."""
    shape: Shape
    part: Part
    source: Source


class Exclusion(Model):
    """An item that was looked at and left out. The reasons are explained in docs/CREDITS.md."""

    id: str = Field(pattern=r"^\w+$")
    reason: Literal[
        "person", "medicine", "intimate", "no_label", "unreadable", "duplicate", "shape", "spare"
    ]
    note: Text | None = None
    """What was in doubt, when the reason isn't certain."""


def read_lock(root: Path = ROOT) -> dict[str, tuple[str, int]]:
    """The SHA-256 and size of every locked file, by link or by path in the repository."""
    locked = {}
    for line in (root / "sources.lock").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            digest, size, name = line.split(" ", 2)
            locked[name] = (digest, int(size))
    return locked


def _read_locked(root: Path, name: str) -> bytes:
    body = (root / name).read_bytes()
    if read_lock(root).get(name) != (hashlib.sha256(body).hexdigest(), len(body)):
        raise ValueError(f"{name} has changed since it was locked")
    return body


def load_exclusions(root: Path = ROOT) -> list[Exclusion]:
    body = _read_locked(root, "products/exclusions.json")
    return TypeAdapter(list[Exclusion]).validate_json(body)


def load_products(part: Part | None = None, *, root: Path = ROOT) -> list[Product]:
    """The locked products, or one part of them. Fail if the list breaks a rule of the test."""
    products = TypeAdapter(list[Product]).validate_json(
        _read_locked(root, "products/products.json")
    )
    left_out = {exclusion.id for exclusion in load_exclusions(root)}
    locked = read_lock(root)
    for product in products:
        if product.id in left_out:
            raise ValueError(f"{product.id} was left out")
        if locked.get(product.source.link) != (product.source.sha256, product.source.bytes):
            raise ValueError(f"the source of {product.id} differs from the lock file")
        if product.origin == "invented":
            _read_locked(root, product.source.link)
    if len({product.id for product in products}) != len(products):
        raise ValueError("a product is listed twice")
    for brand, count in Counter(product.brand for product in products).items():
        if count > MOST_PER_BRAND:
            raise ValueError(f"{brand} has more than {MOST_PER_BRAND} products")
        if len({product.part for product in products if product.brand == brand}) > 1:
            raise ValueError(f"{brand} is in both parts")
    return [product for product in products if part in (None, product.part)]


def _place(seed: int, attempt: int, brand: str) -> bytes:
    return hashlib.sha256(json.dumps([seed, attempt, brand]).encode()).digest()


def assign_parts(items: Sequence[tuple[str, str]], dev: int, seed: int = SEED) -> dict[str, Part]:
    """Give each brand a part, so that exactly ``dev`` of the (brand, shape) items are development.

    Brands are put in an order set by the seed and taken for development while they still fit. If
    that misses the number, or leaves a shape that two or more brands have out of either part, the
    next order is tried. A hash gives the order, so it is the same on every Python version.
    """
    sizes = Counter(brand for brand, _ in items)
    owners: dict[str, set[str]] = {}
    for brand, shape in items:
        owners.setdefault(shape, set()).add(brand)
    shared = [brands for brands in owners.values() if len(brands) > 1]
    for attempt in range(10_000):
        order = sorted(sizes, key=partial(_place, seed, attempt))
        chosen: set[str] = set()
        for brand in order:
            if sum(sizes[b] for b in chosen) + sizes[brand] <= dev:
                chosen.add(brand)
        if sum(sizes[b] for b in chosen) == dev and all(
            brands & chosen and brands - chosen for brands in shared
        ):
            return {brand: "dev" if brand in chosen else "test" for brand in sizes}
    raise ValueError(f"no split of these brands has exactly {dev} development products")
