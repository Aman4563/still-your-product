"""The known changes of a product: which there are, how each is made, and what is true of a picture.

docs/changes.md describes them.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from functools import cache
from types import ModuleType

import numpy as np

from render import invented, scanned
from render.render import LEAST_LETTER, RenderResult
from render.scene import Altered, Scene, Shot
from render.wording import Front, places
from stillyourproduct.products import SEED, Product
from stillyourproduct.types import CLEAR_FROM, Change, Kind, Size, Truth, Variant

RENDERER = "1"
"""Raise this whenever the code would draw a picture differently. It is part of a picture's name."""
KINDS: tuple[Kind, ...] = ("text", "logo", "colour", "shape")
SIZES: tuple[Size, ...] = (1, 2, 3, 4)
VARIANTS: tuple[Variant, ...] = (1, 2)
REGIONS: dict[Kind, str] = {"logo": "mark", "colour": "base", "shape": "pack"}
"""Each product has one of these. Words have a place of their own for each change."""
STRETCHES: dict[Size, float] = {1: 1.02, 2: 1.04, 3: 1.08, 4: 1.16}
"""How much taller the pack becomes."""
SHAM_MOST = 2
"""A sham may differ from the original by this many levels of 255 in each colour."""


def _maker(product: Product) -> ModuleType:
    return invented if product.origin == "invented" else scanned


def front(product: Product) -> Front:
    """The words on the front of a product that can change."""
    found: Front = _maker(product).front(product.id)
    return found


@cache
def changes(product: Product, seed: int = SEED) -> tuple[Change, ...]:
    """The 32 changes of a product: two of each size of each kind."""
    found = []
    for kind in KINDS:
        for size in SIZES:
            if kind == "text":
                regions = places(front(product), size, [seed, product.id])
            else:
                regions = (REGIONS[kind], REGIONS[kind])
            for variant, region in zip(VARIANTS, regions, strict=True):
                found.append(
                    Change(kind=kind, size=size, variant=variant, region=region, seed=seed)
                )
    return tuple(found)


def shams(product: Product, seed: int = SEED) -> tuple[Change, Change]:
    """Two pictures that go through all steps of a change and come out as before: one with all the
    words set again, one with the logo set again."""
    return (
        Change(kind="text", size=4, variant=1, region="all", seed=seed, sham=True),
        Change(kind="logo", size=1, variant=1, region=REGIONS["logo"], seed=seed, sham=True),
    )


def _narrowed(scene: Scene, made: Altered, change: Change) -> Altered:
    """The same change, with a map of just what differs. A sham keeps the map of what was worked on.

    Every change is checked here as it is made, whatever the product."""
    differs = (made.texture != scene.texture).any(axis=2)
    if (differs & ~made.changed).any():
        raise ValueError("the label changed outside the places that were to be changed")
    if change.sham:
        off = made.texture[differs].astype(int) - scene.texture[differs]
        if np.abs(off).max(initial=0) > SHAM_MOST:
            raise ValueError("a sham changed the label")
        return made
    if not differs.any():
        raise ValueError("the label came out as it was")
    return replace(made, changed=differs)


@dataclass(frozen=True)
class KnownChange:
    """A change of one product, in the form that ``render`` takes."""

    product: Product
    change: Change

    def apply(self, scene: Scene) -> Altered:
        change = self.change
        if change.kind != "shape":
            made = _maker(self.product).alter(self.product.id, change, scene)
            return _narrowed(scene, made, change)
        mesh = scene.mesh.stretched(1.0 if change.sham else STRETCHES[change.size])
        return Altered(scene.texture, mesh, np.ones(scene.texture.shape[:2], dtype=bool), None)


def picture_id(product: Product, change: Change | None, shot: Shot) -> str:
    """The name of a picture. Everything that decides how it looks is in it."""
    parts = {
        "renderer": RENDERER,
        "product": product.id,
        "source": product.source.sha256,
        "drawn from": _maker(product).fingerprint(product.id),
        "change": change.model_dump() if change else None,
        "shot": shot.model_dump(),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def truth(pair_id: str, change: Change | None, result: RenderResult) -> Truth:
    """What a scorer has to know about a picture. A checker must never see it."""
    share = result.share
    large = change is not None and not change.sham and change.size >= CLEAR_FROM[change.kind]
    read = change is None or change.kind != "text" or (result.letter_height or 0) >= LEAST_LETTER
    return Truth(
        pair_id=pair_id,
        change=change,
        share_of_reference=share.of_reference if share else None,
        share_of_whole=share.whole if share else None,
        changed_area=result.changed_area if change else None,
        box_area=result.box_area,
        letter_height=result.letter_height,
        clear=large and read and result.visible_enough,
    )
