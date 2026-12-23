"""The same checks of place and repetition, on the engine that draws the real pictures."""

from collections.abc import Iterator

import pytest

from render.blender import PYTHON, BlenderEngine
from render.render import render
from render.scene import camera_shots
from render.spike import check_places
from stillyourproduct.products import load_products

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(not PYTHON.exists(), reason="Blender isn't installed"),
]


@pytest.fixture(scope="module")
def engine() -> Iterator[BlenderEngine]:
    with BlenderEngine("raster") as running:
        yield running


def test_targets_are_where_they_belong(engine: BlenderEngine) -> None:
    for name, off in check_places(engine).items():
        assert off <= (2 if "corner" in name else 1), name


def test_same_shot_gives_the_same_bytes(engine: BlenderEngine) -> None:
    product = next(p for p in load_products("dev") if p.id == "quincewick")
    shot, other = camera_shots(product, 2)
    one = render(product, shot, engine=engine).sha256
    assert render(product, other, engine=engine).sha256 != one
    assert render(product, shot, engine=engine).sha256 == one
