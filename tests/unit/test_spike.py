"""The legibility floors, the per-shot flag for review, the picture spread between repeated draws,
and the proof that scoring does not depend on the engine's picture. None of these need Blender."""

import numpy as np
from PIL import Image, ImageFilter

from render.render import FlatEngine, look, render
from render.scene import SIZE, Altered, Box, aim, load_scene, reference_shot
from render.spike import (
    ALIKE_WORST,
    CONTRAST_WORST,
    fingerprint,
    flag,
    legibility,
    spread,
    verdict,
)
from stillyourproduct.products import load_products

DEV = {p.id: p for p in load_products("dev") if p.origin == "invented"}
JAR = DEV["quincewick"]


class Patch:
    """A black box on the label, so a render has something to find and to score."""

    def __init__(self, box: tuple[float, float, float, float]) -> None:
        self.box = Box(*box)

    def apply(self, scene: object) -> Altered:
        texture = scene.texture.copy()  # type: ignore[attr-defined]
        mask = np.zeros(texture.shape[:2], dtype=bool)
        self.box.cover(mask)
        texture[mask] = 0
        return Altered(texture=texture, mesh=scene.mesh, changed=mask, boxes=(self.box,))  # type: ignore[attr-defined]


class Noise:
    """An engine whose picture is different every call. Scoring must take nothing from it."""

    name = "noise"

    def __init__(self) -> None:
        self.calls = 0

    def draw(self, scene: object, camera: object, shot: object) -> np.ndarray:
        self.calls += 1
        return np.random.default_rng(self.calls).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)

    def peak_memory(self) -> int:
        return 0


def test_flag_marks_a_shot_below_either_floor() -> None:
    assert flag(0.96, 0.541) is None  # the hardest judged shot reads, and is not flagged
    assert flag(0.99, 0.99) is None
    assert flag(0.99, CONTRAST_WORST - 0.01) is not None
    assert flag(ALIKE_WORST - 0.01, 0.99) is not None
    assert "contrast" in flag(0.99, 0.2)  # type: ignore[operator]
    assert "match" in flag(0.2, 0.99)  # type: ignore[operator]


def test_flag_never_passes_a_not_measurable_shot() -> None:
    """A flat patch can make legibility return NaN; a NaN must be flagged, never passed as good."""
    assert flag(float("nan"), 0.99) is not None
    assert flag(0.99, float("nan")) is not None
    assert flag(float("nan"), float("nan")) is not None


def _rows(*contrasts: float) -> list[dict[str, object]]:
    return [
        {
            "product": "pack",
            "shot": number,
            "seconds": 1.0,
            "with_scoring": 1.1,
            "alike": 0.98,
            "contrast": contrast,
            "flag": flag(0.98, contrast),
            "peak_gb": 1.5,
        }
        for number, contrast in enumerate(contrasts)
    ]


_PLACES = {"corner at 0": 0.5, "letter at 0": 0.1, "corner at 30": 0.7, "letter at 30": 0.1}
_REPEAT = {"exact_identical": True, "worst_raw_level_diff": 1, "worst_jpeg_level_diff": 12}


def test_a_below_floor_shot_fails_the_run_and_is_named() -> None:
    """The batch calls flag on every shot; one shot below a floor fails the run and is reported."""
    good = verdict(_rows(0.80, 0.76, 0.74), _PLACES, _REPEAT, 1.0)
    assert good["flagged"] == []
    assert good["limits_met"]["legible"] is True
    assert all(good["limits_met"].values())

    bad = verdict(_rows(0.80, 0.30, 0.74), _PLACES, _REPEAT, 1.0)
    assert bad["flagged"]  # the bad shot is named, not dropped
    assert any("shot 1" in line for line in bad["flagged"])
    assert bad["limits_met"]["legible"] is False
    assert not all(bad["limits_met"].values())  # so main() exits non-zero


def test_spread_counts_pixels_that_differ_by_more_than_two_levels() -> None:
    base = np.full((8, 8, 3), 100, np.uint8)
    assert spread([base, base.copy(), base.copy()]) == {
        "max_level_diff": 0,
        "share_over_2_levels": 0.0,
        "mean_level_diff": 0.0,
    }
    off = base.copy()
    off[0, 0] = 120  # one pixel differs by 20 levels
    off[1, 1] = 101  # one pixel differs by 1 level, under the two-level tolerance
    out = spread([base, off, base.copy()])
    assert out["max_level_diff"] == 20
    assert out["share_over_2_levels"] == round(1 / 64, 5)


def test_fingerprint_follows_the_mask_not_the_picture() -> None:
    spot = reference_shot(JAR)
    one = render(JAR, spot, Patch((0.4, 0.4, 0.6, 0.6)), engine=FlatEngine())
    two = render(JAR, spot, Patch((0.4, 0.4, 0.6, 0.6)), engine=Noise())
    assert one.sha256 != two.sha256  # the pictures differ
    assert fingerprint(one) == fingerprint(two)  # the answers for scoring do not


def test_scoring_is_identical_under_a_noisy_engine() -> None:
    spot = reference_shot(JAR)
    noise = Noise()
    runs = [render(JAR, spot, Patch((0.4, 0.4, 0.6, 0.6)), engine=noise) for _ in range(3)]
    assert len({r.sha256 for r in runs}) == 3  # every picture is different
    assert len({fingerprint(r) for r in runs}) == 1  # the mask, map, share and height are not


def test_the_floor_is_not_vacuous() -> None:
    """A sharp print passes; a badly softened one is flagged, so the floor means something."""
    scene, spot = load_scene(JAR), reference_shot(JAR)
    camera = aim(scene.mesh, spot)
    exact = FlatEngine().draw(scene, camera, spot, shaded=False)
    mask = look(scene.mesh, camera).mask
    assert flag(*legibility(exact, exact, mask)) is None
    blurred = np.asarray(Image.fromarray(exact).filter(ImageFilter.GaussianBlur(6)))
    alike, contrast = legibility(blurred, exact, mask)
    assert contrast < CONTRAST_WORST
    assert flag(alike, contrast) is not None
