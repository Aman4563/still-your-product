"""The scene, the shots and everything that is worked out without a heavy renderer."""

import io
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageFilter

from render import blender
from render import render as rendering
from render.render import (
    LEAST_AREA,
    LEAST_SHARE,
    FlatEngine,
    changed_share,
    letter_height,
    look,
    point_on,
    render,
)
from render.scene import (
    BACKDROPS,
    LIGHTS,
    SIZE,
    Altered,
    Box,
    Camera,
    Letter,
    Outline,
    Scene,
    Shot,
    aim,
    camera_shots,
    load_scene,
    reference_shot,
)
from render.spike import legibility
from render.targets import checkerboard, letter_bar, measured_bar, nearest_corner
from stillyourproduct.labels import load_labels
from stillyourproduct.products import ROOT, Product, load_products

DEV = {p.id: p for p in load_products("dev") if p.origin == "invented"}
BOX = DEV["wattlerook"]
JAR = DEV["quincewick"]
each_shape = pytest.mark.parametrize(
    "product",
    [DEV[i] for i in ("wattlerook", "glimskog", "quincewick", "popplewyn", "sorrelaine")],
    ids=lambda product: product.shape,
)


def shot(product: Product, **values: float) -> Shot:
    base = reference_shot(product).model_dump()
    return Shot.model_validate(base | values)


def by_hand(camera_turn: float, point: tuple[float, float, float], camera: Camera) -> list[float]:
    """Project a point with plain trigonometry, for a camera without tilt."""
    turn = math.radians(camera_turn)
    x, y, z = (a - b for a, b in zip(point, camera.target, strict=True))
    right = x * math.cos(turn) + y * math.sin(turn)
    away = camera.distance - x * math.sin(turn) + y * math.cos(turn)
    return [SIZE / 2 + camera.focal * right / away, SIZE / 2 - camera.focal * z / away]


# Shots


def test_shots_stay_inside_the_limits_and_repeat() -> None:
    shots = camera_shots(BOX, 300)
    assert shots == camera_shots(BOX, 300)
    assert shots != camera_shots(JAR, 300)
    assert all(-30 <= s.turn <= 30 and 0 <= s.tilt <= 20 for s in shots)
    assert all(0.45 <= s.scale <= 0.75 and 70 <= s.jpeg_quality <= 95 for s in shots)
    assert {s.light for s in shots} == set(LIGHTS)
    assert {s.backdrop for s in shots} == set(BACKDROPS)
    assert min(s.turn for s in shots) < -25 and max(s.turn for s in shots) > 25


def test_a_new_attempt_changes_one_shot_only() -> None:
    """A shot that hides a change is drawn again, and the other shots stay as they are."""
    again = camera_shots(BOX, 12, attempts={3: 1})
    differ = [
        i
        for i, pair in enumerate(zip(again, camera_shots(BOX, 12), strict=True))
        if pair[0] != pair[1]
    ]
    assert differ == [3]


def test_the_reference_is_front_on_and_neutral() -> None:
    reference = reference_shot(BOX)
    assert (reference.turn, reference.tilt) == (0, 0)
    assert (reference.light, reference.backdrop) == ("studio", "plain")


# Geometry


@each_shape
def test_pack_has_its_stated_size_and_stands_on_the_floor(product: Product) -> None:
    label = next(label for label in load_labels() if label.id == product.id)
    vertices = load_scene(product).mesh.vertices
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    assert low[2] == pytest.approx(0, abs=1e-9)
    assert high[2] == pytest.approx(label.size["height"] / 1000, rel=1e-6)
    width = label.size.get("width") or label.size.get("diameter") or label.size["flat_width"]
    assert high[0] - low[0] == pytest.approx(width / 1000, rel=0.01)


@each_shape
def test_label_keeps_its_area(product: Product) -> None:
    """The printed label is neither stretched nor squeezed when it goes around the pack."""
    scene = load_scene(product)
    label = scene.mesh.label_faces()
    corners = scene.mesh.vertices[scene.mesh.faces[label]]
    area = (
        np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        / 2
    )
    size = next(item for item in load_labels() if item.id == product.id).size
    if product.shape == "box":
        flat = size["height"] * (size["width"] + 2 * size["depth"])
        flat += size["width"] * size["depth"]
    else:
        around = 2 * size["flat_width"] if "flat_width" in size else math.pi * size["diameter"]
        flat = around * size["label_height"]
    assert area.sum() * 1e6 == pytest.approx(flat, rel=0.02)


@each_shape
def test_faces_look_outwards(product: Product) -> None:
    mesh = load_scene(product).mesh
    corners = mesh.vertices[mesh.faces]
    volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    assert volume > 0


@each_shape
@pytest.mark.parametrize("scale", [0.45, 0.75])
def test_scale_is_the_height_in_the_picture(product: Product, scale: float) -> None:
    scene = load_scene(product)
    camera = aim(scene.mesh, shot(product, scale=scale, turn=20, tilt=15))
    rows = np.flatnonzero(look(scene.mesh, camera).mask.any(axis=1))
    assert (rows[-1] - rows[0] + 1) / SIZE == pytest.approx(scale, abs=0.004)


@pytest.mark.parametrize("turn", [0, 30])
def test_camera_agrees_with_plain_trigonometry(turn: float) -> None:
    mesh = load_scene(BOX).mesh
    camera = aim(mesh, shot(BOX, turn=turn))
    point = (0.02, -0.033, 0.09)
    found, _ = camera.project(np.array([point]))
    assert found[0] == pytest.approx(by_hand(turn, point, camera), abs=1e-6)


# Pictures of test targets


@pytest.mark.parametrize("turn", [0, 30])
def test_checkerboard_corners(turn: float) -> None:
    target = checkerboard()
    camera = aim(target.scene.mesh, target.shot(turn))
    picture = FlatEngine().draw(target.scene, camera, target.shot(turn))
    for point in target.corners:
        expected = by_hand(turn, point, camera)
        found = nearest_corner(picture, expected)
        assert math.dist(found, expected) <= 2


@pytest.mark.parametrize("turn", [0, 30])
def test_letter_height(turn: float) -> None:
    target = letter_bar()
    result = render(target.product, target.shot(turn), scene=target.scene, engine=FlatEngine())
    assert result.letter_height is not None
    assert target.scene.letter is not None
    camera = aim(target.scene.mesh, target.shot(turn))
    middle = point_on(target.scene.mesh, target.scene.letter.u, target.scene.letter.top)
    column = float(camera.project(middle)[0][0])
    assert abs(measured_bar(result.image(), column) - result.letter_height) <= 1


def test_same_shot_gives_the_same_bytes() -> None:
    spot = camera_shots(JAR, 1)[0]
    one, two = (render(JAR, spot, engine=FlatEngine()) for _ in range(2))
    assert one.picture == two.picture
    assert one.sha256 == two.sha256
    with Image.open(io.BytesIO(one.picture)) as picture:
        assert (picture.size, picture.format) == ((SIZE, SIZE), "JPEG")


# Changes


class Patch:
    """Black patches on the label. Each is a box, of which the patch fills a part of the height."""

    def __init__(self, *boxes: tuple[float, float, float, float], filled: float = 1) -> None:
        self.boxes = tuple(Box(*box) for box in boxes)
        self.filled = filled

    def apply(self, scene: Scene) -> Altered:
        texture = scene.texture.copy()
        mask = np.zeros(texture.shape[:2], dtype=bool)
        for box in self.boxes:
            bottom = box.top + (box.bottom - box.top) * self.filled
            Box(box.left, box.top, box.right, bottom).cover(mask)
        texture[mask] = 0
        return Altered(texture=texture, mesh=scene.mesh, changed=mask, boxes=self.boxes)


class Stretch:
    def __init__(self, share: float) -> None:
        self.share = share

    def apply(self, scene: Scene) -> Altered:
        mesh = scene.mesh.stretched(1 + self.share)
        shape = scene.texture.shape[:2]
        return Altered(
            texture=scene.texture,
            mesh=mesh,
            changed=np.ones(shape, dtype=bool),
            boxes=None,
        )


def test_the_map_covers_what_differs_and_nothing_else() -> None:
    spot = shot(JAR, turn=10, tilt=8)
    scene = load_scene(JAR)
    camera = aim(scene.mesh, spot)
    altered = Patch((0.46, 0.4, 0.54, 0.6)).apply(scene)
    before = FlatEngine().draw(scene, camera, spot).astype(int)
    after = FlatEngine().draw(scene.with_change(altered), camera, spot).astype(int)
    differs = np.abs(before - after).max(axis=2) > 40
    result = render(JAR, spot, Patch((0.46, 0.4, 0.54, 0.6)), engine=FlatEngine())
    assert differs.sum() > 1000
    assert (differs & ~result.changed).sum() <= 0.01 * differs.sum()
    assert result.changed.sum() <= 1.15 * differs.sum() + 400
    assert not (result.changed & ~result.mask).any()


def test_no_change_gives_an_empty_map() -> None:
    result = render(JAR, reference_shot(JAR), engine=FlatEngine())
    assert not result.changed.any()
    assert result.share is None
    assert result.mask.any()


def test_identical_geometry_gives_an_identical_mask() -> None:
    """A reference render and a sham that changes only the texture share the pack's geometry, so the
    ground-truth mask a later checker relies on must be pixel-identical, however it was made."""
    spot = reference_shot(JAR)
    plain = render(JAR, spot, engine=FlatEngine())
    sham = render(JAR, spot, Patch((0.4, 0.4, 0.6, 0.6)), engine=FlatEngine())
    assert sham.changed.any()  # the sham really is a change, scored the altered way
    assert (plain.mask == sham.mask).all()


def test_the_box_counts_for_words_and_logos() -> None:
    """Thin letters change few pixels. The box around them says how large the word is."""
    box = (0.42, 0.4, 0.58, 0.6)
    thin = render(JAR, reference_shot(JAR), Patch(box, filled=0.1), engine=FlatEngine())
    full = render(JAR, reference_shot(JAR), Patch(box), engine=FlatEngine())
    assert thin.box_area == full.box_area
    assert full.box_area == pytest.approx(full.changed_area, rel=0.01)
    assert thin.changed_area < LEAST_AREA < full.changed_area
    assert thin.visible_enough


def test_small_spots_far_apart_are_added_up_and_stay_small() -> None:
    one, two = (0.42, 0.2, 0.43, 0.26), (0.57, 0.8, 0.58, 0.86)
    each = [render(JAR, reference_shot(JAR), Patch(b), engine=FlatEngine()) for b in (one, two)]
    both = render(JAR, reference_shot(JAR), Patch(one, two), engine=FlatEngine())
    assert both.box_area == pytest.approx(sum(r.box_area or 0 for r in each), rel=0.01)
    assert both.box_area is not None and both.box_area < LEAST_AREA
    assert both.share is not None and both.share.of_reference > 0.95
    assert not both.visible_enough


def test_a_box_must_hold_the_whole_change() -> None:
    altered = Patch((0.4, 0.4, 0.6, 0.6)).apply(load_scene(JAR))
    wrong = replace(altered, boxes=(Box(0.4, 0.4, 0.5, 0.6),))

    class Wrong:
        def apply(self, scene: Scene) -> Altered:
            return wrong

    with pytest.raises(ValueError, match="outside"):
        render(JAR, reference_shot(JAR), Wrong(), engine=FlatEngine())


def test_scattered_light_may_reach_out_of_the_boxes_but_no_print() -> None:
    patch = Patch((0.46, 0.4, 0.54, 0.6))

    class Shining:
        def __init__(self, *, told: bool) -> None:
            self.told = told

        def apply(self, scene: Scene) -> Altered:
            altered = patch.apply(scene)
            around = np.zeros_like(altered.changed)
            Box(0.45, 0.38, 0.55, 0.62).cover(around)
            light = around & ~altered.changed
            altered.texture[light] -= np.minimum(altered.texture[light], 2)
            return replace(altered, changed=around, light=light if self.told else None)

    spot = reference_shot(JAR)
    plain, shining = (
        render(JAR, spot, c, engine=FlatEngine()) for c in (patch, Shining(told=True))
    )
    assert shining.changed_area > plain.changed_area
    assert shining.box_area == plain.box_area
    with pytest.raises(ValueError, match="outside"):
        render(JAR, spot, Shining(told=False), engine=FlatEngine())


def test_an_outline_holds_turned_print() -> None:
    """Print can lie at any angle on the texture of a scan. A box around it would be too large."""
    area = np.zeros((200, 400), dtype=bool)
    Outline(((0.25, 0.2), (0.45, 0.6), (0.4, 0.7), (0.2, 0.3))).cover(area)
    assert area[90, 130] and not area[50, 160] and not area[130, 90]
    # It rounds outwards: every pixel that it touches counts.
    square = np.zeros((10, 10), dtype=bool)
    Outline(((0.21, 0.21), (0.39, 0.21), (0.39, 0.39), (0.21, 0.39))).cover(square)
    assert square.sum() == 4 and square[2:4, 2:4].all()


def test_outlines_count_like_boxes() -> None:
    left, top, right, bottom = 0.42, 0.4, 0.58, 0.6
    altered = Patch((left, top, right, bottom)).apply(load_scene(JAR))
    corners = ((left, top), (right, top), (right, bottom), (left, bottom))

    class Outlined:
        def apply(self, scene: Scene) -> Altered:
            return replace(altered, boxes=(Outline(corners),))

    boxed = render(JAR, reference_shot(JAR), Patch((left, top, right, bottom)), engine=FlatEngine())
    outlined = render(JAR, reference_shot(JAR), Outlined(), engine=FlatEngine())
    assert outlined.box_area == pytest.approx(boxed.box_area, rel=0.01)


def test_a_change_can_name_its_own_letter() -> None:
    """The height that counts is that of the words that changed, not of the product's name."""
    letter = Letter(u=0.5, top=0.4, bottom=0.6)

    class Named:
        def apply(self, scene: Scene) -> Altered:
            return replace(Patch((0.4, 0.4, 0.6, 0.6)).apply(scene), letter=letter)

    plain = render(JAR, reference_shot(JAR), engine=FlatEngine())
    named = render(JAR, reference_shot(JAR), Named(), engine=FlatEngine())
    asked = render(JAR, reference_shot(JAR), engine=FlatEngine(), letter=letter)
    assert plain.letter_height is not None and named.letter_height is not None
    assert named.letter_height > 1.5 * plain.letter_height
    assert named.letter_height == asked.letter_height


def test_a_letter_can_lie_on_its_side() -> None:
    """On a scan's texture the top and the bottom of a letter needn't be above each other."""
    scene = load_scene(BOX)
    camera = aim(scene.mesh, reference_shot(BOX))
    upright = letter_height(scene.mesh, camera, Letter(u=0.5, top=0.5, bottom=0.6))
    across, down = 198, 182
    lying = Letter(u=0.5, top=0.5, bottom=0.5, lean=0.1 * down / across)
    assert letter_height(scene.mesh, camera, lying) == pytest.approx(upright, rel=0.001)


def test_shape_counts_as_it_is() -> None:
    taller = render(BOX, reference_shot(BOX), Stretch(0.08), engine=FlatEngine())
    assert taller.box_area is None
    assert taller.changed_area > 0.9
    assert taller.visible_enough


def test_a_change_that_turns_out_of_sight_is_not_visible_enough() -> None:
    patch = Patch((0.59, 0.1, 0.65, 0.9))
    assert render(JAR, shot(JAR, turn=20), patch, engine=FlatEngine()).visible_enough
    away = render(JAR, shot(JAR, turn=-15), patch, engine=FlatEngine())
    assert away.box_area is not None and away.box_area > LEAST_AREA
    assert away.share is not None and away.share.of_reference < LEAST_SHARE
    assert not away.visible_enough


def test_a_change_on_the_back_is_not_visible() -> None:
    result = render(JAR, reference_shot(JAR), Patch((0, 0.2, 0.08, 0.8)), engine=FlatEngine())
    assert result.share is not None
    assert result.share.whole == 0
    assert not result.changed.any()


def test_a_change_on_the_front_is_visible_until_it_turns_past_sixty_degrees() -> None:
    """On a round pack 0.1 of the way round is 36 degrees."""
    scene = load_scene(JAR)
    patch = Patch((0.59, 0.3, 0.61, 0.7)).apply(scene)
    shares = [
        changed_share(scene.mesh, patch.changed, aim(scene.mesh, shot(JAR, turn=turn))).whole
        for turn in (30, 0, -15, -30)
    ]
    assert shares[:3] == pytest.approx([1, 1, 1], abs=0.05)
    assert shares[3] == pytest.approx(0, abs=0.05)


def test_half_a_label_is_half_visible() -> None:
    """All round a jar only a third can be seen at under 60 degrees from straight ahead."""
    scene = load_scene(JAR)
    everything = np.ones(scene.texture.shape[:2], dtype=bool)
    share = changed_share(scene.mesh, everything, aim(scene.mesh, reference_shot(JAR)))
    assert share.whole == pytest.approx(1 / 3, abs=0.03)
    assert share.of_reference == pytest.approx(1, abs=0.001)


def test_a_change_that_is_all_in_view_is_seen_in_full_and_never_more() -> None:
    """The sum of the parts that are seen can come out a little above the sum of all parts."""
    mesh = load_scene(BOX, width=512).mesh
    camera, numbers = aim(mesh, reference_shot(BOX)), np.random.default_rng(1)
    for _ in range(8):
        share = changed_share(mesh, numbers.random((256, 256)) < 0.3, camera)
        assert 0 < share.whole <= 1 and 1 - 1e-9 < share.of_reference <= 1


def test_what_a_view_shows_is_worked_out_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pictures that differ in their print alone show the same places of the pack. To find out
    which takes long."""
    scene, spot, filled = load_scene(JAR, width=512), shot(JAR, turn=7), []
    real = rendering._fill

    def fill(*parts: Any) -> Any:
        filled.append(parts)
        return real(*parts)

    def seen(change: Any, view: Shot = spot) -> tuple[Any, ...]:
        told = render(JAR, view, change, engine=FlatEngine(), scene=scene)
        parts = told.share, told.changed_area, told.changed.tobytes(), told.mask.tobytes()
        return (*parts, told.sha256)

    monkeypatch.setattr(rendering, "_fill", fill)
    high, low = Patch((0.45, 0.2, 0.55, 0.4)), Patch((0.5, 0.5, 0.6, 0.7))
    found = [seen(high)]
    needed = len(filled)
    assert needed > 0
    found += [seen(low), seen(high)]
    assert len(filled) == needed
    assert found[0] == found[2] != found[1]
    for change, view in ((Stretch(0.08), spot), (low, shot(JAR, turn=8))):
        before = len(filled)
        assert seen(change, view) not in found
        assert len(filled) > before
    # Nothing of another view or another shape is left in it.
    assert seen(high) == found[0]


def test_the_camera_does_not_follow_a_stretch() -> None:
    """The changed picture keeps the camera of the unchanged one, so the pack comes out taller."""
    spot = shot(BOX, scale=0.6)
    plain = render(BOX, spot, engine=FlatEngine())
    taller = render(BOX, spot, Stretch(0.08), engine=FlatEngine())
    heights = [np.ptp(np.flatnonzero(r.mask.any(axis=1))) + 1 for r in (plain, taller)]
    assert heights[1] / heights[0] == pytest.approx(1.08, abs=0.005)
    assert (taller.changed == (taller.mask | plain.mask)).all()


def test_letter_height_is_told_for_every_shot_even_when_small() -> None:
    small = render(DEV["sorrelaine"], shot(DEV["sorrelaine"], scale=0.45), engine=FlatEngine())
    assert small.letter_height is not None
    assert 0 < small.letter_height < 20
    given = Letter(u=0.5, top=0.4, bottom=0.6)
    result = render(BOX, shot(BOX), engine=FlatEngine(), letter=given)
    assert result.letter_height is not None and result.letter_height > 50


def test_legibility_notices_blur_but_not_light() -> None:
    """The measure used to compare engines: 1 for the same print, lower when it gets soft."""
    scene, spot = load_scene(BOX), shot(BOX, scale=0.75)
    camera = aim(scene.mesh, spot)
    exact = FlatEngine().draw(scene, camera, spot, shaded=False)
    mask = look(scene.mesh, camera).mask
    darker = (exact * 0.75).astype(np.uint8)
    blurred = np.asarray(Image.fromarray(exact).filter(ImageFilter.GaussianBlur(2.5)))
    alike, contrast = legibility(darker, exact, mask)
    assert alike > 0.97 and contrast > 0.85
    alike, contrast = legibility(blurred, exact, mask)
    assert alike < 0.9 or contrast < 0.8


def test_bar_height_is_steady_under_blur_and_a_gradient() -> None:
    """The measure must hold when a render softens edges in linear light and lights unevenly."""

    def to_linear(c: object) -> object:
        c = np.asarray(c) / 255
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    top, bottom = 400, 480
    srgb = np.full(SIZE, 235.0)
    srgb[top:bottom] = 15.0
    srgb *= np.linspace(1.0, 0.75, SIZE)  # darker towards the bottom
    k = np.exp(-0.5 * (np.arange(-10, 11) / 2.5) ** 2)
    k /= k.sum()
    linear = np.convolve(to_linear(srgb), k, mode="same")  # a renderer blurs in linear light
    back = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055) * 255
    picture = np.repeat(np.repeat(np.clip(back, 0, 255)[:, None], SIZE, 1)[:, :, None], 3, 2)
    picture = picture.astype(np.uint8)
    assert abs(measured_bar(picture, SIZE / 2) - (bottom - top)) <= 1
    # Summing the darkness in sRGB, not linear light, would read the soft bar short.
    column = picture[:, SIZE // 2 - 4 : SIZE // 2 + 4].astype(float).mean(axis=(1, 2))
    centre = SIZE // 5 + int(np.argmin(column[SIZE // 5 : SIZE * 4 // 5]))
    half = (column[centre] + column.max()) / 2
    short = float((column < half).sum())
    assert short < (bottom - top) - 1


# On the way to Blender

STAND_IN = """
import json, sys
from pathlib import Path
for line in sys.stdin:
    job = json.loads(line)
    texture = Path(job["texture"])
    Path({seen!r}).write_text(f"{{texture}}\\n{{texture.is_file()}}\\n{{job['output']}}")
    Path(job["output"]).write_bytes(texture.read_bytes())
    print(json.dumps({{"peak_memory": 1}}), flush=True)
"""


def test_a_changed_texture_stays_in_the_cache_on_its_way_to_blender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker, seen = tmp_path / "worker.py", tmp_path / "seen.txt"
    worker.write_text(STAND_IN.format(seen=str(seen)), encoding="utf-8")
    monkeypatch.setattr(blender, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(blender, "WORKER", worker)
    scene = load_scene(BOX, width=256)
    wanted = reference_shot(BOX)
    with blender.BlenderEngine("raster") as engine:
        drawn = engine.draw(scene, aim(scene.mesh, wanted), wanted)
    assert np.array_equal(drawn, scene.texture)
    texture, was_there, output = seen.read_text(encoding="utf-8").splitlines()
    assert was_there == "True"
    for place in (Path(texture), Path(output)):
        assert place.is_relative_to(ROOT / ".cache")
        # Nothing is left behind.
        assert not place.parent.exists()
