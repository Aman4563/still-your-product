"""The scene, the shots and everything that is worked out without a heavy renderer."""

import io
import math

import numpy as np
import pytest
from PIL import Image, ImageFilter

from render.render import LEAST_AREA, LEAST_SHARE, FlatEngine, changed_share, look, point_on, render
from render.scene import (
    BACKDROPS,
    LIGHTS,
    SIZE,
    Altered,
    Camera,
    Letter,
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
from stillyourproduct.products import Product, load_products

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
    """A black patch on the label, given in parts of its width and height."""

    def __init__(self, left: float, top: float, right: float, bottom: float) -> None:
        self.box = (left, top, right, bottom)

    def apply(self, scene: Scene) -> Altered:
        texture = scene.texture.copy()
        height, width = texture.shape[:2]
        left, top, right, bottom = self.box
        mask = np.zeros((height, width), dtype=bool)
        mask[int(top * height) : int(bottom * height), int(left * width) : int(right * width)] = (
            True
        )
        texture[mask] = 0
        return Altered(texture=texture, mesh=scene.mesh, changed=mask)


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
        )


def test_the_map_covers_what_differs_and_nothing_else() -> None:
    spot = shot(JAR, turn=10, tilt=8)
    scene = load_scene(JAR)
    camera = aim(scene.mesh, spot)
    altered = Patch(0.46, 0.4, 0.54, 0.6).apply(scene)
    before = FlatEngine().draw(scene, camera, spot).astype(int)
    after = FlatEngine().draw(scene.with_change(altered), camera, spot).astype(int)
    differs = np.abs(before - after).max(axis=2) > 40
    result = render(JAR, spot, Patch(0.46, 0.4, 0.54, 0.6), engine=FlatEngine())
    assert differs.sum() > 1000
    assert (differs & ~result.changed).sum() <= 0.01 * differs.sum()
    assert result.changed.sum() <= 1.15 * differs.sum() + 400
    assert not (result.changed & ~result.mask).any()


def test_no_change_gives_an_empty_map() -> None:
    result = render(JAR, reference_shot(JAR), engine=FlatEngine())
    assert not result.changed.any()
    assert result.share is None
    assert result.mask.any()


def test_a_sliver_is_not_visible_enough() -> None:
    """All of a small mark may be in view and still be too little of the pack to count."""
    small = render(JAR, reference_shot(JAR), Patch(0.49, 0.45, 0.51, 0.52), engine=FlatEngine())
    large = render(JAR, reference_shot(JAR), Patch(0.42, 0.4, 0.58, 0.6), engine=FlatEngine())
    assert small.share is not None and small.share.of_reference > 0.95
    assert 0 < small.changed_area < LEAST_AREA
    assert not small.visible_enough
    assert large.changed_area > LEAST_AREA
    assert large.visible_enough


def test_a_change_that_turns_out_of_sight_is_not_visible_enough() -> None:
    patch = Patch(0.59, 0.1, 0.65, 0.9)
    assert render(JAR, shot(JAR, turn=20), patch, engine=FlatEngine()).visible_enough
    away = render(JAR, shot(JAR, turn=-25), patch, engine=FlatEngine())
    assert away.changed_area > LEAST_AREA
    assert away.share is not None and away.share.of_reference < LEAST_SHARE
    assert not away.visible_enough


def test_a_change_on_the_back_is_not_visible() -> None:
    result = render(JAR, reference_shot(JAR), Patch(0, 0.2, 0.08, 0.8), engine=FlatEngine())
    assert result.share is not None
    assert result.share.whole == 0
    assert not result.changed.any()


def test_a_change_on_the_front_is_visible_until_it_turns_past_sixty_degrees() -> None:
    """On a round pack 0.1 of the way round is 36 degrees."""
    scene = load_scene(JAR)
    patch = Patch(0.59, 0.3, 0.61, 0.7).apply(scene)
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
