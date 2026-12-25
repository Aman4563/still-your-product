"""A front that lies on several pieces of the texture is put together to one."""

import numpy as np
import pytest

from render.joined import join_front
from render.render import FlatEngine
from render.scene import Material, Mesh, Scene, aim, load_scene, reference_shot
from stillyourproduct.products import load_products

BOTTLE = next(p for p in load_products("dev") if p.id == "glimskog")


def board() -> tuple[Mesh, np.ndarray]:
    """A flat pack, 80 by 120 mm. Its two halves lie on different pieces of the texture, one of them
    upside down and shifted."""
    rng = np.random.default_rng(1)
    coarse = rng.integers(30, 226, (30, 20, 3))
    front = np.kron(coarse, np.ones((8, 8, 1))).astype(np.uint8)
    texture = np.full((520, 200, 3), 128, dtype=np.uint8)
    texture[4:244, 6:166] = front
    texture[256:496, 10:170] = front[::-1, ::-1]
    x, z = 0.04, 0.12
    corner = {"a": (6, 4), "b": (166, 4), "c": (166, 244), "d": (6, 244)}
    turned = {k: (10 + 160 - (u - 6), 256 + 240 - (v - 4)) for k, (u, v) in corner.items()}
    uv = [[corner[k] for k in "adc"], [turned[k] for k in "acb"]]
    mesh = Mesh(
        vertices=np.array(
            [[-x, 0, z], [x, 0, z], [x, 0, 0], [-x, 0, 0], [-x, 0.03, z], [x, 0.03, z]]
        ),
        faces=np.array([[0, 3, 2], [0, 2, 1], [0, 1, 5], [0, 5, 4]]),
        uv=np.array([*uv, uv[0], uv[0]]) / [200, 520],
        material=np.zeros(4, dtype=int),
        materials=(Material("paper"),),
    )
    return mesh, texture


def joined(mesh: Mesh, texture: np.ndarray, *, rolled: bool) -> Scene:
    uv, whole = join_front(mesh.vertices, mesh.faces, mesh.uv, texture, rolled=rolled)
    return Scene(Mesh(mesh.vertices, mesh.faces, uv, mesh.material, mesh.materials), whole)


def test_both_halves_of_a_board_come_to_lie_side_by_side() -> None:
    mesh, texture = board()
    scene = joined(mesh, texture, rolled=False)
    height, width = scene.texture.shape[:2]
    a, _d, c = scene.mesh.uv[0]
    assert scene.mesh.uv[1, 0] == pytest.approx(a) and scene.mesh.uv[1, 1] == pytest.approx(c)
    # Upright, at the size it had.
    wide, tall = (c - a) * [width, height]
    assert (wide, tall) == pytest.approx((160, 240), rel=0.01)
    left, top = np.rint(a * [width, height]).astype(int)
    piece = scene.texture[top : top + 240, left : left + 160].astype(int)
    assert np.abs(piece - texture[4:244, 6:166]).mean() < 1
    # The old pieces stay, for the other faces.
    assert (scene.texture[:520, :200] == texture).all()
    old = scene.mesh.uv[2:] * [width, height]
    assert old == pytest.approx(mesh.uv[2:] * [200, 520], abs=1e-6)


@pytest.mark.parametrize("rolled", [False, True], ids=["board", "bottle"])
def test_a_pack_looks_as_before(rolled: bool) -> None:
    if rolled:
        # The label twice, one above the other. Faces take turns, so that every edge is a cut.
        whole = load_scene(BOTTLE, width=1024)
        mesh, texture = whole.mesh, np.concatenate([whole.texture] * 2)
        uv = mesh.uv / [1, 2]
        uv[::2, :, 1] += 0.5
        mesh = Mesh(mesh.vertices, mesh.faces, uv, mesh.material, mesh.materials)
        faces = mesh.label_faces()
    else:
        mesh, texture = board()
        faces = np.array([True, True, False, False])
    scene, shot = joined(mesh, texture, rolled=rolled), reference_shot(BOTTLE)
    camera = aim(mesh, shot)
    before = FlatEngine().draw(Scene(mesh, texture), camera, shot).astype(int)
    after = FlatEngine().draw(scene, camera, shot).astype(int)
    assert np.abs(after - before).mean() < 0.5
    # On the front, every place of the pack has one place on the texture.
    spots: dict[tuple[float, ...], np.ndarray] = {}
    for face in np.flatnonzero(faces & (np.abs(mesh.normals[:, 0]) < 0.6)):
        if mesh.normals[face, 1] > 0:
            continue
        for vertex, place in zip(mesh.vertices[mesh.faces[face]], scene.mesh.uv[face], strict=True):
            assert spots.setdefault(tuple(vertex.round(6)), place) == pytest.approx(place, abs=1e-6)
    assert len(spots) > 3


@pytest.mark.parametrize("far", [0.002, 0.02], ids=["a fold", "the inside"])
def test_a_hidden_face_goes_along_only_close_behind_the_front(far: float) -> None:
    mesh, texture = board()
    behind = mesh.vertices[:4] + np.array([0, far, 0])
    both = Mesh(
        np.concatenate([mesh.vertices, behind]),
        np.concatenate([mesh.faces, [[6, 9, 8], [6, 8, 7]]]),
        np.concatenate([mesh.uv, mesh.uv[:2]]),
        np.zeros(6, dtype=int),
        mesh.materials,
    )
    scene = joined(both, texture, rolled=False)
    size = np.array(scene.texture.shape[1::-1])
    # The camera can see a little way behind an edge, where the print has to change as well.
    wanted = scene.mesh.uv[:2] * size if far < 0.01 else mesh.uv[:2] * [200, 520]
    assert scene.mesh.uv[4:] * size == pytest.approx(wanted, abs=1e-6)
    assert scene.mesh.uv[0] * size != pytest.approx(mesh.uv[0] * [200, 520], abs=1)


def test_a_crease_in_the_front_belongs_to_it() -> None:
    # One corner in the middle of the board stands out so far that all faces around it are steep.
    mesh, texture = board()
    x, z = (
        part.ravel() for part in np.meshgrid(np.linspace(-0.04, 0.04, 9), np.linspace(0.12, 0, 13))
    )
    y = np.where((np.abs(x) < 1e-6) & (np.abs(z - 0.06) < 1e-6), -0.04, 0)
    spots = np.stack([6 + 160 * (x + 0.04) / 0.08, 4 + 240 * (0.12 - z) / 0.12], axis=1) / [
        200,
        520,
    ]
    corner = np.arange(9 * 13).reshape(13, 9)
    a, b, c, d = corner[:-1, :-1], corner[:-1, 1:], corner[1:, 1:], corner[1:, :-1]
    faces = np.stack([np.stack([a, d, c], axis=-1), np.stack([a, c, b], axis=-1)]).reshape(-1, 3)
    # A steep face at the edge of the board isn't on its front.
    side = np.array([[0.04, 0, 0.06], [0.041, 0.02, 0.06], [0.041, 0.02, 0.08]])
    creased = Mesh(
        np.concatenate([np.stack([x, y, z], axis=1), side]),
        np.concatenate([faces, [[117, 118, 119]]]),
        np.concatenate([spots[faces], spots[faces[:1]]]),
        np.zeros(len(faces) + 1, dtype=int),
        mesh.materials,
    )
    steep = creased.normals[:, 1] > -0.35
    assert steep.sum() == 7
    scene = joined(creased, texture, rolled=False)
    down = scene.mesh.uv[..., 1].min(axis=1) * scene.texture.shape[0]
    assert (down[:-1] > 520).all()
    assert down[-1] < 520
    shot = reference_shot(BOTTLE)
    camera = aim(creased, shot)
    before = FlatEngine().draw(Scene(creased, texture), camera, shot).astype(int)
    after = FlatEngine().draw(scene, camera, shot).astype(int)
    assert np.abs(after - before).mean() < 1


def test_a_face_that_is_seen_in_part_belongs_to_the_front() -> None:
    # A small flap covers the middle of the lower half, but not all of it.
    mesh, texture = board()
    flap = np.array([[-0.03, -0.01, 0.07], [0.03, -0.01, 0.07], [0, -0.01, 0.01]])
    both = Mesh(
        np.concatenate([mesh.vertices, flap]),
        np.concatenate([mesh.faces, [[6, 8, 7]]]),
        np.concatenate([mesh.uv, mesh.uv[:1]]),
        np.zeros(5, dtype=int),
        mesh.materials,
    )
    scene = joined(both, texture, rolled=False)
    down = scene.mesh.uv[..., 1].min(axis=1) * scene.texture.shape[0]
    assert (down[[0, 1, 4]] > 520).all()
