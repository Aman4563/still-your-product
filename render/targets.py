"""Test targets with known measurements, to check where an engine puts things."""

from dataclasses import dataclass

import numpy as np

from render.scene import SIZE, Bytes, Floats, Letter, Mesh, Scene, Shot, load_scene, reference_shot
from stillyourproduct.products import Product, load_products

SQUARE = 0.011
"""Side of a square of the checkerboard, in metres."""


@dataclass(frozen=True)
class Target:
    product: Product
    scene: Scene
    corners: list[tuple[float, float, float]]

    def shot(self, turn: float) -> Shot:
        return reference_shot(self.product).model_copy(update={"turn": turn})


def _pack() -> tuple[Product, Scene]:
    product = next(p for p in load_products("dev") if p.id == "wattlerook")
    return product, load_scene(product)


def _front(mesh: Mesh, texture: Bytes) -> tuple[slice, slice]:
    """The rows and columns of the texture that are the front of the pack."""
    rows, columns = texture.shape[:2]
    width, depth, height = np.ptp(mesh.vertices, axis=0)
    across, down = columns / (2 * depth + width), rows / (depth + height)
    return (
        slice(round(depth * down), rows),
        slice(round(depth * across), round((depth + width) * across)),
    )


def checkerboard() -> Target:
    """A box, 66 by 116 mm, whose front is a checkerboard with squares of 11 mm."""
    product, scene = _pack()
    texture = np.full_like(scene.texture, 235)
    rows, columns = _front(scene.mesh, texture)
    front = texture[rows, columns]
    width, _, height = np.ptp(scene.mesh.vertices, axis=0)
    x = ((np.arange(front.shape[1]) + 0.5) / front.shape[1] * width) // SQUARE
    y = ((np.arange(front.shape[0]) + 0.5) / front.shape[0] * height) // SQUARE
    front[(x + y[:, None]) % 2 == 1] = 20
    depth = np.ptp(scene.mesh.vertices[:, 1])
    corners: list[tuple[float, float, float]] = [
        (float(-width / 2 + i * SQUARE), float(-depth / 2), float(height - j * SQUARE))
        for i in range(1, 6)
        for j in range(1, 10)
    ]
    return Target(product, Scene(scene.mesh, texture), corners)


def letter_bar() -> Target:
    """The same box in white, with a black bar as tall as a large letter, 12 mm."""
    product, scene = _pack()
    texture = np.full_like(scene.texture, 235)
    rows, columns = _front(scene.mesh, texture)
    front = texture[rows, columns]
    height = float(np.ptp(scene.mesh.vertices[:, 2]))
    top, bottom = (round(z / height * front.shape[0]) for z in (0.050, 0.062))
    middle = front.shape[1] // 2
    front[top:bottom, middle - 150 : middle + 150] = 15
    letter = Letter(
        u=(columns.start + middle) / texture.shape[1],
        top=(rows.start + top) / texture.shape[0],
        bottom=(rows.start + bottom) / texture.shape[0],
    )
    return Target(product, Scene(scene.mesh, texture, letter), [])


def nearest_corner(picture: Bytes, near: list[float], reach: int = 6) -> tuple[float, float]:
    """Where four squares meet, as close to ``near`` as the picture shows, in pixels."""
    grey: Floats = picture.astype(float).mean(axis=2)
    size, strongest, found = 4, -1.0, (0.0, 0.0)
    for y in range(round(near[1]) - reach, round(near[1]) + reach + 1):
        for x in range(round(near[0]) - reach, round(near[0]) + reach + 1):
            a = grey[y - size : y, x - size : x].mean() + grey[y : y + size, x : x + size].mean()
            b = grey[y - size : y, x : x + size].mean() + grey[y : y + size, x - size : x].mean()
            if abs(a - b) > strongest:
                strongest, found = abs(a - b), (float(x), float(y))
    return found


def measured_bar(picture: Bytes, x: float) -> float:
    """Height of the dark bar that crosses column ``x``, in parts of a pixel."""
    column = picture[:, round(x) - 4 : round(x) + 4].astype(float).mean(axis=(1, 2))
    inside = column[SIZE // 5 : SIZE * 4 // 5]
    dark, light = inside.min(), np.median(inside)
    return float(((light - inside) / (light - dark)).clip(0, 1).sum())
