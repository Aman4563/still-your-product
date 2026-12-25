"""Draw a shot, and work out what a scorer needs to know about it.

The mask, the map of the change, the letter height and the visible share come from one small,
exact calculation, whichever engine draws the picture. They are for scoring only: a checker must
never see them.
"""

import hashlib
import io
import resource
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from render.scene import (
    SIZE,
    Altered,
    Bools,
    Bytes,
    Camera,
    Change,
    Floats,
    Ints,
    Letter,
    Mesh,
    Scene,
    Shot,
    aim,
    load_scene,
)
from stillyourproduct.products import Product

STEEPEST = 60.0
"""A surface seen at this many degrees or more doesn't count as visible."""
LEAST_SHARE = 0.80
"""A change must show at least this much of the part of it that the reference picture shows."""
LEAST_AREA = 0.01
"""A visible change must also cover at least this share of the pack's area in the picture. For words
and logos, the boxes around them are counted."""
LEAST_LETTER = 20.0
"""A changed word is clear only if its capitals are at least this tall in the picture, in pixels."""
PATCHES = 1024
"""The texture is divided into this many patches each way to measure how much of it is seen."""


class _Kept[T]:
    """The last few results of something that takes long. Pictures that differ in their print alone
    show the same places of the pack, and most of the time goes into finding out which."""

    def __init__(self, most: int) -> None:
        self.found: deque[tuple[tuple[object, ...], tuple[object, ...], T]] = deque(maxlen=most)

    def get(self, same: tuple[object, ...], alike: tuple[object, ...], make: Callable[[], T]) -> T:
        """The result for the very ``same`` objects and equal other values, made if need be."""
        for known, values, result in self.found:
            if values == alike and all(a is b for a, b in zip(known, same, strict=True)):
                return result
        result = make()
        self.found.append((same, alike, result))
        return result


@dataclass(frozen=True)
class Look:
    """What the camera sees at each pixel."""

    face: Ints
    """-1 where the pack isn't."""
    uv: Floats
    ahead: Floats
    """Distance ahead of the camera."""

    @property
    def mask(self) -> Bools:
        found: Bools = self.face >= 0
        return found


def _fill(places: Floats, ahead: Floats, uv: Floats, size: int) -> Look:
    """Draw triangles into a depth buffer. ``places`` is in pixels, one row per face."""
    face = np.full((size, size), -1, dtype=np.int64)
    depth = np.full((size, size), np.inf)
    spots = np.zeros((size, size, 2))
    edge1, edge2 = places[:, 1] - places[:, 0], places[:, 2] - places[:, 0]
    areas = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    low = np.clip(np.ceil(places.min(axis=1) - 0.5), 0, size).astype(int)
    high = np.clip(np.floor(places.max(axis=1) - 0.5) + 1, 0, size).astype(int)
    wanted = (np.abs(areas) > 1e-12) & (high > low).all(axis=1)
    for i in np.flatnonzero(wanted):
        (x0, y0), (x1, y1) = low[i], high[i]
        x = np.arange(x0, x1) + 0.5 - places[i, 0, 0]
        y = (np.arange(y0, y1) + 0.5 - places[i, 0, 1])[:, None]
        b = (x * edge2[i, 1] - y * edge2[i, 0]) / areas[i]
        c = (y * edge1[i, 0] - x * edge1[i, 1]) / areas[i]
        a = 1 - b - c
        inside = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
        if not inside.any():
            continue
        weights = np.stack([a, b, c], axis=-1) / ahead[i]
        z = 1 / weights.sum(axis=-1)
        window = np.s_[y0:y1, x0:x1]
        nearer = inside & (z < depth[window])
        depth[window][nearer] = z[nearer]
        face[window][nearer] = i
        spots[window][nearer] = (weights[nearer] @ uv[i]) * z[nearer][:, None]
    return Look(face, spots, depth)


_LOOKS = _Kept[Look](3)


def look(mesh: Mesh, camera: Camera, *, finer: int = 1) -> Look:
    """What each pixel shows. ``finer`` divides pixels, for smooth edges."""
    view = camera.position.tobytes(), camera.axes.tobytes(), camera.focal, finer
    return _LOOKS.get((mesh,), view, lambda: _look(mesh, camera, finer))


def _look(mesh: Mesh, camera: Camera, finer: int) -> Look:
    places, ahead = camera.project(mesh.vertices)
    towards = camera.position - mesh.vertices[mesh.faces[:, 0]]
    facing = np.einsum("ij,ij->i", towards, mesh.normals) > 0
    kept = np.flatnonzero(facing)
    faces = mesh.faces[kept]
    found = _fill(places[faces] * finer, ahead[faces], mesh.uv[kept], SIZE * finer)
    face = np.where(found.face >= 0, kept[found.face], -1)
    for part in (face, found.uv, found.ahead):
        part.setflags(write=False)
    return Look(face, found.uv, found.ahead)


def _pixels(uv: Floats, shape: tuple[int, ...]) -> tuple[Ints, Ints]:
    rows = np.clip((uv[..., 1] * shape[0]).astype(np.int64), 0, shape[0] - 1)
    columns = np.clip((uv[..., 0] * shape[1]).astype(np.int64), 0, shape[1] - 1)
    return rows, columns


def _coarse(fine: Bools, finer: int) -> Bools:
    """Shrink a finely-sampled map to one value per pixel. A pixel counts as covered when **any** of
    its finer sub-points is: the silhouette and the change map both round outward, the same way."""
    coarse: Bools = fine.reshape(SIZE, finer, SIZE, finer).any(axis=(1, 3))
    return coarse


def _changed_pixels(mesh: Mesh, seen: Look, changed: Bools, finer: int) -> Bools:
    """Pixels in which any of the finer points shows a changed part of the texture."""
    label = mesh.label_faces()[seen.face] & seen.mask
    hit = np.zeros(seen.face.shape, dtype=bool)
    hit[label] = changed[_pixels(seen.uv[label], changed.shape)]
    return _coarse(hit, finer)


_NOT_STEEP = _Kept[Bools](2)


def _not_steep(mesh: Mesh, seen: Look, camera: Camera, finer: int) -> Bools:
    """Pixels that show the pack at under 60 degrees."""
    return _NOT_STEEP.get((seen,), (), lambda: _open(mesh, seen, camera, finer))


def _open(mesh: Mesh, seen: Look, camera: Camera, finer: int) -> Bools:
    middles = (np.arange(SIZE * finer) + 0.5) / finer - SIZE / 2
    rays = (
        camera.axes[2] * camera.focal
        + middles[:, None] * camera.axes[0]
        + middles[:, None, None] * camera.axes[1]
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    cosine = -np.einsum("ijk,ijk->ij", rays, mesh.normals[seen.face])
    open_ = seen.mask & (cosine > np.cos(np.radians(STEEPEST)))
    found: Bools = open_.reshape(SIZE, finer, SIZE, finer).any(axis=(1, 3))
    return found


def _box_mask(altered: Altered) -> Bools | None:
    """The boxes of a change on the texture. Boxes that overlap count once."""
    if altered.boxes is None:
        return None
    area: Bools = np.zeros(altered.changed.shape, dtype=bool)
    for box in altered.boxes:
        box.cover(area)
    stray = altered.changed & ~area
    if altered.light is not None:
        stray &= ~altered.light
    if stray.any():
        raise ValueError("something changed outside the boxes of the change")
    return area


@dataclass(frozen=True)
class Share:
    """How much of a changed area can be seen, in frame, uncovered and at under 60 degrees."""

    whole: float
    """Of its true size on the pack, all the way round."""
    of_reference: float
    """Of the part that the reference picture shows, each bit counted at the size it has there."""


def _seen_patches(
    points: Floats, normals: Floats, mesh: Mesh, camera: Camera
) -> tuple[Bools, Floats]:
    towards = camera.position - points
    distance = np.linalg.norm(towards, axis=1)
    cosine = np.einsum("ij,ij->i", towards, normals) / distance
    places, ahead = camera.project(points)
    seen = look(mesh, camera)
    column, row = np.floor(places).astype(np.int64).T
    inside = (column >= 0) & (column < SIZE) & (row >= 0) & (row < SIZE)
    # A point next to an edge may fall on a neighbouring pixel, so look one pixel around it.
    near = np.pad(np.where(np.isfinite(seen.ahead), seen.ahead, -np.inf), 1, mode="edge")
    deepest = np.max(
        [near[1 + i : SIZE + 1 + i, 1 + j : SIZE + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)],
        axis=0,
    )
    slack = 0.002 * float(np.ptp(mesh.vertices, axis=0).max())
    open_ = np.zeros(len(points), dtype=bool)
    open_[inside] = ahead[inside] <= deepest[row[inside], column[inside]] + slack
    visible: Bools = open_ & (cosine > np.cos(np.radians(STEEPEST)))
    return visible, np.maximum(cosine, 0) / distance**2


_PATCHES = _Kept[tuple[Ints, Ints, Ints]](1)


def _patches(uv: Floats) -> tuple[Ints, Ints, Ints]:
    """The patches of the texture that the pack shows, and the face on which each is."""
    flat = _fill(uv * PATCHES, np.ones((len(uv), 3)), uv, PATCHES)
    rows, columns = np.nonzero(flat.mask)
    return rows, columns, flat.face[rows, columns]


def _counts(changed: Bools, edges_y: Ints, edges_x: Ints) -> Ints:
    """How many pixels of each patch have changed."""
    rows, columns = (np.flatnonzero(changed.any(axis=axis)) for axis in (1, 0))
    if not rows.size:
        return np.zeros((len(edges_y) - 1, len(edges_x) - 1), dtype=np.int64)
    # Sums over all of a large texture take long, and most changes are small.
    (top, bottom), (left, right) = ((found[0], found[-1] + 1) for found in (rows, columns))
    part = changed[top:bottom, left:right].astype(np.int32)
    sums = np.pad(part.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    corners = np.ix_(
        np.clip(edges_y - top, 0, bottom - top), np.clip(edges_x - left, 0, right - left)
    )
    found: Ints = np.diff(np.diff(sums[corners], axis=0), axis=1)
    return found


def changed_share(
    mesh: Mesh, changed: Bools, camera: Camera, reference: Camera | None = None
) -> Share:
    """How much of the changed part of the label a picture shows."""
    kept = np.flatnonzero(mesh.label_faces())
    uv = mesh.uv[kept]
    # A pack that is stretched keeps its texture where it is.
    rows, columns, face = _PATCHES.get((mesh.uv, mesh.material), (), lambda: _patches(uv))
    # Each patch counts for the changed part of it, at its size on the pack.
    height, width = changed.shape
    edges_y = (np.arange(PATCHES + 1) * height) // PATCHES
    edges_x = (np.arange(PATCHES + 1) * width) // PATCHES
    counts = _counts(changed, edges_y, edges_x)
    cells = np.maximum(np.outer(np.diff(edges_y), np.diff(edges_x)), 1)
    portion = (counts / cells)[rows, columns]
    corners = mesh.vertices[mesh.faces[kept]]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    per_area = np.linalg.norm(cross, axis=1) / np.maximum(
        np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]), 1e-15
    )
    weight = portion * per_area[face]
    some = weight > 0
    if not some.any():
        return Share(0, 0)
    rows, columns, face, weight = rows[some], columns[some], face[some], weight[some]
    # Barycentric place of each patch in its face, then the same place on the pack.
    d = (np.stack([columns, rows], axis=1) + 0.5) / PATCHES - uv[face, 0]
    whole = e1[face, 0] * e2[face, 1] - e1[face, 1] * e2[face, 0]
    b = (d[:, 0] * e2[face, 1] - d[:, 1] * e2[face, 0]) / whole
    c = (e1[face, 0] * d[:, 1] - e1[face, 1] * d[:, 0]) / whole
    points = (
        corners[face, 0]
        + b[:, None] * (corners[face, 1] - corners[face, 0])
        + c[:, None] * (corners[face, 2] - corners[face, 0])
    )
    normals = mesh.normals[kept][face]
    visible, _ = _seen_patches(points, normals, mesh, camera)
    share = float(weight[visible].sum() / weight.sum())
    if reference is None:
        reference = camera
    shown, at_size = _seen_patches(points, normals, mesh, reference)
    there = weight * at_size * shown
    part = float(there[visible].sum() / there.sum()) if there.sum() > 0 else 0.0
    # A sum of many small numbers depends a little on which zeros are among them.
    return Share(min(1.0, share), min(1.0, part))


def point_on(mesh: Mesh, u: float, v: float) -> Floats:
    """The place on the pack that shows a place of the texture."""
    kept = np.flatnonzero(mesh.label_faces())
    uv = mesh.uv[kept]
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    whole = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    d = np.array([u, v]) - uv[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / whole
        c = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / whole
    inside = np.nan_to_num(np.minimum(np.minimum(b, c), 1 - b - c), nan=-np.inf)
    face = int(np.argmax(inside))
    if inside[face] < -1e-6:
        raise ValueError("no part of the pack shows this place of the texture")
    weights = np.array([1 - b[face] - c[face], b[face], c[face]])
    found: Floats = weights @ mesh.vertices[mesh.faces[kept[face]]]
    return found


def letter_height(mesh: Mesh, camera: Camera, letter: Letter) -> float:
    """How tall a capital comes out in the picture, in pixels."""
    top = point_on(mesh, letter.u, letter.top)
    bottom = point_on(mesh, letter.u + letter.lean, letter.bottom)
    places, _ = camera.project(np.stack([top, bottom]))
    return float(np.linalg.norm(places[1] - places[0]))


class Engine(Protocol):
    name: str

    def draw(self, scene: Scene, camera: Camera, shot: Shot) -> Bytes: ...

    def peak_memory(self) -> int:
        """Most bytes of memory held so far by the process that draws."""
        ...


class FlatEngine:
    """Plain colours and simple shading, without shadows. For tests, not for the measurements."""

    name = "flat"
    finer = 2

    def draw(self, scene: Scene, camera: Camera, shot: Shot, *, shaded: bool = True) -> Bytes:
        mesh = scene.mesh
        seen = look(mesh, camera, finer=self.finer)
        colours = np.full((*seen.face.shape, 3), 225.0)
        texture = _smaller(scene.texture, scene, camera, self.finer)
        label = mesh.label_faces()[seen.face] & seen.mask
        colours[label] = texture[_pixels(seen.uv[label], texture.shape)]
        for number, material in enumerate(mesh.materials):
            if material.colour is not None:
                rgb = [int(material.colour[i : i + 2], 16) for i in (1, 3, 5)]
                colours[seen.mask & (mesh.material[seen.face] == number)] = rgb
        if shaded:
            light = np.array([-0.35, -0.8, 0.5])
            shade = 0.55 + 0.45 * np.clip(mesh.normals @ (light / np.linalg.norm(light)), 0, 1)
            colours[seen.mask] *= shade[seen.face[seen.mask]][:, None]
        blocks = colours.reshape(SIZE, self.finer, SIZE, self.finer, 3) / 255
        linear = np.where(blocks <= 0.04045, blocks / 12.92, ((blocks + 0.055) / 1.055) ** 2.4)
        mixed = linear.mean(axis=(1, 3))
        small = np.where(mixed <= 0.0031308, mixed * 12.92, 1.055 * mixed ** (1 / 2.4) - 0.055)
        found: Bytes = np.clip(np.rint(small * 255), 0, 255).astype(np.uint8)
        return found

    def peak_memory(self) -> int:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024


def _smaller(texture: Bytes, scene: Scene, camera: Camera, finer: int) -> Floats:
    """Average the texture down to about one texture pixel for each point that is drawn."""
    mesh = scene.mesh
    corners = mesh.vertices[mesh.faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    e1, e2 = mesh.uv[:, 1] - mesh.uv[:, 0], mesh.uv[:, 2] - mesh.uv[:, 0]
    pixels = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
    pixels = pixels[mesh.label_faces()].sum() * texture.shape[0] * texture.shape[1]
    metres = np.linalg.norm(cross, axis=1)[mesh.label_faces()].sum() / 2
    drawn = metres * (camera.focal / camera.distance * finer) ** 2
    step = max(1, int(np.sqrt(pixels / drawn)))
    rows, columns = (n // step * step for n in texture.shape[:2])
    blocks = texture[:rows, :columns].reshape(rows // step, step, columns // step, step, 3)
    found: Floats = blocks.mean(axis=(1, 3))
    return found


@dataclass(frozen=True)
class RenderResult:
    picture: bytes
    """A JPEG. The only part that a checker may see."""
    mask: Bools
    changed: Bools
    share: Share | None
    """None without a change."""
    changed_area: float
    """What differs and is seen at under 60 degrees, as a share of the pack's area in it."""
    box_area: float | None
    """The same for the boxes around changed words or a logo. None for any other change."""
    letter_height: float | None
    """Capitals of the given letter, of the words that changed, or else of the name, in pixels.
    None if no letter is known. Small letters are reported like any others: whether a change counts
    as clear is decided later."""
    seconds: float
    """To draw and compress the picture, without the calculations for scoring."""
    peak_memory: int
    engine: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.picture).hexdigest()

    @property
    def visible_enough(self) -> bool:
        """Whether a change is in view well enough to be called clear, whatever its kind."""
        return (
            self.share is not None
            and self.share.of_reference >= LEAST_SHARE
            and (self.changed_area if self.box_area is None else self.box_area) >= LEAST_AREA
        )

    def image(self) -> Bytes:
        with Image.open(io.BytesIO(self.picture)) as picture:
            return np.asarray(picture.convert("RGB"))


def render(
    product: Product,
    shot: Shot,
    change: Change | None = None,
    *,
    engine: Engine,
    scene: Scene | None = None,
    letter: Letter | None = None,
) -> RenderResult:
    """Draw one picture of a product. ``scene`` saves loading the same product again."""
    if shot.product_id != product.id:
        raise ValueError(f"this shot is for {shot.product_id}, not for {product.id}")
    scene = scene or load_scene(product)
    # The camera is set by the unchanged pack. A pair of pictures then differs in the change alone.
    camera = aim(scene.mesh, shot)
    altered = change.apply(scene) if change else None
    drawn = scene.with_change(altered) if altered else scene
    letter = letter or (altered.letter if altered else None) or scene.letter

    start = time.perf_counter()
    pixels = engine.draw(drawn, camera, shot)
    body = io.BytesIO()
    Image.fromarray(pixels).save(body, "JPEG", quality=shot.jpeg_quality, subsampling="4:2:0")
    seconds = time.perf_counter() - start

    # The same sampling whether or not there is a change, so geometry-identical renders — a texture
    # sham and its reference — give pixel-identical masks, which the ground-truth masks depend on.
    finer = 2
    seen = look(drawn.mesh, camera, finer=finer)
    mask: Bools = _coarse(seen.mask, finer)
    changed: Bools = np.zeros((SIZE, SIZE), dtype=bool)
    share, changed_area, box_area = None, 0.0, None
    if altered:
        boxes = _box_mask(altered)
        flat = _not_steep(drawn.mesh, seen, camera, finer)
        front = aim(scene.mesh, shot.model_copy(update={"turn": 0.0, "tilt": 0.0}))
        share = changed_share(drawn.mesh, altered.changed, camera, front)
        if altered.mesh is scene.mesh:
            changed = _changed_pixels(drawn.mesh, seen, altered.changed, finer)
        else:
            changed = mask | _coarse(look(scene.mesh, camera, finer=finer).mask, finer)
        changed_area = float((changed & flat).sum() / mask.sum())
        if boxes is not None:
            around = _changed_pixels(drawn.mesh, seen, boxes, finer)
            box_area = float((around & flat).sum() / mask.sum())
    return RenderResult(
        picture=body.getvalue(),
        mask=mask,
        changed=changed,
        share=share,
        changed_area=changed_area,
        box_area=box_area,
        letter_height=letter_height(drawn.mesh, camera, letter) if letter else None,
        seconds=seconds,
        peak_memory=engine.peak_memory(),
        engine=engine.name,
    )
