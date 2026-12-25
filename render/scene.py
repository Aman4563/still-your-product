"""What is in a picture: the pack, the camera, the light and the backdrop.

Lengths are metres. A pack stands on the floor at z = 0 with its front towards -y, so x runs to the
right in the picture. Texture positions run from 0 to 1, from the left and from the top.
"""

import hashlib
import json
import math
import random
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import Field

from render.joined import join_front
from stillyourproduct.labels import Label, draw_label, load_labels
from stillyourproduct.products import ROOT, SEED, Model, Product

Floats = NDArray[np.float64]
Singles = NDArray[np.float32]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]
Bytes = NDArray[np.uint8]

SCANS = ROOT / ".cache" / "scans"
ASSETS = ROOT / ".cache" / "assets"
SIZE = 1024
"""Pictures are this many pixels wide and high."""
FIELD_OF_VIEW = 24.0
"""In degrees, about that of an 85 mm lens on a full-size camera."""
FOCAL = SIZE / 2 / math.tan(math.radians(FIELD_OF_VIEW / 2))
WIDEST = 0.92
"""A wide pack is moved away until it fills no more than this share of the picture's width."""
TEXTURE_WIDTH = 4096
SEGMENTS = 192
"""Flat sides that make up a round pack."""

LIGHTS = ("studio", "studio_small_09", "lebombo", "autoshop_01", "veranda")
"""``studio`` is two soft white lamps. The others are measured surroundings, never seen directly."""
BACKDROPS = ("plain", "plywood", "dark_wood", "concrete_floor_02", "beige_wall_001")
"""``plain`` is a light grey sweep. The others are a table top in front of a grey wall."""

Finish = Literal["paper", "plastic", "glass", "metal"]


class Shot(Model):
    """Everything that decides a picture, apart from the product and the change made to it."""

    product_id: str
    turn: float = Field(ge=-30, le=30)
    """Degrees that the camera moves around the pack. A positive turn shows more of its right."""
    tilt: float = Field(ge=0, le=20)
    """Degrees that the camera looks down."""
    scale: float = Field(ge=0.45, le=0.75)
    """Height of the unchanged pack, as a share of the picture's height."""
    light: Literal[LIGHTS]  # type: ignore[valid-type]
    backdrop: Literal[BACKDROPS]  # type: ignore[valid-type]
    jpeg_quality: int = Field(ge=70, le=95)
    seed: int = Field(ge=0, lt=2**31)
    """Turns the light and the table top, and starts the renderer's random numbers."""


def reference_shot(product: Product) -> Shot:
    return Shot(
        product_id=product.id,
        turn=0,
        tilt=0,
        scale=0.7,
        light="studio",
        backdrop="plain",
        jpeg_quality=95,
        seed=0,
    )


def camera_shots(
    product: Product, count: int, *, attempts: dict[int, int] | None = None, seed: int = SEED
) -> list[Shot]:
    """``count`` varied shots, always the same for a product.

    ``attempts`` gives the shots that must be drawn anew, by position: 1 for the second try, and so
    on. The other shots stay the same.
    """
    shots = []
    for position in range(count):
        key = json.dumps([seed, product.id, position, (attempts or {}).get(position, 0)])
        rng = random.Random(hashlib.sha256(key.encode()).digest())  # noqa: S311
        shots.append(
            Shot(
                product_id=product.id,
                turn=round(rng.uniform(-30, 30), 2),
                tilt=round(rng.uniform(0, 20), 2),
                scale=round(rng.uniform(0.45, 0.75), 3),
                light=rng.choice(LIGHTS),
                backdrop=rng.choice(BACKDROPS),
                jpeg_quality=rng.randint(70, 95),
                seed=rng.randrange(2**31),
            )
        )
    return shots


@dataclass(frozen=True)
class Material:
    """The surface of some faces. Without a colour, it shows the texture."""

    finish: Finish
    colour: str | None = None


@dataclass(frozen=True)
class Mesh:
    vertices: Floats
    faces: Ints
    uv: Floats
    """Texture position of each corner of each face."""
    material: Ints
    """Which of ``materials`` each face has."""
    materials: tuple[Material, ...]

    def label_faces(self) -> Bools:
        textured = np.array([material.colour is None for material in self.materials])
        found: Bools = textured[self.material]
        return found

    def stretched(self, factor: float) -> "Mesh":
        return replace(self, vertices=self.vertices * np.array([1, 1, factor]))

    @cached_property
    def normals(self) -> Floats:
        """One per face, of length 1."""
        corners = self.vertices[self.faces]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(cross, axis=1, keepdims=True)
        found: Floats = cross / np.maximum(lengths, 1e-18)
        return found


@dataclass(frozen=True)
class Letter:
    """Where a capital letter stands on the texture."""

    u: float
    top: float
    bottom: float
    lean: float = 0
    """How much further to the right the bottom is than the top. Scans have print at any angle."""


@dataclass(frozen=True)
class Scene:
    mesh: Mesh
    texture: Bytes
    letter: Letter | None = None
    """The name of an invented product. Scans have no known letters."""
    texture_file: Path | None = None
    """The file that ``texture`` came from, while it is unchanged."""

    def with_change(self, altered: "Altered") -> "Scene":
        file = self.texture_file if altered.texture is self.texture else None
        return replace(self, mesh=altered.mesh, texture=altered.texture, texture_file=file)


@dataclass(frozen=True)
class Box:
    """An area of the texture, in parts of its width and height."""

    left: float
    top: float
    right: float
    bottom: float

    def cover(self, area: Bools) -> None:
        """Mark this box in an area as large as the texture."""
        height, width = area.shape
        area[
            math.floor(self.top * height) : math.ceil(self.bottom * height),
            math.floor(self.left * width) : math.ceil(self.right * width),
        ] = True


@dataclass(frozen=True)
class Outline:
    """An area of the texture with straight sides at any angle, in parts of its width and height."""

    corners: tuple[tuple[float, float], ...]

    def cover(self, area: Bools) -> None:
        """Mark this area, and every pixel that its sides pass through."""
        height, width = area.shape
        x, y = np.array(self.corners).T * [[width], [height]]
        left, right = max(math.floor(x.min()), 0), min(math.ceil(x.max()), width)
        top, bottom = max(math.floor(y.min()), 0), min(math.ceil(y.max()), height)
        across, down = np.arange(left, right) + 0.5, np.arange(top, bottom)[:, None] + 0.5
        inside = np.zeros((bottom - top, right - left), dtype=bool)
        for x0, y0, x1, y1 in zip(x, y, np.roll(x, -1), np.roll(y, -1), strict=True):
            if y0 != y1:
                crossed = (down >= min(y0, y1)) & (down < max(y0, y1))
                inside ^= crossed & (across < x0 + (down - y0) * (x1 - x0) / (y1 - y0))
            steps = np.linspace(0, 1, 4 * math.ceil(math.hypot(x1 - x0, y1 - y0)) + 2)
            columns = np.floor(x0 + (x1 - x0) * steps).astype(int)
            rows = np.floor(y0 + (y1 - y0) * steps).astype(int)
            kept = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
            area[rows[kept], columns[kept]] = True
        area[top:bottom, left:right] |= inside


@dataclass(frozen=True)
class Altered:
    texture: Bytes
    mesh: Mesh
    changed: Bools
    """Where the texture differs. All of it, when the shape changed. For a sham, the places that
    were worked on."""
    boxes: tuple[Box | Outline, ...] | None
    """Around the changed words or logo, one for each separate place. None for a change of colour or
    shape, which counts as it is."""
    letter: Letter | None = None
    """A capital of the changed words, if words changed."""
    light: Bools | None = None
    """Where nothing differs but the faint light that print scatters. It may lie outside the boxes,
    which are around the print."""


class Change(Protocol):
    def apply(self, scene: Scene) -> Altered: ...


@dataclass(frozen=True)
class Camera:
    position: Floats
    axes: Floats
    """Rows: right, down and forward."""
    target: Floats
    distance: float
    focal: float = FOCAL

    def project(self, points: Floats) -> tuple[Floats, Floats]:
        """Place in the picture, in pixels from its top left corner, and distance ahead."""
        seen = (points - self.position) @ self.axes.T
        return SIZE / 2 + self.focal * seen[..., :2] / seen[..., 2:], seen[..., 2]


def _camera(turn: float, tilt: float, target: Floats, distance: float) -> Camera:
    a, b = math.radians(turn), math.radians(tilt)
    back = np.array([math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)])
    right = np.array([math.cos(a), math.sin(a), 0.0])
    forward = -back
    return Camera(
        position=target + distance * back,
        axes=np.stack([right, np.cross(forward, right), forward]),
        target=target,
        distance=distance,
    )


def aim(mesh: Mesh, shot: Shot) -> Camera:
    """The camera of a shot. Always give it the unchanged pack, so that a change can't move it."""
    low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    target = (low + high) / 2
    size = float(np.linalg.norm(high - low))
    near, far = size * 0.6, size * 60
    for _ in range(60):
        middle = (near + far) / 2
        places, _ahead = _camera(shot.turn, shot.tilt, target, middle).project(mesh.vertices)
        wide, tall = np.ptp(places, axis=0) / SIZE
        if tall > shot.scale or wide > WIDEST:
            near = middle
        else:
            far = middle
    camera = _camera(shot.turn, shot.tilt, target, far)
    # Looking down, the pack isn't centred around its middle. Slide the camera until it is.
    for _ in range(4):
        places, _ahead = camera.project(mesh.vertices)
        off = (places.min(axis=0) + places.max(axis=0)) / 2 - SIZE / 2
        slide = (off / camera.focal * camera.distance) @ camera.axes[:2]
        camera = replace(camera, position=camera.position + slide, target=camera.target + slide)
    return camera


# Packs


class _Builder:
    def __init__(self, materials: tuple[Material, ...]) -> None:
        self.materials = materials
        self.vertices: list[Floats] = []
        self.faces: list[Ints] = []
        self.uv: list[Floats] = []
        self.material: list[Ints] = []
        self.count = 0

    def grid(self, points: Floats, uv: Floats, material: int) -> None:
        """A sheet of rows by columns of points, seen from its front with row 0 at the top."""
        rows, columns = points.shape[:2]
        index = np.arange(rows * columns).reshape(rows, columns)
        a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
        c, d = index[1:, 1:].ravel(), index[1:, :-1].ravel()
        faces = np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1)])
        flat = points.reshape(-1, 3)
        corners = flat[faces]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        faces = faces[np.linalg.norm(cross, axis=1) > 1e-14]
        self.vertices.append(flat)
        self.faces.append(faces + self.count)
        self.uv.append(uv.reshape(-1, 2)[faces])
        self.material.append(np.full(len(faces), material))
        self.count += len(flat)

    def ring(self, profile: list[tuple[float, float]], material: int) -> None:
        """Turn a line of (radius, height), listed from the top, around the pack's axis."""
        around = np.linspace(-math.pi, math.pi, SEGMENTS + 1)
        points = np.array(
            [[(r * math.sin(t), -r * math.cos(t), z) for t in around] for r, z in profile]
        )
        u = np.linspace(0, 1, SEGMENTS + 1)
        v = np.linspace(0, 1, len(profile))
        self.grid(points, np.stack(np.meshgrid(u, v), axis=-1), material)

    def mesh(self) -> Mesh:
        return Mesh(
            vertices=np.concatenate(self.vertices),
            faces=np.concatenate(self.faces),
            uv=np.concatenate(self.uv),
            material=np.concatenate(self.material),
            materials=self.materials,
        )


def _box(label: Label) -> Mesh:
    w, h, d = (label.size[k] / 1000 for k in ("width", "height", "depth"))
    build = _Builder((Material("paper"), Material("paper", label.main_colour)))
    across, down = 2 * d + w, d + h
    x, y = w / 2, d / 2

    def side(corners: list[tuple[float, float, float]], area: tuple[float, ...] | None) -> None:
        points = np.array(corners).reshape(2, 2, 3)
        left, top, right, bottom = area or (0, 0, 0, 0)
        uv = np.array([[left, top], [right, top], [left, bottom], [right, bottom]])
        build.grid(points, uv.reshape(2, 2, 2) / [across, down], 0 if area else 1)

    side([(-x, -y, h), (x, -y, h), (-x, -y, 0), (x, -y, 0)], (d, d, d + w, d + h))
    side([(-x, y, h), (-x, -y, h), (-x, y, 0), (-x, -y, 0)], (0, d, d, d + h))
    side([(x, -y, h), (x, y, h), (x, -y, 0), (x, y, 0)], (d + w, d, 2 * d + w, d + h))
    side([(-x, y, h), (x, y, h), (-x, -y, h), (x, -y, h)], (d, 0, d + w, d))
    side([(x, y, h), (-x, y, h), (x, y, 0), (-x, y, 0)], None)
    side([(-x, -y, 0), (x, -y, 0), (-x, y, 0), (x, y, 0)], None)
    return build.mesh()


def _arc(r0: float, z0: float, r1: float, z1: float, steps: int = 14) -> list[tuple[float, float]]:
    """A soft S from one radius and height to another."""
    line = []
    for i in range(steps + 1):
        t = i / steps
        line.append((r0 + (r1 - r0) * t * t * (3 - 2 * t), z0 + (z1 - z0) * t))
    return line


def _round(label: Label) -> Mesh:
    """Bottles, jars and cans: everything with a label that goes around a cylinder."""
    pack = label.pack
    r = label.size["diameter"] / 2000
    h, band = label.size["height"] / 1000, label.size["label_height"] / 1000
    inner = r - 0.0002
    build = _Builder(
        (
            Material("paper"),
            Material(pack.finish, pack.body_colour),
            Material("metal" if pack.finish == "metal" else "plastic", pack.cap_colour),
        )
    )
    if label.shape == "can":
        low = (h - band) / 2
        tapered = h > 2 * r * 1.8
        end = r * 0.84 if tapered else r
        upper = _arc(end, h - 0.002, inner, low + band) if tapered else [(r, h - 0.002)]
        upper += [(r, h - 0.004), (inner, h - 0.0045)] if not tapered else []
        lower = _arc(inner, low, end, 0.002) if tapered else [(inner, 0.0045), (r, 0.004)]
        build.ring([(0, h - 0.004), (end - 0.003, h - 0.004), (end - 0.002, h)], 2)
        build.ring([(end - 0.002, h), (end, h - 0.001), *upper, (inner, low + band)], 2)
        build.ring([(inner, low + band), (r, low + band)], 1)
        build.ring([(r, low), (inner, low)], 1)
        build.ring([(inner, low), *lower, (end, 0.001), (end - 0.001, 0), (0, 0)], 1)
    else:
        bottle = label.shape == "bottle"
        low, cap = 0.006, h * 0.13
        shoulder, top = low + band + 0.004, h - cap
        neck = r * (0.36 if bottle else 0.86)
        lid = neck * 1.1 if bottle else r * 0.95
        turn = top - (0.006 if not bottle else (top - shoulder) * 0.35)
        build.ring([(0, h), (lid - 0.0015, h), (lid, h - 0.0015), (lid, top), (neck, top)], 2)
        build.ring([(neck, top), *_arc(neck, turn, inner, shoulder), (inner, low + band)], 1)
        build.ring([(inner, low + band), (r, low + band)], 1)
        build.ring([(r, low), (inner, low)], 1)
        build.ring([(inner, low), (inner, 0.003), (inner - 0.003, 0), (0, 0)], 1)
    build.ring([(r, low + band), (r, low + band / 2), (r, low)], 0)
    return build.mesh()


def _oval(wide: float, around: float) -> tuple[float, float]:
    """The half axes of an oval that measures ``around`` along its edge."""
    low, high = 0.0, wide
    for _ in range(50):
        deep = (low + high) / 2
        square = 3 * (wide + deep) - math.sqrt((3 * wide + deep) * (wide + 3 * deep))
        low, high = (deep, high) if math.pi * square < around else (low, deep)
    return wide, (low + high) / 2


def _tube(label: Label) -> Mesh:
    """Round at the cap below, flat at the crimp above. The way around is the same everywhere."""
    pack = label.pack
    flat = label.size["flat_width"] / 1000
    h, band = label.size["height"] / 1000, label.size["label_height"] / 1000
    r, low = flat / math.pi, h - band
    build = _Builder((Material("plastic"), Material("plastic", pack.cap_colour)))
    fine = np.linspace(-math.pi, math.pi, 4001)
    share = np.linspace(0, 1, SEGMENTS + 1)
    rows, heights = [], np.linspace(h, low, 41)
    for z in heights:
        towards = min(1.0, (z - low) / (band * 0.94))
        wide, deep = _oval(r + (flat / 2 * 0.997 - r) * towards, 2 * flat)
        x, y = wide * np.sin(fine), -deep * np.cos(fine)
        along = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        along /= along[-1]
        px, py = np.interp(share, along, x), np.interp(share, along, y)
        rows.append(np.stack([px, py, np.full_like(px, z)], axis=1))
    points = np.array(rows)
    v = (h - heights) / band
    build.grid(points, np.stack(np.meshgrid(share, v), axis=-1), 0)
    crimp = np.stack([points[0], points[0] * [1, 0, 1]])[::-1]
    build.grid(crimp, np.zeros((2, SEGMENTS + 1, 2)), 1)
    cap = r * 0.94
    build.ring([(r, low), (cap, low - 0.0005), (cap, 0.001), (cap - 0.001, 0), (0, 0)], 1)
    return build.mesh()


def _letter(label: Label) -> Letter:
    if label.shape == "box":
        across = 2 * label.size["depth"] + label.size["width"]
        down = label.size["depth"] + label.size["height"]
    else:
        flat = label.size.get("flat_width")
        across = 2 * flat if flat else math.pi * label.size["diameter"]
        down = label.size["label_height"]
    line = label.name_line
    top = line.baseline - line.cap_height
    return Letter(u=line.x / across, top=top / down, bottom=line.baseline / down)


def label_texture(label: Label, width: int = TEXTURE_WIDTH, *, svg: str | None = None) -> Bytes:
    """The flat label as a picture. The empty corners of a box label take the main colour.
    ``svg`` replaces the label's own drawing."""
    drawn = draw_label(label, width, svg=svg)
    flat = Image.new("RGBA", drawn.size, label.main_colour)
    flat.alpha_composite(drawn)
    return np.asarray(flat.convert("RGB"))


# Scans

TORN = frozenset(
    (
        "Brother_Printing_Cartridge_PC501",
        "Crayola_Washable_Sidewalk_Chalk_16_pack",
        "Fresca_Peach_Citrus_Sparkling_Flavored_Soda_12_PK",
        "Samsung_CLTC406S_Toner_Cartridge_Cyan_1pack",
        "Twinlab_100_Whey_Protein_Fuel_Chocolate",
    )
)
"""Scans whose texture is cut into pieces right through the print of the front, or bent there."""


def scan_front(product_id: str) -> float:
    """How far a scanned pack must be turned for its front to face the camera, in degrees."""
    path = Path(__file__).parent / "fronts.json"
    found: dict[str, float] = json.loads(path.read_text(encoding="utf-8"))
    if product_id not in found:
        raise ValueError(f"the front of {product_id} isn't recorded in render/fronts.json")
    return found[product_id]


def read_obj(text: str) -> tuple[Floats, Ints, Floats]:
    """Vertices, faces and texture corners of a model that is made of triangles."""
    vertices, spots, faces = [], [], []
    for line in text.splitlines():
        word, _, rest = line.partition(" ")
        if word == "v":
            vertices.append([float(x) for x in rest.split()[:3]])
        elif word == "vt":
            spots.append([float(x) for x in rest.split()[:2]])
        elif word == "f":
            corners = [corner.split("/") for corner in rest.split()]
            if len(corners) != 3:
                raise ValueError("the model has a face that isn't a triangle")
            faces.append([(int(corner[0]) - 1, int(corner[1]) - 1) for corner in corners])
    index = np.array(faces, dtype=np.int64)
    uv = np.array(spots)[index[..., 1]]
    return np.array(vertices), index[..., 0], np.stack([uv[..., 0], 1 - uv[..., 1]], axis=-1)


def _scan(product: Product, folder: Path) -> Scene:
    front = scan_front(product.id)
    model = (folder / "meshes" / "model.obj").read_text(encoding="utf-8")
    vertices, faces, uv = read_obj(model)
    a = math.radians(front)
    vertices = vertices @ np.array(
        [[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]
    )
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    vertices = vertices - [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]
    file = folder / "materials" / "textures" / "texture.png"
    with Image.open(file) as picture:
        texture = np.asarray(picture.convert("RGB"))
    torn = product.id in TORN
    if torn:
        uv, texture = join_front(
            vertices, faces, uv, texture, rolled=product.shape in ("bottle", "jar", "can")
        )
    mesh = Mesh(vertices, faces, uv, np.zeros(len(faces), dtype=np.int64), (Material("paper"),))
    return Scene(mesh, texture, texture_file=None if torn else file)


def load_scene(product: Product, *, scans: Path = SCANS, width: int = TEXTURE_WIDTH) -> Scene:
    """The unchanged pack and its texture. ``width`` is for the label of an invented product."""
    if product.origin == "scanned":
        return _scan(product, scans / product.id)
    label = next(label for label in load_labels() if label.id == product.id)
    build = {"box": _box, "tube": _tube}.get(label.shape, _round)
    return Scene(build(label), label_texture(label, width), _letter(label))
