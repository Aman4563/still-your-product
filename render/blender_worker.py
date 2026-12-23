"""Draws with Blender, in a process of its own that stays warm between pictures.

It runs in a separate environment that has ``bpy``. Nothing else in this project imports this file.
It reads one job per line from its input, as JSON, and answers each with one line of JSON.
"""

import contextlib
import ctypes
import json
import math
import os
import resource
import sys
from typing import Any

import bpy  # type: ignore[import-not-found]
import numpy as np

BRIGHTNESS = 0.58
"""How bright a white card facing the camera is, before light from the table and the wall."""
ROUGHNESS = {"paper": 0.5, "plastic": 0.32, "glass": 0.12, "metal": 0.3}
TABLE_WIDTH = {"plywood": 0.5, "dark_wood": 2.0, "concrete_floor_02": 2.0, "beige_wall_001": 3.0}
"""Metres that one picture of the surface covers, as its makers state."""


def peak_memory() -> int:
    """The larger of memory held and memory charged to us, which counts the graphics chip's."""
    held = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        return held * 1024
    # rusage_info_v4: 16 bytes of ID, then 64-bit numbers. Number 28 is the largest footprint.
    numbers = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(numbers)) != 0:
        return held
    return max(held, int(numbers[2 + 28]))


def linear(colour: str) -> tuple[float, float, float, float]:
    parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return r, g, b, 1.0


def surface(name: str, colour: str | None, picture: str | None, rough: float, metal: bool) -> Any:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Metallic"].default_value = 1.0 if metal else 0.0
    if picture:
        image = nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(picture)
        image.interpolation = "Cubic" if picture.endswith(".jpg") else "Linear"
        links.new(image.outputs["Color"], shader.inputs["Base Color"])
    elif colour:
        shader.inputs["Base Color"].default_value = linear(colour)
    return material


def add_mesh(name: str, vertices: Any, faces: Any, uv: Any, slots: Any, materials: Any) -> Any:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    layer = mesh.uv_layers.new(name="uv")
    flat = np.stack([uv[..., 0], 1 - uv[..., 1]], axis=-1).astype(np.float32)
    layer.data.foreach_set("uv", flat.ravel())
    for material in materials:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", slots.astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.set_sharp_from_angle(angle=math.radians(35))
    mesh.update()
    thing = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(thing)
    return thing


def add_sweep(job: dict[str, Any], size: float) -> None:
    """The floor, and a wall behind it. They turn with the camera, the pattern turns by the seed."""
    camera = np.array(job["camera"]["position"])
    away = -camera[:2] / np.linalg.norm(camera[:2])
    side = np.array([-away[1], away[0]])
    plain = job["backdrop"] == "plain"
    wall, bend, wide = 3.0 * size, 1.2 * size if plain else 0.02 * size, 14 * size
    line = [(-12 * size, 0.0), (wall - bend, 0.0)]
    for i in range(1, 17):
        a = math.pi / 2 * i / 16
        line.append((wall - bend + bend * math.sin(a), bend - bend * math.cos(a)))
    line.append((wall, 14 * size))
    points = np.array([[*(away * d + side * s), z] for d, z in line for s in (wide, -wide)])
    faces = np.array([[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(len(line) - 1)])
    turn = job["seed"] % 360 / 180 * math.pi
    turned = points[:, :2] @ np.array(
        [[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]
    )
    uv = turned[faces] / TABLE_WIDTH.get(job["backdrop"], 1.0) + (job["seed"] % 997) / 997
    slots = np.zeros(len(faces)) if plain else (np.arange(len(faces)) > 0).astype(int)
    grey = surface("wall", "#D9D8D5" if plain else "#B9B7B2", None, 0.9, False)
    table = grey if plain else surface("table", None, job["backdrop_file"], 0.55, False)
    add_mesh("sweep", points, faces, uv, slots, [table, grey])


def add_light(job: dict[str, Any], size: float, middle: Any) -> None:
    world = bpy.data.worlds.new("light")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = next(node for node in nodes if node.type == "BACKGROUND")
    if job["light"] == "studio":
        background.inputs["Color"].default_value = (1, 1, 1, 1)
        background.inputs["Strength"].default_value = 0.31
        camera = np.array(job["camera"]["position"]) - middle
        ahead = math.atan2(camera[1], camera[0])
        for name, turn, up, power in (("key", -0.75, 0.75, 1.0), ("fill", 0.95, 0.45, 0.4)):
            lamp = bpy.data.lights.new(name, "AREA")
            reach = 5 * size
            lamp.shape, lamp.size = "SQUARE", 3.2 * size
            lamp.energy = power * 5.5 * reach**2
            thing = bpy.data.objects.new(name, lamp)
            flat = math.cos(up)
            towards = np.array(
                [math.cos(ahead + turn) * flat, math.sin(ahead + turn) * flat, math.sin(up)]
            )
            thing.location = middle + towards * reach
            thing.rotation_euler = (math.pi / 2 - up, 0, ahead + turn + math.pi / 2)
            thing.visible_camera = False
            bpy.context.scene.collection.objects.link(thing)
        return
    image = nodes.new("ShaderNodeTexEnvironment")
    image.image = bpy.data.images.load(job["light_file"])
    links.new(image.outputs["Color"], background.inputs["Color"])
    place = nodes.new("ShaderNodeMapping")
    place.inputs["Rotation"].default_value[2] = math.radians(job["seed"] % 360)
    source = nodes.new("ShaderNodeTexCoord")
    links.new(source.outputs["Generated"], place.inputs["Vector"])
    links.new(place.outputs["Vector"], image.inputs["Vector"])
    # Expose for the front of the pack, as a photographer would: add up the light that reaches a
    # card facing the camera from above the table.
    wide, high = image.image.size
    pixels = np.empty(wide * high * 4, dtype=np.float32)
    image.image.pixels.foreach_get(pixels)
    bright = pixels.reshape(high, wide, 4)[..., :3] @ [0.2126, 0.7152, 0.0722]
    up = ((np.arange(high) + 0.5) / high - 0.5)[:, None] * math.pi
    around = ((np.arange(wide) + 0.5) / wide - 0.5) * 2 * math.pi
    x, y = np.cos(around) * np.cos(up), -np.sin(around) * np.cos(up)
    turn = -math.radians(job["seed"] % 360)
    towards = np.array(job["camera"]["position"]) - middle
    towards = towards[:2] / np.linalg.norm(towards[:2])
    facing = (x * math.cos(turn) - y * math.sin(turn)) * towards[0]
    facing += (x * math.sin(turn) + y * math.cos(turn)) * towards[1]
    each = np.cos(up) * (math.pi / high) * (2 * math.pi / wide)
    reaching = float((bright * np.maximum(facing, 0) * (up > 0) * each).sum()) / math.pi
    background.inputs["Strength"].default_value = BRIGHTNESS / reaching


def set_engine(kind: str, samples: int, size: int) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = False
    scene.render.image_settings.file_format = "BMP"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if kind == "raster":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        scene.eevee.use_raytracing = True
        return
    scene.render.engine = "CYCLES"
    settings = bpy.context.preferences.addons["cycles"].preferences
    settings.compute_device_type = "METAL"
    settings.get_devices()
    for device in settings.devices:
        device.use = device.type == "METAL"
    if not any(device.use for device in settings.devices):
        raise RuntimeError("Blender found no graphics chip")
    cycles = scene.cycles
    cycles.device = "GPU"
    cycles.samples = samples
    cycles.use_adaptive_sampling = False
    cycles.max_bounces, cycles.diffuse_bounces, cycles.glossy_bounces = 6, 3, 3
    cycles.caustics_reflective = cycles.caustics_refractive = False
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cycles.denoising_prefilter = "ACCURATE"
    cycles.denoising_use_gpu = True


def clear() -> None:
    for group in (
        bpy.data.objects,
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.worlds,
    ):
        for thing in list(group):
            if getattr(thing, "type", "") not in ("RENDER_RESULT", "COMPOSITING"):
                group.remove(thing)


def draw(job: dict[str, Any]) -> None:
    clear()
    scene = bpy.context.scene
    set_engine(job["kind"], job["samples"], job["size"])
    with np.load(job["mesh"]) as pack:
        vertices, faces, uv, slots = (pack[k] for k in ("vertices", "faces", "uv", "material"))
    materials = [
        surface(
            f"pack {number}",
            item["colour"],
            None if item["colour"] else job["texture"],
            ROUGHNESS[item["finish"]],
            item["finish"] == "metal",
        )
        for number, item in enumerate(job["materials"])
    ]
    add_mesh("pack", vertices, faces, uv, slots, materials)
    size = float(job["pack_size"])
    add_sweep(job, size)
    add_light(job, size, np.array([0, 0, size / 2]))

    data = bpy.data.cameras.new("camera")
    data.sensor_fit = "HORIZONTAL"
    data.angle = math.radians(job["camera"]["field_of_view"])
    data.clip_start, data.clip_end = size / 100, size * 200
    camera = bpy.data.objects.new("camera", data)
    right, down, forward = np.array(job["camera"]["axes"])
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = right, -down, -forward
    matrix[:3, 3] = job["camera"]["position"]
    camera.matrix_world = matrix.T.tolist()
    scene.collection.objects.link(camera)
    scene.camera = camera
    if job["kind"] != "raster":
        scene.cycles.seed = job["seed"]
    scene.render.filepath = job["output"]
    bpy.ops.render.render(write_still=True)


def main() -> None:
    # Blender writes its own messages to the output. Keep the answers apart from them.
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    for line in sys.stdin:
        reply: dict[str, Any] = {}
        try:
            draw(json.loads(line))
        except Exception as problem:
            reply["problem"] = repr(problem)
        reply["peak_memory"] = peak_memory()
        with contextlib.suppress(BrokenPipeError):
            answers.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
