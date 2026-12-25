"""The engine that hands pictures to Blender, which runs as a separate program."""

import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from render.scene import ASSETS, FIELD_OF_VIEW, SIZE, Bytes, Camera, Scene, Shot
from stillyourproduct.products import ROOT

WORK = ROOT / ".cache" / "blender-work"
"""Textures on their way to Blender. A scan that was changed never leaves ``.cache``."""
PYTHON = ROOT / ".cache" / "blender-env" / "bin" / "python"
"""A Python 3.13 with ``bpy``. docs/renderer.md says how to make it."""
WORKER = Path(__file__).with_name("blender_worker.py")
SAMPLES = {"paths": 64, "raster": 32}


class BlenderEngine:
    """Use as a context manager, so that Blender is closed at the end."""

    def __init__(self, kind: Literal["paths", "raster"], samples: int | None = None) -> None:
        self.kind = kind
        self.samples = samples or SAMPLES[kind]
        self.name = f"blender {kind}, {self.samples} samples"
        self._peak = 0
        WORK.mkdir(parents=True, exist_ok=True)
        self._folder = tempfile.TemporaryDirectory(prefix="render-", dir=WORK)
        self._log = (Path(self._folder.name) / "log.txt").open("w+", encoding="utf-8")
        self._process = subprocess.Popen(  # noqa: S603
            [PYTHON, "-I", WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
        )

    def __enter__(self) -> "BlenderEngine":
        return self

    def __exit__(self, *_: object) -> None:
        if self._process.stdin:
            self._process.stdin.close()
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        if self._process.stdout:
            self._process.stdout.close()
        self._log.close()
        self._folder.cleanup()

    def draw(self, scene: Scene, camera: Camera, shot: Shot) -> Bytes:
        folder, mesh = Path(self._folder.name), scene.mesh
        np.savez(
            folder / "mesh.npz",
            vertices=mesh.vertices,
            faces=mesh.faces,
            uv=mesh.uv,
            material=mesh.material,
        )
        texture = scene.texture_file
        if texture is None:
            texture = folder / "texture.bmp"
            Image.fromarray(scene.texture).save(texture)
        output = folder / "picture.bmp"
        output.unlink(missing_ok=True)
        job = {
            "kind": self.kind,
            "samples": self.samples,
            "size": SIZE,
            "seed": shot.seed,
            "mesh": str(folder / "mesh.npz"),
            "texture": str(texture),
            "materials": [asdict(material) for material in mesh.materials],
            "pack_size": float(np.ptp(mesh.vertices, axis=0).max()),
            "light": shot.light,
            "light_file": str(ASSETS / f"{shot.light}_1k.hdr"),
            "backdrop": shot.backdrop,
            "backdrop_file": str(ASSETS / f"{shot.backdrop}_diff_1k.jpg"),
            "camera": {
                "position": camera.position.tolist(),
                "axes": camera.axes.tolist(),
                "field_of_view": FIELD_OF_VIEW,
            },
            "output": str(output),
        }
        if not self._process.stdin or not self._process.stdout:
            raise RuntimeError("Blender has no input or output")
        self._process.stdin.write(json.dumps(job) + "\n")
        self._process.stdin.flush()
        answer = self._process.stdout.readline()
        reply = json.loads(answer) if answer else {"problem": "Blender stopped"}
        self._peak = max(self._peak, int(reply.get("peak_memory", 0)))
        if "problem" in reply or not output.is_file():
            self._log.flush()
            end = (folder / "log.txt").read_text(encoding="utf-8")[-2000:]
            raise RuntimeError(f"{reply.get('problem', 'no picture')}\n{end}")
        with Image.open(output) as picture:
            return np.asarray(picture.convert("RGB"))

    def peak_memory(self) -> int:
        return self._peak
