"""Time a way of drawing, and check that its labels can be read.

Usage: uv run python -m render.spike paths|raster [samples] [--scans FOLDER]

Five scanned products of the development part, six shots each. The pictures show real brands, so
they stay in .cache. It stops and exits with 1 when a limit is missed.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from render.blender import BlenderEngine
from render.render import FlatEngine, look, point_on, render
from render.scene import (
    SCANS,
    SIZE,
    Bools,
    Bytes,
    Floats,
    Shot,
    aim,
    camera_shots,
    load_scene,
    reference_shot,
)
from render.targets import checkerboard, letter_bar, measured_bar, nearest_corner
from stillyourproduct.products import ROOT, Product, load_products

PRODUCTS = (
    "Black_Forest_Fruit_Snacks_Juicy_Filled_Centers_10_pouches_9_oz_total",
    "Crayola_Crayons_24_count",
    "Polar_Herring_Fillets_Smoked_Peppered_705_oz_total",
    "Twinlab_100_Whey_Protein_Fuel_Chocolate",
    "Twinlab_Nitric_Fuel",
)
"""Two boxes, a can, a jar and a bottle."""
SECONDS = 5.0
MEMORY = 2 * 1024**3
ALIKE = 0.90
"""Least middle value of how well fine detail lines up with the texture. 1 is the same."""
ALIKE_WORST = 0.80
"""The least for any one picture."""
CONTRAST = 0.80
"""Least middle value of the contrast of fine detail, as a share of the texture's."""
PATCH = 48
FULL_SET = 2970
FULL_HOURS = 8.0


def _fine(picture: Bytes, mask: Bools) -> Floats:
    """Fine detail in brightness, as a logarithm, after taking out how bright the pack is."""
    grey = picture.astype(float) @ [0.2126, 0.7152, 0.0722] / 255
    linear = np.where(grey <= 0.04045, grey / 12.92, ((grey + 0.055) / 1.055) ** 2.4)
    log = np.log(linear / linear[mask].mean() + 0.05)
    size = 15
    sums = np.pad(np.pad(log, size // 2, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    around = sums[size:, size:] - sums[:-size, size:] - sums[size:, :-size] + sums[:-size, :-size]
    found: Floats = log - around / size**2
    return found


def legibility(drawn: Bytes, exact: Bytes, mask: Bools) -> tuple[float, float]:
    """Compare a picture with the bare texture, seen by the same camera at the same size.

    Uses the quarter of the 48-pixel patches in which the texture has the most fine detail: the
    print. Returns the middle correlation and the middle ratio of contrast.
    """
    one, two = _fine(drawn, mask), _fine(exact, mask)
    pairs = []
    for y in range(0, SIZE - PATCH, PATCH):
        for x in range(0, SIZE - PATCH, PATCH):
            window = np.s_[y : y + PATCH, x : x + PATCH]
            if mask[window].all():
                pairs.append((float(two[window].std()), one[window], two[window]))
    pairs.sort(key=lambda pair: -pair[0])
    chosen = pairs[: max(1, len(pairs) // 4)]
    alike = [float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for _, a, b in chosen]
    ratio = [float(a.std() / b.std()) for _, a, b in chosen]
    return statistics.median(alike), statistics.median(ratio)


def shots(product: Product) -> list[Shot]:
    return [reference_shot(product), *camera_shots(product, 5)]


def check_places(engine: BlenderEngine) -> dict[str, float]:
    """How far the engine puts test targets from where they belong, in pixels."""
    worst: dict[str, float] = {}
    for turn in (0.0, 30.0):
        board = checkerboard()
        camera = aim(board.scene.mesh, board.shot(turn))
        picture = engine.draw(board.scene, camera, board.shot(turn))
        places, _ = camera.project(np.array(board.corners))
        off = [np.hypot(*(np.array(nearest_corner(picture, list(p))) - p)) for p in places]
        worst[f"corner at {turn:.0f}"] = round(float(max(off)), 2)
        bar = letter_bar()
        result = render(bar.product, bar.shot(turn), scene=bar.scene, engine=engine)
        if bar.scene.letter is None or result.letter_height is None:
            raise ValueError("the test target has no letter")
        top = point_on(bar.scene.mesh, bar.scene.letter.u, bar.scene.letter.top)
        column = float(aim(bar.scene.mesh, bar.shot(turn)).project(top)[0][0])
        off_by = measured_bar(result.image(), column) - result.letter_height
        worst[f"letter at {turn:.0f}"] = round(abs(off_by), 2)
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["paths", "raster"])
    parser.add_argument("samples", nargs="?", type=int)
    parser.add_argument("--scans", type=Path, default=SCANS)
    options = parser.parse_args()
    products = {p.id: p for p in load_products("dev")}
    exact_engine = FlatEngine()
    rows = []
    with BlenderEngine(options.kind, options.samples) as engine:
        folder = ROOT / ".cache" / "spike" / engine.name.replace(", ", "-").replace(" ", "-")
        folder.mkdir(parents=True, exist_ok=True)
        places = check_places(engine)
        print(places, flush=True)
        for name in PRODUCTS:
            product = products[name]
            scene = load_scene(product, scans=options.scans)
            # A changed picture has a new texture each time. Count that work for every picture.
            scene = type(scene)(scene.mesh, scene.texture, scene.letter)
            for number, shot in enumerate(shots(product)):
                start = time.perf_counter()
                result = render(product, shot, scene=scene, engine=engine)
                everything = time.perf_counter() - start
                camera = aim(scene.mesh, shot)
                exact = exact_engine.draw(scene, camera, shot, shaded=False)
                alike, contrast = legibility(result.image(), exact, look(scene.mesh, camera).mask)
                (folder / f"{name}-{number}.jpg").write_bytes(result.picture)
                Image.fromarray(exact).save(folder / f"{name}-{number}-texture.png")
                rows.append(
                    {
                        "product": name,
                        "shot": number,
                        "seconds": round(result.seconds, 2),
                        "with_scoring": round(everything, 2),
                        "alike": round(alike, 3),
                        "contrast": round(contrast, 3),
                        "peak_gb": round(result.peak_memory / 1024**3, 2),
                    }
                )
                print(rows[-1], flush=True)
        again = products[PRODUCTS[1]]
        scene = load_scene(again, scans=options.scans)
        same = {render(again, shots(again)[1], scene=scene, engine=engine).sha256 for _ in range(3)}
    seconds = statistics.median(float(str(row["seconds"])) for row in rows)
    alike_all = [float(str(row["alike"])) for row in rows]
    summary = {
        "engine": engine.name,
        "median_seconds": seconds,
        "slowest": max(float(str(row["seconds"])) for row in rows),
        "median_with_scoring": statistics.median(float(str(r["with_scoring"])) for r in rows),
        "peak_gb": max(float(str(row["peak_gb"])) for row in rows),
        "calculations_peak_gb": round(exact_engine.peak_memory() / 1024**3, 2),
        "alike": statistics.median(alike_all),
        "alike_worst": min(alike_all),
        "contrast": statistics.median(float(str(row["contrast"])) for row in rows),
        "same_hash": len(same) == 1,
        "places": places,
    }
    hours = float(str(summary["median_with_scoring"])) * FULL_SET / 3600
    summary["full_set_hours"] = round(hours, 1)
    limits = {
        "time": seconds <= SECONDS,
        "memory": float(str(summary["peak_gb"])) <= MEMORY / 1024**3,
        "legible": float(str(summary["alike"])) >= ALIKE
        and min(alike_all) >= ALIKE_WORST
        and float(str(summary["contrast"])) >= CONTRAST,
        "places": all(v <= (2 if "corner" in k else 1) for k, v in places.items()),
        "same_hash": len(same) == 1,
        "full_set": hours <= FULL_HOURS,
    }
    summary["limits_met"] = limits
    (folder / "result.json").write_text(json.dumps([summary, rows], indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if all(limits.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
