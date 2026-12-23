"""Time a way of drawing, and check that its labels can be read.

Usage: uv run python -m render.spike paths|raster [samples] [--scans FOLDER]

Five scanned products of the development part, six shots each. The pictures show real brands, so
they stay in .cache. It stops and exits with 1 when a limit is missed.
"""

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image

from render.blender import BlenderEngine
from render.render import FlatEngine, RenderResult, look, point_on, render
from render.scene import (
    SCANS,
    SIZE,
    Bools,
    Bytes,
    Floats,
    Scene,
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
"""The least for any one picture before it is flagged for review."""
CONTRAST = 0.70
"""Least middle value of the contrast of fine detail, as a share of the texture's."""
CONTRAST_WORST = 0.45
"""The least for any one picture before it is flagged for review. The floors were set by looking at
the lowest-contrast shot of each of the five hardest development packs at full size, down to the
glossiest jar under warm light at 0.54 whose print still reads, not guessed. See docs/method.md."""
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


def flag(alike: float, contrast: float) -> str | None:
    """Why a single shot needs a person to look, or None. A full run flags every shot below a floor
    and shows it for review; it is never quietly accepted or dropped."""
    if math.isnan(alike) or math.isnan(contrast):
        return f"not measurable (match {alike}, contrast {contrast})"
    if contrast < CONTRAST_WORST:
        return f"low contrast {contrast:.3f}"
    if alike < ALIKE_WORST:
        return f"low match {alike:.3f}"
    return None


def spread(images: Sequence[Bytes]) -> dict[str, float]:
    """The largest and the typical difference between repeated draws of one shot, in 0-255 levels,
    and the share of pixels that differ by more than the two levels a sham check would allow."""
    diffs = [np.abs(a.astype(int) - b.astype(int)) for a, b in itertools.combinations(images, 2)]
    over = np.stack([d.max(2) > 2 for d in diffs]).any(0)
    return {
        "max_level_diff": int(max(int(d.max()) for d in diffs)),
        "share_over_2_levels": round(float(over.mean()), 5),
        "mean_level_diff": round(float(np.mean([d.mean() for d in diffs])), 4),
    }


def fingerprint(result: RenderResult) -> str:
    """A hash of everything a scorer is handed: the mask, the map of the change, the shares, the
    areas and the letter height. Repeated draws must give the same, whatever the picture does."""
    digest = hashlib.sha256()
    digest.update(result.mask.tobytes())
    digest.update(result.changed.tobytes())
    extra = (result.share, result.changed_area, result.box_area, result.letter_height)
    digest.update(repr(extra).encode())
    return digest.hexdigest()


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


def repeats(
    engine: BlenderEngine, product: Product, scene: Scene, folder: Path
) -> dict[str, object]:
    """Draw three shots three times each. The picture may vary from one draw to the next; the mask,
    the map, the shares and the letter height must not. Measures the spread raw and after JPEG, over
    all three pairs, and saves the largest difference picture."""
    per_shot: list[dict[str, object]] = []
    identical = True
    worst_jpeg, worst_raw, worst_picture = 0, 0, None
    for number, shot in enumerate(shots(product)[1:4], start=1):
        camera = aim(scene.mesh, shot)
        mask = look(scene.mesh, camera).mask
        raws = [engine.draw(scene, camera, shot) for _ in range(3)]
        runs = [render(product, shot, scene=scene, engine=engine) for _ in range(3)]
        jpegs = [r.image() for r in runs]
        raw_spread, jpeg_spread = spread(raws), spread(jpegs)
        here = len({fingerprint(r) for r in runs}) == 1
        identical = identical and here
        pair = np.abs(jpegs[0].astype(int) - jpegs[1].astype(int)).max(2)
        per_shot.append(
            {
                "shot": number,
                "light": shot.light,
                "jpeg_quality": shot.jpeg_quality,
                "raw": raw_spread,
                "jpeg": jpeg_spread,
                "share_over_2_on_pack": round(float((pair > 2)[mask].mean()), 5),
                "pictures_differ": len({r.sha256 for r in runs}) == 3,
                "scoring_identical": here,
            }
        )
        if int(jpeg_spread["max_level_diff"]) >= worst_jpeg:
            worst_jpeg, worst_picture = int(jpeg_spread["max_level_diff"]), pair
        worst_raw = max(worst_raw, int(raw_spread["max_level_diff"]))
    if worst_picture is not None:
        shown = np.clip(worst_picture * 12, 0, 255).astype(np.uint8)
        Image.fromarray(shown).save(folder / "repeat-difference.png")
    return {
        "exact_identical": identical,
        "worst_raw_level_diff": worst_raw,
        "worst_jpeg_level_diff": worst_jpeg,
        "per_shot": per_shot,
    }


def verdict(
    rows: list[dict[str, object]],
    places: dict[str, float],
    repeat: dict[str, object],
    calc_peak_gb: float,
    engine_name: str = "",
) -> dict[str, object]:
    """Judge a finished run from its rows, with no rendering. flag() is called on every shot; a shot
    below a floor (or not measurable) is named in `flagged` and fails the `legible` limit, so the
    run fails. This is the batch's flag-for-review safety net, exercised without Blender."""
    seconds = statistics.median(float(str(row["seconds"])) for row in rows)
    alike_all = [float(str(row["alike"])) for row in rows]
    contrast_all = [float(str(row["contrast"])) for row in rows]
    flagged = [
        f"{row['product']} shot {row['shot']}: {reason}"
        for row in rows
        if (reason := flag(float(str(row["alike"])), float(str(row["contrast"]))))
    ]
    median_with = statistics.median(float(str(r["with_scoring"])) for r in rows)
    hours = median_with * FULL_SET / 3600
    summary: dict[str, object] = {
        "engine": engine_name,
        "median_seconds": seconds,
        "slowest": max(float(str(row["seconds"])) for row in rows),
        "median_with_scoring": median_with,
        "peak_gb": max(float(str(row["peak_gb"])) for row in rows),
        "calculations_peak_gb": round(calc_peak_gb, 2),
        "alike": statistics.median(alike_all),
        "alike_worst": min(alike_all),
        "contrast": statistics.median(contrast_all),
        "contrast_worst": min(contrast_all),
        "flagged": flagged,
        "picture_spread": repeat,
        "places": places,
        "full_set_hours": round(hours, 1),
    }
    summary["limits_met"] = {
        "time": seconds <= SECONDS,
        "memory": float(str(summary["peak_gb"])) <= MEMORY / 1024**3,
        "legible": statistics.median(alike_all) >= ALIKE
        and statistics.median(contrast_all) >= CONTRAST
        and not flagged,
        "places": all(v <= (2 if "corner" in k else 1) for k, v in places.items()),
        "scoring_identical": bool(repeat["exact_identical"]),
        "full_set": hours <= FULL_HOURS,
    }
    return summary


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
                        "flag": flag(alike, contrast),
                        "peak_gb": round(result.peak_memory / 1024**3, 2),
                    }
                )
                print(rows[-1], flush=True)
        again = products[PRODUCTS[1]]
        again_scene = load_scene(again, scans=options.scans)
        repeat = repeats(engine, again, again_scene, folder)
    print(json.dumps(repeat, indent=2), flush=True)
    summary = verdict(rows, places, repeat, exact_engine.peak_memory() / 1024**3, engine.name)
    (folder / "result.json").write_text(json.dumps([summary, rows], indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for line in cast(list[str], summary["flagged"]):
        print("FLAGGED FOR REVIEW:", line, flush=True)
    limits = cast(dict[str, bool], summary["limits_met"])
    return 0 if all(limits.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
