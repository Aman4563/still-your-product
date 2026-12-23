#!/usr/bin/env python3
"""Fail if text anyone can read makes a claim that is too strong, or points at private notes.

Usage: python3 scripts/check_public_text.py

Reads every tracked file, new files that aren't ignored, and all commit messages. It also refuses
pictures and 3D files outside the folder for invented products, because the scanned packs carry
real brands. Exit 0 when clean, 1 with one line per problem, 2 if Git fails. Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_S = 60

# This script and its test must name the words. The licence text isn't ours to edit.
EXEMPT = frozenset({"LICENSE", "scripts/check_public_text.py", "tests/unit/test_public_text.py"})
# Data and lock files hold other people's names, so only the private references are looked for.
DATA_SUFFIXES = frozenset({".json", ".lock"})
PICTURES = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".tif", ".tiff", ".bmp", ".pdf"}
    | {".obj", ".mtl", ".glb", ".gltf", ".blend", ".fbx", ".usdz", ".zip"}
)
PICTURE_FOLDER = "products/invented"
# Unchanged open-licence fonts. They aren't text, and each one has its licence beside it.
FONT_FOLDER = "products/invented/fonts"

CLAIM = re.compile(r"\b(first|best|guarantee[ds]?|guaranteeing|verified)\b", re.IGNORECASE)
PRIVATE = re.compile(
    r"\b(milestones?|rulings?)\b|\b(tasks?|gates?)[-_\s]*#?\s*\d+|\bdocs/(sdd|plans|research)\b"
    r"|/Users/|git projects",
    re.IGNORECASE,
)


def text_problems(name: str, text: str, *, claims: bool = True) -> list[str]:
    """One line per word or reference in ``text`` that must not be public."""
    found = []
    for pattern in (CLAIM, PRIVATE) if claims else (PRIVATE,):
        for match in pattern.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            found.append(f"{name}:{line}: {match.group()!r}")
    return found


def is_stray_picture(name: str) -> bool:
    """Whether this is a picture, 3D file or archive that could show a real brand."""
    path = PurePosixPath(name)
    return path.suffix.lower() in PICTURES and not path.is_relative_to(PICTURE_FOLDER)


def is_bundled_font(root: Path, name: str) -> bool:
    path = PurePosixPath(name)
    return (
        path.suffix == ".ttf"
        and path.is_relative_to(FONT_FOLDER)
        and (root / path.parent / "OFL.txt").is_file()
    )


def file_problems(root: Path, name: str) -> list[str]:
    if is_stray_picture(name):
        return [f"{name}: pictures and 3D files belong in {PICTURE_FOLDER} only"]
    if is_bundled_font(root, name):
        return []
    path = root / name
    if name in EXEMPT or not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [f"{name}: not UTF-8 text, so it can't be checked"]
    return text_problems(name, text, claims=path.suffix not in DATA_SUFFIXES)


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, check=True, timeout=TIMEOUT_S
    ).stdout.decode("utf-8", "replace")


def problems(root: Path) -> list[str]:
    listed = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    found = [line for name in listed.split("\0") if name for line in file_problems(root, name)]
    for record in git(root, "log", "--format=%h%x1f%B%x1e").split("\x1e"):
        commit, _, message = record.strip().partition("\x1f")
        found += text_problems(f"commit {commit}", message)
    return found


def main() -> int:
    try:
        found = problems(ROOT)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"check-public-text: {error}", file=sys.stderr)
        return 2
    for line in found:
        print(line)
    print(f"check-public-text: {len(found)} problems", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
