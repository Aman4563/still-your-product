import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load() -> ModuleType:
    path = ROOT / "scripts" / "check_public_text.py"
    spec = importlib.util.spec_from_file_location("check_public_text", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load()


def repo(folder: Path, message: str = "Start") -> Path:
    identity = ["-c", "user.name=T", "-c", "user.email=t@example.com"]
    for arguments in (
        ["init", "-q"],
        ["add", "-A"],
        [*identity, "commit", "-q", "--allow-empty", "--no-verify", "-m", message],
    ):
        subprocess.run(["git", *arguments], cwd=folder, check=True, timeout=60)
    return folder


def test_this_repository_is_clean() -> None:
    assert check.problems(ROOT) == []


@pytest.mark.parametrize(
    "text",
    ["the first test", "Best checker", "guaranteed", "it guarantees this", "a verified result"],
)
def test_strong_claims_are_found(text: str) -> None:
    assert len(check.text_problems("a.md", text)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Task 3 adds it",
        "task-3",
        "gate 2",
        "see the ruling",
        "milestones",
        "docs/sdd/notes.md",
        "/Users/someone/x",
    ],
)
def test_private_references_are_found_in_prose_and_data(text: str) -> None:
    assert check.text_problems("a.md", text)
    assert check.text_problems("a.json", text, claims=False)


@pytest.mark.parametrize("text", ["each task has tests", "firsthand", "bestow", "a measured rate"])
def test_plain_words_pass(text: str) -> None:
    assert check.text_problems("a.md", text) == []


def test_line_numbers_are_reported() -> None:
    assert check.text_problems("a.md", "One.\nThe best.") == ["a.md:2: 'best'"]


def test_planted_file_and_commit_message_are_found(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("The best checker.\n")
    found = check.problems(repo(tmp_path, "Finish task 9"))
    assert len(found) == 2
    assert found[0].startswith("README.md:1:")
    assert found[1].startswith("commit ")


def test_picture_of_a_pack_is_refused(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "pack.PNG").write_bytes(b"\x89PNG")
    (tmp_path / "products" / "invented").mkdir(parents=True)
    found = check.problems(repo(tmp_path))
    assert found == ["docs/pack.PNG: pictures and 3D files belong in products/invented only"]


def test_invented_products_may_have_pictures() -> None:
    assert not check.is_stray_picture("products/invented/a/label.png")
    assert check.is_stray_picture("products/invented-not/label.png")


def test_a_font_needs_its_licence_beside_it(tmp_path: Path) -> None:
    folder = tmp_path / "products/invented/fonts/a"
    folder.mkdir(parents=True)
    (folder / "A.ttf").write_bytes(b"\xff\x00")
    assert check.file_problems(tmp_path, "products/invented/fonts/a/A.ttf")
    (folder / "OFL.txt").write_text("licence", encoding="utf-8")
    assert check.file_problems(tmp_path, "products/invented/fonts/a/A.ttf") == []
    (tmp_path / "B.ttf").write_bytes(b"\xff\x00")
    assert check.file_problems(tmp_path, "B.ttf")
