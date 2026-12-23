"""The commit hook refuses a planted secret, which is made here so that none is committed."""

import os
import random
import shutil
import string
import subprocess
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[2] / ".githooks"


def commit(folder: Path, text: str) -> subprocess.CompletedProcess[str]:
    (folder / "notes.txt").write_text(text)
    settings = ["user.name=T", "user.email=t@example.com", f"core.hooksPath={HOOKS}"]
    options = [part for setting in settings for part in ("-c", setting)]
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True, timeout=60)
    subprocess.run(["git", "add", "-A"], cwd=folder, check=True, timeout=60)
    return subprocess.run(
        ["git", *options, "commit", "-q", "-m", "Add notes"],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture(autouse=True)
def _gitleaks() -> None:
    # On the build server a missing scanner is a failure, never a skip.
    if shutil.which("gitleaks") is None and "CI" not in os.environ:
        pytest.skip("gitleaks is not installed")


def test_planted_secret_is_refused(tmp_path: Path) -> None:
    letters = random.Random(7).choices(string.ascii_letters + string.digits, k=36)
    result = commit(tmp_path, "token = " + "gh" + "p_" + "".join(letters) + "\n")
    assert result.returncode != 0
    assert "leaks found: 1" in result.stderr


def test_ordinary_text_is_accepted(tmp_path: Path) -> None:
    assert commit(tmp_path, "nothing to hide\n").returncode == 0
