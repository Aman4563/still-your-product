import hashlib
import importlib.util
import io
import stat
import urllib.request
import zipfile
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from stillyourproduct.products import Source


def load() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "fetch.py"
    spec = importlib.util.spec_from_file_location("fetch", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = load()


def archive(*files: tuple[str, bytes]) -> bytes:
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w", zipfile.ZIP_DEFLATED) as pack:
        for name, content in files:
            pack.writestr(name, content)
    return body.getvalue()


def source(body: bytes) -> Source:
    return Source(
        link="https://example.com/a.zip",
        licence="CC BY 4.0",
        credit="A by B",
        sha256=hashlib.sha256(body).hexdigest(),
        bytes=len(body),
        read_on=date(2026, 12, 23),
    )


def test_good_archive_is_unpacked(tmp_path: Path) -> None:
    fetch.unpack(archive(("a/", b""), ("a/b.txt", b"hello")), tmp_path / "out")
    assert (tmp_path / "out/a/b.txt").read_bytes() == b"hello"


@pytest.mark.parametrize(
    "name", ["../b.txt", "a/../../b.txt", "/b.txt", "a\\..\\b.txt", "C:/b.txt"]
)
def test_path_outside_the_folder_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        fetch.unpack(archive(("ok.txt", b""), (name, b"x")), tmp_path / "out")
    assert list(tmp_path.rglob("*")) == []


def test_link_is_refused(tmp_path: Path) -> None:
    entry = zipfile.ZipInfo("link")
    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w") as pack:
        pack.writestr(entry, "/etc/passwd")
    with pytest.raises(ValueError, match="unsafe"):
        fetch.unpack(body.getvalue(), tmp_path / "out")


def test_archive_that_grows_too_much_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="too large"):
        fetch.unpack(archive(("zeros", bytes(2000))), tmp_path / "out", limit=1000)


def test_changed_download_is_refused() -> None:
    fetch.check(b"abc", source(b"abc"))
    with pytest.raises(ValueError, match="changed"):
        fetch.check(b"abd", source(b"abc"))


def test_download_names_itself_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        sent.append(request.get_header("User-agent"))
        return io.BytesIO(b"body")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert fetch.download("https://example.com/a.zip", 4) == b"body"
    assert sent == ["research-script/1.0"]


def test_changed_backdrop_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = fetch.ASSET_SITE + "a/wood.jpg"
    good = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setattr(fetch, "read_lock", lambda: {link: (good, 4), "b.json": (good, 4)})
    (tmp_path / "wood.jpg").write_bytes(b"good")
    fetch.fetch_assets(tmp_path)
    (tmp_path / "wood.jpg").write_bytes(b"evil")
    with pytest.raises(ValueError, match="changed"):
        fetch.fetch_assets(tmp_path)
