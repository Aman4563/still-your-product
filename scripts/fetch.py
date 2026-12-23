"""Download the scanned products into .cache/scans, and the lights and backdrops into .cache/assets.

Usage: uv run python scripts/fetch.py

Archives are unpacked, one at a time. Each file must match the size and SHA-256 in sources.lock.
Items that are already there and still match are not downloaded again. Nothing in an archive is
ever run.
"""

import hashlib
import io
import shutil
import stat
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from stillyourproduct.products import ROOT, Source, load_products, read_lock

SCANS = ROOT / ".cache" / "scans"
ASSETS = ROOT / ".cache" / "assets"
ASSET_SITE = "https://dl.polyhaven.org/"
PAUSE_S = 2
USER_AGENT = "research-script/1.0"
"""Says what this is, a script, without naming its owner."""
UNPACKED_LIMIT = 200_000_000
FREE_DISK = 12_000_000_000


def check(body: bytes, source: Source) -> None:
    check_file(body, source.link, source.sha256, source.bytes)


def check_file(body: bytes, link: str, sha256: str, size: int) -> None:
    if len(body) != size or hashlib.sha256(body).hexdigest() != sha256:
        raise ValueError(f"{link} has changed: it doesn't match the lock file")


def unpack(body: bytes, folder: Path, *, limit: int = UNPACKED_LIMIT) -> None:
    """Unpack into ``folder``, replacing it. Check every entry before anything is written."""
    with zipfile.ZipFile(io.BytesIO(body)) as pack:
        entries = pack.infolist()
        for entry in entries:
            path = PurePosixPath(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if (
                path.is_absolute()
                or ".." in path.parts
                or any(character in entry.orig_filename for character in "\\:\0")
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR)
            ):
                raise ValueError(f"unsafe entry in the archive: {entry.orig_filename!r}")
        if sum(entry.file_size for entry in entries) > limit:
            raise ValueError("the archive is too large when unpacked")
        partial = folder.with_name(folder.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        # extractall stops at each entry's stated size, so the limit above holds.
        pack.extractall(partial)
    shutil.rmtree(folder, ignore_errors=True)
    partial.rename(folder)


def download(link: str, size: int) -> bytes:
    request = urllib.request.Request(link, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(request, timeout=120) as reply:  # noqa: S310
        body: bytes = reply.read(size + 1)
    return body


def fetch_assets(folder: Path = ASSETS) -> None:
    """The lights and backdrops. They are small, a few MB together."""
    folder.mkdir(parents=True, exist_ok=True)
    for link, (sha256, size) in read_lock().items():
        if not link.startswith(ASSET_SITE):
            continue
        saved = folder / PurePosixPath(link).name
        if saved.is_file():
            body = saved.read_bytes()
        else:
            body = download(link, size)
            time.sleep(PAUSE_S)
        check_file(body, link, sha256, size)
        saved.write_bytes(body)


def main() -> int:
    fetch_assets()
    SCANS.mkdir(parents=True, exist_ok=True)
    for product in load_products():
        if product.origin != "scanned":
            continue
        saved = SCANS / f"{product.id}.zip"
        if saved.is_file():
            body = saved.read_bytes()
        else:
            if shutil.disk_usage(SCANS).free < FREE_DISK:
                print("fetch: less than 12 GB of disk is free; stopping", file=sys.stderr)
                return 1
            body = download(product.source.link, product.source.bytes)
            time.sleep(PAUSE_S)
        check(body, product.source)
        saved.write_bytes(body)
        if not (SCANS / product.id).is_dir():
            unpack(body, SCANS / product.id)
        print(product.id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
