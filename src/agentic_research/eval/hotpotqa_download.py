"""Download and verify the pinned HotpotQA distractor validation data."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import httpx

HF_REVISION: Final = "1908d6afbbead072334abe2965f91bd2709910ab"
DEFAULT_DIR: Final = Path(".data/hotpotqa")


class HotpotError(ValueError):
    """HotpotQA data could not be downloaded, read or converted."""


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    filename: str
    sha256: str
    size: int
    format: Literal["parquet", "json"]


PRIMARY: Final = Source(
    name="huggingface",
    url=(
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
        f"{HF_REVISION}/distractor/validation-00000-of-00001.parquet"
    ),
    filename="hotpot_dev_distractor_v1.parquet",
    sha256="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    size=27_452_575,
    format="parquet",
)
# CMU serves an unversioned file; its bytes are pinned by the published checksum.
FALLBACK: Final = Source(
    name="cmu",
    url="http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
    filename="hotpot_dev_distractor_v1.json",
    sha256="4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea",
    size=46_320_117,
    format="json",
)
SOURCES: Final = (PRIMARY, FALLBACK)


def read_verified(path: Path, sources: Sequence[Source] = SOURCES) -> tuple[bytes, Source]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    for source in sources:
        if digest == source.sha256 and len(data) == source.size:
            return data, source
    raise HotpotError(
        f"{path}: sha256 {digest} does not match a pinned HotpotQA file; "
        "remove or replace the file and download it again"
    )


def _fetch(client: httpx.Client, source: Source, directory: Path) -> Path:
    dest = directory / source.filename
    fd, name = tempfile.mkstemp(prefix=f".{source.filename}.", suffix=".part", dir=directory)
    tmp = Path(name)
    try:
        digest = hashlib.sha256()
        size = 0
        with (
            os.fdopen(fd, "wb") as handle,
            client.stream("GET", source.url, follow_redirects=True) as response,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > source.size:
                    raise HotpotError(
                        f"{source.url}: response is larger than the pinned "
                        f"{source.size} bytes; nothing was saved"
                    )
                digest.update(chunk)
                handle.write(chunk)
        actual = digest.hexdigest()
        if size != source.size or actual != source.sha256:
            raise HotpotError(
                f"{source.url}: checksum mismatch (got {size} bytes, sha256 {actual}; "
                f"expected {source.size} bytes, sha256 {source.sha256}); nothing was saved"
            )
        try:
            os.link(tmp, dest)
        except FileExistsError:
            # Another download published the same file first.
            read_verified(dest, (source,))
        return dest
    finally:
        tmp.unlink(missing_ok=True)


def _download(client: httpx.Client, directory: Path, sources: Sequence[Source]) -> Path:
    errors: list[str] = []
    for source in sources:
        try:
            return _fetch(client, source, directory)
        except httpx.HTTPError as exc:
            message = f"{source.name}: {type(exc).__name__}: {exc}"
            errors.append(message)
            print(f"download failed: {message}", file=sys.stderr)
    raise HotpotError("could not download HotpotQA: " + "; ".join(errors))


def download(
    directory: Path = DEFAULT_DIR,
    *,
    client: httpx.Client | None = None,
    sources: Sequence[Source] = SOURCES,
) -> Path:
    """Reuse a verified cached file or download the first available source.

    Only network and HTTP errors move on to the fallback. A checksum mismatch
    is an error and never falls back to another source.
    """
    for source in sources:
        cached = directory / source.filename
        if cached.exists() or cached.is_symlink():
            read_verified(cached, (source,))
            return cached
    directory.mkdir(parents=True, exist_ok=True)
    if client is None:
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as own:
            return _download(own, directory, sources)
    return _download(client, directory, sources)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="download directory")
    args = parser.parse_args(argv)
    try:
        path = download(args.dir)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
