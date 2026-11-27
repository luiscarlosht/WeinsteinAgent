"""Shared storage utilities for WeinsteinAgent."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd


def resolve_csv(path: str | Path) -> Path:
    """Resolve an existing plain or gzip-compressed CSV."""
    path = Path(path)

    if path.is_file():
        return path

    if path.suffix == ".gz":
        alternate = path.with_suffix("")
    else:
        alternate = Path(f"{path}.gz")

    if alternate.is_file():
        return alternate

    raise FileNotFoundError(
        f"Neither {path} nor {alternate} exists"
    )


def csv_exists(path: str | Path) -> bool:
    """Check whether either CSV representation exists."""
    try:
        resolve_csv(path)
        return True
    except FileNotFoundError:
        return False


def read_csv_any(path: str | Path, **kwargs):
    """Read plain or gzip-compressed CSV transparently."""
    return pd.read_csv(resolve_csv(path), **kwargs)


def sha256_file(path: str | Path, compressed=False) -> str:
    """Calculate SHA-256 over original or decompressed bytes."""
    digest = hashlib.sha256()
    opener = gzip.open if compressed else open

    with opener(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def compress_verified(
    source: str | Path,
    level: int = 6,
) -> Path:
    """Create and verify a gzip copy without deleting source."""
    source = Path(source)

    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Invalid source: {source}")

    if source.suffix == ".gz":
        raise ValueError("Source is already compressed")

    destination = Path(f"{source}.gz")
    expected_hash = sha256_file(source)

    if destination.exists():
        if sha256_file(destination, compressed=True) != expected_hash:
            raise ValueError(
                f"Existing archive differs: {destination}"
            )
        return destination

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{source.name}.",
        suffix=".tmp",
        dir=source.parent,
    )
    os.close(fd)
    temporary = Path(temporary_name)

    try:
        with source.open("rb") as original:
            with gzip.open(
                temporary, "wb", compresslevel=level
            ) as compressed:
                shutil.copyfileobj(
                    original, compressed, 1024 * 1024
                )

        if sha256_file(temporary, compressed=True) != expected_hash:
            raise ValueError("Compression verification failed")

        if sha256_file(source) != expected_hash:
            raise ValueError("Source changed during compression")

        # Publish without overwriting an existing archive.
        os.link(temporary, destination)

        return destination

    finally:
        temporary.unlink(missing_ok=True)
