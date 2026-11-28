"""Verified compression of historical parity reports."""

import argparse
import fcntl
import re
from pathlib import Path

from weinstein_storage import (
    compress_verified,
    csv_exists,
    sha256_file,
)

EVENT_FILES = (
    "sim_D_replay_events.csv",
    "sim_E_strict_events.csv",
    "sim_F_base_events.csv",
)

REQUIRED_FILES = EVENT_FILES + (
    "sim_F_meta_equity.csv",
)

LOCK_FILE = "/tmp/weinstein_daily_parity.lock"


def historical_runs(root):
    runs = sorted(
        (
            p for p in root.iterdir()
            if p.is_dir()
            and not p.is_symlink()
            and re.fullmatch(r"\d{8}_\d{6}", p.name)
        ),
        key=lambda p: p.name,
        reverse=True,
    )

    # Never compress the two newest directories.
    return [
        p for p in runs[2:5]
        if all(csv_exists(p / name) for name in REQUIRED_FILES)
    ]


def optimize(root, apply=False):
    saved = 0

    for run in historical_runs(root):
        for name in EVENT_FILES:
            source = run / name

            if not source.is_file() or source.is_symlink():
                continue

            before = source.stat().st_size

            if not apply:
                print(f"DRY RUN: {source} ({before:,} bytes)")
                continue

            archive = compress_verified(source)

            if archive.is_symlink():
                raise ValueError(f"Unexpected symlink: {archive}")

            if sha256_file(source) != sha256_file(
                archive, compressed=True
            ):
                raise ValueError(f"Verification failed: {source}")

            after = archive.stat().st_size

            if after >= before:
                print(f"SKIP: No compression benefit: {source}")
                continue

            # Ensure archive contents and directory entry are durable.
            import os

            with archive.open("rb") as stream:
                os.fsync(stream.fileno())

            directory_fd = os.open(
                source.parent, os.O_RDONLY | os.O_DIRECTORY
            )

            try:
                os.fsync(directory_fd)
                source.unlink()
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)

            saved += before - after

            print(
                f"COMPRESSED: {source.name}: "
                f"{before:,} -> {after:,} bytes"
            )

    print(f"Bytes saved: {saved:,}")
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("output/daily_parity"),
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    with open(LOCK_FILE, "a") as lock:
        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            print("SKIP: Daily parity execution is active")
            return

        optimize(args.root, apply=args.apply)


if __name__ == "__main__":
    main()
