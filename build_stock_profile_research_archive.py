#!/usr/bin/env python3

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd


PARITY_DIR = Path("output/daily_parity")
RESEARCH_DIR = Path("research/profile_history")
ARCHIVE_DIR = RESEARCH_DIR / "latest_complete_archive"


REQUIRED_FILES = {
    "D": "sim_D_replay_events.csv",
    "E": "sim_E_strict_events.csv",
    "F_BASE": "sim_F_base_events.csv",
    "F_EQUITY": "sim_F_meta_equity.csv",
}


def newest_complete_run() -> Path:
    candidates = []

    for run_dir in PARITY_DIR.iterdir():
        if not run_dir.is_dir():
            continue

        if all((run_dir / filename).exists() for filename in REQUIRED_FILES.values()):
            candidates.append(run_dir)

    if not candidates:
        raise FileNotFoundError("No complete daily parity run was found.")

    return sorted(candidates, key=lambda p: p.name)[-1]


def detect_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    lookup = {str(c).strip().lower(): str(c) for c in columns}

    for candidate in candidates:
        found = lookup.get(candidate.lower())
        if found:
            return found

    return None


def read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    if path.name.endswith(".gz"):
        return pd.read_csv(path, compression="gzip", **kwargs)

    return pd.read_csv(path, **kwargs)


def compress_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    with src.open("rb") as input_file, gzip.open(dst, "wb", compresslevel=9) as output_file:
        shutil.copyfileobj(input_file, output_file)


def summarize_events(path: Path, profile: str) -> tuple[pd.DataFrame, dict]:
    chunks = []

    total_rows = 0
    min_date = None
    max_date = None

    for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
        total_rows += len(chunk)

        date_col = detect_column(
            chunk.columns,
            ["date", "timestamp", "ts", "signal_date", "event_date"],
        )
        signal_col = detect_column(
            chunk.columns,
            ["signal", "side", "action", "signal_kind"],
        )
        reason_col = detect_column(
            chunk.columns,
            ["reason", "signal_reason"],
        )
        regime_col = detect_column(
            chunk.columns,
            ["regime", "market_regime"],
        )
        ticker_col = detect_column(
            chunk.columns,
            ["ticker", "symbol"],
        )

        if date_col is None:
            raise ValueError(f"No date column found in {path}")

        dates = pd.to_datetime(chunk[date_col], errors="coerce", utc=True)
        valid = dates.notna()

        compact = pd.DataFrame({
            "date": dates[valid].dt.strftime("%Y-%m-%d"),
            "profile": profile,
            "signal": (
                chunk.loc[valid, signal_col].astype(str).str.upper()
                if signal_col
                else "UNKNOWN"
            ),
            "reason": (
                chunk.loc[valid, reason_col].fillna("").astype(str)
                if reason_col
                else ""
            ),
            "regime": (
                chunk.loc[valid, regime_col].fillna("").astype(str)
                if regime_col
                else ""
            ),
            "ticker": (
                chunk.loc[valid, ticker_col].fillna("").astype(str)
                if ticker_col
                else ""
            ),
        })

        if compact.empty:
            continue

        local_min = compact["date"].min()
        local_max = compact["date"].max()
        min_date = local_min if min_date is None else min(min_date, local_min)
        max_date = local_max if max_date is None else max(max_date, local_max)

        grouped = (
            compact.groupby(
                ["date", "profile", "signal", "regime"],
                dropna=False,
            )
            .agg(
                event_count=("ticker", "size"),
                unique_tickers=("ticker", "nunique"),
            )
            .reset_index()
        )

        chunks.append(grouped)

    if chunks:
        daily = (
            pd.concat(chunks, ignore_index=True)
            .groupby(
                ["date", "profile", "signal", "regime"],
                dropna=False,
                as_index=False,
            )
            .agg(
                event_count=("event_count", "sum"),
                unique_tickers=("unique_tickers", "max"),
            )
        )
    else:
        daily = pd.DataFrame(
            columns=[
                "date",
                "profile",
                "signal",
                "regime",
                "event_count",
                "unique_tickers",
            ]
        )

    metadata = {
        "profile": profile,
        "source": str(path),
        "rows": total_rows,
        "minimum_event_date": min_date,
        "maximum_event_date": max_date,
    }

    return daily, metadata


def main() -> None:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    run_dir = newest_complete_run()
    print(f"Newest complete run: {run_dir}")

    manifest = {
        "source_run": run_dir.name,
        "source_directory": str(run_dir),
        "files": {},
    }

    daily_frames = []
    event_metadata = []

    event_sources = {
        "D": run_dir / REQUIRED_FILES["D"],
        "E": run_dir / REQUIRED_FILES["E"],
        "F": run_dir / REQUIRED_FILES["F_BASE"],
    }

    for profile, source in event_sources.items():
        archive_path = ARCHIVE_DIR / f"{source.name}.gz"

        print(f"Compressing {source.name} → {archive_path}")
        compress_copy(source, archive_path)

        daily, metadata = summarize_events(source, profile)
        daily_frames.append(daily)
        event_metadata.append(metadata)

        manifest["files"][profile] = {
            "source": str(source),
            "archive": str(archive_path),
            "source_size_bytes": source.stat().st_size,
            "archive_size_bytes": archive_path.stat().st_size,
        }

    equity_source = run_dir / REQUIRED_FILES["F_EQUITY"]
    equity_archive = ARCHIVE_DIR / equity_source.name
    shutil.copy2(equity_source, equity_archive)

    equity = pd.read_csv(equity_source)
    equity["date"] = pd.to_datetime(
        equity["date"],
        errors="coerce",
        utc=True,
    ).dt.strftime("%Y-%m-%d")

    equity.to_csv(
        RESEARCH_DIR / "stock_meta_f_equity_history.csv",
        index=False,
    )

    daily_metrics = pd.concat(daily_frames, ignore_index=True)
    daily_metrics.to_csv(
        RESEARCH_DIR / "stock_profile_daily_signal_metrics.csv",
        index=False,
    )

    pd.DataFrame(event_metadata).to_csv(
        RESEARCH_DIR / "stock_profile_event_inventory.csv",
        index=False,
    )

    with (RESEARCH_DIR / "research_archive_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    print()
    print("Research archive created.")
    print(f"Source run: {run_dir.name}")
    print(f"Archive:    {ARCHIVE_DIR}")
    print(f"Metrics:    {RESEARCH_DIR / 'stock_profile_daily_signal_metrics.csv'}")
    print(f"F equity:   {RESEARCH_DIR / 'stock_meta_f_equity_history.csv'}")
    print()
    print("Profile event coverage:")
    print(pd.DataFrame(event_metadata).to_string(index=False))


if __name__ == "__main__":
    main()
