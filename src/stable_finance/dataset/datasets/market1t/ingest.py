"""Market-1T ingestion: raw Polygon snapshot parquet to ``Market1TStore`` ``SeriesPack``, plus the FF49 industry map."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import subprocess
import sys
from calendar import monthrange
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from stable_finance.dataset.datasets.market1t.daystore import (
    DEFAULT_CHUNK_LEN,
    DEFAULT_COMPRESSION,
    IndustryLookup,
    build_day,
)
from stable_finance.dataset.datasets.market1t.spec import (
    MARKET_SCHEMA,
    MarketSchedule,
    as_timeline,
    timeline_bounds_est,
)
from stable_finance.dataset.datasets.market1t.store import Market1TStore
from stable_finance.dataset.datasets.market1t.views import sparse_to_dense_grid

# ── ingest ───────────────────────────────────────────────────────────────────

FEATURE_COLUMNS = list(MARKET_SCHEMA.columns)
TARGET_COLUMNS = ["ticker", "ts_interval"] + FEATURE_COLUMNS

DEFAULT_METADATA_PATH = os.environ.get("METADATA_PATH")
DEFAULT_RAW_DATA_DIR = os.environ.get("RAW_DATA_DIR")
DEFAULT_STORE_DIR = os.environ.get("DAYSTORE_DIR", None)
DEFAULT_RISK_FACTOR_DIR = os.environ.get("RISK_FACTOR_DIR", None)


def discover_trading_days(base_path: Path, start: str, end: str) -> list[tuple[str, Path]]:
    """Find all trading day directories within a month range ``[start, end]``."""
    start_y, start_m = int(start[:4]), int(start[5:7])
    end_y, end_m = int(end[:4]), int(end[5:7])

    results = []
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        month_dir = base_path / str(y) / f"{m:02d}"
        if month_dir.exists():
            results.extend((d.stem, d) for d in sorted(month_dir.iterdir()))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return results


def load_metadata_filter(
    metadata_path: Path, start: str, end: str
) -> dict[tuple[str, int], set[str]]:
    """Load metadata.parquet and build a ``(date_str, partition_id) -> tickers`` lookup."""
    df = pd.read_parquet(metadata_path, columns=["date", "ticker", "partition"])

    start_date = datetime.date(int(start[:4]), int(start[5:7]), 1)
    end_y, end_m = int(end[:4]), int(end[5:7])
    end_date = datetime.date(end_y, end_m, monthrange(end_y, end_m)[1])

    df["date"] = pd.to_datetime(df["date"]).dt.date
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    df = df[mask]

    lookup: dict[tuple[str, int], set[str]] = defaultdict(set)
    for date, ticker, partition in zip(df["date"], df["ticker"], df["partition"]):
        lookup[(str(date), int(partition))].add(ticker)
    return dict(lookup)


def get_period_key(date: datetime.date, cal_freq: str) -> tuple[int, str]:
    """Return ``(year, MM)`` for a given date and frequency."""
    if cal_freq == "mnth":
        return (date.year, f"{date.month:02d}")
    if cal_freq == "qtr":
        qtr_month = ((date.month - 1) // 3 + 1) * 3
        return (date.year, f"{qtr_month:02d}")
    raise ValueError(f"Unknown cal_freq: {cal_freq}")


def enumerate_periods(start: str, end: str, cal_freq: str) -> list[tuple[int, str]]:
    """Return ordered ``(year, MM)`` period keys for the given range."""
    start_y, start_m = int(start[:4]), int(start[5:7])
    end_y, end_m = int(end[:4]), int(end[5:7])

    keys: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        key = get_period_key(datetime.date(y, m, 1), cal_freq)
        if key not in seen:
            seen.add(key)
            keys.append(key)
        m += 1
        if m > 12:
            m = 1
            y += 1
    return keys


def _period_discovery_range(year: int, mm: str, cal_freq: str) -> tuple[str, str]:
    if cal_freq == "mnth":
        ym = f"{year}-{mm}"
        return (ym, ym)
    end_month = int(mm)
    start_month = end_month - 2
    return (f"{year}-{start_month:02d}", f"{year}-{mm}")


def discover_and_convert_period(
    base_path: Path,
    out_base: Path,
    period_key: tuple[int, str],
    cal_freq: str,
    ticker_filter: dict[tuple[str, int], set[str]] | None = None,
    pbar_position: int = 0,
    schedule: MarketSchedule | None = None,
    *,
    compression: str | None = DEFAULT_COMPRESSION,
    chunk_len: int = DEFAULT_CHUNK_LEN,
) -> tuple[int, int, int]:
    """Discover trading days, densify partitions, and write a sharded ``Market1TStore``."""
    year, mm = period_key
    disc_start, disc_end = _period_discovery_range(year, mm, cal_freq)
    trading_days = discover_trading_days(base_path, disc_start, disc_end)

    timeline = as_timeline(schedule)
    trading_days = [(d, p) for d, p in trading_days if timeline.is_open(d)]

    entries: list[tuple[str, int, Path]] = []
    for date_str, day_path in trading_days:
        for part_dir in sorted(day_path.iterdir()):
            if part_dir.is_dir() and part_dir.name.startswith("partition="):
                partition_id = int(part_dir.name.split("=", 1)[1])
                entries.append((date_str, partition_id, part_dir / "0.parquet"))

    n_obs = convert_period(
        out_base,
        period_key,
        entries,
        ticker_filter,
        pbar_position,
        schedule=schedule,
        compression=compression,
        chunk_len=chunk_len,
    )
    return (len(trading_days), len(entries), n_obs)


def convert_period(
    out_base: Path,
    period_key: tuple[int, str],
    entries: list[tuple[str, int, Path]],
    ticker_filter: dict[tuple[str, int], set[str]] | None = None,
    pbar_position: int = 0,
    *,
    schedule: MarketSchedule | None = None,
    compression: str | None = DEFAULT_COMPRESSION,
    chunk_len: int = DEFAULT_CHUNK_LEN,
) -> int:
    """Convert one period of raw Polygon partitions into a sharded ``Market1TStore``."""
    if not entries:
        return 0

    year, mm = period_key
    out_dir = out_base / str(year) / mm
    timeline = as_timeline(schedule)
    by_date: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for date_str, partition_id, path in entries:
        by_date[date_str].append((partition_id, path))

    total_obs = 0
    day_arrays = []
    pbar = tqdm(
        total=len(entries),
        desc=f"{year}/{mm}",
        unit="part",
        position=pbar_position,
        leave=True,
    )
    for date_str in sorted(by_date):
        ts_open, ts_close = timeline.bounds(date_str)
        records: list[dict] = []
        for partition_id, path in by_date[date_str]:
            if ticker_filter is not None:
                valid_tickers = ticker_filter.get((date_str, partition_id), set())
                if not valid_tickers:
                    pbar.update(1)
                    continue
                df = pd.read_parquet(path, columns=TARGET_COLUMNS)
                df = df[df["ticker"].isin(valid_tickers)]
            else:
                df = pd.read_parquet(path, columns=TARGET_COLUMNS)

            for ticker, group in df.groupby("ticker", sort=False):
                group = group.sort_values("ts_interval")
                ts_sec = (group["ts_interval"].to_numpy(dtype=np.int64) // 1_000_000_000).astype(
                    np.int64
                )
                features = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
                if np.any(np.isinf(features)):
                    raise ValueError(f"inf in features for {ticker} on {date_str}")
                dense = sparse_to_dense_grid(
                    ts_sec=ts_sec,
                    features=features,
                    ts_open_sec=ts_open,
                    ts_close_sec=ts_close,
                    ffill_indices=MARKET_SCHEMA.forward_fill_indices,
                    zerofill_indices=MARKET_SCHEMA.zero_fill_indices,
                    trim_leading_nan=True,
                    bar_seconds=timeline.bar_seconds,
                )
                if dense is None:
                    continue
                canonical_sec, arr = dense
                records.append({
                    "ticker": str(ticker),
                    "date": date_str,
                    "grid_start": int(canonical_sec[0]),
                    "features": arr,
                })
            pbar.update(1)
        if records:
            day_arrays.append(build_day(records, date_str, timeline))
            total_obs += len(records)
    pbar.close()

    if day_arrays:
        Market1TStore.write(
            out_dir,
            day_arrays,
            compression=compression,
            chunk_len=chunk_len,
            overwrite=True,
        )
    return total_obs


# ---------------------------------------------------------------------------
# Risk factor extraction
# ---------------------------------------------------------------------------

_FFILL_INDICES = MARKET_SCHEMA.forward_fill_indices
_ZEROFILL_INDICES = MARKET_SCHEMA.zero_fill_indices


def discover_ticker_partitions(day_dir: Path, tickers: list[str]) -> dict[str, int]:
    """Scan partitions of one day to find which partition holds each ticker."""
    remaining = set(tickers)
    result: dict[str, int] = {}

    for part_dir in day_dir.iterdir():
        if not remaining:
            break
        if not part_dir.is_dir() or not part_dir.name.startswith("partition="):
            continue
        parquet_file = part_dir / "0.parquet"
        if not parquet_file.exists():
            continue
        partition_id = int(part_dir.name.split("=", 1)[1])
        df = pd.read_parquet(parquet_file, columns=["ticker"])
        found = remaining & set(df["ticker"].unique())
        for t in found:
            result[t] = partition_id
        remaining -= found

    if remaining:
        raise ValueError(
            f"Tickers not found in {day_dir}: {remaining}. "
            f"Available partitions were scanned but these tickers are missing."
        )
    return result


def convert_risk_factors(
    base_path: Path,
    out_dir: Path,
    tickers: list[str],
    start: str,
    end: str,
) -> None:
    """Extract risk factor data as dense 1Hz numpy arrays."""
    trading_days = discover_trading_days(base_path, start, end)
    if not trading_days:
        raise ValueError(f"No trading days found in {base_path} for {start}–{end}")

    print(f"Risk factor extraction: {len(trading_days)} trading days, tickers={tickers}")
    last_date_str, last_day_dir = trading_days[-1]
    print(f"Discovering partitions from {last_date_str}...")
    ticker_partitions = discover_ticker_partitions(last_day_dir, tickers)
    for t, p in ticker_partitions.items():
        print(f"  {t} -> partition={p}")

    ts_open, ts_close = timeline_bounds_est(trading_days[0][0])
    grid_size = ts_close - ts_open

    for ticker in tickers:
        partition_id = ticker_partitions[ticker]
        ticker_dir = out_dir / ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)

        dates: list[str] = []
        day_arrays: list[np.ndarray] = []

        for date_str, day_dir in tqdm(trading_days, desc=f"Extracting {ticker}"):
            parquet_file = day_dir / f"partition={partition_id}" / "0.parquet"
            if not parquet_file.exists():
                print(f"  WARNING: {parquet_file} missing, skipping {date_str}")
                continue

            df = pd.read_parquet(parquet_file, columns=TARGET_COLUMNS)
            df = df[df["ticker"] == ticker]
            if df.empty:
                print(f"  WARNING: {ticker} not found in partition={partition_id} on {date_str}")
                continue

            df = df.sort_values("ts_interval")
            ts_sec = (df["ts_interval"].to_numpy(dtype=np.int64) // 1_000_000_000).astype(np.int64)
            features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

            ts_open_sec, ts_close_sec = timeline_bounds_est(date_str)
            result = sparse_to_dense_grid(
                ts_sec=ts_sec,
                features=features,
                ts_open_sec=ts_open_sec,
                ts_close_sec=ts_close_sec,
                ffill_indices=_FFILL_INDICES,
                zerofill_indices=_ZEROFILL_INDICES,
                trim_leading_nan=False,
            )
            if result is None:
                print(f"  WARNING: all-NaN for {ticker} on {date_str}")
                continue

            _, dense = result
            assert dense.shape == (grid_size, len(FEATURE_COLUMNS)), (
                f"Shape mismatch: {dense.shape} != ({grid_size}, {len(FEATURE_COLUMNS)}) "
                f"for {ticker} on {date_str}"
            )
            n_nan = np.isnan(dense).any(axis=1).sum()
            if n_nan > 0:
                print(f"  WARNING: {n_nan} NaN rows remain for {ticker} on {date_str}")
                np.nan_to_num(dense, copy=False, nan=0.0)

            dates.append(date_str)
            day_arrays.append(dense.astype(np.float32))

        if not day_arrays:
            raise ValueError(f"No valid data extracted for {ticker}")

        stacked = np.stack(day_arrays, axis=0)
        np.save(ticker_dir / "features.npy", stacked)
        meta = {
            "dates": dates,
            "shape": list(stacked.shape),
            "feature_columns": FEATURE_COLUMNS,
        }
        (ticker_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"  {ticker}: {stacked.shape} saved to {ticker_dir}")


def main(
    argv=None,
    *,
    default_base_path=None,
    default_metadata_path=None,
    default_output=None,
    default_risk_factor_dir=None,
):
    parser = argparse.ArgumentParser(
        description="Convert Polygon snapshot data to sharded Market1TStore SeriesPack format."
    )
    parser.add_argument("--start", required=True, help="Start month inclusive (YYYY-MM)")
    parser.add_argument("--end", required=True, help="End month inclusive (YYYY-MM)")
    parser.add_argument(
        "--base-path",
        default=default_base_path or DEFAULT_RAW_DATA_DIR,
        required=not (default_base_path or DEFAULT_RAW_DATA_DIR),
        help="Base path to Polygon snapshot data",
    )
    parser.add_argument("--n-writers", type=int, default=os.cpu_count())
    parser.add_argument(
        "--metadata",
        nargs="?",
        const=default_metadata_path or DEFAULT_METADATA_PATH,
        default=None,
    )
    parser.add_argument("--cal-freq", choices=["mnth", "qtr"], default="mnth")
    parser.add_argument("--risk-factors", nargs="+", default=None, metavar="TICKER")
    parser.add_argument("--output", default=None)
    parser.add_argument("--holiday-csv", default=os.environ.get("HOLIDAY_CSV"))
    parser.add_argument(
        "--compression",
        choices=("zstd", "lz4", "none"),
        default=DEFAULT_COMPRESSION,
    )
    parser.add_argument("--chunk-len", type=int, default=DEFAULT_CHUNK_LEN)
    args = parser.parse_args(argv)

    base_path = Path(args.base_path)
    if args.risk_factors:
        rf_out = Path(args.output) if args.output else (
            Path(default_risk_factor_dir or DEFAULT_RISK_FACTOR_DIR)
            if (default_risk_factor_dir or DEFAULT_RISK_FACTOR_DIR)
            else base_path.parent / (base_path.name + "_risk_factors")
        )
        convert_risk_factors(base_path, rf_out, args.risk_factors, args.start, args.end)
        return

    out_base = Path(args.output) if args.output else (
        Path(default_output or DEFAULT_STORE_DIR)
        if (default_output or DEFAULT_STORE_DIR)
        else base_path.parent / (base_path.name + "_pack_" + args.cal_freq)
    )
    schedule = MarketSchedule(args.holiday_csv) if args.holiday_csv else None
    compression = None if args.compression == "none" else args.compression
    ticker_filter = (
        load_metadata_filter(Path(args.metadata), args.start, args.end)
        if args.metadata is not None
        else None
    )
    period_keys = enumerate_periods(args.start, args.end, args.cal_freq)

    if args.n_writers == 1:
        for period_key in period_keys:
            n_days, n_parts, n_obs = discover_and_convert_period(
                base_path,
                out_base,
                period_key,
                args.cal_freq,
                ticker_filter,
                pbar_position=0,
                schedule=schedule,
                compression=compression,
                chunk_len=args.chunk_len,
            )
            label = f"{period_key[0]}/{period_key[1]}"
            tqdm.write(f"{label} complete: {n_days} days, {n_parts:,} partitions, {n_obs:,} series")
    else:
        with ProcessPoolExecutor(max_workers=args.n_writers) as pool:
            futures = {
                pool.submit(
                    discover_and_convert_period,
                    base_path,
                    out_base,
                    period_key,
                    args.cal_freq,
                    ticker_filter,
                    i,
                    schedule,
                    compression=compression,
                    chunk_len=args.chunk_len,
                ): period_key
                for i, period_key in enumerate(period_keys)
            }
            for fut in as_completed(futures):
                period_key = futures[fut]
                label = f"{period_key[0]}/{period_key[1]}"
                try:
                    n_days, n_parts, n_obs = fut.result()
                    tqdm.write(f"{label} complete: {n_days} days, {n_parts:,} partitions, {n_obs:,} series")
                except Exception as exc:  # noqa: BLE001
                    tqdm.write(f"{label} FAILED: {exc}")


# ── monthly driver ───────────────────────────────────────────────────────────


def discover_months(raw_root: Path, start: str | None, end: str | None) -> list[str]:
    months = []
    for year_dir in sorted(raw_root.glob("[0-9][0-9][0-9][0-9]")):
        for month_dir in sorted(year_dir.glob("[0-9][0-9]")):
            if not month_dir.is_dir():
                continue
            ym = f"{year_dir.name}-{month_dir.name}"
            if start and ym < start:
                continue
            if end and ym > end:
                continue
            months.append(ym)
    return months


def already_sharded(store_dir: Path, ym: str) -> bool:
    out = store_dir / ym[:4] / ym[5:7]
    return (out / "pack" / "_index" / "meta.json").is_file() or (out / "index.json").is_file()


def shard_command(
    ym: str,
    raw_root: Path,
    store_dir: Path,
    metadata: str | None,
    holiday_csv: str | None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "stable_finance.dataset.datasets.market1t.ingest",
        "--start",
        ym,
        "--end",
        ym,
        "--base-path",
        str(raw_root),
        "--output",
        str(store_dir),
        "--cal-freq",
        "mnth",
        "--n-writers",
        "1",
    ]
    if metadata:
        cmd += ["--metadata", metadata]
    if holiday_csv:
        cmd += ["--holiday-csv", holiday_csv]
    return cmd


def run(
    months: list[str],
    *,
    raw_root: Path,
    store_dir: Path,
    log_dir: Path,
    metadata: str | None,
    holiday_csv: str | None,
    group_size: int,
    force: bool,
    log=print,
) -> list[str]:
    """Ingest ``months`` in groups; returns the months that failed."""
    log_dir.mkdir(parents=True, exist_ok=True)
    store_dir.mkdir(parents=True, exist_ok=True)
    pending = [ym for ym in months if force or not already_sharded(store_dir, ym)]
    skipped = [ym for ym in months if ym not in pending]
    if skipped:
        log(f"Skipping {len(skipped)} already-ingested months: {' '.join(skipped)}")
    if not pending:
        log(f"Nothing to do -- all {len(months)} months already present in {store_dir}.")
        return []
    log(f"Ingesting {len(pending)} months in groups of {group_size}. Logs: {log_dir}")
    failed: list[str] = []
    for i in range(0, len(pending), group_size):
        group = pending[i : i + group_size]
        log(f"=== Group {i // group_size + 1}: {' '.join(group)} ===")
        with contextlib.ExitStack() as stack:
            procs = []
            for ym in group:
                logf = stack.enter_context(open(log_dir / f"{ym}.log", "w"))
                procs.append((
                    ym,
                    subprocess.Popen(
                        shard_command(ym, raw_root, store_dir, metadata, holiday_csv),
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                    ),
                ))
            for ym, proc in procs:
                rc = proc.wait()
                if rc == 0:
                    log(f"  [{ym}] OK")
                else:
                    log(f"  [{ym}] FAILED (exit {rc}, see {log_dir / (ym + '.log')})")
                    failed.append(ym)
    return failed


def shard_main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("months", nargs="*", help="YYYY-MM ...; default: discover under --raw-dir")
    p.add_argument("--raw-dir", default=os.environ.get("RAW_DATA_DIR"), required=not os.environ.get("RAW_DATA_DIR"))
    p.add_argument("--store-dir", default=os.environ.get("DAYSTORE_DIR"), required=not os.environ.get("DAYSTORE_DIR"))
    p.add_argument("--metadata", default=os.environ.get("METADATA_PATH"))
    p.add_argument("--holiday-csv", default=os.environ.get("HOLIDAY_CSV"))
    p.add_argument("--log-dir", default=None)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--group-size", type=int, default=int(os.environ.get("GROUP_SIZE", "8")))
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    raw_root, store_dir = Path(args.raw_dir), Path(args.store_dir)
    months = list(args.months) or discover_months(raw_root, args.start, args.end)
    if not months:
        raise SystemExit(f"No months to ingest under {raw_root}.")
    failed = run(
        months,
        raw_root=raw_root,
        store_dir=store_dir,
        log_dir=Path(args.log_dir) if args.log_dir else store_dir / ".ingest_logs",
        metadata=args.metadata,
        holiday_csv=args.holiday_csv,
        group_size=args.group_size,
        force=args.force,
    )
    return 1 if failed else 0


# ── industry map ─────────────────────────────────────────────────────────────

FIRST_MONTH = "2007-01"
LAST_MONTH = "2024-12"


def load_ff49_ranges(siccodes: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse Siccodes49.txt -> (lo, hi, ff49) arrays of SIC ranges."""
    lo, hi, ff = [], [], []
    current = None
    for line in Path(siccodes).read_text().splitlines():
        rng = re.match(r"\s+(\d{4})-(\d{4})", line)
        if rng:
            if current is None:
                raise ValueError(f"SIC range before any industry header: {line!r}")
            lo.append(int(rng.group(1)))
            hi.append(int(rng.group(2)))
            ff.append(current)
            continue
        head = re.match(r"\s*(\d{1,2})\s+\S+\s+\S", line)
        if head:
            current = int(head.group(1))
    return np.array(lo), np.array(hi), np.array(ff)


def sic_to_ff49(sic: np.ndarray, lo, hi, ff) -> np.ndarray:
    """Map 4-digit SIC codes to FF49; NaN where no range matches."""
    out = np.full(len(sic), np.nan)
    codes = np.asarray(sic).astype(int)
    hits = (codes[:, None] >= lo[None, :]) & (codes[:, None] <= hi[None, :])
    matched = hits.any(1)
    out[matched] = ff[hits.argmax(1)][matched]
    return out


def month_range(first: str, last: str) -> list[str]:
    idx = pd.period_range(first, last, freq="M")
    return [f"{p.year}-{p.month:02d}" for p in idx]


def build_industry_map(
    funda_path,
    siccodes_path,
    gvkey_link_path,
    *,
    first_month: str = FIRST_MONTH,
    last_month: str = LAST_MONTH,
    log=print,
):
    """Return the ``(month, ticker, ff49)`` DataFrame."""
    lo, hi, ff = load_ff49_ranges(siccodes_path)
    log(f"FF49 definition: {len(lo)} SIC ranges over {len(set(ff))} industries")

    funda = pd.read_csv(funda_path, dtype={"gvkey": str})
    funda = funda.dropna(subset=["sich"])
    funda["gvkey"] = funda.gvkey.astype(int)
    funda["datadate"] = pd.to_datetime(funda.datadate)
    funda["ff49"] = sic_to_ff49(funda.sich.values, lo, hi, ff)
    unmatched = int(funda.ff49.isna().sum())
    log(
        f"funda: {len(funda)} rows with sich, {funda.gvkey.nunique()} gvkeys; "
        f"{unmatched} ({unmatched / max(1, len(funda)):.2%}) match no FF49 range -> dropped"
    )
    funda = funda.dropna(subset=["ff49"]).sort_values("datadate")

    gv = funda.gvkey.values
    ff49_v = funda.ff49.values.astype(np.int16)
    dates = funda.datadate.values
    gv_first = dict(zip(funda.gvkey.values[::-1], ff49_v[::-1]))

    link = pd.read_parquet(gvkey_link_path)
    l_start = link.valid_start_date.values
    l_end = link.valid_end_date.values
    l_tick = link.ticker.values
    l_gv = link.gvkey.values

    months = month_range(first_month, last_month)
    log(f"building {len(months)} months: {months[0]} .. {months[-1]}")

    gv_latest: dict[int, int] = {}
    ptr = 0
    frames = []
    n_backfilled = 0
    for ym in months:
        m_start = np.datetime64(f"{ym}-01")
        m_end = (
            pd.Timestamp(f"{ym}-01") + pd.DateOffset(months=1) - pd.Timedelta(days=1)
        ).to_datetime64()
        while ptr < len(dates) and dates[ptr] <= m_end:
            gv_latest[int(gv[ptr])] = int(ff49_v[ptr])
            ptr += 1
        alive = (l_start <= m_end) & (l_end >= m_start)
        df = pd.DataFrame({"ticker": l_tick[alive], "gvkey": l_gv[alive]})
        df["overlap"] = np.minimum(l_end[alive], m_end) - np.maximum(l_start[alive], m_start)
        df = df.sort_values("overlap", ascending=False).drop_duplicates("ticker")
        lab = df.gvkey.map(gv_latest)
        back = lab.isna() & df.gvkey.isin(gv_first)
        n_backfilled += int(back.sum())
        lab = lab.fillna(df.gvkey.map(gv_first))
        df = df[lab.notna()]
        df["ff49"] = lab[lab.notna()].astype(int)
        df["month"] = ym
        frames.append(df[["month", "ticker", "ff49"]])

    out = pd.concat(frames, ignore_index=True)
    out["ff49"] = out.ff49.astype("int16")
    log(f"  back-filled rows (pre-first-observation): {n_backfilled}")
    return out


def industry_main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--funda", default=os.environ.get("COMPUSTAT_FUNDA"), required=not os.environ.get("COMPUSTAT_FUNDA"))
    p.add_argument("--siccodes", default=os.environ.get("FF49_SICCODES"), required=not os.environ.get("FF49_SICCODES"))
    p.add_argument("--gvkey-link", default=os.environ.get("GVKEY_LINK"), required=not os.environ.get("GVKEY_LINK"))
    p.add_argument("--out", default=os.environ.get("INDUSTRY_MAP"), required=not os.environ.get("INDUSTRY_MAP"))
    p.add_argument("--lookup-dir", default=None, help="optional MAP_SHARED LookupTable directory")
    p.add_argument("--first-month", default=FIRST_MONTH)
    p.add_argument("--last-month", default=LAST_MONTH)
    args = p.parse_args(argv)
    out = build_industry_map(
        args.funda,
        args.siccodes,
        args.gvkey_link,
        first_month=args.first_month,
        last_month=args.last_month,
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False, compression="zstd")
    lookup_dir = Path(args.lookup_dir) if args.lookup_dir else path.with_suffix(".lookup")
    IndustryLookup.write(
        lookup_dir,
        out["month"].to_numpy(dtype=str),
        out["ticker"].to_numpy(dtype=str),
        out["ff49"].to_numpy(dtype=np.float64),
        overwrite=True,
    )
    per_month = out.groupby("month").size()
    print(
        f"wrote {len(out)} rows over {out.month.nunique()} months -> {path} & {lookup_dir}\n"
        f"  tickers/month min/med/max = "
        f"{per_month.min()}/{int(per_month.median())}/{per_month.max()}\n"
        f"  file size = {path.stat().st_size / 1048576:.1f} MB"
    )
    return 0


if __name__ == "__main__":
    main()
