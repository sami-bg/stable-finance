"""Check a downloaded store against Alpaca's daily bars, and re-fetch what disagrees.

    sf-alpaca-audit --root /data/alpaca_1min                 # writes audit.json
    sf-alpaca-audit --root /data/alpaca_1min --repair        # and fixes it

WHY. Alpaca applies split adjustment when a request is served, and has served
some names unadjusted (or adjusted for the wrong event) for long stretches:
in the November 2026 download, DD, CSX, DOV, DWDP and DOW were off by a
constant factor (x1/3, x3, x1.24) on 400-2,200 days each, while a request for
the same days a day later came back right. Nothing in the response says so.

CHECK. For every (name, day) the stored last one-minute close is compared
with the close of Alpaca's split-adjusted daily bar; a name is flagged on a
day when they differ by more than ``--tolerance`` (5%). The daily bars are
themselves noisy on a few days (circuit-breaker sessions in March 2020 mostly),
so a name flagged on a handful of days is reported, not repaired.

REPAIR. Names flagged on at least ``--min-days`` days (default 5) are
re-requested for exactly the flagged days, and their rows are replaced in
``bars.parquet`` atomically per month; ``month.json`` row and name counts are
updated. Run the check again afterwards: a repaired name should be gone from
the report, and what is left should be real corporate actions (spin-offs are
not split adjustments).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stable_finance.dataset.datasets.alpaca.download import (
    AlpacaClient,
    _rfc3339,
    _write_json_atomic,
    day_arrays,
)
from stable_finance.dataset.datasets.alpaca.spec import (
    EASTERN_TIME,
    PARQUET_FILE,
    arrays_to_table,
    load_month,
    session_epochs,
    write_bars_parquet,
)
from stable_finance.evaluation.inputs import calendar_dates

AUDIT_FILE = "audit.json"


def _month_files(root: Path, months: list[str] | None) -> list[Path]:
    found = sorted(root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/month.json"))
    if months:
        wanted = {m.replace("-", "/") for m in months}
        found = [
            f for f in found if f"{f.parent.parent.name}/{f.parent.name}" in wanted
        ]
    return found


def audit(
    client: AlpacaClient,
    root: str | Path,
    *,
    months: list[str] | None = None,
    tolerance: float = 0.05,
    log: Callable[..., None] = print,
) -> dict[str, list[tuple[str, float]]]:
    """``{ticker: [(date, stored / daily close), ...]}`` for every disagreement."""
    root = Path(root)
    bad: dict[str, list[tuple[str, float]]] = {}
    checked = 0
    for meta_path in _month_files(root, months):
        meta = json.loads(meta_path.read_text())
        if not meta["days"]:
            continue
        first, last = meta["days"][0]["date"], meta["days"][-1]["date"]
        groups: dict[str | None, list[str]] = {}
        for t in meta["symbols"]:
            groups.setdefault(meta["asof"].get(t, first), []).append(t)
        daily = {}
        for asof, group in groups.items():
            for t, rows in client.bars(
                group,
                start=first,
                end=last,
                timeframe="1Day",
                feed=meta["feed"],
                adjustment=meta["adjustment"],
                asof=asof,
            ).items():
                for r in rows:
                    daily[(t, r["t"][:10])] = r["c"]
        frame = load_month(meta["month"], root, columns=("close",))
        stamps = frame["timestamp"]
        if len(stamps):
            ticker = frame["ticker"]
            close = frame["close"]
            dates = calendar_dates(stamps, EASTERN_TIME)
            # Rows are sorted by (ticker, timestamp), so (ticker, date) runs are contiguous.
            same = (ticker[1:] == ticker[:-1]) & (dates[1:] == dates[:-1])
            ends = np.r_[np.flatnonzero(~same), len(ticker) - 1]
            for e in ends:
                name, date = str(ticker[e]), str(dates[e])
                ref = daily.get((name, date))
                if ref is None:
                    continue
                checked += 1
                ratio = float(close[e]) / ref
                if abs(np.log(ratio)) > np.log1p(tolerance):
                    bad.setdefault(name, []).append((date, round(ratio, 4)))
        log(f"{meta['month']}: {len(bad)} names flagged so far")
    (root / AUDIT_FILE).write_text(
        json.dumps({"checked": checked, "tolerance": tolerance, "bad": bad}, indent=0)
    )
    log(f"checked {checked:,} (name, day) closes; {len(bad)} names flagged")
    return bad


def repair(
    client: AlpacaClient,
    root: str | Path,
    bad: dict[str, list[tuple[str, float]]],
    tickers: list[str],
    *,
    log: Callable[..., None] = print,
) -> int:
    """Re-fetch ``tickers`` on the days ``bad`` flags them and patch ``bars.parquet``."""
    root = Path(root)
    by_month: dict[str, dict[str, list[str]]] = {}
    for t in tickers:
        for date, _ in bad.get(t, []):
            by_month.setdefault(date[:7], {}).setdefault(date, []).append(t)

    repaired_days = 0
    for month, by_day in sorted(by_month.items()):
        mdir = root / month[:4] / month[5:7]
        meta_path = mdir / "month.json"
        parquet_path = mdir / PARQUET_FILE
        meta = json.loads(meta_path.read_text())
        existing = pq.read_table(parquet_path)

        fresh_tables: list[pa.Table] = []
        day_entries = {d["date"]: d for d in meta["days"]}
        for date, names in sorted(by_day.items()):
            entry = day_entries[date]
            regular = session_epochs(date, entry["open"], entry["close"])
            window = regular
            if meta.get("extended_hours") and entry.get("session_open"):
                window = session_epochs(
                    date, entry["session_open"], entry["session_close"]
                )
            fresh = {}
            for t in names:
                fresh.update(
                    client.bars(
                        [t],
                        start=_rfc3339(window[0]),
                        end=_rfc3339(window[1] - 1),
                        timeframe=meta["timeframe"],
                        feed=meta["feed"],
                        adjustment=meta["adjustment"],
                        asof=meta["asof"].get(t, date),
                    )
                )
            new = day_arrays(
                fresh, session=window, close=regular[1], timeframe=meta["timeframe"]
            )
            fresh_tables.append(arrays_to_table(new))
            log(f"{date}: re-fetched {', '.join(names)}")

        stamps = existing.column("timestamp").to_numpy()
        row_dates = calendar_dates(stamps, EASTERN_TIME)
        row_tickers = (
            existing.column("ticker").to_numpy(zero_copy_only=False).astype(str)
        )
        drop = np.zeros(len(stamps), dtype=bool)
        for date, names in by_day.items():
            drop |= (row_dates == date) & np.isin(row_tickers, names)
        kept = existing.filter(pa.array(~drop))

        write_bars_parquet(parquet_path, [kept, *fresh_tables])
        updated = pq.read_table(parquet_path, columns=["timestamp", "ticker"])
        upd_dates = calendar_dates(updated.column("timestamp").to_numpy(), EASTERN_TIME)
        upd_tickers = (
            updated.column("ticker").to_numpy(zero_copy_only=False).astype(str)
        )
        for date in by_day:
            on_day = upd_dates == date
            day_entries[date]["rows"] = int(on_day.sum())
            day_entries[date]["names"] = len(np.unique(upd_tickers[on_day]))
        _write_json_atomic(meta_path, meta)
        repaired_days += len(by_day)
    return repaired_days


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "months", nargs="*", help="YYYY-MM months to check (default: all)"
    )
    parser.add_argument(
        "--root",
        default=os.environ.get("ALPACA_DIR"),
        help="store root (default: $ALPACA_DIR)",
    )
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument(
        "--repair",
        action="store_true",
        help="re-fetch names flagged on at least --min-days days",
    )
    parser.add_argument("--min-days", type=int, default=5)
    parser.add_argument("--requests-per-minute", type=float, default=190)
    args = parser.parse_args(argv)
    if not args.root:
        parser.error("--root (or $ALPACA_DIR) is required")
    client = AlpacaClient(requests_per_minute=args.requests_per_minute)
    bad = audit(client, args.root, months=args.months or None, tolerance=args.tolerance)
    for t, days in sorted(bad.items(), key=lambda kv: -len(kv[1])):
        print(
            f"  {t:6s} {len(days):5d} days  {days[0][0]} .. {days[-1][0]}  "
            f"ratios {sorted({r for _, r in days})[:4]}"
        )
    if args.repair:
        targets = sorted(t for t, days in bad.items() if len(days) >= args.min_days)
        if targets:
            n = repair(client, args.root, bad, targets)
            print(f"repaired {', '.join(targets)} on {n} days; re-checking")
            audit(
                client, args.root, months=args.months or None, tolerance=args.tolerance
            )
        else:
            print("nothing to repair")
    return 0


if __name__ == "__main__":
    sys.exit(main())
