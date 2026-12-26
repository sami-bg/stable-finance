"""Small stand-ins shared by tests in several folders."""

import json
from pathlib import Path

import numpy as np

from stable_finance.dataset import CrossSectionalTargetBundle


class IdentityStats:
    """A target table that standardizes nothing: every transform is the raw value."""

    def transform(self, raw, *_args):
        values = np.asarray(raw)
        return CrossSectionalTargetBundle(values, values, values, values)


def market1t_features(rng, n_rows, seed_price):
    """A plausible dense session: positive quotes, bid < ask, integer sizes."""
    steps = rng.normal(0, 0.01, n_rows).cumsum()
    mid = seed_price * np.exp(steps)
    half = 0.01 + 0.002 * rng.random(n_rows)
    f = np.empty((n_rows, 9), dtype=np.float32)
    f[:, 0] = mid - half  # bid
    f[:, 4] = mid + half  # ask
    f[:, 7] = rng.poisson(30, n_rows) * (rng.random(n_rows) < 0.6)  # volume
    f[:, 8] = np.minimum(f[:, 7], rng.poisson(3, n_rows))  # n
    f[:, 1] = np.where(f[:, 7] > 0, mid + rng.normal(0, 0.003, n_rows), np.nan)
    # A dense session forward-fills vwap over zero-volume seconds.
    idx = np.arange(n_rows)
    src = np.where(np.isnan(f[:, 1]), 0, idx)
    np.maximum.accumulate(src, out=src)
    f[:, 1] = f[src, 1]
    if np.isnan(f[0, 1]):
        f[:, 1] = np.where(np.isnan(f[:, 1]), mid, f[:, 1])
    f[:, 2] = np.maximum(f[:, 1], mid) + 0.001  # high
    f[:, 3] = np.minimum(f[:, 1], mid) - 0.001  # low
    f[:, 5] = rng.poisson(200, n_rows) + 1  # bid_size
    f[:, 6] = rng.poisson(200, n_rows) + 1  # ask_size
    return f


def market1t_records(rng, date, tickers, *, price=20.0, late=()) -> list[dict]:
    """A dense record per ticker; those in ``late`` start 5,000 rows in."""
    from stable_finance.dataset.datasets.market1t.spec import timeline_bounds_est

    ts_open, ts_close = timeline_bounds_est(date)
    first = [5_000 if t in late else 0 for t in tickers]
    return [
        {
            "ticker": ticker,
            "date": date,
            "grid_start": ts_open + first[k],
            "features": market1t_features(
                rng, ts_close - ts_open - first[k], price + k
            ),
        }
        for k, ticker in enumerate(tickers)
    ]


def market1t_days(
    dates=("2023-01-03",),
    n_tickers: int = 24,
    *,
    seed: int = 0,
    late=(),
    objective=None,
):
    """Synthetic ``DayArrays``, one date at a time."""
    from stable_finance.dataset.datasets.market1t.daystore import build_day

    rng = np.random.default_rng(seed)
    tickers = [f"T{k:02d}" for k in range(n_tickers)]
    for d, date in enumerate(dates):
        records = market1t_records(rng, date, tickers, price=20.0 + d, late=late)
        yield build_day(records, date, None, objective=objective)


def write_v1_day(out_dir: Path, arrays, *, compress: bool = False) -> dict:
    """Write a legacy version-1 day directory (``.npy`` or ``.npy.zst``) for read-only tests."""
    from stable_finance.dataset.datasets.market1t.daystore import (
        FEATURES,
        FEATURES_ZST,
        _save_targets,
        grid_metadata,
    )

    arrays.validate()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / FEATURES, arrays.features.astype(np.float32))
    raw = (out / FEATURES).read_bytes()
    if compress:
        import zstandard

        (out / FEATURES).unlink()
        (out / FEATURES_ZST).write_bytes(
            zstandard.ZstdCompressor(level=1).compress(raw)
        )
    np.save(out / "first_row.npy", arrays.first_row.astype(np.int32))
    _save_targets(out, {**arrays.targets, "count": arrays.count})
    grid = {
        k: v
        for k, v in grid_metadata(arrays).items()
        if k not in ("exec_delay_seconds", "exec_depth_seconds")
    }
    meta = {
        "version": 1,
        "date": arrays.date,
        "tickers": list(arrays.tickers),
        "rows": int(arrays.rows),
        "open_tod": int(arrays.open_tod),
        "origin": int(arrays.origin),
        "features_bytes": len(raw),
        **grid,
    }
    (out / "meta.json").write_text(json.dumps(meta))
    return {
        "date": arrays.date,
        "n_tickers": len(arrays.tickers),
        "rows": int(arrays.rows),
        "features_bytes": len(raw),
    }


def market1t_store(
    root,
    dates=("2023-01-03",),
    n_tickers: int = 24,
    *,
    seed: int = 0,
    late=(),
    objective=None,
    compress: bool = False,
) -> list[Path]:
    """A small legacy version-1 Market-1T daystore from synthetic dense sessions.

    ``late`` names tickers whose grid starts 5,000 rows in. Enough names (24)
    for a cross-section to clear MIN_NAMES.
    """
    from stable_finance.dataset.datasets.market1t.daystore import month_dir

    root, paths, entries = Path(root), [], {}
    for arrays in market1t_days(
        dates, n_tickers, seed=seed, late=late, objective=objective
    ):
        mdir = month_dir(root, arrays.date[:7])
        path = mdir / arrays.date
        entries.setdefault(mdir, []).append(
            write_v1_day(path, arrays, compress=compress)
        )
        paths.append(path)
    for mdir, month_entries in entries.items():
        month_entries = sorted(month_entries, key=lambda e: e["date"])
        (mdir / "index.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "days": month_entries,
                    "n_ticker_days": int(sum(e["n_tickers"] for e in month_entries)),
                    "features_bytes": int(
                        sum(e["features_bytes"] for e in month_entries)
                    ),
                },
                indent=1,
            )
        )
    return paths
