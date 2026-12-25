"""Alpaca bars, described: their columns, S&P 500 membership, and monthly Parquet store.

SCHEMA. Alpaca's stock bars carry open, high, low, close, volume, the bar's
VWAP and its trade count, and no quotes. They map to the roles of the same
names, so the default price is the VWAP and costs on this data come from the
bar-spread estimate (``evaluation_inputs(..., spread_lookback=...)``), marked
as estimated, never from an observed touch.

TIMESTAMPS ARE BAR ENDS. Alpaca stamps a bar at its START; the store stamps
it when it became known, at its end, which is what
:func:`~stable_finance.evaluation.inputs.evaluation_inputs` reads. All
timestamps are ``int64`` epoch seconds.

STORE. ``<root>/YYYY/MM/`` holds a monthly ``bars.parquet`` file sorted by
``(ticker, timestamp)`` with dictionary-encoded ``int32`` ticker IDs, ``int64``
timestamps, and ``float32`` OHLCV/VWAP/trade-count columns (zstd compressed),
alongside daily ``YYYY-MM-DD.npz`` files and ``month.json``. Readers project
only requested columns natively via PyArrow and fall back cleanly to daily
``.npz`` files when ``bars.parquet`` has not yet been materialized.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from stable_finance.dataset.datasets.market1t.spec import (
    EASTERN_TIME,
    Month,
    next_month,
    resolve_root,
)
from stable_finance.dataset.schema import FeatureSchema

# ── schema ───────────────────────────────────────────────────────────────────

#: Stored column order, after ``timestamp`` and ``ticker``.
BAR_COLUMNS = ("open", "high", "low", "close", "volume", "vwap", "n_trades")

ALPACA_SCHEMA = FeatureSchema.from_roles(
    open="open",
    high="high",
    low="low",
    close="close",
    volume="volume",
    vwap="vwap",
    n_trades="n_trades",
)

#: Alpaca's bar keys, in :data:`BAR_COLUMNS` order.
ALPACA_KEYS = ("o", "h", "l", "c", "v", "vw", "n")

#: Monthly consolidated Parquet filename inside ``<root>/YYYY/MM/``.
PARQUET_FILE = "bars.parquet"

#: Timeframes the store accepts, and their length in seconds (``None``: one session).
TIMEFRAMES: dict[str, int | None] = {
    "1Min": 60,
    "5Min": 300,
    "15Min": 900,
    "30Min": 1800,
    "1Day": None,
}

#: The first month Alpaca's historical stock bars cover.
FIRST_MONTH = "2016-01"

#: The S&P 500 one-minute store (2016-01 on, split-adjusted, SIP), on the Hub.
ALPACA_HUB = "hf://datasets/Humzahm/alpaca-sp500-1min"


def default_root() -> str:
    """``$ALPACA_DIR`` when set, else :data:`ALPACA_HUB`."""
    return os.environ.get("ALPACA_DIR") or ALPACA_HUB


def bar_seconds(timeframe: str) -> int | None:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"timeframe {timeframe!r}; expected one of {sorted(TIMEFRAMES)}")
    return TIMEFRAMES[timeframe]


# ── membership ───────────────────────────────────────────────────────────────

SP500_HISTORY_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)

_REUSED_SUFFIX = re.compile(r"-\d{6}$")


def parse_constituents(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """``(date, tickers)`` snapshots from the component-history CSV, oldest first."""
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        tickers = sorted(
            {_REUSED_SUFFIX.sub("", t.strip()) for t in row["tickers"].split(",") if t.strip()}
        )
        rows.append((row["date"].strip(), tuple(tickers)))
    rows.sort()
    return rows


def month_members(
    snapshots: list[tuple[str, tuple[str, ...]]],
    month: str,
) -> dict[str, list[str]]:
    """The snapshots in force during ``month``, keyed by the date each took effect."""
    first = f"{Month.parse(month)}-01"
    after = f"{next_month(month)}-01"
    prior = [s for s in snapshots if s[0] <= first]
    inside = [s for s in snapshots if first < s[0] < after]
    if not prior:
        raise ValueError(f"no S&P 500 snapshot on or before {first}")
    return {date: list(tickers) for date, tickers in [prior[-1], *inside]}


def members_on(members: dict[str, list[str]], date: str) -> list[str]:
    """The members in force on ``date``: the latest snapshot dated on or before it."""
    eligible = [d for d in members if d <= date]
    if not eligible:
        raise ValueError(f"no snapshot on or before {date}")
    return members[max(eligible)]


# ── store ────────────────────────────────────────────────────────────────────


def month_path(root: str | Path, month: str) -> Path:
    m = Month.parse(month)
    return Path(root) / f"{m.year:04d}" / f"{m.month:02d}"


def session_epochs(date: str, hhmm_open: str, hhmm_close: str) -> tuple[int, int]:
    """Epoch seconds of a session's open and close, from ET wall-clock ``HH:MM``."""
    day = dt.datetime.strptime(date, "%Y-%m-%d")

    def at(hhmm: str) -> int:
        hhmm = hhmm.replace(":", "")
        return int(
            day.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:]), tzinfo=EASTERN_TIME).timestamp()
        )

    return at(hhmm_open), at(hhmm_close)


def read_month_meta(root: str | Path, month: str) -> dict:
    path = month_path(root, month) / "month.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: month not downloaded (or incomplete)")
    return json.loads(path.read_text())


def _point_in_time_mask(
    stamps: NDArray[np.int64],
    ticker_ids: NDArray[np.int32],
    vocab: NDArray[np.str_],
    meta: dict,
) -> NDArray[np.bool_]:
    """Vectorized point-in-time membership mask using day epoch bounds and ``int32`` IDs."""
    keep = np.zeros(len(stamps), dtype=bool)
    if not len(stamps) or not len(vocab):
        return keep
    for day in meta["days"]:
        date = day["date"]
        d_start = session_epochs(date, "00:00", "00:00")[0]
        next_day = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
        d_end = session_epochs(next_day, "00:00", "00:00")[0]
        in_day = (stamps >= d_start) & (stamps < d_end)
        if not in_day.any():
            continue
        allowed = np.asarray(members_on(meta["members"], date), dtype=str)
        pos = np.searchsorted(vocab, allowed)
        valid = (pos < len(vocab)) & (vocab[np.minimum(pos, len(vocab) - 1)] == allowed)
        allowed_ids = pos[valid].astype(np.int32)
        if len(allowed_ids):
            member_flag = np.zeros(len(vocab), dtype=bool)
            member_flag[allowed_ids] = True
            keep[in_day] = member_flag[ticker_ids[in_day]]
    return keep


def _collect_npz_month(
    mdir: Path,
    meta: dict,
    cols: tuple[str, ...],
) -> tuple[NDArray[np.str_], NDArray[np.int32], NDArray[np.int64], dict[str, NDArray[np.float32]]]:
    """Read a month's daily ``.npz`` files into ``(ticker, timestamp)``-sorted arrays."""
    day_parts: list[tuple[NDArray[np.str_], NDArray[np.int32], NDArray[np.int64], dict[str, NDArray]]] = []
    vocab_set: set[str] = set()
    for day in meta["days"]:
        with np.load(mdir / day["file"], allow_pickle=False) as z:
            names = np.asarray(z["tickers"], dtype=str)
            vocab_set.update(names.tolist())
            t_ids = np.asarray(z["ticker"], dtype=np.int32)
            ts = np.asarray(z["timestamp"], dtype=np.int64)
            vals = {c: np.asarray(z[c], dtype=np.float32) for c in cols}
            day_parts.append((names, t_ids, ts, vals))
    if not day_parts:
        return (
            np.empty(0, dtype=str),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            {c: np.empty(0, dtype=np.float32) for c in cols},
        )

    vocab = np.asarray(sorted(vocab_set), dtype=str)
    mapped_ids: list[NDArray[np.int32]] = []
    stamps_list: list[NDArray[np.int64]] = []
    col_lists: dict[str, list[NDArray[np.float32]]] = {c: [] for c in cols}
    for names, t_ids, ts, vals in day_parts:
        if len(names):
            remap = np.searchsorted(vocab, names).astype(np.int32)
            mapped_ids.append(remap[t_ids])
        else:
            mapped_ids.append(np.empty(0, dtype=np.int32))
        stamps_list.append(ts)
        for c in cols:
            col_lists[c].append(vals[c])

    all_ids = np.concatenate(mapped_ids)
    all_ts = np.concatenate(stamps_list)
    all_cols = {c: np.concatenate(col_lists[c]) for c in cols}
    order = np.lexsort((all_ts, all_ids))
    return (
        vocab,
        all_ids[order],
        all_ts[order],
        {c: all_cols[c][order] for c in cols},
    )


def write_month_parquet(mdir: str | Path, meta: dict | None = None) -> Path:
    """Consolidate a month's daily ``.npz`` files into ``(ticker, timestamp)``-sorted ``bars.parquet``.

    Stores ``ticker`` as ``dictionary<int32, string>``, ``timestamp`` as ``int64``
    epoch seconds, and :data:`BAR_COLUMNS` as ``float32`` with zstd compression.
    """
    mdir = Path(mdir)
    if meta is None:
        meta = json.loads((mdir / "month.json").read_text())
    vocab, ticker_ids, stamps, cols = _collect_npz_month(mdir, meta, BAR_COLUMNS)
    dict_arr = pa.DictionaryArray.from_arrays(
        pa.array(ticker_ids, type=pa.int32()),
        pa.array(vocab.tolist(), type=pa.string()),
    )
    arrays = {
        "ticker": dict_arr,
        "timestamp": pa.array(stamps, type=pa.int64()),
        **{c: pa.array(cols[c], type=pa.float32()) for c in BAR_COLUMNS},
    }
    schema = pa.schema([
        ("ticker", pa.dictionary(pa.int32(), pa.string())),
        ("timestamp", pa.int64()),
        *((c, pa.float32()) for c in BAR_COLUMNS),
    ])
    table = pa.table(arrays, schema=schema)
    target = mdir / PARQUET_FILE
    tmp = target.with_name(target.name + ".partial")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=["ticker"])
    os.replace(tmp, target)
    return target


def convert_month_to_parquet(root: str | Path, month: str) -> Path:
    """Convert an existing daily ``.npz`` month directory to ``bars.parquet``."""
    mdir = month_path(root, month)
    meta = read_month_meta(root, month)
    return write_month_parquet(mdir, meta)


def load_month(
    month: str,
    root: str | Path | None = None,
    *,
    point_in_time: bool = False,
    columns: Sequence[str] | None = None,
    as_ids: bool = False,
) -> dict[str, NDArray]:
    """Load one month of bars sorted by ``(ticker, timestamp)`` for ``evaluation_inputs``.

    Reads ``bars.parquet`` with native PyArrow column projection when present,
    falling back cleanly to daily ``.npz`` files otherwise.

    Parameters
    ----------
    month : str
        Calendar month ``YYYY-MM``.
    root : str | Path | None
        Local directory or Hub spec; defaults to :func:`default_root`.
    point_in_time : bool
        When True, restrict each day's rows to that day's S&P 500 members.
    columns : Sequence[str] | None
        Optional subset of :data:`BAR_COLUMNS` to project (default: all).
    as_ids : bool
        When True, return ``ticker`` as ``int32`` IDs plus ``tickers`` as the
        sorted string vocabulary so ``evaluation_inputs`` avoids string decoding.
    """
    local = resolve_root(root or default_root(), f"{month}-01", f"{month}-01")
    meta = read_month_meta(local, month)
    mdir = month_path(local, month)

    if columns is None:
        wanted = BAR_COLUMNS
    else:
        wanted = tuple(c for c in columns if c not in ("ticker", "timestamp"))
        unknown = [c for c in wanted if c not in BAR_COLUMNS]
        if unknown:
            raise ValueError(f"unknown Alpaca bar columns: {unknown}")

    parquet_path = mdir / PARQUET_FILE
    if parquet_path.is_file():
        read_cols = ["ticker", "timestamp", *wanted]
        table = pq.read_table(parquet_path, columns=read_cols)
        if table.num_rows == 0:
            empty_ticker = np.empty(0, dtype=np.int32) if as_ids else np.empty(0, dtype=str)
            out: dict[str, NDArray] = {
                "timestamp": np.empty(0, dtype=np.int64),
                "ticker": empty_ticker,
                **{c: np.empty(0, dtype=np.float32) for c in wanted},
            }
            if as_ids:
                out["tickers"] = np.empty(0, dtype=str)
            return out

        ticker_col = table.column("ticker").combine_chunks()
        if pa.types.is_dictionary(ticker_col.type):
            vocab = np.asarray(ticker_col.dictionary.to_pylist(), dtype=str)
            ticker_ids = ticker_col.indices.to_numpy(zero_copy_only=False).astype(
                np.int32, copy=False
            )
            # Ensure vocabulary is sorted so ID order matches alphabetical ticker order.
            if len(vocab) > 1 and not np.all(vocab[:-1] <= vocab[1:]):
                perm = np.argsort(vocab)
                inv = np.empty_like(perm)
                inv[perm] = np.arange(len(perm))
                vocab = vocab[perm]
                ticker_ids = inv[ticker_ids].astype(np.int32, copy=False)
        else:
            raw_names = np.asarray(ticker_col.to_pylist(), dtype=str)
            vocab, inv = np.unique(raw_names, return_inverse=True)
            ticker_ids = inv.astype(np.int32, copy=False)

        stamps = table.column("timestamp").to_numpy(zero_copy_only=False).astype(
            np.int64, copy=False
        )
        col_arrays = {
            c: table.column(c).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            for c in wanted
        }
    else:
        vocab, ticker_ids, stamps, col_arrays = _collect_npz_month(mdir, meta, wanted)

    if point_in_time and len(stamps):
        keep = _point_in_time_mask(stamps, ticker_ids, vocab, meta)
        ticker_ids = ticker_ids[keep]
        stamps = stamps[keep]
        col_arrays = {c: arr[keep] for c, arr in col_arrays.items()}

    # Ensure strict (ticker, timestamp) sort order (O(N) check when already sorted).
    if len(stamps) > 1:
        is_sorted = bool(
            np.all(
                (ticker_ids[:-1] < ticker_ids[1:])
                | ((ticker_ids[:-1] == ticker_ids[1:]) & (stamps[:-1] <= stamps[1:]))
            )
        )
        if not is_sorted:
            order = np.lexsort((stamps, ticker_ids))
            ticker_ids = ticker_ids[order]
            stamps = stamps[order]
            col_arrays = {c: arr[order] for c, arr in col_arrays.items()}

    if as_ids:
        return {
            "timestamp": stamps,
            "ticker": ticker_ids,
            "tickers": vocab,
            **col_arrays,
        }
    tickers_str = vocab[ticker_ids] if len(ticker_ids) else np.empty(0, dtype=str)
    return {
        "timestamp": stamps,
        "ticker": tickers_str,
        **col_arrays,
    }


def decision_times(
    month: str,
    root: str | Path | None = None,
    step_seconds: int = 300,
    *,
    skip_open_seconds: int | None = None,
    stop_before_close_seconds: int = 0,
) -> NDArray[np.int64]:
    """Decision timestamps on each regular session of the month, every ``step_seconds``."""
    meta = read_month_meta(
        resolve_root(root or default_root(), f"{month}-01", f"{month}-01"), month
    )
    skip = step_seconds if skip_open_seconds is None else skip_open_seconds
    out: list[int] = []
    for day in meta["days"]:
        start, end = session_epochs(day["date"], day["open"], day["close"])
        out.extend(range(start + skip, end - stop_before_close_seconds + 1, step_seconds))
    return np.asarray(out, dtype=np.int64)


def months_between(first: str, last: str) -> list[str]:
    current, stop, out = Month.parse(first), Month.parse(last), []
    while current <= stop:
        out.append(str(current))
        current = current.offset(1)
    return out


def symbols(members: dict[str, Iterable[str]]) -> list[str]:
    """Every name in any of the month's snapshots."""
    return sorted({t for tickers in members.values() for t in tickers})
