"""What each stock-day cost to trade, from WRDS Intraday Indicators: rules and ``LookupTable`` reader.

``CostTable`` compiles WRDS stock-day cost parquet files into a ``MAP_SHARED``
read-only ``stable_datasets.storage.LookupTable`` + ``Vocab`` (picklable by
path and shared across DataLoader workers with zero per-worker heap copies).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_datasets.storage import LookupTable, Vocab

from stable_finance.dataset.datasets.market1t.spec import (
    EASTERN_TIME,
    cache_root,
    is_hub,
    parse_hub,
)
from stable_finance.dataset.market import MarketData

# ── the table ────────────────────────────────────────────────────────────────

#: Stored columns, in order.
COLUMNS = (
    "date",
    "ticker",
    "quoted_bp",
    "effective_bp",
    "efq_raw",
    "efq",
    "efq_filled",
    "cost_bp",
)

#: The clip on the ratio (the causal-fwm-v1 default).
EFQ_CAP = 2.0

#: A quoted spread at or over this fraction of the mid (50%) is not a usable
#: denominator: the stock-day's ratio is left NaN and filled.
QUOTED_MAX = 0.5

#: The years the stored table covers.
FIRST_YEAR, LAST_YEAR = 2009, 2024

#: The table on the Hub (private).
COSTS_HUB = "hf://datasets/Humzahm/wrds-stock-day-costs"

BP = 1e4


def default_root() -> str:
    """``$WRDS_COSTS_DIR`` when set, else :data:`COSTS_HUB`."""
    return os.environ.get("WRDS_COSTS_DIR") or COSTS_HUB


def year_file(root: str | Path, year: int) -> Path:
    return Path(root) / "data" / f"costs_{int(year)}.parquet"


def resolve_years(root: str | Path | None, years: Iterable[int]) -> Path:
    """A local directory holding ``root``'s files for ``years``."""
    root = root or default_root()
    if not is_hub(root):
        return Path(root)
    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Reading the cost table from the Hub requires `uv sync --extra hf`"
        ) from error
    repo_type, repo_id, revision, subdir = parse_hub(str(root))
    prefix = f"{subdir}/" if subdir else ""
    patterns = [f"{prefix}data/costs_{int(y)}.parquet" for y in years] + [f"{prefix}README.md"]
    local = cache_root() / repo_id.replace("/", "--")
    if revision:
        local = local.with_name(f"{local.name}@{revision}")
    snapshot_download(
        repo_id,
        repo_type=repo_type,
        revision=revision,
        allow_patterns=patterns,
        local_dir=local,
    )
    return local / subdir if subdir else local


# ── the rules ────────────────────────────────────────────────────────────────


def usable(quoted: ArrayLike, effective: ArrayLike) -> NDArray[np.bool_]:
    """Stock-days whose ratio is defined: ``0 < quoted < 50%`` and ``effective > 0``."""
    q = np.asarray(quoted)
    e = np.asarray(effective)
    with np.errstate(invalid="ignore"):
        return (q > 0) & (q < QUOTED_MAX) & (e > 0)


def raw_ratio(quoted_frac: ArrayLike, effective_frac: ArrayLike) -> NDArray[np.float32]:
    """``effective / quoted`` in float32 where :func:`usable`, else NaN."""
    q = np.asarray(quoted_frac, dtype=np.float32)
    e = np.asarray(effective_frac, dtype=np.float32)
    ok = usable(q, e)
    out = np.full(q.shape, np.nan, dtype=np.float32)
    out[ok] = e[ok] / q[ok]
    return out


def _check_rules(cap, fill) -> None:
    if cap is not None and not (np.isfinite(cap) and cap > 0):
        raise ValueError("cap must be a positive number or None")
    if not (
        fill is None
        or fill == "median"
        or (
            isinstance(fill, (int, float))
            and not isinstance(fill, bool)
            and np.isfinite(fill)
            and fill >= 0
        )
    ):
        raise ValueError("fill must be 'median', a non-negative number, or None")


def clip_ratio(ratio: ArrayLike, cap: float | None = EFQ_CAP) -> NDArray[np.float32]:
    """The ratio clipped to ``[0, cap]`` (NaN stays NaN); ``cap=None`` leaves it."""
    r = np.asarray(ratio, dtype=np.float32)
    return r.copy() if cap is None else np.clip(r, np.float32(0), np.float32(cap))


def day_fill(clipped: NDArray[np.float32], fill="median") -> np.float32:
    """The EFQ a day charges a stock-day without its own."""
    if fill is None:
        return np.float32(np.nan)
    if fill == "median":
        return np.median(clipped) if len(clipped) else np.float32(np.nan)
    return np.float32(fill)


def charged_efq(
    dates: ArrayLike,
    ratio: ArrayLike,
    *,
    cap: float | None = EFQ_CAP,
    fill="median",
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """``(efq, filled)`` per row: the ratio after the clip, and the day's fill where NaN."""
    _check_rules(cap, fill)
    dates = np.asarray(dates).astype(str)
    clipped = clip_ratio(ratio, cap)
    filled = ~np.isfinite(clipped)
    out = clipped.copy()
    labels, index = np.unique(dates, return_inverse=True)
    for k in range(len(labels)):
        rows = index == k
        mine = rows & filled
        if mine.any():
            out[mine] = day_fill(clipped[rows & ~filled], fill)
    return out, filled


# ── reading it ───────────────────────────────────────────────────────────────


def load_year(
    year: int,
    root: str | Path | None = None,
    columns: Iterable[str] | None = None,
):
    """One year of the table as a pandas DataFrame, as stored."""
    import pandas as pd

    local = resolve_years(root, [year])
    path = year_file(local, year)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no cost table for {year}")
    frame = pd.read_parquet(path, columns=None if columns is None else list(columns))
    for name in ("date", "ticker"):
        if name in frame:
            frame[name] = frame[name].astype(str)
    return frame


def decision_dates(decisions: ArrayLike) -> NDArray[np.str_]:
    """Each decision's trading day, ``YYYY-MM-DD`` in New York, from epoch seconds.

    Vectorized via unique UTC-hour lookup: ``America/New_York`` offsets and DST
    transitions fall strictly on whole UTC hour boundaries, so every timestamp
    within a UTC hour shares the exact same New York calendar date.
    """
    stamps = np.asarray(decisions)
    if stamps.size == 0:
        return np.empty(stamps.shape, dtype="U10")
    if stamps.dtype.kind == "M":
        sec = stamps.astype("datetime64[s]").astype(np.int64)
    else:
        sec = stamps.astype(np.int64, copy=False)
    hours = np.floor_divide(sec.ravel(), 3600)
    unique_hours, inverse = np.unique(hours, return_inverse=True)
    hour_dates = np.array(
        [
            dt.datetime.fromtimestamp(int(h) * 3600, EASTERN_TIME).strftime("%Y-%m-%d")
            for h in unique_hours.tolist()
        ],
        dtype="U10",
    )
    return hour_dates[inverse].reshape(stamps.shape)


def _date_to_int(date: str) -> int:
    s = str(date)[:10]
    return int(s[:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])


class CostTable:
    """Stock-day cost table backed by ``MAP_SHARED`` ``LookupTable`` + ``Vocab``.

    Pickles by lookup directory path so DataLoader workers share the read-only
    mmap pages without duplicating per-day Python dicts in each worker process.
    """

    def __init__(
        self,
        years: Iterable[int],
        root: str | Path | None = None,
        *,
        cap: float | None = EFQ_CAP,
        fill="median",
        cache_dir: str | Path | None = None,
    ):
        _check_rules(cap, fill)
        self.cap, self.fill = cap, fill
        years_sorted = sorted({int(y) for y in years})
        self.years = tuple(years_sorted)
        local = resolve_years(root, years_sorted)

        # Deterministic content key so repeated opens / workers share one MAP_SHARED table.
        fingerprint_parts = [f"cap={cap!r}", f"fill={fill!r}"]
        for year in years_sorted:
            path = year_file(local, year)
            if not path.is_file():
                raise FileNotFoundError(f"{path}: no cost table for {year}")
            stat = path.stat()
            fingerprint_parts.append(f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}")
        digest = hashlib.sha256("|".join(fingerprint_parts).encode()).hexdigest()[:20]

        lookup_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(tempfile.gettempdir()) / "stable_finance_wrds_costs" / digest
        )
        if not (
            (lookup_dir / "meta.json").is_file()
            and (lookup_dir / "tickers.vocab.json").is_file()
            and (lookup_dir / "table").is_dir()
        ):
            self._build_lookup(years_sorted, local, lookup_dir)
        self._load_lookup(lookup_dir)

    @classmethod
    def open_lookup(cls, path: str | Path) -> CostTable:
        """Open a previously persisted ``MAP_SHARED`` ``CostTable`` directory."""
        obj = object.__new__(cls)
        obj._load_lookup(Path(path))
        return obj

    def _build_lookup(self, years: list[int], local: Path, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        all_tickers: list[np.ndarray] = []
        all_date_ints: list[np.ndarray] = []
        all_values: list[np.ndarray] = []
        day_fills: dict[str, float] = {}

        for year in years:
            frame = load_year(year, local, columns=["date", "ticker", "quoted_bp", "efq_raw"])
            for day, group in frame.groupby("date", sort=True):
                day_str = str(day)
                d_int = _date_to_int(day_str)
                tickers = group["ticker"].to_numpy().astype(str)
                quoted = group["quoted_bp"].to_numpy(np.float32)
                clipped = clip_ratio(group["efq_raw"].to_numpy(np.float32), self.cap)
                own = np.isfinite(clipped)
                fill_val = day_fill(clipped[own], self.fill)
                efq = np.where(own, clipped, fill_val).astype(np.float32)
                day_fills[day_str] = float(fill_val)

                vals = np.empty((len(tickers), 3), dtype=np.float64)
                vals[:, 0] = efq.astype(np.float64)
                vals[:, 1] = own.astype(np.float64)
                vals[:, 2] = quoted.astype(np.float64)

                all_tickers.append(tickers)
                all_date_ints.append(np.full(len(tickers), d_int, dtype=np.int64))
                all_values.append(vals)

        if all_tickers:
            tickers_cat = np.concatenate(all_tickers)
            date_keys = np.concatenate(all_date_ints)
            values_cat = np.concatenate(all_values, axis=0)
            unique_tickers = sorted(set(tickers_cat.tolist()))
        else:
            tickers_cat = np.empty(0, dtype=str)
            date_keys = np.empty(0, dtype=np.int64)
            values_cat = np.empty((0, 3), dtype=np.float64)
            unique_tickers = []

        vocab = Vocab.write(out_dir / "tickers.vocab.json", unique_tickers, overwrite=True)
        group_ids = (
            vocab.encode(tickers_cat).astype(np.int32)
            if len(tickers_cat)
            else np.empty(0, dtype=np.int32)
        )
        LookupTable.write(
            out_dir / "table",
            group_ids,
            date_keys,
            values_cat,
            dtype=np.float64,
            duplicate="last",
            overwrite=True,
        )
        meta = {
            "years": list(years),
            "cap": self.cap,
            "fill": self.fill,
            "day_fills": day_fills,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta))

    def _load_lookup(self, lookup_dir: Path) -> None:
        self.lookup_dir = Path(lookup_dir)
        meta = json.loads((self.lookup_dir / "meta.json").read_text())
        self.years = tuple(int(y) for y in meta["years"])
        self.cap = meta["cap"]
        self.fill = meta["fill"]
        self._day_fills: dict[str, np.float32] = {
            str(d): np.float32(v) for d, v in meta["day_fills"].items()
        }
        self._day_fills_by_int: dict[int, np.float32] = {
            _date_to_int(d): v for d, v in self._day_fills.items()
        }
        self.vocab = Vocab.open(self.lookup_dir / "tickers.vocab.json")
        self.table = LookupTable.open(self.lookup_dir / "table")

    def __reduce__(self):
        return (CostTable.open_lookup, (str(self.lookup_dir),))

    def _day_fill_for(self, date: str) -> np.float32:
        key = str(date)
        if key not in self._day_fills:
            raise KeyError(f"{date}: the cost table has no rows that day")
        return self._day_fills[key]

    def _lookup_day(self, date: str, tickers: ArrayLike) -> tuple[NDArray[np.float64], np.float32]:
        fill_value = self._day_fill_for(date)
        arr = np.asarray(tickers, dtype=str)
        if not len(arr):
            return np.empty((0, 3), dtype=np.float64), fill_value
        group_ids = self.vocab.encode(arr, missing=-1).astype(np.int32)
        key = np.int64(_date_to_int(str(date)))
        vals = self.table.lookup(group_ids, key, fill_value=np.nan)
        return vals, fill_value

    def efq(self, date: str, tickers: ArrayLike) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """``(efq, own)``: each ticker's charged EFQ that day, and whether it is its own ratio."""
        vals, fill_value = self._lookup_day(date, tickers)
        if not len(vals):
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)
        hit = np.isfinite(vals[:, 1])
        efq = np.where(hit, vals[:, 0], float(fill_value)).astype(np.float32)
        own = hit & (vals[:, 1] > 0.5)
        return efq, own

    def quoted_bp(self, date: str, tickers: ArrayLike) -> NDArray[np.float64]:
        """Each ticker's session quoted spread in bp that day; NaN where not listed."""
        vals, _ = self._lookup_day(date, tickers)
        if not len(vals):
            return np.empty(0, dtype=np.float64)
        return np.asarray(vals[:, 2], dtype=np.float64)

    def cost_bp(self, date: str, tickers: ArrayLike) -> NDArray[np.float64]:
        """Each ticker's ROUND-TRIP cost that day in bp of the price: ``efq x quoted_bp``."""
        efq, _ = self.efq(date, tickers)
        return efq.astype(np.float64) * self.quoted_bp(date, tickers)

    def on_grid(
        self,
        field: str,
        decisions: ArrayLike,
        assets: ArrayLike,
    ) -> NDArray[np.float64]:
        """``(decision, asset)`` array of ``field`` via one vectorized ``LookupTable`` lookup."""
        if field not in ("efq", "quoted_bp", "cost_bp"):
            raise ValueError(f"field {field!r}; expected efq, quoted_bp or cost_bp")
        dates = decision_dates(decisions)
        assets_arr = np.asarray(assets, dtype=str)
        if not len(dates) or not len(assets_arr):
            return np.empty((len(dates), len(assets_arr)), dtype=np.float64)

        uniq_dates, inv = np.unique(dates, return_inverse=True)
        uniq_keys = np.empty(len(uniq_dates), dtype=np.int64)
        uniq_fills = np.empty(len(uniq_dates), dtype=np.float64)
        for i, d in enumerate(uniq_dates.tolist()):
            uniq_fills[i] = float(self._day_fill_for(d))
            uniq_keys[i] = _date_to_int(d)

        asset_ids = self.vocab.encode(assets_arr, missing=-1).astype(np.int32)
        # Single vectorized 2D broadcast lookup on unique trading dates, then scatter via inv.
        vals = self.table.lookup(asset_ids[None, :], uniq_keys[:, None], fill_value=np.nan)
        hit = np.isfinite(vals[:, :, 1])
        efq_u = np.where(hit, vals[:, :, 0], uniq_fills[:, None]).astype(np.float32).astype(np.float64)
        quoted_u = vals[:, :, 2]

        if field == "efq":
            out_u = efq_u
        elif field == "quoted_bp":
            out_u = quoted_u
        else:
            out_u = efq_u * quoted_u
        return out_u[inv]


def with_stock_day_cost(market: MarketData, table: CostTable) -> MarketData:
    """``market`` with its ``half_spread`` replaced by half each stock-day's ``cost_bp``."""
    half = table.on_grid("cost_bp", market.decisions, market.assets) / (2 * BP)
    columns = dict(market.columns)
    columns["half_spread"] = half
    return MarketData(
        columns,
        market.decisions,
        market.assets,
        market.estimated | {"half_spread"},
    )
