"""The day-major store: day builders, thin legacy v1 daystore reader, and evaluation inputs.

DAYSTORE. Day-major representation of the dense panel: one record per trading day.

A cross-sectional CELL -- K stocks sharing one (date, anchor, resolution)
window -- is the unit everything downstream trains on and evaluates. New stores
are written as multi-day ``Market1TStore`` directories (``store.py``). This
module provides the shared ``DayArrays`` / ``DayReader`` protocol, target and
anchor-sidecar builders, objective caching, and ``DayRecord`` — a thin
read-only reader for legacy version-1 ``{root}/{YYYY}/{MM}/{YYYY-MM-DD}/``
day directories (``features.npy`` or ``features.npy.zst``) such as those on
Hugging Face Hub.

LEGACY V1 RECORD, ``{root}/{YYYY}/{MM}/{YYYY-MM-DD}/``:

    meta.json          date, tickers (sorted), rows, open_tod, columns,
                       anchors, types, horizons, dtype, version (1), schema,
                       origin, timeline, objective
    features.npy       (N, C, rows) float32 dense panel (or features.npy.zst)
    first_row.npy      (N,) int32, the trimmed grid's offset per ticker
    targets_raw.npy    (A, N, T, H) float32: anchor_targets per ticker
    targets_zscore.npy, targets_uniform.npy, targets_rank.npy
                       the cross-sectional transforms, cell by cell, with the
                       same thresholds and arithmetic as ``build_targets``
    count.npy          (A, T, H) int32 finite names per cell

    objectives/<key>/  the same target files for another objective (horizons,
                       execution window, price), cached on request; see
                       ``DayReader.objective_arrays``

The stored ``targets_*`` are ONE objective's labels -- the record's
``default_objective`` -- kept because the loader needs them fast. They are a
cache, not the definition: any other objective is computed from the stored
features on demand, and an objective's key says which definition a cached
array holds.

``{root}/{YYYY}/{MM}/index.json`` lists a legacy month's days with their sizes
so a span can be discovered and budgeted without opening a record.

VERSION 1 records, which the published Hub store holds, keep the features as
one ``features.npy`` memmap (``features.npy.zst`` on the wire, unpacked once by
``decompress_day``) and have none of the arrays at the anchors. They read the
same, from the features. One written before the schema, timeline and objective
fields existed is the Market-1T schema at 1 Hz, with its stored types and
horizons at one-minute windows.

WHAT IS NOT HERE. Extended hours: the store is the regular session only.
Risk-factor channels, which stay in ``1Hz_risk_factors``. The industry map,
which is monthly (``ingest.build_industry_map``); :func:`market_from_days`
joins it onto the decisions on request.

EVALUATION INPUTS. Evaluation inputs read from the dataset's stores, independent of any model.

Market data and realized forward returns for a set of day records, on one
shared decision and asset grid, and the panel cache's quotes joined onto
arbitrary rows.

A quote and a realized return are properties of a (date, anchor, ticker) row.
They do not depend on which encoder produced an embedding for that row, which
is what makes this module the join that lets a portfolio be built from
embeddings that were computed for something else entirely: score a sweep once,
then attach the market to it as often as the analysis needs, with no second
forward pass.

:class:`MarketPanel` reads one month of cached panel metadata -- quotes and
raw targets -- WITHOUT touching the cached views, which are the only large
array in a panel. :meth:`MarketPanel.align` then reorders it onto an arbitrary
set of rows, and :func:`to_grid` scatters flat rows onto the
``(decision, asset, horizon)`` rectangle every other stage speaks.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_datasets.storage import ReadStats, SeriesPackWriter
from stable_datasets.storage.record_index import atomic_publish_dir

from stable_finance.dataset.anchors import (
    DEFAULT_ANCHOR_SPEC,
    DEFAULT_TARGET_HORIZONS,
    AnchorSpec,
)
from stable_finance.dataset.characteristics import months_since_1926, trailing_from_days
from stable_finance.dataset.datasets.market1t.industry import (
    IndustryLookup,
    industry_codes,
)
from stable_finance.dataset.datasets.market1t.spec import (
    Month,
    Timeline,
    as_timeline,
    is_hub,
    resolve_root,
    standard_open_est,
)
from stable_finance.dataset.datasets.market1t.views import (
    last_traded_vwap,
    trade_count_index,
)
from stable_finance.dataset.market import MarketData
from stable_finance.dataset.objective import Objective, cross_section_transforms
from stable_finance.dataset.outcomes import (
    ANCHOR_TARGET_TYPES,
    anchor_targets,
    supported_targets,
)
from stable_finance.dataset.schema import FeatureSchema, default_schema
from stable_finance.evaluation.returns.contract import ForwardReturns

if TYPE_CHECKING:
    import torch

# ── daystore ─────────────────────────────────────────────────────────────────

PACK_DIR = "pack"
ANCHORS_MARKET = "anchors_market.npy"
ANCHORS_EXEC = "anchors_exec.npy"
DAY_SUMMARY = "day_summary.npy"
PRIOR_VWAP = "prior_vwap.npy"
OBJECTIVES = "objectives"
TRANSFORMS = ("zscore", "uniform", "rank")
# Version 1 records only.
FEATURES = "features.npy"
FEATURES_ZST = "features.npy.zst"
DEFAULT_COMPRESSION = "zstd"
DEFAULT_CHUNK_LEN = 4096
DEFAULT_DELAY_SECONDS = 5
DEFAULT_DEPTH_SECONDS = 5
# A ticker-day with fewer rows than this is excluded from every cross-section,
# as build_targets excludes it (``len(res[1]) < 10``); its features are kept.
MIN_ROWS = 10
# Series decoded together by a pass over a whole day.
_READ_BATCH = 64


# ── discovery ────────────────────────────────────────────────────────────────


def day_dir(root: str | Path, date: str) -> Path:
    return Path(root) / date[:4] / date[5:7] / date


def month_dir(root: str | Path, month: Month | str) -> Path:
    value = Month.parse(month)
    return Path(root) / f"{value.year:04d}" / f"{value.month:02d}"


def discover_days(root: str | Path, date_start: str, date_end: str) -> list[Path]:
    """Every day directory in ``[date_start, date_end]``, chronological.

    Uses the month ``index.json`` when it exists (the writer's last act, so its
    presence means the month is complete) and falls back to a directory scan
    for a month that is still being written.

    ``root`` may be a Hub spec (see :mod:`stable_finance.dataset.datasets.market1t.spec`). A
    version 1 Hub copy ships ``features.npy.zst`` only, so each such day in
    range is then decompressed beside it, once.
    """
    hub = is_hub(root)
    start, end = str(date_start)[:10], str(date_end)[:10]
    root = resolve_root(root, start, end)
    out: list[Path] = []
    month, last = Month.parse(start[:7]), Month.parse(end[:7])
    while month <= last:
        mdir = month_dir(root, month)
        index = mdir / "index.json"
        if index.is_file():
            days = [d["date"] for d in json.loads(index.read_text())["days"]]
        elif mdir.is_dir():
            days = sorted(p.name for p in month_records(mdir))
        else:
            days = []
        out.extend(mdir / d for d in days if start <= d <= end)
        month = month.offset(1)
    if not out:
        raise ValueError(
            f"No daystore days under {root} in [{date_start}, {date_end}]; "
            f"expected {root}/YYYY/MM/YYYY-MM-DD/ records"
        )
    if hub:
        for day in out:
            if (day / FEATURES_ZST).is_file():
                decompress_day(day, remove_zst=False)
    return out


def month_records(mdir: str | Path) -> list[Path]:
    """The day records written directly under a month directory, by date."""
    return sorted(
        p for p in Path(mdir).iterdir() if p.is_dir() and (p / "meta.json").is_file()
    )


# ── arrays at the anchors ────────────────────────────────────────────────────


@dataclass(frozen=True)
class DaySidecars:
    """What evaluation reads of a day at its anchors, a few MB beside the pack."""

    anchors_market: np.ndarray  # (A, N, C) float32
    anchors_exec: np.ndarray | None  # (A, N, 4) float64, None without quotes
    day_summary: np.ndarray  # (N, 2) float64: closing price, dollar volume
    prior_vwap: np.ndarray  # (N, A) float32
    exec_delay_seconds: int = DEFAULT_DELAY_SECONDS
    exec_depth_seconds: int = DEFAULT_DEPTH_SECONDS


def _reduce_finite(block: np.ndarray, how: str) -> np.ndarray:
    """``mean``, ``min`` or ``max`` of the finite values on the last axis, else NaN."""
    block = np.asarray(block, dtype=np.float64)
    finite = np.isfinite(block)
    if how == "mean":
        value = np.where(finite, block, 0.0).sum(axis=-1) / np.maximum(
            finite.sum(axis=-1), 1
        )
    elif how == "min":
        value = np.where(finite, block, np.inf).min(axis=-1, initial=np.inf)
    else:
        value = np.where(finite, block, -np.inf).max(axis=-1, initial=-np.inf)
    return np.where(finite.any(axis=-1), value, np.nan)


def _arrival_row(anchor: int, delay_seconds: int, open_tod: int, bar: int) -> int:
    """The first row at or after ``delay_seconds`` past an anchor."""
    return -(-(int(anchor) + int(delay_seconds) - open_tod) // bar)


def _quote_columns(schema: FeatureSchema) -> list[int]:
    """Columns of bid and ask, then their sizes; empty without quotes."""
    if not schema.has("bid_price", "ask_price"):
        return []
    roles = ["bid_price", "ask_price"]
    if schema.has("bid_size", "ask_size"):
        roles += ["bid_size", "ask_size"]
    return [schema.role_index(r) for r in roles]


def _arrival_quotes(
    quotes: np.ndarray, first_row: np.ndarray, arrival: int, depth_rows: int
) -> np.ndarray:
    """``(N, 4)`` bid, ask and their sizes averaged over the last ``depth_rows`` rows.

    ``quotes`` ``(N, 2 or 4, rows)`` holds the :func:`_quote_columns` with row 0
    the session's first. NaN for a name not yet quoted, a size the schema
    lacks, and an arrival off the session.
    """
    out = np.full((len(quotes), 4), np.nan)
    if not 0 <= arrival < quotes.shape[2]:
        return out
    live = first_row <= arrival
    out[live, :2] = quotes[live, :2, arrival]
    if quotes.shape[1] == 4:
        lo = max(arrival + 1 - depth_rows, 0)
        out[:, 2:] = _reduce_finite(quotes[:, 2:, lo : arrival + 1], "mean")
    return out


def _closes_and_dollars(features: np.ndarray, schema: FeatureSchema) -> np.ndarray:
    """``(N, 2)``: each name's last price of the day, and its dollar volume over it."""
    n, _, rows = features.shape
    take = lambda role: np.asarray(
        features[:, schema.role_index(role), :], dtype=np.float64
    )
    if schema.has("bid_price", "ask_price"):
        bid, ask = take("bid_price"), take("ask_price")
        price = np.where(
            np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid),
            (bid + ask) / 2,
            np.nan,
        )
    else:
        role = next((r for r in ("mid", "close", "vwap") if schema.has(r)), None)
        price = take(role) if role else np.full((n, rows), np.nan)
    finite = np.isfinite(price)
    last = np.where(
        finite.any(axis=1), rows - 1 - np.argmax(finite[:, ::-1], axis=1), 0
    )
    closes = np.where(finite.any(axis=1), price[np.arange(n), last], np.nan)
    dollars = np.full(n, np.nan)
    traded = next((r for r in ("vwap", "close", "mid") if schema.has(r)), None)
    if schema.has("volume") and traded is not None:
        dollars = np.nan_to_num(take("volume") * take(traded), nan=0.0).sum(axis=1)
    return np.column_stack([closes, dollars])


def _prior_vwap_at(
    features: np.ndarray, anchors_row: np.ndarray, schema: FeatureSchema
) -> np.ndarray:
    """``(N, A)`` float32: the last traded VWAP strictly before each anchor's row."""
    n, _, rows = features.shape
    out = np.full((n, len(anchors_row)), np.nan, dtype=np.float32)
    vwap_index, count_index = schema.optional_index("vwap"), trade_count_index(schema)
    if vwap_index is None or not n or not rows:
        return out
    vwap = features[:, vwap_index, :]
    traded = np.isfinite(vwap)
    if count_index is not None:
        traded &= features[:, count_index, :] > 0
    last = np.where(traded, np.arange(rows, dtype=np.int32), np.int32(-1))
    np.maximum.accumulate(last, axis=1, out=last)
    for a, row in enumerate(anchors_row.tolist()):
        if row <= 0:
            continue
        before = last[:, min(row, rows) - 1]
        hit = np.flatnonzero(before >= 0)
        out[hit, a] = vwap[hit, before[hit]]
    return out


def compute_day_sidecars(
    features: np.ndarray,
    first_row: np.ndarray,
    anchors: np.ndarray,
    *,
    open_tod: int,
    bar_seconds: int,
    schema: FeatureSchema,
    exec_delay_seconds: int = DEFAULT_DELAY_SECONDS,
    exec_depth_seconds: int = DEFAULT_DEPTH_SECONDS,
) -> DaySidecars:
    """A day's arrays at its anchors, from its ``(N, C, rows)`` features."""
    n, c, rows = features.shape
    anchors = np.asarray(anchors, dtype=np.int64)
    anchors_row = (anchors - open_tod) // bar_seconds
    market = np.full((len(anchors), n, c), np.nan, dtype=np.float32)
    for a, row in enumerate(anchors_row.tolist()):
        if (anchors[a] - open_tod) % bar_seconds == 0 and 0 <= row < rows:
            live = first_row <= row
            market[a, live] = features[live, :, row]
    columns = _quote_columns(schema)
    arrivals = None
    if columns:
        quotes = features[:, columns]
        depth_rows = max(1, -(-int(exec_depth_seconds) // bar_seconds))
        arrivals = np.empty((len(anchors), n, 4))
        for a, anchor in enumerate(anchors.tolist()):
            row = _arrival_row(anchor, exec_delay_seconds, open_tod, bar_seconds)
            arrivals[a] = _arrival_quotes(quotes, first_row, row, depth_rows)
    return DaySidecars(
        anchors_market=market,
        anchors_exec=arrivals,
        day_summary=_closes_and_dollars(features, schema),
        prior_vwap=_prior_vwap_at(features, anchors_row, schema),
        exec_delay_seconds=int(exec_delay_seconds),
        exec_depth_seconds=int(exec_depth_seconds),
    )


# ── the record ───────────────────────────────────────────────────────────────


class RecentCache:
    """The ``maxsize`` most recently used values; older ones are dropped."""

    def __init__(self, maxsize: int) -> None:
        self.maxsize = maxsize
        self._items: OrderedDict = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def get(self, key):
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key, value) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.maxsize:
            self._items.popitem(last=False)


@dataclass(frozen=True)
class CellRead:
    """A window of K stocks and the last VWAP each traded at before it.

    ``block`` ``(K, lead + length, C)`` may begin ``lead`` rows early: the
    rows the prior VWAP was read from, kept so that a device copy moves one
    contiguous block.
    """

    block: torch.Tensor
    lead: int
    prior_vwap: np.ndarray  # (K,) float64, NaN where none has traded
    stats: ReadStats

    @property
    def window(self) -> torch.Tensor:
        """``(K, length, C)``, a view of ``block``."""
        return self.block[:, self.lead :]


class DayReader:
    """One trading day of a store; nothing is read until asked for.

    :class:`DayRecord` opens a day of its own directory, and
    :meth:`Market1TStore.day <stable_finance.dataset.datasets.market1t.store.Market1TStore.day>`
    one of a multi-day store. A subclass sets the attributes below and
    ``_read``.
    """

    path: Path  # holds the day's arrays at the anchors, targets and objectives
    meta: dict
    date: str
    rows: int
    open_tod: int
    origin: int
    schema: FeatureSchema
    timeline: Timeline
    bar_seconds: int
    anchors: np.ndarray  # (A,) int64, seconds past the origin
    types: tuple[str, ...]
    horizons: np.ndarray
    first_row: np.ndarray  # (N,)
    tickers: np.ndarray  # (N,) object
    chunk_len: int = DEFAULT_CHUNK_LEN

    def __init__(self, objectives: RecentCache | None = None) -> None:
        self._arrays = RecentCache(12)
        self._objectives = RecentCache(8) if objectives is None else objectives

    def _read(
        self, idx: np.ndarray, starts: np.ndarray, length: int, **options
    ) -> tuple[torch.Tensor, ReadStats]:
        raise NotImplementedError

    def _array(self, path: Path, *, mmap: bool = True) -> np.ndarray | None:
        """A stored array, kept open while recently used; None when there is none.

        A memmap holds a file descriptor, so a day keeps a few and no more.
        """
        array = self._arrays.get(path)
        if array is None and path.is_file():
            array = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
            self._arrays.put(path, array)
        return array

    def close(self) -> None:
        """Drop the stored arrays held open; a later read reopens them."""
        self._arrays.clear()

    # -- lazily opened arrays --------------------------------------------------

    @property
    def n_tickers(self) -> int:
        return len(self.first_row)

    @cached_property
    def anchors_row(self) -> np.ndarray:
        return (self.anchors - self.open_tod) // self.bar_seconds

    @cached_property
    def _ticker_index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tickers)}

    @cached_property
    def _anchor_index(self) -> dict[int, int]:
        return {int(a): i for i, a in enumerate(self.anchors)}

    @property
    def features(self) -> np.ndarray:
        """``(N, C, rows)`` float32: the whole day."""
        return self.window(np.arange(self.n_tickers), 0, self.rows)

    @property
    def anchors_market(self) -> np.ndarray | None:
        return self._array(self.path / ANCHORS_MARKET)

    @property
    def anchors_exec(self) -> np.ndarray | None:
        return self._array(self.path / ANCHORS_EXEC)

    @property
    def day_summary(self) -> np.ndarray | None:
        return self._array(self.path / DAY_SUMMARY, mmap=False)

    @property
    def prior_vwap_at_anchors(self) -> np.ndarray | None:
        return self._array(self.path / PRIOR_VWAP, mmap=False)

    def targets_array(self, transform: str = "raw") -> np.ndarray:
        array = self._array(self.path / f"targets_{transform}.npy")
        if array is None:
            raise FileNotFoundError(f"{self.path} has no targets_{transform}.npy")
        return array

    @property
    def count(self) -> np.ndarray:
        return self._array(self.path / "count.npy", mmap=False)

    # -- reads -------------------------------------------------------------------

    def ticker_index(self, ticker: str) -> int:
        return self._ticker_index[ticker]

    def anchor_row(self, anchor_tod: int) -> int:
        """Row of an anchor given in seconds past the origin."""
        return (int(anchor_tod) - self.open_tod) // self.bar_seconds

    def feasible_from(self, start_row: int) -> np.ndarray:
        """Tickers whose grid begins at or before ``start_row``."""
        return self.first_row <= int(start_row)

    def read(
        self,
        idx,
        start_row,
        length: int,
        *,
        channels=None,
        out: torch.Tensor | None = None,
        pin: bool = False,
        share: bool = False,
    ) -> tuple[torch.Tensor, ReadStats]:
        """``(K, length, C)`` float32 rows of ``idx`` tickers, and what the read cost.

        ``start_row`` is the window's first row, or ``(K,)`` of them. ``out`` receives the rows in place; ``pin`` and ``share`` say where a
        pack read allocates them otherwise (page-locked, or shared memory
        inside a loader worker).
        """
        starts, length = np.asarray(start_row, dtype=np.int64), int(length)
        if starts.size and (starts.min() < 0 or starts.max() + length > self.rows):
            raise ValueError(
                f"window [{starts.min()}, {starts.max() + length}) outside the "
                f"{self.rows}-row session of {self.date}"
            )
        return self._read(
            np.asarray(idx, dtype=np.int64),
            starts,
            length,
            channels=channels,
            out=out,
            pin=pin,
            share=share,
        )

    def window(self, idx, start_row, length: int, *, channels=None) -> np.ndarray:
        """``(K, C, length)`` float32 copy of ``length`` rows for ``idx`` tickers."""
        block, _ = self.read(idx, start_row, length, channels=channels)
        return np.ascontiguousarray(block.numpy().transpose(0, 2, 1))

    def _prior_from(self, idx: np.ndarray, start_row: int) -> tuple[np.ndarray, int]:
        """``(base, row)``: the prior VWAP at ``row``, with ``[row, start_row)`` still to scan.

        ``row`` is the last anchor's at or before ``start_row``, or 0 when no
        anchor precedes it.
        """
        base = np.full(len(idx), np.nan)
        if self.schema.optional_index("vwap") is None or not len(idx):
            return base, start_row
        stored = self.prior_vwap_at_anchors
        if stored is not None and len(self.anchors_row):
            a = int(np.searchsorted(self.anchors_row, start_row, side="right")) - 1
            if a >= 0 and self.anchors_row[a] > 0:
                return stored[idx, a].astype(np.float64), int(self.anchors_row[a])
        return base, 0

    def _scan_vwap(
        self, idx: np.ndarray, first: int, stop: int, fill: np.ndarray
    ) -> np.ndarray:
        """The last VWAP traded at in rows ``[first, stop)``, else ``fill``."""
        count = trade_count_index(self.schema)
        channels = [self.schema.optional_index("vwap")]
        if count is not None:
            channels.append(count)
        rows = self.window(idx, first, stop - first, channels=channels)
        return last_traded_vwap(rows[:, 0], None if count is None else rows[:, 1], fill)

    def prior_vwap(self, idx, start_row: int, *, lookback: int = 3600) -> np.ndarray:
        """``(K,)`` float64: the last VWAP each stock traded at before ``start_row``.

        Scans the rows since the last anchor at or before it. A record that
        does not store the answer at its anchors is scanned ``lookback`` rows
        back, then from the open for the stocks that did not trade in them.
        """
        idx, start_row = np.asarray(idx, dtype=np.int64), int(start_row)
        prior, row = self._prior_from(idx, start_row)
        if row >= start_row:
            return prior
        near = max(row, start_row - lookback)
        if near == row:
            return self._scan_vwap(idx, row, start_row, prior)
        out = self._scan_vwap(idx, near, start_row, np.full(len(idx), np.nan))
        missing = np.flatnonzero(np.isnan(out))
        if len(missing):
            out[missing] = self._scan_vwap(idx[missing], row, near, prior[missing])
        return out

    def read_with_prior(
        self,
        idx,
        start_row: int,
        length: int,
        *,
        out: torch.Tensor | None = None,
        pin: bool = False,
        share: bool = False,
    ) -> CellRead:
        """A window and its prior VWAP, reading each chunk they share once.

        A window rarely starts on an anchor, and the rows between the anchor
        before it and its start usually lie in the window's own first chunk,
        so one read spans both. ``out`` ``(K, length, C)`` receives the window
        alone.
        """
        idx, start_row, length = (
            np.asarray(idx, dtype=np.int64),
            int(start_row),
            int(length),
        )
        prior, row = self._prior_from(idx, start_row)
        lead = start_row - row
        if not 0 < lead <= self.chunk_len:
            block, stats = self.read(
                idx, start_row, length, out=out, pin=pin, share=share
            )
            if lead > 0:
                prior = self.prior_vwap(idx, start_row)
            return CellRead(block, 0, prior, stats)
        block, stats = self.read(
            idx,
            row,
            lead + length,
            pin=pin and out is None,
            share=share and out is None,
        )
        count = trade_count_index(self.schema)
        before = block[:, :lead].numpy()
        prior = last_traded_vwap(
            before[:, :, self.schema.optional_index("vwap")],
            None if count is None else before[:, :, count],
            prior,
        )
        if out is None:
            return CellRead(block, lead, prior, stats)
        out.copy_(block[:, lead:])
        return CellRead(out, 0, prior, stats)

    def targets(
        self,
        transform: str,
        anchor_tod: int,
        idx,
        types,
        horizons,
        *,
        objective: Objective | None = None,
    ) -> np.ndarray:
        """``(K, len(types) * len(horizons))`` float32, type-major like
        :func:`stable_finance.dataset.outcomes.get_target_names`.

        NaN for an anchor off the grid or a (type, horizon) the record does
        not carry -- the loss masks NaN, so an unavailable label costs a row,
        never a crash inside a worker. ``objective`` reads that objective's
        labels (see :meth:`objective_arrays`); the default is the stored one.
        """
        idx = np.asarray(idx, dtype=np.int64)
        resolved = (objective or self.default_objective).resolve(self.schema)
        type_index = {t: i for i, t in enumerate(resolved.types)}
        h_index = {int(h): i for i, h in enumerate(resolved.horizons)}
        ti = [type_index.get(str(t), -1) for t in types]
        hi = [h_index.get(int(h), -1) for h in horizons]
        ai = self._anchor_index.get(int(anchor_tod))
        out = np.full((len(idx), len(ti) * len(hi)), np.nan, dtype=np.float32)
        if ai is None or min(ti) < 0 or min(hi) < 0:
            return out
        array = self.objective_arrays(resolved)[transform]
        block = np.asarray(array[ai, idx])  # (K, T, H)
        out[:] = block[:, ti][:, :, hi].reshape(len(idx), -1)
        return out

    def labels(
        self,
        anchor_tod: int,
        idx,
        objective: Objective | None = None,
        *,
        transform: str = "uniform",
    ) -> np.ndarray:
        """``(K, n_labels)`` labels of ``idx`` at an anchor, in ``objective.names`` order.

        The standardized forms come from the FULL cross-section of the cell,
        however few names ``idx`` holds: a batch of K is labelled relative to
        every name observed, not ranked among itself.
        """
        resolved = (objective or self.default_objective).resolve(self.schema)
        return self.targets(
            transform,
            anchor_tod,
            idx,
            resolved.types,
            resolved.horizons,
            objective=resolved,
        )

    # -- objectives --------------------------------------------------------------

    @cached_property
    def default_objective(self) -> Objective:
        """The objective the stored ``targets_*`` arrays hold."""
        # A record written before objectives were stored holds Market-1T's
        # standard labels: its types and horizons, one-minute windows.
        stored = (
            Objective.from_dict(self.meta["objective"])
            if "objective" in self.meta
            else Objective(
                types=self.types, horizons=tuple(int(h) for h in self.horizons)
            )
        )
        return stored.resolve(self.schema)

    def objective_dir(self, objective: Objective, cache_root=None) -> Path:
        """Where ``objective``'s labels for this day are cached."""
        key = objective.resolve(self.schema).key
        base = self.path if cache_root is None else day_dir(cache_root, self.date)
        return base / OBJECTIVES / key

    def objective_arrays(
        self,
        objective: Objective | None = None,
        *,
        persist: bool = False,
        cache_root=None,
    ) -> dict[str, np.ndarray]:
        """``raw``, ``zscore``, ``uniform``, ``rank`` (A, N, T, H) and ``count`` (A, T, H).

        The stored arrays when ``objective`` is the record's own. Otherwise
        from the objective's cache directory when it exists, else computed
        from the stored features -- every name, every anchor -- and kept in
        memory while recently used; ``persist`` also writes them under the
        objective's key (in ``cache_root`` when the store itself is read-only).
        """
        resolved = (objective or self.default_objective).resolve(self.schema)
        if resolved.key == self.default_objective.key:
            return self._stored_targets(self.path)
        directory = self.objective_dir(resolved, cache_root)
        if (directory / "objective.json").is_file():
            return self._stored_targets(directory)
        key = (self.path, resolved.key)
        out = self._objectives.get(key)
        if out is None:
            raw = self._objective_raw(resolved)
            out = {"raw": raw, **resolved.transform(raw)}
            self._objectives.put(key, out)
        if persist:
            write_objective(directory, resolved, out)
        return out

    def _stored_targets(self, directory: Path) -> dict[str, np.ndarray]:
        out = {
            name: self._array(directory / f"targets_{name}.npy")
            for name in ("raw", *TRANSFORMS)
        }
        out["count"] = self._array(directory / "count.npy", mmap=False)
        return out

    def cross_section(
        self, mask, objective: Objective | None = None
    ) -> dict[str, np.ndarray]:
        """The standardized labels over a restricted cross-section (not cached).

        ``mask`` is ``(N,)`` or ``(A, N)``: True for a name in the cross-section,
        such as a screened universe. Ranks are then among those names only.
        """
        resolved = (objective or self.default_objective).resolve(self.schema)
        raw = np.asarray(self.objective_arrays(resolved)["raw"], dtype=np.float32)
        return resolved.transform(raw, mask)

    def _objective_raw(self, objective: Objective) -> np.ndarray:
        out = np.full(
            (
                len(self.anchors),
                self.n_tickers,
                len(objective.types),
                len(objective.horizons),
            ),
            np.nan,
            dtype=np.float32,
        )
        for i, session in enumerate(self._sessions()):
            if len(session) < MIN_ROWS:
                continue
            rel = self.anchors_row - int(self.first_row[i])
            keep = (rel >= 0) & (rel < len(session))
            if keep.any():
                out[keep, i] = objective.raw(
                    session.astype(np.float64),
                    rel[keep],
                    schema=self.schema,
                    timeline=self.timeline,
                )
        return out

    def check_chronology(self) -> None:
        """Raise unless this day agrees with its own timeline (:func:`check_chronology`)."""
        check_chronology(self)

    def market_at(self, anchor_tod: int, roles=None) -> np.ndarray:
        """``(len(roles), N)`` float64: each role's value at an anchor's row.

        ``roles`` defaults to every role the schema maps. NaN for a ticker
        whose grid has not begun, and for an anchor outside the session. An
        anchor of the stored grid reads no features.
        """
        roles = tuple(self.schema.role_map) if roles is None else tuple(roles)
        columns = [self.schema.role_index(role) for role in roles]
        out = np.full((len(roles), self.n_tickers), np.nan)
        if not columns or not self.n_tickers:
            return out
        a, stored = self._anchor_index.get(int(anchor_tod)), self.anchors_market
        if a is not None and stored is not None:
            out[:] = stored[a][:, columns].T
            return out
        row = self.anchor_row(anchor_tod)
        if (
            int(anchor_tod) - self.open_tod
        ) % self.bar_seconds or not 0 <= row < self.rows:
            return out
        live = np.flatnonzero(self.first_row <= row)
        if len(live):
            out[:, live] = self.window(live, row, 1, channels=columns)[:, :, 0].T
        return out

    def record(self, i: int) -> dict:
        """The ticker-day as a dense record (ticker/date/grid_start/features).

        The one record format: the panel builder, the target-table builder
        and ``SessionPreprocessor`` all read this dict.
        """
        i = int(i)
        first = int(self.first_row[i])
        block, _ = self.read([i], first, self.rows - first)
        return self._record(i, block[0].numpy())

    def _record(self, i: int, features: np.ndarray) -> dict:
        opened = self.open_tod + int(self.first_row[i]) * self.bar_seconds
        return {
            "ticker": str(self.tickers[i]),
            "date": self.date,
            "grid_start": self.origin + opened,
            "features": features,
        }

    def closes_and_dollars(self) -> np.ndarray:
        """``(N, 2)`` float64: each name's last price of the day, and its dollar volume."""
        if self.day_summary is not None:
            return self.day_summary
        return np.concatenate(
            [
                _closes_and_dollars(self.window(idx, 0, self.rows), self.schema)
                for idx in self._batches()
            ]
        )

    def _batches(self) -> Iterator[np.ndarray]:
        for lo in range(0, self.n_tickers, _READ_BATCH):
            yield np.arange(lo, min(lo + _READ_BATCH, self.n_tickers))

    def _sessions(self) -> Iterator[np.ndarray]:
        """Each ticker's ``(rows - first_row, C)`` session, decoded in batches."""
        for idx in self._batches():
            block, _ = self.read(idx, 0, self.rows)
            for i, session in zip(idx.tolist(), block.numpy()):
                yield session[int(self.first_row[i]) :]

    def iter_records(self) -> Iterator[dict]:
        for i, session in enumerate(self._sessions()):
            yield self._record(i, session)


class DayRecord(DayReader):
    """Read-only reader for a legacy version-1 trading-day directory (``.npy`` / ``.npy.zst``).

    Pickles by path: a worker reopens the day rather than receiving the arrays
    read from it. New stores are written as :class:`~stable_finance.dataset.datasets.market1t.store.Market1TStore`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        objectives: RecentCache | None = None,
    ):
        super().__init__(objectives)
        self.path = Path(path)
        meta = json.loads((self.path / "meta.json").read_text())
        if meta.get("version") != 1:
            raise ValueError(
                f"{self.path}: daystore version {meta.get('version')} is not 1"
            )
        self.meta = meta
        self.date = meta["date"]
        self.tickers = np.asarray(meta["tickers"], dtype=object)
        self.rows = int(meta["rows"])
        self.open_tod = int(meta["open_tod"])
        self.columns: tuple[str, ...] = tuple(meta["columns"])
        self.schema = FeatureSchema.from_dict(meta.get("schema", meta["columns"]))
        if self.schema.columns != self.columns:
            raise ValueError(f"{self.path}: schema columns disagree with columns")
        # Records written before timelines were stored are Market-1T at 1 Hz,
        # whose origin is the standard 09:30 open.
        self.timeline = (
            Timeline.from_dict(meta["timeline"])
            if "timeline" in meta
            else as_timeline(None)
        )
        self.bar_seconds = self.timeline.bar_seconds
        self.origin = (
            int(meta["origin"]) if "origin" in meta else standard_open_est(self.date)
        )
        self.anchors = np.asarray(meta["anchors"], dtype=np.int64)
        self.types = tuple(meta["types"])
        self.horizons = np.asarray(meta["horizons"], dtype=np.int64)
        self.first_row = np.load(self.path / "first_row.npy", allow_pickle=False)
        self.chunk_len = int(meta.get("chunk_len") or DEFAULT_CHUNK_LEN)
        self._features: np.ndarray | None = None

    def __getstate__(self) -> dict:
        return {"path": self.path}

    def __setstate__(self, state: dict) -> None:
        self.__init__(**state)

    @property
    def features(self) -> np.ndarray:
        """``(N, C, rows)`` float32 memmap of the whole day."""
        if self._features is None:
            raw = self.path / FEATURES
            if not raw.is_file():
                raise FileNotFoundError(
                    f"{raw} missing: the record holds only {FEATURES_ZST}; run "
                    "decompress_day (staging) before reading it"
                )
            features = np.load(raw, mmap_mode="r", allow_pickle=False)
            expected = (self.n_tickers, len(self.columns), self.rows)
            if features.shape != expected:
                raise ValueError(f"{raw}: shape {features.shape} != {expected}")
            self._features = features
        return self._features

    def close(self) -> None:
        super().close()
        self._features = None

    def _read(self, idx, starts, length, *, channels=None, out=None, **where):
        import torch

        # One indexing step: selecting the tickers first would copy their whole day.
        if channels is None:
            channels = np.arange(len(self.columns))
        channels = np.asarray(channels, dtype=np.int64)[None, :]
        if starts.ndim:
            rows = starts[:, None] + np.arange(length)
            block = self.features[
                idx[:, None, None], channels[:, None, :], rows[:, :, None]
            ]
        else:
            rows = slice(int(starts), int(starts) + length)
            block = self.features[idx[:, None], channels, rows].transpose(0, 2, 1)
        block = torch.from_numpy(np.ascontiguousarray(block))
        stats = ReadStats(block.nbytes, 1, block.nbytes)
        return (block if out is None else out.copy_(block)), stats


def write_objective(directory: Path, objective: Objective, arrays: dict) -> None:
    """Cache one day's labels for ``objective`` at ``directory``, unless already there."""
    if (directory / "objective.json").is_file():
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = (
        directory.parent
        / f".{directory.name}.stage.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    stage.mkdir(parents=True)
    try:
        _save_targets(stage, arrays)
        (stage / "objective.json").write_text(
            json.dumps(
                {**objective.to_dict(), "key": objective.key, "names": objective.names}
            )
        )
        try:
            atomic_publish_dir(stage, directory, overwrite=False)
        except FileExistsError:
            pass
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _save_targets(directory: Path, arrays: dict) -> None:
    for name in ("raw", *TRANSFORMS):
        np.save(
            directory / f"targets_{name}.npy",
            np.asarray(arrays[name], dtype=np.float32),
        )
    np.save(directory / "count.npy", np.asarray(arrays["count"], dtype=np.int32))


def _span_readers(root: str | Path, date_start: str, date_end: str) -> list[DayReader]:
    """Open every day in ``[date_start, date_end]`` from a store or v1 daystore."""
    from stable_finance.dataset.datasets.market1t.store import (
        Market1TStore,
        is_store,
        open_month,
    )

    start, end = str(date_start)[:10], str(date_end)[:10]
    path = Path(root)
    if not is_hub(root) and is_store(path):
        days = [d for d in Market1TStore.open(path).days() if start <= d.date <= end]
        if not days:
            raise ValueError(f"No days under {path} in [{date_start}, {date_end}]")
        return days
    resolved = resolve_root(root, start, end)
    out: list[DayReader] = []
    month, last = Month.parse(start[:7]), Month.parse(end[:7])
    while month <= last:
        mdir = month_dir(resolved, month)
        if is_store(mdir):
            out.extend(d for d in open_month(mdir) if start <= d.date <= end)
        elif mdir.is_dir():
            out.extend(
                DayRecord(p)
                for p in discover_days(resolved, f"{month}-01", f"{month}-31")
                if start <= p.name <= end
            )
        month = month.offset(1)
    if not out:
        raise ValueError(
            f"No daystore days under {resolved} in [{date_start}, {date_end}]"
        )
    return out


def materialize_objective(
    root: str | Path,
    date_start: str,
    date_end: str,
    objective: Objective,
    *,
    cache_root=None,
    log=print,
) -> int:
    """Compute and cache ``objective``'s labels for every day of a span.

    The cache sits in each day directory (or under ``cache_root``) keyed by the
    objective, so a loader asking for it later reads arrays instead of
    recomputing. Days already cached are skipped. Returns the days written.
    """
    written = 0
    for record in _span_readers(root, date_start, date_end):
        resolved = objective.resolve(record.schema)
        if resolved.key == record.default_objective.key:
            continue
        if (record.objective_dir(resolved, cache_root) / "objective.json").is_file():
            continue
        record.objective_arrays(resolved, persist=True, cache_root=cache_root)
        written += 1
        log(
            f"{record.date}: cached objective {resolved.key} ({', '.join(resolved.names[:3])}...)"
        )
    return written


def iter_span_records(root: str | Path, date_start: str, date_end: str):
    """Dense records for every ticker-day of a span, by date."""
    for record in _span_readers(root, date_start, date_end):
        yield from record.iter_records()


# ── building a day ───────────────────────────────────────────────────────────


@dataclass
class DayArrays:
    date: str
    tickers: list[str]
    rows: int
    open_tod: int
    first_row: np.ndarray  # (N,) int32
    features: np.ndarray  # (N, C, rows) float32
    targets: dict[str, np.ndarray]  # raw + transforms, (A, N, T, H) float32
    count: np.ndarray  # (A, T, H) int32
    anchors: np.ndarray  # (A,) int64, seconds past the origin
    types: tuple[str, ...]
    horizons: tuple[int, ...]
    schema: FeatureSchema | None = None  # default_schema(): Market-1T
    origin: int | None = None  # stamp of the row the decision at 0 reads
    timeline: Timeline | None = None  # the clock the rows are stamped on
    objective: Objective | None = None  # the definition of the stored labels
    sidecars: DaySidecars | None = None  # the arrays at the anchors, else computed

    def __post_init__(self) -> None:
        self.schema = default_schema(self.schema)
        self.timeline = as_timeline(self.timeline)
        if self.origin is None:
            self.origin = standard_open_est(self.date)
        if self.objective is None:
            self.objective = Objective(
                types=self.types, horizons=self.horizons
            ).resolve(self.schema)
        if self.sidecars is None:
            self.sidecars = compute_day_sidecars(
                self.features,
                self.first_row,
                self.anchors,
                open_tod=self.open_tod,
                bar_seconds=self.bar_seconds,
                schema=self.schema,
            )

    def validate(self) -> None:
        """Raise ``ValueError`` unless the arrays describe one cross-section."""
        n = len(self.tickers)
        if len(set(self.tickers)) != n:
            raise ValueError(f"{self.date}: duplicate tickers")
        grid = (len(self.anchors), n, len(self.types), len(self.horizons))
        shapes = {
            "features": (self.features, (n, len(self.schema.columns), self.rows)),
            "first_row": (self.first_row, (n,)),
            "count": (self.count, (grid[0], *grid[2:])),
            **{name: (self.targets.get(name), grid) for name in ("raw", *TRANSFORMS)},
        }
        for name, (array, shape) in shapes.items():
            if np.shape(array) != shape:
                raise ValueError(
                    f"{self.date}: {name} has shape {np.shape(array)}, not {shape}"
                )

    @property
    def bar_seconds(self) -> int:
        return self.timeline.bar_seconds


def day_targets(
    features: np.ndarray,
    first_row: np.ndarray,
    anchors_row: np.ndarray,
    horizons,
    types,
    *,
    schema: FeatureSchema | None = None,
    spec: AnchorSpec = DEFAULT_ANCHOR_SPEC,
    price: str | None = None,
) -> np.ndarray:
    """``(A, N, T, H)`` raw targets from row-major ``(N, rows, C)`` features.

    Per-ticker rather than one vectorized pass so that it is literally
    ``anchor_targets`` -- the function the eval panel and the anchor tables
    use -- applied to the record ``densify`` would have handed either of them.
    A ticker shorter than MIN_ROWS is left NaN, as ``build_targets`` skips it.
    """
    N, rows, _ = features.shape
    hs = [int(h) for h in horizons]
    types = tuple(types)
    out = np.full((len(anchors_row), N, len(types), len(hs)), np.nan, dtype=np.float32)
    for i in range(N):
        first = int(first_row[i])
        if rows - first < MIN_ROWS:
            continue
        trimmed = features[i, first:]
        rel = anchors_row - first
        keep = (rel >= 0) & (rel < len(trimmed))
        if not keep.any():
            continue
        out[keep, i] = anchor_targets(
            trimmed, hs, rel[keep], types=types, spec=spec, schema=schema, price=price
        )
    return out


def default_types(schema: FeatureSchema, price: str | None = None) -> tuple[str, ...]:
    """The anchor target families ``schema`` can form, in the standard order."""
    supported = set(supported_targets(schema, price))
    return tuple(t for t in ANCHOR_TARGET_TYPES if t in supported)


def build_day(
    records: list[dict],
    date: str,
    schedule=None,
    *,
    horizons=DEFAULT_TARGET_HORIZONS,
    types=None,
    schema: FeatureSchema | None = None,
    objective: Objective | None = None,
) -> DayArrays:
    """Assemble one day's arrays from its dense records.

    ``schedule`` is the day's timeline, or a Market-1T holiday schedule (None
    is Market-1T without one). The stored labels are ``objective``'s, which
    becomes the record's ``default_objective``; without one, ``types``
    (default: every family the schema supports) and ``horizons`` define it.
    """
    schema = default_schema(schema)
    if not records:
        raise ValueError(f"{date}: no records")
    timeline = as_timeline(schedule)
    if objective is None:
        objective = Objective(
            types=None if types is None else tuple(types), horizons=tuple(horizons)
        )
    objective = objective.resolve(schema)
    spec = objective.spec(timeline)
    bar = timeline.bar_seconds
    ts_open, ts_close = timeline.bounds(date)
    rows = (ts_close - ts_open) // bar
    origin = timeline.origin(date)
    open_tod = ts_open - origin
    if open_tod % bar:
        raise ValueError(
            f"{date}: session opens {open_tod}s past the origin, not on a bar"
        )
    C = len(schema.columns)
    records = sorted(records, key=lambda r: str(r["ticker"]))
    tickers = [str(r["ticker"]) for r in records]
    if len(set(tickers)) != len(tickers):
        dup = sorted({t for t in tickers if tickers.count(t) > 1})
        raise ValueError(f"{date}: duplicate tickers {dup[:5]}")
    N = len(tickers)
    features = np.full((N, rows, C), np.nan, dtype=np.float32)
    first_row = np.zeros(N, dtype=np.int32)
    for i, r in enumerate(records):
        if str(r["date"]) != date:
            raise ValueError(f"record {r['ticker']} is dated {r['date']}, not {date}")
        f = np.asarray(r["features"], dtype=np.float32)
        if f.ndim == 1:
            f = f.reshape(-1, C)
        offset = int(np.asarray(r["grid_start"]).reshape(-1)[0]) - ts_open
        first = offset // bar
        if offset % bar or first < 0 or first + len(f) != rows:
            raise ValueError(
                f"{date} {r['ticker']}: grid_start offset {first} with {len(f)} "
                f"rows does not end at the {rows}-row session close"
            )
        features[i, first:] = f
        first_row[i] = first
    anchors_tod = timeline.decisions()
    anchors_row = (anchors_tod - open_tod) // bar
    raw = day_targets(
        features,
        first_row,
        anchors_row,
        objective.horizons,
        objective.types,
        schema=schema,
        spec=spec,
        price=objective.price,
    )
    tr = cross_section_transforms(raw)
    count = tr.pop("count")
    features = np.ascontiguousarray(features.transpose(0, 2, 1))  # channel-major
    return DayArrays(
        date=date,
        tickers=tickers,
        rows=rows,
        open_tod=int(open_tod),
        first_row=first_row,
        features=features,
        targets={"raw": raw, **tr},
        count=count,
        anchors=anchors_tod,
        types=objective.types,
        horizons=objective.horizons,
        schema=schema,
        origin=int(origin),
        timeline=timeline,
        objective=objective,
    )


def decompress_day(day: str | Path, *, remove_zst: bool = True) -> Path:
    """Unpack a version 1 record's ``features.npy`` from its zstd copy (idempotent, atomic)."""
    import zstandard

    day = Path(day)
    raw, zst = day / FEATURES, day / FEATURES_ZST
    meta = json.loads((day / "meta.json").read_text())
    if raw.is_file() and raw.stat().st_size == int(meta["features_bytes"]):
        if remove_zst:
            zst.unlink(missing_ok=True)
        return raw
    if not zst.is_file():
        raise FileNotFoundError(f"{day}: neither {FEATURES} nor {FEATURES_ZST}")
    partial = day / f"{FEATURES}.{os.getpid()}.part"
    try:
        with open(zst, "rb") as fin, open(partial, "wb") as fout:
            zstandard.ZstdDecompressor().copy_stream(fin, fout)
        if partial.stat().st_size != int(meta["features_bytes"]):
            raise ValueError(f"{day}: decompressed {FEATURES} has the wrong size")
        os.replace(partial, raw)
    finally:
        partial.unlink(missing_ok=True)
    if remove_zst:
        zst.unlink(missing_ok=True)
    return raw


def pack_writer(
    root: Path,
    schema: FeatureSchema,
    *,
    compression: str | None = DEFAULT_COMPRESSION,
    level: int | None = None,
    chunk_len: int = DEFAULT_CHUNK_LEN,
) -> SeriesPackWriter:
    """A writer of ``(rows, C)`` float32 sessions at ``root/pack``."""
    return SeriesPackWriter(
        root / PACK_DIR,
        dtype=np.float32,
        trailing=(len(schema.columns),),
        compression=compression,
        level=level,
        chunk_len=int(chunk_len),
    )


def add_day(writer: SeriesPackWriter, arrays: DayArrays) -> None:
    """Append one day's sessions as a shard, one transposed copy at a time."""
    writer.add_shard(
        (np.ascontiguousarray(f.T, dtype=np.float32) for f in arrays.features),
        name=f"{arrays.date}.bin",
    )


def save_day_arrays(directory: Path, arrays: DayArrays) -> None:
    """Write a day's targets and its arrays at the anchors."""
    sidecars = arrays.sidecars
    np.save(directory / ANCHORS_MARKET, sidecars.anchors_market.astype(np.float32))
    if sidecars.anchors_exec is not None:
        np.save(directory / ANCHORS_EXEC, sidecars.anchors_exec.astype(np.float64))
    np.save(directory / DAY_SUMMARY, sidecars.day_summary.astype(np.float64))
    np.save(directory / PRIOR_VWAP, sidecars.prior_vwap.astype(np.float32))
    _save_targets(directory, {**arrays.targets, "count": arrays.count})


def grid_metadata(arrays: DayArrays) -> dict:
    """What every day of one store shares: its columns, clock, anchors and labels."""
    return {
        "columns": list(arrays.schema.columns),
        "schema": arrays.schema.to_dict(),
        "timeline": arrays.timeline.to_dict(),
        "objective": {**arrays.objective.to_dict(), "key": arrays.objective.key},
        "dtype": "float32",
        "anchors": [int(a) for a in arrays.anchors],
        "types": list(arrays.types),
        "horizons": [int(h) for h in arrays.horizons],
        "target_transforms": ["raw", *TRANSFORMS],
        "exec_delay_seconds": int(arrays.sidecars.exec_delay_seconds),
        "exec_depth_seconds": int(arrays.sidecars.exec_depth_seconds),
    }


# ── chronology and verification ──────────────────────────────────────────────


class ChronologyError(ValueError):
    """A stored day is not consistent with its own timeline."""


def check_chronology(
    day, *, n_names: int = 16, rng: np.random.Generator | None = None
) -> None:
    """Raise :class:`ChronologyError` unless ``day`` agrees with its timeline.

    ``day`` is a :class:`DayReader` or :class:`DayArrays`. Beyond the clock
    checks (:meth:`~stable_finance.dataset.datasets.market1t.spec.Timeline.check_day`),
    each sampled name must have no data before its first row: a value there
    would be information from before the name was observed, placed where a
    view could read it.
    """
    problems = day.timeline.check_day(
        day.date,
        rows=day.rows,
        open_tod=day.open_tod,
        origin=day.origin,
        decisions=day.anchors,
    )
    first_row = np.asarray(day.first_row)
    if ((first_row < 0) | (first_row > day.rows)).any():
        problems.append("a first row lies outside the session")
    rng = rng or np.random.default_rng(0)
    n = len(first_row)
    for i in rng.choice(n, size=min(n_names, n), replace=False) if n else []:
        first = int(np.clip(first_row[i], 0, day.rows))
        early = (
            day.window([i], 0, first)
            if isinstance(day, DayReader)
            else day.features[int(i), :, :first]
        )
        if np.isfinite(early).any():
            problems.append(f"{day.tickers[int(i)]} has data before its first row")
    if problems:
        raise ChronologyError(f"{day.date}: " + "; ".join(problems))


def verify_day(
    arrays: DayArrays,
    records: list[dict],
    *,
    n_check: int = 8,
    rng: np.random.Generator | None = None,
) -> None:
    """The record round-trips -- features identical, targets the objective's --
    and agrees with its timeline."""
    check_chronology(arrays)
    rng = rng or np.random.default_rng(0)
    index = {str(r["ticker"]): r for r in records}
    picks = rng.choice(
        len(arrays.tickers), size=min(n_check, len(arrays.tickers)), replace=False
    )
    ts_open = arrays.origin + arrays.open_tod
    bar = arrays.bar_seconds
    for i in picks:
        i = int(i)
        r = index[arrays.tickers[i]]
        first = int(arrays.first_row[i])
        if int(r["grid_start"]) - ts_open != first * bar:
            raise AssertionError(f"{arrays.date} {arrays.tickers[i]}: first_row")
        back = np.ascontiguousarray(arrays.features[i, :, first:].T)
        np.testing.assert_array_equal(back, np.asarray(r["features"], dtype=np.float32))
        if arrays.rows - first < MIN_ROWS:
            if np.isfinite(arrays.targets["raw"][:, i]).any():
                raise AssertionError(f"{arrays.date} {arrays.tickers[i]}: short day")
            continue
        rel = (arrays.anchors - arrays.open_tod) // bar - first
        keep = (rel >= 0) & (rel < len(back))
        expect = arrays.objective.raw(
            back, rel[keep], schema=arrays.schema, timeline=arrays.timeline
        )
        got = arrays.targets["raw"][keep, i]
        np.testing.assert_allclose(
            got, expect.astype(np.float32), rtol=1e-6, atol=0, equal_nan=True
        )
        if np.isfinite(arrays.targets["raw"][~keep, i]).any():
            raise AssertionError(
                f"{arrays.date} {arrays.tickers[i]}: target off its session"
            )


# ── evaluation inputs ────────────────────────────────────────────────────────


def decision_labels(dates: ArrayLike, anchors: ArrayLike) -> NDArray[np.str_]:
    """One label per (date, anchor), the decision identity of a row.

    A decision is a wall-clock instant shared across the cross-section, so
    every stock observed at the same date and anchor belongs to the same
    decision. Sorting these labels sorts chronologically because the date is
    ISO and the anchor is zero-padded.
    """
    anchor = np.char.zfill(np.char.mod("%d", np.asarray(anchors).astype(np.int64)), 4)
    return np.char.add(np.asarray(dates).astype("U10"), np.char.add("|", anchor))


def _open_days(days) -> list[DayReader]:
    """Readers of ``days``; those opened here share one day's computed labels."""
    objectives = RecentCache(1)
    out = [
        d if isinstance(d, DayReader) else DayRecord(d, objectives=objectives)
        for d in days
    ]
    if not out:
        raise ValueError("no days")
    return out


def _execution_quotes(
    record: DayReader,
    grid: np.ndarray,
    delay_seconds: int,
    depth_seconds: int,
    window_seconds: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """What an order meets after each anchor of ``grid``.

    ``(A, N, 4)`` arrival quotes and sizes (:func:`_arrival_quotes`), and
    ``(A, N, 2)`` the lowest ask and highest bid of the ``window_seconds``
    after the anchor.
    """
    bar, n = record.bar_seconds, record.n_tickers
    arrivals = np.full((len(grid), n, 4), np.nan)
    best = np.full((len(grid), n, 2), np.nan)
    stored = record.anchors_exec
    at = [record._anchor_index.get(a) for a in grid.tolist()]
    use_stored = (
        stored is not None
        and None not in at
        and record.meta["exec_delay_seconds"] == delay_seconds
        and record.meta["exec_depth_seconds"] == depth_seconds
    )
    if use_stored:
        arrivals[:] = stored[at]
    if (use_stored and window_seconds is None) or not len(grid):
        return arrivals, best

    # One span an anchor holds every row it needs, so that a compressed chunk
    # is decoded once however many anchors fall in it.
    depth_rows = max(1, -(-depth_seconds // bar))
    row = (grid - record.open_tod) // bar
    arrival = -(-(grid + delay_seconds - record.open_tod) // bar)
    first, stop = arrival + 1 - depth_rows, arrival + 1
    if window_seconds is not None:
        window_stop = row + 1 + -(-window_seconds // bar)
        first, stop = np.minimum(first, row + 1), np.maximum(stop, window_stop)
    first = np.clip(first, 0, record.rows)
    length = int((np.clip(stop, first, record.rows) - first).max())
    first = np.minimum(first, record.rows - length)
    if not length:
        return arrivals, best
    columns = _quote_columns(record.schema)
    for idx in record._batches():
        block = record.window(
            np.repeat(idx, len(grid)),
            np.tile(first, len(idx)),
            length,
            channels=columns,
        ).reshape(len(idx), len(grid), len(columns), length)
        for a in range(len(grid)):
            quotes, lo = block[:, a], int(first[a])
            if not use_stored and 0 <= arrival[a] < record.rows:
                arrivals[a, idx] = _arrival_quotes(
                    quotes,
                    record.first_row[idx] - lo,
                    int(arrival[a]) - lo,
                    depth_rows,
                )
            if window_seconds is not None:
                after = slice(max(int(row[a]) + 1 - lo, 0), max(window_stop[a] - lo, 0))
                best[a, idx, 0] = _reduce_finite(quotes[:, 1, after], "min")
                best[a, idx, 1] = _reduce_finite(quotes[:, 0, after], "max")
    return arrivals, best


def market_from_days(
    days,
    *,
    anchors: ArrayLike | None = None,
    roles: tuple[str, ...] | None = None,
    lookback: int = 0,
    delay_seconds: int = DEFAULT_DELAY_SECONDS,
    depth_seconds: int = DEFAULT_DEPTH_SECONDS,
    window_seconds: int | None = None,
    industry_map: str | Path | IndustryLookup | None = None,
) -> MarketData:
    """The market a day store recorded, as :class:`MarketData`, by role.

    ``days`` are day-record paths or :class:`DayReader` objects (a day record,
    or a day of a :class:`~stable_finance.dataset.datasets.market1t.store.Market1TStore`),
    in date order; each is closed once read. Each decision is a (date, anchor) with ``anchors``
    in seconds past the origin (default: each day's own anchor grid) and is
    labelled by :func:`decision_labels`; assets are every ticker seen, sorted.
    A column is included for every role the store's schema maps (or just
    ``roles``), so a dataset's columns flow downstream unchanged and a stage
    that needs one it lacks is refused: a univariate store yields ``mid``
    only, which supports frictionless portfolios and nothing priced at the
    touch.

    Values are the decision row's bar. A name before its first quote, or an
    anchor off the session, is NaN.

    The store's rows after the decision supply what the execution models
    need, so every model runs on the store as it is:

    * ``exec_bid_price`` and ``exec_ask_price``: the touch ``delay_seconds``
      after the decision, the quotes an order sent at the decision meets
      (the first row at or after arrival).
    * a book of one level, when the schema maps ``bid_size`` and
      ``ask_size``: that touch, with each side's quoted size averaged over
      the ``depth_seconds`` before arrival, a few seconds of the top of the
      book standing in for the depth the store never saw.
    * ``window_best_buy`` and ``window_best_sell``, with ``window_seconds``:
      the lowest ask and highest bid in the window after the decision, which
      a limit order is filled against.
    * ``adv``, ``idio_vol`` and ``market_vol``, with ``lookback``: from the
      daily dollar volume and closes of the ``lookback`` records before each
      decision's record. The first ``lookback`` records serve only as that
      history and yield no decisions. The volatilities need twenty daily
      returns in the window (see
      :func:`~stable_finance.dataset.characteristics.trailing_from_days`).
    * ``time_trend``, always: the paper's months since June 1926.
    * ``industry``, with ``industry_map``: an :class:`IndustryLookup`, its
      directory, or the parquet written by
      :func:`~stable_finance.dataset.datasets.market1t.ingest.build_industry_map`
      (``month``, ``ticker``, ``ff49``). Each decision reads its name's
      Fama-French 49 code for the decision's month, as a float, and NaN for
      a name the map does not label that month (see :func:`industry_codes`).
      This is what the industry neutralizations need. The map dates a code
      by the fiscal year end it was reported for, not by its filing, so a
      (rare) change of industry can show a few months early.

    Market cap is not in the store, so ``impact_stock`` needs a
    ``market_cap`` column added by the caller.
    """

    records = _open_days(days)
    if lookback < 0 or lookback >= len(records):
        raise ValueError(
            f"lookback must leave at least one record to decide on; "
            f"got {lookback} of {len(records)}"
        )
    if delay_seconds < 0 or depth_seconds < 1:
        raise ValueError(
            "delay_seconds must be non-negative and depth_seconds positive"
        )
    if window_seconds is not None and window_seconds < 1:
        raise ValueError("window_seconds must be positive")
    schema = records[0].schema
    for record in records:
        if record.schema != schema:
            raise ValueError(f"{record.date}: schema differs from {records[0].date}")
    wanted = tuple(schema.role_map) if roles is None else tuple(roles)
    schema.require(*wanted, purpose="market_from_days")
    if industry_map is not None and "industry" in wanted:
        raise ValueError(
            "the store already has an industry column; "
            "pass industry_map only for a store without one"
        )
    quoted = schema.has("bid_price", "ask_price")
    sized = quoted and schema.has("bid_size", "ask_size")
    assets = np.asarray(sorted({str(t) for r in records for t in r.tickers}))
    asset_of = {ticker: i for i, ticker in enumerate(assets.tolist())}

    if lookback:
        closes = np.full((len(records), len(assets)), np.nan)
        dollars = np.full((len(records), len(assets)), np.nan)
        for i, record in enumerate(records):
            columns = [asset_of[str(t)] for t in record.tickers]
            closes[i, columns], dollars[i, columns] = record.closes_and_dollars().T
            record.close()
        adv, idio, mvol = trailing_from_days(closes, dollars, lookback)

    labels, blocks = [], []
    extra = {
        name: []
        for name in (
            "exec_bid_price",
            "exec_ask_price",
            "book_bid_size",
            "book_ask_size",
            "window_best_buy",
            "window_best_sell",
            "adv",
            "idio_vol",
            "market_vol",
            "time_trend",
        )
    }
    for i, record in enumerate(records[lookback:], start=lookback):
        grid = (
            record.anchors if anchors is None else np.asarray(anchors, dtype=np.int64)
        )
        columns = [asset_of[str(t)] for t in record.tickers]
        trend = float(months_since_1926(np.datetime64(record.date, "s"))[()])
        if quoted:
            arrivals, best = _execution_quotes(
                record, grid, delay_seconds, depth_seconds, window_seconds
            )
        for a, anchor in enumerate(grid.tolist()):
            block = np.full((len(wanted), len(assets)), np.nan)
            block[:, columns] = record.market_at(anchor, wanted)
            blocks.append(block)
            labels.append((record.date, anchor))
            for values in extra.values():
                values.append(np.full(len(assets), np.nan))
            if quoted:
                for k, name in enumerate(
                    (
                        "exec_bid_price",
                        "exec_ask_price",
                        "book_bid_size",
                        "book_ask_size",
                    )
                ):
                    extra[name][-1][columns] = arrivals[a, :, k]
                extra["window_best_buy"][-1][columns] = best[a, :, 0]
                extra["window_best_sell"][-1][columns] = best[a, :, 1]
            if lookback:
                extra["adv"][-1][:] = adv[i]
                extra["idio_vol"][-1][:] = idio[i]
                extra["market_vol"][-1][:] = mvol[i]
            extra["time_trend"][-1][:] = trend
        record.close()
    stacked = np.stack(blocks, axis=1)  # (roles, decisions, assets)
    decisions = decision_labels([d for d, _ in labels], [a for _, a in labels])
    columns = {role: stacked[k] for k, role in enumerate(wanted)}
    columns["time_trend"] = np.stack(extra["time_trend"])
    if quoted:
        columns["exec_bid_price"] = np.stack(extra["exec_bid_price"])
        columns["exec_ask_price"] = np.stack(extra["exec_ask_price"])
    if sized:
        columns["book_bid_price"] = columns["exec_bid_price"][..., None]
        columns["book_ask_price"] = columns["exec_ask_price"][..., None]
        columns["book_bid_size"] = np.stack(extra["book_bid_size"])[..., None]
        columns["book_ask_size"] = np.stack(extra["book_ask_size"])[..., None]
    if window_seconds is not None and quoted:
        columns["window_best_buy"] = np.stack(extra["window_best_buy"])
        columns["window_best_sell"] = np.stack(extra["window_best_sell"])
    if lookback:
        for name in ("adv", "idio_vol", "market_vol"):
            columns[name] = np.stack(extra[name])
    if industry_map is not None:
        columns["industry"] = industry_codes(
            industry_map, [d for d, _ in labels], assets
        )
    return MarketData(columns, decisions, assets)


def forward_returns_from_days(
    days,
    objective=None,
    *,
    target_type: str = "return",
    transform: str = "raw",
    anchors: ArrayLike | None = None,
    persist: bool = False,
    cache_root=None,
) -> ForwardReturns:
    """One target family of a day store as :class:`ForwardReturns`.

    The grid is :func:`market_from_days`'s -- decisions are (date, anchor)
    labels, assets every ticker sorted -- so the two align without a join.
    The horizon axis is the objective's horizons. ``objective`` defaults to
    each record's stored one; any other (a different horizon set, execution
    window or price) is computed from the stored features, and cached under
    its key when ``persist``. That is the execution-window sweep::

        for window in (60, 300, 900):
            realized = forward_returns_from_days(days, Objective(window_seconds=window))

    ``transform`` picks raw or a cross-sectional form. Horizons that measure
    to the close have no fixed length and are not accepted here.
    """

    records = _open_days(days)
    resolved = [(objective or r.default_objective).resolve(r.schema) for r in records]
    keys = {o.key for o in resolved}
    if len(keys) != 1:
        raise ValueError(
            "the days resolve to different objectives; pass one explicitly"
        )
    objective = resolved[0]
    if target_type not in objective.types:
        raise ValueError(
            f"{target_type!r} is not among the objective's types {objective.types}"
        )
    if any(h <= 0 for h in objective.horizons):
        raise ValueError("ForwardReturns horizons must be fixed positive durations")
    ti = objective.types.index(target_type)
    assets = np.asarray(sorted({str(t) for r in records for t in r.tickers}))
    asset_of = {ticker: i for i, ticker in enumerate(assets.tolist())}
    labels, blocks = [], []
    for record in records:
        arrays = record.objective_arrays(
            objective, persist=persist, cache_root=cache_root
        )
        values = np.asarray(arrays[transform], dtype=np.float64)  # (A, N, T, H)
        anchor_index = {int(a): i for i, a in enumerate(record.anchors)}
        grid = (
            record.anchors if anchors is None else np.asarray(anchors, dtype=np.int64)
        )
        columns = [asset_of[str(t)] for t in record.tickers]
        for anchor in grid:
            block = np.full((len(assets), len(objective.horizons)), np.nan)
            row = anchor_index.get(int(anchor))
            if row is not None:
                block[columns] = values[row, :, ti, :]
            blocks.append(block)
            labels.append((record.date, int(anchor)))
        record.close()
    decisions = decision_labels([d for d, _ in labels], [a for _, a in labels])
    return ForwardReturns(
        np.stack(blocks), decisions, assets, np.asarray(objective.horizons)
    )
