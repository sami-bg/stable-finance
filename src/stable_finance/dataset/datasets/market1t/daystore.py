"""The day-major store: whole cross-sections by day, backed by ``stable-datasets`` ``SeriesPack``.

Each trading day is stored under ``{root}/{YYYY}/{MM}/{YYYY-MM-DD}/``:

    meta.json          date, tickers (sorted), rows, open_tod, columns,
                       anchors, types, horizons, dtype, version, schema,
                       origin, timeline, objective, compression, chunk_len,
                       exec_delay_seconds, exec_depth_seconds
    pack/              ``stable_datasets.storage.SeriesPack`` storing the
                       ``(rows, C)`` float32 1 Hz series for each ticker
                       in chunk-compressed (default zstd, chunk_len=4096)
                       blocks for sub-day random reads without whole-file
                       decompression
    first_row.npy      (N,) int32, the trimmed grid's offset per ticker
    anchors_market.npy (A, N, C) float32, decision-row features (NaN pre-open)
    anchors_exec.npy   (A, N, 4) float64, arrival touch and depth sizes at the
                       default (delay_seconds=5, depth_seconds=5) schedule
    day_summary.npy    (N, 2) float64, closing price and daily dollar volume
    prior_vwap.npy     (N, A) float32, last traded VWAP strictly before each
                       anchor row (eliminates backward 1 Hz scans)
    targets_raw.npy, targets_zscore.npy, targets_uniform.npy, targets_rank.npy
                       (A, N, T, H) float32 cross-sectional labels
    count.npy          (A, T, H) int32 finite names per cell
    objectives/<key>/  cached target arrays for alternate objectives

``{root}/{YYYY}/{MM}/index.json`` lists the month's days with their sizes so a
span can be discovered and budgeted without opening a record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_datasets.storage import (
    LookupTable,
    ReadStats,
    SeriesPack,
    SeriesPackWriter,
    Vocab,
)

if TYPE_CHECKING:
    import torch

from stable_finance.dataset.anchors import (
    DEFAULT_ANCHOR_SPEC,
    DEFAULT_TARGET_HORIZONS,
    AnchorSpec,
)
from stable_finance.dataset.characteristics import months_since_1926, trailing_from_days
from stable_finance.dataset.datasets.market1t.spec import (
    MarketSchedule,
    Month,
    Timeline,
    as_timeline,
    resolve_root,
    standard_open_est,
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

# ── constants ────────────────────────────────────────────────────────────────

FORMAT_VERSION = 2
PACK_DIR = "pack"
FEATURES = "features.npy"
OBJECTIVES = "objectives"
ANCHORS_MARKET = "anchors_market.npy"
ANCHORS_EXEC = "anchors_exec.npy"
DAY_SUMMARY = "day_summary.npy"
PRIOR_VWAP = "prior_vwap.npy"
TRANSFORMS = ("zscore", "uniform", "rank")
DEFAULT_COMPRESSION = "zstd"
DEFAULT_CHUNK_LEN = 4096
DEFAULT_EXEC_DELAY_SECONDS = 5
DEFAULT_EXEC_DEPTH_SECONDS = 5

# A ticker-day with fewer rows than this is excluded from every cross-section,
# as build_targets excludes it (``len(res[1]) < 10``); its features are kept.
MIN_ROWS = 10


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
    """
    start, end = str(date_start)[:10], str(date_end)[:10]
    root = resolve_root(root, start, end)
    out: list[Path] = []
    current, last = Month.parse(start[:7]), Month.parse(end[:7])
    while current <= last:
        mdir = month_dir(root, current)
        index = mdir / "index.json"
        if index.is_file():
            days = [d["date"] for d in json.loads(index.read_text())["days"]]
        elif mdir.is_dir():
            days = sorted(
                p.name for p in mdir.iterdir()
                if p.is_dir() and (p / "meta.json").is_file()
            )
        else:
            days = []
        out.extend(mdir / d for d in days if start <= d <= end)
        current = current.offset(1)
    if not out:
        raise ValueError(
            f"No daystore days under {root} in [{date_start}, {date_end}]; "
            f"expected {root}/YYYY/MM/YYYY-MM-DD/ records"
        )
    return out


# ── compact per-day sidecar computation ──────────────────────────────────────


@dataclass(frozen=True)
class DaySidecars:
    """Compact (~2 MB/day) per-day sidecar arrays derived at write time."""

    anchors_market: np.ndarray        # (A, N, C) float32
    anchors_exec: np.ndarray | None   # (A, N, 4) float64 when quoted, else None
    day_summary: np.ndarray           # (N, 2) float64: [close, daily_dollar_vol]
    prior_vwap: np.ndarray            # (N, A) float32
    exec_delay_seconds: int = DEFAULT_EXEC_DELAY_SECONDS
    exec_depth_seconds: int = DEFAULT_EXEC_DEPTH_SECONDS


def compute_day_sidecars(
    features: np.ndarray,
    first_row: np.ndarray,
    anchors_tod: np.ndarray,
    *,
    open_tod: int,
    bar_seconds: int,
    schema: FeatureSchema,
    exec_delay_seconds: int = DEFAULT_EXEC_DELAY_SECONDS,
    exec_depth_seconds: int = DEFAULT_EXEC_DEPTH_SECONDS,
) -> DaySidecars:
    """Compute compact anchor/summary/prior-VWAP sidecars from ``(N, C, rows)`` features."""
    n, c, rows = features.shape
    anchors_tod = np.asarray(anchors_tod, dtype=np.int64)
    first_row = np.asarray(first_row, dtype=np.int32)
    a_count = len(anchors_tod)

    anchors_market = np.full((a_count, n, c), np.nan, dtype=np.float32)
    quoted = schema.has("bid_price", "ask_price")
    sized = quoted and schema.has("bid_size", "ask_size")
    anchors_exec = np.full((a_count, n, 4), np.nan, dtype=np.float64) if quoted else None

    bid_col = schema.role_index("bid_price") if quoted else -1
    ask_col = schema.role_index("ask_price") if quoted else -1
    bsz_col = schema.role_index("bid_size") if sized else -1
    asz_col = schema.role_index("ask_size") if sized else -1
    depth_rows = max(1, -(-int(exec_depth_seconds) // bar_seconds))

    for a, anchor in enumerate(anchors_tod):
        anchor_int = int(anchor)
        if (anchor_int - open_tod) % bar_seconds == 0:
            row = (anchor_int - open_tod) // bar_seconds
            if 0 <= row < rows:
                live = first_row <= row
                if live.any():
                    anchors_market[a, live, :] = features[live, :, row]
        if quoted:
            arrival = -(-(anchor_int + int(exec_delay_seconds) - open_tod) // bar_seconds)
            if 0 <= arrival < rows:
                live = first_row <= arrival
                if live.any():
                    anchors_exec[a, live, 0] = features[live, bid_col, arrival].astype(np.float64)
                    anchors_exec[a, live, 1] = features[live, ask_col, arrival].astype(np.float64)
                if sized:
                    lo = max(arrival + 1 - depth_rows, 0)
                    hi = min(arrival + 1, rows)
                    if hi > lo:
                        for out_idx, col in ((2, bsz_col), (3, asz_col)):
                            blk = np.asarray(features[:, col, lo:hi], dtype=np.float64)
                            fin = np.isfinite(blk)
                            any_fin = fin.any(axis=1)
                            mean = np.where(fin, blk, 0.0).sum(axis=1) / np.maximum(fin.sum(axis=1), 1)
                            anchors_exec[a, :, out_idx] = np.where(any_fin, mean, np.nan)

    # Day summary: closing price and daily dollar volume in float64.
    if quoted:
        bid = np.asarray(features[:, bid_col, :], dtype=np.float64)
        ask = np.asarray(features[:, ask_col, :], dtype=np.float64)
        price = np.where(
            np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid),
            (bid + ask) / 2.0,
            np.nan,
        )
    else:
        role = next((r for r in ("mid", "close", "vwap") if schema.has(r)), None)
        price = (
            np.asarray(features[:, schema.role_index(role), :], dtype=np.float64)
            if role is not None
            else np.full((n, rows), np.nan, dtype=np.float64)
        )
    finite = np.isfinite(price)
    has_any = finite.any(axis=1)
    last_idx = np.where(has_any, rows - 1 - np.argmax(finite[:, ::-1], axis=1), 0)
    closes = np.where(has_any, price[np.arange(n), last_idx], np.nan)

    dollars = np.full(n, np.nan, dtype=np.float64)
    traded = next((r for r in ("vwap", "close", "mid") if schema.has(r)), None)
    if schema.has("volume") and traded is not None:
        volume = np.asarray(features[:, schema.role_index("volume"), :], dtype=np.float64)
        paid = np.asarray(features[:, schema.role_index(traded), :], dtype=np.float64)
        dollars = np.nan_to_num(volume * paid, nan=0.0).sum(axis=1)
    day_summary = np.column_stack([closes, dollars]).astype(np.float64)

    # Precomputed prior_vwap (N, A) float32: last traded VWAP strictly before each anchor row.
    prior_vwap = np.full((n, a_count), np.nan, dtype=np.float32)
    vwap_col = schema.optional_index("vwap")
    if vwap_col is not None and rows > 0 and n > 0 and a_count > 0:
        count_col = schema.optional_index("n_trades")
        if count_col is None:
            count_col = schema.optional_index("volume")
        vwap_arr = features[:, vwap_col, :]
        valid = np.isfinite(vwap_arr)
        if count_col is not None and count_col != vwap_col:
            valid &= features[:, count_col, :] > 0
        positions = np.where(valid, np.arange(rows, dtype=np.int32)[None, :], -1)
        last_pos = np.maximum.accumulate(positions, axis=1)
        anchors_row = (anchors_tod - open_tod) // bar_seconds
        row_idx = np.arange(n)
        for a, anchor_r in enumerate(anchors_row):
            r = int(anchor_r)
            if r <= 0:
                continue
            prev = last_pos[:, min(r, rows) - 1]
            hit = prev >= 0
            if hit.any():
                prior_vwap[hit, a] = vwap_arr[row_idx[hit], prev[hit]]

    return DaySidecars(
        anchors_market=anchors_market,
        anchors_exec=anchors_exec,
        day_summary=day_summary,
        prior_vwap=prior_vwap,
        exec_delay_seconds=int(exec_delay_seconds),
        exec_depth_seconds=int(exec_depth_seconds),
    )


# ── the record ───────────────────────────────────────────────────────────────


class DayRecord:
    """One trading day backed by ``SeriesPack`` and compact anchor/summary sidecars.

    Sidecar reads (``market_at``, ``prior_vwap``, ``day_summary``, ``targets``)
    never open the 1 Hz ``SeriesPack``. Sub-day window reads touch only the
    overlapping compressed chunks.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        source=None,
        store=None,
        storage_options=None,
    ):
        self.path = Path(path)
        self._source = source
        self._store = store
        self._storage_options = storage_options
        meta = json.loads((self.path / "meta.json").read_text())
        version = meta.get("version")
        if version not in (1, FORMAT_VERSION):
            raise ValueError(
                f"{self.path}: daystore version {version} not in (1, {FORMAT_VERSION})"
            )
        self.meta = meta
        self.date: str = meta["date"]
        self.tickers = np.asarray(meta["tickers"], dtype=object)
        self.rows: int = int(meta["rows"])
        self.open_tod: int = int(meta["open_tod"])
        self.columns: tuple[str, ...] = tuple(meta["columns"])
        self.schema: FeatureSchema = FeatureSchema.from_dict(meta.get("schema", meta["columns"]))
        if self.schema.columns != self.columns:
            raise ValueError(f"{self.path}: schema columns disagree with columns")
        self.timeline: Timeline = (
            Timeline.from_dict(meta["timeline"]) if "timeline" in meta
            else as_timeline(None)
        )
        self.bar_seconds: int = self.timeline.bar_seconds
        self.origin: int = int(meta["origin"]) if "origin" in meta else standard_open_est(self.date)
        self.anchors = np.asarray(meta["anchors"], dtype=np.int64)
        self.anchors_row = (self.anchors - self.open_tod) // self.bar_seconds
        self.types: tuple[str, ...] = tuple(meta["types"])
        self.horizons = np.asarray(meta["horizons"], dtype=np.int64)
        self.first_row = np.load(self.path / "first_row.npy", allow_pickle=False)
        self._ticker_index = {t: i for i, t in enumerate(self.tickers)}
        self._anchor_index = {int(a): i for i, a in enumerate(self.anchors)}
        self._type_index = {t: i for i, t in enumerate(self.types)}
        self._h_index = {int(h): i for i, h in enumerate(self.horizons)}
        self._pack: SeriesPack | None = None
        self._features: np.ndarray | None = None
        self._anchors_market: np.ndarray | None = None
        self._anchors_exec: np.ndarray | None = None
        self._day_summary: np.ndarray | None = None
        self._prior_vwap: np.ndarray | None = None
        self._targets: dict[str, np.ndarray] = {}
        self._objectives: dict[str, dict[str, np.ndarray]] = {}
        self._default_objective: Objective | None = None

    # -- lazily opened storage & sidecars ----------------------------------------

    @property
    def n_tickers(self) -> int:
        return len(self.tickers)

    @property
    def has_pack(self) -> bool:
        return (self.path / PACK_DIR / "_index" / "meta.json").is_file()

    @property
    def pack(self) -> SeriesPack:
        if self._pack is None:
            pack_path = self.path / PACK_DIR
            if not (pack_path / "_index" / "meta.json").is_file():
                raise FileNotFoundError(f"{pack_path} missing SeriesPack index")
            self._pack = SeriesPack.open(
                pack_path,
                source=self._source,
                store=self._store,
                storage_options=self._storage_options,
            )
        return self._pack

    @property
    def features(self) -> np.ndarray:
        """Full ``(N, C, rows)`` float32 view (loads from ``SeriesPack`` on demand)."""
        if self._features is None:
            if self.has_pack:
                if self.n_tickers == 0:
                    self._features = np.empty((0, len(self.columns), self.rows), dtype=np.float32)
                else:
                    tensor, _ = self.pack.read(
                        np.arange(self.n_tickers, dtype=np.int64), 0, self.rows
                    )
                    self._features = np.ascontiguousarray(tensor.numpy().transpose(0, 2, 1))
            else:
                raw = self.path / FEATURES
                if not raw.is_file():
                    raise FileNotFoundError(
                        f"{self.path}: neither {PACK_DIR}/ nor {FEATURES} exists"
                    )
                self._features = np.load(raw, mmap_mode="r", allow_pickle=False)
                expected = (self.n_tickers, len(self.columns), self.rows)
                if self._features.shape != expected:
                    raise ValueError(f"{raw}: shape {self._features.shape} != {expected}")
        return self._features

    @property
    def anchors_market(self) -> np.ndarray | None:
        if self._anchors_market is None:
            path = self.path / ANCHORS_MARKET
            if path.is_file():
                self._anchors_market = np.load(path, mmap_mode="r", allow_pickle=False)
        return self._anchors_market

    @property
    def anchors_exec(self) -> np.ndarray | None:
        if self._anchors_exec is None:
            path = self.path / ANCHORS_EXEC
            if path.is_file():
                self._anchors_exec = np.load(path, mmap_mode="r", allow_pickle=False)
        return self._anchors_exec

    @property
    def day_summary(self) -> np.ndarray | None:
        if self._day_summary is None:
            path = self.path / DAY_SUMMARY
            if path.is_file():
                self._day_summary = np.load(path, allow_pickle=False)
        return self._day_summary

    @property
    def prior_vwap_sidecar(self) -> np.ndarray | None:
        if self._prior_vwap is None:
            path = self.path / PRIOR_VWAP
            if path.is_file():
                self._prior_vwap = np.load(path, allow_pickle=False)
        return self._prior_vwap

    def targets_array(self, transform: str = "raw") -> np.ndarray:
        if transform not in self._targets:
            name = f"targets_{transform}.npy"
            self._targets[transform] = np.load(
                self.path / name, mmap_mode="r", allow_pickle=False
            )
        return self._targets[transform]

    @property
    def count(self) -> np.ndarray:
        return np.load(self.path / "count.npy", allow_pickle=False)

    # -- reads -------------------------------------------------------------------

    def ticker_index(self, ticker: str) -> int:
        return self._ticker_index[ticker]

    def anchor_row(self, anchor_tod: int) -> int:
        """Row of an anchor given in seconds past the origin."""
        return (int(anchor_tod) - self.open_tod) // self.bar_seconds

    def feasible_from(self, start_row: int) -> np.ndarray:
        """Tickers whose grid begins at or before ``start_row``."""
        return self.first_row <= int(start_row)

    def read_window_tensor(
        self,
        idx,
        start_row: int,
        length: int,
        *,
        channels=None,
        out=None,
        pin: bool = False,
        share: bool = False,
    ) -> tuple[torch.Tensor, ReadStats]:
        """Read ``(K, length, C_out)`` float32 directly from ``SeriesPack``."""
        import torch

        start_row = int(start_row)
        length = int(length)
        if start_row < 0 or start_row + length > self.rows:
            raise ValueError(
                f"window [{start_row}, {start_row + length}) outside the "
                f"{self.rows}-row session of {self.date}"
            )
        idx_arr = np.asarray(idx, dtype=np.int64)
        if self.has_pack:
            return self.pack.read(
                idx_arr,
                start_row,
                length,
                channels=channels,
                out=out,
                pin=pin,
                share=share,
            )
        if channels is None:
            block = np.asarray(self.features[idx_arr, :, start_row:start_row + length], dtype=np.float32)
        else:
            ch = np.asarray(channels, dtype=np.int64)
            block = np.asarray(self.features[idx_arr][:, ch, start_row:start_row + length], dtype=np.float32)
        arr = np.ascontiguousarray(block.transpose(0, 2, 1))
        tensor = torch.from_numpy(arr)
        if out is not None:
            out.copy_(tensor)
            tensor = out
        return tensor, ReadStats(
            bytes_read=int(arr.nbytes),
            reads=1,
            row_bytes=int(arr.nbytes),
        )

    def window(
        self,
        idx,
        start_row: int,
        length: int,
        *,
        channels=None,
        pin: bool = False,
        share: bool = False,
    ) -> np.ndarray:
        """``(K, C_out, length)`` float32 copy of ``length`` rows for ``idx`` tickers."""
        tensor, _ = self.read_window_tensor(
            idx, start_row, length, channels=channels, pin=pin, share=share
        )
        return np.ascontiguousarray(tensor.numpy().transpose(0, 2, 1))

    def prior_vwap(self, idx, start_row: int) -> np.ndarray:
        """``(K,)`` float64 last traded VWAP strictly before ``start_row``."""
        idx_arr = np.asarray(idx, dtype=np.int64)
        start_row = int(start_row)
        out = np.full(len(idx_arr), np.nan, dtype=np.float64)
        vwap_col = self.schema.optional_index("vwap")
        if start_row <= 0 or vwap_col is None or len(idx_arr) == 0:
            return out
        count_col = self.schema.optional_index("n_trades")
        if count_col is None:
            count_col = self.schema.optional_index("volume")
        sidecar = self.prior_vwap_sidecar
        if sidecar is not None and len(self.anchors_row):
            a = int(np.searchsorted(self.anchors_row, start_row, side="right")) - 1
            if a >= 0:
                base = np.asarray(sidecar[idx_arr, a], dtype=np.float64)
                anchor_r = int(self.anchors_row[a])
                if anchor_r == start_row:
                    return base
                gap_len = start_row - anchor_r
                cols = [vwap_col] if (count_col is None or count_col == vwap_col) else [count_col, vwap_col]
                gap = self.window(idx_arr, anchor_r, gap_len, channels=cols)
                if len(cols) == 2:
                    vwap_gap = gap[:, 1, :]
                    valid = np.isfinite(vwap_gap) & (gap[:, 0, :] > 0)
                else:
                    vwap_gap = gap[:, 0, :]
                    valid = np.isfinite(vwap_gap)
                found = valid.any(axis=1)
                out[:] = base
                if found.any():
                    last = gap_len - 1 - np.argmax(valid[found, ::-1], axis=1)
                    out[found] = vwap_gap[found, last]
                return out
        # Fallback when no sidecar is present: read only (count, vwap) channels.
        cols = [vwap_col] if (count_col is None or count_col == vwap_col) else [count_col, vwap_col]
        lo = max(0, start_row - 3600)
        win = self.window(idx_arr, lo, start_row - lo, channels=cols)
        if len(cols) == 2:
            vwap_w = win[:, 1, :]
            valid = np.isfinite(vwap_w) & (win[:, 0, :] > 0)
        else:
            vwap_w = win[:, 0, :]
            valid = np.isfinite(vwap_w)
        found = valid.any(axis=1)
        if found.any():
            last = win.shape[-1] - 1 - np.argmax(valid[found, ::-1], axis=1)
            out[found] = vwap_w[found, last]
        if lo > 0 and not found.all():
            miss = np.flatnonzero(~found)
            prefix = self.window(idx_arr[miss], 0, lo, channels=cols)
            if len(cols) == 2:
                vwap_p = prefix[:, 1, :]
                ok = np.isfinite(vwap_p) & (prefix[:, 0, :] > 0)
            else:
                vwap_p = prefix[:, 0, :]
                ok = np.isfinite(vwap_p)
            hit = ok.any(axis=1)
            if hit.any():
                last = lo - 1 - np.argmax(ok[hit, ::-1], axis=1)
                out[miss[hit]] = vwap_p[hit, last]
        return out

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
        """``(K, len(types) * len(horizons))`` float32, type-major like ``get_target_names``."""
        idx = np.asarray(idx, dtype=np.int64)
        if objective is None:
            type_index, h_index = self._type_index, self._h_index
            array = lambda name: self.targets_array(name)
        else:
            resolved = objective.resolve(self.schema)
            arrays = self.objective_arrays(resolved)
            type_index = {t: i for i, t in enumerate(resolved.types)}
            h_index = {int(h): i for i, h in enumerate(resolved.horizons)}
            array = arrays.__getitem__
        ti = [type_index.get(str(t), -1) for t in types]
        hi = [h_index.get(int(h), -1) for h in horizons]
        ai = self._anchor_index.get(int(anchor_tod))
        out = np.full((len(idx), len(ti) * len(hi)), np.nan, dtype=np.float32)
        if ai is None or min(ti) < 0 or min(hi) < 0:
            return out
        block = np.asarray(array(transform)[ai, idx])   # (K, T, H)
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
        """``(K, n_labels)`` labels of ``idx`` at an anchor, in ``objective.names`` order."""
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

    @property
    def default_objective(self) -> Objective:
        """The objective the stored ``targets_*`` arrays hold."""
        if self._default_objective is None:
            stored = (
                Objective.from_dict(self.meta["objective"])
                if "objective" in self.meta
                else Objective(types=self.types, horizons=tuple(int(h) for h in self.horizons))
            )
            self._default_objective = stored.resolve(self.schema)
        return self._default_objective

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
        """``raw``, ``zscore``, ``uniform``, ``rank`` (A, N, T, H) and ``count`` (A, T, H)."""
        resolved = (objective or self.default_objective).resolve(self.schema)
        if resolved.key == self.default_objective.key:
            names = ("raw", *TRANSFORMS)
            out = {name: self.targets_array(name) for name in names}
            out["count"] = self.count
            return out
        if resolved.key in self._objectives:
            if persist:
                self._write_objective(resolved, self._objectives[resolved.key], cache_root)
            return self._objectives[resolved.key]
        directory = self.objective_dir(resolved, cache_root)
        if (directory / "objective.json").is_file():
            out = {
                name: np.load(
                    directory / f"targets_{name}.npy", mmap_mode="r", allow_pickle=False
                )
                for name in ("raw", *TRANSFORMS)
            }
            out["count"] = np.load(directory / "count.npy", allow_pickle=False)
        else:
            raw = self._objective_raw(resolved)
            out = {"raw": raw, **resolved.transform(raw)}
            if persist:
                self._write_objective(resolved, out, cache_root)
        self._objectives[resolved.key] = out
        return out

    def cross_section(self, mask, objective: Objective | None = None) -> dict[str, np.ndarray]:
        """The standardized labels over a restricted cross-section (not cached)."""
        resolved = (objective or self.default_objective).resolve(self.schema)
        raw = np.asarray(self.objective_arrays(resolved)["raw"], dtype=np.float32)
        return resolved.transform(raw, mask)

    def _objective_raw(self, objective: Objective) -> np.ndarray:
        anchors_row = self.anchors_row
        out = np.full(
            (len(self.anchors), self.n_tickers, len(objective.types), len(objective.horizons)),
            np.nan,
            dtype=np.float32,
        )
        for i in range(self.n_tickers):
            first = int(self.first_row[i])
            if self.rows - first < MIN_ROWS:
                continue
            if self.has_pack:
                tensor, _ = self.pack.read([i], first, self.rows - first)
                trimmed = tensor[0].numpy().astype(np.float64, copy=False)
            else:
                trimmed = np.asarray(self.features[i, :, first:], dtype=np.float64).T
            rel = anchors_row - first
            keep = (rel >= 0) & (rel < len(trimmed))
            if keep.any():
                out[keep, i] = objective.raw(
                    trimmed, rel[keep], schema=self.schema, timeline=self.timeline
                )
        return out

    def _write_objective(self, objective: Objective, arrays: dict, cache_root) -> Path:
        directory = self.objective_dir(objective, cache_root)
        if (directory / "objective.json").is_file():
            return directory
        partial = directory.with_name(directory.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        for name in ("raw", *TRANSFORMS):
            np.save(partial / f"targets_{name}.npy", np.asarray(arrays[name], dtype=np.float32))
        np.save(partial / "count.npy", np.asarray(arrays["count"], dtype=np.int32))
        (partial / "objective.json").write_text(
            json.dumps({**objective.to_dict(), "key": objective.key, "names": objective.names})
        )
        if directory.exists():
            shutil.rmtree(directory)
        os.replace(partial, directory)
        return directory

    def check_chronology(self) -> None:
        """Raise unless this day agrees with its own timeline (:func:`check_chronology`)."""
        check_chronology(self)

    def market_at(self, anchor_tod: int, roles=None) -> np.ndarray:
        """``(len(roles), N)`` float64: each role's value at an anchor's row.

        Reads directly from ``anchors_market.npy`` when the anchor is on the
        day's anchor grid (zero 1 Hz reads), falling back to a single-row
        ``SeriesPack.read`` for off-grid timestamps.
        """
        roles = tuple(self.schema.role_map) if roles is None else tuple(roles)
        columns = [self.schema.role_index(role) for role in roles]
        out = np.full((len(roles), self.n_tickers), np.nan)
        if not columns or self.n_tickers == 0:
            return out
        ai = self._anchor_index.get(int(anchor_tod))
        sidecar = self.anchors_market
        if ai is not None and sidecar is not None:
            return np.asarray(sidecar[ai, :, columns], dtype=np.float64)
        row = self.anchor_row(anchor_tod)
        if (int(anchor_tod) - self.open_tod) % self.bar_seconds or not 0 <= row < self.rows:
            return out
        live = self.first_row <= row
        if live.any():
            live_idx = np.flatnonzero(live)
            block = self.window(live_idx, row, 1, channels=columns)[:, :, 0].astype(np.float64)
            out[:, live_idx] = block.T
        return out

    def record(self, i: int) -> dict:
        """The ticker-day as a dense record dict (ticker/date/grid_start/features)."""
        i = int(i)
        first = int(self.first_row[i])
        if self.has_pack:
            tensor, _ = self.pack.read([i], first, self.rows - first)
            feat = np.ascontiguousarray(tensor[0].numpy())
        else:
            feat = np.ascontiguousarray(np.asarray(self.features[i, :, first:]).T)
        return {
            "ticker": str(self.tickers[i]),
            "date": self.date,
            "grid_start": int(self.origin + self.open_tod + first * self.bar_seconds),
            "features": feat,
        }

    def iter_records(self):
        for i in range(self.n_tickers):
            yield self.record(i)


def materialize_objective(
    root: str | Path,
    date_start: str,
    date_end: str,
    objective: Objective,
    *,
    cache_root=None,
    log=print,
) -> int:
    """Compute and cache ``objective``'s labels for every day of a span."""
    written = 0
    for path in discover_days(root, date_start, date_end):
        record = DayRecord(path)
        resolved = objective.resolve(record.schema)
        if resolved.key == record.default_objective.key:
            continue
        if (record.objective_dir(resolved, cache_root) / "objective.json").is_file():
            continue
        record.objective_arrays(resolved, persist=True, cache_root=cache_root)
        written += 1
        log(f"{record.date}: cached objective {resolved.key} ({', '.join(resolved.names[:3])}...)")
    return written


def iter_span_records(root: str | Path, date_start: str, date_end: str):
    """Dense records for every ticker-day of a span, in chronological order."""
    for path in discover_days(root, date_start, date_end):
        yield from DayRecord(path).iter_records()


# ── building a day ───────────────────────────────────────────────────────────


@dataclass
class DayArrays:
    date: str
    tickers: list[str]
    rows: int
    open_tod: int
    first_row: np.ndarray            # (N,) int32
    features: np.ndarray             # (N, C, rows) float32
    targets: dict[str, np.ndarray]   # raw + transforms, (A, N, T, H) float32
    count: np.ndarray                # (A, T, H) int32
    anchors: np.ndarray              # (A,) int64, seconds past the origin
    types: tuple[str, ...]
    horizons: tuple[int, ...]
    schema: FeatureSchema | None = None
    origin: int | None = None
    timeline: Timeline | None = None
    objective: Objective | None = None
    sidecars: DaySidecars | None = None

    def __post_init__(self) -> None:
        self.schema = default_schema(self.schema)
        self.timeline = as_timeline(self.timeline)
        if self.origin is None:
            self.origin = standard_open_est(self.date)
        if self.objective is None:
            self.objective = Objective(types=self.types, horizons=self.horizons).resolve(self.schema)
        if self.sidecars is None:
            self.sidecars = compute_day_sidecars(
                self.features,
                self.first_row,
                self.anchors,
                open_tod=self.open_tod,
                bar_seconds=self.bar_seconds,
                schema=self.schema,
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
    """``(A, N, T, H)`` raw targets from row-major ``(N, rows, C)`` features."""
    n, rows, _ = features.shape
    hs = [int(h) for h in horizons]
    types = tuple(types)
    out = np.full((len(anchors_row), n, len(types), len(hs)), np.nan, dtype=np.float32)
    for i in range(n):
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
    exec_delay_seconds: int = DEFAULT_EXEC_DELAY_SECONDS,
    exec_depth_seconds: int = DEFAULT_EXEC_DEPTH_SECONDS,
) -> DayArrays:
    """Assemble one day's arrays and compact sidecars from its dense records."""
    schema = default_schema(schema)
    if not records:
        raise ValueError(f"{date}: no records")
    timeline = as_timeline(schedule)
    if objective is None:
        objective = Objective(
            types=None if types is None else tuple(types),
            horizons=tuple(horizons),
        )
    objective = objective.resolve(schema)
    spec = objective.spec(timeline)
    bar = timeline.bar_seconds
    ts_open, ts_close = timeline.bounds(date)
    rows = (ts_close - ts_open) // bar
    origin = timeline.origin(date)
    open_tod = ts_open - origin
    if open_tod % bar:
        raise ValueError(f"{date}: session opens {open_tod}s past the origin, not on a bar")
    c = len(schema.columns)
    records = sorted(records, key=lambda r: str(r["ticker"]))
    tickers = [str(r["ticker"]) for r in records]
    if len(set(tickers)) != len(tickers):
        dup = sorted({t for t in tickers if tickers.count(t) > 1})
        raise ValueError(f"{date}: duplicate tickers {dup[:5]}")
    n = len(tickers)
    features = np.full((n, rows, c), np.nan, dtype=np.float32)
    first_row = np.zeros(n, dtype=np.int32)
    for i, r in enumerate(records):
        if str(r["date"]) != date:
            raise ValueError(f"record {r['ticker']} is dated {r['date']}, not {date}")
        f = np.asarray(r["features"], dtype=np.float32)
        if f.ndim == 1:
            f = f.reshape(-1, c)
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
    features_cn = np.ascontiguousarray(features.transpose(0, 2, 1))
    sidecars = compute_day_sidecars(
        features_cn,
        first_row,
        anchors_tod,
        open_tod=int(open_tod),
        bar_seconds=bar,
        schema=schema,
        exec_delay_seconds=exec_delay_seconds,
        exec_depth_seconds=exec_depth_seconds,
    )
    return DayArrays(
        date=date,
        tickers=tickers,
        rows=rows,
        open_tod=int(open_tod),
        first_row=first_row,
        features=features_cn,
        targets={"raw": raw, **tr},
        count=count,
        anchors=anchors_tod,
        types=objective.types,
        horizons=objective.horizons,
        schema=schema,
        origin=int(origin),
        timeline=timeline,
        objective=objective,
        sidecars=sidecars,
    )


def write_day(
    out_dir: Path,
    arrays: DayArrays,
    *,
    compression: str | None = DEFAULT_COMPRESSION,
    level: int | None = None,
    chunk_len: int = DEFAULT_CHUNK_LEN,
) -> dict:
    """Write one day record atomically using ``SeriesPackWriter`` and compact sidecars."""
    out_dir = Path(out_dir)
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)

    c = len(arrays.schema.columns)
    n = len(arrays.tickers)
    writer = SeriesPackWriter(
        partial / PACK_DIR,
        dtype=np.float32,
        trailing=(c,),
        compression=compression,
        level=level,
        chunk_len=int(chunk_len),
        overwrite=True,
    )
    series = [np.ascontiguousarray(arrays.features[i].T, dtype=np.float32) for i in range(n)]
    writer.add_shard(series, name=f"{arrays.date}.bin")
    writer.finalize()

    pack_bytes = sum(
        p.stat().st_size for p in (partial / PACK_DIR).rglob("*") if p.is_file()
    )
    np.save(partial / "first_row.npy", arrays.first_row.astype(np.int32))
    sidecars = arrays.sidecars
    assert sidecars is not None
    np.save(partial / ANCHORS_MARKET, sidecars.anchors_market.astype(np.float32))
    if sidecars.anchors_exec is not None:
        np.save(partial / ANCHORS_EXEC, sidecars.anchors_exec.astype(np.float64))
    np.save(partial / DAY_SUMMARY, sidecars.day_summary.astype(np.float64))
    np.save(partial / PRIOR_VWAP, sidecars.prior_vwap.astype(np.float32))
    for name, value in arrays.targets.items():
        np.save(partial / f"targets_{name}.npy", value.astype(np.float32))
    np.save(partial / "count.npy", arrays.count.astype(np.int32))
    meta = {
        "version": FORMAT_VERSION,
        "date": arrays.date,
        "tickers": list(arrays.tickers),
        "rows": int(arrays.rows),
        "open_tod": int(arrays.open_tod),
        "columns": list(arrays.schema.columns),
        "schema": arrays.schema.to_dict(),
        "origin": int(arrays.origin),
        "timeline": arrays.timeline.to_dict(),
        "objective": {**arrays.objective.to_dict(), "key": arrays.objective.key},
        "storage": "seriespack",
        "compression": compression,
        "chunk_len": int(chunk_len),
        "dtype": "float32",
        "features_bytes": int(pack_bytes),
        "exec_delay_seconds": int(sidecars.exec_delay_seconds),
        "exec_depth_seconds": int(sidecars.exec_depth_seconds),
        "anchors": [int(a) for a in arrays.anchors],
        "types": list(arrays.types),
        "horizons": [int(h) for h in arrays.horizons],
        "target_transforms": ["raw", *TRANSFORMS],
    }
    (partial / "meta.json").write_text(json.dumps(meta))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(partial, out_dir)
    return {
        "date": arrays.date,
        "n_tickers": n,
        "rows": int(arrays.rows),
        "features_bytes": int(pack_bytes),
    }


def write_month_index(mdir: Path, entries: list[dict]) -> None:
    entries = sorted(entries, key=lambda e: e["date"])
    (mdir / "index.json").write_text(
        json.dumps(
            {
                "version": FORMAT_VERSION,
                "days": entries,
                "n_ticker_days": int(sum(e["n_tickers"] for e in entries)),
                "features_bytes": int(sum(e["features_bytes"] for e in entries)),
            },
            indent=1,
        )
    )


# ── chronology & verification ────────────────────────────────────────────────


class ChronologyError(ValueError):
    """A stored day is not consistent with its own timeline."""


def check_chronology(
    day,
    *,
    n_names: int = 16,
    rng: np.random.Generator | None = None,
) -> None:
    """Raise :class:`ChronologyError` unless ``day`` agrees with its timeline."""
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
        first = int(first_row[i])
        if first:
            if isinstance(day, DayRecord) and day.has_pack:
                pre = day.window([int(i)], 0, first)
            else:
                pre = np.asarray(day.features[int(i), :, :first])
            if np.isfinite(pre).any():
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
    """Check round-trip feature identity, target parity, and chronology."""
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
            assert not np.isfinite(arrays.targets["raw"][:, i]).any()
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
        assert not np.isfinite(arrays.targets["raw"][~keep, i]).any()


def convert_month_records(
    records_by_date,
    ym: str,
    out_root: Path,
    schedule=None,
    *,
    compression: str | None = DEFAULT_COMPRESSION,
    level: int | None = None,
    chunk_len: int = DEFAULT_CHUNK_LEN,
    verify_every: int = 1,
    overwrite: bool = False,
    horizons=DEFAULT_TARGET_HORIZONS,
    types=None,
    objective: Objective | None = None,
    log=print,
) -> dict:
    """Write every day of one month from an iterable of ``(date, records)`` pairs."""
    timeline = as_timeline(schedule)
    out_root = Path(out_root)
    mdir = month_dir(out_root, ym)
    if (mdir / "index.json").is_file() and not overwrite:
        log(f"{ym}: exists, skipping (--overwrite to rebuild)")
        return json.loads((mdir / "index.json").read_text())
    mdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    entries: list[dict] = []
    n_days = n_verified = 0
    for date, records in records_by_date:
        if not timeline.is_open(date):
            log(f"{ym}: {len(records)} records on closed date {date}, dropped")
            continue
        arrays = build_day(
            records,
            date,
            timeline,
            horizons=horizons,
            types=types,
            objective=objective,
        )
        if verify_every and n_days % verify_every == 0:
            verify_day(arrays, records)
            n_verified += 1
        else:
            check_chronology(arrays)
        entries.append(
            write_day(
                mdir / date,
                arrays,
                compression=compression,
                level=level,
                chunk_len=chunk_len,
            )
        )
        n_days += 1
    write_month_index(mdir, entries)
    log(
        f"{ym}: {n_days} days, {sum(e['n_tickers'] for e in entries)} ticker-days, "
        f"{n_verified} verified, {sum(e['features_bytes'] for e in entries) / 1e6:.1f} MB pack "
        f"({time.time() - t0:.1f}s)"
    )
    return json.loads((mdir / "index.json").read_text())


def _raw_month_records_by_date(
    raw_root: Path,
    ym: str,
    timeline: Timeline,
    *,
    ticker_filter: dict[tuple[str, int], set[str]] | None = None,
):
    """Stream ``(date, dense_records)`` directly from raw Polygon snapshot parquet files."""
    import pandas as pd

    from stable_finance.dataset.datasets.market1t.spec import MARKET_SCHEMA
    from stable_finance.dataset.datasets.market1t.views import sparse_to_dense_grid

    year, month = ym.split("-")
    mdir = raw_root / year / month
    if not mdir.is_dir():
        return
    cols = ["ticker", "ts_interval", *MARKET_SCHEMA.columns]
    for day_path in sorted(mdir.iterdir()):
        if not day_path.is_dir():
            continue
        date = day_path.name
        if not timeline.is_open(date):
            continue
        ts_open, ts_close = timeline.bounds(date)
        records: list[dict] = []
        for part_dir in sorted(day_path.iterdir()):
            if not part_dir.is_dir() or not part_dir.name.startswith("partition="):
                continue
            parquet_file = part_dir / "0.parquet"
            if not parquet_file.is_file():
                continue
            part_id = int(part_dir.name.split("=", 1)[1])
            valid = None
            if ticker_filter is not None:
                valid = ticker_filter.get((date, part_id), set())
                if not valid:
                    continue
            df = pd.read_parquet(parquet_file, columns=cols)
            if valid is not None:
                df = df[df["ticker"].isin(valid)]
            for ticker, group in df.groupby("ticker", sort=False):
                group = group.sort_values("ts_interval")
                ts_sec = (group["ts_interval"].to_numpy(dtype=np.int64) // 1_000_000_000).astype(
                    np.int64
                )
                feats = group[list(MARKET_SCHEMA.columns)].to_numpy(dtype=np.float32)
                dense = sparse_to_dense_grid(
                    ts_sec=ts_sec,
                    features=feats,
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
                    "date": date,
                    "grid_start": int(canonical_sec[0]),
                    "features": arr,
                })
        if records:
            yield date, records


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Build Market-1T SeriesPack day store directly from raw Polygon snapshots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--raw-dir",
        default=os.environ.get("RAW_DATA_DIR"),
        required=not os.environ.get("RAW_DATA_DIR"),
        help="raw Polygon snapshot root ($RAW_DATA_DIR)",
    )
    p.add_argument(
        "--out-dir",
        default=os.environ.get("DAYSTORE_DIR"),
        required=not os.environ.get("DAYSTORE_DIR"),
        help="daystore root ($DAYSTORE_DIR)",
    )
    p.add_argument("--start", required=True, help="first month, YYYY-MM")
    p.add_argument("--end", required=True, help="last month, YYYY-MM (inclusive)")
    p.add_argument(
        "--holiday-csv",
        default=os.environ.get("HOLIDAY_CSV"),
        help="market_holidays.csv ($HOLIDAY_CSV); short days need it",
    )
    p.add_argument(
        "--compression",
        choices=("zstd", "lz4", "none"),
        default=DEFAULT_COMPRESSION,
    )
    p.add_argument("--chunk-len", type=int, default=DEFAULT_CHUNK_LEN)
    p.add_argument("--verify-every", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_TARGET_HORIZONS))
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--price", choices=("vwap", "mid", "close"), default=None)
    args = p.parse_args(argv)

    raw_root, out_root = Path(args.raw_dir), Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    schedule = MarketSchedule(args.holiday_csv) if args.holiday_csv else None
    timeline = as_timeline(schedule)
    compression = None if args.compression == "none" else args.compression
    objective = Objective(
        horizons=tuple(args.horizons),
        price=args.price,
        window_seconds=args.window if args.window is not None else 60,
    )
    current, last = Month.parse(args.start), Month.parse(args.end)
    while current <= last:
        ym = str(current)
        convert_month_records(
            _raw_month_records_by_date(raw_root, ym, timeline),
            ym,
            out_root,
            timeline,
            compression=compression,
            chunk_len=args.chunk_len,
            verify_every=args.verify_every,
            overwrite=args.overwrite,
            objective=objective,
        )
        current = current.offset(1)
    return 0


# ── FF49 industry LookupTable + Vocab ────────────────────────────────────────


def _month_ordinal(ym: str) -> int:
    text = str(ym)[:7]
    year, month = int(text[:4]), int(text[5:7])
    return year * 12 + (month - 1)


class IndustryLookup:
    """``MAP_SHARED`` read-only ``LookupTable`` + ``Vocab`` for monthly FF49 industry codes."""

    def __init__(self, root: str | Path, vocab: Vocab, table: LookupTable) -> None:
        self.root = Path(root)
        self.vocab = vocab
        self.table = table

    @classmethod
    def write(
        cls,
        out_dir: str | Path,
        months: ArrayLike,
        tickers: ArrayLike,
        ff49: ArrayLike,
        *,
        overwrite: bool = False,
    ) -> IndustryLookup:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ticker_arr = np.asarray(tickers, dtype=str)
        unique_tickers = sorted(set(ticker_arr.tolist()))
        vocab = Vocab.write(out / "tickers.vocab.json", unique_tickers, overwrite=overwrite)
        group_ids = vocab.encode(ticker_arr).astype(np.int32)
        month_keys = np.array(
            [_month_ordinal(m) for m in np.asarray(months, dtype=str).tolist()],
            dtype=np.int64,
        )
        values = np.asarray(ff49, dtype=np.float64)
        table = LookupTable.write(
            out / "table",
            group_ids,
            month_keys,
            values,
            dtype=np.float64,
            duplicate="error",
            overwrite=overwrite,
        )
        return cls(out, vocab, table)

    @classmethod
    def from_parquet(
        cls,
        parquet_path: str | Path,
        out_dir: str | Path,
        *,
        overwrite: bool = False,
    ) -> IndustryLookup:
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path, columns=["month", "ticker", "ff49"])
        months = tbl.column("month").to_pylist()
        tickers = tbl.column("ticker").to_pylist()
        raw_ff49 = tbl.column("ff49").to_pylist()
        ff49 = np.array(
            [np.nan if v is None else float(v) for v in raw_ff49],
            dtype=np.float64,
        )
        return cls.write(out_dir, months, tickers, ff49, overwrite=overwrite)

    @classmethod
    def open(cls, path: str | Path) -> IndustryLookup:
        root = Path(path)
        vocab = Vocab.open(root / "tickers.vocab.json")
        table = LookupTable.open(root / "table")
        return cls(root, vocab, table)

    def codes(self, dates: ArrayLike, assets: ArrayLike) -> NDArray[np.float64]:
        """``(len(dates), len(assets))`` FF49 industry codes, ``NaN`` where absent."""
        date_list = np.asarray(dates, dtype=str).tolist()
        asset_arr = np.asarray(assets, dtype=str)
        if not date_list or not len(asset_arr):
            return np.empty((len(date_list), len(asset_arr)), dtype=np.float64)
        month_keys = np.array([_month_ordinal(d) for d in date_list], dtype=np.int64)
        group_ids = self.vocab.encode(asset_arr, missing=-1).astype(np.int32)
        return self.table.lookup(group_ids[None, :], month_keys[:, None], fill_value=np.nan)


_PARQUET_INDUSTRY_CACHE: dict[tuple[str, int, int], IndustryLookup] = {}


def _open_industry_lookup(industry_map: str | Path | IndustryLookup) -> IndustryLookup:
    if isinstance(industry_map, IndustryLookup):
        return industry_map
    path = Path(industry_map)
    if path.is_dir() and (path / "tickers.vocab.json").is_file() and (path / "table").is_dir():
        return IndustryLookup.open(path)
    sidecar = path.with_suffix(".lookup")
    if sidecar.is_dir() and (sidecar / "tickers.vocab.json").is_file():
        return IndustryLookup.open(sidecar)
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _PARQUET_INDUSTRY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256(f"{cache_key}".encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "stable_finance_industry_lookup" / digest
    if (cache_dir / "tickers.vocab.json").is_file() and (cache_dir / "table").is_dir():
        lookup = IndustryLookup.open(cache_dir)
    else:
        lookup = IndustryLookup.from_parquet(path, cache_dir, overwrite=True)
    _PARQUET_INDUSTRY_CACHE[cache_key] = lookup
    return lookup


def industry_codes(
    industry_map: str | Path | IndustryLookup,
    dates: ArrayLike,
    assets: ArrayLike,
) -> NDArray[np.float64]:
    """``(len(dates), len(assets))`` FF49 industry code per date and asset.

    Accepts an :class:`IndustryLookup`, a ``LookupTable`` directory written by
    :meth:`IndustryLookup.write`, or a parquet file with ``(month, ticker, ff49)``
    columns (automatically compiled to a cached ``MAP_SHARED`` ``LookupTable``).
    """
    return _open_industry_lookup(industry_map).codes(dates, assets)


# ── evaluation inputs ────────────────────────────────────────────────────────


def decision_labels(dates: ArrayLike, anchors: ArrayLike) -> NDArray[np.str_]:
    """One label per (date, anchor), the decision identity of a row."""
    anchor = np.char.zfill(np.char.mod("%d", np.asarray(anchors).astype(np.int64)), 4)
    return np.char.add(np.asarray(dates).astype("U10"), np.char.add("|", anchor))


def _rows_reduce(
    record: DayRecord,
    columns: list[int],
    lo: int,
    hi: int,
    how: str,
) -> np.ndarray:
    """``(len(columns), N)`` reduction of rows ``[lo, hi)`` of each column."""
    out = np.full((len(columns), record.n_tickers), np.nan)
    lo, hi = max(int(lo), 0), min(int(hi), record.rows)
    if hi <= lo or not columns or record.n_tickers == 0:
        return out
    idx = np.arange(record.n_tickers, dtype=np.int64)
    block = record.window(idx, lo, hi - lo, channels=columns).astype(np.float64)  # (N, R, rows)
    finite = np.isfinite(block)
    any_finite = finite.any(axis=2)
    if how == "mean":
        value = np.where(finite, block, 0.0).sum(axis=2) / np.maximum(finite.sum(axis=2), 1)
    elif how == "min":
        value = np.where(finite, block, np.inf).min(axis=2)
    else:
        value = np.where(finite, block, -np.inf).max(axis=2)
    out[:] = np.where(any_finite, value, np.nan).T
    return out


def _closes_and_dollars(record: DayRecord) -> tuple[np.ndarray, np.ndarray]:
    """Each name's last price of the day, and its dollar volume over the day.

    Reads directly from the compact ``day_summary.npy`` sidecar when present
    (zero 1 Hz reads).
    """
    summary = record.day_summary
    if summary is not None:
        return np.asarray(summary[:, 0], dtype=np.float64), np.asarray(summary[:, 1], dtype=np.float64)
    schema = record.schema
    n = record.n_tickers
    if schema.has("bid_price", "ask_price"):
        bid, ask = (
            np.asarray(record.features[:, schema.role_index(r), :], dtype=np.float64)
            for r in ("bid_price", "ask_price")
        )
        price = np.where(
            np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid),
            (bid + ask) / 2,
            np.nan,
        )
    else:
        role = next((r for r in ("mid", "close", "vwap") if schema.has(r)), None)
        price = (
            np.asarray(record.features[:, schema.role_index(role), :], dtype=np.float64)
            if role
            else np.full((n, record.rows), np.nan)
        )
    finite = np.isfinite(price)
    last = np.where(finite.any(axis=1), record.rows - 1 - np.argmax(finite[:, ::-1], axis=1), 0)
    closes = np.where(finite.any(axis=1), price[np.arange(n), last], np.nan)
    dollars = np.full(n, np.nan)
    traded = next((r for r in ("vwap", "close", "mid") if schema.has(r)), None)
    if schema.has("volume") and traded is not None:
        volume = np.asarray(record.features[:, schema.role_index("volume"), :], dtype=np.float64)
        paid = np.asarray(record.features[:, schema.role_index(traded), :], dtype=np.float64)
        dollars = np.nan_to_num(volume * paid, nan=0.0).sum(axis=1)
    return closes, dollars


def market_from_days(
    days,
    *,
    anchors: ArrayLike | None = None,
    roles: tuple[str, ...] | None = None,
    lookback: int = 0,
    delay_seconds: int = DEFAULT_EXEC_DELAY_SECONDS,
    depth_seconds: int = DEFAULT_EXEC_DEPTH_SECONDS,
    window_seconds: int | None = None,
    industry_map: str | Path | IndustryLookup | None = None,
) -> MarketData:
    """The market a day store recorded, as :class:`MarketData`, by role.

    Standard calls read exclusively from the compact per-day sidecars
    (``anchors_market.npy``, ``anchors_exec.npy``, ``day_summary.npy``) without
    opening the 1 Hz ``SeriesPack``. Custom ``delay_seconds``,
    ``depth_seconds``, ``window_seconds``, or off-grid anchors read only the
    required channels and row slices from ``SeriesPack``.
    """
    records = [d if isinstance(d, DayRecord) else DayRecord(d) for d in days]
    if not records:
        raise ValueError("no days")
    if lookback < 0 or lookback >= len(records):
        raise ValueError(
            f"lookback must leave at least one record to decide on; "
            f"got {lookback} of {len(records)}"
        )
    if delay_seconds < 0 or depth_seconds < 1:
        raise ValueError("delay_seconds must be non-negative and depth_seconds positive")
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
    quote_columns = [schema.role_index(r) for r in ("bid_price", "ask_price")] if quoted else []
    size_columns = [schema.role_index(r) for r in ("bid_size", "ask_size")] if sized else []

    if lookback:
        closes = np.full((len(records), len(assets)), np.nan)
        dollars = np.full((len(records), len(assets)), np.nan)
        for i, record in enumerate(records):
            columns = [asset_of[str(t)] for t in record.tickers]
            closes[i, columns], dollars[i, columns] = _closes_and_dollars(record)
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
        grid = record.anchors if anchors is None else np.asarray(anchors, dtype=np.int64)
        columns = [asset_of[str(t)] for t in record.tickers]
        bar = record.bar_seconds
        depth_rows = max(1, -(-depth_seconds // bar))
        trend = float(months_since_1926(np.datetime64(record.date, "s"))[()])

        exec_sidecar = record.anchors_exec
        sidecar_delay = int(record.meta.get("exec_delay_seconds", DEFAULT_EXEC_DELAY_SECONDS))
        sidecar_depth = int(record.meta.get("exec_depth_seconds", DEFAULT_EXEC_DEPTH_SECONDS))
        use_exec_touch = exec_sidecar is not None and delay_seconds == sidecar_delay
        use_exec_depth = use_exec_touch and depth_seconds == sidecar_depth
        all_idx = np.arange(record.n_tickers, dtype=np.int64)

        for anchor in grid:
            anchor_int = int(anchor)
            values = record.market_at(anchor_int, wanted)
            block = np.full((len(wanted), len(assets)), np.nan)
            block[:, columns] = values
            blocks.append(block)
            labels.append((record.date, anchor_int))
            row = record.anchor_row(anchor_int)
            arrival = -(-(anchor_int + delay_seconds - record.open_tod) // bar)
            for lst in extra.values():
                lst.append(np.full(len(assets), np.nan))
            ai = record._anchor_index.get(anchor_int)
            if quoted:
                if use_exec_touch and ai is not None:
                    extra["exec_bid_price"][-1][columns] = exec_sidecar[ai, :, 0]
                    extra["exec_ask_price"][-1][columns] = exec_sidecar[ai, :, 1]
                    if sized:
                        if use_exec_depth:
                            extra["book_bid_size"][-1][columns] = exec_sidecar[ai, :, 2]
                            extra["book_ask_size"][-1][columns] = exec_sidecar[ai, :, 3]
                        elif 0 <= arrival < record.rows:
                            sizes = _rows_reduce(
                                record, size_columns, arrival + 1 - depth_rows, arrival + 1, "mean"
                            )
                            extra["book_bid_size"][-1][columns] = sizes[0]
                            extra["book_ask_size"][-1][columns] = sizes[1]
                elif 0 <= arrival < record.rows:
                    live = record.first_row <= arrival
                    touch = record.window(all_idx, arrival, 1, channels=quote_columns)[:, :, 0].astype(
                        np.float64
                    )
                    touch[~live] = np.nan
                    extra["exec_bid_price"][-1][columns] = touch[:, 0]
                    extra["exec_ask_price"][-1][columns] = touch[:, 1]
                    if sized:
                        sizes = _rows_reduce(
                            record, size_columns, arrival + 1 - depth_rows, arrival + 1, "mean"
                        )
                        extra["book_bid_size"][-1][columns] = sizes[0]
                        extra["book_ask_size"][-1][columns] = sizes[1]
            if window_seconds is not None and quoted:
                lo, hi = row + 1, row + 1 + -(-window_seconds // bar)
                extra["window_best_buy"][-1][columns] = _rows_reduce(
                    record, quote_columns[1:], lo, hi, "min"
                )[0]
                extra["window_best_sell"][-1][columns] = _rows_reduce(
                    record, quote_columns[:1], lo, hi, "max"
                )[0]
            if lookback:
                extra["adv"][-1][:] = adv[i]
                extra["idio_vol"][-1][:] = idio[i]
                extra["market_vol"][-1][:] = mvol[i]
            extra["time_trend"][-1][:] = trend

    stacked = np.stack(blocks, axis=1)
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
        columns["industry"] = industry_codes(industry_map, [d for d, _ in labels], assets)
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
    """One target family of a day store as :class:`ForwardReturns`."""
    records = [d if isinstance(d, DayRecord) else DayRecord(d) for d in days]
    if not records:
        raise ValueError("no days")
    resolved = [(objective or r.default_objective).resolve(r.schema) for r in records]
    keys = {o.key for o in resolved}
    if len(keys) != 1:
        raise ValueError("the days resolve to different objectives; pass one explicitly")
    objective = resolved[0]
    if target_type not in objective.types:
        raise ValueError(f"{target_type!r} is not among the objective's types {objective.types}")
    if any(h <= 0 for h in objective.horizons):
        raise ValueError("ForwardReturns horizons must be fixed positive durations")
    ti = objective.types.index(target_type)
    assets = np.asarray(sorted({str(t) for r in records for t in r.tickers}))
    asset_of = {ticker: i for i, ticker in enumerate(assets.tolist())}
    labels, blocks = [], []
    for record in records:
        arrays = record.objective_arrays(objective, persist=persist, cache_root=cache_root)
        values = np.asarray(arrays[transform], dtype=np.float64)
        anchor_index = {int(a): i for i, a in enumerate(record.anchors)}
        grid = record.anchors if anchors is None else np.asarray(anchors, dtype=np.int64)
        columns = [asset_of[str(t)] for t in record.tickers]
        for anchor in grid:
            block = np.full((len(assets), len(objective.horizons)), np.nan)
            row = anchor_index.get(int(anchor))
            if row is not None:
                block[columns] = values[row, :, ti, :]
            blocks.append(block)
            labels.append((record.date, int(anchor)))
    decisions = decision_labels([d for d, _ in labels], [a for _, a in labels])
    return ForwardReturns(np.stack(blocks), decisions, assets, np.asarray(objective.horizons))


if __name__ == "__main__":
    raise SystemExit(main())
