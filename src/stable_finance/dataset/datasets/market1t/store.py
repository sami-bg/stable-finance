"""Multi-day / month-sharded Market-1T store built on ``stable-datasets`` ``SeriesPack``.

Layout under ``<root>/``:

    meta.json           schema, timeline, objective, anchors, types, horizons,
                        compression, chunk_len, exec_delay_seconds,
                        exec_depth_seconds, dates
    pack/               ``SeriesPack`` with one shard per trading day
                        (``YYYY-MM-DD.bin``), chunk-compressed with zstd (default),
                        lz4, or uncompressed at ``chunk_len=4096``
    tickers.vocab.json  ``Vocab`` mapping ticker strings <-> global ``int32`` IDs
    days_index/         ``RecordIndex`` (1 row per trading day):
                        ``date_int``, ``rows``, ``open_tod``, ``origin``,
                        ``series_start``, ``series_stop``
    meta_index/         ``RecordIndex`` (1 row per ``(day, ticker)`` series):
                        ``day_id``, ``ticker_id``, ``first_row``
    days/<YYYY-MM-DD>/  compact per-day sidecars (~2 MB/day):
                        ``anchors_market.npy``, ``anchors_exec.npy``,
                        ``day_summary.npy``, ``prior_vwap.npy``,
                        ``targets_{raw,zscore,uniform,rank}.npy``,
                        ``count.npy``, ``objectives/<key>/``

``Market1TStore.open`` accepts any ``stable_datasets`` ``ByteSource``
(``LocalSource``, ``ObjectSource``, or ``CachedSource``) for sub-day random
reads with bounded FD and cache usage and zero whole-file decompression.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from stable_datasets.storage import ReadStats, SeriesPack, SeriesPackWriter, Vocab
from stable_datasets.storage.record_index import RecordIndex

if TYPE_CHECKING:
    import torch

from stable_finance.dataset.characteristics import months_since_1926, trailing_from_days
from stable_finance.dataset.datasets.market1t.daystore import (
    ANCHORS_EXEC,
    ANCHORS_MARKET,
    DAY_SUMMARY,
    DEFAULT_CHUNK_LEN,
    DEFAULT_COMPRESSION,
    DEFAULT_EXEC_DELAY_SECONDS,
    DEFAULT_EXEC_DEPTH_SECONDS,
    MIN_ROWS,
    OBJECTIVES,
    PACK_DIR,
    PRIOR_VWAP,
    TRANSFORMS,
    DayArrays,
    IndustryLookup,
    decision_labels,
    industry_codes,
)
from stable_finance.dataset.datasets.market1t.spec import Timeline, as_timeline
from stable_finance.dataset.market import MarketData
from stable_finance.dataset.objective import Objective
from stable_finance.dataset.schema import FeatureSchema
from stable_finance.evaluation.returns.contract import ForwardReturns

STORE_VERSION = 1


def date_to_int(date: str) -> int:
    """Convert ISO ``YYYY-MM-DD`` to integer ``YYYYMMDD``."""
    s = str(date)[:10]
    return int(s[:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])


def int_to_date(value: int) -> str:
    """Convert integer ``YYYYMMDD`` back to ISO ``YYYY-MM-DD``."""
    y, rem = divmod(int(value), 10000)
    m, d = divmod(rem, 100)
    return f"{y:04d}-{m:02d}-{d:02d}"


class Market1TStore:
    """Sharded, chunk-compressed Market-1T store with ``RecordIndex`` + sidecars."""

    def __init__(
        self,
        root: str | Path,
        pack: SeriesPack,
        days_index: RecordIndex,
        meta_index: RecordIndex,
        vocab: Vocab,
        meta: dict,
    ) -> None:
        self.root = Path(root)
        self.pack = pack
        self.days_index = days_index
        self.meta_index = meta_index
        self.vocab = vocab
        self.meta = meta

        self.columns: tuple[str, ...] = tuple(meta["columns"])
        self.schema: FeatureSchema = FeatureSchema.from_dict(meta["schema"])
        self.timeline: Timeline = (
            Timeline.from_dict(meta["timeline"]) if "timeline" in meta else as_timeline(None)
        )
        self.bar_seconds: int = self.timeline.bar_seconds
        self.anchors: np.ndarray = np.asarray(meta["anchors"], dtype=np.int64)
        self.types: tuple[str, ...] = tuple(meta["types"])
        self.horizons: np.ndarray = np.asarray(meta["horizons"], dtype=np.int64)
        self.dates: tuple[str, ...] = tuple(meta["dates"])
        self.date_ints: np.ndarray = days_index.columns["date_int"]
        self.day_rows: np.ndarray = days_index.columns["rows"]
        self.day_open_tod: np.ndarray = days_index.columns["open_tod"]
        self.day_origin: np.ndarray = days_index.columns["origin"]
        self.series_start: np.ndarray = days_index.columns["series_start"]
        self.series_stop: np.ndarray = days_index.columns["series_stop"]

        self.day_ids: np.ndarray = meta_index.columns["day_id"]
        self.ticker_ids: np.ndarray = meta_index.columns["ticker_id"]
        self.first_rows: np.ndarray = meta_index.columns["first_row"]

        self._date_to_id = {d: i for i, d in enumerate(self.dates)}
        self._anchor_index = {int(a): i for i, a in enumerate(self.anchors)}
        self._type_index = {t: i for i, t in enumerate(self.types)}
        self._h_index = {int(h): i for i, h in enumerate(self.horizons)}
        self._default_objective: Objective | None = None
        self._day_cache: dict[tuple[int, str], np.ndarray] = {}
        self._objectives_cache: dict[tuple[int, str], dict[str, np.ndarray]] = {}

    # ── constructors ─────────────────────────────────────────────────────────

    @classmethod
    def write(
        cls,
        root: str | Path,
        days: Iterable[DayArrays],
        *,
        compression: str | None = DEFAULT_COMPRESSION,
        level: int | None = None,
        chunk_len: int = DEFAULT_CHUNK_LEN,
        overwrite: bool = False,
    ) -> Market1TStore:
        """Write a chronological sequence of :class:`DayArrays` as one sharded store."""
        day_list = sorted(days, key=lambda d: d.date)
        if not day_list:
            raise ValueError("Market1TStore.write requires at least one DayArrays")
        first = day_list[0]
        for day in day_list[1:]:
            if day.schema != first.schema:
                raise ValueError(f"{day.date}: schema differs from {first.date}")
            if not np.array_equal(day.anchors, first.anchors):
                raise ValueError(f"{day.date}: anchor grid differs from {first.date}")
            if day.objective.key != first.objective.key:
                raise ValueError(f"{day.date}: objective differs from {first.date}")

        dest = Path(root)
        if dest.exists() and not overwrite:
            raise FileExistsError(f"{dest} already exists; pass overwrite=True")
        partial = dest.with_name(dest.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)

        # Global ticker vocabulary across all days in the store.
        all_tickers = sorted({t for d in day_list for t in d.tickers})
        vocab = Vocab.write(partial / "tickers.vocab.json", all_tickers, overwrite=True)

        c = len(first.schema.columns)
        writer = SeriesPackWriter(
            partial / PACK_DIR,
            dtype=np.float32,
            trailing=(c,),
            compression=compression,
            level=level,
            chunk_len=int(chunk_len),
            overwrite=True,
        )

        date_ints: list[int] = []
        rows_list: list[int] = []
        open_tods: list[int] = []
        origins: list[int] = []
        series_starts: list[int] = []
        series_stops: list[int] = []
        meta_day_ids: list[np.ndarray] = []
        meta_ticker_ids: list[np.ndarray] = []
        meta_first_rows: list[np.ndarray] = []

        offset = 0
        days_root = partial / "days"
        days_root.mkdir()
        for day_id, day in enumerate(day_list):
            n = len(day.tickers)
            shard_series = [
                np.ascontiguousarray(day.features[i].T, dtype=np.float32) for i in range(n)
            ]
            writer.add_shard(shard_series, name=f"{day.date}.bin")
            date_ints.append(date_to_int(day.date))
            rows_list.append(int(day.rows))
            open_tods.append(int(day.open_tod))
            origins.append(int(day.origin))
            series_starts.append(offset)
            offset += n
            series_stops.append(offset)

            meta_day_ids.append(np.full(n, day_id, dtype=np.int32))
            meta_ticker_ids.append(vocab.encode(day.tickers).astype(np.int32))
            meta_first_rows.append(day.first_row.astype(np.int32))

            ddir = days_root / day.date
            ddir.mkdir()
            sidecars = day.sidecars
            assert sidecars is not None
            np.save(ddir / ANCHORS_MARKET, sidecars.anchors_market.astype(np.float32))
            if sidecars.anchors_exec is not None:
                np.save(ddir / ANCHORS_EXEC, sidecars.anchors_exec.astype(np.float64))
            np.save(ddir / DAY_SUMMARY, sidecars.day_summary.astype(np.float64))
            np.save(ddir / PRIOR_VWAP, sidecars.prior_vwap.astype(np.float32))
            for name, arr in day.targets.items():
                np.save(ddir / f"targets_{name}.npy", arr.astype(np.float32))
            np.save(ddir / "count.npy", day.count.astype(np.int32))

        writer.finalize()

        RecordIndex.write(
            str(partial / "days_index"),
            files=[f"{d.date}.bin" for d in day_list],
            columns={
                "date_int": np.asarray(date_ints, dtype=np.int64),
                "rows": np.asarray(rows_list, dtype=np.int32),
                "open_tod": np.asarray(open_tods, dtype=np.int32),
                "origin": np.asarray(origins, dtype=np.int64),
                "series_start": np.asarray(series_starts, dtype=np.int64),
                "series_stop": np.asarray(series_stops, dtype=np.int64),
            },
        )
        RecordIndex.write(
            str(partial / "meta_index"),
            files=[f"{d.date}.bin" for d in day_list],
            columns={
                "day_id": np.concatenate(meta_day_ids),
                "ticker_id": np.concatenate(meta_ticker_ids),
                "first_row": np.concatenate(meta_first_rows),
            },
        )

        sidecars0 = first.sidecars
        assert sidecars0 is not None
        meta = {
            "version": STORE_VERSION,
            "dates": [d.date for d in day_list],
            "columns": list(first.schema.columns),
            "schema": first.schema.to_dict(),
            "timeline": first.timeline.to_dict(),
            "objective": {**first.objective.to_dict(), "key": first.objective.key},
            "anchors": [int(a) for a in first.anchors],
            "types": list(first.types),
            "horizons": [int(h) for h in first.horizons],
            "target_transforms": ["raw", *TRANSFORMS],
            "compression": compression,
            "chunk_len": int(chunk_len),
            "exec_delay_seconds": int(sidecars0.exec_delay_seconds),
            "exec_depth_seconds": int(sidecars0.exec_depth_seconds),
        }
        (partial / "meta.json").write_text(json.dumps(meta))
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(partial, dest)
        return cls.open(dest)

    @classmethod
    def open(
        cls,
        root: str | Path,
        *,
        source=None,
        store=None,
        storage_options=None,
    ) -> Market1TStore:
        """Open a :class:`Market1TStore` backed by ``LocalSource``, ``ObjectSource``, or ``CachedSource``."""
        path = Path(root)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("version") != STORE_VERSION:
            raise ValueError(f"{path}: store version {meta.get('version')} != {STORE_VERSION}")
        pack = SeriesPack.open(
            path / PACK_DIR,
            source=source,
            store=store,
            storage_options=storage_options,
        )
        days_index = RecordIndex(str(path / "days_index"))
        meta_index = RecordIndex(str(path / "meta_index"))
        vocab = Vocab.open(path / "tickers.vocab.json")
        return cls(path, pack, days_index, meta_index, vocab, meta)

    # ── basic properties & day indexing ──────────────────────────────────────

    @property
    def num_days(self) -> int:
        return len(self.dates)

    @property
    def num_series(self) -> int:
        return len(self.pack)

    @property
    def default_objective(self) -> Objective:
        if self._default_objective is None:
            stored = Objective.from_dict(self.meta["objective"])
            self._default_objective = stored.resolve(self.schema)
        return self._default_objective

    def day_id(self, date: str) -> int:
        return self._date_to_id[str(date)[:10]]

    def day_dir(self, day_id: int) -> Path:
        return self.root / "days" / self.dates[int(day_id)]

    def day_slice(self, day_id: int) -> slice:
        d = int(day_id)
        return slice(int(self.series_start[d]), int(self.series_stop[d]))

    def day_n_tickers(self, day_id: int) -> int:
        d = int(day_id)
        return int(self.series_stop[d] - self.series_start[d])

    def day_first_rows(self, day_id: int) -> np.ndarray:
        return self.first_rows[self.day_slice(day_id)]

    def day_ticker_ids(self, day_id: int) -> np.ndarray:
        return self.ticker_ids[self.day_slice(day_id)]

    def day_tickers(self, day_id: int) -> list[str]:
        return list(self.vocab.decode(self.day_ticker_ids(day_id)))

    def day_anchors_row(self, day_id: int) -> np.ndarray:
        d = int(day_id)
        return (self.anchors - int(self.day_open_tod[d])) // self.bar_seconds

    def anchor_row(self, day_id: int, anchor_tod: int) -> int:
        return (int(anchor_tod) - int(self.day_open_tod[int(day_id)])) // self.bar_seconds

    def feasible_local_indices(self, day_id: int, start_row: int) -> np.ndarray:
        """Local ticker indices ``[0, N_day)`` with ``first_row <= start_row``."""
        return np.flatnonzero(self.day_first_rows(day_id) <= int(start_row)).astype(np.int64)

    def local_to_series_ids(self, day_id: int, local_indices: ArrayLike) -> np.ndarray:
        """Convert per-day local indices ``[0, N_day)`` to global ``SeriesPack`` row IDs."""
        return int(self.series_start[int(day_id)]) + np.asarray(local_indices, dtype=np.int64)

    def _sidecar(self, day_id: int, filename: str, *, mmap: bool = True) -> np.ndarray | None:
        key = (int(day_id), filename)
        cached = self._day_cache.get(key)
        if cached is not None:
            return cached
        path = self.day_dir(day_id) / filename
        if not path.is_file():
            return None
        arr = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        self._day_cache[key] = arr
        return arr

    # ── sub-day chunk reads & prior VWAP ─────────────────────────────────────

    def read_cell(
        self,
        day_id: int,
        local_indices: ArrayLike,
        start_row: int,
        length: int,
        *,
        channels=None,
        out=None,
        pin: bool = False,
        share: bool = False,
    ) -> tuple[torch.Tensor, ReadStats]:
        """Read ``(K, length, C_out)`` float32 window directly from ``SeriesPack``."""
        d = int(day_id)
        start_row = int(start_row)
        length = int(length)
        rows = int(self.day_rows[d])
        if start_row < 0 or start_row + length > rows:
            raise ValueError(
                f"window [{start_row}, {start_row + length}) outside {rows}-row session of {self.dates[d]}"
            )
        series_ids = self.local_to_series_ids(d, local_indices)
        return self.pack.read(
            series_ids,
            start_row,
            length,
            channels=channels,
            out=out,
            pin=pin,
            share=share,
        )

    def window(
        self,
        day_id: int,
        local_indices: ArrayLike,
        start_row: int,
        length: int,
        *,
        channels=None,
        pin: bool = False,
        share: bool = False,
    ) -> np.ndarray:
        """``(K, C_out, length)`` float32 copy of ``length`` rows for ``local_indices``."""
        tensor, _ = self.read_cell(
            day_id,
            local_indices,
            start_row,
            length,
            channels=channels,
            pin=pin,
            share=share,
        )
        return np.ascontiguousarray(tensor.numpy().transpose(0, 2, 1))

    def prior_vwap(self, day_id: int, local_indices: ArrayLike, start_row: int) -> np.ndarray:
        """``(K,)`` float64 last traded VWAP strictly before ``start_row``.

        Uses the precomputed ``(N, A)`` ``prior_vwap.npy`` sidecar for O(1)
        anchor-aligned lookups and tiny gap reads (<= 299 rows) off-anchor.
        """
        d = int(day_id)
        idx = np.asarray(local_indices, dtype=np.int64)
        start_row = int(start_row)
        out = np.full(len(idx), np.nan, dtype=np.float64)
        vwap_col = self.schema.optional_index("vwap")
        if start_row <= 0 or vwap_col is None or len(idx) == 0:
            return out
        count_col = self.schema.optional_index("n_trades")
        if count_col is None:
            count_col = self.schema.optional_index("volume")
        sidecar = self._sidecar(d, PRIOR_VWAP, mmap=False)
        anchors_row = self.day_anchors_row(d)
        if sidecar is not None and len(anchors_row):
            a = int(np.searchsorted(anchors_row, start_row, side="right")) - 1
            if a >= 0:
                base = np.asarray(sidecar[idx, a], dtype=np.float64)
                anchor_r = int(anchors_row[a])
                if anchor_r == start_row:
                    return base
                gap_len = start_row - anchor_r
                cols = (
                    [vwap_col]
                    if (count_col is None or count_col == vwap_col)
                    else [count_col, vwap_col]
                )
                gap = self.window(d, idx, anchor_r, gap_len, channels=cols)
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
        cols = (
            [vwap_col]
            if (count_col is None or count_col == vwap_col)
            else [count_col, vwap_col]
        )
        win = self.window(d, idx, 0, start_row, channels=cols)
        if len(cols) == 2:
            vwap_w = win[:, 1, :]
            valid = np.isfinite(vwap_w) & (win[:, 0, :] > 0)
        else:
            vwap_w = win[:, 0, :]
            valid = np.isfinite(vwap_w)
        found = valid.any(axis=1)
        if found.any():
            last = start_row - 1 - np.argmax(valid[found, ::-1], axis=1)
            out[found] = vwap_w[found, last]
        return out

    # ── labels & objectives ──────────────────────────────────────────────────

    def objective_arrays(
        self,
        day_id: int,
        objective: Objective | None = None,
        *,
        persist: bool = False,
        cache_root=None,
    ) -> dict[str, np.ndarray]:
        """``raw``, ``zscore``, ``uniform``, ``rank`` (A, N, T, H) and ``count`` (A, T, H)."""
        d = int(day_id)
        resolved = (objective or self.default_objective).resolve(self.schema)
        if resolved.key == self.default_objective.key:
            out = {name: self._sidecar(d, f"targets_{name}.npy") for name in ("raw", *TRANSFORMS)}
            out["count"] = self._sidecar(d, "count.npy", mmap=False)
            return out
        cache_key = (d, resolved.key)
        base = self.day_dir(d) if cache_root is None else Path(cache_root) / self.dates[d]
        directory = base / OBJECTIVES / resolved.key
        if cache_key in self._objectives_cache:
            if persist and not (directory / "objective.json").is_file():
                self._write_objective(directory, resolved, self._objectives_cache[cache_key])
            return self._objectives_cache[cache_key]
        if (directory / "objective.json").is_file():
            out = {
                name: np.load(directory / f"targets_{name}.npy", mmap_mode="r", allow_pickle=False)
                for name in ("raw", *TRANSFORMS)
            }
            out["count"] = np.load(directory / "count.npy", allow_pickle=False)
        else:
            raw = self._objective_raw(d, resolved)
            out = {"raw": raw, **resolved.transform(raw)}
            if persist:
                self._write_objective(directory, resolved, out)
        self._objectives_cache[cache_key] = out
        return out

    def _objective_raw(self, day_id: int, objective: Objective) -> np.ndarray:
        d = int(day_id)
        n = self.day_n_tickers(d)
        rows = int(self.day_rows[d])
        first_rows = self.day_first_rows(d)
        anchors_row = self.day_anchors_row(d)
        s0 = int(self.series_start[d])
        out = np.full(
            (len(self.anchors), n, len(objective.types), len(objective.horizons)),
            np.nan,
            dtype=np.float32,
        )
        for i in range(n):
            first = int(first_rows[i])
            if rows - first < MIN_ROWS:
                continue
            tensor, _ = self.pack.read([s0 + i], first, rows - first)
            trimmed = tensor[0].numpy().astype(np.float64, copy=False)
            rel = anchors_row - first
            keep = (rel >= 0) & (rel < len(trimmed))
            if keep.any():
                out[keep, i] = objective.raw(
                    trimmed, rel[keep], schema=self.schema, timeline=self.timeline
                )
        return out

    @staticmethod
    def _write_objective(directory: Path, objective: Objective, arrays: dict) -> Path:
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

    def labels(
        self,
        day_id: int,
        anchor_tod: int,
        local_indices: ArrayLike,
        objective: Objective | None = None,
        *,
        transform: str = "uniform",
    ) -> np.ndarray:
        """``(K, n_labels)`` labels from the full cross-section, decoupled from batch size K."""
        resolved = (objective or self.default_objective).resolve(self.schema)
        arrays = self.objective_arrays(day_id, resolved)
        idx = np.asarray(local_indices, dtype=np.int64)
        ai = self._anchor_index.get(int(anchor_tod))
        n_labels = len(resolved.types) * len(resolved.horizons)
        out = np.full((len(idx), n_labels), np.nan, dtype=np.float32)
        if ai is None or len(idx) == 0:
            return out
        block = np.asarray(arrays[transform][ai, idx])
        out[:] = block.reshape(len(idx), n_labels)
        return out

    # ── market data & forward returns (sidecar-backed) ───────────────────────

    def market_at(self, day_id: int, anchor_tod: int, roles=None) -> np.ndarray:
        """``(len(roles), N_day)`` float64 values at ``anchor_tod``."""
        d = int(day_id)
        roles = tuple(self.schema.role_map) if roles is None else tuple(roles)
        columns = [self.schema.role_index(r) for r in roles]
        n = self.day_n_tickers(d)
        out = np.full((len(roles), n), np.nan, dtype=np.float64)
        if not columns or n == 0:
            return out
        ai = self._anchor_index.get(int(anchor_tod))
        sidecar = self._sidecar(d, ANCHORS_MARKET)
        if ai is not None and sidecar is not None:
            return np.asarray(sidecar[ai, :, columns], dtype=np.float64)
        row = self.anchor_row(d, anchor_tod)
        if (int(anchor_tod) - int(self.day_open_tod[d])) % self.bar_seconds or not 0 <= row < int(self.day_rows[d]):
            return out
        live = self.day_first_rows(d) <= row
        if live.any():
            live_idx = np.flatnonzero(live)
            block = self.window(d, live_idx, row, 1, channels=columns)[:, :, 0].astype(np.float64)
            out[:, live_idx] = block.T
        return out

    def market_data(
        self,
        day_ids: ArrayLike | None = None,
        *,
        anchors: ArrayLike | None = None,
        roles: tuple[str, ...] | None = None,
        lookback: int = 0,
        delay_seconds: int = DEFAULT_EXEC_DELAY_SECONDS,
        depth_seconds: int = DEFAULT_EXEC_DEPTH_SECONDS,
        industry_map: str | Path | IndustryLookup | None = None,
    ) -> MarketData:
        """Build :class:`MarketData` directly from the store's compact sidecars."""
        ids = list(range(self.num_days)) if day_ids is None else [int(i) for i in day_ids]
        if not ids:
            raise ValueError("no days selected")
        if lookback < 0 or lookback >= len(ids):
            raise ValueError(f"lookback {lookback} must leave at least one day of {len(ids)}")
        wanted = tuple(self.schema.role_map) if roles is None else tuple(roles)
        self.schema.require(*wanted, purpose="Market1TStore.market_data")
        quoted = self.schema.has("bid_price", "ask_price")
        sized = quoted and self.schema.has("bid_size", "ask_size")
        assets = np.asarray(sorted({t for d in ids for t in self.day_tickers(d)}))
        asset_of = {t: i for i, t in enumerate(assets.tolist())}

        if lookback:
            closes = np.full((len(ids), len(assets)), np.nan)
            dollars = np.full((len(ids), len(assets)), np.nan)
            for pos, d in enumerate(ids):
                cols = [asset_of[t] for t in self.day_tickers(d)]
                summary = self._sidecar(d, DAY_SUMMARY, mmap=False)
                assert summary is not None
                closes[pos, cols] = summary[:, 0]
                dollars[pos, cols] = summary[:, 1]
            adv, idio, mvol = trailing_from_days(closes, dollars, lookback)

        sidecar_delay = int(self.meta.get("exec_delay_seconds", DEFAULT_EXEC_DELAY_SECONDS))
        sidecar_depth = int(self.meta.get("exec_depth_seconds", DEFAULT_EXEC_DEPTH_SECONDS))
        quote_columns = [self.schema.role_index(r) for r in ("bid_price", "ask_price")] if quoted else []
        size_columns = [self.schema.role_index(r) for r in ("bid_size", "ask_size")] if sized else []

        labels, blocks = [], []
        extra = {
            name: []
            for name in (
                "exec_bid_price",
                "exec_ask_price",
                "book_bid_size",
                "book_ask_size",
                "adv",
                "idio_vol",
                "market_vol",
                "time_trend",
            )
        }
        for pos, d in enumerate(ids[lookback:], start=lookback):
            date = self.dates[d]
            grid = self.anchors if anchors is None else np.asarray(anchors, dtype=np.int64)
            cols = [asset_of[t] for t in self.day_tickers(d)]
            trend = float(months_since_1926(np.datetime64(date, "s"))[()])
            exec_sidecar = self._sidecar(d, ANCHORS_EXEC)
            use_exec_touch = exec_sidecar is not None and delay_seconds == sidecar_delay
            use_exec_depth = use_exec_touch and depth_seconds == sidecar_depth
            depth_rows = max(1, -(-depth_seconds // self.bar_seconds))
            n_day = self.day_n_tickers(d)
            all_idx = np.arange(n_day, dtype=np.int64)
            for anchor in grid:
                a_int = int(anchor)
                blk = np.full((len(wanted), len(assets)), np.nan)
                blk[:, cols] = self.market_at(d, a_int, wanted)
                blocks.append(blk)
                labels.append((date, a_int))
                for lst in extra.values():
                    lst.append(np.full(len(assets), np.nan))
                ai = self._anchor_index.get(a_int)
                arrival = -(-(a_int + delay_seconds - int(self.day_open_tod[d])) // self.bar_seconds)
                if quoted:
                    if use_exec_touch and ai is not None:
                        extra["exec_bid_price"][-1][cols] = exec_sidecar[ai, :, 0]
                        extra["exec_ask_price"][-1][cols] = exec_sidecar[ai, :, 1]
                        if sized and use_exec_depth:
                            extra["book_bid_size"][-1][cols] = exec_sidecar[ai, :, 2]
                            extra["book_ask_size"][-1][cols] = exec_sidecar[ai, :, 3]
                        elif sized and 0 <= arrival < int(self.day_rows[d]):
                            lo = max(arrival + 1 - depth_rows, 0)
                            hi = min(arrival + 1, int(self.day_rows[d]))
                            sz = self.window(d, all_idx, lo, hi - lo, channels=size_columns).astype(
                                np.float64
                            )
                            fin = np.isfinite(sz)
                            means = np.where(
                                fin.any(axis=2),
                                np.where(fin, sz, 0.0).sum(axis=2) / np.maximum(fin.sum(axis=2), 1),
                                np.nan,
                            )
                            extra["book_bid_size"][-1][cols] = means[:, 0]
                            extra["book_ask_size"][-1][cols] = means[:, 1]
                    elif 0 <= arrival < int(self.day_rows[d]):
                        live = self.day_first_rows(d) <= arrival
                        touch = self.window(d, all_idx, arrival, 1, channels=quote_columns)[:, :, 0].astype(
                            np.float64
                        )
                        touch[~live] = np.nan
                        extra["exec_bid_price"][-1][cols] = touch[:, 0]
                        extra["exec_ask_price"][-1][cols] = touch[:, 1]
                        if sized:
                            lo = max(arrival + 1 - depth_rows, 0)
                            hi = min(arrival + 1, int(self.day_rows[d]))
                            sz = self.window(d, all_idx, lo, hi - lo, channels=size_columns).astype(
                                np.float64
                            )
                            fin = np.isfinite(sz)
                            means = np.where(
                                fin.any(axis=2),
                                np.where(fin, sz, 0.0).sum(axis=2) / np.maximum(fin.sum(axis=2), 1),
                                np.nan,
                            )
                            extra["book_bid_size"][-1][cols] = means[:, 0]
                            extra["book_ask_size"][-1][cols] = means[:, 1]
                if lookback:
                    extra["adv"][-1][:] = adv[pos]
                    extra["idio_vol"][-1][:] = idio[pos]
                    extra["market_vol"][-1][:] = mvol[pos]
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
        if lookback:
            for name in ("adv", "idio_vol", "market_vol"):
                columns[name] = np.stack(extra[name])
        if industry_map is not None:
            columns["industry"] = industry_codes(industry_map, [d for d, _ in labels], assets)
        return MarketData(columns, decisions, assets)

    def forward_returns(
        self,
        day_ids: ArrayLike | None = None,
        objective: Objective | None = None,
        *,
        target_type: str = "return",
        transform: str = "raw",
        anchors: ArrayLike | None = None,
        persist: bool = False,
        cache_root=None,
    ) -> ForwardReturns:
        """Read one target family as :class:`ForwardReturns`."""
        ids = list(range(self.num_days)) if day_ids is None else [int(i) for i in day_ids]
        if not ids:
            raise ValueError("no days selected")
        resolved = (objective or self.default_objective).resolve(self.schema)
        if target_type not in resolved.types:
            raise ValueError(f"{target_type!r} is not among objective types {resolved.types}")
        if any(h <= 0 for h in resolved.horizons):
            raise ValueError("ForwardReturns horizons must be fixed positive durations")
        ti = resolved.types.index(target_type)
        assets = np.asarray(sorted({t for d in ids for t in self.day_tickers(d)}))
        asset_of = {t: i for i, t in enumerate(assets.tolist())}
        labels, blocks = [], []
        for d in ids:
            arrays = self.objective_arrays(d, resolved, persist=persist, cache_root=cache_root)
            values = np.asarray(arrays[transform], dtype=np.float64)
            grid = self.anchors if anchors is None else np.asarray(anchors, dtype=np.int64)
            cols = [asset_of[t] for t in self.day_tickers(d)]
            for anchor in grid:
                blk = np.full((len(assets), len(resolved.horizons)), np.nan)
                ai = self._anchor_index.get(int(anchor))
                if ai is not None:
                    blk[cols] = values[ai, :, ti, :]
                blocks.append(blk)
                labels.append((self.dates[d], int(anchor)))
        decisions = decision_labels([d for d, _ in labels], [a for _, a in labels])
        return ForwardReturns(np.stack(blocks), decisions, assets, np.asarray(resolved.horizons))

    def iter_day_records(self, day_id: int):
        """Yield dense record dicts for every ticker of ``day_id``."""
        d = int(day_id)
        date = self.dates[d]
        rows = int(self.day_rows[d])
        origin = int(self.day_origin[d])
        open_tod = int(self.day_open_tod[d])
        s0 = int(self.series_start[d])
        first_rows = self.day_first_rows(d)
        tickers = self.day_tickers(d)
        for i, ticker in enumerate(tickers):
            first = int(first_rows[i])
            tensor, _ = self.pack.read([s0 + i], first, rows - first)
            yield {
                "ticker": ticker,
                "date": date,
                "grid_start": int(origin + open_tod + first * self.bar_seconds),
                "features": np.ascontiguousarray(tensor[0].numpy()),
            }

    def iter_records(self):
        for d in range(self.num_days):
            yield from self.iter_day_records(d)
