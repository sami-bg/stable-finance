"""Many trading days in one store: one chunk-compressed ``SeriesPack`` and one ticker vocabulary.

Layout under ``<root>/``:

    meta.json           schema, timeline, objective, anchors, types, horizons,
                        compression, chunk_len, exec_delay_seconds,
                        exec_depth_seconds, and ``days`` (one entry per trading
                        day: ``date``, ``date_int``, ``rows``, ``open_tod``,
                        ``origin``, ``series_start``, ``series_stop``)
    pack/               ``SeriesPack`` with one shard per trading day
                        (``YYYY-MM-DD.bin``), one series per ticker-day; its
                        ``_index/`` holds ``day_id``, ``ticker_id``, and
                        ``first_row`` alongside the pack's own columns
    tickers.vocab.json  ``Vocab`` of ticker strings <-> ``int32`` IDs
    days/<YYYY-MM-DD>/  the day's arrays at the anchors, targets and cached
                        objectives

:meth:`Market1TStore.day` is a day of it as a
:class:`~stable_finance.dataset.datasets.market1t.daystore.DayReader`, which
does all the reading; the pack's bytes may come from any ``stable_datasets``
source (``LocalSource``, ``ObjectSource``, ``CachedSource``).
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_datasets.storage import SeriesPack, Vocab
from stable_datasets.storage.record_index import atomic_publish_dir

from stable_finance.dataset.datasets.market1t.daystore import (
    DEFAULT_CHUNK_LEN,
    DEFAULT_COMPRESSION,
    PACK_DIR,
    DayArrays,
    DayReader,
    DayRecord,
    RecentCache,
    add_day,
    forward_returns_from_days,
    grid_metadata,
    market_from_days,
    month_records,
    pack_writer,
    save_day_arrays,
)
from stable_finance.dataset.datasets.market1t.spec import Timeline
from stable_finance.dataset.market import MarketData
from stable_finance.dataset.objective import Objective
from stable_finance.dataset.schema import FeatureSchema
from stable_finance.evaluation.returns.contract import ForwardReturns

STORE_VERSION = 1
# Days kept open by one store; each holds a few memmaps.
OPEN_DAYS = 32


def date_to_int(date: str) -> int:
    """``YYYY-MM-DD`` as the integer ``YYYYMMDD``."""
    return int(str(date)[:10].replace("-", ""))


def is_store(root: str | Path) -> bool:
    """Whether ``root`` holds a complete :class:`Market1TStore`."""
    root = Path(root)
    return (
        (root / PACK_DIR / "_index" / "meta.json").is_file()
        and (root / "meta.json").is_file()
        and (root / "tickers.vocab.json").is_file()
    )


class StoreDay(DayReader):
    """One day of a :class:`Market1TStore`, by :meth:`Market1TStore.day`."""

    def __init__(self, store: Market1TStore, day_id: int) -> None:
        super().__init__(store._objectives)
        self.store = store
        self.day_id = day_id
        self.date = store.dates[day_id]
        self.path = store.root / "days" / self.date
        self.meta = store.meta
        self.schema = store.schema
        self.timeline = store.timeline
        self.bar_seconds = store.bar_seconds
        self.anchors = store.anchors
        self.types = store.types
        self.horizons = store.horizons
        self.chunk_len = store.chunk_len
        self.rows = int(store.day_rows[day_id])
        self.open_tod = int(store.day_open_tod[day_id])
        self.origin = int(store.day_origin[day_id])
        self.first_row = store.day_first_rows(day_id)

    def __reduce__(self):
        return Market1TStore.day, (self.store, self.day_id)

    @property
    def tickers(self) -> np.ndarray:
        if "_tickers" not in self.__dict__:
            self._tickers = np.asarray(
                self.store.day_tickers(self.day_id), dtype=object
            )
        return self._tickers

    def _read(self, idx, starts, length, **options):
        series = self.store.local_to_series_ids(self.day_id, idx)
        return self.store.pack.read(series, starts, length, **options)


class Market1TStore:
    """The trading days of one ``root``, opened by :meth:`open`.

    Pickles by path: a loader worker reopens the store rather than receiving
    the arrays read from it.
    """

    def __init__(self, root: str | Path, pack: SeriesPack, meta: dict) -> None:
        self.root = Path(root)
        self.pack = pack
        self.meta = meta
        self.schema = FeatureSchema.from_dict(meta["schema"])
        self.columns: tuple[str, ...] = tuple(meta["columns"])
        self.timeline = Timeline.from_dict(meta["timeline"])
        self.bar_seconds: int = self.timeline.bar_seconds
        self.anchors = np.asarray(meta["anchors"], dtype=np.int64)
        self.types: tuple[str, ...] = tuple(meta["types"])
        self.horizons = np.asarray(meta["horizons"], dtype=np.int64)
        self.chunk_len = int(meta["chunk_len"])
        self.default_objective = Objective.from_dict(meta["objective"]).resolve(
            self.schema
        )

        self.vocab = Vocab.open(self.root / "tickers.vocab.json")
        days = meta["days"]
        self.dates: tuple[str, ...] = tuple(d["date"] for d in days)
        self.date_ints = np.array([d["date_int"] for d in days], dtype=np.int64)
        self.day_rows = np.array([d["rows"] for d in days], dtype=np.int32)
        self.day_open_tod = np.array([d["open_tod"] for d in days], dtype=np.int32)
        self.day_origin = np.array([d["origin"] for d in days], dtype=np.int64)
        self.series_start = np.array([d["series_start"] for d in days], dtype=np.int64)
        self.series_stop = np.array([d["series_stop"] for d in days], dtype=np.int64)

        series = pack.index.columns
        self.day_ids: np.ndarray = series["day_id"]
        self.ticker_ids: np.ndarray = series["ticker_id"]
        self.first_rows: np.ndarray = series["first_row"]

        self._date_to_id = {d: i for i, d in enumerate(self.dates)}
        self._days = RecentCache(OPEN_DAYS)
        self._objectives = RecentCache(8)

    def __getstate__(self) -> dict:
        return {"root": self.root, "pack": self.pack, "meta": self.meta}

    def __setstate__(self, state: dict) -> None:
        self.__init__(**state)

    # ── constructors ─────────────────────────────────────────────────────────

    @classmethod
    def open(
        cls, root: str | Path, *, source=None, store=None, storage_options=None
    ) -> Market1TStore:
        """Open the store at ``root``, its pack read as ``SeriesPack.open`` says."""
        path = Path(root)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("version") != STORE_VERSION:
            raise ValueError(
                f"{path}: store version {meta.get('version')} != {STORE_VERSION}"
            )
        pack = SeriesPack.open(
            path / PACK_DIR,
            source=source,
            store=store,
            storage_options=storage_options,
        )
        return cls(path, pack, meta)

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
        """Write ``days``, in date order, as one store.

        A day is a few GB, so ``days`` is best a generator: each is written
        and dropped before the next is asked for. The destination directory is
        only opened once the first day arrives and published atomically when
        the last day is in it. ``overwrite`` replaces a store, never a
        directory that holds something else.
        """
        dest = Path(root)
        if dest.exists() and any(dest.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{dest} already exists; pass overwrite=True")
            if not is_store(dest):
                raise FileExistsError(
                    f"{dest} is not a Market1TStore; not replacing it"
                )

        shared: dict = {}
        ids: dict[str, int] = {}  # ticker -> ID, in the order first seen
        day_entries: list[dict] = []
        ticker_ids: list[np.ndarray] = []
        first_rows: list[np.ndarray] = []
        offset = 0
        partial: Path | None = None
        writer = None
        try:
            for day in days:
                day.validate()
                grid = grid_metadata(day)
                if writer is None:
                    shared = grid
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    partial = (
                        dest.parent
                        / f".{dest.name}.stage.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                    )
                    partial.mkdir(parents=True)
                    writer = pack_writer(
                        partial,
                        day.schema,
                        compression=compression,
                        level=level,
                        chunk_len=chunk_len,
                    )
                differs = [k for k, v in grid.items() if v != shared[k]]
                if differs:
                    raise ValueError(
                        f"{day.date}: {', '.join(differs)} differ from "
                        f"{day_entries[0]['date']}"
                    )
                if day_entries and day.date <= day_entries[-1]["date"]:
                    raise ValueError(
                        f"days must be in date order; {day.date} follows "
                        f"{day_entries[-1]['date']}"
                    )
                add_day(writer, day)
                assert partial is not None
                directory = partial / "days" / day.date
                directory.mkdir(parents=True)
                save_day_arrays(directory, day)

                n = len(day.tickers)
                day_entries.append(
                    {
                        "date": day.date,
                        "date_int": date_to_int(day.date),
                        "rows": int(day.rows),
                        "open_tod": int(day.open_tod),
                        "origin": int(day.origin),
                        "series_start": offset,
                        "series_stop": offset + n,
                    }
                )
                offset += n
                ticker_ids.append(
                    np.array(
                        [ids.setdefault(t, len(ids)) for t in day.tickers],
                        dtype=np.int32,
                    )
                )
                first_rows.append(np.asarray(day.first_row, dtype=np.int32))
                del day
            if writer is None or partial is None:
                raise ValueError("no days to write")

            tickers = sorted(ids)
            Vocab.write(partial / "tickers.vocab.json", tickers)
            sorted_id = np.empty(len(ids), dtype=np.int32)
            sorted_id[[ids[t] for t in tickers]] = np.arange(len(ids))
            writer.finalize(
                extra_columns={
                    "day_id": np.repeat(
                        np.arange(len(day_entries), dtype=np.int32),
                        [len(i) for i in ticker_ids],
                    ),
                    "ticker_id": sorted_id[np.concatenate(ticker_ids)],
                    "first_row": np.concatenate(first_rows),
                }
            )
            meta = {
                "version": STORE_VERSION,
                "days": day_entries,
                "compression": compression,
                "chunk_len": int(chunk_len),
                **shared,
            }
            (partial / "meta.json").write_text(json.dumps(meta))
            atomic_publish_dir(partial, dest, overwrite=overwrite)
        finally:
            if partial is not None:
                shutil.rmtree(partial, ignore_errors=True)
        return cls.open(dest)

    # ── days ─────────────────────────────────────────────────────────────────

    @property
    def num_days(self) -> int:
        return len(self.dates)

    @property
    def num_series(self) -> int:
        return len(self.pack)

    def day_id(self, date: str) -> int:
        return self._date_to_id[str(date)[:10]]

    def day(self, day_id: int) -> StoreDay:
        """The reader of one day, kept open while recently used."""
        d = int(day_id)
        if not 0 <= d < self.num_days:
            raise IndexError(f"day {d} of a {self.num_days}-day store")
        day = self._days.get(d)
        if day is None:
            day = StoreDay(self, d)
            self._days.put(d, day)
        return day

    def days(self, day_ids: Iterable[int] | None = None) -> list[StoreDay]:
        """Readers of ``day_ids`` (default: every day), in the order given."""
        return [
            self.day(d) for d in (range(self.num_days) if day_ids is None else day_ids)
        ]

    def day_slice(self, day_id: int) -> slice:
        """The day's series in the pack."""
        d = int(day_id)
        return slice(int(self.series_start[d]), int(self.series_stop[d]))

    def day_first_rows(self, day_id: int) -> np.ndarray:
        return self.first_rows[self.day_slice(day_id)]

    def day_ticker_ids(self, day_id: int) -> np.ndarray:
        return self.ticker_ids[self.day_slice(day_id)]

    def day_tickers(self, day_id: int) -> list[str]:
        return list(self.vocab.decode(self.day_ticker_ids(day_id)))

    def local_to_series_ids(self, day_id: int, idx: ArrayLike) -> NDArray[np.int64]:
        """Pack rows of the day's tickers ``idx``."""
        return int(self.series_start[int(day_id)]) + np.asarray(idx, dtype=np.int64)

    # ── evaluation inputs ────────────────────────────────────────────────────

    def market_data(
        self, day_ids: Iterable[int] | None = None, **options
    ) -> MarketData:
        """:func:`~stable_finance.dataset.datasets.market1t.daystore.market_from_days`
        over ``day_ids`` (default: every day)."""
        return market_from_days(self.days(day_ids), **options)

    def forward_returns(
        self,
        day_ids: Iterable[int] | None = None,
        objective: Objective | None = None,
        **options,
    ) -> ForwardReturns:
        """:func:`~stable_finance.dataset.datasets.market1t.daystore.forward_returns_from_days`
        over ``day_ids`` (default: every day)."""
        return forward_returns_from_days(self.days(day_ids), objective, **options)

    def iter_records(self) -> Iterator[dict]:
        """A dense record of every ticker-day, by date."""
        for d in range(self.num_days):
            yield from self.day(d).iter_records()


def open_month(month_dir: str | Path) -> list[DayReader]:
    """The days of one month directory, whether a store or legacy v1 day records."""
    if is_store(month_dir):
        return list(Market1TStore.open(month_dir).days())
    return [DayRecord(path) for path in month_records(month_dir)]
