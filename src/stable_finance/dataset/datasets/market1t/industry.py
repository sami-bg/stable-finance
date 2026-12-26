"""The Fama-French 49 industry of each ticker in each month, as a shared lookup table.

``ingest.build_industry_map`` writes the map as a parquet file of ``(month,
ticker, ff49)`` rows. Joining it onto decisions reads a
:class:`~stable_datasets.storage.LookupTable` compiled from that file, which
every worker process maps rather than loads. The table records the size and
modification time of the parquet it came from, so one left behind by an older
map is rebuilt instead of read.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_datasets.storage import LookupTable, Vocab
from stable_datasets.storage.record_index import atomic_publish_dir

__all__ = ["IndustryLookup", "industry_codes"]


def _month_ordinal(month: str) -> int:
    return int(month[:4]) * 12 + int(month[5:7]) - 1


def _fingerprint(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}


def _read_parquet_rows(
    parquet: str | Path,
) -> tuple[list[str], NDArray[np.str_], list[float]]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["month", "ticker", "ff49"])
    months = table.column("month").to_pylist()
    tickers = np.asarray(table.column("ticker").to_pylist(), dtype=str)
    codes = [
        np.nan if v is None else float(v) for v in table.column("ff49").to_pylist()
    ]
    return months, tickers, codes


def _write_table(
    dest: Path,
    months: ArrayLike,
    tickers: ArrayLike,
    ff49: ArrayLike,
    *,
    overwrite: bool = False,
) -> LookupTable:
    tickers_arr = np.asarray(tickers, dtype=str)
    months_arr = np.asarray(months, dtype=str)
    vocab = Vocab(np.unique(tickers_arr).tolist())
    return LookupTable.write(
        dest,
        vocab.encode(tickers_arr),
        np.array([_month_ordinal(m) for m in months_arr.tolist()], dtype=np.int64),
        np.asarray(ff49, dtype=np.float64),
        duplicate="error",
        vocab=vocab,
        overwrite=overwrite,
    )


class IndustryLookup:
    """Monthly industry codes by ticker, memory-mapped and pickled by path."""

    def __init__(self, table: LookupTable) -> None:
        if table.vocab is None:
            raise ValueError(f"{table.root}: industry lookup table has no vocabulary")
        self.root = Path(table.root)
        self.table = table
        self.vocab = table.vocab

    @staticmethod
    def is_built(path: str | Path) -> bool:
        path = Path(path)
        return (path / "meta.json").is_file() and (path / "vocab.json").is_file()

    @classmethod
    def write(
        cls,
        out_dir: str | Path,
        months: ArrayLike,
        tickers: ArrayLike,
        ff49: ArrayLike,
        *,
        overwrite: bool = False,
        source: dict | None = None,
    ) -> IndustryLookup:
        """Build the table at ``out_dir``; a ticker with two codes in a month is refused.

        ``source`` identifies the file the rows came from (see :meth:`from_parquet`).
        """
        out = Path(out_dir)
        if source is None:
            return cls(_write_table(out, months, tickers, ff49, overwrite=overwrite))
        if out.exists() and not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite=True to replace it")
        out.parent.mkdir(parents=True, exist_ok=True)
        stage = out.parent / f".{out.name}.stage.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            _write_table(stage, months, tickers, ff49)
            (stage / "source.json").write_text(json.dumps(source))
            atomic_publish_dir(stage, out, overwrite=overwrite)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return cls.open(out)

    @classmethod
    def from_parquet(
        cls, parquet: str | Path, out_dir: str | Path, *, overwrite: bool = False
    ) -> IndustryLookup:
        """Compile ``ingest.build_industry_map``'s parquet; a null code is stored as NaN."""
        source = _fingerprint(Path(parquet))
        months, tickers, codes = _read_parquet_rows(parquet)
        return cls.write(
            out_dir, months, tickers, codes, overwrite=overwrite, source=source
        )

    @classmethod
    def open(cls, path: str | Path) -> IndustryLookup:
        return cls(LookupTable.open(path))

    def __reduce__(self):
        return IndustryLookup.open, (str(self.root),)

    def codes(self, dates: ArrayLike, assets: ArrayLike) -> NDArray[np.float64]:
        """``(len(dates), len(assets))`` code of each name in each date's month, else NaN."""
        months = [_month_ordinal(d) for d in np.asarray(dates, dtype=str).tolist()]
        ids = self.vocab.encode(np.asarray(assets, dtype=str), missing=-1)
        return self.table.lookup(
            ids[None, :], np.array(months, dtype=np.int64)[:, None], fill_value=np.nan
        )


def _built_from(lookup: Path, source: dict[str, int]) -> bool:
    if not IndustryLookup.is_built(lookup):
        return False
    try:
        return json.loads((lookup / "source.json").read_text()) == source
    except FileNotFoundError:
        return False


def _open(industry_map: str | Path | IndustryLookup) -> IndustryLookup:
    if isinstance(industry_map, IndustryLookup):
        return industry_map
    path = Path(industry_map)
    if IndustryLookup.is_built(path):
        return IndustryLookup.open(path)
    source = _fingerprint(path)
    beside = path.with_suffix(".lookup")
    if _built_from(beside, source):
        return IndustryLookup.open(beside)
    key = f"{path.resolve()}|{source['mtime_ns']}|{source['size']}"

    def _build(dest: Path) -> None:
        months, tickers, codes = _read_parquet_rows(path)
        _write_table(dest, months, tickers, codes)

    owner = f"market1t_industry:{path.resolve()}"
    return IndustryLookup(LookupTable.shared(key, _build, owner=owner))


def industry_codes(
    industry_map: str | Path | IndustryLookup, dates: ArrayLike, assets: ArrayLike
) -> NDArray[np.float64]:
    """``(len(dates), len(assets))`` industry code of each name in each date's month.

    ``industry_map`` is an :class:`IndustryLookup`, the directory of one, or
    the parquet ``ingest.build_industry_map`` writes: one row per (``month``
    YYYY-MM, ``ticker``) with its Fama-French 49 code ``ff49``. A parquet is
    compiled once under an exclusive lock into a node-shared lookup table and
    reused until it changes. A name the map does not list that month, or lists
    with a null code, is NaN.
    """
    return _open(industry_map).codes(dates, assets)
