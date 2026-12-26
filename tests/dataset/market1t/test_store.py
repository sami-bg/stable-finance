"""Stored days: many-day Market1TStore, legacy v1 DayRecord parity, and raw ingest."""

from __future__ import annotations

import gc
import json
import os
import pickle
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import torch
from helpers import IdentityStats, market1t_days, market1t_store
from stable_datasets.storage import SeriesPack
from stable_datasets.storage.sources import CachedSource, LocalSource

from stable_finance import forward_returns_from_days, market_from_days
from stable_finance.dataset import Objective, ViewSpec
from stable_finance.dataset.datasets.market1t import ingest
from stable_finance.dataset.datasets.market1t import store as store_module
from stable_finance.dataset.datasets.market1t.daystore import (
    DayArrays,
    DayRecord,
    decompress_day,
    write_objective,
)
from stable_finance.dataset.datasets.market1t.spec import MARKET_SCHEMA, month_dirs
from stable_finance.dataset.datasets.market1t.store import Market1TStore
from stable_finance.dataset.datasets.market1t.views import iter_month_panel
from stable_finance.dataset.datasets.market1t.views import (
    prior_vwap as last_vwap_before,
)

DATES = ("2023-01-03", "2023-01-04", "2023-01-05")
LATE = ("T01",)


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    return market1t_store(tmp_path_factory.mktemp("days"), DATES, 6, late=LATE)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    days = market1t_days(DATES, 6, late=LATE)
    return Market1TStore.write(tmp_path_factory.mktemp("store") / "2023" / "01", days)


@pytest.fixture(scope="module")
def compressed_v1(tmp_path_factory):
    out = market1t_store(
        tmp_path_factory.mktemp("v1_zst"), DATES, 6, late=LATE, compress=True
    )
    decompress_day(out[1])
    return out[1]


def same_market(a, b):
    np.testing.assert_array_equal(a.decisions, b.decisions)
    np.testing.assert_array_equal(a.assets, b.assets)
    assert set(a.columns) == set(b.columns)
    for name in a.columns:
        np.testing.assert_allclose(
            a.get(name), b.get(name), rtol=1e-12, equal_nan=True, err_msg=name
        )


class Reads:
    """Counts the reads a day makes of its pack, and the rows they decode."""

    def __init__(self, day, monkeypatch):
        self.calls = []
        read = day._read

        def counted(idx, starts, length, **options):
            self.calls.append((int(np.min(starts)), length))
            return read(idx, starts, length, **options)

        monkeypatch.setattr(day, "_read", counted)


# ── store layout ─────────────────────────────────────────────────────────────


def test_store_uses_single_record_index_and_inline_days_metadata(store):
    assert not (store.root / "days_index").exists()
    assert not (store.root / "meta_index").exists()
    assert (store.root / "pack").is_dir()
    meta = json.loads((store.root / "meta.json").read_text())
    assert len(meta["days"]) == len(DATES)
    assert [d["date"] for d in meta["days"]] == list(DATES)
    columns = store.pack.index.columns
    for col in ("day_id", "ticker_id", "first_row"):
        assert col in columns
        assert len(columns[col]) == store.num_series
    assert all(".stage." not in f and os.path.isfile(f) for f in store.pack.index.files)
    reopened_pack = SeriesPack.open(store.pack.index)
    assert reopened_pack.read([0], 0, 16)[0].shape == (1, 16, 9)


# ── reading a day ────────────────────────────────────────────────────────────


def test_every_kind_of_day_reads_the_same(paths, store, compressed_v1):
    record, zst, day = DayRecord(paths[1]), DayRecord(compressed_v1), store.day(1)
    idx = [4, 1]
    expect = record.features[idx][:, :, 6_001:6_513]
    for each in (record, zst, day):
        np.testing.assert_array_equal(each.window(idx, 6_001, 512), expect)
        np.testing.assert_array_equal(
            each.window(idx, [6_001, 6_003], 510, channels=[7, 0]),
            np.stack([expect[0][[7, 0], :510], expect[1][[7, 0], 2:]]),
        )
        out = torch.empty(2, 512, 9)
        assert each.read(idx, 6_001, 512, out=out)[0] is out
        np.testing.assert_array_equal(out.numpy().transpose(0, 2, 1), expect)
        for got, want in zip(each.iter_records(), record.iter_records()):
            assert got["ticker"] == want["ticker"]
            assert got["grid_start"] == want["grid_start"]
            np.testing.assert_array_equal(got["features"], want["features"])
        with pytest.raises(ValueError, match="outside"):
            each.window(idx, 23_000, 512)


def test_a_version_1_window_copies_only_the_window(paths):
    record = DayRecord(paths[1])
    taken = []

    class Recorder:
        def __init__(self, array):
            self.array = array

        def __getitem__(self, key):
            taken.append(self.array[key])
            return taken[-1]

    record._features = Recorder(record.features)
    record.window([0, 3, 5], 1_000, 64, channels=[0, 4])
    assert [t.size for t in taken] == [3 * 2 * 64]


def test_the_prior_vwap_is_the_last_traded_one_however_it_is_read(
    paths, store, compressed_v1
):
    record = DayRecord(paths[1])
    idx = np.arange(record.n_tickers)
    grids = record.features.astype(np.float64)
    for start in (0, 1, 299, 300, 437, 4_999, 5_001, 5_300, 9_123, 23_300):
        expect = [
            last_vwap_before(grids[i].T, start, schema=record.schema) for i in idx
        ]
        expect = np.array([np.nan if v is None else v for v in expect])
        for day in (record, DayRecord(compressed_v1), store.day(1)):
            np.testing.assert_array_equal(day.prior_vwap(idx, start), expect)
            cell = day.read_with_prior(idx, start, 64)
            np.testing.assert_array_equal(cell.prior_vwap, expect)
            np.testing.assert_array_equal(
                cell.window.numpy(), record.read(idx, start, 64)[0].numpy()
            )


def test_a_prior_vwap_older_than_the_lookback_is_still_found(paths):
    record = DayRecord(paths[1])
    features = record.features.copy()
    features[:, 8, 4_000:] = 0  # the last trade of the day is at row 3,999
    record._features = features
    got = record.prior_vwap(np.array([0, 2]), 20_000, lookback=100)
    np.testing.assert_array_equal(
        got[0], features[0, 1, np.flatnonzero(features[0, 8])[-1]]
    )
    assert np.isfinite(got).all()


def test_a_cell_off_the_anchor_grid_decodes_its_chunks_once(store, monkeypatch):
    day = store.day(0)
    reads = Reads(day, monkeypatch)
    cell = day.read_with_prior([0, 2], 6_137, 512)
    assert reads.calls == [(6_000, 137 + 512)]  # one read from the anchor before
    assert cell.lead == 137 and cell.window.shape == (2, 512, 9)
    out = torch.empty(2, 512, 9)
    into = day.read_with_prior([0, 2], 6_137, 512, out=out)
    assert into.window.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, cell.window, rtol=0, atol=0, equal_nan=True)
    np.testing.assert_array_equal(into.prior_vwap, cell.prior_vwap)
    reads.calls.clear()
    day.prior_vwap([0, 2], 6_000)
    assert not reads.calls  # on an anchor, nothing is decoded


# ── evaluation inputs ────────────────────────────────────────────────────────


def test_market_data_at_the_anchors_reads_no_pack(paths, store, monkeypatch):
    days = [store.day(i) for i in range(store.num_days)]
    reads = [Reads(d, monkeypatch) for d in days]
    market = store.market_data(lookback=1)
    assert not any(r.calls for r in reads)
    same_market(market, market_from_days(paths, lookback=1))
    returns = forward_returns_from_days(paths)
    np.testing.assert_array_equal(returns.values, store.forward_returns().values)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"lookback": 1, "delay_seconds": 5, "depth_seconds": 9},
        {"delay_seconds": 40, "window_seconds": 900},
        {"anchors": [-60, 0, 17, 5_000, 23_390, 23_500], "window_seconds": 60},
    ],
)
def test_market_data_is_the_same_from_every_layout(paths, store, options):
    """Legacy version-1 days have no anchor sidecars, so they compute them all."""
    market = market_from_days([store.day(0), store.day(1)], **options)
    same_market(market, market_from_days(paths[:2], **options))

    record = DayRecord(paths[1])
    f, bar_rows = record.features.astype(np.float64), record.rows
    delay = options.get("delay_seconds", 5)
    window = options.get("window_seconds")
    offset = len(market.decisions) - len(options.get("anchors", record.anchors))
    for a, anchor in enumerate(options.get("anchors", record.anchors)):
        ask = np.full(record.n_tickers, np.nan)
        if 0 <= anchor + delay < bar_rows:
            ask = f[:, 4, anchor + delay]
        np.testing.assert_array_equal(market.get("exec_ask_price")[offset + a], ask)
        if window:
            rows = f[:, 4, max(anchor + 1, 0) : max(anchor + 1 + window, 0)]
            best = np.fmin.reduce(rows, axis=1, initial=np.inf)
            np.testing.assert_array_equal(
                market.get("window_best_buy")[offset + a],
                np.where(np.isinf(best), np.nan, best),
            )


def test_racing_writers_of_one_objective_leave_one_whole_copy(paths, tmp_path):
    record = DayRecord(paths[0])
    objective = Objective(horizons=(900,)).resolve(record.schema)
    arrays = record.objective_arrays(objective)
    directory = record.objective_dir(objective, tmp_path)
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(lambda _: write_objective(directory, objective, arrays), range(32))
        )
    assert [p.name for p in directory.parent.iterdir()] == [directory.name]
    stored = DayRecord(paths[0]).objective_arrays(objective, cache_root=tmp_path)
    np.testing.assert_array_equal(stored["uniform"], arrays["uniform"])


# ── the many-day store ───────────────────────────────────────────────────────


@pytest.mark.parametrize("compression", ["zstd", "lz4", None])
def test_a_store_reads_through_any_source(tmp_path, compression):
    days = list(market1t_days(DATES[:2], 4))
    root = tmp_path / "store"
    Market1TStore.write(root, days, compression=compression)
    source = CachedSource(
        LocalSource([str(root / "pack" / f"{d.date}.bin") for d in days]),
        cache_dir=tmp_path / "cache",
        cache_limit="32MB",
        block_size="256KB",
    )
    for opened in (Market1TStore.open(root), Market1TStore.open(root, source=source)):
        got = opened.day(1).window([3, 0], 4_000, 512)
        np.testing.assert_array_equal(got, days[1].features[[3, 0], :, 4_000:4_512])


def test_stores_and_records_pickle_by_path(paths, store):
    warm = DayRecord(paths[0])
    assert warm.features.nbytes > 1e6 and store.day(0).prior_vwap([0], 437).size
    for day in (warm, store.day(0)):
        blob = pickle.dumps(day)
        assert len(blob) < 50_000
        np.testing.assert_array_equal(
            pickle.loads(blob).window([2], 100, 50), warm.window([2], 100, 50)
        )


def test_reading_every_day_holds_a_bounded_number_of_descriptors(store, monkeypatch):
    monkeypatch.setattr(store_module, "OPEN_DAYS", 1)
    reopened = Market1TStore.open(store.root)
    gc.collect()
    held = []
    for d in range(3):
        day = reopened.day(d)
        day.objective_arrays()
        day.market_at(300)
        assert day.anchors_exec is not None and reopened.day(d) is day
        del day
        held.append(len(os.listdir("/dev/fd")))
    assert held[0] == held[1] == held[2]


def test_evaluation_closes_the_days_it_has_read(paths):
    before = len(os.listdir("/dev/fd"))
    records = [DayRecord(p) for p in paths]
    market_from_days(records, lookback=1, window_seconds=60)
    forward_returns_from_days(records)
    assert len(os.listdir("/dev/fd")) <= before + 1


def test_the_writer_refuses_days_that_do_not_belong_together(tmp_path):
    a, b = market1t_days(DATES[:2], 3)
    write = lambda *days, **kw: Market1TStore.write(tmp_path / "s", days, **kw)
    with pytest.raises(ValueError, match="no days"):
        write()
    with pytest.raises(ValueError, match="date order"):
        write(b, a)
    (other,) = market1t_days(DATES[1:2], 3, objective=Objective(horizons=(600,)))
    with pytest.raises(ValueError, match="objective, horizons differ"):
        write(a, other)
    b.tickers[1] = b.tickers[0]
    with pytest.raises(ValueError, match="duplicate"):
        write(a, b)
    assert not any(tmp_path.iterdir())  # nothing half written

    write(a)
    with pytest.raises(FileExistsError):
        write(a)
    write(a, overwrite=True)
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "index.json").write_text("{}")
    with pytest.raises(FileExistsError, match="not a Market1TStore"):
        Market1TStore.write(tmp_path / "records", [a], overwrite=True)


def test_a_month_panel_reads_records_or_a_store_split_by_day(paths, store, tmp_path):
    view = ViewSpec(sequence_length=4, aggregation_seconds=(1, 1))
    root = paths[0].parents[2]
    assert month_dirs(root, "2023-01", "2023-01") == [("2023-01", paths[0].parent)]
    assert month_dirs(store.root.parents[1], "2023-01", "2023-01")
    empty = tmp_path / "2023" / "01"
    empty.mkdir(parents=True)
    (empty / "index.json").write_text('{"days": []}')
    assert month_dirs(tmp_path, "2023-01", "2023-01") == []

    def rows(month, **shard):
        batches = iter_month_panel(
            month, IdentityStats(), None, [3_600, 7_200], 5, view_spec=view, **shard
        )
        return [
            (o.date, o.ticker, o.anchor, o.view.sum()) for _, b in batches for o in b
        ]

    everything = rows(paths[0].parent)
    assert len(everything) == len(DATES) * (2 * 6 - 1)  # T01 starts after 3,600
    assert rows(store.root) == everything
    halves = [rows(store.root, shard_index=k, num_shards=2) for k in range(2)]
    assert sorted(halves[0] + halves[1]) == sorted(everything)
    assert {r[0] for r in halves[0]}.isdisjoint({r[0] for r in halves[1]})


# ── raw ingest ───────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    """Raw snapshots of the synthetic days: two partitions a day, rows shuffled."""
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    for day in market1t_days(DATES, 4, late=LATE):
        for part in range(2):
            frames = []
            for i in range(part, 4, 2):
                first = int(day.first_row[i])
                frame = pd.DataFrame(
                    day.features[i, :, first:].T, columns=list(MARKET_SCHEMA.columns)
                )
                stamps = day.origin + np.arange(first, day.rows, dtype=np.int64)
                frame["ts_interval"] = stamps * 1_000_000_000
                frame["ticker"] = day.tickers[i]
                frames.append(frame)
            frame = pd.concat(frames).iloc[rng.permutation(sum(map(len, frames)))]
            out = root / "2023" / "01" / day.date / f"partition={part}"
            out.mkdir(parents=True)
            frame.to_parquet(out / "0.parquet", index=False)
    return root


def test_a_period_is_converted_one_day_in_memory_at_a_time(raw, tmp_path, monkeypatch):
    alive, most = weakref.WeakSet(), []
    init = DayArrays.__post_init__

    def tracked(self):
        gc.collect()
        alive.add(self)
        most.append(len(alive))
        init(self)

    monkeypatch.setattr(DayArrays, "__post_init__", tracked)
    monkeypatch.setattr(DayArrays, "__hash__", object.__hash__)
    days, parts, series = ingest.discover_and_convert_period(
        raw, tmp_path, (2023, "01"), "mnth"
    )
    assert (days, parts, series) == (3, 6, 12)
    assert most == [1, 1, 1]
    assert ingest.already_sharded(tmp_path, "2023-01")
    assert not ingest.already_sharded(tmp_path, "2023-02")


def test_ingest_cli_writes_expected_days_and_skips_holidays(raw, tmp_path):
    holidays = tmp_path / "holidays.csv"
    holidays.write_text(f"date,status,start_time,end_time\n{DATES[2]},closed,,\n")
    ingest.main(
        [
            "--base-path",
            str(raw),
            "--output",
            str(tmp_path / "stores"),
            "--holiday-csv",
            str(holidays),
            "--start",
            "2023-01",
            "--end",
            "2023-01",
            "--n-writers",
            "1",
        ]
    )
    opened = Market1TStore.open(tmp_path / "stores" / "2023" / "01")
    assert opened.dates == DATES[:2]
    for source, day in zip(market1t_days(DATES[:2], 4, late=LATE), opened.days()):
        assert list(day.tickers) == source.tickers
        np.testing.assert_array_equal(day.first_row, source.first_row)
        np.testing.assert_array_equal(day.features, source.features)
        np.testing.assert_array_equal(day.targets_array("raw"), source.targets["raw"])


def test_an_infinite_value_stops_the_period(raw, tmp_path):
    day = raw / "2023" / "01" / DATES[0]
    frame = pd.read_parquet(day / "partition=0" / "0.parquet")
    frame.loc[7, MARKET_SCHEMA.columns[0]] = np.inf
    bad = tmp_path / "0.parquet"
    frame.to_parquet(bad, index=False)
    with pytest.raises(ValueError, match=f"inf in features for T0. on {DATES[0]}"):
        ingest.convert_period(tmp_path / "out", (2023, "01"), {DATES[0]: [(0, bad)]})
    assert not (tmp_path / "out" / "2023" / "01").exists()


def test_a_period_without_trades_writes_nothing(raw, tmp_path):
    nothing = {(d, p): set() for d in DATES for p in range(2)}
    assert (
        ingest.discover_and_convert_period(
            raw, tmp_path, (2023, "01"), "mnth", ticker_filter=nothing
        )[2]
        == 0
    )
    assert not any(tmp_path.iterdir())
