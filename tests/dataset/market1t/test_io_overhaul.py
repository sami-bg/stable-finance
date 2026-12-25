"""Comprehensive unit & integration tests for the stable-datasets v2 I/O overhaul."""

from __future__ import annotations

import datetime as dt
import pickle

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from helpers import market1t_features, market1t_store
from stable_datasets.storage.sources import CachedSource, LocalSource

from stable_finance.dataset.characteristics import volatilities
from stable_finance.dataset.datasets.alpaca import (
    ALPACA_SCHEMA,
    BAR_COLUMNS,
    PARQUET_FILE,
    convert_month_to_parquet,
    decision_times,
    load_month,
    parse_constituents,
)
from stable_finance.dataset.datasets.alpaca.download import download_month
from stable_finance.dataset.datasets.market1t import (
    MARKET_SCHEMA,
    CounterRng,
    CrossSectionalCellSampler,
    DayRecord,
    FinancialViewReducer,
    IndustryLookup,
    Market1TStore,
    chronological_splits,
    industry_codes,
    read_and_reduce_cell,
)
from stable_finance.dataset.datasets.market1t.daystore import (
    _closes_and_dollars,
    build_day,
    market_from_days,
)
from stable_finance.dataset.datasets.market1t.spec import (
    EASTERN_TIME,
    timeline_bounds_est,
)
from stable_finance.dataset.datasets.market1t.views import (
    MarketPanel,
    PanelCache,
    PanelObservation,
    ViewMetadata,
    ViewSpec,
    build_cell_views,
    build_norm_groups,
    prior_vwaps,
    sparse_to_dense_grid,
)
from stable_finance.dataset.datasets.wrds_costs import (
    CostTable,
    decision_dates,
)
from stable_finance.dataset.datasets.wrds_costs.build import build_year
from stable_finance.dataset.objective import Objective
from stable_finance.evaluation.config import DEFAULT_BACKTEST
from stable_finance.evaluation.events import QuoteTape, Trades, event_backtest
from stable_finance.evaluation.inputs import evaluation_inputs

# ── helpers ──────────────────────────────────────────────────────────────────


def _build_synthetic_days(dates, n_tickers=24, *, seed=11, late=()):
    rng = np.random.default_rng(seed)
    tickers = [f"T{k:02d}" for k in range(n_tickers)]
    out = []
    for d, date in enumerate(dates):
        ts_open, ts_close = timeline_bounds_est(date)
        recs = []
        for k, ticker in enumerate(tickers):
            first = 5_000 if ticker in late else 0
            recs.append(
                {
                    "ticker": ticker,
                    "date": date,
                    "grid_start": ts_open + first,
                    "features": market1t_features(
                        rng, ts_close - ts_open - first, 25.0 + k + 0.5 * d
                    ),
                }
            )
        out.append(build_day(recs, date, None))
    return out


# ── 1. Tier 0: prior_vwaps, sidecars, int64 timestamps, PanelCache, align, volatilities ──


def test_prior_vwaps_no_read_amplification_and_sidecar_parity(tmp_path):
    """Direct slicing reads only (count, vwap) x window and matches precomputed sidecar bit-for-bit."""
    (day_path,) = market1t_store(
        tmp_path, ["2023-01-03"], n_tickers=10, seed=3, late=("T01",)
    )
    record = DayRecord(day_path)
    full_grid = record.features.copy()

    class _SliceRecorder:
        def __init__(self, arr):
            self._arr = arr
            self.slices = []

        def __getitem__(self, key):
            self.slices.append(key)
            return self._arr[key]

    idx = np.array([0, 1, 3, 7], dtype=np.int64)
    # Anchor-aligned row: precomputed sidecar needs zero 1 Hz grid access (grid=None).
    anchor_r = int(record.anchors_row[25])
    rec_grid = _SliceRecorder(full_grid)
    direct = prior_vwaps(rec_grid, idx, anchor_r, schema=record.schema)
    assert all(isinstance(k, tuple) and len(k) == 3 for k in rec_grid.slices)

    from_sidecar = prior_vwaps(
        None,
        idx,
        anchor_r,
        schema=record.schema,
        precomputed=record.prior_vwap_sidecar,
        anchors_row=record.anchors_row,
    )
    np.testing.assert_array_equal(from_sidecar, direct)
    np.testing.assert_array_equal(record.prior_vwap(idx, anchor_r), direct)

    # Off-anchor row: scans only [anchor_r, start_row) gap and matches full scan exactly.
    off_row = anchor_r + 137
    expected_off = prior_vwaps(full_grid, idx, off_row, schema=record.schema)
    rec_gap = _SliceRecorder(full_grid)
    fast_off = prior_vwaps(
        rec_gap,
        idx,
        off_row,
        schema=record.schema,
        precomputed=record.prior_vwap_sidecar,
        anchors_row=record.anchors_row,
    )
    np.testing.assert_array_equal(fast_off, expected_off)
    np.testing.assert_array_equal(record.prior_vwap(idx, off_row), expected_off)
    for key in rec_gap.slices:
        assert key[2] == slice(anchor_r, off_row)


def test_compact_sidecars_avoid_opening_1hz_pack(tmp_path):
    """Standard market_from_days and _closes_and_dollars never touch the 1 Hz SeriesPack."""
    paths = market1t_store(tmp_path, ["2023-01-03", "2023-01-04"], n_tickers=8, seed=5)
    records = [DayRecord(p) for p in paths]
    market = market_from_days(records, lookback=1)
    assert all(r._pack is None for r in records)
    assert all(r._features is None for r in records)

    # Verify exact parity with direct 1 Hz feature computation.
    closes_sidecar, dollars_sidecar = _closes_and_dollars(records[0])
    f = records[0].features.astype(np.float64)
    bid_col = records[0].schema.role_index("bid_price")
    ask_col = records[0].schema.role_index("ask_price")
    vol_col = records[0].schema.role_index("volume")
    vwap_col = records[0].schema.role_index("vwap")
    expected_close = 0.5 * (f[:, bid_col, -1] + f[:, ask_col, -1])
    expected_dollars = np.nan_to_num(f[:, vol_col] * f[:, vwap_col], nan=0.0).sum(
        axis=1
    )
    np.testing.assert_allclose(closes_sidecar, expected_close, rtol=1e-12)
    np.testing.assert_allclose(dollars_sidecar, expected_dollars, rtol=1e-12)
    assert market.level == "book"


def test_sparse_to_dense_grid_uses_int64_timestamps():
    ts = np.array([1_700_000_001, 1_700_000_003], dtype=np.int64)
    feats = np.ones((2, 9), dtype=np.float32)
    res = sparse_to_dense_grid(
        ts_sec=ts,
        features=feats,
        ts_open_sec=1_700_000_001,
        ts_close_sec=1_700_000_010,
        ffill_indices=MARKET_SCHEMA.forward_fill_indices,
        zerofill_indices=MARKET_SCHEMA.zero_fill_indices,
    )
    assert res is not None
    canonical, _ = res
    assert canonical.dtype == np.int64


def test_panel_cache_single_float32_conversion_and_vectorized_align(tmp_path):
    cache = PanelCache(tmp_path)
    key = {"hash": "test-panel-key", "model": "test", "v": 1}
    rng = np.random.default_rng(42)
    obs = []
    for d in ("2023-01-03", "2023-01-04"):
        for a in (300, 600):
            for t in ("AAA", "BBB", "CCC"):
                obs.append(
                    PanelObservation(
                        date=d,
                        ticker=t,
                        anchor=a,
                        view=rng.normal(size=(9, 8)).astype(np.float32),
                        metadata=ViewMetadata(
                            start_seconds=0.0,
                            end_seconds=8.0,
                            aggregation_seconds=1.0,
                            normalization_means=np.zeros(4, dtype=np.float64),
                            normalization_scales=np.ones(4, dtype=np.float64),
                        ),
                        target=np.array([0.1], dtype=np.float64),
                        raw_target=np.array([0.001], dtype=np.float64),
                        quote=np.array([10.0, 10.1, 100.0, 100.0], dtype=np.float64),
                    )
                )
    stacked = np.stack([o.view for o in obs])
    cache.build("2023-01", key, [(stacked, obs)])
    batches = list(cache.iter_batches("2023-01", key, batch_size=5))
    assert sum(len(b[1]) for b in batches) == len(obs)
    for batch_arr, batch_obs in batches:
        assert batch_arr.dtype == np.float32
        for k, item in enumerate(batch_obs):
            # View shares memory directly with the batch buffer (single float16 -> float32 cast).
            assert np.shares_memory(item.view, batch_arr)
            np.testing.assert_array_equal(item.view, batch_arr[k])

    cached = cache.load("2023-01", key)
    panel = MarketPanel(
        dates=cached.dates,
        anchors=cached.anchors,
        tickers=cached.tickers,
        quotes=cached.quotes,
        raw_targets=cached.raw_targets,
        month="2023-01",
    )
    idx = panel.align(
        ["2023-01-04", "2023-01-03", "2023-01-03", "2023-01-99"],
        [600, 300, 999, 300],
        ["BBB", "CCC", "AAA", "AAA"],
    )
    assert idx.tolist() == [10, 2, -1, -1]
    assert panel.align([], [], []).tolist() == []


def test_vectorized_volatilities_matches_nested_cov():
    rng = np.random.default_rng(99)
    n_days, n_assets = 45, 12
    ret = rng.normal(0.0, 0.02, size=(n_days, n_assets))
    ret[5:8, 2] = np.nan
    ret[:, 11] = np.nan
    days_arr = np.arange(1, n_days + 1, dtype=np.int64)
    ends_arr = days_arr * 86_400
    daily = []
    for j in range(n_assets):
        ok = np.isfinite(ret[:, j])
        daily.append((days_arr[ok], ends_arr[ok], ret[ok, j]))
    # Repeat decision timestamps across intraday decisions sharing one trading day.
    when = np.repeat(ends_arr, 3) + np.tile(
        np.array([60, 1800, 3600], dtype=np.int64), n_days
    )
    lookback = 25 * 86_400

    got_idio, got_mkt = volatilities(daily, when, lookback=lookback, min_days=15)

    # Brute-force reference using np.cov per (decision, asset).
    ref_idio = np.full_like(got_idio, np.nan)
    ref_mkt = np.full_like(got_mkt, np.nan)
    mkt_all = np.nanmean(ret, axis=1)
    scale = np.sqrt(252.0) * 100.0
    for t, w in enumerate(when):
        lo = int(np.searchsorted(ends_arr, w - lookback, side="right"))
        hi = int(np.searchsorted(ends_arr, w, side="right"))
        m = mkt_all[lo:hi]
        m_ok = np.isfinite(m)
        if m_ok.sum() >= 15:
            ref_mkt[t, :] = np.std(m[m_ok], ddof=1) * scale
        for j in range(n_assets):
            r = ret[lo:hi, j]
            ok = np.isfinite(r) & m_ok
            if ok.sum() < 15:
                continue
            cov = np.cov(r[ok], m[ok], ddof=1)
            beta = cov[0, 1] / max(cov[1, 1], 1e-30)
            resid = r[ok] - beta * m[ok]
            ref_idio[t, j] = np.std(resid, ddof=2) * scale

    np.testing.assert_allclose(got_mkt, ref_mkt, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        got_idio, ref_idio, rtol=1e-12, atol=1e-12, equal_nan=True
    )


# ── 2. Market1TStore: SeriesPack local + CachedSource + zstd/lz4/None ────────


@pytest.mark.parametrize("compression", ["zstd", "lz4", None])
def test_market1t_store_sharded_seriespack_and_cached_source(tmp_path, compression):
    dates = ("2023-01-03", "2023-01-04", "2023-01-05")
    day_arrays = _build_synthetic_days(dates, n_tickers=24, seed=13, late=("T02",))
    store_dir = tmp_path / f"store_{compression or 'raw'}"
    written = Market1TStore.write(
        store_dir,
        day_arrays,
        compression=compression,
        chunk_len=4096,
        overwrite=True,
    )
    assert written.num_days == 3
    assert written.num_series == 3 * 24
    # One shard per trading day inside pack/
    assert all((store_dir / "pack" / f"{d}.bin").is_file() for d in dates)

    # LocalSource read parity
    local_store = Market1TStore.open(store_dir)
    idx = np.array([0, 2, 10, 23], dtype=np.int64)
    w_local = local_store.window(1, idx, 6_000, 512)
    np.testing.assert_array_equal(w_local, day_arrays[1].features[idx, :, 6_000:6_512])

    # CachedSource wrapping LocalSource over the shard files
    shard_files = [str(store_dir / "pack" / f"{d}.bin") for d in dates]
    upstream = LocalSource(shard_files, max_open_files=2)
    cached_src = CachedSource(
        upstream,
        cache_dir=tmp_path / f"cache_{compression or 'raw'}",
        cache_limit="32MB",
        block_size="256KB",
    )
    cached_store = Market1TStore.open(store_dir, source=cached_src)
    w_cached, stats = cached_store.read_cell(1, idx, 6_000, 512)
    assert stats.bytes_read > 0
    np.testing.assert_array_equal(
        w_cached.numpy().transpose(0, 2, 1),
        day_arrays[1].features[idx, :, 6_000:6_512],
    )

    # Full-cross-section labels decoupled from batch size K
    anchor = int(local_store.anchors[20])
    small_batch = np.array([0, 3, 7], dtype=np.int64)
    labels = local_store.labels(0, anchor, small_batch, transform="uniform")
    full_uniform = local_store.objective_arrays(0)["uniform"][20]
    np.testing.assert_array_equal(labels, full_uniform[small_batch].reshape(3, -1))

    # Alternate objective caching + market_data / forward_returns
    alt = Objective(horizons=(900,), window_seconds=300)
    alt_arr = local_store.objective_arrays(0, alt, persist=True)
    reopened = Market1TStore.open(store_dir)
    alt_reloaded = reopened.objective_arrays(0, alt)
    np.testing.assert_array_equal(alt_reloaded["uniform"], alt_arr["uniform"])

    md = local_store.market_data(lookback=1)
    fr = local_store.forward_returns(day_ids=[1, 2])
    assert np.array_equal(md.decisions, fr.decisions)
    assert np.array_equal(md.assets, fr.assets)


# ── 3. CrossSectionalCellSampler ─────────────────────────────────────────────


def test_cross_sectional_cell_sampler_splits_feasibility_mixing_and_resume(tmp_path):
    dates = (
        "2023-01-03",
        "2023-01-04",
        "2023-01-05",
        "2023-01-06",
        "2023-01-09",
        "2023-01-10",
        "2023-01-11",
        "2023-01-12",
    )
    day_arrays = _build_synthetic_days(
        dates, n_tickers=24, seed=21, late=("T00", "T01")
    )
    store = Market1TStore.write(
        tmp_path / "store", day_arrays, compression="zstd", overwrite=True
    )

    # Chronological splits guardrails
    splits = chronological_splits(dates, train_end="2023-01-09", val_end="2023-01-10")
    assert splits == {
        "train": ("2023-01-03", "2023-01-09"),
        "val": ("2023-01-10", "2023-01-10"),
        "test": ("2023-01-11", "2023-01-12"),
    }
    with pytest.raises(ValueError, match="must precede"):
        chronological_splits(dates, train_end="2023-01-10", val_end="2023-01-09")

    # Train split strictly stays inside [train_start, train_end]
    train_start, train_end = splits["train"]
    sampler = CrossSectionalCellSampler(
        store,
        start_date=train_start,
        end_date=train_end,
        cells_per_day=6,
        k_stocks=8,
        cells_per_batch=4,
        view_spec=ViewSpec(sequence_length=16, aggregation_seconds=(1, 10)),
        seed=123,
    )
    batches = list(sampler.iter_batches())
    all_cells = [c for b in batches for c in b]
    assert len(all_cells) == 5 * 6

    # Check chronological bounds + strict first_row <= start_row guard on every single cell!
    for cell in all_cells:
        assert train_start <= cell.date <= train_end
        first_rows = store.day_first_rows(cell.day_id)
        assert np.all(first_rows[cell.local_indices] <= cell.draw.start_row)
        assert len(np.unique(cell.local_indices)) == len(cell.local_indices)

    # Distinct-date mixing: full batches of M=4 across 5 days have 4 distinct dates
    for batch in batches[:-1]:
        assert len(batch) == 4
        assert len({c.date for c in batch}) == 4

    # Deterministic mid-epoch checkpoint resume via state_dict / load_state_dict
    sampler_a = CrossSectionalCellSampler(
        store,
        start_date=train_start,
        end_date=train_end,
        cells_per_day=6,
        k_stocks=8,
        cells_per_batch=4,
        view_spec=ViewSpec(sequence_length=16, aggregation_seconds=(1, 10)),
        seed=123,
    )
    it = iter(sampler_a)
    first_half = [next(it) for _ in range(11)]
    ckpt = sampler_a.state_dict()
    second_half_continuous = list(it)

    sampler_b = CrossSectionalCellSampler(
        store,
        start_date=train_start,
        end_date=train_end,
        cells_per_day=6,
        k_stocks=8,
        cells_per_batch=4,
        view_spec=ViewSpec(sequence_length=16, aggregation_seconds=(1, 10)),
        seed=123,
    )
    sampler_b.load_state_dict(ckpt)
    second_half_resumed = list(sampler_b)

    assert len(first_half) + len(second_half_resumed) == len(all_cells)
    assert len(second_half_resumed) == len(second_half_continuous)
    for a, b in zip(second_half_continuous, second_half_resumed):
        assert a.day_id == b.day_id
        assert a.draw == b.draw
        assert a.position == b.position
        np.testing.assert_array_equal(a.local_indices, b.local_indices)
        np.testing.assert_array_equal(a.series_ids, b.series_ids)

    # Multi-rank DDP partitioning covers every slot disjointly
    r0 = list(
        CrossSectionalCellSampler(
            store,
            start_date=train_start,
            end_date=train_end,
            cells_per_day=4,
            k_stocks=6,
            cells_per_batch=2,
            seed=7,
            rank=0,
            world_size=2,
        )
    )
    r1 = list(
        CrossSectionalCellSampler(
            store,
            start_date=train_start,
            end_date=train_end,
            cells_per_day=4,
            k_stocks=6,
            cells_per_batch=2,
            seed=7,
            rank=1,
            world_size=2,
        )
    )
    assert len(r0) + len(r1) == 5 * 4

    # CounterRng determinism
    c1, c2 = CounterRng(99), CounterRng(99)
    np.testing.assert_array_equal(c1.rng(3, 42).random(10), c2.rng(3, 42).random(10))


# ── 4. PyTorch FinancialViewReducer ──────────────────────────────────────────


def test_financial_view_reducer_parity_and_nan_quote_semantics(tmp_path):
    dates = ("2023-01-03", "2023-01-04")
    day_arrays = _build_synthetic_days(dates, n_tickers=16, seed=31)
    store = Market1TStore.write(
        tmp_path / "store", day_arrays, compression="zstd", overwrite=True
    )

    sampler = CrossSectionalCellSampler(
        store,
        cells_per_day=4,
        k_stocks=8,
        cells_per_batch=2,
        view_spec=ViewSpec(sequence_length=16, aggregation_seconds=(1, 10)),
        seed=55,
    )
    groups = build_norm_groups(store.schema)
    reducer = FinancialViewReducer(
        schema=store.schema, groups=groups, device="cpu", out_dtype=torch.float64
    )

    for cell in list(sampler)[:4]:
        # Compare against NumPy reference build_cell_views
        reduced, stats = read_and_reduce_cell(store, cell, reducer, share=True)
        assert stats.bytes_read > 0
        raw_win = store.window(
            cell.day_id, cell.local_indices, cell.draw.start_row, cell.draw.window
        )
        prior = store.prior_vwap(cell.day_id, cell.local_indices, cell.draw.start_row)
        ref_views, ref_stats = build_cell_views(
            None,
            cell.local_indices,
            cell.draw,
            groups=groups,
            schema=store.schema,
            window=raw_win,
            prior=prior,
        )
        np.testing.assert_allclose(
            reduced.views.numpy(), ref_views, rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            reduced.normalization_means.numpy(),
            ref_stats[:, :, 0],
            rtol=1e-11,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            reduced.normalization_scales.numpy(),
            ref_stats[:, :, 1],
            rtol=1e-11,
            atol=1e-12,
        )
        assert reduced.quotes is not None
        assert torch.isfinite(reduced.quotes).all()

        # Reusable preallocated out buffer path produces identical result
        buf = torch.empty(
            (len(cell.local_indices), cell.draw.window, len(store.columns)),
            dtype=torch.float32,
        )
        reduced_buf, _ = read_and_reduce_cell(store, cell, reducer, out=buf)
        np.testing.assert_allclose(
            reduced_buf.views.numpy(), reduced.views.numpy(), rtol=1e-12, atol=1e-12
        )

    # Load-bearing NaN quote semantics: unquoted and crossed (ask < bid, bid <= 0) stay NaN!
    rng = np.random.default_rng(7)
    win = np.stack(
        [market1t_features(rng, 20, 50.0 + i) for i in range(4)], axis=0
    )  # (4, 20, 9)
    bid_col = MARKET_SCHEMA.role_index("bid_price")
    ask_col = MARKET_SCHEMA.role_index("ask_price")
    # Stock 0: unquoted NaN at final decision bar
    win[0, -2:, bid_col] = np.nan
    win[0, -2:, ask_col] = np.nan
    # Stock 1: crossed quote (ask < bid) at decision bar
    win[1, -2:, bid_col] = 52.0
    win[1, -2:, ask_col] = 51.0
    # Stock 2: non-positive bid at decision bar
    win[2, -2:, bid_col] = 0.0
    win[2, -2:, ask_col] = 53.0

    reduced_nan = reducer.reduce(
        win, factor=2, prior_vwap=np.full(4, 50.0), channel_first=False
    )
    quotes = reduced_nan.quotes.numpy()
    assert np.isnan(quotes[0, 0]) and np.isnan(quotes[0, 1])
    assert np.isnan(quotes[1, 0]) and np.isnan(quotes[1, 1])
    assert np.isnan(quotes[2, 0]) and np.isnan(quotes[2, 1])
    assert np.isfinite(quotes[3]).all()
    # Normalized views preserve load-bearing NaN at unquoted/crossed quote positions (never zero-filled!).
    v = reduced_nan.views.numpy()
    assert np.isnan(v[0, bid_col, -1]) and np.isnan(v[0, ask_col, -1])
    assert np.isnan(v[1, bid_col, -1]) and np.isnan(v[1, ask_col, -1])
    assert np.isnan(v[2, bid_col, -1]) and np.isnan(v[2, ask_col, -1])
    # Earlier finite bars still standardized cleanly using finite float64 stats.
    assert np.isfinite(v[0, bid_col, 0]) and np.isfinite(
        reduced_nan.normalization_means.numpy()[0, 0]
    )


# ── 5. Alpaca Monthly Float32 Parquet + Projection + evaluation_inputs ───────


def test_alpaca_monthly_parquet_projection_and_evaluation_inputs_parity(tmp_path):
    from stable_finance.dataset.datasets.alpaca.download import AlpacaClient
    from stable_finance.dataset.datasets.alpaca.spec import session_epochs

    csv_text = 'date,tickers\n2024-02-20,"AAA,BBB,OLD-199702"\n2024-03-11,"AAA,CCC"\n'
    sessions = [
        {
            "date": "2024-03-07",
            "open": "09:30",
            "close": "16:00",
            "session_open": "0400",
            "session_close": "2000",
        },
        {
            "date": "2024-03-11",
            "open": "09:30",
            "close": "13:00",
            "session_open": "0400",
            "session_close": "1700",
        },
    ]

    class _FakeClient(AlpacaClient):
        def __init__(self):
            self.data_url = "fake"

        def calendar(self, start, end):
            return sessions

        def get(self, url, params):
            date = params["start"][:10]
            open_, _ = session_epochs(date, "09:30", "09:30")
            stamps = [open_ + 60 * k for k in range(390)]
            names = [
                t
                for t in params["symbols"].split(",")
                if t != "OLD" or params.get("asof") is None
            ]
            bars = {}
            for t in names:
                bars[t] = [
                    {
                        "t": dt.datetime.fromtimestamp(s, dt.UTC)
                        .isoformat()
                        .replace("+00:00", "Z"),
                        "o": 100.0 + (s - open_) / 6000.0,
                        "h": 100.05 + (s - open_) / 6000.0,
                        "l": 99.95 + (s - open_) / 6000.0,
                        "c": 100.01 + (s - open_) / 6000.0,
                        "v": 1000.0,
                        "vw": 100.0 + (s - open_) / 6000.0,
                        "n": 10.0,
                    }
                    for s in stamps
                ]
            return {"bars": bars, "next_page_token": None}

    client = _FakeClient()
    download_month(
        client,
        tmp_path,
        "2024-03",
        snapshots=parse_constituents(csv_text),
        today=dt.date(2024, 4, 1),
        log=lambda *_: None,
    )
    pq_path = tmp_path / "2024" / "03" / PARQUET_FILE
    assert pq_path.is_file()

    # Check physical Parquet schema: dictionary<int32, string>, int64 timestamp, float32 bars
    schema = pq.read_schema(pq_path)
    assert pa.types.is_dictionary(schema.field("ticker").type)
    assert schema.field("ticker").type.index_type == pa.int32()
    assert schema.field("timestamp").type == pa.int64()
    for c in BAR_COLUMNS:
        assert schema.field(c).type == pa.float32()

    # Native column projection
    projected = load_month("2024-03", tmp_path, columns=("close", "volume"))
    assert set(projected) == {"timestamp", "ticker", "close", "volume"}
    assert projected["close"].dtype == np.float32

    # as_ids=True returns int32 IDs + sorted tickers vocab, matching string frame in evaluation_inputs
    frame_str = load_month("2024-03", tmp_path)
    frame_ids = load_month("2024-03", tmp_path, as_ids=True)
    assert frame_ids["ticker"].dtype == np.int32
    assert "tickers" in frame_ids

    decisions = decision_times("2024-03", tmp_path, 300, stop_before_close_seconds=900)
    r_str, m_str = evaluation_inputs(
        frame_str, ALPACA_SCHEMA, decisions, [300, 900], spread_lookback=1800
    )
    r_ids, m_ids = evaluation_inputs(
        frame_ids, ALPACA_SCHEMA, decisions, [300, 900], spread_lookback=1800
    )
    np.testing.assert_allclose(r_ids.values, r_str.values, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        m_ids.get("vwap"), m_str.get("vwap"), rtol=1e-12, equal_nan=True
    )

    # Also test PyArrow DictionaryArray directly in evaluation_inputs and unsorted frame parity
    pa_tbl = pq.read_table(pq_path)
    frame_arrow = {name: pa_tbl.column(name) for name in pa_tbl.column_names}
    r_arrow, _ = evaluation_inputs(frame_arrow, ALPACA_SCHEMA, decisions, [300, 900])
    np.testing.assert_allclose(r_arrow.values, r_str.values, rtol=1e-12, equal_nan=True)

    # Fallback to daily .npz when bars.parquet is absent, and conversion helper
    pit_pq = load_month("2024-03", tmp_path, point_in_time=True)
    pq_path.unlink()
    pit_npz = load_month("2024-03", tmp_path, point_in_time=True)
    np.testing.assert_array_equal(pit_npz["timestamp"], pit_pq["timestamp"])
    np.testing.assert_array_equal(pit_npz["ticker"], pit_pq["ticker"])
    np.testing.assert_allclose(pit_npz["close"], pit_pq["close"])

    rebuilt = convert_month_to_parquet(tmp_path, "2024-03")
    assert rebuilt == pq_path and pq_path.is_file()


# ── 6. LookupTable + Vocab: WRDS CostTable, FF49 IndustryLookup, QuoteTape ───


def test_wrds_cost_table_lookup_pickle_and_vectorized_decision_dates(tmp_path):
    import pandas as pd

    extract = pd.DataFrame(
        {
            "date": ["2024-03-01"] * 4 + ["2024-03-04"],
            "ticker": ["BBB", "AAA", "CCC", "DDD", "EEE"],
            "quoted_pct": np.array([0.0010, 0.0020, 0.0030, 0.60, 0.0040], np.float32),
            "eff_pct_dw": np.array([0.0035, 0.0010, np.nan, 0.30, 0.0020], np.float32),
        }
    )
    (tmp_path / "x").mkdir()
    extract.to_parquet(tmp_path / "x" / "spreads_2024.parquet")
    build_year(2024, tmp_path / "x", tmp_path / "t")

    table = CostTable([2024], tmp_path / "t", cache_dir=tmp_path / "lookup")
    # Pickles by path for MAP_SHARED worker sharing
    restored = pickle.loads(pickle.dumps(table))
    t0 = int(dt.datetime(2024, 3, 1, 10, 0, tzinfo=EASTERN_TIME).timestamp())
    t1 = int(dt.datetime(2024, 3, 4, 15, 30, tzinfo=EASTERN_TIME).timestamp())
    grid_orig = table.on_grid("cost_bp", [t0, t1], ["AAA", "BBB", "ZZZ"])
    grid_restored = restored.on_grid("cost_bp", [t0, t1], ["AAA", "BBB", "ZZZ"])
    np.testing.assert_allclose(grid_restored, grid_orig, equal_nan=True)

    # Vectorized decision_dates across DST spring-forward, fall-back, and UTC midnight boundary
    stamps = np.array(
        [
            int(dt.datetime(2024, 3, 1, 23, 59, tzinfo=EASTERN_TIME).timestamp()),
            int(dt.datetime(2024, 3, 2, 0, 1, tzinfo=EASTERN_TIME).timestamp()),
            int(dt.datetime(2024, 3, 10, 1, 30, tzinfo=EASTERN_TIME).timestamp()),
            int(dt.datetime(2024, 3, 10, 3, 30, tzinfo=EASTERN_TIME).timestamp()),
            int(dt.datetime(2024, 11, 3, 0, 30, tzinfo=EASTERN_TIME).timestamp()),
            int(dt.datetime(2024, 11, 3, 23, 30, tzinfo=EASTERN_TIME).timestamp()),
        ],
        dtype=np.int64,
    )
    got = decision_dates(stamps)
    expect = np.array(
        [
            dt.datetime.fromtimestamp(int(s), EASTERN_TIME).strftime("%Y-%m-%d")
            for s in stamps
        ]
    )
    np.testing.assert_array_equal(got, expect)


def test_industry_lookup_map_shared_and_duplicate_rejection(tmp_path):
    lookup_dir = tmp_path / "ff49_lookup"
    IndustryLookup.write(
        lookup_dir,
        months=["2023-01", "2023-01", "2023-02"],
        tickers=["AAA", "BBB", "AAA"],
        ff49=[12.0, 7.0, 30.0],
        overwrite=True,
    )
    codes = industry_codes(
        lookup_dir, ["2023-01-15", "2023-02-01", "2023-03-01"], ["AAA", "BBB", "ZZZ"]
    )
    np.testing.assert_array_equal(
        codes,
        np.array(
            [[12.0, 7.0, np.nan], [30.0, np.nan, np.nan], [np.nan, np.nan, np.nan]]
        ),
    )
    with pytest.raises(ValueError):
        IndustryLookup.write(
            tmp_path / "dup_lookup",
            months=["2023-01", "2023-01"],
            tickers=["AAA", "AAA"],
            ff49=[12.0, 14.0],
            overwrite=True,
        )


def test_quote_tape_lookup_asof_pickle_and_event_backtest_parity(tmp_path):
    t0 = 1_700_000_000
    # Unsorted input with duplicate timestamp (duplicate="last" keeps second quote).
    raw_tape = {
        "ticker": np.array(["A", "A", "A", "A", "A", "B"]),
        "timestamp": t0 + np.array([100, 0, 0, 5, 105, 0], dtype=np.int64),
        "bid_price": np.array([109.0, 95.0, 99.0, 99.0, 109.0, 50.0]),
        "ask_price": np.array([111.0, 96.0, 101.0, 101.0, 111.0, 50.5]),
    }
    qt = QuoteTape.write(tmp_path / "tape", raw_tape, overwrite=True)
    qt_restored = pickle.loads(pickle.dumps(qt))

    b, a = qt_restored.asof("A", np.array([t0 - 1, t0, t0 + 50, t0 + 100]))
    np.testing.assert_array_equal(b, [np.nan, 99.0, 99.0, 109.0])
    np.testing.assert_array_equal(a, [np.nan, 101.0, 101.0, 111.0])
    b_miss, a_miss = qt_restored.asof("UNKNOWN", np.array([t0]))
    assert np.isnan(b_miss[0]) and np.isnan(a_miss[0])

    # Parity with generic multi-group LookupTable.lookup_asof on identical queries.
    for ticker in ("A", "B", "UNKNOWN"):
        qs = np.array([t0 - 1, t0, t0 + 50, t0 + 105, t0 + 200], dtype=np.int64)
        ref = qt_restored.table.lookup_asof(
            np.full(
                len(qs), qt_restored.vocab.encode(ticker, missing=-1), dtype=np.int64
            ),
            qs,
            fill_value=np.nan,
        )
        b, a = qt_restored.asof(ticker, qs)
        np.testing.assert_array_equal(b, ref[..., 0], err_msg=ticker)
        np.testing.assert_array_equal(a, ref[..., 1], err_msg=ticker)

    b_empty, a_empty = qt_restored.asof("A", np.array([], dtype=np.int64))
    assert len(b_empty) == len(a_empty) == 0
    # Unsorted query timestamps must match per-key as-of semantics.
    unsorted = np.array([t0 + 100, t0 - 1, t0 + 5, t0], dtype=np.int64)
    b_u, a_u = qt_restored.asof("A", unsorted)
    ref_u = qt_restored.table.lookup_asof(
        np.full(len(unsorted), qt_restored.vocab.encode("A"), dtype=np.int64),
        unsorted,
        fill_value=np.nan,
    )
    np.testing.assert_array_equal(b_u, ref_u[..., 0])
    np.testing.assert_array_equal(a_u, ref_u[..., 1])

    trades = Trades(["A"], [t0], [t0 + 100], [0.01])
    cfg = DEFAULT_BACKTEST.replace(cost_model="cross", efq=0.5)
    res_dict = event_backtest(trades, raw_tape, config=cfg)
    res_tape = event_backtest(trades, qt_restored, config=cfg)
    np.testing.assert_allclose(res_tape.ledger.gross, res_dict.ledger.gross, rtol=1e-12)
    np.testing.assert_allclose(res_tape.ledger.cost, res_dict.ledger.cost, rtol=1e-12)
