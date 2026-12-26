"""The tables compiled for sharing between processes: costs, industries and quote tapes.

Each must read as its source does, pickle by path, never outlive its source,
and build once under concurrent cold starts.
"""

import datetime as dt
import os
import pickle
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from stable_finance.dataset.datasets.market1t import (
    EASTERN_TIME,
    IndustryLookup,
    industry_codes,
)
from stable_finance.dataset.datasets.wrds_costs import CostTable
from stable_finance.dataset.datasets.wrds_costs.build import build_year
from stable_finance.evaluation import DEFAULT_BACKTEST, QuoteTape
from stable_finance.evaluation.events import Trades, event_backtest

pd = pytest.importorskip("pandas")

T0 = 1_700_000_000
NOON = int(dt.datetime(2024, 3, 1, 12, tzinfo=EASTERN_TIME).timestamp())


@pytest.fixture(autouse=True)
def private_shared_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "sds"))


# ── costs ────────────────────────────────────────────────────────────────────


def _cost_year(root, effective):
    extract = pd.DataFrame(
        {
            "date": "2024-03-01",
            "ticker": ["BBB", "AAA", "CCC"],
            "quoted_pct": np.array([0.0010, 0.0020, 0.0030], np.float32),
            "eff_pct_dw": np.array([effective, 0.0010, np.nan], np.float32),
        }
    )
    (root / "x").mkdir(parents=True, exist_ok=True)
    extract.to_parquet(root / "x" / "spreads_2024.parquet")
    build_year(2024, root / "x", root / "t")
    return root / "t"


def _efq(table):
    return table.on_grid("efq", [NOON], ["AAA", "BBB"])[0].tolist()


def test_a_cost_table_pickles_by_path_with_the_same_answers(tmp_path):
    table = CostTable([2024], _cost_year(tmp_path, 0.0005), cache_dir=tmp_path / "c")
    restored = pickle.loads(pickle.dumps(table))
    for field in ("efq", "quoted_bp", "cost_bp"):
        grid = table.on_grid(field, [NOON, NOON + 60], ["CCC", "ZZZ", "AAA"])
        np.testing.assert_array_equal(
            restored.on_grid(field, [NOON, NOON + 60], ["CCC", "ZZZ", "AAA"]), grid
        )
        day = getattr(table, field)("2024-03-01", ["CCC", "ZZZ", "AAA"])
        np.testing.assert_array_equal(grid[1], day[0] if field == "efq" else day)


@pytest.mark.parametrize("explicit", [True, False])
def test_one_cache_dir_never_serves_another_rule_or_an_older_year(tmp_path, explicit):
    cache = {"cache_dir": tmp_path / "c"} if explicit else {}
    root = _cost_year(tmp_path, 0.0015)
    t_default = CostTable([2024], root, **cache)
    t_capped = CostTable([2024], root, cap=1.0, **cache)
    t_fill = CostTable([2024], root, fill=0.25, **cache)
    other_root = _cost_year(tmp_path / "other", 0.00075)
    t_other = CostTable([2024], other_root, **cache)

    assert _efq(t_default) == [0.5, 1.5]
    assert _efq(t_capped) == [0.5, 1.0]
    assert t_fill.efq("2024-03-01", ["CCC"])[0].tolist() == [0.25]
    assert _efq(t_other) == [0.5, 0.75]

    # Distinct rules / roots never evict each other, so pickling and reopening survive.
    for tbl, expected in (
        (t_default, [0.5, 1.5]),
        (t_capped, [0.5, 1.0]),
        (t_fill, [0.5, 1.5]),
        (t_other, [0.5, 0.75]),
    ):
        assert tbl.lookup_dir.is_dir()
        assert _efq(pickle.loads(pickle.dumps(tbl))) == expected
        assert _efq(CostTable.open(tbl.lookup_dir)) == expected

    # Rewriting the same source file evicts only the stale revision for that slot.
    old_default_dir = t_default.lookup_dir
    path = _cost_year(tmp_path, 0.0005) / "data" / "costs_2024.parquet"
    os.utime(path, ns=(1, 1))
    t_updated = CostTable([2024], root, **cache)
    assert _efq(t_updated) == [0.5, 0.5]
    assert not old_default_dir.exists()
    assert t_capped.lookup_dir.is_dir()
    assert t_other.lookup_dir.is_dir()
    assert _efq(pickle.loads(pickle.dumps(t_capped))) == [0.5, 1.0]
    assert _efq(pickle.loads(pickle.dumps(t_other))) == [0.5, 0.75]


# ── industries ───────────────────────────────────────────────────────────────


def _industry_map(path, code):
    rows = {"month": ["2023-01", "2023-01", "2023-02"], "ticker": ["A", "B", "A"]}
    codes = pd.array([code, None, 30], dtype="Int16")
    pd.DataFrame(rows | {"ff49": codes}).to_parquet(path, index=False)
    return path


def test_industry_codes_follow_the_parquet_past_a_stale_table_beside_it(tmp_path):
    query = (["2023-01-15", "2023-02-01", "2023-03-01"], ["A", "B", "Z"])
    nan = np.nan
    path = _industry_map(tmp_path / "map.parquet", 12)
    built = IndustryLookup.from_parquet(path, path.with_suffix(".lookup"))
    expected = [[12, nan, nan], [30, nan, nan], [nan, nan, nan]]
    for source in (path, built, built.root, pickle.loads(pickle.dumps(built))):
        np.testing.assert_array_equal(industry_codes(source, *query), expected)
    assert not list((tmp_path / "sds").rglob("vocab.json"))

    _industry_map(path, 7)
    os.utime(path, ns=(1, 1))
    for _ in range(2):
        assert industry_codes(path, *query)[0, 0] == 7
    assert industry_codes(built, *query)[0, 0] == 12


def test_two_codes_for_one_ticker_month_are_refused(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        IndustryLookup.write(tmp_path / "d", ["2023-01"] * 2, ["A", "A"], [12.0, 14.0])
    assert not (tmp_path / "d").exists()


def test_distinct_industry_parquets_coexist_while_rebuilds_evict_stale(tmp_path):
    from stable_finance.dataset.datasets.market1t.industry import _open

    query = (["2023-01-15", "2023-02-01"], ["A", "B"])
    path_a = _industry_map(tmp_path / "map_a.parquet", 12)
    path_b = _industry_map(tmp_path / "map_b.parquet", 25)

    idx_a = _open(path_a)
    idx_b = _open(path_b)
    assert idx_a.root.is_dir() and idx_b.root.is_dir()
    assert idx_a.root != idx_b.root
    assert pickle.loads(pickle.dumps(idx_a)).codes(*query)[0, 0] == 12.0
    assert pickle.loads(pickle.dumps(idx_b)).codes(*query)[0, 0] == 25.0

    # Rewriting map_a in place replaces map_a's stale cache dir without touching map_b.
    old_a_root = idx_a.root
    _industry_map(path_a, 9)
    os.utime(path_a, ns=(2, 2))
    idx_a_new = _open(path_a)
    assert idx_a_new.codes(*query)[0, 0] == 9.0
    assert not old_a_root.exists()
    assert idx_b.root.is_dir()
    assert pickle.loads(pickle.dumps(idx_b)).codes(*query)[0, 0] == 25.0


def test_industry_codes_build_once_under_concurrent_cold_starts(tmp_path, monkeypatch):
    """Many threads opening one parquet on a cold cache parse parquet once and never race."""
    import stable_finance.dataset.datasets.market1t.industry as ind_mod

    path = _industry_map(tmp_path / "map.parquet", 12)
    dates, assets = ["2023-01-15", "2023-02-01"], ["A", "B"]
    real_read = ind_mod._read_parquet_rows
    parses = 0
    lock = threading.Lock()

    def counted_read(p):
        nonlocal parses
        with lock:
            parses += 1
        return real_read(p)

    monkeypatch.setattr(ind_mod, "_read_parquet_rows", counted_read)
    barrier = threading.Barrier(8)

    def open_once(_):
        barrier.wait()
        return industry_codes(path, dates, assets)

    for _ in range(10):
        parses = 0
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(open_once, range(8)))
        assert parses == 1
        for res in results:
            assert res[0, 0] == 12.0 and res[1, 0] == 30.0
        shutil.rmtree(tmp_path / "sds", ignore_errors=True)


# ── quote tapes ──────────────────────────────────────────────────────────────

TAPE = {
    "ticker": np.array(["A", "A", "A", "A", "A", "B"]),
    "timestamp": T0 + np.array([100, 0, 0, 5, 105, 0]),
    "bid_price": np.array([109.0, 95.0, 99.0, 99.0, 109.0, 50.0]),
    "ask_price": np.array([111.0, 96.0, 101.0, 101.0, 111.0, 50.5]),
}


def test_a_tape_on_disk_reads_as_of_any_shape_of_times(tmp_path):
    tape = pickle.loads(pickle.dumps(QuoteTape.write(tmp_path / "tape", TAPE)))
    times = T0 + np.array([[100, -1, 5], [0, 50, 500]])
    for name in ("A", "B", "UNKNOWN"):
        bid, ask = tape.asof(name, times)
        group = np.full(times.shape, tape.vocab.encode(name))
        expected = tape.table.lookup_asof(group, times)
        np.testing.assert_array_equal(np.stack([bid, ask], axis=-1), expected)
    bid, ask = tape.asof("A", T0)
    assert (float(bid), float(ask)) == (99.0, 101.0)
    assert tape.asof("A", [])[0].shape == (0,)
    with pytest.raises(FileExistsError):
        QuoteTape.write(tmp_path / "tape", TAPE)


def test_an_event_backtest_is_the_same_from_a_table_or_a_tape(tmp_path):
    trades = Trades(["A"], [T0], [T0 + 100], [0.01])
    config = DEFAULT_BACKTEST.replace(cost_model="cross", efq=0.5)
    tape = QuoteTape.write(tmp_path / "tape", TAPE)
    from_table, from_tape = (
        event_backtest(trades, quotes, config=config).ledger for quotes in (TAPE, tape)
    )
    np.testing.assert_array_equal(from_tape.gross, from_table.gross)
    np.testing.assert_array_equal(from_tape.cost, from_table.cost)
