"""The Alpaca store: membership, restamping, resumable months, and the table it loads as."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from stable_finance.dataset.datasets.alpaca import (
    ALPACA_SCHEMA,
    BAR_COLUMNS,
    PARQUET_FILE,
    decision_times,
    load_month,
    members_on,
    month_members,
    parse_constituents,
    write_bars_parquet,
)
from stable_finance.dataset.datasets.alpaca.audit import audit, repair
from stable_finance.dataset.datasets.alpaca.download import (
    AlpacaClient,
    day_arrays,
    download_month,
)
from stable_finance.dataset.datasets.alpaca.spec import (
    ALPACA_HUB,
    EASTERN_TIME,
    default_root,
    session_epochs,
)
from stable_finance.evaluation.inputs import calendar_dates, evaluation_inputs

CSV = (
    "date,tickers\n"
    '2024-02-20,"AAA,BBB,OLD-199702"\n'
    '2024-03-11,"AAA,CCC"\n'
    '2024-04-01,"AAA,CCC,DDD"\n'
)

#: Two sessions, the second an early close.
SESSIONS = [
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


class FakeClient(AlpacaClient):
    """Serves one-minute bars every minute from 09:00 to 16:30 ET, in pages of 50.

    ``OLD`` is a ticker Alpaca only knows by today's mapping (``asof=None``).
    """

    def __init__(self):
        self.calls = []
        self.data_url = "fake"

    def calendar(self, start, end):
        return SESSIONS

    def get(self, url, params):
        self.calls.append(params)
        date = params["start"][:10]
        open_, _ = session_epochs(date, "09:00", "09:00")
        stamps = [open_ + 60 * k for k in range(450)]
        names = [
            t
            for t in params["symbols"].split(",")
            if t != "OLD" or params.get("asof") is None
        ]
        rows = [(s, t) for t in names for s in stamps]
        page = int(params["page_token"] or 0)
        chunk = rows[page * 50 : (page + 1) * 50]
        bars = {}
        for s, t in chunk:
            px = 100.0 + (s - open_) / 6000
            bars.setdefault(t, []).append(
                {
                    "t": dt.datetime.fromtimestamp(s, dt.UTC)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "o": px,
                    "h": px + 0.05,
                    "l": px - 0.05,
                    "c": px + 0.01,
                    "v": 1000,
                    "vw": px,
                    "n": 10,
                }
            )
        more = (page + 1) * 50 < len(rows)
        return {"bars": bars, "next_page_token": str(page + 1) if more else None}


def test_membership_is_every_snapshot_in_force_during_the_month():
    snapshots = parse_constituents(CSV)
    assert snapshots[0] == ("2024-02-20", ("AAA", "BBB", "OLD"))  # reuse suffix dropped
    members = month_members(snapshots, "2024-03")
    assert members == {
        "2024-02-20": ["AAA", "BBB", "OLD"],
        "2024-03-11": ["AAA", "CCC"],
    }
    assert members_on(members, "2024-03-08") == ["AAA", "BBB", "OLD"]
    assert members_on(members, "2024-03-29") == ["AAA", "CCC"]
    with pytest.raises(ValueError):
        month_members(snapshots, "2024-01")


def test_bars_are_stamped_at_their_end_and_kept_inside_the_session():
    open_, close = session_epochs("2024-03-07", "09:30", "16:00")
    stamp = lambda s: dt.datetime.fromtimestamp(s, dt.UTC).isoformat()
    bars = {
        "X": [
            {
                "t": stamp(open_ - 60),
                "o": 1,
                "h": 1,
                "l": 1,
                "c": 1,
                "v": 1,
                "vw": 1,
                "n": 1,
            },
            {
                "t": stamp(open_),
                "o": 2,
                "h": 2,
                "l": 2,
                "c": 2,
                "v": 1,
                "vw": 2,
                "n": 1,
            },
            {
                "t": stamp(close - 60),
                "o": 3,
                "h": 3,
                "l": 3,
                "c": 3,
                "v": 1,
                "vw": 3,
                "n": 1,
            },
        ]
    }
    out = day_arrays(bars, session=(open_, close), close=close, timeframe="1Min")
    assert out["timestamp"].tolist() == [open_ + 60, close]
    assert out["close"].tolist() == [2.0, 3.0]
    daily = day_arrays(
        {"X": bars["X"][:1]}, session=(open_, close), close=close, timeframe="1Day"
    )
    assert daily["timestamp"].tolist() == [close]


def test_a_month_downloads_resumes_and_loads_for_evaluation(tmp_path):
    client = FakeClient()
    snapshots = parse_constituents(CSV)
    meta = download_month(
        client,
        tmp_path,
        "2024-03",
        snapshots=snapshots,
        today=dt.date(2024, 4, 1),
        log=lambda *_: None,
    )
    assert meta["complete"] and meta["symbols"] == ["AAA", "BBB", "CCC", "OLD"]
    assert [d["rows"] for d in meta["days"]] == [
        4 * 390,
        4 * 210,
    ]  # early close kept short
    assert meta["asof"] == {"OLD": None}
    days = lambda calls: [c for c in calls if c["adjustment"] == "split"]
    assert {
        (c["start"][:10], c["asof"])
        for c in days(client.calls)
        if "OLD" in c["symbols"]
    } == {("2024-03-07", None), ("2024-03-11", None)}
    assert all(
        c["asof"] == c["start"][:10]
        for c in days(client.calls)
        if "OLD" not in c["symbols"]
    )

    # Only bars.parquet is kept; no permanent .npz files or .staging/.
    mdir = tmp_path / "2024/03"
    assert (mdir / PARQUET_FILE).is_file()
    assert not list(mdir.glob("*.npz"))
    assert not (mdir / ".staging").exists()

    # A finished month is not fetched again.
    n = len(client.calls)
    download_month(
        client,
        tmp_path,
        "2024-03",
        snapshots=snapshots,
        today=dt.date(2024, 4, 1),
        log=lambda *_: None,
    )
    assert len(client.calls) == n

    # An interrupted run (mid-month .staging/ present, no month.json) fetches
    # only the missing day and cleans up .staging/ on commit.
    full = pq.read_table(mdir / PARQUET_FILE)
    row_dates = calendar_dates(full.column("timestamp").to_numpy(), EASTERN_TIME)
    write_bars_parquet(
        mdir / ".staging" / "2024-03-07.parquet",
        full.filter(pa.array(row_dates == "2024-03-07")),
    )
    (mdir / "month.json").unlink()
    (mdir / PARQUET_FILE).unlink()
    download_month(
        client,
        tmp_path,
        "2024-03",
        snapshots=snapshots,
        today=dt.date(2024, 4, 1),
        log=lambda *_: None,
    )
    assert {c["start"][:10] for c in days(client.calls[n:])} == {"2024-03-11"}
    assert not (mdir / ".staging").exists()

    with pytest.raises(ValueError, match="downloaded with"):
        download_month(
            client,
            tmp_path,
            "2024-03",
            snapshots=snapshots,
            timeframe="5Min",
            today=dt.date(2024, 4, 1),
            log=lambda *_: None,
        )

    frame = load_month("2024-03", tmp_path)
    assert len(frame["timestamp"]) == 4 * 600
    order = np.lexsort((frame["timestamp"], frame["ticker"]))
    np.testing.assert_array_equal(order, np.arange(4 * 600))
    pit = load_month("2024-03", tmp_path, point_in_time=True)
    assert set(
        pit["ticker"][
            pit["timestamp"] > session_epochs("2024-03-11", "00:00", "00:00")[0]
        ]
    ) == {"AAA", "CCC"}

    decisions = decision_times("2024-03", tmp_path, 300, stop_before_close_seconds=900)
    assert decisions[0] == session_epochs("2024-03-07", "09:35", "09:35")[0]
    assert decisions.max() <= session_epochs("2024-03-11", "12:45", "12:45")[0]
    realized, _ = evaluation_inputs(
        frame, ALPACA_SCHEMA, decisions, [300, 900], spread_lookback=1800
    )
    assert realized.values.shape == (len(decisions), 4, 2)
    assert np.isfinite(realized.values).mean() > 0.9
    assert json.loads((mdir / "month.json").read_text())["complete"]


def test_the_default_root_is_alpaca_dir_else_the_hub(monkeypatch):
    monkeypatch.delenv("ALPACA_DIR", raising=False)
    assert default_root() == ALPACA_HUB
    monkeypatch.setenv("ALPACA_DIR", "/somewhere")
    assert default_root() == "/somewhere"


def _edit_parquet(root, date, change):
    path = root / "2024/03" / PARQUET_FILE
    table = pq.read_table(path)
    row_dates = calendar_dates(table.column("timestamp").to_numpy(), EASTERN_TIME)
    on_day = row_dates == date
    tickers = table.column("ticker").to_numpy(zero_copy_only=False).astype(str)
    cols = {
        "ticker": table.column("ticker"),
        "timestamp": table.column("timestamp"),
        **{c: table.column(c).to_numpy().copy() for c in BAR_COLUMNS},
    }
    for name, values in change(cols, on_day, tickers).items():
        cols[name] = values
    write_bars_parquet(path, pa.table(cols))


def test_audit_flags_a_mis_scaled_name_and_repair_restores_it(tmp_path):
    client = FakeClient()
    download_month(
        client,
        tmp_path,
        "2024-03",
        snapshots=parse_constituents(CSV),
        today=dt.date(2024, 4, 1),
        log=lambda *_: None,
    )
    good = load_month("2024-03", tmp_path, columns=("close",))["close"].copy()
    _edit_parquet(
        tmp_path,
        "2024-03-07",
        lambda cols, on_day, tickers: {
            c: np.where(on_day & (tickers == "AAA"), cols[c] * 3, cols[c])
            for c in ("open", "high", "low", "close", "vwap")
        },
    )

    bad = audit(client, tmp_path, log=lambda *_: None)
    assert list(bad) == ["AAA"] and bad["AAA"][0][0] == "2024-03-07"
    assert repair(client, tmp_path, bad, ["AAA"], log=lambda *_: None) == 1
    np.testing.assert_allclose(
        load_month("2024-03", tmp_path, columns=("close",))["close"], good
    )
    assert audit(client, tmp_path, log=lambda *_: None) == {}
    assert json.loads((tmp_path / "audit.json").read_text())["bad"] == {}


@pytest.fixture
def store(tmp_path):
    download_month(
        FakeClient(),
        tmp_path,
        "2024-03",
        snapshots=parse_constituents(CSV),
        today=dt.date(2024, 4, 1),
        log=lambda *_: None,
    )
    return tmp_path


def _assert_same(left, right):
    assert left.keys() == right.keys()
    for name, values in left.items():
        assert values.dtype == right[name].dtype, name
        np.testing.assert_array_equal(values, right[name])


@pytest.mark.parametrize("point_in_time", [False, True])
def test_legacy_npz_months_still_load_identically_to_parquet(store, point_in_time):
    options = {"point_in_time": point_in_time}
    whole = load_month("2024-03", store, **options)
    some = load_month(
        "2024-03", store, columns=("volume", "close", "volume"), **options
    )
    assert set(some) == {"timestamp", "ticker", "close", "volume"}

    # Build a read-only legacy .npz-only copy (no bars.parquet) and compare.
    mdir = store / "2024/03"
    meta = json.loads((mdir / "month.json").read_text())
    legacy_root = store / "legacy"
    legacy_mdir = legacy_root / "2024/03"
    legacy_mdir.mkdir(parents=True)
    row_dates = calendar_dates(whole["timestamp"], EASTERN_TIME)
    full = load_month("2024-03", store)
    full_dates = calendar_dates(full["timestamp"], EASTERN_TIME)
    legacy_days = []
    for day in meta["days"]:
        on_day = full_dates == day["date"]
        vocab, ids = np.unique(full["ticker"][on_day], return_inverse=True)
        fname = f"{day['date']}.npz"
        np.savez_compressed(
            legacy_mdir / fname,
            timestamp=full["timestamp"][on_day],
            ticker=ids.astype(np.int32),
            tickers=vocab,
            **{c: full[c][on_day] for c in BAR_COLUMNS},
        )
        legacy_days.append(day | {"file": fname})
    (legacy_mdir / "month.json").write_text(json.dumps(meta | {"days": legacy_days}))
    assert len(row_dates) == len(whole["timestamp"])

    _assert_same(load_month("2024-03", legacy_root, **options), whole)
    with pytest.raises(ValueError, match="unknown Alpaca bar columns"):
        load_month("2024-03", store, columns=("mid",))


def test_arrow_parquet_and_load_month_evaluate_the_same(store):
    decisions = decision_times("2024-03", store, 300, stop_before_close_seconds=900)
    table = pq.read_table(store / "2024/03" / PARQUET_FILE)
    from_numpy = evaluation_inputs(
        load_month("2024-03", store), ALPACA_SCHEMA, decisions, [300, 900]
    )
    from_arrow = evaluation_inputs(
        {name: table.column(name) for name in table.column_names},
        ALPACA_SCHEMA,
        decisions,
        [300, 900],
    )
    assert from_arrow[0].assets.tolist() == from_numpy[0].assets.tolist()
    np.testing.assert_array_equal(from_arrow[0].values, from_numpy[0].values)
    np.testing.assert_array_equal(from_arrow[1]["vwap"], from_numpy[1]["vwap"])


def test_volume_past_float32_integers_is_kept_exactly(store):
    exact = 2**24 + 1
    _edit_parquet(
        store,
        "2024-03-07",
        lambda cols, on_day, _: {
            c: np.where(on_day, float(exact), cols[c]) for c in ("volume", "n_trades")
        },
    )
    parquet = store / "2024/03" / PARQUET_FILE
    types = dict(zip(pq.read_schema(parquet).names, pq.read_schema(parquet).types))
    assert (
        types["volume"] == types["n_trades"] == "double" and types["close"] == "float"
    )
    frame = load_month("2024-03", store)
    assert frame["volume"].max() == frame["n_trades"].max() == exact


def test_repair_patches_parquet_atomically_on_fetch_failure(store):
    for date in ("2024-03-07", "2024-03-11"):
        _edit_parquet(
            store,
            date,
            lambda cols, on_day, _: {
                "close": np.where(on_day, cols["close"] * 3, cols["close"])
            },
        )
    parquet = store / "2024/03" / PARQUET_FILE
    before_bytes = parquet.read_bytes()
    bad = {"AAA": [("2024-03-07", 3.0), ("2024-03-11", 3.0)]}

    class Failing(FakeClient):
        def bars(self, *args, start, **kwargs):
            if start.startswith("2024-03-11"):
                raise ConnectionError
            return super().bars(*args, start=start, **kwargs)

    with pytest.raises(ConnectionError):
        repair(Failing(), store, bad, ["AAA"], log=lambda *_: None)
    assert parquet.read_bytes() == before_bytes

    assert repair(FakeClient(), store, bad, ["AAA"], log=lambda *_: None) == 2
    frame = load_month("2024-03", store, columns=("close",))
    assert frame["close"][frame["ticker"] == "AAA"].max() < 200
    assert frame["close"][frame["ticker"] == "CCC"].min() > 200
