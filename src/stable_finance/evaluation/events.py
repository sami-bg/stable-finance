"""Event-time trading: round trips at arbitrary times, scored by the same harness.

As-of quote lookups are backed by ``stable_datasets.storage.LookupTable`` +
``Vocab`` (``MAP_SHARED`` read-only mmap shared across DataLoader workers).
"""

from __future__ import annotations

import datetime as dt
import heapq
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import ArrayLike, NDArray
from stable_datasets.storage import LookupTable, Vocab

from stable_finance.dataset.anchors import TO_CLOSE
from stable_finance.dataset.market import MarketData
from stable_finance.evaluation.backtest import BacktestReport, run_backtest
from stable_finance.evaluation.config import DEFAULT_BACKTEST, BacktestConfig
from stable_finance.evaluation.execution import _efq_array, fee_cost, fill_path
from stable_finance.evaluation.inputs import epoch_seconds
from stable_finance.evaluation.portfolio.contract import PortfolioWeights
from stable_finance.evaluation.returns.contract import ForwardReturns
from stable_finance.evaluation.scoring.pnl import positions_from_fills

__all__ = [
    "EventLedger",
    "EventResult",
    "QuoteTape",
    "Trades",
    "event_backtest",
    "event_inputs",
]


@dataclass(frozen=True)
class Trades:
    """Round trips: ``size`` (signed, a fraction of equity) of ``assets`` from ``entry`` to ``exit``."""

    assets: NDArray
    entry: NDArray[np.int64]
    exit: NDArray[np.int64]
    size: NDArray[np.float64]
    exit_price: NDArray[np.float64] | None = None
    efq: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        assets = np.asarray(self.assets).astype(str)
        entry, exit_ = epoch_seconds(self.entry), epoch_seconds(self.exit)
        size = np.asarray(self.size, dtype=np.float64)
        n = len(assets)
        if assets.ndim != 1 or not n:
            raise ValueError("trades need a non-empty 1-D array of assets")
        for name, value in (("entry", entry), ("exit", exit_), ("size", size)):
            if value.shape != (n,):
                raise ValueError(f"{name} must have one value per trade, shape ({n},)")
        if not np.isfinite(size).all():
            raise ValueError("size must be finite")
        if (exit_ <= entry).any():
            raise ValueError("every trade must exit after it enters")
        price = None
        if self.exit_price is not None:
            price = np.asarray(self.exit_price, dtype=np.float64)
            if price.shape != (n,) or (np.isfinite(price) & (price <= 0)).any():
                raise ValueError(
                    "exit_price must be one positive price (or NaN) per trade"
                )
        efq = None if self.efq is None else _efq_array(self.efq)
        if efq is not None and efq.shape != (n,):
            raise ValueError("efq must be one value per trade")
        for name, value in (
            ("assets", assets),
            ("entry", entry),
            ("exit", exit_),
            ("size", size),
            ("exit_price", price),
            ("efq", efq),
        ):
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return len(self.assets)


@dataclass(frozen=True)
class EventLedger:
    """Per trade, in the order given: where it filled and what it earned, as returns on equity."""

    slot: NDArray[np.int64]
    entry_fill_time: NDArray[np.int64]  # -1 where the entry never filled
    exit_fill_time: NDArray[np.int64]  # -1 where the exit never filled (still open)
    entry_price: NDArray[np.float64]
    exit_price: NDArray[np.float64]
    gross: NDArray[np.float64]
    cost: NDArray[np.float64]

    @property
    def net(self) -> NDArray[np.float64]:
        return self.gross - self.cost


@dataclass(frozen=True)
class EventResult:
    report: BacktestReport
    ledger: EventLedger


def _quoted(bid, ask):
    return np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask >= bid)


class QuoteTape:
    """Persistent ``MAP_SHARED`` quote tape backed by ``LookupTable`` + ``Vocab``.

    Supports O(log N) vectorized as-of lookups (last quote at or before ``t``)
    and pickles by directory path so DataLoader workers share read-only mmap pages.
    """

    def __init__(self, root: str | Path, vocab: Vocab, table: LookupTable) -> None:
        self.root = Path(root)
        self.vocab = vocab
        self.table = table

    @classmethod
    def write(
        cls,
        out_dir: str | Path,
        frame: Mapping,
        *,
        time: str = "timestamp",
        asset: str = "ticker",
        bid: str = "bid_price",
        ask: str = "ask_price",
        overwrite: bool = False,
    ) -> QuoteTape:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamps = epoch_seconds(frame[time]).astype(np.int64, copy=False)
        names = np.asarray(frame[asset], dtype=str)
        bid_arr = np.asarray(frame[bid], dtype=np.float64)
        ask_arr = np.asarray(frame[ask], dtype=np.float64)

        unique_names = sorted(set(names.tolist()))
        vocab = Vocab.write(
            out / "tickers.vocab.json", unique_names, overwrite=overwrite
        )
        group_ids = (
            vocab.encode(names).astype(np.int32)
            if len(names)
            else np.empty(0, dtype=np.int32)
        )
        values = (
            np.column_stack([bid_arr, ask_arr])
            if len(stamps)
            else np.empty((0, 2), dtype=np.float64)
        )
        table = LookupTable.write(
            out / "table",
            group_ids,
            stamps,
            values,
            dtype=np.float64,
            duplicate="last",
            overwrite=overwrite,
        )
        return cls(out, vocab, table)

    @classmethod
    def open(cls, path: str | Path) -> QuoteTape:
        root = Path(path)
        vocab = Vocab.open(root / "tickers.vocab.json")
        table = LookupTable.open(root / "table")
        return cls(root, vocab, table)

    def __reduce__(self):
        return (QuoteTape.open, (str(self.root),))

    def asof(
        self, name: str, times: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(bid, ask)`` as of each timestamp in ``times`` for ``name``."""
        t = np.asarray(times, dtype=np.int64)
        if not len(t):
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        gid = int(self.vocab.encode(str(name), missing=-1))
        if gid < 0:
            nan = np.full(t.shape, np.nan, dtype=np.float64)
            return nan, nan.copy()

        table = self.table
        g_pos = int(np.searchsorted(table.groups, gid))
        if g_pos >= table.num_groups or int(table.groups[g_pos]) != gid:
            nan = np.full(t.shape, np.nan, dtype=np.float64)
            return nan, nan.copy()

        lo = int(table._starts[g_pos])
        hi = int(table._stops[g_pos])
        if lo >= hi:
            nan = np.full(t.shape, np.nan, dtype=np.float64)
            return nan, nan.copy()

        keys = table._keys[lo:hi]
        rel = np.searchsorted(keys, t, side="right") - 1
        out = np.full((len(t), 2), np.nan, dtype=np.float64)
        hit = rel >= 0
        if hit.any():
            out[hit] = table._values[lo + rel[hit]]
        return out[:, 0], out[:, 1]


class _Tape:
    """Quotes by asset backed by ``LookupTable`` + ``Vocab`` as-of lookup."""

    def __init__(
        self, frame: Mapping | QuoteTape, time: str, asset: str, bid: str, ask: str
    ):
        self._tmpdir: str | None = None
        if isinstance(frame, QuoteTape):
            self._tape = frame
        else:
            self._tmpdir = tempfile.mkdtemp(prefix="stable_finance_tape_")
            self._tape = QuoteTape.write(
                self._tmpdir,
                frame,
                time=time,
                asset=asset,
                bid=bid,
                ask=ask,
                overwrite=True,
            )

    def asof(self, name: str, times: NDArray[np.int64]):
        return self._tape.asof(name, times)

    def close(self) -> None:
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def __del__(self) -> None:
        self.close()


def _slots(start: NDArray[np.int64], end: NDArray[np.int64]) -> NDArray[np.int64]:
    """Column per trade over decision indices [start, end]; a column is reused only after its trade's end."""
    slot = np.empty(len(start), np.int64)
    free: list[int] = []
    busy: list[tuple[int, int]] = []
    n = 0
    for i in np.argsort(start, kind="stable"):
        while busy and busy[0][0] < start[i]:
            heapq.heappush(free, heapq.heappop(busy)[1])
        if free:
            slot[i] = heapq.heappop(free)
        else:
            slot[i], n = n, n + 1
        heapq.heappush(busy, (int(end[i]), int(slot[i])))
    return slot


def _days(decisions: NDArray[np.int64], timezone: str) -> NDArray[np.str_]:
    zone = ZoneInfo(timezone)
    sec = np.asarray(decisions, dtype=np.int64)
    if sec.size == 0:
        return np.empty(sec.shape, dtype="U10")
    hours = np.floor_divide(sec.ravel(), 3600)
    unique_hours, inv = np.unique(hours, return_inverse=True)
    hour_dates = np.array(
        [
            dt.datetime.fromtimestamp(int(h) * 3600, zone).strftime("%Y-%m-%d")
            for h in unique_hours.tolist()
        ],
        dtype="U10",
    )
    return hour_dates[inv].reshape(sec.shape)


def event_inputs(
    trades: Trades,
    tape: Mapping | QuoteTape,
    *,
    time: str = "timestamp",
    asset: str = "ticker",
    bid: str = "bid_price",
    ask: str = "ask_price",
    delay_seconds: int = 5,
    max_exit_wait: int = 1_000_000,
):
    """The grid an event backtest runs on: ``(weights, realized, market, slot, entry_idx, exit_idx, efq)``."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")
    reader = _Tape(tape, time, asset, bid, ask)
    try:
        auction = (
            np.isfinite(trades.exit_price)
            if trades.exit_price is not None
            else np.zeros(len(trades), bool)
        )
        decisions = np.unique(np.r_[trades.entry, trades.exit])
        a = np.searchsorted(decisions, trades.entry)
        b = np.searchsorted(decisions, trades.exit)
        stuck = ~auction.copy()
        for i in np.flatnonzero(~auction):
            js = np.arange(b[i], len(decisions))
            js = js[decisions[js] <= trades.exit[i] + max_exit_wait]
            xb, xa = reader.asof(trades.assets[i], decisions[js] + delay_seconds)
            mb, ma = reader.asof(trades.assets[i], decisions[js])
            ok = np.flatnonzero(_quoted(xb, xa) & _quoted(mb, ma))
            if len(ok):
                b[i], stuck[i] = js[ok[0]], False
        slot = _slots(a, np.where(stuck, len(decisions), b))
        n_d, n_a = len(decisions), int(slot.max()) + 1
        cols = {
            q: np.full((n_d, n_a), np.nan)
            for q in ("bid_price", "ask_price", "exec_bid_price", "exec_ask_price")
        }
        weights, realized = np.zeros((n_d, n_a)), np.full((n_d, n_a), np.nan)
        efq = None if trades.efq is None else np.zeros((n_d, n_a))
        for i in range(len(trades)):
            s, js = slot[i], np.arange(a[i], b[i] + 1)
            qb, qa = reader.asof(trades.assets[i], decisions[js])
            xb, xa = reader.asof(trades.assets[i], decisions[js] + delay_seconds)
            if auction[i]:
                qb[-1] = qa[-1] = xb[-1] = xa[-1] = trades.exit_price[i]
            cols["bid_price"][js, s], cols["ask_price"][js, s] = qb, qa
            cols["exec_bid_price"][js, s], cols["exec_ask_price"][js, s] = xb, xa
            mid = np.where(_quoted(qb, qa), (qb + qa) / 2, np.nan)
            good = np.flatnonzero(np.isfinite(mid))
            if len(good):
                last = np.maximum.accumulate(
                    np.where(np.isfinite(mid), np.arange(len(mid)), -1)
                )
                mid = np.where(last >= 0, mid[np.maximum(last, 0)], np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                realized[js[:-1], s] = mid[1:] / mid[:-1] - 1
            weights[a[i] : b[i], s] = trades.size[i]
            if efq is not None:
                efq[js, s] = trades.efq[i]
        horizon = np.array(
            [TO_CLOSE if auction.all() else int(np.median(trades.exit - trades.entry))]
        )
        assets = np.array([f"slot{k}" for k in range(n_a)])
        return (
            PortfolioWeights(weights[:, :, None], decisions, assets, horizon),
            ForwardReturns(realized[:, :, None], decisions, assets, horizon),
            MarketData(cols, decisions, assets),
            slot,
            a,
            b,
            efq,
        )
    finally:
        reader.close()


def event_backtest(
    trades: Trades,
    tape: Mapping | QuoteTape,
    *,
    config: BacktestConfig = DEFAULT_BACKTEST,
    time: str = "timestamp",
    asset: str = "ticker",
    bid: str = "bid_price",
    ask: str = "ask_price",
    delay_seconds: int = 5,
    timezone: str = "America/New_York",
    with_series: bool = False,
) -> EventResult:
    """Trade ``trades`` against ``tape`` under ``config``."""
    if config.cost_model not in ("mid", "cross"):
        raise ValueError(
            "event_backtest prices fills at the mid or the touch: cost_model 'mid' or 'cross'"
        )
    config = config.replace(holding="drift", rebalance="every_decision")
    weights, realized, market, slot, a, b, efq = event_inputs(
        trades,
        tape,
        time=time,
        asset=asset,
        bid=bid,
        ask=ask,
        delay_seconds=delay_seconds,
    )
    days = _days(weights.decisions, timezone)
    report = run_backtest(
        weights,
        realized,
        market=market,
        days=days,
        config=config,
        efq=efq,
        with_series=with_series,
    )
    fills = fill_path(
        weights,
        market,
        model=config.cost_model,
        efq=config.efq if efq is None else efq,
        drift=realized.values,
    )
    held = positions_from_fills(fills, drift=realized.values).values[:, :, 0]
    q, price, mid = (
        fills.quantity[:, :, 0],
        fills.price[:, :, 0],
        fills.mid_price[:, :, 0],
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        slip = np.where(q != 0, (price - mid) / mid, 0.0)
    fee = (
        fee_cost(
            q,
            market.get("mid") if config.fee_per_share is not None else None,
            **config.fees,
        )
        if config.fees
        else None
    )
    pnl = np.where(
        np.isfinite(realized.values[:, :, 0]), held * realized.values[:, :, 0], 0.0
    )
    n = len(trades)
    out = {
        k: np.full(n, np.nan) for k in ("entry_price", "exit_price", "gross", "cost")
    }
    t_in, t_out = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    for i in range(n):
        s, js = slot[i], np.arange(a[i], b[i] + 1)
        traded = js[q[js, s] != 0]
        if len(traded):
            t_in[i], out["entry_price"][i] = (
                weights.decisions[traded[0]],
                price[traded[0], s],
            )
        if len(traded) > 1:
            t_out[i], out["exit_price"][i] = (
                weights.decisions[traded[-1]],
                price[traded[-1], s],
            )
        out["gross"][i] = pnl[js, s].sum()
        out["cost"][i] = (q[js, s] * slip[js, s]).sum()
        if fee is not None:
            out["cost"][i] += fee[js, s].sum()
    return EventResult(
        report,
        EventLedger(
            slot,
            t_in,
            t_out,
            out["entry_price"],
            out["exit_price"],
            out["gross"],
            out["cost"],
        ),
    )
