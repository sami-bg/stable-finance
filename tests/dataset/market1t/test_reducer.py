"""The torch reducer against the numpy views it batches."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import market1t_days, market1t_features
from torch.utils._python_dispatch import TorchDispatchMode

from stable_finance.dataset.datasets.market1t.reducer import (
    FinancialViewReducer,
    read_and_reduce_cell,
)
from stable_finance.dataset.datasets.market1t.sampler import CrossSectionalCellSampler
from stable_finance.dataset.datasets.market1t.spec import MARKET_SCHEMA
from stable_finance.dataset.datasets.market1t.store import Market1TStore
from stable_finance.dataset.datasets.market1t.views import (
    CellDraw,
    ViewSpec,
    build_cell_views,
)

GROUPS = MARKET_SCHEMA.normalization_groups()
BID, ASK, VOLUME, COUNT = (
    MARKET_SCHEMA.role_index(role)
    for role in ("bid_price", "ask_price", "volume", "n_trades")
)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    days = market1t_days(("2023-01-03", "2023-01-04"), 12, late=("T00",))
    return Market1TStore.write(tmp_path_factory.mktemp("cells") / "store", days)


@pytest.fixture
def window():
    rng = np.random.default_rng(7)
    return np.stack([market1t_features(rng, 24, 50.0 + i) for i in range(4)])


def reference(window, factor, prior):
    draw = CellDraw(0, factor, window.shape[1], 0)
    return build_cell_views(
        None,
        np.arange(len(window)),
        draw,
        groups=GROUPS,
        schema=MARKET_SCHEMA,
        window=window.transpose(0, 2, 1),
        prior=prior,
    )


def assert_matches(reduced, views, stats):
    close = {"rtol": 1e-10, "atol": 1e-11}
    np.testing.assert_allclose(reduced.views.numpy(), views, **close)
    np.testing.assert_allclose(reduced.normalization_means, stats[..., 0], **close)
    np.testing.assert_allclose(reduced.normalization_scales, stats[..., 1], **close)


@pytest.mark.parametrize("factor", [1, 2, 6])
def test_views_match_the_numpy_reference(window, factor):
    window[0, :12, [VOLUME, COUNT]] = 0  # no trade: the prior, then the last VWAP
    window[1, :12, [VOLUME, COUNT]] = 0  # nor any before: the mid
    window[2, 4:, ASK] = window[2, 4:, BID] - 0.5  # crossed, with no trades
    window[2, :, [VOLUME, COUNT]] = 0
    prior = np.array([49.5, np.nan, np.nan, 53.0])
    reducer = FinancialViewReducer(device="cpu", out_dtype=torch.float64)
    reduced = reducer.reduce(window, factor, prior)
    assert_matches(reduced, *reference(window, factor, prior))
    led = np.concatenate([np.full_like(window[:, :5], np.nan), window], axis=1)
    again = reducer.reduce(led, factor, prior, lead=5)
    torch.testing.assert_close(again.views, reduced.views, rtol=0, atol=0)


def test_a_cell_is_read_and_reduced_like_the_reference(store):
    cells = CrossSectionalCellSampler(
        store,
        cells_per_day=3,
        k_stocks=8,
        view_spec=ViewSpec(sequence_length=16, aggregation_seconds=(1, 10)),
    )
    reducer = FinancialViewReducer(device="cpu", out_dtype=torch.float64)
    for cell in cells:
        day, draw = store.day(cell.day_id), cell.draw
        window = day.read(cell.local_indices, draw.start_row, draw.window)[0].numpy()
        prior = day.prior_vwap(cell.local_indices, draw.start_row)
        expect = reference(window, draw.aggregation, prior)
        out = torch.empty(window.shape)
        for options in ({}, {"out": out}):
            reduced, stats = read_and_reduce_cell(store, cell, reducer, **options)
            assert stats.bytes_read > 0
            assert_matches(reduced, *expect)
        np.testing.assert_array_equal(out.numpy(), window)


def test_a_reused_buffer_is_copied_before_the_call_returns(store, monkeypatch):
    """A GPU copy still running when ``out`` is refilled would read the next cell."""
    (cell, *_) = CrossSectionalCellSampler(
        store, k_stocks=4, view_spec=ViewSpec(16, aggregation_seconds=(2, 2))
    )
    reducer = FinancialViewReducer(device="cpu")
    waits = []
    reduce = reducer.reduce

    def recorded(*args, non_blocking=False, **options):
        waits.append(not non_blocking)
        return reduce(*args, non_blocking=non_blocking, **options)

    monkeypatch.setattr(reducer, "reduce", recorded)
    read_and_reduce_cell(store, cell, reducer, out=torch.empty(4, 32, 9))
    read_and_reduce_cell(store, cell, reducer)
    assert waits == [True, False]
    # A direct caller's window may be reused too, so waiting is the default.
    assert not FinancialViewReducer.reduce.__wrapped__.__kwdefaults__["non_blocking"]


def test_no_step_waits_for_a_value_on_the_device():
    """Tensors on ``meta`` have no values: reading one, as ``if x.any()`` does, raises."""
    reducer = FinancialViewReducer(device="meta")
    with pytest.raises(RuntimeError):
        bool(torch.empty(3, device="meta").any())
    window = torch.empty(4, 24, 9, device="meta")
    reduced = reducer.reduce(window, 2, torch.empty(4, device="meta"))
    assert reduced.views.shape == (4, 9, 12) and reduced.quotes.shape == (4, 4)


def test_the_window_is_not_copied_and_no_graph_is_kept(window):
    class Largest(TorchDispatchMode):
        elements = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                own = result.untyped_storage().data_ptr() != shared
                self.elements = max(self.elements, own * result.numel())
            return result

    raw = torch.tensor(window, requires_grad=True)
    shared = raw.untyped_storage().data_ptr()
    reducer = FinancialViewReducer(device="cpu")
    with Largest() as largest:
        reduced = reducer.reduce(raw, 6, np.full(4, 50.0))
    assert 0 < largest.elements < raw.numel()
    assert not reduced.views.requires_grad


def test_broken_decision_quotes_are_nan_while_views_are_finite(window):
    window[0, -2:, [BID, ASK]] = np.nan
    window[1, -2:, BID] = window[1, -2:, ASK] + 1
    window[2, -2:, BID] = 0
    prior = np.full(4, 50.0)
    reduced = FinancialViewReducer(device="cpu").reduce(window, 2, prior)
    assert reduced.views.isfinite().all()
    assert reduced.normalization_means.isfinite().all()  # the group's other bars
    assert reduced.quotes[:3].isnan().all() and reduced.quotes[3].isfinite().all()
