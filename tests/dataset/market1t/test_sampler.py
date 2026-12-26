"""Training cells: which are drawn, in what order, and resuming an epoch."""

from __future__ import annotations

from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import market1t_days
from stable_datasets.loading.locality import windowed_epoch_order

from stable_finance.dataset.datasets.market1t.sampler import (
    CrossSectionalCellSampler,
    _mix_distinct_dates,
)
from stable_finance.dataset.datasets.market1t.store import Market1TStore
from stable_finance.dataset.datasets.market1t.views import ViewSpec

DATES = tuple(f"2023-01-{d:02d}" for d in (3, 4, 5, 6, 9, 10, 11, 12))
VIEW = ViewSpec(sequence_length=16, aggregation_seconds=(1, 10))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    days = market1t_days(DATES, 10, late=("T00", "T01"))
    return Market1TStore.write(tmp_path_factory.mktemp("cells") / "store", days)


def sampler(store, **options):
    defaults = {"cells_per_day": 6, "k_stocks": 8, "view_spec": VIEW, "seed": 123}
    return CrossSectionalCellSampler(store, **{**defaults, **options})


def same_cells(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert (x.day_id, x.draw, x.position) == (y.day_id, y.draw, y.position)
        np.testing.assert_array_equal(x.local_indices, y.local_indices)


def in_progress(days):
    """The most days begun and not finished at any point of a schedule."""
    first = {d: i for i, d in reversed(list(enumerate(days)))}
    last = {d: i for i, d in enumerate(days)}
    return max(sum(first[d] <= i <= last[d] for d in first) for i in range(len(days)))


@pytest.mark.parametrize(
    "n_days, per_day, group, streams, window",
    [(60, 26, 4, 4, 4), (60, 26, 4, 1, 4), (60, 26, 4, 4, 1), (60, 26, 8, 8, 2)],
)
def test_mixing_dates_keeps_the_windowed_order_local(
    n_days, per_day, group, streams, window
):
    order = windowed_epoch_order(
        [per_day] * n_days, 0, 0, num_streams=streams, window=window
    )
    day_of = np.repeat(np.arange(n_days), per_day)
    mixed = _mix_distinct_dates(order, day_of, group, streams * window)
    np.testing.assert_array_equal(np.sort(mixed), np.arange(len(order)))
    days = day_of[mixed]
    batches = [days[i : i + group] for i in range(0, len(days), group)]
    assert all(len(set(b)) == len(b) for b in batches)
    # Round-robin over the epoch would hold all 60 days open.
    assert in_progress(days.tolist()) <= max(group, streams * window)


def test_too_few_dates_repeat_rather_than_drop_cells():
    day_of = np.repeat([0, 1], [5, 2])
    mixed = _mix_distinct_dates(np.arange(7), day_of, 3, 4)
    assert sorted(mixed.tolist()) == list(range(7))


def test_cells_hold_eligible_stocks_of_distinct_days_in_the_date_range(store):
    start, end = DATES[0], DATES[4]
    batches = list(sampler(store, start_date=start, end_date=end).iter_batches())
    assert sum(map(len, batches)) == 5 * 6
    for batch in batches:
        assert len({c.date for c in batch}) == len(batch)
        for cell in batch:
            assert start <= cell.date <= end
            assert len(np.unique(cell.local_indices)) == 8
            first = store.day_first_rows(cell.day_id)[cell.local_indices]
            assert (first <= cell.draw.start_row).all()


def test_an_epoch_resumes_where_it_stopped(store):
    whole = sampler(store)
    cells = iter(whole)
    list(islice(cells, 11))
    state = whole.state_dict()
    resumed = sampler(store)
    resumed.load_state_dict(state)
    same_cells(list(cells), list(resumed))

    for changed in ({"k_stocks": 4}, {"cells_per_batch": 2}, {"seed": 1}):
        with pytest.raises(ValueError, match=next(iter(changed))):
            sampler(store, **changed).load_state_dict(state)
    with pytest.raises(ValueError, match="world_size"):
        sampler(store, rank=0, world_size=2).load_state_dict(state)


def test_ranks_share_an_epoch_without_overlap(store):
    ranks = [list(sampler(store, rank=r, world_size=2)) for r in range(2)]
    drawn = [(c.day_id, c.draw, tuple(c.local_indices)) for r in ranks for c in r]
    alone = [(c.day_id, c.draw, tuple(c.local_indices)) for c in sampler(store)]
    assert len(drawn) == 8 * 6 and set(drawn) == set(alone)


def test_days_with_no_cell_to_give_are_left_out(store):
    rows = store.day_rows.copy()
    rows[2] = 100
    short = SimpleNamespace(
        num_days=store.num_days,
        dates=store.dates,
        date_ints=store.date_ints,
        day_rows=rows,
        day_open_tod=store.day_open_tod,
    )
    coarse = ViewSpec(sequence_length=16, aggregation_seconds=(10, 20))
    cells = sampler(short, view_spec=coarse)
    assert cells.skipped_dates == (DATES[2],) and 2 not in cells.allowed_day_ids
    with pytest.raises(ValueError, match="long enough"):
        sampler(short, view_spec=coarse, start_date=DATES[2], end_date=DATES[2])
    with pytest.raises(ValueError, match="no trading days"):
        sampler(SimpleNamespace(num_days=0, root="empty"))
    with pytest.raises(RuntimeError, match="11 eligible"):
        next(iter(sampler(store, k_stocks=11)))
