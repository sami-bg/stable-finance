"""Training cells of a :class:`~stable_finance.dataset.datasets.market1t.store.Market1TStore`.

A cell is K stocks at one (day, anchor, resolution). An epoch draws
``cells_per_day`` of them from every day of a date range:

* the day order is ``stable_datasets``' windowed ``EpochSampler``, a shard per
  day, so only a few days are being read at any time;
* batches of ``cells_per_batch`` cells are regrouped to hold distinct days
  without opening more days than that order already does;
* the anchor and resolution follow
  :func:`~stable_finance.dataset.datasets.market1t.views.draw_cell`, and only
  stocks trading by the window's first row are eligible;
* every draw is keyed by ``(seed, epoch, slot)``, so an epoch resumes at any
  position without replaying what came before it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from stable_datasets.loading.locality import ShardLayout
from stable_datasets.loading.sampling import EpochSampler

from stable_finance.dataset.datasets.market1t.store import Market1TStore, date_to_int
from stable_finance.dataset.datasets.market1t.views import (
    ANCHOR_STEP,
    CellDraw,
    CellGeometry,
    ViewSpec,
    anchor_band,
    draw_cell,
)


def _slot_rng(*keys: int) -> np.random.RandomState:
    return np.random.RandomState(
        np.random.MT19937(np.random.SeedSequence([int(k) for k in keys]))
    )


@dataclass(frozen=True)
class SampledCell:
    """K stocks of one day at one anchor and resolution."""

    day_id: int
    date: str
    draw: CellDraw
    local_indices: np.ndarray  # (K,) int64 in [0, N_day)
    series_ids: np.ndarray  # (K,) int64 global SeriesPack row IDs
    position: int  # 0-based position in the rank's epoch schedule


def _mix_distinct_dates(
    order: np.ndarray, slot_to_day: np.ndarray, group_size: int, pool_size: int
) -> np.ndarray:
    """``order`` regrouped so each ``group_size`` consecutive slots are of distinct days.

    At most ``pool_size`` days are in progress at a time: the next day of
    ``order`` joins only when one of them runs out of slots, so the reads stay
    as local as ``order`` is. A batch takes the earliest slots it can, except
    that a day with a slot left for every remaining batch cannot wait. A day
    repeats in a batch only when too few days are left to fill it.
    """
    n = len(order)
    if group_size <= 1 or n <= 1:
        return order.copy()
    days = slot_to_day[order]
    arrivals, first, counts = np.unique(days, return_index=True, return_counts=True)
    waiting = arrivals[np.argsort(first)].tolist()[::-1]
    # Positions in ``order`` of each day's slots, the next one last.
    slots = np.split(np.argsort(days, kind="stable"), np.cumsum(counts)[:-1])
    left = {d: at[::-1].tolist() for d, at in zip(arrivals.tolist(), slots)}
    pool: list[int] = []
    taken: list[int] = []
    while len(taken) < n:
        while waiting and len(pool) < max(pool_size, group_size):
            pool.append(waiting.pop())
        batches = -(-(n - len(taken)) // group_size)
        pool.sort(key=lambda d: (len(left[d]) < batches, left[d][-1]))
        for k in range(min(group_size, n - len(taken))):
            if k < len(pool):
                taken.append(left[pool[k]].pop())
            else:
                taken.append(min((left[d] for d in pool if left[d]), key=_last).pop())
        pool = [d for d in pool if left[d]]
    return order[taken]


def _last(positions: list[int]) -> int:
    return positions[-1]


class CrossSectionalCellSampler:
    """The cells of each epoch over the days in ``[start_date, end_date]``.

    ``num_streams`` (default ``cells_per_batch``) interleaved streams each
    shuffle ``window`` days together, so about ``num_streams * window`` days
    are in progress at a time. With several ranks, each takes a disjoint share.

    A day too short for the finest view of ``view_spec`` (a half day, say)
    has no cell to give and is left out; ``skipped_dates`` lists them.
    """

    def __init__(
        self,
        store: Market1TStore,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        cells_per_day: int = 78,
        k_stocks: int = 64,
        cells_per_batch: int = 4,
        view_spec: ViewSpec | None = None,
        seed: int = 0,
        epoch: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        drop_last: bool = False,
        window: int = 4,
        num_streams: int | None = None,
    ) -> None:
        if cells_per_day < 1:
            raise ValueError(f"cells_per_day must be >= 1, got {cells_per_day}")
        if k_stocks < 1:
            raise ValueError(f"k_stocks must be >= 1, got {k_stocks}")
        if cells_per_batch < 1:
            raise ValueError(f"cells_per_batch must be >= 1, got {cells_per_batch}")
        if not store.num_days:
            raise ValueError(f"{store.root} holds no trading days")
        if (
            start_date is not None
            and end_date is not None
            and str(start_date)[:10] > str(end_date)[:10]
        ):
            raise ValueError(
                f"start_date ({start_date}) must be <= end_date ({end_date})"
            )

        self.store = store
        self.start_date = None if start_date is None else str(start_date)[:10]
        self.end_date = None if end_date is None else str(end_date)[:10]
        self.cells_per_day = int(cells_per_day)
        self.k_stocks = int(k_stocks)
        self.cells_per_batch = int(cells_per_batch)
        self.view_spec = ViewSpec() if view_spec is None else view_spec
        self._geometry = CellGeometry(
            sequence_length=self.view_spec.sequence_length,
            scale_range=self.view_spec.scale_range,
            aggregation_seconds=self.view_spec.aggregation_seconds,
            anchor_step=int(self.view_spec.end_grid_seconds or ANCHOR_STEP),
            slack_seconds=int(self.view_spec.min_future_seconds),
        )
        self.seed = int(seed)
        self.epoch = int(epoch)

        date_ints = store.date_ints
        mask = np.ones(len(date_ints), dtype=bool)
        if self.start_date is not None:
            mask &= date_ints >= date_to_int(self.start_date)
        if self.end_date is not None:
            mask &= date_ints <= date_to_int(self.end_date)
        allowed = np.flatnonzero(mask).astype(np.int64)
        if not len(allowed):
            raise ValueError(
                f"no trading days in [{self.start_date}, {self.end_date}] "
                f"within store range [{store.dates[0]}, {store.dates[-1]}]"
            )
        fits = np.array([self._has_cells(d) for d in allowed.tolist()])
        self.skipped_dates = tuple(store.dates[d] for d in allowed[~fits].tolist())
        allowed = allowed[fits]
        if not len(allowed):
            raise ValueError(
                f"no day in [{self.start_date}, {self.end_date}] is long enough for "
                f"{self.view_spec}"
            )
        self.allowed_day_ids = allowed
        self.allowed_dates = tuple(store.dates[int(d)] for d in allowed)

        shard_sizes = [self.cells_per_day] * len(self.allowed_day_ids)
        self._total_slots = int(sum(shard_sizes))
        self._slot_to_day = np.repeat(self.allowed_day_ids, self.cells_per_day)
        streams = (
            int(num_streams)
            if num_streams is not None
            else max(min(self.cells_per_batch, len(self.allowed_day_ids)), 1)
        )
        self._epoch_sampler = EpochSampler(
            self._total_slots,
            shuffle="windowed",
            seed=self.seed,
            epoch=self.epoch,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
            shards=ShardLayout.from_sizes(shard_sizes),
            num_streams=streams,
            window=max(int(window), 1),
        )
        self._days_in_progress = streams * max(int(window), 1)
        self._position = 0
        self._schedule_epoch: int | None = None
        self._schedule: np.ndarray | None = None

    def _has_cells(self, day_id: int) -> bool:
        """Whether a window at the finest resolution fits before some anchor."""
        open_tod = int(self.store.day_open_tod[day_id])
        first, last, finest, _ = anchor_band(
            self._geometry, int(self.store.day_rows[day_id]), open_tod
        )
        step = self._geometry.anchor_step
        rows = last // step * step - open_tod + 1
        return first <= last and rows >= finest * self._geometry.sequence_length

    @property
    def rank(self) -> int:
        return self._epoch_sampler.rank

    @property
    def world_size(self) -> int:
        return self._epoch_sampler.world_size

    @property
    def position(self) -> int:
        return self._position

    def set_epoch(self, epoch: int) -> None:
        new_epoch = int(epoch)
        self.epoch = new_epoch
        self._epoch_sampler.set_epoch(new_epoch)
        self._position = 0
        if self._schedule_epoch != new_epoch:
            self._schedule = None
            self._schedule_epoch = None

    def _epoch_schedule(self) -> np.ndarray:
        if self._schedule is None or self._schedule_epoch != self.epoch:
            raw_order = self._epoch_sampler.epoch_rows(self._total_slots, 0)
            self._schedule = _mix_distinct_dates(
                raw_order,
                self._slot_to_day,
                self.cells_per_batch,
                self._days_in_progress,
            )
            self._schedule_epoch = self.epoch
        return self._schedule

    def __len__(self) -> int:
        return len(self._epoch_schedule())

    def _config(self) -> dict:
        """What a position is a position in, besides the epoch."""
        return {
            "seed": self.seed,
            "order_key": self._epoch_sampler.order_key,
            "world_size": self.world_size,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "cells_per_day": self.cells_per_day,
            "cells_per_batch": self.cells_per_batch,
            "k_stocks": self.k_stocks,
            "view_spec": repr(self.view_spec),
        }

    def state_dict(self) -> dict:
        """The epoch and this rank's position in it.

        Ranks advance together, so any rank's state restores all of them.
        """
        return {"epoch": self.epoch, "position": self._position, **self._config()}

    def load_state_dict(self, state: dict) -> None:
        differs = [
            f"{name} {state.get(name)!r} != {value!r}"
            for name, value in self._config().items()
            if state.get(name) != value
        ]
        if differs:
            raise ValueError(f"checkpoint is of another sampler: {'; '.join(differs)}")
        self.set_epoch(int(state["epoch"]))
        pos = int(state["position"])
        total = len(self._epoch_schedule())
        if not 0 <= pos <= total:
            raise ValueError(f"checkpoint position {pos} outside [0, {total}]")
        self._position = pos

    def _build_cell(self, slot: int, position: int) -> SampledCell:
        day_id = int(self._slot_to_day[slot])
        date = self.store.dates[day_id]
        rows = int(self.store.day_rows[day_id])
        open_tod = int(self.store.day_open_tod[day_id])
        first_rows = self.store.day_first_rows(day_id)

        for attempt in range(32):
            rs = _slot_rng(self.seed, self.epoch, int(slot), attempt)
            draw = draw_cell(rs, self._geometry, rows, open_tod)
            if draw is None:
                continue
            feasible = np.flatnonzero(first_rows <= draw.start_row).astype(np.int64)
            if len(feasible) >= self.k_stocks:
                chosen = np.sort(
                    rs.choice(feasible, size=self.k_stocks, replace=False)
                ).astype(np.int64)
                series_ids = self.store.local_to_series_ids(day_id, chosen)
                return SampledCell(
                    day_id=day_id,
                    date=date,
                    draw=draw,
                    local_indices=chosen,
                    series_ids=series_ids,
                    position=position,
                )
        raise RuntimeError(
            f"no anchor drawn on {date} had {self.k_stocks} eligible tickers"
        )

    def __iter__(self) -> Iterator[SampledCell]:
        schedule = self._epoch_schedule()
        start = self._position
        for pos in range(start, len(schedule)):
            cell = self._build_cell(int(schedule[pos]), pos)
            self._position = pos + 1
            yield cell

    def iter_batches(
        self, *, drop_last_batch: bool = False
    ) -> Iterator[list[SampledCell]]:
        """Lists of ``cells_per_batch`` cells, of distinct days."""
        batch: list[SampledCell] = []
        for cell in self:
            batch.append(cell)
            if len(batch) == self.cells_per_batch:
                yield batch
                batch = []
        if batch and not drop_last_batch:
            yield batch
