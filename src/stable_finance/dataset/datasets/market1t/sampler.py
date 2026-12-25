"""2D cross-sectional cell sampler built on ``stable-datasets`` ``EpochSampler`` and ``RecordIndex``.

Draws ``(day, anchor, aggregation, K feasible tickers)`` cells for Market-1T
cross-sectional training with:

* Chronological ``(start_date, end_date)`` split guardrails.
* Uniform-over-anchor-band ``(anchor, aggregation)`` sampling matching
  :func:`~stable_finance.dataset.datasets.market1t.views.draw_cell`.
* Strict ``first_row <= start_row`` feasibility filtering read from the
  node-shared ``MAP_SHARED`` ``RecordIndex``.
* Locality-aware ``EpochSampler(shuffle="windowed")`` ordering across day
  shards, mixed so every batch of ``cells_per_batch`` (``M``) cells contains
  distinct trading dates.
* Stateless :class:`CounterRng` and ``state_dict`` / ``load_state_dict`` for
  bit-exact deterministic resume at any step.
"""

from __future__ import annotations

from collections import deque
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
    draw_cell,
)


class CounterRng:
    """Stateless counter-keyed deterministic RNG backed by Philox + SeedSequence.

    Given ``(seed, *counter_keys)``, produces an independent ``np.random.Generator``
    or ``np.random.RandomState`` whose output depends only on the counter tuple,
    enabling bit-exact random access and deterministic checkpoint resume at any
    step without replay.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)

    def rng(self, *keys: int) -> np.random.Generator:
        entropy = [self.seed, *(int(k) for k in keys)]
        return np.random.Generator(np.random.Philox(np.random.SeedSequence(entropy)))

    def random_state(self, *keys: int) -> np.random.RandomState:
        entropy = [self.seed, *(int(k) for k in keys)]
        return np.random.RandomState(np.random.MT19937(np.random.SeedSequence(entropy)))


def chronological_splits(
    dates,
    *,
    train_end: str,
    val_end: str,
    test_end: str | None = None,
) -> dict[str, tuple[str, str]]:
    """Validate and construct non-overlapping chronological ``(start, end)`` splits.

    Every split is strictly ordered ``train < val < test`` with no date
    overlap, enforcing chronological evaluation discipline.
    """
    ordered = sorted(str(d)[:10] for d in dates)
    if not ordered:
        raise ValueError("dates cannot be empty")
    t_end = str(train_end)[:10]
    v_end = str(val_end)[:10]
    if t_end >= v_end:
        raise ValueError(f"train_end ({t_end}) must precede val_end ({v_end})")

    train_dates = [d for d in ordered if d <= t_end]
    val_dates = [d for d in ordered if t_end < d <= v_end]
    if test_end is None:
        test_dates = [d for d in ordered if d > v_end]
    else:
        te_end = str(test_end)[:10]
        if v_end >= te_end:
            raise ValueError(f"val_end ({v_end}) must precede test_end ({te_end})")
        test_dates = [d for d in ordered if v_end < d <= te_end]

    if not train_dates:
        raise ValueError(f"no dates in train split <= {t_end}")
    if not val_dates:
        raise ValueError(f"no dates in val split ({t_end}, {v_end}]")
    splits: dict[str, tuple[str, str]] = {
        "train": (train_dates[0], train_dates[-1]),
        "val": (val_dates[0], val_dates[-1]),
    }
    if test_dates:
        splits["test"] = (test_dates[0], test_dates[-1])
    return splits


@dataclass(frozen=True)
class SampledCell:
    """One sampled 2D cross-sectional cell."""

    day_id: int
    date: str
    draw: CellDraw
    local_indices: np.ndarray   # (K,) int64 in [0, N_day)
    series_ids: np.ndarray      # (K,) int64 global SeriesPack row IDs
    position: int               # 0-based position in the rank's epoch schedule


def _mix_distinct_dates(
    order: np.ndarray,
    slot_to_day: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Reorder ``order`` locally so each consecutive ``group_size`` cells use distinct days.

    Preserves every slot exactly once (pure permutation) while keeping locality
    close to the windowed ``EpochSampler`` stream.
    """
    n = len(order)
    if group_size <= 1 or n <= 1:
        return order.copy()

    # Maintain per-day queues in the exact arrival order produced by EpochSampler,
    # plus a FIFO queue of active days ordered by their earliest remaining slot.
    by_day: dict[int, deque[int]] = {}
    day_order: list[int] = []
    for slot in order.tolist():
        day = int(slot_to_day[slot])
        q = by_day.get(day)
        if q is None:
            by_day[day] = deque([slot])
            day_order.append(day)
        else:
            q.append(slot)

    if len(day_order) <= 1:
        return order.copy()

    out = np.empty(n, dtype=np.int64)
    write_pos = 0
    active = deque(day_order)
    while write_pos < n:
        take = min(group_size, n - write_pos)
        used: set[int] = set()
        picked_days: list[int] = []
        rotations = 0
        limit = len(active)
        while len(picked_days) < take and active and rotations < limit:
            day = active.popleft()
            rotations += 1
            if day not in used and by_day[day]:
                used.add(day)
                picked_days.append(day)
                out[write_pos] = by_day[day].popleft()
                write_pos += 1
                if by_day[day]:
                    active.append(day)
            elif by_day[day]:
                active.append(day)
        # Tail case: fewer distinct days remain than group_size.
        while len(picked_days) < take and active:
            day = active.popleft()
            if by_day[day]:
                picked_days.append(day)
                out[write_pos] = by_day[day].popleft()
                write_pos += 1
                if by_day[day]:
                    active.append(day)
    return out


class CrossSectionalCellSampler:
    """2D cross-sectional cell sampler backed by ``EpochSampler(shuffle="windowed")``.

    Each epoch generates ``len(allowed_days) * cells_per_day`` cell slots across
    the chronological ``[start_date, end_date]`` split. ``EpochSampler``
    assigns locality-aware windowed shard order and DDP rank partitioning; a
    local distinct-date mixer groups consecutive batches of ``cells_per_batch``
    (``M``) cells across distinct trading days; and :class:`CounterRng` draws
    ``(anchor, aggregation)`` via :func:`draw_cell` and samples ``K`` feasible
    tickers (``first_row <= start_row``) without replacement.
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
        min_feasible: int = 1,
    ) -> None:
        if cells_per_day < 1:
            raise ValueError(f"cells_per_day must be >= 1, got {cells_per_day}")
        if k_stocks < 1:
            raise ValueError(f"k_stocks must be >= 1, got {k_stocks}")
        if cells_per_batch < 1:
            raise ValueError(f"cells_per_batch must be >= 1, got {cells_per_batch}")
        if min_feasible < 1:
            raise ValueError(f"min_feasible must be >= 1, got {min_feasible}")
        if start_date is not None and end_date is not None and str(start_date)[:10] > str(end_date)[:10]:
            raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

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
        self.min_feasible = int(min_feasible)
        self.counter_rng = CounterRng(self.seed)

        # Enforce chronological date bounds against RecordIndex date_int column.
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
        self.allowed_day_ids = allowed
        self.allowed_dates = tuple(store.dates[int(d)] for d in allowed)

        # One shard per allowed trading day so EpochSampler(shuffle="windowed")
        # interleaves active days with bounded shard fan-in.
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
        self._position = 0
        self._schedule_epoch: int | None = None
        self._schedule: np.ndarray | None = None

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
                raw_order, self._slot_to_day, self.cells_per_batch
            )
            self._schedule_epoch = self.epoch
        return self._schedule

    def __len__(self) -> int:
        return len(self._epoch_schedule())

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "position": self._position,
            "seed": self.seed,
            "order_key": self._epoch_sampler.order_key,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "cells_per_day": self.cells_per_day,
            "cells_per_batch": self.cells_per_batch,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("order_key") != self._epoch_sampler.order_key:
            raise ValueError(
                f"checkpoint order_key {state.get('order_key')!r} != "
                f"{self._epoch_sampler.order_key!r}"
            )
        if state.get("start_date") != self.start_date or state.get("end_date") != self.end_date:
            raise ValueError("checkpoint date split disagrees with sampler bounds")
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

        # Counter-keyed RNG makes every slot order-invariant and resumable.
        for attempt in range(32):
            rs = self.counter_rng.random_state(self.epoch, int(slot), attempt)
            draw = draw_cell(rs, self._geometry, rows, open_tod)
            if draw is None:
                continue
            feasible = np.flatnonzero(first_rows <= draw.start_row).astype(np.int64)
            if len(feasible) >= self.min_feasible:
                k = min(self.k_stocks, len(feasible))
                chosen = np.sort(rs.choice(feasible, size=k, replace=False)).astype(np.int64)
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
            f"no anchor draw on {date} met min_feasible={self.min_feasible} tickers"
        )

    def __iter__(self) -> Iterator[SampledCell]:
        schedule = self._epoch_schedule()
        start = self._position
        for pos in range(start, len(schedule)):
            cell = self._build_cell(int(schedule[pos]), pos)
            self._position = pos + 1
            yield cell

    def iter_batches(self, *, drop_last_batch: bool = False) -> Iterator[list[SampledCell]]:
        """Yield lists of ``cells_per_batch`` (``M``) cells mixing distinct trading dates."""
        batch: list[SampledCell] = []
        for cell in self:
            batch.append(cell)
            if len(batch) == self.cells_per_batch:
                yield batch
                batch = []
        if batch and not drop_last_batch:
            yield batch
