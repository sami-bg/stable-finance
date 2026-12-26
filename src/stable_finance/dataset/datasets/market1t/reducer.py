"""Training cells to normalized views, on the GPU when there is one.

The batched torch form of
:func:`~stable_finance.dataset.datasets.market1t.views.build_cell_views`, which
is its reference: aggregate a raw window, fill the VWAP of empty buckets,
normalize by group, zero what is still NaN.

No step branches on a tensor's values, because each such branch makes the GPU
finish its queue before the next line can run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from stable_datasets.storage import ReadStats

from stable_finance.dataset.datasets.market1t.sampler import SampledCell
from stable_finance.dataset.datasets.market1t.store import Market1TStore
from stable_finance.dataset.datasets.market1t.views import (
    EPS,
    build_norm_groups,
    has_mid,
    volume_index,
)
from stable_finance.dataset.schema import FeatureSchema, default_schema

NAN = float("nan")
_QUOTE_ROLES = ("bid_price", "ask_price", "bid_size", "ask_size")


@dataclass(frozen=True)
class ReducedCell:
    """The views of one cell, and the natural-unit numbers behind them."""

    views: torch.Tensor  # (K, C, L) in out_dtype
    normalization_means: torch.Tensor  # (K, G) float64
    normalization_scales: torch.Tensor  # (K, G) float64
    # (K, 4) float64 bid, ask, bid size, ask size at the decision; NaN where
    # the book is not two-sided, whatever the views hold there.
    quotes: torch.Tensor | None


def _two_sided(bid: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(bid) & torch.isfinite(ask) & (bid > 0) & (ask >= bid)


def _decision_quotes(
    window: torch.Tensor, schema: FeatureSchema
) -> torch.Tensor | None:
    if not schema.has("bid_price", "ask_price"):
        return None
    last = window[:, -1].to(torch.float64)
    bid, ask = (last[:, schema.role_index(r)] for r in _QUOTE_ROLES[:2])
    if schema.has("bid_size", "ask_size"):
        sizes = [last[:, schema.role_index(r)] for r in _QUOTE_ROLES[2:]]
    else:
        sizes = [torch.full_like(bid, NAN)] * 2
    quotes = torch.stack((bid, ask, *sizes), dim=1)
    return quotes.masked_fill(
        ~(_two_sided(bid, ask)[:, None] & torch.isfinite(quotes)), NAN
    )


def _aggregate(
    window: torch.Tensor, factor: int, schema: FeatureSchema
) -> torch.Tensor:
    """``(K, W, C)`` to ``(K, C, W // factor)`` float64, by the schema's rules."""
    k, w, c = window.shape
    if factor < 1 or w % factor:
        raise ValueError(f"window {w} is not a multiple of factor {factor}")
    if c != len(schema.columns):
        raise ValueError(f"expected {len(schema.columns)} channels, got {c}")
    if factor == 1:
        return window.transpose(1, 2).to(torch.float64, copy=True)

    # Splitting the row axis is a view of any (K, W, C) layout: no copy.
    part = window.reshape(k, w // factor, factor, c)
    weight = volume_index(schema)
    out = []
    for index, column in enumerate(schema.columns):
        rule = schema.aggregation_rules[column]
        values = part[..., index]  # (K, L, factor)
        if rule == "last":
            bucket = values[..., -1]
        elif rule == "first":
            bucket = values[..., 0]
        elif rule == "max":
            bucket = values.amax(dim=-1)
        elif rule == "min":
            bucket = values.amin(dim=-1)
        elif rule == "mean":
            bucket = values.nanmean(dim=-1, dtype=torch.float64)
        elif rule == "sum":
            bucket = values.sum(dim=-1, dtype=torch.float64)
        elif rule == "vwap" and weight is None:
            bucket = values.mean(dim=-1, dtype=torch.float64)
        elif rule == "vwap":
            volume = part[..., weight].to(torch.float64)
            total = volume.sum(dim=-1)
            traded = (values * volume).nansum(dim=-1)
            bucket = (traded / total).masked_fill(~(total > 0), NAN)
        else:
            raise ValueError(f"unsupported aggregation rule: {rule!r}")
        out.append(bucket.to(torch.float64))
    return torch.stack(out, dim=1)


def _fill_vwap(views: torch.Tensor, prior: torch.Tensor, schema: FeatureSchema) -> None:
    """Fill empty VWAP buckets in place: the last one, else ``prior``, else the mid."""
    index = schema.optional_index("vwap")
    if index is None:
        return
    values = views[:, index]  # (K, L)
    # The prior is bucket 0 of the scan, so a leading gap finds it.
    seeded = torch.cat((prior[:, None], values), dim=1)
    at = torch.arange(seeded.shape[1], device=values.device).expand_as(seeded)
    source = at.masked_fill(torch.isnan(seeded), 0).cummax(dim=1).values
    filled = seeded.gather(1, source)[:, 1:]
    if has_mid(schema):
        mid = schema.optional_index("mid")
        if mid is not None:
            middle = views[:, mid]
        else:
            bid, ask = (views[:, schema.role_index(r)] for r in _QUOTE_ROLES[:2])
            middle = (bid + ask) / 2
        filled = torch.where(torch.isnan(filled), middle, filled)
    values.copy_(filled)


def _normalize(
    views: torch.Tensor, groups: list[tuple[torch.Tensor, bool]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardize each group in place over its finite values; ``(K, G)`` means and scales."""
    means, scales = [], []
    for index, log_transform in groups:
        values = views.index_select(1, index)
        if log_transform:
            values = torch.log1p(values)
        finite = torch.isfinite(values)
        count = finite.sum(dim=(1, 2)).to(torch.float64)  # 0 gives NaN statistics
        mean = values.masked_fill(~finite, 0).sum(dim=(1, 2)) / count
        centered = values - mean[:, None, None]
        square = centered.masked_fill(~finite, 0).square().sum(dim=(1, 2))
        scale = torch.sqrt(square / count + EPS)
        standardized = (centered / scale[:, None, None]).masked_fill(~finite, NAN)
        views.index_copy_(1, index, standardized)
        means.append(mean)
        scales.append(scale)
    if not groups:
        empty = views.new_empty((len(views), 0))
        return empty, empty
    return torch.stack(means, dim=1), torch.stack(scales, dim=1)


class FinancialViewReducer:
    """Reduce raw windows to views on ``device`` (default: CUDA if available).

    Returns views a network can take, with remaining NaNs zeroed as
    ``build_cell_views`` does. Statistics are over a group's finite values, so
    one missing bar does not blank the rest of its group.
    """

    def __init__(
        self,
        *,
        schema: FeatureSchema | None = None,
        groups: list[tuple[list[int], bool]] | None = None,
        device: str | torch.device | None = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.schema = default_schema(schema)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.out_dtype = out_dtype
        self.groups = build_norm_groups(self.schema) if groups is None else list(groups)

        # Index tensors live on the device, so a cell uploads only its data.
        self._groups = [
            (torch.tensor(cols, dtype=torch.long, device=self.device), bool(log))
            for cols, log in self.groups
        ]

    @torch.no_grad()
    def reduce(
        self,
        window: torch.Tensor | np.ndarray,
        factor: int,
        prior_vwap: torch.Tensor | np.ndarray,
        *,
        lead: int = 0,
        non_blocking: bool = False,
    ) -> ReducedCell:
        """Reduce a raw ``(K, W, C)`` window, ``factor`` rows to a token.

        The first ``lead`` rows of ``window`` are dropped, on the device.
        ``non_blocking`` returns before a pinned ``window`` has been copied to
        the GPU: pass it only for a window nothing will write to again.
        """
        raw = torch.as_tensor(window).to(self.device, non_blocking=non_blocking)
        prior = torch.as_tensor(prior_vwap).to(self.device, torch.float64)
        raw = raw[:, lead:]
        quotes = _decision_quotes(raw, self.schema)
        views = _aggregate(raw, int(factor), self.schema)
        _fill_vwap(views, prior, self.schema)
        means, scales = _normalize(views, self._groups)
        views = views.nan_to_num(nan=0.0)
        return ReducedCell(views.to(self.out_dtype), means, scales, quotes)


def read_and_reduce_cell(
    store: Market1TStore,
    cell: SampledCell,
    reducer: FinancialViewReducer,
    *,
    out: torch.Tensor | None = None,
    pin: bool | None = None,
) -> tuple[ReducedCell, ReadStats]:
    """Read a cell and the VWAPs before it in one read, and reduce it.

    ``out`` ``(K, W, C)`` is a buffer to read into, free to reuse on return.
    Otherwise the window is read into memory pinned (``pin``) when the reducer
    is on a GPU, and copied there without waiting.
    """
    if pin is None:
        pin = reducer.device.type == "cuda"
    read = store.day(cell.day_id).read_with_prior(
        cell.local_indices,
        cell.draw.start_row,
        cell.draw.window,
        out=out,
        pin=pin and out is None,
    )
    reduced = reducer.reduce(
        read.block,
        cell.draw.aggregation,
        read.prior_vwap,
        lead=read.lead,
        non_blocking=out is None,
    )
    return reduced, read.stats
