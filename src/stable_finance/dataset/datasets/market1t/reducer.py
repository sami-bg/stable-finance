"""Fast batched PyTorch GPU (with CPU fallback) financial view reducer.

Reads raw ``(K, W, C)`` windows directly from ``SeriesPack.read(..., out=buf, pin=...)``
and runs schema-driven batched reductions:

* ``aggregate_cell`` (``last``, ``first``, ``min``, ``max``, ``mean``, ``sum``, ``vwap``)
  with ``float64`` precision for sums, means, and VWAPs.
* ``prior_vwap``-seeded vectorized ``ffill_vwap`` via ``torch.cummax`` + ``torch.gather``,
  with midpoint fallback only where quotes are valid (``bid > 0`` and ``ask >= bid``).
* Grouped ``log1p`` and ``float64`` per-group standardization returning natural-unit
  ``(normalization_means, normalization_scales)`` and natural-unit decision ``quotes``.
* Strictly preserves load-bearing ``NaN`` quote semantics: unquoted or crossed quotes
  (``bid <= 0`` or ``ask < bid``) remain ``NaN`` and are never zero-filled.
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


@dataclass(frozen=True)
class ReducedCell:
    """Reduced, normalized views and natural-unit metadata for one cross-sectional cell."""

    views: torch.Tensor                  # (K, C, L) in out_dtype
    normalization_means: torch.Tensor    # (K, G) float64 natural-unit group means
    normalization_scales: torch.Tensor   # (K, G) float64 natural-unit group scales
    quotes: torch.Tensor | None          # (K, 4) float64 natural-unit [bid, ask, bid_sz, ask_sz]


def _extract_decision_quotes(
    window_ck: torch.Tensor,
    schema: FeatureSchema,
) -> torch.Tensor | None:
    """Extract natural-unit decision quotes ``(K, 4)`` float64, masking crossed/unquoted as NaN."""
    if not schema.has("bid_price", "ask_price"):
        return None
    bid_col = schema.role_index("bid_price")
    ask_col = schema.role_index("ask_price")
    last_bar = window_ck[:, :, -1].to(dtype=torch.float64)
    bid = last_bar[:, bid_col]
    ask = last_bar[:, ask_col]
    valid = torch.isfinite(bid) & torch.isfinite(ask) & (bid > 0.0) & (ask >= bid)
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=window_ck.device)
    clean_bid = torch.where(valid, bid, nan)
    clean_ask = torch.where(valid, ask, nan)
    if schema.has("bid_size", "ask_size"):
        bsz = last_bar[:, schema.role_index("bid_size")]
        asz = last_bar[:, schema.role_index("ask_size")]
        clean_bsz = torch.where(valid & torch.isfinite(bsz), bsz, nan)
        clean_asz = torch.where(valid & torch.isfinite(asz), asz, nan)
    else:
        clean_bsz = torch.full_like(clean_bid, float("nan"))
        clean_asz = torch.full_like(clean_ask, float("nan"))
    return torch.stack((clean_bid, clean_ask, clean_bsz, clean_asz), dim=-1)


def _aggregate_torch(
    window_ck: torch.Tensor,
    factor: int,
    schema: FeatureSchema,
) -> torch.Tensor:
    """Schema-driven batched aggregation ``(K, C, W) -> (K, C, W // factor)`` in float64."""
    k, c, w = window_ck.shape
    if factor < 1 or w % factor != 0:
        raise ValueError(f"window {w} is not a multiple of factor {factor}")
    if c != len(schema.columns):
        raise ValueError(f"expected {len(schema.columns)} channels, got {c}")
    if factor == 1:
        return window_ck.to(dtype=torch.float64).clone()

    t_out = w // factor
    part = window_ck.reshape(k, c, t_out, factor)
    out = torch.empty((k, c, t_out), dtype=torch.float64, device=window_ck.device)
    rules = schema.aggregation_rules
    weight_col = volume_index(schema)
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=window_ck.device)

    for col_idx, col_name in enumerate(schema.columns):
        rule = rules[col_name]
        vals = part[:, col_idx]  # (K, T, factor)
        if rule == "last":
            out[:, col_idx] = vals[..., -1].to(dtype=torch.float64)
        elif rule == "first":
            out[:, col_idx] = vals[..., 0].to(dtype=torch.float64)
        elif rule == "mean":
            out[:, col_idx] = torch.nanmean(vals.to(dtype=torch.float64), dim=-1)
        elif rule == "max":
            out[:, col_idx] = vals.amax(dim=-1).to(dtype=torch.float64)
        elif rule == "min":
            out[:, col_idx] = vals.amin(dim=-1).to(dtype=torch.float64)
        elif rule == "sum":
            out[:, col_idx] = vals.to(dtype=torch.float64).sum(dim=-1)
        elif rule == "vwap":
            if weight_col is None:
                out[:, col_idx] = vals.to(dtype=torch.float64).sum(dim=-1) / float(factor)
                continue
            vol = part[:, weight_col].to(dtype=torch.float64)
            total = vol.sum(dim=-1)
            products = vals.to(dtype=torch.float64) * vol
            numerator = torch.nan_to_num(products, nan=0.0).sum(dim=-1)
            out[:, col_idx] = torch.where(total > 0.0, numerator / total, nan)
        else:
            raise ValueError(f"unsupported aggregation rule: {rule!r}")
    return out


def _ffill_vwap_torch(
    views: torch.Tensor,
    prior_vwap: torch.Tensor,
    schema: FeatureSchema,
) -> None:
    """In-place ``prior_vwap``-seeded forward fill of VWAP using ``torch.cummax`` + ``gather``.

    Falls back to midpoint only where quotes are valid (``bid > 0`` and
    ``ask >= bid``); crossed or unquoted bars stay ``NaN``.
    """
    vwap_col = schema.optional_index("vwap")
    if vwap_col is None:
        return
    vals = views[:, vwap_col, :]  # (K, L) float64
    k, length = vals.shape
    if k == 0 or length == 0:
        return

    prior = prior_vwap.to(device=vals.device, dtype=torch.float64)
    seed_mask = torch.isnan(vals[:, 0]) & torch.isfinite(prior)
    if seed_mask.any():
        vals[seed_mask, 0] = prior[seed_mask]

    missing = torch.isnan(vals)
    if missing.any():
        idx = torch.arange(length, device=vals.device, dtype=torch.long).unsqueeze(0).expand(k, length)
        src = torch.where(missing, torch.zeros_like(idx), idx)
        cum_idx, _ = torch.cummax(src, dim=1)
        filled = torch.gather(vals, dim=1, index=cum_idx)
        vals.copy_(filled)

    still_missing = torch.isnan(vals)
    if still_missing.any() and has_mid(schema):
        mid_col = schema.optional_index("mid")
        if mid_col is not None:
            mid = views[:, mid_col, :]
        else:
            bid = views[:, schema.role_index("bid_price"), :]
            ask = views[:, schema.role_index("ask_price"), :]
            valid_quote = torch.isfinite(bid) & torch.isfinite(ask) & (bid > 0.0) & (ask >= bid)
            nan = torch.tensor(float("nan"), dtype=torch.float64, device=vals.device)
            mid = torch.where(valid_quote, 0.5 * (bid + ask), nan)
        vals[still_missing] = mid[still_missing]


def _mask_invalid_quotes_torch(views: torch.Tensor, schema: FeatureSchema) -> None:
    """Enforce load-bearing ``NaN`` semantics for crossed or non-positive quotes."""
    if not schema.has("bid_price", "ask_price"):
        return
    bid_col = schema.role_index("bid_price")
    ask_col = schema.role_index("ask_price")
    bid = views[:, bid_col, :]
    ask = views[:, ask_col, :]
    invalid = (~torch.isfinite(bid)) | (~torch.isfinite(ask)) | (bid <= 0.0) | (ask < bid)
    if invalid.any():
        nan = torch.tensor(float("nan"), dtype=views.dtype, device=views.device)
        views[:, bid_col, :] = torch.where(invalid, nan, bid)
        views[:, ask_col, :] = torch.where(invalid, nan, ask)


def _normalize_torch(
    views: torch.Tensor,
    groups: list[tuple[list[int], bool]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place grouped ``log1p`` + ``float64`` standardization preserving ``NaN`` slots.

    Returns ``(means, scales)``, each ``(K, G)`` float64 in natural (post-log1p)
    units. Population variance (``ddof=0``) matches :func:`normalize_cell`
    exactly on finite cells while never zero-filling ``NaN`` quote entries.
    """
    k = views.shape[0]
    g_count = len(groups)
    device = views.device
    means = torch.empty((k, g_count), dtype=torch.float64, device=device)
    scales = torch.empty((k, g_count), dtype=torch.float64, device=device)
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=device)

    for g, (indices, log_transform) in enumerate(groups):
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=device)
        vals = views.index_select(1, idx_t)  # (K, g_c, L) float64
        if log_transform:
            vals = torch.where(vals >= 0.0, torch.log1p(torch.clamp(vals, min=0.0)), nan)
        finite = torch.isfinite(vals)
        if finite.all():
            mean = vals.mean(dim=(1, 2))
            var = vals.var(dim=(1, 2), unbiased=False)
            scale = torch.sqrt(var + EPS)
            standardized = (vals - mean[:, None, None]) / scale[:, None, None]
        else:
            count = finite.sum(dim=(1, 2)).to(dtype=torch.float64)
            has_any = count > 0.0
            safe_count = torch.clamp(count, min=1.0)
            sum_v = torch.where(finite, vals, torch.zeros_like(vals)).sum(dim=(1, 2))
            mean = torch.where(has_any, sum_v / safe_count, nan)
            diff = torch.where(finite, vals - mean[:, None, None], torch.zeros_like(vals))
            var = torch.where(has_any, (diff * diff).sum(dim=(1, 2)) / safe_count, nan)
            scale = torch.where(has_any, torch.sqrt(var + EPS), nan)
            standardized = torch.where(
                finite,
                (vals - mean[:, None, None]) / scale[:, None, None],
                nan,
            )
        views.index_copy_(1, idx_t, standardized)
        means[:, g] = mean
        scales[:, g] = scale

    return means, scales


class FinancialViewReducer:
    """Fast batched PyTorch GPU/CPU reducer for Market-1T cross-sectional cells."""

    def __init__(
        self,
        *,
        schema: FeatureSchema | None = None,
        groups: list[tuple[list[int], bool]] | None = None,
        device: str | torch.device | None = None,
        out_dtype: torch.dtype = torch.float32,
        preserve_quote_nan: bool = True,
    ) -> None:
        self.schema = default_schema(schema)
        self.groups = build_norm_groups(self.schema) if groups is None else list(groups)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.out_dtype = out_dtype
        self.preserve_quote_nan = bool(preserve_quote_nan)

    def reduce(
        self,
        window: torch.Tensor | np.ndarray,
        factor: int,
        prior_vwap: torch.Tensor | np.ndarray,
        *,
        channel_first: bool = False,
    ) -> ReducedCell:
        """Reduce a raw ``(K, W, C)`` (or ``(K, C, W)`` if ``channel_first=True``) cell."""
        win_t = window if isinstance(window, torch.Tensor) else torch.as_tensor(window)
        prior_t = (
            prior_vwap
            if isinstance(prior_vwap, torch.Tensor)
            else torch.as_tensor(prior_vwap, dtype=torch.float64)
        )
        non_blocking = self.device.type == "cuda" and win_t.is_pinned()
        win_dev = win_t.to(device=self.device, non_blocking=non_blocking)
        prior_dev = prior_t.to(device=self.device, dtype=torch.float64, non_blocking=non_blocking)

        window_ck = win_dev if channel_first else win_dev.permute(0, 2, 1)
        quotes = _extract_decision_quotes(window_ck, self.schema)
        views = _aggregate_torch(window_ck, int(factor), self.schema)
        if self.preserve_quote_nan:
            _mask_invalid_quotes_torch(views, self.schema)
        _ffill_vwap_torch(views, prior_dev, self.schema)
        means, scales = _normalize_torch(views, self.groups)

        if not self.preserve_quote_nan:
            views = torch.nan_to_num(views, nan=0.0)
        else:
            # Non-quote channels (volume, n_trades) may still replace rare NaN with 0,
            # while quote/spread-bearing price channels strictly preserve load-bearing NaN.
            quote_cols: set[int] = set()
            for role in ("bid_price", "ask_price", "mid", "vwap", "high", "low", "close"):
                col = self.schema.optional_index(role)
                if col is not None:
                    quote_cols.add(col)
            for col_idx in range(views.shape[1]):
                if col_idx not in quote_cols:
                    views[:, col_idx, :] = torch.nan_to_num(views[:, col_idx, :], nan=0.0)

        return ReducedCell(
            views=views.to(dtype=self.out_dtype),
            normalization_means=means,
            normalization_scales=scales,
            quotes=quotes,
        )


def read_and_reduce_cell(
    store: Market1TStore,
    cell: SampledCell,
    reducer: FinancialViewReducer,
    *,
    out: torch.Tensor | None = None,
    pin: bool | None = None,
    share: bool = False,
) -> tuple[ReducedCell, ReadStats]:
    """Read a :class:`SampledCell` from ``SeriesPack`` and reduce it on GPU/CPU.

    Uses ``pin=True`` automatically when the reducer targets CUDA (falling back
    to ``pin=False`` on CPU-only hosts), optional reusable ``out`` buffer, and
    precomputed ``prior_vwap`` sidecars.
    """
    use_pin = (reducer.device.type == "cuda") if pin is None else (bool(pin) and torch.cuda.is_available())
    if out is not None:
        raw_tensor, stats = store.read_cell(
            cell.day_id,
            cell.local_indices,
            cell.draw.start_row,
            cell.draw.window,
            out=out,
            pin=False,
            share=False,
        )
    else:
        raw_tensor, stats = store.read_cell(
            cell.day_id,
            cell.local_indices,
            cell.draw.start_row,
            cell.draw.window,
            pin=use_pin,
            share=share,
        )
    prior = store.prior_vwap(cell.day_id, cell.local_indices, cell.draw.start_row)
    reduced = reducer.reduce(raw_tensor, cell.draw.aggregation, prior, channel_first=False)
    return reduced, stats
