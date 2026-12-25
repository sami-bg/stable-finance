"""Market-1T: the Polygon-derived one-second US-equity dataset.

``spec``      nine-column schema, NYSE calendar and clock, store locations
``ingest``    raw Polygon parquet to sharded ``Market1TStore`` ``SeriesPack``; FF49 industry map
``store``     multi-day / month-sharded ``SeriesPack`` store with ``RecordIndex`` + sidecars
``daystore``  per-day ``SeriesPack`` store, compact sidecars, labels, and evaluation inputs
``sampler``   2D ``CrossSectionalCellSampler`` on ``EpochSampler(shuffle="windowed")`` + ``CounterRng``
``reducer``   fast batched PyTorch GPU/CPU ``FinancialViewReducer``
``views``     sessions to model inputs: grid rebuild, views, panels, cells
``tables``    monthly cross-section tables of the targets
"""

from stable_finance.dataset.datasets.market1t.daystore import (
    DayRecord,
    DaySidecars,
    IndustryLookup,
    compute_day_sidecars,
    industry_codes,
)
from stable_finance.dataset.datasets.market1t.sampler import (
    CounterRng,
    CrossSectionalCellSampler,
    SampledCell,
    chronological_splits,
)
from stable_finance.dataset.datasets.market1t.spec import (
    EASTERN_TIME,
    MARKET_SCHEMA,
    Market1TCalendar,
    MarketSchedule,
    market1t_timeline,
    standard_open_est,
    timeline_bounds_est,
)
from stable_finance.dataset.datasets.market1t.store import Market1TStore

_LAZY_REDUCER_EXPORTS = frozenset(
    {
        "FinancialViewReducer",
        "ReducedCell",
        "read_and_reduce_cell",
    }
)


def __getattr__(name: str):
    if name in _LAZY_REDUCER_EXPORTS:
        from stable_finance.dataset.datasets.market1t import reducer as _reducer

        return getattr(_reducer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "EASTERN_TIME",
    "MARKET_SCHEMA",
    "CounterRng",
    "CrossSectionalCellSampler",
    "DayRecord",
    "DaySidecars",
    "FinancialViewReducer",
    "IndustryLookup",
    "Market1TCalendar",
    "Market1TStore",
    "MarketSchedule",
    "ReducedCell",
    "SampledCell",
    "chronological_splits",
    "compute_day_sidecars",
    "industry_codes",
    "market1t_timeline",
    "read_and_reduce_cell",
    "standard_open_est",
    "timeline_bounds_est",
]
