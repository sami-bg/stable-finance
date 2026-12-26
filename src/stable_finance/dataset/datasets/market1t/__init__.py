"""Market-1T: the Polygon-derived one-second US-equity dataset.

One processing pipeline, one module per step:

``spec``      its nine-column schema, NYSE calendar and clock, store locations
``ingest``    raw Polygon parquet to the stores; the industry map
``views``     sessions to model inputs: grid rebuild, views, panels, cells
``daystore``  one trading day's record, its labels, and evaluation inputs read from days
``store``     many days in one pack, with one ticker vocabulary
``sampler``   training cells of a store, in a resumable order local in days
``reducer``   cells to normalized views in torch, on the GPU when there is one
``industry``  the monthly industry map, as a shared lookup table
``tables``    monthly cross-section tables of the targets

Labels are defined by the generic :class:`~stable_finance.dataset.objective.Objective`
and computed by :mod:`stable_finance.dataset.outcomes`; everything else here
is Market-1T's own.
"""

from stable_finance.dataset.datasets.market1t.daystore import (
    DayRecord,
    DaySidecars,
    compute_day_sidecars,
)
from stable_finance.dataset.datasets.market1t.industry import (
    IndustryLookup,
    industry_codes,
)
from stable_finance.dataset.datasets.market1t.sampler import (
    CrossSectionalCellSampler,
    SampledCell,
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

# ``reducer`` imports torch, which reading data does not need.
_REDUCER_EXPORTS = frozenset(
    {"FinancialViewReducer", "ReducedCell", "read_and_reduce_cell"}
)


def __getattr__(name: str):
    if name in _REDUCER_EXPORTS:
        from stable_finance.dataset.datasets.market1t import reducer

        return getattr(reducer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "EASTERN_TIME",
    "MARKET_SCHEMA",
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
    "compute_day_sidecars",
    "industry_codes",
    "market1t_timeline",
    "read_and_reduce_cell",
    "standard_open_est",
    "timeline_bounds_est",
]
