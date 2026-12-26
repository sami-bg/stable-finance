"""Market-1T: the Polygon-derived one-second US-equity dataset.

One processing pipeline, one module per step:

``spec``      its nine-column schema, NYSE calendar and clock, store locations
``ingest``    raw Polygon parquet to the stores; the industry map
``views``     sessions to model inputs: grid rebuild, views, panels, cells
``daystore``  one trading day's record, its labels, and evaluation inputs read from days
``store``     many days in one pack, with one ticker vocabulary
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

__all__ = [
    "EASTERN_TIME",
    "MARKET_SCHEMA",
    "DayRecord",
    "DaySidecars",
    "IndustryLookup",
    "Market1TCalendar",
    "Market1TStore",
    "MarketSchedule",
    "compute_day_sidecars",
    "industry_codes",
    "market1t_timeline",
    "standard_open_est",
    "timeline_bounds_est",
]
