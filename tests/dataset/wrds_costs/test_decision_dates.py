"""The vectorized trading-day lookup against one conversion per decision."""

import datetime as dt

import numpy as np

from stable_finance.dataset.datasets.wrds_costs import decision_dates
from stable_finance.dataset.datasets.wrds_costs.spec import EASTERN_TIME


def test_decision_dates_match_a_conversion_per_stamp_across_dst():
    start = int(dt.datetime(2024, 3, 9, tzinfo=dt.UTC).timestamp())
    fall = int(dt.datetime(2024, 11, 2, tzinfo=dt.UTC).timestamp())
    stamps = np.r_[start : start + 3 * 86_400 : 977, fall : fall + 3 * 86_400 : 977]
    expected = [
        dt.datetime.fromtimestamp(s, EASTERN_TIME).strftime("%Y-%m-%d")
        for s in stamps.tolist()
    ]
    np.testing.assert_array_equal(decision_dates(stamps), expected)
    np.testing.assert_array_equal(
        decision_dates(stamps.astype("datetime64[s]")), expected
    )
    grid = stamps[:6].reshape(2, 3)
    assert decision_dates(grid).tolist() == np.reshape(expected[:6], (2, 3)).tolist()
