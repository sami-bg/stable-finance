"""Ensure Market-1T package imports do not eagerly load PyTorch."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))


@pytest.mark.parametrize(
    "module",
    [
        "stable_finance.dataset.datasets.market1t",
        "stable_finance.dataset.datasets.wrds_costs",
        "stable_finance.evaluation.events",
    ],
)
def test_module_import_does_not_load_torch(module: str) -> None:
    code = f"import {module}; import sys; assert 'torch' not in sys.modules"
    env = {**os.environ, "PYTHONPATH": _SRC}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_market1t_reducer_exports_remain_lazy_accessible() -> None:
    from stable_finance.dataset.datasets.market1t import (
        FinancialViewReducer,
        ReducedCell,
        read_and_reduce_cell,
    )

    assert FinancialViewReducer is not None
    assert ReducedCell is not None
    assert callable(read_and_reduce_cell)
    import torch  # noqa: F401 — loading reducer must pull torch only on access
