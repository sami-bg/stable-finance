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
        "stable_finance",
        "stable_finance.dataset",
        "stable_finance.dataset.datasets.market1t",
        "stable_finance.dataset.datasets.wrds_costs",
        "stable_finance.evaluation.events",
    ],
)
def test_module_import_does_not_load_torch(module: str) -> None:
    code = f"import {module}; import sys; assert 'torch' not in sys.modules"
    env = {**os.environ, "PYTHONPATH": _SRC}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_the_reducer_loads_torch_only_when_asked_for() -> None:
    code = """
import sys
from stable_finance.dataset.datasets import market1t
assert "FinancialViewReducer" in dir(market1t)
assert "torch" not in sys.modules
market1t.FinancialViewReducer, market1t.ReducedCell, market1t.read_and_reduce_cell
assert "torch" in sys.modules
assert not hasattr(market1t, "missing")
"""
    env = {**os.environ, "PYTHONPATH": _SRC}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
