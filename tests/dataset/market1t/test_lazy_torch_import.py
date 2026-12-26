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
