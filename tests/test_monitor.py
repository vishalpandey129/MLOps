import numpy as np
import pandas as pd

from src.milk.monitor import mae_by_group, psi
from src.milk.retrain import split_later


def test_psi_same_data_is_zero():
    x = np.arange(1000)
    assert psi(x, x) < 1e-9


def test_psi_shifted_data_is_large():
    rng = np.random.default_rng(0)
    old = rng.normal(100, 10, 1000)
    new = rng.normal(130, 10, 1000)
    assert psi(old, new) > 0.25


def test_mae_by_group():
    out = mae_by_group([10, 20, 30, 40], [12, 18, 30, 50], ["A", "A", "B", "B"])
    assert out == {"A": 2.0, "B": 5.0}


def test_split_later_sorts_by_date_70_30():
    df = pd.DataFrame({
        "record_id": [f"R{i}" for i in range(10)],
        "date": [f"2026-07-{d:02d}" for d in range(10, 0, -1)],  # reversed
    })
    first, last = split_later(df, 0.7)
    assert len(first) == 7 and len(last) == 3
    assert first["date"].max() < last["date"].min()
