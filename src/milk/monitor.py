"""Stage 4 monitoring helpers: PSI drift and MAE per group."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between a reference and a new sample.

    Bin edges: `bins` equal-width bins over the range of the reference
    (expected) data. The outer edges are opened to -inf / +inf so new values
    outside the old range still land in the first or last bin.
    PSI = sum((a% - e%) * ln(a% / e%)).
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    edges = np.linspace(expected.min(), expected.max(), bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf

    e_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    a_pct = np.histogram(actual, bins=edges)[0] / len(actual)

    # avoid log(0) / division by zero for empty bins
    e_pct = np.clip(e_pct, eps, None)
    a_pct = np.clip(a_pct, eps, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def psi_table(ref: pd.DataFrame, new: pd.DataFrame, columns, bins: int = 10) -> dict:
    return {col: round(psi(ref[col], new[col], bins), 4) for col in columns}


def mae_by_group(y_true, y_pred, groups) -> dict:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                       "g": np.asarray(groups)})
    return {
        str(g): round(float(mean_absolute_error(part["y"], part["p"])), 4)
        for g, part in df.groupby("g")
    }
