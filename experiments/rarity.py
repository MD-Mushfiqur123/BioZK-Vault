"""MAF binning and rank-based endpoints (AUPRC / AUROC) in pure numpy.

AUPRC is the average-precision definition (step-wise sum over the
precision-recall curve), matching sklearn's `average_precision_score`
on binary labels; AUROC uses the Mann-Whitney rank statistic with
tie handling. No sklearn dependency.
"""

from __future__ import annotations

import numpy as np

from .data import RARE_BIN, maf_bins


def rare_mask(maf: np.ndarray) -> np.ndarray:
    return maf_bins(maf) == RARE_BIN


def auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision over the ranked score list."""
    y = np.asarray(y_true).astype(bool)
    if y.sum() == 0 or y.all():
        raise ValueError("AUPRC undefined without both classes")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    # Precision at each threshold, right-padded for the step integral.
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U based AUROC with mid-ranks for ties."""
    y = np.asarray(y_true).astype(bool)
    if y.sum() == 0 or y.all():
        raise ValueError("AUROC undefined without both classes")
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = y.sum()
    n_neg = (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_ci(values: np.ndarray, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI (for the 95% CIs over seeds)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(values), size=(2000, len(values)))
    stats = values[idx].mean(axis=1)
    lo = np.quantile(stats, alpha / 2)
    hi = np.quantile(stats, 1 - alpha / 2)
    return float(lo), float(hi)
