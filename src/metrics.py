"""
metrics.py - Evaluation metrics and statistical tests (implemented from first
principles so that every number in the paper can be traced to this file).

Metrics (Sokolova and Lapalme, 2009):
    accuracy, per-class precision / recall / F1, macro-averaged F1,
    Cohen's (1960) kappa, and two ordinal measures because the classes are
    ordered (unacc < acc < good < vgood): mean absolute ordinal error and the
    rate of "severe" errors (two or more levels away from the truth).

Statistical tests:
    * McNemar's test on paired predictions (Dietterich, 1998).
    * Corrected resampled t-test for repeated k-fold CV (Nadeau and Bengio, 2003).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .data import CLASSES

K = len(CLASSES)


def confusion(y_true, y_pred, k: int = K) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm  # rows = actual, columns = predicted


def per_class(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    pred_tot = cm.sum(axis=0).astype(float)
    true_tot = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred_tot, out=np.zeros_like(tp), where=pred_tot > 0)
    recall = np.divide(tp, true_tot, out=np.zeros_like(tp), where=true_tot > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": true_tot}


def kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def summary(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion(y_true, y_pred)
    pc = per_class(cm)
    present = pc["support"] > 0          # macro-average over classes present
    dist = np.abs(y_true - y_pred)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(pc["f1"][present].mean()),
        "kappa": kappa(cm),
        "ordinal_mae": float(dist.mean()),
        "severe_error_rate": float((dist >= 2).mean()),
        **{f"f1_{c}": float(pc["f1"][i]) for i, c in enumerate(CLASSES)},
        **{f"precision_{c}": float(pc["precision"][i]) for i, c in enumerate(CLASSES)},
        **{f"recall_{c}": float(pc["recall"][i]) for i, c in enumerate(CLASSES)},
    }


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNemar's test with continuity correction (exact binomial if b+c < 25)."""
    a_ok = np.asarray(pred_a) == np.asarray(y_true)
    b_ok = np.asarray(pred_b) == np.asarray(y_true)
    b = int((a_ok & ~b_ok).sum())  # A right, B wrong
    c = int((~a_ok & b_ok).sum())  # A wrong, B right
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    if b + c < 25:
        p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
        return {"b": b, "c": c, "statistic": float("nan"), "p_value": p}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1))}


def corrected_resampled_ttest(diffs, n_train: int, n_test: int) -> dict:
    """Nadeau and Bengio (2003) corrected t-test for r x k-fold CV differences."""
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return {"mean_diff": float(d.mean()), "t": float("inf"), "p_value": 0.0}
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return {"mean_diff": float(d.mean()), "t": float(t), "p_value": float(p)}


def stratified_kfold(y, k: int, rng: np.random.Generator):
    """Yield (train_idx, test_idx) with class proportions preserved."""
    y = np.asarray(y)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    all_idx = np.arange(len(y))
    for f in folds:
        test = np.array(sorted(f))
        train = np.setdiff1d(all_idx, test)
        yield train, test


def stratified_sample(y, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of a stratified random sample (at least one instance per class)."""
    y = np.asarray(y)
    chosen = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = max(1, int(round(fraction * len(idx))))
        chosen.extend(rng.choice(idx, size=n, replace=False).tolist())
    return np.array(sorted(chosen))
