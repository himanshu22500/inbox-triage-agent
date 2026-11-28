"""Metric definitions. Small and explicit, so every README number is auditable.

- accuracy: share of items whose prediction equals the gold label.
- macro-F1: unweighted mean of per-class F1 over the classes that occur in the
  gold labels (as with scikit-learn's ``labels=`` set to the gold classes). A
  wrong prediction still costs its gold class recall; a predicted class that
  never occurs in gold (e.g. "billing" on a set with no billing mail, or
  "error") adds no extra zero term. This matters for a dataset that covers
  only some classes.
- binary P/R/F1: for one positive class (e.g. "escalated").
- percentiles: nearest-rank on the sorted values.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence


def accuracy(gold: Sequence[Hashable], pred: Sequence[Hashable]) -> float:
    if not gold:
        return float("nan")
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold)


def per_class(
    gold: Sequence[Hashable], pred: Sequence[Hashable]
) -> dict[str, dict[str, float]]:
    """Precision, recall, F1 and support for every class seen in gold or pred."""
    classes = sorted({*gold, *pred}, key=str)
    out: dict[str, dict[str, float]] = {}
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gold, pred, strict=True))
        fp = sum(g != c and p == c for g, p in zip(gold, pred, strict=True))
        fn = sum(g == c and p != c for g, p in zip(gold, pred, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        out[str(c)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }
    return out


def macro_f1(gold: Sequence[Hashable], pred: Sequence[Hashable]) -> float:
    if not gold:
        return float("nan")
    report = per_class(gold, pred)
    classes = {str(g) for g in gold}
    return sum(report[c]["f1"] for c in classes) / len(classes)


def binary(gold: Sequence[bool], pred: Sequence[bool]) -> dict[str, float]:
    tp = sum(g and p for g, p in zip(gold, pred, strict=True))
    fp = sum((not g) and p for g, p in zip(gold, pred, strict=True))
    fn = sum(g and (not p) for g, p in zip(gold, pred, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positives": tp + fn,
        "predicted": tp + fp,
    }


def confusion(gold: Sequence[Hashable], pred: Sequence[Hashable]) -> dict[str, dict]:
    """{gold: {pred: count}}, only non-zero cells."""
    out: dict[str, Counter] = {}
    for g, p in zip(gold, pred, strict=True):
        out.setdefault(str(g), Counter())[str(p)] += 1
    return {g: dict(c) for g, c in sorted(out.items())}


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else float("nan")


def summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean": mean(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else float("nan"),
    }
