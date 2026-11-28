import math

from inbox_triage.eval import metrics as M
from inbox_triage.eval.runner import sample


def test_accuracy_and_macro_f1_hand_computed():
    gold = ["a", "a", "b", "c"]
    pred = ["a", "b", "b", "b"]
    assert M.accuracy(gold, pred) == 0.5
    report = M.per_class(gold, pred)
    # a: P=1 R=0.5 F1=2/3; b: P=1/3 R=1 F1=0.5; c: F1=0
    assert math.isclose(report["a"]["f1"], 2 / 3)
    assert math.isclose(report["b"]["f1"], 0.5)
    assert report["c"]["f1"] == 0.0 and report["c"]["support"] == 1
    assert math.isclose(M.macro_f1(gold, pred), (2 / 3 + 0.5 + 0) / 3)
    # A predicted class absent from gold adds no zero term.
    assert math.isclose(M.macro_f1(["a", "a"], ["a", "z"]), 2 / 3)


def test_binary_and_confusion():
    b = M.binary([True, True, False, False], [True, False, True, False])
    assert b["precision"] == 0.5 and b["recall"] == 0.5 and b["positives"] == 2
    assert M.confusion(["x", "x", "y"], ["x", "y", "y"]) == {
        "x": {"x": 1, "y": 1},
        "y": {"y": 1},
    }


def test_percentiles_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert M.percentile(values, 50) == 50.0
    assert M.percentile(values, 95) == 95.0
    assert M.percentile([3.0], 95) == 3.0
    assert math.isnan(M.percentile([], 50))
    s = M.summary([1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["mean"] == 2.0 and s["max"] == 3.0


class Row:
    def __init__(self, i):
        self.id = f"e{i:03d}"


def test_sample_is_seeded_and_sorted():
    rows = [Row(i) for i in range(50)]
    a = sample(rows, 10, seed=13)
    b = sample(rows, 10, seed=13)
    assert [r.id for r in a] == [r.id for r in b] == sorted(r.id for r in a)
    assert [r.id for r in sample(rows, 10, seed=14)] != [r.id for r in a]
    assert len(sample(rows, None, seed=1)) == 50
