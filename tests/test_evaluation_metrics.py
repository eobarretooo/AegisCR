"""Metric sanity checks on hand-computable cases (synthetic)."""

from __future__ import annotations

from aegiscr.evaluation.metrics import classification_report, mot_metrics


def test_classification_report_counts() -> None:
    rep = classification_report([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")])
    assert rep["accuracy"] == 0.75
    assert rep["per_class"]["a"] == {"support": 2, "tp": 1, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.5, "f1": 0.6667}
    assert rep["confusion"] == {"a->b": 1}


def test_mot_perfect_and_switch() -> None:
    gt = [{1: (0.0, 0.0), 2: (5.0, 5.0)}] * 4
    assert mot_metrics(gt, [{10: (0.0, 0.0), 20: (5.0, 5.0)}] * 4) == {
        "IDF1": 1.0, "MOTA": 1.0, "IDSW": 0, "FRAG": 0, "TP": 8, "FP": 0, "FN": 0, "GT": 8
    }
    # Object 1 changes hypothesis id halfway: one switch; best id mapping keeps 6 of 8 matches -> IDF1 = 12 / 16
    hyp = [{10: (0.0, 0.0), 20: (5.0, 5.0)}] * 2 + [{11: (0.0, 0.0), 20: (5.0, 5.0)}] * 2
    m = mot_metrics(gt, hyp)
    assert m["IDSW"] == 1 and m["MOTA"] == 1 - 1 / 8 and m["IDF1"] == 0.75


def test_mot_fragmentation_and_misses() -> None:
    gt = [{1: (0.0, 0.0)}] * 4
    hyp = [{7: (0.0, 0.0)}, {}, {7: (0.0, 0.0)}, {7: (9.0, 9.0)}]
    m = mot_metrics(gt, hyp)
    assert (m["TP"], m["FN"], m["FP"], m["FRAG"]) == (2, 2, 1, 1)


def test_mot_matching_is_optimal_and_inputs_aligned() -> None:
    """PR #1 review: greedy matching undercounts; mismatched frame lists must not be silently truncated."""
    import pytest

    # Greedy would pair gt 1 with hyp 10 (0.4) and leave gt 2 unmatched; the optimum matches both.
    gt = [{1: (0.0, 0.0), 2: (0.9, 0.0)}]
    hyp = [{10: (0.4, 0.0), 11: (-0.5, 0.0)}]
    assert mot_metrics(gt, hyp, radius=0.6)["TP"] == 2
    with pytest.raises(ValueError):
        mot_metrics(gt, hyp + hyp)
