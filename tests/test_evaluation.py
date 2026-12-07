import numpy as np
import pandas as pd
import pytest

from pd_pipeline.evaluation import evaluate, format_report


def frame(gold, pred, score, ok=None):
    n = len(gold)
    return pd.DataFrame({
        "gold_label": pd.array(gold, dtype="Int64"),
        "pred_label": pd.array(pred, dtype="Int64"),
        "p_pd": pd.array(score, dtype="Float64"),
        "parse_ok": ok if ok is not None else [True] * n,
    })


def test_hand_computed_metrics():
    # TP=2, FN=1, FP=1, TN=2
    df = frame([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0], [0.9, 0.8, 0.4, 0.7, 0.2, 0.1])
    m = evaluate(df, n_bootstrap=0).scopes["end_to_end"]
    assert m.confusion.loc["PD", "PD"] == 2 and m.confusion.loc["PD", "Non-PD"] == 1
    assert m.confusion.loc["Non-PD", "PD"] == 1 and m.confusion.loc["Non-PD", "Non-PD"] == 2
    assert m.precision == pytest.approx(2 / 3)
    assert m.recall == pytest.approx(2 / 3)
    assert m.f1 == pytest.approx(2 / 3)
    # pairs (pos, neg) ranked correctly: 0.9, 0.8 beat all 3 negatives; 0.4 beats 0.2, 0.1 -> 8/9
    assert m.roc_auc == pytest.approx(8 / 9)


def test_missing_gold_labels_are_excluded_and_counted_not_imputed():
    gold = [1, 0, None, None, 1, 0]
    df = frame(gold, [1, 0, 1, 1, 1, 0], [0.9, 0.1, 0.9, 0.9, 0.8, 0.2])
    report = evaluate(df, n_bootstrap=0)
    assert report.n_missing_gold == 2 and report.n_labelled == 4
    m = report.scopes["end_to_end"]
    assert m.n == 4 and m.confusion.to_numpy().sum() == 4
    assert m.precision == 1.0                   # imputing 0 for the NAs would add 2 false positives


def test_parse_failures_count_as_missed_end_to_end_but_not_parsed_only():
    df = frame([1, 1, 0, 0], [1, None, 0, None], [0.9, None, 0.2, None], ok=[True, False, True, False])
    report = evaluate(df, n_bootstrap=0)
    e2e, parsed = report.scopes["end_to_end"], report.scopes["parsed_only"]
    assert report.n_failed_among_labelled == 2 and report.coverage == 0.5
    assert e2e.n == 4 and e2e.recall == 0.5     # the failed PD note was not flagged
    assert parsed.n == 2 and parsed.recall == 1.0


def test_single_class_gives_nan_auc_with_explanation():
    m = evaluate(frame([0, 0, 0], [0, 1, 0], [0.1, 0.6, 0.2]), n_bootstrap=0).scopes["end_to_end"]
    assert np.isnan(m.roc_auc) and any("one gold class" in n for n in m.notes)
    assert m.f1 == 0.0


def test_rejects_non_binary_labels():
    with pytest.raises(ValueError):
        evaluate(frame([1, 2, 0], [1, 0, 0], [0.9, 0.1, 0.1]), n_bootstrap=0)


def test_rejects_ok_rows_without_score():
    with pytest.raises(ValueError):
        evaluate(frame([1, 0], [1, 0], [0.9, None]), n_bootstrap=0)


def test_bootstrap_ci_brackets_point_estimate_and_report_prints():
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 2, 200)
    score = np.clip(gold * 0.4 + rng.random(200) * 0.6, 0, 1)
    df = frame(gold.tolist(), (score >= 0.5).astype(int).tolist(), score.tolist())
    report = evaluate(df, n_bootstrap=300, seed=1)
    m = report.scopes["end_to_end"]
    lo, hi = m.ci["roc_auc"]
    assert lo <= m.roc_auc <= hi
    text = format_report(report)
    assert "Confusion matrix" in text and "ROC-AUC" in text and "95% CI" in text
