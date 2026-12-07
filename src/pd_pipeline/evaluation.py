"""Evaluation of PD predictions against gold labels (pandas + scikit-learn).

Design decisions (see also answers/Home_Assignment_Answers.pdf, Part 3):

* **Missing gold labels are excluded, never imputed.** They are counted and
  reported. An unknown truth cannot be scored, and treating it as Non-PD would
  invent true and false negatives.
* **Parse failures are not hidden.** Metrics are reported in two scopes:
  - ``end_to_end``: every labelled note. A failed answer counts as "not
    flagged" (prediction 0, PD score 0.0), which is what happens in production
    when no valid answer comes back. This is the honest system-level number.
  - ``parsed_only``: only notes with a valid answer. This is the model's
    quality when it does answer. Its gap to ``end_to_end`` is the cost of
    failures.
* **Confidence is converted to a PD score** (``p_pd``) before ROC-AUC, because
  ``confidence_score`` is confidence in the model's own label (Part 2.3).
* **Uncertainty is reported.** Percentile bootstrap 95% CIs for F1 and ROC-AUC;
  small test sets give wide intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

Interval = Tuple[float, float]


@dataclass
class ScopeMetrics:
    """Metrics for one evaluation scope (one set of notes)."""

    scope: str
    n: int
    n_pd: int
    confusion: pd.DataFrame
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    ci: Dict[str, Interval] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()


@dataclass
class EvaluationReport:
    n_records: int
    n_missing_gold: int
    n_labelled: int
    n_failed_among_labelled: int
    scopes: Dict[str, ScopeMetrics]

    @property
    def coverage(self) -> float:
        """Share of labelled notes that received a valid answer."""
        if not self.n_labelled:
            return float("nan")
        return 1.0 - self.n_failed_among_labelled / self.n_labelled


def _check_binary(values: pd.Series, name: str) -> None:
    bad = set(pd.unique(values.dropna())) - {0, 1}
    if bad:
        raise ValueError(f"{name} must contain only 0/1 (or missing); found {sorted(bad)}")


def _bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray, n_boot: int, seed: int
) -> Dict[str, Interval]:
    """Percentile 95% CIs for PD-class F1 and ROC-AUC (resamples with one class are skipped for AUC)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1s.append(f1_score(y_true[idx], y_pred[idx], pos_label=1, zero_division=0))
        if len(np.unique(y_true[idx])) == 2:
            aucs.append(roc_auc_score(y_true[idx], score[idx]))

    def pct(xs):
        return (float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))) if xs else (np.nan, np.nan)

    return {"f1": pct(f1s), "roc_auc": pct(aucs)}


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray, scope: str,
    n_bootstrap: int = 1000, seed: int = 0,
) -> ScopeMetrics:
    """Confusion matrix, PD-class precision/recall/F1, ROC-AUC and PR-AUC for one scope."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    score = np.asarray(score, dtype=float)
    notes = []

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    confusion = pd.DataFrame(
        cm,
        index=pd.Index(["Non-PD", "PD"], name="gold"),
        columns=pd.Index(["Non-PD", "PD"], name="predicted"),
    )
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    if not y_pred.any():
        notes.append("no PD predictions: precision and F1 set to 0 by convention")

    if len(np.unique(y_true)) < 2:
        roc_auc = pr_auc = float("nan")
        notes.append("only one gold class present: ROC-AUC and PR-AUC are undefined")
    else:
        roc_auc = roc_auc_score(y_true, score)
        pr_auc = average_precision_score(y_true, score)

    ci = _bootstrap_ci(y_true, y_pred, score, n_bootstrap, seed) if n_bootstrap and len(y_true) else {}
    return ScopeMetrics(
        scope=scope, n=len(y_true), n_pd=int(y_true.sum()), confusion=confusion,
        precision=float(precision), recall=float(recall), f1=float(f1),
        roc_auc=float(roc_auc), pr_auc=float(pr_auc), ci=ci, notes=tuple(notes),
    )


def evaluate(
    df: pd.DataFrame,
    label_col: str = "gold_label",
    pred_col: str = "pred_label",
    score_col: str = "p_pd",
    ok_col: str = "parse_ok",
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> EvaluationReport:
    """Evaluate predictions against gold labels; see the module docstring for the rules."""
    for col in (label_col, pred_col, score_col, ok_col):
        if col not in df.columns:
            raise KeyError(f"missing column {col!r}")
    _check_binary(df[label_col], label_col)
    _check_binary(df[pred_col], pred_col)

    labelled = df[df[label_col].notna()]
    ok = labelled[ok_col].astype(bool)
    if labelled.loc[ok, [pred_col, score_col]].isna().any().any():
        raise ValueError("rows marked parse_ok must have a prediction and a score")

    y_true = labelled[label_col].astype(int).to_numpy()
    scopes = {
        "end_to_end": compute_metrics(
            y_true,
            labelled[pred_col].where(ok, 0).astype(int).to_numpy(),
            labelled[score_col].where(ok, 0.0).astype(float).to_numpy(),
            "end_to_end", n_bootstrap, seed,
        ),
    }
    if ok.any():
        parsed = labelled[ok]
        scopes["parsed_only"] = compute_metrics(
            parsed[label_col].astype(int).to_numpy(),
            parsed[pred_col].astype(int).to_numpy(),
            parsed[score_col].astype(float).to_numpy(),
            "parsed_only", n_bootstrap, seed,
        )

    return EvaluationReport(
        n_records=len(df),
        n_missing_gold=int(df[label_col].isna().sum()),
        n_labelled=len(labelled),
        n_failed_among_labelled=int((~ok).sum()),
        scopes=scopes,
    )


def _fmt(x: float) -> str:
    return "n/a" if x != x else f"{x:.3f}"  # x != x is True only for NaN


def _fmt_ci(ci: Optional[Interval]) -> str:
    return "" if not ci or ci[0] != ci[0] else f"  [95% CI {ci[0]:.3f}-{ci[1]:.3f}]"


def format_report(report: EvaluationReport) -> str:
    lines = [
        "EVALUATION",
        f"  records: {report.n_records}  |  excluded (no gold label): {report.n_missing_gold}"
        f"  |  evaluated: {report.n_labelled}",
        f"  valid model answers among evaluated: {report.n_labelled - report.n_failed_among_labelled}"
        f"/{report.n_labelled} (coverage {_fmt(report.coverage)})",
    ]
    for m in report.scopes.values():
        lines += [
            "",
            f"[{m.scope}]  n={m.n}, gold PD={m.n_pd} (prevalence {_fmt(m.n_pd / m.n if m.n else float('nan'))})",
            "  Confusion matrix (rows = gold, columns = predicted):",
            *("    " + row for row in m.confusion.to_string().splitlines()),
            f"  PD precision: {_fmt(m.precision)}",
            f"  PD recall:    {_fmt(m.recall)}",
            f"  PD F1:        {_fmt(m.f1)}{_fmt_ci(m.ci.get('f1'))}",
            f"  ROC-AUC:      {_fmt(m.roc_auc)}{_fmt_ci(m.ci.get('roc_auc'))}",
            f"  PR-AUC:       {_fmt(m.pr_auc)}  (no-skill baseline = prevalence)",
            *(f"  note: {n}" for n in m.notes),
        ]
    return "\n".join(lines)
