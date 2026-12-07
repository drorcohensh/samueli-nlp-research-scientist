"""The end-to-end loop: note text -> LLM call -> parse/validate -> one result row."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import pandas as pd

from pd_pipeline.data import ID_COL, TEXT_COL
from pd_pipeline.llm_mock import LLMCallError, call_local_llm
from pd_pipeline.parsing import ParseErrorType, ParseResult, parse_llm_output
from pd_pipeline.prompts import detect_injection

logger = logging.getLogger(__name__)

LLMFn = Callable[[str], Dict]

RESULT_COLUMNS = [
    ID_COL, "parse_ok", "error_type", "error_detail", "classification", "pred_label",
    "confidence_score", "p_pd", "n_evidence", "injection_flag", "needs_review",
    "finish_reason", "raw_output",
]


class PDClassificationPipeline:
    """Classify each note with an LLM and turn every answer into one auditable row.

    Each note produces exactly one row, success or failure. Failures carry a
    specific ``error_type`` and are counted in ``self.failure_counts``. They are
    never dropped and never defaulted to a label. The raw model output is kept
    for audit and re-scoring (Part 2.6).
    """

    def __init__(self, llm_fn: LLMFn = call_local_llm, verify_evidence: bool = True):
        self.llm_fn = llm_fn
        self.verify_evidence = verify_evidence
        self.failure_counts: Counter = Counter()

    def classify_note(self, note_id, text: str) -> Dict:
        raw: Optional[str] = None
        finish_reason: Optional[str] = None
        try:
            response = self.llm_fn(text)
        except LLMCallError as exc:
            result = ParseResult.failure(ParseErrorType.LLM_CALL_FAILED, str(exc))
        else:
            if not isinstance(response, dict) or not isinstance(response.get("text"), (str, type(None))):
                result = ParseResult.failure(
                    ParseErrorType.MALFORMED_RESPONSE, f"unexpected response object: {type(response).__name__}"
                )
            else:
                raw, finish_reason = response.get("text"), response.get("finish_reason")
                result = parse_llm_output(
                    raw, finish_reason=finish_reason, source_text=text if self.verify_evidence else None
                )

        injection = detect_injection(text)
        row = {
            ID_COL: note_id,
            "parse_ok": result.ok,
            "error_type": result.error_type.value if result.error_type else None,
            "error_detail": result.error_detail or None,
            "classification": None, "pred_label": pd.NA, "confidence_score": None,
            "p_pd": None, "n_evidence": None,
            "injection_flag": injection,
            "needs_review": (not result.ok) or injection,
            "finish_reason": finish_reason,
            "raw_output": raw,
        }
        if result.ok:
            rec = result.record
            row.update(
                classification=rec.classification, pred_label=rec.label,
                confidence_score=rec.confidence_score, p_pd=rec.p_pd,
                n_evidence=len(rec.supporting_evidence),
            )
        else:
            self.failure_counts[result.error_type.value] += 1
            logger.warning("note %s: %s - %s", note_id, result.error_type.value, result.error_detail)
        return row

    def run(self, df: pd.DataFrame, text_col: str = TEXT_COL, id_col: str = ID_COL) -> pd.DataFrame:
        """Classify every note in ``df``; returns one result row per input row, same order."""
        self.failure_counts = Counter()
        rows = [self.classify_note(nid, txt) for nid, txt in zip(df[id_col], df[text_col])]
        out = pd.DataFrame(rows, columns=RESULT_COLUMNS)
        out["pred_label"] = out["pred_label"].astype("Int64")
        n_fail = sum(self.failure_counts.values())
        logger.info("Classified %d notes: %d valid, %d failed", len(out), len(out) - n_fail, n_fail)
        return out


def format_failure_summary(counts: Counter, n_total: int) -> str:
    """Failure counts by error type, in a fixed order (zeros included)."""
    lines = ["PARSE / CALL FAILURES BY TYPE"]
    for et in ParseErrorType:
        lines.append(f"  {et.value:<22} {counts.get(et.value, 0):>4}")
    total = sum(counts.values())
    lines.append(f"  {'total':<22} {total:>4} / {n_total} ({total / n_total:.1%})" if n_total else "  total 0")
    return "\n".join(lines)


def merge_predictions(notes: pd.DataFrame, results: pd.DataFrame, id_col: str = ID_COL) -> pd.DataFrame:
    """Join gold labels and predictions on note id, checking that nothing was lost or duplicated."""
    merged = notes.merge(results, on=id_col, how="left", validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError("some notes have no pipeline result")
    return merged.drop(columns="_merge")


def run_pipeline(notes: pd.DataFrame, pipeline: Optional[PDClassificationPipeline] = None) -> Tuple[pd.DataFrame, Counter]:
    pipeline = pipeline or PDClassificationPipeline()
    results = pipeline.run(notes)
    return merge_predictions(notes, results), pipeline.failure_counts
