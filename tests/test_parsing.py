import json

import pytest

from pd_pipeline.parsing import ParseErrorType as E
from pd_pipeline.parsing import normalize_for_match, parse_llm_output

NOTE = "CT 03/2024: new hepatic lesions, consistent with progression. Mother had  breast cancer."
VALID = {
    "supporting_evidence": ["CT 03/2024: new hepatic lesions, consistent with progression."],
    "clinical_reasoning": "Most recent CT shows new lesions.",
    "classification": "PD",
    "confidence_score": 0.92,
}
BODY = json.dumps(VALID)


def with_(**changes):
    d = dict(VALID)
    for k, v in changes.items():
        if v is ...:
            d.pop(k)
        else:
            d[k] = v
    return json.dumps(d)


# ---------------------------------------------------------------- recoverable mess
@pytest.mark.parametrize(
    "raw",
    [
        BODY,
        f"```json\n{BODY}\n```",
        f"```\n{BODY}\n```",
        f"```JSON {BODY}```",
        f"```json\n{BODY}",                                  # fence never closed
        f"Sure! Here is the answer:\n{BODY}\nHope this helps.",
        f"Answer {{see below}}:\n{BODY}",                    # stray braces in prose
        f"{BODY}\n{BODY}",                                   # two objects -> first one
        f"  \n\t{BODY}  \n",
    ],
    ids=["bare", "fence-json", "fence-plain", "fence-inline", "fence-unclosed", "prose",
         "stray-braces", "two-objects", "whitespace"],
)
def test_recovers_valid_answer_from_messy_wrapping(raw):
    res = parse_llm_output(raw, source_text=NOTE)
    assert res.ok, res.error_detail
    assert res.record.classification == "PD" and res.record.label == 1


def test_braces_inside_string_values_are_not_structure():
    raw = with_(clinical_reasoning="Uses {curly} braces } and { inside a string.")
    assert parse_llm_output(raw, source_text=NOTE).ok


def test_integer_confidence_is_accepted():
    assert parse_llm_output(with_(confidence_score=1), source_text=NOTE).ok


# ---------------------------------------------------------------- failures by type
@pytest.mark.parametrize(
    "raw, finish_reason, expected",
    [
        ("", None, E.EMPTY_OUTPUT),
        ("   \n ", None, E.EMPTY_OUTPUT),
        (None, None, E.EMPTY_OUTPUT),
        ("I'm sorry, I cannot classify this note.", None, E.NO_JSON_FOUND),
        (BODY[:40], None, E.TRUNCATED),
        (f"```json\n{BODY[:60]}", None, E.TRUNCATED),
        (f"Here {{x}} is: {BODY[:50]}", None, E.TRUNCATED),           # stray brace before truncation
        (BODY, "length", E.TRUNCATED),                                 # server says it was cut off
        (repr(VALID), None, E.INVALID_JSON),                           # Python dict, single quotes
        (BODY[:-1] + ",}", None, E.INVALID_JSON),                      # trailing comma
        ('{"classification": PD}', None, E.INVALID_JSON),
    ],
    ids=["empty", "blank", "none", "prose-only", "truncated", "truncated-fence",
         "truncated-after-stray-brace", "finish-length", "single-quotes", "trailing-comma", "bare-word"],
)
def test_classifies_unparseable_output(raw, finish_reason, expected):
    res = parse_llm_output(raw, finish_reason=finish_reason, source_text=NOTE)
    assert not res.ok
    assert res.error_type is expected
    assert res.error_detail


@pytest.mark.parametrize(
    "raw",
    [
        with_(classification="Progressive Disease"),
        with_(classification="pd"),
        with_(confidence_score=1.7),
        with_(confidence_score=-0.1),
        with_(confidence_score="0.9"),            # strict: no string coercion
        with_(confidence_score=True),             # strict: bool is not a number
        BODY.replace("0.92", "NaN"),              # json.loads accepts NaN; the schema must not
        with_(clinical_reasoning=...),
        with_(extra_field="x"),
        with_(supporting_evidence=[]),            # PD without evidence
        with_(supporting_evidence="a string, not a list"),
        with_(supporting_evidence=["a", "b", "c", "d"]),
        with_(clinical_reasoning=""),
        "[1, 2, 3]".replace("[", "{\"x\": [", 1) + "}",
    ],
    ids=["label-text", "label-case", "conf>1", "conf<0", "conf-str", "conf-bool", "conf-nan",
         "missing-key", "extra-key", "pd-no-evidence", "evidence-str", "evidence>3",
         "empty-reasoning", "unrelated-object"],
)
def test_schema_violations(raw):
    res = parse_llm_output(raw, source_text=NOTE)
    assert res.error_type is E.SCHEMA_VIOLATION, res
    assert res.record is None


def test_non_pd_may_have_no_evidence():
    raw = with_(classification="Non-PD", supporting_evidence=[], confidence_score=0.55)
    res = parse_llm_output(raw, source_text=NOTE)
    assert res.ok and res.record.label == 0
    assert res.record.p_pd == pytest.approx(0.45)


# ---------------------------------------------------------------- evidence verification
def test_fabricated_quote_is_rejected():
    raw = with_(supporting_evidence=["PET-CT confirms progression."])
    res = parse_llm_output(raw, source_text=NOTE)
    assert res.error_type is E.UNVERIFIED_EVIDENCE


def test_quote_matching_tolerates_whitespace_case_and_curly_quotes():
    note = "Impression: “Progressive   disease” on\nimaging."
    raw = with_(supporting_evidence=['impression: "progressive disease" on imaging.'])
    assert parse_llm_output(raw, source_text=note).ok


def test_quote_matching_tolerates_hebrew_niqqud_and_bidi_marks():
    assert normalize_for_match("‏הַמַּחֲלָה") == normalize_for_match("המחלה")


def test_evidence_check_is_skipped_without_source():
    raw = with_(supporting_evidence=["not in any note"])
    assert parse_llm_output(raw).ok
