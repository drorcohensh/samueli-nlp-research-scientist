"""Robust parsing and validation of raw LLM output against the Part-2 schema.

Pipeline for one raw string:

1. **Locate** the JSON object: unwrap a Markdown code fence (closed or not),
   skip any leading or trailing prose, and decode the first well-formed JSON
   object with ``json.JSONDecoder.raw_decode``. Braces inside strings and stray
   braces in the prose are handled.
2. **Classify** what failed when no object decodes: no ``{`` at all, an object
   that never closes (truncated), or malformed JSON.
3. **Validate** the decoded object with the strict ``PDClassification`` model.
4. **Verify** (optional, when the source note is given) that every evidence
   quote really occurs in the note. A fabricated quote is a failure, not a
   warning (Part 1 Q1.2e, Part 2.3).

Every failure returns a ``ParseResult`` with a specific ``ParseErrorType`` and a
human-readable detail. Nothing is silently swallowed, and nothing is repaired
into a guess: a broken answer is reported as broken, never defaulted to Non-PD.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from pydantic import ValidationError

from pd_pipeline.schema import PDClassification


class ParseErrorType(str, Enum):
    """Why a model answer could not be used. Values are stable strings for reports."""

    LLM_CALL_FAILED = "llm_call_failed"          # the model call itself raised
    MALFORMED_RESPONSE = "malformed_response"    # the client response lacks the text field
    EMPTY_OUTPUT = "empty_output"                # empty or whitespace-only answer
    NO_JSON_FOUND = "no_json_found"              # prose only, no '{' anywhere
    TRUNCATED = "truncated"                      # finish_reason == "length" or an unclosed object
    INVALID_JSON = "invalid_json"                # a closed but malformed object
    SCHEMA_VIOLATION = "schema_violation"        # valid JSON, wrong keys, types or values
    UNVERIFIED_EVIDENCE = "unverified_evidence"  # a quote that is not in the source note


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing one raw answer: either ``record`` or ``error_type`` is set."""

    record: Optional[PDClassification] = None
    error_type: Optional[ParseErrorType] = None
    error_detail: str = ""

    @property
    def ok(self) -> bool:
        return self.record is not None

    @classmethod
    def failure(cls, error_type: ParseErrorType, detail: str) -> "ParseResult":
        return cls(record=None, error_type=error_type, error_detail=detail)


# ``` or ```json ... ``` ; the closing fence is optional (truncated answers).
_FENCE_RE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\r?\n?(.*?)(?:```|\Z)", re.DOTALL)
_DECODER = json.JSONDecoder()
_JSON_START_RE = re.compile(r"\{\s*[\"'}]")


def _unwrap_fence(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1) if match else text


def _object_closes(text: str, start: int) -> bool:
    """True if the object opened at ``start`` is balanced before the text ends.

    String-aware, so braces inside string values are ignored.
    """
    depth, in_string, escaped = 0, False, False
    for ch in text[start:]:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return True
    return False


def _locate_json_object(text: str) -> Tuple[Optional[dict], Optional[ParseErrorType], str]:
    """Return the first JSON object in ``text``, or an error type and detail."""
    body = _unwrap_fence(text)
    first_brace = body.find("{")
    if first_brace == -1:
        return None, ParseErrorType.NO_JSON_FOUND, "no '{' in the model output"

    last_error = ""
    pos = first_brace
    while pos != -1:
        try:
            obj, _ = _DECODER.raw_decode(body, pos)
        except json.JSONDecodeError as exc:
            last_error = f"{exc.msg} at char {exc.pos}"
        else:
            if isinstance(obj, dict):
                return obj, None, ""
        pos = body.find("{", pos + 1)

    # Judge truncation from the first brace that opens a JSON-looking object
    # ('{' followed by a quote or '}'), so a stray '{' in leading prose is skipped.
    json_like = _JSON_START_RE.search(body)
    start = json_like.start() if json_like else first_brace
    if not _object_closes(body, start):
        return None, ParseErrorType.TRUNCATED, "JSON object is never closed (output cut off)"
    return None, ParseErrorType.INVALID_JSON, last_error or "no decodable JSON object"


def _summarise_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        parts.append(f"{loc}: {err['msg']}")
    more = f" (+{exc.error_count() - 3} more)" if exc.error_count() > 3 else ""
    return "; ".join(parts) + more


_QUOTE_TRANSLATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_WS_RE = re.compile(r"\s+")
# Hebrew points/cantillation (niqqud) and bidi control characters.
_STRIP_RE = re.compile(r"[֑-ׇ‎‏‪-‮⁦-⁩]")


def normalize_for_match(text: str) -> str:
    """Normalisation applied to both quote and note before the substring check.

    Unicode NFKC, curly quotes to straight, Hebrew niqqud and bidi marks
    removed, whitespace collapsed, case-folded. Wording is never changed.
    """
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANSLATION)
    text = _STRIP_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip().casefold()


def find_unsupported_quotes(record: PDClassification, source_text: str) -> list:
    """Evidence quotes that do not occur in the source note (after normalisation)."""
    source = normalize_for_match(source_text)
    return [q for q in record.supporting_evidence if normalize_for_match(q) not in source]


def parse_llm_output(
    raw: Optional[str],
    finish_reason: Optional[str] = None,
    source_text: Optional[str] = None,
) -> ParseResult:
    """Parse and validate one raw model answer.

    Args:
        raw: the text the model generated.
        finish_reason: the server's stop reason. ``"length"`` means the answer was
            cut off and is reported as TRUNCATED even if a prefix happens to parse.
        source_text: the note given to the model. When provided, every evidence
            quote must occur in it.
    """
    if raw is None or not raw.strip():
        return ParseResult.failure(ParseErrorType.EMPTY_OUTPUT, "model returned no text")
    if finish_reason == "length":
        return ParseResult.failure(ParseErrorType.TRUNCATED, "finish_reason == 'length' (max_tokens reached)")

    obj, error_type, detail = _locate_json_object(raw)
    if obj is None:
        return ParseResult.failure(error_type, detail)

    try:
        record = PDClassification.model_validate(obj)
    except ValidationError as exc:
        return ParseResult.failure(ParseErrorType.SCHEMA_VIOLATION, _summarise_validation_error(exc))

    if source_text is not None:
        missing = find_unsupported_quotes(record, source_text)
        if missing:
            shown = "; ".join(repr(q[:60]) for q in missing[:2])
            return ParseResult.failure(
                ParseErrorType.UNVERIFIED_EVIDENCE,
                f"{len(missing)} quote(s) not found in the note: {shown}",
            )
    return ParseResult(record=record)
