"""Mock of an on-prem LLM call that returns realistic, *messy* output.

``call_local_llm(text) -> dict`` mirrors the response of an OpenAI-compatible
server such as vLLM: the generated string is in ``"text"`` and the stop reason
in ``"finish_reason"``. The Part-2 JSON lives inside ``"text"``, so the parser
works on what a real model returns, not on a ready-made Python dict.

Most answers are clean. A configurable share are corrupted the way real model
output gets corrupted, so the parser and the failure counters are exercised:

====================  ======================================================
kind                  what the model "does"
====================  ======================================================
clean                 bare JSON object
fenced                wraps the JSON in a ```json code fence
prose                 adds conversational filler before and after the JSON
truncated             is cut off mid-object (finish_reason = "length")
invalid_json          Python-style single quotes, or a trailing comma
schema_violation      wrong label, out-of-range or string confidence, missing
                      or extra key
no_json               answers in prose only
fabricated_quote      cites "evidence" that is not in the note
call_failure          the request times out (raises ``LLMCallError``)
====================  ======================================================

The output is a deterministic function of (seed, note text), so runs are
reproducible. The labels are random, so metrics on random gold labels should
come out near chance, which is the expected sanity check.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, fields
from typing import Dict, List

MOCK_MODEL_ID = "mock-local-llm-v1"

CORRUPTION_KINDS = (
    "fenced",
    "prose",
    "truncated",
    "invalid_json",
    "schema_violation",
    "no_json",
    "fabricated_quote",
    "call_failure",
)


class LLMCallError(RuntimeError):
    """The model call itself failed (timeout, connection reset, server error)."""


@dataclass(frozen=True)
class MockConfig:
    """Per-answer probabilities of each corruption kind; the rest are clean."""

    seed: int = 0
    fenced: float = 0.15
    prose: float = 0.10
    truncated: float = 0.04
    invalid_json: float = 0.04
    schema_violation: float = 0.04
    no_json: float = 0.02
    fabricated_quote: float = 0.03
    call_failure: float = 0.02

    def __post_init__(self) -> None:
        probs = [getattr(self, k) for k in CORRUPTION_KINDS]
        if any(p < 0 for p in probs) or sum(probs) > 1.0 + 1e-9:
            raise ValueError("corruption probabilities must be >= 0 and sum to <= 1")

    @classmethod
    def only(cls, kind: str, seed: int = 0) -> "MockConfig":
        """A config that always produces ``kind`` ("clean" for no corruption)."""
        zero = {f.name: 0.0 for f in fields(cls) if f.name != "seed"}
        if kind != "clean":
            if kind not in CORRUPTION_KINDS:
                raise ValueError(f"unknown kind {kind!r}")
            zero[kind] = 1.0
        return cls(seed=seed, **zero)


DEFAULT_CONFIG = MockConfig()

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|,(?=[A-Z][A-Z /&-]+:)")
_FABRICATED_QUOTE = "Restaging CT confirms unequivocal progressive disease with new hepatic metastases."


def _rng_for(text: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}\x00{text}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _verbatim_sentences(text: str) -> List[str]:
    """Candidate evidence: sentences that occur verbatim in the note."""
    candidates = []
    for chunk in _SENTENCE_SPLIT_RE.split(text):
        chunk = chunk.strip(" ,")
        if 20 <= len(chunk) <= 400 and chunk in text:
            candidates.append(chunk)
    return candidates


def _clean_payload(text: str, rng: random.Random) -> Dict:
    p_pd = rng.betavariate(0.7, 0.7)
    is_pd = p_pd >= 0.5
    sentences = _verbatim_sentences(text) or [text.strip()[:200]]
    n_quotes = rng.randint(1, 2) if is_pd else rng.randint(0, 2)
    evidence = rng.sample(sentences, k=min(n_quotes, len(sentences)))
    # Key order follows Part 2.3: evidence and reasoning before the label.
    return {
        "supporting_evidence": evidence,
        "clinical_reasoning": "Mock answer: no clinical reasoning was performed.",
        "classification": "PD" if is_pd else "Non-PD",
        "confidence_score": round(max(p_pd, 1.0 - p_pd), 3),
    }


def _schema_violation(payload: Dict, rng: random.Random) -> Dict:
    bad = dict(payload)
    variant = rng.randrange(5)
    if variant == 0:
        bad["classification"] = "Progressive Disease"
    elif variant == 1:
        bad["confidence_score"] = 1.7
    elif variant == 2:
        bad["confidence_score"] = "high"
    elif variant == 3:
        del bad["clinical_reasoning"]
    else:
        bad["note_summary"] = "extra key the schema does not allow"
    return bad


def _pick_kind(rng: random.Random, config: MockConfig) -> str:
    draw, cumulative = rng.random(), 0.0
    for kind in CORRUPTION_KINDS:
        cumulative += getattr(config, kind)
        if draw < cumulative:
            return kind
    return "clean"


def call_local_llm(text: str, config: MockConfig = DEFAULT_CONFIG) -> Dict:
    """Simulate one call to a local LLM for one clinical note.

    Returns a response dict ``{"text", "finish_reason", "model", "mock_kind"}``.
    ``mock_kind`` is ground truth about the injected corruption, used only by
    tests; the pipeline never reads it.

    Raises:
        LLMCallError: for a simulated timeout (``call_failure``).
    """
    rng = _rng_for(text, config.seed)
    kind = _pick_kind(rng, config)
    payload = _clean_payload(text, rng)
    finish_reason = "stop"

    if kind == "call_failure":
        raise LLMCallError("simulated timeout after 60 s waiting for the inference server")

    if kind == "fabricated_quote":
        payload.update(classification="PD", supporting_evidence=[_FABRICATED_QUOTE])
    if kind == "schema_violation":
        payload = _schema_violation(payload, rng)

    body = json.dumps(payload, ensure_ascii=False)
    if kind == "fenced":
        out = f"```json\n{body}\n```"
    elif kind == "prose":
        out = f"Sure! Here is the classification for this note:\n{body}\nLet me know if you need anything else."
    elif kind == "truncated":
        out = body[: rng.randint(len(body) // 3, len(body) - 2)]
        finish_reason = "length"
    elif kind == "invalid_json":
        out = repr(payload) if rng.random() < 0.5 else body[:-1] + ",}"
    elif kind == "no_json":
        out = "I'm sorry, but I cannot determine the disease status from this note."
    else:
        out = body

    return {"text": out, "finish_reason": finish_reason, "model": MOCK_MODEL_ID, "mock_kind": kind}
