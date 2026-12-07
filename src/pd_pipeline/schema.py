"""The Part-2 output contract as a strict Pydantic model.

The model rejects anything the JSON Schema in Part 2.3 rejects: unknown keys,
labels outside {"PD", "Non-PD"}, a confidence outside [0, 1] (or NaN/inf),
strings or booleans where a number is expected, more than three quotes, and a
"PD" label with no supporting evidence.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from typing_extensions import Annotated

Label = Literal["PD", "Non-PD"]
EvidenceQuote = Annotated[str, StringConstraints(min_length=3, max_length=400)]


class PDClassification(BaseModel):
    """One validated model answer for one clinical note."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    classification: Label
    confidence_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    supporting_evidence: List[EvidenceQuote] = Field(max_length=3)
    clinical_reasoning: str = Field(min_length=1, max_length=800)

    @model_validator(mode="after")
    def _pd_requires_evidence(self) -> "PDClassification":
        if self.classification == "PD" and not self.supporting_evidence:
            raise ValueError("a 'PD' classification must cite at least one supporting quote")
        return self

    @property
    def label(self) -> int:
        """Binary label: 1 = PD, 0 = Non-PD."""
        return int(self.classification == "PD")

    @property
    def p_pd(self) -> float:
        """Score for PD, for ranking metrics such as ROC-AUC.

        ``confidence_score`` is the model's confidence in *its own* label, not
        P(PD). A Non-PD answer with confidence 0.9 therefore maps to 0.1.
        """
        return self.confidence_score if self.classification == "PD" else 1.0 - self.confidence_score
