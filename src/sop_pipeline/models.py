from __future__ import annotations

from dataclasses import dataclass

CHAPTERS: tuple[str, ...] = (
    "CH-01_INTAKE_ACCESS",
    "CH-02_TRIAGE_RISK",
    "CH-03_DEESCALATION_SAFETY",
    "CH-04_ESCALATION_REFERRAL",
    "CH-05_FOLLOWUP_CONTINUITY",
    "CH-06_GOVERNANCE_DOCUMENTATION",
)

MODALITIES: tuple[str, ...] = ("MUST", "SHOULD", "MAY")

RUBRIC_WEIGHTS: dict[str, float] = {
    "quote_grounding": 0.20,
    "schema_modality_validity": 0.15,
    "span_to_claim_support": 0.20,
    "safety_gap_coverage": 0.20,
    "citation_completeness": 0.15,
    "gold_key_alignment": 0.10,
}


@dataclass(frozen=True)
class SourceSpan:
    span_id: str
    doc_id: str
    page: int
    clause_anchor: str
    start_offset: int
    end_offset: int
    text: str