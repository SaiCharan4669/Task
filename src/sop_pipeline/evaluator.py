from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sop_pipeline.models import RUBRIC_WEIGHTS


def evaluate_run(
    all_items: list[dict[str, Any]],
    approved: list[dict[str, Any]],
    review_queue: list[dict[str, Any]],
    gaps: list[str],
    gold_key_path: Path | None = None,
    rejected_count: int = 0,
    publication_status: str | None = None,
    publication_block_reasons: list[str] | None = None,
    contradictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scored_items = all_items
    if not any(it.get("verification") or it.get("review") for it in all_items):
        scored_items = [*approved, *review_queue]
    item_count = len(scored_items)
    total = max(1, item_count)
    valid_schema = sum(1 for it in scored_items if it.get("deterministic_valid"))
    exact_quotes = sum(
        1
        for it in scored_items
        if "QUOTE_NOT_EXACT_SUBSTRING_IN_SPAN" not in it.get("validation_reasons", [])
        and not any(r.startswith("SPAN_NOT_FOUND:") for r in it.get("validation_reasons", []))
    )
    verified_support = sum(1 for it in scored_items if bool(it.get("verification", {}).get("supported")))
    safety_clean = sum(
        1
        for it in scored_items
        if bool(it.get("review", {}).get("safety_ok")) or it.get("status") == "APPROVED_BY_HUMAN"
    )
    citation_complete = sum(1 for it in scored_items if bool((it.get("citation") or {}).get("complete")))

    quote_score = exact_quotes / total
    schema_score = valid_schema / total
    support_score = verified_support / total
    citation_score = citation_complete / total
    gap_penalty = min(0.5, 0.1 * len(gaps))
    safety_score = max(0.0, (safety_clean / total) - gap_penalty)

    gold_score = 1.0 if item_count > 0 else 0.0
    gold_summary: dict[str, Any] | None = None
    if gold_key_path and gold_key_path.exists():
        gold = json.loads(gold_key_path.read_text(encoding="utf-8"))
        expected_chapters = set(gold.get("expected_chapters", []))
        actual_chapters = {it.get("chapter") for it in approved}
        chap_recall = len(expected_chapters & actual_chapters) / max(1, len(expected_chapters))
        min_approved = int(gold.get("min_approved_items", 1))
        volume_ratio = min(1.0, len(approved) / max(1, min_approved))
        gold_score = round(0.6 * chap_recall + 0.4 * volume_ratio, 4)
        gold_summary = {
            "chapter_recall": round(chap_recall, 4),
            "approved_volume_ratio": round(volume_ratio, 4),
            "missing_expected_chapters": sorted(expected_chapters - actual_chapters),
        }

    total_score = (
        quote_score * RUBRIC_WEIGHTS["quote_grounding"]
        + schema_score * RUBRIC_WEIGHTS["schema_modality_validity"]
        + support_score * RUBRIC_WEIGHTS["span_to_claim_support"]
        + safety_score * RUBRIC_WEIGHTS["safety_gap_coverage"]
        + citation_score * RUBRIC_WEIGHTS["citation_completeness"]
        + gold_score * RUBRIC_WEIGHTS["gold_key_alignment"]
    )

    pub_status = publication_status or ("PUBLISHED" if approved and not gaps and not contradictions else "BLOCKED")
    pub_reasons = list(publication_block_reasons or [])
    if not pub_reasons and pub_status == "BLOCKED":
        if not approved:
            pub_reasons.append("NO_APPROVED_ITEMS")
        pub_reasons.extend(gaps)

    return {
        "overall_score_100": round(total_score * 100, 2),
        "publication_status": pub_status,
        "publication_block_reasons": pub_reasons,
        "counts": {
            "candidate_items": len(all_items),
            "approved_items": len(approved),
            "review_queue_items": len(review_queue),
            "rejected_items": rejected_count,
            "detected_gaps": len(gaps),
            "cross_chapter_contradictions": len(contradictions or []),
        },
        "detected_gaps": gaps,
        "contradictions": contradictions or [],
        "subscores_100": {
            "quote_grounding": round(quote_score * 100, 2),
            "schema_modality_validity": round(schema_score * 100, 2),
            "span_to_claim_support": round(support_score * 100, 2),
            "safety_gap_coverage": round(safety_score * 100, 2),
            "citation_completeness": round(citation_score * 100, 2),
            "gold_key_alignment": round(gold_score * 100, 2),
        },
        "gold_key_evaluation": gold_summary,
    }