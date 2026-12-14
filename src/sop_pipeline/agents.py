from __future__ import annotations

import json
from typing import Any, Callable

from sop_pipeline.models import SourceSpan
from sop_pipeline.providers import LLMProvider


def _serialize_span(span: SourceSpan) -> dict[str, Any]:
    return {
        "span_id": span.span_id,
        "doc_id": span.doc_id,
        "page": span.page,
        "clause_anchor": span.clause_anchor,
        "text": span.text,
    }


def run_extractor_agent(
    provider: LLMProvider,
    spans: list[SourceSpan],
    batch_size: int = 6,
    on_batch_complete: Callable[[list[SourceSpan], list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    system_prompt = (
        "EXTRACTOR_AGENT\n"
        "Extract structured SOP items from synthetic crisis policy/guide spans.\n"
        "Each item must include: item_id, chapter, modality (MUST|SHOULD|MAY), claim, source_quote, span_id.\n"
        "source_quote must be an exact substring from the referenced span. Return JSON {\"items\": [...]}."
    )
    collected: list[dict[str, Any]] = []
    size = max(1, batch_size)
    for start in range(0, len(spans), size):
        batch = spans[start : start + size]
        user_prompt = "JSON_PAYLOAD:\n" + json.dumps(
            {"blocks": [_serialize_span(s) for s in batch]},
            indent=2,
        )
        result = provider.complete_json(system_prompt, user_prompt, {"items": []})
        items = result.get("items", [])
        batch_items = items if isinstance(items, list) else []
        collected.extend(batch_items)
        if on_batch_complete is not None:
            on_batch_complete(batch, batch_items)
    return collected


def repair_extractor_item(
    provider: LLMProvider,
    item: dict[str, Any],
    span: SourceSpan | None,
) -> list[dict[str, Any]]:
    """Re-run extractor on a single span to repair placeholder/grounding failures."""
    if span is None:
        return [item]
    system_prompt = (
        "EXTRACTOR_AGENT\n"
        "Repair the failed SOP item using exact text from the referenced span with NO placeholders.\n"
        "Each item must include: item_id, chapter, modality (MUST|SHOULD|MAY), claim, source_quote, span_id.\n"
        "Return JSON {\"items\": [...]}."
    )
    user_prompt = "JSON_PAYLOAD:\n" + json.dumps(
        {
            "repair_target": item,
            "blocks": [_serialize_span(span)],
        },
        indent=2,
    )
    result = provider.complete_json(system_prompt, user_prompt, {"items": []})
    items = result.get("items", [])
    if isinstance(items, list) and items:
        attempts = int(item.get("repair_attempts") or 0) + 1
        target_quote = str(item.get("source_quote") or "").lower()
        target_claim = str(item.get("claim") or "").lower()
        candidates = [c for c in items if isinstance(c, dict)]
        if len(candidates) > 1 and (target_quote or target_claim):
            # Pick the extracted sentence closest to the item being repaired so sibling sentences aren't duplicated.
            def _sim(cand: dict[str, Any]) -> tuple[int, int]:
                cq = str(cand.get("source_quote") or "").lower()
                cc = str(cand.get("claim") or "").lower()
                exact = int(cq == target_quote or cc == target_claim)
                overlap = len(set(cq.split()) & set(target_quote.split())) + len(set(cc.split()) & set(target_claim.split()))
                return (exact, overlap)

            candidates = [max(candidates, key=_sim)]
        repaired: list[dict[str, Any]] = []
        for cand in candidates:
            merged = dict(cand)
            merged["repair_attempts"] = attempts
            repaired.append(merged)
        if repaired:
            return repaired
    fallback = dict(item)
    fallback["repair_attempts"] = int(item.get("repair_attempts") or 0) + 1
    return [fallback]


def run_verifier_agent(provider: LLMProvider, item: dict[str, Any], span: SourceSpan | None) -> dict[str, Any]:
    system_prompt = (
        "VERIFIER_AGENT\n"
        "Verify whether span_text contains item.source_quote and supports item.claim without unsupported claims.\n"
        "Return JSON {\"item_id\": ..., \"supported\": bool, \"confidence\": float, \"reason\": str}."
    )
    user_prompt = "JSON_PAYLOAD:\n" + json.dumps(
        {
            "item": item,
            "span_text": span.text if span else "",
        },
        indent=2,
    )
    return provider.complete_json(
        system_prompt,
        user_prompt,
        {"item_id": item.get("item_id"), "supported": False, "confidence": 0.0, "reason": "Verifier fallback"},
    )


def run_reviewer_agent(provider: LLMProvider, item: dict[str, Any], span: SourceSpan | None) -> dict[str, Any]:
    system_prompt = (
        "REVIEWER_AGENT\n"
        "Audit synthetic crisis SOP item for clinical safety, least-invasive care, supervision, and documentation gaps.\n"
        "Return JSON {\"item_id\": ..., \"safety_ok\": bool, \"flags\": [str], \"notes\": str}."
    )
    user_prompt = "JSON_PAYLOAD:\n" + json.dumps(
        {
            "item": item,
            "span_text": span.text if span else "",
        },
        indent=2,
    )
    return provider.complete_json(
        system_prompt,
        user_prompt,
        {"item_id": item.get("item_id"), "safety_ok": False, "flags": ["REVIEWER_FALLBACK"], "notes": "Fallback"},
    )