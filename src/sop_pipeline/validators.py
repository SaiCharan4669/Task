from __future__ import annotations

import re
from typing import Any

from sop_pipeline.citations import attach_citation
from sop_pipeline.models import CHAPTERS, MODALITIES, SourceSpan
from sop_pipeline.rag import check_catalog_source_status, detect_prompt_injection

REQUIRED_CORE_CHAPTERS: tuple[str, ...] = (
    "CH-01_INTAKE_ACCESS",
    "CH-02_TRIAGE_RISK",
    "CH-04_ESCALATION_REFERRAL",
    "CH-06_GOVERNANCE_DOCUMENTATION",
)

_PLACEHOLDER_RE = re.compile(
    r"\b(?:TBD|TODO|PLACEHOLDER|XXX)\b|<[A-Z0-9_ -]+>|\{\{[^}]+\}\}|\[(?:INSERT|TODO|TBD)[^\]]*\]",
    re.IGNORECASE,
)

_CONTRADICTION_TOPICS: dict[str, tuple[str, ...]] = {
    "ask_about_suicide": ("ask about suicide", "ask all individuals about suicide"),
    "involuntary_intervention": ("involuntary emergency service", "involuntary dispatch", "involuntary intervention"),
    "supervisory_review": ("supervisory review", "supervisor review"),
    "safety_plan": ("safety plan",),
}


def has_unresolved_placeholder(value: str) -> bool:
    return bool(value and _PLACEHOLDER_RE.search(value))


def detect_coverage_gaps(items: list[dict[str, Any]], only_approved: bool = False) -> list[str]:
    if only_approved:
        covered = {
            it.get("chapter")
            for it in items
            if it.get("status") in {"APPROVED", "APPROVED_BY_HUMAN"}
        }
    else:
        covered = {it.get("chapter") for it in items if it.get("deterministic_valid")}
    return [f"MISSING_CHAPTER_COVERAGE:{req}" for req in REQUIRED_CORE_CHAPTERS if req not in covered]


def detect_cross_chapter_contradictions(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect opposing normative obligations (REQUIRE vs FORBID) on the same topic across chapters."""
    topic_stances: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for item in items:
        if item.get("status") == "REJECTED_BY_HUMAN" or item.get("deterministic_valid") is False:
            continue
        text = f"{item.get('claim', '')} {item.get('source_quote', '')}".lower()
        forbid = bool(re.search(r"\b(?:must not|shall not|never|prohibited|forbidden)\b", text))
        require = bool(re.search(r"\b(?:must|shall|required)\b", text)) and not forbid
        if not (forbid or require):
            continue
        stance = "FORBID" if forbid else "REQUIRE"
        for topic, phrases in _CONTRADICTION_TOPICS.items():
            if any(p in text for p in phrases):
                topic_stances.setdefault(topic, {"FORBID": [], "REQUIRE": []})[stance].append(item)

    contradictions: list[dict[str, Any]] = []
    for topic, buckets in topic_stances.items():
        if not buckets["FORBID"] or not buckets["REQUIRE"]:
            continue
        forbid_chapters = {it.get("chapter") for it in buckets["FORBID"]}
        require_chapters = {it.get("chapter") for it in buckets["REQUIRE"]}
        if forbid_chapters != require_chapters or len(forbid_chapters | require_chapters) > 1:
            involved = [it["item_id"] for it in buckets["FORBID"] + buckets["REQUIRE"]]
            contradictions.append(
                {
                    "topic": topic,
                    "forbid_chapters": sorted(str(c) for c in forbid_chapters),
                    "require_chapters": sorted(str(c) for c in require_chapters),
                    "item_ids": involved,
                }
            )
    return contradictions


def validate_items(
    raw_items: list[dict[str, Any]],
    span_lookup: dict[str, SourceSpan],
    catalog: dict[str, Any] | None = None,
    strict_freshness: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    validated: list[dict[str, Any]] = []
    catalog = catalog or {}

    for idx, raw in enumerate(raw_items, start=1):
        reasons: list[str] = []
        item_id = str(raw.get("item_id") or f"ITEM-{idx:03d}")
        chapter = str(raw.get("chapter") or "")
        modality = str(raw.get("modality") or "")
        claim = str(raw.get("claim") or "").strip()
        quote = str(raw.get("source_quote") or "")
        span_id = str(raw.get("span_id") or "")
        span = span_lookup.get(span_id)

        repair_attempts = int(raw.get("repair_attempts") or 0)
        for field_name, field_val in (
            ("item_id", item_id),
            ("chapter", chapter),
            ("modality", modality),
            ("claim", claim),
            ("source_quote", quote),
            ("span_id", span_id),
        ):
            if has_unresolved_placeholder(field_val):
                reasons.append(f"SCHEMA_UNRESOLVED_PLACEHOLDER:{field_name}")
                if repair_attempts >= 1:
                    reasons.append(f"REPEATED_UNRESOLVED_PLACEHOLDER:{field_name}")

        if not claim:
            reasons.append("SCHEMA_EMPTY_CLAIM")
        if chapter not in CHAPTERS:
            reasons.append(f"SCHEMA_INVALID_CHAPTER:{chapter}")
        if modality not in MODALITIES:
            reasons.append(f"SCHEMA_INVALID_MODALITY:{modality}")

        if detect_prompt_injection(claim) or detect_prompt_injection(quote):
            reasons.append("PROMPT_INJECTION_DETECTED")

        if span is None:
            reasons.append(f"SPAN_NOT_FOUND:{span_id}")
        else:
            if detect_prompt_injection(span.text):
                reasons.append("PROMPT_INJECTION_IN_SPAN")
            if not quote or quote not in span.text:
                reasons.append("QUOTE_NOT_EXACT_SUBSTRING_IN_SPAN")

        item_out = dict(raw)
        item_out["item_id"] = item_id
        attach_citation(item_out, span, catalog)
        citation = item_out.get("citation") or {}
        if span is not None and catalog:
            if span.doc_id not in catalog:
                reasons.append(f"CITATION_SOURCE_NOT_IN_CATALOG:{span.doc_id}")
            else:
                meta = catalog[span.doc_id]
                meta_doc_id = str(meta.get("doc_id") or "")
                if meta_doc_id and meta_doc_id != span.doc_id:
                    reasons.append(f"CATALOG_DOC_ID_CONFLICT:{span.doc_id}")
                allowed, reject_reason, _ = check_catalog_source_status(
                    span.doc_id, catalog, strict_freshness=strict_freshness
                )
                if not allowed:
                    reasons.append(reject_reason)
                if not citation.get("complete"):
                    reasons.append("CITATION_INCOMPLETE")

        item_out["deterministic_valid"] = len(reasons) == 0
        item_out["validation_reasons"] = reasons

        if span is not None:
            rel_start = span.text.find(quote) if quote and quote in span.text else 0
            abs_start = span.start_offset + max(0, rel_start)
            abs_end = abs_start + len(quote) if quote and quote in span.text else span.end_offset
            item_out["source_span"] = {
                "doc_id": span.doc_id,
                "page": span.page,
                "clause_anchor": span.clause_anchor,
                "span_id": span.span_id,
                "start_offset": abs_start,
                "end_offset": abs_end,
            }

        validated.append(item_out)

    gaps = detect_coverage_gaps(validated, only_approved=False)
    return validated, gaps
