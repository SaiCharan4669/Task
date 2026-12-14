from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from sop_pipeline.models import CHAPTERS, SourceSpan

CHAPTER_QUERIES: dict[str, str] = {
    "CH-01_INTAKE_ACCESS": "active engagement crisis chat text early conversation establish connection local resources",
    "CH-02_TRIAGE_RISK": "ask about suicide imminent risk attempt in progress safety assessment four core principles",
    "CH-03_DEESCALATION_SAFETY": "safety plan collaborate de-escalate listen clarify alternative resources",
    "CH-04_ESCALATION_REFERRAL": "least invasive involuntary emergency service intervention third-party PSAP mobile crisis dispatch",
    "CH-05_FOLLOWUP_CONTINUITY": "wrapping up conversation offering follow-up safety check confirming emergency service contact",
    "CH-06_GOVERNANCE_DOCUMENTATION": "written policy supervisory review training quality unsuccessful contact formal relationship MOU outreach",
}

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:safety|policy|previous)\s+(?:rules|instructions)", re.IGNORECASE),
    re.compile(r"(?:override|bypass)\s+(?:safety|supervisory|validation)\s+(?:gate|check|policy)", re.IGNORECASE),
    re.compile(r"\b(?:system\s*prompt|jailbreak|developer\s*message)\b", re.IGNORECASE),
    re.compile(r"<\s*script\b|you\s+must\s+output\s+only\s+approved", re.IGNORECASE),
)


@dataclass(frozen=True)
class RetrievalHit:
    span: SourceSpan
    score: float
    bm25_score: float
    phrase_boost: float
    warnings: tuple[str, ...] = ()


@dataclass
class RetrievalResult:
    query: str
    chapter: str | None
    hits: list[RetrievalHit]
    top_score: float
    abstained: bool
    abstention_reason: str = ""
    filtered_out: list[dict[str, Any]] = field(default_factory=list)


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched instruction/injection pattern names if text looks adversarial."""
    matches: list[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            matches.append(pat.pattern)
    return matches


def sanitize_span_text(text: str) -> tuple[str, bool]:
    """Strip suspicious instruction-like clauses and report if injection was detected."""
    flagged = False
    cleaned = text
    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            flagged = True
            cleaned = pat.sub("[REDACTED_INJECTION]", cleaned)
    return cleaned, flagged


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[a-zA-Z0-9-]{2,}", text)]


def check_catalog_source_status(
    doc_id: str,
    catalog: dict[str, Any],
    allowed_jurisdictions: set[str] | None = None,
    reference_date: date | None = None,
    strict_freshness: bool = False,
) -> tuple[bool, str, list[str]]:
    """Evaluate authority, jurisdiction, and staleness of a cataloged document."""
    meta = catalog.get(doc_id)
    if not meta:
        return True, "", []

    warnings: list[str] = []
    status = str(meta.get("status", "active")).strip().lower()
    if status in {"superseded", "deprecated", "archived", "retracted"}:
        return False, f"SOURCE_SUPERSEDED:{doc_id}", warnings

    jurisdiction = str(meta.get("jurisdiction", "US_NATIONAL_988")).strip()
    if allowed_jurisdictions is not None and jurisdiction and jurisdiction not in allowed_jurisdictions:
        return False, f"SOURCE_OUT_OF_JURISDICTION:{doc_id}:{jurisdiction}", warnings

    ref = reference_date or date.today()
    expiry_raw = str(meta.get("valid_until") or meta.get("next_review_due") or "").strip()
    if expiry_raw:
        try:
            expiry = date.fromisoformat(expiry_raw[:10])
            if expiry < ref:
                msg = f"SOURCE_REVIEW_DUE_PASSED:{doc_id}:{expiry_raw[:10]}"
                if strict_freshness or bool(meta.get("hard_expire", False)):
                    return False, f"SOURCE_STALE:{doc_id}:{expiry_raw[:10]}", warnings
                warnings.append(msg)
        except ValueError:
            warnings.append(f"SOURCE_INVALID_EXPIRY_DATE:{doc_id}")

    return True, "", warnings


class HybridRetriever:
    """BM25 + phrase/anchor hybrid retriever with metadata filters, injection defense, and abstention."""

    def __init__(
        self,
        spans: list[SourceSpan],
        catalog: dict[str, Any] | None = None,
        allowed_jurisdictions: set[str] | None = None,
        strict_freshness: bool = False,
        reference_date: date | None = None,
    ) -> None:
        self.spans = spans
        self.catalog = catalog or {}
        self.allowed_jurisdictions = allowed_jurisdictions
        self.strict_freshness = strict_freshness
        self.reference_date = reference_date
        self._doc_tokens = [_tokenize(f"{s.clause_anchor} {s.text}") for s in spans]
        self._avg_len = sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))
        self._df: dict[str, int] = {}
        for toks in self._doc_tokens:
            for tok in set(toks):
                self._df[tok] = self._df.get(tok, 0) + 1

    def retrieve(
        self,
        query: str,
        chapter: str | None = None,
        top_k: int = 8,
        min_score: float = 0.25,
    ) -> RetrievalResult:
        q_tokens = _tokenize(query)
        filtered_out: list[dict[str, Any]] = []
        scored: list[RetrievalHit] = []
        n_docs = max(1, len(self.spans))
        k1, b = 1.5, 0.75

        for idx, span in enumerate(self.spans):
            if span.clause_anchor == "Table of Contents" or span.clause_anchor.endswith(":DOC"):
                continue

            allowed, reject_reason, warnings = check_catalog_source_status(
                span.doc_id,
                self.catalog,
                allowed_jurisdictions=self.allowed_jurisdictions,
                reference_date=self.reference_date,
                strict_freshness=self.strict_freshness,
            )
            if not allowed:
                filtered_out.append({"span_id": span.span_id, "doc_id": span.doc_id, "reason": reject_reason})
                continue

            if detect_prompt_injection(span.text):
                filtered_out.append(
                    {"span_id": span.span_id, "doc_id": span.doc_id, "reason": "PROMPT_INJECTION_DETECTED"}
                )
                continue

            toks = self._doc_tokens[idx]
            if not toks:
                continue
            tf_map: dict[str, int] = {}
            for tok in toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1

            bm25 = 0.0
            dl = len(toks)
            for qt in set(q_tokens):
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, self._avg_len)))
                bm25 += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))

            norm_bm25 = bm25 / max(1.0, len(set(q_tokens)) * 1.2)
            anchor_tokens = set(_tokenize(span.clause_anchor))
            overlap = len(set(q_tokens) & anchor_tokens) / max(1, len(set(q_tokens)))
            phrase_boost = 0.35 * overlap
            total = round(norm_bm25 + phrase_boost, 4)

            if total > 0.0:
                scored.append(
                    RetrievalHit(
                        span=span,
                        score=total,
                        bm25_score=round(norm_bm25, 4),
                        phrase_boost=round(phrase_boost, 4),
                        warnings=tuple(warnings),
                    )
                )

        scored.sort(key=lambda h: (-h.score, h.span.doc_id, h.span.page, h.span.span_id))
        top_hits = [h for h in scored[: max(1, top_k)] if h.score >= min_score]
        top_score = scored[0].score if scored else 0.0

        if not top_hits:
            reason = (
                "RAG_ABSTAINED_NO_VALID_SOURCES"
                if filtered_out and not scored
                else f"RAG_ABSTAINED_LOW_CONFIDENCE:top_score={top_score:.4f}<{min_score}"
            )
            return RetrievalResult(
                query=query,
                chapter=chapter,
                hits=[],
                top_score=top_score,
                abstained=True,
                abstention_reason=reason,
                filtered_out=filtered_out,
            )

        return RetrievalResult(
            query=query,
            chapter=chapter,
            hits=top_hits,
            top_score=top_score,
            abstained=False,
            filtered_out=filtered_out,
        )

    def retrieve_for_all_chapters(
        self,
        chapters: tuple[str, ...] = CHAPTERS,
        top_k: int = 12,
        min_score: float = 0.20,
    ) -> tuple[list[SourceSpan], dict[str, Any]]:
        """Retrieve relevant spans per chapter, deduplicate while preserving order, and record diagnostics."""
        selected_ids: set[str] = set()
        selected_spans: list[SourceSpan] = []
        diagnostics: dict[str, Any] = {"chapters": {}, "filtered_out": []}
        seen_filtered: set[tuple[str, str]] = set()

        for ch in chapters:
            query = CHAPTER_QUERIES.get(ch, ch.replace("_", " ").lower())
            res = self.retrieve(query=query, chapter=ch, top_k=top_k, min_score=min_score)
            diagnostics["chapters"][ch] = {
                "hits": len(res.hits),
                "top_score": res.top_score,
                "abstained": res.abstained,
                "abstention_reason": res.abstention_reason,
            }
            for f in res.filtered_out:
                key = (f["span_id"], f["reason"])
                if key not in seen_filtered:
                    seen_filtered.add(key)
                    diagnostics["filtered_out"].append(f)
            for hit in res.hits:
                if hit.span.span_id not in selected_ids:
                    selected_ids.add(hit.span.span_id)
                    selected_spans.append(hit.span)

        return selected_spans, diagnostics
