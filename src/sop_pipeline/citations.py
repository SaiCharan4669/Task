from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sop_pipeline.models import SourceSpan

DEFAULT_CATALOG_PATH = Path("data") / "source_catalog.json"


def load_source_catalog(path: Path | None = None) -> dict[str, Any]:
    catalog_path = path or DEFAULT_CATALOG_PATH
    if not catalog_path.exists():
        return {}
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    docs = data.get("documents", {})
    return docs if isinstance(docs, dict) else {}


def _paragraph_from_span_id(span_id: str) -> str:
    match = re.search(r":b(\d+)$", span_id)
    return match.group(1) if match else ""


def build_citation(
    span: SourceSpan | None,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """Attach identity, date, provision, page, paragraph, and URL for a span."""
    if span is None:
        return {
            "source_identity": "",
            "publisher": "",
            "source_date": "",
            "provision": "",
            "page": None,
            "paragraph": "",
            "url": "",
            "landing_page_url": "",
            "local_path": "",
            "span_id": "",
            "complete": False,
        }

    meta = catalog.get(span.doc_id, {}) if catalog else {}
    identity = str(meta.get("source_identity") or span.doc_id)
    date_display = str(meta.get("source_date_display") or meta.get("revision_date") or "")
    url = str(meta.get("url") or "")
    citation = {
        "source_identity": identity,
        "publisher": str(meta.get("publisher") or ""),
        "source_date": date_display,
        "provision": span.clause_anchor,
        "page": span.page,
        "paragraph": _paragraph_from_span_id(span.span_id),
        "url": url,
        "landing_page_url": str(meta.get("landing_page_url") or ""),
        "local_path": str(meta.get("local_path") or span.doc_id),
        "span_id": span.span_id,
    }
    citation["complete"] = bool(
        citation["source_identity"]
        and citation["source_date"]
        and citation["provision"]
        and citation["page"]
        and citation["paragraph"]
        and citation["url"]
    )
    return citation


def attach_citation(
    item: dict[str, Any],
    span: SourceSpan | None,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    item["citation"] = build_citation(span, catalog)
    return item
