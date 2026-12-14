from __future__ import annotations

import re
from pathlib import Path

from sop_pipeline.models import SourceSpan


def _extract_pages(path: Path) -> list[tuple[int, str]]:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            pages_out: list[tuple[int, str]] = []
            for idx, page in enumerate(reader.pages):
                try:
                    text = page.extract_text(extraction_mode="layout") or ""
                except TypeError:
                    text = page.extract_text() or ""
                pages_out.append((idx + 1, text))
            return pages_out
        except ImportError:
            try:
                import fitz  # type: ignore

                doc = fitz.open(str(path))
                return [(idx + 1, page.get_text("text") or "") for idx, page in enumerate(doc)]
            except ImportError as exc:
                raise RuntimeError(
                    "Install `pypdf` or `pymupdf` (`fitz`) to ingest PDF files directly."
                ) from exc

    raw = path.read_text(encoding="utf-8")
    parts = re.split(r"(?=^--- PAGE \d+ ---$)", raw, flags=re.MULTILINE)
    pages: list[tuple[int, str]] = []
    for idx, part in enumerate(parts, start=1):
        if not part.strip():
            continue
        match = re.match(r"^--- PAGE (\d+) ---\s*\n?", part)
        page_num = int(match.group(1)) if match else idx
        body = part[match.end() :] if match else part
        pages.append((page_num, body))
    return pages


def _detect_clause_anchor(raw_para: str, normalized: str) -> str | None:
    if normalized.startswith("Table of Contents"):
        return "Table of Contents"
    if re.match(r"^(?:POLICY\b|PROGRAM:|EFFECTIVE DATE:)", normalized):
        return "Policy Preamble"
    sub_match = re.match(r"^(\d+(?:\.\d+){1,3})\b", normalized)
    if sub_match:
        return sub_match.group(1)
    first_line = re.sub(r"\s+", " ", raw_para.strip().splitlines()[0]).strip()
    top_num_match = re.match(r"^([1-9]\.\s+[A-Za-z][^\n]{1,60})", first_line)
    if top_num_match:
        return top_num_match.group(1).rstrip(".")
    if re.match(r"^Section\s+\d+\b", normalized):
        if len(normalized) <= 100 and "." not in normalized:
            return normalized
        return first_line[:90]
    return None


def ingest_documents(paths: list[Path]) -> list[SourceSpan]:
    spans: list[SourceSpan] = []

    for path in paths:
        pages = _extract_pages(path)
        current_anchor = f"{path.stem}:DOC"

        for page_num, page_text in pages:
            cursor = 0
            paragraphs = [p for p in re.split(r"\n\s*\n", page_text) if p.strip()]
            b_idx = 0
            for raw_para in paragraphs:
                normalized = re.sub(r"[ \t]*\r?\n[ \t]*", " ", raw_para).strip()
                normalized = re.sub(r"[ \t]{2,}", " ", normalized)
                if not normalized or re.fullmatch(r"\d{1,3}", normalized):
                    continue
                b_idx += 1

                detected = _detect_clause_anchor(raw_para, normalized)
                if detected:
                    current_anchor = detected

                start_off = page_text.find(raw_para.strip(), cursor)
                if start_off == -1:
                    start_off = page_text.find(normalized[:35], cursor)
                if start_off == -1:
                    start_off = cursor
                end_off = start_off + len(raw_para.strip())
                cursor = max(cursor, end_off)

                spans.append(
                    SourceSpan(
                        span_id=f"{path.stem}:p{page_num}:b{b_idx}",
                        doc_id=path.name,
                        page=page_num,
                        clause_anchor=current_anchor,
                        start_offset=start_off,
                        end_offset=end_off,
                        text=normalized,
                    )
                )
    return spans