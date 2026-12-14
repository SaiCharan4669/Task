from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sop_pipeline.agents import (
    repair_extractor_item,
    run_extractor_agent,
    run_reviewer_agent,
    run_verifier_agent,
)
from sop_pipeline.citations import load_source_catalog
from sop_pipeline.evaluator import evaluate_run
from sop_pipeline.ingestion import ingest_documents
from sop_pipeline.models import SourceSpan
from sop_pipeline.providers import GeminiProvider, LLMProvider, MockProvider
from sop_pipeline.rag import CHAPTER_QUERIES, HybridRetriever
from sop_pipeline.state_machine import (
    apply_human_decision,
    evaluate_publication_gate,
    route_approval_states,
)
from sop_pipeline.validators import (
    detect_coverage_gaps,
    detect_cross_chapter_contradictions,
    validate_items,
)


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def _build_provider(provider_name: str, base_url: str, model: str) -> LLMProvider:
    if provider_name == "mock":
        return MockProvider()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY must be set in .env or environment when using --provider gemini.")
    return GeminiProvider(api_key=api_key, model=model, base_url=base_url)


def _serialize_spans(spans: list[SourceSpan]) -> list[dict[str, Any]]:
    return [asdict(s) for s in spans]


def _deserialize_spans(raw_spans: list[dict[str, Any]]) -> list[SourceSpan]:
    return [SourceSpan(**s) for s in raw_spans]


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _ingest_and_retrieve(
    docs: list[Path],
    catalog: dict[str, Any],
    use_rag: bool,
    rag_top_k: int,
    rag_min_score: float,
    allowed_jurisdictions: set[str] | None,
    strict_freshness: bool,
) -> tuple[list[SourceSpan], list[SourceSpan], dict[str, Any]]:
    all_spans = ingest_documents(docs)
    if not use_rag:
        return all_spans, all_spans, {"enabled": False}
    retriever = HybridRetriever(
        all_spans,
        catalog=catalog,
        allowed_jurisdictions=allowed_jurisdictions,
        strict_freshness=strict_freshness,
    )
    selected_spans, diagnostics = retriever.retrieve_for_all_chapters(
        top_k=rag_top_k,
        min_score=rag_min_score,
    )
    diagnostics["enabled"] = True
    diagnostics["total_ingested_spans"] = len(all_spans)
    diagnostics["selected_spans"] = len(selected_spans)
    return all_spans, selected_spans, diagnostics


def _repair_placeholders(
    provider: LLMProvider,
    validated: list[dict[str, Any]],
    span_lookup: dict[str, SourceSpan],
    catalog: dict[str, Any],
    strict_freshness: bool,
) -> list[dict[str, Any]]:
    has_placeholder = any(
        any(r.startswith("SCHEMA_UNRESOLVED_PLACEHOLDER:") for r in it.get("validation_reasons", []))
        for it in validated
    )
    if not has_placeholder:
        return validated

    repaired_candidates: list[dict[str, Any]] = []
    for item in validated:
        if any(r.startswith("SCHEMA_UNRESOLVED_PLACEHOLDER:") for r in item.get("validation_reasons", [])):
            span = span_lookup.get(item.get("span_id", ""))
            repaired_candidates.extend(repair_extractor_item(provider, item, span))
        else:
            repaired_candidates.append(item)
    revalidated, _ = validate_items(
        repaired_candidates, span_lookup, catalog, strict_freshness=strict_freshness
    )
    return revalidated


def _audit_items(
    provider: LLMProvider,
    validated: list[dict[str, Any]],
    span_lookup: dict[str, SourceSpan],
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    resume: bool,
    target_ids: set[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    verifications: dict[str, dict[str, Any]] = dict(checkpoint.get("verifications", {})) if resume or target_ids else {}
    reviews: dict[str, dict[str, Any]] = dict(checkpoint.get("reviews", {})) if resume or target_ids else {}

    for item in validated:
        item_id = item["item_id"]
        if target_ids is not None and item_id not in target_ids:
            continue
        if resume and target_ids is None and item_id in verifications and item_id in reviews:
            continue
        span = span_lookup.get(item.get("span_id", ""))

        try:
            verifications[item_id] = run_verifier_agent(provider, item, span)
        except Exception as exc:
            verifications[item_id] = {
                "item_id": item_id,
                "supported": False,
                "confidence": 0.0,
                "reason": f"AUDIT_ERROR:{exc}",
            }

        try:
            reviews[item_id] = run_reviewer_agent(provider, item, span)
        except Exception as exc:
            reviews[item_id] = {
                "item_id": item_id,
                "safety_ok": False,
                "flags": ["AUDIT_EXCEPTION"],
                "notes": f"Audit failure isolated: {exc}",
            }

        checkpoint["verifications"] = verifications
        checkpoint["reviews"] = reviews
        _save_checkpoint(checkpoint_path, checkpoint)

    return verifications, reviews


def _finalize_outputs(
    out_dir: Path,
    docs: list[str],
    catalog: dict[str, Any],
    validated: list[dict[str, Any]],
    gaps: list[str],
    verifications: dict[str, dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
    gold_key: Path | None,
    rag_diagnostics: dict[str, Any],
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    fail_on_blocked: bool,
) -> int:
    contradictions = detect_cross_chapter_contradictions(validated)
    approved, review_queue = route_approval_states(
        validated, verifications, reviews, contradictions=contradictions
    )
    final_gaps = sorted(set(gaps) | set(detect_coverage_gaps(approved, only_approved=True)))
    pub_status, pub_reasons = evaluate_publication_gate(approved, final_gaps, contradictions)
    report = evaluate_run(
        validated,
        approved,
        review_queue,
        final_gaps,
        gold_key,
        publication_status=pub_status,
        publication_block_reasons=pub_reasons,
        contradictions=contradictions,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sop_doc = {
        "pipeline_version": "1.2.0",
        "data_classification": "SYNTHETIC_ONLY",
        "publication_status": pub_status,
        "publication_block_reasons": pub_reasons,
        "rag_diagnostics": rag_diagnostics,
        "contradictions": contradictions,
        "source_documents": docs,
        "source_catalog": catalog,
        "approved_count": len(approved),
        "items": approved,
        "rejected_items": [],
    }
    (out_dir / "sop.json").write_text(json.dumps(sop_doc, indent=2), encoding="utf-8")
    (out_dir / "review_queue.json").write_text(json.dumps({"items": review_queue}, indent=2), encoding="utf-8")
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    checkpoint["stage"] = "COMPLETED"
    checkpoint["publication_status"] = pub_status
    _save_checkpoint(checkpoint_path, checkpoint)

    print(
        f"Completed: approved={len(approved)}, review_queue={len(review_queue)}, "
        f"gaps={len(final_gaps)}, contradictions={len(contradictions)}, "
        f"publication_status={pub_status}, rubric_score={report['overall_score_100']}/100"
    )
    if fail_on_blocked and pub_status == "BLOCKED":
        return 2
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    _load_dotenv()

    mode = args.mode
    out_dir: Path = args.out_dir
    checkpoint_path: Path = args.checkpoint or (out_dir / "checkpoint.json")
    model = args.model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    provider = _build_provider(args.provider, args.base_url, model)
    catalog = load_source_catalog(args.source_catalog)
    gold_key = args.gold_key if args.gold_key and args.gold_key.exists() else None
    allowed_jurisdictions = set(args.allowed_jurisdictions) if args.allowed_jurisdictions else None

    if mode in {"audit", "repair"}:
        if not checkpoint_path.exists():
            print(f"[ERROR] Checkpoint not found for --mode {mode}: {checkpoint_path}", file=sys.stderr)
            return 1
        checkpoint = _load_checkpoint(checkpoint_path)
        all_spans = _deserialize_spans(checkpoint.get("all_spans", []))
        span_lookup = {s.span_id: s for s in all_spans}
        validated = list(checkpoint.get("validated", []))
        gaps = list(checkpoint.get("gaps", []))
        rag_diagnostics = dict(checkpoint.get("rag_diagnostics", {"enabled": False}))
        doc_names = list(checkpoint.get("source_documents", []))

        if mode == "audit":
            verifications, reviews = _audit_items(
                provider,
                validated,
                span_lookup,
                checkpoint,
                checkpoint_path,
                resume=args.resume,
            )
            return _finalize_outputs(
                out_dir,
                doc_names,
                catalog,
                validated,
                gaps,
                verifications,
                reviews,
                gold_key,
                rag_diagnostics,
                checkpoint,
                checkpoint_path,
                args.fail_on_blocked,
            )

        # Targeted repair mode
        target_ids = set(args.item_ids or [])
        target_chapters = set(args.chapters or [])
        if not target_ids and not target_chapters:
            existing_ver = checkpoint.get("verifications", {})
            existing_rev = checkpoint.get("reviews", {})
            for it in validated:
                iid = it["item_id"]
                ver_ok = bool(existing_ver.get(iid, {}).get("supported"))
                rev_ok = bool(existing_rev.get(iid, {}).get("safety_ok"))
                if not it.get("deterministic_valid") or not ver_ok or not rev_ok:
                    target_ids.add(iid)
            for gap in detect_coverage_gaps(validated, only_approved=False):
                target_chapters.add(gap.split(":", 1)[-1])

        updated_items: list[dict[str, Any]] = []
        repaired_ids: set[str] = set()
        for it in validated:
            iid = it["item_id"]
            if iid in target_ids or it.get("chapter") in target_chapters:
                span = span_lookup.get(it.get("span_id", ""))
                repaired_batch = repair_extractor_item(provider, it, span)
                for r_it in repaired_batch:
                    repaired_ids.add(r_it["item_id"])
                updated_items.extend(repaired_batch)
            else:
                updated_items.append(it)

        # If missing chapters were targeted and no existing item covered them, retrieve & extract for those chapters
        existing_chapters = {it.get("chapter") for it in updated_items}
        missing_targets = target_chapters - existing_chapters
        if missing_targets and all_spans:
            retriever = HybridRetriever(
                all_spans,
                catalog=catalog,
                allowed_jurisdictions=allowed_jurisdictions,
                strict_freshness=args.strict_freshness,
            )
            for ch in sorted(missing_targets):
                res = retriever.retrieve(CHAPTER_QUERIES.get(ch, ch), chapter=ch, top_k=args.rag_top_k, min_score=0.05)
                extra_spans = [h.span for h in res.hits]
                extra_cands = run_extractor_agent(provider, extra_spans, batch_size=args.batch_size)
                for cand in extra_cands:
                    repaired_ids.add(str(cand.get("item_id", "")))
                updated_items.extend(extra_cands)

        revalidated, new_gaps = validate_items(
            updated_items, span_lookup, catalog, strict_freshness=args.strict_freshness
        )
        checkpoint["validated"] = revalidated
        checkpoint["gaps"] = new_gaps
        _save_checkpoint(checkpoint_path, checkpoint)

        verifications, reviews = _audit_items(
            provider,
            revalidated,
            span_lookup,
            checkpoint,
            checkpoint_path,
            resume=True,
            target_ids=repaired_ids if repaired_ids else None,
        )
        return _finalize_outputs(
            out_dir,
            doc_names,
            catalog,
            revalidated,
            new_gaps,
            verifications,
            reviews,
            gold_key,
            rag_diagnostics,
            checkpoint,
            checkpoint_path,
            args.fail_on_blocked,
        )

    # mode in {"full", "generate"}
    if not args.docs:
        print("[ERROR] --docs is required for --mode full or --mode generate.", file=sys.stderr)
        return 1
    for doc in args.docs:
        if not doc.exists():
            print(f"[ERROR] Document not found: {doc}", file=sys.stderr)
            return 1

    checkpoint = _load_checkpoint(checkpoint_path) if args.resume else {}
    if args.resume and checkpoint.get("all_spans") and checkpoint.get("selected_spans") is not None:
        all_spans = _deserialize_spans(checkpoint["all_spans"])
        selected_spans = _deserialize_spans(checkpoint["selected_spans"])
        rag_diagnostics = dict(checkpoint.get("rag_diagnostics", {"enabled": not args.no_rag}))
    else:
        all_spans, selected_spans, rag_diagnostics = _ingest_and_retrieve(
            args.docs,
            catalog,
            use_rag=not args.no_rag,
            rag_top_k=args.rag_top_k,
            rag_min_score=args.rag_min_score,
            allowed_jurisdictions=allowed_jurisdictions,
            strict_freshness=args.strict_freshness,
        )
        checkpoint = {
            "pipeline_version": "1.2.0",
            "stage": "INGESTED",
            "source_documents": [p.name for p in args.docs],
            "all_spans": _serialize_spans(all_spans),
            "selected_spans": _serialize_spans(selected_spans),
            "rag_diagnostics": rag_diagnostics,
            "completed_span_ids": [],
            "candidates": [],
            "validated": [],
            "gaps": [],
            "verifications": {},
            "reviews": {},
        }
        _save_checkpoint(checkpoint_path, checkpoint)

    span_lookup = {s.span_id: s for s in all_spans}
    completed_span_ids = set(checkpoint.get("completed_span_ids", []))
    candidates: list[dict[str, Any]] = list(checkpoint.get("candidates", []))
    pending_spans = [s for s in selected_spans if s.span_id not in completed_span_ids]

    def _on_batch(batch: list[SourceSpan], batch_items: list[dict[str, Any]]) -> None:
        candidates.extend(batch_items)
        for sp in batch:
            completed_span_ids.add(sp.span_id)
        checkpoint["candidates"] = candidates
        checkpoint["completed_span_ids"] = sorted(completed_span_ids)
        _save_checkpoint(checkpoint_path, checkpoint)

    if pending_spans:
        run_extractor_agent(provider, pending_spans, batch_size=args.batch_size, on_batch_complete=_on_batch)

    if args.resume and checkpoint.get("stage") in {"GENERATED", "AUDITED", "COMPLETED"} and checkpoint.get("validated"):
        validated = list(checkpoint["validated"])
        gaps = list(checkpoint.get("gaps", []))
    else:
        validated, gaps = validate_items(
            candidates, span_lookup, catalog, strict_freshness=args.strict_freshness
        )
        validated = _repair_placeholders(provider, validated, span_lookup, catalog, args.strict_freshness)
        gaps = detect_coverage_gaps(validated, only_approved=False)
        checkpoint["validated"] = validated
        checkpoint["gaps"] = gaps
        checkpoint["stage"] = "GENERATED"
        _save_checkpoint(checkpoint_path, checkpoint)

    if mode == "generate":
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "candidates.json").write_text(
            json.dumps(
                {
                    "pipeline_version": "1.2.0",
                    "rag_diagnostics": rag_diagnostics,
                    "candidate_count": len(validated),
                    "gaps": gaps,
                    "items": validated,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Generated: candidates={len(validated)}, gaps={len(gaps)}, checkpoint={checkpoint_path}")
        return 0

    verifications, reviews = _audit_items(
        provider,
        validated,
        span_lookup,
        checkpoint,
        checkpoint_path,
        resume=args.resume,
    )
    return _finalize_outputs(
        out_dir,
        [p.name for p in args.docs],
        catalog,
        validated,
        gaps,
        verifications,
        reviews,
        gold_key,
        rag_diagnostics,
        checkpoint,
        checkpoint_path,
        args.fail_on_blocked,
    )


def cmd_review(args: argparse.Namespace) -> int:
    sop_data = json.loads(args.sop.read_text(encoding="utf-8"))
    queue_data = json.loads(args.queue.read_text(encoding="utf-8"))
    updated_sop, updated_queue, new_status = apply_human_decision(
        sop_data=sop_data,
        queue_data=queue_data,
        item_id=args.item_id,
        decision=args.decision,
        reviewer=args.reviewer,
        note=args.note,
    )

    approved_items = list(updated_sop.get("items", []))
    rejected_items = list(updated_sop.get("rejected_items", []))
    remaining_queue = list(updated_queue.get("items", []))
    all_items = [*approved_items, *rejected_items, *remaining_queue]
    gaps = detect_coverage_gaps(approved_items, only_approved=True)
    contradictions = detect_cross_chapter_contradictions(approved_items)
    pub_status, pub_reasons = evaluate_publication_gate(approved_items, gaps, contradictions)
    updated_sop["publication_status"] = pub_status
    updated_sop["publication_block_reasons"] = pub_reasons
    updated_sop["contradictions"] = contradictions

    args.sop.write_text(json.dumps(updated_sop, indent=2), encoding="utf-8")
    args.queue.write_text(json.dumps(updated_queue, indent=2), encoding="utf-8")

    report_path = args.report or (args.sop.parent / "evaluation_report.json")
    if report_path.exists():
        gold_key = args.gold_key if args.gold_key and args.gold_key.exists() else None
        report = evaluate_run(
            all_items,
            approved_items,
            remaining_queue,
            gaps,
            gold_key,
            rejected_count=len(rejected_items),
            publication_status=pub_status,
            publication_block_reasons=pub_reasons,
            contradictions=contradictions,
        )
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{args.item_id} -> {new_status} (publication_status={pub_status})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mental Wellness Crisis Response SOP Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Ingest documents, extract/validate/review SOP items, and evaluate")
    run_p.add_argument("--docs", nargs="+", type=Path, default=[])
    run_p.add_argument("--out-dir", required=True, type=Path)
    run_p.add_argument("--mode", choices=["full", "generate", "audit", "repair"], default="full")
    run_p.add_argument("--resume", action="store_true", help="Resume from checkpoint.json in --out-dir")
    run_p.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit checkpoint JSON path")
    run_p.add_argument("--provider", choices=["mock", "gemini"], default="mock")
    run_p.add_argument("--model", default="")
    run_p.add_argument(
        "--base-url",
        default=os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    run_p.add_argument("--batch-size", type=int, default=6)
    run_p.add_argument("--no-rag", action="store_true", help="Disable HybridRetriever and pass all spans")
    run_p.add_argument("--rag-top-k", type=int, default=12)
    run_p.add_argument("--rag-min-score", type=float, default=0.15)
    run_p.add_argument("--strict-freshness", action="store_true", help="Reject stale catalog sources past review due")
    run_p.add_argument("--allowed-jurisdictions", nargs="+", default=None)
    run_p.add_argument("--item-ids", nargs="+", default=None, help="Target item IDs for --mode repair")
    run_p.add_argument("--chapters", nargs="+", default=None, help="Target chapter IDs for --mode repair")
    run_p.add_argument("--fail-on-blocked", action="store_true", help="Exit with code 2 if publication gate is BLOCKED")
    run_p.add_argument("--gold-key", type=Path, default=Path("data") / "gold_key.json")
    run_p.add_argument(
        "--source-catalog",
        type=Path,
        default=Path("data") / "source_catalog.json",
        help="Authoritative source identity, dates, and URLs for citations",
    )
    run_p.set_defaults(func=cmd_run)

    rev_p = sub.add_parser("review", help="Approve or reject an item in review_queue.json")
    rev_p.add_argument("--sop", required=True, type=Path)
    rev_p.add_argument("--queue", required=True, type=Path)
    rev_p.add_argument("--item-id", required=True)
    rev_p.add_argument("--decision", choices=["approve", "reject"], required=True)
    rev_p.add_argument("--reviewer", default="synthetic-reviewer-01")
    rev_p.add_argument("--note", default="Reviewed synthetic SOP item against source span.")
    rev_p.add_argument("--report", type=Path, default=None)
    rev_p.add_argument("--gold-key", type=Path, default=Path("data") / "gold_key.json")
    rev_p.set_defaults(func=cmd_review)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
