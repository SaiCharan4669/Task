from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def evaluate_publication_gate(
    approved: list[dict[str, Any]],
    gaps: list[str],
    contradictions: list[dict[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Block SOP publication unless approved items cover all core chapters with no contradictions."""
    reasons: list[str] = []
    if not approved:
        reasons.append("NO_APPROVED_ITEMS")
    for gap in gaps:
        reasons.append(gap)
    for c in contradictions or []:
        reasons.append(f"CROSS_CHAPTER_CONTRADICTION:{c.get('topic')}")
    return ("PUBLISHED" if not reasons else "BLOCKED"), reasons


def route_approval_states(
    items: list[dict[str, Any]],
    verifications: dict[str, dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
    contradictions: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    approved: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    contradiction_by_item: dict[str, list[str]] = {}
    for c in contradictions or []:
        topic = str(c.get("topic") or "unknown")
        for iid in c.get("item_ids", []):
            contradiction_by_item.setdefault(iid, []).append(f"CROSS_CHAPTER_CONTRADICTION:{topic}")

    for item in items:
        item_id = item["item_id"]
        ver = verifications.get(item_id, {"supported": False, "reason": "Missing verification output"})
        rev = reviews.get(item_id, {"safety_ok": False, "flags": ["MISSING_REVIEW_OUTPUT"]})

        reasons: list[str] = list(item.get("validation_reasons", []))
        reasons.extend(contradiction_by_item.get(item_id, []))
        if not bool(ver.get("supported", False)):
            reasons.append(f"VERIFIER_REJECTED:{ver.get('reason', 'unsupported')}")
        if not bool(rev.get("safety_ok", False)):
            for flag in rev.get("flags", ["REVIEWER_FLAGGED"]):
                reasons.append(f"REVIEWER_FLAG:{flag}")

        record = {
            **item,
            "verification": ver,
            "review": rev,
            "state_reasons": reasons,
        }
        if not reasons:
            record["status"] = "APPROVED"
            approved.append(record)
        else:
            record["status"] = "NEEDS_HUMAN_REVIEW"
            review_queue.append(record)

    return approved, review_queue


def apply_human_decision(
    sop_data: dict[str, Any],
    queue_data: dict[str, Any],
    item_id: str,
    decision: str,
    reviewer: str,
    note: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    normalized = decision.strip().lower()
    if normalized not in {"approve", "reject"}:
        raise ValueError("Decision must be 'approve' or 'reject'.")

    remaining: list[dict[str, Any]] = []
    target: dict[str, Any] | None = None
    for item in queue_data.get("items", []):
        if item.get("item_id") == item_id and target is None:
            target = dict(item)
        else:
            remaining.append(item)

    if target is None:
        raise KeyError(f"Item '{item_id}' not found in review queue.")

    audit = list(target.get("human_audit", []))
    audit.append(
        {
            "decision": normalized.upper(),
            "reviewer": reviewer,
            "note": note,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    target["human_audit"] = audit

    if normalized == "approve":
        target["status"] = "APPROVED_BY_HUMAN"
        sop_items = list(sop_data.get("items", []))
        sop_items.append(target)
        sop_data["items"] = sop_items
        sop_data["approved_count"] = len(sop_items)
    else:
        target["status"] = "REJECTED_BY_HUMAN"
        rejected = list(sop_data.get("rejected_items", []))
        rejected.append(target)
        sop_data["rejected_items"] = rejected

    queue_data["items"] = remaining
    return sop_data, queue_data, target["status"]