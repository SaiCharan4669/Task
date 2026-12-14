from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any


class LLMProvider:
    def complete_json(self, system_prompt: str, user_prompt: str, fallback: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class MockProvider(LLMProvider):
    """Deterministic offline provider for credential-free runs."""

    def complete_json(self, system_prompt: str, user_prompt: str, fallback: dict[str, Any]) -> dict[str, Any]:
        header = system_prompt.splitlines()[0].strip() if system_prompt else ""
        if header == "EXTRACTOR_AGENT":
            return self._extract(user_prompt)
        if header == "VERIFIER_AGENT":
            return self._verify(user_prompt)
        if header == "REVIEWER_AGENT":
            return self._review(user_prompt)
        return fallback

    def _extract(self, user_prompt: str) -> dict[str, Any]:
        payload = self._parse_payload(user_prompt)
        blocks = payload.get("blocks", [])
        items: list[dict[str, Any]] = []

        for b_idx, block in enumerate(blocks, start=1):
            anchor = str(block.get("clause_anchor", ""))
            if anchor == "Table of Contents" or anchor.endswith(":DOC"):
                continue
            text = block.get("text", "").strip()
            if not text:
                continue
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 20]
            for s_idx, sent in enumerate(sentences, start=1):
                if self._is_non_normative_noise(sent):
                    continue
                modality = self._detect_modality(sent)
                if modality is None and not any(
                    k in sent.lower()
                    for k in (
                        "safety plan",
                        "four core principles",
                        "72 hours",
                        "third-party",
                        "confirm contact",
                        "wrapping up",
                        "follow-up",
                        "safety check",
                    )
                ):
                    continue
                chapter = self._map_chapter(sent, anchor)
                mod_val = modality or "SHOULD"
                digest = hashlib.sha256(f'{block["span_id"]}:{sent}'.encode()).hexdigest()[:6]
                item_id = self._build_item_id(str(block.get("span_id", "")), b_idx, s_idx, digest)
                items.append(
                    {
                        "item_id": item_id,
                        "chapter": chapter,
                        "modality": mod_val,
                        "claim": sent,
                        "source_quote": sent,
                        "span_id": block["span_id"],
                    }
                )
        return {"items": items}

    def _verify(self, user_prompt: str) -> dict[str, Any]:
        payload = self._parse_payload(user_prompt)
        item = payload.get("item", {})
        span_text = payload.get("span_text", "")
        quote = item.get("source_quote", "")
        claim = item.get("claim", "")
        exact_quote = bool(quote) and (quote in span_text)

        claim_terms = {t.lower() for t in re.findall(r"[a-zA-Z0-9-]+", claim) if len(t) > 3}
        span_terms = {t.lower() for t in re.findall(r"[a-zA-Z0-9-]+", span_text) if len(t) > 3}
        overlap = len(claim_terms & span_terms) / max(1, len(claim_terms))
        supported = exact_quote and overlap >= 0.30

        return {
            "item_id": item.get("item_id"),
            "supported": supported,
            "confidence": round(min(0.99, 0.55 + 0.4 * overlap), 2) if exact_quote else 0.1,
            "reason": "Exact source quote verified inside span and claim aligns with span evidence."
            if supported
            else "Source quote not found verbatim in span or claim lacks span support.",
        }

    def _review(self, user_prompt: str) -> dict[str, Any]:
        payload = self._parse_payload(user_prompt)
        item = payload.get("item", {})
        combined = f"{item.get('claim', '')} {item.get('source_quote', '')}".lower()
        flags: list[str] = []

        if "involuntary" in combined and ("last resort" not in combined or "supervis" not in combined):
            flags.append("INVOLUNTARY_DISPATCH_CHECK_LAST_RESORT_AND_SUPERVISION")
        if "peer" in combined and "not alone sufficient" not in combined:
            flags.append("PEER_CONSULTATION_NOT_SUFFICIENT_AS_SUPERVISOR")
        if "anonymous" in combined and (
            "interpersonal violence" not in combined and "clear and present risk" not in combined
        ):
            flags.append("THIRD_PARTY_ANONYMITY_CONDITION_CHECK")
        if "dispatch" in combined and "confirm" not in combined and "supervisory review" not in combined:
            flags.append("DISPATCH_CONFIRMATION_OR_REVIEW_CHECK")

        return {
            "item_id": item.get("item_id"),
            "safety_ok": len(flags) == 0,
            "flags": flags,
            "notes": "Deterministic safety & policy review completed.",
        }

    @staticmethod
    def _build_item_id(span_id: str, b_idx: int, s_idx: int, digest: str) -> str:
        match = re.search(r":p(\d+):b(\d+)$", span_id)
        if not match:
            return f"SOP-{b_idx:03d}-{s_idx:02d}-{digest}"
        stem = span_id.split(":", 1)[0]
        if "Supplemental" in stem or stem == "Lifeline-Suicide-Safety":
            tag = "SUP"
        elif "Suicide-and-Crisis" in stem:
            tag = "POL"
        else:
            tag = re.sub(r"[^A-Z0-9]", "", stem.upper())[:3] or "DOC"
        page_num = int(match.group(1))
        para_num = int(match.group(2))
        return f"SOP-{tag}-P{page_num:02d}B{para_num:02d}-{s_idx:02d}-{digest}"

    @staticmethod
    def _is_non_normative_noise(sent: str) -> bool:
        if "_____" in sent or re.search(r"\.{5,}", sent):
            return True
        if sent.rstrip().endswith(":"):
            return True
        if sent[0].islower():
            return True
        if re.fullmatch(r"Section\s+\d+:[^.!?]+", sent.strip()):
            return True
        if "this site contains" in sent.lower():
            return True
        return False

    @staticmethod
    def _detect_modality(sent: str) -> str | None:
        if re.search(r"\b(must|shall|required)\b", sent, re.IGNORECASE):
            return "MUST"
        if re.search(r"\b(should|recommended|encourage|ideally)\b", sent, re.IGNORECASE):
            return "SHOULD"
        if re.search(r"\b(may|optionally)\b", sent, re.IGNORECASE):
            return "MAY"
        if re.search(
            r"\b(counselors?|centers?|staff|steps|measures)\b[^.!?]*\bcan\b",
            sent,
            re.IGNORECASE,
        ):
            return "MAY"
        return None

    @staticmethod
    def _map_chapter(sent: str, clause_anchor: str = "") -> str:
        s = sent.lower()
        anchor = clause_anchor.lower()

        if any(
            k in s
            for k in (
                "follow-up",
                "wrapping up",
                "wrap up",
                "wrap-up",
                "safety check",
                "continuing need",
                "staying on the line",
            )
        ) or "confirming emergency service contact" in anchor:
            return "CH-05_FOLLOWUP_CONTINUITY"

        if any(
            k in s
            for k in (
                "written policy",
                "documented policies",
                "center policy",
                "individual policy",
                "supervisory",
                "supervisor",
                "training",
                "quality",
                "unsuccessful",
                "formal relationship",
                "memoranda of understanding",
                "mou",
                "strategies for outreach",
                "outreach/education",
            )
        ):
            return "CH-06_GOVERNANCE_DOCUMENTATION"

        if any(
            k in s
            for k in (
                "active engagement",
                "early in the conversation",
                "chat and text",
                "establish a connection",
            )
        ) or (re.search(r"\baccess\b", s) and "supervis" not in s):
            return "CH-01_INTAKE_ACCESS"

        if any(
            k in s
            for k in (
                "ask about suicide",
                "prompt question",
                "thoughts of suicide",
                "four core principles",
                "imminent risk",
                "attempt in progress",
                "assess immediate safety",
                "safety assessment",
            )
        ):
            return "CH-02_TRIAGE_RISK"

        if any(
            k in s
            for k in (
                "safety plan",
                "safety planning",
                "advance directive",
                "de-escalat",
                "collaborat",
                "listen",
                "clarify",
                "alternative resources",
            )
        ):
            return "CH-03_DEESCALATION_SAFETY"

        if any(
            k in s
            for k in (
                "least invasive",
                "involuntary",
                "third-party",
                "third party",
                "confirm contact",
                "psap",
                "mobile crisis",
                "emergency service intervention",
                "dispatch",
            )
        ):
            return "CH-04_ESCALATION_REFERRAL"

        return "CH-06_GOVERNANCE_DOCUMENTATION"

    @staticmethod
    def _parse_payload(user_prompt: str) -> dict[str, Any]:
        marker = "JSON_PAYLOAD:\n"
        if marker in user_prompt:
            return json.loads(user_prompt.split(marker, 1)[1].strip())
        return {}


class GeminiProvider(LLMProvider):
    """Gemini REST API provider with retry + exponential backoff using standard library urllib."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: int = 45,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def complete_json(self, system_prompt: str, user_prompt: str, fallback: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.base_url}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )

        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                parts = body["candidates"][0]["content"]["parts"]
                raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                if raw_text.startswith("```"):
                    raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE | re.DOTALL).strip()
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    return parsed
                return fallback
            except urllib.error.HTTPError as exc:
                retryable = exc.code in (429, 500, 502, 503, 504)
                if retryable and attempt < self.max_retries:
                    delay = 1.5 * (2**attempt)
                    print(
                        f"[WARN] Gemini HTTP {exc.code} (attempt {attempt + 1}/{self.max_retries + 1}); retrying in {delay:.1f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(delay)
                    continue
                print(f"[WARN] Gemini provider fallback triggered ({exc}); returning fallback.", file=sys.stderr)
                return fallback
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
                if attempt < self.max_retries:
                    delay = 1.5 * (2**attempt)
                    print(
                        f"[WARN] Gemini transient error ({exc}) on attempt {attempt + 1}/{self.max_retries + 1}; retrying in {delay:.1f}s...",
                        file=sys.stderr,
                    )
                    time.sleep(delay)
                    continue
                print(f"[WARN] Gemini provider fallback triggered ({exc}); returning fallback.", file=sys.stderr)
                return fallback

        return fallback