# Design decisions — Mental Wellness Crisis Response SOP Pipeline

This document records the design choices for chapter list, agent roles, rubric, CLI, workflow, citations, and data policy.

## Problem

Turn two 988 Lifeline source PDFs into a structured, reviewable SOP with grounded quotes, modality labels, and a human approval path. Reviewers must be able to run the pipeline with no API key.

## Chapter list

Operational chapters map the Lifeline policy + supplemental guide into a crisis-center SOP:

| ID | Chapter | Why it exists |
|---|---|---|
| `CH-01_INTAKE_ACCESS` | Intake and access | Active engagement, chat/text timing, access to the contact |
| `CH-02_TRIAGE_RISK` | Triage and suicide risk | Ask about suicide, Four Core Principles, imminent risk, attempt in progress |
| `CH-03_DEESCALATION_SAFETY` | De-escalation and safety planning | Collaborate, safety plan, least-invasive alternatives |
| `CH-04_ESCALATION_REFERRAL` | Escalation and referral | Involuntary intervention as last resort, third-party, PSAP/mobile crisis, confirm contact |
| `CH-05_FOLLOWUP_CONTINUITY` | Follow-up and continuity | Wrap-up, safety check, continuity after dispatch |
| `CH-06_GOVERNANCE_DOCUMENTATION` | Governance and documentation | Written center policy, supervisory review, documentation of unsuccessful contact |

Core coverage required to avoid a gap flag: CH-01, CH-02, CH-04, CH-06. CH-03 and CH-05 are expected when the corpus supports them.

## Agent roles

Three LLM roles share one provider interface (`MockProvider` or `GeminiProvider`):

1. **Extractor** — reads source spans, emits SOP candidates (`item_id`, `chapter`, `modality`, `claim`, `source_quote`, `span_id`). Batched by span so live LLM calls are not one giant prompt.
2. **Verifier** — checks that `source_quote` is inside the span and that the claim is supported. Deterministic mock requires a verbatim quote plus term overlap.
3. **Reviewer** — safety/policy audit. Flags involuntary dispatch without last-resort/supervision language, peer-as-supervisor, third-party anonymity conditions, and dispatch without confirmation/review.

A **deterministic validator** (not an LLM) then checks schema, modality, chapter, exact quote, and citation completeness.

## Rubric

Weights in `src/sop_pipeline/models.py`:

| Criterion | Weight | Meaning |
|---|---|---|
| Quote grounding | 0.20 | `source_quote` is an exact substring of the span |
| Schema / modality validity | 0.15 | Required fields, legal chapter, MUST/SHOULD/MAY |
| Span-to-claim support | 0.20 | Verifier `supported=true` |
| Safety gap coverage | 0.20 | Reviewer `safety_ok` minus missing-core-chapter penalty |
| Citation completeness | 0.15 | Identity, date, provision, page, paragraph, URL |
| Gold-key alignment | 0.10 | Expected chapters present and enough approved items |

## CLI and workflow

```text
PDFs/text  -> ingest spans -> Extractor -> Validator + citations
     -> Verifier + Reviewer -> APPROVED or NEEDS_HUMAN_REVIEW
     -> evaluate vs gold key -> sop.json, review_queue.json, evaluation_report.json
     -> crisis-sop review  (human approve/reject with audit trail)
```

Commands:

- `crisis-sop run --docs ... --out-dir ... --provider mock|gemini`
- `crisis-sop review --sop ... --queue ... --item-id ... --decision approve|reject`

Default provider is **mock** so a reviewer needs no credentials.

## Citation policy

Legal, regulatory, and operational claims must carry:

- source identity
- date (effective / revision / published as given on the document)
- provision (clause/section captured as `clause_anchor`)
- page and paragraph
- public URL plus local working copy path

Catalog: `data/source_catalog.json`. The two corpus PDFs are public 988 Lifeline documents, not clinical records.

## Data policy

All prompts, tests, reviewer names, and notes are **synthetic**. The PDFs are policy sources, not patient or student data. Output JSON is labeled `SYNTHETIC_ONLY`.
