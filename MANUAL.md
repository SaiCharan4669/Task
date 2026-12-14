# Operator and developer manual

Mental Wellness Crisis Response SOP Pipeline (`crisis-sop-pipeline` v1.2.0).

## Operator manual

### What this tool does

It reads the 988 Lifeline Suicide Safety Policy PDF and the Supplemental Guide PDF, extracts grounded SOP items, validates quotes, attaches full citations, scores a rubric, and writes a human review queue.

### Requirements

- Python 3.10+
- No API key for the default mock run
- Optional: `GEMINI_API_KEY` only if you use `--provider gemini`

### Install

From the project root (clean virtual environment with pinned dependencies):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

Or on macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Credential-free run (required reviewer path)

```bash
python -m sop_pipeline.cli run ^
  --docs data/Suicide-and-Crisis-Lifeline-Suicide-Safety.pdf data/Lifeline-Suicide-Safety.pdf ^
  --out-dir outputs ^
  --provider mock ^
  --gold-key data/gold_key.json ^
  --source-catalog data/source_catalog.json
```

On macOS/Linux, replace `^` with `\`.

This writes:

- `outputs/sop.json` — approved items with citations and `publication_status` (`PUBLISHED` or `BLOCKED`)
- `outputs/review_queue.json` — items that need a human
- `outputs/evaluation_report.json` — rubric score, coverage gaps, contradictions, and publication gate status
- `outputs/checkpoint.json` — resumable pipeline state (`all_spans`, `selected_spans`, `candidates`, `validated`, `verifications`, `reviews`)

### Pipeline Modes (Generation-only, Audit-only, Resume, Targeted Repair)

1. **Generation-only** (`--mode generate`) — ingest, run `HybridRetriever` RAG, extract candidates, validate, and write `candidates.json` + `checkpoint.json`:

```bash
python -m sop_pipeline.cli run --docs data/Suicide-and-Crisis-Lifeline-Suicide-Safety.pdf data/Lifeline-Suicide-Safety.pdf --out-dir outputs --mode generate --provider mock
```

2. **Audit-only** (`--mode audit`) — run Verifier, Reviewer, cross-chapter contradiction check, publication gate, and evaluation from `outputs/checkpoint.json`:

```bash
python -m sop_pipeline.cli run --out-dir outputs --mode audit --provider mock
```

3. **Resume after interruption** (`--resume`) — continue an interrupted `full`, `generate`, or `audit` run from `outputs/checkpoint.json`:

```bash
python -m sop_pipeline.cli run --docs data/Suicide-and-Crisis-Lifeline-Suicide-Safety.pdf data/Lifeline-Suicide-Safety.pdf --out-dir outputs --mode full --resume --provider mock
```

4. **Targeted repair** (`--mode repair`) — re-extract/re-validate/re-audit only flagged items (`--item-ids ...`) or specific chapters (`--chapters ...`), or automatically repair all unapproved/missing-chapter items when no filter is passed:

```bash
python -m sop_pipeline.cli run --out-dir outputs --mode repair --provider mock
```

Useful RAG and gate flags: `--no-rag`, `--rag-top-k`, `--rag-min-score`, `--strict-freshness`, `--allowed-jurisdictions`, `--fail-on-blocked`.

### Optional Gemini run

1. Copy `.env.example` to `.env`
2. Set `GEMINI_API_KEY` (never commit `.env`)
3. Run the same command with `--provider gemini`

If Gemini fails, the provider falls back to empty/safe JSON rather than crashing.

### Human-in-the-loop review

```bash
python -m sop_pipeline.cli review ^
  --sop outputs/sop.json ^
  --queue outputs/review_queue.json ^
  --item-id SOP-POL-P03B03-02-23f609 ^
  --decision approve ^
  --reviewer synthetic-reviewer-01 ^
  --note "Verified involuntary dispatch last-resort and supervisory consultation context against policy 2.1."
```

`--decision reject` moves the item to `rejected_items` in `sop.json`. Every decision appends a UTC audit record and updates `evaluation_report.json` (when present in the output folder). Use only synthetic reviewer names.

### How to read a citation

Each item includes:

```json
"citation": {
  "source_identity": "988 Suicide & Crisis Lifeline Suicide Safety Policy (2024)",
  "source_date": "Effective 2022-12-27; last revision 2024-06-27; next review due 2026-05-27",
  "provision": "1.2",
  "page": 1,
  "paragraph": "6",
  "url": "https://988lifeline.org/wp-content/uploads/2024/09/988-Suicide-and-Crisis-Lifeline-Suicide-Safety-Policy-2024.pdf"
}
```

`source_quote` must appear verbatim in the cited span. Do not treat the SOP as clinical advice; it is a grounded extraction for review.

### Tests

```bash
python -m pytest tests -q
```

## Developer manual

### Layout

```text
src/sop_pipeline/   pipeline package
  cli.py            run (full/generate/audit/repair, --resume) / review commands
  ingestion.py      PDF/text → SourceSpan
  rag.py            HybridRetriever (BM25 + anchor boost), injection & status filters, abstention
  agents.py         extractor (batched + targeted repair), verifier, reviewer
  providers.py      MockProvider + GeminiProvider (retry/backoff + fallback)
  validators.py     schema, placeholder, quote, injection, catalog, contradiction checks
  citations.py      catalog-backed citation objects
  state_machine.py  APPROVED vs NEEDS_HUMAN_REVIEW + publication gate
  evaluator.py      weighted rubric + publication status
  models.py         chapters, modalities, weights
data/               PDFs, gold_key.json, source_catalog.json
tests/              synthetic-only unit and fault-injection tests
ai_interaction_log/ AI disclosure transcripts
```

### Provider contract

`LLMProvider.complete_json(system_prompt, user_prompt, fallback) -> dict`

The first line of `system_prompt` selects the mock behavior (`EXTRACTOR_AGENT`, `VERIFIER_AGENT`, `REVIEWER_AGENT`). Keep that header if you add a new live provider.

### Adding a source document

1. Place the file under `data/`
2. Add identity, dates, URL, and local path to `data/source_catalog.json`
3. Re-run `crisis-sop run`

### Adding a chapter

Edit `CHAPTERS` in `models.py`, mapping keywords in `MockProvider._map_chapter`, and `expected_chapters` in `gold_key.json`.

### Extending the rubric

Edit `RUBRIC_WEIGHTS` in `models.py` and the corresponding arithmetic in `evaluator.py`. Weights should sum to 1.0.

### Safety notes for contributors

- Do not add real names, phone numbers, EHR extracts, or student records
- Keep reviewer identities synthetic
- Never commit or include `.env` (or any live API keys) in a submission archive; distribute `.env.example` only
