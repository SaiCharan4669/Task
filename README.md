# Mental Wellness Crisis Response SOP Pipeline

Extracts a cited, reviewable crisis-response SOP from two public 988 Lifeline PDFs. Default run uses a **deterministic mock LLM** so reviewers do not need credentials.

## Quick start (no API key)

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest tests -v
python -m sop_pipeline.cli run --docs data/Suicide-and-Crisis-Lifeline-Suicide-Safety.pdf data/Lifeline-Suicide-Safety.pdf --out-dir outputs --provider mock
```

Full operator and developer instructions: [MANUAL.md](MANUAL.md). Design decisions (chapters, agents, rubric, CLI, workflow): [DESIGN.md](DESIGN.md).

## Sources

Working copies live in `data/`. Bibliographic identity, dates, and URLs are in `data/source_catalog.json`.

- 988 Suicide & Crisis Lifeline Suicide Safety Policy (2024) — effective 2022-12-27, revised 2024-06-27  
  https://988lifeline.org/wp-content/uploads/2024/09/988-Suicide-and-Crisis-Lifeline-Suicide-Safety-Policy-2024.pdf
- Lifeline Suicide Safety Policy (2024): Supplemental Guide — published 2024-07, updated 2025-02  
  https://988lifeline.org/wp-content/uploads/2026/04/Lifeline-Suicide-Safety-Policy-2024-Supplemental-Guide.pdf

These are policy documents, not patient or student records. All scenarios and review notes in this repo are synthetic.

## AI disclosure

Transcripts: [ai_interaction_log/](ai_interaction_log/). Add shareable chat URLs in `ai_interaction_log/README.MD` when you export them.
