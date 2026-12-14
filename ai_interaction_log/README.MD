# AI Interaction Log Disclosure

- **Synthetic Data Only:** All prompts, test scenarios, and examples in this project use synthetic data only (no real student, patient, or personal data). Source PDFs are public policy documents, not clinical records.

## AI Tools, Models & Session Types Used

| Purpose / Phase | AI Tool / Model | Session Type | Shareable Chat Link / Transcript |
|---|---|---|---|
| **Architecture understanding** | Claude | Web / IDE chat session | Exported transcript: https://claude.ai/share/218f13be-4612-4db1-b6a3-cf6fa3468a8b
| **Intuitions & conceptual walkthroughs** | Claude | Web / IDE chat session |: https://claude.ai/share/218f13be-4612-4db1-b6a3-cf6fa3468a8b
| **Code execution, compliance audit & fixes** | Gemini (`Gemini 4 Hydrogen (High)`) via Antigravity IDE | Local IDE agent session (client does not generate a public share URL) | Full session logs: `session_02.md`, `session_03.md`, `session_04.md` |

## Exported Transcripts

- `session_01.md` — Source PDF inventory & initial architecture notes 
- `session_02.md` — Compliance audit, source catalog, citation wiring 
- `session_03.md` — Full codebase audit, PDF layout ingestion fix, clause/paragraph citation fix, chapter routing & evaluator fixes, test expansion, pipeline flowchart & disclosure updates
- `session_04.md` — Wired RAG (`HybridRetriever`), cross-chapter contradictions, publication gate, `--mode generate|audit|repair` & `--resume`, fault-injection test suite, pinned dependencies, and Section 2 deliverable framing 
