# Extraction sample transcripts (Day 5)

Seven short meetings. Matching MANUALLY PREPARED reference outputs are in
`../expected_extractions/<same name>.json`. They were written by hand and are NOT LLM results.

| File | Scenario | Chunking |
|---|---|---|
| 01_confirmed_decisions | two confirmed decisions with approvers | default (1 chunk) |
| 02_proposed_unresolved_disagreement | proposals, unresolved items, a disagreement, one confirmed decision | default |
| 03_actions_owners_deadlines | explicit owners, several owners, deadlines, priority with reason, a completed task | default |
| 04_actions_unassigned_no_deadline | unassigned tasks, missing/vague deadlines | default |
| 05_risks_categories_severity | blocker vs concern, five categories, high/low/unknown severity | default |
| 06_repeated_across_overlap | same decision/task restated across overlapping chunks | chunk_size 320, overlap 150 (3 chunks) |
| 07_ambiguous_no_decisions | hedged ideas that must NOT become decisions/actions/risks | default |

Meeting date used for deadline normalization: 2026-03-04 (a Wednesday).
Each JSON has `expected` (final, consolidated records) and `mock_llm_answers_per_chunk`
(what a model might return per chunk; also hand-written). Earlier-day samples
(`../chunking_*.txt`, `../expected_summaries/`) are reused for the summary work.
