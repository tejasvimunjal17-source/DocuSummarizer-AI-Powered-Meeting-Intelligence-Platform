# DocuSummarizer — AI-Powered Meeting Intelligence Platform

![Image Alt](https://github.com/tejasvimunjal17-source/DocuSummarizer-AI-Powered-Meeting-Intelligence-Platform/blob/main/docusummarizer_ai_photograph.png)

CODE-A-NOVA AI Internship · Month 2 · Task

> **Status: Day 6 implemented (token tracking, cost estimation, budgets, usage logging, optimization).**
> The project is still being completed: Days 7-10 (Streamlit UI, JSON/PDF export, evaluation, final documentation)
> are NOT done yet. Day 1: config + schemas. Day 2: ingestion, normalization, speaker turns. Day 3: chunking.
> Day 4: summaries. Day 5: decisions, action items, risks, de-duplication and `MeetingExtraction`. Day 6: usage control.
> **Verification status:** automated tests were written for Days 1-6 but the LangChain-dependent parts have not been
> run in an environment with all dependencies installed, and no real LLM call has been made. See the "Verification
> status" notes in the Day 4, Day 5 and Day 6 sections.

## Project overview and objective
DocuSummarizer will read raw meeting transcripts and extract an executive
summary, key decisions (with speaker), action items (owner + deadline), risk
flags (with severity) and topic clusters, shown in a Streamlit app with JSON and
PDF export. The full plan is the official 10-day CODE-A-NOVA brief.

## Technology stack
| Area | Technology |
|---|---|
| Language | Python 3.11+ |
| LLM | Google Gemini (default, free tier) — OpenAI GPT-4o supported by config |
| Framework | LangChain + LangChain Community |
| Validation | Pydantic v2 |
| Config | python-dotenv |
| Testing | pytest |
| Later days | Streamlit, python-docx, PyMuPDF, ReportLab, rouge-score |

![Image Alt](https://github.com/tejasvimunjal17-source/DocuSummarizer-AI-Powered-Meeting-Intelligence-Platform/blob/main/docusummarizer_ai_blueprint.png)

## Initial architecture
- `config/` loads and validates settings from environment variables.
- `schemas/` Pydantic models for the extraction result.
- `services/llm_service.py` creates a LangChain chat model for the chosen provider.
- Other folders are empty placeholders for Days 2–10.

## Folder structure
```
DocuSummarizer/
├── config/            settings.py (secure env config)
├── schemas/           extraction_models.py (Day 1), summary_models.py (Day 4), extraction_records.py (Day 5)
├── services/          llm_service.py (LLM factory); summarization_service.py + summarization_utils.py (Day 4);
│                      extraction_service.py, extraction_consolidation.py, extraction_utils.py, meeting_assembly.py (Day 5)
├── prompts/           summarization_prompts.py (Day 4), extraction_prompts.py (Day 5)
├── ingestion/         parsers, normalizer, speaker detector, service (Day 2)
├── chunking/          speaker-aware chunking engine (Day 3)
├── chains/            summarization_chains.py (Day 4), extraction_chains.py (Day 5)
├── evaluation/        (Day 9)
├── tests/             Day 1 + Day 2 test files
├── sample_transcripts/  chunking samples (Day 3), expected_summaries/ (Day 4),
│                      extraction/ + expected_extractions/ (Day 5)
├── reports/           (Day 8-9)
├── requirements.txt  .env.example  .gitignore  pytest.ini  README.md
```
`app.py` (Streamlit) is intentionally not created yet; it belongs to Day 7.

## Install
Requires Python 3.11 or newer.
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
(On Android, Termux or a cloud environment such as GitHub Codespaces works.)

## Environment and API key setup
```bash
cp .env.example .env
```
Open `.env` and replace `your_api_key_here` with your real Gemini key
(free key: Google AI Studio). Settings used:

| Variable | Meaning | Default |
|---|---|---|
| `LLM_PROVIDER` | `gemini` or `openai` | `gemini` |
| `GEMINI_API_KEY` | your Gemini key | required for gemini |
| `OPENAI_API_KEY` | your OpenAI key | required for openai |
| `LLM_MODEL` | model name | `gemini-2.5-flash` / `gpt-4o` |
| `LLM_TEMPERATURE` | 0.0 – 2.0 | `0.0` |

The default Gemini model name is unverified; if the API rejects it, set `LLM_MODEL`.

## API key security
- Keys are read only from environment variables / `.env`.
- `.env` is in `.gitignore`. Never commit it, never share it in chat or screenshots.
- Settings objects hide the key when printed or logged.
- If a key leaks, delete it in Google AI Studio and create a new one.

## Run the tests
```bash
python -m pytest -v
```
These tests use no network and no API key.

## Current implementation status
See also the Day 2 section below. Implemented in Day 1: folder structure, requirements, `.env.example`, `.gitignore`,
secure settings loader, LLM factory (`build_llm`), Pydantic schemas, unit tests.

Not yet verified: a real Gemini API call (never performed), `pip install` of
`requirements.txt` in a clean environment.

## Features not yet implemented
Days 3-6 are implemented (see below). Still to do: Streamlit UI (7), JSON/PDF export (8),
ROUGE evaluation (9), final integration, demos and documentation (10).

## Troubleshooting
If pip reports a version conflict between LangChain packages, install them
together without pins and then freeze the working versions:
`pip install langchain langchain-community langchain-google-genai pydantic python-dotenv pytest`

---

# Day 2: Document ingestion

## Supported file formats
| Format | Library | Notes |
|---|---|---|
| `.txt` | Python built-ins | UTF-8, UTF-8 BOM, UTF-16/32 (with BOM), Windows-1252 fallback (with warning) |
| `.docx` | python-docx | Body paragraphs and table rows, in document order |
| `.pdf` | PyMuPDF | Text layer only, page by page |

Anything else (for example `.doc`, `.csv`) is rejected with `UnsupportedFileFormatError`.

## Architecture
```
file / bytes
   -> ingestion_service.detect_file_format()      (by extension)
   -> TxtParser | DocxParser | PdfParser          (raw text, warnings)
   -> text_normalizer.normalize_text()            (clean text)
   -> speaker_detector.detect_speaker_turns()     (list of SpeakerTurn)
   -> IngestionResult (Pydantic)
```
Files in `ingestion/`: `errors.py`, `models.py`, `base_parser.py`, `txt_parser.py`,
`docx_parser.py`, `pdf_parser.py`, `text_normalizer.py`, `speaker_detector.py`,
`ingestion_service.py`.

## How to use
```python
from ingestion import ingest_file, ingest_bytes

result = ingest_file("sample_transcripts/meeting.txt")
print(result.speakers, result.speaker_count, result.warnings)
for turn in result.speaker_turns:
    print(turn.index, turn.speaker, turn.timestamp, turn.text)
```
`IngestionResult` holds: `filename`, `file_format`, `raw_text` (exactly as extracted),
`normalized_text`, `speaker_turns`, `speakers`, `speaker_count`, `has_speaker_labels`,
`page_count` (PDF), `word_count`, `status`, `warnings`. Failures raise a subclass of
`IngestionError` (`UnsupportedFileFormatError`, `InvalidDocumentError`,
`EmptyDocumentError`, `OCRRequiredError`).

## Text normalization
Applies Unicode NFC, unifies line endings, turns non-breaking spaces into spaces,
removes zero-width characters and control characters, collapses repeated spaces and
extra blank lines, and trims. It never removes punctuation, speaker labels,
timestamps, or merges lines/speakers. The original text is kept in `raw_text`.

## Speaker-turn detection
Recognized: `Rahul: text`, `[10:30] Rahul: text`, `(10:30:15)`, `10:30 Rahul:`,
`[10:30 AM] Rahul:`, `Speaker 1:`, `SPEAKER_01:`, `Participant A:`, `Dr. Rahul Sharma:`,
and non-Latin names. Multi-line statements are supported (lines directly after a label
belong to that speaker). Text with no label gets `speaker = None` (unknown); names are
never invented. Header words such as `Note:`, `Agenda:`, `Date:` are not speakers.
The complete rule list and limitations are in the docstring of
`ingestion/speaker_detector.py`.

## Install and run the ingestion tests
```bash
pip install -r requirements.txt
python -m pytest tests -v
```
Run only Day 2 tests:
```bash
python -m pytest tests/test_txt_parser.py tests/test_docx_parser.py tests/test_pdf_parser.py tests/test_pdf_parser_mocked.py tests/test_text_normalizer.py tests/test_speaker_detector.py tests/test_ingestion_service.py -v
```
`test_pdf_parser.py` uses real PyMuPDF and is skipped automatically if PyMuPDF is not
installed. `test_pdf_parser_mocked.py` uses a fake PyMuPDF to test our own logic only.

## Known limitations (Day 2)
- **Scanned PDFs (no text layer) need OCR, which is not implemented.** They raise
  `OCRRequiredError`. OCR is not part of the mandatory scope.
- DOCX: headers, footers, footnotes, text boxes, comments and images are not extracted.
  Tables are read row by row (cells joined by tabs), so a Speaker|Text table is not
  turned into speaker turns.
- PDF: page headers, footers and page numbers appear as normal text. Password-protected
  PDFs are rejected. Reading order for multi-column layouts depends on PyMuPDF.
- Speaker detection is rule-based (see limitations in `speaker_detector.py`): lowercase
  names, labels with brackets like `Rahul (PM):`, and timestamps after the name are not
  recognized. A blank line ends a speaker's turn.
- File type is decided by the extension, not by file content.
- Chunking is not implemented yet (Day 3).

---

# Day 3: Speaker-aware chunking

## Why chunking is necessary
LLMs can only read a limited amount of text at once, and a 50,000-word transcript is far
too long for one prompt. Chunking cuts the transcript into smaller pieces that can be
summarized one by one (Day 4). Cutting carelessly would split a person's sentence or
lose who said it, so our chunker works on **speaker turns** from the Day 2 ingestion layer.

## How it works
```
IngestionResult.speaker_turns
  -> units: each turn is one unit; a turn that is too long for one chunk is divided
            by LangChain's RecursiveCharacterTextSplitter into fragments
  -> packing: units are placed into chunks in order; a chunk is closed BEFORE a unit
            that would exceed chunk_size, so boundaries fall between turns
  -> overlap: the next chunk starts with a copy of the last whole turn(s)/fragments of
            the previous chunk, up to chunk_overlap characters
  -> TextChunk objects with metadata
```
**Where LangChain is used:** `RecursiveCharacterTextSplitter` (package
`langchain-text-splitters`) divides every turn that does not fit into one chunk. Its
separators are tried in this order: blank line, line break, sentence end (`. ! ? ...`
and CJK/Hindi marks), clause end (`, ; :`), space. There is no empty-string separator,
so a word is never cut in half.
**What is our own code:** the whole-turn packing and the turn-level overlap
(`chunking/packing.py`), because the LangChain splitter does not know about speakers.

## Speaker-aware boundaries
- Chunks break between turns whenever possible; a turn is not cut if it fits.
- A turn that is too long is cut at sentence boundaries where possible.
- Every fragment of a divided turn repeats the speaker name and timestamp
  (e.g. `[10:05] Alice: ...`) and is marked as a continuation
  (`segment.fragment_index > 0`, chunk `is_continuation=True`).
- Unlabeled text keeps `speaker=None`; no names are invented.
- **Not every turn stays intact:** a long turn is divided (reported as `split_turn_count`).
- A single sentence longer than the limit is cut at a clause or word boundary; the
  fragment gets `ends_mid_sentence=True` and a warning is recorded.
- A single "word" longer than the limit (for example a very long URL) cannot be cut. Its
  chunk becomes larger than `chunk_size`. It is reported (warning + validation issue)
  and is never truncated.

## Chunk size and overlap (CHARACTERS, not tokens)
`chunk_size` (default 1500) and `chunk_overlap` (default 200) count **characters** of the
rendered chunk text, labels included. They are not tokens (token counting comes on Day 6).
Rules: `chunk_size >= 50`, `chunk_overlap < chunk_size`, and `chunk_overlap <= chunk_size/2`.
Configure in code `ChunkingConfig(chunk_size=800, chunk_overlap=100)` or with the optional
environment variables `CHUNK_SIZE` and `CHUNK_OVERLAP` (`ChunkingConfig.from_env()`).
Overlap copies whole turns/fragments only, never half a sentence, so it can be smaller
than `chunk_overlap` (or zero) when the last turn is longer than the overlap setting.

## Chunk metadata
Each `TextChunk` has: `chunk_id`, `chunk_index`, `text`, `character_count`, `word_count`
(whitespace-separated words), `speakers`, `speaker_turn_ids`, `start_timestamp`,
`end_timestamp`, `is_continuation`, `overlap_character_count`, `source_filename` and
`segments` (the structured statements; overlap copies are marked `is_overlap=True`).
Chunk text format: `[timestamp] Speaker: statement`, one statement per line.

## Usage example
```python
from chunking import (ChunkingConfig, chunk_ingestion_result,
                      format_chunk_preview, validate_chunks)
from ingestion import ingest_file

ingestion = ingest_file("sample_transcripts/chunking_realistic_meeting.txt")
config = ChunkingConfig(chunk_size=1500, chunk_overlap=200)
result = chunk_ingestion_result(ingestion, config)

print(format_chunk_preview(result, max_chunks=3, preview_chars=100))
report = validate_chunks(result.chunks, result.config, ingestion.speaker_turns)
print(report.is_valid, report.codes())
```
Other entry points: `chunk_file(path)`, `chunk_text(text)`, `chunk_turns(turns)`.

## Chunk preview
`format_chunk_preview(result, max_chunks=5, preview_chars=120)` returns text with the
total chunk count and, for the first chunks, index, character count, word count,
speakers, continuation flag, overlap size and a shortened text. `print_chunk_preview`
prints it; `build_chunk_previews` returns structured `ChunkPreview` objects.

## Size and content validation
`validate_chunks(chunks, config, source_turns=None)` returns a `ChunkValidationResult`
(`is_valid`, `issues`, `errors`, `warnings`, `codes()`). It checks: empty chunks, sequential
indexes, character and word counts, speaker/turn/timestamp metadata, chunk text matching its
segments, size limit, overlap rules and overlap content, chronological order and (when
`source_turns` is given) that no turn text was lost, duplicated or re-attributed.
An oversized chunk that consists of one undividable piece is a **warning**
(`oversized_unsplittable`), any other oversized chunk is an **error**.

## Run the chunking tests
```bash
pip install -r requirements.txt
python -m pytest tests -v                  # whole suite (Day 1 + 2 + 3)
python -m pytest tests/test_chunk_models.py tests/test_speaker_aware_splitter.py \
  tests/test_chunking_service.py tests/test_chunk_validator.py tests/test_chunk_preview.py -v
```
Modules that need LangChain skip themselves automatically if `langchain-text-splitters`
is not installed.

## Sample data for chunking
`sample_transcripts/`: `chunking_short_meeting.txt`, `chunking_long_turns.txt`,
`chunking_mixed_unlabeled.txt`, `chunking_multilingual.txt` and
`chunking_realistic_meeting.txt` (about 4,500 words, 97 turns, 5 speakers).

## Change to Day 2 code (additive)
`ingestion/speaker_detector.py` now also recognizes a timestamp in brackets or
parentheses **after** the name: `Alice [10:00 AM]: ...`, `Rahul (10:30): ...`. All
previously supported formats are unchanged. New tests were added; none were removed or edited.

## Known limitations (Day 3)
- Sizes are characters, not tokens.
- Overlap is turn-level (whole turns/fragments), not an exact character count.
- The sentence separator also triggers after abbreviations such as "Dr." when a long
  turn has to be divided.
- Word counts use whitespace splitting; Chinese/Japanese text without spaces counts as few words.
- Quality depends on Day 2 speaker detection (see its limitations). Text after a blank line
  with no label is a separate unknown-speaker turn.
- Chunks are not sent to any LLM yet (Day 4).

---

# Day 4: Per-chunk summaries and the global executive summary

## Architecture
```
Day 2 ingestion -> Day 3 chunks (TextChunk) -> Day 4 map: one summary per chunk
   -> (only if the summaries are too big) hierarchical merge, level by level
   -> one final request: global executive summary  -> MeetingSummaryResult
```
| File | Role |
|---|---|
| `prompts/summarization_prompts.py` | All prompt text (chunk, merge, global) as LangChain `ChatPromptTemplate`s, documented |
| `chains/summarization_chains.py` | LCEL chains `prompt \| chat model \| text`, plus `PydanticOutputParser`s |
| `schemas/summary_models.py` | Pydantic models: LLM outputs, `ChunkSummary`, `GlobalExecutiveSummary`, `MeetingSummaryResult`, `SummarizationConfig` |
| `services/summarization_service.py` | `SummarizationService` and the convenience functions |
| `services/summarization_utils.py` | Pure helpers: error classification, secret redaction, timeouts, batching |
| `tests/llm_fakes.py` | Fake LLM (a real LangChain Runnable) used by the tests |

## Per-chunk summarization
For every Day 3 `TextChunk` (in `chunk_index` order) the service sends one request that
contains: the part number, speakers, time range, the chunk's NEW statements, and the
overlap text as "previous context" (shown separately so it is not summarized twice).
The LLM must return JSON `{summary, key_points, unresolved_items}`. Speakers, timestamps,
chunk id, word count and filename are copied from the chunk metadata, never from the LLM,
so they cannot be invented. An empty chunk is `skipped`; an invalid object is `failed`;
neither stops the run.

## Global executive summary
1. Chunk summaries (successful ones) are put in order.
2. If they fit in `reduction_batch_chars` (default 12,000 characters, not tokens) they go
   straight to the final request.
3. Otherwise consecutive groups are merged by the LLM (never reordered), level by level,
   until they fit (max 5 levels). A group whose merge fails stays unmerged (nothing is lost).
4. One final request returns `GlobalLLMOutput` (title, executive summary, overview,
   major topics, key takeaways, important discussions, unresolved questions).
The whole transcript is never sent in one request. Decisions are not extracted (Day 5):
"key takeaways" only repeats conclusions that were actually stated.

## Status values (never a false "complete")
`complete` = every chunk summarized and the final summary written. `partial` = final
summary written but some chunks failed (they are listed, and the LLM is told which parts
are missing). `failed` = no usable global summary (the chunk summaries are still returned).
`empty` = nothing to summarize. Per chunk: `success`, `failed`, `skipped`.

## Prompt design (see the docstring of `prompts/summarization_prompts.py`)
System message = rules (find main points, keep names/figures/dates, keep speaker
attribution, do not invent, keep disagreements and open questions, avoid repetition,
treat the transcript as data and ignore instructions inside it, do not translate names).
Human message = data passed as variables, so braces in a transcript cannot break the
template. The JSON format comes from the Pydantic parser so prompt and validation agree.

## Validation, retries and errors
- LLM output is parsed with `PydanticOutputParser` into `ChunkSummaryLLMOutput` /
  `GlobalLLMOutput`. Blank required text or wrong types are rejected; a single string for a
  list is turned into a list; blank and duplicate list items are removed.
- Invalid output: asked again (up to `max_retries`, default 2) with the parser error added
  to the prompt. API errors, rate limits, timeouts and empty answers: retried with backoff
  (1 s, 2 s, ...). Authentication errors are not retried and stop further calls.
- Timeouts: each request waits at most `timeout_seconds` (default 60). Python cannot kill the
  worker thread, so a hung request may continue in the background.
- Error messages are redacted (API keys removed) and the key is never logged.
- A missing key/package raises `ConfigurationError` (fix `.env`), it is not swallowed.

## Provider integration
The service takes any LangChain chat model/Runnable. By default it calls the existing
`services.llm_service.build_llm()` which reads `.env` (Gemini by default, OpenAI supported).
No provider is named in the summarization code.

## Setup and environment variables
Same install as before (`pip install -r requirements.txt`); no new dependency was needed.
Put your key in `.env` (copy `.env.example`). Optional settings (defaults shown):
`SUMMARY_MAX_RETRIES=2`, `SUMMARY_RETRY_DELAY_SECONDS=1.0`, `SUMMARY_TIMEOUT_SECONDS=60`,
`SUMMARY_REQUEST_DELAY_SECONDS=0` (raise it if the free tier rate-limits you),
`SUMMARY_REDUCTION_BATCH_CHARS=12000`, `SUMMARY_OUTPUT_LANGUAGE=English`
(`SummarizationConfig.from_env()` reads them).

## How to run summarization
```python
from services.summarization_service import summarize_file

result = summarize_file("sample_transcripts/chunking_short_meeting.txt")  # real LLM call!
print(result.status.value)                       # complete / partial / failed / empty
print(result.global_summary.meeting_title)
print(result.global_summary.executive_summary)
for item in result.chunk_summaries:
    print(item.chunk_id, item.status.value, item.summary)
print(result.llm_call_count, result.retry_count, result.warnings)
```
Other entry points: `summarize_text(text)`, `summarize_chunking_result(chunking_result)`,
or `SummarizationService(llm, config)` for full control. Pass `llm=` to use your own model.
`result.global_summary.to_executive_summary()` converts to the Day 1 `ExecutiveSummary`.

## Expected-summary examples
`sample_transcripts/expected_summaries/*.json` (short, multi-speaker long turns, missing
speakers, multilingual, long realistic meeting). **They are hand-written examples, not
LLM output**; each file says so. Tests check they are valid and match the real chunk
counts, speakers and timestamps of the sample transcripts.

## Run the tests
```bash
python -m pytest tests -v                       # everything (mocked LLM, no key needed)
python -m pytest tests/test_summary_models.py tests/test_summarization_utils.py \
  tests/test_summarization_prompts.py tests/test_chunk_summarization.py \
  tests/test_global_summary.py tests/test_summarization_service.py -v
RUN_REAL_LLM_TESTS=1 python -m pytest tests/test_real_llm_integration.py -v   # optional REAL API call
```

## Verification status (honest)
Written: Day 4 tests with a mocked LLM. The standard-library helper module was executed
with plain Python checks. Not yet verified by the author: pytest runs, the real LangChain
chain/parser behaviour, any real Gemini/OpenAI call, and the full 50,000-word pipeline.

## Known limitations (Day 4)
- Sizes are characters, not tokens (token tracking is Day 6).
- Requests are sequential (kind to free-tier limits, but slow for very long meetings).
- Output quality depends on the model; JSON compliance is enforced by validation and retries.
- The timeout stops waiting but cannot cancel a running request.
- If merging fails repeatedly the final request can exceed the size limit (a warning is added).
- Summaries cover content only; decisions/actions/risks (Day 5) are not extracted yet.

---

# Day 5: Decisions, action items and risks

## What it does
For every chunk (Day 3) the extraction service asks the LLM for **decisions**, **action
items** and **risks** using three dedicated prompts, checks the answers against the chunk
text, merges duplicates found in overlapping chunks, and assembles everything with the Day 4
summary into the Day 1 `MeetingExtraction`.

```
chunks (Day 3) + chunk summaries (Day 4)
   -> 3 requests per chunk: decision / action / risk       (LangChain prompt | chat model | parser)
   -> validation by Pydantic (retry with a correction message if invalid)
   -> grounding checks against the ORIGINAL chunk text
   -> consolidation: merge duplicates across overlapping chunks, assign ids D-001 / A-001 / R-001
   -> MeetingIntelligenceResult  (summary + extraction + MeetingExtraction + metadata)
```
Because 3 requests are made per chunk, a 20-chunk meeting needs about 60 extraction requests
(plus the Day 4 requests). `ExtractionConfig(kinds=[...])` can limit which kinds run, and
`SUMMARY_REQUEST_DELAY_SECONDS` helps with free-tier rate limits.

## Decision extraction
Fields: `decision_id`, `decision`, `description`, `speaker` (who proposed/announced it),
`participants`, `confirmed_by`, `disagreed_by`, `context`, `topic`, `timestamp`,
`supporting_evidence` (exact quotes), `status`, `source_chunk_id(s)`.
`status`: **confirmed** (clearly decided/agreed), **proposed** (suggested, not approved),
**unresolved** (open, deferred or disputed), **rejected** (explicitly turned down).
Suggestions are never confirmed decisions; approvals are only listed for people who explicitly
agreed; objections are kept in `disagreed_by`.

## Action item extraction
Fields: `action_id`, `task`, `description`, `owners` (a list: several owners are kept),
`assigned_by`, `deadline` (original wording), `deadline_normalized`, `priority`,
`priority_reason`, `status`, `related_topic`, `context`, `timestamp`, `supporting_evidence`,
`source_chunk_id(s)`.
- **Owner**: only when explicitly named ("Hari, please...", "I will..."). Nobody named -> empty
  list and status `unassigned`. Owners that do not occur in the chunk text are removed.
- **Deadline**: the original wording is kept ("by Friday"). A calendar date is added only when
  a meeting date is known (`EXTRACT_MEETING_DATE`) and the wording is unambiguous
  ("Friday", "tomorrow", "March 20"). "next Friday", "before ..." and similar stay without a date.
- **Priority**: high / medium / low / unknown. `high` without a stated reason is reset to unknown.
- **Status**: pending, in_progress, completed, unassigned, unknown (derived from owners/evidence).

## Risk detection
Fields: `risk_id`, `risk_title`, `description`, `category` (schedule, budget, technical,
resource, security, compliance, dependency, quality, responsibility, other), `severity`,
`probability` (low/medium/high/**unknown**), `impact`, `speaker`, `timestamp`, `mitigation`
(only if suggested), `is_blocker` (true only if work is already blocked), `status`,
`supporting_evidence`, `source_chunk_id(s)`. Severity and probability are `unknown` unless the
transcript indicates them. (The Day 1 `Severity` enum gained an `UNKNOWN` member for this.)

## Grounding (anti-hallucination checks)
After parsing, each item is compared with the chunk text: unknown speakers/owners/approvers are
removed, timestamps and deadline words that are not in the text are removed, evidence quotes
that cannot be found set `evidence_verified=false` (or drop the record when
`EXTRACT_REQUIRE_VERIFIED_EVIDENCE=true`). Every removal adds a warning to the result.

## De-duplication (`services/extraction_consolidation.py`)
Chunks overlap and people repeat themselves, so the same item may be extracted twice. Two
records are merged only if **all** hold: same chunk or chunks at most `max_chunk_distance`
(default 1) apart; near-identical text (word similarity >= 0.85) or fairly similar (>= 0.6) AND
the same quoted evidence; and compatible facts:
decisions - same status and speaker (a different speaker only if the wording is almost identical);
actions - same owners (an unassigned mention may join an assigned one), no conflicting deadline,
compatible priority and status; risks - same blocker flag, compatible category, severity and speaker.
Merging unions owners, evidence and **all source chunk ids**, fills missing fields, and counts
`merged_count`. Similar tasks with different owners or deadlines stay separate. Ids are
assigned afterwards in chronological order (D-001, A-001, R-001). Switch off with
`ExtractionConfig(deduplicate=False)`.

## MeetingExtraction integration (`services/meeting_assembly.py`)
`MeetingExtraction` (Day 1, unchanged) is filled with: `summary` from the global executive
summary, `decisions` = **confirmed decisions only**, `action_items`, `risks`, and `topics`
(major topics from the summary with the related decision/action/risk ids). Proposed and
unresolved decisions remain in `result.extraction`. `MeetingIntelligenceResult` also holds
`metadata` (title, date, speakers, time range, counts, **source_references**: record id -> chunk
ids) and `notes` that say honestly when something is partial or missing. Its `status` is
`complete` only if both the summary and the extraction are complete.

## Run the whole pipeline
```python
from datetime import date
from schemas.extraction_records import ExtractionConfig
from services.meeting_assembly import analyze_meeting_file

config = ExtractionConfig(meeting_date=date(2026, 3, 4))      # optional
result = analyze_meeting_file("sample_transcripts/extraction/03_actions_owners_deadlines.txt",
                              extraction_config=config)        # real LLM calls (uses .env)
print(result.status.value, result.notes)
for a in result.extraction.action_items:
    print(a.action_id, a.task, a.owners, a.deadline, a.deadline_normalized, a.source_chunk_ids)
print(result.meeting_extraction.to_json())                      # Day 1 MeetingExtraction
```
Also available: `analyze_meeting_text(text)`, `run_meeting_intelligence(chunking_result)`,
`ExtractionService(...).extract_chunks(...)` and `extract_from_file(path)` (extraction only).

## Configuration
| Setting (`ExtractionConfig`) | Env variable | Default |
|---|---|---|
| `kinds` | `EXTRACT_KINDS` (decision,action,risk) | all three |
| `meeting_date` | `EXTRACT_MEETING_DATE` (YYYY-MM-DD) | none |
| `require_verified_evidence` | `EXTRACT_REQUIRE_VERIFIED_EVIDENCE` | false |
| `deduplicate`, `max_chunk_distance`, `similarity_threshold`, `similarity_with_evidence` | (code only) | true, 1, 0.85, 0.6 |
| `use_chunk_summaries`, `max_summary_chars` | (code only) | true, 1200 |
| `llm` (retries, timeout, language) | `SUMMARY_*` (same as Day 4) | see Day 4 |
`ExtractionConfig.from_env()` reads the variables. API keys stay in `.env` as before.

## Prompt templates
`prompts/extraction_prompts.py` (documented, with reasoning); a readable overview is in
`docs/EXTRACTION_PROMPTS.md`.

## Sample fixtures (manually prepared, not LLM output)
`sample_transcripts/extraction/` holds seven transcripts and
`sample_transcripts/expected_extractions/` the matching hand-written reference outputs:
01 confirmed decisions - 02 proposed/unresolved decisions with a disagreement - 03 assigned
actions with deadlines - 04 unassigned actions without deadlines - 05 risks of several
categories and severities - 06 duplicates across overlapping chunks (chunk size 320, overlap
150) - 07 ambiguous talk that must produce nothing. Each file says it is a reference fixture,
not a real LLM result. Meeting date for normalization: 2026-03-04.

## Verification status (honest)
Executed: Python compilation; plain-Python checks of the pure helpers and of the fixtures
against their transcripts (all quotes/names/timestamps/deadlines grounded). **Not executed:**
anything that needs LangChain/Pydantic in this build environment (the chains, the extraction
service, consolidation on real Pydantic records, the assembly) and any real LLM call.
A small test file (`tests/test_extraction_day5.py`) was written but has not been run.

## Known limitations (Day 5)
- Quality depends on the LLM; the checks catch invented names/quotes but not wrong reasoning.
- Three requests per chunk increase cost and time.
- Duplicate detection is word-overlap based: paraphrases with different words are not merged,
  and merging only looks at chunks at most `max_chunk_distance` apart.
- A proposal and its later confirmation in another chunk stay two records (different status).
- Deadline normalization is deliberately conservative (see above).
- Topics are matched to items by label overlap, not by a separate LLM clustering step.

---

# Day 6: token tracking, cost estimation, budgets, usage logging and optimization

Token tracking, **cost estimation**, **budget limits**, **usage logging** and **optimization for large transcripts** are implemented.

```python
from services.token_tracking import UsageTracker
from services.meeting_assembly import analyze_meeting_file

tracker = UsageTracker(provider="gemini", model="gemini-2.5-flash", meeting_id="meeting.txt")
result = analyze_meeting_file("meeting.txt", usage_tracker=tracker)    # real LLM calls
usage = tracker.summary()
print(usage.input_tokens, usage.output_tokens, usage.total_tokens, usage.usage_complete)
for group in usage.by_stage_group:                  # summarization / decision_extraction / action_extraction / risk_extraction
    print(group.name, group.calls, group.total_tokens)
```
- **Records:** every LLM attempt is a `TokenUsageRecord` (stage, label, attempt, success, input/output/total tokens, model, duration). Retries are separate records and are summed in `retry_*` fields.
- **Aggregation:** `tracker.summary()` -> `UsageSummary` (per meeting, per stage `chunk/reduce/global/decision/action/risk`, per stage group). `aggregate_summaries([...])` combines meetings.
- **Hooks:** `SummarizationService(..., usage_tracker=tracker)`, `ExtractionService(..., usage_tracker=tracker)`, `tracker.attach(service, ...)`, or `run_meeting_intelligence(..., usage_tracker=tracker)`. Without a tracker nothing changes.
- **Limitations:** tokens are taken from the provider's own report; if it reports none, the call is marked `usage_available=false`, its tokens are not counted and `usage_complete` is false (totals are lower bounds). Only real chat-model calls emit the callbacks (a fake runnable records nothing). A locally timed-out request may still be billed by the provider. Not yet unit-tested or run against a real provider.

## Day 6: cost estimation
Costs are **estimates** (never invoices) from the provider's token report and the prices in
`config/pricing.json` (example values - verify and edit; override with `PRICING_FILE`,
`PRICING_PROFILE=free_tier` for the free Gemini tier). Every record has `input_cost`, `output_cost`,
`total_cost`, `currency` and `cost_status`; `UsageSummary` adds totals per stage group, per stage and per
meeting, `retry_cost`, `cost_complete` and notes. Unknown models or calls without token usage are
**not priced** (status `no_pricing` / `no_usage`) and make the total a lower bound.
```python
from services.token_tracking import format_usage_report
print(format_usage_report(tracker.summary()))   # shows the currency and labels everything as estimated
```
Details: `docs/PRICING.md`. Not yet verified against a real provider; budget limits are not implemented yet.

## Day 6: budget limits
Optional per-meeting limits: `BUDGET_MAX_TOTAL_TOKENS`, `BUDGET_MAX_COST` (estimated, in the price table's currency)
and `BUDGET_MAX_INPUT_TOKENS_PER_CALL`. Set them in `.env` and pass `budget=BudgetConfig.from_env()` to `UsageTracker`.
- Checked **before every attempt (retries included)**, before the request is sent (using the real prompt size,
  estimated as characters/4) and before waiting to retry.
- A used-up budget or a request that would exceed it raises `budget_exceeded` (never retried; the services stop sending
  requests, remaining chunks are reported "not attempted", statuses become partial/failed). A single oversized request
  raises `call_limit` and only that request fails.
- A cost budget needs a configured price for the model, otherwise requests are refused with an explanation (fail closed).
- Limits: a meeting can end slightly over a limit (output size is unknown beforehand); pre-call checks are estimates;
  no daily/account-wide limits. Details: `docs/BUDGETS.md`. Not yet verified with a real provider.

## Day 6: usage logging
Structured logs of every LLM attempt (stage, attempt, model, input/output/total tokens, **estimated** cost and currency,
success/failure), budget refusals and one meeting-level summary (totals, per-stage figures, budget status).
```bash
# in .env (all optional)
USAGE_LOG_FILE=logs/usage.jsonl     # JSON Lines file
USAGE_LOG_MEETING_ID=hashed         # hashed | full | omit
```
```python
tracker = UsageTracker(provider="gemini", model="gemini-2.5-flash", meeting_id="meeting.txt")   # reads USAGE_LOG_*
result = analyze_meeting_file("meeting.txt", usage_tracker=tracker)   # logs each call + the meeting summary
```
Privacy: events use a whitelist of fields, so prompts, answers, transcript text, error messages, API keys and local paths
are never logged; the meeting id is hashed by default and labels contain chunk ids only. Logging errors never interrupt a run.
Limits: append-only file (no rotation), costs are estimates, hashed ids are pseudonymous. Details: `docs/USAGE_LOGGING.md`.

## Day 6: optimization for large transcripts
Default 1,500-character chunks cost 4 requests each (1 summary + 3 extractions) and the fixed prompt text is larger than the
chunk itself, so the options below cut requests and prompt size. Details, measurements and trade-offs: `docs/OPTIMIZATION.md`.
| Option | Setting | Default |
|---|---|---|
| Combined extraction (1 request instead of 3 per chunk) | `ExtractionConfig(combined_extraction=True)` / `EXTRACT_COMBINED` | off |
| Compact JSON-format instructions | `SummarizationConfig(compact_prompts=True)` / `SUMMARY_COMPACT_PROMPTS` | off |
| Larger chunks | `recommended_chunking(total_chars)` (e.g. 6000/400) | off |
| Skip tiny chunks / cue pre-filter | `min_chunk_words` / `prefilter_cues` (`EXTRACT_MIN_CHUNK_WORDS`, `EXTRACT_PREFILTER_CUES`) | off |
| Run cache (identical requests answered without an LLM call) | shared automatically; `run_cache=RunCache()` to reuse across runs | on |
```python
from services.optimization import strategy_table
for e in strategy_table(total_chars=300_000):        # about a 50,000-word meeting; ROUGH planning estimates
    print(e.name, e.calls, "requests", e.total_tokens, "tokens")
```
Grounding and chunk references are unchanged; skipped requests are reported as `skipped` outcomes; cache hits use no
tokens and never bypass budgets (real requests still pass the budget checks). Quality effects of combined extraction,
larger chunks and compact prompts were **not evaluated** with a real model; the pre-filter is English-only and lossy.

## Day 6 verification status (honest)
Executed in plain Python (not pytest): pricing, budget, usage-logging and optimization helper modules, prompt/contract
checks, fixture grounding. Written but not run: `tests/test_day6_pure_modules.py` and everything that needs LangChain or
Pydantic in this build environment (tracker, callback, services). No real provider was contacted, so token reports,
prices and budget enforcement through the real LangChain callbacks are unverified.
