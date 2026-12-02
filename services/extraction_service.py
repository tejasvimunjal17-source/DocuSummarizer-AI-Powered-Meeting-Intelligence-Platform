"""Extraction service (Day 5): decisions, action items and risks from chunks.

For every Day 3 TextChunk and every requested kind the service sends one request built
from the ORIGINAL chunk text (plus the Day 4 chunk summary and meeting context as
orientation only). Retries, backoff, timeouts, secret redaction and malformed-output
correction are the Day 4 mechanisms: _ExtractionRunner subclasses SummarizationService
and only adds the three extraction chains.

Every item returned by the LLM is CHECKED against the chunk text before it is kept:
* speakers / owners / assigners / confirmers must be speakers of the chunk or appear in its
  text (otherwise they are removed and a warning is added - owners are never invented);
* timestamps must appear in the chunk text;
* deadline words must appear in the chunk text; a calendar date is derived only when
  `meeting_date` makes it unambiguous (see extraction_utils.normalize_deadline);
* evidence quotes must be found in the chunk text (else evidence_verified=False, or the
  record is dropped when require_verified_evidence is set);
* priority "high" needs a stated reason; action status is derived from the owners.

Day 6 optimizations (all optional, see docs/OPTIMIZATION.md): combined_extraction (one request per chunk
instead of three), prefilter_cues / min_chunk_words (skip requests that cannot find anything), compact
JSON-format instructions, and a shared RunCache (identical requests are answered without an LLM call).

After all chunks are processed, services/extraction_consolidation.py merges duplicates found
in neighbouring (overlapping) chunks and assigns stable ids.

Failures never crash a run: a failed chunk/kind becomes a ChunkExtractionOutcome with an
error message, and the overall status is PARTIAL (never COMPLETE).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from chains.extraction_chains import EXTRACTION_BUILDERS, PARSER_FACTORIES
from chunking import ChunkingConfig, ChunkingResult, TextChunk, chunk_file, chunk_text
from schemas.extraction_records import (
    ActionExtractionOutput,
    ActionRecord,
    ActionRecordStatus,
    ChunkExtractionOutcome,
    DecisionExtractionOutput,
    DecisionRecord,
    ExtractionConfig,
    ExtractionKind,
    ExtractionResult,
    ExtractionStatus,
    OutcomeStatus,
    Priority,
    RiskExtractionOutput,
    RiskRecord,
)
from schemas.summary_models import ChunkSummary, GlobalExecutiveSummary, MeetingSummaryResult, SummaryStatus
from services.extraction_utils import (
    normalize_deadline,
    normalize_for_match,
    split_names,
    text_contains,
    tokens_grounded,
    unique_casefold,
)
from services.extraction_consolidation import consolidate_records, derive_action_status
from services.llm_service import build_llm
from services.optimization import has_cues
from services.summarization_service import SummarizationService
from services.summarization_utils import LLMCallError, LLMErrorKind, format_time_range

_STAGE = {ExtractionKind.DECISION: "decision", ExtractionKind.ACTION: "action", ExtractionKind.RISK: "risk"}
_ITEMS_ATTR = {ExtractionKind.DECISION: "decisions", ExtractionKind.ACTION: "action_items", ExtractionKind.RISK: "risks"}


class _ExtractionRunner(SummarizationService):
    """Day 4 service reused for its LLM-call machinery; adds the extraction stages."""

    def _chain(self, stage: str) -> Any:
        if stage in EXTRACTION_BUILDERS:
            if stage not in self._chains:
                if self._llm is None:
                    self._llm = build_llm(self._settings)  # may raise ConfigurationError
                self._chains[stage] = EXTRACTION_BUILDERS[stage](self._llm)
            return self._chains[stage]
        return super()._chain(stage)


# ------------------------------------------------------------------ grounding
class _Source:
    """The chunk text prepared once for checking LLM output."""

    def __init__(self, chunk: TextChunk) -> None:
        self.chunk = chunk
        self.text = chunk.text
        self.norm = normalize_for_match(chunk.text)


def _ground_person(name: Optional[str], src: _Source, warnings: List[str], what: str) -> Optional[str]:
    if not name:
        return None
    for speaker in src.chunk.speakers:
        if speaker.casefold() == name.casefold():
            return speaker
    if text_contains(src.norm, name):
        return name
    warnings.append(f"{src.chunk.chunk_id}: {what} '{name}' is not in the source text and was removed.")
    return None


def _ground_people(names: Sequence[str], src: _Source, warnings: List[str], what: str) -> List[str]:
    result: List[str] = []
    for name in names:
        silent: List[str] = []
        whole = _ground_person(name, src, silent, what)
        if whole:
            result.append(whole)
            continue
        parts = split_names(name)
        if len(parts) > 1:  # e.g. "Ines and Jonas"
            result.extend(p for p in (_ground_person(part, src, warnings, what) for part in parts) if p)
        else:
            warnings.extend(silent)
    return unique_casefold(result)


def _ground_timestamp(value: Optional[str], src: _Source, warnings: List[str]) -> Optional[str]:
    if not value:
        return None
    if value in src.text:
        return value
    warnings.append(f"{src.chunk.chunk_id}: timestamp '{value}' is not in the source text and was removed.")
    return None


def _ground_evidence(quotes: Sequence[str], src: _Source) -> Tuple[List[str], bool]:
    verified = [q for q in quotes if text_contains(src.norm, q)]
    return (verified, True) if verified else (list(quotes), False)


class ExtractionService:
    """Extracts decisions, action items and risks from Day 3 chunks."""

    def __init__(
        self,
        llm: Any = None,
        config: Optional[ExtractionConfig] = None,
        settings: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        usage_tracker: Any = None,
        run_cache: Any = None,
    ) -> None:
        self.config = config or ExtractionConfig()
        self._runner = _ExtractionRunner(
            llm, self.config.llm, settings, sleep, usage_tracker=usage_tracker, run_cache=run_cache
        )
        compact = self.config.llm.compact_prompts  # Day 6: shorter JSON-format instructions
        self._parsers = {kind: PARSER_FACTORIES[stage](compact) for kind, stage in _STAGE.items()}
        self._combined_parser = PARSER_FACTORIES["combined"](compact)
        self._fatal: Optional[str] = None
        self.prefilter_skips = 0

    @property
    def run_cache(self) -> Any:
        """Day 6: the RunCache shared with the summarization service (or None)."""
        return self._runner.run_cache

    @run_cache.setter
    def run_cache(self, cache: Any) -> None:
        self._runner.run_cache = cache

    @property
    def usage_tracker(self) -> Any:
        """Day 6: the UsageTracker used for all extraction requests (or None)."""
        return self._runner.usage_tracker

    @usage_tracker.setter
    def usage_tracker(self, tracker: Any) -> None:
        self._runner.usage_tracker = tracker

    # ------------------------------------------------------------- one chunk
    def extract_chunk(
        self,
        chunk: Any,
        kind: ExtractionKind,
        total_chunks: Optional[int] = None,
        chunk_summary: Optional[ChunkSummary] = None,
        meeting_context: str = "",
        position: int = 0,
    ) -> Tuple[List[Any], ChunkExtractionOutcome, List[str]]:
        """Extract one kind from one chunk. Returns (records, outcome, warnings); never raises
        for a bad chunk or a failed LLM call (a missing API key still raises ConfigurationError)."""
        if not isinstance(chunk, TextChunk) or not str(chunk.chunk_id).strip():
            outcome = ChunkExtractionOutcome(
                chunk_id=f"invalid-{position}", chunk_index=position, kind=kind,
                status=OutcomeStatus.FAILED, error_message="Invalid chunk: expected a TextChunk with an id.",
            )
            return [], outcome, []

        inputs = self._inputs(chunk, total_chunks, chunk_summary, meeting_context)
        if inputs is None:
            return [], self._outcome(chunk, kind, OutcomeStatus.SKIPPED, error="Chunk is empty; nothing to extract."), []
        if self._fatal:
            return [], self._outcome(chunk, kind, OutcomeStatus.FAILED, error=f"Not attempted because of an earlier error: {self._fatal}"), []
        reason = self._prefilter_reason(kind, inputs["transcript_text"])
        if reason:
            self.prefilter_skips += 1
            return [], self._outcome(chunk, kind, OutcomeStatus.SKIPPED, error=reason), []

        parser = self._parsers[kind]
        inputs["format_instructions"] = parser.get_format_instructions()
        try:
            parsed, attempts = self._runner._run_stage(
                _STAGE[kind], inputs, parser, f"Extracting {_STAGE[kind]}s from {chunk.chunk_id}"
            )
        except LLMCallError as exc:
            if exc.kind == LLMErrorKind.AUTH:
                self._fatal = "Authentication failed. Check the API key in your .env file (the key is never shown)."
            elif exc.kind == LLMErrorKind.BUDGET_EXCEEDED:
                self._fatal = "The configured token/cost budget was reached."
            return [], self._outcome(chunk, kind, OutcomeStatus.FAILED, error=str(exc), attempts=exc.attempts), []

        warnings: List[str] = []
        src = _Source(chunk)
        records: List[Any] = []
        for item in getattr(parsed, _ITEMS_ATTR[kind]):
            record = self._ground(kind, item, src, warnings)
            if record is None:
                continue
            if self.config.require_verified_evidence and not record.evidence_verified:
                warnings.append(f"{chunk.chunk_id}: dropped a {_STAGE[kind]} whose evidence quotes were not found in the source.")
                continue
            records.append(record)
        return records, self._outcome(chunk, kind, OutcomeStatus.SUCCESS, count=len(records), attempts=attempts), warnings

    # ------------------------------------------------------------ many chunks
    def extract_chunks(
        self,
        chunks: Sequence[Any],
        summaries: Optional[Sequence[ChunkSummary]] = None,
        meeting_context: str = "",
        source_filename: Optional[str] = None,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> ExtractionResult:
        """Extract all requested kinds from all chunks (chronological order)."""
        started = time.perf_counter()
        calls0, retries0 = self._runner.llm_call_count, self._runner.retry_count
        hits0, skips0 = self._runner.cache_hits, self.prefilter_skips
        self._fatal = None
        by_chunk = {s.chunk_id: s for s in (summaries or [])}
        items = list(chunks)
        order = sorted(
            range(len(items)),
            key=lambda i: items[i].chunk_index if isinstance(items[i], TextChunk) else i,
        )
        kinds = list(self.config.kinds)
        collected: Dict[ExtractionKind, List[Any]] = {k: [] for k in ExtractionKind}
        outcomes: List[ChunkExtractionOutcome] = []
        warnings: List[str] = []
        total_steps, done = len(order) * len(kinds), 0

        for i in order:
            chunk = items[i]
            summary = by_chunk.get(getattr(chunk, "chunk_id", ""))
            if self.config.combined_extraction:  # Day 6: one request for all kinds of this chunk
                results = self.extract_chunk_combined(chunk, kinds, len(items), summary, meeting_context, position=i)
            else:
                results = {
                    kind: self.extract_chunk(chunk, kind, len(items), summary, meeting_context, position=i)
                    for kind in kinds
                }
            for kind in kinds:
                records, outcome, new_warnings = results[kind]
                collected[kind].extend(records)
                outcomes.append(outcome)
                warnings.extend(new_warnings)
                if outcome.status == OutcomeStatus.FAILED:
                    warnings.append(f"{outcome.chunk_id} ({outcome.kind.value}) failed: {outcome.error_message}")
                done += 1
                if progress is not None:
                    progress(done, total_steps)

        decisions, actions, risks, merged = consolidate_records(
            collected[ExtractionKind.DECISION], collected[ExtractionKind.ACTION],
            collected[ExtractionKind.RISK], self.config,
        )

        attempted = [o for o in outcomes if o.status != OutcomeStatus.SKIPPED]
        failed = [o for o in attempted if o.status == OutcomeStatus.FAILED]
        if not attempted:
            status = ExtractionStatus.EMPTY
        elif not failed:
            status = ExtractionStatus.COMPLETE
        elif len(failed) == len(attempted):
            status = ExtractionStatus.FAILED
        else:
            status = ExtractionStatus.PARTIAL
        return ExtractionResult(
            source_filename=source_filename, status=status, total_chunks=len(items),
            decisions=decisions, action_items=actions, risks=risks, chunk_outcomes=outcomes,
            duplicates_merged=merged, skipped_by_prefilter=self.prefilter_skips - skips0,
            cache_hits=self._runner.cache_hits - hits0, llm_call_count=self._runner.llm_call_count - calls0,
            retry_count=self._runner.retry_count - retries0,
            processing_seconds=time.perf_counter() - started, warnings=warnings,
        )

    def extract_chunking_result(
        self,
        result: ChunkingResult,
        summary_result: Optional[MeetingSummaryResult] = None,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> ExtractionResult:
        """Extract from the Day 3 output, using the Day 4 summaries as extra context."""
        summaries = summary_result.chunk_summaries if summary_result else None
        context = meeting_context_from_summary(summary_result.global_summary) if summary_result else ""
        return self.extract_chunks(result.chunks, summaries, context, result.source_filename, progress)

    # ------------------------------------------------- combined extraction (Day 6)
    def extract_chunk_combined(
        self,
        chunk: Any,
        kinds: Sequence[ExtractionKind],
        total_chunks: Optional[int] = None,
        chunk_summary: Optional[ChunkSummary] = None,
        meeting_context: str = "",
        position: int = 0,
    ) -> Dict[ExtractionKind, Tuple[List[Any], ChunkExtractionOutcome, List[str]]]:
        """ONE request returns decisions, action items and risks for a chunk (fewer requests).

        Same grounding, pre-filter and error handling as extract_chunk; every kind still gets its own
        outcome. Kinds the pre-filter skips are not requested."""
        kinds = list(kinds)
        if not isinstance(chunk, TextChunk) or not str(chunk.chunk_id).strip():
            return {k: self.extract_chunk(chunk, k, total_chunks, chunk_summary, meeting_context, position) for k in kinds}
        inputs = self._inputs(chunk, total_chunks, chunk_summary, meeting_context)
        if inputs is None:
            return {k: ([], self._outcome(chunk, k, OutcomeStatus.SKIPPED, error="Chunk is empty; nothing to extract."), []) for k in kinds}

        results: Dict[ExtractionKind, Tuple[List[Any], ChunkExtractionOutcome, List[str]]] = {}
        active: List[ExtractionKind] = []
        for kind in kinds:
            reason = self._prefilter_reason(kind, inputs["transcript_text"])
            if reason:
                self.prefilter_skips += 1
                results[kind] = ([], self._outcome(chunk, kind, OutcomeStatus.SKIPPED, error=reason), [])
            else:
                active.append(kind)
        if not active:
            return results
        if self._fatal:
            for kind in active:
                results[kind] = ([], self._outcome(chunk, kind, OutcomeStatus.FAILED, error=f"Not attempted because of an earlier error: {self._fatal}"), [])
            return results

        inputs["requested_kinds"] = ", ".join({"decision": "decisions", "action": "action_items", "risk": "risks"}[_STAGE[k]] for k in active)
        inputs["format_instructions"] = self._combined_parser.get_format_instructions()
        try:
            parsed, attempts = self._runner._run_stage(
                "combined", inputs, self._combined_parser, f"Extracting {', '.join(_STAGE[k] + 's' for k in active)} from {chunk.chunk_id}"
            )
        except LLMCallError as exc:
            if exc.kind == LLMErrorKind.AUTH:
                self._fatal = "Authentication failed. Check the API key in your .env file (the key is never shown)."
            elif exc.kind == LLMErrorKind.BUDGET_EXCEEDED:
                self._fatal = "The configured token/cost budget was reached."
            for kind in active:
                results[kind] = ([], self._outcome(chunk, kind, OutcomeStatus.FAILED, error=str(exc), attempts=exc.attempts), [])
            return results

        src = _Source(chunk)
        for kind in active:
            warnings: List[str] = []
            records: List[Any] = []
            for item in getattr(parsed, _ITEMS_ATTR[kind]):
                record = self._ground(kind, item, src, warnings)
                if record is None:
                    continue
                if self.config.require_verified_evidence and not record.evidence_verified:
                    warnings.append(f"{chunk.chunk_id}: dropped a {_STAGE[kind]} whose evidence quotes were not found in the source.")
                    continue
                records.append(record)
            results[kind] = (records, self._outcome(chunk, kind, OutcomeStatus.SUCCESS, count=len(records), attempts=attempts), warnings)
        return results

    def _prefilter_reason(self, kind: ExtractionKind, transcript: str) -> Optional[str]:
        """Why this kind is skipped for a chunk (None = do extract). Both filters are OFF by default."""
        words = len(transcript.split())
        if self.config.min_chunk_words and words < self.config.min_chunk_words:
            return f"Skipped: the chunk has only {words} word(s) (min_chunk_words={self.config.min_chunk_words})."
        if self.config.prefilter_cues and not has_cues(_STAGE[kind], transcript):
            return f"Skipped by pre-filter: no {_STAGE[kind]} cue words found in the chunk."
        return None

    # ---------------------------------------------------------------- internals
    def _inputs(
        self,
        chunk: TextChunk,
        total_chunks: Optional[int],
        summary: Optional[ChunkSummary],
        meeting_context: str,
    ) -> Optional[Dict[str, Any]]:
        if chunk.segments:
            new = [s for s in chunk.segments if not s.is_overlap]
            overlap = [s for s in chunk.segments if s.is_overlap]
            transcript = "\n".join(s.rendered_text() for s in new)
            context = "\n".join(s.rendered_text() for s in overlap) if self.config.llm.include_overlap_context else ""
        else:
            transcript, context = chunk.text, ""
        if not transcript.strip():
            return None
        return {
            "output_language": self.config.llm.output_language,
            "position": chunk.chunk_index + 1,
            "total_parts": total_chunks if total_chunks else "unknown",
            "source_filename": chunk.source_filename or "unknown",
            "speakers": ", ".join(chunk.speakers) or "not labeled (speaker names are not available)",
            "time_range": format_time_range(chunk.start_timestamp, chunk.end_timestamp),
            "meeting_context": meeting_context or "(not available)",
            "continuation_note": (
                "Note: this part begins in the middle of a long statement that started in an earlier part."
                if chunk.is_continuation else ""
            ),
            "chunk_summary": self._summary_text(summary),
            "context_text": context.strip() or "(none)",
            "transcript_text": transcript,
        }

    def _summary_text(self, summary: Optional[ChunkSummary]) -> str:
        limit = self.config.max_summary_chars
        if not self.config.use_chunk_summaries or summary is None or summary.status != SummaryStatus.SUCCESS or limit <= 0:
            return "(not available)"
        text = summary.summary
        if summary.key_points:
            text += " Key points: " + "; ".join(summary.key_points)
        return text if len(text) <= limit else text[:limit].rstrip() + "\u2026"

    @staticmethod
    def _outcome(chunk: TextChunk, kind: ExtractionKind, status: OutcomeStatus, count: int = 0,
                 error: Optional[str] = None, attempts: int = 0) -> ChunkExtractionOutcome:
        return ChunkExtractionOutcome(
            chunk_id=chunk.chunk_id, chunk_index=chunk.chunk_index, kind=kind, status=status,
            item_count=count, error_message=error, attempts=attempts,
        )

    def _ground(self, kind: ExtractionKind, item: Any, src: _Source, warnings: List[str]) -> Optional[Any]:
        chunk = src.chunk
        base = dict(
            source_chunk_id=chunk.chunk_id, source_chunk_ids=[chunk.chunk_id], chunk_index=chunk.chunk_index,
        )
        data = item.model_dump()
        evidence, verified = _ground_evidence(item.supporting_evidence, src)
        data.update(supporting_evidence=evidence, timestamp=_ground_timestamp(item.timestamp, src, warnings))
        if not verified:
            warnings.append(f"{chunk.chunk_id}: no quote of a {_STAGE[kind]} could be found in the source text.")

        if kind == ExtractionKind.DECISION:
            data.update(
                speaker=_ground_person(item.speaker, src, warnings, "speaker"),
                participants=_ground_people(item.participants, src, warnings, "participant"),
                confirmed_by=_ground_people(item.confirmed_by, src, warnings, "approver"),
                disagreed_by=_ground_people(item.disagreed_by, src, warnings, "objector"),
            )
            return DecisionRecord(**data, **base, evidence_verified=verified)

        if kind == ExtractionKind.ACTION:
            owners = _ground_people(item.owners, src, warnings, "owner")
            deadline = item.deadline
            if deadline and not tokens_grounded(deadline, src.norm):
                warnings.append(f"{chunk.chunk_id}: deadline '{deadline}' is not in the source text and was removed.")
                deadline = None
            priority, reason = item.priority, item.priority_reason
            if priority == Priority.HIGH and not reason:
                warnings.append(f"{chunk.chunk_id}: 'high' priority without a stated reason was set to unknown.")
                priority = Priority.UNKNOWN
            data.update(
                owners=owners,
                assigned_by=_ground_person(item.assigned_by, src, warnings, "assigner"),
                deadline=deadline,
                priority=priority,
                status=derive_action_status(owners, item.status),
            )
            return ActionRecord(
                **data, **base, evidence_verified=verified,
                deadline_normalized=normalize_deadline(deadline, self.config.meeting_date) if deadline else None,
            )

        data.update(speaker=_ground_person(item.speaker, src, warnings, "speaker"))
        return RiskRecord(**data, **base, evidence_verified=verified)


def meeting_context_from_summary(summary: Optional[GlobalExecutiveSummary]) -> str:
    """One short line for the prompts: the global title and overview (if a summary exists)."""
    if summary is None or not summary.executive_summary:
        return ""
    parts = [p for p in (summary.meeting_title, summary.meeting_overview) if p]
    return " - ".join(parts)


# ------------------------------------------------------ convenience functions
def extract_from_chunking_result(
    result: ChunkingResult,
    summary_result: Optional[MeetingSummaryResult] = None,
    llm: Any = None,
    config: Optional[ExtractionConfig] = None,
    settings: Any = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> ExtractionResult:
    """Run extraction on the output of chunk_file / chunk_text (optionally with Day 4 summaries)."""
    return ExtractionService(llm, config, settings).extract_chunking_result(result, summary_result, progress)


def extract_from_text(
    text: str,
    llm: Any = None,
    chunking_config: Optional[ChunkingConfig] = None,
    config: Optional[ExtractionConfig] = None,
    settings: Any = None,
) -> ExtractionResult:
    """Normalize, chunk and extract from a transcript string (no Day 4 summaries)."""
    return extract_from_chunking_result(chunk_text(text, chunking_config), None, llm, config, settings)


def extract_from_file(
    path: Union[str, Path],
    llm: Any = None,
    chunking_config: Optional[ChunkingConfig] = None,
    config: Optional[ExtractionConfig] = None,
    settings: Any = None,
) -> ExtractionResult:
    """Ingest a TXT/DOCX/PDF file, chunk it and extract (Day 2 -> 3 -> 5)."""
    return extract_from_chunking_result(chunk_file(path, chunking_config), None, llm, config, settings)
