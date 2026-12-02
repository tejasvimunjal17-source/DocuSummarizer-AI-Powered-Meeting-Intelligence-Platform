"""Assembly of the complete meeting analysis (Day 5): Day 4 summary + Day 5 extraction.

* build_meeting_extraction  -> the Day 1 MeetingExtraction (unchanged schema):
    summary    <- global executive summary (GlobalExecutiveSummary.to_executive_summary)
    decisions  <- ONLY decisions with status "confirmed" (proposals/unresolved are never
                  presented as decisions; they stay available in the ExtractionResult)
    action_items, risks <- all extracted records (unknown stays unknown)
    topics     <- build_topic_clusters
* assemble_meeting_intelligence -> MeetingIntelligenceResult with metadata and notes.
* run_meeting_intelligence      -> runs Day 4 summarization, then Day 5 extraction (using the
                                   summaries as context), then assembles everything.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from pathlib import Path

from chunking import ChunkingConfig, ChunkingResult, chunk_file, chunk_text
from schemas.extraction_models import MeetingExtraction, TopicCluster
from schemas.extraction_records import (
    ExtractionConfig,
    ExtractionResult,
    ExtractionStatus,
    MeetingIntelligenceResult,
)
from schemas.summary_models import GlobalExecutiveSummary, GlobalSummaryStatus, MeetingSummaryResult, SummarizationConfig
from services.extraction_service import ExtractionService
from services.extraction_utils import normalize_for_match, unique_casefold
from services.optimization import RunCache
from services.summarization_service import SummarizationService

_USABLE_SUMMARY = (GlobalSummaryStatus.COMPLETE, GlobalSummaryStatus.PARTIAL)


# ------------------------------------------------------------------ topics
def _topic_tokens(text: str) -> set:
    return {t for t in normalize_for_match(text).split() if len(t) > 2}


def _topics_match(label: str, topic: str) -> bool:
    """Same topic if one label's words are (almost) contained in the other's."""
    a, b = _topic_tokens(label), _topic_tokens(topic)
    if not a or not b:
        return normalize_for_match(label) == normalize_for_match(topic) != ""
    return len(a & b) / min(len(a), len(b)) >= 0.6


def build_topic_clusters(
    summary: Optional[GlobalExecutiveSummary], extraction: ExtractionResult
) -> List[TopicCluster]:
    """Group extracted items under the meeting's major topics (and their own topic labels).

    Deterministic (no LLM call). Each cluster's related_points are prefixed with the
    record id, e.g. "D-001: Use Option B for hosting".
    """
    items: List[tuple] = []  # (topic label or None, text)
    for d in extraction.decisions:
        items.append((d.topic, f"{d.decision_id}: {d.decision}"))
    for a in extraction.action_items:
        items.append((a.related_topic, f"{a.action_id}: {a.task}"))
    for r in extraction.risks:
        items.append((None, f"{r.risk_id}: {r.risk_title}"))

    names: List[str] = []
    if summary is not None and summary.status in _USABLE_SUMMARY:
        names.extend(summary.major_topics)
    names.extend(label for label, _ in items if label)
    names = unique_casefold([n for n in names if n and n.strip()])

    clusters: List[TopicCluster] = []
    for name in names:
        related = [text for label, text in items if label and _topics_match(label, name)]
        clusters.append(TopicCluster(name=name, description=None, related_points=related))
    return clusters


# ------------------------------------------------------------ MeetingExtraction
def build_meeting_extraction(
    summary_result: Optional[MeetingSummaryResult], extraction: ExtractionResult
) -> Optional[MeetingExtraction]:
    """Day 1 MeetingExtraction, or None when there is no usable executive summary."""
    if summary_result is None or summary_result.global_summary.status not in _USABLE_SUMMARY:
        return None
    return MeetingExtraction(
        summary=summary_result.global_summary.to_executive_summary(),
        decisions=[d.to_key_decision() for d in extraction.confirmed_decisions()],
        action_items=[a.to_action_item() for a in extraction.action_items],
        risks=[r.to_risk_flag() for r in extraction.risks],
        topics=build_topic_clusters(summary_result.global_summary, extraction),
    )


def _combine_status(summary: Optional[MeetingSummaryResult], extraction: ExtractionResult) -> ExtractionStatus:
    s = summary.status.value if summary is not None else None
    e = extraction.status.value
    if s in (None, "complete") and e == "complete":
        return ExtractionStatus.COMPLETE
    if s in ("failed", None) and e == "failed":
        return ExtractionStatus.FAILED
    if s == "empty" and e == "empty":
        return ExtractionStatus.EMPTY
    return ExtractionStatus.PARTIAL


def build_metadata(
    chunking: ChunkingResult,
    summary_result: Optional[MeetingSummaryResult],
    extraction: ExtractionResult,
    meeting_date: Any = None,
) -> Dict[str, Any]:
    g = summary_result.global_summary if summary_result else None
    status_counts = {}
    for d in extraction.decisions:
        status_counts[d.status.value] = status_counts.get(d.status.value, 0) + 1
    return {
        "source_filename": chunking.source_filename,
        "meeting_title": g.meeting_title if g and g.meeting_title else None,
        "meeting_date": meeting_date.isoformat() if meeting_date else None,
        "speakers": list(g.speakers) if g else [],
        "start_timestamp": g.start_timestamp if g else None,
        "end_timestamp": g.end_timestamp if g else None,
        "total_chunks": chunking.total_chunks,
        "source_word_count": chunking.source_word_count,
        "summary_status": summary_result.status.value if summary_result else "not_run",
        "extraction_status": extraction.status.value,
        "decisions_by_status": status_counts,
        "action_items_total": len(extraction.action_items),
        "action_items_unassigned": len(extraction.unassigned_actions()),
        "action_items_with_deadline": sum(1 for a in extraction.action_items if a.deadline),
        "risks_total": len(extraction.risks),
        "blockers": len(extraction.blockers()),
        "duplicates_merged": extraction.duplicates_merged,
        # record id -> chunk ids it came from (MeetingExtraction itself has no source fields)
        "source_references": {
            **{d.decision_id: list(d.source_chunk_ids) for d in extraction.decisions},
            **{a.action_id: list(a.source_chunk_ids) for a in extraction.action_items},
            **{r.risk_id: list(r.source_chunk_ids) for r in extraction.risks},
        },
        "chunk_ids": [c.chunk_id for c in chunking.chunks],
    }


def assemble_meeting_intelligence(
    chunking: ChunkingResult,
    summary_result: Optional[MeetingSummaryResult],
    extraction: ExtractionResult,
    meeting_date: Any = None,
) -> MeetingIntelligenceResult:
    """Combine everything into one result object (no LLM calls)."""
    notes: List[str] = []
    meeting_extraction = build_meeting_extraction(summary_result, extraction)
    if meeting_extraction is None:
        notes.append("No MeetingExtraction was built because there is no usable executive summary.")
    elif len(meeting_extraction.decisions) < len(extraction.decisions):
        notes.append(
            f"{len(extraction.decisions) - len(meeting_extraction.decisions)} proposed/unresolved/rejected "
            "decision(s) are not in MeetingExtraction.decisions (only confirmed decisions are)."
        )
    if summary_result is not None and summary_result.status.value == "partial":
        notes.append("The executive summary is PARTIAL: some chunks could not be summarized.")
    if extraction.status != ExtractionStatus.COMPLETE:
        notes.append(f"Extraction status is {extraction.status.value}: some results may be missing.")
    return MeetingIntelligenceResult(
        source_filename=chunking.source_filename,
        status=_combine_status(summary_result, extraction),
        summary=summary_result if summary_result is not None else _empty_summary(chunking),
        extraction=extraction,
        meeting_extraction=meeting_extraction,
        metadata=build_metadata(chunking, summary_result, extraction, meeting_date),
        notes=notes,
    )


def _empty_summary(chunking: ChunkingResult) -> MeetingSummaryResult:
    return MeetingSummaryResult(
        source_filename=chunking.source_filename,
        status=GlobalSummaryStatus.EMPTY,
        global_summary=GlobalExecutiveSummary(status=GlobalSummaryStatus.EMPTY, source_filename=chunking.source_filename),
        warnings=["Summarization was not run."],
    )


# ----------------------------------------------------------------- pipeline
def run_meeting_intelligence(
    chunking: ChunkingResult,
    llm: Any = None,
    summarization_config: Optional[SummarizationConfig] = None,
    extraction_config: Optional[ExtractionConfig] = None,
    settings: Any = None,
    usage_tracker: Any = None,
    summary_progress: Optional[Callable[[int, int], None]] = None,
    extraction_progress: Optional[Callable[[int, int], None]] = None,
    run_cache: Optional[RunCache] = None,
) -> MeetingIntelligenceResult:
    """Day 3 chunks -> Day 4 summaries -> Day 5 extraction -> assembled result (real LLM calls).

    Day 6: one RunCache is shared by the summarization and extraction services, so identical requests
    in this run are answered without an LLM call. Pass your own RunCache to reuse results across runs of
    the same session (for example re-running after a partial failure only repeats the failed requests)."""
    run_cache = run_cache if run_cache is not None else RunCache()
    summarization_config = summarization_config or (extraction_config.llm if extraction_config else SummarizationConfig())
    extraction_config = extraction_config or ExtractionConfig(llm=summarization_config)

    summarizer = SummarizationService(llm, summarization_config, settings, usage_tracker=usage_tracker, run_cache=run_cache)
    summary_result = summarizer.summarize_chunking_result(chunking, summary_progress)

    extractor = ExtractionService(llm, extraction_config, settings, usage_tracker=usage_tracker, run_cache=run_cache)
    extraction = extractor.extract_chunking_result(chunking, summary_result, extraction_progress)
    result = assemble_meeting_intelligence(chunking, summary_result, extraction, extraction_config.meeting_date)
    if usage_tracker is not None:
        usage_tracker.log_summary()  # Day 6: one meeting-level usage log entry (never raises)
    return result


def analyze_meeting_text(
    text: str,
    llm: Any = None,
    chunking_config: Optional[ChunkingConfig] = None,
    summarization_config: Optional[SummarizationConfig] = None,
    extraction_config: Optional[ExtractionConfig] = None,
    settings: Any = None,
    usage_tracker: Any = None,
    run_cache: Optional[RunCache] = None,
) -> MeetingIntelligenceResult:
    """Transcript text -> normalize -> speaker turns -> chunks -> summaries -> extraction."""
    return run_meeting_intelligence(
        chunk_text(text, chunking_config), llm, summarization_config, extraction_config, settings, usage_tracker,
        run_cache=run_cache,
    )


def analyze_meeting_file(
    path: "str | Path",
    llm: Any = None,
    chunking_config: Optional[ChunkingConfig] = None,
    summarization_config: Optional[SummarizationConfig] = None,
    extraction_config: Optional[ExtractionConfig] = None,
    settings: Any = None,
    usage_tracker: Any = None,
    run_cache: Optional[RunCache] = None,
) -> MeetingIntelligenceResult:
    """TXT/DOCX/PDF file -> ingestion -> chunking -> summaries -> extraction -> MeetingExtraction.

    This is the main top-level function: it only connects the existing services
    (ingest_file via chunk_file, SummarizationService, ExtractionService).
    """
    return run_meeting_intelligence(
        chunk_file(path, chunking_config), llm, summarization_config, extraction_config, settings, usage_tracker,
        run_cache=run_cache,
    )
