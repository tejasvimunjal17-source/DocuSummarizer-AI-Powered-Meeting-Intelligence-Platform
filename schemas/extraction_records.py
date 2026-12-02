"""Pydantic models for Day 5: decisions, action items and risks.

Layers (same idea as Day 4):
* *LLMItem / *ExtractionOutput  - exactly what the LLM must return for one chunk.
  Validation is strict where it matters (a decision needs a status and at least one
  evidence quote) and tolerant of harmless slips ("N/A" for null, "in progress" for
  in_progress, one string instead of a list).
* *Record  - the LLM item plus fields the pipeline adds and checks: ids, the source
  chunk(s), whether the evidence quote was found in the source, and (actions) the
  normalized deadline date.
* ExtractionResult / MeetingIntelligenceResult  - containers with status and statistics.

Relationship to Day 1 (schemas/extraction_models.py): the records can be converted with
to_key_decision() / to_action_item() / to_risk_flag(). Only CONFIRMED decisions are
converted, so proposals are never presented as decisions.
"""
from __future__ import annotations

import os
from datetime import date
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.extraction_models import (
    ActionItem,
    ActionStatus,
    KeyDecision,
    MeetingExtraction,
    RiskFlag,
    Severity,
)
from schemas.summary_models import MeetingSummaryResult, SummarizationConfig
from services.extraction_utils import clean_optional, clean_string_list


# ------------------------------------------------------------------ enums
class DecisionStatus(str, Enum):
    CONFIRMED = "confirmed"  # clearly agreed/decided in the transcript
    PROPOSED = "proposed"  # suggested, not yet approved
    UNRESOLVED = "unresolved"  # discussed but open, deferred or disputed
    REJECTED = "rejected"  # proposal explicitly turned down


class Priority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class ActionRecordStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    UNASSIGNED = "unassigned"  # nobody is responsible yet
    UNKNOWN = "unknown"


class RiskCategory(str, Enum):
    SCHEDULE = "schedule"
    BUDGET = "budget"
    TECHNICAL = "technical"
    RESOURCE = "resource"
    SECURITY = "security"
    COMPLIANCE = "compliance"
    DEPENDENCY = "dependency"
    QUALITY = "quality"
    RESPONSIBILITY = "responsibility"
    OTHER = "other"


class RiskLevel(str, Enum):
    """Used for severity and probability. UNKNOWN when the transcript does not say."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class RiskStatus(str, Enum):
    OPEN = "open"
    MITIGATED = "mitigated"
    RESOLVED = "resolved"
    UNKNOWN = "unknown"


class ExtractionKind(str, Enum):
    DECISION = "decision"
    ACTION = "action"
    RISK = "risk"


class OutcomeStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class ExtractionStatus(str, Enum):
    """Only COMPLETE means every requested extraction succeeded for every chunk."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    EMPTY = "empty"


# ------------------------------------------------- tolerant enum validators
def _enum_normalizer(enum_cls: type, synonyms: Mapping[str, str], default: Optional[str] = None) -> Callable:
    def normalize(value: Any) -> Any:
        if isinstance(value, enum_cls):
            return value
        if value is None:
            return default if default is not None else value
        if isinstance(value, str):
            key = value.strip().casefold().replace("-", "_").replace(" ", "_")
            if not key and default is not None:
                return default
            return synonyms.get(key, key)
        return value

    return normalize


_NULLISH = {"none": "unknown", "null": "unknown", "n/a": "unknown", "na": "unknown", "": "unknown"}
_DECISION_SYN = {"approved": "confirmed", "decided": "confirmed", "agreed": "confirmed",
                 "final": "confirmed", "finalized": "confirmed", "suggested": "proposed",
                 "pending": "proposed", "open": "unresolved", "disputed": "unresolved",
                 "deferred": "unresolved", "undecided": "unresolved", "declined": "rejected"}
_PRIORITY_SYN = {**_NULLISH, "med": "medium", "normal": "medium", "critical": "high",
                 "urgent": "high"}
_ACTION_SYN = {**_NULLISH, "inprogress": "in_progress", "ongoing": "in_progress",
               "started": "in_progress", "not_started": "pending", "open": "pending",
               "todo": "pending", "to_do": "pending", "new": "pending", "assigned": "pending",
               "done": "completed", "complete": "completed", "finished": "completed",
               "closed": "completed"}
_CATEGORY_SYN = {**_NULLISH, "delay": "schedule", "timeline": "schedule", "delivery": "schedule",
                 "cost": "budget", "financial": "budget", "technology": "technical",
                 "technical_failure": "technical", "staffing": "resource", "resources": "resource",
                 "legal": "compliance", "dependencies": "dependency", "external": "dependency",
                 "ownership": "responsibility", "unclear_responsibility": "responsibility",
                 "unknown": "other", "none": "other", "null": "other", "n/a": "other", "": "other"}
_LEVEL_SYN = {**_NULLISH, "critical": "high", "severe": "high", "moderate": "medium",
              "med": "medium", "minor": "low", "likely": "high", "unlikely": "low",
              "possible": "medium"}
_RISK_STATUS_SYN = {**_NULLISH, "active": "open", "ongoing": "open", "blocked": "open",
                    "mitigating": "mitigated", "closed": "resolved", "fixed": "resolved"}


class _Model(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


# ------------------------------------------------------------- decisions
class DecisionLLMItem(_Model):
    """One decision as returned by the LLM."""

    decision: str = Field(min_length=1, description="The decision in one short sentence, in the transcript's words where possible.")
    description: Optional[str] = Field(default=None, description="Optional one or two sentence explanation. null if none.")
    speaker: Optional[str] = Field(default=None, description="Who proposed or announced it, exactly as named in the transcript. null if unclear. Never guess.")
    participants: List[str] = Field(default_factory=list, description="Other speakers involved in the discussion of this decision.")
    confirmed_by: List[str] = Field(default_factory=list, description="Speakers who explicitly approved or agreed. Empty if nobody did. Never invent approvals.")
    disagreed_by: List[str] = Field(default_factory=list, description="Speakers who explicitly objected. Keep disagreements.")
    context: Optional[str] = Field(default=None, description="Relevant background from the discussion. null if none.")
    topic: Optional[str] = Field(default=None, description="Short topic label. null if unclear.")
    timestamp: Optional[str] = Field(default=None, description="Timestamp exactly as shown in the transcript, e.g. 10:05 AM. null if none.")
    supporting_evidence: List[str] = Field(min_length=1, description="1 to 3 short EXACT quotes from the transcript that support this decision.")
    status: DecisionStatus = Field(description="confirmed = clearly agreed or decided; proposed = suggested but not approved; unresolved = open, deferred or disputed; rejected = explicitly turned down.")

    _opt = field_validator("description", "speaker", "context", "topic", "timestamp", mode="before")(clean_optional)
    _lists = field_validator("participants", "confirmed_by", "disagreed_by", "supporting_evidence", mode="before")(clean_string_list)
    _status = field_validator("status", mode="before")(_enum_normalizer(DecisionStatus, _DECISION_SYN))


class DecisionExtractionOutput(_Model):
    """LLM answer for one chunk: a list of decisions (empty list if there are none)."""

    decisions: List[DecisionLLMItem] = Field(default_factory=list)


class DecisionRecord(DecisionLLMItem):
    """A validated decision with pipeline fields."""

    decision_id: str = ""
    source_chunk_id: str = Field(min_length=1, description="First chunk where it was found.")
    source_chunk_ids: List[str] = Field(default_factory=list, description="All chunks that mention it.")
    chunk_index: int = Field(default=0, ge=0)
    evidence_verified: bool = Field(default=True, description="False if no quote could be found in the chunk text.")
    merged_count: int = Field(default=1, ge=1, description="How many duplicate mentions were merged.")

    def to_key_decision(self) -> KeyDecision:
        """Day 1 model. Use only for CONFIRMED decisions."""
        return KeyDecision(decision=self.decision, speaker=self.speaker, context=self.context or self.description)


# ---------------------------------------------------------------- actions
class ActionLLMItem(_Model):
    """One action item as returned by the LLM."""

    task: str = Field(min_length=1, description="What must be done, one short sentence.")
    description: Optional[str] = Field(default=None, description="Optional explanation. null if none.")
    owners: List[str] = Field(default_factory=list, description="People explicitly made responsible, exactly as named. Several if several were assigned. Empty list if nobody was named. Never invent an owner.")
    assigned_by: Optional[str] = Field(default=None, description="Who assigned it, if clear. null otherwise.")
    deadline: Optional[str] = Field(default=None, description="Deadline in the ORIGINAL words of the transcript (for example 'by Friday'). null if none was stated. Never invent a date.")
    priority: Priority = Field(default=Priority.UNKNOWN, description="high, medium, low or unknown. Use high only if the transcript gives a reason.")
    priority_reason: Optional[str] = Field(default=None, description="Why the priority is high/medium/low, from the transcript. null if unknown.")
    status: ActionRecordStatus = Field(default=ActionRecordStatus.UNKNOWN, description="pending, in_progress, completed, unassigned or unknown.")
    related_topic: Optional[str] = Field(default=None, description="Project or topic label. null if unclear.")
    context: Optional[str] = Field(default=None, description="Relevant context. null if none.")
    timestamp: Optional[str] = Field(default=None, description="Timestamp exactly as shown in the transcript. null if none.")
    supporting_evidence: List[str] = Field(min_length=1, description="1 to 3 short EXACT quotes from the transcript.")

    _opt = field_validator("description", "assigned_by", "deadline", "priority_reason", "related_topic", "context", "timestamp", mode="before")(clean_optional)
    _lists = field_validator("owners", "supporting_evidence", mode="before")(clean_string_list)
    _priority = field_validator("priority", mode="before")(_enum_normalizer(Priority, _PRIORITY_SYN, "unknown"))
    _status = field_validator("status", mode="before")(_enum_normalizer(ActionRecordStatus, _ACTION_SYN, "unknown"))


class ActionExtractionOutput(_Model):
    action_items: List[ActionLLMItem] = Field(default_factory=list)


_ACTION_STATUS_TO_DAY1 = {
    ActionRecordStatus.PENDING: ActionStatus.NOT_STARTED,
    ActionRecordStatus.IN_PROGRESS: ActionStatus.IN_PROGRESS,
    ActionRecordStatus.COMPLETED: ActionStatus.COMPLETED,
    ActionRecordStatus.UNASSIGNED: ActionStatus.UNKNOWN,
    ActionRecordStatus.UNKNOWN: ActionStatus.UNKNOWN,
}


class ActionRecord(ActionLLMItem):
    """A validated action item with pipeline fields."""

    action_id: str = ""
    deadline_normalized: Optional[str] = Field(default=None, description="ISO date, only when safely derived from the deadline wording and the meeting date.")
    source_chunk_id: str = Field(min_length=1)
    source_chunk_ids: List[str] = Field(default_factory=list)
    chunk_index: int = Field(default=0, ge=0)
    evidence_verified: bool = True
    merged_count: int = Field(default=1, ge=1)

    @property
    def owner(self) -> Optional[str]:
        """All owners joined with ', ' (None if unassigned)."""
        return ", ".join(self.owners) if self.owners else None

    def to_action_item(self) -> ActionItem:
        """Day 1 model (no invented values: owner/deadline stay None when unknown)."""
        return ActionItem(
            task=self.task,
            owner=self.owner,
            deadline=self.deadline,
            context=self.context or self.description,
            status=_ACTION_STATUS_TO_DAY1[self.status],
        )


# ------------------------------------------------------------------ risks
class RiskLLMItem(_Model):
    """One risk or blocker as returned by the LLM."""

    risk_title: str = Field(min_length=1, description="Short title.")
    description: str = Field(min_length=1, description="What the risk or blocker is, using only what the transcript says.")
    category: RiskCategory = Field(default=RiskCategory.OTHER, description="schedule, budget, technical, resource, security, compliance, dependency, quality, responsibility or other.")
    severity: RiskLevel = Field(default=RiskLevel.UNKNOWN, description="low, medium, high or unknown. Use unknown unless the transcript indicates the seriousness.")
    probability: RiskLevel = Field(default=RiskLevel.UNKNOWN, description="How likely it is: low, medium, high or unknown. Use unknown unless indicated.")
    impact: Optional[str] = Field(default=None, description="Stated consequences. null if none stated.")
    speaker: Optional[str] = Field(default=None, description="Who raised it, exactly as named. null if unclear.")
    timestamp: Optional[str] = Field(default=None, description="Timestamp exactly as shown. null if none.")
    mitigation: Optional[str] = Field(default=None, description="Mitigation or workaround that was SUGGESTED in the transcript. null if none.")
    is_blocker: bool = Field(default=False, description="true only if work is ALREADY blocked; false for a general concern.")
    status: RiskStatus = Field(default=RiskStatus.UNKNOWN, description="open, mitigated, resolved or unknown.")
    supporting_evidence: List[str] = Field(min_length=1, description="1 to 3 short EXACT quotes from the transcript.")

    _opt = field_validator("impact", "speaker", "timestamp", "mitigation", mode="before")(clean_optional)
    _lists = field_validator("supporting_evidence", mode="before")(clean_string_list)
    _category = field_validator("category", mode="before")(_enum_normalizer(RiskCategory, _CATEGORY_SYN, "other"))
    _levels = field_validator("severity", "probability", mode="before")(_enum_normalizer(RiskLevel, _LEVEL_SYN, "unknown"))
    _status = field_validator("status", mode="before")(_enum_normalizer(RiskStatus, _RISK_STATUS_SYN, "unknown"))


class RiskExtractionOutput(_Model):
    risks: List[RiskLLMItem] = Field(default_factory=list)


class CombinedExtractionOutput(_Model):
    """LLM answer for one chunk in combined mode (Day 6): all three lists in one request."""

    decisions: List[DecisionLLMItem] = Field(default_factory=list)
    action_items: List[ActionLLMItem] = Field(default_factory=list)
    risks: List[RiskLLMItem] = Field(default_factory=list)


class RiskRecord(RiskLLMItem):
    """A validated risk with pipeline fields."""

    risk_id: str = ""
    source_chunk_id: str = Field(min_length=1)
    source_chunk_ids: List[str] = Field(default_factory=list)
    chunk_index: int = Field(default=0, ge=0)
    evidence_verified: bool = True
    merged_count: int = Field(default=1, ge=1)

    def to_risk_flag(self) -> RiskFlag:
        """Day 1 model (severity may be 'unknown')."""
        return RiskFlag(
            description=f"{self.risk_title}: {self.description}",
            severity=Severity(self.severity.value),
            context=" | ".join(self.supporting_evidence),
            potential_impact=self.impact,
        )


# ---------------------------------------------------------------- results
class ChunkExtractionOutcome(_Model):
    """What happened for one chunk and one kind of extraction."""

    chunk_id: str
    chunk_index: int = Field(ge=0)
    kind: ExtractionKind
    status: OutcomeStatus
    item_count: int = Field(default=0, ge=0)
    error_message: Optional[str] = None
    attempts: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "ChunkExtractionOutcome":
        if self.status != OutcomeStatus.SUCCESS and not self.error_message:
            raise ValueError("Failed or skipped outcomes need an error_message.")
        return self


class ExtractionResult(_Model):
    """All extracted decisions, action items and risks for one meeting."""

    source_filename: Optional[str] = None
    status: ExtractionStatus
    total_chunks: int = Field(default=0, ge=0)
    decisions: List[DecisionRecord] = Field(default_factory=list)
    action_items: List[ActionRecord] = Field(default_factory=list)
    risks: List[RiskRecord] = Field(default_factory=list)
    chunk_outcomes: List[ChunkExtractionOutcome] = Field(default_factory=list)
    duplicates_merged: int = Field(default=0, ge=0)
    skipped_by_prefilter: int = Field(default=0, ge=0, description="Requests not sent because the pre-filter found nothing to extract.")
    cache_hits: int = Field(default=0, ge=0, description="Requests answered from the in-run cache (no tokens used).")
    llm_call_count: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    processing_seconds: float = Field(default=0.0, ge=0)
    warnings: List[str] = Field(default_factory=list)

    def confirmed_decisions(self) -> List[DecisionRecord]:
        return [d for d in self.decisions if d.status == DecisionStatus.CONFIRMED]

    def open_decisions(self) -> List[DecisionRecord]:
        """Proposed or unresolved decisions (not final)."""
        return [d for d in self.decisions if d.status in (DecisionStatus.PROPOSED, DecisionStatus.UNRESOLVED)]

    def unassigned_actions(self) -> List[ActionRecord]:
        return [a for a in self.action_items if a.status == ActionRecordStatus.UNASSIGNED]

    def blockers(self) -> List[RiskRecord]:
        return [r for r in self.risks if r.is_blocker]


class MeetingIntelligenceResult(_Model):
    """Day 4 summaries + Day 5 extraction, plus the combined Day 1 MeetingExtraction."""

    source_filename: Optional[str] = None
    status: ExtractionStatus = Field(description="complete only if BOTH the summary and the extraction are complete.")
    summary: MeetingSummaryResult
    extraction: ExtractionResult
    meeting_extraction: Optional[MeetingExtraction] = Field(default=None, description="Day 1 structure; only CONFIRMED decisions are included.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Meeting metadata and counts (title, speakers, time range, statuses...).")
    notes: List[str] = Field(default_factory=list)


# ------------------------------------------------------------------ config
class ExtractionConfig(BaseModel):
    """Settings for the extraction service."""

    llm: SummarizationConfig = Field(default_factory=SummarizationConfig, description="Retries, timeouts, output language (shared with Day 4).")
    kinds: List[ExtractionKind] = Field(default_factory=lambda: list(ExtractionKind), min_length=1)
    use_chunk_summaries: bool = Field(default=True, description="Give the Day 4 summary to the extraction prompts as extra context.")
    max_summary_chars: int = Field(default=1200, ge=0, description="Longest chunk summary passed as context (saves tokens; 0 = none).")
    meeting_date: Optional[date] = Field(default=None, description="Needed to turn 'Friday' or 'tomorrow' into a date.")
    require_verified_evidence: bool = Field(default=False, description="Drop records whose quotes cannot be found in the chunk text.")
    deduplicate: bool = True
    combined_extraction: bool = Field(default=False, description="One request per chunk for decisions+actions+risks instead of three (fewer calls, one prompt to rely on).")
    prefilter_cues: bool = Field(default=False, description="Skip a kind for a chunk that contains none of its cue words (English-only; can miss content).")
    min_chunk_words: int = Field(default=0, ge=0, description="Skip extraction for chunks with fewer new words than this (0 = off).")
    max_chunk_distance: int = Field(default=1, ge=0, le=5, description="Duplicates are only merged within this many chunks.")
    similarity_threshold: float = Field(default=0.85, gt=0, le=1)
    similarity_with_evidence: float = Field(default=0.6, gt=0, le=1)

    @model_validator(mode="after")
    def _check_thresholds(self) -> "ExtractionConfig":
        if self.similarity_with_evidence > self.similarity_threshold:
            raise ValueError("similarity_with_evidence cannot be larger than similarity_threshold.")
        return self

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, load_dotenv_file: bool = True) -> "ExtractionConfig":
        """Read optional EXTRACT_* variables (and the SUMMARY_* ones used by Day 4)."""
        if env is None:
            if load_dotenv_file:
                load_dotenv()
            env = os.environ
        values: Dict[str, Any] = {"llm": SummarizationConfig.from_env(env, load_dotenv_file=False)}
        raw_date = env.get("EXTRACT_MEETING_DATE", "").strip()
        if raw_date:
            try:
                values["meeting_date"] = date.fromisoformat(raw_date)
            except ValueError as exc:
                raise ValueError(f"EXTRACT_MEETING_DATE must look like 2026-03-04, got '{raw_date}'.") from exc
        raw_flag = env.get("EXTRACT_REQUIRE_VERIFIED_EVIDENCE", "").strip().casefold()
        if raw_flag:
            if raw_flag not in ("true", "false", "1", "0", "yes", "no"):
                raise ValueError("EXTRACT_REQUIRE_VERIFIED_EVIDENCE must be true or false.")
            values["require_verified_evidence"] = raw_flag in ("true", "1", "yes")
        for var, field_name in (("EXTRACT_COMBINED", "combined_extraction"), ("EXTRACT_PREFILTER_CUES", "prefilter_cues")):
            raw = env.get(var, "").strip().casefold()
            if raw:
                if raw not in ("true", "false", "1", "0", "yes", "no"):
                    raise ValueError(f"{var} must be true or false.")
                values[field_name] = raw in ("true", "1", "yes")
        raw_min = env.get("EXTRACT_MIN_CHUNK_WORDS", "").strip()
        if raw_min:
            try:
                values["min_chunk_words"] = int(raw_min)
            except ValueError as exc:
                raise ValueError(f"EXTRACT_MIN_CHUNK_WORDS must be a whole number, got '{raw_min}'.") from exc
        raw_kinds = env.get("EXTRACT_KINDS", "").strip()
        if raw_kinds:
            try:
                values["kinds"] = [ExtractionKind(k.strip().casefold()) for k in raw_kinds.split(",") if k.strip()]
            except ValueError as exc:
                raise ValueError("EXTRACT_KINDS must list decision, action and/or risk.") from exc
        return cls(**values)
