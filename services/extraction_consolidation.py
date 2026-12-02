"""Consolidation of extracted records across chunks (Day 5): careful de-duplication
and stable ids.

Why it is needed: chunks overlap and people restate things, so the same decision, task
or risk can be extracted from two neighbouring chunks.

Two records are merged ONLY if ALL of these hold:
* they come from the same chunk or chunks at most `max_chunk_distance` apart;
* their texts are near-identical (word similarity >= similarity_threshold), or fairly
  similar (>= similarity_with_evidence) AND quote the same passage;
* they are compatible on the facts that make records different:
    decisions : same status; same speaker (a different speaker is accepted only when the
                wording is almost identical, i.e. someone restating the same decision);
    actions   : same owners (an unassigned mention may merge with an assigned one), no
                conflicting deadline, compatible priority, compatible status (a completed
                or in-progress task is never merged with a pending one);
    risks     : same blocker flag, compatible category and severity, compatible speaker.
Merging never discards information: owners, evidence, people lists and source chunk ids are
unioned, and optional fields are filled from whichever record has them. Similar-looking
records that differ in owner, deadline, status or severity stay separate.

After merging, records get stable sequential ids in chronological order: D-001, A-001, R-001.
"""
from __future__ import annotations

from typing import Any, Callable, List, Sequence, Tuple

from schemas.extraction_records import (
    ActionRecord,
    ActionRecordStatus,
    DecisionRecord,
    ExtractionConfig,
    Priority,
    RiskCategory,
    RiskLevel,
    RiskRecord,
)
from services.extraction_utils import shared_evidence, text_similarity, unique_casefold

NEAR_IDENTICAL = 0.95  # wording so similar that a different speaker is just a restatement


def derive_action_status(owners: Sequence[str], status: ActionRecordStatus) -> ActionRecordStatus:
    """Status follows the evidence: no owner -> unassigned; a newly assigned task -> pending."""
    if status == ActionRecordStatus.COMPLETED:
        return status
    if not owners:
        return ActionRecordStatus.UNASSIGNED
    if status in (ActionRecordStatus.UNKNOWN, ActionRecordStatus.UNASSIGNED, ActionRecordStatus.PENDING):
        return ActionRecordStatus.PENDING
    return status


# ----------------------------------------------------------------- helpers
def _compatible(a: Any, b: Any) -> bool:
    """Equal (ignoring case) or at least one side unknown."""
    if a is None or b is None:
        return True
    return str(a).casefold() == str(b).casefold()


def _same_people(a: Sequence[str], b: Sequence[str]) -> bool:
    return {n.casefold() for n in a} == {n.casefold() for n in b}


def _union_ids(a: Sequence[str], b: Sequence[str]) -> List[str]:
    result: List[str] = []
    for value in list(a) + list(b):
        if value not in result:
            result.append(value)
    return result


def _text_match(text_a: str, text_b: str, ev_a: Sequence[str], ev_b: Sequence[str],
                config: ExtractionConfig) -> Tuple[bool, float]:
    similarity = text_similarity(text_a, text_b)
    close = similarity >= config.similarity_threshold or (
        similarity >= config.similarity_with_evidence and shared_evidence(ev_a, ev_b)
    )
    return close, similarity


# --------------------------------------------------------------- decisions
def decisions_duplicate(a: DecisionRecord, b: DecisionRecord, config: ExtractionConfig) -> bool:
    close, similarity = _text_match(a.decision, b.decision, a.supporting_evidence, b.supporting_evidence, config)
    if not close or a.status != b.status:
        return False
    return _compatible(a.speaker, b.speaker) or similarity >= NEAR_IDENTICAL


def merge_decisions(a: DecisionRecord, b: DecisionRecord) -> DecisionRecord:
    return a.model_copy(update=dict(
        description=a.description or b.description,
        speaker=a.speaker or b.speaker,
        participants=unique_casefold(list(a.participants) + list(b.participants)),
        confirmed_by=unique_casefold(list(a.confirmed_by) + list(b.confirmed_by)),
        disagreed_by=unique_casefold(list(a.disagreed_by) + list(b.disagreed_by)),
        context=a.context or b.context,
        topic=a.topic or b.topic,
        timestamp=a.timestamp or b.timestamp,
        supporting_evidence=unique_casefold(list(a.supporting_evidence) + list(b.supporting_evidence)),
        source_chunk_ids=_union_ids(a.source_chunk_ids, b.source_chunk_ids),
        evidence_verified=a.evidence_verified or b.evidence_verified,
        merged_count=a.merged_count + b.merged_count,
    ))


# ----------------------------------------------------------------- actions
_ASSIGNMENT_STATES = {ActionRecordStatus.PENDING, ActionRecordStatus.UNASSIGNED, ActionRecordStatus.UNKNOWN}


def _deadlines_compatible(a: ActionRecord, b: ActionRecord) -> bool:
    if a.deadline_normalized and b.deadline_normalized:
        return a.deadline_normalized == b.deadline_normalized
    return _compatible(a.deadline, b.deadline)


def actions_duplicate(a: ActionRecord, b: ActionRecord, config: ExtractionConfig) -> bool:
    close, _ = _text_match(a.task, b.task, a.supporting_evidence, b.supporting_evidence, config)
    if not close:
        return False
    owners_ok = not a.owners or not b.owners or _same_people(a.owners, b.owners)
    status_ok = a.status == b.status or (a.status in _ASSIGNMENT_STATES and b.status in _ASSIGNMENT_STATES)
    priority_ok = a.priority == b.priority or Priority.UNKNOWN in (a.priority, b.priority)
    return owners_ok and status_ok and priority_ok and _deadlines_compatible(a, b)


def merge_actions(a: ActionRecord, b: ActionRecord) -> ActionRecord:
    owners = unique_casefold(list(a.owners) + list(b.owners))
    status = derive_action_status(owners, a.status if a.status != ActionRecordStatus.UNKNOWN else b.status)
    return a.model_copy(update=dict(
        description=a.description or b.description,
        owners=owners,
        assigned_by=a.assigned_by or b.assigned_by,
        deadline=a.deadline or b.deadline,
        deadline_normalized=a.deadline_normalized or b.deadline_normalized,
        priority=a.priority if a.priority != Priority.UNKNOWN else b.priority,
        priority_reason=a.priority_reason or b.priority_reason,
        status=status,
        related_topic=a.related_topic or b.related_topic,
        context=a.context or b.context,
        timestamp=a.timestamp or b.timestamp,
        supporting_evidence=unique_casefold(list(a.supporting_evidence) + list(b.supporting_evidence)),
        source_chunk_ids=_union_ids(a.source_chunk_ids, b.source_chunk_ids),
        evidence_verified=a.evidence_verified or b.evidence_verified,
        merged_count=a.merged_count + b.merged_count,
    ))


# ------------------------------------------------------------------- risks
def risks_duplicate(a: RiskRecord, b: RiskRecord, config: ExtractionConfig) -> bool:
    close, similarity = _text_match(
        f"{a.risk_title} {a.description}", f"{b.risk_title} {b.description}",
        a.supporting_evidence, b.supporting_evidence, config,
    )
    if not close or a.is_blocker != b.is_blocker:
        return False
    category_ok = a.category == b.category or RiskCategory.OTHER in (a.category, b.category)
    severity_ok = a.severity == b.severity or RiskLevel.UNKNOWN in (a.severity, b.severity)
    speaker_ok = _compatible(a.speaker, b.speaker) or similarity >= NEAR_IDENTICAL
    return category_ok and severity_ok and speaker_ok


def merge_risks(a: RiskRecord, b: RiskRecord) -> RiskRecord:
    return a.model_copy(update=dict(
        category=a.category if a.category != RiskCategory.OTHER else b.category,
        severity=a.severity if a.severity != RiskLevel.UNKNOWN else b.severity,
        probability=a.probability if a.probability != RiskLevel.UNKNOWN else b.probability,
        impact=a.impact or b.impact,
        speaker=a.speaker or b.speaker,
        timestamp=a.timestamp or b.timestamp,
        mitigation=a.mitigation or b.mitigation,
        status=a.status if a.status.value != "unknown" else b.status,
        supporting_evidence=unique_casefold(list(a.supporting_evidence) + list(b.supporting_evidence)),
        source_chunk_ids=_union_ids(a.source_chunk_ids, b.source_chunk_ids),
        evidence_verified=a.evidence_verified or b.evidence_verified,
        merged_count=a.merged_count + b.merged_count,
    ))


# ------------------------------------------------------------------ engine
def _consolidate(
    records: Sequence[Any],
    is_duplicate: Callable[[Any, Any], bool],
    merge: Callable[[Any, Any], Any],
    max_distance: int,
) -> Tuple[List[Any], int]:
    """Walk records in chronological order; merge each into an earlier match if allowed."""
    kept: List[Any] = []
    last_chunk: List[int] = []  # chunk of the latest mention of each kept record
    merged = 0
    for record in sorted(records, key=lambda r: r.chunk_index):  # stable sort
        match = None
        for i in range(len(kept) - 1, -1, -1):
            if record.chunk_index - last_chunk[i] <= max_distance and is_duplicate(kept[i], record):
                match = i
                break
        if match is None:
            kept.append(record)
            last_chunk.append(record.chunk_index)
        else:
            kept[match] = merge(kept[match], record)
            last_chunk[match] = record.chunk_index
            merged += 1
    return kept, merged


def _assign_ids(records: Sequence[Any], field: str, prefix: str) -> List[Any]:
    return [r.model_copy(update={field: f"{prefix}-{n:03d}"}) for n, r in enumerate(records, start=1)]


def consolidate_records(
    decisions: Sequence[DecisionRecord],
    actions: Sequence[ActionRecord],
    risks: Sequence[RiskRecord],
    config: ExtractionConfig,
) -> Tuple[List[DecisionRecord], List[ActionRecord], List[RiskRecord], int]:
    """De-duplicate (if config.deduplicate) and assign ids. Returns (..., merged_count)."""
    if config.deduplicate:
        distance = config.max_chunk_distance
        decisions, m1 = _consolidate(decisions, lambda a, b: decisions_duplicate(a, b, config), merge_decisions, distance)
        actions, m2 = _consolidate(actions, lambda a, b: actions_duplicate(a, b, config), merge_actions, distance)
        risks, m3 = _consolidate(risks, lambda a, b: risks_duplicate(a, b, config), merge_risks, distance)
        merged = m1 + m2 + m3
    else:
        decisions = sorted(decisions, key=lambda r: r.chunk_index)
        actions = sorted(actions, key=lambda r: r.chunk_index)
        risks = sorted(risks, key=lambda r: r.chunk_index)
        merged = 0
    return (
        _assign_ids(decisions, "decision_id", "D"),
        _assign_ids(actions, "action_id", "A"),
        _assign_ids(risks, "risk_id", "R"),
        merged,
    )
