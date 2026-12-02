"""Day 5 tests that need only Pydantic (no LangChain): records, config, consolidation,
deadline normalization and the hand-written fixtures. WRITTEN BUT NOT YET EXECUTED."""
import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from ingestion import ingest_file
from schemas.extraction_models import ActionStatus, Severity
from schemas.extraction_records import (
    ActionExtractionOutput, ActionRecord, ActionRecordStatus, DecisionExtractionOutput,
    DecisionRecord, DecisionStatus, ExtractionConfig, ExtractionKind, ExtractionResult,
    ExtractionStatus, Priority, RiskExtractionOutput, RiskLevel, RiskRecord,
)
from services.extraction_consolidation import consolidate_records, derive_action_status
from services.extraction_utils import (
    clean_optional, clean_string_list, is_duplicate_text, normalize_deadline,
    normalize_for_match, text_contains, text_similarity, tokens_grounded,
)

ROOT = Path(__file__).resolve().parent.parent / "sample_transcripts"
FIXTURES = sorted((ROOT / "expected_extractions").glob("*.json"))


def dec(**kw):
    base = dict(decision="Sign with Vendor B", speaker="Tess", status="confirmed",
                supporting_evidence=["Agreed, we will sign with Vendor B."],
                source_chunk_id="chunk-0000", source_chunk_ids=["chunk-0000"], chunk_index=0)
    base.update(kw)
    return DecisionRecord(**base)


def act(**kw):
    base = dict(task="Send the signed contract to legal", owners=["Uma"], deadline="by Thursday",
                status="pending", supporting_evidence=["I will send the signed contract to legal by Thursday."],
                source_chunk_id="chunk-0000", source_chunk_ids=["chunk-0000"], chunk_index=0)
    base.update(kw)
    return ActionRecord(**base)


def risk(**kw):
    base = dict(risk_title="Bank credentials missing", description="The bank has not sent the credentials.",
                category="dependency", supporting_evidence=["the bank has not sent the API credentials yet."],
                source_chunk_id="chunk-0000", source_chunk_ids=["chunk-0000"], chunk_index=0, is_blocker=True)
    base.update(kw)
    return RiskRecord(**base)


def run(decisions=(), actions=(), risks=(), **cfg):
    return consolidate_records(list(decisions), list(actions), list(risks), ExtractionConfig(**cfg))


# ------------------------------------------------------------------ models
def test_tolerant_enums_and_null_strings():
    item = ActionExtractionOutput(action_items=[dict(
        task="Do it", owners="N/A", deadline="null", priority="URGENT", status="in progress",
        supporting_evidence="quote")]).action_items[0]
    assert item.owners == [] and item.deadline is None
    assert item.priority == Priority.HIGH and item.status == ActionRecordStatus.IN_PROGRESS
    assert item.supporting_evidence == ["quote"]


def test_decision_needs_status_and_evidence():
    with pytest.raises(ValidationError):
        DecisionExtractionOutput(decisions=[dict(decision="x", supporting_evidence=["q"])])
    with pytest.raises(ValidationError):
        DecisionExtractionOutput(decisions=[dict(decision="x", status="confirmed", supporting_evidence=[])])
    assert DecisionExtractionOutput().decisions == []


def test_unknown_enum_value_is_rejected_not_guessed():
    with pytest.raises(ValidationError):
        RiskExtractionOutput(risks=[dict(risk_title="t", description="d", severity="catastrophic", supporting_evidence=["q"])])


def test_risk_defaults_are_unknown_and_conversion_to_day1():
    r = risk()
    assert r.severity == RiskLevel.UNKNOWN and r.probability == RiskLevel.UNKNOWN
    flag = r.to_risk_flag()
    assert flag.severity == Severity.UNKNOWN and "Bank credentials missing" in flag.description


def test_action_and_decision_conversion_to_day1():
    a = act(owners=["Ines", "Jonas"], status="completed")
    item = a.to_action_item()
    assert item.owner == "Ines, Jonas" and item.status == ActionStatus.COMPLETED and a.owner == "Ines, Jonas"
    assert act(owners=[]).to_action_item().owner is None
    assert dec().to_key_decision().speaker == "Tess"


def test_extraction_result_helpers():
    result = ExtractionResult(
        status=ExtractionStatus.COMPLETE,
        decisions=[dec(status="proposed"), dec(status="confirmed", decision_id="D-002")],
        action_items=[act(owners=[], status="unassigned")], risks=[risk(), risk(is_blocker=False)])
    assert len(result.confirmed_decisions()) == 1 and len(result.open_decisions()) == 1
    assert len(result.unassigned_actions()) == 1 and len(result.blockers()) == 1


def test_config_validation_and_env():
    assert ExtractionConfig().deduplicate is True
    with pytest.raises(ValidationError):
        ExtractionConfig(similarity_threshold=0.5, similarity_with_evidence=0.9)
    config = ExtractionConfig.from_env(env={"EXTRACT_MEETING_DATE": "2026-03-04", "EXTRACT_KINDS": "decision,risk",
                                            "EXTRACT_REQUIRE_VERIFIED_EVIDENCE": "true"})
    assert config.meeting_date == date(2026, 3, 4) and config.kinds == [ExtractionKind.DECISION, ExtractionKind.RISK]
    assert config.require_verified_evidence is True
    with pytest.raises(ValueError):
        ExtractionConfig.from_env(env={"EXTRACT_MEETING_DATE": "next week"})
    with pytest.raises(ValueError):
        ExtractionConfig.from_env(env={"EXTRACT_KINDS": "decision,bananas"})


# ----------------------------------------------------------- consolidation
def test_duplicate_decisions_in_adjacent_chunks_are_merged_with_all_sources():
    a = dec()
    b = dec(speaker="Vic", chunk_index=1, source_chunk_id="chunk-0001", source_chunk_ids=["chunk-0001"],
            supporting_evidence=["so we agreed to sign with Vendor B."])
    decisions, _, _, merged = run([a, b])
    assert merged == 1 and len(decisions) == 1
    d = decisions[0]
    assert d.decision_id == "D-001" and d.source_chunk_ids == ["chunk-0000", "chunk-0001"] and d.merged_count == 2
    assert len(d.supporting_evidence) == 2 and d.speaker == "Tess"


def test_duplicate_actions_merge_and_fill_missing_fields():
    a, b, c = act(), act(chunk_index=1, source_chunk_id="chunk-0001", source_chunk_ids=["chunk-0001"], assigned_by="Tess"), \
        act(chunk_index=2, source_chunk_id="chunk-0002", source_chunk_ids=["chunk-0002"])
    _, actions, _, merged = run(actions=[a, b, c])
    assert merged == 2 and len(actions) == 1
    assert actions[0].assigned_by == "Tess" and actions[0].source_chunk_ids == ["chunk-0000", "chunk-0001", "chunk-0002"]
    assert actions[0].action_id == "A-001" and actions[0].merged_count == 3


def test_different_owners_or_deadlines_are_not_merged():
    _, actions, _, merged = run(actions=[act(), act(owners=["Vic"], chunk_index=1)])
    assert len(actions) == 2 and merged == 0
    _, actions, _, _ = run(actions=[act(), act(deadline="by Monday", chunk_index=1)])
    assert len(actions) == 2


def test_completed_and_pending_versions_stay_separate():
    _, actions, _, _ = run(actions=[act(), act(status="completed", chunk_index=1)])
    assert len(actions) == 2


def test_unassigned_mention_merges_into_assigned_one_and_becomes_pending():
    _, actions, _, _ = run(actions=[act(owners=[], status="unassigned"), act(chunk_index=1)])
    assert len(actions) == 1 and actions[0].owners == ["Uma"] and actions[0].status == ActionRecordStatus.PENDING


def test_decisions_with_different_status_or_text_stay_separate():
    decisions, _, _, _ = run([dec(status="proposed"), dec(chunk_index=1)])
    assert len(decisions) == 2
    decisions, _, _, _ = run([dec(), dec(decision="Hire two more engineers", chunk_index=1)])
    assert len(decisions) == 2


def test_duplicates_far_apart_are_not_merged_unless_allowed():
    far = dec(chunk_index=3, source_chunk_id="chunk-0003", source_chunk_ids=["chunk-0003"])
    assert len(run([dec(), far])[0]) == 2
    assert len(run([dec(), far], max_chunk_distance=3)[0]) == 1


def test_blocker_and_concern_stay_separate_but_same_risk_merges():
    _, _, risks, _ = run(risks=[risk(), risk(is_blocker=False, chunk_index=1)])
    assert len(risks) == 2
    _, _, risks, merged = run(risks=[risk(), risk(chunk_index=1, severity="high")])
    assert len(risks) == 1 and risks[0].severity == RiskLevel.HIGH and merged == 1


def test_deduplication_can_be_switched_off_and_ids_are_sequential():
    decisions, actions, risks, merged = run([dec(), dec(chunk_index=1)], [act(), act(chunk_index=1)], [risk()], deduplicate=False)
    assert merged == 0 and [d.decision_id for d in decisions] == ["D-001", "D-002"]
    assert [a.action_id for a in actions] == ["A-001", "A-002"] and risks[0].risk_id == "R-001"


def test_action_status_derivation():
    assert derive_action_status([], ActionRecordStatus.PENDING) == ActionRecordStatus.UNASSIGNED
    assert derive_action_status([], ActionRecordStatus.COMPLETED) == ActionRecordStatus.COMPLETED
    assert derive_action_status(["A"], ActionRecordStatus.UNKNOWN) == ActionRecordStatus.PENDING
    assert derive_action_status(["A"], ActionRecordStatus.IN_PROGRESS) == ActionRecordStatus.IN_PROGRESS


# ------------------------------------------------------------------- utils
WED = date(2026, 3, 4)


@pytest.mark.parametrize("wording, expected", [
    ("by Friday", "2026-03-06"), ("on Thursday", "2026-03-05"), ("by Monday", "2026-03-09"),
    ("tomorrow", "2026-03-05"), ("today", "2026-03-04"), ("March 20", "2026-03-20"), ("20th of March", "2026-03-20"),
    ("2026-04-01", "2026-04-01"),
    ("next Friday", None), ("before Friday", None), ("Wednesday", None), ("next week", None),
    ("March 1", None), ("at some point", None), ("", None),
])
def test_normalize_deadline(wording, expected):
    assert normalize_deadline(wording, WED) == expected


def test_deadline_without_meeting_date_only_accepts_iso():
    assert normalize_deadline("by Friday", None) is None
    assert normalize_deadline("due 2026-05-02", None) == "2026-05-02"


def test_cleaning_and_grounding_helpers():
    assert clean_optional(" N/A ") is None and clean_optional(" Hari ") == "Hari"
    assert clean_string_list(["A", "a", "none", " "]) == ["A"] and clean_string_list(None) == []
    norm = normalize_for_match("Hari, please finalize the pricing page by Friday.")
    assert text_contains(norm, "finalize the PRICING page") and not text_contains(norm, "Har")
    assert tokens_grounded("by Friday", norm) and not tokens_grounded("by Tuesday", norm)
    similarity = text_similarity("Sign with Vendor B", "we agreed to sign with Vendor B")
    assert 0.6 <= similarity < 0.85  # similar, but only a duplicate if the same passage is quoted
    assert not is_duplicate_text("Sign with Vendor B", "we agreed to sign with Vendor B")
    quote = ["Agreed, we will sign with Vendor B."]
    assert is_duplicate_text("Sign with Vendor B", "we agreed to sign with Vendor B", quote, quote)
    assert not is_duplicate_text("Send the contract", "Hire two engineers")


# ---------------------------------------------------------------- fixtures
@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_expected_fixture_is_valid_labelled_and_grounded(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "NOT generated by an LLM" in data["fixture_notice"]
    expected = data["expected"]
    for rec in expected["decisions"]:
        DecisionRecord.model_validate(rec)
    for rec in expected["action_items"]:
        ActionRecord.model_validate(rec)
    for rec in expected["risks"]:
        RiskRecord.model_validate(rec)
    norm = normalize_for_match(ingest_file(ROOT / "extraction" / data["source_file"]).normalized_text)
    for kind in expected.values():
        for rec in kind:
            assert all(text_contains(norm, q) for q in rec["supporting_evidence"])


def test_fixture_07_expects_nothing_and_fixture_06_expects_merged_records():
    by_name = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in FIXTURES}
    empty = by_name["07_ambiguous_no_decisions"]["expected"]
    assert empty == {"decisions": [], "action_items": [], "risks": []}
    merged = by_name["06_repeated_across_overlap"]["expected"]
    assert len(merged["decisions"]) == 1 and len(merged["action_items"]) == 1
    assert merged["action_items"][0]["source_chunk_ids"] == ["chunk-0000", "chunk-0001", "chunk-0002"]
