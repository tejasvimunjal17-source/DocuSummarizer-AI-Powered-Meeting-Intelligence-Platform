"""Day 6 tests for the standard-library modules (pricing, budget, usage logging, optimization,
token utils). They need only pytest. WRITTEN BUT NOT YET EXECUTED in the build environment."""
import json
import logging
from datetime import date

import pytest

from services.budget import (BudgetConfig, BudgetConfigError, KIND_CALL_LIMIT, KIND_COST, KIND_COST_UNMEASURABLE,
                             KIND_TOTAL_TOKENS, decide, estimate_tokens)
from services.optimization import (RunCache, check_against_budget, compact_format_instructions, compact_json_schema,
                                   estimate_run, has_cues, make_cache_key, recommended_chunking, strategy_table)
from services.pricing import (STATUS_NO_PRICING, STATUS_NO_USAGE, STATUS_PARTIAL, STATUS_PRICED, PricingConfigError,
                              PricingTable, load_default_pricing, load_pricing)
from services.summarization_utils import LLMErrorKind, RETRYABLE_KINDS
from services.token_utils import (combine_token_counts, read_token_mapping, stage_group_for,
                                  usage_from_response_parts)
from services.usage_logging import (CALL_FIELDS, UsageLogConfig, UsageLogConfigError, UsageLogger, build_call_event,
                                    build_summary_event, pseudonymize_meeting_id)


# ------------------------------------------------------------- token utils
def test_token_mappings_and_groups():
    assert read_token_mapping({"input_tokens": 10, "output_tokens": 5}) == (10, 5, 15)
    assert read_token_mapping({"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}) == (7, 3, 10)
    assert read_token_mapping({}) is None and read_token_mapping({"input_tokens": True}) is None
    assert usage_from_response_parts([], {"token_usage": {"prompt_tokens": 8, "completion_tokens": 1}}) == (8, 1, 9)
    assert combine_token_counts([(1, 2, 3), (2, 2, 4)]) == (3, 4, 7) and combine_token_counts([]) is None
    assert [stage_group_for(s) for s in ("chunk", "decision", "combined", "x")] == [
        "summarization", "decision_extraction", "combined_extraction", "other"]


# ----------------------------------------------------------------- pricing
def test_pricing_costs_and_matching():
    table = load_pricing()
    est = table.estimate("openai", "gpt-4o", 1_000_000, 500_000)
    assert est.status == STATUS_PRICED and est.input_cost == pytest.approx(2.5) and est.total_cost == pytest.approx(7.5)
    assert table.estimate("openai", "gpt-4o-mini-2024-07-18", 1_000_000, 0).input_cost == pytest.approx(0.15)  # longest prefix
    assert table.estimate("openai", "mystery", 10, 10).status == STATUS_NO_PRICING
    assert table.estimate("openai", "gpt-4o", None, None).status == STATUS_NO_USAGE
    assert table.estimate("openai", "gpt-4o", 1000, None).status == STATUS_PARTIAL
    assert load_pricing(profile="free_tier").estimate("gemini", "gemini-2.5-flash", 5000, 5000).total_cost == 0.0


def test_pricing_errors_and_safe_default(tmp_path):
    with pytest.raises(PricingConfigError):
        PricingTable.from_dict({"currency": "USD", "models": [{"provider": "a", "model": "b", "input_per_million": -1, "output_per_million": 1}]})
    with pytest.raises(PricingConfigError):
        PricingTable.from_file(tmp_path / "missing.json")
    fallback = load_default_pricing(env={"PRICING_FILE": str(tmp_path / "missing.json")})
    assert fallback.problem and fallback.estimate("openai", "gpt-4o", 1, 1).status == STATUS_NO_PRICING


# ------------------------------------------------------------------ budget
def test_budget_config_and_env():
    assert not BudgetConfig().has_limits
    for bad in ({"max_total_tokens": 0}, {"max_cost": -1}, {"chars_per_token": 0}):
        with pytest.raises(BudgetConfigError):
            BudgetConfig(**bad)
    cfg = BudgetConfig.from_env({"BUDGET_MAX_TOTAL_TOKENS": "1000", "BUDGET_MAX_COST": "0.5"})
    assert (cfg.max_total_tokens, cfg.max_cost) == (1000, 0.5)
    with pytest.raises(BudgetConfigError):
        BudgetConfig.from_env({"BUDGET_MAX_COST": "cheap"})
    assert estimate_tokens(5) == 2 and estimate_tokens(None) == 0


def test_budget_decisions():
    cfg = BudgetConfig(max_total_tokens=1000, max_cost=0.10, max_input_tokens_per_call=300)
    assert decide(cfg, 100, 0.01, 200, 0.001).allowed
    d = decide(cfg, 1000, 0.0)
    assert not d.allowed and d.kind == KIND_TOTAL_TOKENS and d.latch and "No further LLM requests" in d.message
    assert not decide(cfg, 900, 0.0, 200, 0.0).allowed and not decide(cfg, 900, 0.0, 200, 0.0).latch
    assert decide(cfg, 0, 0.10).kind == KIND_COST and decide(cfg, 0, 0.0, 301, 0.0).kind == KIND_CALL_LIMIT
    assert decide(cfg, 0, 0.0, 10, None, cost_measurable=False).kind == KIND_COST_UNMEASURABLE
    assert decide(BudgetConfig(), 10**9, 10**9, 10**9, 10**9).allowed
    assert LLMErrorKind.BUDGET_EXCEEDED not in RETRYABLE_KINDS and LLMErrorKind.CALL_LIMIT not in RETRYABLE_KINDS


# ----------------------------------------------------------- usage logging
SECRET = "AIza" + "Z" * 35
RECORD = dict(call_id="call-0001", stage="decision", stage_group="decision_extraction", label=f"Extracting from chunk-0003 key={SECRET}",
              attempt=2, is_retry=True, success=True, provider="gemini", model="gemini-2.5-flash", input_tokens=10, output_tokens=5,
              total_tokens=15, usage_available=True, total_cost=0.001, currency="USD", cost_status="priced",
              duration_seconds=1.23456, started_at="2026-03-04T10:00:00+00:00",
              prompt_text="SECRET TRANSCRIPT", response_text="private", error_message="boom " + SECRET, pricing_source="/home/x/p.json")


def test_log_events_use_a_whitelist_and_hide_secrets():
    event = build_call_event(RECORD, UsageLogConfig(), "salary-review.txt")
    text = json.dumps(event)
    assert set(event) <= set(CALL_FIELDS) | {"event", "schema_version", "timestamp", "meeting", "label", "cost_is_estimate"}
    assert SECRET not in text and "SECRET TRANSCRIPT" not in text and "private" not in text and "boom" not in text
    assert "salary" not in text and "/home/x" not in text and event["meeting"] == pseudonymize_meeting_id("salary-review.txt", "hashed")
    assert event["duration_seconds"] == 1.235 and event["cost_is_estimate"] is True
    assert "label" not in build_call_event(RECORD, UsageLogConfig(include_labels=False))


def test_summary_event_contains_budget_status():
    summary = dict(total_calls=3, total_tokens=100, total_cost=0.5, currency="USD", is_estimate=True, pricing_source="/x",
                   budget=dict(max_total_tokens=50, tokens_used=100, exhausted=True, blocked_calls=2, message="Token budget reached"))
    event = build_summary_event(summary, UsageLogConfig())
    assert event["budget"]["exhausted"] is True and event["budget"]["blocked_calls"] == 2 and "pricing_source" not in event


def test_logger_writes_file_and_never_raises(tmp_path):
    path = tmp_path / "logs" / "usage.jsonl"
    logger = UsageLogger(UsageLogConfig(log_file=str(path), log_to_logger=False))
    logger.log_call(RECORD, "m.txt")
    logger.log_budget_block("chunk", "budget_exceeded", "msg", 1, "m.txt")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == ["llm_call", "budget_block"] and SECRET not in path.read_text(encoding="utf-8")
    broken = UsageLogger(UsageLogConfig(log_file=str(tmp_path), log_to_logger=False))
    broken.log_call(RECORD)
    broken.log_call(None)  # must not raise


def test_usage_log_config_validation():
    with pytest.raises(UsageLogConfigError):
        UsageLogConfig.from_env({"USAGE_LOG_MEETING_ID": "maybe"})
    assert UsageLogConfig.from_env({}).meeting_id_mode == "hashed"
    assert any(isinstance(h, logging.NullHandler) for h in logging.getLogger("docusummarizer.usage").handlers)


# ------------------------------------------------------------ optimization
def test_compact_schema_and_cues():
    schema = {"title": "T", "type": "object", "properties": {"a": {"title": "A", "type": "string", "default": "x", "description": "d"}}, "required": ["a"]}
    compact = compact_json_schema(schema)
    assert "title" not in json.dumps(compact) and compact["required"] == ["a"] and compact["properties"]["a"]["description"] == "d"
    assert compact_format_instructions(schema).startswith("Reply with ONLY one JSON object")
    assert has_cues("decision", "As a workaround we could use the mock service") and has_cues("action", "please finalize it by Friday")
    assert not has_cues("risk", "Lovely weather and great coffee")


def test_run_cache_and_keys():
    assert make_cache_key("chunk", {"transcript_text": "a", "position": 1}) == make_cache_key("chunk", {"transcript_text": "a", "position": 9})
    assert make_cache_key("chunk", {"transcript_text": "a"}) != make_cache_key("decision", {"transcript_text": "a"})
    cache = RunCache(max_entries=2)
    cache.put("x", 1); cache.put("y", 2); assert cache.get("x") == 1
    cache.put("z", 3)
    assert cache.get("y") is None and len(cache) == 2 and cache.stats()["hits"] >= 1
    cache.put("n", None)
    assert len(cache) == 2


def test_estimates_show_savings():
    chunks = [1500] * 200
    base = estimate_run(chunks)
    optimized = estimate_run(chunks, compact=True, combined=True)
    assert optimized.calls < base.calls and optimized.total_tokens < base.total_tokens
    table = strategy_table(300_000)
    assert table[0].total_tokens > table[1].total_tokens > table[2].total_tokens > table[3].total_tokens
    assert recommended_chunking(300_000)["chunk_overlap"] * 2 <= recommended_chunking(300_000)["chunk_size"]
    assert check_against_budget(base, 1000, None) and not check_against_budget(base, 10**9, None)
