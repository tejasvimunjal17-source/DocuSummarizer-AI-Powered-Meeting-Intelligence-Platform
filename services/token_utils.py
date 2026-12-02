"""Pure-Python helpers for Day 6 token tracking (standard library only).

* STAGE_GROUPS maps the pipeline's stage names (as passed to SummarizationService._run_stage)
  to the reporting groups: summarization / decision_extraction / action_extraction /
  risk_extraction.
* read_token_mapping understands the usage dictionaries of the common providers:
  LangChain's `usage_metadata` (input_tokens / output_tokens / total_tokens) and the older
  OpenAI-style `token_usage` (prompt_tokens / completion_tokens / total_tokens).
Token counts are never invented here: if a provider reports nothing the result is None.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

TokenCounts = Tuple[Optional[int], Optional[int], Optional[int]]  # (input, output, total)

STAGE_GROUPS = {
    "chunk": "summarization",          # per-chunk summaries (Day 4)
    "reduce": "summarization",         # merging summaries of very long meetings (Day 4)
    "global": "summarization",         # global executive summary (Day 4)
    "decision": "decision_extraction",  # Day 5
    "action": "action_extraction",     # Day 5
    "risk": "risk_extraction",         # Day 5
    "combined": "combined_extraction",  # Day 6: one request for all three extraction kinds
}
GROUP_ORDER = ["summarization", "decision_extraction", "action_extraction", "risk_extraction", "combined_extraction", "other"]


def stage_group_for(stage: str) -> str:
    """Reporting group of a stage ('other' for unknown stage names)."""
    return STAGE_GROUPS.get(stage, "other")


def _first_count(mapping: Mapping[str, Any], keys: Sequence[str]) -> Optional[int]:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value >= 0:
            return int(value)
    return None


def read_token_mapping(mapping: Any) -> Optional[TokenCounts]:
    """(input, output, total) from one usage dictionary, or None if it has no token fields.

    If the total is missing but input and output are known, total = input + output.
    """
    if not isinstance(mapping, Mapping) or not mapping:
        return None
    input_tokens = _first_count(mapping, ("input_tokens", "prompt_tokens"))
    output_tokens = _first_count(mapping, ("output_tokens", "completion_tokens"))
    total_tokens = _first_count(mapping, ("total_tokens",))
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return input_tokens, output_tokens, total_tokens


def combine_token_counts(counts: Sequence[TokenCounts]) -> Optional[TokenCounts]:
    """Add several (input, output, total) triples; None if the list is empty."""
    if not counts:
        return None

    def add(index: int) -> Optional[int]:
        known = [c[index] for c in counts if c[index] is not None]
        return sum(known) if known else None

    input_tokens, output_tokens, total_tokens = add(0), add(1), add(2)
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return input_tokens, output_tokens, total_tokens


def usage_from_response_parts(
    message_usages: Sequence[Any], llm_output: Optional[Mapping[str, Any]]
) -> Optional[TokenCounts]:
    """Token counts of one LLM response.

    Preference: per-message `usage_metadata` (all generations summed); otherwise the
    response-level `llm_output` ("token_usage", "usage" or "usage_metadata").
    Returns None when the provider reported nothing usable.
    """
    parsed = [c for c in (read_token_mapping(u) for u in message_usages) if c is not None]
    if parsed:
        return combine_token_counts(parsed)
    if isinstance(llm_output, Mapping):
        for key in ("token_usage", "usage", "usage_metadata"):
            counts = read_token_mapping(llm_output.get(key))
            if counts is not None:
                return counts
    return None
