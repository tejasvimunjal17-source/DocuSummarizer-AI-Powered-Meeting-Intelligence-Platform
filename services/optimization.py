"""Large-transcript and LLM-usage optimization helpers (Day 6). Standard library only.

Why: every request carries fixed prompt text (rules + JSON format) and the chunk text is sent once per
request. With default 1,500-character chunks the fixed text (about 1,600 characters for a summary request and
2,500-2,700 for each extraction request) is larger than the chunk itself. See docs/OPTIMIZATION.md.

What is here
* compact_json_schema / compact_format_instructions  shorter JSON-format instructions (same parsing).
* CUES / has_cues                                    optional cheap pre-filter: skip a request when a chunk
                                                     contains none of the cue words for that kind (OFF by default,
                                                     English-only, can miss content - see limitations).
* RunCache / make_cache_key                          reuse of identical LLM results within a run/session.
* estimate_run / strategy_table / recommended_chunking  rough pre-run estimates of requests, tokens and cost.
All estimates are ROUGH planning numbers (characters / 4, assumed output sizes). The UsageTracker's measured
usage is always authoritative.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CHARS_PER_TOKEN = 4.0

# --------------------------------------------------------------- compact schema
_DROP_KEYS = frozenset({"title", "default", "additionalProperties"})


def compact_json_schema(node: Any) -> Any:
    """Remove keys that only add length ("title", "default", "additionalProperties") from a JSON schema.
    Structure, types, enums, descriptions and 'required' lists are kept, so the model still sees every field."""
    if isinstance(node, dict):
        return {k: compact_json_schema(v) for k, v in node.items() if k not in _DROP_KEYS}
    if isinstance(node, list):
        return [compact_json_schema(v) for v in node]
    return node


def compact_format_instructions(schema: Mapping[str, Any]) -> str:
    """Short replacement for LangChain's format instructions (only the TEXT given to the LLM changes;
    parsing and validation are unchanged)."""
    body = json.dumps(compact_json_schema(dict(schema)), separators=(",", ":"), ensure_ascii=False)
    return (
        "Reply with ONLY one JSON object that follows this JSON schema (no markdown fences, no comments). "
        'Fields that are not listed under "required" may be omitted. Schema: ' + body
    )


# ------------------------------------------------------------------- cue words
CUES = {
    "decision": re.compile(
        r"\b(decid\w*|agree\w*|approv\w*|confirm\w*|settl\w*|go(?:ing)? with|let'?s|we(?:'ll| will| should| shall| could| can| might)|"
        r"propos\w*|suggest\w*|recommend\w*|prefer\w*|instead of|vote\w*|choos\w*|chose\w*|final\w*|option\w*|plan to|"
        r"workaround|how about|what if|idea|maybe|switch\w*|move (?:to|the)|rewrite|adopt\w*)\b", re.I),
    "action": re.compile(
        r"\b(will|i'?ll|please|need(?:s)? to|should|must|todo|to-do|action|assign\w*|follow(?:ing)? up|send|prepare|"
        r"finali[sz]e|update|review|schedule|deadline|due|by (?:mon|tues|wednes|thurs|fri|satur|sun)\w*|"
        r"tomorrow|next week|before|complete\w*|owner|responsible|someone|somebody)\b", re.I),
    "risk": re.compile(
        r"\b(risk\w*|block\w*|delay\w*|concern\w*|worr\w*|problem\w*|issue\w*|budget|vulnerab\w*|secur\w*|fail\w*|"
        r"late|depend\w*|shortage|critical|unclear|uncertain|might|could break|cannot|can'?t|compliance|legal|"
        r"outage|deadline|behind schedule)\b", re.I),
}


def has_cues(kind: str, text: str) -> bool:
    """True if the text contains at least one cue word for the kind ('decision', 'action' or 'risk')."""
    pattern = CUES.get(kind)
    return True if pattern is None else bool(pattern.search(text))


def kinds_with_cues(text: str, kinds: Sequence[str]) -> List[str]:
    return [k for k in kinds if has_cues(k, text)]


# ---------------------------------------------------------------------- cache
IGNORED_CACHE_KEYS = frozenset({"correction", "position", "total_parts", "source_filename"})


def make_cache_key(stage: str, inputs: Mapping[str, Any]) -> str:
    """Hash of the stage and every input that can change the answer. Position/file name are ignored so an
    identical chunk text at another position can reuse the result (grounding and ids are redone per chunk)."""
    payload = {k: v for k, v in inputs.items() if k not in IGNORED_CACHE_KEYS}
    text = json.dumps({"stage": stage, "inputs": payload}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RunCache:
    """In-memory cache of parsed LLM results (successful answers only). Share one instance between
    services (and between runs of the same session) to reuse work. Never written to disk."""

    def __init__(self, max_entries: int = 2000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1.")
        self.max_entries = max_entries
        self._data: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.stores = 0

    def get(self, key: str) -> Any:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
            self.misses += 1
            return None

    def put(self, key: str, value: Any) -> None:
        if value is None:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            self.stores += 1
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = self.misses = self.stores = 0

    def stats(self) -> Dict[str, int]:
        return {"entries": len(self._data), "hits": self.hits, "misses": self.misses, "stores": self.stores}


# ----------------------------------------------------------------- estimation
# Fixed prompt text sizes in characters, MEASURED from prompts/*.py (rules + frame, without variables).
FIXED_PROMPT_CHARS = {"chunk": 1624, "reduce": 1266, "global": 1754,
                      "decision": 2499, "action": 2723, "risk": 2630, "combined": 4934}
# JSON-format instruction sizes: ASSUMED (the real schema text could not be measured without LangChain/Pydantic).
FORMAT_INSTRUCTION_CHARS = {"chunk": 1200, "reduce": 1200, "global": 2000,
                            "decision": 3000, "action": 3300, "risk": 3000, "combined": 8500}
COMPACT_SAVING = 0.25  # ASSUMED share of the format instructions removed by compact prompts
ASSUMED_OUTPUT_TOKENS = {"chunk": 250, "reduce": 250, "global": 500, "decision": 250, "action": 250, "risk": 250}
ASSUMED_SUMMARY_CHARS = 700   # size of one chunk summary
ASSUMED_MERGED_CHARS = 450    # size of a merged summary


@dataclass
class RunEstimate:
    name: str
    chunks: int
    calls_by_stage: Dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cost: Optional[float] = None
    currency: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return sum(self.calls_by_stage.values())

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def _tokens(chars: float) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def estimate_run(
    chunk_chars: Sequence[int],
    kinds: Sequence[str] = ("decision", "action", "risk"),
    combined: bool = False,
    compact: bool = False,
    use_summaries: bool = True,
    max_summary_chars: int = 1200,
    overlap_chars: int = 200,
    reduction_batch_chars: int = 12000,
    pricing: Any = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    name: str = "estimate",
) -> RunEstimate:
    """ROUGH estimate of requests, tokens and cost for a whole meeting (see module docstring)."""
    est = RunEstimate(name=name, chunks=len(chunk_chars))
    fmt = {k: v * (1 - COMPACT_SAVING if compact else 1) for k, v in FORMAT_INSTRUCTION_CHARS.items()}
    ctx = (min(max_summary_chars, ASSUMED_SUMMARY_CHARS) if use_summaries else 0) + 200  # summary + meeting context

    def add(stage: str, in_chars: float, out_tokens: int, calls: int = 1) -> None:
        est.calls_by_stage[stage] = est.calls_by_stage.get(stage, 0) + calls
        est.input_tokens += _tokens(in_chars) * calls
        est.output_tokens += out_tokens * calls

    kinds = [k for k in kinds if k in ("decision", "action", "risk")]
    for chars in chunk_chars:
        body = chars + overlap_chars
        add("chunk", FIXED_PROMPT_CHARS["chunk"] + fmt["chunk"] + body, ASSUMED_OUTPUT_TOKENS["chunk"])
        if combined and kinds:
            add("combined", FIXED_PROMPT_CHARS["combined"] + fmt["combined"] + body + ctx, 200 * len(kinds) + 100)
        else:
            for k in kinds:
                add(k, FIXED_PROMPT_CHARS[k] + fmt[k] + body + ctx, ASSUMED_OUTPUT_TOKENS[k])

    # summary reduction + global summary
    total = len(chunk_chars) * ASSUMED_SUMMARY_CHARS
    nodes = len(chunk_chars)
    levels = 0
    while total > reduction_batch_chars and nodes > 1 and levels < 5:
        groups = max(1, math.ceil(total / reduction_batch_chars))
        add("reduce", FIXED_PROMPT_CHARS["reduce"] + fmt["reduce"] + reduction_batch_chars, ASSUMED_OUTPUT_TOKENS["reduce"], groups)
        nodes, total, levels = groups, groups * ASSUMED_MERGED_CHARS, levels + 1
    if chunk_chars:
        add("global", FIXED_PROMPT_CHARS["global"] + fmt["global"] + min(total, reduction_batch_chars), ASSUMED_OUTPUT_TOKENS["global"])

    est.notes.append("Rough planning numbers: input = characters/4, output sizes assumed, JSON-format text assumed.")
    if pricing is not None:
        cost = pricing.estimate(provider, model, est.input_tokens, est.output_tokens)
        est.currency = cost.currency
        if cost.total_cost is not None:
            est.cost = cost.total_cost
        else:
            est.notes.append("No cost estimate: no price configured for this model (see docs/PRICING.md).")
    return est


def recommended_chunking(total_chars: int) -> Dict[str, Any]:
    """Chunk settings that cut the number of requests (and the fixed prompt overhead) for larger meetings.

    The Day 3 default (1,500/200) stays the project default; these larger chunks (still only about 1,500 tokens)
    are an opt-in trade-off: far fewer requests, but each request covers more text, which can lower extraction
    accuracy on very dense meetings (not measured here)."""
    if total_chars <= 8000:
        return {"chunk_size": max(1500, min(8000, total_chars + 200)), "chunk_overlap": 0 if total_chars <= 1500 else 200,
                "reason": "The whole meeting fits in one or very few requests."}
    return {"chunk_size": 6000, "chunk_overlap": 400,
            "reason": "About 1,500 tokens per chunk: fixed prompt text is then a small share of each request."}


def _chunks_for(total_chars: int, chunk_size: int, overlap: int) -> List[int]:
    step = max(1, chunk_size - overlap)
    count = max(1, math.ceil(max(0, total_chars - overlap) / step)) if total_chars > chunk_size else 1
    return [min(chunk_size, total_chars)] * (count - 1) + [max(1, total_chars - step * (count - 1))] if count > 1 else [max(1, total_chars)]


def strategy_table(
    total_chars: int,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
    kinds: Sequence[str] = ("decision", "action", "risk"),
    pricing: Any = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    reduction_batch_chars: int = 12000,
) -> List[RunEstimate]:
    """Estimates for the current settings and for increasingly optimized strategies (planning aid)."""
    base_chunks = _chunks_for(total_chars, chunk_size, chunk_overlap)
    rec = recommended_chunking(total_chars)
    big_chunks = _chunks_for(total_chars, rec["chunk_size"], rec["chunk_overlap"])
    common = dict(kinds=kinds, pricing=pricing, provider=provider, model=model, reduction_batch_chars=reduction_batch_chars)
    return [
        estimate_run(base_chunks, overlap_chars=chunk_overlap, name="current settings", **common),
        estimate_run(base_chunks, overlap_chars=chunk_overlap, compact=True, name="+ compact prompts", **common),
        estimate_run(base_chunks, overlap_chars=chunk_overlap, compact=True, combined=True, name="+ combined extraction", **common),
        estimate_run(big_chunks, overlap_chars=rec["chunk_overlap"], compact=True, combined=True,
                     name=f"+ larger chunks ({rec['chunk_size']}/{rec['chunk_overlap']})", **common),
    ]


def check_against_budget(estimate: RunEstimate, max_total_tokens: Optional[int], max_cost: Optional[float]) -> List[str]:
    """Warnings if the estimate is above the configured budget (empty list if it fits or no budget)."""
    warnings: List[str] = []
    if max_total_tokens is not None and estimate.total_tokens > max_total_tokens:
        warnings.append(f"Estimated {estimate.total_tokens:,} tokens exceed the budget of {max_total_tokens:,}.")
    if max_cost is not None and estimate.cost is not None and estimate.cost > max_cost:
        warnings.append(f"Estimated cost {estimate.cost:.6f} {estimate.currency or ''} exceeds the budget of {max_cost:.6f}.".replace("  ", " "))
    if max_cost is not None and estimate.cost is None:
        warnings.append("The cost budget cannot be checked: no price is configured for the model.")
    if warnings:
        warnings.append("Try: combined extraction, compact prompts, larger chunks, fewer extraction kinds (see docs/OPTIMIZATION.md).")
    return warnings
