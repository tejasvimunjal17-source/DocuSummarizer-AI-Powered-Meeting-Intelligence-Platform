"""Token usage tracking (Day 6 core): per-call records, per-stage and per-meeting totals.

How it plugs in (no change to Day 4/5 behaviour when no tracker is attached):
  tracker = UsageTracker(provider="gemini", model="gemini-2.5-flash", meeting_id="meeting.txt")
  summarizer = SummarizationService(llm, config, usage_tracker=tracker)      # Day 4
  extractor  = ExtractionService(llm, config, usage_tracker=tracker)         # Day 5
  # or: tracker.attach(summarizer, extractor)   /   run_meeting_intelligence(..., usage_tracker=tracker)
  summary = tracker.summary()

The services call tracker.set_context(stage, label, attempt) before every attempt and pass
tracker.callback() to LangChain, whose callbacks report each real LLM call (start, end or error).
Each ATTEMPT is one record, so retries are counted separately (retry-aware).

Stages: chunk / reduce / global (summarization), decision / action / risk (extraction).

Limitations
* Tokens come from the provider's own report (LangChain `usage_metadata` or the older
  `token_usage`). If a provider reports nothing, the call is recorded with usage_available=False
  and its tokens are NOT counted; totals are then lower bounds and usage_complete is False.
  (Estimating missing usage is not part of this core module.)
* Only real chat-model calls emit these callbacks. A fake runnable used in tests records nothing.
* A request that times out locally may still be billed by the provider; such an attempt is
  recorded as failed with unknown tokens.

Logging (services/usage_logging.py)
* Every recorded call is written as a structured event (JSON Lines file and/or the Python logger
  "docusummarizer.usage"), budget refusals are logged too, and tracker.log_summary() writes the
  meeting-level summary (with budget status). Configure with USAGE_LOG_* variables or pass
  usage_logger=UsageLogger(...) / UsageLogger.disabled(). Events use a whitelist of fields, so prompts,
  answers, error messages and API keys never appear (see docs/USAGE_LOGGING.md).

Budgets (services/budget.py)
* UsageTracker(budget=BudgetConfig(...)) limits tokens, estimated cost and request size per meeting.
  check_budget() is called by the services before every attempt (retries included) and by the
  LangChain callback with the real prompt size before a request is sent. A refusal is an
  LLMCallError of kind BUDGET_EXCEEDED (no retry, the run stops sending requests) or CALL_LIMIT
  (only that request is refused). Calls without reported usage are counted by a character-based
  estimate for budget purposes only (see docs/BUDGETS.md).

Cost estimation (services/pricing.py + config/pricing.json)
* Each record gets input_cost, output_cost and total_cost from the configured per-token prices of
  its provider/model (the model name reported by the response, else the tracker's model).
* Costs are ESTIMATES in the currency of the price table - never an invoice. A call is not priced
  when the provider reported no tokens (cost_status "no_usage") or the model has no configured
  price (cost_status "no_pricing"); such calls add nothing to the totals, `cost_complete` is then
  False, and the summary notes say which models are missing.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from services.budget import BudgetConfig, decide, estimate_tokens, KIND_CALL_LIMIT
from services.pricing import PricingTable, STATUS_NO_PRICING, STATUS_PARTIAL, TOKENS_PER_UNIT, load_default_pricing
from services.summarization_utils import LLMCallError, LLMErrorKind, classify_exception
from services.usage_logging import UsageLogger
from services.token_utils import GROUP_ORDER, TokenCounts, stage_group_for, usage_from_response_parts


class TokenUsageRecord(BaseModel):
    """One LLM call attempt."""

    call_id: str = Field(description="Sequential id within the tracker, e.g. call-0007.")
    stage: str = Field(description="chunk, reduce, global, decision, action or risk (or 'unknown').")
    stage_group: str = Field(description="summarization, decision_extraction, action_extraction, risk_extraction or other.")
    label: str = Field(default="", description="What the call was for, e.g. 'Summarizing chunk-0003'.")
    attempt: int = Field(default=1, ge=1, description="1 = first try, 2+ = retry.")
    is_retry: bool = False
    success: bool = True
    error_kind: Optional[str] = Field(default=None, description="timeout, rate_limit, auth, api_error ... (message is not stored).")
    provider: Optional[str] = None
    model: Optional[str] = Field(default=None, description="Model name reported by the response, else the tracker's model.")
    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    usage_available: bool = Field(default=False, description="False if the provider reported no token counts.")
    prompt_chars: Optional[int] = Field(default=None, ge=0)
    response_chars: Optional[int] = Field(default=None, ge=0)
    duration_seconds: float = Field(default=0.0, ge=0)
    started_at: str = Field(default="", description="UTC time, ISO 8601.")
    currency: Optional[str] = Field(default=None, description="Currency of the cost fields (from the price table).")
    input_cost: Optional[float] = Field(default=None, ge=0, description="ESTIMATED cost of the input tokens.")
    output_cost: Optional[float] = Field(default=None, ge=0, description="ESTIMATED cost of the output tokens.")
    total_cost: Optional[float] = Field(default=None, ge=0, description="ESTIMATED total cost of this call.")
    cost_status: str = Field(default="no_pricing", description="priced, partial, no_usage (no tokens reported) or no_pricing (model has no configured price).")


class BudgetStatus(BaseModel):
    """Limits and consumption of one meeting's budget (for reports)."""

    max_total_tokens: Optional[int] = None
    max_cost: Optional[float] = None
    max_input_tokens_per_call: Optional[int] = None
    currency: Optional[str] = None
    tokens_used: int = Field(default=0, description="Measured tokens plus character-based estimates for calls without usage.")
    cost_used: float = Field(default=0.0, description="ESTIMATED cost used (same basis as tokens_used).")
    estimated_calls: int = Field(default=0, description="Calls counted by estimate because the provider reported no usage.")
    tokens_remaining: Optional[int] = None
    cost_remaining: Optional[float] = None
    exhausted: bool = Field(default=False, description="True once the meeting budget was used up (no more requests are sent).")
    blocked_calls: int = Field(default=0, description="Requests refused before being sent.")
    message: Optional[str] = Field(default=None, description="Why requests were refused (the last budget message).")


class StageUsage(BaseModel):
    """Totals for one stage (or one stage group)."""

    name: str
    calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    retry_calls: int = 0
    calls_without_usage: int = 0
    calls_without_pricing: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = 0.0


class UsageSummary(BaseModel):
    """Usage of one meeting (one tracker)."""

    model_config = ConfigDict(extra="ignore")

    meeting_id: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    retry_calls: int = 0
    calls_with_usage: int = 0
    calls_without_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    retry_input_tokens: int = 0
    retry_output_tokens: int = 0
    retry_total_tokens: int = 0
    usage_complete: bool = Field(default=True, description="False if any call reported no tokens (totals are lower bounds).")
    currency: Optional[str] = Field(default=None, description="Currency of all cost fields.")
    is_estimate: bool = Field(default=True, description="Costs are always estimates.")
    cost_label: str = Field(default="ESTIMATED cost from configured per-token prices (not an invoice)")
    input_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = Field(default=0.0, description="Sum of the costs of all priced calls.")
    retry_cost: float = Field(default=0.0, description="Part of total_cost spent on retry attempts.")
    calls_without_pricing: int = Field(default=0, description="Calls with token usage but no configured price.")
    cost_complete: bool = Field(default=True, description="False if any call could not be priced (total_cost is then a lower bound).")
    cache_hits: int = Field(default=0, description="Requests answered from the in-run cache (no LLM call, no tokens).")
    pricing_profile: Optional[str] = None
    pricing_source: Optional[str] = None
    budget: Optional[BudgetStatus] = Field(default=None, description="Present only if a budget with limits was configured.")
    by_stage: List[StageUsage] = Field(default_factory=list)
    by_stage_group: List[StageUsage] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


def _add(target: StageUsage, record: TokenUsageRecord) -> None:
    target.calls += 1
    target.successful_calls += 1 if record.success else 0
    target.failed_calls += 0 if record.success else 1
    target.retry_calls += 1 if record.is_retry else 0
    if not record.usage_available:
        target.calls_without_usage += 1
    elif record.cost_status == STATUS_NO_PRICING:
        target.calls_without_pricing += 1
    target.input_cost += record.input_cost or 0.0
    target.output_cost += record.output_cost or 0.0
    target.total_cost += record.total_cost or 0.0
    target.input_tokens += record.input_tokens or 0
    target.output_tokens += record.output_tokens or 0
    target.total_tokens += record.total_tokens if record.total_tokens is not None else (record.input_tokens or 0) + (record.output_tokens or 0)


def summarize_records(
    records: Sequence[TokenUsageRecord],
    meeting_id: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    pricing: Optional[PricingTable] = None,
) -> UsageSummary:
    """Aggregate records into a UsageSummary (tokens and ESTIMATED costs per stage, per group, retries)."""
    summary = UsageSummary(meeting_id=meeting_id, provider=provider, model=model)
    unpriced_models: List[str] = []
    partial_calls = 0
    stages: Dict[str, StageUsage] = {}
    groups: Dict[str, StageUsage] = {}
    for rec in records:
        summary.total_calls += 1
        summary.successful_calls += 1 if rec.success else 0
        summary.failed_calls += 0 if rec.success else 1
        summary.retry_calls += 1 if rec.is_retry else 0
        if rec.usage_available:
            summary.calls_with_usage += 1
        else:
            summary.calls_without_usage += 1
        total = rec.total_tokens if rec.total_tokens is not None else (rec.input_tokens or 0) + (rec.output_tokens or 0)
        summary.input_tokens += rec.input_tokens or 0
        summary.output_tokens += rec.output_tokens or 0
        summary.total_tokens += total
        summary.input_cost += rec.input_cost or 0.0
        summary.output_cost += rec.output_cost or 0.0
        summary.total_cost += rec.total_cost or 0.0
        if rec.currency and summary.currency is None:
            summary.currency = rec.currency
        if rec.usage_available and rec.cost_status == STATUS_NO_PRICING:
            summary.calls_without_pricing += 1
            name = f"{rec.provider or '?'}/{rec.model or '?'}"
            if name not in unpriced_models:
                unpriced_models.append(name)
        if rec.cost_status == STATUS_PARTIAL:
            partial_calls += 1
        if rec.is_retry:
            summary.retry_cost += rec.total_cost or 0.0
            summary.retry_input_tokens += rec.input_tokens or 0
            summary.retry_output_tokens += rec.output_tokens or 0
            summary.retry_total_tokens += total
        _add(stages.setdefault(rec.stage, StageUsage(name=rec.stage)), rec)
        _add(groups.setdefault(rec.stage_group, StageUsage(name=rec.stage_group)), rec)

    order = {name: i for i, name in enumerate(GROUP_ORDER)}
    summary.by_stage_group = sorted(groups.values(), key=lambda g: order.get(g.name, len(order)))
    summary.by_stage = sorted(stages.values(), key=lambda s: (order.get(stage_group_for(s.name), len(order)), s.name))
    summary.usage_complete = summary.calls_without_usage == 0
    summary.cost_complete = (
        summary.calls_without_usage == 0 and summary.calls_without_pricing == 0 and partial_calls == 0
    )
    if pricing is not None:
        summary.currency = summary.currency or pricing.currency
        summary.pricing_profile = pricing.profile
        summary.pricing_source = pricing.source_path
        if pricing.problem:
            summary.notes.append(f"Pricing could not be loaded ({pricing.problem}); no costs were estimated.")
        if pricing.notice:
            summary.notes.append(f"Pricing notice: {pricing.notice}")
    if unpriced_models:
        summary.notes.append(
            "No price is configured for: " + ", ".join(unpriced_models)
            + ". Their cost is NOT included; add them to the pricing file (see docs/PRICING.md)."
        )
    if partial_calls:
        summary.notes.append(f"{partial_calls} call(s) reported only input or only output tokens; their cost is partial.")
    if summary.total_calls == 0:
        summary.notes.append("No LLM calls were recorded (usage is only recorded for real chat-model calls).")
    if summary.calls_without_usage:
        summary.notes.append(
            f"{summary.calls_without_usage} call(s) reported no token usage; the totals are lower bounds."
        )
    if summary.retry_calls:
        summary.notes.append(
            f"{summary.retry_calls} retry attempt(s) used {summary.retry_total_tokens} token(s) (included in the totals)."
        )
    return summary


def aggregate_summaries(summaries: Sequence[UsageSummary], meeting_id: Optional[str] = None) -> UsageSummary:
    """Combine several meetings' summaries (for example a batch of transcripts)."""
    total = UsageSummary(meeting_id=meeting_id or "all meetings")
    stages: Dict[str, StageUsage] = {}
    groups: Dict[str, StageUsage] = {}
    for s in summaries:
        for name in ("total_calls", "successful_calls", "failed_calls", "retry_calls", "calls_with_usage",
                     "calls_without_usage", "input_tokens", "output_tokens", "total_tokens",
                     "retry_input_tokens", "retry_output_tokens", "retry_total_tokens"):
            setattr(total, name, getattr(total, name) + getattr(s, name))
        for name in ("input_cost", "output_cost", "total_cost", "retry_cost", "calls_without_pricing"):
            setattr(total, name, getattr(total, name) + getattr(s, name))
        for source, target in ((s.by_stage, stages), (s.by_stage_group, groups)):
            for item in source:
                agg = target.setdefault(item.name, StageUsage(name=item.name))
                for field in ("calls", "successful_calls", "failed_calls", "retry_calls", "calls_without_usage",
                              "calls_without_pricing", "input_tokens", "output_tokens", "total_tokens",
                              "input_cost", "output_cost", "total_cost"):
                    setattr(agg, field, getattr(agg, field) + getattr(item, field))
        total.notes.extend(n for n in s.notes if n not in total.notes)
    order = {name: i for i, name in enumerate(GROUP_ORDER)}
    total.by_stage_group = sorted(groups.values(), key=lambda g: order.get(g.name, len(order)))
    total.by_stage = sorted(stages.values(), key=lambda x: (order.get(stage_group_for(x.name), len(order)), x.name))
    total.usage_complete = total.calls_without_usage == 0
    currencies = {s.currency for s in summaries if s.currency}
    if len(currencies) > 1:
        total.currency = None
        for name in ("input_cost", "output_cost", "total_cost", "retry_cost"):
            setattr(total, name, 0.0)
        total.notes.append("The meetings use different currencies, so their costs were not added together.")
        total.cost_complete = False
    else:
        total.currency = next(iter(currencies), None)
        total.cost_complete = (
            all(s.cost_complete for s in summaries) and total.calls_without_usage == 0 and total.calls_without_pricing == 0
        )
    models = {s.model for s in summaries if s.model}
    total.model = models.pop() if len(models) == 1 else ("several" if models else None)
    return total


class UsageTracker:
    """Collects TokenUsageRecords for one meeting. Thread-safe."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        meeting_id: Optional[str] = None,
        pricing: Optional[PricingTable] = None,
        budget: Optional[BudgetConfig] = None,
        usage_logger: Optional[UsageLogger] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.meeting_id = meeting_id
        # Price table: given explicitly, else config/pricing.json (or PRICING_FILE / PRICING_PROFILE).
        self.pricing = pricing if pricing is not None else load_default_pricing()
        self.budget = budget  # None or BudgetConfig without limits = no enforcement
        # Usage logging: given explicitly, else configured from the USAGE_LOG_* environment variables.
        self.usage_logger = usage_logger if usage_logger is not None else UsageLogger.from_env()
        self._cache_hits = 0
        self._latched: Optional[str] = None  # message once the meeting budget is used up
        self._blocked_calls = 0
        self._last_budget_message: Optional[str] = None
        self._records: List[TokenUsageRecord] = []
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._counter = 0
        self._stage, self._label, self._attempt = "unknown", "", 1
        self._handler: Any = None

    # ------------------------------------------------------------- hooks
    def set_context(self, stage: str, label: str = "", attempt: int = 1) -> None:
        """Called by the services before each attempt: what the next LLM call is for."""
        self._stage, self._label, self._attempt = stage, label, max(1, int(attempt))

    def callback(self) -> Any:
        """The LangChain callback handler to pass in `config={"callbacks": [...]}`."""
        if self._handler is None:
            from services.token_callback import TokenUsageCallbackHandler  # needs langchain-core

            self._handler = TokenUsageCallbackHandler(self)
        return self._handler

    def attach(self, *services: Any) -> "UsageTracker":
        """Set this tracker on SummarizationService / ExtractionService objects."""
        for service in services:
            service.usage_tracker = self
        return self

    # --------------------------------------------------- call lifecycle
    def begin_call(self, run_id: Any, prompt_chars: Optional[int] = None) -> None:
        with self._lock:
            self._pending[str(run_id)] = dict(
                stage=self._stage, label=self._label, attempt=self._attempt,
                prompt_chars=prompt_chars, t0=time.perf_counter(),
                started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )

    def end_call(
        self,
        run_id: Any,
        message_usages: Sequence[Any] = (),
        llm_output: Optional[Mapping[str, Any]] = None,
        response_chars: Optional[int] = None,
        model_name: Optional[str] = None,
    ) -> TokenUsageRecord:
        counts = usage_from_response_parts(message_usages, llm_output)
        return self._finish(run_id, True, None, counts, response_chars, model_name)

    def fail_call(self, run_id: Any, error: BaseException) -> TokenUsageRecord:
        return self._finish(run_id, False, classify_exception(error).value, None, None, None)

    def record_call(
        self,
        stage: str,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        label: str = "",
        attempt: int = 1,
        success: bool = True,
        error_kind: Optional[str] = None,
        model: Optional[str] = None,
        duration_seconds: float = 0.0,
    ) -> TokenUsageRecord:
        """Record a call directly (for providers/tests that do not emit LangChain callbacks)."""
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        available = any(v is not None for v in (input_tokens, output_tokens, total_tokens))
        est = self._estimate(model, input_tokens, output_tokens)
        with self._lock:
            return self._append(TokenUsageRecord(
                call_id=self._next_id(), stage=stage, stage_group=stage_group_for(stage), label=label,
                attempt=max(1, attempt), is_retry=attempt > 1, success=success, error_kind=error_kind,
                provider=self.provider, model=model or self.model, input_tokens=input_tokens,
                output_tokens=output_tokens, total_tokens=total_tokens, usage_available=available,
                duration_seconds=duration_seconds,
                started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                currency=est.currency, input_cost=est.input_cost, output_cost=est.output_cost,
                total_cost=est.total_cost, cost_status=est.status,
            ))

    # ------------------------------------------------------------ budgets
    def _budget_usage(self) -> Any:
        """(tokens, cost, estimated_calls) used so far, for budget purposes.

        Calls with reported usage count as measured. A call without usage (for example a timeout)
        counts by the character-based estimate, so unreported spending cannot slip past a budget.
        """
        per_token = self.budget.chars_per_token if self.budget else 4.0
        tokens, cost, estimated = 0, 0.0, 0
        for rec in self.records:
            if rec.usage_available:
                tokens += rec.total_tokens if rec.total_tokens is not None else (rec.input_tokens or 0) + (rec.output_tokens or 0)
                cost += rec.total_cost or 0.0
            elif rec.prompt_chars is not None or rec.response_chars is not None:
                est_in, est_out = estimate_tokens(rec.prompt_chars, per_token), estimate_tokens(rec.response_chars, per_token)
                tokens += est_in + est_out
                cost += self._estimate(rec.model, est_in, est_out).total_cost or 0.0
                estimated += 1
        return tokens, cost, estimated

    def check_budget(self, next_prompt_chars: Optional[int] = None) -> None:
        """Raise LLMCallError (BUDGET_EXCEEDED or CALL_LIMIT) if the next request must not be sent.

        Called with no argument by the services before each attempt, and with the real prompt size
        by the LangChain callback just before the request is sent. Does nothing without limits.
        """
        if self.budget is None or not self.budget.has_limits:
            return
        if self._latched:
            self._blocked_calls += 1
            self.usage_logger.log_budget_block(self._stage, "budget_exceeded", self._latched, self._blocked_calls, self.meeting_id)
            raise LLMCallError(LLMErrorKind.BUDGET_EXCEEDED, self._latched)
        tokens, cost, _ = self._budget_usage()
        per_token = self.budget.chars_per_token
        next_in = estimate_tokens(next_prompt_chars, per_token) if next_prompt_chars is not None else None
        price = self.pricing.lookup(self.provider, self.model)
        next_cost = next_in / TOKENS_PER_UNIT * price.input_per_million if (price is not None and next_in is not None) else None
        decision = decide(
            self.budget, tokens, cost, next_in, next_cost,
            cost_measurable=price is not None, currency=self.pricing.currency,
        )
        if decision.allowed:
            return
        self._blocked_calls += 1
        self._last_budget_message = decision.message
        if decision.latch:
            self._latched = decision.message
        kind = LLMErrorKind.CALL_LIMIT if decision.kind == KIND_CALL_LIMIT else LLMErrorKind.BUDGET_EXCEEDED
        self.usage_logger.log_budget_block(self._stage, kind.value, decision.message or "", self._blocked_calls, self.meeting_id)
        raise LLMCallError(kind, decision.message or "Budget exceeded.")

    def budget_status(self) -> Optional[BudgetStatus]:
        """Limits and consumption, or None if no budget with limits is configured."""
        if self.budget is None or not self.budget.has_limits:
            return None
        tokens, cost, estimated = self._budget_usage()
        return BudgetStatus(
            max_total_tokens=self.budget.max_total_tokens, max_cost=self.budget.max_cost,
            max_input_tokens_per_call=self.budget.max_input_tokens_per_call, currency=self.pricing.currency,
            tokens_used=tokens, cost_used=cost, estimated_calls=estimated,
            tokens_remaining=max(0, self.budget.max_total_tokens - tokens) if self.budget.max_total_tokens is not None else None,
            cost_remaining=max(0.0, self.budget.max_cost - cost) if self.budget.max_cost is not None else None,
            exhausted=self._latched is not None, blocked_calls=self._blocked_calls,
            message=self._latched or self._last_budget_message,
        )

    # ---------------------------------------------------------- results
    @property
    def records(self) -> List[TokenUsageRecord]:
        with self._lock:
            return list(self._records)

    def summary(self) -> UsageSummary:
        summary = summarize_records(self.records, self.meeting_id, self.provider, self.model, self.pricing)
        summary.budget = self.budget_status()
        summary.cache_hits = self._cache_hits
        if self._cache_hits:
            summary.notes.append(f"{self._cache_hits} request(s) were answered from the run cache (no tokens used).")
        if summary.budget is not None and summary.budget.blocked_calls:
            summary.notes.append(
                f"{summary.budget.blocked_calls} request(s) were refused before being sent because of the budget."
            )
        return summary

    def note_cache_hit(self, stage: str = "") -> None:
        """Called by the services when a request was answered from the run cache (no tokens used)."""
        with self._lock:
            self._cache_hits += 1

    def log_summary(self) -> UsageSummary:
        """Write the meeting-level summary (totals, estimated cost, per-stage figures, budget status)
        to the usage log and return it. Call once per meeting (the pipeline does it automatically)."""
        summary = self.summary()
        self.usage_logger.log_summary(summary.model_dump(), self.meeting_id)
        return summary

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._pending.clear()
            self._counter = 0
        self._cache_hits = 0
        self._latched = None
        self._blocked_calls = 0
        self._last_budget_message = None

    # --------------------------------------------------------- internals
    def _next_id(self) -> str:
        self._counter += 1
        return f"call-{self._counter:04d}"

    def _estimate(self, reported_model: Optional[str], input_tokens: Optional[int], output_tokens: Optional[int]) -> Any:
        """ESTIMATED cost: price of the reported model, else of the tracker's configured model."""
        est = self.pricing.estimate(self.provider, reported_model or self.model, input_tokens, output_tokens)
        if est.status == STATUS_NO_PRICING and self.model and self.model != reported_model:
            alternative = self.pricing.estimate(self.provider, self.model, input_tokens, output_tokens)
            if alternative.status != STATUS_NO_PRICING:
                est = alternative
        return est

    def _append(self, record: TokenUsageRecord) -> TokenUsageRecord:
        self._records.append(record)
        self.usage_logger.log_call(record.model_dump(), self.meeting_id)  # never raises
        return record

    def _finish(self, run_id: Any, success: bool, error_kind: Optional[str], counts: Optional[TokenCounts],
                response_chars: Optional[int], model_name: Optional[str]) -> TokenUsageRecord:
        with self._lock:
            ctx = self._pending.pop(str(run_id), None) or dict(
                stage=self._stage, label=self._label, attempt=self._attempt, prompt_chars=None,
                t0=time.perf_counter(), started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            input_tokens, output_tokens, total_tokens = counts if counts else (None, None, None)
            est = self._estimate(model_name, input_tokens, output_tokens)
            return self._append(TokenUsageRecord(
                call_id=self._next_id(), stage=ctx["stage"], stage_group=stage_group_for(ctx["stage"]),
                label=ctx["label"], attempt=ctx["attempt"], is_retry=ctx["attempt"] > 1, success=success,
                error_kind=error_kind, provider=self.provider, model=model_name or self.model,
                input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens,
                usage_available=counts is not None, prompt_chars=ctx["prompt_chars"],
                response_chars=response_chars, duration_seconds=max(0.0, time.perf_counter() - ctx["t0"]),
                started_at=ctx["started_at"], currency=est.currency, input_cost=est.input_cost,
                output_cost=est.output_cost, total_cost=est.total_cost, cost_status=est.status,
            ))


def _money(value: float, currency: Optional[str]) -> str:
    return f"{value:.6f} {currency or '(currency unknown)'}"


def format_usage_report(summary: UsageSummary) -> str:
    """Plain-text token and ESTIMATED cost report (the currency is always shown)."""
    ccy = summary.currency
    who = "/".join(p for p in (summary.provider, summary.model) if p) or "unknown model"
    lines = [
        "TOKEN USAGE AND ESTIMATED COST   (estimates from configured prices - not an invoice)",
        f"Meeting: {summary.meeting_id or '-'}   Model: {who}   Currency: {ccy or 'unknown'}"
        + (f"   Pricing profile: {summary.pricing_profile}" if summary.pricing_profile else ""),
        f"Calls: {summary.total_calls} ({summary.successful_calls} ok, {summary.failed_calls} failed, "
        f"{summary.retry_calls} retries)",
        f"Tokens: input {summary.input_tokens:,} | output {summary.output_tokens:,} | total {summary.total_tokens:,}"
        + ("" if summary.usage_complete else "   [INCOMPLETE: some calls reported no usage]"),
        f"Estimated cost: {_money(summary.total_cost, ccy)}  (input {_money(summary.input_cost, ccy)} "
        f"+ output {_money(summary.output_cost, ccy)})"
        + ("" if summary.cost_complete else "   [INCOMPLETE: lower bound]"),
        f"Estimated cost of retry attempts: {_money(summary.retry_cost, ccy)}",
    ]
    b = summary.budget
    if b is not None:
        limits = []
        if b.max_total_tokens is not None:
            limits.append(f"tokens {b.tokens_used:,}/{b.max_total_tokens:,}")
        if b.max_cost is not None:
            limits.append(f"estimated cost {b.cost_used:.6f}/{b.max_cost:.6f} {b.currency or ''}".rstrip())
        if b.max_input_tokens_per_call is not None:
            limits.append(f"per-call limit {b.max_input_tokens_per_call:,} input tokens")
        lines.append("Budget: " + "; ".join(limits) + (" - EXHAUSTED" if b.exhausted else "")
                     + f" ({b.blocked_calls} request(s) refused)")
        if b.message:
            lines.append(f"  Last budget message: {b.message}")
    lines += [
        "",
        "By stage group:",
    ]
    for g in summary.by_stage_group or []:
        lines.append(f"  {g.name:<22} calls {g.calls:>4}  tokens {g.total_tokens:>10,}  est. cost {_money(g.total_cost, ccy)}")
    if summary.by_stage:
        lines.append("By stage:")
        for st in summary.by_stage:
            lines.append(f"  {st.name:<22} calls {st.calls:>4}  in {st.input_tokens:>9,}  out {st.output_tokens:>9,}  est. cost {_money(st.total_cost, ccy)}")
    if summary.notes:
        lines.append("")
        lines.append("Notes:")
        lines.extend(f"  - {n}" for n in summary.notes)
    return "\n".join(lines)
