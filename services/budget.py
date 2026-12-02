"""Budget limits for LLM usage (Day 6). Standard library only.

Limits (all optional, per meeting = per UsageTracker):
* max_total_tokens           input + output tokens of all calls together
* max_cost                   ESTIMATED cost in the price table's currency (see services/pricing.py)
* max_input_tokens_per_call  largest single request allowed (estimated from the prompt size)

Environment variables: BUDGET_MAX_TOTAL_TOKENS, BUDGET_MAX_COST, BUDGET_MAX_INPUT_TOKENS_PER_CALL,
BUDGET_CHARS_PER_TOKEN (see .env.example and docs/BUDGETS.md).

How it is enforced (services/token_tracking.py, services/token_callback.py, Day 4 call path):
* BEFORE every attempt (including retries) the tracker checks what has been used so far;
* the LangChain callback also checks the real prompt of the request BEFORE it is sent, using a
  rough estimate (characters / chars_per_token, default 4) for the next request's input tokens;
* a budget that is used up, or a request that would exceed it, raises LLMCallError with kind
  BUDGET_EXCEEDED (never retried, and the services stop making further requests);
* a request above the per-call limit raises kind CALL_LIMIT (never retried, but only that
  request fails; others may still run).

Honest limits of the enforcement
* The next request's OUTPUT size is unknown beforehand, so a call can end slightly over the budget.
* Calls that reported no token usage are counted with the same character-based estimate.
* A cost budget needs a configured price for the model; if there is none the cost cannot be
  limited, so requests are refused (fail closed) with a message that says how to fix it.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping, Optional

DEFAULT_CHARS_PER_TOKEN = 4.0

KIND_TOTAL_TOKENS = "total_tokens"
KIND_COST = "cost"
KIND_CALL_LIMIT = "call_limit"
KIND_COST_UNMEASURABLE = "cost_unmeasurable"


class BudgetConfigError(ValueError):
    """A budget setting is invalid."""


@dataclass(frozen=True)
class BudgetConfig:
    max_total_tokens: Optional[int] = None
    max_cost: Optional[float] = None
    max_input_tokens_per_call: Optional[int] = None
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN

    def __post_init__(self) -> None:
        for name in ("max_total_tokens", "max_input_tokens_per_call"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise BudgetConfigError(f"{name} must be a whole number of at least 1 (or unset).")
        if self.max_cost is not None and (isinstance(self.max_cost, bool) or not isinstance(self.max_cost, (int, float)) or self.max_cost <= 0):
            raise BudgetConfigError("max_cost must be a number greater than 0 (or unset).")
        if not isinstance(self.chars_per_token, (int, float)) or self.chars_per_token <= 0:
            raise BudgetConfigError("chars_per_token must be greater than 0.")

    @property
    def has_limits(self) -> bool:
        return any(v is not None for v in (self.max_total_tokens, self.max_cost, self.max_input_tokens_per_call))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "BudgetConfig":
        """Read BUDGET_* variables (unset or empty = no limit)."""
        environ = os.environ if env is None else env

        def read(name: str, convert):
            raw = environ.get(name, "").strip()
            if not raw:
                return None
            try:
                return convert(raw)
            except ValueError as exc:
                raise BudgetConfigError(f"{name} has an invalid value: '{raw}'.") from exc

        return cls(
            max_total_tokens=read("BUDGET_MAX_TOTAL_TOKENS", int),
            max_cost=read("BUDGET_MAX_COST", float),
            max_input_tokens_per_call=read("BUDGET_MAX_INPUT_TOKENS_PER_CALL", int),
            chars_per_token=read("BUDGET_CHARS_PER_TOKEN", float) or DEFAULT_CHARS_PER_TOKEN,
        )


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    kind: Optional[str] = None
    message: Optional[str] = None
    latch: bool = False  # True: the meeting budget is used up, refuse everything from now on


def estimate_tokens(chars: Optional[int], chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Rough token estimate from a character count (ROUGH: real tokenizers differ, especially
    for non-English text, which usually needs more tokens per character)."""
    if not chars or chars < 0:
        return 0
    return math.ceil(chars / chars_per_token)


def decide(
    config: BudgetConfig,
    used_tokens: int,
    used_cost: float,
    next_input_tokens: Optional[int] = None,
    next_input_cost: Optional[float] = None,
    cost_measurable: bool = True,
    currency: Optional[str] = None,
) -> BudgetDecision:
    """Is the next request allowed? Pure function of the limits and what has been used."""
    money = currency or "(currency unknown)"

    if config.max_cost is not None and not cost_measurable:
        return BudgetDecision(
            False, KIND_COST_UNMEASURABLE,
            "A cost budget is set (BUDGET_MAX_COST) but no price is configured for this model, so the cost "
            "cannot be limited and the request was not sent. Add the model to config/pricing.json "
            "(see docs/PRICING.md) or remove the cost budget.",
        )
    if config.max_total_tokens is not None:
        limit = config.max_total_tokens
        if used_tokens >= limit:
            return BudgetDecision(
                False, KIND_TOTAL_TOKENS,
                f"Token budget reached: {used_tokens:,} of {limit:,} tokens used for this meeting "
                "(BUDGET_MAX_TOTAL_TOKENS). No further LLM requests will be sent.",
                latch=True,
            )
        if next_input_tokens and used_tokens + next_input_tokens > limit:
            return BudgetDecision(
                False, KIND_TOTAL_TOKENS,
                f"Token budget would be exceeded: this request needs about {next_input_tokens:,} input tokens but only "
                f"{limit - used_tokens:,} of {limit:,} tokens remain (BUDGET_MAX_TOTAL_TOKENS). The request was not sent.",
            )
    if config.max_cost is not None:
        limit_cost = config.max_cost
        if used_cost >= limit_cost:
            return BudgetDecision(
                False, KIND_COST,
                f"Cost budget reached: estimated {used_cost:.6f} of {limit_cost:.6f} {money} used for this meeting "
                "(BUDGET_MAX_COST). No further LLM requests will be sent.",
                latch=True,
            )
        if next_input_cost is not None and used_cost + next_input_cost > limit_cost:
            return BudgetDecision(
                False, KIND_COST,
                f"Cost budget would be exceeded: this request's input alone is estimated at {next_input_cost:.6f} {money} "
                f"but only {limit_cost - used_cost:.6f} of {limit_cost:.6f} {money} remain (BUDGET_MAX_COST). "
                "The request was not sent.",
            )
    if config.max_input_tokens_per_call is not None and next_input_tokens is not None:
        if next_input_tokens > config.max_input_tokens_per_call:
            return BudgetDecision(
                False, KIND_CALL_LIMIT,
                f"This request is estimated at {next_input_tokens:,} input tokens, above the per-call limit of "
                f"{config.max_input_tokens_per_call:,} (BUDGET_MAX_INPUT_TOKENS_PER_CALL). The request was not sent.",
            )
    return BudgetDecision(True)
