"""LangChain callback handler that reports every real LLM call to a UsageTracker (Day 6).

Requires langchain-core. It is created lazily by UsageTracker.callback(), so importing
services.token_tracking does not need LangChain.

Events used: on_chat_model_start / on_llm_start (remember context and prompt size),
on_llm_end (read token usage from the response), on_llm_error (record a failed attempt).
Budget (Day 6): on_chat_model_start / on_llm_start first call tracker.check_budget(prompt_chars),
which raises LLMCallError (BUDGET_EXCEEDED / CALL_LIMIT) BEFORE the request is sent; raise_error is
True so LangChain lets that error through. Every other callback is wrapped so that a bookkeeping
problem can never break an LLM call.
"""
from __future__ import annotations

from typing import Any, List

from langchain_core.callbacks import BaseCallbackHandler


def _content_length(message: Any) -> int:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return len(content)
    if isinstance(content, (list, tuple)):
        return sum(len(p) if isinstance(p, str) else len(str(p.get("text", ""))) if isinstance(p, dict) else 0 for p in content)
    return 0


class TokenUsageCallbackHandler(BaseCallbackHandler):
    raise_error = True  # only check_budget() raises on purpose; everything else is guarded below

    def __init__(self, tracker: Any) -> None:
        super().__init__()
        self.tracker = tracker

    def _start(self, run_id: Any, prompt_chars: int) -> None:
        self.tracker.check_budget(prompt_chars)  # may raise LLMCallError: request is NOT sent
        try:
            self.tracker.begin_call(run_id, prompt_chars=prompt_chars)
        except Exception:  # bookkeeping must never break a request
            pass

    def on_chat_model_start(self, serialized: Any, messages: List[List[Any]], *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._start(run_id, sum(_content_length(m) for batch in messages for m in batch))

    def on_llm_start(self, serialized: Any, prompts: List[str], *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        self._start(run_id, sum(len(p) for p in prompts))

    def on_llm_end(self, response: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        try:
            self._record_end(response, run_id)
        except Exception:  # bookkeeping must never break a request
            pass

    def _record_end(self, response: Any, run_id: Any) -> None:
        usages: List[Any] = []
        chars = 0
        model_name = None
        for generations in getattr(response, "generations", []) or []:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    usages.append(usage)
                meta = getattr(message, "response_metadata", None) or {}
                model_name = model_name or meta.get("model_name") or meta.get("model")
                chars += len(getattr(generation, "text", "") or "")
        llm_output = getattr(response, "llm_output", None) or {}
        model_name = model_name or llm_output.get("model_name") or llm_output.get("model")
        self.tracker.end_call(run_id, message_usages=usages, llm_output=llm_output, response_chars=chars, model_name=model_name)

    def on_llm_error(self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any) -> None:
        try:
            self.tracker.fail_call(run_id, error)
        except Exception:  # bookkeeping must never break a request
            pass
