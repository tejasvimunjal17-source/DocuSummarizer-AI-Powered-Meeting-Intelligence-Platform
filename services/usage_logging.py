"""Structured usage logging for token tracking, cost estimation and budgets (Day 6).

Standard library only. Two kinds of output, both optional and configurable:
* the Python logger "docusummarizer.usage" (one JSON string per event; silent unless your
  application configures logging, e.g. logging.basicConfig(level=logging.INFO));
* a JSON Lines file (one JSON object per line, appended) set by USAGE_LOG_FILE.

Events (all contain "event", "schema_version", "meeting"):
* llm_call        one per LLM attempt: stage, attempt, success, model, input/output/total tokens,
                  estimated cost + currency, cost status, duration (see CALL_FIELDS)
* meeting_summary one per finished meeting: totals, retries, per-stage figures, estimated cost, budget status
* budget_block    a request refused before being sent because of a budget

Privacy by construction
* Events are built from a WHITELIST of fields, never by dumping objects, so prompts, model answers,
  transcript text, error messages, API keys and local file paths cannot appear in a log.
* The only free text is the short call label (for example "Summarizing chunk-0003"; chunk ids, not
  content). It is sanitized (secrets redacted, odd characters removed, shortened) and can be switched
  off with USAGE_LOG_INCLUDE_LABELS=false.
* The meeting id (often a file name) is hashed by default (USAGE_LOG_MEETING_ID=hashed|full|omit).
* Logging can never break an analysis: every error inside logging is swallowed (a file that cannot be
  written is reported once through the logger and then skipped).

Limitations: the file only grows (no rotation); costs in the log are ESTIMATES; hashing a short, guessable
meeting id is pseudonymization, not anonymization.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from services.summarization_utils import redact_secrets

LOGGER_NAME = "docusummarizer.usage"
SCHEMA_VERSION = 1
MEETING_ID_MODES = ("hashed", "full", "omit")

# Library best practice: stay silent unless the application configures logging.
logging.getLogger(LOGGER_NAME).addHandler(logging.NullHandler())

CALL_FIELDS = (
    "call_id", "stage", "stage_group", "attempt", "is_retry", "success", "error_kind",
    "provider", "model", "input_tokens", "output_tokens", "total_tokens", "usage_available",
    "input_cost", "output_cost", "total_cost", "currency", "cost_status",
    "duration_seconds", "prompt_chars", "response_chars",
)
SUMMARY_FIELDS = (
    "provider", "model", "total_calls", "successful_calls", "failed_calls", "retry_calls",
    "calls_with_usage", "calls_without_usage", "input_tokens", "output_tokens", "total_tokens",
    "retry_input_tokens", "retry_output_tokens", "retry_total_tokens", "usage_complete",
    "currency", "is_estimate", "input_cost", "output_cost", "total_cost", "retry_cost",
    "calls_without_pricing", "cost_complete", "pricing_profile", "cache_hits",
)
STAGE_FIELDS = ("name", "calls", "successful_calls", "failed_calls", "retry_calls", "calls_without_usage",
                "calls_without_pricing", "input_tokens", "output_tokens", "total_tokens", "total_cost")
BUDGET_FIELDS = ("max_total_tokens", "max_cost", "max_input_tokens_per_call", "currency", "tokens_used",
                 "cost_used", "estimated_calls", "tokens_remaining", "cost_remaining", "exhausted", "blocked_calls")


class UsageLogConfigError(ValueError):
    """A usage-logging setting is invalid."""


def _flag(raw: str, name: str) -> bool:
    value = raw.strip().casefold()
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    raise UsageLogConfigError(f"{name} must be true or false, got '{raw}'.")


@dataclass(frozen=True)
class UsageLogConfig:
    log_to_logger: bool = True          # send events to the Python logger "docusummarizer.usage"
    log_file: Optional[str] = None      # JSON Lines file to append to (None = no file)
    meeting_id_mode: str = "hashed"     # hashed | full | omit
    include_labels: bool = True         # include the short call label (chunk ids only, no content)
    max_label_chars: int = 80

    def __post_init__(self) -> None:
        if self.meeting_id_mode not in MEETING_ID_MODES:
            raise UsageLogConfigError(f"meeting_id_mode must be one of {', '.join(MEETING_ID_MODES)}.")
        if self.max_label_chars < 0:
            raise UsageLogConfigError("max_label_chars must be 0 or more.")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "UsageLogConfig":
        """USAGE_LOG_FILE, USAGE_LOG_TO_LOGGER, USAGE_LOG_MEETING_ID, USAGE_LOG_INCLUDE_LABELS."""
        environ = os.environ if env is None else env
        values: Dict[str, Any] = {}
        if environ.get("USAGE_LOG_FILE", "").strip():
            values["log_file"] = environ["USAGE_LOG_FILE"].strip()
        if environ.get("USAGE_LOG_TO_LOGGER", "").strip():
            values["log_to_logger"] = _flag(environ["USAGE_LOG_TO_LOGGER"], "USAGE_LOG_TO_LOGGER")
        if environ.get("USAGE_LOG_MEETING_ID", "").strip():
            values["meeting_id_mode"] = environ["USAGE_LOG_MEETING_ID"].strip().casefold()
        if environ.get("USAGE_LOG_INCLUDE_LABELS", "").strip():
            values["include_labels"] = _flag(environ["USAGE_LOG_INCLUDE_LABELS"], "USAGE_LOG_INCLUDE_LABELS")
        return cls(**values)


# ------------------------------------------------------------ sanitizing
def pseudonymize_meeting_id(meeting_id: Optional[str], mode: str) -> Optional[str]:
    """hashed -> 12 hex characters of SHA-256; full -> the id (redacted); omit/None -> None."""
    if not meeting_id or mode == "omit":
        return None
    if mode == "full":
        return redact_secrets(meeting_id, 120)
    return hashlib.sha256(meeting_id.encode("utf-8")).hexdigest()[:12]


def sanitize_label(label: Any, max_chars: int) -> Optional[str]:
    """Secrets redacted, only letters/digits/space and . : / - _ kept, shortened."""
    if not isinstance(label, str) or not label.strip() or max_chars <= 0:
        return None
    cleaned = re.sub(r"[^\w .:/\-]", "", redact_secrets(label, max_chars * 2))
    return cleaned.strip()[:max_chars] or None


def _short(value: Any, limit: int = 80) -> Any:
    """Secrets redacted and at most `limit` characters (the ellipsis added by redact_secrets is included)."""
    return redact_secrets(value, max(1, limit - 1)) if isinstance(value, str) else value


def _pick(source: Mapping[str, Any], fields: Any) -> Dict[str, Any]:
    return {name: _short(source.get(name)) for name in fields}


def _round(value: Any, digits: int) -> Any:
    return round(value, digits) if isinstance(value, float) else value


# --------------------------------------------------------------- events
def build_call_event(record: Mapping[str, Any], config: UsageLogConfig, meeting_id: Optional[str] = None) -> Dict[str, Any]:
    """Whitelisted log event for one LLM attempt (a TokenUsageRecord as a dict)."""
    event: Dict[str, Any] = {"event": "llm_call", "schema_version": SCHEMA_VERSION, "timestamp": record.get("started_at")}
    meeting = pseudonymize_meeting_id(meeting_id, config.meeting_id_mode)
    if meeting is not None:
        event["meeting"] = meeting
    event.update(_pick(record, CALL_FIELDS))
    event["duration_seconds"] = _round(event.get("duration_seconds"), 3)
    if config.include_labels:
        event["label"] = sanitize_label(record.get("label"), config.max_label_chars)
    event["cost_is_estimate"] = True
    return event


def _stage_rows(rows: Any) -> List[Dict[str, Any]]:
    return [{name: _round(_short(row.get(name)), 6) for name in STAGE_FIELDS} for row in (rows or []) if isinstance(row, Mapping)]


def build_summary_event(summary: Mapping[str, Any], config: UsageLogConfig, meeting_id: Optional[str] = None) -> Dict[str, Any]:
    """Whitelisted meeting-level event (a UsageSummary as a dict), including the budget status."""
    event: Dict[str, Any] = {"event": "meeting_summary", "schema_version": SCHEMA_VERSION}
    meeting = pseudonymize_meeting_id(meeting_id or summary.get("meeting_id"), config.meeting_id_mode)
    if meeting is not None:
        event["meeting"] = meeting
    event.update({k: _round(v, 6) for k, v in _pick(summary, SUMMARY_FIELDS).items()})
    event["by_stage_group"] = _stage_rows(summary.get("by_stage_group"))
    event["by_stage"] = _stage_rows(summary.get("by_stage"))
    budget = summary.get("budget")
    if isinstance(budget, Mapping):
        event["budget"] = {k: _round(v, 6) for k, v in _pick(budget, BUDGET_FIELDS).items()}
        event["budget"]["message"] = _short(budget.get("message"), 300)
    else:
        event["budget"] = None
    event["notes"] = [_short(n, 200) for n in (summary.get("notes") or [])[:10] if isinstance(n, str)]
    return event


def build_budget_block_event(
    stage: str, kind: str, message: str, blocked_calls: int, config: UsageLogConfig, meeting_id: Optional[str] = None
) -> Dict[str, Any]:
    event: Dict[str, Any] = {"event": "budget_block", "schema_version": SCHEMA_VERSION}
    meeting = pseudonymize_meeting_id(meeting_id, config.meeting_id_mode)
    if meeting is not None:
        event["meeting"] = meeting
    event.update(stage=_short(stage), kind=_short(kind), message=_short(message, 300), blocked_calls=blocked_calls)
    return event


# ---------------------------------------------------------------- logger
class UsageLogger:
    """Writes usage events to the Python logger and/or a JSON Lines file. Never raises."""

    def __init__(self, config: Optional[UsageLogConfig] = None, logger: Optional[logging.Logger] = None) -> None:
        self.config = config or UsageLogConfig()
        self.logger = logger or logging.getLogger(LOGGER_NAME)
        self._lock = threading.Lock()
        self._file_failed = False

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "UsageLogger":
        return cls(UsageLogConfig.from_env(env))

    @classmethod
    def disabled(cls) -> "UsageLogger":
        """A logger that writes nothing."""
        return cls(UsageLogConfig(log_to_logger=False, log_file=None))

    def log_call(self, record: Mapping[str, Any], meeting_id: Optional[str] = None) -> None:
        self._safely(lambda: self._emit(
            build_call_event(record, self.config, meeting_id),
            logging.INFO if record.get("success", True) else logging.WARNING))

    def log_summary(self, summary: Mapping[str, Any], meeting_id: Optional[str] = None) -> None:
        def run() -> None:
            budget = summary.get("budget")
            exhausted = isinstance(budget, Mapping) and bool(budget.get("exhausted"))
            self._emit(build_summary_event(summary, self.config, meeting_id), logging.WARNING if exhausted else logging.INFO)
        self._safely(run)

    def log_budget_block(self, stage: str, kind: str, message: str, blocked_calls: int, meeting_id: Optional[str] = None) -> None:
        self._safely(lambda: self._emit(
            build_budget_block_event(stage, kind, message, blocked_calls, self.config, meeting_id), logging.WARNING))

    # ------------------------------------------------------- internals
    def _safely(self, action: Any) -> None:
        try:
            action()
        except Exception:  # logging must never break an analysis
            pass

    def _emit(self, event: Dict[str, Any], level: int) -> None:
        line = json.dumps(event, ensure_ascii=True, separators=(",", ":"), default=str)
        if self.config.log_to_logger:
            self.logger.log(level, "usage %s", line)
        if self.config.log_file and not self._file_failed:
            with self._lock:
                try:
                    path = Path(self.config.log_file)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
                except OSError as exc:
                    self._file_failed = True
                    self.logger.warning("Usage log file could not be written (%s); file logging is off for this run.", type(exc).__name__)
