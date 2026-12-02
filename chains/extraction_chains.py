"""LangChain (LCEL) chains for Day 5 extraction.

Each chain is:   prompt | chat model | text extraction      (same shape as Day 4)
The chat model is any LangChain chat model/Runnable chosen by services/llm_service.py;
nothing here names a provider. Parsing into Pydantic models and retries happen in the
service (it re-asks with the parser error when an answer is invalid).

Stages: "decision", "action", "risk".
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import Runnable, RunnableLambda

from chains.summarization_chains import _parser
from prompts.extraction_prompts import (
    build_action_prompt,
    build_combined_prompt,
    build_decision_prompt,
    build_risk_prompt,
)
from schemas.extraction_records import (
    ActionExtractionOutput,
    CombinedExtractionOutput,
    DecisionExtractionOutput,
    RiskExtractionOutput,
)
from services.summarization_utils import extract_text


def get_decision_parser(compact: bool = False) -> PydanticOutputParser:
    return _parser(DecisionExtractionOutput, compact)


def get_action_parser(compact: bool = False) -> PydanticOutputParser:
    return _parser(ActionExtractionOutput, compact)


def get_risk_parser(compact: bool = False) -> PydanticOutputParser:
    return _parser(RiskExtractionOutput, compact)


def get_combined_parser(compact: bool = False) -> PydanticOutputParser:
    """Parser for the combined (one request for all three kinds) extraction mode."""
    return _parser(CombinedExtractionOutput, compact)


def _text_step() -> Runnable:
    return RunnableLambda(extract_text)


def build_decision_chain(llm: Any) -> Runnable:
    return build_decision_prompt() | llm | _text_step()


def build_action_chain(llm: Any) -> Runnable:
    return build_action_prompt() | llm | _text_step()


def build_risk_chain(llm: Any) -> Runnable:
    return build_risk_prompt() | llm | _text_step()


def build_combined_chain(llm: Any) -> Runnable:
    return build_combined_prompt() | llm | _text_step()


# stage name -> chain builder / parser factory (used by services/extraction_service.py)
EXTRACTION_BUILDERS: Dict[str, Callable[[Any], Runnable]] = {
    "decision": build_decision_chain,
    "action": build_action_chain,
    "risk": build_risk_chain,
    "combined": build_combined_chain,
}
PARSER_FACTORIES: Dict[str, Callable[[], PydanticOutputParser]] = {
    "decision": get_decision_parser,
    "action": get_action_parser,
    "risk": get_risk_parser,
    "combined": get_combined_parser,
}
