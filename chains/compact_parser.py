"""Output parser whose FORMAT INSTRUCTIONS are compact (Day 6 optimization).

Only the text sent to the LLM changes (see services/optimization.compact_format_instructions);
parsing and Pydantic validation are exactly those of PydanticOutputParser.
"""
from __future__ import annotations

from langchain_core.output_parsers import PydanticOutputParser

from services.optimization import compact_format_instructions


class CompactPydanticOutputParser(PydanticOutputParser):
    def get_format_instructions(self) -> str:
        return compact_format_instructions(self.pydantic_object.model_json_schema())
