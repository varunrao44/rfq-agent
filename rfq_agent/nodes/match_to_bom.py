"""LangGraph node: match extracted QuoteLines to BomLines."""

from __future__ import annotations

import json
import os
import re

from rfq_agent.state import GraphState
from rfq_agent.models import BomLine, Match, QuoteLine


def normalise_part(part: str) -> str:
    """Normalise a part number for case- and format-insensitive comparison.

    Strips all spaces and hyphens then converts to uppercase.
    Example: 'abc - 123' -> 'ABC123'
    """
    return re.sub(r"[\s\-]", "", part).upper()


def _get_llm(model_name: str, model_provider: str):
    """Return the appropriate LangChain chat model based on provider."""
    if model_provider.lower() == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name, temperature=0)
    else:
        from langchain.chat_models import init_chat_model
        return init_chat_model(model=model_name, model_provider=model_provider, temperature=0)


def _llm_match(
    quote_line: QuoteLine,
    bom_lines: list[BomLine],
    model_name: str,
    model_provider: str,
    eval_callback=None,
) -> Match:
    """Use an LLM to find the best BomLine for a QuoteLine that had no exact match.

    Returns a Match with bom_line=None and confidence < 0.3 when the LLM cannot
    find a suitable pairing.
    """
    bom_summary = "\n".join(
        f"  - part_number: {b.part_number}, description: {b.description}"
        for b in bom_lines
    )

    prompt = (
        "You are a procurement matching assistant.\n"
        "Given the BOM parts listed below and one supplier quote line, "
        "identify the best matching BOM part number.\n\n"
        "Return ONLY valid JSON with these keys:\n"
        '  "bom_part_number": string or null,\n'
        '  "confidence": float between 0.0 and 1.0,\n'
        '  "reason": string\n\n'
        f"BOM parts:\n{bom_summary}\n\n"
        f'Supplier quote line raw text: "{quote_line.raw_text}"\n'
        f'Supplier part number (may be null): {quote_line.part_number!r}\n\n'
        "If no BOM part is a reasonable match, set bom_part_number to null and "
        "confidence below 0.3.\n\n"
        "/no_think"
    )

    llm = _get_llm(model_name, model_provider)
    if eval_callback is not None:
        llm = llm.with_config({"callbacks": [eval_callback]})
    response = llm.invoke(prompt)

    # Strip markdown code fences and <think>...</think> blocks (Qwen3 chain-of-thought)
    raw_content: str = response.content.strip()
    raw_content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    if raw_content.startswith("```"):
        raw_content = re.sub(r"^```[^\n]*\n?", "", raw_content)
        raw_content = re.sub(r"\n?```$", "", raw_content.strip())

    parsed: dict = json.loads(raw_content)

    bom_part_number: str | None = parsed.get("bom_part_number")
    confidence: float = float(parsed.get("confidence", 0.0))
    reason: str = parsed.get("reason", "LLM fallback match.")

    # Build a lookup to resolve the returned part number to a BomLine object
    lookup: dict[str, BomLine] = {normalise_part(b.part_number): b for b in bom_lines}

    bom_line: BomLine | None = None
    if bom_part_number is not None and confidence >= 0.3:
        bom_line = lookup.get(normalise_part(bom_part_number))
        if bom_line is None:
            confidence = 0.0
            reason = f"LLM suggested '{bom_part_number}' but it was not found in the BOM."

    return Match(
        quote_line=quote_line,
        bom_line=bom_line,
        confidence=confidence,
        reason=reason,
    )


def match_to_bom(state: GraphState) -> GraphState:
    """Match each extracted QuoteLine to a BomLine.

    Attempts an exact match first by normalising both part numbers (stripping
    spaces/hyphens, uppercasing). Falls back to an LLM call when no exact match
    is found, recording the LLM's reasoning in the Match reason field.

    Writes the full list of Match objects into state["matches"].
    """
    bom_lines: list[BomLine] = state["bom_lines"]
    quote_lines: list[QuoteLine] = state["quote_lines"]

    model_name: str = os.environ.get("MODEL_NAME", "gpt-4o")
    model_provider: str = os.environ.get("MODEL_PROVIDER", "openai")

    # Pre-build the normalised lookup once for all quote lines
    lookup: dict[str, BomLine] = {
        normalise_part(b.part_number): b for b in bom_lines
    }

    matches: list[Match] = []
    for ql in quote_lines:
        if ql.part_number is not None:
            normalised_key = normalise_part(ql.part_number)
            found = lookup.get(normalised_key)
            if found is not None:
                ql = ql.model_copy(update={"is_substitute": False})
                matches.append(
                    Match(
                        quote_line=ql,
                        bom_line=found,
                        confidence=1.0,
                        reason="Exact part number match after normalisation.",
                    )
                )
                continue

        # No exact match — fall back to LLM
        match = _llm_match(
            ql,
            bom_lines,
            model_name,
            model_provider,
            state.get("eval_callback"),
        )
        matches.append(match)

    return {**state, "matches": matches}
