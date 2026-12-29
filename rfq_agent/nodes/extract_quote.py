"""LangGraph node: extract structured QuoteLines from raw supplier quote text."""

from __future__ import annotations

import json
import os
import re

from rfq_agent.state import GraphState
from rfq_agent.models import ExtractionResult, QuoteLine


def _has_substitute_suffix(part_number: str | None) -> bool:
    """Return whether a part number uses a known substitute suffix."""
    if not part_number:
        return False
    upper = part_number.upper()
    return upper.endswith(("-A", "-B", "-X", "-ALT", "-GEN"))


def _get_llm(model_name: str, model_provider: str):
    if model_provider.lower() == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name, temperature=0)
    else:
        from langchain.chat_models import init_chat_model
        return init_chat_model(model=model_name, model_provider=model_provider, temperature=0)


def _parse_quote_lines(raw: str) -> list[QuoteLine]:
    """Parse LLM JSON output into QuoteLine objects, tolerating minor errors."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[^\n]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw.strip())

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r'(\[.*\]|\{.*?\})', raw, re.DOTALL)
        if not m:
            return []
        try:
            parsed = json.loads(m.group(1))
        except json.JSONDecodeError:
            return []

    if isinstance(parsed, dict):
        items = parsed.get("lines", parsed.get("items", []))
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    lines = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            price_raw = item.get("unit_price")
            price = None
            if price_raw not in (None, "", "null", "TBD", "To be confirmed", "tbd"):
                try:
                    price = float(price_raw)
                except (TypeError, ValueError):
                    price = None

            lines.append(QuoteLine(
                raw_text=str(item.get("raw_text", item.get("part_number", ""))),
                part_number=item.get("part_number") or None,
                unit_price=price,
                currency=str(item.get("currency", "USD")),
                quantity_offered=int(item.get("quantity_offered", item.get("qty", 1))),
                moq=int(item["moq"]) if item.get("moq") not in (None, "", "null") else None,
                lead_time_days=int(item["lead_time_days"]) if item.get("lead_time_days") not in (None, "", "null") else None,
                is_substitute=(
                    bool(item.get("is_substitute", False))
                    or _has_substitute_suffix(item.get("part_number"))
                ),
            ))
        except Exception:
            continue
    return lines


def _split_quote_into_chunks(quote_text: str, chunk_size: int = 8) -> list[str]:
    """Split a numbered quote into chunks of chunk_size line items each.

    Detects numbered lines like '1. Part:' or '1) Part:' and splits there.
    Falls back to returning the whole text as one chunk.
    """
    # Find numbered item boundaries
    pattern = re.compile(r'(?=^\s*\d+[\.\)]\s)', re.MULTILINE)
    items = pattern.split(quote_text)
    # Filter empty strings; keep preamble attached to first chunk
    items = [i for i in items if i.strip()]
    if len(items) <= 1:
        return [quote_text]

    chunks = []
    for i in range(0, len(items), chunk_size):
        chunks.append("".join(items[i:i + chunk_size]))
    return chunks


def _extract_chunk(llm, chunk: str) -> list[QuoteLine]:
    """Run the LLM on one chunk of quote text and return parsed lines."""
    prompt = (
        "Extract line items from this supplier quote chunk. /no_think\n"
        "Return ONLY a JSON array (no wrapper object). Each element:\n"
        "{\"part_number\":str|null, \"unit_price\":num|null, \"currency\":\"USD\",\n"
        " \"quantity_offered\":int, \"moq\":int|null, \"lead_time_days\":int|null,\n"
        " \"is_substitute\":bool, \"raw_text\":str}\n"
        "unit_price is null when price says TBD or is missing.\n"
        "Output only valid JSON array. No explanation.\n\n"
        f"{chunk}"
    )
    response = llm.invoke(prompt)
    raw = response.content
    # Wrap bare array in {"lines": ...} so _parse_quote_lines handles it
    return _parse_quote_lines(raw)


def extract_quote(state: GraphState) -> GraphState:
    """Extract QuoteLines from raw supplier quote text.

    For Ollama/small models: splits long quotes into chunks of 8 items and
    merges results — avoids context-length timeouts on 4B models.
    For API models: uses structured output directly.
    """
    model_name: str = os.environ.get("MODEL_NAME", "gpt-4o")
    model_provider: str = os.environ.get("MODEL_PROVIDER", "openai")
    llm = _get_llm(model_name, model_provider)
    eval_callback = state.get("eval_callback")
    if eval_callback is not None:
        llm = llm.with_config({"callbacks": [eval_callback]})

    if model_provider.lower() == "ollama":
        chunks = _split_quote_into_chunks(state["quote_text"], chunk_size=8)
        all_lines: list[QuoteLine] = []
        for chunk in chunks:
            all_lines.extend(_extract_chunk(llm, chunk))
        return {**state, "quote_lines": all_lines}

    # API models — structured output
    prompt = (
        "You are a procurement data-extraction assistant.\n"
        "Extract every line item from the supplier quote below and return them as "
        "structured QuoteLine objects.\n"
        "For each line item capture: raw_text, part_number (or null), unit_price "
        "(or null if unclear), currency (default USD), quantity_offered, moq (or null), "
        "lead_time_days (or null), and is_substitute (true if the supplier is offering "
        "a part different from what was requested). Mark is_substitute=true for "
        "explicit alternative/substitute wording or a part-number suffix such as "
        "-A, -B, -X, -ALT, or -GEN. Do not mark -ND or -TR suffixes as substitutes.\n\n"
        f"Supplier quote:\n{state['quote_text']}"
    )
    chain = llm.with_structured_output(ExtractionResult)
    result: ExtractionResult = chain.invoke(prompt)
    lines = [
        line.model_copy(
            update={
                "is_substitute": (
                    line.is_substitute
                    or _has_substitute_suffix(line.part_number)
                )
            }
        )
        for line in result.lines
    ]
    return {**state, "quote_lines": lines}
