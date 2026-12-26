"""
data_gen/paraphrase_guard.py

Provides paraphrase_with_guard(), which calls an LLM to rewrite a quote in a
different style and then verifies that every part number and every numeric fact
from the CaseSpec survives intact.

LLM libraries are imported lazily so this module can be imported without them
present (e.g. in offline test environments).  Requirements: 11.6.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data_gen.spec_builder import CaseSpec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fact extraction helpers
# ---------------------------------------------------------------------------

def _collect_part_numbers(spec: "CaseSpec") -> list[str]:
    """Return every quoted_part_number for non-missing supplier lines."""
    return [
        line.quoted_part_number
        for line in spec.supplier_lines
        if not line.is_missing
    ]


def _collect_numeric_facts(spec: "CaseSpec") -> list[str]:
    """
    Return every numeric value from the spec that must survive paraphrasing.

    Covers (per supplier line):
      - unit_price (as rendered in the quote — the raw value stored in the spec)
      - quantity_offered
      - moq (when not None)
      - lead_time_days (when not None)

    Values are stringified so they can be matched with re.search().
    """
    facts: list[str] = []
    for line in spec.supplier_lines:
        if line.is_missing:
            continue
        if line.unit_price is not None:
            # Remove trailing zeros while keeping enough precision for the regex.
            facts.append(str(line.unit_price))
        if line.quantity_offered:
            facts.append(str(line.quantity_offered))
        if line.moq is not None:
            facts.append(str(line.moq))
        if line.lead_time_days is not None:
            facts.append(str(line.lead_time_days))
    return facts


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _verify(paraphrased: str, part_numbers: list[str], numeric_facts: list[str]) -> bool:
    """
    Return True only when all part numbers and all numeric facts appear in
    *paraphrased*.

    Part-number check is case-insensitive string containment.
    Numeric-fact check uses re.search(str(value), paraphrased).
    """
    lower_text = paraphrased.lower()

    for pn in part_numbers:
        if pn.lower() not in lower_text:
            logger.debug("Paraphrase missing part number: %s", pn)
            return False

    for fact in numeric_facts:
        if not re.search(re.escape(str(fact)), paraphrased):
            logger.debug("Paraphrase missing numeric fact: %s", fact)
            return False

    return True


# ---------------------------------------------------------------------------
# LLM paraphrase
# ---------------------------------------------------------------------------

_PARAPHRASE_PROMPT_TEMPLATE = """\
You are a supplier quote rewriter.

Rewrite the quote below in a different style (vary sentence structure, word
choice, and layout) while preserving EVERY part number, price, quantity, lead
time, and MOQ value EXACTLY as they appear — do not change, omit, round, or
reformat any numeric value or part number.

Return ONLY the rewritten quote text, with no commentary, preamble, or
explanation.

--- ORIGINAL QUOTE ---
{quote_text}
--- END QUOTE ---
"""


def _call_llm(quote_text: str, model_name: str) -> str:
    """
    Lazy-import langchain and call the LLM to paraphrase *quote_text*.

    Uses init_chat_model (same helper as the rfq_agent nodes) so it honours
    MODEL_PROVIDER from the environment if set, otherwise defaults to
    google_genai.
    """
    import os

    # Lazy imports — not at module level so the module can be imported in
    # environments that lack langchain/langchain_google_genai.
    from langchain.chat_models import init_chat_model  # type: ignore[import]

    model_provider = os.environ.get("MODEL_PROVIDER", "google_genai")
    llm = init_chat_model(model=model_name, model_provider=model_provider, temperature=0.7)

    prompt = _PARAPHRASE_PROMPT_TEMPLATE.format(quote_text=quote_text)
    response = llm.invoke(prompt)

    # init_chat_model returns an AIMessage; extract its string content.
    if hasattr(response, "content"):
        return str(response.content)
    return str(response)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def paraphrase_with_guard(
    quote_text: str,
    spec: "CaseSpec",
    model_name: str,
    max_retries: int = 3,
) -> str:
    """LLM-paraphrase *quote_text*, verifying all facts from *spec* survive.

    Parameters
    ----------
    quote_text:
        The template-rendered quote to paraphrase.
    spec:
        The CaseSpec that generated *quote_text*.  Used to extract the ground-
        truth part numbers and numeric facts that must appear in the output.
    model_name:
        LLM model identifier passed to init_chat_model (e.g.
        ``"gemini-2.0-flash"``).
    max_retries:
        Maximum number of paraphrase attempts before falling back to the
        original *quote_text*.  Defaults to 3.

    Returns
    -------
    str
        The paraphrased text if all verification checks pass within
        *max_retries* attempts, otherwise *quote_text* unchanged.
    """
    part_numbers = _collect_part_numbers(spec)
    numeric_facts = _collect_numeric_facts(spec)

    for attempt in range(1, max_retries + 1):
        try:
            paraphrased = _call_llm(quote_text, model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Paraphrase attempt %d/%d failed with error: %s",
                attempt,
                max_retries,
                exc,
            )
            continue

        if _verify(paraphrased, part_numbers, numeric_facts):
            logger.debug("Paraphrase accepted on attempt %d.", attempt)
            return paraphrased

        logger.warning(
            "Paraphrase attempt %d/%d failed verification (missing facts); retrying.",
            attempt,
            max_retries,
        )

    logger.warning(
        "All %d paraphrase attempts failed or produced invalid output for case %s. "
        "Falling back to original quote text.",
        max_retries,
        getattr(spec, "case_id", "<unknown>"),
    )
    return quote_text
