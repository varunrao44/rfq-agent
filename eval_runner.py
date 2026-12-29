"""
eval_runner.py — Multi-model evaluation runner for rfq-agent Phase 2.

Task 4.1: Response cache module.
Cache read/write keyed by sha256(model_name + prompt_text + input_text)
stored as individual JSON files under outputs/cache/<hash>.json.
Bypass caching at runtime with --no-cache.

Task 4.2: Main evaluation loop.
Loads eval_config.yaml; for each case × model × trial:
  - builds GraphState from bom.csv + quote.txt
  - calls extract_quote → match_to_bom → flag_issues directly
  - records latency, token counts (from AIMessage.usage_metadata), estimated cost
  - uses the cache; writes each TrialRecord to outputs/results.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from rfq_agent.loaders import load_bom, load_quote
from rfq_agent.state import GraphState
from rfq_agent.nodes.extract_quote import extract_quote
from rfq_agent.nodes.match_to_bom import match_to_bom
from rfq_agent.nodes.flag_issues import flag_issues

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cache configuration
# ---------------------------------------------------------------------------

CACHE_DIR = Path("outputs/cache")
RESULTS_PATH = Path("outputs/results.jsonl")

# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def _cache_key(model_name: str, prompt_text: str, input_text: str) -> str:
    """Return sha256 hex digest of concatenated key components.

    The key is deterministic for a fixed (model_name, prompt_text, input_text)
    triple so identical requests always hit the same cache entry regardless of
    when or where the runner is executed.
    """
    raw = model_name + prompt_text + input_text
    return hashlib.sha256(raw.encode()).hexdigest()


def cache_read(key: str) -> dict | None:
    """Return cached response dict for *key*, or None if not found."""
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        with path.open() as f:
            return json.load(f)
    return None


def cache_write(key: str, data: dict) -> None:
    """Write *data* to the cache under *key*.

    Creates the cache directory if it does not yet exist.
    Silently ignores write errors so a cache failure never aborts a run.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{key}.json"
    try:
        with path.open("w") as f:
            json.dump(data, f)
    except OSError as e:
        logging.warning("Cache write failed for %s: %s", key, e)


# ---------------------------------------------------------------------------
# Token-capture callback
# ---------------------------------------------------------------------------


class _TokenCountCallback(BaseCallbackHandler):
    """LangChain callback that accumulates token counts across all LLM calls
    made during a single eval trial.

    Reads from ``LLMResult.llm_output`` (OpenAI-style ``token_usage`` dict)
    and from the per-generation ``usage_metadata`` dict (LangChain ≥ 0.3
    standard).  Falls back gracefully when neither is present.
    """

    def __init__(self) -> None:
        super().__init__()
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self._has_data: bool = False

    # ``on_llm_end`` fires after every LLM call regardless of whether the
    # call used ``with_structured_output`` or plain ``invoke``.
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:  # type: ignore[override]
        # --- path 1: llm_output dict (OpenAI-style) ---
        if response.llm_output and isinstance(response.llm_output, dict):
            usage = response.llm_output.get("token_usage") or response.llm_output.get(
                "usage"
            )
            if usage and isinstance(usage, dict):
                in_t = usage.get("prompt_tokens") or usage.get("input_tokens", 0)
                out_t = usage.get("completion_tokens") or usage.get("output_tokens", 0)
                if in_t or out_t:
                    self.input_tokens += int(in_t or 0)
                    self.output_tokens += int(out_t or 0)
                    self._has_data = True
                    return

        # --- path 2: per-generation usage_metadata (LangChain ≥ 0.3) ---
        for gen_list in response.generations:
            for gen in gen_list:
                meta = getattr(gen, "generation_info", None) or {}
                # Some providers attach usage_metadata directly to the generation
                um = meta.get("usage_metadata") or getattr(gen, "usage_metadata", None)
                if um is None:
                    message = getattr(gen, "message", None)
                    um = getattr(message, "usage_metadata", None)
                if um and isinstance(um, dict):
                    in_t = um.get("input_tokens", 0)
                    out_t = um.get("output_tokens", 0)
                    self.input_tokens += int(in_t or 0)
                    self.output_tokens += int(out_t or 0)
                    self._has_data = True

    @property
    def has_data(self) -> bool:
        return self._has_data

    def totals(self) -> tuple[int, int]:
        """Return (input_tokens, output_tokens); -1/-1 when no data was captured."""
        if not self._has_data:
            return -1, -1
        return self.input_tokens, self.output_tokens


# ---------------------------------------------------------------------------
# TrialRecord dataclass
# ---------------------------------------------------------------------------


@dataclass
class TrialRecord:
    case_id: str
    model: str
    trial: int
    latency_ms: float
    input_tokens: int         # from AIMessage.usage_metadata, else -1
    output_tokens: int        # from AIMessage.usage_metadata, else -1
    estimated_cost_usd: float | None
    line_match_accuracy: float
    price_extraction_accuracy: float | None
    flag_precision: float
    flag_recall: float
    failure_labels: list[str]
    set_type: str             # "gold" | "synthetic"
    tier: str                 # "easy" | "medium" | "hard" | "gold"
    all_trials_correct: bool  # filled in later during aggregation
    proposal: dict | None = None
    predicted_matches: list[dict] = field(default_factory=list)
    predicted_flags: list[dict] = field(default_factory=list)
    expected_matches: list[dict] = field(default_factory=list)
    expected_flags: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# State serialisation helpers (for cache storage)
# ---------------------------------------------------------------------------


def _state_to_dict(state: GraphState) -> dict:
    """Serialise the parts of GraphState that are needed for metric computation."""
    import datetime

    def _serialise_bom_line(b: Any) -> dict:
        return {
            "part_number": b.part_number,
            "description": b.description,
            "quantity_needed": b.quantity_needed,
            "need_by_date": b.need_by_date.isoformat()
            if isinstance(b.need_by_date, datetime.date)
            else str(b.need_by_date),
        }

    def _serialise_quote_line(q: Any) -> dict:
        return {
            "raw_text": q.raw_text,
            "part_number": q.part_number,
            "unit_price": q.unit_price,
            "currency": q.currency,
            "quantity_offered": q.quantity_offered,
            "moq": q.moq,
            "lead_time_days": q.lead_time_days,
            "is_substitute": q.is_substitute,
        }

    def _serialise_match(m: Any) -> dict:
        return {
            "quote_line": _serialise_quote_line(m.quote_line),
            "bom_line": _serialise_bom_line(m.bom_line) if m.bom_line else None,
            "confidence": m.confidence,
            "reason": m.reason,
        }

    def _serialise_flag(f: Any) -> dict:
        return {
            "type": f.type.value,
            "bom_part_number": f.bom_part_number,
            "message": f.message,
        }

    return {
        "quote_text": state.get("quote_text", ""),
        "quote_lines": [_serialise_quote_line(q) for q in (state.get("quote_lines") or [])],
        "matches": [_serialise_match(m) for m in (state.get("matches") or [])],
        "flags": [_serialise_flag(f) for f in (state.get("flags") or [])],
    }


def _state_from_dict(
    cached: dict, original_state: GraphState
) -> GraphState:
    """Reconstruct a GraphState from a cached serialised dict.

    ``original_state`` provides the unchanged input fields (bom_lines, quote_text,
    bom_path, quote_path) so the returned state is fully usable for metric
    computation.
    """
    import datetime
    from rfq_agent.models import BomLine, QuoteLine, Match, Flag, FlagType, Proposal
    from collections import Counter

    def _bom_line(d: dict) -> BomLine:
        return BomLine(
            part_number=d["part_number"],
            description=d["description"],
            quantity_needed=d["quantity_needed"],
            need_by_date=datetime.date.fromisoformat(d["need_by_date"])
            if isinstance(d["need_by_date"], str)
            else d["need_by_date"],
        )

    def _quote_line(d: dict) -> QuoteLine:
        return QuoteLine(
            raw_text=d["raw_text"],
            part_number=d.get("part_number"),
            unit_price=d.get("unit_price"),
            currency=d.get("currency", "USD"),
            quantity_offered=d["quantity_offered"],
            moq=d.get("moq"),
            lead_time_days=d.get("lead_time_days"),
            is_substitute=d.get("is_substitute", False),
        )

    quote_lines = [_quote_line(q) for q in cached.get("quote_lines", [])]
    matches = []
    for m in cached.get("matches", []):
        matches.append(
            Match(
                quote_line=_quote_line(m["quote_line"]),
                bom_line=_bom_line(m["bom_line"]) if m.get("bom_line") else None,
                confidence=m["confidence"],
                reason=m["reason"],
            )
        )

    flags = []
    for f in cached.get("flags", []):
        flags.append(
            Flag(
                type=FlagType(f["type"]),
                bom_part_number=f["bom_part_number"],
                message=f["message"],
            )
        )

    # Rebuild proposal summary
    from rfq_agent.models import Proposal
    from collections import Counter

    type_counts: Counter = Counter(fl.type.value for fl in flags)
    if type_counts:
        flag_parts = ", ".join(
            f"{count} {flag_type}" for flag_type, count in sorted(type_counts.items())
        )
        summary = f"{len(matches)} matches found. Flags: {flag_parts}."
    else:
        summary = f"{len(matches)} matches found. No flags."

    proposal = Proposal(matches=matches, flags=flags, summary=summary)

    return {
        **original_state,
        "quote_lines": quote_lines,
        "matches": matches,
        "flags": flags,
        "proposal": proposal,
        "decision": None,
        "decision_reason": None,
    }


# ---------------------------------------------------------------------------
# Metric computation helpers
# ---------------------------------------------------------------------------

def _serialise_trial_payload(
    state: GraphState,
    expected: dict,
) -> tuple[dict, list[dict], list[dict]]:
    """Build replay and drill-down payloads from one trial's state."""
    predicted_matches: list[dict] = []
    for match in state.get("matches") or []:
        quote_line = match.quote_line
        bom_line = match.bom_line
        predicted_matches.append(
            {
                "bom_part_number": bom_line.part_number if bom_line else None,
                "quoted_part_number": quote_line.part_number,
                "confidence": match.confidence,
                "reason": match.reason,
                "unit_price": quote_line.unit_price,
                "currency": quote_line.currency,
                "is_substitute": quote_line.is_substitute,
                "lead_time_days": quote_line.lead_time_days,
                "moq": quote_line.moq,
                "raw_text": quote_line.raw_text,
            }
        )

    predicted_flags: list[dict] = []
    for flag in state.get("flags") or []:
        predicted_flags.append(
            {
                "type": flag.type.value,
                "bom_part_number": flag.bom_part_number,
                "message": flag.message,
            }
        )

    proposal = state.get("proposal")
    summary = proposal.summary if proposal is not None else (
        f"{len(predicted_matches)} matches found."
    )
    proposal_dict = {
        "summary": summary,
        "matches": predicted_matches,
        "flags": predicted_flags,
    }
    return proposal_dict, predicted_matches, predicted_flags


def _compute_metrics(state: GraphState, expected: dict, spec=None) -> dict:
    """Compute all per-trial metrics for a single eval trial.

    Returns a dict with keys:
      price_extraction_accuracy : float | None
      flag_precision            : float
      flag_recall               : float
      failure_labels            : list[str]

    Parameters
    ----------
    state    : GraphState after all nodes have executed.
    expected : Parsed contents of expected.json.
    spec     : Optional CaseSpec dataclass (synthetic cases only); forwarded to
               classify_failures for refined price-error labelling.
    """
    from rfq_agent.price_utils import normalise_price
    from rfq_agent.failure_classifier import canonical_flag_type, classify_failures

    predicted_matches = state.get("matches") or []
    predicted_flags = state.get("flags") or []

    # ------------------------------------------------------------------
    # price_extraction_accuracy
    # Fraction of matches where the normalised predicted price is within 1%
    # of the normalised expected price.  Returns None when no matches carry
    # any price information.
    # ------------------------------------------------------------------
    expected_matches: list[dict] = expected.get("matches", [])

    # Build lookup: bom_part_number → expected match dict
    exp_by_bom: dict[str, dict] = {
        em["bom_part_number"]: em
        for em in expected_matches
        if em.get("bom_part_number")
    }

    compared = 0
    correct_price = 0

    for m in predicted_matches:
        # Support both Pydantic Match objects and plain dicts
        if isinstance(m, dict):
            bom_pn = (m.get("bom_line") or {}).get("part_number") or m.get("bom_part_number")
            quote_line = m.get("quote_line") or {}
            pred_price = quote_line.get("unit_price") if isinstance(quote_line, dict) else getattr(quote_line, "unit_price", None)
            pred_currency = (quote_line.get("currency", "USD") if isinstance(quote_line, dict) else getattr(quote_line, "currency", "USD")) or "USD"
            raw_text = (quote_line.get("raw_text", "") if isinstance(quote_line, dict) else getattr(quote_line, "raw_text", "")) or ""
        else:
            bom_pn = m.bom_line.part_number if m.bom_line else None
            pred_price = m.quote_line.unit_price if m.quote_line else None
            pred_currency = (m.quote_line.currency if m.quote_line else None) or "USD"
            raw_text = (m.quote_line.raw_text if m.quote_line else None) or ""

        if bom_pn is None or bom_pn not in exp_by_bom:
            continue
        em = exp_by_bom[bom_pn]

        # Expected price: prefer unit_price_usd, fall back to unit_price
        exp_price_usd: float | None = em.get("unit_price_usd")
        if exp_price_usd is None:
            exp_raw = em.get("unit_price")
            if exp_raw is not None:
                exp_currency = em.get("currency", "USD") or "USD"
                exp_raw_text = em.get("raw_text", "") or ""
                exp_norm = normalise_price(float(exp_raw), exp_currency, exp_raw_text)
                exp_price_usd = exp_norm.unit_price_usd if exp_norm else None

        if exp_price_usd is None or pred_price is None:
            continue  # no price to compare

        pred_norm = normalise_price(float(pred_price), pred_currency, raw_text)
        if pred_norm is None:
            continue

        compared += 1
        # Within 1% tolerance
        if exp_price_usd == 0:
            if pred_norm.unit_price_usd == 0:
                correct_price += 1
        else:
            if abs(pred_norm.unit_price_usd - exp_price_usd) / abs(exp_price_usd) <= 0.01:
                correct_price += 1

    price_extraction_accuracy: float | None = (
        correct_price / compared if compared > 0 else None
    )

    # ------------------------------------------------------------------
    # flag_precision / flag_recall
    # Computed on flag *type* sets (ignoring bom_part_number for simpler
    # aggregate metrics, consistent with the task specification).
    # ------------------------------------------------------------------
    expected_flags: list[dict] = expected.get("flags", [])

    def _flag_type_str(flag_obj) -> str:
        """Extract flag type as a plain uppercase string from dict or Pydantic model."""
        if isinstance(flag_obj, dict):
            return flag_obj.get("type", "").upper()
        return canonical_flag_type(getattr(flag_obj, "type", ""))

    predicted_flag_types: set[str] = {_flag_type_str(f) for f in predicted_flags if f}
    expected_flag_types: set[str]  = {_flag_type_str(f) for f in expected_flags  if f}

    intersection = predicted_flag_types & expected_flag_types

    flag_precision: float = (
        len(intersection) / len(predicted_flag_types)
        if predicted_flag_types
        else 0.0
    )
    flag_recall: float = (
        len(intersection) / len(expected_flag_types)
        if expected_flag_types
        else 1.0  # no expected flags → trivially recalled
    )

    # ------------------------------------------------------------------
    # failure_labels — deterministic classifier
    # ------------------------------------------------------------------
    failure_labels: list[str] = classify_failures(
        predicted_matches,
        predicted_flags,
        expected,
        spec=spec,
    )

    return {
        "price_extraction_accuracy": price_extraction_accuracy,
        "flag_precision": flag_precision,
        "flag_recall": flag_recall,
        "failure_labels": failure_labels,
    }


def _compute_line_match_accuracy(state: GraphState, expected: dict) -> float:
    """Compute fraction of expected matches that were correctly produced.

    A match is 'correct' when the predicted match pairs the right
    bom_part_number to the right quote_part_number (normalised).
    """
    from rfq_agent.nodes.match_to_bom import normalise_part

    expected_matches = expected.get("matches", [])
    if not expected_matches:
        return 1.0  # nothing expected → trivially correct

    correct = 0
    predicted_matches = state.get("matches") or []

    # Build lookup: normalised bom_pn → normalised quote_pn from predictions
    predicted_lookup: dict[str, str | None] = {}
    for m in predicted_matches:
        bom_pn = m.bom_line.part_number if m.bom_line else None
        quote_pn = m.quote_line.part_number
        if bom_pn is not None:
            predicted_lookup[normalise_part(bom_pn)] = (
                normalise_part(quote_pn) if quote_pn else None
            )

    for exp in expected_matches:
        exp_bom = normalise_part(exp.get("bom_part_number", ""))
        exp_quote = normalise_part(exp.get("quoted_part_number", exp.get("quote_part_number", "")))
        predicted_quote = predicted_lookup.get(exp_bom)
        if predicted_quote is not None and predicted_quote == exp_quote:
            correct += 1

    return correct / len(expected_matches)


# ---------------------------------------------------------------------------
# Case discovery
# ---------------------------------------------------------------------------


def _discover_gold_cases(cases_dir: Path) -> list[dict]:
    """Return case descriptors for all gold cases under cases_dir.

    Each descriptor has keys: case_id, case_dir, bom_path, quote_path,
    expected_path, set_type, tier.

    Gold cases share the global data/bom.csv when no case-local bom.csv exists.
    """
    cases = []
    global_bom = Path("data/bom.csv")

    for case_dir in sorted(cases_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        quote_path = case_dir / "quote.txt"
        expected_path = case_dir / "expected.json"
        if not quote_path.exists():
            continue

        # Case-local bom.csv takes precedence; fall back to global data/bom.csv
        local_bom = case_dir / "bom.csv"
        bom_path = local_bom if local_bom.exists() else global_bom

        cases.append(
            {
                "case_id": case_dir.name,
                "case_dir": case_dir,
                "bom_path": bom_path,
                "quote_path": quote_path,
                "expected_path": expected_path if expected_path.exists() else None,
                "set_type": "gold",
                "tier": "gold",
            }
        )
    return cases


def _discover_synthetic_cases(synthetic_dir: Path) -> list[dict]:
    """Return case descriptors for all synthetic cases under synthetic_dir."""
    cases = []
    for case_dir in sorted(synthetic_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        bom_path = case_dir / "bom.csv"
        quote_path = case_dir / "quote.txt"
        expected_path = case_dir / "expected.json"
        if not bom_path.exists() or not quote_path.exists():
            continue

        name = case_dir.name
        if name.startswith("case_easy_"):
            tier = "easy"
        elif name.startswith("case_medium_"):
            tier = "medium"
        elif name.startswith("case_hard_"):
            tier = "hard"
        else:
            tier = "unknown"

        cases.append(
            {
                "case_id": name,
                "case_dir": case_dir,
                "bom_path": bom_path,
                "quote_path": quote_path,
                "expected_path": expected_path if expected_path.exists() else None,
                "set_type": "synthetic",
                "tier": tier,
            }
        )
    return cases


# ---------------------------------------------------------------------------
# Prompt text helpers (for cache key computation)
# ---------------------------------------------------------------------------

# Mirror the prompt template from extract_quote.py so the cache key matches
# what the node will produce. Any change to the node's prompt invalidates the
# cache automatically because the hash will differ.
_EXTRACT_QUOTE_PROMPT_TEMPLATE = (
    "You are a procurement data-extraction assistant.\n"
    "Extract every line item from the supplier quote below and return them as "
    "structured QuoteLine objects.\n"
    "For each line item capture: raw_text, part_number (or null), unit_price "
    "(or null if unclear), currency (default USD), quantity_offered, moq (or null), "
    "lead_time_days (or null), and is_substitute (true if the supplier is offering "
    "a part different from what was requested). Mark is_substitute=true for "
    "explicit alternative/substitute wording or a part-number suffix such as "
    "-A, -B, -X, -ALT, or -GEN. Do not mark -ND or -TR suffixes as substitutes.\n\n"
    "Supplier quote:\n{quote_text}"
)


def _build_prompt_text(quote_text: str) -> str:
    """Return the prompt string that extract_quote will send to the LLM."""
    return _EXTRACT_QUOTE_PROMPT_TEMPLATE.format(quote_text=quote_text)


# ---------------------------------------------------------------------------
# Single trial runner
# ---------------------------------------------------------------------------


def _run_trial(
    *,
    case: dict,
    model_cfg: dict,
    trial: int,
    use_cache: bool,
) -> TrialRecord:
    """Execute one eval trial for *case* × *model_cfg* and return a TrialRecord.

    Sets MODEL_NAME and MODEL_PROVIDER env vars around node calls so the
    existing Phase 1 nodes pick up the correct model without modification.
    """
    model_name: str = model_cfg["name"]
    model_provider: str = model_cfg["provider"]
    cost_in = float(model_cfg.get("cost_per_1k_input_tokens", 0.0))
    cost_out = float(model_cfg.get("cost_per_1k_output_tokens", 0.0))

    bom_path = str(case["bom_path"])
    quote_path = str(case["quote_path"])

    bom_lines = load_bom(bom_path)
    quote_text = load_quote(quote_path)

    # Read the BOM CSV as raw text for the cache key input component
    bom_csv_text = Path(bom_path).read_text(encoding="utf-8")

    prompt_text = _build_prompt_text(quote_text)
    cache_key = _cache_key(model_name, prompt_text, bom_csv_text + quote_text)
    token_callback = _TokenCountCallback()

    initial_state: GraphState = {
        "bom_lines": bom_lines,
        "quote_text": quote_text,
        "bom_path": bom_path,
        "quote_path": quote_path,
        "quote_lines": [],
        "matches": [],
        "flags": [],
        "proposal": None,
        "decision": None,
        "decision_reason": None,
        "eval_callback": token_callback,
    }

    input_tokens: int = -1
    output_tokens: int = -1
    cache_hit = False

    # --- Check cache ---
    if use_cache:
        cached = cache_read(cache_key)
        if cached is not None:
            logger.info(
                "Cache HIT  case=%s model=%s trial=%d",
                case["case_id"],
                model_name,
                trial,
            )
            state = _state_from_dict(cached, initial_state)
            # Token counts are stored in the cache entry when available
            input_tokens = cached.get("input_tokens", -1)
            output_tokens = cached.get("output_tokens", -1)
            cache_hit = True

    if not cache_hit:
        logger.info(
            "Cache MISS case=%s model=%s trial=%d — calling LLM",
            case["case_id"],
            model_name,
            trial,
        )

        # Set env vars for the Phase 1 nodes
        old_model_name = os.environ.get("MODEL_NAME")
        old_model_provider = os.environ.get("MODEL_PROVIDER")
        os.environ["MODEL_NAME"] = model_name
        os.environ["MODEL_PROVIDER"] = model_provider

        # Run nodes directly; token counts recorded as -1 (not supported by all providers)
        t0 = time.monotonic()
        try:
            state = extract_quote(initial_state)
            state = match_to_bom(state)
            state = flag_issues(state)
        finally:
            latency_ms = (time.monotonic() - t0) * 1000.0
            # Restore env vars
            if old_model_name is None:
                os.environ.pop("MODEL_NAME", None)
            else:
                os.environ["MODEL_NAME"] = old_model_name
            if old_model_provider is None:
                os.environ.pop("MODEL_PROVIDER", None)
            else:
                os.environ["MODEL_PROVIDER"] = old_model_provider

        input_tokens, output_tokens = token_callback.totals()

        # Serialise and cache the result
        if use_cache:
            cached_data = _state_to_dict(state)
            cached_data["input_tokens"] = input_tokens
            cached_data["output_tokens"] = output_tokens
            cache_write(cache_key, cached_data)
    else:
        latency_ms = 0.0  # cached — no real latency

    # --- Compute estimated cost ---
    if input_tokens >= 0 and output_tokens >= 0:
        estimated_cost = (input_tokens / 1000.0) * cost_in + (
            output_tokens / 1000.0
        ) * cost_out
    else:
        estimated_cost = None

    # --- Compute line_match_accuracy ---
    expected: dict = {}
    if case["expected_path"] and Path(case["expected_path"]).exists():
        with open(case["expected_path"], encoding="utf-8") as fh:
            expected = json.load(fh)

    line_match_accuracy = _compute_line_match_accuracy(state, expected)

    # --- Compute all remaining metrics (task 4.3) ---
    metrics = _compute_metrics(state, expected, spec=None)
    proposal_dict, predicted_matches, predicted_flags = _serialise_trial_payload(
        state,
        expected,
    )

    return TrialRecord(
        case_id=case["case_id"],
        model=model_name,
        trial=trial,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=estimated_cost,
        line_match_accuracy=line_match_accuracy,
        price_extraction_accuracy=metrics["price_extraction_accuracy"],
        flag_precision=metrics["flag_precision"],
        flag_recall=metrics["flag_recall"],
        failure_labels=metrics["failure_labels"],
        set_type=case["set_type"],
        tier=case["tier"],
        all_trials_correct=False,         # filled during aggregation (task 4.4)
        proposal=proposal_dict,
        predicted_matches=predicted_matches,
        predicted_flags=predicted_flags,
        expected_matches=expected.get("matches", []),
        expected_flags=expected.get("flags", []),
    )


# ---------------------------------------------------------------------------
# JSONL output helper
# ---------------------------------------------------------------------------


def _append_trial_record(record: TrialRecord, path: Path) -> None:
    """Serialise *record* and append it as one JSON line to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(record)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _mark_all_trials_correct(results_path: Path) -> None:
    """Populate all_trials_correct after every trial for a case has completed."""
    records: list[dict] = []
    with results_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    case_trials: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in records:
        case_trials[(record["model"], record["case_id"])].append(
            record["line_match_accuracy"]
        )

    for record in records:
        accuracies = case_trials[(record["model"], record["case_id"])]
        record["all_trials_correct"] = all(acc >= 1.0 for acc in accuracies)

    with results_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-model evaluation runner for rfq-agent Phase 2."
    )
    parser.add_argument(
        "--set",
        dest="eval_set",
        choices=["gold", "synthetic", "all"],
        default="all",
        help="Which case set to evaluate (default: all).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model names to evaluate (default: all from config).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Number of trials per case (default: from eval_config.yaml).",
    )
    parser.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        default=False,
        help="Bypass the response cache.",
    )
    parser.add_argument(
        "--cases-dir",
        dest="cases_dir",
        default="data/cases",
        help="Override for gold cases directory (default: data/cases/).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of synthetic cases to run (default: all).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Main evaluation loop."""
    # Load .env so GOOGLE_API_KEY / MODEL_NAME are available when running directly
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except ImportError:
        pass
    args = _parse_args(argv)

    # Load eval_config.yaml
    config_path = Path("eval_config.yaml")
    if not config_path.exists():
        logger.error("eval_config.yaml not found in current directory.")
        sys.exit(1)

    with config_path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    num_trials: int = args.trials if args.trials is not None else int(
        config.get("default_trials", 3)
    )
    use_cache: bool = not args.no_cache

    # Resolve model list
    all_models: list[dict] = config.get("models", [])
    if args.models:
        requested = {m.strip() for m in args.models.split(",")}
        models = [m for m in all_models if m["name"] in requested]
        if not models:
            logger.error(
                "None of the requested models (%s) found in eval_config.yaml.",
                args.models,
            )
            sys.exit(1)
    else:
        models = all_models

    # Discover cases
    cases: list[dict] = []
    cases_dir = Path(args.cases_dir)
    synthetic_dir = Path("data/synthetic")

    if args.eval_set in ("gold", "all"):
        if cases_dir.exists():
            gold = _discover_gold_cases(cases_dir)
            logger.info("Discovered %d gold case(s) in %s", len(gold), cases_dir)
            cases.extend(gold)
        else:
            logger.warning("Gold cases directory not found: %s", cases_dir)

    if args.eval_set in ("synthetic", "all"):
        if synthetic_dir.exists():
            synthetic = _discover_synthetic_cases(synthetic_dir)
            if args.limit is not None:
                synthetic = synthetic[:args.limit]
            logger.info(
                "Discovered %d synthetic case(s) in %s",
                len(synthetic),
                synthetic_dir,
            )
            cases.extend(synthetic)
        else:
            logger.warning("Synthetic cases directory not found: %s", synthetic_dir)

    if not cases:
        logger.error("No cases found. Exiting.")
        sys.exit(1)

    total_runs = len(cases) * len(models) * num_trials
    logger.info(
        "Starting eval: %d case(s) × %d model(s) × %d trial(s) = %d total runs",
        len(cases),
        len(models),
        num_trials,
        total_runs,
    )

    # Truncate results.jsonl for a fresh run
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("", encoding="utf-8")

    run_count = 0
    for case in cases:
        for model_cfg in models:
            for trial in range(1, num_trials + 1):
                run_count += 1
                logger.info(
                    "[%d/%d] case=%s model=%s trial=%d",
                    run_count,
                    total_runs,
                    case["case_id"],
                    model_cfg["name"],
                    trial,
                )
                try:
                    record = _run_trial(
                        case=case,
                        model_cfg=model_cfg,
                        trial=trial,
                        use_cache=use_cache,
                    )
                    _append_trial_record(record, RESULTS_PATH)
                    cost_text = (
                        f"${record.estimated_cost_usd:.6f}"
                        if record.estimated_cost_usd is not None
                        else "unavailable"
                    )
                    logger.info(
                        "  → line_match_accuracy=%.3f  latency_ms=%.0f  "
                        "tokens(in=%d out=%d)  cost=%s",
                        record.line_match_accuracy,
                        record.latency_ms,
                        record.input_tokens,
                        record.output_tokens,
                        cost_text,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        "  FAILED case=%s model=%s trial=%d: %s",
                        case["case_id"],
                        model_cfg["name"],
                        trial,
                        exc,
                        exc_info=True,
                    )

    logger.info("Eval complete. Results written to %s", RESULTS_PATH)

    _mark_all_trials_correct(RESULTS_PATH)

    # Task 4.4: Produce outputs/summary.json
    summary = aggregate_results(RESULTS_PATH, config)
    summary_path = Path("outputs/summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Summary written to %s", summary_path)


# ---------------------------------------------------------------------------
# Task 4.4: Aggregation step
# ---------------------------------------------------------------------------

SUMMARY_PATH = Path("outputs/summary.json")

_FAILURE_LABELS = [
    "wrong_match",
    "wrong_price",
    "unit_error",
    "currency_error",
    "missed_flag",
    "false_flag",
    "hallucinated_line",
    "missed_line",
]


def aggregate_results(results_path: Path, config: dict) -> dict:
    """Read results.jsonl and produce summary dict.

    Groups trial records by (model, set_type, tier) and computes:
    - Mean line_match_accuracy, flag_precision, flag_recall per group
    - all_trials_correct per case (True when every trial has line_match_accuracy >= 1.0)
    - cost_per_100_quotes_usd for the gold set (mean cost × 100)
    - Sum of all failure_labels across trials

    Returns the summary dict matching the schema in the task spec.
    """
    import datetime
    from collections import defaultdict

    # Read all records
    records: list[dict] = []
    if results_path.exists():
        with results_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed line in %s", results_path)

    primary_model: str = config.get("primary_model", "")

    # --- Group records by (model, set_type, tier) ---
    # groups[(model, set_type, tier)] -> list of records
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rec in records:
        key = (rec["model"], rec["set_type"], rec["tier"])
        groups[key].append(rec)

    # --- Determine all_trials_correct per (model, case_id) ---
    # case_trials[(model, case_id)] -> list of line_match_accuracy values
    case_trials: dict[tuple[str, str], list[float]] = defaultdict(list)
    for rec in records:
        case_trials[(rec["model"], rec["case_id"])].append(rec["line_match_accuracy"])

    # (model, case_id) -> bool
    case_all_correct: dict[tuple[str, str], bool] = {
        (model, case_id): all(acc >= 1.0 for acc in accs)
        for (model, case_id), accs in case_trials.items()
    }

    # --- Helper: compute metric means for a list of records ---
    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    def _mean_metric(recs: list[dict], key: str) -> float:
        return _mean([r[key] for r in recs if r.get(key) is not None])

    # --- Build per-model data ---
    all_model_names: set[str] = {rec["model"] for rec in records}
    # Also include models from config that may not have records yet
    for m in config.get("models", []):
        all_model_names.add(m["name"])

    models_summary: dict[str, dict] = {}

    for model_name in sorted(all_model_names):
        # --- Gold set ---
        gold_recs = groups.get((model_name, "gold", "gold"), [])
        gold_section: dict = {
            "line_match_accuracy": _mean_metric(gold_recs, "line_match_accuracy"),
            "flag_precision": _mean_metric(gold_recs, "flag_precision"),
            "flag_recall": _mean_metric(gold_recs, "flag_recall"),
            "cost_per_100_quotes_usd": (
                _mean(
                    [
                        r["estimated_cost_usd"]
                        for r in gold_recs
                        if r.get("estimated_cost_usd") is not None
                    ]
                )
                * 100
                if any(
                    r.get("estimated_cost_usd") is not None
                    for r in gold_recs
                )
                else None
            ),
        }

        # --- Synthetic overall ---
        synthetic_recs: list[dict] = []
        for tier in ("easy", "medium", "hard", "unknown"):
            synthetic_recs.extend(groups.get((model_name, "synthetic", tier), []))

        synthetic_overall: dict = {
            "line_match_accuracy": _mean_metric(synthetic_recs, "line_match_accuracy"),
            "flag_precision": _mean_metric(synthetic_recs, "flag_precision"),
            "flag_recall": _mean_metric(synthetic_recs, "flag_recall"),
        }

        # --- Synthetic by tier ---
        by_tier: dict[str, dict] = {}
        for tier in ("easy", "medium", "hard"):
            tier_recs = groups.get((model_name, "synthetic", tier), [])
            by_tier[tier] = {
                "line_match_accuracy": _mean_metric(tier_recs, "line_match_accuracy"),
            }

        synthetic_section: dict = {
            "overall": synthetic_overall,
            "by_tier": by_tier,
        }

        # --- Failure counts (sum across all trials for this model) ---
        all_model_recs = [r for r in records if r["model"] == model_name]
        failure_counts: dict[str, int] = {label: 0 for label in _FAILURE_LABELS}
        for rec in all_model_recs:
            for label in rec.get("failure_labels", []):
                if label in failure_counts:
                    failure_counts[label] += 1

        models_summary[model_name] = {
            "gold": gold_section,
            "synthetic": synthetic_section,
            "failure_counts": failure_counts,
        }

    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "primary_model": primary_model,
        "models": models_summary,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
