"""
Number-grounding check for LLM-written text.

An explanation may only cite numbers that are present in the evidence bundle. Every number in
the text must match a value from the bundle after the rounding the text shows: "0.683" matches
0.6835, "23,380" matches 23380, "42.9%" matches a fraction of 0.4292. Integers must match
exactly. Digits inside identifiers (BRCA1, C1orf112, MONDO_0007254) are not numbers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from .schemas import HIGH_THRESHOLD, MEDIUM_THRESHOLD, EvidenceBundle
from .scoring_agent import DEFAULT_WEIGHTS, ONCOGENE_WEIGHTS, TUMOR_SUPPRESSOR_WEIGHTS
from .sources import SOURCE_NAMES

_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%)?(?!\w)")

# Values that carry no evidence (timestamps) or are not evidence at all (the explanation itself).
_SKIP_KEYS = frozenset({"retrieved_at", "created_at", "completed_at", "explanation"})


def _parse(match: re.Match[str]) -> tuple[float, int, bool]:
    whole, frac, pct = match.group(1), match.group(2), match.group(3)
    decimals = len(frac) - 1 if frac else 0
    return float(whole.replace(",", "") + (frac or "")), decimals, bool(pct)


def _collect(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int | float):
        out.add(float(obj))
    elif isinstance(obj, str):
        for m in _NUMBER.finditer(obj):
            out.add(_parse(m)[0])
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key not in _SKIP_KEYS:
                _collect(value, out)
    elif isinstance(obj, list | tuple):
        for value in obj:
            _collect(value, out)


def evidence_numbers(bundle: EvidenceBundle) -> set[float]:
    """Every number the explanation is allowed to cite."""
    numbers: set[float] = set()
    _collect(bundle.model_dump(mode="json", exclude={"explanation"}), numbers)
    # Derived counts, the published tier cut-offs and the published scoring weights.
    numbers.update({float(bundle.n_sources()), float(len(SOURCE_NAMES)),
                    HIGH_THRESHOLD, MEDIUM_THRESHOLD})
    for weights in (DEFAULT_WEIGHTS, ONCOGENE_WEIGHTS, TUMOR_SUPPRESSOR_WEIGHTS):
        numbers.update(weights.values())
    # "and 7 more": the diseases left over after listing the top 1-3 associations.
    if (genetic := bundle.genetic_evidence) is not None:
        listed = min(3, len(genetic.all_associations))
        numbers.update(float(genetic.n_diseases - k) for k in range(1, listed + 1))
    return numbers


def _matches(value: float, decimals: int, percent: bool, allowed: Iterable[float]) -> bool:
    for v in allowed:
        x = v * 100 if percent else v
        if decimals == 0 and not percent:
            if x == value:  # plain integers must be exact
                return True
            continue
        scale = 10**decimals
        if abs(round(x, decimals) - value) < 1e-9 or abs(math.floor(x * scale) / scale - value) < 1e-9:
            return True
    return False


def ungrounded_numbers(texts: Iterable[str], bundle: EvidenceBundle) -> list[str]:
    """Numbers in `texts` that do not appear in the bundle. Empty means fully grounded."""
    allowed = evidence_numbers(bundle)
    bad: list[str] = []
    for text in texts:
        for m in _NUMBER.finditer(text):
            value, decimals, percent = _parse(m)
            if not _matches(value, decimals, percent, allowed):
                bad.append(m.group(0))
    return bad


def bundle_facts(bundle: EvidenceBundle) -> dict[str, Any]:
    """The evidence an LLM is shown when asked to explain a bundle (numbers it may cite)."""
    sources: dict[str, dict[str, Any]] = {}
    if g := bundle.genetic_evidence:
        sources["open_targets"] = {
            "score": g.score,
            "top_disease": g.top_disease_name,
            "top_disease_score": g.top_disease_score,
            "n_diseases": g.n_diseases,
        }
    if p := bundle.druggability_evidence:
        sources["pharos"] = {
            "score": p.score,
            "development_level": p.development_level.value,
            "n_drugs": p.n_drugs,
            "n_ligands": p.n_ligands,
        }
    if d := bundle.dependency_evidence:
        sources["depmap"] = {
            "score": d.score,
            "n_dependent_lines": d.n_dependent_lines,
            "n_total_lines": d.n_total_lines,
            "dependency_fraction": d.dependency_fraction,
            "is_common_essential": d.is_common_essential,
        }
    if lit := bundle.literature_evidence:
        sources["pubmed"] = {"score": lit.score, "n_publications": lit.n_publications}
    target_type = (bundle.scoring_result or {}).get("target_type")
    return {
        "gene": bundle.target_symbol,
        "aggregate_score": bundle.aggregate_score,
        "tier": bundle.tier(),
        "target_type": target_type,
        "sources": sources,
        "warnings": list(bundle.errors),
    }
