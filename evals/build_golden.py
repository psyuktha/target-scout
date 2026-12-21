"""
Generate evals/golden.jsonl from the recorded fixtures (re-scored with the current code).

    python evals/build_golden.py

Each case is a snapshot, not ground truth: expected_tier and the score band come from our own
scorer on the recorded evidence, so the evals measure stability, not biological truth. Entries
that deserve a second look carry "flags" explaining why. The invalid-symbol case is appended
last. Re-run (and review the diff) whenever fixtures or scoring change on purpose.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent4target.fixtures import available_genes, load_fixture  # noqa: E402
from agent4target.schemas import HIGH_THRESHOLD, MEDIUM_THRESHOLD  # noqa: E402
from agent4target.sources import SLOTS, SOURCE_NAMES  # noqa: E402
from tests.record_fixtures import rescored  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden.jsonl"
TOLERANCE = 0.05          # the band is the re-scored value +/- this, clipped to [0, 1]
BOUNDARY_MARGIN = 0.05    # flag scores this close to a tier cut-off

INVALID_SYMBOL = "ZZZNOTAGENE9"


def case_for(gene: str) -> dict[str, object]:
    recorded = load_fixture(gene)
    score = rescored(recorded).aggregate_score
    assert score is not None
    tier = rescored(recorded).tier()
    required = [s for s in SOURCE_NAMES if getattr(recorded, SLOTS[s]) is not None]

    flags: list[str] = []
    for name, cut in (("HIGH", HIGH_THRESHOLD), ("MEDIUM", MEDIUM_THRESHOLD)):
        if abs(score - cut) <= BOUNDARY_MARGIN:
            flags.append(
                f"score {score:.3f} is within {BOUNDARY_MARGIN} of the {name} cut-off {cut}; "
                "the tier is fragile and the band crosses the boundary"
            )
    missing = [s for s in SOURCE_NAMES if s not in required]
    if missing:
        flags.append(
            f"no data for {', '.join(missing)} in the fixture; the gap may be a renamed or "
            "non-coding gene rather than a real absence, so required_sources is a weak check"
        )
    if recorded.target_ensembl_id is None:
        flags.append("no Ensembl ID resolved, so Open Targets was never queried")
    return {
        "gene": gene,
        "expected_tier": tier,
        "snapshot_score": round(score, 4),
        "expected_min": round(max(0.0, score - TOLERANCE), 4),
        "expected_max": round(min(1.0, score + TOLERANCE), 4),
        "required_sources": required,
        "expected_error": None,
        "mock_resolver": None,
        "flags": flags,
    }


def invalid_case() -> dict[str, object]:
    return {
        "gene": INVALID_SYMBOL,
        "expected_tier": None,
        "snapshot_score": None,
        "expected_min": None,
        "expected_max": None,
        "required_sources": [],
        "expected_error": "gene_not_found",
        "mock_resolver": "empty",
        "flags": [
            "uses a mocked MyGene response with no hits (not the live API), so it proves the "
            "wiring, not what the real resolver does for this string"
        ],
    }


def main() -> int:
    cases = [case_for(g) for g in sorted(available_genes())]
    cases.append(invalid_case())
    GOLDEN.write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"wrote {len(cases)} cases to {GOLDEN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
