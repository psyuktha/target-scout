"""
Record live pipeline output as test/eval fixtures.

    python tests/record_fixtures.py                  # the default gene list below
    python tests/record_fixtures.py BRAF PTEN        # specific genes
    python tests/record_fixtures.py EGFR --force     # re-record an existing fixture

Needs network access (Open Targets, PHAROS, DepMap, PubMed/OpenAlex, MyGene). Each fixture is the
EvidenceBundle exactly as the pipeline produced it; nothing is edited. Existing fixtures are kept
unless --force is given. After recording, tests/fixtures/manifest.json is regenerated from the
fixture files themselves (recording date = the evidence's own retrieved_at stamps).

Never hand-edit fixture values: re-record instead.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent4target import service  # noqa: E402
from agent4target.schemas import EvidenceBundle  # noqa: E402
from agent4target.scoring_agent import ScoringAgent  # noqa: E402
from agent4target.sources import LABELS, SLOTS, SOURCE_NAMES  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

# Well-studied cancer genes plus understudied ones, so the sources do not all answer the same way.
DEFAULT_GENES = [
    "BRAF", "ERBB2", "PTEN", "MYC",                        # well studied
    "FAM83A", "ZNF678", "C10orf120", "TMEM132A",           # understudied
]
PAUSE_SECONDS = 2.0  # be polite to NCBI (3 requests/second without a key)


def fixture_path(gene: str) -> Path:
    return FIXTURE_DIR / f"{gene.lower()}_evidence.json"


def sources_with_data(bundle: EvidenceBundle) -> list[str]:
    return [s for s in SOURCE_NAMES if getattr(bundle, SLOTS[s]) is not None]


def rescored(bundle: EvidenceBundle) -> EvidenceBundle:
    """Score the recorded evidence with the current code (stored scores may be stale)."""
    fresh = EvidenceBundle(
        target_symbol=bundle.target_symbol,
        genetic_evidence=bundle.genetic_evidence,
        druggability_evidence=bundle.druggability_evidence,
        dependency_evidence=bundle.dependency_evidence,
        literature_evidence=bundle.literature_evidence,
    )
    return ScoringAgent().score(fresh)


def write_manifest() -> dict[str, dict[str, object]]:
    """Regenerate manifest.json from the fixture files (no hand-entered dates)."""
    manifest: dict[str, dict[str, object]] = {}
    for path in sorted(FIXTURE_DIR.glob("*_evidence.json")):
        bundle = EvidenceBundle.model_validate_json(path.read_text())
        stamps = [
            getattr(bundle, SLOTS[s]).retrieved_at for s in SOURCE_NAMES if getattr(bundle, SLOTS[s])
        ]
        manifest[bundle.target_symbol] = {
            "file": path.name,
            "evidence_retrieved_on": max(stamps).date().isoformat() if stamps else None,
            "sources_with_data": sources_with_data(bundle),
        }
    (FIXTURE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def summary_table(genes: list[str]) -> str:
    header = f"{'gene':<12} {'OT':^3} {'PH':^3} {'DM':^3} {'PM':^3}  {'score':>6}  {'tier':<6}  recorded"
    rows = [header, "-" * len(header)]
    for gene in genes:
        path = fixture_path(gene)
        if not path.exists():
            rows.append(f"{gene:<12} (no fixture)")
            continue
        bundle = EvidenceBundle.model_validate_json(path.read_text())
        scored = rescored(bundle)
        have = set(sources_with_data(bundle))
        marks = ["Y" if s in have else "-" for s in SOURCE_NAMES]
        stamps = [
            getattr(bundle, SLOTS[s]).retrieved_at for s in SOURCE_NAMES if getattr(bundle, SLOTS[s])
        ]
        when = max(stamps).date().isoformat() if stamps else "?"
        rows.append(
            f"{bundle.target_symbol:<12} {marks[0]:^3} {marks[1]:^3} {marks[2]:^3} {marks[3]:^3}  "
            f"{scored.aggregate_score or 0.0:>6.3f}  {scored.tier() or '-':<6}  {when}"
        )
    rows.append("OT=Open Targets  PH=PHAROS  DM=DepMap  PM=PubMed   (score/tier re-scored with current code)")
    return "\n".join(rows)


async def record(genes: list[str], force: bool) -> list[str]:
    recorded: list[str] = []
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for i, raw in enumerate(genes):
        gene = service.normalize_gene(raw)
        path = fixture_path(gene)
        if path.exists() and not force:
            print(f"[skip]   {gene}: fixture exists (use --force to re-record)")
            continue
        if i:
            await asyncio.sleep(PAUSE_SECONDS)
        bundle = await service.analyze_gene(gene, use_llm=False)
        have = sources_with_data(bundle)
        if bundle.status.value != "done" or not have:
            print(f"[REFUSE] {gene}: status={bundle.status.value}, sources={have}; "
                  f"errors={bundle.errors}. Not saved.")
            continue
        path.write_text(bundle.model_dump_json(indent=2))
        recorded.append(gene)
        missing = [LABELS[s] for s in SOURCE_NAMES if s not in have]
        note = f"  (no data from: {', '.join(missing)})" if missing else ""
        print(f"[saved]  {gene}: {len(have)}/4 sources{note}")
    return recorded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record live pipeline output as fixtures.")
    parser.add_argument("genes", nargs="*", help=f"default: {' '.join(DEFAULT_GENES)}")
    parser.add_argument("--force", action="store_true", help="re-record existing fixtures")
    args = parser.parse_args(argv)

    if os.environ.get("DATA_MODE", "live").lower() == "fixtures":
        print("DATA_MODE=fixtures would replay fixtures, not record them; unset it.", file=sys.stderr)
        return 2

    genes = args.genes or DEFAULT_GENES
    recorded = asyncio.run(record(genes, args.force))
    manifest = write_manifest()
    print(f"\nRecorded {len(recorded)} fixture(s) on {datetime.now().date().isoformat()}; "
          f"{len(manifest)} in manifest.json\n")
    print(summary_table(sorted(manifest)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
